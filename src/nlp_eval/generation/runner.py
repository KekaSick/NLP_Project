"""Candidate Pool generation (`generate`) and Self-Generated Tests (`generate-tests`).

ADR-0002 INVARIANT: Operates strictly on SelectionTaskView; never imports held-out data.
"""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from nlp_eval.cache_key import CacheKeyInput, build_cache_key
from nlp_eval.config import ExperimentConfig, ModelSpec
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.gateways.adapter import GatewayAdapter, GatewayAPIError, GatewayRequest
from nlp_eval.gateways.budget import AtomicBudgetLedger
from nlp_eval.gateways.cache import ResponseCache
from nlp_eval.generation.extract import (
    extract_and_sanitize_python,
    extract_and_validate_self_tests,
)
from nlp_eval.generation.prompts import build_code_messages, build_self_test_messages
from nlp_eval.schemas import (
    CandidateRecord,
    CompletionStatus,
    FinishReason,
    ModelsLock,
    SelectionTestRecord,
)
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic


def _is_policy_refusal(exc: GatewayAPIError) -> bool:
    """Detect upstream safety/usage-policy prompt refusals (HTTP 400 invalid_prompt)."""
    if exc.status_code != 400:
        return False
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("invalid_prompt", "usage policy", "content_filter", "safety", "policy")
    )


def select_pilot_subset(views: list[SelectionTaskView]) -> list[SelectionTaskView]:
    """Deterministically slice the 15-task pilot subset (5 HE+, 5 paired BCB, 5 LCB)."""
    he = [v for v in views if v.benchmark == "humaneval_plus"][:5]
    bcb_task_ids: list[str] = []
    for v in views:
        if v.benchmark == "bigcodebench_hard" and v.task_id not in bcb_task_ids:
            bcb_task_ids.append(v.task_id)
        if len(bcb_task_ids) >= 5:
            break
    bcb = [
        v for v in views if v.benchmark == "bigcodebench_hard" and v.task_id in set(bcb_task_ids)
    ]
    lcb: list[SelectionTaskView] = []
    for diff, quota in (("easy", 2), ("medium", 2), ("hard", 1)):
        matching = [v for v in views if v.benchmark == "livecodebench" and v.difficulty == diff]
        lcb.extend(matching[:quota])
    return [*he, *bcb, *lcb]


def _resolve_completion_status(
    finish_reason: FinishReason,
    raw_content: str,
    extracted_code: str,
) -> CompletionStatus:
    """Distinguish boundary outcomes (refusal/truncation/empty) from syntax errors."""
    if finish_reason in ("content_filter", "refusal"):
        return "policy_refusal"
    if finish_reason == "length":
        return "truncated_completion"
    if not raw_content.strip() or not extracted_code.strip():
        return "empty_completion"
    return "ok"


def _build_adapters(
    config: ExperimentConfig,
    run_dir: Path,
    adapters_by_gateway: dict[str, GatewayAdapter] | None,
) -> dict[str, GatewayAdapter]:
    if adapters_by_gateway is not None:
        return dict(adapters_by_gateway)
    cache = ResponseCache(run_dir / "cache.sqlite3")
    ledger = AtomicBudgetLedger(
        hard_cap_usd=config.budget.hard_cap_usd,
        ledger_path=run_dir / "cost_ledger.jsonl",
        prior_ledger_paths=config.budget.prior_spend_ledger_paths,
    )
    return {
        gw_name: GatewayAdapter(
            gw_cfg,
            cache=cache,
            budget_ledger=ledger,
            max_retries=config.budget.max_retries,
        )
        for gw_name, gw_cfg in config.gateways.items()
    }


async def run_generate(
    config: ExperimentConfig,
    *,
    subset: Literal["pilot", "full"] = "full",
    ablation: Literal["main", "thinking"] = "main",
    pool_size: int = 16,
    max_concurrency: int = 6,
    adapters_by_gateway: dict[str, GatewayAdapter] | None = None,
) -> list[CandidateRecord]:
    """Generate Candidate Pools (or LiveCodeBench thinking ablation) into candidates.jsonl."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    models_lock = read_json(run_dir / "models.lock.json", ModelsLock)
    tasks = read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    if subset == "pilot":
        tasks = select_pilot_subset(tasks)

    specs_by_id: dict[str, ModelSpec] = {m.model_id: m for m in config.models}
    adapters = _build_adapters(config, run_dir, adapters_by_gateway)

    cand_path = run_dir / "candidates.jsonl"
    existing = read_jsonl(cand_path, CandidateRecord)
    by_id: dict[str, CandidateRecord] = {c.candidate_id: c for c in existing}
    sem = asyncio.Semaphore(max(1, max_concurrency))

    for locked_model in models_lock.models:
        spec = specs_by_id[locked_model.model_id]
        adapter = adapters[spec.gateway]
        is_small = locked_model.role in ("small_primary", "small_secondary")

        if ablation == "thinking":
            if not spec.enable_thinking_ablation:
                continue
            target_tasks = [t for t in tasks if t.benchmark == "livecodebench"]

            async def _gen_thinking(
                task: SelectionTaskView,
                lm: object = locked_model,
                adp: GatewayAdapter = adapter,
            ) -> CandidateRecord:
                from nlp_eval.schemas import LockedModelEntry

                assert isinstance(lm, LockedModelEntry)
                cid = f"{lm.model_id}::{task.task_instance_id}::thinking::0"
                messages = build_code_messages(task)
                async with sem:
                    try:
                        resp = await adp.complete(
                            GatewayRequest(
                                model=lm,
                                stage="thinking_ablation",
                                messages=messages,
                                temperature=0.6,
                                top_p=0.95,
                                max_tokens=config.budget.max_output_tokens_thinking,
                                max_input_tokens=config.budget.max_input_tokens_code_gen,
                                reasoning_enabled=True,
                                sample_idx=0,
                                cache_stage_tag="thinking_ablation",
                            )
                        )
                    except GatewayAPIError as exc:
                        if not _is_policy_refusal(exc):
                            raise
                        ref_key = build_cache_key(
                            CacheKeyInput(
                                gateway=lm.gateway,
                                model_slug=lm.model_slug,
                                endpoint_pin=lm.endpoint_pin,
                                quantization_pin=lm.quantization_pin,
                                stage="thinking_ablation",
                                messages=messages,
                                temperature=0.6,
                                top_p=0.95,
                                max_tokens=config.budget.max_output_tokens_thinking,
                                reasoning_config={"enabled": True},
                                sample_idx=0,
                            )
                        )
                        return CandidateRecord(
                            candidate_id=cid,
                            task_instance_id=task.task_instance_id,
                            task_id=task.task_id,
                            benchmark=task.benchmark,
                            variant=task.variant,
                            model_id=lm.model_id,
                            stage="thinking_ablation",
                            decoding_mode="thinking",
                            sample_idx=0,
                            cache_key=ref_key,
                            raw_response=f"[POLICY_REFUSAL] {exc}",
                            extracted_code="",
                            extraction_status="empty",
                            sanitized_code="",
                            sanitizer_applied=False,
                            finish_reason="refusal",
                            completion_status="policy_refusal",
                            created_at_utc=datetime.now(UTC),
                        )
                ext = extract_and_sanitize_python(resp.content)
                comp_status = _resolve_completion_status(
                    resp.finish_reason, resp.content, ext.extracted_code
                )
                return CandidateRecord(
                    candidate_id=cid,
                    task_instance_id=task.task_instance_id,
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    variant=task.variant,
                    model_id=lm.model_id,
                    stage="thinking_ablation",
                    decoding_mode="thinking",
                    sample_idx=0,
                    cache_key=resp.cache_key,
                    raw_response=resp.content,
                    extracted_code=ext.extracted_code,
                    extraction_status=ext.extraction_status,
                    sanitized_code=ext.sanitized_code,
                    sanitizer_applied=ext.sanitizer_applied,
                    finish_reason=resp.finish_reason,
                    completion_status=comp_status,
                    created_at_utc=datetime.now(UTC),
                )

            recs = await asyncio.gather(*(_gen_thinking(t) for t in target_tasks))
            for rec in recs:
                by_id[rec.candidate_id] = rec
            write_jsonl_atomic(cand_path, [by_id[k] for k in sorted(by_id.keys())])
            continue

        # Main comparison: schedule greedy (+ sampled pool for small models)
        eff_pool_size = locked_model.pool_size or spec.pool_size or pool_size
        eff_max_out = (
            locked_model.max_output_tokens
            or spec.max_output_tokens
            or config.budget.max_output_tokens
        )
        use_native_reasoning = locked_model.reasoning_mode == "native"
        jobs: list[tuple[SelectionTaskView, Literal["greedy", "sampled"], int]] = []
        for task in tasks:
            jobs.append((task, "greedy", 0))
            if is_small:
                for sample_idx in range(eff_pool_size):
                    jobs.append((task, "sampled", sample_idx))

        async def _gen_main(
            task: SelectionTaskView,
            mode: Literal["greedy", "sampled"],
            sample_idx: int,
            lm: object = locked_model,
            adp: GatewayAdapter = adapter,
            max_out_tokens: int = eff_max_out,
            native_reas: bool = use_native_reasoning,
        ) -> CandidateRecord:
            from nlp_eval.schemas import LockedModelEntry

            assert isinstance(lm, LockedModelEntry)
            cid = f"{lm.model_id}::{task.task_instance_id}::{mode}::{sample_idx}"
            messages = build_code_messages(task)
            temp = 0.0 if mode == "greedy" else 0.7
            top_p = 1.0 if mode == "greedy" else 0.95
            req = GatewayRequest(
                model=lm,
                stage="code_gen",
                messages=messages,
                temperature=temp,
                top_p=top_p,
                max_tokens=max_out_tokens,
                max_input_tokens=config.budget.max_input_tokens_code_gen,
                reasoning_enabled=native_reas,
                sample_idx=sample_idx,
                cache_stage_tag=f"code_gen:{mode}",
            )
            async with sem:
                try:
                    resp = await adp.complete(req)
                except GatewayAPIError as exc:
                    if not _is_policy_refusal(exc):
                        raise
                    ref_reas_cfg: dict[str, object] = {"enabled": bool(native_reas)}
                    if native_reas:
                        ref_reas_cfg["mode"] = lm.reasoning_mode
                        ref_reas_cfg["effort"] = lm.reasoning_effort or "medium"
                    refusal_key = build_cache_key(
                        CacheKeyInput(
                            gateway=lm.gateway,
                            model_slug=lm.model_slug,
                            endpoint_pin=lm.endpoint_pin,
                            quantization_pin=lm.quantization_pin,
                            stage=f"code_gen:{mode}",
                            messages=messages,
                            temperature=temp,
                            top_p=top_p,
                            max_tokens=max_out_tokens,
                            reasoning_config=ref_reas_cfg,
                            sample_idx=sample_idx,
                        )
                    )
                    return CandidateRecord(
                        candidate_id=cid,
                        task_instance_id=task.task_instance_id,
                        task_id=task.task_id,
                        benchmark=task.benchmark,
                        variant=task.variant,
                        model_id=lm.model_id,
                        stage="code_gen",
                        decoding_mode=mode,
                        sample_idx=sample_idx,
                        cache_key=refusal_key,
                        raw_response=f"[POLICY_REFUSAL] {exc}",
                        extracted_code="",
                        extraction_status="empty",
                        sanitized_code="",
                        sanitizer_applied=False,
                        finish_reason="refusal",
                        completion_status="policy_refusal",
                        created_at_utc=datetime.now(UTC),
                    )
            ext = extract_and_sanitize_python(resp.content)
            comp_status = _resolve_completion_status(
                resp.finish_reason, resp.content, ext.extracted_code
            )
            return CandidateRecord(
                candidate_id=cid,
                task_instance_id=task.task_instance_id,
                task_id=task.task_id,
                benchmark=task.benchmark,
                variant=task.variant,
                model_id=lm.model_id,
                stage="code_gen",
                decoding_mode=mode,
                sample_idx=sample_idx,
                cache_key=resp.cache_key,
                raw_response=resp.content,
                extracted_code=ext.extracted_code,
                extraction_status=ext.extraction_status,
                sanitized_code=ext.sanitized_code,
                sanitizer_applied=ext.sanitizer_applied,
                finish_reason=resp.finish_reason,
                completion_status=comp_status,
                created_at_utc=datetime.now(UTC),
            )

        recs = await asyncio.gather(*(_gen_main(t, m, s) for t, m, s in jobs))
        for rec in recs:
            by_id[rec.candidate_id] = rec
        # Checkpoint after each model so partial runs are durable and resumable
        write_jsonl_atomic(cand_path, [by_id[k] for k in sorted(by_id.keys())])

    ordered = [by_id[k] for k in sorted(by_id.keys())]
    write_jsonl_atomic(cand_path, ordered)
    return ordered


async def run_generate_tests(
    config: ExperimentConfig,
    *,
    subset: Literal["pilot", "full"] = "full",
    attempts_per_task: int = 2,
    max_tests_per_task: int = 10,
    max_concurrency: int = 6,
    adapters_by_gateway: dict[str, GatewayAdapter] | None = None,
) -> tuple[list[SelectionTestRecord], int]:
    """Synthesize, AST-validate, and deduplicate Self-Generated Tests for small models."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    models_lock = read_json(run_dir / "models.lock.json", ModelsLock)
    tasks = read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    if subset == "pilot":
        tasks = select_pilot_subset(tasks)

    specs_by_id: dict[str, ModelSpec] = {m.model_id: m for m in config.models}
    adapters = _build_adapters(config, run_dir, adapters_by_gateway)

    all_tests: list[SelectionTestRecord] = []
    total_discarded = 0
    sem = asyncio.Semaphore(max(1, max_concurrency))

    for locked_model in models_lock.models:
        if locked_model.role not in ("small_primary", "small_secondary"):
            continue
        spec = specs_by_id[locked_model.model_id]
        adapter = adapters[spec.gateway]

        async def _gen_tests_for_task(
            task: SelectionTaskView,
            lm: object = locked_model,
            adp: GatewayAdapter = adapter,
        ) -> tuple[list[SelectionTestRecord], int]:
            from nlp_eval.schemas import LockedModelEntry

            assert isinstance(lm, LockedModelEntry)

            async def _one_attempt(attempt_idx: int) -> tuple[str, str]:
                messages = build_self_test_messages(task, attempt_idx=attempt_idx)
                async with sem:
                    try:
                        resp = await adp.complete(
                            GatewayRequest(
                                model=lm,
                                stage="test_gen",
                                messages=messages,
                                temperature=0.4,
                                top_p=0.95,
                                max_tokens=config.budget.max_output_tokens,
                                max_input_tokens=config.budget.max_input_tokens_code_gen,
                                reasoning_enabled=False,
                                sample_idx=attempt_idx,
                                cache_stage_tag="test_gen",
                            )
                        )
                    except GatewayAPIError as exc:
                        if not _is_policy_refusal(exc):
                            raise
                        return "", "0" * 64
                return resp.content, resp.cache_key

            attempt_results = await asyncio.gather(
                *(_one_attempt(i) for i in range(attempts_per_task))
            )
            fingerprints: set[str] = set()
            task_records: list[SelectionTestRecord] = []
            task_discarded = 0
            for content, cache_key in attempt_results:
                recs, discarded = extract_and_validate_self_tests(
                    content,
                    task=task,
                    model_id=lm.model_id,
                    cache_key=cache_key,
                    existing_fingerprints=fingerprints,
                    start_index=len(task_records),
                    max_total=max_tests_per_task,
                )
                task_records.extend(recs)
                task_discarded += discarded
            return task_records, task_discarded

        per_task = await asyncio.gather(*(_gen_tests_for_task(t) for t in tasks))
        for recs, disc in per_task:
            all_tests.extend(recs)
            total_discarded += disc

    write_jsonl_atomic(run_dir / "selection_tests.jsonl", all_tests)
    return all_tests, total_discarded
