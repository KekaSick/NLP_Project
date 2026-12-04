"""Candidate Pool generation (`generate`) and Self-Generated Tests (`generate-tests`).

ADR-0002 INVARIANT: Operates strictly on SelectionTaskView; never imports held-out data.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from nlp_eval.config import ExperimentConfig, ModelSpec
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.gateways.adapter import GatewayAdapter, GatewayRequest
from nlp_eval.gateways.budget import AtomicBudgetLedger
from nlp_eval.gateways.cache import ResponseCache
from nlp_eval.generation.extract import (
    extract_and_sanitize_python,
    extract_and_validate_self_tests,
)
from nlp_eval.generation.prompts import build_code_messages, build_self_test_messages
from nlp_eval.schemas import CandidateRecord, ModelsLock, SelectionTestRecord
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic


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

    for locked_model in models_lock.models:
        spec = specs_by_id[locked_model.model_id]
        adapter = adapters[spec.gateway]
        is_small = locked_model.role in ("small_primary", "small_secondary")

        if ablation == "thinking":
            if not spec.enable_thinking_ablation:
                continue
            target_tasks = [t for t in tasks if t.benchmark == "livecodebench"]
            for task in target_tasks:
                cid = f"{locked_model.model_id}::{task.task_instance_id}::thinking::0"
                messages = build_code_messages(task)
                resp = await adapter.complete(
                    GatewayRequest(
                        model=locked_model,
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
                ext = extract_and_sanitize_python(resp.content)
                by_id[cid] = CandidateRecord(
                    candidate_id=cid,
                    task_instance_id=task.task_instance_id,
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    variant=task.variant,
                    model_id=locked_model.model_id,
                    stage="thinking_ablation",
                    decoding_mode="thinking",
                    sample_idx=0,
                    cache_key=resp.cache_key,
                    raw_response=resp.content,
                    extracted_code=ext.extracted_code,
                    extraction_status=ext.extraction_status,
                    sanitized_code=ext.sanitized_code,
                    sanitizer_applied=ext.sanitizer_applied,
                    created_at_utc=datetime.now(UTC),
                )
            continue

        # Main non-thinking comparison
        for task in tasks:
            messages = build_code_messages(task)
            # Greedy N=1 for every model (both small and large baselines)
            greedy_cid = f"{locked_model.model_id}::{task.task_instance_id}::greedy::0"
            greedy_resp = await adapter.complete(
                GatewayRequest(
                    model=locked_model,
                    stage="code_gen",
                    messages=messages,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=config.budget.max_output_tokens,
                    max_input_tokens=config.budget.max_input_tokens_code_gen,
                    reasoning_enabled=False,
                    sample_idx=0,
                    cache_stage_tag="code_gen:greedy",
                )
            )
            g_ext = extract_and_sanitize_python(greedy_resp.content)
            by_id[greedy_cid] = CandidateRecord(
                candidate_id=greedy_cid,
                task_instance_id=task.task_instance_id,
                task_id=task.task_id,
                benchmark=task.benchmark,
                variant=task.variant,
                model_id=locked_model.model_id,
                stage="code_gen",
                decoding_mode="greedy",
                sample_idx=0,
                cache_key=greedy_resp.cache_key,
                raw_response=greedy_resp.content,
                extracted_code=g_ext.extracted_code,
                extraction_status=g_ext.extraction_status,
                sanitized_code=g_ext.sanitized_code,
                sanitizer_applied=g_ext.sanitizer_applied,
                created_at_utc=datetime.now(UTC),
            )

            if not is_small:
                continue

            # Sampled N=16 Candidate Pool for small models
            for sample_idx in range(pool_size):
                sampled_cid = (
                    f"{locked_model.model_id}::{task.task_instance_id}::sampled::{sample_idx}"
                )
                s_resp = await adapter.complete(
                    GatewayRequest(
                        model=locked_model,
                        stage="code_gen",
                        messages=messages,
                        temperature=0.7,
                        top_p=0.95,
                        max_tokens=config.budget.max_output_tokens,
                        max_input_tokens=config.budget.max_input_tokens_code_gen,
                        reasoning_enabled=False,
                        sample_idx=sample_idx,
                        cache_stage_tag="code_gen:sampled",
                    )
                )
                s_ext = extract_and_sanitize_python(s_resp.content)
                by_id[sampled_cid] = CandidateRecord(
                    candidate_id=sampled_cid,
                    task_instance_id=task.task_instance_id,
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    variant=task.variant,
                    model_id=locked_model.model_id,
                    stage="code_gen",
                    decoding_mode="sampled",
                    sample_idx=sample_idx,
                    cache_key=s_resp.cache_key,
                    raw_response=s_resp.content,
                    extracted_code=s_ext.extracted_code,
                    extraction_status=s_ext.extraction_status,
                    sanitized_code=s_ext.sanitized_code,
                    sanitizer_applied=s_ext.sanitizer_applied,
                    created_at_utc=datetime.now(UTC),
                )

    ordered = [by_id[k] for k in sorted(by_id.keys())]
    write_jsonl_atomic(cand_path, ordered)
    return ordered


async def run_generate_tests(
    config: ExperimentConfig,
    *,
    subset: Literal["pilot", "full"] = "full",
    attempts_per_task: int = 2,
    max_tests_per_task: int = 10,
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

    for locked_model in models_lock.models:
        if locked_model.role not in ("small_primary", "small_secondary"):
            continue
        spec = specs_by_id[locked_model.model_id]
        adapter = adapters[spec.gateway]
        for task in tasks:
            fingerprints: set[str] = set()
            task_records: list[SelectionTestRecord] = []
            for attempt_idx in range(attempts_per_task):
                messages = build_self_test_messages(task, attempt_idx=attempt_idx)
                resp = await adapter.complete(
                    GatewayRequest(
                        model=locked_model,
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
                recs, discarded = extract_and_validate_self_tests(
                    resp.content,
                    task=task,
                    model_id=locked_model.model_id,
                    cache_key=resp.cache_key,
                    existing_fingerprints=fingerprints,
                    start_index=len(task_records),
                    max_total=max_tests_per_task,
                )
                task_records.extend(recs)
                total_discarded += discarded
            all_tests.extend(task_records)

    write_jsonl_atomic(run_dir / "selection_tests.jsonl", all_tests)
    return all_tests, total_discarded
