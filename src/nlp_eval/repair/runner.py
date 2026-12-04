"""Matched-budget iterative Repair Trajectory ablation driven strictly by Selection Tests.

ADR-0002 INVARIANT: Never imports final-evaluation modules or reads final evaluation tests.
"""

import asyncio
from collections.abc import Sequence
from pathlib import Path

from nlp_eval.config import ExperimentConfig, ModelSpec
from nlp_eval.datasets.selection import SelectionTaskView, estimate_tokens_conservative
from nlp_eval.gateways.adapter import (
    GatewayAdapter,
    GatewayAPIError,
    GatewayRequest,
    estimate_rendered_messages_tokens,
)
from nlp_eval.gateways.budget import AtomicBudgetLedger
from nlp_eval.gateways.cache import ResponseCache
from nlp_eval.generation.extract import extract_and_sanitize_python
from nlp_eval.generation.runner import _is_policy_refusal
from nlp_eval.sandbox.docker_runner import DockerSandboxRunner
from nlp_eval.schemas import (
    CandidateRecord,
    ContainersLock,
    ModelsLock,
    RepairCheckpoint,
    RepairRegime,
    RepairTrajectoryRecord,
    SelectionTestRecord,
)
from nlp_eval.selection.matrix import build_selection_sandbox_request, resolve_selection_image
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic

_SYSTEM_REPAIR = (
    "You are an expert Python debugging assistant. Fix the code based on the failing "
    "selection test feedback and return the complete corrected solution inside a single "
    "```python``` block."
)


def truncate_feedback(text: str, *, max_tokens: int = 400) -> tuple[str, int]:
    """Truncate failure feedback strictly to <= max_tokens (conservative 3 chars/token)."""
    max_chars = max(0, max_tokens * 3)
    if len(text) <= max_chars:
        return text, estimate_tokens_conservative(text)
    suffix = "...[truncated]"
    keep = max(0, max_chars - len(suffix))
    truncated = text[:keep] + suffix
    return truncated, min(max_tokens, estimate_tokens_conservative(truncated))


def build_repair_messages(
    task: SelectionTaskView,
    latest_code: str,
    failing_feedback: str,
    *,
    max_feedback_tokens: int = 400,
    max_input_tokens: int = 2500,
) -> tuple[list[dict[str, str]], str, int]:
    """Build fixed non-growing sliding-window repair messages respecting input token bounds."""
    feedback_excerpt, fb_tokens = truncate_feedback(
        failing_feedback, max_tokens=max_feedback_tokens
    )

    def _render(code_text: str) -> list[dict[str, str]]:
        user_content = (
            f"Problem specification:\n{task.prompt}\n\n"
            f"Current candidate solution:\n```python\n{code_text}\n```\n\n"
            f"Failing selection test feedback:\n{feedback_excerpt}\n\n"
            "Provide the corrected complete Python solution."
        )
        return [
            {"role": "system", "content": _SYSTEM_REPAIR},
            {"role": "user", "content": user_content},
        ]

    code_clipped = latest_code
    messages = _render(code_clipped)
    if estimate_rendered_messages_tokens(messages) > max_input_tokens:
        # Binary-search character budget so rendered messages strictly obey adapter input cap
        lo, hi = 0, len(latest_code)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand_code = latest_code[:mid] + ("\n# ...[truncated]" if mid < len(latest_code) else "")
            if estimate_rendered_messages_tokens(_render(cand_code)) <= max_input_tokens:
                best = cand_code
                lo = mid + 1
            else:
                hi = mid - 1
        code_clipped = best
        messages = _render(code_clipped)
    return messages, feedback_excerpt, fb_tokens


def _evaluate_candidate_on_selection_tests(
    code: str,
    candidate_stub: CandidateRecord,
    tests: Sequence[SelectionTestRecord],
    task: SelectionTaskView,
    *,
    runner: DockerSandboxRunner,
    image_ref: str,
    config: ExperimentConfig,
) -> tuple[bool, int, int, str | None]:
    """Run candidate on ALL regime selection tests; return (all_ok, pass_cnt, total, feedback)."""
    cand_for_exec = candidate_stub.model_copy(update={"sanitized_code": code})
    total = len(tests)
    reqs = [
        build_selection_sandbox_request(
            cand_for_exec,
            test,
            task,
            image_ref=image_ref,
            config=config,
        )
        for test in tests
    ]
    results = (
        runner.execute_batch(reqs, stop_on_fail=False)
        if hasattr(runner, "execute_batch")
        else [runner.execute(r) for r in reqs]
    )
    passed_count = 0
    first_failure_detail: str | None = None

    for test, res in zip(tests, results, strict=True):
        if res.status == "infra_error":
            raise RuntimeError(
                f"Infrastructure failure during selection test {test.test_id}: "
                f"{res.exception_type}: {res.stderr_tail[:300]}"
            )
        if res.status == "pass":
            passed_count += 1
        elif first_failure_detail is None:
            exp_line = (
                f"\nExpected output: {test.expected_output[:200]}"
                if test.expected_output is not None
                else ""
            )
            first_failure_detail = (
                f"First failing test {test.test_id} (status={res.status}, "
                f"exception={res.exception_type}):\n"
                f"Input/Assert: {test.code_or_input[:300]}"
                f"{exp_line}\n"
                f"Details: {res.stderr_tail}"
            )

    if passed_count == total:
        return True, passed_count, total, None
    fb = (
        f"Selection tests summary: {passed_count}/{total} passed.\n"
        f"{first_failure_detail or ''}"
    )
    return False, passed_count, total, fb


async def run_repair(
    config: ExperimentConfig,
    *,
    max_turns: int = 4,
    regimes: Sequence[RepairRegime] = ("self_generated", "native_visible"),
    sandbox_runner: DockerSandboxRunner | None = None,
    image_ref: str | None = None,
    adapters_by_gateway: dict[str, GatewayAdapter] | None = None,
    max_concurrency: int | None = None,
) -> list[RepairTrajectoryRecord]:
    """Run matched-budget sequential Repair Trajectories driven strictly by Selection Tests."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    models_lock = read_json(run_dir / "models.lock.json", ModelsLock)
    tasks_by_id = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    sel_tests_path = run_dir / "selection_tests.jsonl"
    self_tests = (
        read_jsonl(sel_tests_path, SelectionTestRecord) if sel_tests_path.exists() else []
    )

    containers_lock = (
        None
        if image_ref is not None
        else read_json(run_dir / "containers.lock.json", ContainersLock)
    )

    runner = sandbox_runner or DockerSandboxRunner()
    if adapters_by_gateway is not None:
        adapters = dict(adapters_by_gateway)
    else:
        cache = ResponseCache(run_dir / "cache.sqlite3")
        ledger = AtomicBudgetLedger(
            hard_cap_usd=config.budget.hard_cap_usd,
            ledger_path=run_dir / "cost_ledger.jsonl",
            prior_ledger_paths=config.budget.prior_spend_ledger_paths,
        )
        adapters = {
            gw_name: GatewayAdapter(
                gw_cfg,
                cache=cache,
                budget_ledger=ledger,
                max_retries=config.budget.max_retries,
            )
            for gw_name, gw_cfg in config.gateways.items()
        }

    specs_by_id: dict[str, ModelSpec] = {m.model_id: m for m in config.models}
    greedy_by_key: dict[tuple[str, str], CandidateRecord] = {
        (c.model_id, c.task_instance_id): c
        for c in candidates
        if c.stage == "code_gen" and c.decoding_mode == "greedy"
    }
    self_by_key: dict[tuple[str, str], list[SelectionTestRecord]] = {}
    for st in self_tests:
        if st.ast_valid and st.model_id is not None:
            self_by_key.setdefault((st.model_id, st.task_instance_id), []).append(st)

    eff_conc = (
        max_concurrency
        if max_concurrency is not None
        else (1 if sandbox_runner is not None else 6)
    )
    sem = asyncio.Semaphore(max(1, eff_conc))
    out_path = run_dir / "repair_trajectories.jsonl"
    trajectories: list[RepairTrajectoryRecord] = []

    for locked_model in models_lock.models:
        spec = specs_by_id[locked_model.model_id]
        run_for_model = (
            bool(spec.enable_repair_ablation)
            if "enable_repair_ablation" in spec.model_fields_set
            else bool(locked_model.enable_repair_ablation or spec.repair_ablation_enabled())
        )
        if not run_for_model:
            continue
        adapter = adapters[spec.gateway]

        traj_jobs: list[
            tuple[
                str,
                SelectionTaskView,
                CandidateRecord,
                str,
                RepairRegime,
                list[SelectionTestRecord],
            ]
        ] = []
        for task_instance_id, task in sorted(tasks_by_id.items()):
            greedy = greedy_by_key.get((locked_model.model_id, task_instance_id))
            if greedy is None:
                continue
            task_image = resolve_selection_image(task.benchmark, containers_lock, image_ref)
            for regime in regimes:
                tests = (
                    [t for t in task.native_visible_tests if t.ast_valid]
                    if regime == "native_visible"
                    else self_by_key.get((locked_model.model_id, task_instance_id), [])
                )
                if not tests:
                    continue
                traj_jobs.append((task_instance_id, task, greedy, task_image, regime, tests))

        async def _run_one_trajectory(
            job: tuple[
                str,
                SelectionTaskView,
                CandidateRecord,
                str,
                RepairRegime,
                list[SelectionTestRecord],
            ],
            lm: object = locked_model,
            adp: GatewayAdapter = adapter,
        ) -> RepairTrajectoryRecord:
            from nlp_eval.schemas import LockedModelEntry

            assert isinstance(lm, LockedModelEntry)
            task_instance_id, task, greedy, task_image, regime, tests = job
            traj_id = f"{lm.model_id}::{task_instance_id}::repair::{regime}"
            checkpoints: list[RepairCheckpoint] = []
            current_code = greedy.sanitized_code

            async def _eval_code(code_str: str) -> tuple[bool, int, int, str | None]:
                if eff_conc <= 1:
                    return _evaluate_candidate_on_selection_tests(
                        code_str,
                        greedy,
                        tests,
                        task,
                        runner=runner,
                        image_ref=task_image,
                        config=config,
                    )
                return await asyncio.to_thread(
                    _evaluate_candidate_on_selection_tests,
                    code_str,
                    greedy,
                    tests,
                    task,
                    runner=runner,
                    image_ref=task_image,
                    config=config,
                )

            async with sem:
                passed, pass_cnt, tot_cnt, feedback = await _eval_code(current_code)
                fb_excerpt_0, fb_tok_0 = (
                    truncate_feedback(
                        feedback, max_tokens=config.budget.max_repair_feedback_tokens
                    )
                    if feedback is not None
                    else (None, 0)
                )
                checkpoints.append(
                    RepairCheckpoint(
                        turn=0,
                        candidate_id=greedy.candidate_id,
                        code=current_code,
                        cache_key=greedy.cache_key,
                        selection_passed=passed,
                        selection_pass_count=pass_cnt,
                        selection_total_count=tot_cnt,
                        selection_pass_rate=(pass_cnt / tot_cnt) if tot_cnt else 0.0,
                        feedback_excerpt=fb_excerpt_0,
                        feedback_tokens=fb_tok_0,
                    )
                )

                stopped_early = passed
                stop_turn = 0

                if not passed:
                    for turn in range(1, max_turns + 1):
                        assert feedback is not None
                        messages, _, _ = build_repair_messages(
                            task,
                            current_code,
                            feedback,
                            max_feedback_tokens=config.budget.max_repair_feedback_tokens,
                            max_input_tokens=config.budget.max_input_tokens_repair,
                        )
                        try:
                            resp = await adp.complete(
                                GatewayRequest(
                                    model=lm,
                                    stage="repair",
                                    messages=messages,
                                    temperature=0.2,
                                    top_p=0.95,
                                    max_tokens=config.budget.max_output_tokens,
                                    max_input_tokens=config.budget.max_input_tokens_repair,
                                    reasoning_enabled=False,
                                    sample_idx=turn,
                                    cache_stage_tag=f"repair:{regime}:turn{turn}",
                                )
                            )
                        except GatewayAPIError as exc:
                            if not _is_policy_refusal(exc):
                                raise
                            break
                        ext = extract_and_sanitize_python(resp.content)
                        current_code = ext.sanitized_code
                        passed, pass_cnt, tot_cnt, feedback = await _eval_code(current_code)
                        fb_ex, fb_tok = (
                            truncate_feedback(
                                feedback, max_tokens=config.budget.max_repair_feedback_tokens
                            )
                            if feedback is not None
                            else (None, 0)
                        )
                        checkpoints.append(
                            RepairCheckpoint(
                                turn=turn,
                                candidate_id=f"{traj_id}::turn{turn}",
                                code=current_code,
                                cache_key=resp.cache_key,
                                selection_passed=passed,
                                selection_pass_count=pass_cnt,
                                selection_total_count=tot_cnt,
                                selection_pass_rate=(pass_cnt / tot_cnt) if tot_cnt else 0.0,
                                feedback_excerpt=fb_ex,
                                feedback_tokens=fb_tok,
                            )
                        )
                        stop_turn = turn
                        if passed:
                            stopped_early = True
                            break

            return RepairTrajectoryRecord(
                trajectory_id=traj_id,
                task_instance_id=task_instance_id,
                task_id=task.task_id,
                model_id=lm.model_id,
                selection_regime=regime,
                stopped_early=stopped_early,
                stop_turn=stop_turn,
                checkpoints=checkpoints,
            )

        if eff_conc <= 1:
            model_trajs = [await _run_one_trajectory(j) for j in traj_jobs]
        else:
            model_trajs = list(await asyncio.gather(*(_run_one_trajectory(j) for j in traj_jobs)))
        trajectories.extend(model_trajs)
        write_jsonl_atomic(out_path, trajectories)

    write_jsonl_atomic(out_path, trajectories)
    return trajectories
