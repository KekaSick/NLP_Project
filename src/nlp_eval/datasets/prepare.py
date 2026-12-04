"""Dataset preparation orchestrator writing isolated selection and held-out manifests."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.heldout import HeldOutDatasetLoader, HeldOutTaskRecord
from nlp_eval.datasets.selection import (
    SelectionTaskView,
    SelectionTestAdapter,
    compute_manifest_sha256,
    estimate_tokens_conservative,
    load_jsonl_dicts,
)
from nlp_eval.schemas import DatasetsLock, LockedBenchmarkEntry
from nlp_eval.storage import write_json_atomic, write_jsonl_atomic


@dataclass(frozen=True)
class PreparedDatasetsReport:
    datasets_lock: DatasetsLock
    lock_path: Path
    selection_manifest_path: Path
    heldout_manifest_path: Path
    total_task_instances: int


def _check_input_token_caps(
    views: list[SelectionTaskView],
    max_input_tokens: int,
) -> None:
    violations: list[str] = []
    for view in views:
        est = estimate_tokens_conservative(view.prompt)
        if est > max_input_tokens:
            violations.append(f"{view.task_instance_id} (~{est} > {max_input_tokens} tokens)")
    if violations:
        sample = ", ".join(violations[:5])
        raise ValueError(
            f"{len(violations)} task prompts exceed max_input_tokens_code_gen "
            f"({max_input_tokens}): {sample}"
        )


def prepare_datasets_from_fixtures(
    config: ExperimentConfig,
    fixtures_dir: Path,
    *,
    enforce_input_cap: bool = True,
) -> PreparedDatasetsReport:
    """Materialize isolated selection and held-out manifests from local JSONL fixtures."""
    he_raw = load_jsonl_dicts(fixtures_dir / "humaneval_plus.jsonl")
    bcb_raw = load_jsonl_dicts(fixtures_dir / "bigcodebench_hard.jsonl")
    lcb_raw = load_jsonl_dicts(fixtures_dir / "livecodebench.jsonl")

    sel_adapter = SelectionTestAdapter()
    he_sel = sel_adapter.build_humaneval_plus(he_raw)
    bcb_sel = sel_adapter.build_bigcodebench_hard_paired(
        bcb_raw,
        paired_count=config.benchmarks.bigcodebench_hard_paired_tasks,
        seed=config.seed,
    )
    lcb_sel = sel_adapter.build_livecodebench(
        lcb_raw,
        per_difficulty=config.benchmarks.livecodebench_per_difficulty,
        seed=config.seed,
    )

    all_selection = [*he_sel, *bcb_sel, *lcb_sel]
    if enforce_input_cap:
        _check_input_token_caps(all_selection, config.budget.max_input_tokens_code_gen)

    held_loader = HeldOutDatasetLoader()
    he_held = held_loader.build_humaneval_plus(he_raw, {v.task_id for v in he_sel})
    bcb_held = held_loader.build_bigcodebench_hard_paired(bcb_raw, {v.task_id for v in bcb_sel})
    lcb_held = held_loader.build_livecodebench(lcb_raw, {v.task_id for v in lcb_sel})
    all_heldout: list[HeldOutTaskRecord] = [*he_held, *bcb_held, *lcb_held]

    def coverage(views: list[SelectionTaskView]) -> float:
        return sum(1 for v in views if v.visible_tests_count > 0) / len(views) if views else 0.0

    lock = DatasetsLock(
        locked_at_utc=datetime.now(UTC),
        seed=config.seed,
        benchmarks=[
            LockedBenchmarkEntry(
                benchmark="humaneval_plus",
                source_id="evalplus/humanevalplus",
                revision_or_tag="fixture",
                task_instance_count=len(he_sel),
                visible_tests_coverage=coverage(he_sel),
                manifest_sha256=compute_manifest_sha256(he_sel),
            ),
            LockedBenchmarkEntry(
                benchmark="bigcodebench_hard",
                source_id="bigcode/bigcodebench-hard",
                revision_or_tag="fixture",
                task_instance_count=len(bcb_sel),
                visible_tests_coverage=coverage(bcb_sel),
                manifest_sha256=compute_manifest_sha256(bcb_sel),
            ),
            LockedBenchmarkEntry(
                benchmark="livecodebench",
                source_id="livecodebench/code_generation_lite",
                revision_or_tag=config.benchmarks.livecodebench_release,
                task_instance_count=len(lcb_sel),
                visible_tests_coverage=coverage(lcb_sel),
                manifest_sha256=compute_manifest_sha256(lcb_sel),
            ),
        ],
    )

    run_dir = Path(config.runs_dir) / config.experiment_id
    lock_path = run_dir / "datasets.lock.json"
    sel_path = run_dir / "selection_tasks.jsonl"
    held_path = run_dir / "heldout_tasks.jsonl"

    write_jsonl_atomic(sel_path, all_selection)
    write_jsonl_atomic(held_path, all_heldout)
    write_json_atomic(lock_path, lock)

    return PreparedDatasetsReport(
        datasets_lock=lock,
        lock_path=lock_path,
        selection_manifest_path=sel_path,
        heldout_manifest_path=held_path,
        total_task_instances=len(all_selection),
    )
