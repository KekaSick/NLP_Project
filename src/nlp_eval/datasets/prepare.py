"""Dataset preparation orchestrator writing isolated selection and held-out manifests."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.heldout import HeldOutDatasetLoader, HeldOutTaskRecord
from nlp_eval.datasets.live_fetch import (
    fetch_bigcodebench_hard_live,
    fetch_humaneval_plus_live,
    fetch_livecodebench_live,
)
from nlp_eval.datasets.selection import (
    SelectionTaskView,
    SelectionTestAdapter,
    compute_manifest_sha256,
    load_jsonl_dicts,
)
from nlp_eval.gateways.adapter import estimate_rendered_messages_tokens
from nlp_eval.generation.prompts import build_code_messages
from nlp_eval.schemas import ContainersLock, DatasetsLock, LockedBenchmarkEntry
from nlp_eval.storage import read_jsonl, write_json_atomic, write_jsonl_atomic


def _collect_excluded_task_ids(config: ExperimentConfig) -> set[str]:
    """Collect excluded task_ids from explicit config list and prior selection manifests."""
    excluded: set[str] = {str(tid) for tid in config.benchmarks.exclude_task_ids}
    for manifest_path in config.benchmarks.exclude_manifest_paths:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Configured exclude_manifest_paths entry does not exist: {manifest_path}"
            )
        prior_views = read_jsonl(manifest_path, SelectionTaskView)
        excluded.update(v.task_id for v in prior_views)
    return excluded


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
        rendered_messages = build_code_messages(view)
        est = estimate_rendered_messages_tokens(rendered_messages)
        if est > max_input_tokens:
            violations.append(f"{view.task_instance_id} (~{est} > {max_input_tokens} tokens)")
    if violations:
        sample = ", ".join(violations[:5])
        raise ValueError(
            f"{len(violations)} task prompts exceed max_input_tokens_code_gen "
            f"({max_input_tokens}): {sample}"
        )


def _materialize_datasets(
    config: ExperimentConfig,
    he_raw: Sequence[dict[str, Any]],
    bcb_raw: Sequence[dict[str, Any]],
    lcb_raw: Sequence[dict[str, Any]],
    *,
    he_revision: str,
    bcb_revision: str,
    lcb_revision: str,
    enforce_input_cap: bool = True,
) -> PreparedDatasetsReport:
    """Stratify, isolate, validate token caps, and atomically lock all 3 benchmarks."""
    excluded_ids = _collect_excluded_task_ids(config)
    he_filtered = [r for r in he_raw if str(r["task_id"]) not in excluded_ids]
    bcb_filtered = [r for r in bcb_raw if str(r["task_id"]) not in excluded_ids]
    lcb_filtered = [r for r in lcb_raw if str(r["question_id"]) not in excluded_ids]

    sel_adapter = SelectionTestAdapter()
    he_all = sel_adapter.build_humaneval_plus(he_filtered)
    if len(he_all) < config.benchmarks.humaneval_plus_count:
        raise ValueError(
            f"HumanEval+ has only {len(he_all)} non-excluded tasks, "
            f"need {config.benchmarks.humaneval_plus_count}"
        )
    if len(he_all) > config.benchmarks.humaneval_plus_count:
        he_sel = sorted(
            random.Random(config.seed).sample(he_all, config.benchmarks.humaneval_plus_count),
            key=lambda v: v.task_id,
        )
    else:
        he_sel = he_all[: config.benchmarks.humaneval_plus_count]

    bcb_variants = tuple(config.benchmarks.bigcodebench_hard_variants)
    bcb_sel = sel_adapter.build_bigcodebench_hard_paired(
        bcb_filtered,
        paired_count=config.benchmarks.bigcodebench_hard_paired_tasks,
        variants=bcb_variants,
        seed=config.seed,
    )
    lcb_counts = config.benchmarks.effective_lcb_counts()
    lcb_sel = sel_adapter.build_livecodebench(
        lcb_filtered,
        per_difficulty=config.benchmarks.livecodebench_per_difficulty,
        difficulty_counts=dict(lcb_counts),
        seed=config.seed,
    )

    all_selection = [*he_sel, *bcb_sel, *lcb_sel]
    if enforce_input_cap:
        _check_input_token_caps(all_selection, config.budget.max_input_tokens_code_gen)

    held_loader = HeldOutDatasetLoader()
    he_held = held_loader.build_humaneval_plus(he_filtered, {v.task_id for v in he_sel})
    bcb_held = held_loader.build_bigcodebench_hard_paired(
        bcb_filtered, {v.task_id for v in bcb_sel}, variants=bcb_variants
    )
    lcb_held = held_loader.build_livecodebench(lcb_filtered, {v.task_id for v in lcb_sel})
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
                revision_or_tag=he_revision,
                task_instance_count=len(he_sel),
                visible_tests_coverage=coverage(he_sel),
                manifest_sha256=compute_manifest_sha256(he_sel),
            ),
            LockedBenchmarkEntry(
                benchmark="bigcodebench_hard",
                source_id="bigcode/bigcodebench-hard",
                revision_or_tag=bcb_revision,
                task_instance_count=len(bcb_sel),
                visible_tests_coverage=coverage(bcb_sel),
                manifest_sha256=compute_manifest_sha256(bcb_sel),
            ),
            LockedBenchmarkEntry(
                benchmark="livecodebench",
                source_id="livecodebench/code_generation_lite",
                revision_or_tag=lcb_revision,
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
    if config.docker.images:
        containers_lock = ContainersLock(
            locked_at_utc=datetime.now(UTC),
            images=dict(config.docker.images),
        )
        write_json_atomic(run_dir / "containers.lock.json", containers_lock)

    return PreparedDatasetsReport(
        datasets_lock=lock,
        lock_path=lock_path,
        selection_manifest_path=sel_path,
        heldout_manifest_path=held_path,
        total_task_instances=len(all_selection),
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
    return _materialize_datasets(
        config,
        he_raw,
        bcb_raw,
        lcb_raw,
        he_revision="fixture",
        bcb_revision="fixture",
        lcb_revision=config.benchmarks.livecodebench_release,
        enforce_input_cap=enforce_input_cap,
    )


def prepare_datasets_live(
    config: ExperimentConfig,
    *,
    cache_dir: Path = Path("data_cache"),
    enforce_input_cap: bool = True,
    http_client: httpx.Client | None = None,
) -> PreparedDatasetsReport:
    """Download pinned live benchmarks and materialize isolated manifests."""
    he_raw, he_rev = fetch_humaneval_plus_live(cache_dir, client=http_client)
    bcb_raw, bcb_rev = fetch_bigcodebench_hard_live(cache_dir, client=http_client)
    lcb_counts = config.benchmarks.effective_lcb_counts()
    excluded_ids = _collect_excluded_task_ids(config)
    lcb_raw, lcb_rev = fetch_livecodebench_live(
        cache_dir,
        release=config.benchmarks.livecodebench_release,
        per_difficulty=max(lcb_counts.values()) if lcb_counts else 0,
        difficulty_counts=dict(lcb_counts),
        exclude_task_ids=excluded_ids,
        client=http_client,
    )
    return _materialize_datasets(
        config,
        he_raw,
        bcb_raw,
        lcb_raw,
        he_revision=he_rev,
        bcb_revision=bcb_rev,
        lcb_revision=lcb_rev,
        enforce_input_cap=enforce_input_cap,
    )
