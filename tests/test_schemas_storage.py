"""Round-trip, validation, and atomic persistence tests for canonical schemas."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nlp_eval.schemas import (
    CandidateRecord,
    ContainersLock,
    CostRecord,
    DatasetsLock,
    ExecutionMatrixRecord,
    HeldOutResultRecord,
    LockedBenchmarkEntry,
    LockedModelEntry,
    ModelsLock,
    RepairCheckpoint,
    RepairTrajectoryRecord,
    SandboxResult,
    SelectionDecisionRecord,
    SelectionTestRecord,
)
from nlp_eval.storage import (
    append_jsonl,
    read_json,
    read_jsonl,
    write_json_atomic,
    write_jsonl_atomic,
)

NOW = datetime(2026, 12, 4, 15, 0, 0, tzinfo=UTC)
HEX64 = "a" * 64
HEX64_B = "b" * 64


def test_lock_files_round_trip_via_atomic_json(tmp_path: Path) -> None:
    models_lock = ModelsLock(
        locked_at_utc=NOW,
        models=[
            LockedModelEntry(
                model_id="qwen3-8b",
                role="small_primary",
                gateway="openrouter",
                model_slug="qwen/qwen3-8b",
                endpoint_pin="deepinfra/fp8",
                quantization_pin="fp8",
                allow_fallbacks=False,
                require_parameters=True,
                total_params=8_200_000_000,
                non_embedding_active_params=6_950_000_000,
                input_usd_per_1m=0.12,
                output_usd_per_1m=0.46,
                thinking_compliance="verified",
            ),
            LockedModelEntry(
                model_id="frontier",
                role="large_frontier",
                gateway="opencode",
                model_slug="opencode/claude-sonnet-4.5",
                input_usd_per_1m=3.0,
                output_usd_per_1m=15.0,
                thinking_compliance="verified",
            ),
        ],
    )
    datasets_lock = DatasetsLock(
        locked_at_utc=NOW,
        seed=2026,
        benchmarks=[
            LockedBenchmarkEntry(
                benchmark="humaneval_plus",
                source_id="evalplus/humanevalplus",
                revision_or_tag="v0.1.10",
                task_instance_count=164,
                visible_tests_coverage=0.95,
                manifest_sha256=HEX64,
            )
        ],
    )
    containers_lock = ContainersLock(
        locked_at_utc=NOW,
        images={
            "evalplus": f"ganler/evalplus@sha256:{HEX64}",
            "bigcodebench": f"bigcodebench/bigcodebench-evaluate@sha256:{HEX64_B}",
        },
    )

    m_path = tmp_path / "models.lock.json"
    d_path = tmp_path / "datasets.lock.json"
    c_path = tmp_path / "containers.lock.json"

    write_json_atomic(m_path, models_lock)
    write_json_atomic(d_path, datasets_lock)
    write_json_atomic(c_path, containers_lock)

    assert read_json(m_path, ModelsLock) == models_lock
    assert read_json(d_path, DatasetsLock) == datasets_lock
    assert read_json(c_path, ContainersLock) == containers_lock


def test_lock_files_reject_unpinned_openrouter_or_container_latest() -> None:
    with pytest.raises(ValidationError):
        LockedModelEntry(
            model_id="qwen3-8b",
            role="small_primary",
            gateway="openrouter",
            model_slug="qwen/qwen3-8b",
            endpoint_pin=None,
            quantization_pin="fp8",
            allow_fallbacks=False,
            require_parameters=True,
            input_usd_per_1m=0.12,
            output_usd_per_1m=0.46,
            thinking_compliance="verified",
        )

    with pytest.raises(ValidationError):
        ContainersLock(
            locked_at_utc=NOW,
            images={"evalplus": "ganler/evalplus:latest"},
        )


def test_all_stage_jsonl_artifacts_round_trip(tmp_path: Path) -> None:
    sandbox_pass = SandboxResult(
        status="pass",
        exception_type=None,
        stderr_tail="",
        normalized_output="42",
        duration_ms=18,
        container_exit_code=0,
    )
    sandbox_infra = SandboxResult(
        status="infra_error",
        exception_type="DockerDaemonError",
        stderr_tail="cannot connect to daemon",
        normalized_output=None,
        duration_ms=5,
        container_exit_code=125,
    )

    candidate = CandidateRecord(
        candidate_id="cand-1",
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        benchmark="humaneval_plus",
        variant="default",
        model_id="qwen3-8b",
        stage="code_gen",
        decoding_mode="sampled",
        sample_idx=0,
        cache_key=HEX64,
        raw_response="```python\ndef f(): return 42\n```",
        extracted_code="def f(): return 42",
        extraction_status="fenced",
        sanitized_code="def f(): return 42",
        sanitizer_applied=False,
        created_at_utc=NOW,
    )
    sel_test = SelectionTestRecord(
        test_id="test-1",
        task_instance_id="humaneval_plus:HumanEval/0:default",
        source="self_generated",
        model_id="qwen3-8b",
        test_kind="assert",
        code_or_input="assert f() == 42",
        expected_output=None,
        ast_valid=True,
        parse_status="ok",
        cache_key=HEX64_B,
    )
    matrix_row = ExecutionMatrixRecord(
        task_instance_id="humaneval_plus:HumanEval/0:default",
        model_id="qwen3-8b",
        candidate_id="cand-1",
        sample_idx=0,
        test_id="test-1",
        test_source="self_generated",
        result=sandbox_pass,
    )
    repair = RepairTrajectoryRecord(
        trajectory_id="rep-1",
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        model_id="qwen3-8b",
        selection_regime="self_generated",
        stopped_early=True,
        stop_turn=1,
        checkpoints=[
            RepairCheckpoint(
                turn=0,
                candidate_id="cand-greedy",
                code="def f(): return 0",
                cache_key=HEX64,
                selection_passed=False,
                feedback_excerpt="AssertionError: 0 != 42",
                feedback_tokens=12,
            ),
            RepairCheckpoint(
                turn=1,
                candidate_id="cand-rep-1",
                code="def f(): return 42",
                cache_key=HEX64_B,
                selection_passed=True,
                feedback_excerpt=None,
                feedback_tokens=0,
            ),
        ],
    )
    decision = SelectionDecisionRecord(
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        model_id="qwen3-8b",
        selection_regime="self_generated",
        policy="codet_sqrt",
        budget_n=4,
        subsample_id=0,
        subsample_indices=[0, 2, 5, 9],
        selected_candidate_id="cand-1",
        tied_candidate_ids=["cand-1"],
        selection_applicable=True,
        fallback_reason="none",
        selected_in_modal_cluster=True,
    )
    heldout = HeldOutResultRecord(
        target_kind="repair_checkpoint",
        target_id="cand-rep-1",
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        benchmark="humaneval_plus",
        model_id="qwen3-8b",
        repair_turn=1,
        base_passed=True,
        plus_passed=True,
        passed=True,
        result=sandbox_pass,
        image_digest=f"ganler/evalplus@sha256:{HEX64}",
    )
    cost = CostRecord(
        request_id="req-1",
        cache_key=HEX64,
        model_id="qwen3-8b",
        gateway="openrouter",
        stage="code_gen",
        prompt_tokens=600,
        completion_tokens=400,
        reasoning_tokens=0,
        snapshot_usd=0.000256,
        gateway_reported_usd=0.00026,
        estimated_flops=2.0 * 6_950_000_000 * 1000,
        latency_ms=850,
        timestamp_utc=NOW,
    )

    pairs = [
        ("candidates.jsonl", candidate, CandidateRecord),
        ("selection_tests.jsonl", sel_test, SelectionTestRecord),
        ("execution_matrix.jsonl", matrix_row, ExecutionMatrixRecord),
        ("repair_trajectories.jsonl", repair, RepairTrajectoryRecord),
        ("selection_decisions.jsonl", decision, SelectionDecisionRecord),
        ("heldout_results.jsonl", heldout, HeldOutResultRecord),
        ("cost_ledger.jsonl", cost, CostRecord),
    ]

    for filename, rec, cls in pairs:
        out = tmp_path / filename
        write_jsonl_atomic(out, [rec])
        loaded = read_jsonl(out, cls)
        assert loaded == [rec]

    # Verify append_jsonl appends cleanly and preserves prior lines
    cost_path = tmp_path / "cost_ledger.jsonl"
    append_jsonl(cost_path, cost.model_copy(update={"request_id": "req-2"}))
    loaded_costs = read_jsonl(cost_path, CostRecord)
    assert [c.request_id for c in loaded_costs] == ["req-1", "req-2"]
    assert sandbox_infra.status == "infra_error"


def test_stage_schemas_reject_malformed_or_inconsistent_records(tmp_path: Path) -> None:
    # Unknown extra field forbidden
    with pytest.raises(ValidationError):
        SandboxResult(
            status="pass",
            duration_ms=10,
            container_exit_code=0,
            unexpected_field=True,  # type: ignore[call-arg]
        )

    # Subsample indices length mismatch with budget_n
    with pytest.raises(ValidationError):
        SelectionDecisionRecord(
            task_instance_id="t1",
            task_id="t1",
            model_id="qwen3-8b",
            selection_regime="combined",
            policy="pass_count_first",
            budget_n=4,
            subsample_id=0,
            subsample_indices=[0, 1],
            selected_candidate_id="c0",
            tied_candidate_ids=["c0"],
            selection_applicable=True,
        )

    # Duplicate subsample_indices rejected (sampling without replacement)
    with pytest.raises(ValidationError):
        SelectionDecisionRecord(
            task_instance_id="t1",
            task_id="t1",
            model_id="qwen3-8b",
            selection_regime="combined",
            policy="pass_count_first",
            budget_n=2,
            subsample_id=0,
            subsample_indices=[1, 1],
            selected_candidate_id="c1",
            tied_candidate_ids=["c1"],
            selection_applicable=True,
        )

    # selection_applicable=False requires non-'none' fallback_reason
    with pytest.raises(ValidationError):
        SelectionDecisionRecord(
            task_instance_id="t1",
            task_id="t1",
            model_id="qwen3-8b",
            selection_regime="native_visible",
            policy="pass_count_first",
            budget_n=1,
            subsample_id=0,
            subsample_indices=[0],
            selected_candidate_id="c0",
            tied_candidate_ids=["c0"],
            selection_applicable=False,
            fallback_reason="none",
        )

    # Non-contiguous repair checkpoint turns rejected
    with pytest.raises(ValidationError):
        RepairTrajectoryRecord(
            trajectory_id="rep-bad",
            task_instance_id="t1",
            task_id="t1",
            model_id="qwen3-8b",
            selection_regime="self_generated",
            stopped_early=False,
            stop_turn=2,
            checkpoints=[
                RepairCheckpoint(
                    turn=0, candidate_id="c0", code="x=1", cache_key=HEX64, selection_passed=False
                ),
                RepairCheckpoint(
                    turn=2, candidate_id="c2", code="x=2", cache_key=HEX64_B, selection_passed=False
                ),
            ],
        )

    # Corrupted JSONL line raises clear ValueError with line number
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"not_valid": 123}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        read_jsonl(bad_jsonl, CostRecord)
