"""Tests for Ticket #9: HumanEval+ base/plus, BigCodeBench, LCB, repair checkpoints, resume."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from nlp_eval.config import ExperimentConfig, GatewayConfig, ModelSpec
from nlp_eval.datasets.heldout import HeldOutTaskRecord
from nlp_eval.evaluation import run_heldout_evaluation
from nlp_eval.sandbox.docker_runner import CONTAINER_BOOTSTRAP_SCRIPT, DockerSandboxRunner
from nlp_eval.schemas import (
    CandidateRecord,
    RepairCheckpoint,
    RepairTrajectoryRecord,
    SandboxResult,
)
from nlp_eval.storage import write_jsonl_atomic

HEX64 = "a" * 64
IMG_PIN = f"python@sha256:{HEX64}"


def _local_bootstrap_runner(call_counter: list[int]) -> DockerSandboxRunner:
    def _run(
        cmd: list[str],
        *,
        input: str,  # noqa: A002
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        call_counter.append(1)
        return subprocess.run(
            [sys.executable, "-c", CONTAINER_BOOTSTRAP_SCRIPT],
            input=input,
            capture_output=capture_output,
            text=text,
            timeout=timeout,
        )

    return DockerSandboxRunner(subprocess_run=_run)


def test_heldout_eval_covers_all_benchmarks_repair_checkpoints_and_idempotent_resume(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    exp_id = "exp-held"
    run_dir = runs_dir / exp_id
    now = datetime.now(UTC)

    cfg = ExperimentConfig(
        experiment_id=exp_id,
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="OC"
            )
        },
        models=[
            ModelSpec(
                model_id="qwen3-8b",
                role="small_primary",
                gateway="opencode",
                model_slug="opencode/qwen3-8b",
            )
        ],
    )

    held_tasks = [
        # 1. HumanEval+: candidate handles positive ints (base) but fails negative edge case (plus)
        HeldOutTaskRecord(
            task_instance_id="humaneval_plus:HumanEval/0:default",
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            variant="default",
            entry_point="abs_double",
            starter_code="def abs_double(x):",
            execution_mode="python_test",
            humaneval_base_input=[[2], [5]],
            humaneval_plus_input=[[-3]],
            humaneval_canonical_solution="    return abs(x) * 2\n",
        ),
        # 2. BigCodeBench-Hard: unittest.TestCase
        HeldOutTaskRecord(
            task_instance_id="bigcodebench_hard:BCB/1:instruct",
            task_id="BCB/1",
            benchmark="bigcodebench_hard",
            variant="instruct",
            entry_point="task_func",
            execution_mode="python_test",
            bigcodebench_unittest=(
                "class TestCase(unittest.TestCase):\n"
                "    def test_sum(self):\n"
                "        self.assertEqual(task_func([1, 2, 3]), 6)\n"
            ),
        ),
        # 3. LiveCodeBench functional
        HeldOutTaskRecord(
            task_instance_id="livecodebench:lcb_fn:default",
            task_id="lcb_fn",
            benchmark="livecodebench",
            variant="default",
            entry_point="solve",
            starter_code="class Solution:\n    def solve(self, x):\n",
            execution_mode="python_test",
            livecodebench_private_tests=[{"input": "5", "output": "25"}],
        ),
        # 4. LiveCodeBench stdin/stdout
        HeldOutTaskRecord(
            task_instance_id="livecodebench:lcb_io:default",
            task_id="lcb_io",
            benchmark="livecodebench",
            variant="default",
            execution_mode="stdin_stdout",
            livecodebench_private_tests=[{"input": "7\n", "output": "14\n"}],
        ),
    ]
    write_jsonl_atomic(run_dir / "heldout_tasks.jsonl", held_tasks)

    candidates = [
        CandidateRecord(
            candidate_id="c-he-edgefail",
            task_instance_id="humaneval_plus:HumanEval/0:default",
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            variant="default",
            model_id="qwen3-8b",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key=HEX64,
            raw_response="",
            extracted_code="def abs_double(x): return x * 2",
            extraction_status="fenced",
            sanitized_code="def abs_double(x): return x * 2",
            created_at_utc=now,
        ),
        CandidateRecord(
            candidate_id="c-bcb-pass",
            task_instance_id="bigcodebench_hard:BCB/1:instruct",
            task_id="BCB/1",
            benchmark="bigcodebench_hard",
            variant="instruct",
            model_id="qwen3-8b",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key=HEX64,
            raw_response="",
            extracted_code="def task_func(xs): return sum(xs)",
            extraction_status="fenced",
            sanitized_code="def task_func(xs): return sum(xs)",
            created_at_utc=now,
        ),
        CandidateRecord(
            candidate_id="c-lcb-fn-pass",
            task_instance_id="livecodebench:lcb_fn:default",
            task_id="lcb_fn",
            benchmark="livecodebench",
            variant="default",
            model_id="qwen3-8b",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key=HEX64,
            raw_response="",
            extracted_code="class Solution:\n    def solve(self, x): return x * x",
            extraction_status="fenced",
            sanitized_code="class Solution:\n    def solve(self, x): return x * x",
            created_at_utc=now,
        ),
        CandidateRecord(
            candidate_id="c-lcb-io-pass",
            task_instance_id="livecodebench:lcb_io:default",
            task_id="lcb_io",
            benchmark="livecodebench",
            variant="default",
            model_id="qwen3-8b",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key=HEX64,
            raw_response="",
            extracted_code="print(int(input()) * 2)",
            extraction_status="fenced",
            sanitized_code="print(int(input()) * 2)",
            created_at_utc=now,
        ),
    ]
    write_jsonl_atomic(run_dir / "candidates.jsonl", candidates)

    trajs = [
        RepairTrajectoryRecord(
            trajectory_id="traj-he-0",
            task_instance_id="humaneval_plus:HumanEval/0:default",
            task_id="HumanEval/0",
            model_id="qwen3-8b",
            selection_regime="native_visible",
            stopped_early=True,
            stop_turn=1,
            checkpoints=[
                RepairCheckpoint(
                    turn=0,
                    candidate_id="c-he-edgefail",
                    code="def abs_double(x): return x * 2",
                    cache_key=HEX64,
                    selection_passed=False,
                ),
                RepairCheckpoint(
                    turn=1,
                    candidate_id="traj-he-0::turn1",
                    code="def abs_double(x): return abs(x) * 2",
                    cache_key=HEX64,
                    selection_passed=True,
                ),
            ],
        )
    ]
    write_jsonl_atomic(run_dir / "repair_trajectories.jsonl", trajs)

    calls: list[int] = []
    runner = _local_bootstrap_runner(calls)
    res = run_heldout_evaluation(cfg, sandbox_runner=runner, image_ref=IMG_PIN)

    assert len(res) == 6  # 4 candidates + 2 repair checkpoints
    by_id = {(r.target_kind, r.target_id): r for r in res}

    # HumanEval+ candidate passes base but fails plus edge case!
    he = by_id[("candidate", "c-he-edgefail")]
    assert he.base_passed is True
    assert he.plus_passed is False
    assert he.passed is False

    # Repair turn 0 fails plus, turn 1 passes both base & plus!
    assert by_id[("repair_checkpoint", "traj-he-0::turn0")].passed is False
    assert by_id[("repair_checkpoint", "traj-he-0::turn1")].passed is True
    assert by_id[("repair_checkpoint", "traj-he-0::turn1")].repair_turn == 1

    # BigCodeBench, LCB functional, LCB stdin/stdout all pass
    assert by_id[("candidate", "c-bcb-pass")].passed is True
    assert by_id[("candidate", "c-lcb-fn-pass")].passed is True
    assert by_id[("candidate", "c-lcb-io-pass")].passed is True

    # Idempotent resume makes ZERO additional container calls
    count_after_first = len(calls)
    res_again = run_heldout_evaluation(cfg, sandbox_runner=runner, image_ref=IMG_PIN)
    assert len(res_again) == 6
    assert len(calls) == count_after_first


def test_heldout_eval_preserves_infra_error_instead_of_coercing_to_fail(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    exp_id = "exp-infra"
    run_dir = runs_dir / exp_id
    now = datetime.now(UTC)

    cfg = ExperimentConfig(
        experiment_id=exp_id,
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="OC"
            )
        },
        models=[
            ModelSpec(
                model_id="qwen3-8b",
                role="small_primary",
                gateway="opencode",
                model_slug="opencode/qwen3-8b",
            )
        ],
    )
    write_jsonl_atomic(
        run_dir / "heldout_tasks.jsonl",
        [
            HeldOutTaskRecord(
                task_instance_id="bigcodebench_hard:BCB/1:instruct",
                task_id="BCB/1",
                benchmark="bigcodebench_hard",
                variant="instruct",
                entry_point="task_func",
                execution_mode="python_test",
                bigcodebench_unittest="class T(unittest.TestCase): pass",
            )
        ],
    )
    write_jsonl_atomic(
        run_dir / "candidates.jsonl",
        [
            CandidateRecord(
                candidate_id="c1",
                task_instance_id="bigcodebench_hard:BCB/1:instruct",
                task_id="BCB/1",
                benchmark="bigcodebench_hard",
                variant="instruct",
                model_id="qwen3-8b",
                stage="code_gen",
                decoding_mode="greedy",
                sample_idx=0,
                cache_key=HEX64,
                raw_response="",
                extracted_code="def task_func(): return 1",
                extraction_status="fenced",
                sanitized_code="def task_func(): return 1",
                created_at_utc=now,
            )
        ],
    )

    class _InfraFailSandbox:
        def execute(self, _req: object) -> SandboxResult:
            return SandboxResult(
                status="infra_error",
                exception_type="DockerRuntimeError",
                stderr_tail="daemon crashed",
                normalized_output=None,
                duration_ms=1,
                container_exit_code=125,
            )

    rows = run_heldout_evaluation(
        cfg,
        sandbox_runner=_InfraFailSandbox(),  # type: ignore[arg-type]
        image_ref=IMG_PIN,
    )
    assert len(rows) == 1
    assert rows[0].result.status == "infra_error"
    assert rows[0].passed is False
