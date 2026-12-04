"""Isolated post-hoc final evaluation against official Held-Out tests (`evaluate-heldout`).

ADR-0002 INVARIANT: Runs strictly AFTER candidate generation, selection decisions,
and repair trajectories are frozen on disk.
"""

from pathlib import Path
from typing import Any

from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.heldout import HeldOutTaskRecord
from nlp_eval.sandbox.docker_runner import DockerSandboxRunner, SandboxRequest
from nlp_eval.schemas import (
    CandidateRecord,
    ContainersLock,
    HeldOutResultRecord,
    RepairTrajectoryRecord,
    SandboxResult,
)
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic


def _humaneval_harness(
    entry_point: str,
    starter_code: str,
    canonical_solution: str,
    inputs: list[Any],
) -> str:
    """Build test code comparing candidate(entry_point) against canonical reference on inputs."""
    ref_source = starter_code + "\n" + canonical_solution
    return (
        f"_ref_ns = {{}}\n"
        f"exec(compile({ref_source!r}, 'canonical.py', 'exec'), _ref_ns)\n"
        f"_ref_fn = _ref_ns[{entry_point!r}]\n"
        f"_cand_fn = locals()[{entry_point!r}]\n"
        f"for _idx, _args in enumerate({inputs!r}):\n"
        f"    _expected = _ref_fn(*_args) if isinstance(_args, list) else _ref_fn(_args)\n"
        f"    _actual = _cand_fn(*_args) if isinstance(_args, list) else _cand_fn(_args)\n"
        "    assert _actual == _expected, (\n"
        "        f'Input #{_idx} mismatch: {_actual!r} != {_expected!r}'\n"
        "    )\n"
    )


def _bigcodebench_harness(unittest_code: str) -> str:
    """Execute BigCodeBench unittest.TestCase suite and assert all tests pass."""
    return (
        "import io, unittest\n"
        f"{unittest_code}\n"
        "_loader = unittest.TestLoader()\n"
        "_suite = unittest.TestSuite()\n"
        "for _obj in list(locals().values()):\n"
        "    if isinstance(_obj, type) and issubclass(_obj, unittest.TestCase) "
        "and _obj is not unittest.TestCase:\n"
        "        _suite.addTests(_loader.loadTestsFromTestCase(_obj))\n"
        "_buf = io.StringIO()\n"
        "_res = unittest.TextTestRunner(stream=_buf, verbosity=0).run(_suite)\n"
        "assert _res.wasSuccessful(), _buf.getvalue()[-1500:]\n"
    )


def _lcb_functional_harness(entry_point: str, cases: list[dict[str, Any]]) -> str:
    return (
        "import json\n"
        f"_fn = locals().get({entry_point!r})\n"
        "if _fn is None and 'Solution' in locals():\n"
        f"    _fn = getattr(Solution(), {entry_point!r})\n"
        f"for _idx, _case in enumerate({cases!r}):\n"
        "    _raw_in = str(_case['input']).strip()\n"
        "    try:\n"
        "        _arg = json.loads(_raw_in)\n"
        "    except Exception:\n"
        "        _arg = _raw_in\n"
        "    _raw_out = str(_case['output']).strip()\n"
        "    try:\n"
        "        _exp = json.loads(_raw_out)\n"
        "    except Exception:\n"
        "        _exp = _raw_out\n"
        "    _act = _fn(_arg)\n"
        "    assert _act == _exp, f'Private case #{{_idx}}: {{_act!r}} != {{_exp!r}}'\n"
    )


def _resolve_image_for_benchmark(
    benchmark: str,
    containers_lock: ContainersLock | None,
    override_image: str | None,
) -> str:
    if override_image is not None:
        return override_image
    assert containers_lock is not None
    if benchmark == "humaneval_plus" and "evalplus" in containers_lock.images:
        return containers_lock.images["evalplus"]
    if benchmark == "bigcodebench_hard" and "bigcodebench" in containers_lock.images:
        return containers_lock.images["bigcodebench"]
    return containers_lock.images.get("default") or next(iter(containers_lock.images.values()))


def _evaluate_one_code(
    code: str,
    held_task: HeldOutTaskRecord,
    *,
    runner: DockerSandboxRunner,
    image_ref: str,
    config: ExperimentConfig,
) -> tuple[bool | None, bool | None, bool, SandboxResult]:
    dk = config.docker

    def make_req(
        *,
        mode: str = "python_test",
        test_code: str = "",
        stdin_data: str | None = None,
        expected_stdout: str | None = None,
    ) -> SandboxRequest:
        return SandboxRequest(
            image_ref=image_ref,
            code=code,
            mode=mode,  # type: ignore[arg-type]
            test_code=test_code,
            stdin_data=stdin_data,
            expected_stdout=expected_stdout,
            timeout_seconds=dk.per_test_timeout_seconds,
            memory_limit=dk.memory_limit,
            cpus=dk.cpus,
            pids_limit=dk.pids_limit,
            tmpfs_size=dk.tmpfs_size,
            require_pinned_digest=dk.require_pinned_digests,
        )

    if held_task.benchmark == "humaneval_plus":
        entry = held_task.entry_point or ""
        canonical = held_task.humaneval_canonical_solution or ""
        base_inputs = held_task.humaneval_base_input or []
        plus_inputs = held_task.humaneval_plus_input or []

        base_harness = _humaneval_harness(entry, held_task.starter_code, canonical, base_inputs)
        base_res = runner.execute(make_req(test_code=base_harness))
        if base_res.status == "infra_error":
            return None, None, False, base_res
        base_ok = base_res.status == "pass"

        if not plus_inputs:
            return base_ok, base_ok, base_ok, base_res

        plus_harness = _humaneval_harness(entry, held_task.starter_code, canonical, plus_inputs)
        plus_res = runner.execute(make_req(test_code=plus_harness))
        if plus_res.status == "infra_error":
            return base_ok, None, False, plus_res
        plus_ok = plus_res.status == "pass"
        final_res = base_res if not base_ok else plus_res
        return base_ok, plus_ok, bool(base_ok and plus_ok), final_res

    if held_task.benchmark == "bigcodebench_hard":
        res = runner.execute(
            make_req(test_code=_bigcodebench_harness(held_task.bigcodebench_unittest or ""))
        )
        passed = res.status == "pass"
        return None, None, passed, res

    # LiveCodeBench private_test_cases
    cases = held_task.livecodebench_private_tests or []
    if held_task.execution_mode == "python_test":
        res = runner.execute(
            make_req(test_code=_lcb_functional_harness(held_task.entry_point or "solve", cases))
        )
        return None, None, res.status == "pass", res

    # LiveCodeBench stdin/stdout: run each private test case, fail fast on first failure/infra_error
    last_res = SandboxResult(
        status="pass",
        exception_type=None,
        stderr_tail="",
        normalized_output="",
        duration_ms=0,
        container_exit_code=0,
    )
    for case in cases:
        last_res = runner.execute(
            make_req(
                mode="stdin_stdout",
                stdin_data=str(case.get("input", "")),
                expected_stdout=str(case.get("output", "")),
            )
        )
        if last_res.status != "pass":
            return None, None, False, last_res
    return None, None, True, last_res


def run_heldout_evaluation(
    config: ExperimentConfig,
    *,
    sandbox_runner: DockerSandboxRunner | None = None,
    image_ref: str | None = None,
) -> list[HeldOutResultRecord]:
    """Evaluate all Candidates and Repair Trajectory checkpoints against Final Evaluation Tests."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    held_tasks = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "heldout_tasks.jsonl", HeldOutTaskRecord)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    repair_path = run_dir / "repair_trajectories.jsonl"
    trajectories = (
        read_jsonl(repair_path, RepairTrajectoryRecord) if repair_path.exists() else []
    )
    containers_lock = (
        None
        if image_ref is not None
        else read_json(run_dir / "containers.lock.json", ContainersLock)
    )
    runner = sandbox_runner or DockerSandboxRunner()

    out_path = run_dir / "heldout_results.jsonl"
    existing = read_jsonl(out_path, HeldOutResultRecord) if out_path.exists() else []
    done_keys = {(r.target_kind, r.target_id, r.image_digest) for r in existing}
    results = list(existing)

    # 1. Evaluate all Candidates (Greedy N=1, sampled N=16, Large baselines, Thinking ablation)
    for cand in candidates:
        held_task = held_tasks.get(cand.task_instance_id)
        if held_task is None:
            continue
        img = _resolve_image_for_benchmark(cand.benchmark, containers_lock, image_ref)
        resume_key = ("candidate", cand.candidate_id, img)
        if resume_key in done_keys:
            continue
        base_ok, plus_ok, passed, res = _evaluate_one_code(
            cand.sanitized_code,
            held_task,
            runner=runner,
            image_ref=img,
            config=config,
        )
        results.append(
            HeldOutResultRecord(
                target_kind="candidate",
                target_id=cand.candidate_id,
                task_instance_id=cand.task_instance_id,
                task_id=cand.task_id,
                benchmark=cand.benchmark,
                model_id=cand.model_id,
                repair_turn=None,
                base_passed=base_ok,
                plus_passed=plus_ok,
                passed=passed,
                result=res,
                image_digest=img,
            )
        )
        done_keys.add(resume_key)

    # 2. Evaluate EVERY Repair Trajectory checkpoint (turn 0..k)
    for traj in trajectories:
        held_task = held_tasks.get(traj.task_instance_id)
        if held_task is None:
            continue
        img = _resolve_image_for_benchmark(held_task.benchmark, containers_lock, image_ref)
        for cp in traj.checkpoints:
            cp_target_id = f"{traj.trajectory_id}::turn{cp.turn}"
            resume_key = ("repair_checkpoint", cp_target_id, img)
            if resume_key in done_keys:
                continue
            base_ok, plus_ok, passed, res = _evaluate_one_code(
                cp.code,
                held_task,
                runner=runner,
                image_ref=img,
                config=config,
            )
            results.append(
                HeldOutResultRecord(
                    target_kind="repair_checkpoint",
                    target_id=cp_target_id,
                    task_instance_id=traj.task_instance_id,
                    task_id=traj.task_id,
                    benchmark=held_task.benchmark,
                    model_id=traj.model_id,
                    repair_turn=cp.turn,
                    base_passed=base_ok,
                    plus_passed=plus_ok,
                    passed=passed,
                    result=res,
                    image_digest=img,
                )
            )
            done_keys.add(resume_key)

    write_jsonl_atomic(out_path, results)
    return results
