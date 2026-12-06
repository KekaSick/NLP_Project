"""Isolated post-hoc final evaluation against official Held-Out tests (`evaluate-heldout`).

ADR-0002 INVARIANT: Runs strictly AFTER candidate generation, selection decisions,
and repair trajectories are frozen on disk.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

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
from nlp_eval.selection.matrix import compute_execution_fingerprint
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic


def _humaneval_harness(
    entry_point: str,
    starter_code: str,
    canonical_solution: str,
    inputs: list[Any],
    *,
    atol: float = 0.0,
    per_case_timeout: float = 2.0,
) -> str:
    """Compare candidate against canonical solution with deep-copied mutable args & tolerance."""
    ref_source = starter_code + "\n" + canonical_solution
    eff_atol = max(float(atol), 1e-6)
    use_float_tol = float(atol) > 0.0
    return (
        "import copy, math, time\n"
        "def _eq_tol(a, b):\n"
        "    if isinstance(a, bool) or isinstance(b, bool):\n"
        "        return type(a) is type(b) and a == b\n"
        f"    if isinstance(b, float) or ({use_float_tol!r} and isinstance(b, int)):\n"
        "        if isinstance(a, (int, float)):\n"
        f"            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol={eff_atol!r})\n"
        "        return False\n"
        "    if type(a) is type(b) and isinstance(a, (list, tuple)):\n"
        "        return len(a) == len(b) and all(_eq_tol(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        return a.keys() == b.keys() and all(_eq_tol(a[k], b[k]) for k in a)\n"
        "    return a == b\n"
        "_ref_ns = {}\n"
        f"exec(compile({ref_source!r}, 'canonical.py', 'exec'), _ref_ns)\n"
        f"_ref_fn = _ref_ns[{entry_point!r}]\n"
        f"_cand_fn = locals()[{entry_point!r}]\n"
        f"_per_case_limit = {float(per_case_timeout)!r}\n"
        f"for _idx, _args in enumerate({inputs!r}):\n"
        "    _ref_args = copy.deepcopy(_args)\n"
        "    _cand_args = copy.deepcopy(_args)\n"
        "    _expected = (\n"
        "        _ref_fn(*_ref_args) if isinstance(_ref_args, list) else _ref_fn(_ref_args)\n"
        "    )\n"
        "    _t0 = time.monotonic()\n"
        "    _actual = (\n"
        "        _cand_fn(*_cand_args) if isinstance(_cand_args, list) else _cand_fn(_cand_args)\n"
        "    )\n"
        "    if time.monotonic() - _t0 > _per_case_limit:\n"
        "        raise TimeoutError(f'Case #{_idx} exceeded {_per_case_limit}s')\n"
        "    assert _eq_tol(_actual, _expected), (\n"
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
    """Decode LiveCodeBench newline-separated JSON args and call fn(*args) per case."""
    return (
        "import json\n"
        "def _parse_arg(line):\n"
        "    try:\n"
        "        return json.loads(line)\n"
        "    except Exception:\n"
        "        return line\n"
        "def _eq_strict(a, b):\n"
        "    if isinstance(a, bool) or isinstance(b, bool):\n"
        "        return type(a) is type(b) and a == b\n"
        "    if type(a) is type(b) and isinstance(a, (list, tuple)):\n"
        "        return len(a) == len(b) and all(_eq_strict(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        return a.keys() == b.keys() and all(_eq_strict(a[k], b[k]) for k in a)\n"
        "    return a == b\n"
        f"_fn = locals().get({entry_point!r})\n"
        "if _fn is None and 'Solution' in locals():\n"
        f"    _fn = getattr(Solution(), {entry_point!r})\n"
        f"for _idx, _case in enumerate({cases!r}):\n"
        "    _lines = [ln for ln in str(_case['input']).splitlines() if ln.strip() != '']\n"
        "    _args = [_parse_arg(ln) for ln in _lines]\n"
        "    _exp = _parse_arg(str(_case['output']).strip())\n"
        "    _act = _fn(*_args)\n"
        "    assert _eq_strict(_act, _exp), f'Private case #{_idx}: {_act!r} != {_exp!r}'\n"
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


def _build_eval_requests(
    code: str,
    held_task: HeldOutTaskRecord,
    *,
    image_ref: str,
    config: ExperimentConfig,
) -> list[tuple[str, SandboxRequest]]:
    dk = config.docker

    def make_req(
        *,
        mode: str = "python_test",
        test_code: str = "",
        stdin_data: str | None = None,
        expected_stdout: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxRequest:
        return SandboxRequest(
            image_ref=image_ref,
            code=code,
            mode=mode,  # type: ignore[arg-type]
            test_code=test_code,
            stdin_data=stdin_data,
            expected_stdout=expected_stdout,
            timeout_seconds=(
                timeout_seconds if timeout_seconds is not None else dk.per_test_timeout_seconds
            ),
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
        plus_suite_timeout = max(
            dk.per_test_timeout_seconds, min(60.0, dk.per_test_timeout_seconds * 3.0)
        )
        reqs: list[tuple[str, SandboxRequest]] = [
            (
                "base",
                make_req(
                    test_code=_humaneval_harness(
                        entry,
                        held_task.starter_code,
                        canonical,
                        base_inputs,
                        atol=held_task.humaneval_atol,
                    )
                ),
            )
        ]
        if plus_inputs:
            reqs.append(
                (
                    "plus",
                    make_req(
                        test_code=_humaneval_harness(
                            entry,
                            held_task.starter_code,
                            canonical,
                            plus_inputs,
                            atol=held_task.humaneval_atol,
                        ),
                        timeout_seconds=plus_suite_timeout,
                    ),
                )
            )
        return reqs

    if held_task.benchmark == "bigcodebench_hard":
        return [
            (
                "unittest",
                make_req(test_code=_bigcodebench_harness(held_task.bigcodebench_unittest or "")),
            )
        ]

    cases = held_task.livecodebench_private_tests or []
    if held_task.execution_mode == "python_test":
        return [
            (
                "lcb_func",
                make_req(
                    test_code=_lcb_functional_harness(held_task.entry_point or "solve", cases)
                ),
            )
        ]
    return [
        (
            f"lcb_io_{idx}",
            make_req(
                mode="stdin_stdout",
                stdin_data=str(case.get("input", "")),
                expected_stdout=str(case.get("output", "")),
            ),
        )
        for idx, case in enumerate(cases)
    ]


def _composite_fingerprint(tagged_reqs: list[tuple[str, SandboxRequest]]) -> str:
    import hashlib

    h = hashlib.sha256()
    for tag, req in tagged_reqs:
        h.update(tag.encode("utf-8"))
        h.update(compute_execution_fingerprint(req).encode("utf-8"))
    return h.hexdigest()


def _execute_heldout_requests(
    tagged_reqs: list[tuple[str, SandboxRequest]],
    held_task: HeldOutTaskRecord,
    runner: DockerSandboxRunner,
) -> tuple[bool | None, bool | None, bool, SandboxResult]:
    if held_task.benchmark == "humaneval_plus":
        base_res = runner.execute(tagged_reqs[0][1])
        if base_res.status == "infra_error":
            return None, None, False, base_res
        base_ok = base_res.status == "pass"
        if len(tagged_reqs) == 1:
            return base_ok, base_ok, base_ok, base_res
        plus_res = runner.execute(tagged_reqs[1][1])
        if plus_res.status == "infra_error":
            return base_ok, None, False, plus_res
        plus_ok = plus_res.status == "pass"
        final_res = base_res if not base_ok else plus_res
        return base_ok, plus_ok, bool(base_ok and plus_ok), final_res

    if held_task.benchmark == "bigcodebench_hard" or held_task.execution_mode == "python_test":
        res = runner.execute(tagged_reqs[0][1])
        return None, None, res.status == "pass", res

    if not tagged_reqs:
        return (
            None,
            None,
            False,
            SandboxResult(
                status="infra_error",
                exception_type="EmptyHeldOutSuiteError",
                stderr_tail=(
                    f"Held-out suite for {held_task.task_instance_id} has zero test cases"
                ),
                normalized_output=None,
                duration_ms=0,
                container_exit_code=-1,
            ),
        )
    reqs = [req for _, req in tagged_reqs]
    if hasattr(runner, "execute_batch"):
        batch_res = runner.execute_batch(reqs, stop_on_fail=True)
        for res in batch_res:
            if res.status != "pass":
                return None, None, False, res
        return None, None, True, batch_res[-1]
    last_res = runner.execute(reqs[0])
    if last_res.status != "pass":
        return None, None, False, last_res
    for req in reqs[1:]:
        last_res = runner.execute(req)
        if last_res.status != "pass":
            return None, None, False, last_res
    return None, None, True, last_res


def run_heldout_evaluation(
    config: ExperimentConfig,
    *,
    sandbox_runner: DockerSandboxRunner | None = None,
    image_ref: str | None = None,
    max_workers: int | None = None,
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
    eff_workers = (
        max_workers
        if max_workers is not None
        else (1 if sandbox_runner is not None else 6)
    )

    out_path = run_dir / "heldout_results.jsonl"
    existing = read_jsonl(out_path, HeldOutResultRecord) if out_path.exists() else []
    # Never cache infra_error rows; key resume strictly by content-addressed execution_fingerprint
    valid_by_key: dict[tuple[str, str], HeldOutResultRecord] = {
        (r.target_kind, r.target_id): r
        for r in existing
        if r.result.status != "infra_error" and r.execution_fingerprint is not None
    }
    results_by_idx: dict[int, HeldOutResultRecord] = {}
    pending_jobs: list[
        tuple[
            int,
            Literal["candidate", "repair_checkpoint"],
            str,
            HeldOutTaskRecord,
            str,
            int | None,
            str,
            list[tuple[str, SandboxRequest]],
            str,
        ]
    ] = []
    job_idx = 0

    for cand in candidates:
        held_task = held_tasks.get(cand.task_instance_id)
        if held_task is None:
            continue
        img = _resolve_image_for_benchmark(cand.benchmark, containers_lock, image_ref)
        tagged_reqs = _build_eval_requests(
            cand.sanitized_code, held_task, image_ref=img, config=config
        )
        fp = _composite_fingerprint(tagged_reqs)
        prev = valid_by_key.get(("candidate", cand.candidate_id))
        if prev is not None and prev.execution_fingerprint == fp:
            results_by_idx[job_idx] = prev
        else:
            pending_jobs.append(
                (
                    job_idx,
                    "candidate",
                    cand.candidate_id,
                    held_task,
                    cand.model_id,
                    None,
                    img,
                    tagged_reqs,
                    fp,
                )
            )
        job_idx += 1

    for traj in trajectories:
        held_task = held_tasks.get(traj.task_instance_id)
        if held_task is None:
            continue
        img = _resolve_image_for_benchmark(held_task.benchmark, containers_lock, image_ref)
        for cp in traj.checkpoints:
            cp_target_id = f"{traj.trajectory_id}::turn{cp.turn}"
            tagged_reqs = _build_eval_requests(
                cp.code, held_task, image_ref=img, config=config
            )
            fp = _composite_fingerprint(tagged_reqs)
            prev = valid_by_key.get(("repair_checkpoint", cp_target_id))
            if prev is not None and prev.execution_fingerprint == fp:
                results_by_idx[job_idx] = prev
            else:
                pending_jobs.append(
                    (
                        job_idx,
                        "repair_checkpoint",
                        cp_target_id,
                        held_task,
                        traj.model_id,
                        cp.turn,
                        img,
                        tagged_reqs,
                        fp,
                    )
                )
            job_idx += 1

    def _run_eval_job(
        item: tuple[
            int,
            Literal["candidate", "repair_checkpoint"],
            str,
            HeldOutTaskRecord,
            str,
            int | None,
            str,
            list[tuple[str, SandboxRequest]],
            str,
        ],
    ) -> tuple[int, HeldOutResultRecord]:
        idx, kind, target_id, held_task, model_id, turn, img, tagged_reqs, fp = item
        base_ok, plus_ok, passed, res = _execute_heldout_requests(tagged_reqs, held_task, runner)
        rec = HeldOutResultRecord(
            target_kind=kind,
            target_id=target_id,
            task_instance_id=held_task.task_instance_id,
            task_id=held_task.task_id,
            benchmark=held_task.benchmark,
            model_id=model_id,
            repair_turn=turn,
            base_passed=base_ok,
            plus_passed=plus_ok,
            passed=passed,
            result=res,
            image_digest=img,
            execution_fingerprint=fp,
        )
        return idx, rec

    if eff_workers <= 1:
        for item in pending_jobs:
            idx, rec = _run_eval_job(item)
            results_by_idx[idx] = rec
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_run_eval_job, item) for item in pending_jobs]
            for fut in as_completed(futs):
                idx, rec = fut.result()
                results_by_idx[idx] = rec
                completed += 1
                if completed % 100 == 0:
                    partial = [results_by_idx[k] for k in sorted(results_by_idx.keys())]
                    write_jsonl_atomic(out_path, partial)

    results = [results_by_idx[k] for k in sorted(results_by_idx.keys())]
    write_jsonl_atomic(out_path, results)
    return results
