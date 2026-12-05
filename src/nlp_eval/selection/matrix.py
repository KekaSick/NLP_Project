"""Sandboxed N x M Selection Execution Matrix builder (`run-selection-matrix`).

ADR-0002 INVARIANT: Never imports final-evaluation modules or reads held-out data.
"""

import ast
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.sandbox.docker_runner import DockerSandboxRunner, SandboxRequest
from nlp_eval.schemas import (
    CandidateRecord,
    ContainersLock,
    ExecutionMatrixRecord,
    SelectionTestRecord,
)
from nlp_eval.storage import read_json, read_jsonl, write_jsonl_atomic


def compute_execution_fingerprint(req: SandboxRequest) -> str:
    """Content-addressed SHA-256 over code, test harness/inputs, image digest, and limits."""
    payload = {
        "image_ref": req.image_ref,
        "mode": req.mode,
        "code": req.code,
        "test_code": req.test_code,
        "stdin_data": req.stdin_data,
        "expected_stdout": req.expected_stdout,
        "timeout_seconds": float(req.timeout_seconds),
        "memory_limit": req.memory_limit,
        "cpus": float(req.cpus),
        "pids_limit": int(req.pids_limit),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _instrument_assert_for_output(assert_code: str) -> str:
    """Wrap the final `assert lhs == rhs` so __nlp_eval_output__ captures lhs for MBR-EXEC."""
    try:
        tree = ast.parse(assert_code, mode="exec")
    except SyntaxError:
        return assert_code
    if not tree.body:
        return assert_code
    last = tree.body[-1]
    if (
        isinstance(last, ast.Assert)
        and isinstance(last.test, ast.Compare)
        and len(last.test.ops) == 1
        and isinstance(last.test.ops[0], ast.Eq)
        and len(last.test.comparators) == 1
    ):
        prefix = [ast.unparse(stmt) for stmt in tree.body[:-1]]
        lhs = ast.unparse(last.test.left)
        rhs = ast.unparse(last.test.comparators[0])
        prefix.append(f"__nlp_eval_output__ = ({lhs})")
        prefix.append(f"assert __nlp_eval_output__ == ({rhs})")
        return "\n".join(prefix)
    return assert_code


def _solution_entry_point_binder(entry_point: str | None) -> str:
    """Bind `Solution().<entry_point>` into locals when a LeetCode-style class is defined."""
    if not entry_point or not entry_point.isidentifier():
        return ""
    return (
        f"if {entry_point!r} not in locals() and 'Solution' in locals() "
        f"and hasattr(Solution, {entry_point!r}):\n"
        f"    {entry_point} = getattr(Solution(), {entry_point!r})\n"
    )


def _lcb_functional_single_case_harness(fn_name: str, raw_inp: str, expected: str) -> str:
    """Unpack LiveCodeBench newline-separated JSON arguments and invoke fn(*args)."""
    return (
        "import json\n"
        "def _parse_arg(line):\n"
        "    try:\n"
        "        return json.loads(line)\n"
        "    except Exception:\n"
        "        return line\n"
        f"_lines = [ln for ln in {raw_inp!r}.splitlines() if ln.strip() != '']\n"
        "_args = [_parse_arg(ln) for ln in _lines]\n"
        f"_fn = locals().get({fn_name!r})\n"
        "if _fn is None and 'Solution' in locals():\n"
        f"    _fn = getattr(Solution(), {fn_name!r})\n"
        "__nlp_eval_output__ = _fn(*_args)\n"
        f"_exp = _parse_arg({expected!r}.strip())\n"
        "assert __nlp_eval_output__ == _exp\n"
    )


def build_selection_sandbox_request(
    candidate: CandidateRecord,
    test: SelectionTestRecord,
    task: SelectionTaskView,
    *,
    image_ref: str,
    config: ExperimentConfig,
) -> SandboxRequest:
    """Translate one (Candidate, SelectionTest) pair into a SandboxRequest."""
    dk = config.docker
    if test.test_kind == "stdin_stdout":
        return SandboxRequest(
            image_ref=image_ref,
            code=candidate.sanitized_code,
            mode="stdin_stdout",
            stdin_data=test.code_or_input,
            expected_stdout=test.expected_output,
            timeout_seconds=dk.per_test_timeout_seconds,
            memory_limit=dk.memory_limit,
            cpus=dk.cpus,
            pids_limit=dk.pids_limit,
            tmpfs_size=dk.tmpfs_size,
            require_pinned_digest=dk.require_pinned_digests,
        )

    if test.test_kind == "function_call":
        payload = json.loads(test.code_or_input)
        harness = _lcb_functional_single_case_harness(
            str(payload["fn"]),
            str(payload["input"]),
            str(test.expected_output or ""),
        )
        return SandboxRequest(
            image_ref=image_ref,
            code=candidate.sanitized_code,
            mode="python_test",
            test_code=harness,
            timeout_seconds=dk.per_test_timeout_seconds,
            memory_limit=dk.memory_limit,
            cpus=dk.cpus,
            pids_limit=dk.pids_limit,
            tmpfs_size=dk.tmpfs_size,
            require_pinned_digest=dk.require_pinned_digests,
        )

    test_code = (
        _instrument_assert_for_output(test.code_or_input)
        if test.test_kind == "assert"
        else test.code_or_input
    )
    binder = _solution_entry_point_binder(task.entry_point)
    if binder:
        test_code = binder + test_code
    return SandboxRequest(
        image_ref=image_ref,
        code=candidate.sanitized_code,
        mode="python_test",
        test_code=test_code,
        timeout_seconds=dk.per_test_timeout_seconds,
        memory_limit=dk.memory_limit,
        cpus=dk.cpus,
        pids_limit=dk.pids_limit,
        tmpfs_size=dk.tmpfs_size,
        require_pinned_digest=dk.require_pinned_digests,
    )


def resolve_selection_image(
    benchmark: str,
    containers_lock: ContainersLock | None,
    override_image: str | None,
) -> str:
    """Resolve the pinned container image for a benchmark's selection execution."""
    if override_image is not None:
        return override_image
    assert containers_lock is not None
    if benchmark == "bigcodebench_hard" and "bigcodebench" in containers_lock.images:
        return containers_lock.images["bigcodebench"]
    if benchmark == "humaneval_plus" and "evalplus" in containers_lock.images:
        return containers_lock.images["evalplus"]
    return (
        containers_lock.images.get("selection")
        or containers_lock.images.get("default")
        or next(iter(containers_lock.images.values()))
    )


def run_selection_matrix(
    config: ExperimentConfig,
    *,
    sandbox_runner: DockerSandboxRunner | None = None,
    image_ref: str | None = None,
    max_workers: int | None = None,
) -> list[ExecutionMatrixRecord]:
    """Execute all Candidate Pools against all Selection Tests inside the sandbox."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    tasks_by_id = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    self_tests_path = run_dir / "selection_tests.jsonl"
    self_tests = (
        read_jsonl(self_tests_path, SelectionTestRecord) if self_tests_path.exists() else []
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
    matrix_path = run_dir / "execution_matrix.jsonl"
    existing = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []
    # Never cache infra_error rows; key resume by content-addressed execution_fingerprint
    valid_by_key: dict[tuple[str, str], ExecutionMatrixRecord] = {
        (r.candidate_id, r.test_id): r
        for r in existing
        if r.result.status != "infra_error" and r.execution_fingerprint is not None
    }

    self_by_key: dict[tuple[str, str], list[SelectionTestRecord]] = {}
    for st in self_tests:
        if not st.ast_valid or st.model_id is None:
            continue
        self_by_key.setdefault((st.model_id, st.task_instance_id), []).append(st)

    records_by_idx: dict[int, ExecutionMatrixRecord] = {}
    # Group pending tests by candidate so each candidate runs all its tests in ONE container!
    pending_batches: list[
        list[tuple[int, CandidateRecord, SelectionTestRecord, SandboxRequest, str]]
    ] = []
    job_idx = 0
    for cand in candidates:
        if cand.stage != "code_gen":
            continue
        task = tasks_by_id.get(cand.task_instance_id)
        if task is None:
            continue
        applicable_tests = [
            *[t for t in task.native_visible_tests if t.ast_valid],
            *self_by_key.get((cand.model_id, cand.task_instance_id), []),
        ]
        task_image = resolve_selection_image(task.benchmark, containers_lock, image_ref)
        cand_batch: list[tuple[int, CandidateRecord, SelectionTestRecord, SandboxRequest, str]] = []
        for test in applicable_tests:
            req = build_selection_sandbox_request(
                cand,
                test,
                task,
                image_ref=task_image,
                config=config,
            )
            fp = compute_execution_fingerprint(req)
            pair_key = (cand.candidate_id, test.test_id)
            prev = valid_by_key.get(pair_key)
            if prev is not None and prev.execution_fingerprint == fp:
                records_by_idx[job_idx] = prev
            else:
                cand_batch.append((job_idx, cand, test, req, fp))
            job_idx += 1
        if cand_batch:
            pending_batches.append(cand_batch)

    def _run_batch(
        batch: list[tuple[int, CandidateRecord, SelectionTestRecord, SandboxRequest, str]],
    ) -> list[tuple[int, ExecutionMatrixRecord]]:
        reqs = [item[3] for item in batch]
        results = (
            runner.execute_batch(reqs, stop_on_fail=False)
            if hasattr(runner, "execute_batch")
            else [runner.execute(r) for r in reqs]
        )
        out: list[tuple[int, ExecutionMatrixRecord]] = []
        for (idx, cand, test, _, fp), res in zip(batch, results, strict=True):
            out.append(
                (
                    idx,
                    ExecutionMatrixRecord(
                        task_instance_id=cand.task_instance_id,
                        model_id=cand.model_id,
                        candidate_id=cand.candidate_id,
                        sample_idx=cand.sample_idx,
                        test_id=test.test_id,
                        test_source=test.source,
                        result=res,
                        execution_fingerprint=fp,
                    ),
                )
            )
        return out

    if eff_workers <= 1:
        for batch in pending_batches:
            for idx, rec in _run_batch(batch):
                records_by_idx[idx] = rec
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_run_batch, batch) for batch in pending_batches]
            for fut in as_completed(futs):
                for idx, rec in fut.result():
                    records_by_idx[idx] = rec
                completed += 1
                if completed % 100 == 0:
                    partial = [records_by_idx[k] for k in sorted(records_by_idx.keys())]
                    write_jsonl_atomic(matrix_path, partial)

    records = [records_by_idx[k] for k in sorted(records_by_idx.keys())]
    write_jsonl_atomic(matrix_path, records)
    return records
