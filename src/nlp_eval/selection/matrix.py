"""Sandboxed N x M Selection Execution Matrix builder (`run-selection-matrix`).

ADR-0002 INVARIANT: Never imports final-evaluation modules or reads held-out data.
"""

import ast
import json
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


def _instrument_assert_for_output(assert_code: str) -> str:
    """Wrap `assert lhs == rhs` so __nlp_eval_output__ captures lhs for MBR-EXEC clustering."""
    try:
        tree = ast.parse(assert_code, mode="exec")
    except SyntaxError:
        return assert_code
    if (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Assert)
        and isinstance(tree.body[0].test, ast.Compare)
        and len(tree.body[0].test.ops) == 1
        and isinstance(tree.body[0].test.ops[0], ast.Eq)
        and len(tree.body[0].test.comparators) == 1
    ):
        lhs = ast.unparse(tree.body[0].test.left)
        rhs = ast.unparse(tree.body[0].test.comparators[0])
        return f"__nlp_eval_output__ = ({lhs})\nassert __nlp_eval_output__ == ({rhs})"
    return assert_code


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
        fn_name = payload["fn"]
        raw_inp = payload["input"]
        expected = test.expected_output or ""
        harness = (
            "import json\n"
            f"_args_raw = {raw_inp!r}.strip()\n"
            "try:\n"
            "    _parsed = json.loads(_args_raw)\n"
            "except Exception:\n"
            "    _parsed = _args_raw\n"
            f"_fn = locals().get({fn_name!r})\n"
            "if _fn is None and 'Solution' in locals():\n"
            f"    _fn = getattr(Solution(), {fn_name!r})\n"
            "__nlp_eval_output__ = _fn(_parsed)\n"
            f"_exp_raw = {expected!r}.strip()\n"
            "try:\n"
            "    _exp = json.loads(_exp_raw)\n"
            "except Exception:\n"
            "    _exp = _exp_raw\n"
            "assert __nlp_eval_output__ == _exp\n"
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


def run_selection_matrix(
    config: ExperimentConfig,
    *,
    sandbox_runner: DockerSandboxRunner | None = None,
    image_ref: str | None = None,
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

    if image_ref is None:
        containers_lock = read_json(run_dir / "containers.lock.json", ContainersLock)
        resolved_image = containers_lock.images.get("selection") or next(
            iter(containers_lock.images.values())
        )
    else:
        resolved_image = image_ref

    runner = sandbox_runner or DockerSandboxRunner()
    matrix_path = run_dir / "execution_matrix.jsonl"
    existing = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []
    done_keys = {(r.candidate_id, r.test_id) for r in existing}
    records = list(existing)

    # Index self-generated tests by (model_id, task_instance_id)
    self_by_key: dict[tuple[str, str], list[SelectionTestRecord]] = {}
    for st in self_tests:
        if not st.ast_valid or st.model_id is None:
            continue
        self_by_key.setdefault((st.model_id, st.task_instance_id), []).append(st)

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
        for test in applicable_tests:
            pair_key = (cand.candidate_id, test.test_id)
            if pair_key in done_keys:
                continue
            req = build_selection_sandbox_request(
                cand,
                test,
                task,
                image_ref=resolved_image,
                config=config,
            )
            res = runner.execute(req)
            records.append(
                ExecutionMatrixRecord(
                    task_instance_id=cand.task_instance_id,
                    model_id=cand.model_id,
                    candidate_id=cand.candidate_id,
                    sample_idx=cand.sample_idx,
                    test_id=test.test_id,
                    test_source=test.source,
                    result=res,
                )
            )
            done_keys.add(pair_key)

    write_jsonl_atomic(matrix_path, records)
    return records
