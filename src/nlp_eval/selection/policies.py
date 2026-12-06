"""Offline deterministic Selection Policies over cached N x M Execution Matrices.

ADR-0002 INVARIANT: 100% blind to Final Evaluation Tests. Persists frozen
selected_candidate_id, tied_candidate_ids, subsample indices, and fallback flags.
"""

import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.schemas import (
    SCHEMA_VERSION,
    BudgetN,
    CandidateRecord,
    ExecutionMatrixRecord,
    FallbackReason,
    SandboxResult,
    SelectionDecisionRecord,
    SelectionPolicyName,
    SelectionRegime,
    SelectionTestRecord,
)
from nlp_eval.storage import read_jsonl, write_jsonl_atomic, write_jsonl_lines_atomic

ALL_POLICIES: tuple[SelectionPolicyName, ...] = (
    "pass_count_first",
    "pass_count_tieset",
    "codet_sqrt",
    "codet_linear",
    "mbr_exec",
)
ALL_REGIMES: tuple[SelectionRegime, ...] = ("native_visible", "self_generated", "combined")
DEFAULT_BUDGETS: tuple[BudgetN, ...] = (1, 2, 3, 4, 5, 8, 16)


@dataclass(frozen=True)
class PolicyOutcome:
    selected_candidate_id: str
    tied_candidate_ids: list[str]
    selection_applicable: bool
    fallback_reason: FallbackReason
    selected_in_modal_cluster: bool | None


def _modal_output_cluster(
    candidate_ids: Sequence[str],
    test_ids: Sequence[str],
    outcomes: Mapping[tuple[str, str], SandboxResult],
) -> set[str]:
    """Return the largest (modal) non-crashing normalized-output cluster."""
    clusters: dict[tuple[str | None, ...], list[str]] = defaultdict(list)
    for cid in candidate_ids:
        vec: list[str | None] = []
        has_valid_exec = False
        for tid in test_ids:
            res = outcomes.get((cid, tid))
            if res is None:
                vec.append(None)
                continue
            if res.status == "pass" or (
                res.status == "fail"
                and res.normalized_output is not None
                and res.exception_type in (None, "AssertionError", "WrongAnswer")
            ):
                has_valid_exec = True
                vec.append(
                    res.normalized_output if res.normalized_output is not None else "__PASS__"
                )
            else:
                vec.append(f"__ERR__:{res.status}:{res.exception_type}")
        if has_valid_exec:
            clusters[tuple(vec)].append(cid)

    if not clusters:
        return set()
    best_members = max(
        clusters.values(),
        key=lambda members: (len(members), -candidate_ids.index(members[0])),
    )
    return set(best_members)


def select_with_policy(
    policy: SelectionPolicyName,
    candidate_ids: Sequence[str],
    test_ids: Sequence[str],
    outcomes: Mapping[tuple[str, str], SandboxResult],
) -> PolicyOutcome:
    """Apply one offline Selection Policy to an ordered subset of candidates and tests."""
    if not candidate_ids:
        raise ValueError("candidate_ids must be non-empty")

    ordered_cids = list(candidate_ids)

    # Edge case 1: empty selection suite (M_valid == 0)
    if not test_ids:
        return PolicyOutcome(
            selected_candidate_id=ordered_cids[0],
            tied_candidate_ids=ordered_cids,
            selection_applicable=False,
            fallback_reason="empty_selection_suite",
            selected_in_modal_cluster=None,
        )

    modal_cluster = _modal_output_cluster(ordered_cids, test_ids, outcomes)

    if policy in ("pass_count_first", "pass_count_tieset"):
        scores = {
            cid: sum(
                1
                for tid in test_ids
                if (res := outcomes.get((cid, tid))) is not None and res.status == "pass"
            )
            for cid in ordered_cids
        }
        max_score = max(scores.values())
        tied = [cid for cid in ordered_cids if scores[cid] == max_score]
        chosen = tied[0]
        return PolicyOutcome(
            selected_candidate_id=chosen,
            tied_candidate_ids=tied if policy == "pass_count_tieset" else [chosen],
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=(chosen in modal_cluster) if modal_cluster else False,
        )

    if policy in ("codet_sqrt", "codet_linear"):
        # Canonical CodeT groups candidates by IDENTICAL SUBSETS OF PASSED TESTS T_x
        by_passed_set: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for cid in ordered_cids:
            passed_tests = tuple(
                tid
                for tid in test_ids
                if (res := outcomes.get((cid, tid))) is not None and res.status == "pass"
            )
            if passed_tests:
                by_passed_set[passed_tests].append(cid)

        # Edge case 2: zero tests passed by any candidate
        if not by_passed_set:
            return PolicyOutcome(
                selected_candidate_id=ordered_cids[0],
                tied_candidate_ids=ordered_cids,
                selection_applicable=True,
                fallback_reason="zero_tests_passed",
                selected_in_modal_cluster=(
                    (ordered_cids[0] in modal_cluster) if modal_cluster else False
                ),
            )

        def score_group(item: tuple[tuple[str, ...], list[str]]) -> tuple[float, int, int]:
            passed_set, members = item
            weight = math.sqrt(len(members)) if policy == "codet_sqrt" else float(len(members))
            return (
                len(passed_set) * weight,
                len(passed_set),
                -ordered_cids.index(members[0]),
            )

        _, best_members = max(by_passed_set.items(), key=score_group)
        chosen = best_members[0]
        return PolicyOutcome(
            selected_candidate_id=chosen,
            tied_candidate_ids=best_members,
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=(chosen in modal_cluster) if modal_cluster else False,
        )

    if policy == "mbr_exec":
        # Edge case 3: all candidates crashed/timed out with no valid execution outputs
        if not modal_cluster:
            return PolicyOutcome(
                selected_candidate_id=ordered_cids[0],
                tied_candidate_ids=ordered_cids,
                selection_applicable=True,
                fallback_reason="all_candidates_crashed",
                selected_in_modal_cluster=False,
            )
        tied = [cid for cid in ordered_cids if cid in modal_cluster]
        chosen = tied[0]
        return PolicyOutcome(
            selected_candidate_id=chosen,
            tied_candidate_ids=tied,
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=True,
        )

    raise ValueError(f"Unknown SelectionPolicyName: {policy!r}")


def _generate_subsamples(
    pool_len: int,
    budget_n: int,
    *,
    b_sub: int,
    rng: random.Random,
) -> list[list[int]]:
    if budget_n > pool_len:
        return []
    if budget_n == 1:
        return [[i] for i in range(pool_len)]
    if budget_n == pool_len:
        return [list(range(pool_len))]
    return [sorted(rng.sample(range(pool_len), budget_n)) for _ in range(b_sub)]


def run_offline_selection(
    config: ExperimentConfig,
    *,
    budgets: Sequence[BudgetN] = DEFAULT_BUDGETS,
    b_sub: int = 200,
) -> list[SelectionDecisionRecord]:
    """Run all offline Selection Policies across regimes and N budgets from cached matrix."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    tasks_by_id = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    sel_tests_path = run_dir / "selection_tests.jsonl"
    self_tests = read_jsonl(sel_tests_path, SelectionTestRecord) if sel_tests_path.exists() else []
    matrix_path = run_dir / "execution_matrix.jsonl"
    matrix_rows = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []

    outcomes: dict[tuple[str, str], SandboxResult] = {
        (r.candidate_id, r.test_id): r.result for r in matrix_rows
    }

    # Group sampled Candidate Pools by (model_id, task_instance_id)
    pools: dict[tuple[str, str], list[CandidateRecord]] = defaultdict(list)
    for c in candidates:
        if c.stage == "code_gen" and c.decoding_mode == "sampled":
            pools[(c.model_id, c.task_instance_id)].append(c)

    self_test_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
    for st in self_tests:
        if st.ast_valid and st.model_id is not None:
            self_test_ids[(st.model_id, st.task_instance_id)].append(st.test_id)

    decisions: list[SelectionDecisionRecord] = []
    rng = random.Random(config.seed)

    for (model_id, task_instance_id), pool in sorted(pools.items()):
        pool_sorted = sorted(pool, key=lambda c: c.sample_idx)
        task = tasks_by_id.get(task_instance_id)
        if task is None:
            continue
        native_ids = [t.test_id for t in task.native_visible_tests if t.ast_valid]
        self_ids = self_test_ids.get((model_id, task_instance_id), [])
        regime_tests: dict[SelectionRegime, list[str]] = {
            "native_visible": native_ids,
            "self_generated": self_ids,
            "combined": [*native_ids, *self_ids],
        }

        for budget_n in budgets:
            subsamples = _generate_subsamples(len(pool_sorted), budget_n, b_sub=b_sub, rng=rng)
            for subsample_id, indices in enumerate(subsamples):
                sub_cids = [pool_sorted[i].candidate_id for i in indices]
                for regime in ALL_REGIMES:
                    t_ids = regime_tests[regime]
                    for policy in ALL_POLICIES:
                        out = select_with_policy(policy, sub_cids, t_ids, outcomes)
                        decisions.append(
                            SelectionDecisionRecord(
                                task_instance_id=task_instance_id,
                                task_id=task.task_id,
                                model_id=model_id,
                                selection_regime=regime,
                                policy=policy,
                                budget_n=budget_n,
                                subsample_id=subsample_id,
                                subsample_indices=indices,
                                selected_candidate_id=out.selected_candidate_id,
                                tied_candidate_ids=out.tied_candidate_ids,
                                selection_applicable=out.selection_applicable,
                                fallback_reason=out.fallback_reason,
                                selected_in_modal_cluster=out.selected_in_modal_cluster,
                            )
                        )

    write_jsonl_atomic(run_dir / "selection_decisions.jsonl", decisions)
    return decisions


@dataclass(frozen=True)
class _PrecomputedRegime:
    has_tests: bool
    pass_counts: dict[str, int]
    passed_set_ids: dict[str, int]  # 0 means empty passed set
    passed_set_lens: dict[int, int]
    output_vec_ids: dict[str, int]  # absent if not has_valid_exec


def _precompute_regime(
    pool_cids: Sequence[str],
    test_ids: Sequence[str],
    outcomes: Mapping[tuple[str, str], SandboxResult],
) -> _PrecomputedRegime:
    if not test_ids:
        return _PrecomputedRegime(
            has_tests=False,
            pass_counts={},
            passed_set_ids={},
            passed_set_lens={},
            output_vec_ids={},
        )

    pass_counts: dict[str, int] = {}
    passed_set_ids: dict[str, int] = {}
    passed_set_lens: dict[int, int] = {}
    passed_intern: dict[tuple[str, ...], int] = {}
    output_vec_ids: dict[str, int] = {}
    vec_intern: dict[tuple[str | None, ...], int] = {}

    for cid in pool_cids:
        passed_list: list[str] = []
        vec: list[str | None] = []
        has_valid_exec = False
        for tid in test_ids:
            res = outcomes.get((cid, tid))
            if res is None:
                vec.append(None)
                continue
            if res.status == "pass":
                passed_list.append(tid)
                has_valid_exec = True
                vec.append(
                    res.normalized_output if res.normalized_output is not None else "__PASS__"
                )
            elif (
                res.status == "fail"
                and res.normalized_output is not None
                and res.exception_type in (None, "AssertionError", "WrongAnswer")
            ):
                has_valid_exec = True
                vec.append(res.normalized_output)
            else:
                vec.append(f"__ERR__:{res.status}:{res.exception_type}")

        pass_counts[cid] = len(passed_list)
        if passed_list:
            pt = tuple(passed_list)
            pid = passed_intern.get(pt)
            if pid is None:
                pid = len(passed_intern) + 1
                passed_intern[pt] = pid
                passed_set_lens[pid] = len(pt)
            passed_set_ids[cid] = pid
        else:
            passed_set_ids[cid] = 0

        if has_valid_exec:
            vt = tuple(vec)
            vid = vec_intern.get(vt)
            if vid is None:
                vid = len(vec_intern) + 1
                vec_intern[vt] = vid
            output_vec_ids[cid] = vid

    return _PrecomputedRegime(
        has_tests=True,
        pass_counts=pass_counts,
        passed_set_ids=passed_set_ids,
        passed_set_lens=passed_set_lens,
        output_vec_ids=output_vec_ids,
    )


def _select_all_policies_precomputed(
    sub_cids: list[str],
    pre: _PrecomputedRegime,
) -> list[tuple[SelectionPolicyName, PolicyOutcome]]:
    if not pre.has_tests:
        empty_out = PolicyOutcome(
            selected_candidate_id=sub_cids[0],
            tied_candidate_ids=sub_cids,
            selection_applicable=False,
            fallback_reason="empty_selection_suite",
            selected_in_modal_cluster=None,
        )
        return [(pol, empty_out) for pol in ALL_POLICIES]

    # Modal output cluster
    clusters: dict[int, list[str]] = {}
    cluster_first_pos: dict[int, int] = {}
    ov_ids = pre.output_vec_ids
    for pos, cid in enumerate(sub_cids):
        vid = ov_ids.get(cid)
        if vid is not None:
            members = clusters.get(vid)
            if members is None:
                clusters[vid] = [cid]
                cluster_first_pos[vid] = pos
            else:
                members.append(cid)

    modal_members: list[str] = []
    modal_set: set[str] = set()
    if clusters:
        best_vid = max(
            clusters,
            key=lambda vid: (len(clusters[vid]), -cluster_first_pos[vid]),
        )
        modal_members = clusters[best_vid]
        modal_set = set(modal_members)

    # 1 & 2: pass_count_first, pass_count_tieset
    pc = pre.pass_counts
    max_score = max(pc[cid] for cid in sub_cids)
    pc_tied = [cid for cid in sub_cids if pc[cid] == max_score]
    pc_chosen = pc_tied[0]
    pc_in_modal = (pc_chosen in modal_set) if modal_set else False
    out_pc_first = PolicyOutcome(
        selected_candidate_id=pc_chosen,
        tied_candidate_ids=[pc_chosen],
        selection_applicable=True,
        fallback_reason="none",
        selected_in_modal_cluster=pc_in_modal,
    )
    out_pc_tieset = PolicyOutcome(
        selected_candidate_id=pc_chosen,
        tied_candidate_ids=pc_tied,
        selection_applicable=True,
        fallback_reason="none",
        selected_in_modal_cluster=pc_in_modal,
    )

    # 3 & 4: codet_sqrt, codet_linear
    ps_ids = pre.passed_set_ids
    ps_lens = pre.passed_set_lens
    by_passed: dict[int, list[str]] = {}
    passed_first_pos: dict[int, int] = {}
    for pos, cid in enumerate(sub_cids):
        pid = ps_ids[cid]
        if pid != 0:
            members = by_passed.get(pid)
            if members is None:
                by_passed[pid] = [cid]
                passed_first_pos[pid] = pos
            else:
                members.append(cid)

    if not by_passed:
        first_in_modal = (sub_cids[0] in modal_set) if modal_set else False
        zero_out = PolicyOutcome(
            selected_candidate_id=sub_cids[0],
            tied_candidate_ids=sub_cids,
            selection_applicable=True,
            fallback_reason="zero_tests_passed",
            selected_in_modal_cluster=first_in_modal,
        )
        out_codet_sqrt = zero_out
        out_codet_linear = zero_out
    else:
        best_sqrt_pid = max(
            by_passed,
            key=lambda pid: (
                ps_lens[pid] * math.sqrt(len(by_passed[pid])),
                ps_lens[pid],
                -passed_first_pos[pid],
            ),
        )
        sqrt_members = by_passed[best_sqrt_pid]
        sqrt_chosen = sqrt_members[0]
        out_codet_sqrt = PolicyOutcome(
            selected_candidate_id=sqrt_chosen,
            tied_candidate_ids=sqrt_members,
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=(sqrt_chosen in modal_set) if modal_set else False,
        )

        best_lin_pid = max(
            by_passed,
            key=lambda pid: (
                ps_lens[pid] * float(len(by_passed[pid])),
                ps_lens[pid],
                -passed_first_pos[pid],
            ),
        )
        lin_members = by_passed[best_lin_pid]
        lin_chosen = lin_members[0]
        out_codet_linear = PolicyOutcome(
            selected_candidate_id=lin_chosen,
            tied_candidate_ids=lin_members,
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=(lin_chosen in modal_set) if modal_set else False,
        )

    # 5: mbr_exec
    if not modal_members:
        out_mbr = PolicyOutcome(
            selected_candidate_id=sub_cids[0],
            tied_candidate_ids=sub_cids,
            selection_applicable=True,
            fallback_reason="all_candidates_crashed",
            selected_in_modal_cluster=False,
        )
    else:
        out_mbr = PolicyOutcome(
            selected_candidate_id=modal_members[0],
            tied_candidate_ids=modal_members,
            selection_applicable=True,
            fallback_reason="none",
            selected_in_modal_cluster=True,
        )

    return [
        ("pass_count_first", out_pc_first),
        ("pass_count_tieset", out_pc_tieset),
        ("codet_sqrt", out_codet_sqrt),
        ("codet_linear", out_codet_linear),
        ("mbr_exec", out_mbr),
    ]


def run_offline_selection_streaming(
    config: ExperimentConfig,
    *,
    budgets: Sequence[BudgetN] = DEFAULT_BUDGETS,
    b_sub: int = 200,
) -> int:
    """Stream offline Selection Policies directly to selection_decisions.jsonl in O(1) RAM."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    tasks_by_id = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    sel_tests_path = run_dir / "selection_tests.jsonl"
    self_tests = read_jsonl(sel_tests_path, SelectionTestRecord) if sel_tests_path.exists() else []
    matrix_path = run_dir / "execution_matrix.jsonl"
    matrix_rows = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []

    outcomes: dict[tuple[str, str], SandboxResult] = {
        (r.candidate_id, r.test_id): r.result for r in matrix_rows
    }
    del matrix_rows

    pools: dict[tuple[str, str], list[CandidateRecord]] = defaultdict(list)
    for c in candidates:
        if c.stage == "code_gen" and c.decoding_mode == "sampled":
            pools[(c.model_id, c.task_instance_id)].append(c)
    del candidates

    self_test_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
    for st in self_tests:
        if st.ast_valid and st.model_id is not None:
            self_test_ids[(st.model_id, st.task_instance_id)].append(st.test_id)
    del self_tests

    rng = random.Random(config.seed)
    dumps = json.dumps

    def _iter_lines() -> Iterator[str]:
        for (model_id, task_instance_id), pool in sorted(pools.items()):
            pool_sorted = sorted(pool, key=lambda c: c.sample_idx)
            task = tasks_by_id.get(task_instance_id)
            if task is None:
                continue
            pool_cids = [c.candidate_id for c in pool_sorted]
            native_ids = [t.test_id for t in task.native_visible_tests if t.ast_valid]
            self_ids = self_test_ids.get((model_id, task_instance_id), [])
            pre_by_regime: dict[SelectionRegime, _PrecomputedRegime] = {
                "native_visible": _precompute_regime(pool_cids, native_ids, outcomes),
                "self_generated": _precompute_regime(pool_cids, self_ids, outcomes),
                "combined": _precompute_regime(pool_cids, [*native_ids, *self_ids], outcomes),
            }
            task_id = task.task_id
            pool_len = len(pool_cids)

            for budget_n in budgets:
                subsamples = _generate_subsamples(pool_len, budget_n, b_sub=b_sub, rng=rng)
                for subsample_id, indices in enumerate(subsamples):
                    sub_cids = [pool_cids[i] for i in indices]
                    for regime in ALL_REGIMES:
                        pre = pre_by_regime[regime]
                        for policy, out in _select_all_policies_precomputed(sub_cids, pre):
                            yield dumps(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "task_instance_id": task_instance_id,
                                    "task_id": task_id,
                                    "model_id": model_id,
                                    "selection_regime": regime,
                                    "policy": policy,
                                    "budget_n": budget_n,
                                    "subsample_id": subsample_id,
                                    "subsample_indices": indices,
                                    "selected_candidate_id": out.selected_candidate_id,
                                    "tied_candidate_ids": out.tied_candidate_ids,
                                    "selection_applicable": out.selection_applicable,
                                    "fallback_reason": out.fallback_reason,
                                    "selected_in_modal_cluster": out.selected_in_modal_cluster,
                                },
                                separators=(",", ":"),
                            )

    return write_jsonl_lines_atomic(run_dir / "selection_decisions.jsonl", _iter_lines())
