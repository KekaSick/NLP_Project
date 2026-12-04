"""Tests for Ticket #7: static isolation, CodeT vs MBR-EXEC, consensus, and fallback edge cases."""

import ast
from pathlib import Path

from nlp_eval.schemas import SandboxResult
from nlp_eval.selection import select_with_policy


def _res(status: str, out: str | None = None, exc: str | None = None) -> SandboxResult:
    return SandboxResult(
        status=status,  # type: ignore[arg-type]
        exception_type=exc,
        stderr_tail="",
        normalized_output=out,
        duration_ms=5,
        container_exit_code=0 if status == "pass" else 1,
    )


def test_selection_package_never_imports_heldout_modules() -> None:
    for path in Path("src/nlp_eval/selection").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "heldout" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "heldout" not in (node.module or "")


def test_confident_wrong_consensus_codet_sqrt_beats_codet_linear() -> None:
    cids = ["c0", "c1", "c2", "c3", "c4"]
    tids = ["t1", "t2", "t3", "t4", "t5"]
    outcomes: dict[tuple[str, str], SandboxResult] = {}

    # c0..c3 all share the same wrong behavior: pass t1,t2 only, fail t3..t5 with identical outputs
    for cid in cids[:4]:
        outcomes[(cid, "t1")] = _res("pass", "10")
        outcomes[(cid, "t2")] = _res("pass", "0")
        outcomes[(cid, "t3")] = _res("fail", "1", "AssertionError")
        outcomes[(cid, "t4")] = _res("fail", "9", "AssertionError")
        outcomes[(cid, "t5")] = _res("fail", "0", "AssertionError")

    # c4 is the lone correct solution passing all 5 tests
    for tid, val in zip(tids, ["10", "0", "2", "12", "5"], strict=True):
        outcomes[("c4", tid)] = _res("pass", val)

    sqrt_out = select_with_policy("codet_sqrt", cids, tids, outcomes)
    linear_out = select_with_policy("codet_linear", cids, tids, outcomes)
    mbr_out = select_with_policy("mbr_exec", cids, tids, outcomes)
    pc_out = select_with_policy("pass_count_first", cids, tids, outcomes)

    # codet_sqrt: c4 scores 5*sqrt(1)=5.0 > {c0..c3} scoring 2*sqrt(4)=4.0
    assert sqrt_out.selected_candidate_id == "c4"
    assert sqrt_out.selected_in_modal_cluster is False

    # codet_linear: {c0..c3} scores 2*4=8.0 > c4 scoring 5*1=5.0
    assert linear_out.selected_candidate_id == "c0"
    assert linear_out.selected_in_modal_cluster is True

    # mbr_exec picks from modal output cluster {c0..c3}
    assert mbr_out.selected_candidate_id == "c0"
    assert mbr_out.tied_candidate_ids == ["c0", "c1", "c2", "c3"]

    # pass_count_first picks c4 (5/5)
    assert pc_out.selected_candidate_id == "c4"


def test_codet_groups_by_passed_test_subset_while_mbr_exec_splits_on_failing_outputs() -> None:
    cids = ["c0", "c1", "c2", "c3"]
    tids = ["t1", "t2", "t3", "t4"]
    outcomes: dict[tuple[str, str], SandboxResult] = {
        # c0 and c1 pass identical tests {t1, t2, t3} but emit DIFFERENT outputs on failing t4
        ("c0", "t1"): _res("pass", "4"),
        ("c0", "t2"): _res("pass", "7"),
        ("c0", "t3"): _res("pass", "1"),
        ("c0", "t4"): _res("fail", "errA", "AssertionError"),
        ("c1", "t1"): _res("pass", "4"),
        ("c1", "t2"): _res("pass", "7"),
        ("c1", "t3"): _res("pass", "1"),
        ("c1", "t4"): _res("fail", "errB", "AssertionError"),
        # c2 and c3 pass only {t1} and agree on identical failing outputs across t2..t4
        ("c2", "t1"): _res("pass", "4"),
        ("c2", "t2"): _res("fail", "9", "AssertionError"),
        ("c2", "t3"): _res("fail", "0", "AssertionError"),
        ("c2", "t4"): _res("fail", "same", "AssertionError"),
        ("c3", "t1"): _res("pass", "4"),
        ("c3", "t2"): _res("fail", "9", "AssertionError"),
        ("c3", "t3"): _res("fail", "0", "AssertionError"),
        ("c3", "t4"): _res("fail", "same", "AssertionError"),
    }

    codet = select_with_policy("codet_sqrt", cids, tids, outcomes)
    mbr = select_with_policy("mbr_exec", cids, tids, outcomes)
    tieset = select_with_policy("pass_count_tieset", cids, tids, outcomes)

    # CodeT groups {c0, c1} together (3*sqrt(2)=4.24 > 1*sqrt(2)=1.41)
    assert codet.selected_candidate_id == "c0"
    assert codet.tied_candidate_ids == ["c0", "c1"]

    # MBR-EXEC splits c0 and c1 due to errA != errB, so modal cluster is {c2, c3}
    assert mbr.selected_candidate_id == "c2"
    assert mbr.tied_candidate_ids == ["c2", "c3"]

    # pass_count_tieset freezes {c0, c1} without reading held-out
    assert tieset.tied_candidate_ids == ["c0", "c1"]


def test_edge_case_fallbacks_empty_suite_zero_passed_and_all_crashed() -> None:
    cids = ["c0", "c1", "c2"]

    # 1. Empty selection suite (M_valid == 0)
    for policy in ("pass_count_first", "pass_count_tieset", "codet_sqrt", "mbr_exec"):
        out = select_with_policy(policy, cids, [], {})
        assert out.selection_applicable is False
        assert out.fallback_reason == "empty_selection_suite"
        assert out.selected_candidate_id == "c0"
        assert out.tied_candidate_ids == cids

    # 2. Zero tests passed by any candidate (CodeT fallback)
    all_fail_with_out = {
        (cid, "t1"): _res("fail", "wrong", "AssertionError") for cid in cids
    }
    codet_zero = select_with_policy("codet_sqrt", cids, ["t1"], all_fail_with_out)
    assert codet_zero.selection_applicable is True
    assert codet_zero.fallback_reason == "zero_tests_passed"
    assert codet_zero.selected_candidate_id == "c0"
    assert codet_zero.tied_candidate_ids == cids

    # 3. All candidates crashed / timed out (MBR-EXEC fallback)
    all_crashed = {
        (cid, "t1"): _res("timeout", None, "TimeoutError") for cid in cids
    }
    mbr_crash = select_with_policy("mbr_exec", cids, ["t1"], all_crashed)
    assert mbr_crash.selection_applicable is True
    assert mbr_crash.fallback_reason == "all_candidates_crashed"
    assert mbr_crash.selected_candidate_id == "c0"
    assert mbr_crash.tied_candidate_ids == cids
