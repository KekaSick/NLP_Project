"""Statistical estimation, analytical Oracle@k, repair budgets, and task_id cluster bootstrap."""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nlp_eval.schemas import RepairTrajectoryRecord, SelectionDecisionRecord


def analytical_oracle_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n:
        raise ValueError(f"Invalid parameters for pass@k: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def analytical_tieset_accuracy(
    tied_candidate_ids: Sequence[str],
    passed_by_id: Mapping[str, bool],
) -> float:
    """Exact expected accuracy under uniform random tie-breaking: c / t."""
    if not tied_candidate_ids:
        return 0.0
    correct = sum(1 for cid in tied_candidate_ids if passed_by_id.get(cid, False))
    return correct / len(tied_candidate_ids)


def repair_accuracy_at_budgets(
    trajectories: Sequence[RepairTrajectoryRecord],
    passed_by_checkpoint_id: Mapping[str, bool],
    *,
    budgets: Sequence[int] = (1, 2, 3, 4, 5),
) -> dict[int, float]:
    """Compute repair accuracy at fixed authorized attempt budgets with early-stop carry-forward."""
    if not trajectories:
        return {b: 0.0 for b in budgets}
    out: dict[int, float] = {}
    for b in budgets:
        target_turn = max(0, b - 1)
        hits = 0
        for traj in trajectories:
            effective_turn = min(target_turn, traj.stop_turn)
            cp_id = f"{traj.trajectory_id}::turn{effective_turn}"
            if passed_by_checkpoint_id.get(cp_id, False):
                hits += 1
        out[b] = hits / len(trajectories)
    return out


@dataclass(frozen=True)
class DualDenominatorMetrics:
    full_accuracy: float
    applicable_accuracy: float | None
    coverage: float
    total_count: int
    applicable_count: int


def dual_denominator_accuracy(
    observations: Sequence[tuple[bool, float]],
) -> DualDenominatorMetrics:
    """Report both full-benchmark accuracy (fallback included) and M_valid > 0 subset accuracy."""
    total = len(observations)
    if total == 0:
        return DualDenominatorMetrics(0.0, None, 0.0, 0, 0)
    full_acc = sum(score for _, score in observations) / total
    applicable_scores = [score for is_app, score in observations if is_app]
    app_count = len(applicable_scores)
    app_acc = (sum(applicable_scores) / app_count) if app_count > 0 else None
    return DualDenominatorMetrics(
        full_accuracy=full_acc,
        applicable_accuracy=app_acc,
        coverage=app_count / total,
        total_count=total,
        applicable_count=app_count,
    )


def cluster_bootstrap_ci(
    rows_by_task_id: Mapping[str, Sequence[float]],
    *,
    b_tasks: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Cluster bootstrap 95% CI resampling underlying task_id units (preserving BCB pairs)."""
    task_ids = sorted(rows_by_task_id.keys())
    if not task_ids:
        return 0.0, 0.0, 0.0

    def _mean_for_ids(sampled_ids: Sequence[str]) -> float:
        total_sum = 0.0
        total_n = 0
        for tid in sampled_ids:
            vals = rows_by_task_id[tid]
            total_sum += sum(vals)
            total_n += len(vals)
        return total_sum / total_n if total_n > 0 else 0.0

    point = _mean_for_ids(task_ids)
    rng = random.Random(seed)
    n_clusters = len(task_ids)
    boot_means = sorted(
        _mean_for_ids([task_ids[rng.randrange(n_clusters)] for _ in range(n_clusters)])
        for _ in range(b_tasks)
    )
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (b_tasks - 1))))
    hi_idx = min(b_tasks - 1, int(math.ceil((1.0 - alpha / 2.0) * (b_tasks - 1))))
    return point, boot_means[lo_idx], boot_means[hi_idx]


def cluster_bootstrap_paired_diff(
    diffs_by_task_id: Mapping[str, Sequence[float]],
    *,
    b_tasks: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap CI for contrasts (small@N - large@1, Complete - Instruct)."""
    return cluster_bootstrap_ci(diffs_by_task_id, b_tasks=b_tasks, seed=seed, alpha=alpha)


def exact_mcnemar_test(n10: int, n01: int) -> float:
    """Exact two-sided conditional McNemar p-value via binomial(k=n10+n01, p=0.5)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n10={n10}, n01={n01}")
    k = n10 + n01
    if k == 0:
        return 1.0
    m = min(n10, n01)
    tail = sum(math.comb(k, i) for i in range(m + 1)) / (2.0**k)
    return min(1.0, 2.0 * tail)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        step_p = min(1.0, (m - rank) * float(pval))
        running_max = max(running_max, step_p)
        adjusted[orig_idx] = running_max
    return adjusted


@dataclass(frozen=True)
class SubsetFailureDecomposition:
    selected_accuracy: float
    subset_oracle_accuracy: float
    generation_miss_rate: float
    selection_failure_rate: float
    confident_wrong_consensus_rate: float
    subset_count: int


def subset_failure_decomposition(
    decisions: Sequence[SelectionDecisionRecord],
    pool_cids_by_key: Mapping[tuple[str, str], Sequence[str]],
    passed_by_id: Mapping[str, bool],
) -> SubsetFailureDecomposition:
    """Compute Generation Miss vs Selection Failure on the exact same subsets S as selector."""
    if not decisions:
        return SubsetFailureDecomposition(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    sel_sum = 0.0
    oracle_sum = 0.0
    gen_miss_sum = 0.0
    sel_fail_sum = 0.0
    cwc_sum = 0.0

    for dec in decisions:
        pool = pool_cids_by_key[(dec.model_id, dec.task_instance_id)]
        subset_cids = [pool[i] for i in dec.subsample_indices]
        oracle_bin = 1.0 if any(passed_by_id.get(cid, False) for cid in subset_cids) else 0.0
        if dec.policy == "pass_count_tieset":
            sel_score = analytical_tieset_accuracy(dec.tied_candidate_ids, passed_by_id)
        else:
            sel_score = 1.0 if passed_by_id.get(dec.selected_candidate_id, False) else 0.0

        sel_sum += sel_score
        oracle_sum += oracle_bin
        if oracle_bin == 0.0:
            gen_miss_sum += 1.0
        else:
            sel_fail = max(0.0, 1.0 - sel_score)
            sel_fail_sum += sel_fail
            if sel_fail > 0.0 and dec.selected_in_modal_cluster is True:
                cwc_sum += sel_fail

    n = float(len(decisions))
    return SubsetFailureDecomposition(
        selected_accuracy=sel_sum / n,
        subset_oracle_accuracy=oracle_sum / n,
        generation_miss_rate=gen_miss_sum / n,
        selection_failure_rate=sel_fail_sum / n,
        confident_wrong_consensus_rate=cwc_sum / n,
        subset_count=len(decisions),
    )
