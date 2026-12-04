"""End-to-end analysis stage (`nlp-eval analyze`) joining selection, held-out, and cost data."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlp_eval.analysis.errors import classify_tier1_error, export_tier2_annotation_packet
from nlp_eval.analysis.metrics import (
    analytical_oracle_pass_at_k,
    analytical_tieset_accuracy,
    cluster_bootstrap_ci,
    dual_denominator_accuracy,
    repair_accuracy_at_budgets,
    subset_failure_decomposition,
)
from nlp_eval.analysis.pareto import render_pareto_plot, write_summary_tables
from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.schemas import (
    CandidateRecord,
    CostRecord,
    ExecutionMatrixRecord,
    HeldOutResultRecord,
    RepairTrajectoryRecord,
    SelectionDecisionRecord,
)
from nlp_eval.storage import read_jsonl


@dataclass(frozen=True)
class AnalysisArtifacts:
    analysis_dir: Path
    summary_csv: Path
    summary_md: Path
    summary_tex: Path
    pareto_csv: Path
    tier1_csv: Path
    tier2_csv: Path
    tier2_jsonl: Path
    plot_paths: list[Path]


def run_analysis(
    config: ExperimentConfig,
    *,
    b_tasks: int = 1000,
    tier2_target_count: int = 150,
) -> AnalysisArtifacts:
    """Aggregate frozen selection, held-out, repair, and cost logs into paper-ready artifacts."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    analysis_dir = run_dir / "analysis"
    plots_dir = analysis_dir / "plots"

    tasks_by_id = {
        t.task_instance_id: t
        for t in read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    }
    candidates = read_jsonl(run_dir / "candidates.jsonl", CandidateRecord)
    decisions = read_jsonl(run_dir / "selection_decisions.jsonl", SelectionDecisionRecord)
    heldout = read_jsonl(run_dir / "heldout_results.jsonl", HeldOutResultRecord)
    costs = read_jsonl(run_dir / "cost_ledger.jsonl", CostRecord)
    matrix_path = run_dir / "execution_matrix.jsonl"
    matrix_rows = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []
    repair_path = run_dir / "repair_trajectories.jsonl"
    trajectories = (
        read_jsonl(repair_path, RepairTrajectoryRecord) if repair_path.exists() else []
    )

    cand_by_id = {c.candidate_id: c for c in candidates}
    held_cand_by_id = {h.target_id: h for h in heldout if h.target_kind == "candidate"}
    held_cp_by_id = {h.target_id: h for h in heldout if h.target_kind == "repair_checkpoint"}
    passed_cand = {cid: h.passed for cid, h in held_cand_by_id.items()}
    passed_cp = {cp_id: h.passed for cp_id, h in held_cp_by_id.items()}

    # Sampled pools per (model_id, task_instance_id)
    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c in sorted(candidates, key=lambda x: x.sample_idx):
        if c.stage == "code_gen" and c.decoding_mode == "sampled":
            pools[(c.model_id, c.task_instance_id)].append(c.candidate_id)

    # 1. Summarize offline Selection Policies across (model, regime, policy, budget_n)
    grouped_dec: dict[tuple[str, str, str, int], list[SelectionDecisionRecord]] = defaultdict(list)
    for dec in decisions:
        grouped_dec[(dec.model_id, dec.selection_regime, dec.policy, dec.budget_n)].append(dec)

    summary_rows: list[dict[str, Any]] = []
    scaling_points: list[dict[str, Any]] = []

    for (model_id, regime, policy, budget_n), group in sorted(grouped_dec.items()):
        decomp = subset_failure_decomposition(group, pools, passed_cand)

        # Group per-task scores by underlying task_id for cluster bootstrap (preserves BCB pairs!)
        per_instance_obs: list[tuple[bool, float]] = []
        scores_by_task_id: dict[str, list[float]] = defaultdict(list)
        by_inst: dict[str, list[SelectionDecisionRecord]] = defaultdict(list)
        for d in group:
            by_inst[d.task_instance_id].append(d)

        oracle_analytical_vals: list[float] = []
        for inst_id, inst_decs in sorted(by_inst.items()):
            pool_cids = pools[(model_id, inst_id)]
            c_pass = sum(1 for cid in pool_cids if passed_cand.get(cid, False))
            if budget_n <= len(pool_cids):
                oracle_analytical_vals.append(
                    analytical_oracle_pass_at_k(len(pool_cids), c_pass, budget_n)
                )
            inst_scores = [
                (
                    analytical_tieset_accuracy(d.tied_candidate_ids, passed_cand)
                    if d.policy == "pass_count_tieset"
                    else (1.0 if passed_cand.get(d.selected_candidate_id, False) else 0.0)
                )
                for d in inst_decs
            ]
            avg_score = sum(inst_scores) / len(inst_scores)
            per_instance_obs.append((inst_decs[0].selection_applicable, avg_score))
            scores_by_task_id[inst_decs[0].task_id].append(avg_score)

        dual = dual_denominator_accuracy(per_instance_obs)
        mean_acc, ci_lo, ci_hi = cluster_bootstrap_ci(
            scores_by_task_id, b_tasks=b_tasks, seed=config.seed
        )
        oracle_ana = (
            sum(oracle_analytical_vals) / len(oracle_analytical_vals)
            if oracle_analytical_vals
            else 0.0
        )

        summary_rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "policy": policy,
                "budget_n": budget_n,
                "full_accuracy": round(dual.full_accuracy, 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "applicable_accuracy": (
                    round(dual.applicable_accuracy, 4)
                    if dual.applicable_accuracy is not None
                    else ""
                ),
                "coverage": round(dual.coverage, 4),
                "oracle_analytical": round(oracle_ana, 4),
                "subset_oracle": round(decomp.subset_oracle_accuracy, 4),
                "generation_miss": round(decomp.generation_miss_rate, 4),
                "selection_failure": round(decomp.selection_failure_rate, 4),
                "wrong_consensus": round(decomp.confident_wrong_consensus_rate, 4),
            }
        )
        if policy == "codet_sqrt" and regime == "self_generated":
            scaling_points.append(
                {"series": f"{model_id} (CodeT)", "x": budget_n, "y": mean_acc}
            )

    # Also add Greedy N=1 baselines and Thinking ablation into summary_rows
    greedy_by_model: dict[str, list[CandidateRecord]] = defaultdict(list)
    for c in candidates:
        if c.decoding_mode in ("greedy", "thinking"):
            greedy_by_model[f"{c.model_id}:{c.decoding_mode}"].append(c)

    for key, c_list in sorted(greedy_by_model.items()):
        m_id, mode = key.split(":", 1)
        by_tid: dict[str, list[float]] = defaultdict(list)
        for c in c_list:
            by_tid[c.task_id].append(1.0 if passed_cand.get(c.candidate_id, False) else 0.0)
        mean_acc, ci_lo, ci_hi = cluster_bootstrap_ci(by_tid, b_tasks=b_tasks, seed=config.seed)
        summary_rows.append(
            {
                "model_id": m_id,
                "regime": mode,
                "policy": "single_attempt",
                "budget_n": 1,
                "full_accuracy": round(mean_acc, 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "applicable_accuracy": round(mean_acc, 4),
                "coverage": 1.0,
                "oracle_analytical": round(mean_acc, 4),
                "subset_oracle": round(mean_acc, 4),
                "generation_miss": round(1.0 - mean_acc, 4),
                "selection_failure": 0.0,
                "wrong_consensus": 0.0,
            }
        )

    # 2. Repair trajectory matched-budget curve (B = 1..5)
    repair_points: list[dict[str, Any]] = []
    trajs_by_mr: dict[tuple[str, str], list[RepairTrajectoryRecord]] = defaultdict(list)
    for tr in trajectories:
        trajs_by_mr[(tr.model_id, tr.selection_regime)].append(tr)
    for (m_id, reg), t_list in sorted(trajs_by_mr.items()):
        acc_by_b = repair_accuracy_at_budgets(t_list, passed_cp, budgets=(1, 2, 3, 4, 5))
        for b, acc in acc_by_b.items():
            repair_points.append({"series": f"{m_id} repair ({reg})", "x": b, "y": acc})

    # 3. Cost aggregation (FLOPs, USD, tokens, API latency + sandbox CPU time)
    cost_by_model_stage: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "usd": 0.0,
            "flops": 0.0,
            "has_flops": 0.0,
            "prompt_tokens": 0.0,
            "completion_tokens": 0.0,
            "reasoning_tokens": 0.0,
            "api_latency_ms": 0.0,
        }
    )
    for cr in costs:
        slot = cost_by_model_stage[(cr.model_id, cr.stage)]
        usd = cr.gateway_reported_usd if cr.gateway_reported_usd is not None else cr.snapshot_usd
        slot["usd"] += usd
        if cr.estimated_flops is not None:
            slot["flops"] += cr.estimated_flops
            slot["has_flops"] = 1.0
        slot["prompt_tokens"] += cr.prompt_tokens
        slot["completion_tokens"] += cr.completion_tokens
        slot["reasoning_tokens"] += cr.reasoning_tokens
        slot["api_latency_ms"] += cr.latency_ms

    sandbox_ms_by_model: dict[str, int] = defaultdict(int)
    for mr in matrix_rows:
        sandbox_ms_by_model[mr.model_id] += mr.result.duration_ms
    for hr in heldout:
        sandbox_ms_by_model[hr.model_id] += hr.result.duration_ms

    pareto_rows: list[dict[str, Any]] = []
    pareto_flops_pts: list[dict[str, Any]] = []
    pareto_usd_pts: list[dict[str, Any]] = []

    models_seen = sorted({c.model_id for c in candidates})
    for m_id in models_seen:
        total_usd = sum(
            v["usd"] for (mid, _), v in cost_by_model_stage.items() if mid == m_id
        )
        total_flops = sum(
            v["flops"] for (mid, _), v in cost_by_model_stage.items() if mid == m_id
        )
        has_flops = any(
            v["has_flops"] > 0 for (mid, _), v in cost_by_model_stage.items() if mid == m_id
        )
        total_tokens = int(
            sum(
                v["prompt_tokens"] + v["completion_tokens"]
                for (mid, _), v in cost_by_model_stage.items()
                if mid == m_id
            )
        )
        api_ms = int(
            sum(
                v["api_latency_ms"] for (mid, _), v in cost_by_model_stage.items() if mid == m_id
            )
        )
        # Representative accuracy: highest budget codet_sqrt self_generated, else greedy single
        m_summary = [r for r in summary_rows if r["model_id"] == m_id]
        best_acc = max((float(r["full_accuracy"]) for r in m_summary), default=0.0)
        pareto_rows.append(
            {
                "model_id": m_id,
                "best_accuracy": round(best_acc, 4),
                "total_usd": round(total_usd, 6),
                "total_flops": round(total_flops, 2) if has_flops else "",
                "total_tokens": total_tokens,
                "api_latency_ms": api_ms,
                "sandbox_cpu_ms": sandbox_ms_by_model[m_id],
            }
        )
        pareto_usd_pts.append({"series": m_id, "x": total_usd, "y": best_acc})
        if has_flops:
            pareto_flops_pts.append({"series": m_id, "x": total_flops, "y": best_acc})

    # 4. Tier-1 error breakdown & Tier-2 blinded annotation packet
    sel_pass_by_cand: dict[str, bool] = {}
    cand_matrix: dict[str, list[ExecutionMatrixRecord]] = defaultdict(list)
    for mr in matrix_rows:
        cand_matrix[mr.candidate_id].append(mr)
    for cid, mrs in cand_matrix.items():
        sel_pass_by_cand[cid] = all(r.result.status == "pass" for r in mrs)

    tier1_counts: Counter[tuple[str, str]] = Counter()
    failure_packet_inputs: list[dict[str, Any]] = []
    for h in heldout:
        if h.target_kind != "candidate":
            continue
        cand = cand_by_id.get(h.target_id)
        if cand is None:
            continue
        t1 = classify_tier1_error(
            cand,
            h,
            passed_all_selection_tests=sel_pass_by_cand.get(cand.candidate_id),
        )
        tier1_counts[(h.model_id, t1)] += 1
        if t1 not in ("L0_pass", "infra_error"):
            task = tasks_by_id.get(h.task_instance_id)
            failure_packet_inputs.append(
                {
                    "benchmark": h.benchmark,
                    "task_instance_id": h.task_instance_id,
                    "candidate_id": cand.candidate_id,
                    "tier1_class": t1,
                    "failure_type": "candidate_failure",
                    "prompt": task.prompt if task else "",
                    "selected_code": cand.sanitized_code,
                    "selection_summary": (
                        f"selection_all_passed={sel_pass_by_cand.get(cand.candidate_id)}"
                    ),
                    "heldout_stderr": h.result.stderr_tail[:500],
                }
            )

    tier1_rows = [
        {"model_id": m_id, "tier1_class": cls, "count": cnt}
        for (m_id, cls), cnt in sorted(tier1_counts.items())
    ]

    summary_csv, summary_md, summary_tex = write_summary_tables(
        summary_rows, out_dir=analysis_dir, stem="summary_accuracy"
    )
    pareto_csv, _, _ = write_summary_tables(
        pareto_rows, out_dir=analysis_dir, stem="pareto_cost"
    )
    tier1_csv, _, _ = write_summary_tables(
        tier1_rows, out_dir=analysis_dir, stem="tier1_errors"
    )

    tier2_csv = analysis_dir / "tier2_annotation_packet.csv"
    tier2_jsonl = analysis_dir / "tier2_annotation_packet.jsonl"
    export_tier2_annotation_packet(
        failure_packet_inputs,
        tier2_csv,
        tier2_jsonl,
        target_count=tier2_target_count,
        seed=config.seed,
    )

    plot_paths = [
        render_pareto_plot(
            scaling_points,
            x_key="x",
            y_key="y",
            x_label="Sample Budget N",
            title="Test-Time Scaling (Accuracy vs N)",
            out_path=plots_dir / "scaling_vs_n.png",
        ),
        render_pareto_plot(
            pareto_flops_pts,
            x_key="x",
            y_key="y",
            x_label="Estimated Inference FLOPs",
            title="Pareto Frontier: Accuracy vs FLOPs (Open Models)",
            out_path=plots_dir / "pareto_flops.png",
        ),
        render_pareto_plot(
            pareto_usd_pts,
            x_key="x",
            y_key="y",
            x_label="Verified API Cost (USD)",
            title="Pareto Frontier: Accuracy vs USD",
            out_path=plots_dir / "pareto_usd.png",
        ),
        render_pareto_plot(
            [*repair_points, *[p for p in scaling_points if p["x"] <= 5]],
            x_key="x",
            y_key="y",
            x_label="Authorized Attempt Budget (1..5)",
            title="Sequential Repair vs Parallel Best-of-N",
            out_path=plots_dir / "repair_vs_parallel.png",
        ),
    ]

    return AnalysisArtifacts(
        analysis_dir=analysis_dir,
        summary_csv=summary_csv,
        summary_md=summary_md,
        summary_tex=summary_tex,
        pareto_csv=pareto_csv,
        tier1_csv=tier1_csv,
        tier2_csv=tier2_csv,
        tier2_jsonl=tier2_jsonl,
        plot_paths=plot_paths,
    )
