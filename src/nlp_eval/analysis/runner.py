"""End-to-end analysis stage (`nlp-eval analyze`) joining selection, held-out, and cost data."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nlp_eval.analysis.errors import classify_tier1_error, export_tier2_annotation_packet
from nlp_eval.analysis.metrics import (
    SubsetFailureDecomposition,
    analytical_oracle_pass_at_k,
    analytical_tieset_accuracy,
    cluster_bootstrap_ci,
    cluster_bootstrap_paired_diff,
    dual_denominator_accuracy,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    repair_accuracy_at_budgets,
)
from nlp_eval.analysis.pareto import render_pareto_plot, write_summary_tables
from nlp_eval.analysis.reward_hacking import audit_repair_trajectories
from nlp_eval.config import ExperimentConfig
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.schemas import (
    CandidateRecord,
    CostRecord,
    ExecutionMatrixRecord,
    HeldOutResultRecord,
    RepairTrajectoryRecord,
    SelectionTestRecord,
)
from nlp_eval.storage import read_jsonl


@dataclass(frozen=True)
class AnalysisArtifacts:
    analysis_dir: Path
    summary_csv: Path
    summary_md: Path
    summary_tex: Path
    summary_by_benchmark_csv: Path
    paired_contrasts_csv: Path
    pareto_csv: Path
    tier1_csv: Path
    reward_hacking_audit_csv: Path
    reward_hacking_summary_csv: Path
    tier2_csv: Path
    tier2_jsonl: Path
    tier2_blinding_key_csv: Path
    plot_paths: list[Path]


def _cost_usd(cr: CostRecord) -> float:
    # Preserve official catalog list USD (snapshot_usd) when subscription gateways report cost=0.0
    if cr.gateway_reported_usd is not None and (
        cr.gateway_reported_usd > 0.0 or cr.snapshot_usd == 0.0
    ):
        return cr.gateway_reported_usd
    return cr.snapshot_usd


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
    heldout = read_jsonl(run_dir / "heldout_results.jsonl", HeldOutResultRecord)
    costs = read_jsonl(run_dir / "cost_ledger.jsonl", CostRecord)
    matrix_path = run_dir / "execution_matrix.jsonl"
    matrix_rows = read_jsonl(matrix_path, ExecutionMatrixRecord) if matrix_path.exists() else []
    repair_path = run_dir / "repair_trajectories.jsonl"
    trajectories = (
        read_jsonl(repair_path, RepairTrajectoryRecord) if repair_path.exists() else []
    )
    sel_tests_path = run_dir / "selection_tests.jsonl"
    self_tests = (
        read_jsonl(sel_tests_path, SelectionTestRecord) if sel_tests_path.exists() else []
    )
    self_tests_by_key: dict[tuple[str, str], list[SelectionTestRecord]] = defaultdict(list)
    for st in self_tests:
        if st.ast_valid and st.model_id is not None:
            self_tests_by_key[(st.model_id, st.task_instance_id)].append(st)

    arch_by_model: dict[str, str] = {m.model_id: m.architecture_type for m in config.models}
    billing_by_model: dict[str, str] = {m.model_id: m.billing_mode for m in config.models}
    quant_by_model: dict[str, str] = {
        m.model_id: (m.quantization_pin or "unknown") for m in config.models
    }
    reasoning_mode_by_model: dict[str, str] = {
        m.model_id: m.reasoning_mode for m in config.models
    }
    reasoning_effort_by_model: dict[str, str | None] = {
        m.model_id: m.reasoning_effort for m in config.models
    }

    def _single_attempt_decoding_label(model_id: str, mode: str) -> str:
        """Distinguish stochastic native-reasoning N=1 from deterministic greedy T=0."""
        if mode == "greedy" and reasoning_mode_by_model.get(model_id) == "native":
            eff = reasoning_effort_by_model.get(model_id) or "medium"
            return f"native_{eff}_n1"
        return f"{mode}_n1"

    def _cost_efficiency_cols(
        model_id: str,
        method_usd: float,
        method_tokens: int,
        solved_count: float,
        *,
        task_count: int = 0,
        api_latency_ms: int = 0,
        sandbox_duration_ms: int = 0,
        greedy_usd: float | None = None,
    ) -> dict[str, Any]:
        bmode = billing_by_model.get(model_id, "per_token")
        cash_usd = 0.0 if bmode == "subscription_quota" else method_usd
        usd_per_solved = round(method_usd / solved_count, 6) if solved_count > 1e-9 else ""
        tok_per_solved = round(method_tokens / solved_count, 2) if solved_count > 1e-9 else ""
        usd_per_task = round(method_usd / task_count, 6) if task_count > 0 else ""
        cost_mult = (
            round(method_usd / greedy_usd, 3)
            if greedy_usd is not None and greedy_usd > 1e-12
            else ""
        )
        return {
            "quantization": quant_by_model.get(model_id, "unknown"),
            "billing_mode": bmode,
            "cash_usd": round(cash_usd, 6),
            "usd_per_task": usd_per_task,
            "usd_per_solved_task": usd_per_solved,
            "tokens_per_solved_task": tok_per_solved,
            "cost_multiplier_vs_greedy": cost_mult,
            "aggregate_api_latency_ms": int(api_latency_ms),
            "sandbox_duration_ms": int(sandbox_duration_ms),
        }

    cand_by_id = {c.candidate_id: c for c in candidates}
    held_cand_by_id = {h.target_id: h for h in heldout if h.target_kind == "candidate"}
    held_cp_by_id = {h.target_id: h for h in heldout if h.target_kind == "repair_checkpoint"}

    # Fix #7c: Exclude infra_error rows from accuracy denominators and track count explicitly!
    infra_cand_ids = {
        cid for cid, h in held_cand_by_id.items() if h.result.status == "infra_error"
    }
    infra_cp_ids = {
        cp_id for cp_id, h in held_cp_by_id.items() if h.result.status == "infra_error"
    }
    passed_cand = {
        cid: h.passed for cid, h in held_cand_by_id.items() if cid not in infra_cand_ids
    }
    passed_cp = {
        cp_id: h.passed for cp_id, h in held_cp_by_id.items() if cp_id not in infra_cp_ids
    }

    # Index ALL costs per cache_key (preserving retried/ambiguous charges!) and latency
    costs_by_cache_key: dict[str, list[CostRecord]] = defaultdict(list)
    for cr in costs:
        costs_by_cache_key[cr.cache_key].append(cr)

    test_gen_cost_by_model: dict[str, tuple[float, float, bool, int, int]] = defaultdict(
        lambda: (0.0, 0.0, False, 0, 0)
    )
    for cr in costs:
        if cr.stage == "test_gen":
            u, fl, has_fl, tok, lat = test_gen_cost_by_model[cr.model_id]
            test_gen_cost_by_model[cr.model_id] = (
                u + _cost_usd(cr),
                fl + (cr.estimated_flops or 0.0),
                has_fl or (cr.estimated_flops is not None),
                tok + cr.prompt_tokens + cr.completion_tokens,
                lat + cr.latency_ms,
            )

    # Pre-aggregate sandbox execution time strictly for sampled pool candidates (not greedy N=1)
    sandbox_ms_by_ms: dict[tuple[str, str], int] = defaultdict(int)
    for mr in matrix_rows:
        cand_m = cand_by_id.get(mr.candidate_id)
        if cand_m is None or cand_m.decoding_mode != "sampled":
            continue
        sandbox_ms_by_ms[(mr.model_id, mr.test_source)] += int(mr.result.duration_ms)

    def _sandbox_ms_for_regime(model_id: str, regime: str, scale: float) -> int:
        if regime == "combined":
            raw_ms = sandbox_ms_by_ms.get((model_id, "native_visible"), 0) + sandbox_ms_by_ms.get(
                (model_id, "self_generated"), 0
            )
        else:
            raw_ms = sandbox_ms_by_ms.get((model_id, regime), 0)
        return int(round(raw_ms * scale))

    # Sampled pools per (model_id, task_instance_id)
    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c in sorted(candidates, key=lambda x: x.sample_idx):
        if c.stage == "code_gen" and c.decoding_mode == "sampled":
            pools[(c.model_id, c.task_instance_id)].append(c.candidate_id)

    # Helper to compute exact USD, FLOPs, tokens, and API latency (+ optional self-test cost)
    def _method_cost_for_candidates(
        model_id: str,
        cids: list[str],
        *,
        scale_factor: float = 1.0,
        include_test_gen: bool = False,
    ) -> tuple[float, float | None, int, int]:
        usd = 0.0
        flops = 0.0
        has_flops = False
        tokens = 0
        latency_ms = 0
        for cid in cids:
            cand = cand_by_id.get(cid)
            if cand is None:
                continue
            for cr in costs_by_cache_key.get(cand.cache_key, []):
                usd += _cost_usd(cr) * scale_factor
                tokens += int((cr.prompt_tokens + cr.completion_tokens) * scale_factor)
                latency_ms += int(round(cr.latency_ms * scale_factor))
                if cr.estimated_flops is not None:
                    flops += cr.estimated_flops * scale_factor
                    has_flops = True
        if include_test_gen:
            tu, tfl, thf, ttok, tlat = test_gen_cost_by_model[model_id]
            usd += tu
            tokens += ttok
            latency_ms += tlat
            if thf:
                flops += tfl
                has_flops = True
        return usd, (flops if has_flops else None), tokens, latency_ms

    # Precompute greedy N=1 USD per model so Pareto rows can report cost_multiplier_vs_greedy
    greedy_usd_by_model: dict[str, float] = {}
    for m_id in sorted({c.model_id for c in candidates}):
        g_cids = [
            c.candidate_id
            for c in candidates
            if c.model_id == m_id
            and c.decoding_mode == "greedy"
            and c.candidate_id not in infra_cand_ids
        ]
        if g_cids:
            g_usd, _, _, _ = _method_cost_for_candidates(m_id, g_cids, include_test_gen=False)
            greedy_usd_by_model[m_id] = g_usd

    # 1. Stream offline Selection Decisions in O(1) RAM across (model, regime, policy, budget_n)
    @dataclass
    class _GroupAccum:
        infra_excluded: int = 0
        subset_count: int = 0
        sel_sum: float = 0.0
        oracle_sum: float = 0.0
        gen_miss_sum: float = 0.0
        sel_fail_sum: float = 0.0
        cwc_sum: float = 0.0
        # inst_id -> [score_sum, score_count, selection_applicable, task_id]
        by_inst: dict[str, list[Any]] = field(default_factory=dict)

    group_accums: dict[tuple[str, str, str, int], _GroupAccum] = defaultdict(_GroupAccum)
    max_n_by_mr_all: dict[tuple[str, str], int] = {}
    codet_sub0_rows: list[tuple[str, str, int, str, str, list[int], bool | None]] = []

    decisions_path = run_dir / "selection_decisions.jsonl"
    if decisions_path.exists():
        has_infra = bool(infra_cand_ids)
        with decisions_path.open("r", encoding="utf-8") as dec_handle:
            for line_no, raw_line in enumerate(dec_handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    d = json.loads(stripped)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid record at {decisions_path}:{line_no}: {exc}"
                    ) from exc

                model_id = d["model_id"]
                regime = d["selection_regime"]
                policy = d["policy"]
                budget_n = int(d["budget_n"])
                inst_id = d["task_instance_id"]
                sel_cid = d["selected_candidate_id"]
                sub_indices = d["subsample_indices"]
                in_modal = d.get("selected_in_modal_cluster")

                if policy == "codet_sqrt":
                    mr_key = (model_id, regime)
                    if budget_n > max_n_by_mr_all.get(mr_key, 0):
                        max_n_by_mr_all[mr_key] = budget_n
                    if int(d["subsample_id"]) == 0:
                        codet_sub0_rows.append(
                            (model_id, regime, budget_n, inst_id, sel_cid, sub_indices, in_modal)
                        )

                g = group_accums[(model_id, regime, policy, budget_n)]
                pool_cids = pools.get((model_id, inst_id), [])
                sub_cids = [pool_cids[i] for i in sub_indices]
                if has_infra and any(cid in infra_cand_ids for cid in sub_cids):
                    g.infra_excluded += 1
                    continue

                if policy == "pass_count_tieset":
                    sel_score = analytical_tieset_accuracy(d["tied_candidate_ids"], passed_cand)
                else:
                    sel_score = 1.0 if passed_cand.get(sel_cid, False) else 0.0

                oracle_bin = 1.0 if any(passed_cand.get(cid, False) for cid in sub_cids) else 0.0
                g.subset_count += 1
                g.sel_sum += sel_score
                g.oracle_sum += oracle_bin
                if oracle_bin == 0.0:
                    g.gen_miss_sum += 1.0
                else:
                    sel_fail = max(0.0, 1.0 - sel_score)
                    g.sel_fail_sum += sel_fail
                    if sel_fail > 0.0 and in_modal is True:
                        g.cwc_sum += sel_fail

                inst_acc = g.by_inst.get(inst_id)
                if inst_acc is None:
                    g.by_inst[inst_id] = [
                        sel_score,
                        1,
                        bool(d["selection_applicable"]),
                        d["task_id"],
                    ]
                else:
                    inst_acc[0] += sel_score
                    inst_acc[1] += 1

    summary_rows: list[dict[str, Any]] = []
    by_benchmark_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    pareto_flops_pts: list[dict[str, Any]] = []
    pareto_usd_pts: list[dict[str, Any]] = []
    scaling_points: list[dict[str, Any]] = []

    # Plot the predeclared primary regime (`combined`), falling back to `self_generated` if absent
    primary_plot_regime = (
        "combined"
        if any(reg == "combined" for (_, reg, pol, _) in group_accums if pol == "codet_sqrt")
        else "self_generated"
    )
    primary_plot_tag = "CodeT combined" if primary_plot_regime == "combined" else "CodeT self"

    # Track per-task-instance scores per method for paired contrasts & matched-denominator repair
    method_inst_scores: dict[tuple[str, str, str, int], dict[str, float]] = {}

    for (model_id, regime, policy, budget_n), g in sorted(group_accums.items()):
        infra_excluded = g.infra_excluded
        if g.subset_count > 0:
            n_sub = float(g.subset_count)
            decomp = SubsetFailureDecomposition(
                selected_accuracy=g.sel_sum / n_sub,
                subset_oracle_accuracy=g.oracle_sum / n_sub,
                generation_miss_rate=g.gen_miss_sum / n_sub,
                selection_failure_rate=g.sel_fail_sum / n_sub,
                confident_wrong_consensus_rate=g.cwc_sum / n_sub,
                subset_count=g.subset_count,
            )
        else:
            decomp = SubsetFailureDecomposition(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        per_instance_obs: list[tuple[bool, float]] = []
        scores_by_task_id: dict[str, list[float]] = defaultdict(list)
        inst_score_map: dict[str, float] = {}

        oracle_analytical_vals: list[float] = []
        strata_scores: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        all_pool_cids_for_method: list[str] = []
        pool_size_ref = 1

        for inst_id, inst_acc in sorted(g.by_inst.items()):
            pool_cids = [
                cid for cid in pools[(model_id, inst_id)] if cid not in infra_cand_ids
            ]
            all_pool_cids_for_method.extend(pool_cids)
            pool_size_ref = max(pool_size_ref, len(pool_cids))
            c_pass = sum(1 for cid in pool_cids if passed_cand.get(cid, False))
            if budget_n <= len(pool_cids):
                oracle_analytical_vals.append(
                    analytical_oracle_pass_at_k(len(pool_cids), c_pass, budget_n)
                )
            avg_score = inst_acc[0] / inst_acc[1]
            inst_score_map[inst_id] = avg_score
            per_instance_obs.append((inst_acc[2], avg_score))
            scores_by_task_id[inst_acc[3]].append(avg_score)

            task = tasks_by_id.get(inst_id)
            if task is not None:
                strata_scores[(task.benchmark, task.variant)][task.task_id].append(avg_score)

        method_inst_scores[(model_id, regime, policy, budget_n)] = inst_score_map
        dual = dual_denominator_accuracy(per_instance_obs)
        mean_acc, ci_lo, ci_hi = cluster_bootstrap_ci(
            scores_by_task_id, b_tasks=b_tasks, seed=config.seed
        )
        oracle_ana = (
            sum(oracle_analytical_vals) / len(oracle_analytical_vals)
            if oracle_analytical_vals
            else 0.0
        )

        # Method-specific cost: N / pool_size of sampled gen; test_gen & sandbox apply only for N>1
        scale = min(1.0, budget_n / float(pool_size_ref))
        uses_selection_tests = budget_n > 1
        m_usd, m_flops, m_tokens, m_api_ms = _method_cost_for_candidates(
            model_id,
            all_pool_cids_for_method,
            scale_factor=scale,
            include_test_gen=(
                uses_selection_tests and regime in ("self_generated", "combined")
            ),
        )
        m_sandbox_ms = (
            _sandbox_ms_for_regime(model_id, regime, scale) if uses_selection_tests else 0
        )

        summary_rows.append(
            {
                "model_id": model_id,
                "quantization": quant_by_model.get(model_id, "unknown"),
                "decoding_label": f"sampled_n{budget_n}",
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
                "infra_excluded": infra_excluded,
            }
        )

        # Benchmark/variant stratified breakdown (Fix #10)
        for (bench, variant), tid_map in sorted(strata_scores.items()):
            b_mean, b_lo, b_hi = cluster_bootstrap_ci(tid_map, b_tasks=b_tasks, seed=config.seed)
            by_benchmark_rows.append(
                {
                    "benchmark": bench,
                    "variant": variant,
                    "model_id": model_id,
                    "regime": regime,
                    "policy": policy,
                    "budget_n": budget_n,
                    "accuracy": round(b_mean, 4),
                    "ci95_low": round(b_lo, 4),
                    "ci95_high": round(b_hi, 4),
                    "task_count": len(tid_map),
                }
            )

        # Honest per-method Pareto point (Fix #8 — no post-hoc max across methods!)
        method_label = f"{model_id}:{regime}:{policy}:N={budget_n}"
        solved_est = sum(inst_score_map.values())
        m_arch = arch_by_model.get(model_id, "dense")
        pareto_rows.append(
            {
                "method": method_label,
                "model_id": model_id,
                "architecture_type": m_arch,
                "decoding_label": f"sampled_n{budget_n}",
                "regime": regime,
                "policy": policy,
                "budget_n": budget_n,
                "accuracy": round(mean_acc, 4),
                "method_usd": round(m_usd, 6),
                "method_flops": round(m_flops, 2) if m_flops is not None else "",
                "method_tokens": m_tokens,
                **_cost_efficiency_cols(
                    model_id,
                    m_usd,
                    m_tokens,
                    solved_est,
                    task_count=len(inst_score_map),
                    api_latency_ms=m_api_ms,
                    sandbox_duration_ms=m_sandbox_ms,
                    greedy_usd=greedy_usd_by_model.get(model_id),
                ),
            }
        )
        if policy == "codet_sqrt" and regime == primary_plot_regime:
            scaling_points.append(
                {
                    "series": f"{model_id} [{m_arch}] ({primary_plot_tag})",
                    "arch": m_arch,
                    "x": budget_n,
                    "y": mean_acc,
                }
            )
            pareto_usd_pts.append(
                {
                    "series": f"{model_id} [{m_arch}] ({primary_plot_tag})",
                    "arch": m_arch,
                    "x": m_usd,
                    "y": mean_acc,
                }
            )
            if m_flops is not None:
                pareto_flops_pts.append(
                    {
                        "series": f"{model_id} [{m_arch}] ({primary_plot_tag})",
                        "arch": m_arch,
                        "x": m_flops,
                        "y": mean_acc,
                    }
                )

    # 2. Single-attempt baselines (Greedy N=1 and Thinking N=1)
    single_by_key: dict[tuple[str, str], list[CandidateRecord]] = defaultdict(list)
    for c in candidates:
        if c.decoding_mode in ("greedy", "thinking"):
            single_by_key[(c.model_id, c.decoding_mode)].append(c)

    single_inst_scores: dict[tuple[str, str], dict[str, float]] = {}
    for (m_id, mode), c_list in sorted(single_by_key.items()):
        clean_cands = [c for c in c_list if c.candidate_id not in infra_cand_ids]
        infra_cnt = len(c_list) - len(clean_cands)
        by_tid: dict[str, list[float]] = defaultdict(list)
        strata_single: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        s_map: dict[str, float] = {}
        for c in clean_cands:
            score = 1.0 if passed_cand.get(c.candidate_id, False) else 0.0
            s_map[c.task_instance_id] = score
            by_tid[c.task_id].append(score)
            strata_single[(c.benchmark, c.variant)][c.task_id].append(score)
        single_inst_scores[(m_id, mode)] = s_map

        mean_acc, ci_lo, ci_hi = cluster_bootstrap_ci(by_tid, b_tasks=b_tasks, seed=config.seed)
        s_usd, s_flops, s_tokens, s_api_ms = _method_cost_for_candidates(
            m_id, [c.candidate_id for c in clean_cands], include_test_gen=False
        )
        s_decoding_label = _single_attempt_decoding_label(m_id, mode)
        summary_rows.append(
            {
                "model_id": m_id,
                "quantization": quant_by_model.get(m_id, "unknown"),
                "decoding_label": s_decoding_label,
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
                "infra_excluded": infra_cnt,
            }
        )
        for (bench, variant), tid_map in sorted(strata_single.items()):
            bm, blo, bhi = cluster_bootstrap_ci(tid_map, b_tasks=b_tasks, seed=config.seed)
            by_benchmark_rows.append(
                {
                    "benchmark": bench,
                    "variant": variant,
                    "model_id": m_id,
                    "regime": mode,
                    "policy": "single_attempt",
                    "budget_n": 1,
                    "accuracy": round(bm, 4),
                    "ci95_low": round(blo, 4),
                    "ci95_high": round(bhi, 4),
                    "task_count": len(tid_map),
                }
            )
        s_arch = arch_by_model.get(m_id, "dense")
        s_solved = sum(s_map.values())
        s_series_mode = (
            f"native {reasoning_effort_by_model.get(m_id) or 'medium'} N=1"
            if s_decoding_label.startswith("native_")
            else f"{mode} N=1"
        )
        pareto_rows.append(
            {
                "method": f"{m_id}:{mode}:single_attempt:N=1",
                "model_id": m_id,
                "architecture_type": s_arch,
                "decoding_label": s_decoding_label,
                "regime": mode,
                "policy": "single_attempt",
                "budget_n": 1,
                "accuracy": round(mean_acc, 4),
                "method_usd": round(s_usd, 6),
                "method_flops": round(s_flops, 2) if s_flops is not None else "",
                "method_tokens": s_tokens,
                **_cost_efficiency_cols(
                    m_id,
                    s_usd,
                    s_tokens,
                    s_solved,
                    task_count=len(s_map),
                    api_latency_ms=s_api_ms,
                    sandbox_duration_ms=0,
                    greedy_usd=greedy_usd_by_model.get(m_id),
                ),
            }
        )
        pareto_usd_pts.append(
            {
                "series": f"{m_id} [{s_arch}] ({s_series_mode})",
                "arch": s_arch,
                "x": s_usd,
                "y": mean_acc,
            }
        )
        if s_flops is not None:
            pareto_flops_pts.append(
                {
                    "series": f"{m_id} [{s_arch}] ({s_series_mode})",
                    "arch": s_arch,
                    "x": s_flops,
                    "y": mean_acc,
                }
            )

    # 3. Repair trajectories with matched task_instance_id denominator vs parallel (Fix #8 & #10)
    repair_plot_pts: list[dict[str, Any]] = []
    trajs_by_mr: dict[tuple[str, str], list[RepairTrajectoryRecord]] = defaultdict(list)
    for tr in trajectories:
        trajs_by_mr[(tr.model_id, tr.selection_regime)].append(tr)

    for (m_id, reg), t_list in sorted(trajs_by_mr.items()):
        clean_trajs = [
            tr
            for tr in t_list
            if not any(
                f"{tr.trajectory_id}::turn{cp.turn}" in infra_cp_ids for cp in tr.checkpoints
            )
        ]
        matched_inst_ids = {tr.task_instance_id for tr in clean_trajs}
        acc_by_b = repair_accuracy_at_budgets(clean_trajs, passed_cp, budgets=(1, 2, 3, 4, 5))

        for b, acc in acc_by_b.items():
            # Charge realized greedy + repair turn costs up to turn <= b-1
            # (plus self-test generation cost when regime == self_generated).
            rep_usd = 0.0
            rep_flops = 0.0
            has_rep_flops = False
            rep_tokens = 0
            rep_api_ms = 0
            for tr in clean_trajs:
                for cp in tr.checkpoints:
                    if cp.turn <= b - 1:
                        for cr in costs_by_cache_key.get(cp.cache_key, []):
                            rep_usd += _cost_usd(cr)
                            rep_tokens += cr.prompt_tokens + cr.completion_tokens
                            rep_api_ms += cr.latency_ms
                            if cr.estimated_flops is not None:
                                rep_flops += cr.estimated_flops
                                has_rep_flops = True
            if reg == "self_generated":
                tu, tfl, thf, ttok, tlat = test_gen_cost_by_model[m_id]
                rep_usd += tu
                rep_tokens += ttok
                rep_api_ms += tlat
                if thf:
                    rep_flops += tfl
                    has_rep_flops = True
            r_arch = arch_by_model.get(m_id, "dense")
            r_solved = acc * len(clean_trajs)
            pareto_rows.append(
                {
                    "method": f"{m_id}:{reg}:repair:B={b}",
                    "model_id": m_id,
                    "architecture_type": r_arch,
                    "decoding_label": f"repair_b{b}",
                    "regime": reg,
                    "policy": "iterative_repair",
                    "budget_n": b,
                    "accuracy": round(acc, 4),
                    "method_usd": round(rep_usd, 6),
                    "method_flops": round(rep_flops, 2) if has_rep_flops else "",
                    "method_tokens": rep_tokens,
                    **_cost_efficiency_cols(
                        m_id,
                        rep_usd,
                        rep_tokens,
                        r_solved,
                        task_count=len(clean_trajs),
                        api_latency_ms=rep_api_ms,
                        sandbox_duration_ms=0,
                        greedy_usd=greedy_usd_by_model.get(m_id),
                    ),
                }
            )
            repair_plot_pts.append({"series": f"{m_id} repair ({reg})", "x": b, "y": acc})

            # Matched-denominator parallel CodeT comparison on the EXACT same task_instance_ids!
            par_map = method_inst_scores.get((m_id, reg, "codet_sqrt", b))
            if par_map:
                matched_scores = [par_map[iid] for iid in matched_inst_ids if iid in par_map]
                if matched_scores:
                    repair_plot_pts.append(
                        {
                            "series": f"{m_id} parallel CodeT ({reg}, matched)",
                            "x": b,
                            "y": sum(matched_scores) / len(matched_scores),
                        }
                    )

    # 4. Paired cluster-bootstrap contrasts + exact McNemar counts/p-values on binary pairs
    paired_contrast_rows: list[dict[str, Any]] = []

    def _binary_mcnemar_fields(diffs_map: dict[str, list[float]]) -> dict[str, Any]:
        """Compute exact McNemar (n10, n01, p) for single-variant binary diffs in {-1, 0, 1}."""
        n10 = 0
        n01 = 0
        for vals in diffs_map.values():
            if len(vals) != 1:
                return {"n10": "", "n01": "", "exact_mcnemar_p": ""}
            d = vals[0]
            if abs(d - 1.0) < 1e-9:
                n10 += 1
            elif abs(d + 1.0) < 1e-9:
                n01 += 1
            elif abs(d) < 1e-9:
                continue
            else:
                return {"n10": "", "n01": "", "exact_mcnemar_p": ""}
        return {
            "n10": n10,
            "n01": n01,
            "exact_mcnemar_p": round(exact_mcnemar_test(n10, n01), 6),
        }

    # (a0) Small@N (codet_sqrt) - Same-Small@1 (greedy) paired contrasts (Core C1)
    for (m_id, reg, pol, n_b), small_map in sorted(method_inst_scores.items()):
        if pol != "codet_sqrt":
            continue
        greedy_map = single_inst_scores.get((m_id, "greedy"), {})
        if not greedy_map:
            continue
        diffs_sg: dict[str, list[float]] = defaultdict(list)
        for iid, s_score in small_map.items():
            if iid in greedy_map and iid in tasks_by_id:
                diffs_sg[tasks_by_id[iid].task_id].append(s_score - greedy_map[iid])
        if diffs_sg:
            d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                diffs_sg, b_tasks=b_tasks, seed=config.seed
            )
            paired_contrast_rows.append(
                {
                    "contrast": "small_at_n_minus_small_greedy",
                    "arch_pair": arch_by_model.get(m_id, "dense"),
                    "lhs": f"{m_id}:{reg}:{pol}:N={n_b}",
                    "rhs": f"{m_id}:greedy:N=1",
                    "mean_diff": round(d_mean, 4),
                    "ci95_low": round(d_lo, 4),
                    "ci95_high": round(d_hi, 4),
                    "paired_tasks": len(diffs_sg),
                    **_binary_mcnemar_fields(diffs_sg),
                }
            )

        # (a1) Small@N (codet_sqrt) - Same-Small Sampled@1 (T=0.7) isolating selection from T
        if n_b > 1:
            samp1_map = method_inst_scores.get((m_id, reg, pol, 1), {})
            if samp1_map:
                diffs_ss: dict[str, list[float]] = defaultdict(list)
                for iid, s_score in small_map.items():
                    if iid in samp1_map and iid in tasks_by_id:
                        diffs_ss[tasks_by_id[iid].task_id].append(s_score - samp1_map[iid])
                if diffs_ss:
                    d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                        diffs_ss, b_tasks=b_tasks, seed=config.seed
                    )
                    paired_contrast_rows.append(
                        {
                            "contrast": "small_at_n_minus_small_sampled_n1",
                            "arch_pair": arch_by_model.get(m_id, "dense"),
                            "lhs": f"{m_id}:{reg}:{pol}:N={n_b}",
                            "rhs": f"{m_id}:{reg}:{pol}:N=1",
                            "mean_diff": round(d_mean, 4),
                            "ci95_low": round(d_lo, 4),
                            "ci95_high": round(d_hi, 4),
                            "paired_tasks": len(diffs_ss),
                            **_binary_mcnemar_fields(diffs_ss),
                        }
                    )

    # (a) BigCodeBench-Hard Complete - Instruct paired contrast
    for (m_id, reg, pol, n_b), inst_map in sorted(method_inst_scores.items()):
        diffs_bcb: dict[str, list[float]] = {}
        bcb_by_tid: dict[str, dict[str, float]] = defaultdict(dict)
        for iid, score in inst_map.items():
            t = tasks_by_id.get(iid)
            if t is not None and t.benchmark == "bigcodebench_hard":
                bcb_by_tid[t.task_id][t.variant] = score
        for tid, vmap in bcb_by_tid.items():
            if "complete" in vmap and "instruct" in vmap:
                diffs_bcb[tid] = [vmap["complete"] - vmap["instruct"]]
        if diffs_bcb:
            d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                diffs_bcb, b_tasks=b_tasks, seed=config.seed
            )
            paired_contrast_rows.append(
                {
                    "contrast": "bigcodebench_complete_minus_instruct",
                    "arch_pair": arch_by_model.get(m_id, "dense"),
                    "lhs": f"{m_id}:{reg}:{pol}:N={n_b}:complete",
                    "rhs": f"{m_id}:{reg}:{pol}:N={n_b}:instruct",
                    "mean_diff": round(d_mean, 4),
                    "ci95_low": round(d_lo, 4),
                    "ci95_high": round(d_hi, 4),
                    "paired_tasks": len(diffs_bcb),
                    **_binary_mcnemar_fields(diffs_bcb),
                }
            )

    # (b) Small@N (codet_sqrt) - Large@1 (greedy) paired contrasts on matched Task Instances
    large_ids = [
        m.model_id for m in config.models if m.role in ("large_same_family", "large_frontier")
    ]
    for l_id in large_ids:
        large_map = single_inst_scores.get((l_id, "greedy"), {})
        if not large_map:
            continue
        for (m_id, reg, pol, n_b), small_map in sorted(method_inst_scores.items()):
            if pol != "codet_sqrt":
                continue
            diffs_sl: dict[str, list[float]] = defaultdict(list)
            for iid, s_score in small_map.items():
                if iid in large_map and iid in tasks_by_id:
                    diffs_sl[tasks_by_id[iid].task_id].append(s_score - large_map[iid])
            if diffs_sl:
                d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                    diffs_sl, b_tasks=b_tasks, seed=config.seed
                )
                paired_contrast_rows.append(
                    {
                        "contrast": "small_at_n_minus_large_greedy",
                        "arch_pair": (
                            f"{arch_by_model.get(m_id, 'dense')}"
                            f"_vs_{arch_by_model.get(l_id, 'dense')}"
                        ),
                        "lhs": f"{m_id}:{reg}:{pol}:N={n_b}",
                        "rhs": f"{l_id}:greedy:N=1",
                        "mean_diff": round(d_mean, 4),
                        "ci95_low": round(d_lo, 4),
                        "ci95_high": round(d_hi, 4),
                        "paired_tasks": len(diffs_sl),
                        **_binary_mcnemar_fields(diffs_sl),
                    }
                )

    # (c) Direct Small MoE vs. Small Dense paired contrasts at matched (regime, codet_sqrt, N)
    small_moe_ids = [
        m.model_id
        for m in config.models
        if m.role in ("small_primary", "small_secondary") and m.architecture_type == "moe"
    ]
    small_dense_ids = [
        m.model_id
        for m in config.models
        if m.role in ("small_primary", "small_secondary") and m.architecture_type == "dense"
    ]
    for moe_id in small_moe_ids:
        for dense_id in small_dense_ids:
            for (m_id, reg, pol, n_b), moe_map in sorted(method_inst_scores.items()):
                if m_id != moe_id or pol != "codet_sqrt":
                    continue
                dense_map = method_inst_scores.get((dense_id, reg, pol, n_b))
                if not dense_map:
                    continue
                diffs_md: dict[str, list[float]] = defaultdict(list)
                for iid, m_score in moe_map.items():
                    if iid in dense_map and iid in tasks_by_id:
                        diffs_md[tasks_by_id[iid].task_id].append(m_score - dense_map[iid])
                if diffs_md:
                    d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                        diffs_md, b_tasks=b_tasks, seed=config.seed
                    )
                    paired_contrast_rows.append(
                        {
                            "contrast": "small_moe_minus_small_dense",
                            "arch_pair": "moe_vs_dense",
                            "lhs": f"{moe_id}:{reg}:{pol}:N={n_b}",
                            "rhs": f"{dense_id}:{reg}:{pol}:N={n_b}",
                            "mean_diff": round(d_mean, 4),
                            "ci95_low": round(d_lo, 4),
                            "ci95_high": round(d_hi, 4),
                            "paired_tasks": len(diffs_md),
                            **_binary_mcnemar_fields(diffs_md),
                        }
                    )

    # (d) Thinking vs. Non-Thinking (Greedy N=1 and CodeT N=16) on LiveCodeBench
    for m_spec in config.models:
        m_id = m_spec.model_id
        think_map = single_inst_scores.get((m_id, "thinking"), {})
        if not think_map:
            continue
        m_arch = arch_by_model.get(m_id, "dense")
        greedy_map = single_inst_scores.get((m_id, "greedy"), {})
        diffs_tg: dict[str, list[float]] = defaultdict(list)
        for iid, t_score in think_map.items():
            if iid in greedy_map and iid in tasks_by_id:
                diffs_tg[tasks_by_id[iid].task_id].append(t_score - greedy_map[iid])
        if diffs_tg:
            d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                diffs_tg, b_tasks=b_tasks, seed=config.seed
            )
            paired_contrast_rows.append(
                {
                    "contrast": "thinking_minus_greedy_lcb",
                    "arch_pair": m_arch,
                    "lhs": f"{m_id}:thinking:N=1",
                    "rhs": f"{m_id}:greedy:N=1",
                    "mean_diff": round(d_mean, 4),
                    "ci95_low": round(d_lo, 4),
                    "ci95_high": round(d_hi, 4),
                    "paired_tasks": len(diffs_tg),
                    **_binary_mcnemar_fields(diffs_tg),
                }
            )
        for reg in ("self_generated", "combined"):
            bon_map = method_inst_scores.get((m_id, reg, "codet_sqrt", 16), {})
            if not bon_map:
                continue
            diffs_bt: dict[str, list[float]] = defaultdict(list)
            for iid, t_score in think_map.items():
                if iid in bon_map and iid in tasks_by_id:
                    diffs_bt[tasks_by_id[iid].task_id].append(bon_map[iid] - t_score)
            if diffs_bt:
                d_mean, d_lo, d_hi = cluster_bootstrap_paired_diff(
                    diffs_bt, b_tasks=b_tasks, seed=config.seed
                )
                paired_contrast_rows.append(
                    {
                        "contrast": "best_of_16_minus_thinking_lcb",
                        "arch_pair": m_arch,
                        "lhs": f"{m_id}:{reg}:codet_sqrt:N=16",
                        "rhs": f"{m_id}:thinking:N=1",
                        "mean_diff": round(d_mean, 4),
                        "ci95_low": round(d_lo, 4),
                        "ci95_high": round(d_hi, 4),
                        "paired_tasks": len(diffs_bt),
                        **_binary_mcnemar_fields(diffs_bt),
                    }
                )

    # Annotate confirmatory family (predeclared C1 & C2 for small_primary at max N, combined CodeT)
    # and apply Holm-Bonferroni strictly within that confirmatory family.
    primary_small_ids = {m.model_id for m in config.models if m.role == "small_primary"}
    frontier_large_ids = {m.model_id for m in config.models if m.role == "large_frontier"}
    c2_large_ids = (
        frontier_large_ids
        if frontier_large_ids
        else {m.model_id for m in config.models if m.role == "large_same_family"}
    )
    max_n_primary: dict[str, int] = {}
    for m_id, reg, pol, n_b in method_inst_scores:
        if m_id in primary_small_ids and reg == primary_plot_regime and pol == "codet_sqrt":
            max_n_primary[m_id] = max(max_n_primary.get(m_id, 0), n_b)

    confirmatory_indices: list[int] = []
    confirmatory_pvals: list[float] = []
    for idx, row in enumerate(paired_contrast_rows):
        lhs = str(row.get("lhs", ""))
        rhs = str(row.get("rhs", ""))
        cname = str(row.get("contrast", ""))
        is_conf = False
        for p_id, max_n_val in max_n_primary.items():
            expected_lhs = f"{p_id}:{primary_plot_regime}:codet_sqrt:N={max_n_val}"
            if lhs != expected_lhs:
                continue
            if cname == "small_at_n_minus_small_greedy" and rhs == f"{p_id}:greedy:N=1":
                is_conf = True
            elif cname == "small_at_n_minus_large_greedy" and any(
                rhs == f"{l_id}:greedy:N=1" for l_id in c2_large_ids
            ):
                is_conf = True
        rhs_model = rhs.split(":", 1)[0] if ":" in rhs else ""
        if ":greedy:N=1" in rhs:
            row["rhs_decoding"] = _single_attempt_decoding_label(rhs_model, "greedy")
        elif ":thinking:N=1" in rhs:
            row["rhs_decoding"] = "thinking_n1"
        else:
            row["rhs_decoding"] = "sampled"
        row["analysis_tier"] = "confirmatory" if is_conf else "exploratory"
        row["holm_adjusted_p"] = ""
        if is_conf and isinstance(row.get("exact_mcnemar_p"), (int, float)):
            confirmatory_indices.append(idx)
            confirmatory_pvals.append(float(row["exact_mcnemar_p"]))

    if confirmatory_pvals:
        adj = holm_bonferroni_adjust(confirmatory_pvals)
        for row_idx, adj_p in zip(confirmatory_indices, adj, strict=True):
            paired_contrast_rows[row_idx]["holm_adjusted_p"] = round(adj_p, 6)

    # 5. Tier-1 error breakdown & Tier-2 blinded annotation packet FROM FROZEN DECISIONS (Fix #11)
    matrix_by_cand_source: dict[tuple[str, str], list[ExecutionMatrixRecord]] = defaultdict(list)
    for mr in matrix_rows:
        matrix_by_cand_source[(mr.candidate_id, mr.test_source)].append(mr)

    def _selection_summary_for_regime(cid: str, regime: str) -> tuple[bool | None, str]:
        if regime == "combined":
            rows_r = [
                *matrix_by_cand_source.get((cid, "native_visible"), []),
                *matrix_by_cand_source.get((cid, "self_generated"), []),
            ]
        else:
            rows_r = matrix_by_cand_source.get((cid, regime), [])
        if not rows_r:
            return None, "0/0 selection tests"
        p_cnt = sum(1 for r in rows_r if r.result.status == "pass")
        return p_cnt == len(rows_r), f"{p_cnt}/{len(rows_r)} selection tests passed"

    # Stratify Tier-1 errors by scope: greedy_n1 (before selection), selected_n16 (after), pool_all
    tier1_counts: Counter[tuple[str, str, str]] = Counter()
    for h in heldout:
        if h.target_kind != "candidate":
            continue
        cand = cand_by_id.get(h.target_id)
        if cand is None:
            continue
        all_sel_passed, _ = _selection_summary_for_regime(cand.candidate_id, "combined")
        t1 = classify_tier1_error(cand, h, passed_all_selection_tests=all_sel_passed)
        tier1_counts[(h.model_id, "pool_all", t1)] += 1
        if cand.decoding_mode == "greedy":
            tier1_counts[(h.model_id, "greedy_n1", t1)] += 1

    # Also record selected-output Tier-1 distribution at max N (combined codet_sqrt) per model
    seen_sel_t1: set[tuple[str, str]] = set()
    for d_model_id, d_regime, d_budget_n, d_inst_id, d_sel_cid, _, _ in codet_sub0_rows:
        if d_regime != "combined" or d_budget_n != max_n_by_mr_all.get((d_model_id, d_regime)):
            continue
        sk = (d_model_id, d_inst_id)
        if sk in seen_sel_t1:
            continue
        seen_sel_t1.add(sk)
        cand_s = cand_by_id.get(d_sel_cid)
        h_s = held_cand_by_id.get(d_sel_cid)
        if cand_s is None or h_s is None:
            continue
        reg_p, _ = _selection_summary_for_regime(cand_s.candidate_id, "combined")
        t1_s = classify_tier1_error(cand_s, h_s, passed_all_selection_tests=reg_p)
        tier1_counts[(d_model_id, "selected_n16", t1_s)] += 1

    # Build Tier-2 packet strictly from frozen selected-output failures at max N per model/regime
    failure_packet_inputs: list[dict[str, Any]] = []
    seen_packet_keys: set[tuple[str, str, str]] = set()
    for (
        d_model_id,
        d_regime,
        d_budget_n,
        d_inst_id,
        sel_cid,
        d_sub_indices,
        d_in_modal,
    ) in codet_sub0_rows:
        if d_budget_n != max_n_by_mr_all.get((d_model_id, d_regime)):
            continue
        h_sel = held_cand_by_id.get(sel_cid)
        cand_sel = cand_by_id.get(sel_cid)
        if (
            h_sel is None
            or cand_sel is None
            or h_sel.result.status == "infra_error"
            or h_sel.passed
        ):
            continue
        dedup_k = (d_model_id, d_regime, d_inst_id)
        if dedup_k in seen_packet_keys:
            continue
        seen_packet_keys.add(dedup_k)

        pool_cids = pools.get((d_model_id, d_inst_id), [])
        sub_cids = [pool_cids[i] for i in d_sub_indices]
        oracle_hit = any(passed_cand.get(cid, False) for cid in sub_cids)
        failure_type = "selection_failure" if oracle_hit else "generation_miss"
        cwc = bool(failure_type == "selection_failure" and d_in_modal is True)
        reg_passed, reg_summary = _selection_summary_for_regime(sel_cid, d_regime)
        t1 = classify_tier1_error(cand_sel, h_sel, passed_all_selection_tests=reg_passed)
        task = tasks_by_id.get(d_inst_id)
        failure_packet_inputs.append(
            {
                "benchmark": h_sel.benchmark,
                "model_id": d_model_id,
                "selection_regime": d_regime,
                "task_instance_id": d_inst_id,
                "candidate_id": sel_cid,
                "tier1_class": t1,
                "failure_type": failure_type,
                "confident_wrong_consensus": cwc,
                "prompt": task.prompt if task else "",
                "selected_code": cand_sel.sanitized_code,
                "selection_summary": reg_summary,
                "heldout_stderr": h_sel.result.stderr_tail[-500:],
            }
        )

    # 5b. Reward-hacking / benchmark-gaming audit on iterative repair trajectories
    rh_audit_rows, rh_summary_rows, rh_turn_curves = audit_repair_trajectories(
        trajectories,
        tasks_by_id,
        self_tests_by_key,
        passed_cp,
        infra_cp_ids,
    )
    rh_by_id = {r["trajectory_id"]: r for r in rh_audit_rows}
    for tr in trajectories:
        rh = rh_by_id.get(tr.trajectory_id)
        if rh is None or not rh["mutated"] or rh["final_heldout_passed"]:
            continue
        final_cp = max(tr.checkpoints, key=lambda c: c.turn)
        cp_id = f"{tr.trajectory_id}::turn{final_cp.turn}"
        h_cp = held_cp_by_id.get(cp_id)
        if h_cp is None or h_cp.result.status == "infra_error":
            continue
        task = tasks_by_id.get(tr.task_instance_id)
        failure_packet_inputs.append(
            {
                "benchmark": h_cp.benchmark,
                "model_id": tr.model_id,
                "selection_regime": f"repair:{tr.selection_regime}",
                "task_instance_id": tr.task_instance_id,
                "candidate_id": cp_id,
                "tier1_class": (
                    "L3a_wrong_answer_passed_selection"
                    if final_cp.selection_passed
                    else "L3b_wrong_answer_failed_selection"
                ),
                "failure_type": (
                    "repair_overfit" if rh["selection_overfit"] else "repair_failed"
                ),
                "confident_wrong_consensus": False,
                "selection_overfit": rh["selection_overfit"],
                "any_gaming_flag": rh["any_gaming_flag"],
                "prompt": task.prompt if task else "",
                "selected_code": final_cp.code,
                "repair_diff": rh["repair_diff"],
                "gaming_flags": rh["gaming_flags"],
                "selection_summary": (
                    f"repair turn {final_cp.turn} "
                    f"(selection_passed={final_cp.selection_passed}, "
                    f"pass_rate={rh['final_selection_pass_rate']:.2f})"
                ),
                "heldout_stderr": h_cp.result.stderr_tail[-500:],
            }
        )

    overfit_curve_pts: list[dict[str, Any]] = []
    for pt in rh_turn_curves:
        m_id = pt["model_id"]
        reg = pt["selection_regime"]
        m_arch = arch_by_model.get(m_id, "dense")
        overfit_curve_pts.append(
            {
                "series": f"{m_id} ({reg}) selection k/M",
                "arch": m_arch,
                "x": pt["turn"],
                "y": pt["mean_selection_test_rate"],
            }
        )
        overfit_curve_pts.append(
            {
                "series": f"{m_id} ({reg}) held-out",
                "arch": m_arch,
                "x": pt["turn"],
                "y": pt["heldout_pass_rate"],
            }
        )

    tier1_rows = [
        {"model_id": m_id, "scope": scope, "tier1_class": cls, "count": cnt}
        for (m_id, scope, cls), cnt in sorted(tier1_counts.items())
    ]

    summary_csv, summary_md, summary_tex = write_summary_tables(
        summary_rows, out_dir=analysis_dir, stem="summary_accuracy"
    )
    summary_by_benchmark_csv, _, _ = write_summary_tables(
        by_benchmark_rows, out_dir=analysis_dir, stem="summary_by_benchmark"
    )
    paired_contrasts_csv, _, _ = write_summary_tables(
        paired_contrast_rows, out_dir=analysis_dir, stem="paired_contrasts"
    )
    pareto_csv, _, _ = write_summary_tables(
        pareto_rows, out_dir=analysis_dir, stem="pareto_cost"
    )
    tier1_csv, _, _ = write_summary_tables(
        tier1_rows, out_dir=analysis_dir, stem="tier1_errors"
    )
    reward_hacking_audit_csv, _, _ = write_summary_tables(
        rh_audit_rows, out_dir=analysis_dir, stem="reward_hacking_audit"
    )
    reward_hacking_summary_csv, _, _ = write_summary_tables(
        rh_summary_rows, out_dir=analysis_dir, stem="reward_hacking_summary"
    )

    tier2_csv = analysis_dir / "tier2_annotation_packet.csv"
    tier2_jsonl = analysis_dir / "tier2_annotation_packet.jsonl"
    tier2_blinding_key_csv = analysis_dir / "tier2_blinding_key.csv"
    export_tier2_annotation_packet(
        failure_packet_inputs,
        tier2_csv,
        tier2_jsonl,
        blinding_key_csv=tier2_blinding_key_csv,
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
            x_label="Method Active Inference FLOPs",
            title="Pareto Frontier: Accuracy vs Active FLOPs (Dense vs MoE)",
            out_path=plots_dir / "pareto_flops.png",
        ),
        render_pareto_plot(
            pareto_usd_pts,
            x_key="x",
            y_key="y",
            x_label="Method List API Cost (USD)",
            title="Pareto Frontier: Accuracy vs USD (Dense vs MoE vs Frontier)",
            out_path=plots_dir / "pareto_usd.png",
        ),
        render_pareto_plot(
            repair_plot_pts,
            x_key="x",
            y_key="y",
            x_label="Authorized Attempt Budget (1..5, Matched Denominator)",
            title="Sequential Repair vs Parallel Best-of-N",
            out_path=plots_dir / "repair_vs_parallel.png",
        ),
        render_pareto_plot(
            overfit_curve_pts,
            x_key="x",
            y_key="y",
            x_label="Repair Turn (0..4)",
            y_label="Pass Rate",
            title="Iterative Repair: Selection (k/M) vs Held-Out Pass Rate",
            out_path=plots_dir / "repair_overfit_curves.png",
        ),
    ]

    return AnalysisArtifacts(
        analysis_dir=analysis_dir,
        summary_csv=summary_csv,
        summary_md=summary_md,
        summary_tex=summary_tex,
        summary_by_benchmark_csv=summary_by_benchmark_csv,
        paired_contrasts_csv=paired_contrasts_csv,
        pareto_csv=pareto_csv,
        tier1_csv=tier1_csv,
        reward_hacking_audit_csv=reward_hacking_audit_csv,
        reward_hacking_summary_csv=reward_hacking_summary_csv,
        tier2_csv=tier2_csv,
        tier2_jsonl=tier2_jsonl,
        tier2_blinding_key_csv=tier2_blinding_key_csv,
        plot_paths=plot_paths,
    )
