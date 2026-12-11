"""Reproduce paper tables, cascade/router & repair-turn CSVs, and all six 300 DPI figures.

Works out-of-the-box from the lightweight aggregated CSVs committed under `results/`:
  - Figure 1 (`paper/figures/scaling_vs_n.png`): Core-300 accuracy vs. sample budget N
  - Figure 2 (`paper/figures/benchmark_stratification.png`): Domain stratification
  - Figure 3 (`paper/figures/error_decomposition.png`): Failure decomposition & semantic taxonomy
  - Figure 4 (`paper/figures/pareto_frontier.png`): Cost-accuracy Pareto (USD & active FLOPs)
  - Figure 5 (`paper/figures/repair_overfit_curves.png`): Iterative repair selection vs. held-out
  - Figure 6 (`paper/figures/lcb_thinking_crossover.png`): LiveCodeBench thinking crossover
  - Verifies the Tier-2 semantic error counts and AST reward-hacking specificity

All figures use a unified colorblind-safe Okabe-Ito-on-white palette (`#0072B2`, `#D55E00`,
`#009E73`, `#CC79A7`, `#1F2937`; WCAG >= 3:1 against `#FFFFFF`) paired with redundant marker,
line-style, and hatching encodings, constrained layout, opaque white backgrounds, and Type 42 fonts.

When full local run directories are available (`--runs-dir runs`), also recomputes exact task-level
`cascade_router_summary.csv` and `repair_turn_curves.csv` from raw run logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Unified Okabe-Ito-on-white palette (WCAG >= 3.0:1 against #FFFFFF) + redundant cues
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "gemma-4-31b-it": {
        "label": "Gemma-4-31B (31B Dense)",
        "short": "Gemma-4-31B",
        "color": "#0072B2",  # Okabe-Ito blue (5.19:1)
        "marker": "o",
        "linestyle": "-",
        "hatch": "",
    },
    "nemotron-3.5-super-vl": {
        "label": "Nemotron-3.5 (12B MoE)",
        "short": "Nemotron-3.5",
        "color": "#D55E00",  # Okabe-Ito vermillion (3.87:1)
        "marker": "^",
        "linestyle": "--",
        "hatch": "//",
    },
    "qwen3.5-9b": {
        "label": "Qwen3.5-9B (9B Dense)",
        "short": "Qwen3.5-9B",
        "color": "#009E73",  # Okabe-Ito bluish green (3.42:1)
        "marker": "s",
        "linestyle": "-",
        "hatch": "",
    },
    "tencent-hy3": {
        "label": "Tencent-HY3 (21B MoE)",
        "short": "Tencent-HY3",
        "color": "#CC79A7",  # Okabe-Ito reddish purple (3.06:1)
        "marker": "D",
        "linestyle": "--",
        "hatch": "\\\\",
    },
    "gpt-6.1-sol": {
        "label": "GPT-6.1-Sol (Frontier N=1)",
        "short": "GPT-6.1-Sol",
        "color": "#1F2937",  # Near-black charcoal (14.7:1)
        "marker": "*",
        "linestyle": ":",
        "hatch": "",
    },
}

OPEN_MODEL_ORDER: tuple[str, ...] = (
    "qwen3.5-9b",
    "tencent-hy3",
    "nemotron-3.5-super-vl",
    "gemma-4-31b-it",
)

TIER_ORDER: tuple[tuple[str, str], ...] = (
    ("qwen3.5-9b", "Qwen3.5-9B\n(9B Dense)\nTier 1"),
    ("nemotron-3.5-super-vl", "Nemotron-3.5\n(12B MoE)\nTier 1"),
    ("tencent-hy3", "Tencent-HY3\n(21B MoE)\nTier 2"),
    ("gemma-4-31b-it", "Gemma-4-31B\n(31B Dense)\nTier 2"),
)


def _pub_rc() -> dict[str, Any]:
    """Scoped Matplotlib rcParams designed at physical two-column print scale (4.2 / 8.4 in)."""
    return {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.9,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#D1D5DB",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def _exact_mcnemar_p(n10: int, n01: int) -> float:
    total = n10 + n01
    if total == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(total, i) for i in range(k + 1)) * (0.5**total)
    return min(1.0, 2.0 * tail)


def _cost_usd(row: dict[str, Any]) -> float:
    gw = row.get("gateway_reported_usd")
    snap = float(row.get("snapshot_usd") or 0.0)
    if gw is not None and (float(gw) > 0.0 or snap == 0.0):
        return float(gw)
    return snap


def compute_cascade_and_router_summary(core_run_dir: Path, out_csv: Path) -> list[dict[str, Any]]:
    """Compute exact task-level realized USD and accuracy for test-gated cascades & router."""
    tasks = {
        json.loads(line)["task_instance_id"]: json.loads(line)
        for line in (core_run_dir / "selection_tasks.jsonl").open("r", encoding="utf-8")
        if line.strip()
    }
    candidates = [
        json.loads(line)
        for line in (core_run_dir / "candidates.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    heldout = {
        r["target_id"]: r
        for r in (
            json.loads(line)
            for line in (core_run_dir / "heldout_results.jsonl").open("r", encoding="utf-8")
            if line.strip()
        )
        if r["target_kind"] == "candidate"
    }

    cost_by_key: dict[str, float] = defaultdict(float)
    test_gen_usd: dict[str, float] = defaultdict(float)
    for line in (core_run_dir / "cost_ledger.jsonl").open("r", encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        usd = _cost_usd(rec)
        cost_by_key[rec["cache_key"]] += usd
        if rec.get("stage") == "test_gen":
            test_gen_usd[rec["model_id"]] += usd

    gemma_greedy = {
        c["task_instance_id"]: c
        for c in candidates
        if c["model_id"] == "gemma-4-31b-it" and c["decoding_mode"] == "greedy"
    }
    gpt_n1 = {
        c["task_instance_id"]: c
        for c in candidates
        if c["model_id"] == "gpt-6.1-sol" and c["decoding_mode"] == "greedy"
    }

    matrix_by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in (core_run_dir / "execution_matrix.jsonl").open("r", encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["model_id"] == "gemma-4-31b-it":
            matrix_by_cand[rec["candidate_id"]].append(rec)

    n_tasks = len(tasks)
    frontier_usd = sum(cost_by_key[gpt_n1[tid]["cache_key"]] for tid in tasks)
    rows: list[dict[str, Any]] = []

    for mode, label in (
        ("native_visible", "cascade_gemma_n1_to_gpt_native_visible"),
        ("combined", "cascade_gemma_n1_to_gpt_combined"),
    ):
        solved = 0
        escalated = 0
        realized_usd = 0.0
        for tid in tasks:
            gc = gemma_greedy[tid]
            entries = [
                r
                for r in matrix_by_cand[gc["candidate_id"]]
                if mode == "combined" or r["test_source"] == mode
            ]
            gate_pass = bool(entries) and all(r["result"]["status"] == "pass" for r in entries)
            g_usd = cost_by_key[gc["cache_key"]]
            if gate_pass:
                solved += int(bool(heldout[gc["candidate_id"]]["passed"]))
                realized_usd += g_usd
            else:
                escalated += 1
                fc = gpt_n1[tid]
                solved += int(bool(heldout[fc["candidate_id"]]["passed"]))
                realized_usd += g_usd + cost_by_key[fc["cache_key"]]
        if mode != "native_visible":
            realized_usd += test_gen_usd["gemma-4-31b-it"]

        rows.append(
            {
                "strategy": label,
                "gate_regime": mode,
                "tasks": n_tasks,
                "solved": solved,
                "accuracy": round(solved / n_tasks, 4),
                "escalated_tasks": escalated,
                "escalation_rate": round(escalated / n_tasks, 4),
                "realized_usd": round(realized_usd, 6),
                "usd_per_task": round(realized_usd / n_tasks, 6),
                "usd_per_solved_task": round(realized_usd / solved, 6),
                "usd_delta_vs_frontier_pct": round(
                    100.0 * (realized_usd - frontier_usd) / frontier_usd, 2
                ),
            }
        )

    # Domain router: BCB-Hard -> gemma-4-31b-it greedy N=1; HE+/LCB -> gpt-6.1-sol N=1
    dr_solved = 0
    dr_usd = 0.0
    dr_escalated = 0
    for tid, task in tasks.items():
        if task["benchmark"] == "bigcodebench_hard":
            chosen = gemma_greedy[tid]
        else:
            chosen = gpt_n1[tid]
            dr_escalated += 1
        dr_solved += int(bool(heldout[chosen["candidate_id"]]["passed"]))
        dr_usd += cost_by_key[chosen["cache_key"]]

    rows.append(
        {
            "strategy": "domain_router_bcb_gemma_else_gpt",
            "gate_regime": "benchmark_domain",
            "tasks": n_tasks,
            "solved": dr_solved,
            "accuracy": round(dr_solved / n_tasks, 4),
            "escalated_tasks": dr_escalated,
            "escalation_rate": round(dr_escalated / n_tasks, 4),
            "realized_usd": round(dr_usd, 6),
            "usd_per_task": round(dr_usd / n_tasks, 6),
            "usd_per_solved_task": round(dr_usd / dr_solved, 6),
            "usd_delta_vs_frontier_pct": round(100.0 * (dr_usd - frontier_usd) / frontier_usd, 2),
        }
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def compute_repair_turn_curves(core_run_dir: Path, out_csv: Path) -> list[dict[str, Any]]:
    """Compute exact carry-forward turn 0..4 selection k/M vs. held-out pass curves."""
    trajectories = [
        json.loads(line)
        for line in (core_run_dir / "repair_trajectories.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    held_cp: dict[str, bool] = {}
    infra_cp: set[str] = set()
    for line in (core_run_dir / "heldout_results.jsonl").open("r", encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("target_kind") != "repair_checkpoint":
            continue
        tid = rec["target_id"]
        if rec.get("result", {}).get("status") == "infra_error":
            infra_cp.add(tid)
        else:
            held_cp[tid] = bool(rec.get("passed"))

    by_mr: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for tr in trajectories:
        cps = tr.get("checkpoints") or []
        if not cps:
            continue
        if any(f"{tr['trajectory_id']}::turn{cp['turn']}" in infra_cp for cp in cps):
            continue
        by_mr[(tr["model_id"], tr["selection_regime"])].append(tr)

    rows: list[dict[str, Any]] = []
    for (m_id, reg), t_list in sorted(by_mr.items()):
        n_t = len(t_list)
        for turn in range(0, 5):
            sel_hits = 0
            sel_rate_sum = 0.0
            held_hits = 0
            for tr in t_list:
                eligible = [cp for cp in tr["checkpoints"] if cp["turn"] <= turn]
                latest = max(eligible, key=lambda c: c["turn"])
                if latest["selection_passed"]:
                    sel_hits += 1
                total_c = int(latest.get("selection_total_count") or 0)
                if total_c > 0:
                    sel_rate_sum += float(latest["selection_pass_rate"])
                else:
                    sel_rate_sum += 1.0 if latest["selection_passed"] else 0.0
                if held_cp.get(f"{tr['trajectory_id']}::turn{latest['turn']}", False):
                    held_hits += 1
            rows.append(
                {
                    "model_id": m_id,
                    "selection_regime": reg,
                    "n_tasks": n_t,
                    "turn": turn,
                    "selection_all_pass_rate": round(sel_hits / n_t, 4),
                    "mean_selection_test_rate": round(sel_rate_sum / n_t, 4),
                    "heldout_pass_rate": round(held_hits / n_t, 4),
                    "overfit_gap_km": round((sel_rate_sum / n_t) - (held_hits / n_t), 4),
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def render_scaling_vs_n(summary_csv: Path, out_path: Path) -> None:
    """Render Figure 1: Core-300 accuracy vs. N with frontier line and linked Oracle@16 column."""
    curves: dict[str, list[tuple[int, float]]] = defaultdict(list)
    oracle16: dict[str, float] = {}
    frontier_acc = 0.7433

    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mid = row["model_id"]
            if mid == "gpt-6.1-sol" and row["decoding_label"] == "native_medium_n1":
                frontier_acc = float(row["full_accuracy"])
            elif (
                mid in OPEN_MODEL_ORDER
                and row["regime"] == "combined"
                and row["policy"] == "codet_sqrt"
            ):
                n_val = int(row["budget_n"])
                acc = float(row["full_accuracy"]) * 100.0
                curves[mid].append((n_val, acc))
                if n_val == 16:
                    oracle16[mid] = float(row["oracle_analytical"]) * 100.0

    with mpl.rc_context(_pub_rc()):
        fig, ax = plt.subplots(figsize=(4.2, 2.55), dpi=300, layout="constrained")

        ax.axhline(
            frontier_acc * 100.0,
            color=MODEL_STYLE["gpt-6.1-sol"]["color"],
            linestyle=":",
            linewidth=1.5,
            zorder=2,
        )
        ax.text(
            1.15,
            frontier_acc * 100.0 + 1.0,
            f"GPT-6.1-Sol (Native N=1): {frontier_acc * 100.0:.1f}%",
            fontsize=7.0,
            fontweight="bold",
            color="#1F2937",
            va="bottom",
            ha="left",
        )

        # Subtle vertical separator isolating the analytical Oracle@16 column on the right
        oracle_x = 18.6
        ax.axvline(17.2, color="#9CA3AF", linestyle=":", linewidth=0.95, zorder=1)
        oracle_offsets = {
            "gemma-4-31b-it": -0.24,
            "nemotron-3.5-super-vl": 0.24,
            "tencent-hy3": -0.24,
            "qwen3.5-9b": 0.24,
        }

        # Plot in descending accuracy order so legend matches visual vertical order
        plot_order = ("gemma-4-31b-it", "nemotron-3.5-super-vl", "tencent-hy3", "qwen3.5-9b")
        for mid in plot_order:
            st = MODEL_STYLE[mid]
            pts = sorted(curves[mid], key=lambda t: t[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]

            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=4.5,
                linewidth=1.6,
                label=st["label"],
                zorder=4,
            )
            ox = oracle_x + oracle_offsets[mid]
            oy = oracle16[mid]
            ax.plot(
                [16.0, ox],
                [ys[-1], oy],
                color=st["color"],
                linestyle=":",
                linewidth=1.05,
                alpha=0.75,
                zorder=3,
            )
            ax.scatter(
                [ox],
                [oy],
                facecolors="white",
                edgecolors=st["color"],
                marker=st["marker"],
                s=30,
                linewidths=1.3,
                zorder=5,
            )

        ax.set_xticks([1, 2, 4, 8, 16, oracle_x])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "Oracle\n@16"])
        ax.set_xlim(0.4, 19.8)
        ax.set_ylim(36.0, 80.5)
        ax.set_xlabel("Sample Budget N (CodeT Combined)")
        ax.set_ylabel("Held-Out Pass Rate (%)")
        ax.set_title("Core-300 Accuracy Scaling (n=300)")
        ax.grid(True, zorder=0)
        fig.legend(
            loc="outside lower center",
            ncol=2,
            fontsize=6.6,
            columnspacing=0.9,
            handlelength=1.9,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def render_benchmark_stratification(summary_by_bench_csv: Path, out_path: Path) -> None:
    """Render Figure 2: Core-300 pass rates stratified by benchmark (unified palette)."""
    codet16: dict[tuple[str, str], float] = {}
    greedy1: dict[tuple[str, str], float] = {}
    with summary_by_bench_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["benchmark"], row["model_id"])
            if (
                row["regime"] == "combined"
                and row["policy"] == "codet_sqrt"
                and row["budget_n"] == "16"
            ):
                codet16[key] = float(row["accuracy"]) * 100.0
            elif row["regime"] == "greedy" and row["policy"] == "single_attempt":
                greedy1[key] = float(row["accuracy"]) * 100.0

    benchmarks = [
        ("bigcodebench_hard", "BigCodeBench-Hard\n(n=120, Libraries/APIs)"),
        ("humaneval_plus", "HumanEval+\n(n=60, Functions)"),
        ("livecodebench", "LiveCodeBench v6\n(n=120, Algorithms)"),
    ]
    model_seq = (
        "qwen3.5-9b",
        "tencent-hy3",
        "nemotron-3.5-super-vl",
        "gemma-4-31b-it",
        "gpt-6.1-sol",
    )

    with mpl.rc_context(_pub_rc()):
        fig, ax = plt.subplots(figsize=(8.4, 2.35), dpi=300, layout="constrained")
        x = np.arange(len(benchmarks))
        width = 0.155
        offsets = np.linspace(-2 * width, 2 * width, len(model_seq))

        for mid, offset in zip(model_seq, offsets, strict=True):
            st = MODEL_STYLE[mid]
            vals = [
                greedy1[(b, mid)] if mid == "gpt-6.1-sol" else codet16[(b, mid)]
                for b, _ in benchmarks
            ]
            lbl = st["label"] if mid == "gpt-6.1-sol" else f"{st['label']} (CodeT@16)"
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=lbl,
                color=st["color"],
                edgecolor="#1F2937",
                linewidth=0.55,
                hatch=st["hatch"],
                zorder=3,
            )
            for idx, (bar, val) in enumerate(zip(bars, vals, strict=True)):
                y_top = val
                if mid != "gpt-6.1-sol":
                    g_val = greedy1[(benchmarks[idx][0], mid)]
                    x0 = bar.get_x() + width * 0.08
                    x1 = bar.get_x() + bar.get_width() - width * 0.08
                    ax.plot([x0, x1], [g_val, g_val], color="#111827", linewidth=1.7, zorder=4)
                    y_top = max(val, g_val)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_top + 1.8,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#111827",
                )

        legend_handles: list[Any] = [
            Patch(
                facecolor=MODEL_STYLE[m]["color"],
                edgecolor="#1F2937",
                linewidth=0.55,
                hatch=MODEL_STYLE[m]["hatch"],
                label=(
                    MODEL_STYLE[m]["label"]
                    if m == "gpt-6.1-sol"
                    else f"{MODEL_STYLE[m]['label']} (CodeT@16)"
                ),
            )
            for m in model_seq
        ]
        legend_handles.append(
            Line2D([0], [0], color="#111827", linewidth=1.7, label="Black tick: Greedy N=1")
        )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in benchmarks], fontsize=7.8)
        ax.set_ylabel("Held-Out Pass Rate (%)")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", zorder=0)
        ax.set_title(
            "Domain Stratification Across Core-300 Benchmarks (bars: CodeT@16; ticks: Greedy N=1)"
        )
        fig.legend(
            handles=legend_handles,
            loc="outside lower center",
            ncol=3,
            fontsize=6.8,
            columnspacing=1.0,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def render_error_decomposition(
    summary_csv: Path,
    tier2_csv: Path,
    out_path: Path,
) -> None:
    """Render Figure 3: (a) Core-300 failure decomposition & (b) manual semantic taxonomy."""
    decomp: dict[str, dict[str, float]] = {}
    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mid = row["model_id"]
            if (
                mid in OPEN_MODEL_ORDER
                and row["regime"] == "combined"
                and row["policy"] == "codet_sqrt"
                and row["budget_n"] == "16"
            ):
                sf = float(row["selection_failure"]) * 100.0
                cwc = float(row["wrong_consensus"]) * 100.0
                decomp[mid] = {
                    "solved": float(row["full_accuracy"]) * 100.0,
                    "cwc": cwc,
                    "other_sf": max(0.0, sf - cwc),
                    "gen_miss": float(row["generation_miss"]) * 100.0,
                }
            elif mid == "gpt-6.1-sol" and row["decoding_label"] == "native_medium_n1":
                decomp[mid] = {
                    "solved": float(row["full_accuracy"]) * 100.0,
                    "cwc": 0.0,
                    "other_sf": 0.0,
                    "gen_miss": float(row["generation_miss"]) * 100.0,
                }

    # Parse Tier-2 manual audit by benchmark
    bench_causes: dict[str, Counter[str]] = defaultdict(Counter)
    with tier2_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            b = row["benchmark"].strip()
            cause = row["human_primary_cause"].strip()
            if cause in ("syntax_or_incomplete", "faulty_self_generated_tests"):
                cause = "other_trunc_or_selftest"
            bench_causes[b][cause] += 1

    with mpl.rc_context(_pub_rc()):
        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(8.4, 2.35),
            dpi=300,
            layout="constrained",
            gridspec_kw={"width_ratios": [1.18, 1.0]},
        )

        # Panel (a): Horizontal 100% stacked bar of outcome breakdown (n=300)
        row_models = [
            ("gpt-6.1-sol", "GPT-6.1-Sol\n(Frontier N=1)"),
            ("gemma-4-31b-it", "Gemma-4-31B\n(CodeT@16)"),
            ("nemotron-3.5-super-vl", "Nemotron-3.5\n(CodeT@16)"),
            ("tencent-hy3", "Tencent-HY3\n(CodeT@16)"),
            ("qwen3.5-9b", "Qwen3.5-9B\n(CodeT@16)"),
        ]
        y1 = np.arange(len(row_models))
        solved_v = np.array([decomp[m]["solved"] for m, _ in row_models])
        cwc_v = np.array([decomp[m]["cwc"] for m, _ in row_models])
        other_sf_v = np.array([decomp[m]["other_sf"] for m, _ in row_models])
        gen_miss_v = np.array([decomp[m]["gen_miss"] for m, _ in row_models])

        ax1.barh(
            y1,
            solved_v,
            height=0.58,
            color="#0072B2",
            edgecolor="#1F2937",
            linewidth=0.5,
            label="Solved",
        )
        ax1.barh(
            y1,
            cwc_v,
            left=solved_v,
            height=0.58,
            color="#D55E00",
            edgecolor="#1F2937",
            linewidth=0.5,
            hatch="///",
            label="Selection Fail (CWC)",
        )
        ax1.barh(
            y1,
            other_sf_v,
            left=solved_v + cwc_v,
            height=0.58,
            color="#E69F00",
            edgecolor="#1F2937",
            linewidth=0.5,
            label="Selection Fail (Other)",
        )
        ax1.barh(
            y1,
            gen_miss_v,
            left=solved_v + cwc_v + other_sf_v,
            height=0.58,
            color="#E5E7EB",
            edgecolor="#1F2937",
            linewidth=0.5,
            label="Generation Miss",
        )

        pill = {
            "boxstyle": "round,pad=0.12",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        }
        for i in range(len(row_models)):
            ax1.text(
                solved_v[i] / 2.0,
                y1[i],
                f"{solved_v[i]:.1f}%",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="white",
            )
            gm_center = solved_v[i] + cwc_v[i] + other_sf_v[i] + gen_miss_v[i] / 2.0
            ax1.text(
                gm_center,
                y1[i],
                f"{gen_miss_v[i]:.1f}%",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#111827",
            )
            if cwc_v[i] >= 4.5:
                sf_tot = cwc_v[i] + other_sf_v[i]
                ax1.text(
                    solved_v[i] + sf_tot / 2.0,
                    y1[i],
                    f"{sf_tot:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    fontweight="bold",
                    color="#111827",
                    bbox=pill,
                )

        ax1.set_yticks(y1)
        ax1.set_yticklabels([lbl for _, lbl in row_models], fontsize=7.0)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 100)
        ax1.set_xlabel("Share of Core-300 Tasks (%)")
        ax1.set_title("(a) Outcome & Failure Decomposition (n=300)")
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.32),
            ncol=2,
            fontsize=6.6,
            columnspacing=0.85,
        )

        # Panel (b): Semantic root causes by benchmark (n=60 manual audit)
        bench_rows = [
            ("bigcodebench_hard", "BigCodeBench\n(n=36)"),
            ("humaneval_plus", "HumanEval+\n(n=17)"),
            ("livecodebench", "LiveCodeBench\n(n=7)"),
        ]
        cause_specs = [
            ("spec_misunderstanding", "Spec contract", "#0072B2", ""),
            ("api_or_library_misuse", "API / library", "#D55E00", "///"),
            ("algorithmic_or_logic_error", "Algorithm / logic", "#CC79A7", "\\\\"),
            ("missing_edge_case", "Edge case", "#009E73", ".."),
            ("other_trunc_or_selftest", "Trunc. / self-test", "#9CA3AF", ""),
        ]
        y2 = np.arange(len(bench_rows))
        left = np.zeros(len(bench_rows))

        for c_key, c_lbl, c_col, c_hatch in cause_specs:
            pcts = []
            for b_key, _ in bench_rows:
                tot = sum(bench_causes[b_key].values())
                pcts.append(100.0 * bench_causes[b_key][c_key] / tot if tot else 0.0)
            arr = np.array(pcts)
            ax2.barh(
                y2,
                arr,
                left=left,
                height=0.52,
                color=c_col,
                edgecolor="#1F2937",
                linewidth=0.5,
                hatch=c_hatch,
                label=c_lbl,
            )
            for idx, val in enumerate(arr):
                if val >= 14.0:
                    use_pill = bool(c_hatch)
                    text_col = (
                        "#111827"
                        if use_pill or c_col not in ("#0072B2", "#D55E00", "#009E73")
                        else "white"
                    )
                    ax2.text(
                        left[idx] + val / 2.0,
                        y2[idx],
                        f"{val:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        fontweight="bold",
                        color=text_col,
                        bbox=pill if use_pill else None,
                    )
            left += arr

        ax2.set_yticks(y2)
        ax2.set_yticklabels([lbl for _, lbl in bench_rows], fontsize=7.2)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 100)
        ax2.set_xlabel("Share of Audited Failures (%)")
        ax2.set_title("(b) Manual Semantic Taxonomy by Domain (n=60)")
        ax2.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.32),
            ncol=3,
            fontsize=6.5,
            columnspacing=0.75,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def render_pareto_frontier(
    pareto_csv: Path,
    cascade_csv: Path,
    out_path: Path,
) -> None:
    """Render Figure 4: Unified 2-panel Cost-Accuracy Pareto (API USD + Active FLOPs)."""
    codet_usd: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    codet_flops: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    greedy_usd: dict[str, tuple[float, float]] = {}
    greedy_flops: dict[str, tuple[float, float]] = {}
    frontier_pt = (0.6808, 74.33)

    with pareto_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mid = row["model_id"]
            acc = float(row["accuracy"]) * 100.0
            usd = float(row["method_usd"])
            flops_raw = row["method_flops"].strip()
            flops = float(flops_raw) / 1e17 if flops_raw else None

            if mid == "gpt-6.1-sol" and row["decoding_label"] == "native_medium_n1":
                frontier_pt = (usd, acc)
            elif mid in OPEN_MODEL_ORDER and row["decoding_label"] == "greedy_n1":
                greedy_usd[mid] = (usd, acc)
                if flops is not None:
                    greedy_flops[mid] = (flops, acc)
            elif (
                mid in OPEN_MODEL_ORDER
                and row["regime"] == "combined"
                and row["policy"] == "codet_sqrt"
            ):
                nb = int(row["budget_n"])
                codet_usd[mid].append((usd, acc, nb))
                if flops is not None:
                    codet_flops[mid].append((flops, acc, nb))

    cascades: dict[str, tuple[float, float]] = {}
    with cascade_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cascades[row["strategy"]] = (
                float(row["realized_usd"]),
                float(row["accuracy"]) * 100.0,
            )

    with mpl.rc_context(_pub_rc()):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.4, 2.55), dpi=300, sharey=True, layout="constrained"
        )

        plot_order = ("gemma-4-31b-it", "nemotron-3.5-super-vl", "tencent-hy3", "qwen3.5-9b")
        for mid in plot_order:
            st = MODEL_STYLE[mid]
            # Panel (a): USD
            pts_u = sorted(codet_usd[mid], key=lambda t: t[0])
            ax1.plot(
                [p[0] for p in pts_u],
                [p[1] for p in pts_u],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=4.6,
                linewidth=1.65,
                zorder=3,
            )
            gu, ga = greedy_usd[mid]
            ax1.scatter(
                [gu],
                [ga],
                facecolors="white",
                edgecolors=st["color"],
                marker=st["marker"],
                s=46,
                linewidths=1.5,
                zorder=5,
            )

            # Panel (b): Active FLOPs (1e17)
            pts_f = sorted(codet_flops[mid], key=lambda t: t[0])
            ax2.plot(
                [p[0] for p in pts_f],
                [p[1] for p in pts_f],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=4.6,
                linewidth=1.65,
                zorder=3,
            )
            gf, gfa = greedy_flops[mid]
            ax2.scatter(
                [gf],
                [gfa],
                facecolors="white",
                edgecolors=st["color"],
                marker=st["marker"],
                s=46,
                linewidths=1.5,
                zorder=5,
            )

        # Frontier star & post-hoc cascades/router on Panel (a)
        ax1.scatter(
            [frontier_pt[0]],
            [frontier_pt[1]],
            marker="*",
            s=125,
            color="#1F2937",
            edgecolor="white",
            linewidth=0.5,
            zorder=7,
        )
        ax1.annotate(
            f"GPT-6.1-Sol\n(${frontier_pt[0]:.2f}, {frontier_pt[1]:.1f}%)",
            xy=frontier_pt,
            xytext=(frontier_pt[0] + 0.11, frontier_pt[1] + 0.4),
            fontsize=6.6,
            fontweight="bold",
            color="#1F2937",
            arrowprops={"arrowstyle": "-", "color": "#6B7280", "lw": 0.7},
        )

        router_pt = cascades["domain_router_bcb_gemma_else_gpt"]
        casc_vis_pt = cascades["cascade_gemma_n1_to_gpt_native_visible"]
        casc_comb_pt = cascades["cascade_gemma_n1_to_gpt_combined"]

        ax1.scatter(
            [router_pt[0]],
            [router_pt[1]],
            marker="P",
            s=65,
            color="#000000",
            edgecolor="white",
            linewidth=0.6,
            zorder=8,
        )
        ax1.annotate(
            f"Domain router\n(${router_pt[0]:.2f}, {router_pt[1]:.1f}%)",
            xy=router_pt,
            xytext=(0.03, 75.5),
            fontsize=6.6,
            fontweight="bold",
            color="#000000",
            arrowprops={"arrowstyle": "->", "color": "#000000", "lw": 0.8},
        )

        ax1.scatter(
            [casc_vis_pt[0]],
            [casc_vis_pt[1]],
            marker="X",
            s=56,
            color="#0072B2",
            edgecolor="#1F2937",
            linewidth=0.7,
            zorder=7,
        )
        ax1.annotate(
            f"Cascade (vis.)\n(${casc_vis_pt[0]:.2f}, {casc_vis_pt[1]:.1f}%)",
            xy=casc_vis_pt,
            xytext=(0.48, 65.8),
            fontsize=6.5,
            fontweight="bold",
            color="#005587",
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.75},
        )

        ax1.scatter(
            [casc_comb_pt[0]],
            [casc_comb_pt[1]],
            marker="X",
            s=46,
            facecolors="white",
            edgecolors="#0072B2",
            linewidths=1.15,
            zorder=6,
        )

        # Draw USD Pareto frontier connecting non-dominated points
        pareto_env = sorted(
            [
                greedy_usd["qwen3.5-9b"],
                greedy_usd["tencent-hy3"],
                greedy_usd["gemma-4-31b-it"],
                router_pt,
            ],
            key=lambda p: p[0],
        )
        ax1.plot(
            [p[0] for p in pareto_env],
            [p[1] for p in pareto_env],
            color="#111827",
            linestyle=":",
            linewidth=1.15,
            alpha=0.75,
            zorder=2,
        )

        # Direct callouts for N=16 endpoints on Panel (b)
        nem_end = codet_flops["nemotron-3.5-super-vl"][-1]
        ax2.annotate(
            "12B MoE\n(3x fewer FLOPs)",
            xy=(nem_end[0], nem_end[1]),
            xytext=(1.15, 67.5),
            fontsize=6.7,
            color="#9A3412",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.8},
        )

        ax1.set_xlim(-0.02, 1.30)
        ax1.set_ylim(36.0, 82.0)
        ax2.set_xlim(-0.08, 3.30)
        ax1.set_xlabel("Realized API Cost Across Core-300 (USD)")
        ax2.set_xlabel("Nominal Active Inference FLOPs ($\\times 10^{17}$)")
        ax1.set_ylabel("Held-Out Pass Rate (%)")
        ax1.set_title("(a) Accuracy vs. API USD (with Post-Hoc Routing)")
        ax2.set_title("(b) Accuracy vs. Nominal Active FLOPs")

        for ax in (ax1, ax2):
            ax.grid(True, zorder=0)

        # Shared figure-level legend below panels
        handles = [
            Line2D(
                [0],
                [0],
                color=MODEL_STYLE[m]["color"],
                linestyle=MODEL_STYLE[m]["linestyle"],
                marker=MODEL_STYLE[m]["marker"],
                markersize=4.5,
                linewidth=1.5,
                label=MODEL_STYLE[m]["label"],
            )
            for m in plot_order
        ]
        handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    color="#374151",
                    linestyle="None",
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor="#374151",
                    markersize=5.0,
                    label="Hollow: Greedy N=1",
                ),
                Line2D(
                    [0],
                    [0],
                    color="#111827",
                    linestyle=":",
                    linewidth=1.2,
                    label="USD Pareto frontier",
                ),
            ]
        )
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=3,
            fontsize=6.8,
            columnspacing=1.0,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def render_repair_overfit_curves(repair_curves_csv: Path, out_path: Path) -> None:
    """Render Figure 5: Iterative repair selection k/M vs. held-out pass rate (integer turns)."""
    by_reg: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    n_by_reg: dict[str, int] = {}
    with repair_curves_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            reg = row["selection_regime"]
            n_by_reg[reg] = int(row["n_tasks"])
            by_reg[reg].append(
                (
                    int(row["turn"]),
                    float(row["mean_selection_test_rate"]) * 100.0,
                    float(row["heldout_pass_rate"]) * 100.0,
                )
            )

    with mpl.rc_context(_pub_rc()):
        fig, ax = plt.subplots(figsize=(4.2, 2.35), dpi=300, layout="constrained")

        vis = sorted(by_reg["native_visible"], key=lambda t: t[0])
        slf = sorted(by_reg["self_generated"], key=lambda t: t[0])

        turns = [p[0] for p in vis]
        v_sel = [p[1] for p in vis]
        v_ho = [p[2] for p in vis]
        s_sel = [p[1] for p in slf]
        s_ho = [p[2] for p in slf]

        # Visible tests (#0072B2): shaded widening overfitting gap
        ax.fill_between(turns, v_ho, v_sel, color="#0072B2", alpha=0.11, zorder=1)
        ax.plot(
            turns,
            v_sel,
            color="#0072B2",
            linestyle="--",
            marker="o",
            markerfacecolor="white",
            markersize=4.6,
            linewidth=1.6,
            label=f"Visible (n={n_by_reg['native_visible']}): sel. k/M",
            zorder=4,
        )
        ax.plot(
            turns,
            v_ho,
            color="#0072B2",
            linestyle="-",
            marker="o",
            markersize=4.6,
            linewidth=1.75,
            label=f"Visible (n={n_by_reg['native_visible']}): held-out",
            zorder=5,
        )

        # Self-generated tests (#D55E00)
        ax.plot(
            turns,
            s_sel,
            color="#D55E00",
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            markersize=4.3,
            linewidth=1.6,
            label=f"Self-tests (n={n_by_reg['self_generated']}): sel. k/M",
            zorder=4,
        )
        ax.plot(
            turns,
            s_ho,
            color="#D55E00",
            linestyle="-",
            marker="s",
            markersize=4.3,
            linewidth=1.75,
            label=f"Self-tests (n={n_by_reg['self_generated']}): held-out",
            zorder=5,
        )

        # Annotate widening visible-test gap at Turn 4
        ax.annotate(
            "",
            xy=(4.0, v_sel[-1]),
            xytext=(4.0, v_ho[-1]),
            arrowprops={"arrowstyle": "<->", "color": "#0072B2", "lw": 1.05},
        )
        ax.text(
            3.90,
            (v_sel[-1] + v_ho[-1]) / 2.0,
            f"Gap\n{v_sel[-1] - v_ho[-1]:.1f} pp",
            ha="right",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#005587",
        )

        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlim(-0.2, 4.25)
        ax.set_ylim(38.0, 72.5)
        ax.set_xlabel("Iterative Repair Turn (0 = Initial Greedy Attempt)")
        ax.set_ylabel("Pass Rate (%)")
        ax.set_title("Qwen3.5-9B Iterative Repair: Selection vs. Held-Out")
        ax.grid(True, zorder=0)
        fig.legend(
            loc="outside lower center",
            ncol=2,
            fontsize=6.5,
            columnspacing=0.8,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def render_lcb_thinking_crossover(lcb_csv: Path, out_path: Path) -> None:
    """Render Figure 6: LiveCodeBench thinking crossover (unified colorblind-safe palette)."""
    by_model: dict[str, dict[str, str]] = {}
    with lcb_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_model[row["model_id"]] = row

    labels = [lbl for _, lbl in TIER_ORDER]
    models = [mid for mid, _ in TIER_ORDER]

    greedy = [float(by_model[m]["greedy_n1_lcb"]) * 100.0 for m in models]
    codet16 = [float(by_model[m]["codet16_lcb"]) * 100.0 for m in models]
    oracle16 = [float(by_model[m]["oracle16_lcb"]) * 100.0 for m in models]
    thinking = [float(by_model[m]["thinking_n1_lcb"]) * 100.0 for m in models]
    deltas = [float(by_model[m]["thinking_minus_codet16"]) * 100.0 for m in models]
    trunc_pct = [int(by_model[m]["truncated_count"]) / 120.0 * 100.0 for m in models]
    cost_per_1k = [float(by_model[m]["thinking_usd_per_solved"]) * 1000.0 for m in models]

    with mpl.rc_context(_pub_rc()):
        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(8.4, 2.65),
            dpi=300,
            layout="constrained",
            gridspec_kw={"width_ratios": [1.38, 1.0]},
        )

        x = np.arange(len(models))
        w = 0.255
        ax1.bar(
            x - w,
            greedy,
            width=w,
            color="#CBD5E1",
            edgecolor="#374151",
            linewidth=0.55,
            zorder=3,
            label="Greedy N=1",
        )
        ax1.bar(
            x,
            codet16,
            width=w,
            color="#0072B2",
            edgecolor="#1F2937",
            linewidth=0.55,
            zorder=3,
            label="CodeT@16 (non-think)",
        )
        ax1.bar(
            x + w,
            thinking,
            width=w,
            color="#D55E00",
            edgecolor="#1F2937",
            linewidth=0.55,
            hatch="//",
            zorder=3,
            label="Thinking N=1 (12k)",
        )
        ax1.scatter(
            x,
            oracle16,
            marker="D",
            s=30,
            color="#1F2937",
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
            label="Oracle@16 (non-think)",
        )
        ax1.axhline(
            95.83,
            linestyle=MODEL_STYLE["gpt-6.1-sol"]["linestyle"],
            color=MODEL_STYLE["gpt-6.1-sol"]["color"],
            linewidth=1.5,
            zorder=2,
            label="GPT-6.1-Sol (95.8%)",
        )
        ax1.axvline(1.5, linestyle=":", color="#6B7280", linewidth=0.95)

        for i in range(len(models)):
            ax1.text(
                x[i],
                codet16[i] - 3.2,
                f"{codet16[i]:.1f}",
                ha="center",
                va="top",
                fontsize=6.7,
                fontweight="bold",
                color="white",
            )
            sign = "+" if deltas[i] >= 0 else ""
            x_nudge = 0.06 if deltas[i] < 0 else 0.02
            ax1.text(
                x[i] + w + x_nudge,
                thinking[i] + 1.8,
                f"{thinking[i]:.1f}%\n({sign}{deltas[i]:.1f})",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color="#9A3412" if deltas[i] < 0 else "#065F46",
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=6.9)
        ax1.set_ylabel("LiveCodeBench Pass Rate (%)")
        ax1.set_ylim(0, 108)
        ax1.grid(axis="y", zorder=0)
        ax1.set_title("(a) Parallel CodeT@16 vs. Serial Thinking (n=120)")
        ax1_handles = [
            Patch(facecolor="#CBD5E1", edgecolor="#374151", linewidth=0.55, label="Greedy N=1"),
            Patch(
                facecolor="#0072B2",
                edgecolor="#1F2937",
                linewidth=0.55,
                label="CodeT@16 (non-think)",
            ),
            Patch(
                facecolor="#D55E00",
                edgecolor="#1F2937",
                linewidth=0.55,
                hatch="//",
                label="Thinking N=1 (12k)",
            ),
            Line2D(
                [0],
                [0],
                color="none",
                marker="D",
                markersize=4.8,
                markerfacecolor="#1F2937",
                markeredgecolor="white",
                label="Oracle@16 (non-think)",
            ),
            Line2D(
                [0],
                [0],
                color=MODEL_STYLE["gpt-6.1-sol"]["color"],
                linestyle=MODEL_STYLE["gpt-6.1-sol"]["linestyle"],
                linewidth=1.5,
                label="GPT-6.1-Sol (95.8%)",
            ),
        ]
        ax1.legend(
            handles=ax1_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.35),
            ncol=3,
            fontsize=6.4,
            columnspacing=0.75,
        )

        # Panel (b): 12k truncation rate & cost per 1k solved
        bar_colors = ["#D55E00", "#D55E00", "#009E73", "#009E73"]
        bar_hatches = ["///", "///", "", ""]
        for i in range(len(models)):
            bar = ax2.bar(
                x[i],
                trunc_pct[i],
                width=0.52,
                color=bar_colors[i],
                edgecolor="#1F2937",
                linewidth=0.55,
                hatch=bar_hatches[i],
                zorder=3,
            )[0]
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                trunc_pct[i] + 1.4,
                f"{trunc_pct[i]:.1f}%\n(${cost_per_1k[i]:.2f}/1k)",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#111827",
            )
        ax2.axvline(1.5, linestyle=":", color="#6B7280", linewidth=0.95)
        ax2.legend(
            handles=[
                Patch(
                    facecolor="#D55E00",
                    edgecolor="#1F2937",
                    hatch="///",
                    label="Tier 1 (9-12B)",
                ),
                Patch(facecolor="#009E73", edgecolor="#1F2937", label="Tier 2 (21-31B)"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.35),
            ncol=2,
            fontsize=6.5,
            columnspacing=0.85,
        )

        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=6.6)
        ax2.set_ylabel("12k-Cap Truncation Rate (%)")
        ax2.set_ylim(0, 56)
        ax2.grid(axis="y", zorder=0)
        ax2.set_title("(b) Thinking 12k Truncation & Cost ($/1k solved)")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def verify_tier2_audit(annotated_csv: Path, blinding_key_csv: Path) -> None:
    """Print Tier-2 semantic root-cause breakdown and reward-hacking detector validation."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from nlp_eval.analysis.errors import validate_reward_hacking_detectors

    with annotated_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(r["human_primary_cause"].strip() for r in rows)
    print(f"Tier-2 audited rows: {len(rows)} | causes: {dict(counts.most_common())}")
    val = validate_reward_hacking_detectors(annotated_csv, blinding_key_csv)
    print(
        "Reward-hacking validation (n_repair="
        f"{val['n_annotated_repair']}, n_true_gaming={val['n_human_gaming']}): "
        f"any_gaming_flag={val['any_gaming_flag']} | "
        f"selection_overfit={val['selection_overfit']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory holding committed lightweight aggregate CSVs.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("paper/figures"),
        help="Destination directory for rendered paper PNGs.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional local runs/ directory to recompute cascade/router & repair-turn CSVs.",
    )
    args = parser.parse_args()

    core_results = args.results_dir / "exp-core-300-2026"
    lcb_results = args.results_dir / "exp-lcb-thinking-2026"

    if args.runs_dir is not None:
        core_run = args.runs_dir / "exp-core-300-2026"
        cascade_rows = compute_cascade_and_router_summary(
            core_run, core_results / "cascade_router_summary.csv"
        )
        print("Recomputed exact task-level cascade/router summary:")
        for row in cascade_rows:
            print(
                f"  {row['strategy']}: acc={row['accuracy']:.4f}, "
                f"usd=${row['realized_usd']:.4f}, $/solved=${row['usd_per_solved_task']:.6f} "
                f"({row['usd_delta_vs_frontier_pct']:+.2f}% vs frontier)"
            )
        turn_rows = compute_repair_turn_curves(core_run, core_results / "repair_turn_curves.csv")
        print(f"Recomputed repair turn curves: {len(turn_rows)} rows")

    render_scaling_vs_n(
        core_results / "summary_accuracy.csv",
        args.figures_dir / "scaling_vs_n.png",
    )
    render_benchmark_stratification(
        core_results / "summary_by_benchmark.csv",
        args.figures_dir / "benchmark_stratification.png",
    )
    render_error_decomposition(
        core_results / "summary_accuracy.csv",
        core_results / "tier2_annotated_blind.csv",
        args.figures_dir / "error_decomposition.png",
    )
    render_pareto_frontier(
        core_results / "pareto_cost.csv",
        core_results / "cascade_router_summary.csv",
        args.figures_dir / "pareto_frontier.png",
    )
    render_repair_overfit_curves(
        core_results / "repair_turn_curves.csv",
        args.figures_dir / "repair_overfit_curves.png",
    )
    render_lcb_thinking_crossover(
        lcb_results / "lcb_thinking_comparison.csv",
        args.figures_dir / "lcb_thinking_crossover.png",
    )
    print(f"Rendered all 6 publication figures (300 DPI) -> {args.figures_dir}")

    ann_csv = core_results / "tier2_annotated_blind.csv"
    key_csv = core_results / "tier2_blinding_key.csv"
    if ann_csv.exists() and key_csv.exists():
        verify_tier2_audit(ann_csv, key_csv)


if __name__ == "__main__":
    main()
