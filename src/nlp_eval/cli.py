"""CLI entry point for the nlp-eval pipeline."""

import asyncio
from pathlib import Path
from typing import Annotated, Literal

import typer

from nlp_eval.analysis.runner import run_analysis
from nlp_eval.config import load_experiment_config
from nlp_eval.datasets.prepare import prepare_datasets_from_fixtures, prepare_datasets_live
from nlp_eval.evaluation.heldout_eval import run_heldout_evaluation
from nlp_eval.gateways.budget import BudgetExceededError
from nlp_eval.gateways.preflight import run_preflight
from nlp_eval.generation.runner import run_generate, run_generate_tests
from nlp_eval.repair.runner import run_repair
from nlp_eval.schemas import BudgetN
from nlp_eval.selection.matrix import run_selection_matrix
from nlp_eval.selection.policies import run_offline_selection_streaming

_VALID_BUDGETS: set[int] = {1, 2, 3, 4, 5, 8, 16}


def _parse_budgets(raw: str) -> tuple[BudgetN, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise typer.BadParameter("At least one budget N must be provided (e.g. '1,2,4,8,16').")
    parsed: list[BudgetN] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid budget integer: {part!r}") from exc
        if val not in _VALID_BUDGETS:
            raise typer.BadParameter(
                f"Unsupported budget N={val}; supported values: {sorted(_VALID_BUDGETS)}"
            )
        parsed.append(val)  # type: ignore[arg-type]
    return tuple(parsed)

app = typer.Typer(
    name="nlp-eval",
    help="Reproducible evaluation pipeline for What Small Coding Models Can and Cannot Do.",
    no_args_is_help=True,
)

ConfigOption = Annotated[
    Path,
    typer.Option(
        "--config",
        help="Path to the experiment YAML configuration file.",
    ),
]


def _not_implemented(stage: str, config: Path) -> None:
    typer.echo(
        f"Stage '{stage}' is not implemented yet (config: {config}).",
        err=True,
    )
    raise typer.Exit(code=2)


@app.command("preflight")
def preflight(config: ConfigOption) -> None:
    """Verify live gateway catalogs, thinking compliance probes, and budget cap."""
    exp_cfg = load_experiment_config(config)
    try:
        report = asyncio.run(run_preflight(exp_cfg))
    except BudgetExceededError as exc:
        typer.echo(f"Preflight budget check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.echo(f"Preflight failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Locked {len(report.models_lock.models)} models -> {report.lock_path}")
    for item in report.line_items:
        typer.echo(
            f"  - {item.label}: expected=${item.expected_usd:.2f}, "
            f"worst_case=${item.worst_case_usd:.2f}"
        )
    typer.echo(
        f"Total: expected=${report.expected_total_usd:.2f}, "
        f"worst_case=${report.worst_case_total_usd:.2f}, "
        f"hard_cap=${report.hard_cap_usd:.2f}"
    )


@app.command("prepare-datasets")
def prepare_datasets(
    config: ConfigOption,
    fixtures_dir: Annotated[
        Path | None,
        typer.Option(
            "--fixtures-dir",
            help="Optional local JSONL fixtures directory for offline/dry-run preparation.",
        ),
    ] = None,
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            help="Local cache directory for pinned live benchmark downloads.",
        ),
    ] = Path("data_cache"),
) -> None:
    """Download pinned benchmarks, build stratified manifests, and parse visible tests."""
    exp_cfg = load_experiment_config(config)
    try:
        if fixtures_dir is not None:
            report = prepare_datasets_from_fixtures(exp_cfg, fixtures_dir)
        else:
            report = prepare_datasets_live(exp_cfg, cache_dir=cache_dir)
    except Exception as exc:
        typer.echo(f"Dataset preparation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Prepared {report.total_task_instances} Task Instances -> {report.lock_path}"
    )
    for b in report.datasets_lock.benchmarks:
        typer.echo(
            f"  - {b.benchmark} ({b.revision_or_tag}): {b.task_instance_count} instances, "
            f"visible_coverage={b.visible_tests_coverage:.1%}"
        )


@app.command("generate")
def generate(
    config: ConfigOption,
    subset: Annotated[
        Literal["pilot", "full"] | None,
        typer.Option(
            "--subset",
            help="Override config subset_mode ('pilot' or 'full'); defaults to config.subset_mode.",
        ),
    ] = None,
    ablation: Annotated[
        Literal["main", "thinking"],
        typer.Option(
            "--ablation",
            help="Run standard non-thinking main pool or thinking ablation.",
        ),
    ] = "main",
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            help="Maximum concurrent in-flight API requests per model.",
        ),
    ] = 6,
) -> None:
    """Generate greedy N=1 and sampled N=16 Candidate Pools into candidates.jsonl."""
    exp_cfg = load_experiment_config(config)
    eff_subset: Literal["pilot", "full"] = subset if subset is not None else exp_cfg.subset_mode
    try:
        records = asyncio.run(
            run_generate(
                exp_cfg,
                subset=eff_subset,
                ablation=ablation,
                max_concurrency=max_concurrency,
            )
        )
    except Exception as exc:
        typer.echo(f"Generation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Saved {len(records)} candidates (subset={eff_subset}, ablation={ablation}).")


@app.command("generate-tests")
def generate_tests(
    config: ConfigOption,
    subset: Annotated[
        Literal["pilot", "full"] | None,
        typer.Option(
            "--subset",
            help="Override config subset_mode ('pilot' or 'full'); defaults to config.subset_mode.",
        ),
    ] = None,
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            help="Maximum concurrent in-flight API requests per model.",
        ),
    ] = 6,
) -> None:
    """Synthesize and AST-validate Self-Generated Tests for small models."""
    exp_cfg = load_experiment_config(config)
    eff_subset: Literal["pilot", "full"] = subset if subset is not None else exp_cfg.subset_mode
    try:
        tests, discarded = asyncio.run(
            run_generate_tests(exp_cfg, subset=eff_subset, max_concurrency=max_concurrency)
        )
    except Exception as exc:
        typer.echo(f"Self-test generation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Saved {len(tests)} valid self-generated tests "
        f"({discarded} discarded, subset={eff_subset})."
    )


@app.command("run-selection-matrix")
def run_selection_matrix_cmd(config: ConfigOption) -> None:
    """Execute Candidate Pools against Selection Tests inside the Linux Docker sandbox."""
    exp_cfg = load_experiment_config(config)
    try:
        rows = run_selection_matrix(exp_cfg)
    except Exception as exc:
        typer.echo(f"Selection matrix execution failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Recorded {len(rows)} N x M execution matrix entries.")


@app.command("repair")
def repair(config: ConfigOption) -> None:
    """Run matched-budget iterative Repair Trajectories driven by Selection Tests."""
    exp_cfg = load_experiment_config(config)
    try:
        trajs = asyncio.run(run_repair(exp_cfg))
    except Exception as exc:
        typer.echo(f"Repair ablation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Saved {len(trajs)} iterative repair trajectories.")


@app.command("select")
def select(
    config: ConfigOption,
    budgets: Annotated[
        str,
        typer.Option(
            "--budgets",
            help="Comma-separated N budgets to evaluate offline (e.g. '1,2,4,8,16').",
        ),
    ] = "1,2,3,4,5,8,16",
    subsamples: Annotated[
        int,
        typer.Option(
            "--subsamples",
            min=1,
            help="Number of seeded subsamples for intermediate N (1 < N < pool_size).",
        ),
    ] = 200,
) -> None:
    """Run offline Selection Policies (CodeT, MBR-EXEC, pass-count) over Execution Matrix."""
    exp_cfg = load_experiment_config(config)
    parsed_budgets = _parse_budgets(budgets)
    try:
        count = run_offline_selection_streaming(exp_cfg, budgets=parsed_budgets, b_sub=subsamples)
    except Exception as exc:
        typer.echo(f"Offline selection failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Computed {count} frozen offline selection decisions.")


@app.command("evaluate-heldout")
def evaluate_heldout(config: ConfigOption) -> None:
    """Run isolated post-hoc Final Evaluation Tests inside pinned Docker containers."""
    exp_cfg = load_experiment_config(config)
    try:
        rows = run_heldout_evaluation(exp_cfg)
    except Exception as exc:
        typer.echo(f"Held-out evaluation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Recorded {len(rows)} held-out evaluation results.")


@app.command("analyze")
def analyze(
    config: ConfigOption,
    tier2_count: Annotated[
        int,
        typer.Option(
            "--tier2-count",
            help="Target number of blinded failure cases exported to the Tier-2 packet.",
        ),
    ] = 150,
) -> None:
    """Compute Pareto tables/plots, bootstrap CIs, Tier-1 breakdown, and Tier-2 packet."""
    exp_cfg = load_experiment_config(config)
    try:
        artifacts = run_analysis(exp_cfg, tier2_target_count=tier2_count)
    except Exception as exc:
        typer.echo(f"Analysis failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Analysis complete -> {artifacts.analysis_dir} "
        f"({len(artifacts.plot_paths)} plots, CSV/MD/TeX tables, Tier-2 packet)."
    )
