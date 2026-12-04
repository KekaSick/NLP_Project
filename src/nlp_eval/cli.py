"""CLI entry point for the nlp-eval pipeline."""

import asyncio
from pathlib import Path
from typing import Annotated, Literal

import typer

from nlp_eval.config import load_experiment_config
from nlp_eval.datasets.prepare import prepare_datasets_from_fixtures
from nlp_eval.gateways.budget import BudgetExceededError
from nlp_eval.gateways.preflight import run_preflight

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
) -> None:
    """Download pinned benchmarks, build stratified manifests, and parse visible tests."""
    exp_cfg = load_experiment_config(config)
    if fixtures_dir is None:
        typer.echo(
            "Live HuggingFace/EvalPlus download requires --fixtures-dir or live dataset setup "
            "(Ticket #11).",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        report = prepare_datasets_from_fixtures(exp_cfg, fixtures_dir)
    except Exception as exc:
        typer.echo(f"Dataset preparation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Prepared {report.total_task_instances} Task Instances -> {report.lock_path}"
    )
    for b in report.datasets_lock.benchmarks:
        typer.echo(
            f"  - {b.benchmark}: {b.task_instance_count} instances, "
            f"visible_coverage={b.visible_tests_coverage:.1%}"
        )


@app.command("generate")
def generate(
    config: ConfigOption,
    subset: Annotated[
        Literal["pilot", "full"],
        typer.Option("--subset", help="Run pilot (15 tasks) or full (464 instances) subset."),
    ] = "pilot",
    ablation: Annotated[
        Literal["main", "thinking"],
        typer.Option(
            "--ablation",
            help="Run standard non-thinking main pool or thinking ablation.",
        ),
    ] = "main",
) -> None:
    """Generate greedy N=1 and sampled N=16 Candidate Pools into candidates.jsonl."""
    _not_implemented(f"generate (subset={subset}, ablation={ablation})", config)


@app.command("generate-tests")
def generate_tests(config: ConfigOption) -> None:
    """Synthesize and AST-validate Self-Generated Tests for small models."""
    _not_implemented("generate-tests", config)


@app.command("run-selection-matrix")
def run_selection_matrix(config: ConfigOption) -> None:
    """Execute Candidate Pools against Selection Tests inside the Linux Docker sandbox."""
    _not_implemented("run-selection-matrix", config)


@app.command("repair")
def repair(config: ConfigOption) -> None:
    """Run matched-budget iterative Repair Trajectories driven by Selection Tests."""
    _not_implemented("repair", config)


@app.command("select")
def select(config: ConfigOption) -> None:
    """Run offline Selection Policies (CodeT, MBR-EXEC, pass-count) over Execution Matrix."""
    _not_implemented("select", config)


@app.command("evaluate-heldout")
def evaluate_heldout(config: ConfigOption) -> None:
    """Run isolated post-hoc Final Evaluation Tests inside pinned Docker containers."""
    _not_implemented("evaluate-heldout", config)


@app.command("analyze")
def analyze(config: ConfigOption) -> None:
    """Compute Pareto tables/plots, bootstrap CIs, Tier-1 breakdown, and Tier-2 packet."""
    _not_implemented("analyze", config)
