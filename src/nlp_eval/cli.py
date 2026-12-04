"""CLI entry point for the nlp-eval pipeline."""

from pathlib import Path
from typing import Annotated, Literal

import typer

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
    _not_implemented("preflight", config)


@app.command("prepare-datasets")
def prepare_datasets(config: ConfigOption) -> None:
    """Download pinned benchmarks, build stratified manifests, and parse visible tests."""
    _not_implemented("prepare-datasets", config)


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
