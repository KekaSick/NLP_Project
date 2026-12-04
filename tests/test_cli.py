"""Tests for the nlp-eval CLI skeleton."""

from typer.testing import CliRunner

from nlp_eval.cli import app

EXPECTED_SUBCOMMANDS = (
    "preflight",
    "prepare-datasets",
    "generate",
    "generate-tests",
    "run-selection-matrix",
    "repair",
    "select",
    "evaluate-heldout",
    "analyze",
)


def test_help_lists_all_nine_pipeline_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in EXPECTED_SUBCOMMANDS:
        assert command in result.output, f"Missing subcommand {command!r} in --help output"


def test_each_subcommand_exposes_help_with_config_option() -> None:
    runner = CliRunner()
    for command in EXPECTED_SUBCOMMANDS:
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, f"{command} --help failed: {result.output}"
        assert "--config" in result.output
