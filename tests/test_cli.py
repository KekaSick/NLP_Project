"""Tests for the nlp-eval CLI skeleton."""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import nlp_eval.cli as cli_mod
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


def test_generate_and_generate_tests_inherit_config_subset_mode_and_allow_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str]] = []

    async def fake_run_generate(cfg: Any, *, subset: str, **kwargs: Any) -> list[Any]:
        seen.append(("generate", subset))
        return []

    async def fake_run_generate_tests(
        cfg: Any, *, subset: str, **kwargs: Any
    ) -> tuple[list[Any], int]:
        seen.append(("generate-tests", subset))
        return [], 0

    monkeypatch.setattr(cli_mod, "run_generate", fake_run_generate)
    monkeypatch.setattr(cli_mod, "run_generate_tests", fake_run_generate_tests)

    runner = CliRunner()
    core_cfg = Path("configs/exp_core_300.yaml")

    # Omitting --subset inherits subset_mode: full from configs/exp_core_300.yaml
    res1 = runner.invoke(app, ["generate", "--config", str(core_cfg)])
    assert res1.exit_code == 0, res1.output
    assert "subset=full" in res1.output

    res2 = runner.invoke(app, ["generate-tests", "--config", str(core_cfg)])
    assert res2.exit_code == 0, res2.output
    assert "subset=full" in res2.output

    # Explicit --subset pilot still overrides config.subset_mode
    res3 = runner.invoke(app, ["generate", "--config", str(core_cfg), "--subset", "pilot"])
    assert res3.exit_code == 0, res3.output
    assert "subset=pilot" in res3.output

    assert seen == [
        ("generate", "full"),
        ("generate-tests", "full"),
        ("generate", "pilot"),
    ]
