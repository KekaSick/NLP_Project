"""Tests for typed experiment configuration loading (exp.yaml)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nlp_eval.config import load_experiment_config


def test_load_valid_experiment_config_with_spec_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        """
experiment_id: exp-2026-main
gateways:
  opencode:
    kind: opencode
    base_url: https://opencode.ai/zen/v1
    api_key_env: OPENCODE_API_KEY
  openrouter:
    kind: openrouter
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
models:
  - model_id: qwen3-8b
    role: small_primary
    gateway: openrouter
    model_slug: qwen/qwen3-8b
    endpoint_pin: deepinfra/fp8
    quantization_pin: fp8
    total_params: 8200000000
    non_embedding_active_params: 6950000000
  - model_id: frontier-baseline
    role: large_frontier
    gateway: opencode
    model_slug: opencode/claude-sonnet-4.5
""",
        encoding="utf-8",
    )

    cfg = load_experiment_config(cfg_path)

    assert cfg.experiment_id == "exp-2026-main"
    assert cfg.seed == 2026
    assert cfg.budget.hard_cap_usd == 40.0
    assert cfg.budget.max_input_tokens_code_gen == 1200
    assert cfg.budget.max_input_tokens_repair == 2500
    assert cfg.budget.max_repair_feedback_tokens == 400
    assert cfg.budget.max_output_tokens == 1536
    assert cfg.budget.max_output_tokens_thinking == 4096
    assert cfg.budget.max_retries == 2
    assert len(cfg.models) == 2


def test_rejects_model_referencing_unknown_gateway(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad_gateway.yaml"
    cfg_path.write_text(
        """
experiment_id: bad-gw
gateways:
  opencode:
    kind: opencode
    base_url: https://opencode.ai/zen/v1
    api_key_env: OPENCODE_API_KEY
models:
  - model_id: qwen3-8b
    role: small_primary
    gateway: missing_gw
    model_slug: qwen/qwen3-8b
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_experiment_config(cfg_path)


def test_rejects_negative_or_zero_budget_cap(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad_budget.yaml"
    cfg_path.write_text(
        """
experiment_id: bad-budget
budget:
  hard_cap_usd: 0
gateways:
  opencode:
    kind: opencode
    base_url: https://opencode.ai/zen/v1
    api_key_env: OPENCODE_API_KEY
models:
  - model_id: qwen3-32b
    role: large_same_family
    gateway: opencode
    model_slug: opencode/qwen3-32b
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_experiment_config(cfg_path)
