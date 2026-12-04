"""Typed experiment configuration loader (exp.yaml)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from nlp_eval.schemas import (
    ApiProtocol,
    ArchitectureType,
    BillingMode,
    GatewayKind,
    ModelRole,
    ReasoningOffMode,
    StrictModel,
)


class BudgetConfig(StrictModel):
    hard_cap_usd: float = Field(default=40.0, gt=0.0)
    max_input_tokens_code_gen: int = Field(default=1200, gt=0)
    max_input_tokens_repair: int = Field(default=2500, gt=0)
    max_repair_feedback_tokens: int = Field(default=400, gt=0)
    max_output_tokens: int = Field(default=1536, gt=0)
    max_output_tokens_thinking: int = Field(default=4096, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)


class GatewayConfig(StrictModel):
    kind: GatewayKind
    base_url: str = Field(min_length=1)
    models_url: str | None = None
    api_key_env: str = Field(min_length=1)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    user_agent: str | None = None
    session_header_name: str | None = None
    session_id: str | None = None


class ModelSpec(StrictModel):
    model_id: str = Field(min_length=1)
    role: ModelRole
    architecture_type: ArchitectureType = "dense"
    gateway: str = Field(min_length=1)
    model_slug: str = Field(min_length=1)
    endpoint_pin: str | None = None
    quantization_pin: str | None = None
    api_protocol: ApiProtocol | None = None
    api_base_url: str | None = None
    reasoning_off_mode: ReasoningOffMode | None = None
    billing_mode: BillingMode = "per_token"
    total_params: int | None = Field(default=None, gt=0)
    non_embedding_active_params: int | None = Field(default=None, gt=0)
    fallback_input_usd_per_1m: float | None = Field(default=None, ge=0.0)
    fallback_output_usd_per_1m: float | None = Field(default=None, ge=0.0)
    enable_thinking_ablation: bool = False
    enable_repair_ablation: bool = False


class BenchmarksConfig(StrictModel):
    humaneval_plus_count: int = Field(default=164, gt=0)
    bigcodebench_hard_paired_tasks: int = Field(default=75, gt=0)
    livecodebench_per_difficulty: int = Field(default=50, gt=0)
    livecodebench_release: str = Field(default="release_v6", min_length=1)


class DockerConfig(StrictModel):
    memory_limit: str = Field(default="4g", min_length=1)
    cpus: float = Field(default=2.0, gt=0.0)
    pids_limit: int = Field(default=256, gt=0)
    per_test_timeout_seconds: float = Field(default=10.0, gt=0.0)
    tmpfs_size: str = Field(default="512m", min_length=1)
    require_pinned_digests: bool = True
    images: dict[str, str] = Field(default_factory=dict)


class ExperimentConfig(StrictModel):
    experiment_id: str = Field(min_length=1)
    seed: int = 2026
    runs_dir: Path = Path("runs")
    subset_mode: Literal["pilot", "full"] = "full"
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    gateways: dict[str, GatewayConfig] = Field(min_length=1)
    models: list[ModelSpec] = Field(min_length=1)
    benchmarks: BenchmarksConfig = Field(default_factory=BenchmarksConfig)
    docker: DockerConfig = Field(default_factory=DockerConfig)

    @model_validator(mode="after")
    def _validate_model_gateways_and_unique_ids(self) -> "ExperimentConfig":
        seen_ids: set[str] = set()
        for model in self.models:
            if model.model_id in seen_ids:
                raise ValueError(f"Duplicate model_id in config: {model.model_id!r}")
            seen_ids.add(model.model_id)
            if model.gateway not in self.gateways:
                raise ValueError(
                    f"Model {model.model_id!r} references unknown gateway {model.gateway!r}"
                )
        return self


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a UTF-8 YAML file."""
    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Experiment config at {path} must be a YAML mapping")
    return ExperimentConfig.model_validate(data)
