"""Canonical versioned schemas for lock files and pipeline JSONL artifacts."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"

GatewayKind = Literal["opencode", "openrouter", "custom"]
ArchitectureType = Literal["dense", "moe", "frontier"]
ApiProtocol = Literal["chat_completions", "responses", "anthropic_messages"]
ReasoningOffMode = Literal["openrouter_exclude", "effort_none", "anthropic_disabled", "omit"]
ReasoningMode = Literal["none", "native"]
ReasoningEffort = Literal["low", "medium", "high", "max"]
FinishReason = Literal["stop", "length", "content_filter", "refusal", "other"]
CompletionStatus = Literal["ok", "policy_refusal", "empty_completion", "truncated_completion"]
BillingMode = Literal["per_token", "subscription_quota"]
ModelRole = Literal[
    "small_primary",
    "small_secondary",
    "large_same_family",
    "large_frontier",
]
BenchmarkName = Literal["humaneval_plus", "bigcodebench_hard", "livecodebench"]
SelectionRegime = Literal["native_visible", "self_generated", "combined"]
RepairRegime = Literal["native_visible", "self_generated"]
SelectionPolicyName = Literal[
    "pass_count_first",
    "pass_count_tieset",
    "codet_sqrt",
    "codet_linear",
    "mbr_exec",
]
BudgetN = Literal[1, 2, 3, 4, 5, 8, 16]
FallbackReason = Literal[
    "none",
    "empty_selection_suite",
    "zero_tests_passed",
    "all_candidates_crashed",
]
SandboxStatus = Literal["pass", "fail", "timeout", "infra_error"]
CostStage = Literal["preflight", "code_gen", "test_gen", "repair", "thinking_ablation"]
ThinkingCompliance = Literal["verified", "unverified_telemetry", "not_applicable"]


class StrictModel(BaseModel):
    """Base schema rejecting unknown fields for strict contract validation."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Lock files: models.lock.json, datasets.lock.json, containers.lock.json
# ---------------------------------------------------------------------------


class LockedModelEntry(StrictModel):
    model_id: str = Field(min_length=1)
    role: ModelRole
    architecture_type: ArchitectureType = "dense"
    gateway: GatewayKind
    model_slug: str = Field(min_length=1)
    endpoint_pin: str | None = None
    quantization_pin: str | None = None
    allow_fallbacks: bool = False
    require_parameters: bool = True
    api_protocol: ApiProtocol = "chat_completions"
    api_base_url: str | None = None
    supports_reasoning_param: bool = True
    supports_temperature: bool = True
    supports_top_p: bool = True
    reasoning_mode: ReasoningMode = "none"
    reasoning_effort: ReasoningEffort | None = None
    reasoning_off_mode: ReasoningOffMode = "openrouter_exclude"
    max_output_tokens: int | None = Field(default=None, gt=0)
    pool_size: int | None = Field(default=None, gt=0)
    billing_mode: BillingMode = "per_token"
    enable_repair_ablation: bool = False
    total_params: int | None = Field(default=None, gt=0)
    non_embedding_active_params: int | None = Field(default=None, gt=0)
    input_usd_per_1m: float = Field(ge=0.0)
    output_usd_per_1m: float = Field(ge=0.0)
    thinking_compliance: ThinkingCompliance

    @model_validator(mode="after")
    def _validate_openrouter_pinning(self) -> "LockedModelEntry":
        if self.gateway == "openrouter":
            if not self.endpoint_pin:
                raise ValueError("OpenRouter models must pin a single full endpoint_pin")
            if not self.quantization_pin:
                raise ValueError("OpenRouter models must pin a single quantization_pin")
            if self.allow_fallbacks:
                raise ValueError("OpenRouter models must set allow_fallbacks=False")
            if not self.require_parameters:
                raise ValueError("OpenRouter models must set require_parameters=True")
        return self


class ModelsLock(StrictModel):
    schema_version: str = SCHEMA_VERSION
    locked_at_utc: datetime
    models: list[LockedModelEntry] = Field(min_length=1)


class LockedBenchmarkEntry(StrictModel):
    benchmark: BenchmarkName
    source_id: str = Field(min_length=1)
    revision_or_tag: str = Field(min_length=1)
    task_instance_count: int = Field(gt=0)
    visible_tests_coverage: float = Field(ge=0.0, le=1.0)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DatasetsLock(StrictModel):
    schema_version: str = SCHEMA_VERSION
    locked_at_utc: datetime
    seed: int = 2026
    benchmarks: list[LockedBenchmarkEntry] = Field(min_length=1)


class ContainersLock(StrictModel):
    schema_version: str = SCHEMA_VERSION
    locked_at_utc: datetime
    images: dict[str, str] = Field(min_length=1)

    @field_validator("images")
    @classmethod
    def _require_pinned_sha256_digests(cls, value: dict[str, str]) -> dict[str, str]:
        for name, ref in value.items():
            if "@sha256:" not in ref:
                raise ValueError(
                    f"Container image '{name}' must be pinned by @sha256 digest, got {ref!r}"
                )
            _, digest = ref.split("@sha256:", 1)
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(
                    f"Container image '{name}' has invalid sha256 digest in {ref!r}"
                )
        return value


# ---------------------------------------------------------------------------
# Sandbox contract & stage artifacts
# ---------------------------------------------------------------------------


class SandboxResult(StrictModel):
    status: SandboxStatus
    exception_type: str | None = None
    stderr_tail: str = ""
    normalized_output: str | None = None
    duration_ms: int = Field(ge=0)
    container_exit_code: int


class CandidateRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    candidate_id: str = Field(min_length=1)
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    benchmark: BenchmarkName
    variant: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    stage: Literal["code_gen", "thinking_ablation"]
    decoding_mode: Literal["greedy", "sampled", "thinking"]
    sample_idx: int = Field(ge=0)
    cache_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_response: str
    extracted_code: str
    extraction_status: Literal["ok", "fenced", "raw_fallback", "empty", "syntax_error"]
    sanitized_code: str
    sanitizer_applied: bool = False
    finish_reason: FinishReason = "stop"
    completion_status: CompletionStatus = "ok"
    created_at_utc: datetime


class SelectionTestRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    test_id: str = Field(min_length=1)
    task_instance_id: str = Field(min_length=1)
    source: RepairRegime
    model_id: str | None = None
    test_kind: Literal["assert", "doctest", "stdin_stdout", "function_call"]
    code_or_input: str = Field(min_length=1)
    expected_output: str | None = None
    ast_valid: bool
    parse_status: str = Field(min_length=1)
    cache_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ExecutionMatrixRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    task_instance_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    sample_idx: int = Field(ge=0)
    test_id: str = Field(min_length=1)
    test_source: RepairRegime
    result: SandboxResult
    execution_fingerprint: str | None = None


class RepairCheckpoint(StrictModel):
    turn: int = Field(ge=0, le=4)
    candidate_id: str = Field(min_length=1)
    code: str
    cache_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    selection_passed: bool
    selection_pass_count: int = Field(default=0, ge=0)
    selection_total_count: int = Field(default=0, ge=0)
    selection_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    feedback_excerpt: str | None = None
    feedback_tokens: int = Field(default=0, ge=0)


class RepairTrajectoryRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    trajectory_id: str = Field(min_length=1)
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    selection_regime: RepairRegime
    stopped_early: bool
    stop_turn: int = Field(ge=0, le=4)
    checkpoints: list[RepairCheckpoint] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_checkpoints_match_stop_turn(self) -> "RepairTrajectoryRecord":
        turns = [cp.turn for cp in self.checkpoints]
        if turns != list(range(len(turns))):
            raise ValueError(f"Repair checkpoints must have contiguous turns 0..k, got {turns}")
        if self.stop_turn != turns[-1]:
            raise ValueError(
                f"stop_turn ({self.stop_turn}) must equal final checkpoint turn ({turns[-1]})"
            )
        return self


class SelectionDecisionRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    selection_regime: SelectionRegime
    policy: SelectionPolicyName
    budget_n: BudgetN
    subsample_id: int = Field(ge=0)
    subsample_indices: list[int] = Field(min_length=1)
    selected_candidate_id: str = Field(min_length=1)
    tied_candidate_ids: list[str] = Field(min_length=1)
    selection_applicable: bool
    fallback_reason: FallbackReason = "none"
    selected_in_modal_cluster: bool | None = None

    @model_validator(mode="after")
    def _validate_subsample_and_fallback(self) -> "SelectionDecisionRecord":
        if len(self.subsample_indices) != self.budget_n:
            raise ValueError(
                f"subsample_indices length ({len(self.subsample_indices)}) "
                f"must match budget_n ({self.budget_n})"
            )
        if any(i < 0 for i in self.subsample_indices) or len(set(self.subsample_indices)) != len(
            self.subsample_indices
        ):
            raise ValueError("subsample_indices must be distinct non-negative indices")
        if not self.selection_applicable and self.fallback_reason == "none":
            raise ValueError("fallback_reason must be set when selection_applicable is False")
        return self


class HeldOutResultRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    target_kind: Literal["candidate", "repair_checkpoint"]
    target_id: str = Field(min_length=1)
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    benchmark: BenchmarkName
    model_id: str = Field(min_length=1)
    repair_turn: int | None = Field(default=None, ge=0, le=4)
    base_passed: bool | None = None
    plus_passed: bool | None = None
    passed: bool
    result: SandboxResult
    image_digest: str = Field(min_length=1)
    execution_fingerprint: str | None = None

    @model_validator(mode="after")
    def _validate_repair_turn(self) -> "HeldOutResultRecord":
        if self.target_kind == "repair_checkpoint" and self.repair_turn is None:
            raise ValueError("repair_turn is required when target_kind is 'repair_checkpoint'")
        if self.target_kind == "candidate" and self.repair_turn is not None:
            raise ValueError("repair_turn must be None when target_kind is 'candidate'")
        return self


class CostRecord(StrictModel):
    schema_version: str = SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    cache_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1)
    gateway: GatewayKind
    billing_mode: BillingMode = "per_token"
    stage: CostStage
    cache_stage_tag: str | None = None
    attempt_idx: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    snapshot_usd: float = Field(ge=0.0)
    gateway_reported_usd: float | None = Field(default=None, ge=0.0)
    estimated_flops: float | None = Field(default=None, ge=0.0)
    latency_ms: int = Field(ge=0)
    timestamp_utc: datetime
