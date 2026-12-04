"""Content-addressed cache key derivation for model inference calls."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class CacheKeyInput:
    """All request dimensions that determine a cached inference response."""

    gateway: str
    model_slug: str
    endpoint_pin: str | None
    quantization_pin: str | None
    stage: str
    messages: Sequence[Mapping[str, Any]]
    temperature: float
    top_p: float
    max_tokens: int
    reasoning_config: Mapping[str, Any] | None
    sample_idx: int
    replicate_idx: int = 0


def hash_rendered_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return a canonical SHA-256 hex digest of the rendered chat messages."""
    canonical = _canonical_json(list(messages))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_cache_key(params: CacheKeyInput) -> str:
    """Compute the content-addressed SHA-256 cache key for an inference call."""
    rendered_messages_hash = hash_rendered_messages(params.messages)
    payload = {
        "gateway": params.gateway,
        "model_slug": params.model_slug,
        "endpoint_pin": params.endpoint_pin,
        "quantization_pin": params.quantization_pin,
        "stage": params.stage,
        "rendered_messages_hash": rendered_messages_hash,
        "temperature": float(params.temperature),
        "top_p": float(params.top_p),
        "max_tokens": int(params.max_tokens),
        "reasoning_config": (
            dict(params.reasoning_config) if params.reasoning_config is not None else None
        ),
        "sample_idx": params.sample_idx,
        "replicate_idx": int(params.replicate_idx),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
