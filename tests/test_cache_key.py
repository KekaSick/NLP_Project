"""Tests for content-addressed cache key generation."""

import pytest

from nlp_eval.cache_key import CacheKeyInput, build_cache_key, hash_rendered_messages


def _base_params(**overrides: object) -> CacheKeyInput:
    defaults: dict[str, object] = {
        "gateway": "openrouter",
        "model_slug": "qwen/qwen3-8b",
        "endpoint_pin": "deepinfra/fp8",
        "quantization_pin": "fp8",
        "stage": "code_gen",
        "messages": [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": "def add(a, b): ..."},
        ],
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 1536,
        "reasoning_config": {"enabled": False},
        "sample_idx": 0,
    }
    defaults.update(overrides)
    return CacheKeyInput(**defaults)  # type: ignore[arg-type]


def test_cache_key_is_deterministic_and_hex_sha256() -> None:
    key1 = build_cache_key(_base_params())
    key2 = build_cache_key(_base_params())

    assert key1 == key2
    assert len(key1) == 64
    assert all(ch in "0123456789abcdef" for ch in key1)


def test_message_hashing_is_invariant_to_dict_key_insertion_order() -> None:
    msg_a = [{"role": "user", "content": "solve x"}]
    msg_b = [{"content": "solve x", "role": "user"}]

    assert hash_rendered_messages(msg_a) == hash_rendered_messages(msg_b)


def test_numeric_float_normalization_keeps_int_and_float_temperatures_identical() -> None:
    k_int = build_cache_key(_base_params(temperature=0, top_p=1))
    k_float = build_cache_key(_base_params(temperature=0.0, top_p=1.0))
    assert k_int == k_float


def test_distinct_keys_for_different_repair_tracebacks_and_selection_regimes() -> None:
    native_turn_1 = _base_params(
        stage="repair:native_visible",
        temperature=0.2,
        messages=[
            {"role": "user", "content": "Spec + code + native test AssertionError: 3 != 4"},
        ],
    )
    self_turn_1 = _base_params(
        stage="repair:self_generated",
        temperature=0.2,
        messages=[
            {"role": "user", "content": "Spec + code + self test AssertionError: 3 != 5"},
        ],
    )
    native_turn_2 = _base_params(
        stage="repair:native_visible",
        temperature=0.2,
        messages=[
            {"role": "user", "content": "Spec + fixed_code + native test IndexError"},
        ],
    )

    keys = {
        build_cache_key(native_turn_1),
        build_cache_key(self_turn_1),
        build_cache_key(native_turn_2),
    }
    assert len(keys) == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("gateway", "opencode"),
        ("model_slug", "qwen/qwen3-4b"),
        ("endpoint_pin", "together/bf16"),
        ("quantization_pin", "bf16"),
        ("stage", "test_gen"),
        ("temperature", 0.0),
        ("top_p", 1.0),
        ("max_tokens", 4096),
        ("reasoning_config", {"enabled": True}),
        ("sample_idx", 1),
    ],
)
def test_changing_any_cache_key_dimension_changes_hash(field: str, value: object) -> None:
    base = build_cache_key(_base_params())
    mutated = build_cache_key(_base_params(**{field: value}))
    assert mutated != base
