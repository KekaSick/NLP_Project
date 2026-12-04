"""Unified OpenAI-compatible async gateway adapter (OpenCode primary, OpenRouter co-primary)."""

import asyncio
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx

from nlp_eval.cache_key import CacheKeyInput, build_cache_key
from nlp_eval.config import GatewayConfig
from nlp_eval.gateways.budget import (
    AtomicBudgetLedger,
    compute_estimated_flops,
    compute_usd,
    compute_worst_case_call_usd,
)
from nlp_eval.gateways.cache import CachedInference, ResponseCache
from nlp_eval.schemas import CostRecord, CostStage, LockedModelEntry

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class GatewayAPIError(RuntimeError):
    """Non-retryable or exhausted HTTP error returned by an inference gateway."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Gateway HTTP {status_code}: {message}")
        self.status_code = status_code


@dataclass(frozen=True)
class GatewayRequest:
    model: LockedModelEntry
    stage: CostStage
    messages: Sequence[Mapping[str, Any]]
    temperature: float
    top_p: float
    max_tokens: int
    max_input_tokens: int
    reasoning_enabled: bool = False
    sample_idx: int = 0
    cache_stage_tag: str | None = None


@dataclass(frozen=True)
class GatewayResponse:
    cache_key: str
    content: str
    reasoning_content: str | None
    from_cache: bool
    cost_record: CostRecord
    raw_response: dict[str, Any]


def build_chat_payload(request: GatewayRequest) -> dict[str, Any]:
    """Build gateway-specific OpenAI-compatible chat completion payload."""
    payload: dict[str, Any] = {
        "model": request.model.model_slug,
        "messages": [dict(m) for m in request.messages],
        "temperature": float(request.temperature),
        "top_p": float(request.top_p),
        "max_tokens": int(request.max_tokens),
    }
    if request.model.gateway == "openrouter":
        payload["provider"] = {
            "order": [request.model.endpoint_pin],
            "allow_fallbacks": False,
            "quantizations": [request.model.quantization_pin],
            "require_parameters": True,
        }
        payload["reasoning"] = {"enabled": bool(request.reasoning_enabled)}
    elif request.model.gateway == "opencode":
        payload["reasoning"] = {"enabled": bool(request.reasoning_enabled)}
    return payload


def _extract_usage(raw: dict[str, Any]) -> tuple[int, int, int, float | None]:
    usage = raw.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(
        details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0
    )
    raw_cost = usage.get("cost")
    gateway_usd = float(raw_cost) if raw_cost is not None else None
    return prompt_tokens, completion_tokens, reasoning_tokens, gateway_usd


def _extract_message(raw: dict[str, Any]) -> tuple[str, str | None]:
    choices = raw.get("choices") or []
    if not choices:
        return "", None
    message = choices[0].get("message") or {}
    content = message.get("content")
    if content is None:
        content = ""
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    return str(content), (str(reasoning) if reasoning is not None else None)


class GatewayAdapter:
    """Async OpenAI-compatible client with caching, atomic budget guard, and bounded retries."""

    def __init__(
        self,
        gateway_config: GatewayConfig,
        *,
        cache: ResponseCache | None = None,
        budget_ledger: AtomicBudgetLedger | None = None,
        max_retries: int = 2,
        api_key: str | None = None,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.gateway_config = gateway_config
        self.cache = cache
        self.budget_ledger = budget_ledger
        self.max_retries = max_retries
        self._api_key = api_key
        self._sleep = sleep_fn
        self._external_client = client

    def _resolve_api_key(self) -> str:
        if self._api_key is not None:
            return self._api_key
        return os.environ.get(self.gateway_config.api_key_env, "")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = self._resolve_api_key()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _chat_url(self) -> str:
        return f"{self.gateway_config.base_url.rstrip('/')}/chat/completions"

    async def complete(self, request: GatewayRequest) -> GatewayResponse:
        cache_stage = request.cache_stage_tag or request.stage
        cache_key = build_cache_key(
            CacheKeyInput(
                gateway=request.model.gateway,
                model_slug=request.model.model_slug,
                endpoint_pin=request.model.endpoint_pin,
                quantization_pin=request.model.quantization_pin,
                stage=cache_stage,
                messages=request.messages,
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                reasoning_config={"enabled": bool(request.reasoning_enabled)},
                sample_idx=request.sample_idx,
            )
        )

        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return GatewayResponse(
                    cache_key=cache_key,
                    content=cached.content,
                    reasoning_content=cached.reasoning_content,
                    from_cache=True,
                    cost_record=cached.cost_record,
                    raw_response=cached.raw_response,
                )

        reservation_id: str | None = None
        if self.budget_ledger is not None:
            worst_case = compute_worst_case_call_usd(
                max_input_tokens=request.max_input_tokens,
                max_output_tokens=request.max_tokens,
                input_usd_per_1m=request.model.input_usd_per_1m,
                output_usd_per_1m=request.model.output_usd_per_1m,
            )
            reservation_id = await self.budget_ledger.reserve(worst_case)

        payload = build_chat_payload(request)
        started = time.perf_counter()
        try:
            raw = await self._post_with_retries(self._chat_url(), payload)
        except Exception:
            if self.budget_ledger is not None and reservation_id is not None:
                await self.budget_ledger.release(reservation_id)
            raise

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        prompt_tokens, completion_tokens, reasoning_tokens, gateway_usd = _extract_usage(raw)
        content, reasoning_content = _extract_message(raw)
        snapshot_usd = compute_usd(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            input_usd_per_1m=request.model.input_usd_per_1m,
            output_usd_per_1m=request.model.output_usd_per_1m,
        )
        estimated_flops = compute_estimated_flops(
            non_embedding_active_params=request.model.non_embedding_active_params,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        now = datetime.now(UTC)
        cost_record = CostRecord(
            request_id=str(raw.get("id") or uuid4().hex),
            cache_key=cache_key,
            model_id=request.model.model_id,
            gateway=request.model.gateway,
            stage=request.stage,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            snapshot_usd=snapshot_usd,
            gateway_reported_usd=gateway_usd,
            estimated_flops=estimated_flops,
            latency_ms=latency_ms,
            timestamp_utc=now,
        )

        if self.budget_ledger is not None and reservation_id is not None:
            actual_usd = gateway_usd if gateway_usd is not None else snapshot_usd
            await self.budget_ledger.commit(reservation_id, actual_usd, cost_record)

        if self.cache is not None:
            self.cache.put(
                CachedInference(
                    cache_key=cache_key,
                    content=content,
                    reasoning_content=reasoning_content,
                    raw_response=raw,
                    cost_record=cost_record,
                    created_at_utc=now,
                )
            )

        return GatewayResponse(
            cache_key=cache_key,
            content=content,
            reasoning_content=reasoning_content,
            from_cache=False,
            cost_record=cost_record,
            raw_response=raw,
        )

    async def _post_with_retries(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        own_client = self._external_client is None
        client = (
            httpx.AsyncClient(timeout=self.gateway_config.timeout_seconds)
            if own_client
            else self._external_client
        )
        assert client is not None
        try:
            attempt = 0
            while True:
                try:
                    resp = await client.post(url, json=payload, headers=self._headers())
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    if attempt >= self.max_retries:
                        raise GatewayAPIError(0, f"Transport failure: {exc}") from exc
                    attempt += 1
                    await self._sleep(0.5 * (2 ** (attempt - 1)))
                    continue

                if resp.status_code == 200:
                    return dict(resp.json())

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    attempt += 1
                    await self._sleep(0.5 * (2 ** (attempt - 1)))
                    continue

                raise GatewayAPIError(resp.status_code, resp.text[:500])
        finally:
            if own_client:
                await client.aclose()

    async def fetch_models_catalog(self) -> list[dict[str, Any]]:
        """Query the gateway's /models endpoint and return raw model metadata entries."""
        url = f"{self.gateway_config.base_url.rstrip('/')}/models"
        own_client = self._external_client is None
        client = (
            httpx.AsyncClient(timeout=self.gateway_config.timeout_seconds)
            if own_client
            else self._external_client
        )
        assert client is not None
        try:
            resp = await client.get(url, headers=self._headers())
            if resp.status_code != 200:
                raise GatewayAPIError(resp.status_code, resp.text[:500])
            body = resp.json()
            data = body.get("data", body) if isinstance(body, dict) else body
            return list(data) if isinstance(data, list) else []
        finally:
            if own_client:
                await client.aclose()
