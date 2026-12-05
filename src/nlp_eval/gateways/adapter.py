"""Unified OpenAI-compatible async gateway adapter (OpenCode primary, OpenRouter co-primary)."""

import asyncio
import math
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
from nlp_eval.schemas import CostRecord, CostStage, FinishReason, LockedModelEntry

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class GatewayAPIError(RuntimeError):
    """Non-retryable or exhausted HTTP error returned by an inference gateway."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Gateway HTTP {status_code}: {message}")
        self.status_code = status_code


class InputTokenCapExceededError(ValueError):
    """Raised before dispatch when rendered chat messages exceed max_input_tokens."""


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
    replicate_idx: int = 0
    cache_stage_tag: str | None = None


@dataclass(frozen=True)
class GatewayResponse:
    cache_key: str
    content: str
    reasoning_content: str | None
    from_cache: bool
    cost_record: CostRecord
    raw_response: dict[str, Any]
    finish_reason: FinishReason = "stop"


def estimate_rendered_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Conservative upper-bound token estimate over complete rendered chat messages.

    Uses the stricter of character density (len/2.5) and whitespace word expansion (words*2)
    plus per-message chat-template framing overhead so short/symbolic code tokens cannot
    silently bypass input caps.
    """
    total = 8  # base chat template framing
    for msg in messages:
        content = str(msg.get("content") or "")
        role = str(msg.get("role") or "")
        by_chars = math.ceil((len(content) + len(role)) / 2.5)
        by_words = len(content.split()) * 2 + 4
        total += max(by_chars, by_words) + 6
    return total


def build_chat_payload(request: GatewayRequest) -> dict[str, Any]:
    """Build gateway- and protocol-specific inference request payload."""
    proto = request.model.api_protocol
    if proto == "responses":
        system_parts = [
            str(m.get("content") or "") for m in request.messages if m.get("role") == "system"
        ]
        input_msgs = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in request.messages
            if m.get("role") != "system"
        ]
        payload: dict[str, Any] = {
            "model": request.model.model_slug,
            "input": input_msgs,
            "max_output_tokens": int(request.max_tokens),
        }
        if request.model.supports_temperature:
            payload["temperature"] = float(request.temperature)
        if request.model.supports_top_p:
            payload["top_p"] = float(request.top_p)
        if system_parts:
            payload["instructions"] = "\n\n".join(system_parts)
        if request.model.supports_reasoning_param:
            effort = (
                (request.model.reasoning_effort or "medium")
                if request.reasoning_enabled
                else "none"
            )
            payload["reasoning"] = {"effort": effort}
        return payload

    if proto == "anthropic_messages":
        system_parts = [
            str(m.get("content") or "") for m in request.messages if m.get("role") == "system"
        ]
        non_sys = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in request.messages
            if m.get("role") != "system"
        ]
        payload = {
            "model": request.model.model_slug,
            "messages": non_sys,
            "max_tokens": int(request.max_tokens),
        }
        if request.model.supports_temperature:
            payload["temperature"] = float(request.temperature)
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.model.supports_reasoning_param:
            if request.reasoning_enabled:
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": max(1024, int(request.max_tokens) // 2),
                }
            else:
                payload["thinking"] = {"type": "disabled"}
        return payload

    payload = {
        "model": request.model.model_slug,
        "messages": [dict(m) for m in request.messages],
        "max_tokens": int(request.max_tokens),
    }
    if request.model.supports_temperature:
        payload["temperature"] = float(request.temperature)
    if request.model.supports_top_p:
        payload["top_p"] = float(request.top_p)
    if request.model.gateway == "openrouter":
        provider_cfg: dict[str, Any] = {
            "order": [request.model.endpoint_pin],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        q = request.model.quantization_pin
        if q and q.lower() != "unknown":
            provider_cfg["quantizations"] = [q]
        payload["provider"] = provider_cfg
        if request.model.supports_reasoning_param:
            if request.reasoning_enabled:
                if request.model.reasoning_mode == "native" or request.model.reasoning_effort:
                    payload["reasoning"] = {
                        "effort": request.model.reasoning_effort or "medium"
                    }
                else:
                    think_budget = max(512, int(request.max_tokens) - 1536)
                    payload["reasoning"] = {"enabled": True, "max_tokens": think_budget}
            else:
                payload["reasoning"] = {"enabled": False}
    elif request.model.gateway == "opencode":
        if request.model.supports_reasoning_param:
            if request.model.reasoning_off_mode == "effort_none":
                payload["reasoning_effort"] = (
                    (request.model.reasoning_effort or "medium")
                    if request.reasoning_enabled
                    else "none"
                )
            elif request.model.reasoning_off_mode != "omit":
                if request.reasoning_enabled:
                    if request.model.reasoning_mode == "native" or request.model.reasoning_effort:
                        payload["reasoning"] = {
                            "effort": request.model.reasoning_effort or "medium"
                        }
                    else:
                        think_budget = max(512, int(request.max_tokens) - 1536)
                        payload["reasoning"] = {"enabled": True, "max_tokens": think_budget}
                else:
                    payload["reasoning"] = {"enabled": False}
    return payload


def _extract_usage(
    raw: dict[str, Any], protocol: str = "chat_completions"
) -> tuple[int, int, int, float | None]:
    usage = raw.get("usage") or {}
    if protocol == "responses":
        prompt_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        completion_tokens = int(
            usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        )
        out_details = (
            usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        )
        reasoning_tokens = int(
            out_details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0
        )
    elif protocol == "anthropic_messages":
        prompt_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        completion_tokens = int(
            usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        )
        reasoning_tokens = int(usage.get("reasoning_tokens", 0) or 0)
    else:
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = int(
            details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0
        )
    raw_cost = usage.get("cost")
    gateway_usd = float(raw_cost) if raw_cost is not None else None
    return prompt_tokens, completion_tokens, reasoning_tokens, gateway_usd


def _extract_message(
    raw: dict[str, Any], protocol: str = "chat_completions"
) -> tuple[str, str | None]:
    if protocol == "responses":
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        if isinstance(raw.get("output_text"), str) and raw["output_text"]:
            text_parts.append(raw["output_text"])
        for item in raw.get("output") or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        reasoning_parts.append(str(s["text"]))
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    if not raw.get("output_text"):
                        text_parts.append(str(part["text"]))
                elif part.get("type") in ("reasoning_text", "thinking") and part.get("text"):
                    reasoning_parts.append(str(part["text"]))
        return "\n".join(text_parts), ("\n".join(reasoning_parts) if reasoning_parts else None)

    if protocol == "anthropic_messages":
        text_parts = []
        thinking_parts = []
        for block in raw.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text") is not None:
                text_parts.append(str(block["text"]))
            elif btype in ("thinking", "redacted_thinking"):
                thinking_parts.append(str(block.get("thinking") or block.get("data") or "thinking"))
        return "\n".join(text_parts), ("\n".join(thinking_parts) if thinking_parts else None)

    choices = raw.get("choices") or []
    if not choices:
        return "", None
    message = choices[0].get("message") or {}
    content = message.get("content")
    if content is None:
        content = ""
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    return str(content), (str(reasoning) if reasoning is not None else None)


def _extract_finish_reason(
    raw: dict[str, Any], protocol: str = "chat_completions"
) -> FinishReason:
    """Normalize provider stop/finish reasons to canonical FinishReason enum."""
    raw_reason = ""
    if protocol == "responses":
        status = str(raw.get("status") or "").lower()
        inc = raw.get("incomplete_details") or {}
        inc_reason = str(inc.get("reason") or "").lower() if isinstance(inc, dict) else ""
        if inc_reason == "max_output_tokens":
            return "length"
        if inc_reason == "content_filter":
            return "content_filter"
        if status == "completed":
            return "stop"
        raw_reason = inc_reason or status
    elif protocol == "anthropic_messages":
        raw_reason = str(raw.get("stop_reason") or "").lower()
    else:
        choices = raw.get("choices") or []
        if choices and isinstance(choices[0], dict):
            raw_reason = str(choices[0].get("finish_reason") or "").lower()

    if raw_reason in ("", "stop", "end_turn", "completed"):
        return "stop"
    if raw_reason in ("length", "max_tokens", "max_output_tokens"):
        return "length"
    if raw_reason in ("content_filter", "safety"):
        return "content_filter"
    if raw_reason == "refusal":
        return "refusal"
    return "other"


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

    def _headers(self, protocol: str = "chat_completions") -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.gateway_config.user_agent:
            headers["User-Agent"] = self.gateway_config.user_agent
        if self.gateway_config.session_header_name:
            headers[self.gateway_config.session_header_name] = (
                self.gateway_config.session_id or "nlp-eval-session"
            )
        token = self._resolve_api_key()
        if token:
            headers["Authorization"] = f"Bearer {token}"
            if protocol == "anthropic_messages":
                headers["x-api-key"] = token
        if protocol == "anthropic_messages":
            headers["anthropic-version"] = "2023-06-01"
        return headers

    def _endpoint_url(self, request: GatewayRequest) -> str:
        base = (request.model.api_base_url or self.gateway_config.base_url).rstrip("/")
        if request.model.api_protocol == "responses":
            return f"{base}/responses"
        if request.model.api_protocol == "anthropic_messages":
            return f"{base}/messages"
        return f"{base}/chat/completions"

    async def complete(self, request: GatewayRequest) -> GatewayResponse:
        est_input = estimate_rendered_messages_tokens(request.messages)
        if est_input > request.max_input_tokens:
            raise InputTokenCapExceededError(
                f"Rendered messages (~{est_input} tokens) exceed max_input_tokens "
                f"({request.max_input_tokens}) for {request.model.model_id} [{request.stage}]"
            )

        cache_stage = request.cache_stage_tag or request.stage
        reasoning_cfg: dict[str, Any] = {"enabled": bool(request.reasoning_enabled)}
        if request.reasoning_enabled and request.model.supports_reasoning_param:
            if request.model.reasoning_mode == "native" or request.model.reasoning_effort:
                reasoning_cfg["mode"] = request.model.reasoning_mode
                reasoning_cfg["effort"] = request.model.reasoning_effort or "medium"
            else:
                reasoning_cfg["max_tokens"] = max(512, int(request.max_tokens) - 1536)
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
                reasoning_config=reasoning_cfg,
                sample_idx=request.sample_idx,
                replicate_idx=request.replicate_idx,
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
                    finish_reason=_extract_finish_reason(
                        cached.raw_response, protocol=request.model.api_protocol
                    ),
                )

        payload = build_chat_payload(request)
        is_quota = request.model.billing_mode == "subscription_quota"
        worst_case = (
            0.0
            if is_quota
            else compute_worst_case_call_usd(
                max_input_tokens=request.max_input_tokens,
                max_output_tokens=request.max_tokens,
                input_usd_per_1m=request.model.input_usd_per_1m,
                output_usd_per_1m=request.model.output_usd_per_1m,
            )
        )
        raw, latency_ms, reservation_id, attempt_idx = await self._post_with_budgeted_retries(
            url=self._endpoint_url(request),
            payload=payload,
            request=request,
            cache_key=cache_key,
            worst_case_usd=worst_case,
        )

        proto = request.model.api_protocol
        prompt_tokens, completion_tokens, reasoning_tokens, gateway_usd = _extract_usage(
            raw, protocol=proto
        )
        content, reasoning_content = _extract_message(raw, protocol=proto)
        finish_reason = _extract_finish_reason(raw, protocol=proto)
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
            billing_mode=request.model.billing_mode,
            stage=request.stage,
            cache_stage_tag=cache_stage,
            attempt_idx=attempt_idx,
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
            actual_usd = (
                0.0 if is_quota else (gateway_usd if gateway_usd is not None else snapshot_usd)
            )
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
            finish_reason=finish_reason,
        )

    async def _post_with_budgeted_retries(
        self,
        *,
        url: str,
        payload: dict[str, Any],
        request: GatewayRequest,
        cache_key: str,
        worst_case_usd: float,
    ) -> tuple[dict[str, Any], int, str | None, int]:
        """Reserve each retry separately and retain conservative charges for ambiguous timeouts."""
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
                reservation_id: str | None = None
                if self.budget_ledger is not None:
                    reservation_id = await self.budget_ledger.reserve(worst_case_usd)

                started = time.perf_counter()
                try:
                    resp = await client.post(
                        url, json=payload, headers=self._headers(request.model.api_protocol)
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
                    # Ambiguous dispatch (may have been billed upstream): commit conservative charge
                    if self.budget_ledger is not None and reservation_id is not None:
                        ambiguous_rec = CostRecord(
                            request_id=f"ambiguous-timeout-{uuid4().hex[:12]}",
                            cache_key=cache_key,
                            model_id=request.model.model_id,
                            gateway=request.model.gateway,
                            billing_mode=request.model.billing_mode,
                            stage=request.stage,
                            cache_stage_tag=request.cache_stage_tag or request.stage,
                            attempt_idx=attempt,
                            prompt_tokens=request.max_input_tokens,
                            completion_tokens=request.max_tokens,
                            reasoning_tokens=0,
                            snapshot_usd=worst_case_usd,
                            gateway_reported_usd=None,
                            estimated_flops=compute_estimated_flops(
                                request.model.non_embedding_active_params,
                                request.max_input_tokens,
                                request.max_tokens,
                            ),
                            latency_ms=elapsed_ms,
                            timestamp_utc=datetime.now(UTC),
                        )
                        await self.budget_ledger.commit(
                            reservation_id, worst_case_usd, ambiguous_rec
                        )
                    if attempt >= self.max_retries:
                        raise GatewayAPIError(0, f"Transport failure: {exc}") from exc
                    attempt += 1
                    await self._sleep(1.5 * (2 ** (attempt - 1)))
                    continue

                elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
                if resp.status_code == 200:
                    return dict(resp.json()), elapsed_ms, reservation_id, attempt

                # Confirmed non-200 HTTP rejection: unbilled, release reservation cleanly
                if self.budget_ledger is not None and reservation_id is not None:
                    await self.budget_ledger.release(reservation_id)

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    attempt += 1
                    await self._sleep(1.5 * (2 ** (attempt - 1)))
                    continue

                raise GatewayAPIError(resp.status_code, resp.text[:500])
        finally:
            if own_client:
                await client.aclose()

    async def fetch_models_catalog(self) -> list[dict[str, Any]]:
        """Query the gateway's models catalog endpoint and return raw metadata entries."""
        url = self.gateway_config.models_url or f"{self.gateway_config.base_url.rstrip('/')}/models"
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

    async def fetch_openrouter_endpoint_detailed(
        self, model_slug: str, endpoint_pin: str
    ) -> tuple[dict[str, Any] | None, int | None, list[str]]:
        """Fetch endpoint-specific metadata plus HTTP status and available endpoint tags."""
        if self.gateway_config.kind != "openrouter":
            return None, None, []
        url = f"{self.gateway_config.base_url.rstrip('/')}/models/{model_slug}/endpoints"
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
                return None, resp.status_code, []
            body = resp.json()
            endpoints = (body.get("data") or {}).get("endpoints") or []
            tags: list[str] = []
            for ep in endpoints:
                if isinstance(ep, dict):
                    tag = str(ep.get("tag") or "")
                    if tag:
                        tags.append(tag)
                    if tag == endpoint_pin:
                        return ep, 200, tags
            return None, 200, tags
        except Exception:
            return None, 0, []
        finally:
            if own_client:
                await client.aclose()

    async def fetch_openrouter_endpoint(
        self, model_slug: str, endpoint_pin: str
    ) -> dict[str, Any] | None:
        """Fetch endpoint-specific pricing and supported_parameters for an OpenRouter route."""
        ep, _, _ = await self.fetch_openrouter_endpoint_detailed(model_slug, endpoint_pin)
        return ep
