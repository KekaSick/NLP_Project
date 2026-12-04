"""Tests for unified gateway adapter, atomic budget ledger, cache, retries, and preflight."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from nlp_eval.cli import app
from nlp_eval.config import GatewayConfig
from nlp_eval.gateways import (
    AtomicBudgetLedger,
    BudgetExceededError,
    GatewayAdapter,
    GatewayAPIError,
    GatewayRequest,
    ResponseCache,
)
from nlp_eval.schemas import LockedModelEntry, ModelsLock
from nlp_eval.storage import read_json


class _FakeGatewayState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.chat_requests: list[dict[str, Any]] = []
        self.status_sequence: list[int] = []
        self.delay_seconds: float = 0.0
        self.include_reasoning_telemetry: bool = True
        self.emit_think_tag: bool = False
        self.catalog: list[dict[str, Any]] = [
            {
                "id": "qwen/qwen3-8b",
                "pricing": {"prompt": "0.00000012", "completion": "0.00000046"},
            },
            {
                "id": "opencode/claude-sonnet-4.5",
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            },
        ]


@pytest.fixture()
def fake_gateway() -> Iterator[tuple[str, _FakeGatewayState]]:
    state = _FakeGatewayState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps({"data": state.catalog}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.chat_requests.append(payload)
                status = state.status_sequence.pop(0) if state.status_sequence else 200
                delay = state.delay_seconds
                include_telemetry = state.include_reasoning_telemetry
                emit_think = state.emit_think_tag

            if delay > 0:
                import time

                time.sleep(delay)

            if status != 200:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"simulated {status}"}).encode("utf-8"))
                return

            usage: dict[str, Any] = {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "cost": 0.000035,
            }
            if include_telemetry:
                usage["completion_tokens_details"] = {"reasoning_tokens": 0}
            content = "<think>secret</think>def is_prime(n): return n > 1" if emit_think else (
                "def is_prime(n): return n > 1"
            )
            body = json.dumps(
                {
                    "id": f"req-{len(state.chat_requests)}",
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": usage,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", state
    finally:
        server.shutdown()
        server.server_close()


def _openrouter_model() -> LockedModelEntry:
    return LockedModelEntry(
        model_id="qwen3-8b",
        role="small_primary",
        gateway="openrouter",
        model_slug="qwen/qwen3-8b",
        endpoint_pin="deepinfra/fp8",
        quantization_pin="fp8",
        allow_fallbacks=False,
        require_parameters=True,
        total_params=8_200_000_000,
        non_embedding_active_params=6_950_000_000,
        input_usd_per_1m=0.12,
        output_usd_per_1m=0.46,
        thinking_compliance="verified",
    )


def _opencode_model() -> LockedModelEntry:
    return LockedModelEntry(
        model_id="frontier",
        role="large_frontier",
        gateway="opencode",
        model_slug="opencode/claude-sonnet-4.5",
        input_usd_per_1m=3.0,
        output_usd_per_1m=15.0,
        thinking_compliance="verified",
    )


@pytest.mark.asyncio
async def test_openrouter_and_opencode_payloads_and_cache_hits(
    fake_gateway: tuple[str, _FakeGatewayState],
    tmp_path: Path,
) -> None:
    base_url, state = fake_gateway
    cache = ResponseCache(tmp_path / "cache.sqlite3")
    ledger = AtomicBudgetLedger(hard_cap_usd=10.0, ledger_path=tmp_path / "cost_ledger.jsonl")

    or_adapter = GatewayAdapter(
        GatewayConfig(kind="openrouter", base_url=base_url, api_key_env="OR_TEST_KEY"),
        cache=cache,
        budget_ledger=ledger,
        api_key="test-key",
    )
    req_or = GatewayRequest(
        model=_openrouter_model(),
        stage="code_gen",
        messages=[{"role": "user", "content": "def f(): pass"}],
        temperature=0.7,
        top_p=0.95,
        max_tokens=1536,
        max_input_tokens=1200,
        reasoning_enabled=False,
        sample_idx=0,
    )
    first = await or_adapter.complete(req_or)
    second = await or_adapter.complete(req_or)

    assert not first.from_cache
    assert second.from_cache
    assert first.content == second.content
    assert len(state.chat_requests) == 1
    sent = state.chat_requests[0]
    assert sent["provider"] == {
        "order": ["deepinfra/fp8"],
        "allow_fallbacks": False,
        "quantizations": ["fp8"],
        "require_parameters": True,
    }
    assert sent["reasoning"] == {"enabled": False}
    assert first.cost_record.estimated_flops == pytest.approx(2.0 * 6_950_000_000 * 150)

    oc_adapter = GatewayAdapter(
        GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC_TEST_KEY"),
        cache=cache,
        budget_ledger=ledger,
        api_key="test-key",
    )
    req_oc = GatewayRequest(
        model=_opencode_model(),
        stage="code_gen",
        messages=[{"role": "user", "content": "def g(): pass"}],
        temperature=0.0,
        top_p=1.0,
        max_tokens=1536,
        max_input_tokens=1200,
        reasoning_enabled=False,
        sample_idx=0,
    )
    oc_resp = await oc_adapter.complete(req_oc)
    assert len(state.chat_requests) == 2
    assert "provider" not in state.chat_requests[1]
    assert oc_resp.cost_record.estimated_flops is None


@pytest.mark.asyncio
async def test_concurrent_atomic_budget_ledger_never_exceeds_hard_cap(
    fake_gateway: tuple[str, _FakeGatewayState],
    tmp_path: Path,
) -> None:
    base_url, state = fake_gateway
    state.delay_seconds = 0.05
    # Each call worst-case = (1M in * 0 + 1M out * 0.25) -> pick rates giving exact $0.25/call
    expensive_model = LockedModelEntry(
        model_id="stress-model",
        role="large_frontier",
        gateway="opencode",
        model_slug="opencode/claude-sonnet-4.5",
        input_usd_per_1m=0.0,
        output_usd_per_1m=250.0,  # 1000 max_tokens -> exact $0.25 worst-case per call
        thinking_compliance="verified",
    )
    ledger = AtomicBudgetLedger(hard_cap_usd=1.00, ledger_path=tmp_path / "ledger.jsonl")
    adapter = GatewayAdapter(
        GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC_KEY"),
        budget_ledger=ledger,
        api_key="k",
    )

    async def worker(idx: int) -> str:
        try:
            await adapter.complete(
                GatewayRequest(
                    model=expensive_model,
                    stage="code_gen",
                    messages=[{"role": "user", "content": f"task-{idx}"}],
                    temperature=0.7,
                    top_p=0.95,
                    max_tokens=1000,
                    max_input_tokens=1000,
                    sample_idx=idx,
                )
            )
            return "ok"
        except BudgetExceededError:
            return "blocked"

    results = await asyncio.gather(*(worker(i) for i in range(20)))
    # At $0.25 worst-case per concurrent call and $1.00 hard cap, at most 4 can run simultaneously
    assert results.count("ok") == 4
    assert results.count("blocked") == 16
    assert len(state.chat_requests) == 4
    assert ledger.committed_plus_reserved_usd <= 1.00 + 1e-9
    assert ledger.reserved_inflight_usd == 0.0


@pytest.mark.asyncio
async def test_retry_policy_retries_503_and_429_at_most_twice_and_never_retries_400(
    fake_gateway: tuple[str, _FakeGatewayState],
) -> None:
    base_url, state = fake_gateway

    async def no_sleep(_: float) -> None:
        return None

    adapter = GatewayAdapter(
        GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC_KEY"),
        max_retries=2,
        api_key="k",
        sleep_fn=no_sleep,
    )
    req = GatewayRequest(
        model=_opencode_model(),
        stage="code_gen",
        messages=[{"role": "user", "content": "retry test"}],
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        max_input_tokens=128,
    )

    # 503 -> 429 -> 200 succeeds on attempt #3 (2 retries)
    state.status_sequence = [503, 429, 200]
    resp = await adapter.complete(req)
    assert resp.content.startswith("def is_prime")
    assert len(state.chat_requests) == 3

    # 400 fails immediately with 0 retries
    state.chat_requests.clear()
    state.status_sequence = [400, 200]
    with pytest.raises(GatewayAPIError) as exc_info:
        await adapter.complete(req)
    assert exc_info.value.status_code == 400
    assert len(state.chat_requests) == 1


def test_preflight_cli_writes_models_lock_and_enforces_hard_cap(
    fake_gateway: tuple[str, _FakeGatewayState],
    tmp_path: Path,
) -> None:
    base_url, state = fake_gateway
    runs_dir = tmp_path / "runs"

    def write_cfg(filename: str, hard_cap: float, exp_id: str) -> Path:
        cfg_path = tmp_path / filename
        cfg_path.write_text(
            f"""
experiment_id: {exp_id}
runs_dir: {runs_dir.as_posix()}
budget:
  hard_cap_usd: {hard_cap}
gateways:
  openrouter:
    kind: openrouter
    base_url: {base_url}
    api_key_env: OR_KEY
  opencode:
    kind: opencode
    base_url: {base_url}
    api_key_env: OC_KEY
models:
  - model_id: qwen3-8b
    role: small_primary
    gateway: openrouter
    model_slug: qwen/qwen3-8b
    endpoint_pin: deepinfra/fp8
    quantization_pin: fp8
    non_embedding_active_params: 6950000000
    enable_thinking_ablation: true
  - model_id: frontier
    role: large_frontier
    gateway: opencode
    model_slug: opencode/claude-sonnet-4.5
""",
            encoding="utf-8",
        )
        return cfg_path

    runner = CliRunner()

    # Passing preflight under $40 cap
    ok_cfg = write_cfg("ok.yaml", hard_cap=40.0, exp_id="exp-preflight-ok")
    res_ok = runner.invoke(app, ["preflight", "--config", str(ok_cfg)])
    assert res_ok.exit_code == 0, res_ok.output
    lock_path = runs_dir / "exp-preflight-ok" / "models.lock.json"
    assert lock_path.exists()
    locked = read_json(lock_path, ModelsLock)
    assert len(locked.models) == 2
    assert all(m.thinking_compliance == "verified" for m in locked.models)

    # Without reasoning_tokens telemetry (fresh experiment), status is unverified_telemetry
    state.include_reasoning_telemetry = False
    unv_cfg = write_cfg("unv.yaml", hard_cap=40.0, exp_id="exp-preflight-unv")
    res_unv = runner.invoke(app, ["preflight", "--config", str(unv_cfg)])
    assert res_unv.exit_code == 0, res_unv.output
    lock_unv = runs_dir / "exp-preflight-unv" / "models.lock.json"
    locked_unv = read_json(lock_unv, ModelsLock)
    assert all(m.thinking_compliance == "unverified_telemetry" for m in locked_unv.models)

    # Exceeding hard_cap_usd exits non-zero and does not publish models.lock.json
    state.include_reasoning_telemetry = True
    tight_cfg = write_cfg("tight.yaml", hard_cap=5.0, exp_id="exp-preflight-tight")
    res_fail = runner.invoke(app, ["preflight", "--config", str(tight_cfg)])
    assert res_fail.exit_code != 0
    assert "budget check failed" in res_fail.output.lower()
    assert not (runs_dir / "exp-preflight-tight" / "models.lock.json").exists()
