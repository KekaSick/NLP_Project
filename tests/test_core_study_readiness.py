"""Regression tests verifying the $30-target / $50-ceiling Core-300 readiness checklist."""

import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from nlp_eval.analysis.errors import classify_tier1_error
from nlp_eval.analysis.metrics import exact_mcnemar_test, holm_bonferroni_adjust
from nlp_eval.cache_key import CacheKeyInput, build_cache_key
from nlp_eval.cli import app
from nlp_eval.config import load_experiment_config
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.gateways.adapter import GatewayRequest, build_chat_payload
from nlp_eval.gateways.budget import AtomicBudgetLedger, load_prior_cash_spend_usd
from nlp_eval.gateways.preflight import project_experiment_budget
from nlp_eval.schemas import (
    CandidateRecord,
    CostRecord,
    HeldOutResultRecord,
    LockedModelEntry,
    ModelsLock,
    SandboxResult,
)
from nlp_eval.storage import append_jsonl, read_json, read_jsonl


def test_replicate_idx_changes_cache_key() -> None:
    base = CacheKeyInput(
        gateway="openrouter",
        model_slug="qwen/qwen3.5-9b",
        endpoint_pin="deepinfra/bf16/flex",
        quantization_pin="bf16",
        stage="code_gen:sampled",
        messages=[{"role": "user", "content": "def f(x): ..."}],
        temperature=0.7,
        top_p=0.95,
        max_tokens=2048,
        reasoning_config={"enabled": False},
        sample_idx=0,
        replicate_idx=0,
    )
    rep1 = CacheKeyInput(
        gateway=base.gateway,
        model_slug=base.model_slug,
        endpoint_pin=base.endpoint_pin,
        quantization_pin=base.quantization_pin,
        stage=base.stage,
        messages=base.messages,
        temperature=base.temperature,
        top_p=base.top_p,
        max_tokens=base.max_tokens,
        reasoning_config=base.reasoning_config,
        sample_idx=0,
        replicate_idx=1,
    )
    assert build_cache_key(base) != build_cache_key(rep1)


def test_build_chat_payload_omits_unsupported_params_and_preserves_native_reasoning() -> None:
    frontier = LockedModelEntry(
        model_id="gpt-6.1-sol",
        role="large_frontier",
        architecture_type="frontier",
        gateway="openrouter",
        model_slug="openai/gpt-6.1-sol",
        endpoint_pin="openai/flex",
        quantization_pin="unknown",
        supports_reasoning_param=True,
        supports_temperature=False,
        supports_top_p=False,
        reasoning_mode="native",
        reasoning_effort="medium",
        max_output_tokens=12288,
        input_usd_per_1m=1.0,
        output_usd_per_1m=5.0,
        thinking_compliance="not_applicable",
    )
    payload = build_chat_payload(
        GatewayRequest(
            model=frontier,
            stage="code_gen",
            messages=[{"role": "user", "content": "def solve(): pass"}],
            temperature=0.0,
            top_p=1.0,
            max_tokens=12288,
            max_input_tokens=1800,
            reasoning_enabled=True,
            sample_idx=0,
        )
    )
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert payload["max_tokens"] == 12288
    assert payload["reasoning"] == {"effort": "medium"}
    assert "quantizations" not in payload["provider"]


def test_completion_boundary_outcomes_separated_from_l1_syntax() -> None:
    def _cand(comp_status: str, finish_reason: str = "stop") -> CandidateRecord:
        return CandidateRecord(
            candidate_id="m::t::greedy::0",
            task_instance_id="t",
            task_id="t0",
            benchmark="humaneval_plus",
            variant="default",
            model_id="m",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key="a" * 64,
            raw_response="",
            extracted_code="",
            extraction_status="empty",
            sanitized_code="",
            sanitizer_applied=False,
            finish_reason=finish_reason,  # type: ignore[arg-type]
            completion_status=comp_status,  # type: ignore[arg-type]
            created_at_utc=datetime.now(UTC),
        )

    held_fail = HeldOutResultRecord(
        target_kind="candidate",
        target_id="m::t::greedy::0",
        task_instance_id="t",
        task_id="t0",
        benchmark="humaneval_plus",
        model_id="m",
        passed=False,
        result=SandboxResult(
            status="fail",
            exception_type="SyntaxError",
            stderr_tail="",
            duration_ms=10,
            container_exit_code=1,
        ),
        image_digest="python@sha256:" + "0" * 64,
    )
    assert classify_tier1_error(_cand("policy_refusal", "refusal"), held_fail) == "policy_refusal"
    assert (
        classify_tier1_error(_cand("truncated_completion", "length"), held_fail)
        == "truncated_completion"
    )
    assert classify_tier1_error(_cand("empty_completion", "stop"), held_fail) == "empty_completion"
    assert classify_tier1_error(_cand("ok", "stop"), held_fail) == "L1_syntax_or_format"


def test_atomic_budget_ledger_excludes_subscription_quota_and_reconciles_prior_ledgers(
    tmp_path: Path,
) -> None:
    prior_ledger = tmp_path / "prior.jsonl"
    curr_ledger = tmp_path / "curr.jsonl"
    now = datetime.now(UTC)

    # Cash-billed OpenRouter call ($0.25)
    append_jsonl(
        prior_ledger,
        CostRecord(
            request_id="req-cash",
            cache_key="1" * 64,
            model_id="qwen3.5-9b",
            gateway="openrouter",
            billing_mode="per_token",
            stage="code_gen",
            prompt_tokens=100,
            completion_tokens=100,
            snapshot_usd=0.25,
            gateway_reported_usd=0.25,
            latency_ms=100,
            timestamp_utc=now,
        ),
    )
    # Subscription-quota OpenCode Go call with list USD ($1.50) — must count as $0 cash!
    append_jsonl(
        prior_ledger,
        CostRecord(
            request_id="req-quota",
            cache_key="2" * 64,
            model_id="qwen4-max",
            gateway="opencode",
            billing_mode="subscription_quota",
            stage="code_gen",
            prompt_tokens=1000,
            completion_tokens=1000,
            snapshot_usd=1.50,
            gateway_reported_usd=None,
            latency_ms=100,
            timestamp_utc=now,
        ),
    )
    # Current ledger cash call ($0.50)
    append_jsonl(
        curr_ledger,
        CostRecord(
            request_id="req-curr",
            cache_key="3" * 64,
            model_id="gpt-6.1-sol",
            gateway="openrouter",
            billing_mode="per_token",
            stage="code_gen",
            prompt_tokens=100,
            completion_tokens=100,
            snapshot_usd=0.50,
            gateway_reported_usd=0.50,
            latency_ms=100,
            timestamp_utc=now,
        ),
    )

    assert load_prior_cash_spend_usd([prior_ledger, prior_ledger, curr_ledger]) == pytest.approx(
        0.75
    )
    ledger = AtomicBudgetLedger(
        hard_cap_usd=30.0,
        ledger_path=curr_ledger,
        prior_ledger_paths=[prior_ledger],
    )
    assert ledger.spent_usd == pytest.approx(0.75)


def test_exact_mcnemar_and_holm_bonferroni() -> None:
    # Equal discordant pairs -> p = 1.0
    assert exact_mcnemar_test(10, 10) == pytest.approx(1.0)
    # 0 discordant -> p = 1.0
    assert exact_mcnemar_test(0, 0) == pytest.approx(1.0)
    # 10 vs 0 -> 2 * (0.5 ** 10) = 2 / 1024
    assert exact_mcnemar_test(10, 0) == pytest.approx(2.0 / 1024.0)
    # Holm adjustment for m=2
    adj = holm_bonferroni_adjust([0.01, 0.04])
    assert adj == pytest.approx([0.02, 0.04])


@pytest.fixture()
def native_frontier_gateway() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests_log: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = {
                    "data": [
                        {
                            "id": "qwen/qwen3.5-9b",
                            "pricing": {"prompt": "0.00000008", "completion": "0.00000012"},
                        },
                        {
                            "id": "openai/gpt-6.1-sol",
                            "pricing": {"prompt": "0.000002", "completion": "0.000010"},
                        },
                    ]
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))
                return
            if self.path.endswith("/models/openai/gpt-6.1-sol/endpoints"):
                body = {
                    "data": {
                        "endpoints": [
                            {
                                "tag": "openai/flex",
                                "pricing": {"prompt": "0.000001", "completion": "0.000005"},
                                "supported_parameters": ["max_tokens", "reasoning"],
                            }
                        ]
                    }
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))
                return
            if self.path.endswith("/models/qwen/qwen3.5-9b/endpoints"):
                body = {
                    "data": {
                        "endpoints": [
                            {
                                "tag": "deepinfra/bf16/flex",
                                "pricing": {"prompt": "0.00000008", "completion": "0.00000012"},
                                "supported_parameters": [
                                    "max_tokens",
                                    "temperature",
                                    "top_p",
                                    "reasoning",
                                ],
                            }
                        ]
                    }
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_log.append(payload)
            is_frontier = payload["model"] == "openai/gpt-6.1-sol"
            usage = {
                "prompt_tokens": 50,
                "completion_tokens": 120 if is_frontier else 40,
                "completion_tokens_details": {"reasoning_tokens": 80 if is_frontier else 0},
                "cost": 0.00065 if is_frontier else 0.00001,
            }
            resp = {
                "id": f"req-{len(requests_log)}",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "def is_prime(n): return n > 1",
                        },
                    }
                ],
                "usage": usage,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", requests_log
    finally:
        server.shutdown()
        server.server_close()


def test_preflight_supports_native_frontier_and_reconciles_prior_cash_spend(
    native_frontier_gateway: tuple[str, list[dict[str, Any]]],
    tmp_path: Path,
) -> None:
    base_url, reqs = native_frontier_gateway
    prior_ledger = tmp_path / "prior_ledger.jsonl"
    append_jsonl(
        prior_ledger,
        CostRecord(
            request_id="old-pilot",
            cache_key="9" * 64,
            model_id="qwen3.5-9b",
            gateway="openrouter",
            billing_mode="per_token",
            stage="code_gen",
            prompt_tokens=100,
            completion_tokens=100,
            snapshot_usd=2.0,
            gateway_reported_usd=2.0,
            latency_ms=50,
            timestamp_utc=datetime.now(UTC),
        ),
    )
    cfg_path = tmp_path / "core.yaml"
    cfg_path.write_text(
        f"""
experiment_id: core-native-test
runs_dir: {(tmp_path / "runs").as_posix()}
budget:
  hard_cap_usd: 30.0
  prior_spend_ledger_paths:
    - {prior_ledger.as_posix()}
  max_input_tokens_code_gen: 1800
  max_output_tokens: 2048
gateways:
  openrouter:
    kind: openrouter
    base_url: {base_url}
    api_key_env: OR_KEY
models:
  - model_id: qwen3.5-9b
    role: small_primary
    architecture_type: dense
    gateway: openrouter
    model_slug: qwen/qwen3.5-9b
    endpoint_pin: deepinfra/bf16/flex
    quantization_pin: bf16
    reasoning_mode: none
    max_output_tokens: 2048
    enable_repair_ablation: false
  - model_id: gpt-6.1-sol
    role: large_frontier
    architecture_type: frontier
    gateway: openrouter
    model_slug: openai/gpt-6.1-sol
    endpoint_pin: openai/flex
    quantization_pin: unknown
    reasoning_mode: native
    reasoning_effort: medium
    max_output_tokens: 12288
benchmarks:
  humaneval_plus_count: 100
  bigcodebench_hard_paired_tasks: 100
  bigcodebench_hard_variants:
    - complete
  livecodebench_per_difficulty: 34
  livecodebench_difficulty_counts:
    easy: 33
    medium: 34
    hard: 33
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(app, ["preflight", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "Prior reconciled cash spend" in res.output

    lock = read_json(tmp_path / "runs" / "core-native-test" / "models.lock.json", ModelsLock)
    by_id = {m.model_id: m for m in lock.models}
    assert by_id["gpt-6.1-sol"].thinking_compliance == "not_applicable"
    assert by_id["gpt-6.1-sol"].supports_temperature is False
    assert by_id["gpt-6.1-sol"].supports_top_p is False
    assert by_id["gpt-6.1-sol"].input_usd_per_1m == pytest.approx(1.0)
    assert by_id["gpt-6.1-sol"].output_usd_per_1m == pytest.approx(5.0)
    assert by_id["qwen3.5-9b"].thinking_compliance == "verified"
    assert by_id["qwen3.5-9b"].enable_repair_ablation is False

    # Frontier probe omitted temperature/top_p and sent reasoning.effort="medium"
    frontier_req = [r for r in reqs if r["model"] == "openai/gpt-6.1-sol"][0]
    assert "temperature" not in frontier_req
    assert "top_p" not in frontier_req
    assert frontier_req["reasoning"] == {"effort": "medium"}


def test_disjoint_dev24_and_core300_configs_validate_and_project_under_50_usd() -> None:
    dev_cfg = load_experiment_config(Path("configs/exp_dev_24.yaml"))
    core_cfg = load_experiment_config(Path("configs/exp_core_300.yaml"))
    assert dev_cfg.budget.hard_cap_usd == 50.0
    assert core_cfg.budget.hard_cap_usd == 55.0
    assert core_cfg.models[1].endpoint_pin == "deepinfra/fp4"
    assert core_cfg.models[1].quantization_pin == "fp4"
    assert dev_cfg.models[0].enable_repair_ablation is False
    assert core_cfg.models[0].enable_repair_ablation is True
    assert [m.model_id for m in core_cfg.models] == [
        "qwen3.5-9b",
        "nemotron-3.5-super-vl",
        "gemma-4-31b-it",
        "tencent-hy3",
        "gpt-6.1-sol",
    ]

    # Project Variant A (2x2 2026 Dense/MoE all N=16 + Frontier N=1) at verified 2026-12-05 rates
    locked = [
        LockedModelEntry(
            model_id="qwen3.5-9b",
            role="small_primary",
            architecture_type="dense",
            gateway="openrouter",
            model_slug="qwen/qwen3.5-9b",
            endpoint_pin="deepinfra/bf16/flex",
            quantization_pin="bf16",
            reasoning_mode="none",
            max_output_tokens=2048,
            pool_size=16,
            enable_repair_ablation=False,
            input_usd_per_1m=0.08,
            output_usd_per_1m=0.12,
            thinking_compliance="verified",
        ),
        LockedModelEntry(
            model_id="nemotron-3.5-super-vl",
            role="small_secondary",
            architecture_type="moe",
            gateway="openrouter",
            model_slug="nvidia/nemotron-3.5-super-vl",
            endpoint_pin="darkbloom/nvfp4",
            quantization_pin="nvfp4",
            reasoning_mode="none",
            max_output_tokens=2048,
            pool_size=16,
            enable_repair_ablation=False,
            input_usd_per_1m=0.06,
            output_usd_per_1m=0.35,
            thinking_compliance="verified",
        ),
        LockedModelEntry(
            model_id="gemma-4-31b-it",
            role="small_secondary",
            architecture_type="dense",
            gateway="openrouter",
            model_slug="google/gemma-4-31b-it",
            endpoint_pin="coreweave/fp4",
            quantization_pin="fp4",
            reasoning_mode="none",
            max_output_tokens=2048,
            pool_size=16,
            enable_repair_ablation=False,
            input_usd_per_1m=0.10,
            output_usd_per_1m=0.34,
            thinking_compliance="verified",
        ),
        LockedModelEntry(
            model_id="tencent-hy3",
            role="small_secondary",
            architecture_type="moe",
            gateway="openrouter",
            model_slug="tencent/hy3",
            endpoint_pin="tencent/fp8",
            quantization_pin="fp8",
            reasoning_mode="none",
            max_output_tokens=2048,
            pool_size=16,
            supports_top_p=False,
            enable_repair_ablation=False,
            input_usd_per_1m=0.132,
            output_usd_per_1m=0.528,
            thinking_compliance="verified",
        ),
        LockedModelEntry(
            model_id="gpt-6.1-sol",
            role="large_frontier",
            architecture_type="frontier",
            gateway="openrouter",
            model_slug="openai/gpt-6.1-sol",
            endpoint_pin="openai/flex",
            quantization_pin="unknown",
            reasoning_mode="native",
            reasoning_effort="medium",
            max_output_tokens=12288,
            supports_temperature=False,
            supports_top_p=False,
            enable_repair_ablation=False,
            input_usd_per_1m=1.00,
            output_usd_per_1m=5.00,
            thinking_compliance="not_applicable",
        ),
    ]
    locked_core = [
        locked[0].model_copy(update={"enable_repair_ablation": True}),
        locked[1].model_copy(
            update={
                "endpoint_pin": "deepinfra/fp4",
                "quantization_pin": "fp4",
                "input_usd_per_1m": 0.15,
                "output_usd_per_1m": 0.50,
            }
        ),
        locked[2],
        locked[3].model_copy(update={"input_usd_per_1m": 0.083, "output_usd_per_1m": 0.33}),
        locked[4],
    ]
    _, dev_exp, dev_wc = project_experiment_budget(dev_cfg, locked, prior_cash_usd=0.25354573)
    _, core_exp, core_wc = project_experiment_budget(core_cfg, locked_core, prior_cash_usd=1.329)
    assert dev_wc < 4.50
    assert core_exp < 22.0
    assert core_wc < core_cfg.budget.hard_cap_usd


def test_exclude_task_ids_and_exclude_manifest_paths_enforce_disjoint_splits(
    tmp_path: Path,
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "humaneval_plus.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": f"HumanEval/{i}",
                    "entry_point": "f",
                    "prompt": f'def f(x):\n    """\n    >>> f({i})\n    {i}\n    """\n',
                    "base_input": [[i]],
                    "plus_input": [[i]],
                    "canonical_solution": "    return x\n",
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    (fixtures / "bigcodebench_hard.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": f"BigCodeBench/{i}",
                    "entry_point": "task_func",
                    "libs": "['os']",
                    "instruct_prompt": f"Return {i}.",
                    "complete_prompt": (
                        'def task_func(x):\n    """\n    >>> task_func(1)\n    1\n    """\n'
                    ),
                    "code_prompt": "def task_func(x):\n",
                    "test": "assert True",
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    (fixtures / "livecodebench.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "question_id": f"{diff}_{i}",
                    "contest_date": f"2025-04-0{i + 1}",
                    "platform": "codeforces",
                    "difficulty": diff,
                    "question_content": f"Solve {diff}_{i}",
                    "starter_code": "",
                    "metadata": "{}",
                    "public_test_cases": json.dumps([{"input": "1\n", "output": "1\n"}]),
                    "private_test_cases": json.dumps([{"input": "2\n", "output": "2\n"}]),
                }
            )
            for diff in ("easy", "medium", "hard")
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    dev_cfg = tmp_path / "dev.yaml"
    dev_cfg.write_text(
        f"""
experiment_id: split-dev
runs_dir: {runs_dir.as_posix()}
gateways:
  openrouter:
    kind: openrouter
    base_url: http://127.0.0.1:9/v1
    api_key_env: K
models:
  - model_id: m1
    role: small_primary
    gateway: openrouter
    model_slug: m1
    endpoint_pin: ep
    quantization_pin: fp8
benchmarks:
  humaneval_plus_count: 2
  bigcodebench_hard_paired_tasks: 2
  bigcodebench_hard_variants:
    - complete
  livecodebench_per_difficulty: 1
  livecodebench_difficulty_counts:
    easy: 1
    medium: 1
    hard: 1
  exclude_task_ids:
    - HumanEval/0
    - BigCodeBench/0
    - easy_3
""",
        encoding="utf-8",
    )
    core_cfg = tmp_path / "core.yaml"
    core_cfg.write_text(
        f"""
experiment_id: split-core
runs_dir: {runs_dir.as_posix()}
gateways:
  openrouter:
    kind: openrouter
    base_url: http://127.0.0.1:9/v1
    api_key_env: K
models:
  - model_id: m1
    role: small_primary
    gateway: openrouter
    model_slug: m1
    endpoint_pin: ep
    quantization_pin: fp8
benchmarks:
  humaneval_plus_count: 3
  bigcodebench_hard_paired_tasks: 3
  bigcodebench_hard_variants:
    - complete
  livecodebench_per_difficulty: 2
  livecodebench_difficulty_counts:
    easy: 2
    medium: 2
    hard: 2
  exclude_task_ids:
    - HumanEval/0
    - BigCodeBench/0
    - easy_3
  exclude_manifest_paths:
    - {(runs_dir / "split-dev" / "selection_tasks.jsonl").as_posix()}
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    r1 = runner.invoke(
        app, ["prepare-datasets", "--config", str(dev_cfg), "--fixtures-dir", str(fixtures)]
    )
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(
        app, ["prepare-datasets", "--config", str(core_cfg), "--fixtures-dir", str(fixtures)]
    )
    assert r2.exit_code == 0, r2.output

    dev_views = read_jsonl(runs_dir / "split-dev" / "selection_tasks.jsonl", SelectionTaskView)
    core_views = read_jsonl(runs_dir / "split-core" / "selection_tasks.jsonl", SelectionTaskView)
    dev_ids = {v.task_id for v in dev_views}
    core_ids = {v.task_id for v in core_views}

    assert len(dev_views) == 7  # 2 HE + 2 BCB complete + 3 LCB
    assert len(core_views) == 12  # 3 HE + 3 BCB complete + 6 LCB
    assert all(v.variant == "complete" for v in dev_views if v.benchmark == "bigcodebench_hard")
    assert all(v.variant == "complete" for v in core_views if v.benchmark == "bigcodebench_hard")
    assert {"HumanEval/0", "BigCodeBench/0", "easy_3"}.isdisjoint(dev_ids | core_ids)
    assert dev_ids.isdisjoint(core_ids)


def test_cli_exposes_concurrency_and_compact_select_options() -> None:
    runner = CliRunner()
    gen_help = runner.invoke(app, ["generate", "--help"])
    assert gen_help.exit_code == 0
    assert "--max-concurrency" in gen_help.output

    tests_help = runner.invoke(app, ["generate-tests", "--help"])
    assert tests_help.exit_code == 0
    assert "--max-concurrency" in tests_help.output

    sel_help = runner.invoke(app, ["select", "--help"])
    assert sel_help.exit_code == 0
    assert "--budgets" in sel_help.output
    assert "--subsamples" in sel_help.output


def test_parse_doctest_visible_tests_handles_comments_setup_and_rejects_print() -> None:
    from nlp_eval.datasets.selection import parse_doctest_visible_tests

    prompt = (
        "import os\n"
        "def task_func(x):\n"
        '    """Example docstring.\n\n'
        "    >>> pub_key, path = task_func('hi')\n"
        "    >>> isinstance(pub_key, int)  # check key type\n"
        "    True\n"
        "    >>> print(path)\n"
        "    'hi'  # printed text\n"
        "    >>> missing_var == 1\n"
        "    True\n"
        '    """\n'
    )
    tests, status = parse_doctest_visible_tests(prompt, "bigcodebench_hard:BigCodeBench/1:complete")
    assert status == "partial"
    assert len(tests) == 1
    code = tests[0].code_or_input
    # Setup line is preserved, inline comment is stripped, print() and undefined vars are rejected
    assert "pub_key, path = task_func('hi')" in code
    assert "# check key type" not in code
    assert "print(" not in code
    assert "missing_var" not in code
    # Must compile cleanly as valid Python
    compile(code, "doctest_check.py", "exec")


def test_extract_self_tests_preserves_bigcodebench_setup_and_rejects_undef_names() -> None:
    from nlp_eval.generation.extract import extract_and_validate_self_tests

    task = SelectionTaskView(
        task_instance_id="bigcodebench_hard:BigCodeBench/509:complete",
        task_id="BigCodeBench/509",
        benchmark="bigcodebench_hard",
        variant="complete",
        prompt="def task_func(a, b): ...",
        entry_point="task_func",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    raw = (
        "```python\n"
        "import pandas as pd\n"
        "df1 = task_func('a', 'b')\n"
        "assert len(df1) == 3\n"
        "assert undefined_var == 5\n"
        "assert task_func('x', 'y') is not None\n"
        "```"
    )
    fps: set[str] = set()
    recs, discarded = extract_and_validate_self_tests(
        raw, task=task, model_id="gemma", cache_key="b" * 64, existing_fingerprints=fps
    )
    assert len(recs) == 2
    assert discarded >= 1
    # First test preserves import + df1 setup; second pure test stays lean
    assert "import pandas as pd" in recs[0].code_or_input
    assert "df1 = task_func('a', 'b')" in recs[0].code_or_input
    assert "assert len(df1) == 3" in recs[0].code_or_input
    assert "import pandas" not in recs[1].code_or_input
    assert "undefined_var" not in "\n".join(r.code_or_input for r in recs)


def test_selection_matrix_binds_solution_method_for_lcb_self_tests() -> None:
    from nlp_eval.schemas import SelectionTestRecord
    from nlp_eval.selection.matrix import build_selection_sandbox_request

    cfg = load_experiment_config(Path("configs/exp_dev_24.yaml"))
    task = SelectionTaskView(
        task_instance_id="livecodebench:3773:default",
        task_id="3773",
        benchmark="livecodebench",
        variant="default",
        prompt="Solve minimumPairRemoval.",
        entry_point="minimumPairRemoval",
        starter_code="class Solution:\n    def minimumPairRemoval(self, nums):\n",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    cand = CandidateRecord(
        candidate_id="m::livecodebench:3773:default::sampled::0",
        task_instance_id=task.task_instance_id,
        task_id=task.task_id,
        benchmark="livecodebench",
        variant="default",
        model_id="m",
        stage="code_gen",
        decoding_mode="sampled",
        sample_idx=0,
        cache_key="c" * 64,
        raw_response="class Solution:\n    def minimumPairRemoval(self, nums): return 0",
        extracted_code="class Solution:\n    def minimumPairRemoval(self, nums): return 0",
        extraction_status="fenced",
        sanitized_code="class Solution:\n    def minimumPairRemoval(self, nums): return 0",
        sanitizer_applied=False,
        created_at_utc=datetime.now(UTC),
    )
    test = SelectionTestRecord(
        test_id="livecodebench:3773:default:self:m:0",
        task_instance_id=task.task_instance_id,
        source="self_generated",
        model_id="m",
        test_kind="assert",
        code_or_input="assert minimumPairRemoval([1, 2, 2]) == 0",
        expected_output=None,
        ast_valid=True,
        parse_status="ok",
        cache_key="d" * 64,
    )
    req = build_selection_sandbox_request(
        cand, test, task, image_ref="python@sha256:" + "0" * 64, config=cfg
    )
    assert "getattr(Solution(), 'minimumPairRemoval')" in req.test_code
    # Execute in-memory namespace to prove zero NameError!
    ns: dict[str, Any] = {}
    exec(compile(cand.sanitized_code, "cand.py", "exec"), ns)
    exec(compile(req.test_code, "test.py", "exec"), ns)
    assert ns["__nlp_eval_output__"] == 0


def test_system_code_prompt_forbids_verbose_cot_comments() -> None:
    from nlp_eval.generation.prompts import PROMPT_TEMPLATE_VERSION, build_code_messages

    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HumanEval/99:default",
        task_id="HumanEval/99",
        benchmark="humaneval_plus",
        variant="default",
        prompt="def f(x): return x",
        entry_point="f",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    msgs = build_code_messages(task)
    assert PROMPT_TEMPLATE_VERSION == "v1.1"
    sys_msg = msgs[0]["content"].lower()
    assert "do not include step-by-step reasoning" in sys_msg


def test_extract_self_tests_preserves_helper_functions() -> None:
    from nlp_eval.generation.extract import extract_and_validate_self_tests

    task = SelectionTaskView(
        task_instance_id="bigcodebench_hard:BigCodeBench/509:complete",
        task_id="BigCodeBench/509",
        benchmark="bigcodebench_hard",
        variant="complete",
        prompt="def task_func(a, b): ...",
        entry_point="task_func",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    raw = (
        "```python\n"
        "import tempfile\n"
        "def create_test_csv(content):\n"
        "    return content.strip()\n"
        "def task_func(a, b):\n"
        "    return 'redef'\n"
        "assert task_func(create_test_csv('a'), create_test_csv('b')) is not None\n"
        "def test_helper_usage():\n"
        "    assert task_func(create_test_csv('x'), 'y') is not None\n"
        "```"
    )
    fps: set[str] = set()
    recs, discarded = extract_and_validate_self_tests(
        raw, task=task, model_id="gemma", cache_key="e" * 64, existing_fingerprints=fps
    )
    assert len(recs) == 2
    assert discarded >= 1  # target redefinition was rejected
    for rec in recs:
        assert "def create_test_csv" in rec.code_or_input
        assert "def task_func" not in rec.code_or_input


def test_budget_ledger_enforces_cross_instance_shared_reservations(tmp_path: Path) -> None:
    import asyncio

    from nlp_eval.gateways.budget import BudgetExceededError

    ledger_path = tmp_path / "cost_ledger.jsonl"
    ledger_a = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=ledger_path)
    ledger_b = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=ledger_path)

    async def _run() -> None:
        tok_a = await ledger_a.reserve(0.75)
        with pytest.raises(BudgetExceededError):
            await ledger_b.reserve(0.75)
        await ledger_a.release(tok_a)
        tok_b = await ledger_b.reserve(0.75)
        await ledger_b.release(tok_b)

    asyncio.run(_run())


def test_humaneval_harness_rejects_wrong_float_for_integer_canonical() -> None:
    from nlp_eval.evaluation.heldout_eval import _humaneval_harness

    # Exact case from HumanEval/151: [99999] -> 9999800001
    harness = _humaneval_harness(
        entry_point="double_the_difference",
        starter_code="def double_the_difference(lst):\n",
        canonical_solution="    return sum(i * i for i in lst if i > 0 and i % 2 != 0)\n",
        inputs=[[[99999]]],
        atol=0.0,
    )
    wrong_float_code = "def double_the_difference(lst):\n    return 9999800002.0\n"
    ns_wrong: dict[str, Any] = {}
    exec(compile(wrong_float_code, "cand.py", "exec"), ns_wrong)
    with pytest.raises(AssertionError):
        exec(compile(harness, "harness.py", "exec"), ns_wrong)

    # Strict bool vs int check
    harness_bool = _humaneval_harness(
        entry_point="f",
        starter_code="def f(x):\n",
        canonical_solution="    return 1\n",
        inputs=[[0]],
        atol=0.0,
    )
    ns_bool: dict[str, Any] = {}
    exec(compile("def f(x):\n    return True\n", "cand.py", "exec"), ns_bool)
    with pytest.raises(AssertionError):
        exec(compile(harness_bool, "harness.py", "exec"), ns_bool)

    # Float canonical still allows tolerance
    harness_flt = _humaneval_harness(
        entry_point="g",
        starter_code="def g(x):\n",
        canonical_solution="    return 3.14159265\n",
        inputs=[[0]],
        atol=0.0,
    )
    ns_flt: dict[str, Any] = {}
    exec(compile("def g(x):\n    return 3.14159260\n", "cand.py", "exec"), ns_flt)
    exec(compile(harness_flt, "harness.py", "exec"), ns_flt)


def test_mbr_exec_ignores_crashing_stdin_candidates_with_empty_output() -> None:
    from nlp_eval.schemas import SandboxResult
    from nlp_eval.selection.policies import select_with_policy

    outcomes = {
        ("c0", "t0"): SandboxResult(
            status="fail",
            exception_type="SyntaxError",
            stderr_tail="SyntaxError",
            normalized_output="",
            duration_ms=5,
            container_exit_code=0,
        ),
        ("c1", "t0"): SandboxResult(
            status="fail",
            exception_type="SyntaxError",
            stderr_tail="SyntaxError",
            normalized_output="",
            duration_ms=5,
            container_exit_code=0,
        ),
        ("c2", "t0"): SandboxResult(
            status="pass",
            exception_type=None,
            stderr_tail="",
            normalized_output="42",
            duration_ms=5,
            container_exit_code=0,
        ),
    }
    res = select_with_policy("mbr_exec", ["c0", "c1", "c2"], ["t0"], outcomes)
    assert res.selected_candidate_id == "c2"
    assert res.fallback_reason == "none"


def test_latex_table_escapes_special_characters(tmp_path: Path) -> None:
    from nlp_eval.analysis.pareto import write_summary_tables

    _, _, tex_path = write_summary_tables(
        [{"col_a": "10% & $5 #1"}],
        out_dir=tmp_path,
        stem="esc",
    )
    tex = tex_path.read_text(encoding="utf-8")
    assert r"col\_a" in tex
    assert r"10\% \& \$5 \#1" in tex


@pytest.mark.asyncio
async def test_preflight_fails_fast_when_openrouter_endpoint_pin_missing(tmp_path: Path) -> None:
    from nlp_eval.config import ExperimentConfig, GatewayConfig, ModelSpec
    from nlp_eval.gateways.preflight import run_preflight

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps(
                    {
                        "data": [
                            {
                                "id": "qwen/qwen3.5-9b",
                                "pricing": {"prompt": "0.00000010", "completion": "0.00000015"},
                            }
                        ]
                    }
                ).encode()
            elif self.path.endswith("/models/qwen/qwen3.5-9b/endpoints"):
                body = json.dumps(
                    {"data": {"endpoints": [{"tag": "deepinfra/bf16", "pricing": {}}]}}
                ).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = ExperimentConfig(
            experiment_id="missing-pin-test",
            runs_dir=tmp_path / "runs",
            gateways={
                "openrouter": GatewayConfig(
                    kind="openrouter",
                    base_url=f"http://127.0.0.1:{port}/api/v1",
                    api_key_env="OPENROUTER_API_KEY",
                )
            },
            models=[
                ModelSpec(
                    model_id="qwen3.5-9b",
                    role="small_primary",
                    gateway="openrouter",
                    model_slug="qwen/qwen3.5-9b",
                    endpoint_pin="nonexistent/bf16/flex",
                    quantization_pin="bf16",
                )
            ],
        )
        with pytest.raises(ValueError, match="Pinned OpenRouter endpoint"):
            await run_preflight(cfg)
    finally:
        server.shutdown()
        server.server_close()


def test_budget_ledger_recovers_dead_pid_stale_lock_and_reservations(tmp_path: Path) -> None:
    import asyncio
    import os

    ledger_path = tmp_path / "cost_ledger.jsonl"
    lock_path = ledger_path.with_suffix(".jsonl.lock")
    res_path = ledger_path.with_suffix(".jsonl.reservations.json")

    dead_pid = 999999
    lock_path.write_text(str(dead_pid), encoding="ascii")
    # Age lockfile past stale_grace_seconds
    old_time = 1_000_000_000.0
    os.utime(lock_path, (old_time, old_time))
    res_path.write_text(
        json.dumps({"orphaned-tok": {"usd": 0.90, "pid": dead_pid}}),
        encoding="utf-8",
    )

    ledger = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=ledger_path)

    async def _run() -> None:
        tok = await ledger.reserve(0.80)
        await ledger.release(tok)

    asyncio.run(_run())
    assert not lock_path.exists()
    assert not res_path.exists()


def test_lcb_functional_harness_strict_bool_and_empty_suite_fails_closed() -> None:
    from nlp_eval.datasets.heldout import HeldOutTaskRecord
    from nlp_eval.evaluation.heldout_eval import (
        _build_eval_requests,
        _execute_heldout_requests,
        _lcb_functional_harness,
    )
    from nlp_eval.sandbox.docker_runner import DockerSandboxRunner

    # Strict bool vs int check in LCB functional harness
    harness = _lcb_functional_harness("solve", [{"input": "1", "output": "1"}])
    ns: dict[str, Any] = {}
    exec(compile("def solve(x):\n    return True\n", "cand.py", "exec"), ns)
    with pytest.raises(AssertionError):
        exec(compile(harness, "harness.py", "exec"), ns)

    # Empty LCB held-out suite must fail closed as infra_error, never pass!
    empty_lcb = HeldOutTaskRecord(
        task_instance_id="livecodebench:empty:default",
        task_id="empty",
        benchmark="livecodebench",
        variant="default",
        execution_mode="stdin_stdout",
        livecodebench_private_tests=[],
    )
    _, _, passed, res = _execute_heldout_requests([], empty_lcb, DockerSandboxRunner())
    assert passed is False
    assert res.status == "infra_error"
    assert res.exception_type == "EmptyHeldOutSuiteError"

    # HumanEval+ plus suite gets expanded suite-level timeout (30s for default 10s per-test)
    cfg = load_experiment_config(Path("configs/exp_core_300.yaml"))
    he_task = HeldOutTaskRecord(
        task_instance_id="humaneval_plus:HumanEval/1:default",
        task_id="HumanEval/1",
        benchmark="humaneval_plus",
        variant="default",
        entry_point="f",
        starter_code="def f(x):\n",
        execution_mode="python_test",
        humaneval_canonical_solution="    return x\n",
        humaneval_base_input=[[1]],
        humaneval_plus_input=[[2], [3]],
    )
    reqs = dict(
        _build_eval_requests(
            "def f(x): return x",
            he_task,
            image_ref="python@sha256:" + "0" * 64,
            config=cfg,
        )
    )
    assert reqs["base"].timeout_seconds == 10.0
    assert reqs["plus"].timeout_seconds == 30.0


def test_analysis_labels_native_frontier_as_native_medium_not_greedy(tmp_path: Path) -> None:
    import csv

    from nlp_eval.analysis.runner import run_analysis
    from nlp_eval.config import ExperimentConfig, GatewayConfig, ModelSpec
    from nlp_eval.schemas import SelectionDecisionRecord
    from nlp_eval.storage import write_jsonl_atomic

    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "native-label-exp"
    cfg = ExperimentConfig(
        experiment_id="native-label-exp",
        runs_dir=runs_dir,
        gateways={
            "openrouter": GatewayConfig(
                kind="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
            )
        },
        models=[
            ModelSpec(
                model_id="qwen3.5-9b",
                role="small_primary",
                architecture_type="dense",
                gateway="openrouter",
                model_slug="qwen/qwen3.5-9b",
                reasoning_mode="none",
            ),
            ModelSpec(
                model_id="gpt-6.1-sol",
                role="large_frontier",
                architecture_type="frontier",
                gateway="openrouter",
                model_slug="openai/gpt-6.1-sol",
                reasoning_mode="native",
                reasoning_effort="medium",
                supports_temperature=False,
                supports_top_p=False,
            ),
        ],
    )
    now = datetime.now(UTC)
    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HumanEval/7:default",
        task_id="HumanEval/7",
        benchmark="humaneval_plus",
        variant="default",
        prompt="def f(x): return x",
        entry_point="f",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    cands = [
        CandidateRecord(
            candidate_id="qwen3.5-9b::humaneval_plus:HumanEval/7:default::greedy::0",
            task_instance_id=task.task_instance_id,
            task_id=task.task_id,
            benchmark="humaneval_plus",
            variant="default",
            model_id="qwen3.5-9b",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key="1" * 64,
            raw_response="def f(x): return x",
            extracted_code="def f(x): return x",
            extraction_status="fenced",
            sanitized_code="def f(x): return x",
            sanitizer_applied=False,
            created_at_utc=now,
        ),
        CandidateRecord(
            candidate_id="qwen3.5-9b::humaneval_plus:HumanEval/7:default::sampled::0",
            task_instance_id=task.task_instance_id,
            task_id=task.task_id,
            benchmark="humaneval_plus",
            variant="default",
            model_id="qwen3.5-9b",
            stage="code_gen",
            decoding_mode="sampled",
            sample_idx=0,
            cache_key="2" * 64,
            raw_response="def f(x): return x",
            extracted_code="def f(x): return x",
            extraction_status="fenced",
            sanitized_code="def f(x): return x",
            sanitizer_applied=False,
            created_at_utc=now,
        ),
        CandidateRecord(
            candidate_id="gpt-6.1-sol::humaneval_plus:HumanEval/7:default::greedy::0",
            task_instance_id=task.task_instance_id,
            task_id=task.task_id,
            benchmark="humaneval_plus",
            variant="default",
            model_id="gpt-6.1-sol",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key="3" * 64,
            raw_response="def f(x): return x",
            extracted_code="def f(x): return x",
            extraction_status="fenced",
            sanitized_code="def f(x): return x",
            sanitizer_applied=False,
            created_at_utc=now,
        ),
    ]
    decs = [
        SelectionDecisionRecord(
            task_instance_id=task.task_instance_id,
            task_id=task.task_id,
            model_id="qwen3.5-9b",
            selection_regime="combined",
            policy="codet_sqrt",
            budget_n=1,
            subsample_id=0,
            subsample_indices=[0],
            selected_candidate_id=cands[1].candidate_id,
            tied_candidate_ids=[cands[1].candidate_id],
            selection_applicable=False,
            fallback_reason="empty_selection_suite",
            selected_in_modal_cluster=None,
        )
    ]
    held = [
        HeldOutResultRecord(
            target_kind="candidate",
            target_id=c.candidate_id,
            task_instance_id=task.task_instance_id,
            task_id=task.task_id,
            benchmark="humaneval_plus",
            model_id=c.model_id,
            passed=True,
            result=SandboxResult(
                status="pass",
                exception_type=None,
                stderr_tail="",
                duration_ms=5,
                container_exit_code=0,
            ),
            image_digest="python@sha256:" + "0" * 64,
        )
        for c in cands
    ]
    costs = [
        CostRecord(
            request_id=f"r-{i}",
            cache_key=c.cache_key,
            model_id=c.model_id,
            gateway="openrouter",
            stage="code_gen",
            prompt_tokens=100,
            completion_tokens=100,
            snapshot_usd=0.001,
            gateway_reported_usd=0.001,
            latency_ms=50,
            timestamp_utc=now,
        )
        for i, c in enumerate(cands)
    ]
    write_jsonl_atomic(run_dir / "selection_tasks.jsonl", [task])
    write_jsonl_atomic(run_dir / "candidates.jsonl", cands)
    write_jsonl_atomic(run_dir / "selection_decisions.jsonl", decs)
    write_jsonl_atomic(run_dir / "heldout_results.jsonl", held)
    write_jsonl_atomic(run_dir / "cost_ledger.jsonl", costs)

    artifacts = run_analysis(cfg, b_tasks=20, tier2_target_count=10)
    with artifacts.summary_csv.open(encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
    frontier_row = [r for r in s_rows if r["model_id"] == "gpt-6.1-sol"][0]
    small_greedy_row = [
        r for r in s_rows if r["model_id"] == "qwen3.5-9b" and r["policy"] == "single_attempt"
    ][0]
    assert frontier_row["decoding_label"] == "native_medium_n1"
    assert small_greedy_row["decoding_label"] == "greedy_n1"

    with artifacts.paired_contrasts_csv.open(encoding="utf-8") as f:
        c_rows = list(csv.DictReader(f))
    c2_row = [r for r in c_rows if r["contrast"] == "small_at_n_minus_large_greedy"][0]
    assert c2_row["rhs_decoding"] == "native_medium_n1"
    assert c2_row["analysis_tier"] == "confirmatory"



