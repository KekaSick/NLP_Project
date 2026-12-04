"""Tests for Ticket #6: code extraction, self-test validation, generate, and generate-tests."""

import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nlp_eval.config import ExperimentConfig, GatewayConfig, ModelSpec
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.generation import (
    extract_and_sanitize_python,
    extract_and_validate_self_tests,
    run_generate,
    run_generate_tests,
)
from nlp_eval.schemas import CostRecord, LockedModelEntry, ModelsLock
from nlp_eval.storage import read_jsonl, write_json_atomic, write_jsonl_atomic


def test_code_extraction_and_sanitization_covers_fenced_raw_multi_and_invalid() -> None:
    # Single fenced block
    r1 = extract_and_sanitize_python("Here is code:\n```python\ndef f(x):\n    return x + 1\n```")
    assert r1.extraction_status == "fenced"
    assert "return x + 1" in r1.extracted_code
    assert not r1.sanitizer_applied

    # Multiple blocks picks longest valid block and flags sanitizer_applied
    r2 = extract_and_sanitize_python(
        "```python\nx = 1\n```\nBetter:\n```python\ndef solve(a, b):\n    return a * b + 1\n```"
    )
    assert r2.extraction_status == "fenced"
    assert "def solve" in r2.extracted_code
    assert r2.sanitizer_applied

    # Raw valid code without fences
    r3 = extract_and_sanitize_python("def raw_fn(n):\n    return n * 2\n")
    assert r3.extraction_status == "raw_fallback"

    # Malformed syntax preserves syntax_error status instead of silently hiding it
    r4 = extract_and_sanitize_python("```python\ndef broken(:\n    pass\n```")
    assert r4.extraction_status == "syntax_error"
    assert "def broken" in r4.extracted_code

    # Empty response
    r5 = extract_and_sanitize_python("   \n  ")
    assert r5.extraction_status == "empty"


def test_self_test_validation_drops_invalid_and_deduplicates() -> None:
    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        benchmark="humaneval_plus",
        variant="default",
        prompt="def double(x): ...",
        entry_point="double",
        execution_mode="python_test",
        visible_tests_count=0,
        visible_parse_status="empty",
    )
    raw = (
        "```python\n"
        "assert double(2) == 4\n"
        "assert double( 2 ) == 4\n"  # duplicate AST
        "assert double(0) == 0\n"
        "def helper(): pass\n"  # non-assert discarded
        "assert bad syntax ==\n"  # invalid syntax discarded
        "```"
    )
    fps: set[str] = set()
    recs, discarded = extract_and_validate_self_tests(
        raw,
        task=task,
        model_id="qwen3-8b",
        cache_key="a" * 64,
        existing_fingerprints=fps,
    )
    assert len(recs) == 2
    assert discarded >= 2
    assert all(r.source == "self_generated" and r.ast_valid for r in recs)


@pytest.fixture()
def fake_gen_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    seen: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                seen.append(payload)
                req_no = len(seen)
            user_msg = payload["messages"][-1]["content"]
            if "assert" in user_msg:
                content = f"```python\nassert double({req_no}) == {req_no * 2}\n```"
            elif "stdin/stdout test cases" in user_msg:
                content = (
                    f'```json\n[{{"input": "{req_no}\\n", "output": "{req_no * 2}\\n"}}]\n```'
                )
            else:
                content = "```python\ndef double(x):\n    return x * 2\n```"

            is_thinking = bool((payload.get("reasoning") or {}).get("enabled"))
            body = json.dumps(
                {
                    "id": f"gen-{req_no}",
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 30,
                        "completion_tokens_details": {
                            "reasoning_tokens": 20 if is_thinking else 0
                        },
                        "cost": 0.0001,
                    },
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
        yield f"http://127.0.0.1:{port}/v1", seen
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_generate_and_generate_tests_exact_counts_cache_hits_and_cost_ledger(
    fake_gen_server: tuple[str, list[dict[str, Any]]],
    tmp_path: Path,
) -> None:
    base_url, seen = fake_gen_server
    runs_dir = tmp_path / "runs"
    exp_id = "exp-gen"
    run_dir = runs_dir / exp_id

    cfg = ExperimentConfig(
        experiment_id=exp_id,
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC_KEY")
        },
        models=[
            ModelSpec(
                model_id="small-1",
                role="small_primary",
                gateway="opencode",
                model_slug="opencode/qwen3-8b",
                non_embedding_active_params=6_950_000_000,
                enable_thinking_ablation=True,
            ),
            ModelSpec(
                model_id="large-1",
                role="large_same_family",
                gateway="opencode",
                model_slug="opencode/qwen3-32b",
                non_embedding_active_params=31_200_000_000,
            ),
        ],
    )

    write_json_atomic(
        run_dir / "models.lock.json",
        ModelsLock(
            locked_at_utc=datetime.now(UTC),
            models=[
                LockedModelEntry(
                    model_id="small-1",
                    role="small_primary",
                    gateway="opencode",
                    model_slug="opencode/qwen3-8b",
                    non_embedding_active_params=6_950_000_000,
                    input_usd_per_1m=0.12,
                    output_usd_per_1m=0.46,
                    thinking_compliance="verified",
                ),
                LockedModelEntry(
                    model_id="large-1",
                    role="large_same_family",
                    gateway="opencode",
                    model_slug="opencode/qwen3-32b",
                    non_embedding_active_params=31_200_000_000,
                    input_usd_per_1m=0.08,
                    output_usd_per_1m=0.28,
                    thinking_compliance="verified",
                ),
            ],
        ),
    )

    tasks = [
        SelectionTaskView(
            task_instance_id="humaneval_plus:HumanEval/0:default",
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            variant="default",
            prompt="def double(x): ...",
            entry_point="double",
            execution_mode="python_test",
            visible_tests_count=0,
            visible_parse_status="empty",
        ),
        SelectionTaskView(
            task_instance_id="livecodebench:lcb_1:default",
            task_id="lcb_1",
            benchmark="livecodebench",
            variant="default",
            prompt="Print 2*n",
            execution_mode="stdin_stdout",
            difficulty="easy",
            visible_tests_count=0,
            visible_parse_status="empty",
        ),
    ]
    write_jsonl_atomic(run_dir / "selection_tasks.jsonl", tasks)

    # Main generation: small-1 -> (1 greedy + 16 sampled) * 2 = 34; large-1 -> 1 * 2 = 2 -> 36 calls
    cands = await run_generate(cfg, subset="full", ablation="main", pool_size=16)
    assert len(cands) == 36
    assert len(seen) == 36

    # Thinking ablation: only small-1 (enable_thinking_ablation=True) on 1 LCB task -> +1 call
    cands_after_think = await run_generate(cfg, subset="full", ablation="thinking", pool_size=16)
    assert len(cands_after_think) == 37
    assert len(seen) == 37

    # Self-test generation: small-1 only, 2 attempts * 2 tasks = +4 calls
    sel_tests, _ = await run_generate_tests(cfg, subset="full", attempts_per_task=2)
    assert len(sel_tests) == 4
    assert len(seen) == 41

    # Re-running all three hits SQLite cache with ZERO new HTTP requests
    await run_generate(cfg, subset="full", ablation="main", pool_size=16)
    await run_generate(cfg, subset="full", ablation="thinking", pool_size=16)
    await run_generate_tests(cfg, subset="full", attempts_per_task=2)
    assert len(seen) == 41

    # Cost ledger records code_gen, thinking_ablation (with reasoning_tokens), and test_gen
    costs = read_jsonl(run_dir / "cost_ledger.jsonl", CostRecord)
    assert len(costs) == 41
    assert sum(1 for c in costs if c.stage == "test_gen") == 4
    thinking_costs = [c for c in costs if c.stage == "thinking_ablation"]
    assert len(thinking_costs) == 1
    assert thinking_costs[0].reasoning_tokens == 20
