"""Tests for Ticket #8: iterative repair early stop, full 4 turns, truncation, and isolation."""

import ast
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nlp_eval.cache_key import CacheKeyInput, build_cache_key
from nlp_eval.config import ExperimentConfig, GatewayConfig, ModelSpec
from nlp_eval.datasets.selection import SelectionTaskView, estimate_tokens_conservative
from nlp_eval.repair import build_repair_messages, run_repair, truncate_feedback
from nlp_eval.sandbox.docker_runner import SandboxRequest
from nlp_eval.schemas import (
    CandidateRecord,
    CostRecord,
    LockedModelEntry,
    ModelsLock,
    SandboxResult,
    SelectionTestRecord,
)
from nlp_eval.storage import read_jsonl, write_json_atomic, write_jsonl_atomic


def test_repair_package_never_imports_heldout_modules() -> None:
    for path in Path("src/nlp_eval/repair").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "heldout" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "heldout" not in (node.module or "")


def test_repair_prompt_truncates_feedback_to_400_tokens_and_avoids_cache_collisions() -> None:
    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HumanEval/0:default",
        task_id="HumanEval/0",
        benchmark="humaneval_plus",
        variant="default",
        prompt="def f(x): return x + 1",
        entry_point="f",
        execution_mode="python_test",
        visible_tests_count=1,
        visible_parse_status="ok",
    )
    huge_tb = "Traceback error detail " * 500
    excerpt, tok_est = truncate_feedback(huge_tb, max_tokens=400)
    assert tok_est <= 400
    assert excerpt.endswith("...[truncated]")

    msgs_a, _, _ = build_repair_messages(
        task, "def f(x): return x", huge_tb, max_feedback_tokens=400, max_input_tokens=2500
    )
    msgs_b, _, _ = build_repair_messages(
        task, "def f(x): return x", "Different self-test failure", max_feedback_tokens=400
    )
    total_tokens = sum(estimate_tokens_conservative(m["content"]) for m in msgs_a)
    assert total_tokens <= 2500

    key_a = build_cache_key(
        CacheKeyInput(
            gateway="opencode",
            model_slug="m",
            endpoint_pin=None,
            quantization_pin=None,
            stage="repair:native_visible:turn1",
            messages=msgs_a,
            temperature=0.2,
            top_p=0.95,
            max_tokens=1536,
            reasoning_config={"enabled": False},
            sample_idx=1,
        )
    )
    key_b = build_cache_key(
        CacheKeyInput(
            gateway="opencode",
            model_slug="m",
            endpoint_pin=None,
            quantization_pin=None,
            stage="repair:self_generated:turn1",
            messages=msgs_b,
            temperature=0.2,
            top_p=0.95,
            max_tokens=1536,
            reasoning_config={"enabled": False},
            sample_idx=1,
        )
    )
    assert key_a != key_b


class _FakeSandbox:
    """Deterministic in-memory sandbox: passes only when code contains 'FIXED_OK'."""

    def execute(self, request: SandboxRequest) -> SandboxResult:
        if "FIXED_OK" in request.code:
            return SandboxResult(
                status="pass",
                exception_type=None,
                stderr_tail="",
                normalized_output="4",
                duration_ms=2,
                container_exit_code=0,
            )
        return SandboxResult(
            status="fail",
            exception_type="AssertionError",
            stderr_tail="AssertionError: expected 4, got 0",
            normalized_output="0",
            duration_ms=2,
            container_exit_code=1,
        )


@pytest.fixture()
def fake_repair_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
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
            # Task 0 fixes on turn 1; Task 1 stays broken all 4 turns
            if "TASK_FIXABLE" in user_msg:
                code = "```python\ndef f(x): # FIXED_OK\n    return x * 2\n```"
            else:
                code = f"```python\ndef f(x): # STILL_BROKEN_{req_no}\n    return 0\n```"

            body = json.dumps(
                {
                    "id": f"rep-{req_no}",
                    "choices": [{"message": {"role": "assistant", "content": code}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "cost": 0.0001},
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
async def test_repair_early_stops_on_turn1_and_runs_all_4_turns_when_failing(
    fake_repair_server: tuple[str, list[dict[str, Any]]],
    tmp_path: Path,
) -> None:
    base_url, seen = fake_repair_server
    runs_dir = tmp_path / "runs"
    exp_id = "exp-rep"
    run_dir = runs_dir / exp_id
    now = datetime.now(UTC)

    cfg = ExperimentConfig(
        experiment_id=exp_id,
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC_KEY")
        },
        models=[
            ModelSpec(
                model_id="qwen3-8b",
                role="small_primary",
                gateway="opencode",
                model_slug="opencode/qwen3-8b",
                non_embedding_active_params=6_950_000_000,
            )
        ],
    )
    write_json_atomic(
        run_dir / "models.lock.json",
        ModelsLock(
            locked_at_utc=now,
            models=[
                LockedModelEntry(
                    model_id="qwen3-8b",
                    role="small_primary",
                    gateway="opencode",
                    model_slug="opencode/qwen3-8b",
                    non_embedding_active_params=6_950_000_000,
                    input_usd_per_1m=0.12,
                    output_usd_per_1m=0.46,
                    thinking_compliance="verified",
                )
            ],
        ),
    )

    t0_vis = SelectionTestRecord(
        test_id="t0:vis",
        task_instance_id="humaneval_plus:HumanEval/0:default",
        source="native_visible",
        model_id=None,
        test_kind="assert",
        code_or_input="assert f(2) == 4",
        ast_valid=True,
        parse_status="ok",
    )
    t1_vis = SelectionTestRecord(
        test_id="t1:vis",
        task_instance_id="humaneval_plus:HumanEval/1:default",
        source="native_visible",
        model_id=None,
        test_kind="assert",
        code_or_input="assert f(2) == 4",
        ast_valid=True,
        parse_status="ok",
    )
    tasks = [
        SelectionTaskView(
            task_instance_id="humaneval_plus:HumanEval/0:default",
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            variant="default",
            prompt="TASK_FIXABLE: def f(x): ...",
            entry_point="f",
            execution_mode="python_test",
            native_visible_tests=[t0_vis],
            visible_tests_count=1,
            visible_parse_status="ok",
        ),
        SelectionTaskView(
            task_instance_id="humaneval_plus:HumanEval/1:default",
            task_id="HumanEval/1",
            benchmark="humaneval_plus",
            variant="default",
            prompt="TASK_HARD: def f(x): ...",
            entry_point="f",
            execution_mode="python_test",
            native_visible_tests=[t1_vis],
            visible_tests_count=1,
            visible_parse_status="ok",
        ),
    ]
    write_jsonl_atomic(run_dir / "selection_tasks.jsonl", tasks)
    write_jsonl_atomic(
        run_dir / "candidates.jsonl",
        [
            CandidateRecord(
                candidate_id=f"qwen3-8b::{t.task_instance_id}::greedy::0",
                task_instance_id=t.task_instance_id,
                task_id=t.task_id,
                benchmark="humaneval_plus",
                variant="default",
                model_id="qwen3-8b",
                stage="code_gen",
                decoding_mode="greedy",
                sample_idx=0,
                cache_key="a" * 64,
                raw_response="def f(x): return 0",
                extracted_code="def f(x): return 0",
                extraction_status="raw_fallback",
                sanitized_code="def f(x): return 0",
                created_at_utc=now,
            )
            for t in tasks
        ],
    )

    trajs = await run_repair(
        cfg,
        max_turns=4,
        regimes=("native_visible",),
        sandbox_runner=_FakeSandbox(),  # type: ignore[arg-type]
        image_ref="python@sha256:" + "0" * 64,
    )
    assert len(trajs) == 2
    by_task = {tr.task_id: tr for tr in trajs}

    # Task 0 stopped early on turn 1 -> 2 checkpoints (turn 0, turn 1), 1 LLM repair call
    assert by_task["HumanEval/0"].stopped_early is True
    assert by_task["HumanEval/0"].stop_turn == 1
    assert [cp.turn for cp in by_task["HumanEval/0"].checkpoints] == [0, 1]

    # Task 1 exhausted all 4 turns -> 5 checkpoints (turn 0..4), 4 LLM repair calls
    assert by_task["HumanEval/1"].stopped_early is False
    assert by_task["HumanEval/1"].stop_turn == 4
    assert [cp.turn for cp in by_task["HumanEval/1"].checkpoints] == [0, 1, 2, 3, 4]

    # Total repair LLM calls = 1 + 4 = 5, all billed as stage='repair'
    assert len(seen) == 5
    costs = read_jsonl(run_dir / "cost_ledger.jsonl", CostRecord)
    assert len(costs) == 5
    assert all(c.stage == "repair" for c in costs)
