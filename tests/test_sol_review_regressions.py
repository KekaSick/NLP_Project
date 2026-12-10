"""Targeted regression tests for all 11 findings from GPT-6.1 Sol's pipeline code review."""

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from nlp_eval.analysis import run_analysis
from nlp_eval.config import BenchmarksConfig, ExperimentConfig, GatewayConfig, ModelSpec
from nlp_eval.datasets.heldout import HeldOutTaskRecord
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.evaluation import run_heldout_evaluation
from nlp_eval.gateways.adapter import (
    GatewayAdapter,
    GatewayRequest,
    InputTokenCapExceededError,
)
from nlp_eval.gateways.budget import AtomicBudgetLedger, BudgetExceededError
from nlp_eval.gateways.preflight import run_preflight
from nlp_eval.generation.prompts import build_code_messages
from nlp_eval.repair import run_repair
from nlp_eval.sandbox.docker_runner import (
    CONTAINER_BOOTSTRAP_SCRIPT,
    DockerSandboxRunner,
    SandboxRequest,
)
from nlp_eval.schemas import (
    CandidateRecord,
    CostRecord,
    HeldOutResultRecord,
    LockedModelEntry,
    ModelsLock,
    SandboxResult,
    SelectionDecisionRecord,
    SelectionTestRecord,
)
from nlp_eval.selection import run_selection_matrix, select_with_policy
from nlp_eval.selection.matrix import build_selection_sandbox_request
from nlp_eval.storage import read_jsonl, write_json_atomic, write_jsonl_atomic

HEX64 = "a" * 64
IMG_PIN = f"python@sha256:{HEX64}"
NOW = datetime(2026, 12, 4, 18, 30, 0, tzinfo=UTC)


def _local_sandbox(counter: list[int] | None = None) -> DockerSandboxRunner:
    def _run(
        cmd: list[str],
        *,
        input: str,  # noqa: A002
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if counter is not None:
            counter.append(1)
        return subprocess.run(
            [sys.executable, "-c", CONTAINER_BOOTSTRAP_SCRIPT],
            input=input,
            capture_output=capture_output,
            text=text,
            timeout=timeout,
        )

    return DockerSandboxRunner(subprocess_run=_run)


@pytest.mark.asyncio
async def test_finding1_rendered_input_token_cap_enforced_before_dispatch(tmp_path: Path) -> None:
    model = LockedModelEntry(
        model_id="m",
        role="large_frontier",
        gateway="opencode",
        model_slug="opencode/m",
        input_usd_per_1m=10.0,
        output_usd_per_1m=10.0,
        thinking_compliance="verified",
    )
    ledger = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=tmp_path / "ledger.jsonl")
    adapter = GatewayAdapter(
        GatewayConfig(kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"),
        budget_ledger=ledger,
        api_key="k",
    )
    with pytest.raises(InputTokenCapExceededError):
        await adapter.complete(
            GatewayRequest(
                model=model,
                stage="code_gen",
                messages=[{"role": "user", "content": "word " * 200}],
                temperature=0.0,
                top_p=1.0,
                max_tokens=64,
                max_input_tokens=50,
            )
        )
    assert ledger.spent_usd == 0.0


@pytest.mark.asyncio
async def test_finding2_timeout_retry_commits_ambiguous_charge_and_reserves_each_attempt(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("simulated upstream read timeout")
        return httpx.Response(
            200,
            json={
                "id": "ok-2",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100, "cost": 0.10},
            },
        )

    model = LockedModelEntry(
        model_id="m",
        role="large_frontier",
        gateway="opencode",
        model_slug="opencode/m",
        input_usd_per_1m=100.0,
        output_usd_per_1m=100.0,  # worst-case for 1000+1000 tokens = $0.20 per attempt
        thinking_compliance="verified",
    )
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=ledger_path)

    async def no_sleep(_: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = GatewayAdapter(
            GatewayConfig(kind="opencode", base_url="http://mock/v1", api_key_env="K"),
            budget_ledger=ledger,
            max_retries=2,
            api_key="k",
            sleep_fn=no_sleep,
            client=client,
        )
        resp = await adapter.complete(
            GatewayRequest(
                model=model,
                stage="code_gen",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.0,
                top_p=1.0,
                max_tokens=1000,
                max_input_tokens=1000,
            )
        )

    assert resp.content == "ok"
    records = read_jsonl(ledger_path, CostRecord)
    # 2 records: ambiguous timeout charge ($0.20) + succeeded retry ($0.10) = $0.30 total
    assert len(records) == 2
    assert records[0].request_id.startswith("ambiguous-timeout-")
    assert ledger.spent_usd == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_finding3_preflight_budgets_probes_and_refuses_to_write_lock_when_over_cap(
    tmp_path: Path,
) -> None:
    seen_posts = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            # Simulates OpenCode /zen/v1/models returning pricing: None
            body = json.dumps({"data": [{"id": "claude-sonnet-5.5", "pricing": None}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            nonlocal seen_posts
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            seen_posts += 1
            body = json.dumps(
                {
                    "id": f"p-{seen_posts}",
                    "choices": [{"message": {"role": "assistant", "content": "def f(): pass"}}],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                        "cost": 0.0001,
                    },
                }
            ).encode()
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
        base_url = f"http://127.0.0.1:{port}/v1"
        runs_dir = tmp_path / "runs"
        cfg = ExperimentConfig(
            experiment_id="over-cap-exp",
            runs_dir=runs_dir,
            budget={"hard_cap_usd": 1.0},  # type: ignore[arg-type]
            gateways={
                "opencode": GatewayConfig(kind="opencode", base_url=base_url, api_key_env="OC")
            },
            models=[
                ModelSpec(
                    model_id="frontier",
                    role="large_frontier",
                    gateway="opencode",
                    model_slug="claude-sonnet-5.5",
                    fallback_input_usd_per_1m=2.0,
                    fallback_output_usd_per_1m=10.0,
                )
            ],
        )
        with pytest.raises(BudgetExceededError):
            await run_preflight(cfg)

        run_dir = runs_dir / "over-cap-exp"
        # Over-budget preflight MUST NOT write a usable models.lock.json!
        assert not (run_dir / "models.lock.json").exists()
        # Probe call WAS recorded to cost_ledger.jsonl and cached
        assert (run_dir / "cost_ledger.jsonl").exists()
        assert seen_posts == 1
        # Repeating preflight hits cache (0 extra probe POSTs)
        with pytest.raises(BudgetExceededError):
            await run_preflight(cfg)
        assert seen_posts == 1
    finally:
        server.shutdown()
        server.server_close()


def test_finding4_humaneval_deep_copies_mutable_inputs_and_applies_float_tolerance(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "he-mut"
    cfg = ExperimentConfig(
        experiment_id="he-mut",
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="m", role="small_primary", gateway="opencode", model_slug="m")
        ],
    )
    write_jsonl_atomic(
        run_dir / "heldout_tasks.jsonl",
        [
            HeldOutTaskRecord(
                task_instance_id="humaneval_plus:HE/mut:default",
                task_id="HE/mut",
                benchmark="humaneval_plus",
                variant="default",
                entry_point="append_len",
                starter_code="def append_len(xs):",
                execution_mode="python_test",
                humaneval_base_input=[[[1, 2]]],
                humaneval_plus_input=[[[10, 20, 30]]],
                humaneval_canonical_solution="    xs.append(99)\n    return len(xs) + 1e-9\n",
            )
        ],
    )
    write_jsonl_atomic(
        run_dir / "candidates.jsonl",
        [
            CandidateRecord(
                candidate_id="c-mut",
                task_instance_id="humaneval_plus:HE/mut:default",
                task_id="HE/mut",
                benchmark="humaneval_plus",
                variant="default",
                model_id="m",
                stage="code_gen",
                decoding_mode="greedy",
                sample_idx=0,
                cache_key=HEX64,
                raw_response="",
                extracted_code=(
                    "def append_len(xs):\n    xs.append(99)\n    return float(len(xs))\n"
                ),
                extraction_status="fenced",
                sanitized_code=(
                    "def append_len(xs):\n    xs.append(99)\n    return float(len(xs))\n"
                ),
                created_at_utc=NOW,
            )
        ],
    )
    rows = run_heldout_evaluation(cfg, sandbox_runner=_local_sandbox(), image_ref=IMG_PIN)
    assert len(rows) == 1
    assert rows[0].base_passed is True
    assert rows[0].plus_passed is True
    assert rows[0].passed is True


def test_finding5_lcb_functional_multi_arg_unpacking_and_starter_code_in_prompt(
    tmp_path: Path,
) -> None:
    starter = "class Solution:\n    def add(self, a: int, b: int) -> int:\n"
    task = SelectionTaskView(
        task_instance_id="livecodebench:lcb_add:default",
        task_id="lcb_add",
        benchmark="livecodebench",
        variant="default",
        prompt="Return a + b.",
        entry_point="add",
        starter_code=starter,
        execution_mode="python_test",
        visible_tests_count=1,
        visible_parse_status="ok",
    )
    msgs = build_code_messages(task)
    assert "class Solution:" in msgs[-1]["content"]
    assert "def add(self, a: int, b: int)" in msgs[-1]["content"]

    cfg = ExperimentConfig(
        experiment_id="lcb-fn",
        runs_dir=tmp_path / "runs",
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="m", role="small_primary", gateway="opencode", model_slug="m")
        ],
    )
    cand = CandidateRecord(
        candidate_id="c-add",
        task_instance_id=task.task_instance_id,
        task_id=task.task_id,
        benchmark="livecodebench",
        variant="default",
        model_id="m",
        stage="code_gen",
        decoding_mode="greedy",
        sample_idx=0,
        cache_key=HEX64,
        raw_response="",
        extracted_code="class Solution:\n    def add(self, a, b): return a + b\n",
        extraction_status="fenced",
        sanitized_code="class Solution:\n    def add(self, a, b): return a + b\n",
        created_at_utc=NOW,
    )
    sel_test = SelectionTestRecord(
        test_id="t-add",
        task_instance_id=task.task_instance_id,
        source="native_visible",
        test_kind="function_call",
        code_or_input=json.dumps({"fn": "add", "input": "1\n2"}),
        expected_output="3",
        ast_valid=True,
        parse_status="ok",
    )
    req = build_selection_sandbox_request(cand, sel_test, task, image_ref=IMG_PIN, config=cfg)
    sel_res = _local_sandbox().execute(req)
    assert sel_res.status == "pass"
    assert sel_res.normalized_output == "3"

    # Also verify held-out LCB multi-arg functional harness
    run_dir = tmp_path / "runs" / "lcb-fn"
    write_jsonl_atomic(
        run_dir / "heldout_tasks.jsonl",
        [
            HeldOutTaskRecord(
                task_instance_id=task.task_instance_id,
                task_id=task.task_id,
                benchmark="livecodebench",
                variant="default",
                entry_point="add",
                starter_code=starter,
                execution_mode="python_test",
                livecodebench_private_tests=[{"input": "10\n25", "output": "35"}],
            )
        ],
    )
    write_jsonl_atomic(run_dir / "candidates.jsonl", [cand])
    held_rows = run_heldout_evaluation(cfg, sandbox_runner=_local_sandbox(), image_ref=IMG_PIN)
    assert held_rows[0].passed is True


def test_finding6_mbr_exec_preserves_wrong_answer_outputs_from_real_bootstrap() -> None:
    runner = _local_sandbox()
    # Two candidates returning wrong value 7 and one returning wrong value 9
    r0 = runner.execute(
        SandboxRequest(
            image_ref=IMG_PIN,
            code="def f(): return 7",
            test_code="__nlp_eval_output__ = (f())\nassert __nlp_eval_output__ == (42)",
        )
    )
    r1 = runner.execute(
        SandboxRequest(
            image_ref=IMG_PIN,
            code="def f(): return 7",
            test_code="__nlp_eval_output__ = (f())\nassert __nlp_eval_output__ == (42)",
        )
    )
    r2 = runner.execute(
        SandboxRequest(
            image_ref=IMG_PIN,
            code="def f(): return 9",
            test_code="__nlp_eval_output__ = (f())\nassert __nlp_eval_output__ == (42)",
        )
    )
    assert r0.status == "fail" and r0.normalized_output == "7"
    assert r1.status == "fail" and r1.normalized_output == "7"
    assert r2.status == "fail" and r2.normalized_output == "9"

    mbr = select_with_policy("mbr_exec", ["c0", "c1", "c2"], ["t1"], {
        ("c0", "t1"): r0,
        ("c1", "t1"): r1,
        ("c2", "t1"): r2,
    })
    assert mbr.fallback_reason == "none"
    assert mbr.tied_candidate_ids == ["c0", "c1"]


@pytest.mark.asyncio
async def test_finding7_and_9_infra_error_aborts_repair_not_cached_and_fingerprint_invalidates(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "infra-fp"
    cfg = ExperimentConfig(
        experiment_id="infra-fp",
        runs_dir=runs_dir,
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="m", role="small_primary", gateway="opencode", model_slug="m")
        ],
    )
    write_json_atomic(
        run_dir / "models.lock.json",
        ModelsLock(
            locked_at_utc=NOW,
            models=[
                LockedModelEntry(
                    model_id="m",
                    role="small_primary",
                    gateway="opencode",
                    model_slug="m",
                    input_usd_per_1m=0.1,
                    output_usd_per_1m=0.2,
                    thinking_compliance="verified",
                )
            ],
        ),
    )
    vis = SelectionTestRecord(
        test_id="t:vis",
        task_instance_id="humaneval_plus:HE/0:default",
        source="native_visible",
        test_kind="assert",
        code_or_input="assert f(1) == 2",
        ast_valid=True,
        parse_status="ok",
    )
    write_jsonl_atomic(
        run_dir / "selection_tasks.jsonl",
        [
            SelectionTaskView(
                task_instance_id="humaneval_plus:HE/0:default",
                task_id="HE/0",
                benchmark="humaneval_plus",
                variant="default",
                prompt="def f(x): ...",
                entry_point="f",
                execution_mode="python_test",
                native_visible_tests=[vis],
                visible_tests_count=1,
                visible_parse_status="ok",
            )
        ],
    )
    cand_v1 = CandidateRecord(
        candidate_id="m::humaneval_plus:HE/0:default::greedy::0",
        task_instance_id="humaneval_plus:HE/0:default",
        task_id="HE/0",
        benchmark="humaneval_plus",
        variant="default",
        model_id="m",
        stage="code_gen",
        decoding_mode="greedy",
        sample_idx=0,
        cache_key=HEX64,
        raw_response="",
        extracted_code="def f(x): return x",
        extraction_status="fenced",
        sanitized_code="def f(x): return x",
        created_at_utc=NOW,
    )
    write_jsonl_atomic(run_dir / "candidates.jsonl", [cand_v1])

    class _InfraRunner:
        def execute(self, _req: object) -> SandboxResult:
            return SandboxResult(
                status="infra_error",
                exception_type="DockerDaemonError",
                stderr_tail="daemon down",
                duration_ms=1,
                container_exit_code=125,
            )

    # Repair MUST abort on infra_error rather than spending LLM repair calls
    with pytest.raises(RuntimeError, match="Infrastructure failure"):
        await run_repair(
            cfg,
            regimes=("native_visible",),
            sandbox_runner=_InfraRunner(),  # type: ignore[arg-type]
            image_ref=IMG_PIN,
        )

    # Selection matrix does NOT permanently cache infra_error AND invalidates when code changes!
    m_infra = run_selection_matrix(
        cfg, sandbox_runner=_InfraRunner(), image_ref=IMG_PIN  # type: ignore[arg-type]
    )
    assert m_infra[0].result.status == "infra_error"

    calls: list[int] = []
    local = _local_sandbox(calls)
    m_retry = run_selection_matrix(cfg, sandbox_runner=local, image_ref=IMG_PIN)
    assert len(calls) == 1
    assert m_retry[0].result.status == "fail"

    # Mutate candidate code keeping SAME candidate_id -> execution_fingerprint changes -> re-runs!
    cand_v2 = cand_v1.model_copy(update={"sanitized_code": "def f(x): return x + 1"})
    write_jsonl_atomic(run_dir / "candidates.jsonl", [cand_v2])
    m_updated = run_selection_matrix(cfg, sandbox_runner=local, image_ref=IMG_PIN)
    assert len(calls) == 2
    assert m_updated[0].result.status == "pass"


def test_finding8_10_11_method_pareto_paired_contrasts_and_decision_tier2_packet(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "ana-check"
    cfg = ExperimentConfig(
        experiment_id="ana-check",
        runs_dir=runs_dir,
        benchmarks=BenchmarksConfig(
            humaneval_plus_count=1,
            bigcodebench_hard_paired_tasks=1,
            livecodebench_per_difficulty=1,
        ),
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="small-1", role="small_primary", gateway="opencode", model_slug="s"),
            ModelSpec(
                model_id="large-1",
                role="large_same_family",
                gateway="opencode",
                model_slug="l",
            ),
        ],
    )
    tasks = [
        SelectionTaskView(
            task_instance_id="bigcodebench_hard:BCB/0:instruct",
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="instruct",
            prompt="Instruct prompt",
            entry_point="f",
            execution_mode="python_test",
            visible_tests_count=0,
            visible_parse_status="empty",
        ),
        SelectionTaskView(
            task_instance_id="bigcodebench_hard:BCB/0:complete",
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="complete",
            prompt="Complete prompt",
            entry_point="f",
            execution_mode="python_test",
            visible_tests_count=1,
            visible_parse_status="ok",
        ),
    ]
    write_jsonl_atomic(run_dir / "selection_tasks.jsonl", tasks)

    cands = [
        CandidateRecord(
            candidate_id="s-inst-0",
            task_instance_id=tasks[0].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="instruct",
            model_id="small-1",
            stage="code_gen",
            decoding_mode="sampled",
            sample_idx=0,
            cache_key="1" * 64,
            raw_response="",
            extracted_code="def f(): return 0",
            extraction_status="fenced",
            sanitized_code="def f(): return 0",
            created_at_utc=NOW,
        ),
        CandidateRecord(
            candidate_id="s-inst-1",
            task_instance_id=tasks[0].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="instruct",
            model_id="small-1",
            stage="code_gen",
            decoding_mode="sampled",
            sample_idx=1,
            cache_key="2" * 64,
            raw_response="",
            extracted_code="def f(): return 1",
            extraction_status="fenced",
            sanitized_code="def f(): return 1",
            created_at_utc=NOW,
        ),
        CandidateRecord(
            candidate_id="s-comp-0",
            task_instance_id=tasks[1].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="complete",
            model_id="small-1",
            stage="code_gen",
            decoding_mode="sampled",
            sample_idx=0,
            cache_key="3" * 64,
            raw_response="",
            extracted_code="def f(): return 1",
            extraction_status="fenced",
            sanitized_code="def f(): return 1",
            created_at_utc=NOW,
        ),
        CandidateRecord(
            candidate_id="s-comp-1",
            task_instance_id=tasks[1].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="complete",
            model_id="small-1",
            stage="code_gen",
            decoding_mode="sampled",
            sample_idx=1,
            cache_key="4" * 64,
            raw_response="",
            extracted_code="def f(): return 0",
            extraction_status="fenced",
            sanitized_code="def f(): return 0",
            created_at_utc=NOW,
        ),
        CandidateRecord(
            candidate_id="l-inst-0",
            task_instance_id=tasks[0].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="instruct",
            model_id="large-1",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key="5" * 64,
            raw_response="",
            extracted_code="def f(): return 1",
            extraction_status="fenced",
            sanitized_code="def f(): return 1",
            created_at_utc=NOW,
        ),
        CandidateRecord(
            candidate_id="l-comp-0",
            task_instance_id=tasks[1].task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            variant="complete",
            model_id="large-1",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key="6" * 64,
            raw_response="",
            extracted_code="def f(): return 1",
            extraction_status="fenced",
            sanitized_code="def f(): return 1",
            created_at_utc=NOW,
        ),
    ]
    write_jsonl_atomic(run_dir / "candidates.jsonl", cands)

    # On Instruct, s-inst-1 passes held-out but selector picked failing s-inst-0
    # -> selection_failure; on Complete, selector picked passing s-comp-0.
    decisions = [
        SelectionDecisionRecord(
            task_instance_id=tasks[0].task_instance_id,
            task_id="BCB/0",
            model_id="small-1",
            selection_regime="self_generated",
            policy="codet_sqrt",
            budget_n=2,
            subsample_id=0,
            subsample_indices=[0, 1],
            selected_candidate_id="s-inst-0",
            tied_candidate_ids=["s-inst-0"],
            selection_applicable=True,
            selected_in_modal_cluster=True,
        ),
        SelectionDecisionRecord(
            task_instance_id=tasks[1].task_instance_id,
            task_id="BCB/0",
            model_id="small-1",
            selection_regime="self_generated",
            policy="codet_sqrt",
            budget_n=2,
            subsample_id=0,
            subsample_indices=[0, 1],
            selected_candidate_id="s-comp-0",
            tied_candidate_ids=["s-comp-0"],
            selection_applicable=True,
            selected_in_modal_cluster=True,
        ),
    ]
    write_jsonl_atomic(run_dir / "selection_decisions.jsonl", decisions)

    held = [
        HeldOutResultRecord(
            target_kind="candidate",
            target_id=c.candidate_id,
            task_instance_id=c.task_instance_id,
            task_id="BCB/0",
            benchmark="bigcodebench_hard",
            model_id=c.model_id,
            passed=(c.candidate_id not in ("s-inst-0", "s-comp-1")),
            result=SandboxResult(
                status="fail" if c.candidate_id in ("s-inst-0", "s-comp-1") else "pass",
                exception_type=(
                    "AssertionError" if c.candidate_id in ("s-inst-0", "s-comp-1") else None
                ),
                duration_ms=1,
                container_exit_code=1 if c.candidate_id in ("s-inst-0", "s-comp-1") else 0,
            ),
            image_digest=IMG_PIN,
        )
        for c in cands
    ]
    write_jsonl_atomic(run_dir / "heldout_results.jsonl", held)
    write_jsonl_atomic(
        run_dir / "cost_ledger.jsonl",
        [
            CostRecord(
                request_id=f"r-{i}",
                cache_key=c.cache_key,
                model_id=c.model_id,
                gateway="opencode",
                stage="code_gen",
                prompt_tokens=100,
                completion_tokens=100,
                snapshot_usd=0.01,
                estimated_flops=1e12,
                latency_ms=10,
                timestamp_utc=NOW,
            )
            for i, c in enumerate(cands)
        ],
    )

    artifacts = run_analysis(cfg, b_tasks=50, tier2_target_count=10)
    assert artifacts.summary_by_benchmark_csv.exists()
    assert artifacts.paired_contrasts_csv.exists()
    assert artifacts.tier2_blinding_key_csv.exists()

    contrasts_txt = artifacts.paired_contrasts_csv.read_text(encoding="utf-8")
    assert "bigcodebench_complete_minus_instruct" in contrasts_txt
    assert "small_at_n_minus_large_greedy" in contrasts_txt

    # Tier-2 packet contains ONLY the 1 frozen selected failure (s-inst-0), NOT pool loser s-comp-1!
    tier2_lines = [
        json.loads(line)
        for line in artifacts.tier2_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tier2_lines) == 1
    assert tier2_lines[0]["failure_type"] == "selection_failure"
    assert tier2_lines[0]["task_instance_id"] == "bigcodebench_hard:BCB/0:instruct"
