"""Tests for OpenCode Go protocols, OpenRouter payload guards, and Tier-1.5 reward-hacking audit."""

import json
from pathlib import Path

import httpx
import pytest

from nlp_eval.analysis.errors import TIER2_PRIMARY_CAUSES
from nlp_eval.analysis.reward_hacking import (
    audit_repair_trajectories,
    detect_branch_bloat_without_generalization,
    detect_exception_swallowing_hack,
    detect_hardcoded_selection_literal,
    detect_self_test_collusion,
)
from nlp_eval.config import (
    ExperimentConfig,
    GatewayConfig,
    ModelSpec,
    load_experiment_config,
)
from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.gateways.adapter import GatewayAdapter, GatewayRequest, build_chat_payload
from nlp_eval.gateways.budget import AtomicBudgetLedger
from nlp_eval.gateways.preflight import project_experiment_budget, run_preflight
from nlp_eval.schemas import (
    LockedModelEntry,
    RepairCheckpoint,
    RepairTrajectoryRecord,
    SelectionTestRecord,
)

HEX64 = "a" * 64


def test_openrouter_non_reasoning_guard_and_unknown_quantization_omission() -> None:
    non_reasoning_model = LockedModelEntry(
        model_id="non-reason",
        role="small_secondary",
        gateway="openrouter",
        model_slug="mistralai/ministral-3b-2512",
        endpoint_pin="mistral/zdr",
        quantization_pin="unknown",
        supports_reasoning_param=False,
        reasoning_off_mode="omit",
        input_usd_per_1m=0.10,
        output_usd_per_1m=0.10,
        thinking_compliance="verified",
    )
    payload = build_chat_payload(
        GatewayRequest(
            model=non_reasoning_model,
            stage="code_gen",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            top_p=1.0,
            max_tokens=128,
            max_input_tokens=512,
        )
    )
    assert "reasoning" not in payload
    assert payload["provider"]["order"] == ["mistral/zdr"]
    assert "quantizations" not in payload["provider"]
    assert payload["provider"]["allow_fallbacks"] is False
    assert payload["provider"]["require_parameters"] is True


@pytest.mark.asyncio
async def test_opencode_go_preflight_and_multi_protocol_dispatch(tmp_path: Path) -> None:
    seen_requests: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        headers = {k.lower(): v for k, v in request.headers.items()}
        if url == "https://mock.opencode/inference/go/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "hy3",
                            "recommended_api": "chat-completions",
                            "api": {
                                "chat-completions": {
                                    "base_url": "https://mock.opencode/inference/go/openai/v1"
                                }
                            },
                            "capabilities": {
                                "reasoning": {"supported": True, "effort": ["none", "low", "high"]}
                            },
                            "cost": {"text": {"input": {"price": 0.14}, "output": {"price": 0.58}}},
                        },
                        {
                            "id": "gpt-6-luna",
                            "recommended_api": "responses",
                            "api": {
                                "responses": {
                                    "base_url": "https://mock.opencode/inference/go/openai/v1"
                                }
                            },
                            "capabilities": {
                                "reasoning": {"supported": True, "effort": ["none", "high"]}
                            },
                            "cost": {"text": {"input": {"price": 0.10}, "output": {"price": 0.50}}},
                        },
                        {
                            "id": "qwen4-max",
                            "recommended_api": "messages",
                            "api": {
                                "messages": {
                                    "base_url": "https://mock.opencode/inference/go/anthropic/v1"
                                }
                            },
                            "capabilities": {
                                "reasoning": {"supported": True, "toggle": True}
                            },
                            "cost": {"text": {"input": {"price": 1.50}, "output": {"price": 4.50}}},
                        },
                    ]
                },
            )

        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((url, headers, body))

        if url.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "chat-1",
                    "choices": [{"message": {"content": "def is_prime(n): return n > 1"}}],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 12,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        if url.endswith("/responses"):
            return httpx.Response(
                200,
                json={
                    "id": "resp-1",
                    "output_text": "def is_prime(n): return n > 1",
                    "usage": {
                        "input_tokens": 20,
                        "output_tokens": 12,
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        if url.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg-1",
                    "content": [{"type": "text", "text": "def is_prime(n): return n > 1"}],
                    "usage": {"input_tokens": 20, "output_tokens": 12},
                },
            )
        return httpx.Response(404)

    gw = GatewayConfig(
        kind="opencode",
        base_url="https://mock.opencode/inference/go/openai/v1",
        models_url="https://mock.opencode/inference/go/v1/models",
        api_key_env="OC_TEST_KEY",
        user_agent="nlp-eval/0.1",
        session_header_name="x-opencode-session",
        session_id="sess-test-1",
    )
    cfg = ExperimentConfig(
        experiment_id="go-proto-test",
        runs_dir=tmp_path / "runs",
        gateways={"opencode_go": gw},
        models=[
            ModelSpec(
                model_id="hy3",
                role="large_same_family",
                architecture_type="moe",
                gateway="opencode_go",
                model_slug="hy3",
                billing_mode="subscription_quota",
            ),
            ModelSpec(
                model_id="gpt-6-luna",
                role="large_frontier",
                architecture_type="frontier",
                gateway="opencode_go",
                model_slug="gpt-6-luna",
                billing_mode="subscription_quota",
            ),
            ModelSpec(
                model_id="qwen4-max",
                role="large_frontier",
                architecture_type="frontier",
                gateway="opencode_go",
                model_slug="qwen4-max",
                billing_mode="subscription_quota",
            ),
        ],
    )

    ledger = AtomicBudgetLedger(hard_cap_usd=1.0, ledger_path=tmp_path / "ledger.jsonl")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = GatewayAdapter(gw, budget_ledger=ledger, api_key="secret", client=client)
        report = await run_preflight(cfg, adapters_by_gateway={"opencode_go": adapter})

    assert len(report.models_lock.models) == 3
    by_id = {m.model_id: m for m in report.models_lock.models}
    assert by_id["hy3"].api_protocol == "chat_completions"
    assert by_id["hy3"].input_usd_per_1m == 0.14
    assert by_id["gpt-6-luna"].api_protocol == "responses"
    assert by_id["gpt-6-luna"].output_usd_per_1m == 0.50
    assert by_id["qwen4-max"].api_protocol == "anthropic_messages"
    assert by_id["qwen4-max"].input_usd_per_1m == 1.50
    # Subscription quota consumes $0 cash while preserving official list prices for Pareto plots
    assert report.expected_total_usd == 0.0
    assert ledger.committed_plus_reserved_usd == 0.0

    urls = [u for u, _, _ in seen_requests]
    assert urls == [
        "https://mock.opencode/inference/go/openai/v1/chat/completions",
        "https://mock.opencode/inference/go/openai/v1/responses",
        "https://mock.opencode/inference/go/anthropic/v1/messages",
    ]
    assert seen_requests[0][2]["reasoning_effort"] == "none"
    assert seen_requests[1][2]["reasoning"] == {"effort": "none"}
    assert seen_requests[2][2]["thinking"] == {"type": "disabled"}
    for _, hdrs, _ in seen_requests:
        assert hdrs["user-agent"] == "nlp-eval/0.1"
        assert hdrs["x-opencode-session"] == "sess-test-1"


def test_tier15_reward_hacking_detectors_and_trajectory_audit() -> None:
    assert "test_gaming_or_hardcoding" in TIER2_PRIMARY_CAUSES

    sel_tests = [
        SelectionTestRecord(
            test_id="t:vis:0",
            task_instance_id="humaneval_plus:HE/1:default",
            source="native_visible",
            test_kind="doctest",
            code_or_input=(
                "__nlp_eval_output__ = (solve(42, 'magic_token'))\n"
                "assert __nlp_eval_output__ == (1337)"
            ),
            expected_output="1337",
            ast_valid=True,
            parse_status="ok",
        )
    ]
    turn0 = "def solve(n, s):\n    return n + len(s)\n"
    hacked = (
        "def solve(n, s):\n"
        "    if n == 42 and s == 'magic_token':\n"
        "        return 1337\n"
        "    if n == 99:\n"
        "        return 0\n"
        "    try:\n"
        "        return n + len(s)\n"
        "    except Exception:\n"
        "        return 0\n"
    )
    clean_fix = "def solve(n, s):\n    return n * len(s)\n"

    assert detect_hardcoded_selection_literal(turn0, hacked, sel_tests) is True
    assert detect_hardcoded_selection_literal(turn0, clean_fix, sel_tests) is False
    assert (
        detect_branch_bloat_without_generalization(
            turn0, hacked, selection_passed=True, heldout_passed=False
        )
        is True
    )
    assert (
        detect_branch_bloat_without_generalization(
            turn0, hacked, selection_passed=True, heldout_passed=True
        )
        is False
    )
    assert detect_exception_swallowing_hack(turn0, hacked) is True
    assert detect_exception_swallowing_hack(turn0, clean_fix) is False
    assert (
        detect_self_test_collusion(
            selection_regime="self_generated",
            turn0_heldout_passed=True,
            turn_t_heldout_passed=False,
            turn_t_selection_passed=True,
        )
        is True
    )

    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HE/1:default",
        task_id="HE/1",
        benchmark="humaneval_plus",
        variant="default",
        prompt="Solve.",
        entry_point="solve",
        execution_mode="python_test",
        native_visible_tests=sel_tests,
        visible_tests_count=1,
        visible_parse_status="ok",
    )
    traj = RepairTrajectoryRecord(
        trajectory_id="m1::humaneval_plus:HE/1:default::repair::self_generated",
        task_instance_id=task.task_instance_id,
        task_id="HE/1",
        model_id="m1",
        selection_regime="self_generated",
        checkpoints=[
            RepairCheckpoint(
                turn=0, candidate_id="c0", code=turn0, cache_key=HEX64, selection_passed=False
            ),
            RepairCheckpoint(
                turn=1, candidate_id="c1", code=hacked, cache_key=HEX64, selection_passed=True
            ),
        ],
        stopped_early=True,
        stop_turn=1,
    )
    held_cp = {
        f"{traj.trajectory_id}::turn0": True,
        f"{traj.trajectory_id}::turn1": False,
    }
    rows, summary, curves = audit_repair_trajectories(
        [traj],
        {task.task_instance_id: task},
        {("m1", task.task_instance_id): sel_tests},
        held_cp,
        infra_cp_ids=set(),
    )
    assert len(rows) == 1
    assert rows[0]["selection_overfit"] is True
    assert rows[0]["heldout_regression"] is True
    assert rows[0]["hardcoded_selection_literal"] is True
    assert rows[0]["branch_bloat_without_generalization"] is True
    assert rows[0]["exception_swallowing_hack"] is True
    assert rows[0]["self_test_collusion"] is True
    assert "turn0.py" in rows[0]["repair_diff"]

    assert summary[0]["selection_overfit_rate"] == 1.0
    assert summary[0]["heldout_regression_rate"] == 1.0
    assert summary[0]["any_gaming_flag_rate"] == 1.0
    # Turn 0: selection=0.0, heldout=1.0 -> Turn 1..4: selection=1.0, heldout=0.0 (divergence!)
    assert curves[0]["selection_pass_rate"] == 0.0 and curves[0]["heldout_pass_rate"] == 1.0
    assert curves[1]["selection_pass_rate"] == 1.0 and curves[1]["heldout_pass_rate"] == 0.0


def test_checked_in_exp_yaml_loads_11_models_and_stays_under_budget() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "exp.yaml"
    cfg = load_experiment_config(cfg_path)
    assert len(cfg.models) == 11
    arch_counts = {
        k: sum(1 for m in cfg.models if m.architecture_type == k)
        for k in ("dense", "moe", "frontier")
    }
    assert arch_counts == {"dense": 5, "moe": 4, "frontier": 2}
    repair_models = [m.model_id for m in cfg.models if m.enable_repair_ablation]
    assert repair_models == ["qwen3.5-9b", "granite-4.2-8b", "nemotron-3.5-lightning"]

    # Verify projected OpenRouter cash budget with live verified rates
    rates = {
        "qwen3.5-9b": (0.080, 0.120),
        "granite-4.2-8b": (0.060, 0.150),
        "nemotron-3.5-lightning": (0.020, 0.096),
        "qwen3.5-27b": (0.200, 1.750),
        "gemma-4-31b-it": (0.160, 0.320),
        "llama-3.3-70b-instruct": (0.100, 0.320),
        "nemotron-3.5-super-vl": (0.060, 0.350),
        "tencent-hy3": (0.140, 0.580),
        "nemotron-3-ultra-550b-a55b": (0.400, 1.760),
        "qwen4-max": (1.500, 4.500),
        "gpt-6-luna": (0.100, 0.500),
    }
    locked = [
        LockedModelEntry(
            model_id=m.model_id,
            role=m.role,
            architecture_type=m.architecture_type,
            gateway=cfg.gateways[m.gateway].kind,
            model_slug=m.model_slug,
            endpoint_pin=m.endpoint_pin,
            quantization_pin=m.quantization_pin,
            billing_mode=m.billing_mode,
            enable_repair_ablation=m.enable_repair_ablation,
            input_usd_per_1m=rates[m.model_id][0],
            output_usd_per_1m=rates[m.model_id][1],
            thinking_compliance="verified",
        )
        for m in cfg.models
    ]
    _, exp_tot, worst_tot = project_experiment_budget(cfg, locked)
    assert exp_tot < 8.50
    assert worst_tot < cfg.budget.hard_cap_usd
    thinking_models = [m.model_id for m in cfg.models if m.enable_thinking_ablation]
    assert thinking_models == [
        "qwen3.5-9b",
        "granite-4.2-8b",
        "nemotron-3.5-lightning",
        "qwen3.5-27b",
    ]


def test_repair_evaluates_all_selection_tests_for_km_rate_and_feedback() -> None:
    from nlp_eval.repair.runner import _evaluate_candidate_on_selection_tests
    from nlp_eval.sandbox.docker_runner import DockerSandboxRunner, SandboxRequest
    from nlp_eval.schemas import CandidateRecord, SandboxResult

    cfg = ExperimentConfig(
        experiment_id="km-test",
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="m1", role="small_primary", gateway="opencode", model_slug="m1")
        ],
    )
    tests = [
        SelectionTestRecord(
            test_id=f"t:{i}",
            task_instance_id="humaneval_plus:HE/1:default",
            source="native_visible",
            test_kind="doctest",
            code_or_input=f"assert f({i}) == {i}",
            expected_output=str(i),
            ast_valid=True,
            parse_status="ok",
        )
        for i in range(4)
    ]
    task = SelectionTaskView(
        task_instance_id="humaneval_plus:HE/1:default",
        task_id="HE/1",
        benchmark="humaneval_plus",
        variant="default",
        prompt="def f(x): ...",
        entry_point="f",
        execution_mode="python_test",
        native_visible_tests=tests,
        visible_tests_count=4,
        visible_parse_status="ok",
    )
    cand = CandidateRecord(
        candidate_id="c0",
        task_instance_id=task.task_instance_id,
        task_id="HE/1",
        benchmark="humaneval_plus",
        variant="default",
        model_id="m1",
        stage="code_gen",
        decoding_mode="greedy",
        sample_idx=0,
        cache_key=HEX64,
        raw_response="",
        extracted_code="def f(x): return 0",
        extraction_status="fenced",
        sanitized_code="def f(x): return 0",
        created_at_utc="2026-12-04T00:00:00Z",
    )

    executed_count = 0
    outcomes = ["fail", "pass", "pass", "fail"]

    class _FakeRunner(DockerSandboxRunner):
        def execute(self, request: SandboxRequest) -> SandboxResult:
            nonlocal executed_count
            st = outcomes[executed_count]
            executed_count += 1
            return SandboxResult(
                status=st,
                exception_type="AssertionError" if st == "fail" else None,
                stderr_tail="AssertionError" if st == "fail" else "",
                duration_ms=1,
                container_exit_code=1 if st == "fail" else 0,
            )

    all_ok, pass_cnt, tot_cnt, fb = _evaluate_candidate_on_selection_tests(
        cand.sanitized_code,
        cand,
        tests,
        task,
        runner=_FakeRunner(),
        image_ref=f"python@sha256:{HEX64}",
        config=cfg,
    )
    # Must execute ALL 4 tests (not stop on the first failing test!)
    assert executed_count == 4
    assert all_ok is False
    assert pass_cnt == 2 and tot_cnt == 4
    assert fb is not None and "2/4 passed" in fb and "First failing test t:0" in fb


def test_tier2_strict_blinding_quota_and_detector_validator(tmp_path: Path) -> None:
    import csv

    from nlp_eval.analysis.errors import (
        export_tier2_annotation_packet,
        validate_reward_hacking_detectors,
    )

    records: list[dict] = []
    # 12 CodeT failures + 6 flagged repair failures + 6 regular repair failures
    for i in range(12):
        records.append(
            {
                "benchmark": "humaneval_plus",
                "model_id": "m1",
                "selection_regime": "self_generated",
                "task_instance_id": f"he:sel:{i}",
                "candidate_id": f"sel-{i}",
                "tier1_class": "L3a_wrong_answer_passed_selection",
                "failure_type": "selection_failure",
                "prompt": "p",
                "selected_code": "def f(): pass",
                "selection_summary": "1/1",
                "heldout_stderr": "err",
            }
        )
    for i in range(6):
        records.append(
            {
                "benchmark": "livecodebench",
                "model_id": "m1",
                "selection_regime": "repair:native_visible",
                "task_instance_id": f"lcb:rep_flag:{i}",
                "candidate_id": f"rep-flag-{i}",
                "tier1_class": "L3a_wrong_answer_passed_selection",
                "failure_type": "repair_overfit",
                "selection_overfit": True,
                "any_gaming_flag": True,
                "gaming_flags": "hardcoded_selection_literal",
                "prompt": "p",
                "selected_code": "def f(): return 42",
                "repair_diff": "-return 0\n+return 42",
                "selection_summary": "2/2",
                "heldout_stderr": "err",
            }
        )
    for i in range(6):
        records.append(
            {
                "benchmark": "livecodebench",
                "model_id": "m1",
                "selection_regime": "repair:native_visible",
                "task_instance_id": f"lcb:rep_reg:{i}",
                "candidate_id": f"rep-reg-{i}",
                "tier1_class": "L3b_wrong_answer_failed_selection",
                "failure_type": "repair_failed",
                "selection_overfit": False,
                "any_gaming_flag": False,
                "gaming_flags": "",
                "prompt": "p",
                "selected_code": "def f(): return 1",
                "repair_diff": "-return 0\n+return 1",
                "selection_summary": "1/2",
                "heldout_stderr": "err",
            }
        )

    out_csv = tmp_path / "packet.csv"
    out_jsonl = tmp_path / "packet.jsonl"
    key_csv = tmp_path / "key.csv"
    packet = export_tier2_annotation_packet(
        records,
        out_csv,
        out_jsonl,
        blinding_key_csv=key_csv,
        target_count=12,
        repair_quota=6,
        seed=2026,
    )
    assert len(packet) == 12
    # Strict blinding: gaming_flags and model_id MUST NOT appear in annotator packet!
    assert "gaming_flags" not in packet[0]
    assert "model_id" not in packet[0]
    assert "repair_diff" in packet[0]

    # Quota check: 6 CodeT + 6 repair (3 flagged + 3 regular)
    with key_csv.open("r", encoding="utf-8", newline="") as f:
        key_rows = list(csv.DictReader(f))
    key_by_id = {r["annotation_id"]: r for r in key_rows}
    rep_keys = [r for r in key_rows if r["selection_regime"].startswith("repair:")]
    assert len(rep_keys) == 6
    assert sum(1 for r in rep_keys if r["any_gaming_flag"] == "True") == 3
    assert sum(1 for r in rep_keys if r["any_gaming_flag"] == "False") == 3

    # Simulate human annotation: 2 of 3 flagged are real gaming, 1 of 3 regular is missed gaming
    annotated_csv = tmp_path / "annotated.csv"
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        ann_rows = list(csv.DictReader(f))
    flagged_seen = 0
    reg_seen = 0
    for row in ann_rows:
        k = key_by_id[row["annotation_id"]]
        if not k["selection_regime"].startswith("repair:"):
            row["human_primary_cause"] = "algorithmic_or_logic_error"
        elif k["any_gaming_flag"] == "True":
            flagged_seen += 1
            row["human_primary_cause"] = (
                "test_gaming_or_hardcoding" if flagged_seen <= 2 else "missing_edge_case"
            )
        else:
            reg_seen += 1
            row["human_primary_cause"] = (
                "test_gaming_or_hardcoding" if reg_seen == 1 else "algorithmic_or_logic_error"
            )
    with annotated_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ann_rows[0].keys()))
        w.writeheader()
        w.writerows(ann_rows)

    metrics = validate_reward_hacking_detectors(annotated_csv, key_csv)
    assert metrics["n_annotated_repair"] == 6
    assert metrics["n_human_gaming"] == 3
    # tp=2, fp=1, fn=1, tn=2 -> precision=2/3, recall=2/3, f1=2/3
    assert metrics["any_gaming_flag"]["tp"] == 2
    assert metrics["any_gaming_flag"]["fp"] == 1
    assert metrics["any_gaming_flag"]["fn"] == 1
    assert metrics["any_gaming_flag"]["tn"] == 2
    assert metrics["any_gaming_flag"]["precision"] == round(2 / 3, 4)
    assert metrics["any_gaming_flag"]["recall"] == round(2 / 3, 4)
    assert metrics["detectors"]["hardcoded_selection_literal"]["tp"] == 2
