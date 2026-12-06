"""Tests for Ticket #10: metrics, cluster bootstrap, Tier-1/Tier-2 errors, and $0 E2E dry-run."""

import base64
import json
import pickle
import subprocess
import sys
import threading
import zlib
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nlp_eval.analysis import (
    analytical_oracle_pass_at_k,
    analytical_tieset_accuracy,
    classify_tier1_error,
    cluster_bootstrap_ci,
    cohens_kappa,
    dual_denominator_accuracy,
    repair_accuracy_at_budgets,
    run_analysis,
    subset_failure_decomposition,
    tier2_llm_classifier_allowed,
)
from nlp_eval.config import BenchmarksConfig, ExperimentConfig, GatewayConfig, ModelSpec
from nlp_eval.datasets.prepare import prepare_datasets_from_fixtures
from nlp_eval.evaluation import run_heldout_evaluation
from nlp_eval.gateways.preflight import run_preflight
from nlp_eval.generation import run_generate, run_generate_tests
from nlp_eval.repair import run_repair
from nlp_eval.sandbox.docker_runner import CONTAINER_BOOTSTRAP_SCRIPT, DockerSandboxRunner
from nlp_eval.schemas import (
    CandidateRecord,
    HeldOutResultRecord,
    RepairCheckpoint,
    RepairTrajectoryRecord,
    SandboxResult,
    SelectionDecisionRecord,
)
from nlp_eval.selection import (
    run_offline_selection,
    run_offline_selection_streaming,
    run_selection_matrix,
)
from nlp_eval.storage import read_jsonl

HEX64 = "a" * 64
IMG_PIN = f"python@sha256:{HEX64}"
NOW = datetime(2026, 12, 4, 18, 0, 0, tzinfo=UTC)


def test_analytical_oracle_tieset_repair_carryforward_and_dual_denominators() -> None:
    # Exact analytical pass@k: n=16, c=1, k=2 -> 1 - C(15,2)/C(16,2) = 1 - 105/120 = 0.125
    assert analytical_oracle_pass_at_k(16, 1, 2) == pytest.approx(0.125)
    assert analytical_oracle_pass_at_k(16, 0, 4) == 0.0
    assert analytical_oracle_pass_at_k(16, 15, 2) == 1.0

    # Exact c/t tie-set accuracy
    passed = {"c0": True, "c1": False, "c2": True, "c3": False}
    assert analytical_tieset_accuracy(["c0", "c1", "c2", "c3"], passed) == pytest.approx(0.5)

    # Repair carry-forward across budgets 1..5
    traj_early = RepairTrajectoryRecord(
        trajectory_id="tr0",
        task_instance_id="t0",
        task_id="t0",
        model_id="m",
        selection_regime="native_visible",
        stopped_early=True,
        stop_turn=1,
        checkpoints=[
            RepairCheckpoint(
                turn=0, candidate_id="c0", code="", cache_key=HEX64, selection_passed=False
            ),
            RepairCheckpoint(
                turn=1, candidate_id="c1", code="", cache_key=HEX64, selection_passed=True
            ),
        ],
    )
    traj_late = RepairTrajectoryRecord(
        trajectory_id="tr1",
        task_instance_id="t1",
        task_id="t1",
        model_id="m",
        selection_regime="native_visible",
        stopped_early=False,
        stop_turn=3,
        checkpoints=[
            RepairCheckpoint(
                turn=i, candidate_id=f"d{i}", code="", cache_key=HEX64, selection_passed=False
            )
            for i in range(4)
        ],
    )
    cp_pass = {
        "tr0::turn0": False,
        "tr0::turn1": True,
        "tr1::turn0": False,
        "tr1::turn1": False,
        "tr1::turn2": False,
        "tr1::turn3": True,
    }
    by_b = repair_accuracy_at_budgets([traj_early, traj_late], cp_pass, budgets=(1, 2, 3, 4, 5))
    assert by_b == {1: 0.0, 2: 0.5, 3: 0.5, 4: 1.0, 5: 1.0}

    # Dual denominator metrics
    dual = dual_denominator_accuracy([(True, 1.0), (True, 0.0), (False, 0.0), (False, 1.0)])
    assert dual.full_accuracy == pytest.approx(0.5)
    assert dual.applicable_accuracy == pytest.approx(0.5)
    assert dual.coverage == pytest.approx(0.5)


def test_cluster_bootstrap_preserves_paired_bigcodebench_task_ids() -> None:
    # Every paired task has Instruct=0.0 and Complete=1.0 -> every task_id cluster averages 0.5!
    # Under task_id-clustered bootstrap, EVERY single draw has exact mean 0.5 (CI = [0.5, 0.5]).
    # An invalid unclustered bootstrap over 10 flat instances would have wide CI (~[0.2, 0.8])!
    paired_rows = {f"BCB/{i}": [0.0, 1.0] for i in range(5)}
    mean, lo, hi = cluster_bootstrap_ci(paired_rows, b_tasks=500, seed=2026)
    assert mean == pytest.approx(0.5)
    assert lo == pytest.approx(0.5)
    assert hi == pytest.approx(0.5)


def test_subset_failure_decomposition_never_inverts_oracle() -> None:
    pools = {("m", "t0"): ["c0", "c1", "c2", "c3"]}
    passed = {"c0": False, "c1": True, "c2": False, "c3": False}
    decisions = [
        # Subset {0, 2}: oracle=0 -> Generation Miss
        SelectionDecisionRecord(
            task_instance_id="t0",
            task_id="t0",
            model_id="m",
            selection_regime="self_generated",
            policy="codet_sqrt",
            budget_n=2,
            subsample_id=0,
            subsample_indices=[0, 2],
            selected_candidate_id="c0",
            tied_candidate_ids=["c0"],
            selection_applicable=True,
            selected_in_modal_cluster=True,
        ),
        # Subset {0, 1}: oracle=1, selected=c0 (wrong, modal cluster!) -> Selection Failure + CWC
        SelectionDecisionRecord(
            task_instance_id="t0",
            task_id="t0",
            model_id="m",
            selection_regime="self_generated",
            policy="codet_sqrt",
            budget_n=2,
            subsample_id=1,
            subsample_indices=[0, 1],
            selected_candidate_id="c0",
            tied_candidate_ids=["c0"],
            selection_applicable=True,
            selected_in_modal_cluster=True,
        ),
    ]
    decomp = subset_failure_decomposition(decisions, pools, passed)
    assert decomp.selected_accuracy <= decomp.subset_oracle_accuracy
    assert decomp.subset_oracle_accuracy == pytest.approx(0.5)
    assert decomp.generation_miss_rate == pytest.approx(0.5)
    assert decomp.selection_failure_rate == pytest.approx(0.5)
    assert decomp.confident_wrong_consensus_rate == pytest.approx(0.5)


def test_tier1_classifier_all_classes_and_hand_calculated_cohens_kappa() -> None:
    def mk_cand(ext_status: str = "fenced") -> CandidateRecord:
        return CandidateRecord(
            candidate_id="c",
            task_instance_id="t",
            task_id="t",
            benchmark="humaneval_plus",
            variant="default",
            model_id="m",
            stage="code_gen",
            decoding_mode="greedy",
            sample_idx=0,
            cache_key=HEX64,
            raw_response="",
            extracted_code="",
            extraction_status=ext_status,  # type: ignore[arg-type]
            sanitized_code="",
            created_at_utc=NOW,
        )

    def mk_held(passed: bool, status: str, exc: str | None) -> HeldOutResultRecord:
        return HeldOutResultRecord(
            target_kind="candidate",
            target_id="c",
            task_instance_id="t",
            task_id="t",
            benchmark="humaneval_plus",
            model_id="m",
            passed=passed,
            result=SandboxResult(
                status=status,  # type: ignore[arg-type]
                exception_type=exc,
                duration_ms=1,
                container_exit_code=0 if passed else 1,
            ),
            image_digest=IMG_PIN,
        )

    assert classify_tier1_error(mk_cand(), mk_held(True, "pass", None)) == "L0_pass"
    assert classify_tier1_error(mk_cand("syntax_error"), mk_held(False, "fail", "SyntaxError")) == (
        "L1_syntax_or_format"
    )
    assert classify_tier1_error(mk_cand(), mk_held(False, "fail", "ImportError")) == (
        "L2a_import_or_api_error"
    )
    assert classify_tier1_error(mk_cand(), mk_held(False, "fail", "ZeroDivisionError")) == (
        "L2b_runtime_exception"
    )
    assert classify_tier1_error(mk_cand(), mk_held(False, "timeout", "TimeoutError")) == (
        "L2c_timeout_or_resource"
    )
    assert (
        classify_tier1_error(
            mk_cand(), mk_held(False, "fail", "AssertionError"), passed_all_selection_tests=True
        )
        == "L3a_wrong_answer_passed_selection"
    )
    assert (
        classify_tier1_error(
            mk_cand(), mk_held(False, "fail", "WrongAnswer"), passed_all_selection_tests=False
        )
        == "L3b_wrong_answer_failed_selection"
    )
    assert classify_tier1_error(mk_cand(), mk_held(False, "infra_error", "DockerRuntimeError")) == (
        "infra_error"
    )

    # Hand-calculated Cohen's kappa: 2x2 matrix [[40, 5], [5, 50]] (N=100)
    # p_o = 0.90, p_a(A)=0.45, p_b(A)=0.45, p_a(B)=0.55, p_b(B)=0.55
    # p_e = 0.45^2 + 0.55^2 = 0.505 -> kappa = (0.90 - 0.505) / (1 - 0.505) = 0.7979798
    la = ["A"] * 40 + ["A"] * 5 + ["B"] * 5 + ["B"] * 50
    lb = ["A"] * 40 + ["B"] * 5 + ["A"] * 5 + ["B"] * 50
    k = cohens_kappa(la, lb)
    assert k == pytest.approx(0.395 / 0.495, rel=1e-5)
    assert tier2_llm_classifier_allowed(k) is True
    assert tier2_llm_classifier_allowed(0.65) is False


@pytest.fixture()
def fake_e2e_server() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "data": [
                        {
                            "id": "opencode/qwen3-8b",
                            "pricing": {"prompt": "0.00000012", "completion": "0.00000046"},
                        },
                        {
                            "id": "opencode/qwen3-32b",
                            "pricing": {"prompt": "0.00000008", "completion": "0.00000028"},
                        },
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = payload["messages"][-1]["content"]
            if "assert" in user_msg:
                if "task_func" in user_msg:
                    content = "```python\nassert task_func(2) == 4\n```"
                else:
                    content = "```python\nassert double(2) == 4\n```"
            elif "stdin/stdout test cases" in user_msg:
                content = '```json\n[{"input": "3\\n", "output": "6\\n"}]\n```'
            elif "stdin" in user_msg.lower():
                content = "```python\nprint(int(input()) * 2)\n```"
            elif "task_func" in user_msg:
                content = "```python\ndef task_func(x):\n    return x * 2\n```"
            else:
                content = "```python\ndef double(x):\n    return x * 2\n```"

            body = json.dumps(
                {
                    "id": "e2e-req",
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": {
                        "prompt_tokens": 40,
                        "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                        "cost": 0.0,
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
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _encode_private(cases: list[dict[str, str]]) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode("utf-8")


@pytest.mark.asyncio
async def test_end_to_end_zero_dollar_dry_run_all_nine_stages(
    fake_e2e_server: str,
    tmp_path: Path,
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "humaneval_plus.jsonl").write_text(
        json.dumps(
            {
                "task_id": "HumanEval/0",
                "entry_point": "double",
                "prompt": 'def double(x):\n    """\n    >>> double(2)\n    4\n    """\n',
                "base_input": [[2]],
                "plus_input": [[10]],
                "canonical_solution": "    return x * 2\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (fixtures / "bigcodebench_hard.jsonl").write_text(
        json.dumps(
            {
                "task_id": "BigCodeBench/0",
                "entry_point": "task_func",
                "libs": "['math']",
                "instruct_prompt": "Implement task_func(x) returning x * 2.",
                "complete_prompt": (
                    'def task_func(x):\n    """\n    >>> task_func(2)\n    4\n    """\n'
                ),
                "code_prompt": "def task_func(x):\n",
                "test": (
                    "class T(unittest.TestCase):\n"
                    "    def test_ok(self):\n"
                    "        self.assertEqual(task_func(3), 6)\n"
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (fixtures / "livecodebench.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "question_id": f"{diff}_0",
                    "contest_date": "2025-04-01",
                    "platform": "codeforces",
                    "difficulty": diff,
                    "question_content": f"Read int from stdin and print 2*n ({diff}).",
                    "starter_code": "",
                    "metadata": "{}",
                    "public_test_cases": json.dumps([{"input": "3\n", "output": "6\n"}]),
                    "private_test_cases": _encode_private([{"input": "7\n", "output": "14\n"}]),
                }
            )
            for diff in ("easy", "medium", "hard")
        )
        + "\n",
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    cfg = ExperimentConfig(
        experiment_id="e2e-dry-run",
        runs_dir=runs_dir,
        benchmarks=BenchmarksConfig(
            humaneval_plus_count=1,
            bigcodebench_hard_paired_tasks=1,
            livecodebench_per_difficulty=1,
        ),
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url=fake_e2e_server, api_key_env="OC_KEY"
            )
        },
        models=[
            ModelSpec(
                model_id="qwen3-8b",
                role="small_primary",
                gateway="opencode",
                model_slug="opencode/qwen3-8b",
                non_embedding_active_params=6_950_000_000,
                enable_thinking_ablation=True,
            ),
            ModelSpec(
                model_id="qwen3-32b",
                role="large_same_family",
                gateway="opencode",
                model_slug="opencode/qwen3-32b",
                non_embedding_active_params=31_200_000_000,
            ),
        ],
    )

    def _local_sandbox_run(
        cmd: list[str],
        *,
        input: str,  # noqa: A002
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", CONTAINER_BOOTSTRAP_SCRIPT],
            input=input,
            capture_output=capture_output,
            text=text,
            timeout=timeout,
        )

    local_sandbox = DockerSandboxRunner(subprocess_run=_local_sandbox_run)

    # Execute all 9 stages end-to-end at $0.00 spend!
    await run_preflight(cfg)
    prepare_datasets_from_fixtures(cfg, fixtures)
    await run_generate(cfg, subset="full", ablation="main", pool_size=4)
    await run_generate(cfg, subset="full", ablation="thinking", pool_size=4)
    await run_generate_tests(cfg, subset="full", attempts_per_task=2)
    run_selection_matrix(cfg, sandbox_runner=local_sandbox, image_ref=IMG_PIN)
    await run_repair(cfg, max_turns=2, sandbox_runner=local_sandbox, image_ref=IMG_PIN)
    in_mem_decisions = run_offline_selection(cfg, budgets=(1, 2, 4), b_sub=10)
    in_mem_dump = [d.model_dump(mode="json") for d in in_mem_decisions]
    streamed_count = run_offline_selection_streaming(cfg, budgets=(1, 2, 4), b_sub=10)
    assert streamed_count == len(in_mem_decisions)
    streamed_dump = [
        d.model_dump(mode="json")
        for d in read_jsonl(
            runs_dir / cfg.experiment_id / "selection_decisions.jsonl",
            SelectionDecisionRecord,
        )
    ]
    assert streamed_dump == in_mem_dump
    run_heldout_evaluation(cfg, sandbox_runner=local_sandbox, image_ref=IMG_PIN)
    artifacts = run_analysis(cfg, b_tasks=50, tier2_target_count=10)

    assert artifacts.summary_csv.exists() and artifacts.summary_csv.stat().st_size > 0
    assert artifacts.summary_md.exists() and artifacts.summary_md.stat().st_size > 0
    assert artifacts.summary_tex.exists() and artifacts.summary_tex.stat().st_size > 0
    assert artifacts.pareto_csv.exists() and artifacts.pareto_csv.stat().st_size > 0
    assert artifacts.tier1_csv.exists() and artifacts.tier1_csv.stat().st_size > 0
    assert artifacts.reward_hacking_audit_csv.exists()
    assert artifacts.reward_hacking_summary_csv.exists()
    assert artifacts.tier2_csv.exists()
    assert artifacts.tier2_jsonl.exists()
    assert len(artifacts.plot_paths) == 5
    for p in artifacts.plot_paths:
        assert p.exists() and p.stat().st_size > 1000
