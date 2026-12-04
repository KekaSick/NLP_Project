"""Leakage-prevention, parsing, stratification, and CLI tests for Ticket #5."""

import ast
import base64
import json
import pickle
import zlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nlp_eval.cli import app
from nlp_eval.datasets import (
    SelectionTaskView,
    SelectionTestAdapter,
    parse_bigcodebench_libs,
)
from nlp_eval.datasets.heldout import HeldOutTaskRecord, decode_livecodebench_private_tests
from nlp_eval.schemas import DatasetsLock
from nlp_eval.storage import read_json, read_jsonl

FORBIDDEN_SELECTION_TOKENS = (
    "heldout",
    "get_evaluation_sample",
    "private_test_cases",
    "plus_input",
    "base_input",
)


def _encode_lcb_private(cases: list[dict[str, str]]) -> str:
    payload = json.dumps(cases)
    pickled = pickle.dumps(payload)
    compressed = zlib.compress(pickled)
    return base64.b64encode(compressed).decode("utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_static_ast_and_source_isolation_of_selection_module() -> None:
    sel_file = Path("src/nlp_eval/datasets/selection.py")
    source = sel_file.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "heldout" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "heldout" not in (node.module or "")
        elif isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_SELECTION_TOKENS
        elif isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_SELECTION_TOKENS

    for token in FORBIDDEN_SELECTION_TOKENS:
        assert token not in source, f"Forbidden held-out reference {token!r} found in selection.py"


def test_bigcodebench_libs_parses_python_literal_and_rejects_malformed() -> None:
    assert parse_bigcodebench_libs("['subprocess', 'ftplib', 'os']") == [
        "subprocess",
        "ftplib",
        "os",
    ]
    assert parse_bigcodebench_libs(["numpy", "pandas"]) == ["numpy", "pandas"]

    for bad in ("{'a': 1}", "[1, 2, 3]", "not valid python", 42):
        with pytest.raises(ValueError):
            parse_bigcodebench_libs(bad)


def test_paired_bigcodebench_stratification_and_zero_heldout_leakage() -> None:
    secret_sentinel = "SECRET_HELDOUT_ASSERTION_9999"
    raw_bcb = [
        {
            "task_id": f"BigCodeBench/{i}",
            "entry_point": "task_func",
            "libs": f"['{['numpy', 'pandas', 'scipy', 'matplotlib'][i % 4]}', 'os']",
            "instruct_prompt": f"Write task_func_{i} to double x.",
            "complete_prompt": (
                "def task_func(x):\n"
                '    """Double x.\n\n'
                "    >>> task_func(2)\n"
                "    4\n"
                '    """\n'
            ),
            "code_prompt": "def task_func(x):\n",
            "test": f"assert {secret_sentinel!r}",
        }
        for i in range(10)
    ]

    adapter = SelectionTestAdapter()
    views_a = adapter.build_bigcodebench_hard_paired(raw_bcb, paired_count=6, seed=2026)
    views_b = adapter.build_bigcodebench_hard_paired(raw_bcb, paired_count=6, seed=2026)

    assert views_a == views_b
    assert len(views_a) == 12
    instruct_ids = {v.task_id for v in views_a if v.variant == "instruct"}
    complete_ids = {v.task_id for v in views_a if v.variant == "complete"}
    assert instruct_ids == complete_ids
    assert len(instruct_ids) == 6

    for view in views_a:
        serialized = view.model_dump_json()
        assert secret_sentinel not in serialized
        if view.variant == "instruct":
            assert view.visible_tests_count == 0
            assert view.visible_parse_status == "empty"
        else:
            assert view.visible_tests_count == 1
            assert view.visible_parse_status == "ok"


def test_livecodebench_stratification_modes_and_private_decoding() -> None:
    secret_private_output = "PRIVATE_SECRET_OUT_777"
    encoded_private = _encode_lcb_private([{"input": "99", "output": secret_private_output}])

    raw_lcb = []
    for diff in ("easy", "medium", "hard"):
        for idx in range(4):
            is_functional = idx % 2 == 0
            raw_lcb.append(
                {
                    "question_id": f"{diff}_{idx}",
                    "contest_date": f"2025-0{idx + 1}-01",
                    "platform": "leetcode" if is_functional else "codeforces",
                    "difficulty": diff,
                    "question_content": f"Solve {diff} task {idx}",
                    "starter_code": "class Solution:\n    def solve(self, x):\n"
                    if is_functional
                    else "",
                    "metadata": json.dumps({"func_name": "solve"}) if is_functional else "{}",
                    "public_test_cases": json.dumps([{"input": "1", "output": "2"}]),
                    "private_test_cases": encoded_private,
                }
            )

    adapter = SelectionTestAdapter()
    views = adapter.build_livecodebench(raw_lcb, per_difficulty=2, seed=2026)

    assert len(views) == 6
    # Should prioritize newest contest_dates (2025-04-01 and 2025-03-01)
    assert all(v.contest_date in ("2025-04-01", "2025-03-01") for v in views)
    modes = {v.execution_mode for v in views}
    assert modes == {"python_test", "stdin_stdout"}
    for v in views:
        assert secret_private_output not in v.model_dump_json()
        assert v.visible_tests_count == 1

    # Verify isolated private decoder in heldout.py
    decoded = decode_livecodebench_private_tests(encoded_private)
    assert decoded == [{"input": "99", "output": secret_private_output}]


def test_prepare_datasets_cli_writes_isolated_manifests_and_enforces_token_cap(
    tmp_path: Path,
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    he_secret = "HE_SECRET_PLUS_999"
    bcb_secret = "BCB_SECRET_UNITTEST_888"
    lcb_secret = "LCB_SECRET_PRIVATE_777"

    _write_jsonl(
        fixtures / "humaneval_plus.jsonl",
        [
            {
                "task_id": "HumanEval/0",
                "entry_point": "double",
                "prompt": 'def double(x):\n    """\n    >>> double(2)\n    4\n    """\n',
                "base_input": [[2]],
                "plus_input": [[he_secret]],
                "canonical_solution": "    return x * 2\n",
            }
        ],
    )
    _write_jsonl(
        fixtures / "bigcodebench_hard.jsonl",
        [
            {
                "task_id": "BigCodeBench/1",
                "entry_point": "task_func",
                "libs": "['subprocess', 'os']",
                "instruct_prompt": "Return x + 1.",
                "complete_prompt": (
                    'def task_func(x):\n    """\n    >>> task_func(1)\n    2\n    """\n'
                ),
                "code_prompt": "def task_func(x):\n",
                "test": f"assert {bcb_secret!r}",
            }
        ],
    )
    _write_jsonl(
        fixtures / "livecodebench.jsonl",
        [
            {
                "question_id": f"{diff}_0",
                "contest_date": "2025-04-01",
                "platform": "codeforces",
                "difficulty": diff,
                "question_content": f"Print input doubled ({diff}).",
                "starter_code": "",
                "metadata": "{}",
                "public_test_cases": json.dumps([{"input": "3\n", "output": "6\n"}]),
                "private_test_cases": _encode_lcb_private(
                    [{"input": "10\n", "output": lcb_secret}]
                ),
            }
            for diff in ("easy", "medium", "hard")
        ],
    )

    runs_dir = tmp_path / "runs"
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        f"""
experiment_id: exp-data-test
runs_dir: {runs_dir.as_posix()}
seed: 2026
benchmarks:
  humaneval_plus_count: 1
  bigcodebench_hard_paired_tasks: 1
  livecodebench_per_difficulty: 1
gateways:
  opencode:
    kind: opencode
    base_url: http://127.0.0.1:9/v1
    api_key_env: OC_KEY
models:
  - model_id: m1
    role: small_primary
    gateway: opencode
    model_slug: opencode/m1
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["prepare-datasets", "--config", str(cfg_path), "--fixtures-dir", str(fixtures)],
    )
    assert res.exit_code == 0, res.output

    run_dir = runs_dir / "exp-data-test"
    lock = read_json(run_dir / "datasets.lock.json", DatasetsLock)
    sel_views = read_jsonl(run_dir / "selection_tasks.jsonl", SelectionTaskView)
    held_records = read_jsonl(run_dir / "heldout_tasks.jsonl", HeldOutTaskRecord)

    assert len(lock.benchmarks) == 3
    assert len(sel_views) == 6  # 1 HE+ + 2 BCB paired + 3 LCB
    assert len(held_records) == 6

    sel_text = (run_dir / "selection_tasks.jsonl").read_text(encoding="utf-8")
    for secret in (he_secret, bcb_secret, lcb_secret):
        assert secret not in sel_text
    held_text = (run_dir / "heldout_tasks.jsonl").read_text(encoding="utf-8")
    for secret in (he_secret, bcb_secret, lcb_secret):
        assert secret in held_text

    # Oversized prompt triggers fail-fast input-token cap violation
    tight_cfg = tmp_path / "tight_cap.yaml"
    tight_cfg.write_text(
        cfg_path.read_text(encoding="utf-8") + "\nbudget:\n  max_input_tokens_code_gen: 5\n",
        encoding="utf-8",
    )
    res_fail = runner.invoke(
        app,
        ["prepare-datasets", "--config", str(tight_cfg), "--fixtures-dir", str(fixtures)],
    )
    assert res_fail.exit_code != 0
    assert "exceed max_input_tokens_code_gen" in res_fail.output


def test_prepare_datasets_live_downloads_caches_and_stops_at_newest_shards(
    tmp_path: Path,
) -> None:
    import gzip
    import io

    import httpx
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nlp_eval.config import BenchmarksConfig, ExperimentConfig, GatewayConfig, ModelSpec
    from nlp_eval.datasets.prepare import prepare_datasets_live

    he_payload = gzip.compress(
        (
            json.dumps(
                {
                    "task_id": "HumanEval/0",
                    "entry_point": "inc",
                    "prompt": 'def inc(x):\n    """\n    >>> inc(1)\n    2\n    """\n',
                    "base_input": [[1]],
                    "plus_input": [[2]],
                    "canonical_solution": "    return x + 1\n",
                    "atol": 1e-4,
                }
            )
            + "\n"
        ).encode("utf-8")
    )
    bcb_buf = io.BytesIO()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "task_id": "BigCodeBench/1",
                    "entry_point": "task_func",
                    "libs": "['os']",
                    "instruct_prompt": "Return x.",
                    "complete_prompt": (
                        'def task_func(x):\n    """\n    >>> task_func(1)\n    1\n    """\n'
                    ),
                    "code_prompt": "def task_func(x):\n",
                    "test": (
                        "import unittest\nclass T(unittest.TestCase):\n"
                        "    def test_1(self):\n        self.assertEqual(task_func(1), 1)\n"
                    ),
                }
            ]
        ),
        bcb_buf,
    )
    bcb_payload = bcb_buf.getvalue()

    # test6.jsonl has 1 medium + 1 hard, test5.jsonl supplies the missing easy;
    # test4 must never be fetched.
    lcb_test6 = "\n".join(
        json.dumps(
            {
                "question_id": f"{d}_v6",
                "contest_date": "2025-04-01",
                "platform": "atcoder",
                "difficulty": d,
                "question_content": f"Solve {d}.",
                "starter_code": "",
                "metadata": "{}",
                "public_test_cases": json.dumps([{"input": "1\n", "output": "1\n"}]),
                "private_test_cases": _encode_lcb_private([{"input": "2\n", "output": "2\n"}]),
            }
        )
        for d in ("medium", "hard")
    ).encode("utf-8")
    lcb_test5 = json.dumps(
        {
            "question_id": "easy_v5",
            "contest_date": "2024-12-01",
            "platform": "leetcode",
            "difficulty": "easy",
            "question_content": "Solve easy.",
            "starter_code": "",
            "metadata": "{}",
            "public_test_cases": json.dumps([{"input": "1\n", "output": "1\n"}]),
            "private_test_cases": _encode_lcb_private([{"input": "2\n", "output": "2\n"}]),
        }
    ).encode("utf-8")

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if url.endswith("HumanEvalPlus.jsonl.gz"):
            return httpx.Response(200, content=he_payload)
        if url.endswith(".parquet"):
            return httpx.Response(200, content=bcb_payload)
        if url.endswith("/test6.jsonl"):
            return httpx.Response(200, content=lcb_test6)
        if url.endswith("/test5.jsonl"):
            return httpx.Response(200, content=lcb_test5)
        return httpx.Response(404)

    cfg = ExperimentConfig(
        experiment_id="live-fetch-test",
        runs_dir=tmp_path / "runs",
        benchmarks=BenchmarksConfig(
            humaneval_plus_count=1,
            bigcodebench_hard_paired_tasks=1,
            livecodebench_per_difficulty=1,
            livecodebench_release="release_v6",
        ),
        gateways={
            "opencode": GatewayConfig(
                kind="opencode", base_url="http://127.0.0.1:9/v1", api_key_env="K"
            )
        },
        models=[
            ModelSpec(model_id="m1", role="small_primary", gateway="opencode", model_slug="m1")
        ],
    )
    cache_dir = tmp_path / "data_cache"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep1 = prepare_datasets_live(cfg, cache_dir=cache_dir, http_client=client)
        assert rep1.total_task_instances == 6
        assert any(u.endswith("/test6.jsonl") for u in requested_urls)
        assert any(u.endswith("/test5.jsonl") for u in requested_urls)
        assert not any(u.endswith("/test4.jsonl") for u in requested_urls)

        held = read_jsonl(rep1.heldout_manifest_path, HeldOutTaskRecord)
        he_rec = [r for r in held if r.benchmark == "humaneval_plus"][0]
        assert he_rec.humaneval_atol == 1e-4

        # Second call hits local cache completely (0 additional HTTP requests)
        requested_urls.clear()
        rep2 = prepare_datasets_live(cfg, cache_dir=cache_dir, http_client=client)
        assert requested_urls == []
        assert rep2.datasets_lock.benchmarks[0].manifest_sha256 == (
            rep1.datasets_lock.benchmarks[0].manifest_sha256
        )
