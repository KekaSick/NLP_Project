"""Pinned live dataset downloader for HumanEval+, BigCodeBench-Hard, and LiveCodeBench.

Downloads official benchmark artifacts directly from pinned GitHub releases and
HuggingFace commits into a local cache directory (no remote dataset scripts or
arbitrary code execution). Consumed exclusively by `datasets/prepare.py`.
"""

import gzip
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

HUMANEVAL_PLUS_RELEASE_TAG = "v0.1.10"
HUMANEVAL_PLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/"
    f"{HUMANEVAL_PLUS_RELEASE_TAG}/HumanEvalPlus.jsonl.gz"
)

BIGCODEBENCH_HARD_REVISION = "298d2cc7b96612e15e47313c3603ee124cee0c1f"
BIGCODEBENCH_HARD_VERSION = "v0.1.4"
BIGCODEBENCH_HARD_URL = (
    "https://huggingface.co/datasets/bigcode/bigcodebench-hard/resolve/"
    f"{BIGCODEBENCH_HARD_REVISION}/data/{BIGCODEBENCH_HARD_VERSION}-00000-of-00001.parquet"
)

LIVECODEBENCH_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LIVECODEBENCH_BASE_URL = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/"
    f"{LIVECODEBENCH_REVISION}"
)

# Ordered newest-first so newest-contest_date stratification only streams the newest
# shards required to fill all difficulty buckets instead of downloading ~4.5 GB.
LIVECODEBENCH_RELEASE_SHARDS_NEWEST_FIRST: dict[str, tuple[str, ...]] = {
    "release_v1": ("test.jsonl",),
    "release_v2": ("test2.jsonl", "test.jsonl"),
    "release_v3": ("test3.jsonl", "test2.jsonl", "test.jsonl"),
    "release_v4": ("test4.jsonl", "test3.jsonl", "test2.jsonl", "test.jsonl"),
    "release_v5": ("test5.jsonl", "test4.jsonl", "test3.jsonl", "test2.jsonl", "test.jsonl"),
    "release_v6": (
        "test6.jsonl",
        "test5.jsonl",
        "test4.jsonl",
        "test3.jsonl",
        "test2.jsonl",
        "test.jsonl",
    ),
    "release_latest": (
        "test6.jsonl",
        "test5.jsonl",
        "test4.jsonl",
        "test3.jsonl",
        "test2.jsonl",
        "test.jsonl",
    ),
}


def _download_cached(
    url: str,
    dest_path: Path,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 180.0,
) -> Path:
    """Stream-download a remote artifact atomically if not already cached locally."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        with http.stream("GET", url, follow_redirects=True) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        os.replace(tmp_path, dest_path)
        return dest_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if owns_client:
            http.close()


def fetch_humaneval_plus_live(
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Download and parse pinned EvalPlus HumanEvalPlus.jsonl.gz."""
    dest = cache_dir / "humaneval_plus" / f"HumanEvalPlus-{HUMANEVAL_PLUS_RELEASE_TAG}.jsonl.gz"
    _download_cached(HUMANEVAL_PLUS_URL, dest, client=client)
    raw_bytes = gzip.decompress(dest.read_bytes())
    rows = [
        json.loads(line)
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    return rows, HUMANEVAL_PLUS_RELEASE_TAG


def fetch_bigcodebench_hard_live(
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Download and parse pinned BigCodeBench-Hard Parquet."""
    dest = (
        cache_dir
        / "bigcodebench_hard"
        / f"bigcodebench-hard-{BIGCODEBENCH_HARD_VERSION}.parquet"
    )
    _download_cached(BIGCODEBENCH_HARD_URL, dest, client=client)
    rows: list[dict[str, Any]] = pq.read_table(dest).to_pylist()
    revision_tag = f"{BIGCODEBENCH_HARD_VERSION}@{BIGCODEBENCH_HARD_REVISION[:12]}"
    return rows, revision_tag


def fetch_livecodebench_live(
    cache_dir: Path,
    *,
    release: str = "release_v6",
    per_difficulty: int = 50,
    difficulty_counts: dict[str, int] | None = None,
    exclude_task_ids: set[str] | None = None,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Download newest-first LiveCodeBench shards until every difficulty bucket is satisfied."""
    shards = LIVECODEBENCH_RELEASE_SHARDS_NEWEST_FIRST.get(release)
    if shards is None:
        supported = ", ".join(sorted(LIVECODEBENCH_RELEASE_SHARDS_NEWEST_FIRST))
        raise ValueError(f"Unsupported LiveCodeBench release {release!r}; supported: {supported}")

    excluded = exclude_task_ids or set()
    needed = {
        d: (int(difficulty_counts[d]) if difficulty_counts is not None else per_difficulty)
        for d in ("easy", "medium", "hard")
    }
    rows_by_qid: dict[str, dict[str, Any]] = {}
    diff_counts: Counter[str] = Counter()

    for shard_name in shards:
        dest = cache_dir / "livecodebench" / shard_name
        _download_cached(f"{LIVECODEBENCH_BASE_URL}/{shard_name}", dest, client=client)
        with dest.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                qid = str(row["question_id"])
                if qid not in rows_by_qid:
                    rows_by_qid[qid] = row
                    if qid not in excluded:
                        diff_counts[str(row.get("difficulty", "")).lower()] += 1
        if all(diff_counts[d] >= needed[d] for d in ("easy", "medium", "hard")):
            break

    revision_tag = f"{release}@{LIVECODEBENCH_REVISION[:12]}"
    return list(rows_by_qid.values()), revision_tag
