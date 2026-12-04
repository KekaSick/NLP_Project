"""Strictly isolated held-out dataset loader (HeldOutDatasetLoader).

ADR-0002 INVARIANT: Consumed EXCLUSIVELY by `prepare-datasets` (for separate
held-out materialization) and `evaluate-heldout`. Never imported by candidate
generation, selection policies, or iterative repair.
"""

import base64
import json
import pickle
import zlib
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from nlp_eval.schemas import SCHEMA_VERSION, BenchmarkName, StrictModel


class HeldOutTaskRecord(StrictModel):
    """Held-out Final Evaluation Tests record stored separately from SelectionTaskView."""

    schema_version: str = SCHEMA_VERSION
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    benchmark: BenchmarkName
    variant: str = Field(min_length=1)
    entry_point: str | None = None
    starter_code: str = ""
    execution_mode: Literal["python_test", "stdin_stdout"]
    humaneval_base_input: list[Any] | None = None
    humaneval_plus_input: list[Any] | None = None
    humaneval_canonical_solution: str | None = None
    humaneval_atol: float = 0.0
    bigcodebench_unittest: str | None = None
    livecodebench_private_tests: list[dict[str, Any]] | None = None


def decode_livecodebench_private_tests(encoded: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench private_test_cases (plain JSON or base64->zlib->pickle->JSON)."""
    if isinstance(encoded, list):
        return list(encoded)
    if not isinstance(encoded, str) or not encoded.strip():
        return []
    stripped = encoded.strip()
    if stripped.startswith("["):
        return list(json.loads(stripped))
    raw_bytes = base64.b64decode(stripped.encode("utf-8"))
    decompressed = zlib.decompress(raw_bytes)
    unpickled = pickle.loads(decompressed)  # noqa: S301 - pinned official benchmark payload only
    if isinstance(unpickled, str):
        return list(json.loads(unpickled))
    if isinstance(unpickled, list):
        return list(unpickled)
    raise ValueError(f"Unexpected decoded LiveCodeBench private tests type: {type(unpickled)}")


class HeldOutDatasetLoader:
    """Materializes held-out Final Evaluation Tests aligned to frozen Task Instance IDs."""

    def build_humaneval_plus(
        self,
        raw_rows: Sequence[dict[str, Any]],
        selected_task_ids: set[str],
    ) -> list[HeldOutTaskRecord]:
        records: list[HeldOutTaskRecord] = []
        for row in sorted(raw_rows, key=lambda r: str(r["task_id"])):
            tid = str(row["task_id"])
            if tid not in selected_task_ids:
                continue
            records.append(
                HeldOutTaskRecord(
                    task_instance_id=f"humaneval_plus:{tid}:default",
                    task_id=tid,
                    benchmark="humaneval_plus",
                    variant="default",
                    entry_point=str(row["entry_point"]),
                    starter_code=str(row["prompt"]),
                    execution_mode="python_test",
                    humaneval_base_input=list(row.get("base_input", [])),
                    humaneval_plus_input=list(row.get("plus_input", [])),
                    humaneval_canonical_solution=row.get("canonical_solution"),
                    humaneval_atol=float(row.get("atol", 0.0) or 0.0),
                )
            )
        return records

    def build_bigcodebench_hard_paired(
        self,
        raw_rows: Sequence[dict[str, Any]],
        selected_task_ids: set[str],
        *,
        variants: Sequence[Literal["instruct", "complete"]] = ("instruct", "complete"),
    ) -> list[HeldOutTaskRecord]:
        records: list[HeldOutTaskRecord] = []
        for row in sorted(raw_rows, key=lambda r: str(r["task_id"])):
            tid = str(row["task_id"])
            if tid not in selected_task_ids:
                continue
            entry_point = str(row.get("entry_point", "task_func"))
            test_code = str(row["test"])
            for variant in variants:
                records.append(
                    HeldOutTaskRecord(
                        task_instance_id=f"bigcodebench_hard:{tid}:{variant}",
                        task_id=tid,
                        benchmark="bigcodebench_hard",
                        variant=variant,
                        entry_point=entry_point,
                        starter_code=str(
                            row.get("code_prompt", "")
                            if variant == "instruct"
                            else row.get("complete_prompt", "")
                        ),
                        execution_mode="python_test",
                        bigcodebench_unittest=test_code,
                    )
                )
        return records

    def build_livecodebench(
        self,
        raw_rows: Sequence[dict[str, Any]],
        selected_task_ids: set[str],
    ) -> list[HeldOutTaskRecord]:
        records: list[HeldOutTaskRecord] = []
        for row in sorted(raw_rows, key=lambda r: str(r["question_id"])):
            qid = str(row["question_id"])
            if qid not in selected_task_ids:
                continue
            starter = str(row.get("starter_code") or "")
            exec_mode: Literal["python_test", "stdin_stdout"] = (
                "python_test" if starter.strip() else "stdin_stdout"
            )
            meta_raw = row.get("metadata") or row.get("meta_data") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw.strip() else (
                meta_raw if isinstance(meta_raw, dict) else {}
            )
            entry_point = str(meta["func_name"]) if "func_name" in meta else None
            records.append(
                HeldOutTaskRecord(
                    task_instance_id=f"livecodebench:{qid}:default",
                    task_id=qid,
                    benchmark="livecodebench",
                    variant="default",
                    entry_point=entry_point,
                    starter_code=starter,
                    execution_mode=exec_mode,
                    livecodebench_private_tests=decode_livecodebench_private_tests(
                        row.get("private_test_cases", "[]")
                    ),
                )
            )
        return records
