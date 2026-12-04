"""Strictly isolated selection-only dataset adapter (SelectionTestAdapter).

ADR-0002 INVARIANT: This module MUST NEVER import final-evaluation modules or
access final evaluation suites or upstream combined evaluation helpers.
"""

import ast
import doctest
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from nlp_eval.schemas import (
    SCHEMA_VERSION,
    BenchmarkName,
    SelectionTestRecord,
    StrictModel,
)

# Markers suggesting a docstring example depends on external files, plots, or nondeterminism.
_NON_EXECUTABLE_DOCTEST_HINTS = (
    "<matplotlib",
    "<Figure",
    "<Axes",
    "at 0x",
    "...",
    "Axes(",
    "AxesSubplot",
)


class SelectionTaskView(StrictModel):
    """Selection-safe view of a Task Instance containing zero held-out fields."""

    schema_version: str = SCHEMA_VERSION
    task_instance_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    benchmark: BenchmarkName
    variant: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    entry_point: str | None = None
    starter_code: str = ""
    execution_mode: Literal["python_test", "stdin_stdout"]
    contest_date: str | None = None
    platform: str | None = None
    difficulty: str | None = None
    libs: list[str] = Field(default_factory=list)
    native_visible_tests: list[SelectionTestRecord] = Field(default_factory=list)
    visible_tests_count: int = Field(ge=0)
    visible_parse_status: Literal["ok", "partial", "empty", "non_executable"]


def estimate_tokens_conservative(text: str) -> int:
    """Conservative upper-bound token estimate (~3 chars/token) for input-cap checks."""
    return math.ceil(len(text) / 3.0) if text else 0


def parse_bigcodebench_libs(raw_libs: Any) -> list[str]:
    """Parse BigCodeBench `libs` Python literal safely via ast.literal_eval + list[str] check."""
    if isinstance(raw_libs, list):
        parsed: Any = raw_libs
    elif isinstance(raw_libs, str):
        try:
            parsed = ast.literal_eval(raw_libs)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid BigCodeBench libs literal: {raw_libs!r}") from exc
    else:
        raise ValueError(
            f"BigCodeBench libs must be a list or literal string, got {type(raw_libs)}"
        )

    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"BigCodeBench libs must evaluate to list[str], got {parsed!r}")
    return list(parsed)


_DOCSTRING_RE = re.compile(r'("""|\'\'\')(.*?)\1', re.DOTALL)


def _extract_docstring_bodies(prompt: str) -> list[str]:
    """Extract docstring bodies so closing quotes do not pollute doctest outputs."""
    matches = [m.group(2) for m in _DOCSTRING_RE.finditer(prompt)]
    return matches if matches else [prompt]


def parse_doctest_visible_tests(
    prompt: str,
    task_instance_id: str,
) -> tuple[list[SelectionTestRecord], Literal["ok", "partial", "empty", "non_executable"]]:
    """Extract executable `>>>` doctests from a prompt without ever touching final-eval tests."""
    parser = doctest.DocTestParser()
    examples: list[doctest.Example] = []
    for body in _extract_docstring_bodies(prompt):
        examples.extend(parser.get_examples(body))
    if not examples:
        return [], "empty"

    records: list[SelectionTestRecord] = []
    skipped = 0
    for idx, ex in enumerate(examples):
        src = ex.source.strip()
        want = ex.want.strip()
        if not src or not want:
            skipped += 1
            continue
        if any(hint in want for hint in _NON_EXECUTABLE_DOCTEST_HINTS):
            skipped += 1
            continue
        # Only turn single-expression doctests with literal/parseable expected values into asserts
        try:
            src_ast = ast.parse(src, mode="eval")
            want_ast = ast.parse(want, mode="eval")
            _ = (src_ast, want_ast)
        except SyntaxError:
            skipped += 1
            continue

        assert_code = f"__nlp_eval_output__ = ({src})\nassert __nlp_eval_output__ == ({want})"
        records.append(
            SelectionTestRecord(
                test_id=f"{task_instance_id}:visible:{idx}",
                task_instance_id=task_instance_id,
                source="native_visible",
                model_id=None,
                test_kind="doctest",
                code_or_input=assert_code,
                expected_output=want,
                ast_valid=True,
                parse_status="ok",
                cache_key=None,
            )
        )

    if not records:
        return [], "non_executable"
    if skipped > 0:
        return records, "partial"
    return records, "ok"


def stratify_bigcodebench_tasks(
    raw_tasks: Sequence[dict[str, Any]],
    *,
    paired_count: int = 75,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Deterministically stratify BigCodeBench-Hard tasks by primary library domain."""
    if paired_count > len(raw_tasks):
        raise ValueError(
            f"Requested paired_count={paired_count} exceeds available tasks ({len(raw_tasks)})"
        )
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(raw_tasks, key=lambda r: str(r["task_id"])):
        libs = parse_bigcodebench_libs(row.get("libs", "[]"))
        domain = libs[0] if libs else "stdlib"
        by_domain[domain].append(row)

    rng = random.Random(seed)
    domains = sorted(by_domain.keys())
    for dom in domains:
        rng.shuffle(by_domain[dom])

    selected: list[dict[str, Any]] = []
    # Round-robin across library domains to preserve domain diversity deterministically
    while len(selected) < paired_count:
        progressed = False
        for dom in domains:
            if by_domain[dom] and len(selected) < paired_count:
                selected.append(by_domain[dom].pop(0))
                progressed = True
        if not progressed:
            break
    return sorted(selected, key=lambda r: str(r["task_id"]))


def stratify_livecodebench_tasks(
    raw_tasks: Sequence[dict[str, Any]],
    *,
    per_difficulty: int = 50,
    difficulty_counts: dict[str, int] | None = None,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Select Easy/Medium/Hard tasks prioritizing newest contest_date."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for diff in ("easy", "medium", "hard"):
        need = int(difficulty_counts[diff]) if difficulty_counts is not None else per_difficulty
        if need <= 0:
            continue
        bucket = [r for r in raw_tasks if str(r.get("difficulty", "")).lower() == diff]
        if len(bucket) < need:
            raise ValueError(
                f"LiveCodeBench difficulty={diff!r} has only {len(bucket)} tasks, "
                f"need {need}"
            )
        # Group by contest_date descending; shuffle deterministically within tie dates
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sorted(bucket, key=lambda r: str(r["question_id"])):
            by_date[str(row.get("contest_date", ""))].append(row)
        ordered: list[dict[str, Any]] = []
        for dt in sorted(by_date.keys(), reverse=True):
            group = by_date[dt]
            rng.shuffle(group)
            ordered.extend(group)
        selected.extend(ordered[:need])
    return sorted(selected, key=lambda r: (str(r.get("difficulty", "")), str(r["question_id"])))


def _parse_livecodebench_public_tests(
    raw_public: Any,
    task_instance_id: str,
    execution_mode: Literal["python_test", "stdin_stdout"],
    entry_point: str | None,
) -> tuple[list[SelectionTestRecord], Literal["ok", "partial", "empty", "non_executable"]]:
    if isinstance(raw_public, str):
        raw_list = json.loads(raw_public) if raw_public.strip() else []
    elif isinstance(raw_public, list):
        raw_list = raw_public
    else:
        raw_list = []

    if not raw_list:
        return [], "empty"

    records: list[SelectionTestRecord] = []
    for idx, case in enumerate(raw_list):
        inp = str(case.get("input", ""))
        out = str(case.get("output", ""))
        if execution_mode == "stdin_stdout":
            records.append(
                SelectionTestRecord(
                    test_id=f"{task_instance_id}:visible:{idx}",
                    task_instance_id=task_instance_id,
                    source="native_visible",
                    model_id=None,
                    test_kind="stdin_stdout",
                    code_or_input=inp,
                    expected_output=out,
                    ast_valid=True,
                    parse_status="ok",
                    cache_key=None,
                )
            )
        else:
            fn = entry_point or "solve"
            records.append(
                SelectionTestRecord(
                    test_id=f"{task_instance_id}:visible:{idx}",
                    task_instance_id=task_instance_id,
                    source="native_visible",
                    model_id=None,
                    test_kind="function_call",
                    code_or_input=json.dumps({"fn": fn, "input": inp}, ensure_ascii=False),
                    expected_output=out,
                    ast_valid=True,
                    parse_status="ok",
                    cache_key=None,
                )
            )
    return records, "ok"


class SelectionTestAdapter:
    """Builds strictly selection-safe SelectionTaskView instances for all 3 benchmarks."""

    def build_humaneval_plus(self, raw_rows: Sequence[dict[str, Any]]) -> list[SelectionTaskView]:
        views: list[SelectionTaskView] = []
        for row in sorted(raw_rows, key=lambda r: str(r["task_id"])):
            task_id = str(row["task_id"])
            instance_id = f"humaneval_plus:{task_id}:default"
            prompt = str(row["prompt"])
            visible_tests, status = parse_doctest_visible_tests(prompt, instance_id)
            views.append(
                SelectionTaskView(
                    task_instance_id=instance_id,
                    task_id=task_id,
                    benchmark="humaneval_plus",
                    variant="default",
                    prompt=prompt,
                    entry_point=str(row["entry_point"]),
                    starter_code=prompt,
                    execution_mode="python_test",
                    native_visible_tests=visible_tests,
                    visible_tests_count=len(visible_tests),
                    visible_parse_status=status,
                )
            )
        return views

    def build_bigcodebench_hard_paired(
        self,
        raw_rows: Sequence[dict[str, Any]],
        *,
        paired_count: int = 75,
        variants: Sequence[Literal["instruct", "complete"]] = ("instruct", "complete"),
        seed: int = 2026,
    ) -> list[SelectionTaskView]:
        chosen = stratify_bigcodebench_tasks(raw_rows, paired_count=paired_count, seed=seed)
        views: list[SelectionTaskView] = []
        for row in chosen:
            task_id = str(row["task_id"])
            entry_point = str(row.get("entry_point", "task_func"))
            libs = parse_bigcodebench_libs(row.get("libs", "[]"))

            if "instruct" in variants:
                # Variant 1: Instruct (0 native visible tests by design)
                instruct_id = f"bigcodebench_hard:{task_id}:instruct"
                views.append(
                    SelectionTaskView(
                        task_instance_id=instruct_id,
                        task_id=task_id,
                        benchmark="bigcodebench_hard",
                        variant="instruct",
                        prompt=str(row["instruct_prompt"]),
                        entry_point=entry_point,
                        starter_code=str(row.get("code_prompt", "")),
                        execution_mode="python_test",
                        libs=libs,
                        native_visible_tests=[],
                        visible_tests_count=0,
                        visible_parse_status="empty",
                    )
                )

            if "complete" in variants:
                # Variant 2: Complete (PEP257 docstring with >>> examples)
                complete_id = f"bigcodebench_hard:{task_id}:complete"
                complete_prompt = str(row["complete_prompt"])
                visible_tests, status = parse_doctest_visible_tests(complete_prompt, complete_id)
                views.append(
                    SelectionTaskView(
                        task_instance_id=complete_id,
                        task_id=task_id,
                        benchmark="bigcodebench_hard",
                        variant="complete",
                        prompt=complete_prompt,
                        entry_point=entry_point,
                        starter_code=complete_prompt,
                        execution_mode="python_test",
                        libs=libs,
                        native_visible_tests=visible_tests,
                        visible_tests_count=len(visible_tests),
                        visible_parse_status=status,
                    )
                )
        return views

    def build_livecodebench(
        self,
        raw_rows: Sequence[dict[str, Any]],
        *,
        per_difficulty: int = 50,
        difficulty_counts: dict[str, int] | None = None,
        seed: int = 2026,
    ) -> list[SelectionTaskView]:
        chosen = stratify_livecodebench_tasks(
            raw_rows,
            per_difficulty=per_difficulty,
            difficulty_counts=difficulty_counts,
            seed=seed,
        )
        views: list[SelectionTaskView] = []
        for row in chosen:
            qid = str(row["question_id"])
            instance_id = f"livecodebench:{qid}:default"
            starter = str(row.get("starter_code") or "")
            exec_mode: Literal["python_test", "stdin_stdout"] = (
                "python_test" if starter.strip() else "stdin_stdout"
            )
            meta_raw = row.get("metadata") or row.get("meta_data") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw.strip() else (
                meta_raw if isinstance(meta_raw, dict) else {}
            )
            entry_point = str(meta["func_name"]) if "func_name" in meta else None
            visible_tests, status = _parse_livecodebench_public_tests(
                row.get("public_test_cases", "[]"),
                instance_id,
                exec_mode,
                entry_point,
            )
            views.append(
                SelectionTaskView(
                    task_instance_id=instance_id,
                    task_id=qid,
                    benchmark="livecodebench",
                    variant="default",
                    prompt=str(row["question_content"]),
                    entry_point=entry_point,
                    starter_code=starter,
                    execution_mode=exec_mode,
                    contest_date=str(row.get("contest_date", "")),
                    platform=str(row.get("platform", "")),
                    difficulty=str(row.get("difficulty", "")).lower(),
                    native_visible_tests=visible_tests,
                    visible_tests_count=len(visible_tests),
                    visible_parse_status=status,
                )
            )
        return views


def compute_manifest_sha256(views: Sequence[SelectionTaskView]) -> str:
    """Compute a deterministic SHA-256 over the ordered SelectionTaskView manifest."""
    h = hashlib.sha256()
    for view in views:
        h.update(view.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """Read raw JSONL fixture rows as plain dicts."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows
