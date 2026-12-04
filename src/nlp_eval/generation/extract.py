"""Deterministic code extraction, sanitization, and self-generated test validation."""

import ast
import json
import re
from dataclasses import dataclass
from typing import Literal

from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.schemas import SelectionTestRecord

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

ExtractionStatus = Literal["ok", "fenced", "raw_fallback", "empty", "syntax_error"]


@dataclass(frozen=True)
class ExtractionOutcome:
    extracted_code: str
    extraction_status: ExtractionStatus
    sanitized_code: str
    sanitizer_applied: bool


def _is_valid_python(code: str) -> bool:
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _strip_think_tags(text: str) -> tuple[str, bool]:
    cleaned = _THINK_RE.sub("", text)
    return cleaned, cleaned != text


def extract_and_sanitize_python(raw_response: str) -> ExtractionOutcome:
    """Deterministically extract Python code while preserving formatting/syntax failure status."""
    if not raw_response or not raw_response.strip():
        return ExtractionOutcome(
            extracted_code="",
            extraction_status="empty",
            sanitized_code="",
            sanitizer_applied=False,
        )

    cleaned, stripped_think = _strip_think_tags(raw_response)
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(cleaned) if m.group(1).strip()]

    if blocks:
        valid_blocks = [b for b in blocks if _is_valid_python(b)]
        if valid_blocks:
            chosen = max(valid_blocks, key=len)
            return ExtractionOutcome(
                extracted_code=chosen,
                extraction_status="fenced",
                sanitized_code=chosen,
                sanitizer_applied=stripped_think or len(blocks) > 1,
            )
        # Fenced block present but syntactically invalid: preserve raw failure transparently
        chosen = blocks[0]
        return ExtractionOutcome(
            extracted_code=chosen,
            extraction_status="syntax_error",
            sanitized_code=chosen,
            sanitizer_applied=stripped_think,
        )

    raw_stripped = cleaned.strip()
    if _is_valid_python(raw_stripped):
        return ExtractionOutcome(
            extracted_code=raw_stripped,
            extraction_status="raw_fallback",
            sanitized_code=raw_stripped,
            sanitizer_applied=stripped_think,
        )

    return ExtractionOutcome(
        extracted_code=raw_stripped,
        extraction_status="syntax_error",
        sanitized_code=raw_stripped,
        sanitizer_applied=stripped_think,
    )


def _extract_assert_statements(raw_response: str) -> tuple[list[str], int]:
    """Parse syntactically valid assert statements from fenced/raw Python output."""
    cleaned, _ = _strip_think_tags(raw_response)
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    candidates = blocks if blocks else [cleaned.strip()]

    valid_asserts: list[str] = []
    discarded = 0
    for block in candidates:
        if not block:
            continue
        # Try parsing whole block first to preserve multi-line asserts; fall back line-by-line
        try:
            tree = ast.parse(block)
            for node in tree.body:
                if isinstance(node, ast.Assert):
                    valid_asserts.append(ast.unparse(node))
                else:
                    discarded += 1
        except SyntaxError:
            for line in block.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    stmt_tree = ast.parse(stripped)
                    if len(stmt_tree.body) == 1 and isinstance(stmt_tree.body[0], ast.Assert):
                        valid_asserts.append(ast.unparse(stmt_tree.body[0]))
                    else:
                        discarded += 1
                except SyntaxError:
                    discarded += 1
    return valid_asserts, discarded


def _extract_io_cases(raw_response: str) -> tuple[list[tuple[str, str]], int]:
    cleaned, _ = _strip_think_tags(raw_response)
    blocks = [m.group(1).strip() for m in _JSON_FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    candidates = blocks if blocks else [cleaned.strip()]

    cases: list[tuple[str, str]] = []
    discarded = 0
    for block in candidates:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            discarded += 1
            continue
        if not isinstance(parsed, list):
            discarded += 1
            continue
        for item in parsed:
            if isinstance(item, dict) and "input" in item and "output" in item:
                cases.append((str(item["input"]), str(item["output"])))
            else:
                discarded += 1
    return cases, discarded


def extract_and_validate_self_tests(
    raw_response: str,
    *,
    task: SelectionTaskView,
    model_id: str,
    cache_key: str,
    existing_fingerprints: set[str],
    start_index: int = 0,
    max_total: int = 10,
) -> tuple[list[SelectionTestRecord], int]:
    """Validate, deduplicate, and package Self-Generated Tests for a Task Instance."""
    records: list[SelectionTestRecord] = []
    idx = start_index

    if task.execution_mode == "stdin_stdout":
        io_cases, discarded = _extract_io_cases(raw_response)
        for inp, out in io_cases:
            if len(existing_fingerprints) >= max_total:
                break
            fp = f"io::{inp}::{out.strip()}"
            if fp in existing_fingerprints:
                discarded += 1
                continue
            existing_fingerprints.add(fp)
            records.append(
                SelectionTestRecord(
                    test_id=f"{task.task_instance_id}:self:{model_id}:{idx}",
                    task_instance_id=task.task_instance_id,
                    source="self_generated",
                    model_id=model_id,
                    test_kind="stdin_stdout",
                    code_or_input=inp,
                    expected_output=out,
                    ast_valid=True,
                    parse_status="ok",
                    cache_key=cache_key,
                )
            )
            idx += 1
        return records, discarded

    asserts, discarded = _extract_assert_statements(raw_response)
    for stmt in asserts:
        if len(existing_fingerprints) >= max_total:
            break
        fp = f"assert::{ast.dump(ast.parse(stmt))}"
        if fp in existing_fingerprints:
            discarded += 1
            continue
        existing_fingerprints.add(fp)
        records.append(
            SelectionTestRecord(
                test_id=f"{task.task_instance_id}:self:{model_id}:{idx}",
                task_instance_id=task.task_instance_id,
                source="self_generated",
                model_id=model_id,
                test_kind="assert",
                code_or_input=stmt,
                expected_output=None,
                ast_valid=True,
                parse_status="ok",
                cache_key=cache_key,
            )
        )
        idx += 1
    return records, discarded
