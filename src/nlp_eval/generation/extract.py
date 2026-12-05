"""Deterministic code extraction, sanitization, and self-generated test validation."""

import ast
import builtins
import json
import re
from dataclasses import dataclass
from typing import Literal

from nlp_eval.datasets.selection import SelectionTaskView
from nlp_eval.schemas import SelectionTestRecord

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))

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


def _stmt_defined_names(node: ast.AST) -> set[str]:
    defined: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            defined.add(sub.id)
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(sub, ast.ImportFrom):
            for alias in sub.names:
                if alias.name != "*":
                    defined.add(alias.asname or alias.name)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(sub.name)
        elif isinstance(sub, ast.withitem) and sub.optional_vars is not None:
            for t in ast.walk(sub.optional_vars):
                if isinstance(t, ast.Name):
                    defined.add(t.id)
    return defined


def _expr_loaded_names(node: ast.AST) -> set[str]:
    loaded: set[str] = set()
    bound: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.comprehension):
            for t in ast.walk(sub.target):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
        elif isinstance(sub, ast.Lambda):
            for arg in sub.args.args + sub.args.posonlyargs + sub.args.kwonlyargs:
                bound.add(arg.arg)
            if sub.args.vararg:
                bound.add(sub.args.vararg.arg)
            if sub.args.kwarg:
                bound.add(sub.args.kwarg.arg)
        elif isinstance(sub, ast.withitem) and sub.optional_vars is not None:
            for t in ast.walk(sub.optional_vars):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            loaded.add(sub.id)
    return loaded - bound


def _extract_assert_statements(
    raw_response: str,
    *,
    entry_point: str | None = None,
) -> tuple[list[str], int]:
    """Extract executable self-tests while preserving needed imports/setup statements.

    Keeps pure single-line `assert` tests lean, bundles required preceding imports and
    setup assignments for stateful library tests (e.g., BigCodeBench DataFrames/tempfiles),
    forbids redefining the target `entry_point`, and discards tests with undefined free names.
    """
    cleaned, _ = _strip_think_tags(raw_response)
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    candidates = blocks if blocks else [cleaned.strip()]

    target_names: set[str] = {"Solution"}
    if entry_point:
        target_names.add(entry_point)

    valid_tests: list[str] = []
    discarded = 0

    def _emit_if_resolvable(
        assert_node: ast.Assert,
        imports: list[ast.stmt],
        setup_stmts: list[ast.stmt],
        setup_names: set[str],
        import_names: set[str],
    ) -> bool:
        needed = _expr_loaded_names(assert_node)
        base_known = _BUILTIN_NAMES | target_names
        if needed <= base_known:
            valid_tests.append(ast.unparse(assert_node))
            return True
        if needed <= (base_known | import_names | setup_names):
            bundle: list[str] = [ast.unparse(s) for s in imports]
            if needed - (base_known | import_names):
                bundle.extend(ast.unparse(s) for s in setup_stmts)
            bundle.append(ast.unparse(assert_node))
            valid_tests.append("\n".join(bundle))
            return True
        return False

    for block in candidates:
        if not block:
            continue
        try:
            tree = ast.parse(block)
            imports: list[ast.stmt] = []
            import_names: set[str] = set()
            setup_stmts: list[ast.stmt] = []
            setup_names: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports.append(node)
                    import_names.update(_stmt_defined_names(node))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    # Never allow redefining target function; extract `def test_*()` bodies with
                    # module-level imports/setup, and retain non-target helper defs as setup.
                    if node.name == entry_point or node.name == "Solution":
                        discarded += 1
                    elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                        has_assert = any(isinstance(sub, ast.Assert) for sub in ast.walk(node))
                        if has_assert:
                            body_code = "\n".join(
                                [
                                    *(ast.unparse(s) for s in imports),
                                    *(ast.unparse(s) for s in setup_stmts),
                                    *(ast.unparse(s) for s in node.body),
                                ]
                            )
                            valid_tests.append(body_code)
                        else:
                            discarded += 1
                    else:
                        setup_stmts.append(node)
                        setup_names.add(node.name)
                elif isinstance(node, ast.Assert):
                    if not _emit_if_resolvable(
                        node, imports, setup_stmts, setup_names, import_names
                    ):
                        discarded += 1
                elif isinstance(
                    node,
                    (
                        ast.Assign,
                        ast.AnnAssign,
                        ast.AugAssign,
                        ast.With,
                        ast.Expr,
                        ast.For,
                        ast.If,
                        ast.Try,
                    ),
                ):
                    # Preserve setup statements for subsequent asserts (e.g. df1 = task_func(...))
                    # If a With/For/Try block contains an assert, emit it directly with context.
                    if any(isinstance(sub, ast.Assert) for sub in ast.walk(node)):
                        bundle = [
                            *(ast.unparse(s) for s in imports),
                            *(ast.unparse(s) for s in setup_stmts),
                            ast.unparse(node),
                        ]
                        valid_tests.append("\n".join(bundle))
                    else:
                        setup_stmts.append(node)
                        setup_names.update(_stmt_defined_names(node))
                else:
                    discarded += 1
        except SyntaxError:
            # Fallback line-by-line for partially truncated/broken blocks
            line_imports: list[str] = []
            line_import_names: set[str] = set()
            line_setup: list[str] = []
            line_setup_names: set[str] = set()
            for line in block.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    stmt_tree = ast.parse(stripped)
                except SyntaxError:
                    discarded += 1
                    continue
                if len(stmt_tree.body) != 1:
                    discarded += 1
                    continue
                stmt = stmt_tree.body[0]
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    line_imports.append(ast.unparse(stmt))
                    line_import_names.update(_stmt_defined_names(stmt))
                elif isinstance(stmt, ast.Assert):
                    needed = _expr_loaded_names(stmt)
                    base_known = _BUILTIN_NAMES | target_names
                    if needed <= base_known:
                        valid_tests.append(ast.unparse(stmt))
                    elif needed <= (base_known | line_import_names | line_setup_names):
                        parts = list(line_imports)
                        if needed - (base_known | line_import_names):
                            parts.extend(line_setup)
                        parts.append(ast.unparse(stmt))
                        valid_tests.append("\n".join(parts))
                    else:
                        discarded += 1
                elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    line_setup.append(ast.unparse(stmt))
                    line_setup_names.update(_stmt_defined_names(stmt))
                else:
                    discarded += 1
    return valid_tests, discarded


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

    asserts, discarded = _extract_assert_statements(raw_response, entry_point=task.entry_point)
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
