"""Tier-1 automated AST/traceback error taxonomy, Tier-2 packet export, and Cohen's kappa."""

import csv
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nlp_eval.schemas import CandidateRecord, HeldOutResultRecord

TIER1_CLASSES = (
    "L0_pass",
    "L1_syntax_or_format",
    "L2a_import_or_api_error",
    "L2b_runtime_exception",
    "L2c_timeout_or_resource",
    "L3a_wrong_answer_passed_selection",
    "L3b_wrong_answer_failed_selection",
    "infra_error",
)

TIER2_PRIMARY_CAUSES = (
    "spec_misunderstanding",
    "algorithmic_or_logic_error",
    "missing_edge_case",
    "api_or_library_misuse",
    "faulty_self_generated_tests",
    "test_gaming_or_hardcoding",
    "syntax_or_incomplete",
)

_SYNTAX_EXCS = frozenset({"SyntaxError", "IndentationError", "TabError"})
_IMPORT_API_EXCS = frozenset({"ImportError", "ModuleNotFoundError", "AttributeError", "NameError"})
_TIMEOUT_RES_EXCS = frozenset({"TimeoutError", "MemoryError", "RecursionError"})
_WRONG_ANSWER_EXCS = frozenset({"AssertionError", "WrongAnswer"})


def classify_tier1_error(
    candidate: CandidateRecord,
    heldout: HeldOutResultRecord,
    *,
    passed_all_selection_tests: bool | None = None,
) -> str:
    """Deterministically classify a candidate's held-out outcome into Tier-1 error classes."""
    if heldout.result.status == "infra_error":
        return "infra_error"
    if heldout.passed:
        return "L0_pass"

    exc = heldout.result.exception_type or ""
    if candidate.extraction_status in ("empty", "syntax_error") or exc in _SYNTAX_EXCS:
        return "L1_syntax_or_format"
    if heldout.result.status == "timeout" or exc in _TIMEOUT_RES_EXCS:
        return "L2c_timeout_or_resource"
    if exc in _IMPORT_API_EXCS:
        return "L2a_import_or_api_error"
    if exc in _WRONG_ANSWER_EXCS or not exc:
        if passed_all_selection_tests is True:
            return "L3a_wrong_answer_passed_selection"
        return "L3b_wrong_answer_failed_selection"
    return "L2b_runtime_exception"


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute exact unweighted Cohen's kappa between two categorical label sequences."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("labels_a and labels_b must be non-empty sequences of equal length")
    n = len(labels_a)
    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    p_o = agree / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a.keys()) | set(counts_b.keys())
    p_e = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def tier2_llm_classifier_allowed(kappa: float, *, threshold: float = 0.70) -> bool:
    """Return True only when human-vs-LLM inter-rater agreement meets the spec threshold."""
    return kappa >= threshold


def export_tier2_annotation_packet(
    failure_records: Sequence[dict[str, Any]],
    out_csv: Path,
    out_jsonl: Path,
    *,
    blinding_key_csv: Path | None = None,
    target_count: int = 150,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Export a blinded, stratified Tier-2 failure packet ready for human semantic coding."""
    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(
        failure_records,
        key=lambda r: (
            str(r.get("benchmark", "")),
            str(r.get("model_id", "")),
            str(r.get("failure_type", "")),
            str(r.get("task_instance_id", "")),
            str(r.get("candidate_id", "")),
        ),
    ):
        key = (
            str(row.get("benchmark", "")),
            str(row.get("model_id", "")),
            str(row.get("failure_type", "")),
            str(row.get("tier1_class", "")),
        )
        by_stratum[key].append(row)

    rng = random.Random(seed)
    strata = sorted(by_stratum.keys())
    for st in strata:
        rng.shuffle(by_stratum[st])

    sampled: list[dict[str, Any]] = []
    limit = min(target_count, len(failure_records))
    while len(sampled) < limit:
        progressed = False
        for st in strata:
            if by_stratum[st] and len(sampled) < limit:
                sampled.append(by_stratum[st].pop(0))
                progressed = True
        if not progressed:
            break

    rng.shuffle(sampled)
    packet: list[dict[str, Any]] = []
    blinding_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled):
        ann_id = f"ann-{idx:04d}"
        packet.append(
            {
                "annotation_id": ann_id,
                "benchmark": row.get("benchmark", ""),
                "task_instance_id": row.get("task_instance_id", ""),
                "tier1_class": row.get("tier1_class", ""),
                "failure_type": row.get("failure_type", ""),
                "prompt": row.get("prompt", ""),
                "selected_code": row.get("selected_code", ""),
                "repair_diff": row.get("repair_diff", ""),
                "gaming_flags": row.get("gaming_flags", ""),
                "selection_summary": row.get("selection_summary", ""),
                "heldout_stderr": row.get("heldout_stderr", ""),
                "human_primary_cause": "",
                "annotator_notes": "",
            }
        )
        blinding_rows.append(
            {
                "annotation_id": ann_id,
                "model_id": row.get("model_id", ""),
                "selection_regime": row.get("selection_regime", ""),
                "candidate_id": row.get("candidate_id", ""),
                "confident_wrong_consensus": row.get("confident_wrong_consensus", False),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "annotation_id",
        "benchmark",
        "task_instance_id",
        "tier1_class",
        "failure_type",
        "prompt",
        "selected_code",
        "repair_diff",
        "gaming_flags",
        "selection_summary",
        "heldout_stderr",
        "human_primary_cause",
        "annotator_notes",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(packet)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for item in packet:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if blinding_key_csv is not None:
        blinding_key_csv.parent.mkdir(parents=True, exist_ok=True)
        with blinding_key_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "annotation_id",
                    "model_id",
                    "selection_regime",
                    "candidate_id",
                    "confident_wrong_consensus",
                ],
            )
            writer.writeheader()
            writer.writerows(blinding_rows)

    return packet
