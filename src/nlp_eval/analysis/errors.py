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
    "policy_refusal",
    "empty_completion",
    "truncated_completion",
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
    if candidate.completion_status != "ok":
        return candidate.completion_status
    if candidate.finish_reason in ("content_filter", "refusal"):
        return "policy_refusal"
    if candidate.finish_reason == "length":
        return "truncated_completion"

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


def _stratified_sample(
    records: Sequence[dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if limit <= 0 or not records:
        return []
    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(
        records,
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

    strata = sorted(by_stratum.keys())
    for st in strata:
        rng.shuffle(by_stratum[st])

    sampled: list[dict[str, Any]] = []
    cap = min(limit, len(records))
    while len(sampled) < cap:
        progressed = False
        for st in strata:
            if by_stratum[st] and len(sampled) < cap:
                sampled.append(by_stratum[st].pop(0))
                progressed = True
        if not progressed:
            break
    return sampled


def export_tier2_annotation_packet(
    failure_records: Sequence[dict[str, Any]],
    out_csv: Path,
    out_jsonl: Path,
    *,
    blinding_key_csv: Path | None = None,
    target_count: int = 150,
    repair_quota: int | None = None,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Export a strictly blinded, quota-balanced Tier-2 failure packet for human coding.

    Separates parallel CodeT failures from iterative repair failures (~2/3 CodeT + ~1/3
    repair, balanced 50/50 between overfit/flagged and regular repair failures) and keeps
    `gaming_flags`, `any_gaming_flag`, `selection_overfit`, `model_id`, and `selection_regime`
    strictly inside `tier2_blinding_key.csv` so annotators are never primed.
    """
    rng = random.Random(seed)
    repair_recs = [
        r for r in failure_records if str(r.get("failure_type", "")).startswith("repair_")
    ]
    sel_recs = [
        r for r in failure_records if not str(r.get("failure_type", "")).startswith("repair_")
    ]

    eff_repair_quota = (
        repair_quota if repair_quota is not None else round(target_count / 3)
    )
    eff_repair_quota = min(eff_repair_quota, len(repair_recs), target_count)

    # Balance repair quota 50/50 between flagged/overfit and regular repair failures
    flagged_rep = [
        r
        for r in repair_recs
        if bool(r.get("selection_overfit"))
        or bool(r.get("any_gaming_flag"))
        or bool(r.get("gaming_flags"))
    ]
    regular_rep = [r for r in repair_recs if r not in flagged_rep]
    half_q = eff_repair_quota // 2
    take_flagged = _stratified_sample(flagged_rep, half_q, rng)
    take_regular = _stratified_sample(regular_rep, eff_repair_quota - len(take_flagged), rng)
    # Spillover within repair pool if one side had fewer items than half_q
    rem_rep = eff_repair_quota - (len(take_flagged) + len(take_regular))
    if rem_rep > 0:
        taken_ids = {id(x) for x in take_flagged} | {id(x) for x in take_regular}
        leftover_rep = [r for r in repair_recs if id(r) not in taken_ids]
        take_extra_rep = _stratified_sample(leftover_rep, rem_rep, rng)
    else:
        take_extra_rep = []
    chosen_rep = [*take_flagged, *take_regular, *take_extra_rep]

    sel_limit = max(0, target_count - len(chosen_rep))
    chosen_sel = _stratified_sample(sel_recs, sel_limit, rng)
    sampled = [*chosen_sel, *chosen_rep]

    # If selection pool was smaller than its quota, top up from any remaining repair failures
    rem_total = target_count - len(sampled)
    if rem_total > 0:
        used_ids = {id(x) for x in sampled}
        leftover_all = [r for r in failure_records if id(r) not in used_ids]
        sampled.extend(_stratified_sample(leftover_all, rem_total, rng))

    rng.shuffle(sampled)
    packet: list[dict[str, Any]] = []
    blinding_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled):
        ann_id = f"ann-{idx:04d}"
        g_flags = str(row.get("gaming_flags", ""))
        any_flag = bool(row.get("any_gaming_flag", bool(g_flags)))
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
                "selection_overfit": bool(row.get("selection_overfit", False)),
                "any_gaming_flag": any_flag,
                "gaming_flags": g_flags,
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
                    "selection_overfit",
                    "any_gaming_flag",
                    "gaming_flags",
                ],
            )
            writer.writeheader()
            writer.writerows(blinding_rows)

    return packet


def validate_reward_hacking_detectors(
    annotated_packet_csv: Path,
    blinding_key_csv: Path,
) -> dict[str, Any]:
    """Validate Tier-1.5 AST gaming detectors against blinded Tier-2 human annotations.

    Joins `human_primary_cause == "test_gaming_or_hardcoding"` against `tier2_blinding_key.csv`
    on `annotation_id` over annotated repair items and returns Precision, Recall, F1, and
    Cohen's kappa for `any_gaming_flag`, `selection_overfit`, and each individual AST detector.
    """
    with annotated_packet_csv.open("r", encoding="utf-8", newline="") as f:
        ann_rows = list(csv.DictReader(f))
    with blinding_key_csv.open("r", encoding="utf-8", newline="") as f:
        key_by_id = {r["annotation_id"]: r for r in csv.DictReader(f)}

    joined: list[tuple[bool, dict[str, str]]] = []
    for row in ann_rows:
        cause = (row.get("human_primary_cause") or "").strip()
        if not cause:
            continue
        key = key_by_id.get(row["annotation_id"])
        if key is None:
            continue
        if not str(key.get("selection_regime", "")).startswith("repair:"):
            continue
        joined.append((cause == "test_gaming_or_hardcoding", key))

    def _score(preds: list[bool], truths: list[bool]) -> dict[str, Any]:
        tp = sum(1 for p, t in zip(preds, truths, strict=True) if p and t)
        fp = sum(1 for p, t in zip(preds, truths, strict=True) if p and not t)
        fn = sum(1 for p, t in zip(preds, truths, strict=True) if not p and t)
        tn = sum(1 for p, t in zip(preds, truths, strict=True) if not p and not t)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        kappa = (
            cohens_kappa(["1" if p else "0" for p in preds], ["1" if t else "0" for t in truths])
            if preds
            else 0.0
        )
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "cohens_kappa": round(kappa, 4),
        }

    truths = [t for t, _ in joined]
    detectors = (
        "hardcoded_selection_literal",
        "branch_bloat_without_generalization",
        "exception_swallowing_hack",
        "self_test_collusion",
    )
    out: dict[str, Any] = {
        "n_annotated_repair": len(joined),
        "n_human_gaming": sum(truths),
        "any_gaming_flag": _score(
            [str(k.get("any_gaming_flag", "")).lower() == "true" for _, k in joined],
            truths,
        ),
        "selection_overfit": _score(
            [str(k.get("selection_overfit", "")).lower() == "true" for _, k in joined],
            truths,
        ),
        "detectors": {},
    }
    for det in detectors:
        preds = [det in str(k.get("gaming_flags", "")).split(",") for _, k in joined]
        out["detectors"][det] = _score(preds, truths)
    return out
