"""Create the isolated 120-task LiveCodeBench thinking ablation manifest from Core-300.

Slices `runs/exp-core-300-2026/{selection_tasks,heldout_tasks}.jsonl` strictly to
`benchmark == "livecodebench"` and copies `datasets.lock.json` and `containers.lock.json`
into `runs/exp-lcb-thinking-2026/`, guaranteeing exact task alignment with Core-300
without mutating any Core-300 artifacts.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def prepare_lcb_slice(core_run_dir: Path, lcb_run_dir: Path) -> int:
    """Copy exact frozen LiveCodeBench tasks from Core-300 into the thinking ablation run dir."""
    sel_src = core_run_dir / "selection_tasks.jsonl"
    held_src = core_run_dir / "heldout_tasks.jsonl"
    if not sel_src.exists() or not held_src.exists():
        raise FileNotFoundError(
            f"Core-300 manifests not found under {core_run_dir}. "
            "Run `nlp-eval prepare-datasets --config configs/exp_core_300.yaml` first."
        )

    lcb_run_dir.mkdir(parents=True, exist_ok=True)
    sel_rows: list[str] = []
    held_rows: list[str] = []
    diff_counts: Counter[str] = Counter()

    with sel_src.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("benchmark") == "livecodebench":
                sel_rows.append(line)
                diff_counts[str(obj.get("difficulty", "unknown"))] += 1

    with held_src.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("benchmark") == "livecodebench":
                held_rows.append(line)

    if len(sel_rows) != len(held_rows) or not sel_rows:
        raise ValueError(
            f"Mismatched LiveCodeBench slice: {len(sel_rows)} selection vs "
            f"{len(held_rows)} held-out tasks."
        )

    (lcb_run_dir / "selection_tasks.jsonl").write_text("".join(sel_rows), encoding="utf-8")
    (lcb_run_dir / "heldout_tasks.jsonl").write_text("".join(held_rows), encoding="utf-8")

    for lock_name in ("datasets.lock.json", "containers.lock.json"):
        src_lock = core_run_dir / lock_name
        if src_lock.exists():
            shutil.copy2(src_lock, lcb_run_dir / lock_name)

    print(
        f"Prepared {len(sel_rows)} frozen LiveCodeBench tasks -> {lcb_run_dir} "
        f"(difficulties={dict(sorted(diff_counts.items()))})"
    )
    return len(sel_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--core-run-dir",
        type=Path,
        default=Path("runs/exp-core-300-2026"),
        help="Path to the frozen Core-300 run directory.",
    )
    parser.add_argument(
        "--lcb-run-dir",
        type=Path,
        default=Path("runs/exp-lcb-thinking-2026"),
        help="Output directory for the isolated LiveCodeBench thinking ablation.",
    )
    args = parser.parse_args()
    prepare_lcb_slice(args.core_run_dir, args.lcb_run_dir)


if __name__ == "__main__":
    main()
