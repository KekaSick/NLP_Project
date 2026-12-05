"""Paper tables (CSV/Markdown/LaTeX) and static PNG Pareto/scaling charts."""

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters for table cells."""
    replacements = (
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
    )
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def write_summary_tables(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    stem: str,
) -> tuple[Path, Path, Path]:
    """Write identical summary tables as CSV, Markdown, and LaTeX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"
    tex_path = out_dir / f"{stem}.tex"

    headers = list(rows[0].keys()) if rows else ["empty"]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        if rows:
            writer.writerows(rows)

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    cols = "l" * len(headers)
    tex_lines = [
        f"\\begin{{tabular}}{{{cols}}}",
        "\\hline",
        " & ".join(_escape_latex(h) for h in headers) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        vals = [_escape_latex(str(r.get(h, ""))) for h in headers]
        tex_lines.append(" & ".join(vals) + " \\\\")
    tex_lines.extend(["\\hline", "\\end{tabular}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return csv_path, md_path, tex_path


_ARCH_STYLE: dict[str, tuple[str, str]] = {
    "dense": ("o", "-"),
    "moe": ("^", "--"),
    "frontier": ("*", "-."),
}


def render_pareto_plot(
    points: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    x_label: str,
    title: str,
    out_path: Path,
    y_label: str = "Held-Out Accuracy",
) -> Path:
    """Render a static PNG Pareto chart with distinct Dense/MoE/Frontier styles."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)

    by_series: dict[str, list[tuple[float, float]]] = {}
    arch_by_series: dict[str, str] = {}
    for pt in points:
        xv = pt.get(x_key)
        yv = pt.get(y_key)
        if xv is None or yv is None:
            continue
        series = str(pt.get("series", "model"))
        by_series.setdefault(series, []).append((float(xv), float(yv)))
        if pt.get("arch"):
            arch_by_series[series] = str(pt["arch"])

    for series, coords in sorted(by_series.items()):
        coords_sorted = sorted(coords, key=lambda c: c[0])
        xs = [c[0] for c in coords_sorted]
        ys = [c[1] for c in coords_sorted]
        marker, linestyle = _ARCH_STYLE.get(arch_by_series.get(series, "dense"), ("o", "-"))
        ms = 8.0 if marker == "*" else 5.5
        ax.plot(
            xs,
            ys,
            marker=marker,
            markersize=ms,
            linestyle=linestyle,
            linewidth=1.8,
            label=series,
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    if by_series:
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
