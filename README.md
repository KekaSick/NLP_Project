# What Small Coding Models Can and Cannot Do

**Course Project — HSE DSBA 2026 (NLP)**  
**Team:** Makar Verzhbitskiy, Ilmir Kuzahmetov, Anastasia Podolyakina  
**Technical Report:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))

## Overview

This project investigates to what extent test-time compute—multi-sample generation (`N = 1..16`), execution-based candidate selection (`CodeT`, `MBR-EXEC`, pass-count), iterative execution-guided repair (`B = 1..5`), and 12k-token serial reasoning—improves the coding performance of small open-weight models compared to a single attempt from a frontier model (`gpt-6.1-sol`), measured jointly on **correctness**, **computational cost (API USD & active FLOPs)**, and **error taxonomy** under strict separation between selection-time tests and held-out evaluation tests.

### Benchmarks & Experimental Scope

- **Core-300 (`exp-core-300-2026`, confirmatory):** 300 disjoint Python programming tasks spanning `HumanEval+` ($n=60$), `BigCodeBench-Hard Complete` ($n=120$), and `LiveCodeBench` v6 ($n=120$, stratified 40 Easy / 40 Medium / 40 Hard), strictly excluding all 15 legacy pilot tasks and 24 `dev-24` validation tasks.
- **Evaluated Models:**
  - *Tier 1 (7–12B active):* `qwen3.5-9b` (9.65B dense, primary confirmatory model), `nemotron-3.5-super-vl` (120B / 12B active MoE)
  - *Tier 2 (21–31B active):* `tencent-hy3` (295B / 21B active MoE), `gemma-4-31b-it` (31.3B dense)
  - *Frontier Reference:* `gpt-6.1-sol` (single native `medium`-reasoning attempt, 12k token cap)
- **Add-On A (Iterative Repair & Reward-Hacking Audit):** Matched-budget sequential repair (`B = 1..5`) vs. parallel `CodeT` on `qwen3.5-9b` across `native_visible` and `self_generated` feedback, audited with Tier-1.5 AST/behavioral detectors and a blinded two-pass Tier-2 manual audit ($n=60$ failures).
- **Exploratory Follow-Up (`exp-lcb-thinking-2026`):** Isolated 12k-cap serial thinking ablation on the exact 120 frozen `LiveCodeBench` tasks across all four open-weight models.

### Headline Results

| Method | Overall (300) | BCB-Hard (120) | HE+ (60) | LCB v6 (120) | API USD | USD / Solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.5-9b` (`Greedy N=1`) | 41.3% | 27.5% | 78.3% | 36.7% | \$0.032 | \$0.00026 |
| `qwen3.5-9b` (`CodeT@16 combined`) | **52.7%** | 34.2% | 86.7% | 54.2% | \$0.560 | \$0.00355 |
| `tencent-hy3` (`CodeT@16 combined`) | 55.3% | 38.3% | 90.0% | 55.0% | \$0.614 | \$0.00370 |
| `nemotron-3.5-super-vl` (`CodeT@16`) | 58.7% | 39.2% | 90.0% | 62.5% | \$1.239 | \$0.00704 |
| `gemma-4-31b-it` (`Greedy N=1`) | 61.0% | **41.7%** | 91.7% | 65.0% | \$0.068 | \$0.00037 |
| `gemma-4-31b-it` (`CodeT@16 combined`) | 64.0% | **41.7%** | 91.7% | 72.5% | \$1.177 | \$0.00613 |
| `gpt-6.1-sol` (`Native medium N=1`) | **74.3%** | **41.7%** | **96.7%** | **95.8%** | \$0.681 | \$0.00305 |
| *Cascade (`gemma N=1 → gpt`, native gate)* | 72.3% | — | — | — | \$0.517 | **\$0.00238** |
| *Domain router (`BCB → gemma`, else `gpt`)* | **74.3%** | 41.7% | 96.7% | 95.8% | \$0.444 | **\$0.00199** |

---

## Repository Structure

```text
.
├── configs/                  # Locked YAML configs (dev-24, Core-300, LCB thinking ablation)
├── docs/
│   ├── adr/                  # Architectural Decision Records (ADR-0001..0005)
│   ├── research/             # Power/budget analysis, model lineup, Tier-2 annotation rubric
│   └── specs/                # Experiment protocol & Core-300 specification
├── paper/                    # Technical report (main.tex, main.pdf, references.bib, figures/)
├── results/                  # Lightweight aggregated CSVs, lock files, and Tier-2 audit (<1 MB)
├── scripts/                  # Paper figure reproduction, LCB task slicer, power/budget scripts
├── src/nlp_eval/             # Reproducible evaluation CLI package
│   ├── datasets/             # Pinned benchmark fetchers + isolated selection vs. heldout loaders
│   ├── gateways/             # OpenRouter adapter, SQLite cache, atomic USD budget ledger
│   ├── generation/           # Candidate pool & self-generated test runners
│   ├── repair/               # Iterative execution-guided repair trajectories
│   ├── sandbox/              # Network-disabled, read-only pinned Docker execution runner
│   ├── selection/            # Execution matrix & streaming offline selection policies
│   ├── evaluation/           # Isolated post-hoc held-out test runner
│   └── analysis/             # McNemar/Holm stats, bootstrap CIs, Pareto, Tier-1/1.5/2 audits
└── tests/                    # Unit, regression, and static AST leakage-isolation test suite
```

Raw downloaded datasets (`data_cache/`), raw model generations/caches (`runs/`), virtual environments (`.venv/`), and `.env` secrets are excluded from Git via [`.gitignore`](.gitignore). Lightweight aggregated tables and lockfiles live in [`results/`](results/).

---

## Environment Setup

### Prerequisites

- **Python:** 3.11–3.13 (project uses `3.12`, see [`.python-version`](.python-version))
- **Package manager:** [`uv`](https://docs.astral.sh/uv/) (exact resolved dependencies pinned in [`uv.lock`](uv.lock) and [`pyproject.toml`](pyproject.toml))
- **Docker:** Docker Desktop / Engine (required only for live sandboxed code execution in `run-selection-matrix`, `repair`, and `evaluate-heldout`)
- **API key:** `OPENROUTER_API_KEY` environment variable (required only to re-run paid LLM inference)
- **LaTeX (optional):** `latexmk` + `pdflatex` + `bibtex` to rebuild `paper/main.pdf`

### Install Dependencies

```bash
uv sync
```

---

## Quick Verification (Zero API Cost, No Docker Required)

Run the full unit, statistical, and leakage-isolation test suite and linter:

```bash
uv run ruff check .
uv run pytest -m "not docker"
```

Regenerate all six 300 DPI publication figures (Figures 1–6) and verify the Tier-2 semantic audit and AST reward-hacking detector validation directly from the committed `results/` tables:

```bash
uv run python scripts/build_paper_artifacts.py
```

Rebuild the technical report PDF:

```bash
make -C paper
```

---

## Data-Leakage Prevention & Split Isolation

Selection-time tests (`native_visible` + `self_generated`) and final evaluation tests (`heldout_tasks.jsonl`) are strictly separated by design ([ADR-0002](docs/adr/0002-strict-selection-vs-final-eval-isolation.md)):

- `src/nlp_eval/datasets/prepare.py` downloads benchmarks from immutable GitHub/HuggingFace revisions ([`live_fetch.py`](src/nlp_eval/datasets/live_fetch.py)), enforces strict disjointness (`legacy pilot ∩ dev-24 ∩ Core-300 = ∅`), and writes two separate manifests: `selection_tasks.jsonl` and `heldout_tasks.jsonl`.
- `src/nlp_eval/datasets/selection.py` and all generation, selection, and repair modules never import or access held-out test fields (`base_input`, `plus_input`, `private_test_cases`, `BigCodeBench` `test`, or LiveCodeBench `get_evaluation_sample()`). This invariant is verified statically by AST inspection in [`tests/test_datasets_isolation.py`](tests/test_datasets_isolation.py).
- All 18,306,000 offline selection decisions are frozen on disk (`select`) **before** `evaluate-heldout` runs inside pinned, network-disabled (`--network=none`), read-only Docker containers.

---

## Exact Commands to Reproduce Main Experiments

> **Budget notice:** Re-running all API stages from scratch requires `OPENROUTER_API_KEY` and incurs ~\$4.80 for `Core-300` (including Add-On A iterative repair) + ~\$1.07 for the `LiveCodeBench` thinking ablation. `AtomicBudgetLedger` enforces the configured `hard_cap_usd` ceiling strictly before dispatching calls.

### 1. Pull Pinned Docker Images

```bash
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
docker pull bigcodebench/bigcodebench-evaluate@sha256:a3cd34ec3840a49d6b7afb240f4bdd47c350bc5991043fd0a91773830f7cd405
```

### 2. Prepare Disjoint Benchmark Splits (No Leakage)

Run `dev-24` first so its 24 task IDs are materialized in `runs/exp-dev-24-2026/selection_tasks.jsonl` and hard-excluded when freezing `Core-300`:

```bash
uv run nlp-eval prepare-datasets --config configs/exp_dev_24.yaml
uv run nlp-eval prepare-datasets --config configs/exp_core_300.yaml
```

*(To test dataset preparation offline without network downloads, pass `--fixtures-dir <path>` to `prepare-datasets`.)*

### 3. Run Core-300 + Add-On A Iterative Repair (Serially)

```bash
export OPENROUTER_API_KEY="your-key-here"

# Verify live endpoints, zero-thinking compliance on open models, and budget cap
uv run nlp-eval preflight --config configs/exp_core_300.yaml

# Generate Greedy N=1 + Sampled N=16 pools (20,700 candidates total)
uv run nlp-eval generate --config configs/exp_core_300.yaml --subset full --max-concurrency 20

# Generate AST-validated self-tests (2 calls/task per open model)
uv run nlp-eval generate-tests --config configs/exp_core_300.yaml --subset full --max-concurrency 20

# Execute N x M selection matrix inside Docker sandbox
uv run nlp-eval run-selection-matrix --config configs/exp_core_300.yaml

# Run Add-On A iterative repair on qwen3.5-9b (B=1..5, native_visible & self_generated)
uv run nlp-eval repair --config configs/exp_core_300.yaml

# Compute and freeze offline selection decisions across N in {1,2,3,4,5,8,16}
uv run nlp-eval select --config configs/exp_core_300.yaml --budgets 1,2,3,4,5,8,16 --subsamples 200

# Run isolated post-hoc held-out evaluation strictly after selection is frozen
uv run nlp-eval evaluate-heldout --config configs/exp_core_300.yaml

# Generate summary tables, Holm-adjusted contrasts, Pareto plots, and blinded Tier-2 packet
uv run nlp-eval analyze --config configs/exp_core_300.yaml --tier2-count 60
```

### 4. Run Exploratory LiveCodeBench 12k Thinking Ablation

```bash
# Slice the exact 120 frozen LiveCodeBench tasks from Core-300
uv run python scripts/prepare_lcb_thinking_slice.py

# Preflight, generate thinking N=1 (12,288-token cap), and evaluate held-out
uv run nlp-eval preflight --config configs/exp_lcb_thinking_ablation.yaml
uv run nlp-eval generate --config configs/exp_lcb_thinking_ablation.yaml --subset full --ablation thinking --max-concurrency 20
uv run nlp-eval evaluate-heldout --config configs/exp_lcb_thinking_ablation.yaml
```

### 5. Recompute Cascade/Router, Repair-Turn CSVs & All Six Paper Figures

```bash
uv run python scripts/build_paper_artifacts.py --runs-dir runs
```

---

## AI Usage Disclosure

Generative AI coding and research assistants were used during project development:

- **Gemini 4 Neon** (primary development, analysis, and drafting agent via Antigravity / Redivo Code) assisted with protocol documentation, Python evaluation pipeline implementation, unit/leakage-isolation tests, figure-generation scripts, and LaTeX manuscript editing.
- **GPT-6.1 Sol** (advisory review agent) provided supplementary sanity checks and methodology/code reviews on specifications and pipeline artifacts.

Workflow agents were strictly separated from the locked experimental inference runs on OpenRouter (where `gpt-6.1-sol` was evaluated independently via API as the operational frontier reference baseline). All authors (Makar Verzhbitskiy, Ilmir Kuzahmetov, and Anastasia Podolyakina) reviewed, tested, verified, and take full responsibility for the methodology, code, manual Tier-2 error audit, and all reported results.
