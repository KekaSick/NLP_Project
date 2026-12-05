# Core Study Specification: `$50` Focused Protocol

- **Project**: What Small Coding Models Can and Cannot Do
- **Status**: **DESIGN FROZEN FOR LOCAL PREPARATION — PAID `dev-24` AND FULL RUN ON HOLD.**
  - **Agreed (2026-12-05 — Variant A 2×2 2026 Iso-FLOPs Lineup)**:
    - Global hard cap **`$50.00 USD`** (preferred actual cash spend **`<= $30.00`**; empirical expected global spend for all 5 Variant A models on `Core-300` is **`~$7.50`**, while mathematical max-cap+20%+prior is **`$46.49 <= $50.00`**).
    - Verbatim original project promise; **`10 pp`** target detectable effect for statistical power planning (`m = 2`, Holm `α_worst = 0.025`, `n_final = 300`, carried by `qwen3.5-9b`; all other models & 2×2 Dense-vs-MoE contrasts are exploratory with 95% CIs).
    - Locked **Variant A 2×2 2026 lineup** (`R = 1`, all 4 open models at `N = 1` greedy + `N = 16` cached pool + `2` self-tests, non-thinking `2048` cap):
      - **Tier 1 (`~10–12B` active)**: **`qwen/qwen3.5-9b`** (`small_primary`, Dense `9.65B / 7.17B` non-emb, `2026-03`, `deepinfra/bf16/flex`) vs. **`nvidia/nemotron-3.5-super-vl`** (`small_secondary`, Sparse MoE `120B / 12B` active, `2026-10`, `darkbloom/nvfp4`).
      - **Tier 2 (`~21–31B` active)**: **`google/gemma-4-31b-it`** (`small_secondary`, Dense `31.3B / 29.9B` non-emb, `2026-04`, `coreweave/fp4`) vs. **`tencent/hy3`** (`small_secondary`, Sparse MoE `295B / 21B` active, `2026-07`, `tencent/fp8`, `supports_top_p: false`).
      - **Frontier Reference (`N = 1`)**: **`openai/gpt-6.1-sol`** (`openai/flex`, `12k` native output cap, `reasoning_effort: medium`, `0/24` truncations verified on `dev-24`).
    - `BigCodeBench-Hard` single prompt variant: **`Complete`** (uniform 3-regime visible + self-test comparison).
    - Separate configs and physical run directories: `configs/exp_dev_24.yaml` (`runs/exp-dev-24-2026/`) and `configs/exp_core_300.yaml` (`runs/exp-core-300-2026/`), strictly excluding all 15 legacy pilot tasks and keeping `dev-24 ∩ Core-300 = ∅`.
  - **Still Gated (ON HOLD)**: Paid `dev-24` delta check for the 3 newly added Variant A models (`~$0.40`) and paid `Core-300` launch (`~$6.67` empirical expected) require explicit user authorization.
- **Owner**: Gemini 4 Neon (high thinking) — *advisory sanity check by GPT-6.1 Sol; final authority rests with the user*
- **Date**: `2026-12-04`
- **References**:
  - Domain vocabulary & ADRs: [GLOSSARY.md](../../GLOSSARY.md), [ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md), [ADR-0003](../adr/0003-paired-benchmark-suite-and-docker-sandbox.md), [ADR-0004](../adr/0004-offline-matrix-selection-and-cost-accounting.md), [ADR-0005](../adr/0005-two-tier-error-taxonomy-and-solvability-terminology.md)
  - Prior power & cost analysis: [statistical-power-and-cost.md](../research/statistical-power-and-cost.md), [budget-30-usd.md](../research/budget-30-usd.md)
  - Reproducible `$50` budget & power numbers: [core-study-50-usd-budget.json](../research/core-study-50-usd-budget.json) (computed via [power_budget_analysis.py](../../scripts/research/power_budget_analysis.py) on 2026-12-04 verified OpenRouter rates)
  - Legacy broader protocol (optional/future expansions preserved, not the core commitment): [experiment-protocol-and-pipeline.md](experiment-protocol-and-pipeline.md)

---

## 1. Original Project Promise & Deliverable Mapping

> **Verbatim project promise**: *"We plan to compare small coding models on programming tasks and analyze the types of errors they make, such as syntax errors, incorrect logic, and misunderstanding the specification. Our main research question is: to what extent can generating multiple solutions and selecting one using tests improve the performance of small models compared to a single attempt by a larger model? We will compare the approaches in terms of correctness and computational cost, using separate tests for final evaluation."*

| Promised Clause | Concrete Core Deliverable |
| --- | --- |
| **Compare small coding models on programming tasks** | **2 small open-weight models** (`<= ~80B` dense or `<= ~80B` active MoE): proposed primary **`qwen/qwen3.5-9b`** (`9.65B` total / `7.17B` non-emb dense) + secondary **`nvidia/nemotron-3.5-lightning`** (`30B` total / `3B` active MoE) across **3 programming regimes** (`HumanEval+`, `BigCodeBench-Hard`, `LiveCodeBench` newest shards). |
| **Multiple solutions + test-based selection vs. same-small `N=1` and single-attempt larger model** | Per small model: `1` greedy `N=1` **Attempt** + `1` cached **Candidate Pool** of `N=16` sampled **Candidates** + `2` **Self-Generated Tests** calls (`19` calls/task/model). Plot correctness vs. **`N ∈ {1, 2, 4, 8, 16}` offline from the single cached pool** (zero reruns per `N`). Compare on identical tasks against **1 strong operational frontier reference at `N=1`** (native reasoning preserved, not crippled to 4k). |
| **Compare correctness and computational cost** | Report held-out pass rate with paired counts `(n10, n01)` and 95% CIs alongside full **Computational Cost**: code-generation + self-test synthesis + charged retries/failed calls, reasoning tokens counted **once** inside output tokens, verified API USD, token breakdowns (input/output/reasoning), wall-clock latency (API vs. local Docker sandbox), and active inference FLOPs **only** where active parameters are publicly documented (never against closed frontier models). |
| **Analyze types of errors (syntax, incorrect logic, spec misunderstanding)** | **Tier 1** (100% automated execution/AST classification + **Generation Miss** vs. **Selection Failure**, strictly separating `infra_error`, refusals, empty, and truncated outputs) + **Tier 2** (**48–60 case** blinded manual semantic audit with written rubric and evidence quotes; human time separate from API budget; **$0 paid LLM-judge**). |
| **Separate tests for final evaluation** | Strict architectural isolation ([ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md)) between **Selection Tests** (`native_visible`, `self_generated`, `combined`) and held-out **Final Evaluation Tests**. Freeze task manifest, hypotheses, and primary **Selection Policy** before inspecting any held-out outcomes. |

---

## 2. Proposed Core Experimental Design (`Core-300`, `R = 1`)

### 2.1 Models & Operational Roles (PROPOSED — Subject to User Sign-Off)

1. **Small Multi-Candidate Models (`<= ~80B` dense or `<= ~80B` active MoE; 2 models required by plural promise)**:
   - **Primary small model (`small_primary`)**: `qwen/qwen3.5-9b` — Dense (`9.65B` total / `7.17B` non-emb active), OpenRouter `deepinfra/bf16/flex` (`$0.08/$0.12` per 1M; std `deepinfra/bf16` `$0.10/$0.15`), non-thinking mode (`max_output_tokens = 2048`). Carries the predeclared confirmatory contrasts.
   - **Secondary small model (`small_secondary`)**: `nvidia/nemotron-3.5-lightning` — Sparse MoE (`30B` total / `3B` active, headline counts), OpenRouter `darkbloom/int4` (`$0.02/$0.096` per 1M; std `deepinfra/bf16` `$0.06/$0.16`), non-thinking mode (`max_output_tokens = 2048`). Provides cross-family / dense-vs-MoE generalizability at minimal cost (`~$0.80` central / `~$1.72` max-cap+20% across 324 tasks).
   - **Optional 3rd small model (`meta-llama/llama-3.3-70b-instruct`, `70.6B/69.5B` dense, `$0.10/$0.32`)**: **Deferred / NOT in baseline commitment.** Eligibility under `<=80B` does not obligate testing a 70B–80B model. Add *only* if `dev-24` usage validation confirms ample cash reserve and the user explicitly opts in (adds `+$2.94` central / `+$6.17` max-cap+20% at `N=16` on 324 tasks).
2. **Larger / Stronger Operational Frontier Reference (`large_frontier`, `N = 1`)**:
   - **Terminology & transparency**: Closed frontier models do not publish verified parameter counts; we label this model an **operational stronger/frontier single-attempt reference**, never assert parameter/FLOPs ratios against it, and never equate workflow development agents with experimental baselines automatically.
   - **Native reasoning preserved**: Do **not** silently cap frontier output at `4k` just to fit budget; budget for native output+reasoning at **`12k` (`12,288`) or `16k` (`16,384`)** (or `8k` under standard-tier fallback), billing reasoning tokens **once** inside `completion_tokens` (OpenRouter semantics verified 2026-12-04).
   - **Proposed candidates (pick 1 and freeze effort/cap after `dev-24` truncation check)**:
     - **Candidate A (Recommended for headroom)**: `openai/gpt-6.1-sol` via `openai/flex` (`$1.00/$5.00`; std `$2.00/$10.00`), native `12k` or `16k` output cap. *Verification required*: confirm coding benchmark strength at chosen `effort` (`medium`/`high`) vs. Vals `max`/128k, and patch adapter to omit unsupported `temperature`/`top_p`.
     - **Candidate B (Alternative)**: `google/gemini-4-neon` via `google-ai-studio/flex` (`$1.50/$7.50`; std `$3.00/$15.00`), native `12k` output cap on `300+24` (or `16k` via `250+20` fallback). Listed strictly as an experimental reference option, distinct from its development-agent role.
     - **Candidate C (Standard-tier fallback if `flex` is throttled/unavailable)**: `openai/gpt-6.1-sol` (`openai` std, `$2/$10`) or `anthropic/claude-sonnet-5.5` (`anthropic` std, `$2/$10`) at `8k` cap (`300+24`) or `12k` cap (`250+20`).

### 2.2 Benchmark Split, Preexisting Exclusions & Contamination Limits

- **Single final sweep (`R = 1`), one prompt variant per task** (zero prompt-clustering Kish loss; every task is an independent cluster).
- **Mandatory exclusion of preexisting pilot tasks**: `runs/exp-main-2026/` already generated and evaluated **15 unique underlying tasks** (`20` instances: `5` HumanEval+ [`HumanEval/0,1,10,100,101`], `5` BigCodeBench-Hard [`BigCodeBench/1004,1006,1012,1013,1015`], `5` LiveCodeBench [`3656,3677,3684,3692,3714`]). All 15 are **strictly excluded** from both `dev` and confirmatory sets.
- **Disjoint splits from existing 3 benchmark families (no new datasets needed)**:

| Split | HumanEval+ (159 fresh) | BigCodeBench-Hard, 1 variant* (143 fresh) | LiveCodeBench newest `test5+test6` (337 fresh) | Total Unique Tasks | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| **Dev / Preflight (`dev-24`)** | `8` | `8` | `8` (`3E/3M/2H`) | **`24`** | Integration, truncation, token-length, and ledger reconciliation check **only**; excluded from confirmatory results. |
| **Confirmatory (`Core-300`)** | `60` | `120` | `120` (`40E/40M/40H`) | **`300`** | Untouched final evaluation set (anti-ceiling rebalanced after `scientific-critical-thinking` audit); manifest frozen before held-out execution. |

*\*`BigCodeBench-Hard` single variant: `Complete` (docstring + parseable `>>>` examples, uniform 3-regime selection comparison) OR `Instruct` (0 visible tests, isolates self-generated tests) — freeze one variant before manifest lock; never include both in the primary 300-task denominator. Keeping all 3 regimes is cheap here (adding a 3rd regime does not increase total task count); fallback to 2 regimes (`BigCodeBench-Hard` + `LiveCodeBench`) is unnecessary unless Docker image issues block one benchmark.*
- **Deduplication & contamination limitations (explicit)**: `HumanEval+` (2021/2023) and `BigCodeBench-Hard` (2024) carry non-zero pretraining contamination risk for 2025–2026 models, and intra-benchmark near-duplicates are not removed beyond official upstream task IDs. `LiveCodeBench` is restricted to the newest available shards (`test5+test6`, Sep 2024–Apr 2025) with `contest_date` and `platform` logged for contamination-sensitivity reporting.

### 2.3 Selection, Offline `N` Curves & Statistical Plan

- **Single cached pool**: For each `(small model, task)`, generate `1` greedy `N=1` (`T=0.0`), `N=16` sampled (`T=0.7, top_p=0.95`), and `2` self-test calls (`T=0.4`, deduplicated/AST-validated to 5–10 tests). Build the cached `16 × M` **Execution Matrix** in Docker and evaluate **`N ∈ {1, 2, 4, 8, 16}` offline** (zero extra API calls; `N=1` exact over all 16 draws + greedy `N=1` reported separately; `N ∈ {2, 4, 8}` via 200 seeded subsamples without replacement).
- **Predeclared primary selector**: `codet_sqrt` ($|T_x| \times \sqrt{|S_x|}$) on `combined` (`native_visible ∪ self_generated`) at `N=16`, with frozen deterministic fallback (`candidate 0` + explicit `fallback_reason` flag) if `M_valid = 0` or `max |T_x| = 0`. Offline ablations (`pass_count_first`, `pass_count_tieset`, `mbr_exec`, `native_visible`-only, `self_generated`-only) are descriptive/exploratory.
- **Confirmatory hypotheses (`m = 2` predeclared contrasts, Holm-Bonferroni `alpha_worst = 0.025`, two-sided exact conditional McNemar on `n_final = 300`)**:
  1. **`C1` (Selection Gain)**: `qwen3.5-9b @ N=16 (codet_sqrt, combined)` vs. `qwen3.5-9b @ N=1 (Greedy)`.
  2. **`C2` (Frontier Reference Gap)**: `qwen3.5-9b @ N=16 (codet_sqrt, combined)` vs. `Frontier @ N=1 (native)`.
  *(Alternative if user prefers `m = 1`: predeclare `C2` confirmatory at `alpha = 0.05` and report `C1` with counts + 95% CI, or vice versa.)*
- **Conditional exact McNemar power for `10 pp` effect** (from [core-study-50-usd-budget.json](../research/core-study-50-usd-budget.json)):

| Confirmatory `n_final` | `m = 1` (`α=0.05`): Power @ `q=.20 / .30 / .40` | `m = 1` MDE80 (`q=.20/.30`) | `m = 2` (`α_Holm=.025`): Power @ `q=.20 / .30 / .40` | `m = 2` MDE80 (`q=.20/.30`) | Approx. 95% CI half-width (`q=.20/.30`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `250` *(fallback)* | `94.21% / 80.31% / 67.70%` | `7.89 / 9.66 pp` | `89.95% / 71.75% / 57.11%` | `8.67 / 10.62 pp` | `±5.54 / ±6.79 pp` |
| **`300` *(recommended)*** | **`97.36% / 87.36% / 76.06%`** | **`7.21 / 8.82 pp`** | **`95.10% / 80.69% / 66.61%`** | **`7.93 / 9.71 pp`** | **`±5.06 / ±6.20 pp`** |
| `350` | `98.84% / 92.09% / 82.68%` | `6.67 / 8.17 pp` | `97.68% / 87.07% / 74.42%` | `7.34 / 8.99 pp` | `±4.69 / ±5.74 pp` |
| `389` | `99.39% / 94.57% / 86.56%` | `6.33 / 7.76 pp` | `98.71% / 90.73% / 79.41%` | `6.97 / 8.53 pp` | `±4.44 / ±5.44 pp` |

- **Statistical discipline**:
  - `n_final = 300` is the smallest clean balanced split clearing **80% exact power at `10 pp` for `m = 2` up to `q = 0.30`** (exact minimum `n = 296`).
  - True `q` and `ICC` are **unknown**; `dev-24` cannot precisely estimate `q` or `ICC`, so power remains strictly conditional on `q`.
  - All other models (`nemotron-3.5-lightning`), offline `N` points, selectors, and benchmark strata (`100/100/100`) are **exploratory** — report exact counts and 95% CIs without claiming multiplicity-adjusted significance.
  - **Failure to reject `C2` (`p >= α`) is NOT evidence of equality or non-inferiority**; always report `(n10, n01)`, point estimate $\hat{\Delta}$, and 95% paired CI. The original promise does not require proving `2 pp` equivalence.

### 2.4 Error Analysis Protocol (Preserved in Core, `$0` API Cost)

1. **Tier 1 (100% Automated, Execution-Derived)**:
   - Program outcomes: `L0_pass`, `L1_syntax_or_format`, `L2a_import_or_api_error`, `L2b_runtime_exception`, `L2c_timeout_or_resource`, `L3a_wrong_answer_passed_selection`, `L3b_wrong_answer_failed_selection`.
   - **Strictly separated non-program / completion-boundary outcomes** (never merged into `L1_syntax_or_format`): `infra_error` (Docker/harness/API failure, excluded from accuracy denominator and reported separately), `policy_refusal`, `empty_completion`, and `truncated_completion` (`finish_reason == "length"`).
   - Task-level decomposition on matched subset draws `S`: **Generation Miss** (`Oracle Pass@N = 0`, labeled *no success observed at budget N*) vs. **Selection Failure** (`Oracle Pass@N = 1`, selected candidate fails held-out, flagging `confident_wrong_consensus`).
2. **Tier 2 (Blinded Manual Semantic Audit — `48–60` Cases, `$0` API Cost)**:
   - Export a deterministic, seed-locked (`seed=2026`) stratified sample of **`60` failing cases** (minimum `48`: e.g., `20` per benchmark across small-model failures, stratified across `L3a/L3b/L2` and `Generation Miss` vs. `Selection Failure`) with model IDs and selector metadata hidden in `tier2_blinding_key.csv`.
   - Classify each case with **explicit evidence** (prompt quote, code snippet/diff, held-out failure trace — never inferred from failed tests alone) into mutually exclusive primary causes: `spec_misunderstanding`, `algorithmic_or_logic_error`, `missing_edge_case`, `api_or_library_misuse`, `faulty_self_generated_tests`, `syntax_or_incomplete`.
   - **Adjudication & effort**: If a second human annotator is available, double-code an overlapping **`15–20` case** subset and report Cohen's $\kappa$ + adjudicated consensus; otherwise report single-annotator limitation alongside per-case evidence notes. Estimated human effort (**~3–5 hours**) is tracked separately from the `$50` API budget. No paid LLM-as-a-judge is needed.

---

## 3. `$50` Budget Projections, Reserve & Pre-Heldout Fallbacks

All figures include **`$0.25354573`** prior cash spend (`runs/exp-main-2026/cost_ledger.jsonl`; remaining cash ceiling **`$49.7465`**), `1` greedy + `16` sampled + `2` self-test calls per small model, and `1` frontier call per task (`R = 1`). Full breakdown: [core-study-50-usd-budget.json](../research/core-study-50-usd-budget.json).

| Scenario (`small` + `frontier`, `final + dev`) | Total Calls | Dev Split (Cent / Max+20%) | **Central Global** (`+5%` retry) | **High-Avg Global** (`+20%`) | **Max-Cap Base +20%** *(conditional)* | **Reserve Below `$50`** *(at Max+20%)* | Status / Role |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`Core-300` Sol flex `12k`** (`9B+MoE3B`, `300+24`) | `12,636` | `$0.93 / $2.16` | **`$12.83`** | `$28.05` | **`$29.44`** | **`+$20.56`** | **Recommended (high headroom)** |
| **`Core-300` Sol flex `16k`** (`9B+MoE3B`, `300+24`) | `12,636` | `$1.18 / $2.75` | **`$16.23`** | `$36.01` | **`$37.40`** | **`+$12.60`** | **Recommended (16k native cap)** |
| **`Core-300` Neon flex `12k`** (`9B+MoE3B`, `300+24`) | `12,636` | `$1.32 / $3.07` | **`$18.05`** | `$40.22` | **`$41.73`** | **`+$8.27`** | **Alternative frontier (`12k`)** |
| *Fallback*: `250+20` Neon flex `16k` (`9B+MoE3B`, `m=1`) | `10,530` | `$1.41 / $3.30` | `$19.33` | `$43.52` | `$44.77` | `+$5.23` | Pre-heldout fallback if Neon needs `16k` |
| *Fallback*: `300+24` Sol/Sonnet **std `8k`** (`9B+MoE3B`) | `12,636` | `$1.27 / $2.97` | `$17.47` | `$38.12` | `$40.32` | `+$9.68` | If `flex` unavailable & `8k` suffices |
| *Fallback*: `250+20` Sol/Sonnet **std `12k`** (`m=1`) | `10,530` | `$1.48 / $3.46` | `$20.27` | `$45.08` | `$46.91` | `+$3.09` | If `flex` unavailable & `12k` needed |
| *Sensitivity*: `300+24` `9B+70B` + Sol flex `16k` | `12,636` | `$1.34 / $3.08` | `$18.33` | `$39.37` | `$41.85` | `+$8.15` | Swapping 2nd small to `70B` dense |
| *Deferred 3rd small*: `300+24` `9B+MoE3B+70B` + Sol flex `16k` | `18,792` | `$1.40 / $3.21` | `$19.16` | `$40.68` | `$43.57` | `+$6.43` | Optional only post-`dev-24` validation |
| *Deferred 3rd small*: `300+24` `9B+MoE3B+70B` + Neon flex `12k` | `18,792` | `$1.54 / $3.53` | `$20.98` | `$44.89` | `$47.90` | `+$2.10` | Tight headroom — defer |
| *Deferred 3rd small*: `250+20` `9B+MoE3B+70B` + Neon flex `16k` | `15,660` | `$1.59 / $3.68` | `$21.78` | `$47.41` | `$49.92` | `+$0.08` | Almost no headroom — do not commit |

*Token assumptions*: **Central** = small `700 in / 1,200 out`, frontier `700 in / 4k–8k out` (half of cap), `+5%` retries. **High-Avg** = small `1,200 / 1,600`, frontier `1,200 / full cap`, `+20%`. **Max-Cap Base +20%** = every call saturates configured caps (`1,800 in`, `2,048` small out, `8,192 / 12,288 / 16,384` frontier out) `+20%` contingency.

- **No fake guarantee**: `Max-Cap Base +20%` is a conditional operational projection, **not** a mathematical worst-case guarantee (`max_retries = 3` allows up to 4 billed dispatches on ambiguous timeouts, and upstream prices can change). The `$50.00` hard cap stops charges cleanly if exceeded; the **`dev-24` readiness gate** prevents launching an infeasible main job.
- **Pre-heldout fallback ladder** (decided strictly after `dev-24`, **before** touching confirmatory held-out outcomes):
  1. If `dev-24` shows frontier truncation `> 5–10%` at `12k` (e.g., on `gemini-4-neon`), raise cap to `16k` and step `n_final` from `300` -> `250` (`m=1` primary contrast) or switch frontier to `gpt-6.1-sol (flex, 16k)` (`$37.40` max+20% on `300+24`).
  2. If `flex` endpoints throttle/fail persistently on `dev-24`, move to `standard` fallback (`300+24` at `8k` or `250+20` at `12k`) and optionally trim the secondary small model's pool `N=16 -> N=8`.
  3. Never silently shrink frontier output below its validated non-truncating cap to squeeze in extra secondary models.
- **Non-API costs (separate from `$50` API cash)**: OpenRouter card top-up fee (`~5.5%`), local Docker sandbox execution (`~12,312` small + `324` frontier candidate evals ≈ `1–4` CPU-hours on local PC), and manual Tier-2 audit (`~3–5` human hours).

---

## 4. Scope Boundaries: Preserved Core vs. Deferred Expansions

Existing broader implementation/docs in the repository are **preserved** (not deleted) and explicitly marked **optional / future work** outside this `$50` core study:

| Preserved in `$50` Core Study | Deferred / Removed from Core Proposal (Keep Code/Docs as Optional/Future) |
| --- | --- |
| 2 small models (`9B` dense + `3B`-active MoE), `N=1` greedy + `N=16` pool + `2` self-test calls | 11-model dense/MoE ladder (`8B Granite`, `27B`, `31B`, `120B/12B`, `295B/21B`, `550B/55B`) |
| 1 operational frontier reference (`N=1`, native `12k/16k` cap) | Multiple frontier baselines (`Claude Opus 5.5`, `Qwen4-Max` quota, `gpt-6-luna` mislabeled as frontier) |
| Offline `N ∈ {1, 2, 4, 8, 16}` curves + `codet_sqrt` primary (`pass_count`/`mbr_exec` offline) | Sequential iterative **Repair Trajectories** (`repair` stage) |
| Stratified 3-regime `300` confirmatory + `24` dev tasks (`1` prompt variant/task, `R=1`) | Paired `Instruct+Complete` duplication on BCB-Hard; `R=3/5` multi-seed full sweeps; `120×3` calibration split |
| Tier-1 execution taxonomy (with refusal/truncation/infra separation) + `48–60` case blinded Tier-2 audit | Elaborate Tier-1.5 AST reward-hacking audit; `150`-case repair-weighted Tier-2 packet; paid LLM-as-a-judge |
| Single-mode small models (`non-thinking`) vs. native frontier `N=1` | Internal `LiveCodeBench` thinking ablations on small/mid models (`enable_thinking_ablation`) |

---

## 5. Pipeline Readiness Criteria & Acceptance Checklist (Before Lifting Hold)

Local engineering and fixture tests below require **$0 API spend** and no extra launch approval; **paid `dev-24` and main runs remain ON HOLD** until all local criteria pass and the user approves launch.

- [x] **1. Per-model protocol, parameter & native-reasoning support** (`config.py`, `schemas.py`, `adapter.py`, `preflight.py`):
  - Add per-model `max_output_tokens`, `reasoning_mode` (`none` | `native`), `reasoning_effort`, and optional `pool_size` to config/lock schemas.
  - Omit `temperature` / `top_p` in `build_chat_payload` whenever an endpoint's `supported_parameters` excludes them (required for `gpt-6.1-sol`, `claude-sonnet-5.5`).
  - Support native-reasoning preflight probes without raising `ValueError` on `reasoning_tokens > 0`, while still enforcing `reasoning_tokens == 0` for non-thinking small models.
- [x] **2. Reproducible caching & completion-boundary telemetry** (`cache_key.py`, `generation/runner.py`, `schemas.py`):
  - Include `replicate_idx` (and full effective `reasoning_config`) in `CacheKeyInput` so distinct replicates or settings can never replay an identical cached draw as a new seed; verify distinct `sample_idx` never collide.
  - Record `finish_reason` (`stop` | `length` | `content_filter` | `other`) and explicit refusal/empty/truncation status on `CandidateRecord` instead of conflating refusals or truncations with `L1_syntax_or_format`.
- [x] **3. Atomic reconciled cash ledger across stages & retries** (`budget.py`, `preflight.py`):
  - Exclude `subscription_quota` list-USD records from cash spend totals on ledger reload (`AtomicBudgetLedger.__init__`), and reconcile prior cash spend (`$0.25354573`) inside `preflight`'s budget gate against `hard_cap_usd`.
  - Enforce single-writer/file locking across CLI stages and log retry attempts with exact per-attempt cash charges.
- [x] **4. Sandbox isolation & error separation** (`docker_runner.py`, `errors.py`):
  - Verify pinned Docker image digests (`--network=none`, `--read-only`, CPU/memory/PID/timeout caps), zero host execution of model code, and clean separation of `infra_error`, `policy_refusal`, `empty_completion`, and `truncated_completion` from `L1–L3` program errors.
- [x] **5. Local fixture E2E & zero-leakage verification (`$0` API spend)**:
  - Pass static + runtime `ADR-0002` isolation tests confirming zero held-out access in `selection/` and `datasets/selection.py`.
  - Pass full CLI dry-run on local fixtures verifying cached `N ∈ {1, 2, 4, 8, 16}` offline curves, exact McNemar + 95% CI output on `1`-variant independent tasks, pilot exclusion enforcement, and blinded `48–60` case Tier-2 packet export.
  - Verified on `2026-12-05` (commits `3046591` & `8c43a27`): **`87/87`** `pytest` tests + `ruff check src tests` passed; `dev-24` (`24` tasks) and `Core-300` (`300` tasks, `60 HE+ / 120 BCB-Hard Complete / 120 LCB 40E-40M-40H`) manifests materialized locally from `data_cache/` with `pilot ∩ dev-24 ∩ Core-300 = ∅`, `0` empty held-out suites, and **`74/74`** required BigCodeBench libraries verified inside pinned `bigcodebench/bigcodebench-evaluate@sha256:a3cd34ec...`.
- [x] **6. `dev-24` paid preflight gate — full Variant A lineup** *(completed `2026-12-05` — actual spend **`$0.4501`** cash across all 5 models)*:
  - Executed `dev-24` disjoint tasks (`runs/exp-dev-24-2026/`): **`1,656` candidates** (`4×17×24 + 24`), **`0/1,656` `infra_error`** (`891 pass / 698 fail / 67 timeout`), **`0` API retries**, **`max_reas = 0`** on all 4 open models, and **`0/24` (`0.0%`)** `gpt-6.1-sol` truncations at `12k` cap (max `4,148` total / `3,106` reasoning tokens).
  - Empirical `Core-300` cash extrapolation for all 5 Variant A models: **`~$5.63`** incremental (**`~$6.36`** global incl. `$0.731` prior cash spend across legacy pilot + `dev-24`), well below the `$30.00` target; mathematical max-cap+20%+prior ceiling = **`$46.82 <= $50.00`**.
- [x] **7. Final comprehensive pipeline audit (`scientific-critical-thinking` + GPT-6.1 Sol advisory sanity check)** *(completed `2026-12-05`, commits `3046591` & `8c43a27`)*:
  - Fixed BigCodeBench doctest parser (`selection.py`), stateful + helper-function self-test extractor (`extract.py`), `Solution()` method binding + multi-statement MBR instrumentation (`matrix.py`), seeded HumanEval+ sampling & `60/120/120` anti-ceiling rebalance (`prepare.py`, `exp_core_300.yaml`).
  - Fixed prompt `v1.1` (`prompts.py`) forbidding verbose CoT inside code comments/docstrings (`92.8%` of `dev-24` `2048`-token truncations were smuggled comment-CoT), cross-process budget reservation persistence (`budget.py` `.reservations.json`), strict HumanEval+ int/bool/float comparator (`heldout_eval.py`), MBR-EXEC crash exclusion (`docker_runner.py`, `policies.py`), primary `combined` plotting + confirmatory `C1`/`C2` Holm-Bonferroni (`analysis_tier`, `holm_adjusted_p`) + sampled-only `sandbox_duration_ms` & `aggregate_api_latency_ms` + Tier-2 blinding & `stderr_tail[-500:]` (`analysis/runner.py`), and full LaTeX escaping (`pareto.py`).
  - Final verdict: **GO** for serial `Core-300` launch once the user explicitly authorizes paid execution.

---

## 6. Resolved Core Choices & Remaining Launch Gates

1. **Frontier `N=1` model & output cap (RESOLVED)**: **`openai/gpt-6.1-sol` (`openai/flex`, `12k` native output cap, `reasoning_effort: medium`)** — verified on `dev-24` with `0/24` truncations (`max_out = 4,148`), `87.5%` accuracy, and `$0.066` spend (`~$0.83` extrapolated on `Core-300`).
2. **2×2 Iso-FLOPs 2026 Open-Weight Lineup (RESOLVED — Variant A, all `N=1+16` + 2 self-tests)**:
   - **Tier 1 (`~10–12B` active)**: **`qwen/qwen3.5-9b`** (`small_primary`, Dense `9.65B/7.17B`, `deepinfra/bf16/flex`) vs. **`nvidia/nemotron-3.5-super-vl`** (`small_secondary`, MoE `120B/12B`, `darkbloom/nvfp4`).
   - **Tier 2 (`~21–31B` active)**: **`google/gemma-4-31b-it`** (`small_secondary`, Dense `31.3B/29.9B`, `coreweave/fp4`) vs. **`tencent/hy3`** (`small_secondary`, MoE `295B/21B`, `tencent/fp8`, `supports_top_p: false`).
   - Empirical expected `Core-300` cash across all 5 models: **`~$5.63`** (`~$6.36` global incl. `$0.731` prior spend); mathematical max-cap+20%+prior **`$46.82 <= $50.00`**.
3. **Confirmatory contrasts (RESOLVED)**: **`m = 2`** on `small_primary` (`C1`: `qwen3.5-9b@16 vs. qwen3.5-9b@1 Greedy`; `C2`: `qwen3.5-9b@16 vs. gpt-6.1-sol@1`, both under primary regime `combined` + `codet_sqrt`, Holm `α_worst = 0.025`, `80.69%–95.10%` exact McNemar power at `10 pp` for `q = .30/.20`). Exported with `analysis_tier=confirmatory` and `holm_adjusted_p` in `paired_contrasts.csv`; all other contrasts are tagged `exploratory`.
4. **`BigCodeBench-Hard` single prompt variant & split balance (RESOLVED)**: **`Complete`** (`120` confirmatory + `8` dev tasks), paired with `60` `HumanEval+` and `120` `LiveCodeBench` (`40E/40M/40H`) = `300` independent clusters (anti-ceiling rebalance per `scientific-critical-thinking` audit; Kassis et al., 2026, *Scientific Agent Skills*, `arXiv:2609.00065`).
5. **Explicit methodological scope boundaries (from `scientific-critical-thinking` audit)**:
   - `C2` (`qwen3.5-9b@16` non-thinking under `2,048`-token cap vs. `gpt-6.1-sol@1` native `medium` reasoning under `12k` cap) evaluates external test-time compute against a realistic native-reasoning frontier baseline (not a pure parameter-count ablation).
   - Active FLOPs (`2 · N_active · tokens`) is an approximate theoretical axis unadjusted for quantization (`bf16` / `fp8` / `fp4` / `nvfp4`), which is logged alongside every model in all tables.
   - `pareto_cost.csv` reports USD, FLOPs, tokens, `aggregate_api_latency_ms` (sum of request latencies, not wall-clock), sampled-only `sandbox_duration_ms`, `usd_per_task`, `usd_per_solved_task`, and `cost_multiplier_vs_greedy`, summing all retried charges per `cache_key`; `tier1_errors.csv` stratifies by `scope ∈ {greedy_n1, selected_n16, pool_all}`; `paired_contrasts.csv` reports both `CodeT@16 - Greedy@1` and `CodeT@16 - Sampled@1` (isolating temperature from selection).
6. **Remaining human gate (ON HOLD)**:
   - Explicit user authorization to launch paid **`Core-300`** (`~$5.63` empirical expected, `$50.00` global hard cap).

---

## 7. Handoff & Exact `Core-300` Launch Runbook (After Explicit User Authorization)

> Note: `runs/` and `data_cache/` are gitignored. On the primary workstation, `runs/exp-core-300-2026/` is already prepared (`selection_tasks.jsonl`, `heldout_tasks.jsonl`, `datasets.lock.json`, `containers.lock.json`). On a fresh checkout, run `prepare` first (ensure `runs/exp-dev-24-2026/selection_tasks.jsonl` is present for disjoint exclusion, or pass the locked manifest).

Run paid CLI stages **serially** (one CLI process at a time, with `OPENROUTER_API_KEY` set and Docker Desktop running):

```powershell
# 0. Only if runs/exp-core-300-2026/selection_tasks.jsonl does not yet exist:
.\.venv\Scripts\nlp-eval.exe prepare --config configs/exp_core_300.yaml

# 1. Live preflight gate (verifies 5/5 endpoints, pricing, reasoning=0 on small models, budget ceiling <= $50):
.\.venv\Scripts\nlp-eval.exe preflight --config configs/exp_core_300.yaml

# 2. Paid candidate generation (4 open models x 17 + gpt-6.1-sol x 1 = 20,700 candidates):
.\.venv\Scripts\nlp-eval.exe generate --config configs/exp_core_300.yaml --max-concurrency 20

# 3. Paid self-test generation (4 open models x 2 calls x 300 = 2,400 calls):
.\.venv\Scripts\nlp-eval.exe generate-tests --config configs/exp_core_300.yaml --max-concurrency 20

# 4. Local Docker selection matrix ($0, requires Docker Desktop running):
.\.venv\Scripts\nlp-eval.exe run-matrix --config configs/exp_core_300.yaml

# 5. Offline selection decisions ($0):
.\.venv\Scripts\nlp-eval.exe select --config configs/exp_core_300.yaml --budgets 1,2,4,8,16 --subsamples 200

# 6. Post-hoc isolated Docker held-out evaluation ($0, strictly after step 5):
.\.venv\Scripts\nlp-eval.exe evaluate-heldout --config configs/exp_core_300.yaml

# 7. Paper tables, Holm-adjusted contrasts, Pareto/scaling plots, and blinded Tier-2 packet ($0):
.\.venv\Scripts\nlp-eval.exe analyze --config configs/exp_core_300.yaml --tier2-count 60
```
