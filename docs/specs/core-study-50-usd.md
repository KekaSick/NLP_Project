# Core Study Specification: `$50` Focused Protocol (`Core-300`, Variant A)

- **Project**: What Small Coding Models Can and Cannot Do
- **Status**: **COMPLETED (`2026-12-06`)** — `dev-24` (`$0.4501`), `Core-300` + Add-On A (`$4.8025`), and isolated `LiveCodeBench` thinking ablation (`$1.0651`) executed with zero infrastructure errors; see compiled report in `paper/main.pdf` and aggregated tables in `results/`.
- **Date updated**: `2026-12-05` (synced across all sections after `scientific-critical-thinking`, `experimental-design`, and pre-launch code-review audit of Issues #12–#15).
- **Owner**: Gemini 4 Neon (high thinking) — *advisory sanity check by GPT-6.1 Sol; final authority rests with the user*.
- **References**:
  - Domain vocabulary & ADRs: [GLOSSARY.md](../../GLOSSARY.md), [ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md), [ADR-0003](../adr/0003-paired-benchmark-suite-and-docker-sandbox.md), [ADR-0004](../adr/0004-offline-matrix-selection-and-cost-accounting.md), [ADR-0005](../adr/0005-two-tier-error-taxonomy-and-solvability-terminology.md)
  - Active configs: [configs/exp_dev_24.yaml](../../configs/exp_dev_24.yaml) (`runs/exp-dev-24-2026/`), [configs/exp_core_300.yaml](../../configs/exp_core_300.yaml) (`runs/exp-core-300-2026/`)
  - Statistical power & cost analysis: [statistical-power-and-cost.md](../research/statistical-power-and-cost.md), [budget-30-usd.md](../research/budget-30-usd.md), [core-study-50-usd-budget.json](../research/core-study-50-usd-budget.json) ([power_budget_analysis.py](../../scripts/research/power_budget_analysis.py))
  - Broader legacy protocol (optional/future expansions preserved in repo): [experiment-protocol-and-pipeline.md](experiment-protocol-and-pipeline.md)
  - Methodology appraisal skills: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. `arXiv:2609.00065`. `https://doi.org/10.48550/arXiv.2609.00065`

---

## 1. Original Project Promise & Deliverable Traceability

> **Verbatim project promise**: *"We plan to compare small coding models on programming tasks and analyze the types of errors they make, such as syntax errors, incorrect logic, and misunderstanding the specification. Our main research question is: to what extent can generating multiple solutions and selecting one using tests improve the performance of small models compared to a single attempt by a larger model? We will compare the approaches in terms of correctness and computational cost, using separate tests for final evaluation."*

| Promised Clause | Concrete `Core-300` Variant A Deliverable & Evidence Artifact |
| --- | --- |
| **Compare small coding models on programming tasks** | **4 modern 2026 cost-efficient open-weight models** across two approximate active-parameter tiers — **Tier 1 (`~7–12B` active)**: `qwen/qwen3.5-9b` (`small_primary`, Dense `9.65B / 7.17B` non-emb) & `nvidia/nemotron-3.5-super-vl` (MoE `120B / 12B` active); **Tier 2 (`~21–30B` active)**: `google/gemma-4-31b-it` (Dense `31.3B / 29.9B` non-emb) & `tencent/hy3` (MoE `295B / 21B` active) — evaluated across **3 programming regimes** (`60` `HumanEval+`, `120` `BigCodeBench-Hard Complete`, `120` `LiveCodeBench` `40E/40M/40H` = **`300` independent tasks**). `qwen3.5-9b` (`<= 10B` dense) anchors the primary small-model confirmatory claims; Tier 2 extends the open-weight cost-efficiency curve without inflating multiplicity. |
| **Multiple solutions + test-based selection vs. same-small `N=1` and single-attempt larger model** | Per open-weight model: `1` greedy `N=1` (`T=0.0`) + `1` cached **Candidate Pool** of `N=16` sampled (`T=0.7`) + `2` **Self-Generated Tests** calls (`19` calls/task/model). Evaluate **`N ∈ {1, 2, 3, 4, 5, 8, 16}` offline** over the cached `16 × M` Docker **Execution Matrix** (`codet_sqrt` primary on `combined`; `pass_count_first`, `pass_count_tieset`, `mbr_exec`, `native_visible`, `self_generated` as offline ablations). Additionally run **sequential iterative repair** (`B ∈ {1..5}` across `self_generated` & `native_visible`) on primary small model `qwen3.5-9b` to compare parallel Best-of-N voting vs. sequential test-driven mutation at matched budgets. Compare on identical 300 tasks against **`openai/gpt-6.1-sol`** (`N=1`, native `medium` reasoning, `12k` cap) in `paired_contrasts.csv` (reporting both `CodeT@16 - Greedy@1` and `CodeT@16 - Sampled@1` to separate temperature from selection). |
| **Compare correctness and computational cost** | Report held-out pass rate with paired counts `(n10, n01)`, exact McNemar p-values (Holm-adjusted for `m=2`), and 95% cluster-bootstrap CIs alongside full **Computational Cost** in `pareto_cost.csv`: code-gen + self-test + repair + charged retries, reasoning tokens counted **once** inside output tokens, verified API USD (`usd_per_task`, `usd_per_solved_task`, `cost_multiplier_vs_greedy`), token breakdowns, `aggregate_api_latency_ms` + sampled-only `sandbox_duration_ms`, and active inference FLOPs (`2 · N_active_non_emb · tokens`) **strictly among open-weight models** (never against closed frontier models). |
| **Analyze types of errors (syntax, incorrect logic, spec misunderstanding) & test-gaming** | **Tier 1** (`tier1_errors.csv`, stratified by `scope ∈ {greedy_n1, selected_n16, pool_all}`): 100% automated execution/AST classification (`L0–L3b`), **strictly separating** `infra_error`, `policy_refusal`, `empty_completion`, and `truncated_completion`, plus subset-matched **Generation Miss** vs. **Selection Failure** (`confident_wrong_consensus`). **Tier 1.5** (`reward_hacking_audit.csv`, `reward_hacking_summary.csv`, `repair_overfit_curves.png`, `repair_vs_parallel.png`): automated AST & selection-vs-heldout overfitting audit on `qwen3.5-9b` repair trajectories (`hardcoded_selection_literal`, `branch_bloat_without_generalization`, `exception_swallowing_hack`, `self_test_collusion`). **Tier 2** (`tier2_annotation_packet.csv` + `tier2_blinding_key.csv`): blinded manual semantic audit of **`60` failing cases** (`20` per benchmark, `$0` API cost) with written evidence quotes across `spec_misunderstanding`, `algorithmic_or_logic_error`, `missing_edge_case`, `api_or_library_misuse`, `faulty_self_generated_tests`, `syntax_or_incomplete`, and `test_gaming_or_hardcoding`. |
| **Separate tests for final evaluation** | Hard architectural isolation ([ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md)) verified by static AST + runtime tests (`selection/` and `datasets/selection.py` never import or read held-out fields). Disjoint manifests: `legacy pilot (15) ∩ dev-24 (24) ∩ Core-300 (300) = ∅`, frozen before held-out execution. |

---

## 2. Locked Experimental Design (`Core-300`, Variant A, `R = 1`)

### 2.1 Models, Roles & Explicit Nuisance-Factor Transparency

All 5 models run on OpenRouter with verified 2026-12-05 endpoint pins (`configs/exp_core_300.yaml`), all validated on `dev-24` (`1,656` candidates, `0` `infra_error`, `0` API retries, `max_reas = 0` on all 4 open models, `0/24` truncations on `gpt-6.1-sol`):

| Model ID | Role | Family & Release | Arch & Params (Total / Active Non-Emb) | OpenRouter Pin & Quant | Mode & Cap | Runs / Task |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5-9b` | `small_primary` *(confirmatory)* | Alibaba Qwen3.5 (`2026-03`) | Dense · `9.65B / 7.17B` | `deepinfra/bf16/flex` (`bf16`) | Non-thinking (`2,048`) | `1` greedy + `16` sampled + `2` self-tests + **iterative repair (`B=1..5`, 2 regimes)** |
| `nemotron-3.5-super-vl` | `small_secondary` *(exploratory)* | NVIDIA Nemotron 3.5 (`2026-10`) | Sparse MoE · `120B / 12B` active | `darkbloom/nvfp4` (`nvfp4`) | Non-thinking (`2,048`) | `1` greedy + `16` sampled + `2` self-tests |
| `gemma-4-31b-it` | `small_secondary` *(exploratory)* | Google Gemma 4 (`2026-04`) | Dense · `31.3B / 29.9B` | `coreweave/fp4` (`fp4`) | Non-thinking (`2,048`) | `1` greedy + `16` sampled + `2` self-tests |
| `tencent-hy3` | `small_secondary` *(exploratory)* | Tencent Hy3 (`2026-07`) | Sparse MoE · `295B / 21B` active | `tencent/fp8` (`fp8`, `top_p` omitted) | Non-thinking (`2,048`) | `1` greedy + `16` sampled + `2` self-tests |
| `gpt-6.1-sol` | `large_frontier` *(operational ref)* | OpenAI (`2026`) | Closed frontier (USD axis only) | `openai/flex` (`unknown`) | **Native `medium` (`12,288`)**, stochastic `N=1` | `1` native single attempt |

> **Important methodological boundaries (`experimental-design` & `scientific-critical-thinking`)**:
> 1. **Not a causal "Iso-FLOPs 2×2 Dense vs. MoE" ablation**: The 4 open-weight models vary simultaneously in **model family**, **serving quantization** (`bf16` / `nvfp4` / `fp4` / `fp8`), and **active parameter count** (`7.17B` vs. `12B` = `1.67×` in Tier 1; `29.9B` vs. `21B` = `1.42×` in Tier 2). Comparisons across the 4 open-weight models are **observational cross-model comparisons across two approximate active-parameter tiers**, not causal attribution of Dense vs. MoE architecture. Quantization is reported alongside every model in all tables and plots.
> 2. **Small vs. Medium open-weight terminology**: `qwen3.5-9b` (`9.65B` dense) directly satisfies the classic "small coding model" slot and carries both confirmatory tests (`C1`, `C2`). `gemma-4-31b-it` (`31.3B` dense) and `tencent-hy3` (`295B/21B` MoE) are accurately framed as *mid-size cost-efficient open-weight models* exploring whether test-time scaling also helps larger open models close the gap to a frontier baseline.
> 3. **Frontier `N=1` decoding label**: `gpt-6.1-sol` omits `temperature` and `top_p` and runs stochastic native `medium` reasoning (`reasoning_mode: native`). `analysis/runner.py` records `decoding_label = "native_medium_n1"` in `summary_accuracy.csv`, `pareto_cost.csv`, and `rhs_decoding` in `paired_contrasts.csv`, and legends display `(native medium N=1)` — never mislabeled as deterministic `Greedy T=0`.
> 4. **What `C2` actually tests**: `C2` (`qwen3.5-9b@16` non-thinking under `2,048` cap vs. `gpt-6.1-sol@1` native `medium` under `12k` cap) evaluates *external test-time compute (multi-candidate sampling + test selection) on a small open model* against a *realistic operational native-reasoning frontier baseline* — not a pure parameter-count ablation.

### 2.2 Disjoint Benchmark Splits, Anti-Ceiling Rebalance & Sampling Units

- **Independent experimental unit**: `1` unique underlying `task_id` (`R = 1`, `1` prompt variant per task → zero prompt-clustering Kish design-effect loss, zero pseudoreplication).
- **Mandatory strict exclusions**: All **15 legacy pilot tasks** (`runs/exp-main-2026/`: `HumanEval/0,1,10,100,101`, `BigCodeBench/1004,1006,1012,1013,1015`, LCB `3656,3677,3684,3692,3714`) and all **24 `dev-24` tasks** (`runs/exp-dev-24-2026/selection_tasks.jsonl`) are hard-excluded (`prepare.py` raises `FileNotFoundError` if an exclusion manifest is missing).

| Split | HumanEval+ (159 fresh) | BigCodeBench-Hard `Complete` (143 fresh) | LiveCodeBench `test5+test6` (337 fresh) | Total Unique Tasks | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| **Dev / Preflight (`dev-24`)** | `8` | `8` | `8` (`3E / 3M / 2H`) | **`24`** | Completed (`2026-12-05`); integration, truncation, token-cap, and ledger check **only**; excluded from confirmatory metrics. |
| **Confirmatory (`Core-300`)** | **`60`** | **`120`** | **`120`** (`40E / 40M / 40H`) | **`300`** | Untouched final evaluation set (anti-ceiling rebalanced to avoid diluting power on ceiling-saturated HumanEval+); frozen before held-out execution. |

### 2.3 Selection, Offline `N` Curves & Predeclared Statistical Plan

- **Primary predeclared selector**: `codet_sqrt` ($|T_x| \times \sqrt{|S_x|}$) on `combined` (`native_visible ∪ self_generated`) at `N=16`, with frozen deterministic fallback (`candidate 0` + explicit `fallback_reason` flag) if `M_valid = 0` or `max |T_x| = 0`.
- **Offline curves (`$0` extra API cost)**: `N ∈ {1, 2, 3, 4, 5, 8, 16}` computed offline from the single cached `N=16` pool (`N=1` exact across all 16 draws + `Greedy N=1` separately; `N ∈ {2, 3, 4, 5, 8}` via `200` seeded subsamples without replacement, enabling matched-budget comparison with sequential repair at `B ∈ {1, 2, 3, 4, 5}`). Offline selector/regime ablations (`pass_count_first`, `pass_count_tieset`, `mbr_exec`, `native_visible`-only, `self_generated`-only) and sequential repair contrasts are strictly **exploratory**.
- **Confirmatory family (`m = 2`, Holm-Bonferroni `α_worst = 0.025`, two-sided exact conditional McNemar on `n_final = 300`)**:
  1. **`C1` (Selection Gain)**: `qwen3.5-9b @ N=16 (codet_sqrt, combined)` vs. `qwen3.5-9b @ N=1 (Greedy)`. *(Also report `CodeT@16 - Sampled@1` exploratorily to separate temperature `T=0.7` from selection.)*
  2. **`C2` (Frontier Reference Gap)**: `qwen3.5-9b @ N=16 (codet_sqrt, combined)` vs. `gpt-6.1-sol @ N=1 (native medium)`.
- **Exact conditional McNemar power at `10 pp` effect (`n_final = 300`, `m = 2`, `α_Holm = 0.025`)**:
  - `q = 0.20`: **`95.10%`** power (`MDE80 = 7.93 pp`, 95% CI half-width `±5.06 pp`)
  - `q = 0.30`: **`80.69%`** power (`MDE80 = 9.71 pp`, 95% CI half-width `±6.20 pp`)
  - `q = 0.40`: `66.61%` power (true `q` is unknown prior to held-out; power is strictly conditional on `q`).
- **Statistical discipline**:
  - All other models (`nemotron-3.5-super-vl`, `gemma-4-31b-it`, `tencent-hy3`), intermediate `N` points, Dense-vs-MoE pairs, and per-benchmark strata (`60/120/120`) are tagged **`exploratory`** in `paired_contrasts.csv` (report exact counts and 95% CIs without claiming multiplicity-adjusted significance).
  - **Failure to reject `C2` (`p >= α`) is NOT evidence of equivalence or non-inferiority**; always report `(n10, n01)`, point estimate $\hat{\Delta}$, and 95% paired CI.
  - **`R = 1` validity**: Under super-population inference over independent tasks, paired variance $(q - \Delta^2)/n$ at `R = 1` honestly captures both between-task and within-task stochasticity (see [statistical-power-and-cost.md](../research/statistical-power-and-cost.md)).

### 2.4 Validity Threats & Methodological Boundaries (`scientific-critical-thinking` Audit)

| Validity Domain | Concrete Threat / Nuisance Factor | Mitigation & Honest Claim Limit |
| --- | --- | --- |
| **Internal Validity (Leakage)** | Held-out tests influencing selection, prompts, or thresholds. | Enforced static AST + runtime ADR-0002 checks; `dev-24 ∩ Core-300 = ∅`; `selection_decisions.jsonl` frozen before `evaluate-heldout`. |
| **Internal Validity (Confounding)** | Variant A open models differ simultaneously in family, quantization (`bf16`/`nvfp4`/`fp4`/`fp8`), and active params (`1.42×–1.67×`). | Never claim causal "Iso-FLOPs Dense vs. MoE" isolation; log quantization in every table/plot; keep `crusoe/bf16` upgrade option documented in §3.2. |
| **Construct Validity** | `C2` compares non-thinking `2,048`-cap small model against native `medium` `12k`-cap frontier; active FLOPs ignore quantization & prefill/decode bandwidth differences. | Explicitly frame `C2` as *external test-time compute vs. operational frontier*; report FLOPs strictly as approximate `2 · N_active · tokens` alongside verified USD and latency. |
| **Statistical Validity** | Multiplicity across 5 models × 3 regimes × 5 selectors; misinterpreting non-significant `p` as equality; `HumanEval+` ceiling saturation. | Predeclare `m = 2` confirmatory contrasts with Holm-Bonferroni; tag all other contrasts `exploratory`; rebalance tasks to `60/120/120`; never equate `p >= α` with equivalence. |
| **External Validity (Contamination)** | `HumanEval+` (2021/2023), `BigCodeBench-Hard` (2024), and `LiveCodeBench` `test5+test6` (Sep 2024–Apr 2025) predate 2026 model cutoffs. | Restrict LCB to newest `test5+test6` shards, log `contest_date` & `platform` for cutoff-sensitivity analysis, and explicitly state contamination limits in the paper. |
| **Measurement Validity** | Conflating refusals, empty/truncated outputs, or Docker failures with syntax errors; `HumanEval+` `plus` suite timing out valid slower code at 10s. | Separate `infra_error`, `policy_refusal`, `empty_completion`, `truncated_completion` from `L1–L3`; strict `bool/int` check on both HE+ and LCB; fail-closed empty held-out suites; `30s` suite-level timeout on HE+ `plus` (`2s` per-case cap). |

### 2.5 Error Analysis Protocol (`$0` API Cost)

1. **Tier 1 (`tier1_errors.csv`, 100% Automated)**:
   - Program classes: `L0_pass`, `L1_syntax_or_format`, `L2a_import_or_api_error`, `L2b_runtime_exception`, `L2c_timeout_or_resource`, `L3a_wrong_answer_passed_selection`, `L3b_wrong_answer_failed_selection`.
   - Strictly separated boundary/infra classes: `infra_error` (excluded from accuracy denominator and reported separately), `policy_refusal`, `empty_completion`, `truncated_completion`.
   - Stratified by `scope ∈ {greedy_n1, selected_n16, pool_all}` + subset-matched **Generation Miss** vs. **Selection Failure** (`confident_wrong_consensus`).
2. **Tier 1.5 (`reward_hacking_audit.csv`, `reward_hacking_summary.csv`, 100% Automated on `qwen3.5-9b` Repair Trajectories, `$0` extra API Cost)**:
   - Quantifies turn-by-turn `selection_pass_rate` vs. held-out `heldout_pass_rate`, `selection_overfit_rate`, and `heldout_regression_rate` across `self_generated` and `native_visible` repair regimes (`repair_overfit_curves.png`, `repair_vs_parallel.png`).
   - Static AST detectors flag `hardcoded_selection_literal`, `branch_bloat_without_generalization`, `exception_swallowing_hack`, and `self_test_collusion`.
3. **Tier 2 (`tier2_annotation_packet.csv`, Blinded Manual Audit — `60` Cases, `$0` API Cost)**:
   - Seed-locked (`seed=2026`) stratified sample of **`60` failing selected outputs** (`~20` per benchmark across `L3a/L3b/L2` and `Generation Miss` vs. `Selection Failure`), with `model_id`, `selection_regime`, and `candidate_id` isolated in `tier2_blinding_key.csv`.
   - Mutually exclusive primary causes with required evidence quotes (prompt excerpt, code snippet, `stderr_tail[-500:]`): `spec_misunderstanding`, `algorithmic_or_logic_error`, `missing_edge_case`, `api_or_library_misuse`, `faulty_self_generated_tests`, `syntax_or_incomplete`, and `test_gaming_or_hardcoding`.
   - Double-code `15–20` overlapping cases for Cohen's $\kappa$ if a second annotator is available; otherwise report single-annotator limitation alongside per-case evidence notes. Estimated human effort (~3–5 hours) is separate from API cash.

---

## 3. Verified `$50` Budget Projection & Optional Pre-Launch Add-Ons (`2026-12-05`)

### 3.1 `Core-300` Variant A Verified Rates & Budget Gate

Computed directly via `project_experiment_budget()` against live 2026-12-05 OpenRouter `/endpoints` rates and reconciled prior cash spend (**`$0.731`** across legacy pilot `$0.2535` + full Variant A `dev-24` `$0.4501` + preflight probes):

| Component (`Core-300`, 300 tasks, `R = 1`) | Live Rate (`$/1M` in/out) | Empirical Extrapolation (`dev-24 × 12.5`) | Conservative `preflight` Expected | Max-Cap Base (`1800 in / cap out`) |
| --- | ---: | ---: | ---: | ---: |
| `qwen3.5-9b` (`N=1+16` + 2 self-tests, `2048` cap) | `$0.080 / $0.120` | `~$0.55` | `$0.75` | `$2.22` |
| `qwen3.5-9b` (**Add-On A: repair**, 2 regimes, `B=1..5`) | `$0.080 / $0.120` | `~$0.17–$0.50` | `$0.17` | `$1.17` |
| `nemotron-3.5-super-vl` (`N=1+16` + 2 self-tests, `2048` cap) | `$0.060 / $0.350` | `~$1.15` | `$1.46` | `$4.70` |
| `gemma-4-31b-it` (`N=1+16` + 2 self-tests, `2048` cap) | `$0.100 / $0.340` | `~$1.25` | `$1.59` | `$5.00` |
| `tencent-hy3` (`N=1+16` + 2 self-tests, `2048` cap) | `$0.132 / $0.528` | `~$1.85` | `$2.38` | `$7.52` |
| `gpt-6.1-sol` (`N=1` native `medium`, `12,288` cap) | `$1.000 / $5.000` | **`~$0.83`** *(`$0.066` on `dev-24`)* | `$9.43` *(assumes `6k` avg out)* | `$18.97` |
| `20%` retry / in-flight contingency reserve | — | *(included in `$6.6–$10.0` range)* | `$3.16` | `$7.91` |
| Prior reconciled cash spend (`pilot` + `dev-24`) | — | `$0.73` | `$0.73` | `$0.73` |
| **Global Total (vs. `$50.00` hard cap)** | — | **`~$6.53–$6.86`** *(realistic `$6.6–$10.0`)* | **`$19.66`** | **`$48.22 <= $50.00`** |

- **Operational honesty**: `Max-Cap Base + 20%` (`$48.22`) is a conditional projection assuming no multi-retry ambiguous timeouts; `AtomicBudgetLedger` enforces `$50.00` strictly at runtime (with dead-PID stale lock/reservation recovery). Non-API costs (~5.5% OpenRouter card fee + applicable VAT, ~1–4 local Docker CPU-hours, ~3–5 human hours for Tier-2 coding) are tracked separately.

### 3.2 Add-On Status (Approved vs. Optional Pre-Launch)

1. **Add-On A — Sequential Iterative Repair & Reward-Hacking Audit on `qwen3.5-9b` — ENABLED in `configs/exp_core_300.yaml`**:
   - `enable_repair_ablation: true` on `qwen3.5-9b`; run `nlp-eval repair` before `evaluate-heldout` and `nlp-eval select --budgets 1,2,3,4,5,8,16`.
   - Cost impact: **`+$0.17–$0.50`** empirical cash (`+$0.20` conservative preflight; `+$1.40` max-cap+20% → `$48.22 <= $50.00`).
   - Value: Directly compares *parallel Best-of-N voting* vs. *sequential test-driven mutation* at matched attempt budgets `B ∈ {1..5}` and activates the implemented Tier-1.5 AST reward-hacking / hardcoding audit (`reward_hacking.py`).
2. **Optional Add-On B — Remove Tier-1 Quantization Confound (`nemotron-3.5-super-vl` → `bf16`) — NOT ENABLED (Deferred)**:
   - Optional future switch of `nemotron-3.5-super-vl` from `darkbloom/nvfp4` (`$0.06/$0.35`) to `crusoe/bf16` (`$0.10/$0.40`, live `status=0` on `2026-12-05`) so both Tier-1 models run in `bf16`.
   - Cost impact if later enabled on top of Add-On A: **`+$0.40–$0.60`** empirical cash (`+$1.15` max-cap+20% → `$49.37 <= $50.00`), plus a `~$0.05` `dev-24` delta verification on `crusoe/bf16`.

---

## 4. Scope Boundaries: Preserved Core vs. Deferred Expansions

| Preserved in `$50` `Core-300` Variant A (+ Add-On A) | Deferred / Optional (Code & Docs Preserved in Repo) |
| --- | --- |
| 4 modern 2026 open-weight models (`qwen3.5-9b`, `nemotron-3.5-super-vl`, `gemma-4-31b-it`, `tencent-hy3`) at `N=1` greedy + `N=16` pool + `2` self-tests | Legacy 11-model ladder (`granite-4.2-8b`, `nemotron-3.5-lightning`, `qwen3.5-27b`, `llama-3.3-70b`, `nemotron-3-ultra-550b`, OpenCode Go quota models) |
| 1 operational frontier reference (`gpt-6.1-sol`, `N=1` native `medium`, `12k` cap) | Multiple frontier baselines (`Claude Opus 5.5`, `Gemini 4 Neon`, `Qwen4-Max`) |
| Offline `N ∈ {1, 2, 3, 4, 5, 8, 16}` curves + `codet_sqrt` primary (`pass_count`/`mbr_exec` offline) | Multi-model repair sweeps across all 4 open models (`enable_repair_ablation` on secondary models) |
| Sequential iterative **Repair Trajectories** (`B ∈ {1..5}`, 2 regimes) & Tier-1.5 AST reward-hacking audit on primary small model `qwen3.5-9b` | `crusoe/bf16` quantization ablation on `nemotron-3.5-super-vl` *(Optional Add-On B)* |
| Stratified 3-regime `300` confirmatory (`60/120/120`) + `24` dev tasks (`1` variant/task, `R=1`) | Paired `Instruct+Complete` duplication on BCB-Hard; `R=3/5` multi-seed full sweeps; `120×3` calibration split |
| Tier-1 automated taxonomy + Tier-1.5 reward-hacking audit + `60`-case blinded manual Tier-2 audit (`$0` API) | Paid LLM-as-a-judge semantic scaling |
| Non-thinking small models vs. native frontier `N=1` | Internal `LiveCodeBench` thinking ablations (`enable_thinking_ablation`) |

---

## 5. Pipeline Readiness & Acceptance Checklist

- [x] **1. Per-model protocol, parameter & native-reasoning support** (`config.py`, `schemas.py`, `adapter.py`, `preflight.py`): Per-model `max_output_tokens`, `reasoning_mode`, `reasoning_effort`, `pool_size`, automatic omission of unsupported `temperature`/`top_p`, strict fail-fast when a pinned OpenRouter endpoint is missing (`#13`), and native-reasoning preflight probes.
- [x] **2. Reproducible caching & completion-boundary telemetry** (`cache_key.py`, `generation/runner.py`, `schemas.py`): `replicate_idx` + full effective `reasoning_config` in cache keys; `finish_reason` and `completion_status` cleanly separated from `L1_syntax_or_format`.
- [x] **3. Atomic reconciled cash ledger with crash recovery** (`budget.py`, `preflight.py`): Excludes `subscription_quota` list-USD from cash totals, reconciles prior cash ledgers, enforces cross-process `.lock` + `.reservations.json` with dead-PID stale lock/reservation auto-recovery (`#13`).
- [x] **4. Sandbox isolation & held-out harness correctness** (`docker_runner.py`, `heldout_eval.py`, `errors.py`): Pinned Docker digests (`--network=none`, `--read-only`, CPU/mem/PID/timeout caps), strict `bool/int` checks in both HumanEval+ and LiveCodeBench functional harnesses (`#13`), fail-closed empty LCB suites (`#13`), and `30s` suite-level container timeout for HumanEval+ `plus` (`2s` per-case cap, `#13`).
- [x] **5. CLI contract & cross-platform verification (`$0` API spend)** (`cli.py`, `tests/`): `generate` and `generate-tests` inherit `config.subset_mode` when `--subset` is omitted (`#12`), macOS HTTP test fixture fixed (`#14`), `ruff check .` clean (`#14`), and `pytest -m "not docker"` passing 100%.
- [x] **6. `dev-24` paid preflight gate — full Variant A lineup** *(completed `2026-12-05` — actual spend **`$0.4501`** cash across all 5 models)*: `1,656` candidates, **`0/1,656` `infra_error`** (`891 pass / 698 fail / 67 timeout`), **`0` API retries**, `max_reas = 0` on all 4 open models, and **`0/24` (`0.0%`)** `gpt-6.1-sol` truncations at `12k` cap (max `4,148` total / `3,106` reasoning tokens).
- [x] **7. Comprehensive methodology & code audit** (`scientific-critical-thinking` + `experimental-design` + GPT-6.1 Sol advisory check + Issues #12–#15 resolved).
- [ ] **8. Explicit user authorization to launch paid `Core-300`** *(ON HOLD — confirm whether to run baseline Variant A or include Optional Add-On A/B)*.

---

## 6. Exact `Core-300` Launch Runbook (After Explicit User Authorization)

> Note: `runs/` and `data_cache/` are gitignored. Ensure `runs/exp-dev-24-2026/selection_tasks.jsonl` is present before running `prepare-datasets` so `dev-24` exclusion is enforced (`prepare-datasets` fails closed if missing).

Run paid CLI stages **serially** (one CLI process at a time, with `OPENROUTER_API_KEY` set and Docker Desktop running):

```bash
# 0. Only if runs/exp-core-300-2026/selection_tasks.jsonl does not yet exist:
uv run nlp-eval prepare-datasets --config configs/exp_core_300.yaml

# 1. Live preflight gate (verifies 5/5 pinned endpoints, pricing, reasoning=0 on open models, budget <= $50):
uv run nlp-eval preflight --config configs/exp_core_300.yaml

# 2. Paid candidate generation (4 open models x 17 + gpt-6.1-sol x 1 = 20,700 candidates):
uv run nlp-eval generate --config configs/exp_core_300.yaml --subset full --max-concurrency 20

# 3. Paid self-test generation (4 open models x 2 calls x 300 = 2,400 calls):
uv run nlp-eval generate-tests --config configs/exp_core_300.yaml --subset full --max-concurrency 20

# 4. Local Docker selection matrix ($0, requires Docker daemon running):
uv run nlp-eval run-selection-matrix --config configs/exp_core_300.yaml

# 4b. Paid sequential iterative repair ablation on qwen3.5-9b (Add-On A, B=1..5, 2 regimes):
uv run nlp-eval repair --config configs/exp_core_300.yaml

# 5. Offline selection decisions ($0; includes N=3,5 for matched-budget repair comparison):
uv run nlp-eval select --config configs/exp_core_300.yaml --budgets 1,2,3,4,5,8,16 --subsamples 200

# 6. Post-hoc isolated Docker held-out evaluation ($0, strictly after step 5):
uv run nlp-eval evaluate-heldout --config configs/exp_core_300.yaml

# 7. Paper tables, Holm-adjusted contrasts, Pareto/scaling plots, and blinded Tier-2 packet ($0):
uv run nlp-eval analyze --config configs/exp_core_300.yaml --tier2-count 60
```

*(On Windows PowerShell, replace `uv run nlp-eval` with `.\.venv\Scripts\nlp-eval.exe`.)*
