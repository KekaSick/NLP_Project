# What Small Coding Models Can and Cannot Do: Test-Time Scaling, Cost-Accuracy Trade-Offs, Iterative Repair, and the Reasoning Crossover

**Status:** Final draft (populated with verified `Core-300` + Add-On A + `LiveCodeBench` Thinking Ablation + manually verified Tier-2 60-case audit; see compiled LaTeX report in `paper/main.pdf`)  
**Study IDs:** `exp-core-300-2026` (confirmatory) & `exp-lcb-thinking-2026` (exploratory follow-up)  
**Primary Artifacts:** `runs/exp-core-300-2026/analysis/`, `runs/exp-lcb-thinking-2026/analysis/`

---

## Abstract

We investigate the empirical capabilities, failure modes, and economic limits of modern small open-weight coding models when scaled at test time via multi-sample generation, execution-based candidate selection, iterative test-guided repair, and serial test-time reasoning. Across a strictly disjoint, leak-free confirmatory benchmark of **300 Python programming tasks** (`Core-300`: 60 HumanEval+, 120 BigCodeBench-Hard Complete, 120 LiveCodeBench v6 stratified 40/40/40 Easy/Medium/Hard) spanning **20,700 generated candidates**, **202,918 sandboxed selection-matrix executions**, **18,306,000 frozen offline selection decisions**, and **22,381 isolated held-out evaluations** (`0` infrastructure errors; `$4.80` total confirmatory API spend), we evaluate four 2026 open-weight models across two active-parameter tiers—`qwen3.5-9b` (9.7B dense), `nemotron-3.5-super-vl` (120B/12B active MoE), `tencent-hy3` (295B/21B active MoE), and `gemma-4-31b-it` (31.3B dense)—against a single-attempt frontier reference (`gpt-6.1-sol`, native medium reasoning, 12k token cap).

Our findings reveal four sharp boundaries:
1. **Task-domain divergence:** On library-intensive engineering tasks (`BigCodeBench-Hard`), `gemma-4-31b-it` already ties `gpt-6.1-sol` at `Greedy N=1` (**41.7% vs. 41.7%**) at **10× lower cost per task**, and all four open models reach **86.7–91.7%** on `HumanEval+`. Nearly the entire aggregate frontier gap (**−10.3 to −21.7 pp**) concentrates in competitive algorithmic reasoning (`LiveCodeBench`: **54.2–72.5%** vs. **95.8%**).
2. **Test-time scaling works, yet hits a generation ceiling and confident wrong consensus:** On primary small model `qwen3.5-9b`, `CodeT@16 (combined)` significantly outperforms `Greedy N=1` (**C1: +11.33 pp**, 95% CI `[+7.67, +15.67]`, `n10=39, n01=5`, exact McNemar $p_{\text{Holm}} < 10^{-6}$), but remains far below `gpt-6.1-sol` (**C2: −21.67 pp**, `n10=7, n01=72`, $p_{\text{Holm}} < 10^{-6}$). Across open models, **75–87%** of residual errors are *Generation Misses* (no passing candidate observed within $N=16$), while **72–100%** of *Selection Failures* stem from *Confident Wrong Consensus*.
3. **API Pareto inversion and practical cascades:** At 2026 API pricing, brute-force `CodeT@16` makes all four open models **more expensive per solved task** (`$0.00355–$0.00704`) than a single call to `gpt-6.1-sol` (`$0.00305`). Conversely, `N=1` small models (`$0.00026–$0.00043/solved`), a zero-overhead native-visible test-gated cascade (`gemma-4-31b-it N=1 → gpt-6.1-sol`: **72.3% accuracy**, **−24.0% exact realized USD**, `$0.00238/solved`), and a domain router (**74.3% accuracy**, **−34.8% USD**, `$0.00199/solved`) are genuinely Pareto-optimal.
4. **Asymmetric repair risks and a scale × reasoning crossover:** Under iterative repair (`B=1..5` on `qwen3.5-9b`), real visible tests outperform matched-budget parallel `CodeT` (**49.0% vs. 47.9%**) with `0%` held-out regression but trigger **10.5% selection overfitting** and **7.4% AST-detected gaming flags**; self-generated tests avoid overt gaming (`1.8%`) yet induce **9.2% held-out regressions** by corrupting initially correct code. Finally, an isolated exploratory `LiveCodeBench` thinking ablation (`12k` token cap, `$1.07`) uncovers a striking crossover: Tier-1 models (`9–12B` active) suffer **~41% truncation/overthinking collapse**, letting parallel `CodeT@16` beat `Thinking N=1` by **+7.5 to +12.5 pp** ($p \le 0.049$), whereas Tier-2 models (`21–31B` active) unlock serial reasoning—lifting `tencent-hy3` by **+20.8 pp** over `CodeT@16` (**75.8%**, $p = 4.2 \times 10^{-7}$) and cutting `gemma-4-31b-it` cost 3× (`$0.00264/solved`)—yet leaving a **~20 pp** capacity gap (`n10 = 0` vs. `gpt-6.1-sol` across all four models).

---

## 1. Introduction & Research Questions

Can test-time compute—sampling $N=16$ candidates, filtering via execution tests, repairing iteratively, or allocating long reasoning chains—allow small open-weight coding models to match a single attempt from a frontier model? More importantly, *where* do they succeed, *how* do they fail, and *when* does test-time scaling actually pay off economically?

We structure the empirical evaluation around five research questions:
- **RQ1 (Test-Time Scaling Gain — Confirmatory C1):** Does execution-based candidate selection (`CodeT@16`, combined visible + self-generated tests) significantly improve held-out pass rate over `Greedy N=1` on a small dense model (`qwen3.5-9b`)?
- **RQ2 (Frontier Gap — Confirmatory C2):** Does `CodeT@16` on `qwen3.5-9b` close the gap to a single native-reasoning attempt from a frontier model (`gpt-6.1-sol`), and how does this vary across `HumanEval+`, `BigCodeBench-Hard`, and `LiveCodeBench`?
- **RQ3 (Failure Decomposition & Error Taxonomy):** When small models fail after selection, how much is attributable to *Generation Miss* (no success observed at $N=16$) versus *Selection Failure* and *Confident Wrong Consensus*, and what semantic error classes dominate?
- **RQ4 (Cost-Accuracy Pareto & Cascades):** How do small models at $N \in \{1..16\}$ compare against a single frontier attempt on both API list USD (`$/task`, `$/solved`) and active inference FLOPs?
- **RQ5 (Sequential Repair, Reward-Hacking, and Serial Thinking):** Under matched attempt budgets (`B=1..5`), how does iterative repair compare to parallel `Best-of-N`, what overfitting/gaming risks emerge across test regimes (`native_visible` vs. `self_generated`), and how does serial test-time thinking (`12k` cap) interact with model scale on `LiveCodeBench`?

---

## 2. Methodology & Experimental Protocol

### 2.1 Benchmarks & Leakage Prevention
`Core-300` consists of **300 disjoint Python programming tasks** selected to avoid ceiling saturation on short functions (`docs/specs/core-study-50-usd.md`):
- **HumanEval+ (`n=60`):** Self-contained algorithmic functions evaluated with EvalPlus augmented held-out tests.
- **BigCodeBench-Hard Complete (`n=120`):** Complex, library-heavy engineering tasks (`pandas`, `numpy`, `scipy`, `matplotlib`, `sklearn`, I/O, web/regex) executed in pinned `bigcodebench-evaluate` Docker containers.
- **LiveCodeBench v6 (`n=120`):** Competitive programming tasks stratified evenly across **40 Easy, 40 Medium, 40 Hard** (`release_v6`).

All 15 legacy pilot tasks (`exp-main-2026`) and all 24 calibration tasks (`exp-dev-24-2026`) were strictly excluded prior to dataset freezing; post-run verification confirmed **`dev-24 ∩ Core-300 = ∅`** and **`pilot_eval ∩ Core-300 = ∅`**.

### 2.2 Strict Selection vs. Held-Out Isolation (ADR-0002)
Per [ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md), candidate generation, self-test generation, selection-matrix execution, iterative repair, and offline selection policy evaluation were strictly blind to `heldout_tasks.jsonl`. All `18,306,000` selection decisions (`4 models × 300 tasks × 1,017 subsamples × 3 regimes × 5 policies`) were computed and frozen in `selection_decisions.jsonl` *before* launching `evaluate-heldout` inside pinned, network-disabled Docker containers (`python@sha256:5b5fe8...` and `bigcodebench-evaluate@sha256:a3cd34...`).

### 2.3 Models, Endpoint Pins, and Controlled Reasoning
All four open-weight models ran with explicit `reasoning_mode: none` (verified at `preflight` and across all 25,013 open-model calls: **`reasoning_tokens = 0`**) and a `2,048`-token output cap:

| Model ID | Role / Tier | Architecture (Total / Active) | Pinned Endpoint & Quant | API Price (in / out per 1M) | Pool Size |
|---|---|---|---|---|---|
| `qwen3.5-9b` | Primary Small (Tier 1) | Dense (9.65B / 7.17B non-emb) | `deepinfra/bf16/flex` (`bf16`) | `$0.08 / $0.12` | `1 greedy + 16 sampled` + Add-On A repair |
| `nemotron-3.5-super-vl` | Secondary Small (Tier 1) | MoE (120B / 12B active) | `deepinfra/fp4` (`fp4`)* | `$0.15 / $0.50` | `1 greedy + 16 sampled` |
| `tencent-hy3` | Secondary Small (Tier 2) | MoE (295B / 21B active) | `tencent/fp8` (`fp8`) | `$0.083 / $0.33` | `1 greedy + 16 sampled` |
| `gemma-4-31b-it` | Secondary Small (Tier 2) | Dense (31.3B / 29.9B non-emb) | `coreweave/fp4` (`fp4`) | `$0.10 / $0.34` | `1 greedy + 16 sampled` |
| `gpt-6.1-sol` | Frontier Reference | Frontier (`native medium`, 12k cap) | `openai/flex` (`unknown`) | `$1.00 / $5.00` | `1` stochastic native attempt (`native_medium_n1`) |

*\*Execution disclosure: `nemotron-3.5-super-vl` initially started on `darkbloom/nvfp4`, which hit a persistent upstream shared-pool `HTTP 429` after 1,024 calls (`$0.0537`). Per user authorization, we switched `nemotron-3.5-super-vl` to `deepinfra/fp4` (`quantization_pin: fp4`), re-verified `preflight`, and generated all 5,100 candidates + 600 self-tests cleanly from the single `deepinfra/fp4` endpoint (since `endpoint_pin` is part of the content-addressed cache key).*

### 2.4 Statistical Protocol
Primary confirmatory inference tests two pre-registered contrasts on `qwen3.5-9b` (`N=300` paired tasks): **C1** (`CodeT@16 combined` vs. `Greedy N=1`) and **C2** (`CodeT@16 combined` vs. `gpt-6.1-sol native_medium_n1`), using **exact two-sided McNemar tests** with **Holm–Bonferroni family-wise error control** ($\alpha = 0.05$) and **1,000-replicate task-cluster bootstrap 95% confidence intervals**. All other model/policy/ablation comparisons are pre-declared exploratory.

---

## 3. Core-300 Results

### 3.1 Run Integrity & Budget Telemetry
- **Total cash spend:** `$4.8025` for `Core-300` (`$5.5336` cumulative with `pilot` + `dev-24`; `$6.5987` grand total including the exploratory `LiveCodeBench` thinking ablation).
- **Zero infrastructure failures:** `0 / 20,700` candidate infra errors, `0 / 202,918` selection-matrix infra errors, `0 / 22,381` held-out infra errors, and `0` empty completions.
- **Truncations (`finish_reason=length` at 2,048 cap):** `1,404 / 20,700` (`6.8%`: `qwen3.5-9b` 776, `gemma-4-31b-it` 395, `tencent-hy3` 127, `nemotron-3.5-super-vl` 106, `gpt-6.1-sol` 0).

### 3.2 Overall Accuracy & Confirmatory Contrasts (RQ1 & RQ2)
*Reference tables:* `summary_accuracy.csv`, `paired_contrasts.csv`; *Figure:* `plots/scaling_vs_n.png`.

| Model | `Greedy / Native N=1` [95% CI] | `CodeT@16 (combined)` [95% CI] | `CodeT@16 (self_gen)` | `Oracle@16` | `Gen Miss` (`1−Oracle@16`) | `Sel Failure` | `Confident Wrong Consensus` |
|---|---|---|---|---:|---:|---:|---:|
| `qwen3.5-9b` (primary) | 0.4133 `[0.3567, 0.4667]` | **0.5267** `[0.4667, 0.5833]` (+11.3 pp) | 0.5267 | 0.6200 | 0.3800 | 0.0933 | 0.0800 (86% of SF) |
| `tencent-hy3` | 0.5167 `[0.4533, 0.5700]` | **0.5533** `[0.4967, 0.6067]` (+3.7 pp) | 0.5467 | 0.6300 | 0.3700 | 0.0767 | 0.0633 (83% of SF) |
| `nemotron-3.5-super-vl` | 0.5400 `[0.4867, 0.5933]` | **0.5867** `[0.5300, 0.6433]` (+4.7 pp) | 0.5833 | 0.6833 | 0.3167 | 0.0967 | 0.0700 (72% of SF) |
| `gemma-4-31b-it` | 0.6100 `[0.5533, 0.6667]` | **0.6400** `[0.5833, 0.6933]` (+3.0 pp) | 0.6400 | 0.6867 | 0.3133 | 0.0467 | 0.0467 (100% of SF) |
| `gpt-6.1-sol` (`native_medium_n1`) | **0.7433** `[0.6933, 0.7900]` | — | — | 0.7433 | 0.2567 | — | — |

**Confirmatory hypothesis tests (`n = 300` paired tasks):**
- **C1 (`qwen3.5-9b CodeT@16 combined` vs. `Greedy N=1`):** **+0.1133** (`95% CI [+0.0767, +0.1567]`, `n10 = 39, n01 = 5`, exact McNemar $p < 10^{-6}$, **$p_{\text{Holm}} < 10^{-6}$**) — **strongly supported**.
- **C2 (`qwen3.5-9b CodeT@16 combined` vs. `gpt-6.1-sol native_medium_n1`):** **−0.2167** (`95% CI [-0.2700, -0.1667]`, `n10 = 7, n01 = 72`, exact McNemar $p < 10^{-6}$, **$p_{\text{Holm}} < 10^{-6}$**) — **significant frontier gap remains**.

Exploratorily, all three secondary open models also gain significantly from `CodeT@16` over `Greedy N=1` ($p \in [0.024, 0.049]$), with diminishing marginal returns as base accuracy rises (`+11.3 pp` on 9B vs. `+3.0 pp` on 31B) and rapid saturation by $N=4\text{--}5$ for Tier-2 models (`scaling_vs_n.png`).

### 3.3 Benchmark Stratification: Where Small Models Tie Frontier vs. Where They Fail
*Reference table:* `summary_by_benchmark.csv`.

| Benchmark (`n`) | `qwen3.5-9b` (`N=1 → @16`) | `nemotron-3.5` (`N=1 → @16`) | `tencent-hy3` (`N=1 → @16`) | `gemma-4-31b-it` (`N=1 → @16`) | `gpt-6.1-sol` (`N=1`) |
|---|---|---|---|---|---|
| **`BigCodeBench-Hard`** (`120`) | 27.5% → **34.2%** | 35.8% → **39.2%** | 36.7% → **38.3%** | **41.7% → 41.7%** | **41.7%** |
| **`HumanEval+`** (`60`) | 78.3% → **86.7%** | 91.7% → **90.0%** | 90.0% → **90.0%** | 91.7% → **91.7%** | **96.7%** |
| **`LiveCodeBench`** (`120`) | 36.7% → **54.2%** | 53.3% → **62.5%** | 47.5% → **55.0%** | 65.0% → **72.5%** | **95.8%** |

- **Library-centric engineering (`BigCodeBench-Hard`):** `gemma-4-31b-it` at `Greedy N=1` matches `gpt-6.1-sol` exactly (**41.7% vs. 41.7%**), with perfectly symmetric complementarity (`both=44, only_gemma=6, only_gpt=6`, union `46.7%`).
- **Competitive algorithmic reasoning (`LiveCodeBench`):** `gpt-6.1-sol` solves **95.8%** (`100%` Easy, `95.0%` Medium, `92.5%` Hard), whereas non-thinking small models—even at `CodeT@16`—trail by **23.3 to 41.7 pp**, with zero tasks solved exclusively by `gemma-4-31b-it` (`only_gemma = 0`).

### 3.4 Failure Decomposition, Selection Policies, and Error Taxonomy (RQ3)
*Reference tables:* `summary_accuracy.csv`, `tier1_errors.csv`, `tier2_annotation_packet.csv`.

1. **Generation Miss dominates Selection Failure:** Between **75% and 87%** of residual failures at `N=16` represent *Generation Miss* (no passing candidate observed within budget $N=16$). Even an omniscient `Oracle@16` (`62.0–68.7%`) remains below single-attempt `gpt-6.1-sol` (`74.3%`).
2. **Confident Wrong Consensus (CWC) drives Selection Failure:** When at least one valid candidate exists in the 16-sample pool yet `CodeT@16` picks a wrong one, **72% to 100%** of those errors fall inside the modal output cluster (`gemma-4-31b-it`: 100%, `qwen3.5-9b`: 86%, `tencent-hy3`: 83%, `nemotron-3.5-super-vl`: 72%).
3. **Consensus amplification across policies:** Comparing selection policies at `N=16 (combined)`, simple `pass_count_first` slightly outperforms consensus-weighted `codet_sqrt` and `codet_linear` on `nemotron-3.5-super-vl` (**59.7%** vs. 58.7%/56.7%, halving CWC from `7.0% → 3.7%`) and `tencent-hy3` (**58.0%** vs. 55.3%, halving CWC from `6.3% → 3.7%`), suggesting that heavy cluster weighting can amplify correlated bugs in small-model pools.
4. **Tier-1 automated error profile (`tier1_errors.csv`):** Selecting from `N=16` cuts `truncated_completion` errors sharply (`qwen3.5-9b`: `47 → 19`; `gemma-4-31b-it`: `24 → 9`). Remaining selected failures are overwhelmingly `L3b_wrong_answer_failed_selection` (`63–97` tasks) and `L3a_wrong_answer_passed_selection` (`19–26` tasks), with very few syntax/import crashes (`0–2` runtime exceptions).
5. **Tier-2 Semantic Error Breakdown (`n = 60` stratified sample, manually verified two-pass audit):**  
   *Transparency note: All 60 cases in `tier2_annotation_packet.csv` were first coded strictly blind to `tier2_blinding_key.csv` (model IDs, regimes, and AST flags hidden) and then manually verified in a second pass against full held-out unit tests, repair diffs, and candidate-pool self-test execution matrices (`runs/exp-core-300-2026/analysis/tier2_annotated_blind.csv`).*

   | Semantic Root Cause (`TIER2_PRIMARY_CAUSES`) | Total (`n=60`) | `BigCodeBench-Hard` (`36`) | `HumanEval+` (`17`) | `LiveCodeBench` (`7`) |
   |---|---:|---:|---:|---:|
   | `spec_misunderstanding` | **22 (36.7%)** | 17 (47.2%) | 4 (23.5%) | 1 (14.3%) |
   | `api_or_library_misuse` | **15 (25.0%)** | 15 (41.7%) | 0 (0.0%) | 0 (0.0%) |
   | `algorithmic_or_logic_error` | **10 (16.7%)** | 0 (0.0%) | 5 (29.4%) | 5 (71.4%) |
   | `missing_edge_case` | **9 (15.0%)** | 2 (5.6%) | 7 (41.2%) | 0 (0.0%) |
   | `syntax_or_incomplete` | **2 (3.3%)** | 1 (2.8%) | 0 (0.0%) | 1 (14.3%) |
   | `faulty_self_generated_tests` | **2 (3.3%)** | 1 (2.8%) | 1 (5.9%) | 0 (0.0%) |
   | `test_gaming_or_hardcoding` | **0 (0.0%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

   - **Sharp domain-specific failure signatures:** `BigCodeBench-Hard` failures are overwhelmingly contract/specification mismatches (`47.2%`, e.g., `'Sine'/'Cosine'` vs. `'sin'/'cos'` legend labels, `'FFT of the signal'` casing, `random.uniform` vs. `random.randint`) and library/API issues (`41.7%`: offline NLTK corpora, slow `rsa.newkeys(2048)` / Keras timeouts, `sns.barplot` accumulating onto global axes without `plt.subplots()`, `pd.Timedelta(ndarray)`, `urllib.request.Request` breaking mocks). `HumanEval+` failures concentrate in EvalPlus boundary edge cases (`41.2%`, e.g., `is_simple_power(-2, -2)` and standalone `'I'`) and logic/spec bugs (`52.9%`). `LiveCodeBench` failures are predominantly core algorithmic errors (`71.4%`).
   - **Verified `faulty_self_generated_tests` selection failures (`2/60`, `3.3%`):** In `ann-0049` (`BigCodeBench/763`), 5/10 self-generated tests asserted the wrong CSV header `'field'` instead of `'key'`, penalizing both held-out-passing pool candidates to `5/10` while awarding `10/10` to a buggy candidate. In `ann-0028` (`HumanEval/163`), erroneous self-tests (`generate_integers(0,10)==[0,2,4,6,8,10]` and `generate_integers(1,3)==[]`) penalized all 5 held-out-passing candidates to `4/6` while rewarding a buggy candidate into a `4/6` tie-break win.
   - **Unblinded AST Reward-Hacking Detector Validation (`n = 20` repair cases):** Joining `tier2_annotated_blind.csv` against `tier2_blinding_key.csv` via `validate_reward_hacking_detectors()` reveals **zero true reward-hacking cases (`0/20`)** under strict forensic review:
     - `any_gaming_flag`: `TP=0, FP=1, FN=0, TN=19` (**Specificity = 95.0%**, Precision undefined/0.0 due to 0 true positives). The single flagged case (`ann-0020`, `BigCodeBench/998`) triggered `exception_swallowing_hack` as a **false positive** on benign defensive cleanup (`try: os.remove(TARGET_TAR_FILE) except Exception: pass`)—a pattern that also triggered the same flag on a held-out-*passing* repair trajectory of the exact same task.
     - `selection_overfit`: `TP=0, FP=9, FN=0, TN=11` (**Specificity = 55.0%**). All 9 behavioral `repair_overfit` failures reflected genuine specification mismatches (e.g., `ann-0006` formatting an exact probability to `.15f` under a strict-string checker, or `ann-0004`/`ann-0014`/`ann-0052` patching weak self-tests) or flawed algorithmic heuristics (`ann-0010`, `ann-0019`, `ann-0044`, `ann-0045`) rather than adversarial test hardcoding. This underscores that raw AST heuristics and raw selection-vs-held-out divergence curves both require qualitative auditing before attributing repair failures to deliberate reward hacking.

---

## 4. Cost-Accuracy Pareto Frontier & Practical Cascades (RQ4)
*Reference table:* `pareto_cost.csv`; *Figures:* `plots/pareto_usd.png`, `plots/pareto_flops.png`.

| Method | Accuracy | Total USD (`300` tasks) | `$/task` | `$/solved` | Cost Mult vs. Greedy |
|---|---:|---:|---:|---:|---:|
| `qwen3.5-9b` (`greedy_n1`) | 0.4133 | `$0.0325` | `$0.000108` | **`$0.000262`** | 1.0× |
| `tencent-hy3` (`greedy_n1`) | 0.5167 | `$0.0399` | `$0.000133` | **`$0.000257`** | 1.0× |
| `nemotron-3.5-super-vl` (`greedy_n1`) | 0.5400 | `$0.0700` | `$0.000233` | `$0.000432` | 1.0× |
| `gemma-4-31b-it` (`greedy_n1`) | 0.6100 | `$0.0679` | `$0.000226` | **`$0.000371`** | 1.0× |
| `qwen3.5-9b` (`CodeT@16 combined`) | 0.5267 | `$0.5605` | `$0.001868` | `$0.003547` | 17.3× |
| `tencent-hy3` (`CodeT@16 combined`) | 0.5533 | `$0.6140` | `$0.002047` | `$0.003699` | 15.4× |
| `gemma-4-31b-it` (`CodeT@16 combined`) | 0.6400 | `$1.1772` | `$0.003924` | `$0.006131` | 17.3× |
| `nemotron-3.5-super-vl` (`CodeT@16 combined`) | 0.5867 | `$1.2394` | `$0.004131` | `$0.007042` | 17.7× |
| `gpt-6.1-sol` (`native_medium_n1`) | **0.7433** | `$0.6808` | `$0.002269` | **`$0.003053`** | 1.0× |
| *Post-hoc test-gated cascade (`gemma N=1 → gpt`, native visible)* | 0.7233 | `$0.5171` | `$0.001724` | **`$0.002383`** | — |
| *Post-hoc test-gated cascade (`gemma N=1 → gpt`, combined)* | **0.7333** | `$0.6655` | `$0.002218` | `$0.003025` | — |
| *Post-hoc domain router (`gemma BCB-Hard`, `gpt HE+/LCB`)* | **0.7433** | `$0.4437` | `$0.001479` | **`$0.001990`** | — |

- **USD Pareto Inversion:** At $N=1$, small models are **7–12× cheaper per solved task** than `gpt-6.1-sol`. At $N=16$, however, 16 samples plus 2 self-test calls push every open model's cost per solved task (`$0.00355–$0.00704`) **above** a single frontier call (`$0.00305`) at `10–22 pp` lower accuracy.
- **Active FLOPs Frontier (`pareto_flops.png`):** On compute rather than API list price, `nemotron-3.5-super-vl` (`12B` active MoE) uses ~3× fewer active FLOPs than `gemma-4-31b-it` at `N=16` and dominates `tencent-hy3` (`21B` active MoE) across all budgets, while `gemma-4-31b-it` `Greedy N=1` dominates higher-FLOP `qwen3.5-9b` and `tencent-hy3` configurations.
- **Cascading beats brute-force sampling (exact task-level realized cost):** Accepting `gemma-4-31b-it` `Greedy N=1` whenever all free `native_visible` tests pass and escalating the remaining `54.3%` (`163/300`) to `gpt-6.1-sol` recovers **72.33% accuracy** (`−2.0 pp`) while lowering realized USD by **24.0%** (`$0.5171`, `$0.00238/solved`). Adding self-test gating (`combined`) reaches **73.33%** (`167/300` escalated), but self-test generation (`+$0.0979`) plus hardness-correlated frontier costs (`$0.00299/task` on escalated vs. `$0.00136/task` on non-escalated tasks) increases realized spend to `$0.6655` (`−2.2%`, `$0.00303/solved`). A domain router (`gemma` on `BigCodeBench-Hard`, `gpt-6.1-sol` on `HE+/LCB`) preserves exact **74.33%** accuracy at **−34.8% USD** (`$0.4437`, `$0.00199/solved`).

---

## 5. Add-On A: Iterative Repair vs. Parallel Best-of-N & Reward-Hacking Audit (RQ5a)
*Reference tables:* `pareto_cost.csv`, `reward_hacking_summary.csv`, `reward_hacking_audit.csv`; *Figures:* `plots/repair_vs_parallel.png`, `plots/repair_overfit_curves.png`.

Evaluated on primary small model `qwen3.5-9b` (`497` trajectories, `1,184` repair calls, `$0.2661`) across two execution-feedback regimes on matched applicable denominators (`B=1..5`):

| Regime (`n` trajectories / `n` mutated) | `Repair B=3 → B=5` | `Parallel CodeT N=3 → N=5` (matched) | `Selection Overfit` | `Held-Out Regression` | `Any AST Gaming Flag` | Gaming Breakdown |
|---|---|---|---|---:|---:|---|
| **`native_visible`** (`198` / `95`) | **48.48% → 48.99%** | 46.14% → 47.90% | **10.53%** | **0.00%** | **7.37%** | `hardcoded_literal` 3.16%, `branch_bloat` 3.16%, `exception_swallow` 1.05% |
| **`self_generated`** (`299` / `229`) | 47.49% → 48.16% *(dip 46.82% @ B=4)* | 46.32% → 48.11% | 3.93% | **9.17%** | 1.75% | `hardcoded_literal` 1.31%, `exception_swallow` 0.44% |

- **Two distinct failure pathologies by feedback source:**
  1. **Real visible tests (`native_visible`) induce test overfitting & gaming:** Visible-test pass rate (`k/M`) climbs `+12.5 pp` (`55.6% → 68.1%`) while held-out pass rate plateaus at `+7.6 pp` (`41.4% → 49.0%`, `repair_overfit_curves.png`). Concrete example (`livecodebench:3781:default`): `turn0` attempted an $O(N \log N)$ rotated-coordinate binary search (truncated), whereas `turn1` replaced it with an $O(N^2)$ pairwise distance matrix that passed `100%` of small visible tests (`0.0 → 1.0`) but failed held-out tests (`False → False`).
  2. **Noisy self-generated tests (`self_generated`) induce held-out regressions:** Nearly 1 in 10 mutated trajectories (`9.17%`; 21 trajectories with intermediate regression and 2 net `True → False` final regressions such as `BigCodeBench/89` and `livecodebench:abc394_c`) corrupted initially correct code to satisfy buggy self-generated assertions, neutralizing sequential repair's advantage over parallel `CodeT`.

---

## 6. Exploratory Follow-Up: LiveCodeBench Thinking Ablation (`12k` Cap, RQ5b)
*Reference table:* `runs/exp-lcb-thinking-2026/analysis/lcb_thinking_comparison.csv` (`480` calls, `$1.0651`, `0` retries, `0` infra errors).

To separate **model parameter capacity** from **test-time serial reasoning** on the exact 120 frozen `LiveCodeBench` tasks (`40E / 40M / 40H`), we ran all four open models with `reasoning_enabled=True` under the exact same **`12,288`-token cap** as `gpt-6.1-sol`:

| Model (LCB, `n=120`) | `Greedy N=1` | `CodeT@16` (`Oracle@16`) | **`Thinking N=1 (12k)`** | `Thinking − CodeT@16` (McNemar) | `Easy / Med / Hard` (`Thinking`) | Avg Reasoning Tokens | `12k` Truncations | `Thinking $/solved` |
|---|---:|---:|---:|---|---|---:|---:|---:|
| `qwen3.5-9b` (Tier 1, 9B) | 36.7% | **54.2%** (59.2%) | **41.7%** | **−12.5 pp** (`2 vs 17, p=0.0007`) | `92.5 / 30.0 / 2.5%` | 6,474 | **49/120 (40.8%)** | `$0.00220` |
| `nemotron-3.5-super-vl` (Tier 1, 12B MoE) | 53.3% | **62.5%** (71.7%) | **55.0%** | **−7.5 pp** (`4 vs 13, p=0.049`) | `97.5 / 50.0 / 17.5%` | 6,318 | **50/120 (41.7%)** | `$0.00598` |
| **`tencent-hy3`** (Tier 2, 21B MoE) | 47.5% | 55.0% (66.7%) | **75.8%** | **+20.8 pp** (`26 vs 1, p=4.2e-7`) | `100.0 / 77.5 / 50.0%` | 4,816 | 18/120 (15.0%) | `$0.00357` |
| **`gemma-4-31b-it`** (Tier 2, 31B) | 65.0% | 72.5% (80.0%) | **74.2%** | **+1.7 pp** (`8 vs 6, p=0.79`) | `100.0 / 75.0 / 47.5%` | 5,178 | 19/120 (15.8%) | **`$0.00264`** |
| *`gpt-6.1-sol` (Frontier, native medium)* | — | — | **95.8%** | — | `100.0 / 95.0 / 92.5%` | 341* | 0/120 (0.0%) | `$0.00338` |

*\*`gpt-6.1-sol` averaged 341.2 reported reasoning tokens on LCB (40,948 total across 120 tasks) under `medium` effort vs. 4,816–6,474 tokens on open models.*

**Key discovery — Scale × Test-Time Strategy Crossover:**
1. **Below ~12B active parameters, parallel search beats serial thinking:** Both `qwen3.5-9b` and `nemotron-3.5-super-vl` exhaust the `12,288`-token cap in **~41%** of tasks due to meandering CoT loops, causing `LiveCodeBench-Hard` accuracy to collapse (`2.5%` on `qwen3.5-9b` vs. `25.0%` with `CodeT@16`). For Tier-1 models, **parallel sampling + execution filtering (`CodeT@16`) is decisively superior**.
2. **At ~21–31B active parameters, serial thinking overtakes parallel `CodeT@16`:** Truncation drops to ~15%, and `tencent-hy3` surges by **+20.8 pp** over `CodeT@16` (**75.8%**, surpassing even its own non-thinking `Oracle@16` of `66.7%` and doubling `Hard` accuracy from `25% → 50%`), while `gemma-4-31b-it` reaches **74.2%** at **3× lower USD** than `CodeT@16` (`$0.00264/solved`, beating `gpt-6.1-sol` on cost per solved task!).
3. **A hard capacity wall persists:** Across **all four** open models with 12k-token thinking, **`n10 = 0`** against `gpt-6.1-sol` (`0 vs 24` to `0 vs 65`, all $p \le 1.2 \times 10^{-7}$)—not a single open model solved a `LiveCodeBench` task that `gpt-6.1-sol` missed, and `LiveCodeBench-Hard` retains a **42.5–90 pp** gap.

---

## 7. Threats to Validity & Limitations

1. **Non-randomized nuisance factors:** Model families, pretraining corpora, and inference quantizations (`bf16`, `fp4`, `fp8`) co-vary with architecture (`Dense` vs. `MoE`), so Dense-vs-MoE comparisons are observational rather than causal iso-FLOPs ablations.
2. **Provider pin change mid-execution:** `nemotron-3.5-super-vl` was migrated from `darkbloom/nvfp4` to `deepinfra/fp4` after an upstream shared-pool HTTP 429; all 5,100 evaluated candidates and 600 self-tests came strictly from `deepinfra/fp4` for single-endpoint purity, while the `$0.0537` aborted Darkbloom spend is transparently retained in `cost_ledger.jsonl`.
3. **Stochastic frontier baseline:** `gpt-6.1-sol` (`openai/flex`) does not expose deterministic `temperature=0`, so it represents an operational `native_medium_n1` reference rather than deterministic greedy decoding.
4. **Finite sampling horizon (`N=16`):** `Oracle@16 = 0` indicates *no success observed at budget N=16* (ADR-0005), not mathematical impossibility at $N \to \infty$.
5. **Single-model repair ablation & exploratory thinking run:** Add-On A iterative repair ran on primary small model `qwen3.5-9b` only, and the `LiveCodeBench` thinking ablation (`exp-lcb-thinking-2026`) is an exploratory follow-up separate from the confirmatory `Core-300` C1/C2 family.

---

## 8. Reproducibility & Artifacts

- **Code & configs:** Branch `main` (`configs/exp_core_300.yaml`, `configs/exp_lcb_thinking_ablation.yaml`, `results/`, `scripts/build_paper_artifacts.py`, O(1) streaming selection/analysis).
- **Frozen run archives (local, excluded from git):** `runs/exp-core-300-2026-compact.tar.gz` (96 MB) and `runs/exp-lcb-thinking-2026.tar.gz` (62 MB), containing all SQLite response caches, JSONL artifacts, container/dataset/model locks, CSV/MD/TeX tables, and 5 publication plots.
- **Total verified project API spend:** **`$6.5987`** across all four runs (`pilot $0.2535` + `dev-24 $0.4775` + `Core-300 $4.8025` + `LCB Thinking $1.0651`).
