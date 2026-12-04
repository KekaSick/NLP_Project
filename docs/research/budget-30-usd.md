# Budget Expansion, Frontier Definition & Proposed `<=80B` Lineup Note (`$30.00` Global Cap)

- **Project**: What Small Coding Models Can and Cannot Do
- **Date checked**: 2026-12-04
- **Author**: Gemini 4 Neon (high thinking) — *for advisory sanity check by GPT-6.1 Sol and final user approval*
- **Status**: **PROPOSED ONLY — FULL RUN ON HOLD.** Raising `budget.hard_cap_usd` to `$30.00` in [`configs/exp.yaml`](../../configs/exp.yaml) sets a global cash ceiling only; it is **not** approval to launch paid inference, live preflight probes, or a full 464-task run. Runtime model roles in [`configs/exp.yaml`](../../configs/exp.yaml) remain unchanged until the frontier definition, lineup, and pipeline robustness items below are explicitly approved.
- **References**:
  - Protocol & domain terms: [`GLOSSARY.md`](../../GLOSSARY.md), [`experiment-protocol-and-pipeline.md`](../specs/experiment-protocol-and-pipeline.md), [`final-model-lineup.md`](final-model-lineup.md), [ADR-0001](../adr/0001-dual-gateway-inference-opencode-primary-openrouter-fallback.md), [ADR-0004](../adr/0004-offline-matrix-selection-and-cost-accounting.md)
  - Local budget & spend sources: [`configs/exp.yaml`](../../configs/exp.yaml), [`src/nlp_eval/gateways/preflight.py`](../../src/nlp_eval/gateways/preflight.py), [`src/nlp_eval/gateways/budget.py`](../../src/nlp_eval/gateways/budget.py), [`runs/exp-main-2026/models.lock.json`](../../runs/exp-main-2026/models.lock.json), [`runs/exp-main-2026/cost_ledger.jsonl`](../../runs/exp-main-2026/cost_ledger.jsonl)
  - Public read-only catalogs queried on `2026-12-04` (no API keys, no paid probes):
    - OpenRouter models & per-model endpoints: `https://openrouter.ai/api/v1/models` and `https://openrouter.ai/api/v1/models/<slug>/endpoints`
    - OpenCode Go & Zen public catalogs: `https://opencode.ai/inference/go/v1/models`, `https://opencode.ai/zen/v1/models`
  - Independent public benchmark sources checked on `2026-12-04`:
    - Artificial Analysis Intelligence & Coding Agent Index (v5.0+): `https://artificialanalysis.ai/`
    - Vals AI Index & coding benchmarks: `https://www.vals.ai/`
    - SWE-bench Verified leaderboard: `https://www.swebench.com/`
    - LiveCodeBench / LiveBench: `https://livecodebench.github.io/`, `https://livebench.ai/`

---

## Advisory Sanity Check: Evidence and Budget Qualifications

Reviewed by Sol on 2026-12-04 against HEAD `4bb673742aa40a5f4dec08b19e2a8a5b2a38bb7a` and this uncommitted proposal. This review qualifies factual claims and leaves Neon's proposed experimental choices open for discussion.

- **Budget labels**: Every `WC` / `worst-case` figure below is a maximum-token base-call projection plus the stated contingency, conditional on the quoted prices and token accounting. It is not a strict upper bound including every configured retry. `max_retries=3` permits up to four charged dispatches after ambiguous transport failures; a flat 20% reserve cannot cover that extreme. The current-lineup projector reproduces `$7.38183216` expected / `$23.74123668` with reserve, and the ledger contains `$0.25354573` prior cash. The ledger may stop an unfinished run at its cap; nominal completion within `$30` is not guaranteed. A reviewed retry policy and reconciled cross-stage spend are prerequisites for freezing a completion budget.
- **Model, effort, and cap form the comparison condition**: A leaderboard result at `max`/`xhigh` does not establish frontier performance at `none`, `low`, or a 4096-token cap. [Artificial Analysis's current GPT-6.1 Sol page](https://artificialanalysis.ai/models/gpt-6-1-sol) reports 55 at `max`, rank 23/99 on its general Intelligence Index, and identifies a newer Sol release. [Its Neon page](https://artificialanalysis.ai/models/gemini-4-neon) reports 62 at `xhigh`, rank 6/99 on that index. These are general-index observations, not proof of leading one-shot coding quality under the proposed conditions. [Vals' GPT-6 Sol page](https://www.vals.ai/models/openai_gpt-6-sol) documents `max` effort and a 128,000-token output limit for its evaluations. The specific coding evidence, effort, output budget, and benchmark version for each proposed baseline still need a frozen record; cross-model family score ranges do not substitute for it.
- **Standards / scope**: The `$30` cap, unchanged runtime model roles, test separation, and full-run hold are preserved. No new paid probes or experiment execution were used for this review. The choice between native reasoning and disabled reasoning remains a methodological decision; the proposal below is not approval of either condition.

---

## 1. Agreed Small-Side Inclusion Criterion & Current Lineup Mismatch

**Agreed small/cost-efficient eligibility rule (user-confirmed)**:
- Models with **roughly `<=80B` dense parameters** **OR** **sparse MoE models with `<=80B` active parameters per token** (even when MoE total weights exceed `80B`, e.g., `120B/12B`, `295B/21B`, `~685B/37B`, `550B/55B`) are **eligible** for the multi-candidate + test-selection side.
- **Methodological discipline**:
  1. Log `total_params` and `non_embedding_active_params` separately, preserving `architecture_type` (`dense`, `moe`, `frontier`) stratification across all tables and Pareto plots.
  2. Document provenance/uncertainty of published counts (headline rounded counts vs. exact `config.json`/`safetensors` non-embedding counts).
  3. **Eligibility ≠ identical measured inference cost ≠ mandatory inclusion**: MoE total weights affect weight memory and memory traffic; KV-cache requirements also depend on attention architecture, sequence length, and batch size. API prices reflect multiple provider choices and do not establish which hardware factor caused a price difference. The quoted `550B/55B` rate of `$0.40/$1.76` is higher than the `120B/12B` rate of `$0.06/$0.35`, so active-parameter eligibility alone does not ensure a pool fits the budget.

**Why current [`configs/exp.yaml`](../../configs/exp.yaml) (HEAD `4bb6737`) mismatches this framing**:
1. **Multi-candidate pools stop at `9B` dense / `3B`-active MoE**: Only `qwen3.5-9b`, `granite-4.2-8b`, and `nemotron-3.5-lightning` run `N=1+16` + tests. Every `27B–70B` dense model and every `12B–55B`-active MoE is pinned to `role: large_same_family` (`N=1` only).
2. **Frontier one-shot baselines misclassify `gpt-6-luna` and omit an independently top-ranked Western frontier baseline**: Current `role: large_frontier` lists only `qwen4-max` and `gpt-6-luna`. Per OpenRouter's official card (`openai/gpt-6-luna`), Luna is *"the fast, cost-efficient model in OpenAI's GPT-6 series, positioned below GPT-6 Sol"*—**not** a frontier flagship.
3. **Outdated projection header**: Local `project_experiment_budget()` on current [`configs/exp.yaml`](../../configs/exp.yaml) + [`models.lock.json`](../../runs/exp-main-2026/models.lock.json) yields **`$7.3818` expected / `$23.7412` worst-case** incremental cash (`$23.9947` global incl. `$0.2535` spent), not the old `$6.47 / $15.70` note.

---

## 2. Operational Definition of "Frontier Model" (Date-Stamped `2026-12-04`)

### 2.1 Core Definition & Exclusion Rules
In the expanded `<=80B` dense / `<=80B`-active MoE framing, a **Frontier Model** is defined **operationally by date-stamped demonstrated capability, not by architecture or price**:
> A **Frontier Model (as of `2026-12-04`)** is a model placed in the **leading capability tier for general reasoning and code generation/software engineering on current, independent public benchmarks** (specifically Artificial Analysis Intelligence & Coding Agent Index v5.0+, Vals AI Index, SWE-bench Verified/Pro, and LiveCodeBench / LiveBench), evaluated in the **frontier one-shot reference role (`N=1`)**.

**What does NOT qualify a model as frontier**:
- Parameter count `>80B` alone (older or weaker large models are not frontier);
- Proprietary/closed status alone (`gpt-6-luna`, `claude-haiku-5.5` are fast/efficient tiers, not frontier flagships);
- High API price or vendor "flagship" marketing copy alone;
- Availability on a subscription gateway (such as OpenCode Go).

### 2.2 Closed-Model Opacity, Role Separation & Potential Overlap
- **No parameter-size or FLOPs claims against closed models**: Closed frontier models do not publish verified total or active parameter counts. We therefore **never assert a parameter ratio or FLOPs ratio** against closed frontier baselines; comparisons against them use strictly **verified API USD (and official catalog list USD), token counts (input / output / reasoning separately), and wall-clock latency** (per [ADR-0004](../adr/0004-offline-matrix-selection-and-cost-accounting.md)). The active-FLOPs axis applies exclusively to open-weight models with documented parameter counts.
- **Operational roles vs. possible overlap**:
  - **Small / Cost-Efficient Multi-Candidate Pool Role (`N>1` + Selection Tests)**: Open-weight / transparent-architecture models satisfying `<= ~80B` dense or `<= ~80B`-active MoE, evaluated with repeated sampling and test-based selection.
  - **Frontier Reference Role (`N=1`)**: Independently top-ranked general/coding models setting the single-attempt target bar.
  - **Overlap acknowledged honestly**: Under the `<=80B`-active MoE criterion, an open-weight sparse MoE (such as `DeepSeek-V3.2` or a future high-total / `<=80B`-active MoE) can simultaneously meet the active-parameter threshold *and* approach frontier capability. Thus, the honest framing is **not** "small vs. large by parameter count," but **"open-weight `<=80B` dense / `<=80B`-active MoE models amplified by external test-time compute (`N>1` + Selection Tests) vs. independently leading frontier references on a single attempt (`N=1`)"**.

### 2.3 One-Shot (`N=1`) Does NOT Prohibit Native Reasoning — Two Distinct Conditions
`N=1` fixes the **number of external attempts (1 solution, zero test-based selection, zero multi-turn repair)**; it does **not** automatically ban internal reasoning tokens. Because most late-2026 frontier models ship with native/mandatory reasoning (`effort >= low`), we distinguish **two explicit `N=1` frontier conditions** (requiring user agreement before freezing the protocol):
1. **Condition `F-Native` (Realistic Native-Reasoning `N=1`)**: Runs the frontier baseline at its **native or specified reasoning effort** (e.g., `effort: low` or `medium`/`default`, `max_output_tokens >= 4096` to avoid truncation, logging `reasoning_tokens` separately and billing them into USD). Directly compares **external test-time compute** (`<=80B` `N>1` + execution tests) against **internal test-time compute** (frontier `N=1` + native CoT).
2. **Condition `F-NoThink` (Controlled Non-Thinking `N=1`)**: Explicitly disables reasoning (`effort: none` / `thinking: disabled`, `max_output_tokens = 2048`), isolating single-pass base capability without internal CoT. *Trade-off*: many late-2026 frontier models (`Claude Opus 5.5`, `Gemini 4 Neon/Argon`, `GPT-6.2 Sol/Astra`) do not expose `effort: none` in public catalogs, so requiring `F-NoThink` narrows frontier eligibility.

---

## 3. Independently Backed Frontier Candidates & Verified `<=80B` Catalog (`2026-12-04`)

### 3.1 Frontier Candidates (1–3 Backed by Official Cards + Independent 2026 Leaderboards)

| Candidate | Independent Evidence (`2026-12-04`) | Reasoning Mode & API Notes | Gateway & Rate (`$/1M`) | `N=1` Core @ 2k (`F-NoThink`) | `N=1` Core @ 4k (`F-Native`, exp 1.5k out) | Fit Under `$30` Global Cap |
| --- | --- | --- | --- | ---: | ---: | --- |
| **1. `openai/gpt-6.1-sol` (or `gpt-6-sol`)** *(GPT-6 Sol coding tier; below `$8–$10/$40–$50` Astra)* | [AA's exact GPT-6.1 Sol page](https://artificialanalysis.ai/models/gpt-6-1-sol) supports its general capability at `max`; [Vals](https://www.vals.ai/models/openai_gpt-6-sol) evaluates GPT-6 Sol at `max` with a 128k output limit. Coding-tier status at the proposed `none` or `low`/`medium` settings and short caps remains unvalidated. *Caveat*: Astra's quoted projected cost is `$44.69–$82.70` before any lineup trade-offs. | `gpt-6-sol`: `effort: ['none'..'max']` (**supports both `F-NoThink` & `F-Native`**). `gpt-6.1-sol`: `effort: ['low'..'max']` (`F-Native`). OR omits `temp`/`top_p` -> adapter patch needed. | OR `openai/flex` `$1.00 / $5.00` *(std `$2/$10`)* | **`$1.95 / $5.59`** *(std `$3.90/$11.17`)* | **`$3.80 / $10.34`** *(std `$7.61/$20.68`)* | Nominal projection fits via `openai/flex`; capability condition and complete retry bound remain open. |
| **2. `google/gemini-4-neon` (or `gemini-4-argon`)** | **Artificial Analysis v5.0+** & **Vals AI Index** rank `Gemini 4 Neon/Argon/Carbon` in the top frontier coding & agentic tier. | Mandatory reasoning (`effort >= low`, **`F-Native` only**). Supports `temp`/`top_p` on OR. *(Note: Go lists `argon` only on `interactions` API, unsupported by adapter.)* | OR `google-ai-studio/flex`: Neon `$1.50/$7.50`; Argon `$2.00/$10.00` | N/A *(truncation risk at 2k)* | Neon **`$5.71 / $15.51`**; Argon `$7.61 / $20.68` | Neon **barely fits** at `N=8` across 3 small pools (`$29.97` global WC); Argon **exceeds `$30` WC** alongside pools. |
| **3. `anthropic/claude-opus-5.5`** *(or `claude-sonnet-5.5`)* | `Claude Opus 5.5` ranks near peak of **Artificial Analysis v5.0+ (~59)**, **Coding Agent Index**, **SWE-bench Verified**, and **Vals AI** (`Sonnet 5.5` also top-ranked on Vals Index). | Mandatory reasoning (`effort >= low`, **`F-Native` only**). OR omits `temp`/`top_p`. | OR `anthropic` / `bedrock`: Opus `$4/$20`; Sonnet `$2/$10` | N/A *(Opus 2k = `$22.35` WC)* | Opus `$15.22 / $41.35`; Sonnet `$7.61 / $20.68` | Opus 5.5 **exceeds `$30` WC alone** (`$49.62` w/ reserve at 4k). Sonnet 5.5 at 4k (`$24.81` w/ reserve) also leaves insufficient WC headroom. |
| *Supplementary `$0`-cash reference*: **`qwen4-max`** *(OpenCode Go)* | Official Alibaba Qwen4 flagship; strong algorithmic coding reports, **but sparser independent Western leaderboard coverage** than Claude 5.5 / GPT-6 / Gemini 4 as of `2026-12-04`. | `toggle: true` (**supports both `F-NoThink` & `F-Native`**). Locked on Go (`unverified_telemetry`). | OpenCode Go `$0` cash *(list `$1.50/$4.50`)* | `$0` cash *(list `$1.95/$5.53`)* | `$0` cash *(list `$3.62/$9.81`)* | Keep as **supplementary `$0`-cash flagship reference** (quota permitting), paired with a Western frontier baseline above. |

*(Explicitly **not** frontier: `gpt-6-luna` [OpenCode Go, list `$0.10/$0.50`] — keep only if clearly labeled as an **efficient commercial reference**.)*

### 3.2 Eligible Small / Cost-Efficient Candidates (`<=80B` Dense OR `<=80B`-Active MoE) — OpenRouter

| Model Slug | Arch (Total / Active Non-Emb) | Verified Endpoint & Quant | Rate (`$/1M` in/out) | `N=1+16` Core (Exp / WC) | `N=1+8` Core (Exp / WC) | Status & Provenance |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen/qwen3.5-9b` | **Dense** (`9.65B` / `7.17B` non-emb) | `deepinfra/bf16/flex` (`bf16`) | `$0.08 / $0.12` | `$1.15 / $3.44` | `$0.68 / $1.99` | Locked (`verified`). HF metadata counts. |
| `nvidia/nemotron-3.5-lightning` | **MoE** (`30B` total / `3B` active*) | `darkbloom/int4` (`int4`) | `$0.02 / $0.096` | `$0.64 / $2.05` | `$0.38 / $1.19` | Locked (`verified`). *Headline rounded counts. |
| `nvidia/nemotron-3.5-super-vl` | **MoE** (`120B` total / `12B` active*) | `darkbloom/nvfp4` (`nvfp4`) | `$0.06 / $0.35` | `$2.27 / $7.27` | **`$1.33 / $4.21`** | Locked (`verified`; 70% pilot greedy). 4× active step above Lightning. *Headline counts. |
| `meta-llama/llama-3.3-70b-instruct` | **Dense** (`70.6B` / `69.5B` non-emb) | `deepinfra/turbo` (`fp8`) | `$0.10 / $0.32` | `$2.36 / $7.36` | **`$1.39 / $4.26`** | Locked (`verified`, natively non-thinking). Tests `<=80B` dense ceiling. |
| `google/gemma-4-31b-it` | **Dense** (`31.3B` / `29.9B` non-emb) | `deepinfra/fp8/flex` (`fp8`) | `$0.16 / $0.32` | `$2.74 / $8.32` | `$1.61 / $4.81` | Locked (`verified`; 65% pilot greedy). Clean `N=1` ref or swappable into `N=8`. |
| `tencent/hy3` | **MoE** (`295B` total / `21B` active*) | OR `tencent/fp8` *(or Go `$0` cash)* | `$0.0825 / $0.33` | `$2.29 / $7.27` | `$1.35 / $4.21` | Keep on OpenCode Go at `N=1` (`$0` cash) to preserve Go quota. *Headline counts. |
| `deepseek/deepseek-v3.2` *(optional)* | **MoE** (`~685B` total / `~37B` active*) | `deepinfra/fp4` (`fp4`) | `$0.26 / $0.38` | `$3.70 / $10.99` | `$2.18 / $6.36` | Cheap at `N=1` (`$0.21/$0.58`); potential overlap with frontier capability. *Verify exact V3.2 count before FLOPs axis. |
| `nvidia/nemotron-3-ultra-550b-a55b` *(infeasible for pools)* | **MoE** (`550B` total / `55B` active*) | `deepinfra/fp4/flex` (`fp4`) | `$0.40 / $1.76` | `$12.02 / $38.12` | `$7.06 / $22.07` | Eligible by active params, but 550B hosting cost makes pools infeasible under `$30` WC. |

---

## 4. Recommended Proposed Experiment Under `$30.00` Global Cap (Two Frontier Modes Costed)

Formulas match [`project_experiment_budget()`](../../src/nlp_eval/gateways/preflight.py#L152-L266) with current per-call guards (`max_input_tokens_code_gen=1800`, `max_input_tokens_repair=3000`, `max_output_tokens=2048`, `max_output_tokens_thinking=4096`, `max_retries=3`), plus explicit `4096`-token costing for `F-Native` frontier runs:
- **Pool `N=1+16` + 2 tests** (`8,816` calls): exp `6.3568M` in / `5.3824M` out; WC `15.8688M` in / `18.0552M` out.
- **Pool `N=1+8` + 2 tests** (`5,104` calls): exp `3.7584M` in / `3.1552M` out; WC `9.1872M` in / `10.4530M` out.
- **Repair (2 regimes, `853` upper trajectories)**: exp `1,279` calls (`1.7906M` in / `0.7674M` out); WC `3,412` calls (`10.2360M` in / `6.9878M` out).
- **LCB Thinking (`150` tasks)**: exp `0.1200M` in / `0.3750M` out; WC `0.2700M` in / `0.6144M` out.
- **`N=1` Frontier (`464` calls)**: `F-NoThink` (2k cap): exp `0.3248M / 0.3248M`, WC `0.8352M / 0.9503M`; `F-Native` (4k cap): exp `0.3248M / 0.6960M`, WC `0.8352M / 1.9005M`.

### 4.1 Primary Recommended Plan — Controlled `F-NoThink` Frontier + Symmetric 2×2 Dense/MoE Pools (9 Models)

| Component (Proposed Lineup — Condition `F-NoThink`) | Arch (Total / Active) | Billing Mode | Expected Cash | Worst-Case Cash | List Equiv. (Pareto) |
| --- | --- | --- | ---: | ---: | ---: |
| `qwen3.5-9b` — `N=1+16` + 2 tests | Dense (`9.65B` / `7.17B`) | OpenRouter | `$1.1544` | `$3.4361` | same |
| `qwen3.5-9b` — Repair (2 regimes) + LCB Thinking *(secondary)* | Dense (`9.65B` / `7.17B`) | OpenRouter | `$0.2899` | `$1.7527` | same |
| `nemotron-3.5-lightning` — `N=1+16` + 2 tests | MoE (`30B` / `3B` act) | OpenRouter | `$0.6438` | `$2.0507` | same |
| `nemotron-3.5-lightning` — Repair (2 regimes) + LCB Thinking *(secondary)* | MoE (`30B` / `3B` act) | OpenRouter | `$0.1479` | `$0.9399` | same |
| `nemotron-3.5-super-vl` — `N=1+8` + 2 tests | MoE (`120B` / `12B` act) | OpenRouter | `$1.3298` | `$4.2098` | same |
| `llama-3.3-70b-instruct` — `N=1+8` + 2 tests | Dense (`70.6B` / `69.5B`) | OpenRouter | `$1.3855` | `$4.2637` | same |
| `gemma-4-31b-it` — `N=1` ref | Dense (`31.3B` / `29.9B`) | OpenRouter | `$0.1559` | `$0.4377` | same |
| `openai/gpt-6-sol` (`openai/flex`, `$1/$5`, `effort: none`) — `N=1` | Frontier (undisclosed) | OpenRouter | `$1.9488` | `$5.5866` | same |
| `qwen4-max` (`thinking: disabled`) — `N=1` | Frontier (undisclosed) | OpenCode Go | `$0.0000` | `$0.0000` | `$1.9488 / $5.5290` |
| `tencent-hy3` (`295B/21B` MoE) + `gpt-6-luna` *(efficient ref, NOT flagship)* — `N=1` | MoE + Efficient | OpenCode Go | `$0.0000` | `$0.0000` | `$0.4288 / $1.2268` |
| **Core Incremental Cash Subtotal** | — | OpenRouter | **`$7.0561`** | **`$22.6772`** | — |
| **+20% Retry / Smoke / In-Flight Reserve** | — | OpenRouter | `$1.4112` | `$4.5354` | — |
| **Incremental Projected Cash Total** | — | OpenRouter | **`$8.4674`** | **`$27.2126`** | — |
| **Already Spent (`runs/exp-main-2026/cost_ledger.jsonl`)** | — | 1,688 OR + 60 Go | **`$0.2535`** | **`$0.2535`** | Go pilot `$0.0595` |
| **Global Total Cash (Existing + Incremental)** | — | All gateways | **`$8.7209`** | **`$27.4661`** | — |
| **Safety Margin Below `$30.00` Hard Cap** | — | — | **`$21.2791`** | **`$2.5339`** | — |

### 4.2 Native-Reasoning Frontier Alternative — Condition `F-Native` (`4096` Cap, 3 Small Pools)
If we run the frontier baseline with **native reasoning enabled** (`max_output_tokens = 4096`, billing `reasoning_tokens` transparently):
- **3 Small Pools**: `qwen3.5-9b` (`N=1+16` + repair + LCB thinking), `nemotron-3.5-lightning` (`30B/3B` MoE, `N=1+16` + LCB thinking; repair only on primary `9B`), `llama-3.3-70b-instruct` (`70B` dense, `N=1+8`), plus `nemotron-3.5-super-vl` (`120B/12B`, `N=1`) and `gemma-4-31b-it` (`31B`, `N=1`).
- **Frontier `N=1` (`F-Native`, 4096 cap)**: **`openai/gpt-6.1-sol`** (`openai/flex`, `$1/$5`, `effort: low`/`medium`: `$3.8048` exp / `$10.3379` WC core) + OpenCode Go `qwen4-max` (`$0` cash; list `$3.62/$9.81` with thinking enabled) + `tencent-hy3` + `gpt-6-luna` (efficient ref).
- **Exact Budget**: Core `$7.6060` exp / `$22.7259` WC -> Incremental (+20% reserve) **`$9.1272` exp / `$27.2711` WC** -> **Global (+`$0.2535` spent): `$9.3807` exp / `$27.5246` WC** (**`+$2.4754`** safety margin below `$30.00`).
- *(Sensitivity: swapping `openai/gpt-6.1-sol` for **`google/gemini-4-neon`** [`google-ai-studio/flex`, `$1.50/$7.50`, 4k cap: `$5.71 / $15.51` core] requires cutting `9B` and `30B/3B` pools to `N=8` and dropping `120B/12B` & `31B` `N=1` refs, leaving `$10.4276` exp / `$29.9706` WC global — `$0.03` margin, too thin without a higher cap. **`claude-opus-5.5`** [`$4/$20`] and **`gpt-6.2-astra`** [`$8/$40`] cannot fit at `N=1` worst-case under `$30.00`.)*

*(Zero-`pool_size`-change variant under `F-NoThink`: 3 pools at hardcoded `N=1+16` [`9B`, `30B/3B`, `70B`] + `gemma-4-31b-it` & `nemotron-3.5-super-vl` at `N=1` + `gpt-6-sol` flex -> global **`$8.4519` exp / `$26.5947` WC**, margin **`+$3.4053`**.)*

---

## 5. Projector Limitations, Quota Risks & Pipeline Robustness Prerequisites

1. **Limitations of `project_experiment_budget()` ([`preflight.py:152-266`](../../src/nlp_eval/gateways/preflight.py#L152-L266))**:
   - **Ignores prior spend**: `preflight` checks `worst_total <= hard_cap_usd` without adding existing `$0.2535` from `cost_ledger.jsonl`, whereas `AtomicBudgetLedger` *does* charge prior `$0.2535` at runtime (effective remaining cap `$29.7465`).
   - **Flat 20% retry reserve vs. `max_retries: 3`**: Pathological upstream timeouts charged conservatively could exceed 20%.
   - **Hardcoded `N=16` & fixed `N=1` output cap**: Supporting `N=1+8` per model and `4096` output caps on `F-Native` frontier baselines requires small schema/projector updates (`pool_size` and per-model `max_output_tokens` / `reasoning_mode`).
   - **Empirical vs. nominal tokens**: Pilot `cost_ledger.jsonl` averages were `~310–565` in / `~375–1,030` out (vs. nominal `700 / 600`). These observations do not establish one fixed percentage increase across all proposed models, reasoning settings, and retries; see the budget qualifications above.
2. **Balance & quota disclaimer**: Setting `hard_cap_usd: 30.0` and reading public catalogs does **not** prove sufficient OpenRouter prepaid balance (plus ~5.5% top-up fee) or sufficient OpenCode Go subscription quota for 464 calls each of `qwen4-max`, `tencent-hy3`, and `gpt-6-luna`.
3. **Pipeline robustness fixes needed before lifting the full-run hold**:
   - Omit `temperature` / `top_p` in `GatewayAdapter` when an OpenRouter endpoint's `supported_parameters` excludes them (required for `gpt-6-sol`, `gpt-6.1-sol`, `claude-sonnet-5.5`, `claude-opus-5.5`).
   - Add per-model `pool_size` (if adopting `N=1+8`), frontier `reasoning_mode` (`none` vs. `native/low`), and prior-spend inclusion in `preflight` budget checks.

---

## 6. Remaining Decisions Before Editing Roles or Lifting the Hold

1. **Frontier `N=1` reasoning condition**: Choose **`F-NoThink`** (`openai/gpt-6-sol` flex `effort: none` + `qwen4-max` disabled — clean 2×2 Dense/MoE pools, `$8.72` exp / `$27.47` global WC) **OR** **`F-Native`** (`openai/gpt-6.1-sol` flex `effort: low`/`medium` at 4k cap + `qwen4-max` — realistic frontier internal CoT vs. small-model external Best-of-N, 3 pools, `$9.38` exp / `$27.52` global WC)?
2. **Small-pool structure**: Confirm the **4-pool 2×2 Dense/MoE** layout (`9B`, `30B/3B`, `120B/12B`, `70B` — needs per-model `pool_size`), OR swap `gemma-4-31b-it` (`31B` dense) into the `N=8` slot, OR keep all 3 pools at hardcoded `N=1+16`?
