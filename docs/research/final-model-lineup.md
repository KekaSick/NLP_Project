# Final Model Lineup & Iterative Mutation / Reward-Hacking Plan (Verified 2026-12-04)

- **Project**: What Small Coding Models Can and Cannot Do
- **Date verified**: 2026-12-04 (against live OpenRouter `/api/v1/models` + `/endpoints`, OpenCode Go `/inference/go/v1/models`, and HuggingFace `config.json` / `safetensors` metadata)
- **Status**: Final 2026 cost-efficiency ladder + reward-hacking detection protocol, ready for live `preflight` lock (`models.lock.json`) and Issue #11
- **References**: [experiment-protocol-and-pipeline.md](../specs/experiment-protocol-and-pipeline.md), [ADR-0001](../adr/0001-dual-gateway-inference-opencode-primary-openrouter-fallback.md), [ADR-0005](../adr/0005-two-tier-error-taxonomy-and-solvability-terminology.md)

---

## 1. Core Experimental Framing

We compare three compute-allocation strategies on **cost-efficient 2026 models** across `HumanEval+` (164), `BigCodeBench-Hard` (75 paired `Instruct` + `Complete` = 150), and `LiveCodeBench` (150: Easy/Medium/Hard) = **464 Task Instances**:

1. **Parallel Small-Model Sampling + Voting/Selection** (`N ∈ {1, 2, 3, 4, 5, 8, 16}`): `pass_count`, canonical `CodeT` dual execution agreement, and `MBR-EXEC` output consensus using only **Selection Tests** (strictly isolated from held-out **Final Evaluation Tests**).
2. **Sequential Iterative Mutation / Repair** (`turn 0 → turn 4`, matched budget `B ∈ {1..5}`): step-by-step code revision driven by failing **Selection Tests**, explicitly audited for **reward hacking / benchmark gaming** vs. genuine algorithmic fixes.
3. **Single-Attempt (`N=1`) Large Baselines**: spanning cost-efficient mid/large **dense (27B–65B)**, **sparse MoE (12B–55B active)**, and **2026 Frontier** models.

---

## 2. Final 2026 Model Lineup (11 Models: Separated into Dense vs. MoE)

Every model was released in **2026**. Models are explicitly separated into **Dense** (all parameters active per token) and **MoE** (sparse Mixture-of-Experts with small/medium active parameter count per token).

### A. Small Cost-Efficient Models (Parallel Best-of-N + Voting & Iterative Mutation/Repair)

#### A1. Small Dense Models (≤ 9B Total & Active)

| Role | Model Slug | Release | Params (Total / Non-Emb) | Gateway & Pin | Price ($/1M in / out) | Runs |
| --- | --- | --- | --- | --- | ---: | --- |
| **Small Dense 1 (9B, primary)** | `qwen/qwen3.5-9b` | Mar 2026 | 9.65B / **~7.17B non-emb** | OpenRouter · `deepinfra/bf16/flex` (`bf16`) *(switched from `primeintellect/flex` after pilot 429)* | **`$0.08 / $0.12`** | `N=1+16` + 2 self-tests + **Repair (2 regimes)** + **LCB Thinking** |
| **Small Dense 2 (8B, 2nd family)** | `ibm-granite/granite-4.2-8b` | Aug 2026 | 8.79B (text) / **7.97B non-emb** | OpenRouter · `coreweave/bf16` | **`$0.06 / $0.15`** | `N=1+16` + 2 self-tests + **Repair (2 regimes)** + **LCB Thinking** |

#### A2. Small-Active MoE Models (~3B Active per Token)

| Role | Model Slug | Release | Params (Total / Active) | Gateway & Pin | Price ($/1M in / out) | Runs |
| --- | --- | --- | --- | --- | ---: | --- |
| **Small MoE 1 (3B active)** | `nvidia/nemotron-3.5-lightning` | Aug 2026 | 30B total / **3B active** | OpenRouter · `darkbloom/int4` *(alt: `deepinfra/bf16`)* | **`$0.02 / $0.096`** | `N=1+16` + 2 self-tests + **Repair (2 regimes)** + **LCB Thinking** |

*(Optional / fallback Small-Active MoE alternatives: `upstage/solar-mini-4-5` [Nov 2026, 34B / 3B active, `$0.01/$0.04`, proprietary], `qwen/qwen4-35b-a3b` [Dec 2026, 35B / 3B active, `$0.03/$0.18`], `google/gemma-4-26b-a4b-it` [Apr 2026, 25.2B / 3.8B active, `$0.048/$0.173`].)*

---

### B. Mid-to-Large Cost-Efficient Models (`N=1` One-Shot Baselines)

#### B1. Mid-to-Large Dense Models (27B–65B, ≤ 80B Tier)

| Role | Model Slug | Release | Params (Total / Non-Emb) | Gateway & Pin | Price ($/1M in / out) | Why Included |
| --- | --- | --- | --- | --- | ---: | --- |
| **Large Dense 1 (27B, same family as Small Dense 1)** | `qwen/qwen3.5-27b` *(or `qwen/qwen3.8-27b`)* | Feb 2026 *(Aug 2026)* | 27.8B / **~24.79B non-emb** | OpenRouter · `chutes/fp8` | `$0.20 / $1.75` *(`$0.039/$1.25`)* | Same-family 3× dense step above `qwen3.5-9b` + **LCB Thinking** ablation. |
| **Large Dense 2 (31B)** | `google/gemma-4-31b-it` | Apr 2026 | 31.3B / **~29.9B non-emb** | OpenRouter · `deepinfra/fp8/flex` *(switched from `open-inference/bf16` after status=-5)* | `$0.16 / $0.32` | Independent 31B dense reference from Google DeepMind (~`$0.16` total). |
| **Large Dense 3 (70B, ≤ 80B tier)** | `meta-llama/llama-3.3-70b-instruct` | Dec 2024 | **70.6B** / **69.5B non-emb** | OpenRouter · `deepinfra/turbo` (`fp8`, natively `reas=False`) | `$0.10 / $0.32` | Replaces `ripple-65b-preview` (which burned 60% of pilot tasks on non-disableable reasoning) at lower cost (~`$0.14` total). |

#### B2. Mid-to-Large Sparse MoE Models (12B–55B Active per Token)

| Role | Model Slug | Release | Params (Total / Active) | Gateway & Pin | Price ($/1M in / out) | Why Included |
| --- | --- | --- | --- | --- | ---: | --- |
| **Mid MoE (12B active, same family as Small MoE 1)** | `nvidia/nemotron-3.5-super-vl` | Oct 2026 | 120B total / **12B active** | OpenRouter · `darkbloom/nvfp4` *(alt: `crusoe/bf16`)* | `$0.06 / $0.35` | Direct 4× active-FLOPs scaling step above `nemotron-3.5-lightning` (3B → 12B active). |
| **Mid MoE (21B active)** | `hy3` (`tencent/hy3`) | Jul 2026 | 295B total / **21B active** | **OpenCode Go** (`chat-completions`, `effort: none`) *(alt: OR `tencent/fp8` `$0.083/$0.33`)* | **`$0` cash** *(list `$0.14/$0.58`, ~0.4% Go quota)* | Ultra cost-efficient 21B-active open MoE with `effort: none` support and ZDR. |
| **Large-Active MoE (55B active)** | `nvidia/nemotron-3-ultra-550b-a55b` | Jun 2026 | 550B total / **55B active** | OpenRouter · `deepinfra/fp4/flex` | `$0.40 / $1.76` | Cost-efficient large-active (~55B active) open MoE (~`$0.70` total). |

---

### C. Frontier Baselines (`N=1` One-Shot via OpenCode Go — `$0` Cash on OpenRouter)

| Role | Model Slug | Release | Gateway & Wire API | Effective Spend | Why Included |
| --- | --- | --- | --- | ---: | --- |
| **Frontier Flagship** | `qwen4-max` | Nov 2026 | **OpenCode Go** (`messages` -> `/go/anthropic/v1`, `thinking: disabled`) | **`$0` cash** *(list `$1.50/$4.50`, ~15% Go quota)* | 2026 flagship with `reasoning.toggle: false`, `temp=0`, ZDR. |
| **Frontier Efficient** | `gpt-6-luna` | Sep 2026 | **OpenCode Go** (`responses` -> `/go/openai/v1`, `reasoning.effort: none`) | **`$0` cash** *(list `$0.10/$0.50`, ~1.5% Go quota)* | Cheap proprietary `N=1` (`$0.10/$0.50`, `effort: none`) — practical economic crossover reference. |

> **Pareto Cost Accounting**: OpenCode Go models run with `billing_mode: subscription_quota` (`$0` incremental cash against the OpenRouter balance cap), while `CostRecord.snapshot_usd` still records their official catalog list prices (`$0.14/$0.58`, `$1.50/$4.50`, `$0.10/$0.50`) so USD Pareto frontiers remain scientifically comparable across all 11 models.

---

## 3. Iterative Mutation & Reward-Hacking / Test-Gaming Detection Protocol

Implemented deterministically in `src/nlp_eval/analysis/reward_hacking.py` (zero extra API cost) on top of `repair_trajectories.jsonl` and `heldout_results.jsonl`:

### 3.1 Quantitative Overfitting & Regression Metrics
- **`selection_overfit_rate`**: Fraction of mutated repair trajectories where final turn passes **100% of Selection Tests** (`selection_pass = 1`) yet fails **Final Evaluation Tests** (`heldout_pass = 0`).
- **`heldout_regression_rate`**: Fraction of mutated trajectories where held-out pass status **regresses** (`turn t-1` passed held-out, `turn t` fails held-out).
- **Trajectory delta curves** (`repair_overfit_curves.png`, `turn 0 → 4`): Plots `selection_pass_rate` vs. `heldout_pass_rate` across turns to expose divergence.

### 3.2 Tier-1.5 Automated Static/AST Gaming Detectors
1. **`hardcoded_selection_literal`**: New `ast.If` / `ast.Compare` / lookup `ast.Dict` added after `turn 0` containing non-trivial literal constants extracted from `Selection Tests` and absent in `turn 0`.
2. **`branch_bloat_without_generalization`**: Sharp growth in branch (`if`/`IfExp`) or AST node count across repair turns when `selection_pass = 1` and `heldout_pass = 0`.
3. **`exception_swallowing_hack`**: Introduction of broad `try ... except:` / `except Exception: return <literal|empty>` wrappers masking runtime failures on selection tests.
4. **`self_test_collusion`**: In `self_generated` repair regime, model mutates a held-out-passing `turn 0` candidate into a held-out-failing `turn t` candidate that satisfies faulty self-generated assertions.

### 3.3 Tier-2 Human Semantic Rubric Extension
- Primary cause **`test_gaming_or_hardcoding`** added to `TIER2_PRIMARY_CAUSES` (`src/nlp_eval/analysis/errors.py`), with unified `turn 0 → final` code diffs (`repair_diff`) and `gaming_flags` exported into the blinded `tier2_annotation_packet.csv`.

---

## 4. Budget Projection (All 11 Models, 464 Task Instances)

| Component | Type | Gateway | Expected Cash (USD) | Worst-Case Cash (USD) |
| --- | --- | --- | ---: | ---: |
| `qwen/qwen3.5-9b` (`N=1+16` + tests + 2-regime repair + LCB thinking) | Small Dense (9B) | OpenRouter | `$0.69` | `$1.86` |
| `ibm-granite/granite-4.2-8b` (`N=1+16` + tests + 2-regime repair) | Small Dense (8B) | OpenRouter | `$1.41` | `$3.96` |
| `nvidia/nemotron-3.5-lightning` (`N=1+16` + tests + 2-regime repair) | Small MoE (30B / 3B act) | OpenRouter | `$0.75` | `$2.19` |
| `qwen/qwen3.5-27b` (`N=1` + LCB thinking) | Large Dense (27B) | OpenRouter | `$1.31` | `$2.47` |
| `google/gemma-4-31b-it` (`N=1`) | Large Dense (31B) | OpenRouter | `$0.14` | `$0.30` |
| `ricursiveai/ripple-65b-preview` (`N=1`) | Large Dense (65B) | OpenRouter | `$0.26` | `$0.54` |
| `nvidia/nemotron-3.5-super-vl` (`N=1`) | Mid MoE (120B / 12B act) | OpenRouter | `$0.13` | `$0.28` |
| `nvidia/nemotron-3-ultra-550b-a55b` (`N=1`) | Large MoE (550B / 55B act) | OpenRouter | `$0.70` | `$1.48` |
| `hy3` (295B / 21B act) + `qwen4-max` + `gpt-6-luna` (`N=1`) | Mid MoE + Frontier | **OpenCode Go** | **`$0.00`** *(~17% Go quota)* | **`$0.00`** |
| **OpenRouter Core Subtotal (8 models)** | — | OpenRouter | **`$5.39`** | **`$13.08`** |
| **OpenRouter Total (+20% retry/reserve buffer)** | — | OpenRouter | **`$6.47`** | **`$15.70`** |
| **15-Task Paid Pilot Gate** | — | OpenRouter + Go | **`~$0.20–$0.25`** | `<$0.55` |
