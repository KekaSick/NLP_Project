# Research Notes: Prior Work, Models, Gateways, and Benchmarks

- **Project**: What Small Coding Models Can and Cannot Do
- **Date checked**: 2026-12-04
- **Author**: Gemini 4 Neon (high thinking)
- **Purpose**: Establish an evidence-backed foundation for the specification (`to-spec`), domain glossary/ADRs (`domain-modeling`), and implementation backlog (`to-tickets`), covering:
  1. Prior work on repeated sampling, test-based selection, test-time compute scaling, and LLM code error taxonomies (pros, cons, and what to adopt vs. reject).
  2. Hosted inference gateways (OpenRouter and OpenCode), reproducibility controls, candidate model lineups, parameter counts, and budget projections under the $10–$50 USD cap.
  3. Benchmark versions, schemas, native visible vs. held-out test boundaries, and Docker sandboxing for `HumanEval+`, `BigCodeBench-Hard`, and `LiveCodeBench`.

---

## 1. Research Questions

1. **Prior work**: What existing studies compare repeated sampling + test-based selection on small coding models against larger single-attempt models or analyze LLM coding error taxonomies? Which methodological ideas should we adopt, and which pitfalls or over-complexities should we avoid?
2. **Models, gateways, and budget**: Which small/large models and OpenAI-compatible gateway controls (OpenRouter / OpenCode) provide reproducible provider/quantization pinning, thinking-mode control, verifiable cost/FLOPs accounting, and fit safely within a $10–$50 USD total budget?
3. **Benchmarks and sandboxing**: What are the exact schemas, release tags, public-vs-held-out test boundaries, and Linux Docker execution requirements for `HumanEval+`, `BigCodeBench-Hard` (`Instruct` + `Complete`), and `LiveCodeBench`?

---

## 2. Prior Work & Methodological Synthesis

### 2.1 Comparative Summary of Key Papers

| Study | Core Method | Main Finding | Pros | Cons / Limitations | Take / Do Not Take |
| --- | --- | --- | --- | --- | --- |
| **MBR-EXEC** — Shi et al., EMNLP 2022 ([arXiv:2204.11454](https://arxiv.org/abs/2204.11454), [github.com/facebookresearch/mbr-exec](https://github.com/facebookresearch/mbr-exec)) | Execution-based Minimum Bayes Risk decoding: execute sampled candidates on test inputs and select the candidate with highest behavioral output agreement across candidates. | Outperforms surface-text MBR, BLEU, and MAP selection without requiring ground-truth outputs or retraining. | Zero held-out leakage; works without ground-truth test oracles; simple offline calculation on execution outputs. | Assumes the most frequent candidate behavior is correct—fails when a small model makes a systematic mistake across most samples ("confident wrong consensus"). | **Take**: Include execution-output consensus as a tie-breaker / offline baseline. **Do not take**: Relying solely on consensus without tracking systematic wrong-consensus errors. |
| **CodeT** — Chen et al., ICLR 2023 ([arXiv:2207.10397](https://arxiv.org/abs/2207.10397)) | Same LLM generates both candidate solutions and synthetic unit tests from the prompt; ranks `(solution_cluster, test_set)` pairs via **dual execution agreement** (paper Appendix A/C scoring: $|\text{passing\_tests}| \times \sqrt{|\text{solution\_cluster}|}$ to damp over-weighting huge wrong clusters). | Boosted `code-davinci-002` HumanEval `pass@1` by +18.8% (to 65.8%) without human-written selection tests. | Uniformly applicable when benchmarks lack visible tests; robust to individual hallucinated/buggy generated tests. | Evaluated on pre-2023 Codex; does not bill test-generation tokens/FLOPs into a strict small-vs-large cost Pareto; vulnerable when both generated code and generated tests share the same spec misreading. | **Take**: Adopt canonical CodeT scoring ($|\text{passing\_tests}| \times \sqrt{|\text{solution\_cluster}|}$) as a primary offline selector over our cached `N × M` execution matrix (optionally logging linear $|\text{passing\_tests}| \times |\text{solution\_cluster}|$ as an explicit ablation), and bill test-gen tokens/USD/FLOPs to the small model. **Do not take**: Unbounded test-gen prompt counts (cap leanly, e.g., 1–2 prompts generating 5–10 tests/task). |
| **Self-Debugging** — Chen et al., ICLR 2024 ([arXiv:2304.05128](https://arxiv.org/abs/2304.05128)) | Sequential "rubber-duck" debugging: execute candidate on visible/unit tests, feed back execution trace + self-explanation to repair code iteratively. | Substantial gains on Spider, TransCoder, and MBPP over single-shot generation. | Directly tests sequential compute allocation using execution feedback. | Requires multi-turn context growth (higher prompt token cost per attempt); small models can spiral or break working logic when feedback is noisy. | **Take**: Use as the conceptual design for our matched-budget **iterative repair ablation** driven strictly by *selection* tests. **Do not take**: Making multi-turn explanation scaffolding the sole method (compare directly against simpler parallel Best-of-N). |
| **Large Language Monkeys** — Brown et al., 2024 ([arXiv:2407.21787](https://arxiv.org/abs/2407.21787)) | Scales independent repeated sampling up to $k=10{,}000$; measures **coverage** (`pass@k`) vs. verified selection across coding (SWE-bench Lite) and math. | Coverage scales log-linearly (exponentiated power law); DeepSeek-Coder-V2 jumped from 15.9% ($k=1$) to 56% ($k=250$) on SWE-bench Lite, beating single-shot GPT-4o at lower cost when an automatic verifier exists. | Crystal-clear separation of *generation coverage* vs. *verification/selection*; strong economic cost framing. | Coding headline numbers often rely on an oracle/ground-truth test verifier rather than noisy self-generated or partial public tests; no fine-grained coding error taxonomy. | **Take**: Always report **Oracle `pass@k` coverage** alongside **Selected `pass@1`** to cleanly separate generation bottlenecks from selection bottlenecks. **Do not take**: Massive $k \ge 100$ sweeps or using held-out tests as a verifier. |
| **Scaling LLM Test-Time Compute Optimally** — Snell et al., 2024 ([arXiv:2408.03314](https://arxiv.org/abs/2408.03314)) | FLOPs-matched comparison (`compute-optimal` test-time compute vs. 14× larger model parameters) stratified by problem difficulty. | On easy/medium prompts where the small model has non-trivial base success, test-time compute beats a 14× larger model at matched FLOPs; on the hardest prompts, test-time scaling fails and larger base models win. | Gold-standard FLOPs-matched methodology and difficulty-stratified crossover framing ("what small models can and cannot do"). | Focused on math with trained Process Reward Models (PRMs) rather than execution-tested coding or API USD pricing. | **Take**: Difficulty-stratified crossover analysis (HumanEval+ → BigCodeBench-Hard → LiveCodeBench Easy/Medium/Hard) + FLOPs proxy (`2 × active_params × tokens`). **Do not take**: Training neural PRMs (use deterministic execution verifiers instead). |
| **CodeMonkeys** — Ehrlich et al., 2025 ([arXiv:2501.14723](https://arxiv.org/abs/2501.14723)) | Combines **parallel** trajectory sampling and **serial** multi-turn test-and-edit refinement on SWE-bench. | Jointly generating tests and iterating improves resolution over pure parallel or pure serial scaling alone. | Demonstrates complementarity of parallel diversity and serial repair. | High token cost per SWE-bench trajectory (unsuitable for $10–$50 budget). | **Take**: Explicit framing of parallel (Best-of-N) vs. serial (iterative repair) test-time compute. **Do not take**: Long-context multi-file SWE-bench agent loops. |
| **$S^*$** — Li et al., 2025 ([arXiv:2502.14382](https://arxiv.org/abs/2502.14382), NovaSky-AI `SkyThought`) | Hybrid test-time scaling for code: parallel sampling → sequential execution-grounded debugging on public tests → **adaptive distinguishing test-input synthesis** to break ties between execution clusters. | Enables a 3B model to beat GPT-4o-mini and GPT-4o-mini + $S^*$ to beat o1-preview by +3.7% on LiveCodeBench; boosts DeepSeek-R1-Distill-Qwen-32B to 85.7%. | Strongest direct precedent on LiveCodeBench; shows small models + execution grounding can beat much larger models. | Adaptive pairwise input synthesis adds extra LLM calls per tied cluster pair and complex orchestration; relies heavily on native public tests to drive debugging. | **Take**: Directly compare parallel Best-of-N vs. sequential repair on LiveCodeBench, and cite $S^*$ as the upper-bound adaptive selection paradigm. **Do not take**: Multi-round pairwise LLM tie-breaker synthesis inside our core $10–$50 pipeline (keep selection offline & zero-extra-API-cost over the cached `N × M` matrix). |
| **DiffCodeGen** ([arXiv:2605.20473](https://arxiv.org/abs/2605.20473)) & **RTL Solvability Taxonomy** ([arXiv:2606.19347](https://arxiv.org/abs/2606.19347)) | Differential fuzzing / execution-grounded test-time scaling; solvability-grounded error taxonomy separating `L1` (syntax), `L2` (semantic/API/compilation), `L3_S` (functional errors resolved within sampled rollouts), and `L3_U` (functional errors where 0 of $N$ rollouts pass). | Test-time scaling resolves `L1` and `L3_S` failures effectively, while tasks with 0 successes in $N$ rollouts reflect severe generation difficulty; surface convergence on syntax can mask deep logic flaws. | Directly connects failure taxonomy to empirical outcomes under sampling. | RTL paper is hardware-domain specific; differential fuzzing adds test-harness complexity; **statistical caveat**: zero successes in $N=16$ samples does *not* prove impossibility (e.g., at per-sample success probability $p=0.10$, $(1-p)^{16} \approx 18.5\%$). | **Take**: Adopt a statistically precise decomposition: `L1` syntax/extraction, `L2` import/API/runtime/timeout, **demonstrated selection failure** ($\ge 1$ sample passes held-out, selector picked a failing one), and **no success observed at budget $N$** (`oracle@N = 0`, explicitly *not* claiming absolute unsolvability). **Do not take**: Coverage-guided fuzzing engines (keep sandbox deterministic and focused on visible + self-generated tests). |
| **Tambon et al.** (EMSE 2025, [arXiv:2403.08937](https://arxiv.org/abs/2403.08937)) & **Dou et al.** (2024, [arXiv:2407.06153](https://arxiv.org/abs/2407.06153)) & **Wang et al.** ([arXiv:2406.08731](https://arxiv.org/abs/2406.08731)) | Empirical bug taxonomies of LLM-generated code across CoderEval, HumanEval, MBPP, LiveCodeBench, and real-world projects (RWPB). | Tambon defines 10 LLM bug patterns (*Misinterpretations*, *Syntax*, *Silly Mistake*, *Prompt-biased*, *Missing Corner Case*, *Wrong Input Type*, *Hallucinated Object*, *Wrong Attribute*, *Incomplete Generation*, *Non-Prompted Consideration*). Dou et al. show real-world library/runtime bugs differ sharply from synthetic function benchmarks. | Grounded, literature-standard semantic labels that distinguish *specification misunderstanding* from *algorithmic/logic error* and *API hallucination*. | Tambon et al. analyzed pre-2024 models without test-time scaling; purely manual taxonomies cannot label 30k+ raw samples. | **Take**: Adapt Tambon/Dou into a concise **Tier-2 manual semantic rubric** (5–6 mutually exclusive primary causes) on a stratified ~100–150 failure sample, paired with our 100% automated Tier-1 execution/solvability taxonomy. **Do not take**: Unvalidated pure-LLM semantic labeling without human gold agreement (Cohen's $\kappa$). |

### 2.2 Novelty & Positioning of Our Project

Combining these threads yields a crisp, defensible niche for a university NLP paper:
1. **Cross-regime difficulty gradient in one unified protocol**: Rather than testing only HumanEval (too saturated) or only LiveCodeBench (pure algorithms), we contrast **basic synthesis (`HumanEval+`)**, **practical library/API specs (`BigCodeBench-Hard`, paired `Instruct` vs. `Complete`)**, and **algorithmic reasoning (`LiveCodeBench` Easy/Medium/Hard)**.
2. **Explicit test-source & selection-cost accounting**: We compare **native visible tests** vs. **self-generated tests** (and combined) with **zero held-out leakage**, billing test-generation and repair tokens explicitly into both **FLOPs** and **API USD** Pareto curves.
3. **Failure-mode bridge**: We connect **generation-vs-selection decomposition** (**no success observed at budget $N$** [`oracle@N = 0`] vs. **demonstrated selection failure** [`oracle@N = 1`, selected fails held-out], including *confident wrong consensus* on self-generated tests) directly to **semantic error causes** (*spec misunderstanding* vs. *algorithmic/logic flaw* vs. *API misuse* vs. *edge-case miss*), plus a targeted **external (Best-of-N) vs. internal (thinking-token) test-time compute** ablation on identical Qwen3 weights.

---

## 3. Gateways, Models, Reproducibility Controls & Budget Projection

### 3.1 Gateway Capabilities (Verified Documentation)

#### OpenRouter (`https://openrouter.ai/api/v1`)
- **OpenAI-compatible Chat Completions endpoint** with native JSON extensions (official docs at `openrouter.ai`):
  - **Provider & quantization pinning**: Request body supports `provider: { "order": ["<provider>/<endpoint-variant>"], "allow_fallbacks": false, "quantizations": ["<single-quant>"], "require_parameters": true }` ([OpenRouter provider selection docs](https://openrouter.ai/docs/guides/routing/provider-selection#targeting-specific-provider-endpoints)). **Important reproducibility detail**: passing multiple quantizations (e.g., `["fp8", "bf16"]`) or a bare base provider slug can still match multiple endpoint variants even with `allow_fallbacks: false`. Therefore `models.lock.json` must pin a **single full endpoint slug**, a **single quantization** (e.g., `["fp8"]` or `["bf16"]`), and `require_parameters: true` so decoding and `reasoning` controls are never silently ignored—verified via live preflight probe calls.
  - **Unified reasoning/thinking control**: Request body supports `reasoning: { "enabled": false }` or `reasoning: { "effort": "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" }` or `reasoning: { "max_tokens": <int> }`. **Important caveat**: models marked `mandatory: true` for reasoning reject `effort: "none"` / `enabled: false`—so our `preflight` check must inspect model metadata and verify non-thinking support before locking the main lineup.
  - **Automatic usage & cost reporting**: Input, output, reasoning, cached token counts, and total credit cost are **automatically returned** in every Chat Completions / Responses payload. Legacy `usage: { include: true }` is deprecated and unnecessary.
  - **Platform fee note**: Standard OpenRouter credit purchases include a nominal platform fee (~5.5% on credit top-ups); per-call `usage.cost` reflects wholesale token pricing.
  - **Catalog discovery**: `GET /api/v1/models` and per-model endpoint listings provide live slugs, context lengths, supported parameters, and per-token prices for generating a frozen `models.lock.json` prior to running paid experiments.

#### OpenCode Gateway / Console (`https://opencode.ai/zen/v1`)
- **Transitioned branding**: Formerly documented as **OpenCode Zen**, now managed under **OpenCode Console / Models** (`opencode.ai/console/models`), while `/zen/v1/models`, `/zen/v1/chat/completions`, and `/zen/v1/responses` remain operational OpenAI-compatible paths authenticated via `OPENCODE_API_KEY`.
- **Billing**: Prepaid pay-as-you-go at provider pass-through token rates (credit card top-ups pass through 4.4% + $0.30 processing fee; **caution**: default auto-reload triggers $20 when balance drops below $5—must be disabled in Console to enforce a hard budget cap!).
- **Limitation vs. OpenRouter**: OpenCode does **not** document OpenRouter-style `provider.quantizations` / `allow_fallbacks: false` routing controls, and its curated catalog focuses heavily on frontier/agentic models rather than small dense open-weight models (`4B`/`8B`).
- **Architectural recommendation**: Build a single **OpenAI-compatible gateway adapter** configurable per model (`gateway: opencode | openrouter | custom`, `base_url`, `api_key_env`, optional `extra_body` for OpenRouter `provider` and `reasoning` fields). Prefer **OpenCode** as the primary aggregator wherever a target model is available and meets reproducibility requirements, and use **OpenRouter** as co-primary/fallback—especially for small dense open-weight models (`4B`/`8B`) and whenever strict single-endpoint + single-quantization pinning or native per-request `usage.cost` is required.

### 3.2 Recommended Candidate Model Lineup (Pending Live `preflight` Lock)

Using **Qwen3 dense** as the primary same-family scaling ladder has two decisive scientific advantages verified from the **Qwen3 Technical Report** ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)):
1. Exact published parameter breakdowns (total and non-embedding) across a clean **4B → 8B → 32B** (~8× scale) dense progression.
2. **Native hybrid thinking/non-thinking mode in identical weights** (`enable_thinking=False/True`, mapped via OpenRouter `reasoning: { enabled: false/true }`), allowing our LiveCodeBench thinking ablation to compare **external test-time compute (Best-of-N)** vs. **internal test-time compute (thinking tokens)** on the *exact same model weights* with zero confounds!

| Role | Recommended Model | Verified Params (Total / Non-Emb) | Indicative OpenRouter Rate ($/1M in / out) | Notes & Alternatives |
| --- | --- | --- | --- | --- |
| **Small 1 (Primary Family, ~4B)** | `qwen/qwen3-4b` | 4.0B / 3.6B ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)) | ~$0.04–$0.08 / $0.10–$0.20 *(also free rate-limited routes; pin paid route for reliability)* | Fallback if paid route unavailable on OpenRouter at preflight: `google/gemma-3-4b-it` ($0.04/$0.05) or `qwen/qwen-2.5-coder-7b-instruct`. |
| **Small 2 (Primary Family, ~8B)** | `qwen/qwen3-8b` | 8.2B / 6.95B ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)) | ~$0.12 / $0.46 | Supports hybrid thinking toggle (`enabled: false` for main; `enabled: true` for LiveCodeBench ablation). Alternative: `qwen/qwen-2.5-coder-7b-instruct` (pure code specialist, no thinking toggle). |
| **Small 3 (Second Family, ~8B)** | `meta-llama/llama-3.1-8b-instruct` | 8.03B / ~7.5B *(verify non-emb in spec)* | ~$0.02–$0.05 / $0.04–$0.08 | Cross-family generalization control. Alternative: `mistralai/ministral-8b` (~$0.15/$0.15). |
| **Large Baseline 1 (Same-Family `N=1`)** | `qwen/qwen3-32b` | 32.8B / 31.2B ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)) | ~$0.08 / $0.28 | Same-family 8×/4.5× scale control + supports thinking-mode ablation on LiveCodeBench. Alternative: `qwen/qwen-2.5-coder-32b-instruct` (~$0.66/$1.00). |
| **Large Baseline 2 (Frontier `N=1`)** | `anthropic/claude-sonnet-4.5` *(or latest non-mandatory-thinking Sonnet / `openai/gpt-4.1` / `google/gemini-2.5-pro`)* | Undisclosed (USD/token Pareto only; excluded from FLOPs axis) | ~$3.00 / $15.00 *(Gemini 2.5 Pro: $1.25 / $10.00)* | Must confirm `reasoning: { enabled: false }` (or minimal effort if mandatory) at `preflight`. |

> **FLOPs convention (to document in ADR)**: Follow Kaplan/Hoffmann/Snell approximation $\text{FLOPs}_{\text{inference}} \approx 2 \cdot N_{\text{active}} \cdot (T_{\text{prompt}} + T_{\text{completion}})$ using **non-embedding active parameters** as primary (and reporting total-parameter sensitivity in an appendix), explicitly noting that prefill vs. decode have different memory-bandwidth utilization even at identical FLOP counts, and excluding closed frontier models from the FLOPs plot (plotted on the verified USD Pareto chart instead).

### 3.3 Budget Projection (Target Cap: $10–$50 USD)

We distinguish **expected-case spend** from **worst-case authorized spend** across **464 task-instances** (`164 HumanEval+` + `150 BigCodeBench-Hard paired` + `150 LiveCodeBench`):
- **Expected-case assumptions**: ~700 input / ~600 output tokens per standard code call; 2 self-test prompts/task × ~900 input / ~700 output tokens (`1 greedy + 16 sampled + 2 test-gen = 19 calls/task × 464 = 8,816 calls/model`, ~6.4M input + ~5.4M output tokens per small model); separate repair trajectories under both `self_generated` (464 tasks) and `native_visible` (up to 389 tasks = 164 HumanEval+ + 75 BCB Complete + 150 LCB -> up to 853 trajectories/model), ~60% triggering repair (avg 2.5 turns); ~2,500 output tokens per LiveCodeBench thinking call.
- **Worst-case saturation assumptions (for hard spend authorization)**: Every code/test call hits `max_tokens = 1536` output (~1,200 input; `10.58M in / 13.54M out` per small model); **100%** of all 853 repair trajectories per model (`self_generated` + `native_visible`) exhaust all 4 turns (`~2,500 in / 1,536 out` per turn = `8.53M in / 5.24M out` per model); every LiveCodeBench thinking call hits `max_tokens = 4096`; plus a 20% retry / smoke-test / in-flight reservation buffer.

| Experiment Component | Expected Tokens (In / Out) | Expected Cost (USD) | Worst-Case Cap Cost (USD) |
| --- | --- | --- | --- |
| Small 1 (`qwen3-4b`, N=1+16 + self-tests, ~$0.08/$0.20) | 6.4M / 5.4M | ~$1.40 | $3.56 |
| Small 2 (`qwen3-8b`, N=1+16 + self-tests, ~$0.12/$0.46) | 6.4M / 5.4M | ~$3.25 | $7.50 |
| Small 3 (`llama-3.1-8b-instruct`, N=1+16 + self-tests, ~$0.05/$0.08) | 6.4M / 5.4M | ~$0.75 | $1.61 |
| Large 1 (`qwen3-32b`, N=1 greedy, ~$0.08/$0.28) | 0.33M / 0.28M | ~$0.11 | $0.24 |
| Large 2 (Frontier, N=1 greedy, e.g. $3/$15) | 0.33M / 0.37M | ~$6.55 *(~$4.10 at $1.25/$10)* | $12.33 |
| Iterative Repair Ablation (`qwen3-4b` + `qwen3-8b`, both regimes: up to 853 traj × 4 turns/model) | ~3.7M / ~1.7M | ~$1.47 | $5.16 |
| LiveCodeBench Thinking Ablation (`qwen3-8b` + `qwen3-32b`, 150 tasks, cap 4096 tok) | 0.25M / 0.75M | ~$0.35 | $0.48 |
| Pilot smoke runs, transient retries & optional LLM classifier validation | — | ~$3.30 *(~24% reserve)* | $6.18 *(20% reserve)* |
| **Total** | **~23.8M / ~19.3M** | **~$17.18 USD** | **~$37.06 USD** |

- **Verdict & enforcement**: Both expected spend (**~$17.18 USD**) and full worst-case saturation (**~$37.06 USD**) stay inside the **$10–$50 USD** budget. The orchestrator must enforce an atomic **in-flight budget ledger** (`spent_usd + reserved_worst_case_inflight_usd <= hard_cap_usd`, default `$40.00`) before dispatching concurrent API requests, paired with a **$45–$50 USD** account credit ceiling (with OpenCode auto-reload disabled).
- **Important uncertainty**: Exact live per-token prices and active non-free endpoints for `qwen3-4b` and frontier models fluctuate on OpenRouter; our `preflight` script must fetch live prices, recompute both expected and worst-case ceilings, and refuse to run if the worst-case authorized ceiling exceeds the configured budget cap.

---

## 4. Benchmarks, Test Boundaries & Docker Sandboxing

### 4.1 `HumanEval+` (EvalPlus)
- **Primary sources**: [github.com/evalplus/evalplus](https://github.com/evalplus/evalplus), official Docker image `ganler/evalplus:latest`.
- **Size**: **164 tasks** (100% Python function synthesis).
- **Native visible tests vs. held-out tests**:
  - **Prompt / visible**: Docstrings in `prompt` typically include `>>>` doctest examples (note: a small subset of HumanEval tasks have 0–1 doctest examples or informal prose examples; exact per-task parsed visible-test count must be logged!).
  - **Held-out final evaluation**: EvalPlus `base_input` (~8 original tests/task) + `plus_input` (~80× expanded automated edge-case tests, averaging ~600–700+ tests/task). Both `base` and `plus` held-out tests remain **strictly isolated** from selection and repair.
- **Execution notes**: EvalPlus supports `--mini` for faster iteration, but final reported numbers should use the **full HumanEval+ suite** (`evalplus.evaluate --dataset humaneval`) inside Docker, recording both `base` and `plus` pass rates (exposing edge-case drops!).

### 4.2 `BigCodeBench-Hard`
- **Primary sources**: [github.com/bigcode-project/bigcodebench](https://github.com/bigcode-project/bigcodebench), HuggingFace `bigcode/bigcodebench-hard`, official Docker image `bigcodebench/bigcodebench-evaluate:latest`.
- **Size**: **148 tasks** total (filtered complex, user-centric subset of the 1,140-task BigCodeBench requiring real-world libraries like `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `requests`, `bs4`, etc.).
- **Verified dataset columns**:
  - `instruct_prompt`: Natural-language instruction **without** `>>>` docstring examples.
  - `complete_prompt`: PEP257-structured docstring with imports, `def task_func(...):`, parameter/return docs, and `>>>` usage examples.
  - `doc_struct`: Serialized JSON breakdown (`description`, `params`, `returns`, `notes`).
  - `test`: Held-out `unittest.TestCase` evaluation suite (**never exposed to models or selection**).
  - `libs`: Stringified Python list literal of required external Python libraries (e.g., `"['subprocess', 'ftplib', 'os']"` on [HuggingFace `bigcode/bigcodebench-hard`](https://huggingface.co/datasets/bigcode/bigcodebench-hard)—**not** strict JSON, so `json.loads` will fail; parse with `ast.literal_eval` followed by strict `list[str]` validation and verify the pinned schema at load time).
- **Paired subset design (75 tasks × 2 = 150 task-instances)**:
  - Stratify 75 tasks from the 148 by library domain (`libs`) with a fixed deterministic seed and run the **exact same 75 tasks** under both `instruct_prompt` and `complete_prompt`.
  - **Critical boundary insight**: `complete_prompt` supplies native `>>>` examples (some of which may involve files/plots/RNG and must be safely parsed and flagged if non-executable), whereas `instruct_prompt` has **zero** native visible examples—creating a natural controlled experiment on whether self-generated unit tests recover performance under underspecified natural-language prompts!
- **Execution notes**: Must run inside a pinned Linux Docker container derived from `bigcodebench/bigcodebench-evaluate` with `--network=none`, memory limits (official guide uses `-m 16g`; adjust per worker count, e.g., 2–4 GB per worker with bounded parallelism), CPU/PID limits, and read-only root + scratch `tmpfs`. Note that BigCodeBench's official sanitizer (`bigcodebench.sanitize`) exists; we should inspect and document our exact deterministic code-extraction policy consistently across models so sanitization never hides genuine syntax/formatting failures without logging them!

### 4.3 `LiveCodeBench` (`code_generation_lite`)
- **Primary sources**: [github.com/LiveCodeBench/LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), HuggingFace `livecodebench/code_generation_lite`.
- **Verified releases**:
  - `release_v5`: 880 problems (May 2023 – Jan 2025).
  - `release_v6`: **1,055 problems** (May 2023 – Apr 2025) from LeetCode, AtCoder, and Codeforces.
- **Verified dataset columns**:
  - `question_id`, `contest_id`, `contest_date`, `platform`, `question_title`, `question_content`, `difficulty` (`easy` / `medium` / `hard`).
  - `starter_code`: Present for functional LeetCode-style tasks; empty for `stdin`/`stdout` competitive programming tasks (our execution harness must cleanly support **both** functional calls and `stdin`/`stdout` subprocesses with strict per-test timeouts!).
  - `public_test_cases`: JSON string of official sample inputs/outputs (**native visible selection tests!**).
  - `private_test_cases`: Held-out hidden tests (**never exposed to models or selection**), serialized as `base64 → zlib → pickle → JSON` (must decode only verified pinned dataset commits inside an isolated loader/container).
  - `metadata`: Function name / execution metadata.
- **Leakage hazard in official LiveCodeBench runner**: In [LiveCodeBench `lcb_runner/benchmarks/code_generation.py`](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/benchmarks/code_generation.py#L97), `get_evaluation_sample()` concatenates `public_test_cases + private_test_cases`. Our pipeline **must never call `get_evaluation_sample()` in candidate selection or iterative repair**; instead, implement a dedicated `SelectionTestAdapter` that reads *only* `public_test_cases` (guarded by unit tests verifying zero access to `private_test_cases`), reserving `private_test_cases` / official evaluation strictly for the isolated final-eval stage.
- **Stratified subset & contamination control (~150 tasks)**:
  - Sample **50 Easy + 50 Medium + 50 Hard** from the **most recent contest dates** in `release_v6` (or verify at dataset download time whether a newer official release tag exists on HuggingFace) using a fixed deterministic seed.
  - **Contamination limitation (explicitly documented)**: `release_v6` ends in April 2025; `Llama-3.1-8B` (July 2024) has zero overlap with post-Aug-2024 problems, whereas `Qwen3` (April/May 2025) and 2025/2026 frontier models may overlap earlier `release_v6` dates. Recording `contest_date` for every task enables post-hoc cutoff-sensitivity checks, and checking for any post-April-2025 `release_v7+` during dataset setup is recommended.

### 4.4 Unified Docker Execution Strategy
- **Finding**: `BigCodeBench` requires the heaviest third-party Python library ecosystem (`bigcodebench/bigcodebench-evaluate:latest`), whereas `HumanEval+` (`evalplus`) and `LiveCodeBench` use lightweight Python standard library + minimal packages.
- **Implication**: Rather than juggling three incompatible host environments on Windows, build either:
  1. **One pinned project evaluation image** extending `bigcodebench/bigcodebench-evaluate:<pinned-tag>` (or pinned Python 3.10/3.11 base + BigCodeBench requirements + `evalplus` + LiveCodeBench runner utilities), OR
  2. **Two pinned official images** (`ganler/evalplus:<pinned-tag>` for HumanEval+ held-out eval, `bigcodebench/bigcodebench-evaluate:<pinned-tag>` for BigCodeBench + LiveCodeBench + selection-test execution) orchestrated via a single uniform Python container runner interface on the host (`uv`).
- Using a **single unified runner interface** over pinned Docker image digest(s) with `--network=none`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=512m` (note: check whether any BigCodeBench library needs exec in `/tmp` or only writable `/tmp`—verify in smoke test!), `--pids-limit`, `--memory`, and per-test hard timeouts guarantees security, POSIX compatibility, and clean separation of **infrastructure errors** vs. **model program errors**.

---

## 5. Unresolved Uncertainties to Resolve at Implementation Preflight

1. **Exact live OpenRouter model slugs, active non-free providers, and exact token rates**: Verify via live `GET https://openrouter.ai/api/v1/models` and `/endpoints` before freezing `models.lock.json` (specifically confirm paid provider availability & quantization for `qwen/qwen3-4b`, `qwen/qwen3-8b`, `meta-llama/llama-3.1-8b-instruct`, `qwen/qwen3-32b`, and chosen frontier baseline, plus whether the frontier model allows `reasoning: { enabled: false }` or requires `minimal`).
2. **LiveCodeBench latest release tag**: Confirm on HuggingFace `livecodebench/code_generation_lite` during dataset pinning whether `release_v6` remains the newest tag or if `release_v7+` exists (prefer the newest official release to maximize post-cutoff coverage).
3. **Exact BigCodeBench-Hard `complete_prompt` doctest parseability rate**: Measure during dataset preprocessing how many of the 75 sampled `complete_prompt` tasks yield executable, deterministic `>>>` visible tests vs. non-executable/mocked examples.
4. **Docker image digest & `tmpfs` flags on Windows Docker Desktop**: Pin exact image digests (never mutable `:latest` tags in locked runs) and verify host-to-container bind-mount performance and `/tmp` permissions on Windows Docker Desktop during the smoke test.

---

## 6. Advisory Sanity Check Disposition (GPT-6.1 Sol, High Reasoning)

Reviewed on 2026-12-04; all six evidence-backed findings accepted and resolved in place:
1. **High (`oracle@N = 0` wording)**: Replaced "unsolvable / capability ceiling" with statistically accurate "no success observed at budget $N$" vs. demonstrated selection failure.
2. **Medium (OpenRouter endpoint pinning)**: Updated routing spec to require a single full endpoint slug, single quantization, `allow_fallbacks: false`, and `require_parameters: true`, verified via preflight probe.
3. **Medium (Expected vs. worst-case budget)**: Relabeled ~$16.51 as expected-case spend and added an explicit worst-case saturation ceiling (~$34.24 at `max_tokens` + 100% repair + 20% reserve) with atomic in-flight budget reservations.
4. **Medium (BigCodeBench `libs` format)**: Corrected from JSON to Python literal string requiring `ast.literal_eval` + `list[str]` validation.
5. **Medium (LiveCodeBench `get_evaluation_sample()` leakage trap)**: Documented explicit ban on using `get_evaluation_sample()` during selection/repair and mandated an isolated `SelectionTestAdapter` reading only `public_test_cases`.
6. **Low (CodeT scoring formula)**: Specified canonical Appendix A/C weighting ($|\text{passing\_tests}| \times \sqrt{|\text{solution\_cluster}|}$) with linear weighting marked as an optional ablation.
