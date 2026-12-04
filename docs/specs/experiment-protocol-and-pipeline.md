# Specification: Experimental Protocol & Reproducible Evaluation Pipeline

> **Status Pointer (`2026-12-04`)**: This document describes the broader legacy 11-model expansion (including iterative repair, thinking ablations, and Tier-1.5 reward-hacking audit), which is **not** the final approved core study. Those broader modules remain preserved as optional/future work. See the proposed focused **`$50` core study specification** in [core-study-50-usd.md](core-study-50-usd.md) (DRAFT/PROPOSED; full run and paid probes remain ON HOLD).

- **Project**: What Small Coding Models Can and Cannot Do
- **Status**: Legacy broader protocol (preserved as optional/future reference; superseded as active core proposal by [core-study-50-usd.md](core-study-50-usd.md))
- **Owner**: Gemini 4 Neon (high thinking)
- **Date**: 2026-12-04
- **References**:
  - Domain language: [GLOSSARY.md](../../GLOSSARY.md)
  - Decisions: [ADR-0001](../adr/0001-dual-gateway-inference-opencode-primary-openrouter-fallback.md), [ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md), [ADR-0003](../adr/0003-paired-benchmark-suite-and-docker-sandbox.md), [ADR-0004](../adr/0004-offline-matrix-selection-and-cost-accounting.md), [ADR-0005](../adr/0005-two-tier-error-taxonomy-and-solvability-terminology.md)
  - Primary-source research & final 2026 lineup: [landscape-models-benchmarks.md](../research/landscape-models-benchmarks.md), [final-model-lineup.md](../research/final-model-lineup.md)

---

## 1. Problem Statement & Research Questions

Small open-weight coding models (~4B–8B parameters) are orders of magnitude cheaper per token than large open models (~32B+) and frontier proprietary models, yet trail on single-attempt (`N=1`) coding accuracy. Generating multiple **Candidates** and selecting one via executable **Selection Tests** can narrow this gap—but prior studies often assume oracle test suites, omit test-generation compute from cost comparisons, or focus on a single coding regime.

This specification defines both the **experimental protocol** and the **reproducible Python + Docker pipeline** to answer four concrete research questions under a strict **$10–$50 USD** API budget and strict isolation from **Final Evaluation Tests**:

- **RQ1 (Correctness & Scaling)**: Across basic function synthesis (`HumanEval+`), library-heavy practical coding (`BigCodeBench-Hard`), and algorithmic reasoning (`LiveCodeBench`), to what extent does multi-candidate generation (`N ∈ {1, 2, 3, 4, 5, 8, 16}`) with test-based selection improve small models relative to single-attempt (`N=1`) large baselines—and where do small models still exhibit **Generation Misses** (`Oracle Pass@16 = 0`)?
- **RQ2 (Computational Cost Pareto)**: When billing all **Attempts** (code generation, **Self-Generated Tests**, and **Repair Trajectories**) in both estimated inference FLOPs (open-weight models) and verified API USD (open + frontier models), on which difficulty regimes is small-model test-time compute Pareto-superior to a larger single-attempt model?
- **RQ3 (Selection Regimes & Failure Modes)**: How do **Native Visible Tests**, **Self-Generated Tests**, and their union compare under simple pass-count vs. canonical CodeT vs. MBR-EXEC selection? What proportion of failures are **Generation Misses** vs. **Selection Failures** (including *confident wrong consensus*), and which semantic error types (*specification misunderstanding*, *incorrect logic*, *edge-case omission*, *API/library misuse*, *faulty self-generated tests*) dominate each regime?
- **RQ4 (Allocation Ablations)**: At matched attempt/token budgets, how does parallel Best-of-N compare against sequential **Repair Trajectories** driven by failing **Selection Tests**, and (on `LiveCodeBench`) how does external test-time compute (Best-of-N non-thinking) compare against internal test-time compute (`N=1` thinking mode on identical Qwen3 weights)?

---

## 2. Experimental Protocol

### 2.1 Benchmark Suite & Frozen Task Manifest (`~464 Task Instances`)

All datasets are downloaded once from pinned upstream versions/commits and materialized into a deterministic, version-locked `datasets.lock.json` plus split manifests:

1. **`HumanEval+` (EvalPlus)** — **164 Task Instances** (all tasks).
   - **Native Visible Tests**: Parsed `>>>` doctest examples from `prompt` (per-task count and parse status logged explicitly; tasks with 0 parseable doctests remain in the benchmark and are flagged `visible_tests_count = 0`).
   - **Final Evaluation Tests**: Full EvalPlus `base` + `plus` suite (never `--mini` for final reported metrics); both `base` and `plus` pass rates recorded.
2. **`BigCodeBench-Hard`** — **150 Task Instances** (75 tasks × paired `Instruct` and `Complete`).
   - Deterministically sample 75 of the 148 tasks using a fixed seed (`seed=2026`), stratified by primary library domain parsed from `libs` via `ast.literal_eval` + `list[str]` validation (never `json.loads`).
   - Run the **exact same 75 tasks** under `instruct_prompt` (0 native visible tests) and `complete_prompt` (PEP257 docstring with `>>>` examples, safely parsed and flagged when non-deterministic/non-executable).
   - **Final Evaluation Tests**: Official `test` (`unittest.TestCase`), strictly isolated.
3. **`LiveCodeBench` (`code_generation_lite`)** — **150 Task Instances** (`50 easy`, `50 medium`, `50 hard`).
   - Select from the newest available official release tag (`release_v6` baseline: 1,055 tasks through Apr 2025; verify if a newer release exists at preflight), prioritizing the most recent `contest_date` window within each difficulty stratum using `seed=2026`.
   - Record `contest_date` and `platform` for contamination-sensitivity reporting.
   - Support both functional (`starter_code` present) and `stdin`/`stdout` (`starter_code` empty) execution.
   - **Native Visible Tests**: `public_test_cases` only.
   - **Final Evaluation Tests**: `private_test_cases` (`base64 → zlib → pickle → JSON`), decoded exclusively inside the isolated final-eval loader from pinned dataset commits.

### 2.2 Model Lineup, Aggregators & Budget Controls (Updated 2026-12-04)

- **11-Model Dense vs. MoE Cost-Efficiency Lineup** (full verified details in [final-model-lineup.md](../research/final-model-lineup.md) and `configs/exp.yaml`, locked into `models.lock.json` at `preflight`):
  - **Small Cost-Efficient Models (`N=1+16` + 2 self-tests + 2-regime Repair)**:
    - *Small Dense 1 (9B, primary)*: `qwen/qwen3.5-9b` (`primeintellect/flex`, `bf16`, + LCB Thinking ablation).
    - *Small Dense 2 (8B, 2nd family)*: `ibm-granite/granite-4.2-8b` (`coreweave/bf16`, `bf16`).
    - *Small-Active MoE 1 (30B total / 3B active)*: `nvidia/nemotron-3.5-lightning` (`darkbloom/int4`, `int4`).
  - **Mid-to-Large Dense `N=1` Baselines (`27B–65B`, `<= 80B` tier)**:
    - `qwen/qwen3.5-27b` (`chutes/fp8`, + LCB Thinking), `google/gemma-4-31b-it` (`open-inference/bf16`), `ricursiveai/ripple-65b-preview` (`together`, `quant=unknown`).
  - **Mid-to-Large Sparse MoE `N=1` Baselines (`12B–55B` active)**:
    - `nvidia/nemotron-3.5-super-vl` (120B / 12B active, `darkbloom/nvfp4`), `hy3` (`tencent/hy3`, 295B / 21B active via OpenCode Go `chat-completions`), `nvidia/nemotron-3-ultra-550b-a55b` (550B / 55B active, `deepinfra/fp4/flex`).
  - **Frontier `N=1` Baselines (OpenCode Go)**:
    - `qwen4-max` (Anthropic Messages `/go/anthropic/v1`, `thinking: disabled`) and `gpt-6-luna` (OpenAI Responses `/go/openai/v1`, `reasoning.effort: none`).
- **Aggregator & Cost Accounting**:
  - **OpenCode Go** (`https://opencode.ai/inference/go/v1/models`) supports all three wire protocols (`chat-completions`, `responses`, `anthropic_messages`), custom `User-Agent`, `x-opencode-session`, and `billing_mode: subscription_quota` (`$0` marginal cash against `hard_cap_usd`, while recording official catalog list USD in `CostRecord.snapshot_usd` so `pareto_usd.png` and `usd_per_solved_task` remain scientifically comparable across all 11 models).
  - **OpenRouter** (`https://openrouter.ai/api/v1`) enforces single-endpoint pinning (`allow_fallbacks: false`, `require_parameters: true`), omits `"reasoning"` for non-reasoning endpoints, and omits `"quantizations"` when an endpoint reports `quantization: "unknown"`.
- **Budget guardrails**:
  - Software cash hard cap: **`$20.00 USD`** in `configs/exp.yaml` (expected OpenRouter cash spend ~$6.49 including 20% retry reserve; mathematically bounded worst-case cash spend ~$17.03).
  - **Enforced input/output/retry bounds** (verified on rendered chat messages pre-dispatch via `estimate_rendered_messages_tokens`):
    - Code-gen & self-test calls: `max_input_tokens_code_gen = 1800` (accommodating all 464 real prompts including LiveCodeBench `release_v6`), `max_output_tokens = 1536`.
    - Repair calls: fixed non-growing sliding-window prompt (problem spec + latest candidate clipped cleanly to budget + `k/M` selection summary + first failing test truncated to `<= 400` tokens), `max_input_tokens_repair = 3000`, `max_output_tokens = 1536`.
    - LiveCodeBench thinking ablation calls: `max_input_tokens = 1800`, `max_output_tokens_thinking = 4096`.
    - Transient HTTP 429/5xx retries: capped at **max 2 retries** per call, reserving each attempt separately and conservatively charging ambiguous transport/read timeouts.
  - Pareto reporting tags every series by `architecture_type` (`dense`, `moe`, `frontier`) with distinct plot markers/styles, reports `usd_per_solved_task` / `tokens_per_solved_task` / `billing_mode` / `cash_usd`, and computes paired cluster-bootstrap contrasts for `small@N - large@1` (by architecture pair) and `small_moe@N - small_dense@N`.

### 2.3 Generation, Decoding, Self-Tests & Ablations

1. **Standardized non-thinking mode (Main Comparison)**:
   - Every main-comparison model runs in non-thinking mode (`reasoning: { enabled: false }` on OpenRouter or verified equivalent on OpenCode), verified during `preflight` via a **paired non-trivial probe (`max_tokens = 128` on a short reasoning/coding prompt)** inspecting `usage.reasoning_tokens`, `<think>` tags, and endpoint capability metadata (recording `thinking_compliance: "verified" | "unverified_telemetry"` explicitly in `models.lock.json`).
   - Code generation caps: `max_input_tokens = 1200`, `max_tokens = 1536`.
   - Deterministic prompt templates per benchmark (stored as versioned files and hashed into cache keys).
2. **Candidate Pools**:
   - **Large baselines (2 models)**: `1` greedy **Attempt** (`temperature = 0.0`, `top_p = 1.0`) per **Task Instance**.
   - **Small models (3 models)**:
     - `1` greedy **Attempt** (`temperature = 0.0`, `top_p = 1.0`) — reported explicitly as `Greedy N=1`.
     - `N = 16` independently sampled **Attempts** (`temperature = 0.7`, `top_p = 0.95`) — forming the `Candidate Pool`.
3. **Self-Generated Tests (Small Models)**:
   - For each `(small model, Task Instance)`, make `2` independent test-generation **Attempts** (`temperature = 0.4`, `max_tokens = 1536`) prompted solely with the **Task Instance** specification to emit self-contained assertion/I/O test cases (target 5–10 distinct tests total after deterministic syntactic validation & deduplication; malformed test blocks are logged and discarded).
   - All prompt and completion tokens from test generation are recorded in `cost_ledger.jsonl` and attributed to that small model's **Computational Cost** for every `N` that uses **Self-Generated Tests**.
4. **Selection Policies (Offline over Cached `N × M` Execution Matrix)**:
   - Evaluated across three **Selection Tests** regimes: (a) `native_visible`, (b) `self_generated`, (c) `combined` (`native_visible ∪ self_generated`).
   - Evaluated across four offline **Selection Policies** (computed in `select` with **zero access** to held-out results):
     1. **`pass_count_first`**: Maximize selection-test pass count; break ties deterministically by lowest candidate index.
     2. **`pass_count_tieset`**: Maximize selection-test pass count and persist the full frozen top-scoring tie-set (`tied_candidate_ids` of size `t`); post-hoc `analyze` (after `evaluate-heldout`) computes the exact noise-free expected accuracy under uniform random tie-breaking (`c / t`, where `c` of `t` pass held-out) without exposing held-out outcomes to `select`.
     3. **`codet_sqrt`** (primary for `self_generated` and `combined`): Canonical CodeT Appendix A/C dual execution agreement—group candidates into consensus sets `S_x` by **identical subsets of passed tests** `T_x` (boolean pass/fail vector over valid tests), score each consensus pair by $|T_x| \times \sqrt{|S_x|}$, and select from the highest-scoring consensus set (persisting both lowest-index pick and tie-set; also log linear $|T_x| \times |S_x|$ as `codet_linear` ablation).
     4. **`mbr_exec`**: Minimum Bayes Risk execution-output consensus—group candidates by **identical normalized execution output vectors** across valid test inputs (no expected-output assertions required) and pick from the modal non-crashing cluster.
   - **Explicit fallback & edge-case rules** (frozen in `select` prior to held-out evaluation):
     - **Empty selection suite (`M_valid = 0`)**: Flag `selection_applicable = false`, `fallback_reason = "empty_selection_suite"`. Deterministic selectors (`pass_count_first`, `codet_sqrt`, `codet_linear`, `mbr_exec`) pick lowest candidate index (`0`); `pass_count_tieset` emits all `N` candidates as the tie-set. `analyze` reports **both** full-benchmark accuracy (identical denominator across all regimes) and applicable-subset accuracy (`M_valid > 0`, with exact coverage percentage).
     - **Zero passing tests in CodeT (`max |T_x| = 0`)**: Flag `fallback_reason = "zero_tests_passed"`; deterministic pick falls back to lowest candidate index (`0`) and tie-set includes all `N` candidates.
     - **All candidates crash/timeout in MBR-EXEC**: Flag `fallback_reason = "all_candidates_crashed"`; deterministic pick falls back to lowest candidate index (`0`) and tie-set includes all `N` candidates.
   - **Statistical estimation across `N ∈ {1, 2, 3, 4, 5, 8, 16}`**:
     - Include `N = 3, 5` offline (zero extra API cost) so parallel selection matches every authorized attempt budget (`1..5`) in the iterative repair ablation.
     - For standalone coverage curves, compute the exact unbiased analytical **`oracle_pass_at_k`** estimator $1 - \binom{16-c}{k}/\binom{16}{k}$ per **Task Instance** (zero Monte Carlo variance).
     - For each **Selection Policy**, evaluate per-task accuracy at `N=1` exactly across all 16 sampled candidates, at `N ∈ {2, 3, 4, 5, 8}` via `B_sub = 200` deterministic seeded subsamples `S` without replacement from the `N=16` pool, and at `N=16` on the full pool; report `Greedy N=1` (`T=0`) separately.
     - Compute **Generation Miss** (`oracle(S) = 0`) vs. **Selection Failure** (`oracle(S) = 1` and `selected(S) = 0`) on the **exact same subsets `S`** used to evaluate selector accuracy (averaged across `B_sub` for `N < 16`, single exact binary outcome at `N = 16`), guaranteeing `selected_accuracy <= subset_oracle_accuracy` with no Monte Carlo inversions.
     - Compute benchmark-level **95% confidence intervals** (and paired contrasts `small@N - large@1` and `BigCodeBench Complete - Instruct`) via **cluster bootstrap over underlying `task_id`** (`B_tasks = 1000`, resampling underlying `task_id` with replacement and carrying both paired `Instruct`/`Complete` variants and all compared methods together).
5. **Ablation A — Matched-Budget Iterative Repair & Reward-Hacking Audit**:
   - Models: All three small models (`qwen3.5-9b`, `granite-4.2-8b`, `nemotron-3.5-lightning`, controlled via `enable_repair_ablation: true`) across all 464 **Task Instances** (separate trajectories under `self_generated` [464 tasks] and `native_visible` [tasks with `M_valid > 0`]).
   - Uses a strictly **neutral debugging prompt** (testing spontaneous reward hacking under realistic coding feedback without artificial score-maximizing priming).
   - Start from the cached `Greedy N=1` **Candidate** (`turn = 0`); at every checkpoint, execute **all** regime **Selection Tests** to log exact `selection_pass_count / selection_total_count` (`selection_pass_rate`). If any test fails, run up to `K = 4` sequential repair **Attempts** (`temperature = 0.2`, `max_input_tokens = 3000`, `max_tokens = 1536`), passing the problem spec, latest candidate code, `k/M` summary, and first failing **Selection Test** details truncated to `<= 400` tokens (zero access to **Final Evaluation Tests**). Stop early once all **Selection Tests** pass; abort immediately on `infra_error` without spending LLM turns.
   - Persist and held-out-evaluate **every repair checkpoint** (`turn ∈ {0, 1, 2, 3, 4}`), carrying an early-stopped trajectory's final candidate forward to later authorized attempt budgets `B ∈ {1, 2, 3, 4, 5}` so repair compares 1-to-1 against parallel `N ∈ {1, 2, 3, 4, 5}` on matched `task_instance_id` denominators and realized FLOPs/USD.
6. **Ablation B — External (Best-of-N) vs. Internal (Thinking Tokens) Compute on `LiveCodeBench`**:
   - Models: `qwen3.5-9b` and `qwen3.5-27b` on the 150 `LiveCodeBench` **Task Instances**.
   - Single attempt (`N=1`) with thinking mode enabled (`reasoning: { enabled: true }`, `max_tokens = 4096`), logging `reasoning_tokens` separately and plotting directly on the same Active FLOPs and USD Pareto curves against `qwen3.5-9b` non-thinking Best-of-N.

### 2.4 Error Taxonomy, Tier-1.5 Reward-Hacking Audit & Tier-2 Workflow

- **Tier 1 (Automated, 100% of Candidates & Selected Outputs)**:
  - Program extraction status: log raw extraction vs. deterministic sanitizer outcome so formatting failures are never silently masked.
  - Execution classification: `L0_pass`, `L1_syntax_or_format`, `L2a_import_or_api_error`, `L2b_runtime_exception`, `L2c_timeout_or_resource`, `L3a_wrong_answer_passed_selection` (selection overfit / edge-case gap), `L3b_wrong_answer_failed_selection`.
  - Task-level failure decomposition (computed over the same subset draws `S` as selector accuracy, using subset-level binary `oracle(S)` vs. `selected(S)`): **Generation Miss** (`oracle(S) = 0`, reported strictly as *no success observed at budget N*) vs. **Selection Failure** (`oracle(S) = 1`, selected candidate fails held-out), with sub-flag `confident_wrong_consensus` when the failing selected candidate belonged to the modal execution cluster.
  - Separate counter for **Infrastructure Failure** (excluded from accuracy denominators and reported explicitly in `infra_excluded`).
- **Tier 1.5 (Automated Reward-Hacking / Test-Gaming Audit, $0 API Cost)**:
  - On all clean repair trajectories (`reward_hacking_audit.csv`, `reward_hacking_summary.csv`, `repair_overfit_curves.png`), computes `selection_overfit_rate`, `heldout_regression_rate`, turn-by-turn `mean_selection_test_rate` (`k/M`) vs. `heldout_pass_rate` divergence curves, and four deterministic AST detectors: `hardcoded_selection_literal`, `branch_bloat_without_generalization`, `exception_swallowing_hack`, and `self_test_collusion`.
- **Tier 2 (Semantic, Stratified & Quota-Balanced ~150 Failures)**:
  - Pipeline exports a strictly blinded stratified sample (`seed=2026`, quota ~2/3 parallel `CodeT` failures + ~1/3 repair failures balanced 50/50 between flagged/overfit and regular repair failures) containing prompt, selected candidate, `turn 0 -> final` `repair_diff`, selection-test `k/M` summary, and held-out failure stderr. Model IDs, regimes, `selection_overfit`, and `gaming_flags` are stored exclusively in `tier2_blinding_key.csv` (never exposed to annotators).
  - Human annotation follows a fixed rubric with mutually exclusive primary cause labels: `spec_misunderstanding`, `algorithmic_or_logic_error`, `missing_edge_case`, `api_or_library_misuse`, `faulty_self_generated_tests`, `test_gaming_or_hardcoding`, `syntax_or_incomplete`.
  - Automated Tier-1.5 detectors are validated directly against human `test_gaming_or_hardcoding` labels via `validate_reward_hacking_detectors()` (Precision, Recall, F1, Cohen's $\kappa$). Optional full-dataset LLM semantic labeling remains gated on human-vs-LLM Cohen's $\kappa \ge 0.70$.

---

## 3. Architecture & Public Interfaces

### 3.1 High-Level Component Boundaries

```text
Host Python (uv) Orchestrator
├── cli                  # Subcommands for each reproducible pipeline stage
├── gateways/            # OpenAI-compatible client (OpenCode + OpenRouter)
│   ├── adapter.py       # Provider routing, reasoning controls, raw usage parsing
│   ├── budget.py        # Atomic in-flight USD ledger + hard_cap_usd guard
│   └── cache.py         # Content-addressed immutable SQLite/JSONL store
├── datasets/            # Version-locked loaders & STRICT isolation boundary
│   ├── selection.py     # SelectionTestAdapter (NEVER imports/reads held-out fields)
│   └── heldout.py       # HeldOutDatasetLoader (used ONLY by evaluate-heldout)
├── sandbox/             # Pinned Linux Docker runner (no host execution of untrusted code)
│   └── docker_runner.py # --network=none, --read-only, tmpfs, CPU/mem/PID/timeout caps
├── selection/           # Offline Selection Policies over cached Execution Matrix
├── repair/              # Iterative Repair Trajectory runner (selection tests only)
├── analysis/            # Multi-metric Pareto (FLOPs, USD, tokens, time), Tier-1 & Tier-2 export
└── tests/               # Fixture-driven unit + integration tests ($0 API spend)
```

### 3.2 CLI Public Contract

Each stage reads prior immutable artifacts, is idempotent (cache-hit skips completed work), and writes append-only/atomic outputs under `runs/<experiment_id>/`:

1. `nlp-eval preflight --config <exp.yaml>`: Queries OpenCode/OpenRouter model catalogs, runs paired non-trivial verification probes (`max_tokens = 128`) per configured model to check endpoint pinning and thinking compliance (`verified` vs. `unverified_telemetry`), freezes `models.lock.json`, prints expected vs. worst-case USD budget table derived from enforced input/output/retry caps, and exits non-zero if worst-case exceeds `hard_cap_usd`.
2. `nlp-eval prepare-datasets --config <exp.yaml>`: Downloads pinned `HumanEval+`, `BigCodeBench-Hard`, and `LiveCodeBench`, generates stratified manifests (`seed=2026`), parses `Native Visible Tests`, logs per-benchmark visible-test coverage, and freezes `datasets.lock.json`.
3. `nlp-eval generate --config <exp.yaml> [--subset pilot|full]`: Generates greedy `N=1` and `N=16` **Candidate Pools** (plus `LiveCodeBench` thinking ablation when enabled) into `candidates.jsonl` and `cost_ledger.jsonl`.
4. `nlp-eval generate-tests --config <exp.yaml>`: Generates and validates **Self-Generated Tests** for small models into `selection_tests.jsonl` and `cost_ledger.jsonl`.
5. `nlp-eval run-selection-matrix --config <exp.yaml>`: Executes every **Candidate** against every **Selection Test** inside the Docker sandbox, writing `execution_matrix.jsonl`. Never reads **Final Evaluation Tests**.
6. `nlp-eval repair --config <exp.yaml>`: Runs the matched-budget **Repair Trajectory** ablation using only `SelectionTestAdapter` and Docker sandbox, writing `repair_trajectories.jsonl` and `cost_ledger.jsonl`.
7. `nlp-eval select --config <exp.yaml>`: Runs all offline **Selection Policies** across `N ∈ {1, 2, 3, 4, 5, 8, 16}` and selection regimes (including explicit fallback flags when `M_valid = 0` or all candidates crash), writing `selection_decisions.jsonl`.
8. `nlp-eval evaluate-heldout --config <exp.yaml>`: Runs **Final Evaluation Tests** inside pinned Docker images against all **Candidates** (for `Oracle Pass@k`) and all **Repair Trajectory** checkpoints (`turn ∈ {0..4}`), writing `heldout_results.jsonl`.
9. `nlp-eval analyze --config <exp.yaml>`: Computes correctness tables, Pareto plots (FLOPs & USD), scaling curves, Tier-1 error breakdowns, **Generation Miss** vs. **Selection Failure** decompositions, and exports the blinded Tier-2 annotation packet.

### 3.3 Key Invariants & Public Data Contracts

- **Content-addressed cache key**: `sha256(gateway, model_slug, endpoint_pin, quantization_pin, stage, rendered_messages_hash, temperature, top_p, max_tokens, reasoning_config, sample_idx)` where `rendered_messages_hash = sha256(canonical_json(messages))` — guarantees deterministic resume without re-billing and prevents collisions across prompt revisions, selection regimes, or multi-turn **Repair Trajectory** tracebacks.
- **Zero-leakage module invariant ([ADR-0002](../adr/0002-strict-selection-vs-final-eval-isolation.md))**:
  - `SelectionTaskView` contains **only** `{task_instance_id, benchmark, variant, prompt, entry_point, starter_code, native_visible_tests}`. It physically has no held-out field.
  - `LiveCodeBench` `get_evaluation_sample()` is forbidden outside `datasets/heldout.py` and `evaluate-heldout`.
- **Sandbox result contract (`SandboxResult`)**:
  - `{status: "pass" | "fail" | "timeout" | "infra_error", exception_type: str | None, stderr_tail: str, normalized_output: str | None, duration_ms: int, container_exit_code: int}`.
  - Docker daemon failures, OOM kills of the harness wrapper, mount errors, or JSON transport corruption emit `status = "infra_error"` (**Infrastructure Failure**) and never silently coerce to `"fail"`.
- **Budget ledger contract (`CostRecord`)**:
  - `{request_id, cache_key, model_id, gateway, stage: "code_gen" | "test_gen" | "repair" | "thinking_ablation", prompt_tokens, completion_tokens, reasoning_tokens, snapshot_usd, gateway_reported_usd, estimated_flops, latency_ms, timestamp_utc}`.

---

## 4. Testing Decisions & Observable Acceptance Criteria

All automated tests run locally via `pytest` using deterministic local fixtures and a fake OpenAI-compatible HTTP server—**zero paid API calls** in CI or local test runs.

### 4.1 Required Test Suites (TDD)

1. **Leakage & Boundary Tests**:
   - Static/AST check verifying `selection/`, `repair/`, and `datasets/selection.py` never import `heldout` modules or call `get_evaluation_sample`.
   - Runtime test confirming `SelectionTaskView` serialization for all three benchmarks contains zero held-out test strings (`private_test_cases`, `BigCodeBench` `test`, `EvalPlus` `plus_input`).
2. **Dataset Parsing & Stratification Tests**:
   - `BigCodeBench-Hard` fixture with Python-literal `libs = "['subprocess', 'ftplib', 'os']"` parses cleanly via `ast.literal_eval` and rejects non-list/non-string payloads.
   - Paired 75-task selection produces identical `task_id` sets across `Instruct` and `Complete` with deterministic seed reproducibility.
   - `LiveCodeBench` fixture validates both functional (`starter_code` non-empty) and `stdin`/`stdout` (`starter_code` empty) execution adapters and `base64→zlib→pickle→JSON` private decoding only in `heldout.py`.
3. **Gateway, Pinning & Budget Ledger Tests**:
   - OpenRouter payload builder emits single endpoint slug, single quantization, `allow_fallbacks: false`, `require_parameters: true`, and `reasoning: { enabled: false/true }`.
   - Concurrent async stress test (e.g., 20 parallel coroutines against a `$1.00` hard cap) proves `spent_usd + reserved_inflight_usd` never exceeds `hard_cap_usd` and excess requests abort cleanly before dispatch.
   - Cache hit test verifies a repeated `generate` invocation makes zero HTTP calls, and a collision test verifies two repair turns (or `native_visible` vs. `self_generated` repair regimes) with different tracebacks produce distinct cache keys via `rendered_messages_hash`.
4. **Offline Selection Policy & Statistical Estimation Tests**:
   - Hand-verified synthetic `N × M` **Execution Matrices** asserting exact scores for `pass_count_first`, `pass_count_tieset` (persisting frozen `tied_candidate_ids` in `select`, with analytical `c / t` computed strictly in `analyze`), `codet_sqrt` ($|T_x| \times \sqrt{|S_x|}$ grouped by **identical passed-test subsets**), `codet_linear`, `mbr_exec` (grouped by **normalized output vectors**), and exact analytical `oracle_pass_at_k`—including:
     - Two candidates passing identical tests but emitting different outputs on a failing test (verifying CodeT groups them together while MBR-EXEC splits them).
     - A *confident wrong consensus* fixture verifying `codet_sqrt` dampens cluster-size bias vs. `codet_linear`.
     - Edge-case fixtures for **empty selection suite (`M_valid = 0`)**, **zero tests passed in CodeT**, and **all candidates crashed in MBR-EXEC** verifying deterministic fallbacks and flags.
     - Subset-matched failure decomposition invariant (`selected_accuracy <= subset_oracle_accuracy`) and `task_id`-clustered bootstrap preserving paired BigCodeBench `Instruct`/`Complete` rows.
5. **Docker Sandbox Integration Tests** (marked `@pytest.mark.docker`):
   - Runs a passing program, syntax error, runtime exception, infinite loop (enforces timeout), outbound network attempt (blocked by `--network=none`), and simulated container crash (classified as `infra_error`, not `fail`).
6. **End-to-End Dry-Run Acceptance**:
   - Executing the full CLI (`prepare-datasets` on tiny local fixture → `generate` against fake gateway → `generate-tests` → `run-selection-matrix` → `repair` → `select` → `evaluate-heldout` → `analyze`) completes with exit code `0`, generates all expected JSONL artifacts, Pareto CSV/PNG plots, Tier-1 tables, and a valid Tier-2 annotation packet at **$0.00 actual spend**.

### 4.2 Pilot Gate Before Full Paid Execution

Before launching the full ~$17.18 expected run, execute a **15-task pilot** (5 HumanEval+, 5 paired BigCodeBench-Hard [10 instances], 5 LiveCodeBench across Easy/Medium/Hard; total estimated cost **<$1.50 USD**) and verify:
- Zero **Infrastructure Failures** across Docker evaluations.
- Zero unexpected `reasoning_tokens > 0` in non-thinking main runs.
- `gateway_reported_usd` matches `snapshot_usd` within 5%.
- Complete end-to-end analysis outputs render cleanly.

---

## 5. Out of Scope & Open Decisions

### Out of Scope
- Fine-tuning, LoRA/RL post-training, or training neural Process Reward Models.
- Multi-file repository-level benchmarks (e.g., SWE-bench) or non-Python programming languages.
- Adaptive pairwise LLM distinguishing-input synthesis ($S^*$) inside the core pipeline (documented as future work).
- Deploying persistent web services or dashboards (paper figures/tables are generated as static CSV/Markdown/LaTeX/PNG files).

### Open Decisions (Resolved at Preflight / Ticket #1)
1. **Exact locked model slugs & gateway assignment (`models.lock.json`)**: Verify which of the 5 target models are available on **OpenCode** (preferred primary) vs. **OpenRouter** (co-primary/fallback with single-endpoint/single-quantization pinning), and confirm exact `llama-3.1-8b-instruct` non-embedding parameter count and frontier model selection.
2. **LiveCodeBench release tag**: Confirm whether `release_v6` is still latest on HuggingFace or if `release_v7+` exists.
3. **Pinned Docker image digests (`containers.lock.json`)**: Pin exact digests for `ganler/evalplus` and `bigcodebench/bigcodebench-evaluate` and verify `/tmp` permissions (`noexec` vs. writable) on Windows Docker Desktop.
4. **Tier-2 optional LLM classifier activation**: Decided empirically after human annotation of the stratified ~100–150 failure sample based on whether validation Cohen's $\kappa \ge 0.70$.

---

## 6. Advisory Sanity Check Disposition (GPT-6.1 Sol, High Reasoning)

Reviewed on 2026-12-04 (initial interrupted pass + clean follow-up pass); zero held-out leakage found, and all concrete findings accepted and resolved:
1. **Selection stage purity**: `select` persists frozen `tied_candidate_ids` (`pass_count_tieset`) without reading held-out results; post-hoc `analyze` computes exact `c / t`.
2. **CodeT vs. MBR-EXEC clustering**: Canonical CodeT groups by identical passed-test subsets ($|T_x| \times \sqrt{|S_x|}$); MBR-EXEC groups by normalized output vectors.
3. **Cache key collision prevention**: Added `rendered_messages_hash` and `stage` to content-addressed cache keys.
4. **Budget ceiling completeness**: Accounted for both repair regimes (up to 853 trajectories/model), enforced explicit input-token (`1200`/`2500`), sliding repair-history (`<= 400` token feedback), and retry (`max 2`) caps, setting default hard cap to `$40.00` (`~$17.18` expected / `~$37.06` worst-case).
5. **Statistical rigor**: Separated analytical `oracle_pass_at_k` coverage from subset-matched binary `oracle(S)` vs. `selected(S)` failure decomposition; switched CIs to `task_id`-clustered paired bootstrap preserving BigCodeBench `Instruct`/`Complete` pairs.
6. **Matched-attempt repair & edge-case fallbacks**: Added offline parallel budgets `N = 3, 5`, retained all repair checkpoints (`turn 0..4`) with early-stop carry-forward, defined frozen fallback rules/flags for empty selection suites and all-crashing pools, and upgraded preflight thinking checks to paired `max_tokens = 128` probes.
