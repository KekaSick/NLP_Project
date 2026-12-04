# What Small Coding Models Can and Cannot Do

Shared vocabulary for the experimental protocol, execution pipeline, cost accounting, and error analysis comparing multi-candidate small coding models against single-attempt large models.

## Language

### Benchmarks & Inputs

**Task Instance**:
A single benchmark prompt-evaluation unit identified by benchmark, task ID, and prompt variant (e.g., `BigCodeBench-Hard` `Instruct` vs. `Complete`).
_Avoid_: Problem, item, sample, prompt

**Native Visible Tests**:
Test inputs or interactive examples explicitly present in a **Task Instance** prompt or official public sample field (such as `LiveCodeBench` `public_test_cases` or `HumanEval+` / `BigCodeBench-Hard` `Complete` `>>>` doctests).
_Avoid_: Public eval tests, sample eval, visible ground truth

**Self-Generated Tests**:
Unit tests synthesized by the evaluated small model solely from the **Task Instance** specification, with zero access to **Final Evaluation Tests**.
_Avoid_: Synthetic ground truth, pseudo-tests, AI tests

**Selection Tests**:
The test suite authorized to score, rank, or drive iterative repair of **Candidates** for a **Task Instance**, drawn strictly from **Native Visible Tests**, **Self-Generated Tests**, or their union.
_Avoid_: Dev tests, validation tests, public tests (when ambiguous)

**Final Evaluation Tests**:
The strictly held-out official benchmark test suite (`HumanEval+` EvalPlus base+plus, `BigCodeBench-Hard` `unittest.TestCase`, or `LiveCodeBench` `private_test_cases`) used solely to measure final correctness and never exposed to prompting, **Selection Policy** ranking, or repair feedback.
_Avoid_: Ground-truth tests, hidden selection tests, test set

### Generation & Selection

**Attempt**:
A single model inference call (code generation, **Self-Generated Tests** synthesis, or one repair turn) billed toward **Computational Cost**.
_Avoid_: Try, rollout, query

**Candidate**:
A single complete program solution extracted from a code-generation **Attempt** for a **Task Instance**.
_Avoid_: Sample, completion, output, generation

**Candidate Pool**:
The immutable, cached set of **Candidates** generated for one `(model, Task Instance)` pair—comprising one greedy `N=1` **Candidate** (`T=0`) and `N=16` independently sampled **Candidates** (`T>0`)—from which smaller budgets `N ∈ {1, 2, 3, 4, 5, 8, 16}` are evaluated offline.
_Avoid_: Batch, sample bank, rollout cache

**Execution Matrix**:
The cached `N × M` record of execution outcomes (pass/fail, normalized return value or stdout, exception class, timeout flag, and wall-clock runtime) obtained by running every **Candidate** in a **Candidate Pool** against every test in a **Selection Tests** suite inside the sandbox.
_Avoid_: Score matrix, test table, eval grid

**Selection Policy**:
A deterministic offline algorithm that inspects an **Execution Matrix** (and optionally candidate execution outputs) to choose one **Candidate** from a **Candidate Pool** at budget `N` (e.g., highest pass-count with tie-break, canonical CodeT dual execution agreement, or MBR-EXEC output consensus).
_Avoid_: Reranker, verifier, picker

**Repair Trajectory**:
A sequential chain of up to `K` **Attempts** in which an initial **Candidate** is iteratively revised using only failing **Selection Tests** execution feedback, compared at matched attempt/cost budget against parallel **Candidate Pool** selection.
_Avoid_: Debug loop, refinement run, multi-turn chat

### Measurement & Error Analysis

**Computational Cost**:
The multi-metric resource footprint of solving a **Task Instance**—always including code generation, **Self-Generated Tests** synthesis, and **Repair Trajectory** turns—reported via estimated inference FLOPs (`2 × non-embedding active parameters × total tokens` for open-weight models), verified API USD spend, token counts (input, output, and reasoning tokens separately), and wall-clock latency (API vs. local sandbox CPU time).
_Avoid_: Price, latency, compute (when unqualified)

**Oracle Pass@k**:
The indicator (and benchmark average) of whether at least one **Candidate** among `k` sampled **Candidates** passes all **Final Evaluation Tests**, serving as the retrospective generation upper bound against which a **Selection Policy** is measured.
_Avoid_: True pass@k, upper-bound accuracy

**Selection Failure**:
An outcome in which **Oracle Pass@k** is 1 (at least one **Candidate** in the **Candidate Pool** passes **Final Evaluation Tests**) but the **Candidate** chosen by the **Selection Policy** fails **Final Evaluation Tests**.
_Avoid_: Ranking error, verifier miss

**Generation Miss**:
An outcome in which zero **Candidates** in the **Candidate Pool** pass **Final Evaluation Tests** at budget `N` (`Oracle Pass@N = 0`); does not by itself prove absolute impossibility at larger `N`.
_Avoid_: Unsolvable task, capability ceiling, hard fail

**Infrastructure Failure**:
A failure caused by the experimental harness, API gateway outage, Docker runtime, or container resource misconfiguration rather than by a model-generated **Candidate**; tracked separately and never counted as a model program error.
_Avoid_: System bug, runtime crash, eval error
