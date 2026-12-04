# 0002: Strict Architectural Isolation Between Selection Tests and Final Evaluation Tests

**Selection Tests** (**Native Visible Tests** and **Self-Generated Tests**) and **Final Evaluation Tests** are stored, loaded, and executed through physically separated adapters and pipeline stages. Modules responsible for candidate generation, **Selection Policy** ranking, and **Repair Trajectory** feedback never import, read, or accept **Final Evaluation Tests** data structures, and automated unit tests assert zero access to held-out fields (`evalplus` base/plus, `BigCodeBench` `test`, `LiveCodeBench` `private_test_cases`).

## Considered Options

- **Partitioning official held-out suites into selection vs. final splits**: Rejected because it degrades held-out benchmark rigor, diverges from published HumanEval+/BigCodeBench scores, and blurs real-world availability of selection tests.
- **Reusing upstream benchmark helper functions (e.g., LiveCodeBench `get_evaluation_sample()`) across both selection and evaluation**: Rejected because `lcb_runner/benchmarks/code_generation.py` concatenates `public_test_cases + private_test_cases` inside `get_evaluation_sample()`, creating a severe silent leakage hazard if called during selection or repair.

## Consequences

- LiveCodeBench's `get_evaluation_sample()` is explicitly prohibited in selection and repair code; a dedicated `SelectionTestAdapter` reads only `public_test_cases`.
- On `BigCodeBench-Hard` `Instruct` (which contains zero `>>>` prompt examples), only **Self-Generated Tests** are available for selection; native visible coverage is logged explicitly per **Task Instance** rather than backfilled from held-out `test`.
- Held-out evaluation executes strictly as a post-hoc scoring stage after all **Candidates**, **Self-Generated Tests**, **Repair Trajectories**, and **Selection Policy** choices are frozen on disk.
