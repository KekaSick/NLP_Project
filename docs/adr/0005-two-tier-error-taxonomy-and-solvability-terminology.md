# 0005: Two-Tier Error Taxonomy and Statistically Grounded Failure Decomposition

We classify failures in two tiers: **Tier 1 (100% automated)** deterministically tags AST/execution outcomes (`L1` syntax/extraction, `L2a` import/API misuse, `L2b` runtime exception, `L2c` timeout/resource limit, `L3` wrong answer split by selection-test pass vs. fail) and decomposes task failures into **Generation Miss** (`Oracle Pass@N = 0`, explicitly labeled *no success observed at budget N*) versus **Selection Failure** (`Oracle Pass@N = 1`, selected **Candidate** fails **Final Evaluation Tests**). **Tier 2 (semantic)** applies a written human annotation rubric adapted from Tambon et al. and Dou et al. to a stratified ~100–150 failure sample to separate specification misunderstanding, algorithmic/logic error, edge-case omission, library/API misuse, and faulty **Self-Generated Tests**, optionally validating a low-cost LLM classifier against human labels via Cohen's $\kappa$.

## Considered Options

- **Automated traceback taxonomy only**: Rejected because Python tracebacks cannot reliably separate *incorrect logic* from *misunderstanding the specification*, which is central to the project's research question.
- **Labeling `Oracle Pass@N = 0` as "unsolvable / capability ceiling"**: Rejected because with finite $N=16$, a problem with 10% per-sample pass probability yields zero successes ~18.5% of the time; stating "no success observed at budget $N$" avoids over-claiming impossibility.
- **Unvalidated LLM-as-a-judge semantic labels across all failures**: Rejected because uncalibrated judge models introduce systematic bias; any full-dataset LLM semantic labeling is gated on measured agreement (Cohen's $\kappa$) against the human-annotated stratified sample.

## Consequences

- The pipeline exports a deterministic, blinded stratified failure packet (CSV/JSONL with prompt, selected candidate, failing held-out summary, and selection-test results) specifically formatted for human Tier-2 coding.
- **Selection Failures** are further flagged for *confident wrong consensus* (when the chosen failing candidate belonged to the largest agreeing execution cluster on **Self-Generated Tests**), directly testing a known weakness of CodeT/MBR-EXEC on small models.
