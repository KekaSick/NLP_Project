# 0004: Offline Execution-Matrix Selection and Multi-Metric Cost Accounting

For each small model and **Task Instance**, we generate and immutably cache one **Candidate Pool** (greedy `N=1` at `T=0`, plus `N=16` sampled at `T>0`) and **Self-Generated Tests**, execute every **Candidate** against every **Selection Test** to persist the full `N × M` **Execution Matrix**, and evaluate all budget points (`N ∈ {1, 2, 3, 4, 5, 8, 16}`) and **Selection Policies** offline at zero extra API cost. **Computational Cost** is reported jointly via estimated inference FLOPs (`2 × non-embedding active params × total tokens` for open-weight models), verified API USD spend (open + frontier), token breakdowns (input/output/reasoning/test-gen/repair), and wall-clock latency (API vs. sandbox CPU).

## Considered Options

- **Separate live API runs per `N` or per selection algorithm**: Rejected because it wastes budget on redundant inference and introduces sampling variance between selectors.
- **Linear CodeT weighting (`|passing_tests| × |cluster|`) or adaptive pairwise distinguishing-input synthesis ($S^*$) as the primary selector**: Rejected as primary because CodeT Appendix A/C uses $|\text{passing\_tests}| \times \sqrt{|\text{cluster}|}$ to avoid over-weighting large systematic-error clusters, and adaptive LLM tie-breaking adds extra paid API calls per tie pair. Linear weighting can still be logged as a free offline ablation.
- **Single cost metric (USD only or FLOPs only)**: Rejected because USD pricing reflects provider margins and fluctuates over time, whereas closed frontier models do not publish active parameter counts required for FLOPs estimation.

## Consequences

- All offline **Selection Policies**—simple pass-count (+ deterministic first-index and frozen tie-set for post-hoc analytical random tie-breaking), canonical CodeT ($|T_x| \times \sqrt{|S_x|}$ grouped by identical passed-test subsets), MBR-EXEC (grouped by normalized output vectors), and exact analytical **Oracle Pass@k**—operate on identical cached pools for exact apples-to-apples comparison.
- Every token spent synthesizing **Self-Generated Tests** or running **Repair Trajectory** turns is explicitly attributed to the small model's total **Computational Cost** on both FLOPs and USD Pareto frontiers.
- Main-comparison models run in standard non-thinking mode to isolate multi-sample test selection from internal chain-of-thought compute; a dedicated `LiveCodeBench` ablation compares Best-of-N non-thinking against `N=1` thinking on identical Qwen3 weights.
