"""Analysis, statistical estimation, Pareto plotting, and Tier-1/Tier-2 error taxonomy."""

from nlp_eval.analysis.errors import (
    TIER1_CLASSES,
    TIER2_PRIMARY_CAUSES,
    classify_tier1_error,
    cohens_kappa,
    export_tier2_annotation_packet,
    tier2_llm_classifier_allowed,
)
from nlp_eval.analysis.metrics import (
    DualDenominatorMetrics,
    SubsetFailureDecomposition,
    analytical_oracle_pass_at_k,
    analytical_tieset_accuracy,
    cluster_bootstrap_ci,
    cluster_bootstrap_paired_diff,
    dual_denominator_accuracy,
    repair_accuracy_at_budgets,
    subset_failure_decomposition,
)
from nlp_eval.analysis.pareto import render_pareto_plot, write_summary_tables
from nlp_eval.analysis.runner import AnalysisArtifacts, run_analysis

__all__ = [
    "AnalysisArtifacts",
    "DualDenominatorMetrics",
    "SubsetFailureDecomposition",
    "TIER1_CLASSES",
    "TIER2_PRIMARY_CAUSES",
    "analytical_oracle_pass_at_k",
    "analytical_tieset_accuracy",
    "classify_tier1_error",
    "cluster_bootstrap_ci",
    "cluster_bootstrap_paired_diff",
    "cohens_kappa",
    "dual_denominator_accuracy",
    "export_tier2_annotation_packet",
    "render_pareto_plot",
    "repair_accuracy_at_budgets",
    "run_analysis",
    "subset_failure_decomposition",
    "tier2_llm_classifier_allowed",
    "write_summary_tables",
]
