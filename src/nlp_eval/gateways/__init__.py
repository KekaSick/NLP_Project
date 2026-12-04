"""Inference gateway adapters, atomic budget ledger, cache, and preflight."""

from nlp_eval.gateways.adapter import (
    GatewayAdapter,
    GatewayAPIError,
    GatewayRequest,
    GatewayResponse,
    build_chat_payload,
)
from nlp_eval.gateways.budget import (
    AtomicBudgetLedger,
    BudgetExceededError,
    compute_estimated_flops,
    compute_usd,
    compute_worst_case_call_usd,
)
from nlp_eval.gateways.cache import CachedInference, ResponseCache
from nlp_eval.gateways.preflight import (
    BudgetLineItem,
    PreflightReport,
    project_experiment_budget,
    run_preflight,
)

__all__ = [
    "AtomicBudgetLedger",
    "BudgetExceededError",
    "BudgetLineItem",
    "CachedInference",
    "GatewayAPIError",
    "GatewayAdapter",
    "GatewayRequest",
    "GatewayResponse",
    "PreflightReport",
    "ResponseCache",
    "build_chat_payload",
    "compute_estimated_flops",
    "compute_usd",
    "compute_worst_case_call_usd",
    "project_experiment_budget",
    "run_preflight",
]
