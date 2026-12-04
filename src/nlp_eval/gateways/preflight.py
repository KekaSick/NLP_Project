"""Preflight catalog verification, thinking-compliance probes, and budget projection."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nlp_eval.config import ExperimentConfig, ModelSpec
from nlp_eval.gateways.adapter import GatewayAdapter, GatewayRequest
from nlp_eval.gateways.budget import AtomicBudgetLedger, BudgetExceededError, compute_usd
from nlp_eval.gateways.cache import ResponseCache
from nlp_eval.schemas import LockedModelEntry, ModelsLock, ThinkingCompliance
from nlp_eval.storage import write_json_atomic

PROBE_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Write a short Python function `is_prime(n: int) -> bool` "
            "and return only the code without explanation."
        ),
    }
]


@dataclass(frozen=True)
class BudgetLineItem:
    label: str
    expected_usd: float
    worst_case_usd: float


@dataclass(frozen=True)
class PreflightReport:
    models_lock: ModelsLock
    lock_path: Path
    line_items: list[BudgetLineItem]
    expected_total_usd: float
    worst_case_total_usd: float
    hard_cap_usd: float


def _parse_catalog_rates(entry: dict[str, Any], spec: ModelSpec) -> tuple[float, float]:
    pricing = entry.get("pricing") or {}
    if "prompt" in pricing and "completion" in pricing:
        return float(pricing["prompt"]) * 1_000_000.0, float(pricing["completion"]) * 1_000_000.0
    if "input_usd_per_1m" in pricing and "output_usd_per_1m" in pricing:
        return float(pricing["input_usd_per_1m"]), float(pricing["output_usd_per_1m"])
    if (
        spec.fallback_input_usd_per_1m is not None
        and spec.fallback_output_usd_per_1m is not None
    ):
        return float(spec.fallback_input_usd_per_1m), float(spec.fallback_output_usd_per_1m)
    raise ValueError(
        f"Catalog entry for {entry.get('id')!r} omits token pricing and no "
        "fallback_input_usd_per_1m/fallback_output_usd_per_1m was configured"
    )


def _extract_thinking_compliance(
    non_think_resp_content: str,
    non_think_reasoning_tokens: int,
    non_think_reasoning_text: str | None,
    raw_usage: dict[str, Any],
) -> ThinkingCompliance:
    has_think_tag = "<think>" in non_think_resp_content.lower()
    if has_think_tag or non_think_reasoning_tokens > 0 or bool(non_think_reasoning_text):
        raise ValueError(
            "Non-thinking probe emitted reasoning tokens or <think> tags despite "
            "reasoning.enabled=False"
        )
    usage = raw_usage.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    has_telemetry = "reasoning_tokens" in details or "reasoning_tokens" in usage
    return "verified" if has_telemetry else "unverified_telemetry"


def project_experiment_budget(
    config: ExperimentConfig,
    locked_models: list[LockedModelEntry],
) -> tuple[list[BudgetLineItem], float, float]:
    """Compute expected and mathematically bounded worst-case USD spend."""
    b = config.benchmarks
    total_tasks = (
        b.humaneval_plus_count
        + 2 * b.bigcodebench_hard_paired_tasks
        + 3 * b.livecodebench_per_difficulty
    )
    native_visible_upper = (
        b.humaneval_plus_count
        + b.bigcodebench_hard_paired_tasks
        + 3 * b.livecodebench_per_difficulty
    )
    lcb_tasks = 3 * b.livecodebench_per_difficulty
    bud = config.budget
    items: list[BudgetLineItem] = []

    model_specs_by_id: dict[str, ModelSpec] = {m.model_id: m for m in config.models}

    for model in locked_models:
        spec = model_specs_by_id[model.model_id]
        is_small = model.role in ("small_primary", "small_secondary")
        if is_small:
            # 1 greedy + 16 sampled + 2 test-gen = 19 calls/task
            calls = 19 * total_tasks
            exp_in = total_tasks * (17 * 700 + 2 * 900)
            exp_out = total_tasks * (17 * 600 + 2 * 700)
            wc_in = calls * bud.max_input_tokens_code_gen
            wc_out = calls * bud.max_output_tokens
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (N=1+16 + self-tests)",
                    expected_usd=compute_usd(
                        exp_in, exp_out, model.input_usd_per_1m, model.output_usd_per_1m
                    ),
                    worst_case_usd=compute_usd(
                        wc_in, wc_out, model.input_usd_per_1m, model.output_usd_per_1m
                    ),
                )
            )
            if model.role == "small_primary":
                # Repair ablation across both self_generated (total_tasks) and native_visible
                trajectories = total_tasks + native_visible_upper
                exp_rep_calls = int(trajectories * 0.60 * 2.5)
                wc_rep_calls = trajectories * 4
                items.append(
                    BudgetLineItem(
                        label=f"{model.model_id} (repair ablation, 2 regimes)",
                        expected_usd=compute_usd(
                            exp_rep_calls * 1400,
                            exp_rep_calls * 600,
                            model.input_usd_per_1m,
                            model.output_usd_per_1m,
                        ),
                        worst_case_usd=compute_usd(
                            wc_rep_calls * bud.max_input_tokens_repair,
                            wc_rep_calls * bud.max_output_tokens,
                            model.input_usd_per_1m,
                            model.output_usd_per_1m,
                        ),
                    )
                )
        else:
            exp_in = total_tasks * 700
            exp_out = total_tasks * 700
            wc_in = total_tasks * bud.max_input_tokens_code_gen
            wc_out = total_tasks * bud.max_output_tokens
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (N=1 baseline)",
                    expected_usd=compute_usd(
                        exp_in, exp_out, model.input_usd_per_1m, model.output_usd_per_1m
                    ),
                    worst_case_usd=compute_usd(
                        wc_in, wc_out, model.input_usd_per_1m, model.output_usd_per_1m
                    ),
                )
            )

        if spec.enable_thinking_ablation:
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (LCB thinking ablation)",
                    expected_usd=compute_usd(
                        lcb_tasks * 800,
                        lcb_tasks * 2500,
                        model.input_usd_per_1m,
                        model.output_usd_per_1m,
                    ),
                    worst_case_usd=compute_usd(
                        lcb_tasks * bud.max_input_tokens_code_gen,
                        lcb_tasks * bud.max_output_tokens_thinking,
                        model.input_usd_per_1m,
                        model.output_usd_per_1m,
                    ),
                )
            )

    core_expected = sum(item.expected_usd for item in items)
    core_worst = sum(item.worst_case_usd for item in items)
    reserve_factor = 0.20
    items.append(
        BudgetLineItem(
            label=f"Retry/smoke/in-flight reserve (max {bud.max_retries} retries, 20%)",
            expected_usd=core_expected * reserve_factor,
            worst_case_usd=core_worst * reserve_factor,
        )
    )
    return items, core_expected * (1.0 + reserve_factor), core_worst * (1.0 + reserve_factor)


async def run_preflight(
    config: ExperimentConfig,
    *,
    adapters_by_gateway: dict[str, GatewayAdapter] | None = None,
) -> PreflightReport:
    """Query catalogs, run budgeted/cached 128-token probes, verify budget, then lock."""
    run_dir = Path(config.runs_dir) / config.experiment_id
    adapters: dict[str, GatewayAdapter] = {}
    if adapters_by_gateway is not None:
        adapters = dict(adapters_by_gateway)
    else:
        cache = ResponseCache(run_dir / "cache.sqlite3")
        ledger = AtomicBudgetLedger(
            hard_cap_usd=config.budget.hard_cap_usd,
            ledger_path=run_dir / "cost_ledger.jsonl",
        )
        for gw_name, gw_cfg in config.gateways.items():
            adapters[gw_name] = GatewayAdapter(
                gw_cfg,
                cache=cache,
                budget_ledger=ledger,
                max_retries=config.budget.max_retries,
            )

    catalogs: dict[str, dict[str, dict[str, Any]]] = {}
    for gw_name, adapter in adapters.items():
        entries = await adapter.fetch_models_catalog()
        catalogs[gw_name] = {str(e["id"]): e for e in entries if "id" in e}

    locked_entries: list[LockedModelEntry] = []
    for spec in config.models:
        gw_cfg = config.gateways[spec.gateway]
        catalog = catalogs[spec.gateway]
        if spec.model_slug not in catalog:
            raise ValueError(
                f"Model slug {spec.model_slug!r} not found in gateway {spec.gateway!r} catalog"
            )
        in_rate, out_rate = _parse_catalog_rates(catalog[spec.model_slug], spec)

        provisional = LockedModelEntry(
            model_id=spec.model_id,
            role=spec.role,
            gateway=gw_cfg.kind,
            model_slug=spec.model_slug,
            endpoint_pin=spec.endpoint_pin,
            quantization_pin=spec.quantization_pin,
            allow_fallbacks=False,
            require_parameters=True,
            total_params=spec.total_params,
            non_embedding_active_params=spec.non_embedding_active_params,
            input_usd_per_1m=in_rate,
            output_usd_per_1m=out_rate,
            thinking_compliance="unverified_telemetry",
        )

        adapter = adapters[spec.gateway]
        probe_resp = await adapter.complete(
            GatewayRequest(
                model=provisional,
                stage="preflight",
                messages=PROBE_MESSAGES,
                temperature=0.0,
                top_p=1.0,
                max_tokens=128,
                max_input_tokens=config.budget.max_input_tokens_code_gen,
                reasoning_enabled=False,
                sample_idx=0,
                cache_stage_tag="preflight:non_thinking",
            )
        )
        compliance = _extract_thinking_compliance(
            non_think_resp_content=probe_resp.content,
            non_think_reasoning_tokens=probe_resp.cost_record.reasoning_tokens,
            non_think_reasoning_text=probe_resp.reasoning_content,
            raw_usage=probe_resp.raw_response,
        )

        if spec.enable_thinking_ablation:
            await adapter.complete(
                GatewayRequest(
                    model=provisional,
                    stage="preflight",
                    messages=PROBE_MESSAGES,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=128,
                    max_input_tokens=config.budget.max_input_tokens_code_gen,
                    reasoning_enabled=True,
                    sample_idx=0,
                    cache_stage_tag="preflight:thinking",
                )
            )

        locked_entries.append(provisional.model_copy(update={"thinking_compliance": compliance}))

    line_items, expected_total, worst_total = project_experiment_budget(config, locked_entries)
    if worst_total > config.budget.hard_cap_usd + 1e-12:
        raise BudgetExceededError(
            f"Projected worst-case spend (${worst_total:.2f}) exceeds hard_cap_usd "
            f"(${config.budget.hard_cap_usd:.2f}); expected=${expected_total:.2f}"
        )

    models_lock = ModelsLock(locked_at_utc=datetime.now(UTC), models=locked_entries)
    lock_path = run_dir / "models.lock.json"
    write_json_atomic(lock_path, models_lock)

    return PreflightReport(
        models_lock=models_lock,
        lock_path=lock_path,
        line_items=line_items,
        expected_total_usd=expected_total,
        worst_case_total_usd=worst_total,
        hard_cap_usd=config.budget.hard_cap_usd,
    )
