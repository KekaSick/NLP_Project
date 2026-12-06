"""Preflight catalog verification, thinking-compliance probes, and budget projection."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nlp_eval.config import ExperimentConfig, ModelSpec
from nlp_eval.gateways.adapter import GatewayAdapter, GatewayRequest
from nlp_eval.gateways.budget import (
    AtomicBudgetLedger,
    BudgetExceededError,
    compute_usd,
    load_prior_cash_spend_usd,
)
from nlp_eval.gateways.cache import ResponseCache
from nlp_eval.schemas import (
    ApiProtocol,
    LockedModelEntry,
    ModelsLock,
    ReasoningOffMode,
    ThinkingCompliance,
)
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
    # OpenCode Go format: cost.text.{input,output}.price (already USD per 1M tokens)
    cost_text = (entry.get("cost") or {}).get("text") or {}
    in_price = (cost_text.get("input") or {}).get("price")
    out_price = (cost_text.get("output") or {}).get("price")
    if in_price is not None and out_price is not None:
        return float(in_price), float(out_price)
    if (
        spec.fallback_input_usd_per_1m is not None
        and spec.fallback_output_usd_per_1m is not None
    ):
        return float(spec.fallback_input_usd_per_1m), float(spec.fallback_output_usd_per_1m)
    raise ValueError(
        f"Catalog entry for {entry.get('id')!r} omits token pricing and no "
        "fallback_input_usd_per_1m/fallback_output_usd_per_1m was configured"
    )


def _detect_protocol_and_reasoning(
    entry: dict[str, Any],
    spec: ModelSpec,
    gateway_kind: str,
) -> tuple[ApiProtocol, str | None, bool, ReasoningOffMode]:
    """Detect API protocol, per-model base URL, and reasoning controls from catalog metadata."""
    rec_api = str(entry.get("recommended_api") or "").lower()
    api_map = entry.get("api") or {}

    protocol: ApiProtocol = "chat_completions"
    base_url: str | None = spec.api_base_url
    if spec.api_protocol is not None:
        protocol = spec.api_protocol
    elif rec_api == "messages":
        protocol = "anthropic_messages"
        if base_url is None and isinstance(api_map.get("messages"), dict):
            base_url = api_map["messages"].get("base_url")
    elif rec_api == "responses":
        protocol = "responses"
        if base_url is None and isinstance(api_map.get("responses"), dict):
            base_url = api_map["responses"].get("base_url")
    elif rec_api == "chat-completions":
        protocol = "chat_completions"
        if base_url is None and isinstance(api_map.get("chat-completions"), dict):
            base_url = api_map["chat-completions"].get("base_url")

    # OpenRouter non-reasoning guard: omit "reasoning" if supported_parameters explicitly omits it
    supported_params = entry.get("supported_parameters")
    if gateway_kind == "openrouter":
        if isinstance(supported_params, list):
            supports_reasoning = "reasoning" in supported_params
        else:
            supports_reasoning = True
        off_mode: ReasoningOffMode = (
            spec.reasoning_off_mode
            or ("openrouter_exclude" if supports_reasoning else "omit")
        )
        return protocol, base_url, supports_reasoning, off_mode

    caps_reasoning = (entry.get("capabilities") or {}).get("reasoning")
    if isinstance(caps_reasoning, dict):
        supports_reasoning = bool(caps_reasoning.get("supported", True))
        if spec.reasoning_off_mode is not None:
            off_mode = spec.reasoning_off_mode
        elif protocol == "anthropic_messages":
            off_mode = "anthropic_disabled"
        elif isinstance(caps_reasoning.get("effort"), list) and "none" in caps_reasoning["effort"]:
            off_mode = "effort_none"
        else:
            off_mode = "openrouter_exclude" if supports_reasoning else "omit"
        return protocol, base_url, supports_reasoning, off_mode

    return (
        protocol,
        base_url,
        True,
        spec.reasoning_off_mode or "openrouter_exclude",
    )


def _detect_sampling_param_support(
    entry: dict[str, Any],
    spec: ModelSpec,
    gateway_kind: str,
) -> tuple[bool, bool]:
    """Detect whether temperature and top_p are supported by the endpoint."""
    supported_params = entry.get("supported_parameters")
    if gateway_kind == "openrouter" and isinstance(supported_params, list):
        detected_temp = "temperature" in supported_params
        detected_top_p = "top_p" in supported_params
    else:
        detected_temp = True
        detected_top_p = True
    supports_temp = (
        spec.supports_temperature if spec.supports_temperature is not None else detected_temp
    )
    supports_top_p = spec.supports_top_p if spec.supports_top_p is not None else detected_top_p
    return supports_temp, supports_top_p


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
    details = (
        usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    )
    has_telemetry = "reasoning_tokens" in details or "reasoning_tokens" in usage
    return "verified" if has_telemetry else "unverified_telemetry"


def project_experiment_budget(
    config: ExperimentConfig,
    locked_models: list[LockedModelEntry],
    *,
    prior_cash_usd: float = 0.0,
) -> tuple[list[BudgetLineItem], float, float]:
    """Compute expected and max-cap base-call USD spend (+20% contingency + prior cash)."""
    b = config.benchmarks
    bcb_variants = len(b.bigcodebench_hard_variants)
    lcb_counts = b.effective_lcb_counts()
    lcb_tasks = sum(lcb_counts.values())
    total_tasks = (
        b.humaneval_plus_count
        + bcb_variants * b.bigcodebench_hard_paired_tasks
        + lcb_tasks
    )
    bcb_complete_count = (
        b.bigcodebench_hard_paired_tasks if "complete" in b.bigcodebench_hard_variants else 0
    )
    native_visible_upper = b.humaneval_plus_count + bcb_complete_count + lcb_tasks
    bud = config.budget
    items: list[BudgetLineItem] = []

    model_specs_by_id: dict[str, ModelSpec] = {m.model_id: m for m in config.models}

    for model in locked_models:
        spec = model_specs_by_id[model.model_id]
        is_small = model.role in ("small_primary", "small_secondary")
        eff_in_rate = 0.0 if model.billing_mode == "subscription_quota" else model.input_usd_per_1m
        eff_out_rate = (
            0.0 if model.billing_mode == "subscription_quota" else model.output_usd_per_1m
        )
        eff_max_out = model.max_output_tokens or spec.max_output_tokens or bud.max_output_tokens
        eff_pool_size = model.pool_size or spec.pool_size or 16
        run_repair = bool(spec.repair_ablation_enabled() and model.enable_repair_ablation)
        if is_small:
            # 1 greedy + pool_size sampled + 2 test-gen
            gen_calls = 1 + eff_pool_size
            calls = (gen_calls + 2) * total_tasks
            exp_in = total_tasks * (gen_calls * 700 + 2 * 900)
            exp_out = total_tasks * (gen_calls * 600 + 2 * 700)
            wc_in = calls * bud.max_input_tokens_code_gen
            wc_out = calls * eff_max_out
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (N=1+{eff_pool_size} + self-tests)",
                    expected_usd=compute_usd(exp_in, exp_out, eff_in_rate, eff_out_rate),
                    worst_case_usd=compute_usd(wc_in, wc_out, eff_in_rate, eff_out_rate),
                )
            )
            if run_repair:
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
                            eff_in_rate,
                            eff_out_rate,
                        ),
                        worst_case_usd=compute_usd(
                            wc_rep_calls * bud.max_input_tokens_repair,
                            wc_rep_calls * eff_max_out,
                            eff_in_rate,
                            eff_out_rate,
                        ),
                    )
                )
        else:
            exp_in = total_tasks * 700
            exp_out_per_call = (
                max(700, eff_max_out // 2) if model.reasoning_mode == "native" else 700
            )
            exp_out = total_tasks * exp_out_per_call
            wc_in = total_tasks * bud.max_input_tokens_code_gen
            wc_out = total_tasks * eff_max_out
            suffix = " [subscription quota]" if model.billing_mode == "subscription_quota" else ""
            if model.reasoning_mode == "native":
                suffix += f" [native {eff_max_out} cap]"
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (N=1 baseline){suffix}",
                    expected_usd=compute_usd(exp_in, exp_out, eff_in_rate, eff_out_rate),
                    worst_case_usd=compute_usd(wc_in, wc_out, eff_in_rate, eff_out_rate),
                )
            )

        if spec.enable_thinking_ablation:
            items.append(
                BudgetLineItem(
                    label=f"{model.model_id} (LCB thinking ablation)",
                    expected_usd=compute_usd(
                        lcb_tasks * 800,
                        lcb_tasks * 2500,
                        eff_in_rate,
                        eff_out_rate,
                    ),
                    worst_case_usd=compute_usd(
                        lcb_tasks * bud.max_input_tokens_code_gen,
                        lcb_tasks * bud.max_output_tokens_thinking,
                        eff_in_rate,
                        eff_out_rate,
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
    if prior_cash_usd > 0.0:
        items.append(
            BudgetLineItem(
                label="Prior reconciled cash spend (existing ledgers)",
                expected_usd=prior_cash_usd,
                worst_case_usd=prior_cash_usd,
            )
        )
    return (
        items,
        prior_cash_usd + core_expected * (1.0 + reserve_factor),
        prior_cash_usd + core_worst * (1.0 + reserve_factor),
    )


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
            prior_ledger_paths=config.budget.prior_spend_ledger_paths,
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
        cat_entry = dict(catalog[spec.model_slug])
        adapter = adapters[spec.gateway]
        if gw_cfg.kind == "openrouter" and spec.endpoint_pin:
            ep_entry, ep_status, avail_tags = await adapter.fetch_openrouter_endpoint_detailed(
                spec.model_slug, spec.endpoint_pin
            )
            if ep_entry is not None:
                if ep_entry.get("pricing"):
                    cat_entry["pricing"] = ep_entry["pricing"]
                if ep_entry.get("supported_parameters") is not None:
                    cat_entry["supported_parameters"] = ep_entry["supported_parameters"]
            elif ep_status == 200:
                sample_tags = ", ".join(avail_tags[:8]) or "<none>"
                raise ValueError(
                    f"Pinned OpenRouter endpoint {spec.endpoint_pin!r} not found for "
                    f"{spec.model_slug!r} (available: {sample_tags})"
                )
            else:
                is_local_mock = any(
                    host in gw_cfg.base_url.lower() for host in ("127.0.0.1", "localhost")
                )
                if not (is_local_mock and ep_status == 404):
                    raise ValueError(
                        f"Failed to verify OpenRouter endpoint pin {spec.endpoint_pin!r} "
                        f"for {spec.model_slug!r} (HTTP {ep_status})"
                    )
        in_rate, out_rate = _parse_catalog_rates(cat_entry, spec)
        proto, api_base, supports_reasoning, off_mode = _detect_protocol_and_reasoning(
            cat_entry, spec, gw_cfg.kind
        )
        supports_temp, supports_top_p = _detect_sampling_param_support(
            cat_entry, spec, gw_cfg.kind
        )

        provisional = LockedModelEntry(
            model_id=spec.model_id,
            role=spec.role,
            architecture_type=spec.architecture_type,
            gateway=gw_cfg.kind,
            model_slug=spec.model_slug,
            endpoint_pin=spec.endpoint_pin,
            quantization_pin=spec.quantization_pin,
            allow_fallbacks=False,
            require_parameters=True,
            api_protocol=proto,
            api_base_url=api_base,
            supports_reasoning_param=supports_reasoning,
            supports_temperature=supports_temp,
            supports_top_p=supports_top_p,
            reasoning_mode=spec.reasoning_mode,
            reasoning_effort=spec.reasoning_effort,
            reasoning_off_mode=off_mode,
            max_output_tokens=spec.max_output_tokens,
            pool_size=spec.pool_size,
            billing_mode=spec.billing_mode,
            enable_repair_ablation=spec.repair_ablation_enabled(),
            total_params=spec.total_params,
            non_embedding_active_params=spec.non_embedding_active_params,
            input_usd_per_1m=in_rate,
            output_usd_per_1m=out_rate,
            thinking_compliance="unverified_telemetry",
        )

        if spec.reasoning_mode == "native":
            await adapter.complete(
                GatewayRequest(
                    model=provisional,
                    stage="preflight",
                    messages=PROBE_MESSAGES,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=256,
                    max_input_tokens=config.budget.max_input_tokens_code_gen,
                    reasoning_enabled=True,
                    sample_idx=0,
                    cache_stage_tag="preflight:native_reasoning",
                )
            )
            compliance: ThinkingCompliance = "not_applicable"
        else:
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

    prior_cash = load_prior_cash_spend_usd(
        [*config.budget.prior_spend_ledger_paths, run_dir / "cost_ledger.jsonl"]
    )
    line_items, expected_total, worst_total = project_experiment_budget(
        config, locked_entries, prior_cash_usd=prior_cash
    )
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
