# 0001: Hosted Inference via Unified OpenAI-Compatible Adapter (OpenCode Primary, OpenRouter Co-Primary)

We run all model inference through hosted OpenAI-compatible APIs rather than local GPUs, using **OpenCode** (Console/Zen) as the preferred primary aggregator wherever a target model is available and **OpenRouter** as co-primary/fallback—especially for small dense open-weight models and strict routing controls. Every model in `models.lock.json` explicitly configures its gateway (`opencode` or `openrouter`), endpoint slug, and verified token pricing, while an atomic in-flight budget ledger (`spent + reserved_worst_case <= hard_cap_usd`) and content-addressed immutable response cache enforce the $10–$50 USD total budget.

## Considered Options

- **Local or university GPU cluster (vLLM)**: Rejected because inference runs from a hosted-API-only workflow without dedicated local multi-GPU VRAM for 32B models, and API gateways provide fast reproducible access to both small open models and a frontier baseline.
- **OpenCode-only**: Rejected because OpenCode's curated catalog focuses primarily on frontier/agentic models and does not expose OpenRouter-style `provider.quantizations` / `allow_fallbacks: false` / `require_parameters: true` controls needed to pin small dense 4B/8B open-weight endpoints reproducibly.
- **OpenRouter-only**: Rejected because the user prefers OpenCode as the primary aggregator when models are supported there; supporting both behind one thin OpenAI-compatible adapter costs minimal complexity.

## Consequences

- Whenever a model routes through OpenRouter, `models.lock.json` must pin a **single full endpoint slug**, a **single quantization** (e.g., `["fp8"]`), `allow_fallbacks: false`, and `require_parameters: true`, verified by a preflight probe so quantization or thinking settings cannot silently drift.
- Whenever a model routes through OpenCode, account auto-reload ($20 default) must be disabled in Console, and `preflight` must record gateway metadata and verify that non-thinking mode and decoding parameters are honored.
- Per-call USD cost is computed from frozen snapshot rates in `models.lock.json` cross-checked against gateway-returned `usage.cost` when available.
