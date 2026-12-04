# 0003: Three-Regime Python Benchmark Suite with Paired BigCodeBench-Hard and Pinned Linux Docker Sandbox

We evaluate across ~464 Python **Task Instances** spanning three distinct difficulty regimes—`HumanEval+` (all 164), `BigCodeBench-Hard` (75 stratified tasks run paired under both `Instruct` and `Complete` = 150), and `LiveCodeBench` `code_generation_lite` (150 stratified 50 Easy / 50 Medium / 50 Hard from the newest contest dates)—and execute all untrusted **Candidates** and tests exclusively inside pinned Linux Docker containers (`--network=none`, `--read-only`, bounded memory/CPU/PIDs, per-test timeouts) orchestrated from host Python (`uv`).

## Considered Options

- **HumanEval+ and LiveCodeBench only**: Rejected because omitting `BigCodeBench-Hard` would miss real-world third-party library composition and API-misuse error patterns.
- **Full 148 BigCodeBench-Hard on `Instruct` only**: Rejected in favor of a paired 75-task `Instruct` + `Complete` design (identical 150-instance budget), which gives a direct within-task control testing whether specification misunderstanding on `Instruct` drops under structured `Complete` docstrings and whether **Self-Generated Tests** compensate for missing `>>>` examples.
- **Native Windows subprocess execution**: Rejected due to host security exposure from untrusted generated code, Windows/POSIX incompatibilities (`SIGALRM`, `resource.setrlimit`, `os.fork`, Unix paths in EvalPlus/BigCodeBench), and heavy third-party dependency pollution (`numpy`, `pandas`, `scipy`, `matplotlib`, `sklearn`, etc.).

## Consequences

- Docker images must be pinned by immutable digest (not mutable `:latest` tags) in `containers.lock.json`, with a smoke test verifying Windows Docker Desktop bind mounts and writable `/tmp` behavior before running full benchmarks.
- Any container, daemon, mount, or serialization crash is classified as an **Infrastructure Failure** and retried/investigated separately from model-generated program errors.
- `BigCodeBench-Hard` `libs` metadata is parsed via `ast.literal_eval` + `list[str]` validation (not `json.loads`), and `LiveCodeBench` `private_test_cases` (`base64 → zlib → pickle → JSON`) is decoded only from pinned official HuggingFace commits inside the isolated evaluation loader.
