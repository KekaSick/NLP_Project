# Gemini in Antigravity

## Loading and use

Open the repository root as the Antigravity workspace. Antigravity supports
`AGENTS.md` as persistent workspace instructions and discovers project skills at
`.agents/skills/<name>/SKILL.md`. Each skill has YAML `name` and `description`
followed by Markdown instructions. Mention a skill by name in a task to use it;
inspect discovered skills in the IDE's Customizations menu.

Use `AGENTS.md` as the single source of shared project rules. It is also readable
by other agents; a duplicate `GEMINI.md` is unnecessary for this setup.
Paths in project instructions are relative to the repository root unless a
Markdown link explicitly makes them relative to its containing file.

## Review protocol

Authority and role weights live in `AGENTS.md`. Apply these operational rules
when coordinating Gemini 4 Neon and GPT-6.1 Sol:

- **Scope**: Check substantial artifacts for factual or logical errors,
  overlooked risks, and test/evaluation leakage.
- **Response**: Neon responds briefly to actionable findings—accepting with
  fixes, or rejecting with rationale or evidence.
- **Cadence**: Prefer one bounded review per substantial artifact; re-review
  only for new material changes or unresolved concrete issues.
- **Runtime selection**: Select models and high thinking/reasoning settings in
  the runtime UI or invocation parameters; Markdown instructions do not
  configure model or reasoning settings. Report unavailable requested models or
  reasoning levels honestly instead of silently substituting another.
- **Authorization**: This Neon–Sol coordination and sanity-check workflow is
  authorized, but it does not permit unrelated delegation or paid experimental
  inference; keep those gated on explicit task permission and the resource
  policy below.

## Available workflows

| Skill | Use |
| --- | --- |
| research | Primary-source research with cited findings |
| to-spec | Convert an agreed discussion into a specification |
| to-tickets | Split a spec into independently verifiable tasks |
| implement | Implement one bounded task |
| implement-spec | Execute the dependency graph of an agreed specification |
| tdd | Test-first implementation through public interfaces |
| diagnosing-bugs | Reproduce, isolate, fix, and verify a bug |
| code-review | Review standards and specification compliance separately |
| domain-modeling | Resolve domain terms and record consequential decisions |
| triage | Classify issues and prepare implementation briefs |
| pr | Write a PR description with evidence and practical risks |

Example task: "Use implement for issue #N. Read its acceptance criteria, implement
the change, run the relevant checks, and report the evidence."

## Runtime conventions

- Use the file, search, terminal, and browser tools actually exposed by the
  current Antigravity session. Skill names are workflows, not tool API names.
- To consult another skill, read its `.agents/skills/<name>/SKILL.md` file.
  Use terminal `gh` for GitHub operations after reading the tracker configuration.
- Work sequentially by default. Outside the authorized review protocol, use
  subagents only when requested or explicitly permitted for the task and
  supported by the session. Give them bounded ownership and artifact pointers.
  Parallel edits require isolated worktrees or disjoint files; preserve changes
  made by others.
- Use the active shell's syntax. On Windows PowerShell, write multiline GitHub
  bodies to a UTF-8 file and pass `--body-file`; use a PowerShell here-string
  when constructing the file. Discover test commands from project manifests.
- Existing answers, accepted plans, and test boundaries carry across workflows.
  Ask about missing decisions that affect the outcome; continue independent work.
- A task report states the result, changed files, commands actually run, observed
  outcomes, and remaining limitations. Report concise rationale and evidence.

## Research project constraints

Workflow agents build and review the experiment; they are not automatically
experimental baselines. Model choices, benchmarks, budgets, and execution
hardware remain open until agreed in the research protocol.

Candidate selection uses its designated tests. Held-out final evaluation tests
must not select candidates, tune prompts, or guide repairs. Preserve raw outputs
and configurations so error analysis and cost measurements can be reproduced.
Separate execution failures in the experimental infrastructure from errors in
model-generated programs. Use local fixtures for infrastructure development;
running paid inference or executing generated programs follows the agreed
execution and resource policy.

## Adaptation and provenance

These are focused adaptations of Matt Pocock's engineering skills, from the
installed `mattpocock-skills` package version `1.3.2`. Upstream:
[mattpocock/skills](https://github.com/mattpocock/skills).
The retained upstream MIT notice is in [MATT-POCOCK-LICENSE.txt](MATT-POCOCK-LICENSE.txt).
The upstream `pr` skill also credits Dex Horthy / Humanlayer's
[show-me skill](https://github.com/humanlayer/skills/blob/main/plugins/show-me/skills/show-me/SKILL.md).

Adaptations replace harness-specific tool calls with file-based skill lookup,
make subagent orchestration optional, carry agreed decisions forward, and keep
workflows bounded. Only `name` and `description` are used in skill frontmatter;
publication remains governed by the task, rather than automatic activation.
Test examples and domain/triage reference formats are retained from upstream.
The ADR reference is adjusted to retain superseded decisions; a nested Markdown
example fence is repaired in the out-of-scope reference.

The setup uses documented discovery formats. Discovery in the user's installed
Antigravity version and Gemini's execution of these workflows require a runtime
check there; static validation alone does not establish behavioral compatibility.

## Official documentation

Checked on 2026-12-04:

- [Antigravity rules](https://antigravity.google/docs/rules/): workspace rule discovery.
- [Antigravity skills](https://antigravity.google/docs/skills/): skill locations and frontmatter.
- [Gemini 4 Neon guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-neon): model-specific API behavior.
- [Thinking prompting guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/prompting-guide): start from outcome-oriented instructions and refine as needed.
- [Prompt design strategies](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/prompts/prompt-design-strategies): provide relevant context, constraints, and output requirements.

API generation settings belong in an actual API client configuration.
