# What Small Coding Models Can and Cannot Do

University NLP research project comparing multiple candidates from small coding
models, selected using tests, against a single attempt from a larger model.
Measure correctness, computational cost, and error types. Keep candidate-selection
tests separate from held-out final evaluation tests.

## Agent authority

Gemini 4 Neon (high thinking) leads substantive research, methodology,
architecture, specs, tickets, and implementation, and owns final synthesis and
decisions within user-approved scope. GPT-6.1 Sol (high reasoning) provides an
advisory supplementary sanity check on substantial artifacts, not a veto:
architecture preferences alone do not trigger redesign, while evidence-backed
correctness issues are examined on merit regardless of source. The user remains
final authority.

Workflow agents are separate from the models evaluated in the experiments.
Before running or responding to a sanity check, or handling runtime model
selection, read `docs/agents/antigravity.md` for the review scope, response and
cadence rules, runtime configuration, and authorization limits.

## Experiment execution

Full-scale experiments are on hold until the methodology discussion is complete,
pipeline robustness is validated, and the user explicitly authorizes launch.
A budget increase sets a spending ceiling; it does not authorize a full run.
Continue discussion, cost estimates, and local fixture-based checks while on hold.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for KekaSick/NLP_Project. Before creating,
reading, or updating tickets, read `docs/agents/issue-tracker.md`.

### Triage labels

Use the five standard triage labels. Before assigning a triage state, read
`docs/agents/triage-labels.md`.

### Domain docs

Single-context layout. Before exploring domain terminology or design decisions,
read `docs/agents/domain.md`.

### Antigravity skills

Project skills live in `.agents/skills/`. Before choosing a project workflow or
adapting a skill, read `docs/agents/antigravity.md` for the index and runtime rules.
