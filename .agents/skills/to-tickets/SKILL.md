---
name: to-tickets
description: Splits a specification into verifiable tickets with explicit blockers. Use when preparing an implementation backlog or breaking down a plan.
---

# To Tickets

Read the source specification, including linked issue comments, then the
project's tracker, triage-label, and domain guidance.

Draft vertical slices: each delivers a narrow, complete behavior that can be
demonstrated independently and fits one focused implementation session. In a
research pipeline, a slice can take a fixture from input through execution to a
checked output; UI and API layers are not required when absent from the project.

Each ticket contains:

- Title and optional parent reference.
- What to build, expressed as observable behavior.
- Acceptance criteria with expected evidence.
- True blocking dependencies, or none.
- Open decisions that prevent implementation readiness, if any.

For broad mechanical refactors, use expand, migrate, contract phases that keep
intermediate states usable. Avoid inventing work outside the source spec.

Show the proposed breakdown, deliverables, and blockers for review. Existing
approval counts; publish the approved tickets when authorized, blockers first,
using the tracker's native links or documented fallback. Keep the parent issue
open until its own acceptance criteria are met. Apply `ready-for-agent` only to
tasks whose scope and prerequisites are resolved.

Done when every ticket is independently verifiable, dependencies form a usable
task graph, and the requested draft or published issue links are available.
