---
name: to-spec
description: Converts an agreed discussion into a specification. Use when asked to capture requirements or prepare an implementation spec.
---

# To Spec

Synthesize the conversation and repository context. Carry resolved answers
forward. Read the project's tracker and domain guidance before using either.

Identify public interfaces where acceptance can be verified. Reuse boundaries
already accepted in the discussion or tickets. Ask only about unresolved choices
that materially change the specification; mark remaining unknowns explicitly.

Write a proportionate spec containing:

- Problem statement and research question or user need.
- Proposed solution and relevant user stories or research workflows.
- Agreed implementation decisions and public contracts.
- Testing decisions, observable acceptance criteria, and existing precedents.
- Out of scope and open decisions.

Prefer durable behavior and contracts to file-by-file instructions. Include a
prototype's schema or state machine only when it expresses an agreed decision
more precisely than prose.

Save locally when drafting is requested. Publish through the tracker only when
the user requests publication or has already authorized that workflow. Label
`ready-for-agent` only when consequential decisions are sufficiently resolved.

Done when the spec preserves the agreed scope and has verifiable criteria,
without presenting open methodology decisions as settled facts.
