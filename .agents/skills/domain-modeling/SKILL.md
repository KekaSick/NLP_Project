---
name: domain-modeling
description: Resolves domain terminology and records consequential decisions. Use when defining concepts, changing a glossary, or documenting an ADR.
---

# Domain Modeling

Read `docs/agents/domain.md` for this repository's layout. Consume existing terms
before changing them. Merely using the glossary does not require updating it.

When a term is overloaded or conflicts with existing language, name the concrete
ambiguity and discuss examples that distinguish the alternatives. Check relevant
code when a claim concerns existing behavior. Capture resolved terms in
`GLOSSARY.md` using [GLOSSARY-FORMAT.md](GLOSSARY-FORMAT.md).

Keep glossary entries about domain meaning and relationships, with canonical
names and avoided synonyms. Implementation recipes belong in specs or ADRs.
Create the glossary lazily when a term is actually resolved.

Use an ADR only for an agreed decision that is costly to reverse, surprising
without context, and based on a real trade-off. Use
[ADR-FORMAT.md](ADR-FORMAT.md), assigning the next unused number in `docs/adr/`.
Record alternatives and consequences; link to a prior ADR when superseding it.

For this project, clarify terms such as candidate, selection tests, final
evaluation tests, attempt, and computational cost when the protocol resolves
their meanings. Keep unresolved choices labelled as open questions in the spec.

Done when resolved vocabulary and consequential decisions are captured in their
proper documents without turning assumptions into agreed definitions.
