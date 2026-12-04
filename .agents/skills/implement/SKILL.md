---
name: implement
description: Implements one bounded task from an agreed spec or ticket. Use when asked to write code for a defined change.
---

# Implement

1. Read the ticket body, comments, blockers, and acceptance criteria. State the
   task title. Read relevant project guidance and inspect the current changes.
2. Work from the agreed public test boundaries. Read the sibling `tdd` skill
   when a behavior change or bug fix needs test-first implementation.
3. Make the smallest coherent implementation of the requested behavior.
   Preserve existing user changes and other contributors' work.
4. Run relevant focused checks while working, and the applicable broader suite
   once the change is ready. Derive commands from the repository's manifests
   and documented setup. Report missing tooling or unrun checks accurately.
5. Read the sibling `code-review` skill and review against the actual task
   baseline and acceptance criteria. Fix actionable findings and recheck them.

Commit when requested or part of the accepted workflow. Publishing, pushing,
closing tickets, and merging follow the task's authorization and tracker policy.

Done when acceptance criteria have evidence, relevant checks are accounted for,
and the report identifies changed files and unresolved limitations. A missing
dependency or experimental resource remains a reported blocker, not a success.
