---
name: implement-spec
description: Executes an agreed specification as a dependency graph of tickets. Use when asked to implement a complete planned feature or experiment pipeline.
---

# Implement Spec

Read the specification, child tickets, and project tracker guidance. Treat
tickets as a dependency graph: the frontier consists of unfinished tickets whose
blockers are satisfied.

Use one suitable integration branch, reusing an existing task branch when
appropriate. Inspect repository state before switching branches. An unborn
repository needs an initial commit before baseline-based branching or PR work.

Work through the frontier with the sibling `implement` skill, sequentially by
default. After each ticket, record its evidence and update the graph. Completion
of implementation and closure on GitHub are distinct: follow the agreed tracker
workflow, including any review or merge prerequisite for closing an issue.

If the user authorizes parallel execution and the runtime supports it, assign
bounded tickets to agents using separate worktrees based on the integration
branch. Pass pointers to specs and notes. Integrate and verify each result before
advancing dependent tickets; preserve contributors' changes.

Review the integrated diff with the sibling `code-review` skill. Run applicable
integration checks once all accepted slices are present. Create or update a PR
only within the requested workflow, using the sibling `pr` skill. Remove only
temporary worktrees created for this task after verifying their work is retained.

Done when the whole spec has evidence, blockers and tracker states are accurate,
and the integration branch or requested PR is reported.
