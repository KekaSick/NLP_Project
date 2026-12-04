---
name: code-review
description: Reviews a change against repository standards and its originating specification. Use for branch, PR, or work-in-progress review.
---

# Code Review

Pin the supplied baseline to a commit and inspect the diff plus untracked files.
For a branch baseline, use `git merge-base <ref> HEAD` and then review from that
SHA. Include the relevant commit list. With an unborn HEAD, review the new files
directly and state that no commit baseline exists. If the intended scope cannot
be inferred from the task or PR, ask for the baseline.

Read the originating spec or ticket and comments. Look for references in commit
messages, task input, and repository specs. If none exists, identify that limit.
Read documented standards, including `AGENTS.md`, `CONTRIBUTING.md`, and
`CODING_STANDARDS.md` when present.

Perform two distinct passes, sequentially unless authorized parallel review is
available:

- **Standards:** Check documented rules and actionable maintainability concerns.
  Repository standards override heuristics. Consider unclear names, duplication,
  data clumps, repeated conditionals, changes scattered for one reason, and
  abstractions unsupported by the task. Treat smells as judgments, not automatic
  violations; leave formatting already enforced by tools to those tools.
- **Spec:** Check missing or partial requirements, incorrect behavior, and
  additions outside the agreed scope. Inspect test relevance, fixtures, and
  experimental validity where the diff affects them.

Report these axes separately. For each actionable finding, include a tight
file/line location, triggering scenario, consequence, and supporting standard or
spec requirement. Distinguish observed failures from suspected issues. Give the
commands run and checks not run. A clean static review is not a test result.

Done when both passes are accounted for and the report identifies findings per
axis, or explicitly says none were found within the stated scope.
