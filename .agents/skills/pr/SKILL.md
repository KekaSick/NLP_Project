---
name: pr
description: Writes pull request descriptions grounded in the final diff and observed checks. Use when preparing or updating a PR body.
---

# PR Description

Read the final diff, originating requirements, and actual verification evidence.
Use the project's domain vocabulary. Lead with the concrete problem and resulting
behavior. Scale detail to the size and practical risk of the change.

Use the repository's PR template when present. Otherwise include:

- **Summary:** What behavior changes and why. Include a small diagram, example,
  or diff sketch when it makes the change easier to assess.
- **Evidence:** Relevant before/after behavior and commands actually run, with
  their observed outcomes. Identify checks not run and important coverage gaps.
- **Merge danger:** Reversibility, affected components, and material limitations.
  For research changes, explain whether data, metrics, or comparisons change.

Describe the final implementation for a reviewer without the conversation.
Keep claims proportional to evidence; a proposed test is not a passing test.

When authorized to publish, write the body to a UTF-8 file and pass it with
`gh pr create --body-file <file>` or `gh pr edit <number> --body-file <file>`.
Creating or editing a description does not authorize merging the PR.

Done when the requested draft or published PR body matches the final diff and
verification evidence. This adapts Matt Pocock's `pr` skill, which credits
Dex Horthy / Humanlayer's `show-me` skill; see the project's provenance notes.
