# Issue tracker: GitHub

Issues and specs live in KekaSick/NLP_Project. Use the `gh` CLI from this repository.

## Conventions

- Verify the target with `gh repo view --json nameWithOwner` before the first
  issue creation in a session. Expected target: `KekaSick/NLP_Project`.
- Create: `gh issue create --title "..." --body-file <file>`.
- Read: `gh issue view <number> --json number,title,body,labels,comments`.
- List: `gh issue list --state open --json number,title,labels`.
- Comment: `gh issue comment <number> --body-file <file>`.
- Label: `gh issue edit <number> --add-label "<label>"`.
- Remove label: `gh issue edit <number> --remove-label "<label>"`.
- Close: post the explanation as a comment, then `gh issue close <number>`.
- Use UTF-8 files with actual newlines for multiline bodies.
- Each implementation ticket includes scope and acceptance criteria.
- Link children with `gh issue create --parent <parent> ...` or
  `gh issue edit <parent> --add-sub-issue <child>` on gh 2.94+.
  If unavailable, put `Part of #<parent>` in the child body.
- Record blockers with `gh issue edit <child> --add-blocked-by <blocker>` on
  gh 2.94+. If unavailable, put `Blocked by: #<number>` in the child body.
  A ticket is unblocked when all blockers are closed.

## Skill operations

"Publish to the issue tracker" means create a GitHub issue. "Fetch the relevant
ticket" means read its body, labels, and comments. Reading a skill alone does not
authorize publishing issues, posting comments, pushing commits, or merging PRs.
Follow the user's requested scope and existing authorization.

## Pull requests as a triage surface

**PRs as a request surface: no.**

## Wayfinding

- Map: an issue labelled `wayfinder:map` containing notes, decisions so far,
  and open questions.
- Children: linked issues labelled `wayfinder:<type>`, where type is
  `research`, `prototype`, `grilling`, or `task`.
- Frontier: open children without an assignee or open blocker, in map order.
- Claim: assign the ticket to the driving developer before work.
- Resolve: comment with the answer, close the ticket, then add a summary and
  link to the map.
