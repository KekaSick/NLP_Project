---
name: diagnosing-bugs
description: Diagnoses reproducible failures and performance regressions. Use when code crashes, produces wrong results, fails tests, or becomes unexpectedly slow.
---

# Diagnosing Bugs

Read domain guidance for the affected behavior. Keep credentials out of captured
commands and artifacts; use environment variables and redact sensitive output.

1. Build and run a feedback command that exercises the reported symptom and
   can distinguish failure from success. Prefer a focused test, CLI fixture,
   captured-request replay, or minimal harness. For timing bugs, retain a
   measurable baseline; for intermittent bugs, record reproduction frequency.
2. Minimize the scenario while retaining the same symptom. Separate setup,
   service, and infrastructure failures from the behavior being investigated.
3. Form a small ranked set of falsifiable hypotheses. Each predicts which
   observable result a targeted probe would change.
4. Test one variable at a time. Use targeted instrumentation, a debugger, or
   profiling as appropriate. Record evidence that rules hypotheses in or out.
5. Turn the reproduction into a regression test at a suitable public boundary
   when possible. Observe failure, fix the cause, then observe success. Re-run
   the original scenario as well as the minimized one.
6. Remove temporary instrumentation and report the cause, fix, commands, and
   outcomes. If no suitable test boundary exists, explain the coverage gap.

When a reproduction requires unavailable access or data, record what was tried
and the missing evidence. Ask for the specific input or access needed; keep
unverified hypotheses labelled as hypotheses.

Done when the original symptom is checked after the fix and regression coverage
is demonstrated, or the exact external blocker is documented.
