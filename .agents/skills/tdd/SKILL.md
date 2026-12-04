---
name: tdd
description: Guides test-first behavior changes and bug fixes through public interfaces. Use for red-green implementation and meaningful integration tests.
---

# Test-Driven Development

Tests observe behavior through public interfaces. A seam is the boundary where
the behavior can be exercised without depending on private implementation.
Use the test boundaries already agreed in the spec or task; resolve a missing
consequential boundary before committing to a test design.

Read [tests.md](tests.md) for examples when choosing test shape and
[mocking.md](mocking.md) when isolating external dependencies.

Work in vertical slices:

1. Choose one acceptance behavior and an independent expected result from the
   spec, a worked example, or a known-good fixture.
2. Write one focused test. Run it and verify that it fails for the intended
   missing behavior, rather than a setup or import error.
3. Implement enough to pass. Run the test and relevant neighbors.
4. Repeat for the next behavior. Review structure once behavior is established.

Avoid assertions that recompute the implementation, private-method tests,
and batches of speculative tests before the first working slice. Mock external
services at their public boundary when isolation is needed; exercise the real
local behavior being claimed.

Distinguish software tests for the experiment pipeline from benchmark tests
used to select or evaluate model-generated programs. Preserve the separation
specified in the project's experiment protocol.

Done when the changed behavior has observed red-to-green evidence and the
relevant regression checks have been run.
