# PLAN5 benchmark stage-timing custody

Failure class: `DROPPED_TURN_TIMINGS`. The completed `bdbd8db` diagnostic retains
end-to-end latency and lean generation/review durations, but discards existing
canonical turn/query timings. Its standalone semantic-planner call is also
outside those turn timings. This prevents attributing slow requests reliably.

The benchmark now times the semantic-planner call even when it fails, persists
the four existing grounded-turn timing fields and the existing query-pipeline
timing projection, and records an unrounded outer duration and overhead residual.
Nested query stages are not added or subtracted a second time. Missing turn
timings remain null; inconsistent observations retain negative residuals rather
than being clamped to a misleading zero. Existing rounded `latency_sec`, judge
inputs, outcome/retry accounting and all original artifacts remain unchanged.

Seven actual-caller synthetic regressions cover English harbor and Thai orchard
success and planner failure, missing timing fields in older mocks, grounded-turn
failure, nested timing overlap and inconsistent totals. They initially fail on
the absent field. The final affected benchmark/retry/pipeline suite passes 104
offline tests. A first broad attempt has ten Windows default-temp fixture access
errors; using a new workspace-owned temporary directory resolves them without
changing tests or permissions on unrelated folders.

The private offline wrapper gains a multiprocessing main guard and progress
diagnostics. An interrupted backend comparison is preserved and not counted as
passing. Its parser-isolation controls pass three checks with the repaired wrapper.
This tooling correction does not change application parser behavior.

No new development generation follows this instrumentation. The completed
diagnostic cannot retrospectively acquire missing timing fields or qualify the
subsequent candidate. Retained runtime and generation/retry deadlines are unchanged.

The final combined comparison on committed `902c0a6` passes 2,797 tests with
zero failures and zero real HTTP. All 2,782 previous cases remain; fifteen new
quotation/timing cases are added. The source manifest matches all 137 canonical
files and fourteen original diagnostic artifacts are verified unchanged.
