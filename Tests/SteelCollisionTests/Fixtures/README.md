# Collision fixtures

Captured narrow-phase regression data from avbd-metal (`Tests/PhysicsAVBDTests` on `main`),
converted from Swift string literals to JSON files with the content unchanged.

| File | Source | Content |
| --- | --- | --- |
| `narrowphase-regression-pairs.json` | `NarrowphaseRegressionFixtures.swift` | Hull pairs that latched a fail-closed frame in a live run (generated kitchen assets): degenerate edges, certified separation just beyond the detection band (with band-edge variants), separated pairs inside the band. Vertices are exactly Float32-representable; the 1-ULP duplicate vertices are intentional. |
| `captured-floor-pairs.json` | `ConvexCapturedFloorFixtures.swift` | Six failed convex queries captured on 2026-09-11 (hull against floor box or hull). Pairs above the runtime hull-vertex limit are skipped, as in avbd-metal. |
| `convex-seed-order-cells.json` | `ConvexSeedOrderFixtures.swift` | 408 convex cells the coplanar-face check refused before largest-triangle seeding; 405 must upload, 3 must stay refused as degenerate. |

Used by `CapturedNarrowPhaseTests.swift`.
