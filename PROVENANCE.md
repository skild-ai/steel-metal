# Provenance

Imported on 2026-11-13 from the private repository `LuckyIYI/avbd-metal`, branch
`codex/fpgs-ordered-colored-solve`, commit `2f70381b31f901b84e22409e6ed42c0459965cb5`:

- `Sources/SimCore`, `Sources/PhysicsFPGS`
- `Tests/SimCoreTests`, `Tests/PhysicsFPGSTests`
- `Documentation/FPGS.md`, `Documentation/RigidSleeping.md`
- `THIRD_PARTY_NOTICES.md`, `.gitignore`

History was not carried over. Files derived from Newton keep their SPDX headers.

## Collision (`Sources/SteelCollision`, 2026-11-13)

Ported from `avbd-metal`'s `Sources/PhysicsAVBD` on `codex/fpgs-ordered-colored-solve` at
`2f70381`, with the collision fixes that exist only on avbd `main` (`5fedabd`, `aa9dc4f`,
`fadc9a8`, `e23331e`); see `Documentation/Collision.md`, section 9:

- `CPU/RigidContactCPUProducer.swift`, `CPU/CPUCollide.swift` (now `CPU/AnalyticNarrowPhase.swift`),
  `ConvexNarrowPhase.swift`, `ConvexHullTopology.swift`; the collider setup of
  `CPU/CPUSolver.swift` and `CPU/PhysicsScene+CPUSolver.swift` (now `CPU/CPUCollisionGeometry.swift`)
- the collision-only path of `GPU/GPUSolver.swift` (convex upload, broad-phase hierarchy,
  buffers, encoding), `GPU/RigidContactExport.swift`, `GPU/GPUTypes.swift`
- `Shaders/00_common`, `10_scan`, `20_broadphase`, `21_hierarchy_broadphase`, `30_narrowphase`,
  `31_optimized_convex_narrowphase`, `35_contact_export` (reorganised into `Shaders/00` to `50`)
- test fixtures from `Tests/PhysicsAVBDTests` on `main`: `NarrowphaseRegressionFixtures.swift`,
  `ConvexCapturedFloorFixtures.swift`, `ConvexSeedOrderFixtures.swift` (as JSON) and the tests
  `ConvexNarrowPhaseTests`, `NarrowphaseRegressionPairTests`, `ConvexSeedOrderTests`,
  `ConvexQueryStatisticsTests`, `ConvexGPURuntimeTests` (captured pairs), adapted to the producers

Files derived from Newton keep their SPDX headers (`CPU/ConvexNarrowPhase.swift`,
`Shaders/31_support_mapping.metal`, `32_polyhedral_manifold.metal`,
`33_polyhedral_separation.metal`).

Open licence question: avbd-metal describes its box-box routine (`CPUCollide.swift`, and the
oriented-box path of `30_narrowphase.metal`) as a port of `avbd-demo3d/collide.cpp` by Chris
Giles. avbd-metal carries no notice for avbd-demo3d, so none is reproduced here; its licence
should be checked and its notice added to `THIRD_PARTY_NOTICES.md` if it requires one.

