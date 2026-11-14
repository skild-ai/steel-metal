# Quarantined tests

These tests came over from `avbd-metal` (`codex/fpgs-ordered-colored-solve`, commit `2f70381`)
but cannot build or run here, because they need code or assets that were deliberately left
behind. This folder is not part of any SwiftPM target. Nothing in it was edited apart from the
module rename (`SimCore` to `SteelCore`, `PhysicsFPGS` to `SteelMetal`) and, for the two files
split when their demo-only tests were restored, the extension wrapper.

## Restored

The demo scenes now live in the `SteelDemos` target (ported from `avbd-metal`'s `GPUSimDemos`;
see [Documentation/Demos.md](../../Documentation/Demos.md)). Every test whose only missing
dependency was a demo scene was moved back into `Tests/SteelMetalTests` with its body unchanged:
35 tests (plus their helpers) in 18 files. Whole files went back as they were; split-out members
went back into their classes, appended at the end of the class body. The only edits are to the
imports: `import GPUSimDemos` became `import SteelDemos`, and `import PhysicsAVBD` was dropped
where nothing restored uses it.

| File | Restored |
| --- | --- |
| `FPGSClosureTests.swift` | `testFractureDemoCompilesFiniteJointsAsClosures` |
| `FPGSCompilerJointSemanticsTests.swift` | `testRobotDropPreservesBothAuthoredWristsOnMetal`, `testMetalKeepsTheWreckingChainIntact` |
| `FPGSContactPreparationTests.swift` | whole file (`testReplayCapturedPreparation`, opt-in through `FPGS_PREPARATION_INPUT/OUTPUT`) |
| `FPGSDampingTests.swift` | `testScalarKineticKickUsesDampedMassResponse`, `testDragPayloadDemoStartsWithStationaryCOM`, `testDragPayloadDemoRetainsCOMWhileSpinDecays` |
| `FPGSDemoSceneTests.swift` | `selectedDemoNames()`, `supportedDemos()`, `testCompilerAcceptsSomeDemos`, `testDominoesStarterVelocitySurvivesCompilation`, `testProductionRigidScenariosCoverOpenTotesAndArticulatedBodies` |
| `FPGSDeviceContactPreparationTests.swift` | `testArticulatedMotionMatchesCPUWithWorldOffsetsAndSparseMapping` |
| `FPGSFreeRotationTests.swift` | `testGyroFlightSceneKeepsStationaryCentersAndEnergy` |
| `FPGSInputValidationTests.swift` | `testDemoCatalogAuthorsUnitBodyRotations` |
| `FPGSIntegrationAuditTests.swift` | `wreckingChain()`, `testExtractedWreckingChainRetainsItsStaticAnchor`, `testExportContactFreeTimestepAudit` |
| `FPGSJengaJitter.swift` | `testJengaJitterSource` (heavy tier) |
| `FPGSKinematicRotationTests.swift` | `testCompilerPreservesTreadmillMotionAndRejectsMovingJointAnchor` |
| `FPGSPairedHingeTests.swift` | all four members |
| `FPGSReleaseReadinessTests.swift` | `testLoadedServosRespectEffortAndSettleByLoad`, `testExternalOnlyStorageIsBoundedAndMatchesCompatibleContacts` |
| `FPGSSceneCompilerTests.swift` | `testRigidDemoSupportCatalog` |
| `FPGSSceneDampingTests.swift` | `testDampingSurvivesArticulationCutsAndDemoCompilation` |
| `FPGSSpinEdgeTests.swift` | all three members |
| `FPGSStackStress.swift` | whole file (four tests, heavy tier) |
| `FPGSWreckingSnapshotTests.swift` | whole file (three tests) |

`Demos.all` now lists only the ported scenes, so the tests that loop over the catalogue
(`testDemoCatalogAuthorsUnitBodyRotations`, `testRigidDemoSupportCatalog`, `supportedDemos()`)
cover the rigid subset; the cable, cloth and soft-body scenes they used to visit (and skip, for
the support catalogue) are not in this repository.

## Restored with the contact producers

`SteelCollision` (see [Documentation/Collision.md](../../Documentation/Collision.md)) provides
`RigidContactCPUProducer` and a Metal producer. Every member whose only missing dependency was a
contact producer moved back into `Tests/SteelMetalTests` with its body unchanged, the same way as
above: whole files went back as they were, split-out members were appended at the end of their
class. The edits are mechanical: `import PhysicsAVBD` became `import SteelCollision`,
`import GPUSimDemos` became `import SteelDemos`, and the type name `GPUSolver`, which these tests
used only as a contact producer (`init(scene:device:maxPairsPerBody:)`, `setDrivenBodyStates`,
`synchronize`, `detectRigidContacts(capacity:)`, `detectRigidContactsMetal`,
`configureRigidContactExport`, `RigidContactMetalProducer`), became `RigidContactGPUProducer`.
No expectation changed. 35 tests plus 4 helpers in 15 files:

| File | Restored |
| --- | --- |
| `FPGSClosureArmatureTests.swift` | `testLiveRotorSceneEnergyAudit` (opt-in), `testRestoredScenesProduceValidInitialContacts` |
| `FPGSClosureTests.swift` | `testFractureWallImpactBreaksClosuresOnCPUAndMetal` |
| `FPGSColorChurnTests.swift` | whole file (opt-in through `FPGS_COLOR_CHURN_OUTPUT`) |
| `FPGSColoredProductionParityTests.swift` | whole file |
| `FPGSCoplanarSeamTests.swift` | `testCornerAxisUsesSeparatingMotionAndPreservesRealWalls` (the file is split now) |
| `FPGSDemoSceneTests.swift` | `testProductionRigidScenariosUseExternalContactSeam`, `testRobotDropSelfCollisionAndImpactStayStable`, `testCargoOpenTotesNestInTwoStacks`, `testCargoFPGSReleasesDraggedTopTote`, `testCargoStackStartsWithoutInterTotePenetration`, `stepScene(...)`, `testAllSupportedDemosOnCPU`, `testAllSupportedDemosOnGPU` (heavy tier) |
| `FPGSDeviceContactPreparationTests.swift` | all five members (resident collision and solve in one command, subset reset, failure handling) |
| `FPGSFrictionLawTests.swift` | `testNativeInclineDistinguishesRestFromIncomingSlip` |
| `FPGSInteractionLatencyTests.swift` | whole file (heavy tier) |
| `FPGSJengaJitter.swift` | `testProductionJengaBudgetSurface` (heavy tier) |
| `FPGSKinematicRotationTests.swift` | `testRotatingGeometryReachesBothContactProducers`, `testTreadmillTransport` (opt-in) |
| `FPGSPassivePendulumTests.swift` | all four members (`testTwentySecondEnergyAndContactBounds` opt-in) |
| `FPGSReleaseReadinessTests.swift` | `testGiantPyramidUsesColoredMetalWithProductionContacts` (heavy tier) |
| `FPGSSceneCompilerTests.swift` | all eight members |
| `FPGSSceneDampingTests.swift` | `testDemoDampingQualification` (opt-in) |

## What is still missing

| Dependency | What it is in `avbd-metal` | Used for here |
| --- | --- | --- |
| AVBD dynamics of `GPUSolver` (`PhysicsAVBD`) | The AVBD GPU solver itself: `submitStep`, its body state (`bodyStates`, `bodyPosition`, `setBodyStates`), `settings`, `pick`, profiling | AVBD-vs-FPGS comparisons, AVBD-integrated reference trajectories |
| `PhysicsScene.makeCPUSolverChecked` (`PhysicsAVBD`) | The AVBD CPU solver | One AVBD-vs-FPGS damping comparison |
| `Sources/GPUSimDemos/Assets/classic/stanford-armadillo.obj` | 4 MB demo mesh | Isosurface stuffing on a real asset |

Every test still here needs one of these, directly or through a helper (`rig(...)`,
`FPGSCrossBackendQualificationTests.run`). The contact producers are no longer missing.

## Whole files

| File | Tests | Needs |
| --- | --- | --- |
| `SteelMetalTests/FPGSBackendLatencyTests.swift` | 1 | AVBD stepping (`submitStep`, `bodyStates`, `setBodyStates`, profiling) for its AVBD rows |
| `SteelMetalTests/FPGSWarmStartPathTests.swift` | 1 | `GPUSolver.settings.collisionMargin` through `rig(...)`; the producer takes its margin from the scene |

## Split files

The independent tests stay in `Tests/SteelMetalTests/<file>` (or `Tests/SteelCoreTests/<file>`).
The quarantined copy holds only the moved members, wrapped in `extension <TestClass> { ... }`
with the original imports. To restore a member, move it back into the class in the kept file.

| File | Moved members | Needs |
| --- | --- | --- |
| `SteelCoreTests/IsosurfaceStuffingTests.swift` | `armadillo()`, `testArmadilloProxyCage`, `testArmadilloPlushCage` | The Stanford armadillo OBJ (4 MB) |
| `SteelMetalTests/FPGSCoplanarSeamTests.swift` | `testEquivalentFloorsPreserveSlidingDistance` | `FPGSCrossBackendQualificationTests.run` (below) |
| `SteelMetalTests/FPGSCrossBackendQualificationTests.swift` | `testPhysicalQualificationMatrix`, `run(...)` | AVBD stepping (`submitStep`, `bodyStates`) as the reference backend |
| `SteelMetalTests/FPGSDemoSceneTests.swift` | `testArticulatedCapsuleDragDoesNotCreateRunawaySpin`, `testSlopeFrictionTrajectoryAgainstAnalyticProjection` | `GPUSolver.pick`; AVBD stepping and body state |
| `SteelMetalTests/FPGSMetalTests.swift` | `testColoredLargePyramidSolveThroughput` | AVBD stepping and `setBodyStates` |
| `SteelMetalTests/FPGSReleaseReadinessTests.swift` | `testSpinFlightPreservesAuthoredSpinAndBallisticMotion` | AVBD stepping and body velocities |
| `SteelMetalTests/FPGSSceneDampingTests.swift` | `testSharedBallDampingOnAVBD` | `makeCPUSolverChecked` and AVBD stepping |

## Paths back

- **Demo scenes.** Done: the rigid scenes are in `SteelDemos`. Cable, cloth, soft-body and
  asset-backed scenes were not ported (see `Documentation/Demos.md`); no remaining test needs them.
- **Contact producers.** Done: `SteelCollision`. What remains needs the AVBD solver as a reference
  backend; those comparisons could be rewritten against Newton goldens instead.
- **`FPGSWarmStartPathTests`** sets the producer margin through AVBD's `settings`; it would come
  back with a one-line change (set `scene.settings.collisionMargin` before building the producer),
  which is an edit, so it stays here.
- **`testSharedBallDampingOnAVBD`** compares against the AVBD solver itself and has no path back
  unless an AVBD reference is imported; it could be rewritten against Newton instead.
- **Armadillo.** Needs the 4 MB OBJ (Stanford 3D Scanning Repository terms) or a smaller stand-in.
