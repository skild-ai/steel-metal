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

## What is still missing

| Dependency | What it is in `avbd-metal` | Used for here |
| --- | --- | --- |
| `GPUSolver` (`PhysicsAVBD`) | The AVBD GPU pipeline, used by these tests only as the Metal contact producer (`RigidContactMetalProducer`) that feeds FPGS | Production contact generation on Metal for convex, box, mesh and compound shapes |
| `RigidContactCPUProducer` (`PhysicsAVBD`) | The AVBD CPU narrowphase that fills a `RigidContactStream` | Production contact generation on the CPU |
| `PhysicsScene.makeCPUSolverChecked` (`PhysicsAVBD`) | The AVBD CPU solver | One AVBD-vs-FPGS damping comparison |
| `Sources/GPUSimDemos/Assets/classic/stanford-armadillo.obj` | 4 MB demo mesh | Isosurface stuffing on a real asset |

Every test still here needs one of these, directly or through a helper in the same file (for
example `checkCPUProductionPendulum`, `stepScene`, `checkContactFailure`, `rig(...)` and
`FPGSCrossBackendQualificationTests.run`).

## Whole files

Every test in these files needs a missing dependency (directly or through a helper in the same file).

| File | Tests | Needs | To bring back |
| --- | --- | --- | --- |
| `SteelMetalTests/FPGSBackendLatencyTests.swift` | 1 | `GPUSolver` | A Metal contact producer |
| `SteelMetalTests/FPGSColorChurnTests.swift` | 1 | `GPUSolver` | A Metal contact producer |
| `SteelMetalTests/FPGSColoredProductionParityTests.swift` | 1 | `GPUSolver` | A Metal contact producer |
| `SteelMetalTests/FPGSCoplanarSeamTests.swift` | 2 | `GPUSolver` directly, and `FPGSCrossBackendQualificationTests.run` (quarantined, below) | A Metal contact producer |
| `SteelMetalTests/FPGSInteractionLatencyTests.swift` | 1 | `GPUSolver` | A Metal contact producer |
| `SteelMetalTests/FPGSWarmStartPathTests.swift` | 1 | `GPUSolver` (through `rig(...)`) | A Metal contact producer |

## Split files

The independent tests stay in `Tests/SteelMetalTests/<file>` (or `Tests/SteelCoreTests/<file>`).
The quarantined copy holds only the moved members, wrapped in `extension <TestClass> { ... }`
with the original imports. Some of them call `private` helpers that stayed in the kept file, so
to restore a member, move it back into the class in the kept file rather than compiling the
extension on its own.

| File | Moved members | Needs |
| --- | --- | --- |
| `SteelCoreTests/IsosurfaceStuffingTests.swift` | `armadillo()`, `testArmadilloProxyCage`, `testArmadilloPlushCage` | The Stanford armadillo OBJ (4 MB) |
| `SteelMetalTests/FPGSClosureArmatureTests.swift` | `testLiveRotorSceneEnergyAudit`, `testRestoredScenesProduceValidInitialContacts` | `GPUSolver` |
| `SteelMetalTests/FPGSClosureTests.swift` | `testFractureWallImpactBreaksClosuresOnCPUAndMetal` | `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSCrossBackendQualificationTests.swift` | `testPhysicalQualificationMatrix`, `run(...)` | `GPUSolver` (contacts for the qualification fixtures) |
| `SteelMetalTests/FPGSDemoSceneTests.swift` | `testProductionRigidScenariosUseExternalContactSeam`, `testRobotDropSelfCollisionAndImpactStayStable`, `testCargoOpenTotesNestInTwoStacks`, `testCargoFPGSReleasesDraggedTopTote`, `testArticulatedCapsuleDragDoesNotCreateRunawaySpin`, `testCargoStackStartsWithoutInterTotePenetration`, `testSlopeFrictionTrajectoryAgainstAnalyticProjection`, `stepScene(...)`, `testAllSupportedDemosOnCPU`, `testAllSupportedDemosOnGPU` | `RigidContactCPUProducer`, `GPUSolver` |
| `SteelMetalTests/FPGSDeviceContactPreparationTests.swift` | `testCollisionAndSolveShareOneCommand`, `testResidentSubsetResetPreservesOtherWorlds`, `testSubmittedContactFailureRequiresRecoveryAndDoesNotDisappear`, `testInvalidContactBufferCancelsEncodingWithoutChangingState`, `checkContactFailure(...)` | `GPUSolver` |
| `SteelMetalTests/FPGSFrictionLawTests.swift` | `testNativeInclineDistinguishesRestFromIncomingSlip` | `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSJengaJitter.swift` | `testProductionJengaBudgetSurface` | `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSKinematicRotationTests.swift` | `testRotatingGeometryReachesBothContactProducers`, `testTreadmillTransport` | `GPUSolver`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSMetalTests.swift` | `testColoredLargePyramidSolveThroughput` | `GPUSolver` |
| `SteelMetalTests/FPGSPassivePendulumTests.swift` | `testCPUProductionPendulumEnergy`, `testCPUProductionLargePendulumEnergy`, `checkCPUProductionPendulum(...)`, `testTwentySecondEnergyAndContactBounds` | `GPUSolver`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSReleaseReadinessTests.swift` | `testGiantPyramidUsesColoredMetalWithProductionContacts`, `testSpinFlightPreservesAuthoredSpinAndBallisticMotion` | `GPUSolver` |
| `SteelMetalTests/FPGSSceneCompilerTests.swift` | `testCPUContactRefreshUsesPairMotionClearanceAndFilters`, `testExternalContactStreamCarriesStaticAndDynamicFriction`, `testColliderFrictionOverrideSurvivesContactExport`, `testStaticFrictionHoldsThenYieldsOnCPUAndMetal`, `testTorusUsesExternalContactsAndCorrectInertiaOnBothSolvers`, `testChainmailStartsOnFPGSCPUAndMetal`, `testDeviceContactStreamMatchesCPUStreamWithoutBulkCopy`, `testCompoundOffsetCollidersUseExternalCPUContactProducer` | `RigidContactCPUProducer`, `GPUSolver` |
| `SteelMetalTests/FPGSSceneDampingTests.swift` | `testSharedBallDampingOnAVBD`, `testDemoDampingQualification` | `GPUSolver`, `makeCPUSolverChecked` (AVBD CPU solver) |

`FPGSDemoSceneTests.swift` and `FPGSJengaJitter.swift` were whole-file entries; their
demo-only members were restored, so the quarantined copies are now extensions like the others.
The quarantined members still import `GPUSimDemos`; when restoring one, import `SteelDemos`
instead.

## Paths back

- **Demo scenes.** Done: the rigid scenes are in `SteelDemos`. Cable, cloth, soft-body and
  asset-backed scenes were not ported (see `Documentation/Demos.md`); no remaining test needs them.
- **Contact producers.** Tests that need `GPUSolver` or `RigidContactCPUProducer` need a CPU and a
  Metal producer of `RigidContactStream` / `RigidContactMetalProducer` for convex, compound and mesh
  shapes. That is the "collision for general convex shapes and meshes" item in `PLAN.md`; the
  analytic sphere, box and capsule contacts inside `SteelMetal` do not cover these scenes.
- **`testSharedBallDampingOnAVBD`** compares against the AVBD solver itself and has no path back
  unless an AVBD reference is imported; it could be rewritten against Newton instead.
- **Armadillo.** Needs the 4 MB OBJ (Stanford 3D Scanning Repository terms) or a smaller stand-in.
