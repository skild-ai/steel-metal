# Quarantined tests

These tests came over from `avbd-metal` (`codex/fpgs-ordered-colored-solve`, commit `2f70381`)
but cannot build or run here, because they need code or assets that were deliberately left
behind. This folder is not part of any SwiftPM target. Nothing in it was edited apart from the
module rename (`SimCore` to `SteelCore`, `PhysicsFPGS` to `SteelMetal`).

## What is missing

| Dependency | What it is in `avbd-metal` | Used for here |
| --- | --- | --- |
| `Demos` (`GPUSimDemos`) | The demo scene catalogue: `Demos.make(name, ...)`, `Demos.all`, scene builders such as `Demos.wreckingball()`, `Demos.pyramid(...)`, `Demos.addGround(...)` | Authored scenes the tests run: pendulum, robotdrop, wreckingball, pyramid, jenga, cargo, dragpayload, chainmail, treadmill, bridge, gaudiFunicular, fractureWall, gyroFlight, spinFlight, stickSlip, actuatorLoad, slopefriction, chain, and loops over the whole catalogue |
| `GPUSolver` (`PhysicsAVBD`) | The AVBD GPU pipeline, used by these tests only as the Metal contact producer (`RigidContactMetalProducer`) that feeds FPGS | Production contact generation on Metal for convex, box, mesh and compound shapes |
| `RigidContactCPUProducer` (`PhysicsAVBD`) | The AVBD CPU narrowphase that fills a `RigidContactStream` | Production contact generation on the CPU |
| `PhysicsScene.makeCPUSolverChecked` (`PhysicsAVBD`) | The AVBD CPU solver | One AVBD-vs-FPGS damping comparison |
| `Sources/GPUSimDemos/Assets/classic/stanford-armadillo.obj` | 4 MB demo mesh | Isosurface stuffing on a real asset |

## Whole files

Every test in these files needs a missing dependency (directly or through a helper in the same file).

| File | Tests | Needs | To bring back |
| --- | --- | --- | --- |
| `SteelMetalTests/FPGSBackendLatencyTests.swift` | 1 | `Demos.make`, `GPUSolver` | Demo scenes ported; a Metal contact producer |
| `SteelMetalTests/FPGSColorChurnTests.swift` | 1 | `Demos.pyramid`, `GPUSolver` | Pyramid scene; a Metal contact producer |
| `SteelMetalTests/FPGSColoredProductionParityTests.swift` | 1 | `Demos.robotDrop`, `GPUSolver` | Robot-drop scene; a Metal contact producer |
| `SteelMetalTests/FPGSContactPreparationTests.swift` | 1 | `Demos.pyramid` | Pyramid scene |
| `SteelMetalTests/FPGSCoplanarSeamTests.swift` | 2 | `GPUSolver` directly, and `FPGSCrossBackendQualificationTests.run` (quarantined, below) | A Metal contact producer |
| `SteelMetalTests/FPGSDemoSceneTests.swift` | 12 | `Demos` catalogue, `GPUSolver`, `RigidContactCPUProducer` | The demo catalogue ported (or replaced by steel-webgpu scene folders); CPU and Metal contact producers |
| `SteelMetalTests/FPGSInteractionLatencyTests.swift` | 1 | `Demos.make`, `GPUSolver` | Demo scenes; a Metal contact producer |
| `SteelMetalTests/FPGSJengaJitter.swift` | 2 | `Demos.make("jenga")`, `RigidContactCPUProducer` | Jenga scene; a CPU contact producer |
| `SteelMetalTests/FPGSStackStress.swift` | 4 | `Demos.addGround`, `Demos.make` | A ground helper and the stack scenes |
| `SteelMetalTests/FPGSWarmStartPathTests.swift` | 1 | `GPUSolver` | A Metal contact producer |
| `SteelMetalTests/FPGSWreckingSnapshotTests.swift` | 3 | `Demos.wreckingball` | Wrecking-ball scene |

## Split files

The independent tests stay in `Tests/SteelMetalTests/<file>` (or `Tests/SteelCoreTests/<file>`).
The quarantined copy holds only the moved members, wrapped in `extension <TestClass> { ... }`
with the original imports. Some of them call `private` helpers that stayed in the kept file, so
to restore a member, move it back into the class in the kept file rather than compiling the
extension on its own.

| File | Moved members | Needs |
| --- | --- | --- |
| `SteelCoreTests/IsosurfaceStuffingTests.swift` | `armadillo()`, `testArmadilloProxyCage`, `testArmadilloPlushCage` | The Stanford armadillo OBJ (4 MB) |
| `SteelMetalTests/FPGSClosureArmatureTests.swift` | `testLiveRotorSceneEnergyAudit`, `testRestoredScenesProduceValidInitialContacts` | `Demos.make`, `GPUSolver` |
| `SteelMetalTests/FPGSClosureTests.swift` | `testFractureDemoCompilesFiniteJointsAsClosures`, `testFractureWallImpactBreaksClosuresOnCPUAndMetal` | `Demos.fractureWall`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSCompilerJointSemanticsTests.swift` | `testRobotDropPreservesBothAuthoredWristsOnMetal`, `testMetalKeepsTheWreckingChainIntact` | `Demos.robotDrop`, `Demos.wreckingball` |
| `SteelMetalTests/FPGSCrossBackendQualificationTests.swift` | `testPhysicalQualificationMatrix`, `run(...)` | `GPUSolver` (contacts for the qualification fixtures) |
| `SteelMetalTests/FPGSDampingTests.swift` | `testScalarKineticKickUsesDampedMassResponse`, `testDragPayloadDemoStartsWithStationaryCOM`, `testDragPayloadDemoRetainsCOMWhileSpinDecays` | `Demos.pendulum`, `Demos.make("dragpayload")` |
| `SteelMetalTests/FPGSDeviceContactPreparationTests.swift` | `testCollisionAndSolveShareOneCommand`, `testArticulatedMotionMatchesCPUWithWorldOffsetsAndSparseMapping`, `testResidentSubsetResetPreservesOtherWorlds`, `testSubmittedContactFailureRequiresRecoveryAndDoesNotDisappear`, `testInvalidContactBufferCancelsEncodingWithoutChangingState`, `checkContactFailure(...)` | `GPUSolver`, `Demos.robotDrop` |
| `SteelMetalTests/FPGSFreeRotationTests.swift` | `testGyroFlightSceneKeepsStationaryCentersAndEnergy` | `Demos.gyroFlight` |
| `SteelMetalTests/FPGSFrictionLawTests.swift` | `testNativeInclineDistinguishesRestFromIncomingSlip` | `Demos.stickSlip`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSInputValidationTests.swift` | `testDemoCatalogAuthorsUnitBodyRotations` | `Demos.all`, `Demos.make` |
| `SteelMetalTests/FPGSIntegrationAuditTests.swift` | `wreckingChain()`, `testExtractedWreckingChainRetainsItsStaticAnchor`, `testExportContactFreeTimestepAudit` | `Demos.wreckingball` |
| `SteelMetalTests/FPGSKinematicRotationTests.swift` | `testRotatingGeometryReachesBothContactProducers`, `testCompilerPreservesTreadmillMotionAndRejectsMovingJointAnchor`, `testTreadmillTransport` | `Demos.treadmill`, `GPUSolver`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSMetalTests.swift` | `testColoredLargePyramidSolveThroughput` | `Demos.pyramid`, `GPUSolver` |
| `SteelMetalTests/FPGSPairedHingeTests.swift` | `testTreadmillStartsWithCoincidentHingeWitnesses`, `testBridgeStartsWithCoincidentJointWitnesses`, `testGaudiStartsWithCoincidentJointWitnesses`, `testTreadmillUsesTreeHingesAndPreservesClosingPoints` | `Demos.treadmill`, `Demos.bridge`, `Demos.gaudiFunicular` |
| `SteelMetalTests/FPGSPassivePendulumTests.swift` | `testCPUProductionPendulumEnergy`, `testCPUProductionLargePendulumEnergy`, `checkCPUProductionPendulum(...)`, `testTwentySecondEnergyAndContactBounds` | `Demos.make("pendulum")`, `GPUSolver`, `RigidContactCPUProducer` |
| `SteelMetalTests/FPGSReleaseReadinessTests.swift` | `testGiantPyramidUsesColoredMetalWithProductionContacts`, `testLoadedServosRespectEffortAndSettleByLoad`, `testExternalOnlyStorageIsBoundedAndMatchesCompatibleContacts`, `testSpinFlightPreservesAuthoredSpinAndBallisticMotion` | `Demos.make("pyramid")`, `Demos.actuatorLoad`, `Demos.addGround`, `Demos.spinFlight`, `GPUSolver` |
| `SteelMetalTests/FPGSSceneCompilerTests.swift` | `testCPUContactRefreshUsesPairMotionClearanceAndFilters`, `testRigidDemoSupportCatalog`, `testExternalContactStreamCarriesStaticAndDynamicFriction`, `testColliderFrictionOverrideSurvivesContactExport`, `testStaticFrictionHoldsThenYieldsOnCPUAndMetal`, `testTorusUsesExternalContactsAndCorrectInertiaOnBothSolvers`, `testChainmailStartsOnFPGSCPUAndMetal`, `testDeviceContactStreamMatchesCPUStreamWithoutBulkCopy`, `testCompoundOffsetCollidersUseExternalCPUContactProducer` | `RigidContactCPUProducer`, `GPUSolver`, `Demos.all`, `Demos.make("chainmail")` |
| `SteelMetalTests/FPGSSceneDampingTests.swift` | `testDampingSurvivesArticulationCutsAndDemoCompilation`, `testSharedBallDampingOnAVBD`, `testDemoDampingQualification` | `Demos.chain`, `Demos.wreckingball`, `GPUSolver`, `makeCPUSolverChecked` (AVBD CPU solver) |
| `SteelMetalTests/FPGSSpinEdgeTests.swift` | `testAuthoredPendulumAtAppRate`, `testAuthoredPendulumFitsOneExactMetalTree`, `testAuthoredPendulumMetalTopologyStaysFinite` | `Demos.make("pendulum")` |

## Paths back

- **Demo scenes.** Most quarantined tests only need the authored scene. Either port the needed
  builders from `GPUSimDemos` into a test-support target, or re-author them as steel-webgpu scene
  folders once the scene-to-model compiler (workstream E) exists.
- **Contact producers.** Tests that need `GPUSolver` or `RigidContactCPUProducer` need a CPU and a
  Metal producer of `RigidContactStream` / `RigidContactMetalProducer` for convex, compound and mesh
  shapes. That is the "collision for general convex shapes and meshes" item in `PLAN.md`; the
  analytic sphere, box and capsule contacts inside `SteelMetal` do not cover these scenes.
- **`testSharedBallDampingOnAVBD`** compares against the AVBD solver itself and has no path back
  unless an AVBD reference is imported; it could be rewritten against Newton instead.
- **Armadillo.** Needs the 4 MB OBJ (Stanford 3D Scanning Repository terms) or a smaller stand-in.
