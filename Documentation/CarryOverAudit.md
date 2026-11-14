# Carry-over audit: avbd-metal and steel-webgpu against steel-metal

Date: 2026-11-13. Audited state: steel-metal `ws/core` at `a70d2b3` (read through the `ws/audit`
worktree). Sources compared:

- **avbd@I**: `avbd-metal`, branch `codex/fpgs-ordered-colored-solve` at `2f70381` (the import
  source), read with git plumbing only.
- **avbd@main**: `avbd-metal` `main` (10 commits not on the import branch, `aa9dc4f..c63ad25`).
- `origin/feature/multi-backend-seams` and `origin/codex/batched-rl-platform` are ancestors of the
  import branch (0 commits ahead). Files they hold that the import branch lacks were moved into
  `Development/`, except `Research/FRONTIER_RL_FINDINGS.md` (learning-side, not carried).
- `claude/gpu-reduced-block` and `reduced-lab` (58 and 59 commits ahead, all `ReducedLab*`
  deformable-body lab work) and `codex/fix-clear-glass-reconstruction` (renderer only).
- **webgpu**: `steel-webgpu` at `8c09905` (`packages/steel-webgpu/src`, `apps/viewer`, `tools/`, and the
  untracked `debug/`).

Method: the imported solver files were extracted from avbd@I and diffed against `Sources/SteelMetal`
and `Sources/SteelCore`. Every file of `PhysicsFPGS` and `SimCore` is present; the only removals are
module renames and the refactor of the sweep loop for Newton's propagation response
(`b3fe87e`), whose ordering rules (deferred closure block, frozen actuator impulses during relaxation,
patch moment completion) were checked to survive in `FPGSSolve.swift` (lines 2461-2472, 2640). So
the solver core's optimizations came over intact (see "Verified present"). The findings below are
what lives outside the imported modules, on other branches, or in the browser port.

Workstreams referred to: **Collision** (SteelCollision: broad phase, narrow phases, contact export),
**Friction/Conformance** (friction features and Newton conformance), **Resident** (GPU-resident loop,
state API, Python bindings), **Viewer** (viewer and controller layer).

Priority key: **must** = carry over, losing it costs correctness, determinism or a large measured
speedup; **worth** = carry over when the owning workstream reaches it; **leave** = leave behind,
with the reason.

## 1. Model compilation and capacity planning

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S1-1 | MJCF importer and the MJCF-to-FPGS bridge: principal-frame anchor rotations folded into child anchors, hinge axes re-expressed in the joint frame so `q = 0` reproduces the home pose, task-style reduced collision. | avbd@I `Development/Sources/Robotics/MJCFImporter.swift`; bridge described in commit `2d65759` | no measurement found (correctness notes in `2d65759`) | absent; steel-metal reads Newton-exported scene folders only | none | **leave**: Newton is the importer (PLAN.md). Export H1 through Newton instead (see S9-2). |
| S1-2 | Seeded, construction-time domain randomization per replica: seven multiplier channels (mass, inertia, friction, motor torque, stiffness, damping, armature) sampled once per world from a SplitMix64 seed, so the Metal hot path stays branch-free; a `conservativeSimToReal` envelope. | avbd@I `Development/Sources/Robotics/ArticulationDomainRandomization.swift` | no measurement found | absent. `Documentation/PythonAPI.md` (section "Deliberately left out") lists per-world parameters as out. `FPGSModel` stores per-global-body arrays (`FPGSModel.swift` 651-800), so sampling at model build costs nothing at run time. | Resident (state API, Python) | **worth** |
| S1-3 | High-water capacity statistics: maximum contacts, colors, units, pairs and dense rows ever reached, plus a list of buffers that overflowed. | webgpu `src/sim.js` 826-835 (`stats()`) | no measurement found | partial: `FPGSRowCapacityUsage` reports demanded/emitted for the last step only (`FPGSModel.swift` 364-371). Capacity is derived from the scene (`SteelScene/SceneCompiler.swift` 345) and grown on overflow (`SteelDemos/DemoRunner.swift` 229-239). | Resident (state API) | **worth**: cheap, makes capacity planning for batched runs observable |

## 2. Kinematics, mass matrix and factorization

Nothing absent. Every specialization of the imported solver is present (see "Verified present").
Two items were deliberately not kept:

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S2-1 | Narrow small-world support-solver specialization. | removed in avbd@I `eab183b` (deleted `FPGSSupportBlockTests.swift`) | removed by its author | absent | none | **leave**: removed before the import |
| S2-2 | Reduced-lab block solver and a symmetric 64x64x64 tensor GEMM (upper-triangle tiles, about 512 live threadgroups). | `claude/gpu-reduced-block` `815c5cf`, `9851167` (`Development/Sources/ReducedLabCore/TensorOps.swift`) | `9851167`: chair Hessian 3.0 -> 0.79 ms (0.8 -> 3.6 TFLOP/s) on M5 | absent | none | **leave**: a deformable reduced-order lab, not an articulated rigid solver. One lesson carries over: in `201014f`, a command-buffer round trip cost about 0.17 ms whatever it carried, so batch work into few command buffers (S7-1). |

## 3. Row construction and contact preparation

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S3-1 | Canonical contact order independent of which narrow-phase threadgroup emitted first: contacts land sorted by (body pair, feature key, point bits) through a block sort in workgroup memory and a rank merge across blocks, so units, colors and sweeps repeat from run to run. | webgpu `src/wgsl.js` 3895 onward (`keys_block`, `rank_merge`; `src/sim.js` 643-647) | no measurement found (determinism property) | partial: FPGS device preparation preserves producer order (`fpgs_contact_prepare.metal`, stable chunked scans from `fc30d45`), but nothing yet guarantees that the producer's order is deterministic | Collision | **must**: golden replay and RL replay need bitwise repeatable contact order (pairs with S6-4) |
| S3-2 | Newton's body-pair contact reduction (`ContactReductionConfig(body_pairs=True)`): per group key, 13 scored slots (six extremes along 60-degree directions, the deepest point, six extremes over touching contacts). | webgpu `src/wgsl.js` 1459-1505 | no measurement found | absent | Collision | **worth**: a debugged reference for Newton-conformant contact export |
| S3-3 | Contact-motion prediction in O(joints + bodies): one thread per joint, bounds accumulated as ceil-rounded fixed-point integer atomics, so the result is order-independent and bitwise deterministic. | avbd@I `Sources/PhysicsAVBD/Shaders/40_solver.metal` (comment at line 11); commit `8d0fb01` | no measurement found | absent | Collision (speculative AABB growth) | **worth**: the fixed-point atomic technique gives deterministic bounds expansion |

## 4. The solve

The FPGS solve techniques are all present (SIMD-group serial sweep, register-resident pair units,
bucketed waves, function constants and `#define` specialization; see "Verified present"). The Steel
algorithm options that only the browser port implements are listed as S10-1. AVBD-only scheduling
results that do not apply:

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S4-1 | Batched rigid motion groups: solve all groups in one dispatch against a shared snapshot, then apply the deltas in a second dispatch, instead of one single-threadgroup dispatch per group. | avbd@main `c63ad25` (`Shaders/45_rigid_motion.metal`, `GPU/GPUSolver.swift`) | 256-world cable batch 70.9 -> 10.3 ms/step | n/a | none | **leave**: AVBD cable groups. FPGS already solves every world in one dispatch. |
| S4-2 | Dynamic coloring loop bounded by the last readback plus 8, with a single-threadgroup color tail for the rest. | avbd@I `87e4140` | duck scene: 1517 -> 583 dispatches/frame, 2.7 -> 2.1 ms | not needed: FPGS launches all 64 indirect waves, which `fc30d45` measured at about 0.1 us per empty wave | none | **leave** |

## 5. Integration and state publication

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S5-1 | GPU-to-GPU pose bridge: body poses are copied from the solver's buffer into the renderer's instance buffer on the GPU, with one typed schema on both sides, so drawing never reads back to the CPU. | webgpu `src/three/poseBridge.ts`, `src/three/posedMaterial.ts` | no measurement found | partial: `FPGSDeviceMotionPublication.swift` publishes poses on the GPU to a collision producer; the renderer path (`BodyPoseStream`) goes through the host | Viewer | **worth** |

## 6. Collision

The Collision workstream is porting the AVBD pipeline. These are the techniques in it that are easy
to miss, with what they bought.

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S6-1 | Gauss-map pruning in the complete separating-axis search: an edge/edge axis is tested only when the Gauss-map arcs of the two edges' adjacent face normals cross (Gregorius 2015); degenerate (coincident-vertex) edges are skipped instead of failing the query. | avbd@I `Shaders/31_optimized_convex_narrowphase.metal` 2124-2127 and `30_narrowphase.metal` 2034-2037 (`npcPolyEdgeFaceNormals`); counter `GPUTypes.swift` 324-327; commit `6eb19d8`. webgpu builds the edge-face table for the same test (`src/sim.js` 197). | `6eb19d8`: tests 115 of 5,484, 18 of 144 and 275 of 90,000 edge axes on the captured pairs, same contacts certified | absent | Collision | **must** |
| S6-2 | Counted convex-query recovery ladder: each support-mapped pair resolves at exactly one counted stage (MPR, GJK separation, swapped retry, enlarged retry, box-face witness, complete SAT, fail-closed), exposed as `ConvexQueryStatistics`, with poison capture and failed-frame restore. avbd@main adds a fix: require the polyhedral SAT witness only when both shapes are polyhedral (hull-capsule and hull-sphere pairs latched a false failure). | avbd@I `GPU/GPUTypes.swift` 338 (`ConvexQueryStatistics`), `6eb19d8`, `289ceb8`; avbd@main `5fedabd` (`31_optimized_convex_narrowphase.metal`, +75 lines; `ConvexSmoothRecoveryTests.swift`) | `5fedabd`: the dishwasher demo failed at frame 49 on every run without it | absent | Collision | **must**: port from main, not from the import branch, or the `5fedabd` fix is lost |
| S6-3 | Compound hierarchy broad phase: large compounds exposed as disjoint BVH subtrees of at most 16 leaves; the count pass caches accepted pairs as one-byte leaf indices that emit copies after the scan (no second tree walk); scan capacity bounded by `min(maxPairs, n(n-1)/2)`; kernels compiled in their own translation unit. | avbd@I `Shaders/21_hierarchy_broadphase.metal` (`bp_count_hierarchy_pairs` 134, `bp_emit_hierarchy_pairs` 158, `bp_finalize_hierarchy_pairs` 185); `GPUSolver.swift` (`makeHierarchyLibrary`); commits `efe2640`, `5930570`; doc `efe2640:Documentation/CompoundBroadphasePerformance.md` (deleted later) | hierarchy stage 8.3x to 16.4x faster; GPU total 6.19 -> 2.63 ms (dishwasher, 656 colliders) | absent; the scene compiler rejects several shapes per body (`SceneCompileError.multipleShapes`) | Collision | **must** for robot scenes, whose links carry several collision shapes |
| S6-4 | Parallel rank sorts replacing single-thread insertion sorts of hash buckets and adjacency segments (`bp_rank_cells`, `adj_rank`), bitwise identical to the serial kernels, which are kept behind `legacySerialSortsForTesting` for the equality test. | avbd@I `Shaders/20_broadphase.metal` 163, `Shaders/40_solver.metal` 332; `GPUSolver.swift` 4117, 6175-6185, 6747-6756; commit `87e4140` | serial bucket sort was 0.63 ms of a 3.3 ms substep; with the other `87e4140` changes, 3.3 -> 1.3 ms | absent | Collision | **must** (performance and determinism, with S3-1) |
| S6-5 | Hashed versus global primitive partition: primitives with a radius above 4x the median dynamic radius (grounds, large static boxes) bypass the hash grid, which keeps cells tight. avbd@main fixes the cell size, which counted the speculative reach twice. | avbd@I `GPU/GPUSolver.swift` 2631; avbd@main `e23331e` | no measurement found | absent | Collision | **worth**: port the `e23331e` version |
| S6-6 | Compact analytic contacts: 80-byte candidate headers plus a separately budgeted heap of 80-byte points, a stable header scan that drops empty manifolds, and a solver that reads this layout directly (no pack, no writeback). Enabled above 1,024 box/sphere bodies. | avbd@main `2fa6a39`, `7aca764`; `Documentation/CompactContacts.md`, `Shaders/00_common.metal`, `GPU/ManifoldReadback.swift` | brick ring, 28,114 bodies, M5: GPU 12.13 -> 10.84 ms/step (-11%), contact storage 633 -> 253 MB (-60%) | absent; **not on the import branch at all** | Collision | **worth**: storage matters for many-world batches. Only on main. |
| S6-7 | Clip workspace sized from the largest hull face (16/32/64 source vertices -> 32/64/128 workspace), compiled only when the scene has a convex pair, in a separate translation unit: adding kernels to the main unit "measurably perturbs fast-math codegen" for long analytic runs. | avbd@I `Documentation/ConvexCapacity.md`; `GPUSolver.swift` 1398, 2185, and the comments on `makeLibrary` / `makeHierarchyLibrary` (about 2314-2345) | no measurement found | absent | Collision | **worth** |
| S6-8 | Batched-world contact export: producer colliders map to `(shape, world)` identities in the replica template, world origins translate static witnesses, a collision between different worlds is an error, and configuration is transactional. | avbd@I `GPU/RigidContactExport.swift` 5-98 (`configureRigidContactExport` 39), `Shaders/35_contact_export.metal`; commit `89f69fc` | no measurement found (enables batched resident worlds with contacts) | partial: the consumer side is present (`SteelCore/Scenes/RigidContactMetalStream.swift`, `RigidContactMetalProducer.swift`, `worldOrigins` in `FPGSResidentSolver.swift`); the producer is absent, and the C layer passes a producer that never emits (`Documentation/PythonAPI.md`, "Limits", item 1) | Collision | **must**: no contact on the resident path without it |
| S6-9 | CPU contact producer with time-of-impact-limited stepping: `detect(poses:capacity:maximumTimeStep:)` returns the contacts and the largest safe sub-interval, which the caller loops over. | avbd@I `Sources/PhysicsAVBD/CPU/RigidContactCPUProducer.swift` 122-125; used in `Development/Sources/AVBDApp/SimulationModel.swift` around 708-717 | no measurement found | absent | Collision | **must**: the quarantined tests that use `RigidContactCPUProducer` need it (`Tests/Quarantine/README.md`) |
| S6-10 | Captured narrow-phase regression fixtures and the fixes they pin: coplanar box seams (`8a4e4fb`), capsule-box single coherent face (`dcf4ecc`), hull visibility by exact sign (`91bceef`), thin-hull extrema (`ff1dce5`), enlarged-MPR distance never below the certified gap (`289ceb8`), contact support kept across small positive gaps (`c770c33`). | avbd@I `Tests/PhysicsAVBDTests/NarrowphaseRegressionFixtures.swift`, `ConvexCapturedFloorFixtures.swift`, `ConvexSeedOrderFixtures.swift`, `Tests/PhysicsAVBDTests/Fixtures/` | each commit names its failing case | absent | Collision | **must**: these are the cases that broke before |
| S6-11 | Experimental box-contact geometry reuse (`AVBD_REUSE_CONTACTS=1`; invalidated after 2 mm / 2 mrad). | avbd@main `Shaders/34_contact_reuse.metal`, `Documentation/CompactContacts.md` | measured slower: 13.10 ms against 10.84 ms with compact storage alone | absent | none | **leave**: measured loss |

## 7. GPU-resident multi-step loop and batched RL

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S7-1 | Asynchronous pipelined submission: `submitStep()` encodes and commits without waiting; `throttleChecked()` caps in-flight frames at two (the two frame-owned counter readback slots); retirement drains every queued frame on a failure and keeps the earliest error; host sync is lazy; stats readback is asynchronous. webgpu does the same: `run()` keeps up to four frames in flight over a two-frame ring of uniform buffers, and readbacks use pooled staging buffers. | avbd@I `GPU/GPUSolver.swift` 5479-5498 (`throttleChecked`), 5527-5555 (`submitStep`); commit `e9d93c3`. webgpu `src/sim.js` 597-607, 694-714, 789-825 | `e9d93c3`: 49k boxes 30 -> 3.0 ms per step (together with GPU-side color canonicalization) | absent: every run commits and waits (`FPGSResidentSolver.swift` 112-113, 222-223; `FPGSMetalSolver.swift` 1965-1967, 2089-2090); `Documentation/PythonAPI.md` lists async stepping as left out | Resident | **must**: removes a CPU wait per step from every training loop |
| S7-2 | A fully GPU-resident task: controls from an action buffer of T samples, observation and dense reward per world with one SIMD group cooperating on an 825-pixel coverage metric (threadgroup atomic bitmask, `simd_sum`), episode statistics on the GPU, the final observation captured before reset, auto-reset with a per-world xorshift RNG writing the reset buffers and the reset mask, and an atomic error flag for non-finite actions. The whole rollout (`controlSteps x decimation` substeps) is one `resident.run(..., afterStepInterval:)`. | avbd@I `Development/Sources/RL/Shaders/fpgs_panda_task.metal`, `Development/Sources/RL/FPGSPandaPushTTask.swift` (`run(actions:controlSteps:)` 213-260); commits `fa94adf`, `5ee88f7` | `5ee88f7`: parity of observations and rewards across 1, 3, 17 and 33 worlds; no throughput claim | partial: the hooks are present (`FPGSResidentSolver.run` with `resetMask` and `afterStepInterval`); the task layer is absent by design (`PythonAPI.md`: observations in MLX, "the core's GPU callbacks could fuse them into the step later") | Resident | **worth**: the reference for the fused-callback path and for GPU auto-reset with RNG |
| S7-3 | Baked joint targets played back on the GPU: the target trajectory sits in a device buffer and is sampled per substep at the midpoint time, with held or interpolated targets and the integral correction; the host writes nothing per step. | webgpu `src/sim.js` 212, 627-641 (`writeParams`, slots 14-16); prepare kernel in `src/wgsl.js` | no measurement found | partial: targets are parsed (`SteelSceneIO/SceneDocument.swift` 31-60), but a host controller writes `targetPos` each step (`Documentation/SceneToModel.md` 191-193) | Resident / Viewer | **worth**: keeps baked-target demos resident |

## 8. Metal-specific engineering

None of the three code bases uses binary archives, precompiled metallibs, heaps, residency sets or
Metal 4. All of them compile shaders from source at run time. Nothing there was lost; the shader
location limit in `Documentation/PythonAPI.md` ("Limits", item 6) is the reason to add a precompiled
library later.

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S8-1 | Pipelines cached per device and keyed by generated source, so later simulators with the same specialization reuse them, plus asynchronous parallel compilation (`Sim.create` uses `createComputePipelineAsync`). | webgpu `src/sim.js` 12, 77-82, 534-595 | no measurement found | absent: every `FPGSMetalSolver` init compiles its library from source synchronously (`FPGSMetalSolver.swift` 1008-1036, `FPGSLinkedFlow.swift` 98-124, `FPGSDeviceContactPreparation.swift` 34-39); capacity growth rebuilds the solver and compiles again (`DemoRunner.swift` 239; avbd@I `AVBDApp/SimulationModel.swift` about 765-778) | Resident | **worth**: a static cache keyed by (device, source, options) and `makeLibrary(source:options:completionHandler:)` |
| S8-2 | Compile-time Swift/Metal ABI checks: `static_assert(sizeof(JointGPU) == <Swift stride>)` and flag-value asserts appended to the shader source, so a stale shader bundle fails at load time. | avbd@I `GPU/GPUSolver.swift` 2296-2302 | no measurement found | absent: the `Params` struct is mirrored by hand (`FPGSMetalSolver.swift` 210 onward) and `ws/parity` just added fields to it (lines 252-256) | Resident | **worth**: cheap, catches silent layout drift |
| S8-3 | Safe-math switch: `AVBD_SAFE_MATH` compiles the library with `mathMode = .safe` for debugging. | avbd@I `GPU/GPUSolver.swift` 2305-2311 | `9a83353` fixed a fast-math `isinf` bug, which shows why the switch is useful | absent: fast math is hard-coded (`FPGSMetalSolver.swift` 1030-1035) | Resident | **worth** |
| S8-4 | Per-frame dispatch accounting (`dispatchesLastFrame`, `dispatchNamesLastFrame`) next to the timestamp profile. | avbd@I `GPU/GPUSolver.swift` 3924, 3979, 7566; commit `87e4140` | used to find 1517 dispatches/frame (S4-2) | absent (`FPGSStageSampler` measures time, not counts) | Resident | **worth** |

## 9. Tooling worth keeping

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S9-1 | Scene and manipulation gate that runs every case even after a failure and rejects incomplete horizons: 25 hard-contact fixtures at 120/240 Hz in both GPU modes, a 20-second pendulum, rotor scenes (chainmail, bridge, Gaudi), conveyor in both directions, grasp at 120/240 Hz with 12/16 iterations. Also the fixture file and its generator. | avbd@I `Tools/run_fpgs_scene_gate.py`, `Tools/Fixtures/fpgs-hard-contact.json`, `Tools/fpgs_hard_fixtures.py`, `Tools/tests/test_run_fpgs_scene_gate.py`; `make test-fpgs-scenes` | no measurement found (a physics gate) | absent. `Tests/SteelMetalTests/FPGSHardContactTests.swift` 93-96 loads `Tools/Fixtures/fpgs-hard-contact.json`, which does not exist here. Four of the gate's six selectors are quarantined (they need a contact producer); the grasp case is present. | Collision (re-enable), Conformance | **must**: copy the fixture now, restore the gate once SteelCollision lands |
| S9-2 | Production H1 throughput benchmark and an A/B runner for two revisions: physics-only H1 plant at 256 to 4096 worlds (dt 0.005, decimation 4); the runner alternates revision order, rotates world counts and compares SHA256 hashes of the final state. | avbd@I `Development/Tests/AVBDTests/FPGSPolicyThroughputTests.swift` (`testIsaacH1BatchedPhysicsThroughput`, `testIsaacH1SerialBeforeAfterThroughput`), `Tools/run_fpgs_policy_comparison.py`; CLI `fpgs-h1`, `fpgs-smoke` in `Development/Sources/avbd/main.swift`; commits `2d65759`, `746a68f`, `c7809cc` | `2d65759`, M5: 46.7k / 104.3k / 113.0k control transitions/s at 256 / 1024 / 4096 envs (417-452k physics steps/s), above MuJoCo CPU (73-75k) and Genesis Metal (16-70k); `c7809cc`: 1.2M world-steps/s for a 12-DOF biped at 1024 worlds | absent: `python/bench.py` and `steel-demo --worlds` measure synthetic chains and demos only | Resident (with a Newton-exported H1) | **must**: the only production-shaped throughput baseline, with numbers to hold |
| S9-3 | Contact benchmark: analytic tableware scenes in a bin, and quality measures independent of the method (exact signed-distance overlap, shared volume, floating clearance, escaped items) computed with a bounding-sphere tree that gives bitwise the per-sample answer. | avbd@I `Development/Sources/ContactBenchmark/` (`ContactMeasure.swift`, `BenchmarkScenes.swift`), `Documentation/ContactBenchmark.md`; commits `bf224a0`..`deba929` | one 120 Hz run measures in 2-5 s instead of 25-250 s | absent | Collision | **worth**: a qualification harness for SteelCollision |
| S9-4 | Architecture verifier and package-consumer checks: both manifests are evaluated in isolated caches; the root must have zero dependencies, resources belong to the right targets, reverse imports are rejected. | avbd@I `Tools/verify_architecture.py` (+ `Tools/tests/test_verify_architecture.py`), `IntegrationTests/PackageConsumer`, `Documentation/GPUSimPackaging.md` | no measurement found | absent; PLAN.md states the same layering rule ("nothing in it imports the renderer") without a check | Viewer (it adds the nested package) | **worth** |
| S9-5 | CI on `macos-26` with path filters, running CPU tests (no GPU in CI). | avbd@I `.github/workflows/cables.yml` | no measurement found | absent (no `.github/`) | none (repository setup) | **worth** |
| S9-6 | Convex asset cooker (hulls, decomposition, seed order, incremental hull) with tests, and the browser port's proxy rework tool. | avbd@I `Tools/cook_convex_asset.py`, `Tools/tests/test_cook_convex_asset.py`, `test_cook_convex_seed_order.py`, `test_incremental_hull.py`; webgpu `tools/proxies.py` | no measurement found | absent (`SteelCore/Scenes/ConvexAssets.swift` loads cooked assets) | Collision | **worth** only if steel-metal cooks its own hulls; Newton-exported scenes already carry hulls |
| S9-7 | The browser port's reference scripts against Newton: `ref_all.py` (COM positions from Newton Steel per frame), `ref_check.py` and `check_traj.py` (Newton's own example checks run on a port trajectory), `ref_contacts.py`, `kin_check.py`, and probes `probe.js` (determinism, timing, popping), `abuse.js` (scripted violent mouse drags), `grasp.js`, `jitter.js`, `targets.js`, `import_check.js`, `builder_check.js`. | webgpu `debug/` | no measurement found | absent. The whole folder is **gitignored** (`.gitignore` line 5) and exists only in one working tree. | Conformance, Viewer | **must** preserve now (copy into a tracked location, here or in steel-webgpu); then port `check_traj.py` and `abuse.js`-style drag stress |
| S9-8 | Feature scenes built as Newton models and exported (576 lines), the hero-montage and tabletop exporters, and `hand_stairs.py`, which serves a controller and bakes the targets it sent into the scene. | webgpu `tools/scenes.py`, `tools/export_montage.py`, `tools/export_tabletop.py`, `tools/hand_stairs.py`, `apps/viewer/scripts/drive.ts` | no measurement found | partial: `Conformance/scene_export.py` adapts `tools/newton_export.py`; `Conformance/golden_scenes.py` defines 9 small scenes | Conformance | **worth**: widens golden coverage at no new cost |

## 10. steel-webgpu beyond Newton parity and the Metal code

| ID | What | Where | Evidence | steel-metal status | Workstream | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| S10-1 | A working port of the Steel options that steel-metal rejects: Nesterov momentum on the colored contact sweep with O'Donoghue-Candes restart; the coupled friction modes (`bisection`, `bisection_desaxce`, `coulomb_newton`) on the 3x3 Delassus block with singular-block handling; torsional/rolling friction cones (More-Sorensen trust region, accelerated projected gradient for the pyramid); contact compliance; mimic rows; ball and revolute loop closures; fused velocity limits; `row_schedule`; per-body angular damping, speed and depenetration caps; restitution. | webgpu `src/wgsl.js` 2565-2860 (friction), 3492-3510 (Nesterov), 2482 and 3320 (mimics and loop closures); `src/sim.js` 157-172, 375-389, 402-430 | no measurement found | absent: rejected as solver gaps in `Documentation/SceneToModel.md` 89-91, 127, 159, 184, 205-225 and `SteelScene/SolverOptionsMapping.swift` 107-182 | Friction/Conformance | **worth**: debugged reference implementations of Newton's semantics, with the edge cases already found |
| S10-2 | Mouse spring on the GPU: a damped point spring applied as the impulse that gives the grab point exactly the spring's velocity change (point effective mass, so light bodies grabbed far from their COM stay stable); `mouse_drag` policy (free bodies and undriven articulations by default, `"all"` adds driven ones). avbd@I's app adds gain bounds from the actual body mass, `k <= 0.2 m / dt^2` and `c <= 0.5 m / dt`, re-evaluated every substep. | webgpu `src/wgsl.js` 2514-2540, `src/sim.js` 175-180, commit `95bec3b`, `src/three/dragPull.ts`; avbd@I `Development/Sources/AVBDApp/SimulationModel.swift` about 733-751 | no measurement found (`95bec3b`; the comment in `SimulationModel.swift` notes that light bodies launch on grab without the bounds) | partial: `FPGSCPUSolver.applyPointSpring` (`FPGSCPUSolver.swift` 558) is CPU-only and needs a host round trip per substep; `mouse_drag` is parsed (`SteelSceneIO/SceneRendering.swift` 21, 48) | Viewer | **must**: interactive dragging is a stated viewer feature, and the stable formulation already exists |
| S10-3 | Sleeping by islands, on the GPU: parallel union-find over contacts (roots hook to the smaller root with `atomicMin`, then path compression) covering free bodies and articulations, with veto flags (moving, driven, picked, loop or mimic owner, too young). | webgpu `src/wgsl.js` 1371-1458; `src/artwgsl.js` 40; `src/sim.js` 371-372 | no measurement found | partial: `FPGSSleep.swift` puts to sleep only single free bodies, decided on the host | Friction/Conformance (`enable_sleeping`) | **worth** |
| S10-4 | Runtime control API whose values are held until changed: joint target position and velocity, joint force, body wrench at the COM, body pose and body twist (for kinematic bodies). | webgpu `src/sim.js` 716-787 | no measurement found | partial: the C ABI exposes target position, target velocity and joint torque (`steel.h` 152-157); there is no body wrench, pose or twist input | Resident (Python API) | **worth**: manipulation tasks need external wrenches and kinematic bodies |
| S10-5 | Frame pacing for an interactive viewer. webgpu's `FramePacer`: wall-clock fixed rate, at most 2 frames per tick, at most `maxInFlight` frames on the GPU, resynchronizes after a 100 ms stall. avbd's `FrameStepScheduler`: at most 4 catch-up steps, half a 60 Hz frame reserved for rendering, cost taken from completed GPU time rather than enqueue time. | webgpu `src/three/framePacer.ts`; avbd@I `Development/Sources/AVBDApp/FrameStepScheduler.swift`, `FramePerformanceCounter.swift` | no measurement found | absent | Viewer | **worth** |
| S10-6 | Importers (URDF, MJCF, USDA, STL, OBJ) and a `SceneBuilder` with `convexHull`, checked against Newton's importer output. | webgpu `src/loaders.js`, `src/builder.js`; `debug/import_check.js`, `debug/builder_check.js` | no measurement found | absent | none | **leave** for now: Newton is the importer; revisit if Python users need scenes without Newton |
| S10-7 | WGSL-specific performance techniques: hull support points computed across a subgroup, inclusive scans specialized for 32-lane subgroups (`SG32`) with a Hillis-Steele fallback, a single-workgroup prepare of up to 1024 threads, values made provably uniform for barriers. | webgpu `src/wgsl.js` 311, 1045, 1275-1295; `src/sim.js` 466-474 | no measurement found | n/a: the Metal kernels already use SIMD-group operations | none | **leave**: WebGPU portability workarounds |

## Verified present

Checked and found carried over (the file in steel-metal, with the avbd@I commit and its measurement):

- Serial sweep with one SIMD group per world in bounded threadgroup memory; colored sweep with
  device-resident state (`130a329`), bucketed waves (`e107b78`) and the exact serial overflow bucket
  (`fpgs_order_overflow`): `FPGSMetalSolver.swift`, `Shaders/fpgs.metal`.
- Row-width and feature specialization by generated `#define`s (`FPGS_BLOCK_DOFS`, `FPGS_MAX_ROWS`,
  `FPGS_HAS_*`; `46d607f`), function constants (`FPGSMetalSolver.swift` 531-568,
  `FPGSLinkedFlow.swift` 106), fast math (`FPGSMetalSolver.swift` 1030-1035), unrolled fixed SIMD
  chunks (`cd669b8`), packed and cooperative patch mappings (`ce4a3c3`), coupled-friction hot path
  (`ea6d94e`).
- Register-resident colored pair units, `fpgs_gs_solve_contact_pairs` (`c569d1d`: Jenga 0.99 ->
  0.35 ms per substep, Medium Box 5.3 -> 1.5 ms), extended to linked worlds up to 16 coordinates
  (`f870a75`).
- Sparse colored contact tails batched into one launch (`d29c627`: Wrecking Ball 44.43 -> 41.68
  ms); velocity propagation skipped for unchanged tangent impulses (`0bd8a02`: about 3.6 percent).
- Resident colored frames with device preparation and device coloring, persistent color slots and a
  full recolor every 120 substeps (`fc30d45`: Box preparation 7.8 -> 0.10 ms per substep, coloring
  4.4 -> 0.2 ms); pair-parallel preparation, heapsort and an epoch-tagged hash
  (`d4aa5ec`: Panda +15/+17 percent at 1024/4096 worlds); history prepared in active-pair space
  (`f5cda14`): `Shaders/fpgs_contact_prepare.metal`, `FPGSDeviceContactPreparation.swift`.
- Reuse of rank-aware closure factors across sweeps (`3ad5219`), kinetic factor caches
  (`d856685`), contact-tree direct solve (`FPGSContactTree.swift`), converged-world screening for
  sparse correction (`99bfc28`), GPU impact target reuse (`12c3007`).
- Zero-work dispatch skips, on-demand colored scratch, inactive-world skips (`5fb6903`, `e66768d`,
  `2999a32`, `2a1d429`).
- CPU oracle with flat row storage and a model-derived stride (`94c837c`: Jenga 16.2 -> 1.36 ms per
  step) and the velocity-aware speculative margin (same commit): `FPGSCPUSolver.swift`,
  `FPGSSolve.swift`.
- Resident loop: one command buffer per `run`, reset mask, `afterStepInterval` callbacks, device
  motion publication, per-world reset (`FPGSResidentSolver.swift`, `FPGSDeviceMotionPublication.swift`,
  `FPGSWorldReset.swift`); encoders ended before rejecting invalid contact buffers (`37c933f`).
- Stage timestamps with GPU-clock calibration (`FPGSStageSampler.swift`), `.gputrace` capture test
  (`FPGSPerformanceTests.swift` 153), and the GPU-load gate of `Tools/run_fpgs_perf.py` reimplemented
  in `Tests/SteelMetalTests/FPGSTestTiers.swift` 26-48. Throughput and latency tests:
  `FPGSPerformanceTests`, `FPGSDynamicsThroughputTests`, `FPGSModeBenchmarkTests`.
- Free-body sleeping (`FPGSSleep.swift`), capacity derived from the scene and grown on overflow
  (`SceneCompiler.swift` 345, `DemoRunner.swift` 229-239), 36 rigid demos and the `steel-demo` CLI
  with `--worlds` and `--submit`, the scene-folder loader, and the Newton exporter adapted in
  `Conformance/scene_export.py`.

## Ranked top 15

1. **S7-1** Asynchronous pipelined submission with a two-frame throttle and fail-closed retirement.
   avbd@I `GPU/GPUSolver.swift` 5479-5555 (`throttleChecked`, `submitStep`), `e9d93c3`. Resident.
2. **S6-8** Batched-world contact export with `(shape, world)` identities. avbd@I
   `GPU/RigidContactExport.swift`, `Shaders/35_contact_export.metal`, `89f69fc`. Collision.
3. **S3-1 + S6-4** Deterministic contact order: webgpu canonical sort (`src/wgsl.js` 3895 onward) and
   avbd's bitwise-equal parallel rank sorts (`bp_rank_cells`, `adj_rank`, `87e4140`). Collision.
4. **S6-2** Counted convex-query recovery ladder, ported with avbd@main's `5fedabd` fix.
   Collision.
5. **S6-1** Gauss-map edge pruning in the complete SAT (`6eb19d8`). Collision.
6. **S6-10** Captured narrow-phase regression fixtures (`Tests/PhysicsAVBDTests/*Fixtures*`).
   Collision.
7. **S6-9** CPU contact producer with time-of-impact-limited stepping
   (`CPU/RigidContactCPUProducer.swift` 122). Collision; it restores the quarantined tests.
8. **S9-7** Preserve webgpu `debug/` (gitignored, one copy only): the Newton reference scripts and
   probes. Conformance and Viewer.
9. **S9-1** Hard-contact fixture (`Tools/Fixtures/fpgs-hard-contact.json`, which
   `FPGSHardContactTests.swift` 96 already expects) and the scene gate `Tools/run_fpgs_scene_gate.py`.
10. **S9-2** H1 production throughput benchmark (113.0k control transitions/s at 4096 worlds) and
    the A/B runner `Tools/run_fpgs_policy_comparison.py`. Resident.
11. **S6-3** Compound hierarchy broad phase (`21_hierarchy_broadphase.metal`, `efe2640`: 8-16x on
    the hierarchy stage). Collision.
12. **S10-2** Mouse spring on Metal with point effective mass and mass-relative gain bounds
    (webgpu `src/wgsl.js` 2514; avbd@I `AVBDApp/SimulationModel.swift` about 733). Viewer.
13. **S8-1** Pipeline cache keyed by source, and asynchronous compilation (webgpu `src/sim.js`
    12, 534-595). Resident.
14. **S1-2** Seeded per-world domain randomization at model build
    (`Development/Sources/Robotics/ArticulationDomainRandomization.swift`). Resident.
15. **S7-2** GPU-resident task with on-GPU reward, final observation and RNG auto-reset
    (`Development/Sources/RL/Shaders/fpgs_panda_task.metal`). Resident.

Next in line: S6-6 (compact contacts, avbd@main only), S8-2 (ABI static asserts), S7-3 (baked
targets on the GPU), S10-1 (Steel options reference), S10-3 (GPU sleep islands).

## Not examined

- The AVBD solver proper (`40_solver.metal` beyond the cited kernels), cloth, soft bodies,
  Planar-DAT (`25_cloth.metal`, `27_planar_dat.metal`), cables and `Examples/`: AVBD-only physics
  with no FPGS counterpart.
- `Sources/GPUSimRenderer`, the `metal-sim-renderer` repository and
  `codex/fix-clear-glass-reconstruction`: renderer, out of scope.
- The learning side of `Development/` (`MLXRL`, PPO, world models, policy bundles, `checkpoints/`,
  `Robots/`, the task reward code other than the Panda kernel) and
  `Research/FRONTIER_RL_FINDINGS.md`, beyond its headings.
- The code of `claude/gpu-reduced-block` and `reduced-lab`: only the commit messages were read.
- `GPUSolver.swift` (459 KB) was read only around the cited symbols; other AVBD collision
  kernels may hold further specializations.
- steel-webgpu: `apps/viewer/src`, the React bindings, `examples/`, the exported `assets/` scenes,
  and the experimental kernel variants and patches in `debug/` (`wgsl_*.js`, `*.patch`), whose
  headers only were read.
- The in-flight `ws/*` branches: only `ws/viewer` has commits beyond `ws/core` (controllers);
  nothing they will add was assumed.
- Nothing was built, run or re-measured. Every number is quoted from a commit message or a document.
