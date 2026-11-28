# Collision

`SteelCollision` turns body poses into the solver's contact stream: broad phase, narrow phase and
export to the contact ABI that `SteelCore` defines (`RigidContactStream`,
`RigidContactMetalProducer`). It has a CPU producer, `RigidContactCPUProducer`, which is the
oracle, and a Metal producer, `RigidContactGPUProducer`, which keeps everything on the GPU and plugs
into the resident loop (`SteelResidentSolver`) without a host round trip.

Both were ported from avbd-metal (`codex/steel-ordered-colored-solve` at `2f70381`, plus the
collision fixes that only exist on avbd `main`, listed below), where the same code lived inside the
AVBD solver as `GPUSolver` and `RigidContactCPUProducer`. The AVBD constraint solve, its warm-start
state, and the cloth, soft-body, particle and cable paths were removed.

## 1. Where collision lives: its own target

Options: (a) inside `SteelMetal`, (b) its own target in this package, (c) its own package.
**Decision: (b), the `SteelCollision` target and library product, depending on `SteelCore` only.**

What the code says:

- **The contact ABI is already a separate seam.** Producer and solver meet only through types in
  `SteelCore` (`RigidContactRecord`, `RigidContactMaterial`, `RigidContactStream`,
  `RigidContactMetalStorage/Stream/Batch`, `RigidContactMetalProducer`,
  `RigidBodyMetalMotionTarget`, `BodyPoseStream`). Neither side imports the other: the solver
  consumes a protocol, the producer publishes buffers. Putting collision inside `SteelMetal` (a)
  would erase a boundary that already works and couple two independently evolving GPU code bases
  (about 4,000 lines of collision Metal against the solver's own shaders) in one target.
- **Everything the ABI carries is versioned in one repository.** The batch header
  (kept/demanded/failure), the 8-slot pair layout, the (shape, world) identities and the feature
  ids for warm starting are consumed by `steel_contact_prepare.metal`. A separate package (c) would
  have to put these types in a third package or duplicate them, and every ABI change would become
  a two-repository release. Nothing outside this package consumes contacts today: the renderer
  (`metal-sim-renderer`) does not, the Newton exporter does not, and `mlx-robotics` will reach
  collision through the Python package.
- **Build time and isolation.** The Swift side compiles in seconds; the shaders compile at run
  time, so a separate package buys no build-time saving. A separate target already gives
  isolated tests (`SteelCollisionTests` depends on `SteelCore` and `SteelCollision` only, not on
  the solver) and keeps `SteelMetal` buildable without collision.
- **The Python wheel ships one dylib.** `libSteelC` links targets statically; adding
  `SteelCollision` to `SteelC`'s dependencies is one line. A separate package would add a second
  dependency resolution for the wheel build and nothing else. (The shader-bundle location problem
  of `PythonAPI.md`, limit 6, applies to `SteelCollision`'s `Shaders` the same way it applies to
  `SteelMetal`'s.)

A package of its own becomes worth it only when a second consumer outside this repository wants
contacts (for example a different solver), and then `SteelCore`'s contact types would move with it.

## 2. Architecture

```
SteelCore      RigidContactRecord/Material/Stream, RigidContactMetal*, BodyPoseStream, PhysicsScene
   ^
SteelCollision
  CollisionFiltering.swift      RigidContactShapeIdentity, RigidCollisionFilter, CollisionPairPolicy,
                                ContactExportLayout (shared by both producers)
  CPU/                          RigidContactCPUProducer (sweep-and-prune), AnalyticNarrowPhase
                                (box/sphere/capsule/torus), ConvexNarrowPhase (MPR/GJK, sampled
                                manifold), CPUCollisionGeometry
  Geometry/                     ConvexGPUUpload (hull dedup, recentring, polygon faces and edges),
                                ConvexHullTopology (inline point clouds to triangles),
                                BroadphaseHierarchy (compound-body BVH proxies)
  Metal/                        RigidContactGPUProducer, CollisionShaderLibrary, CollisionGPUTypes
  Shaders/                      12 files in assembly order, see Shaders/README.md
   ^
SteelMetal (consumer, unchanged)   SteelDemos (wires the producers into the demo runner)
```

One Metal detection (`RigidContactGPUProducer.encodeDetection`) is: clear; grid count, scan,
scatter, rank-sort cells, count pairs, scan, emit pairs, finalize; (compound scenes) expand proxy
pairs through the body-local BVHs; `np_collide_analytic` and, if a hull pair is possible,
`np_collide_convex`, one thread per pair writing one `ContactManifold` slot; export header and
records. All dispatches after the grid are indirect, sized by the GPU-written pair count.

Bodies live in four float4 buffers (position with a dynamic flag in `w`, rotation, linear and
angular velocity) that `prepareRigidMotionTarget()` hands to the solver's motion publication.
The producer keeps no temporal state: a detection is a function of the published poses and
velocities only (no warm starts, no persistent manifolds, no stick anchors). The solver owns all
contact history and matches contacts by feature id.

## 3. Shapes and pairs

Shapes: box, sphere, capsule (`size.x` cylinder length along local z, `size.y` radius), torus
(`size.x` major, `size.y` minor radius, axis z), convex hull (inline vertices on a collider, or a
cooked `ConvexHullAsset`). Raw convex shapes use 32-bit support indices and imported source-face topology. The encoded asset format accepts up to 256 vertices and 64 per face. Compound bodies
(several colliders per body, including CoACD `ConvexCompoundAsset` parts through
`addConvexCompound`) and offset/rotated colliders are supported on both producers. An infinite plane uses the collider’s local origin and +Z outward normal. Hull, compound and offset colliders that share a
body and a collision domain go through the broad-phase hierarchy.

| Pair | CPU (oracle) | Metal | Batched worlds | Notes |
| --- | --- | --- | --- | --- |
| box-box | SAT, face clipping, edge-edge | same algorithm | yes | Metal also keeps corners within the query band and breaks SAT ties by separating speed (coplanar seams); CPU and Metal clip against the pair band |
| sphere-sphere, sphere-box | closed form | same | yes | |
| capsule-sphere, capsule-capsule | segment closest points | same | yes | |
| capsule-box | 3 seeds of alternating projection, coherent face fan | same | yes | |
| torus-sphere | closed form | same | yes | |
| torus-box, torus-torus | 8 spine seeds, projection | 32 spine samples, refined, coherent patch | yes | different sampling; same normal and deepest depth |
| torus-capsule | 32 spine samples, no refinement | 32 samples, refined | yes | CPU depth is coarse (ProducerParityTests tolerates it) |
| hull-hull, hull-box | MPR/GJK, sampled manifold (<= 5) | oriented-bounds rejection, MPR, GJK, recovery ladder, polyhedral clipping (<= 8), edge enrichment | yes | |
| hull-sphere, hull-capsule | MPR/GJK, sampled manifold | MPR/GJK, recovery ladder with certified smooth witness | yes | |
| hull-torus | rejected | rejected | - | a torus has no support map (as in avbd-metal). Checked against the filters and export worlds when `configureRigidContactExport` runs (or before the first detection), so batched worlds may hold a hull and a torus that never meet |

Cylinders, cones, ellipsoids and bounded rectangular planes use the convex support-map path.
Heightfields require a separately authored approximation.

### Triangle mesh distance fields

`MeshSDF(mesh:resolution:padding:)` cooks a local-space distance grid and stable surface samples
from an indexed triangle mesh. Use `SceneCollider(body:meshSDF:friction:…)` to attach the cooked
mesh at the authored local pose. Reuse the same asset for repeated shapes. Replicated worlds
share the immutable grid and surface buffers. `SceneDescription.Geometry.meshSDF` works with
both Metal solver modes. The shape pose refers to the original mesh origin.

The serial and colored Metal collision stages call the same SteelCollision mesh SDF query before
constraint preparation. A SIMD group evaluates one broad-phase pair, skipping blocks of surface
samples outside the query domain. Each lane keeps a bounded set of contact clusters. The group
merges only those candidates, so dense overlaps do not serialize every hit. For two meshes it
samples both surfaces. For opposing walls in a fitted mesh pair, it retains candidates at
the boundary of each contact patch and reduces their normal forces and moments to eight
witnesses. Each point keeps its measured separation. A constant-section shaft that spans a
socket supplies its own lateral distance field, so the socket lip cannot block axial motion.
For a free rigid body between fixed opposing walls, the colored solver balances the
retained normal impulses using their lever arms. It redistributes sliding, rolling and spin
impulses across the loaded witnesses when the normal loads change. Each witness then carries
friction within its material limit, and the same impulses update the body and its warm-start
cache. Friction patches and coupled contact modes use their respective solver rows.
Planes use exact support over the original mesh vertices. After integration the colored solver
rechecks the supported pose. When a single articulated link presses a free mesh onto a plane,
it also checks the free mesh against that link’s contacting distance fields and boxes.
The correction uses the free body’s mass, inertia and witness lever arms to preserve plane
support while recovering an overlap beyond one field voxel. Velocities and contact impulses
come from the velocity solve. A second fixed support or multiple pressing links disable this
two-surface correction.

Boxes, spheres, capsules and tori have analytic distance queries. Convex hulls and other
curved primitives supply surface samples to the mesh field. Each retained witness carries
its own normal and stable feature so a concave pair can push in opposing directions.

Resolution controls the longest unpadded grid axis. Choose a voxel size finer than the clearance
you need to resolve and enough padding for the contact search distance. Trilinear sampling and
finite surface sampling approximate contact at sharp features. Closed oriented meshes use the closest-feature
pseudonormal to determine the sign at grid nodes. Open or nonmanifold surfaces use generalized
winding number, where the meaning of the interior depends on the mesh.

## 4. The contact ABI

Unchanged from `SteelCore` (`RigidContactStream.swift`, `RigidContactMetalStream.swift`):

- `RigidContactRecord`, 64 bytes: `(shapeA, shapeB, world, feature)`, witness A and B with a
  thickness each (body-local for dynamic owners, replica-local world points for static owners),
  world normal A to B, combined dynamic friction.
- `RigidContactMaterial`, 8 bytes: combined restitution, combined static friction.
- Device storage: `pairCapacity x 8` record and material slots, per-pair contact count, shape
  pair, features and world; a four-word header `[kept pairs, demanded pairs, failure bits, 0]`.
- Host streams are sorted by `(world, shapeA, shapeB, feature)`; device streams are in pair order.

What travels with each contact:

| Field | Carried | How |
| --- | --- | --- |
| Shape local transform | yes | Witnesses are relative to the owning body, so offsets and rotations are already applied |
| Friction (static and dynamic) | yes | Per collider, combined by `SimSettings.frictionCombineMode` |
| Restitution | yes | Per collider, combined by `restitutionCombineMode` |
| Feature id | yes | Stable within a pair: box face/clip vertex and edge ids, capsule seed, torus spine sample, a 24-bit hash of the hull feature pair |
| World | yes | From the export identities |
| Per-shape contact gap | used during detection | The two collider gaps add. A search gap preserves physical separation. Each collider’s separate surface margin offsets its force witness along the normal. Serial pipeline and native colored support live signed values for both distances. |
| Torsional / rolling friction | no | Not in the ABI |

Set `SceneCollider.contactGap` to the shape’s generation distance. Each endpoint with an
unspecified gap contributes half of `SimSettings.collisionMargin`. The broad phase covers
the largest possible pair and the narrow phase checks the actual pair at its witnesses.

## 5. Capacities and overflow

- **Pairs.** `pairCapacity = max(4096, enabledColliders x maxPairsPerBody)` (default 16 per
  collider; the demo runner uses 48). The broad phase counts demand before clipping. Host APIs
  throw `pairCapacity(required:capacity:)`; on the resident path the header carries
  `demanded > kept` and the solver's preparation rejects the batch (fail closed, never a silent
  subset).
- **Contacts per pair.** At most 8 (`MAX_CONTACTS`); the narrow phase reduces to that.
- **Per world.** `lastWorldPairDemand` reports the contact pairs each world produced.
  `worldPairCapacity` (optional) sets header failure bit 4 when a world exceeds it, which a
  consumer treats as a failed batch; host APIs throw `worldPairCapacity(world:demand:capacity:)`.
  With per-world isolation (`rigidContactWorldFailures(worlds:)`, which the resident loop turns
  on) the world is flagged in a per-world failure buffer instead and the header stays clean (see
  section 6). The CPU producer reports `lastWorldContactDemand`.
- **Host stream capacity.** `RigidContactStream.append` keeps leading contacts and counts the
  rest in `candidateCount`.
- **Geometry failures.** A hull query with no certified witness sets header bit 1 (host APIs throw
  `convexQueryFailure` naming the two colliders; the first failing pair is recorded).
- **Hierarchy.** At most 16 colliders per proxy (one byte per leaf pair); a traversal stack
  overflow is reported as pair overflow.

## 6. Batched worlds

W worlds share one producer and one dispatch. Bodies of all worlds sit in one collision scene;
`configureRigidContactExport(shapes:worldOrigins:)` maps every collider to the solver's
`(shape, world)`; world `-1` marks static geometry shared by all worlds (one ground for all).
Worlds are a pair filter (Newton's rule: two colliders meet if either is shared or both are in
the same world), and part of the spatial-hash key, so worlds may overlap in space and each world
only hashes against itself. Shared colliders are tested against every world through the global
list. A cross-world pair cannot be produced; the export still checks and fails the batch (bit 2)
if the identities say otherwise. Static witnesses are moved into each world's local frame by its
origin.

The resident loop consumes this directly: `SteelResidentSolver(model:..., producer:
RigidContactGPUProducer, bodyTargets:, worldOrigins:)` publishes all worlds' poses into the
producer's buffers, encodes detection and the solve into one command buffer per rollout and never
reads contacts on the host (`SteelDeviceContactPreparationTests.testCollisionAndSolveShareOneCommand`,
`testResidentSubsetResetPreservesOtherWorlds`). Per substep:

1. motion publication (solver poses and velocities into the producer's body buffers);
2. `setRigidContactTimeStep(dt)` (once per run): the look-ahead is the substep;
3. detection (`encodeRigidContacts`);
4. **per-world isolation** (`SteelResidentContactGuard`, `steel_resident.metal`): count each world's
   accepted pairs with exactly the preparation's acceptance rule, flag a world over
   `SteelCapacity.maxContactPairsPerWorld` or flagged in the producer's `worldFailures`, and zero
   that world's pair contact counts so the preparation skips them; record the bits and the peak
   demand per world for the run;
5. contact preparation (identities, warm starts) and the solve.

The failure policy reads the record: `strict` throws `SteelResidentError.contactsIncomplete`
naming the worlds, `isolate` flags them, `autoReset` resets them; `lastRunContactPairDemand`
reports every world's peak. The other worlds are bitwise what they are without the failure
(`SteelResidentProducerTests`). This needed no change to the preparation kernels: the guard runs
before them. Producer-wide failures (global pair capacity, geometry, cross-world pairs) still
fail the batch: they cannot be attributed to one world.

Branching, snapshots and restore work with a producer and replay bitwise: the producer is
stateless across queries (`ProducerStatelessnessTests.testDetectionDependsOnlyOnPublishedPoses`:
the same poses give the same exported bytes whatever was queried before), and the solver-side
identity history the preparation keeps (pair keys, feature slots, occupancy, reservations, the
high-water mark, and the warm starts and anchors indexed by identity) is copied with the world
(`SteelResidentWorldOps.carried`).

Shared statics: a scene replicated in place may share static geometry between worlds (world -1)
and disable the other copies; a disabled collider may repeat an identity. The demo runner does
this for statics no joint, spring or exclusion refers to, which keeps the broad phase from
testing one ground per world against every world.

## 7. Filtering

Applied identically by both producers (`CollisionPairPolicy`):

| Rule | Supported | Source |
| --- | --- | --- |
| Same body never collides | yes | always |
| Static-static never collides | yes | always |
| Collision groups, SteelCore rule | yes (default) | `SceneCollider.collisionGroup`, `collidesWithSharedGeometry`: 0 is shared, two different nonzero groups never meet |
| Collision groups, Newton rule (`test_group_pair`) | yes | `RigidCollisionFilter(groupRule: .newton(groups:))`: 0 meets nothing, positive meets itself and negatives, negative meets all but itself |
| Worlds (Newton `shape_world`, -1 global) | yes | export identities |
| Explicit shape-pair filters (Newton `shape_collision_filter_pairs`) | yes | `RigidCollisionFilter.excludedShapePairs`, also inside compound bodies |
| Parent-child exclusion (Newton `collision_filter_parent`) | yes | every `SceneJoint` with `collideConnected == false` excludes its body pair |
| Body-pair exclusions | yes | `PhysicsScene.collisionExclusions`, springs |
| Disabled colliders | yes | `collisionEnabled == false` |

What `SteelScene` (the Newton scene compiler) would pass through for a producer: one
`SceneCollider` per scene shape (it already builds the solver model per shape), its Newton
`group` as `RigidCollisionFilter.newton(groups:)` (not folded into body exclusions as the
built-in path does), each shape's `world` as the export identity of that collider (with world
origins zero), the scene's `filters` as `excludedShapePairs` (collider indices), and joints with
`collideConnected` matching Newton's parent filtering. Hull data is already in `SteelScene.hulls`.

## 8. Determinism

Bitwise repeatable by construction, not by a post-sort: hash cells are rank-sorted by item id
(`bp_rank_cells`, avbd's parallel replacement of the serial bucket sort, `87e4140`), pairs are
counted, scanned and emitted in producer order, each pair owns one manifold slot, and the narrow
phase emits contacts in a deterministic order per pair. Atomics only count (demand, statistics).
`CapacityAndDeterminismTests.testDetectionIsDeterministic` compares the raw records of repeated
detections and of two producers on a 150-body pile with hulls. steel-webgpu reaches the same
property with a canonical sort of contacts by (body pair, feature, point bits)
(`src/wgsl.js`, `csortWGSL`); here the order is fixed upstream, so no sort pass is needed. Host
streams are additionally sorted by `(world, shapeA, shapeB, feature)`.

## 9. Carried over from avbd-metal

| Item | Status |
| --- | --- |
| Batched-world export with (shape, world) identities (`RigidContactExport.swift`, `35_contact_export.metal`, `89f69fc`) | ported; worlds now also filter pairs and key the hash; per-world demand and capacity added |
| Deterministic contact order: parallel rank sort `bp_rank_cells` (`87e4140`) | ported (`adj_rank` is AVBD solver coloring, not collision) |
| Counted convex-query recovery ladder, `ConvexQueryStatistics` (`6eb19d8`) | ported, `lastConvexQueryStatistics` |
| Hull-sphere/capsule certified recovery, avbd `main` only (`5fedabd`) | ported (`npcSmoothPolyWitness`) |
| Gauss-map edge pruning in the complete separating-axis search (`6eb19d8`) | ported; pruning counts asserted on the captured pairs |
| Enlarged-MPR support-gap rejection (`289ceb8`) | ported |
| Captured narrow-phase regression fixtures | ported as JSON resources: fail-closed hull pairs, captured floor pairs, 408 seed-order cells (`CapturedNarrowPhaseTests`) |
| CPU contact producer with time-of-impact-limited refresh (`detect(poses:capacity:maximumTimeStep:)`) | ported |
| Compound hierarchy broad phase (`21_hierarchy_broadphase.metal`, `efe2640`) | ported; leaf-level shape-pair filters added |
| Hashed/global partition and cell size without double-counted reach (avbd `main` `e23331e`) | ported |
| Exact-cell filter instead of a per-thread visited-bucket list, `NP_MAX_POLY 8` (avbd `main` `aa9dc4f`) | ported |
| Velocity-dependent face/edge preference, CPU and GPU (avbd `main` `aa9dc4f`, `fadc9a8`) | ported (the CPU proxies now carry velocities, so CPU and Metal choose alike) |
| Coplanar-seam SAT tie break, coherent capsule-box and torus-box patches (`8a4e4fb`, `dcf4ecc`) | ported (these exist on the import branch only, not on avbd `main`) |
| Clip workspace sized from the largest hull face (32/64/128 for faces through 64 vertices, twice the face width for larger raw polygons) | ported (one translation unit, see section 10) |
| Compact contacts, avbd `main` only (`2fa6a39`, -11% GPU time, -60% contact storage) | partly: the producer's manifold is 320 bytes instead of 688 (no solver state). The exported ABI is still 8 fixed slots of 64 + 8 bytes per pair; the ABI change it would need is in section 11 |
| Contact-motion prediction from AVBD joint penalties (`predict_joint_contact_motion`) | not carried: it bounds motion from AVBD's own joint multipliers; the producer reads the published velocities instead |
| Newton body-pair contact reduction (steel-webgpu `wgsl.js` 1459-1505) | not carried; manifolds are reduced to 8 per collider pair |

## 10. Differences from avbd-metal

- **One narrow phase instead of three.** avbd-metal compiled a byte-frozen analytic kernel
  (`35_analytic_compat.metal`), an "enhanced" capsule-box overlay (`30_narrowphase.metal`) and an
  optimized convex library (`31_optimized_convex_narrowphase.metal`) as separate translation units
  to keep AVBD trajectories bitwise stable under fast-math code generation. Here there is one set
  of routines: the analytic paths of `30` (with the seam and coherent-patch fixes) and the convex
  path of `31` (bounds rejection, edge compaction, enlarged-support gap) in one library. AVBD's
  trajectories are not a reference here, so their codegen constraints were dropped.
- **No AVBD state.** Warm-start lookups (persistence map, previous manifolds, stick anchors),
  penalty and lambda initialisation, spinner surface shifts and joint motion prediction are gone.
  On avbd-metal's collision-only path these were inert (the map was never rebuilt), so contact
  geometry is unchanged.
- **Filtering.** Worlds filter pairs and key the hash; Newton's group rule and shape-pair filters
  are new; the CPU producer now honours `collideConnected` as the GPU always did (avbd's CPU
  producer excluded every jointed pair).
- **Particles** (`isParticle` bodies with negative radii, used by cloth and soft bodies) are
  treated as ordinary rigid colliders.
- **Body buffers** carry a dynamic flag in `position.w` instead of the mass.
- **Hull features** are exported as the 24-bit feature-pair hash itself (avbd stored it as a float
  and exported its bit pattern).

## 11. Solver-side and C-side changes

Done (workstream M):

1. **C/Python API collision.** `steel_model_add_shape` (sphere, box, capsule, torus, convex
   hull; local pose; friction, restitution, collision group) and `steel_model_filter_shape_pair`;
   `steel_sim_desc.contacts` picks the built-in narrow phase or the pipeline (automatically when
   the model needs it). `Sources/SteelC/Swift/Collision.swift` builds one `PhysicsScene` holding
   every world (one body per link, the shapes as colliders, parent links excluded, a shared static
   ground box), configures the export identities `(shape: model-wide shape index, world: w)`
   (ground `world: -1`), sets `model.contactBodyOfShape` to the shape's link and passes the
   producer to `SteelResidentSolver`. `SteelC` depends on `SteelCollision`.
2. **Per-world failure isolation.** The producer side: `RigidContactMetalProducer` gained
   `rigidContactWorldFailures(worlds:)` (default nil), the Metal producer writes a per-world
   failure buffer (`50_contact_export.metal`, `worldFailureMode`). The resident side: the contact
   guard of section 6, which isolates both the producer's flags and the solver's pair capacity
   without touching `steel_contact_prepare.metal`.
5. **Speculative time step.** `RigidContactMetalProducer.setRigidContactTimeStep(_:)` (default
   no-op); the resident loop calls it with the run's substep.

Open:

4. **Compact contacts** (avbd `main` `2fa6a39`): would need `RigidContactMetalStorage` to carry a
   compacted record heap with a per-pair `(first, count)` index instead of `pairCapacity x 8`
   fixed slots, and `steel_contact_prepare.metal` to read records through that index.
6. **Isolation inside the preparation** (optional, solve-path owner): the guard costs two
   dispatches over the producer's pair capacity and one over worlds per substep. The same could
   be done by `contact_world_scatter`/`contact_pairs_rank` if they took the per-world failure
   buffer and, instead of setting error bit 4 for a world over capacity, set a per-world bit and
   dropped that world's pairs (the scatter would need a second pass, as the guard does, because
   it learns a world's total only after the atomics). Not needed for correctness.
7. **Geometry failures per world**: a hull query without a certified witness still fails the
   batch; attributing it to a world needs the narrow phase to mark the manifold (a flag in
   `ContactManifold.header.w`) so the export can set that world's failure word.

## 12. Missing versus Newton's collision pipeline

Both Metal solve modes expose analytic cylinders, cones and ellipsoids, torsional and rolling
friction and per-contact forces. Ordinary convex face manifolds fit the eight slots per
narrow-phase pair. The optional body-pair reducer groups touching points by material, contact
normal and position. A custom `body_pair_cell_size` requires spatial body-pair reduction.
Heightfields are not supported: scene IO and the importers reject them, and
`reduce_heightfield_contacts` is accepted only at its default. Geometric contact matching is not
provided: `contact_matching` and its threshold and body-frame settings are accepted only at their
defaults (disabled, 0.0005, 0.995, false) and rejected otherwise. Warm starts and friction anchors
use the producer's contact identities.

For sampled convex face manifolds, the colored detector follows Newton’s feature-scale clipping
rule. It estimates each face width as projected area divided by its longest bounding-box extent
and merges clipped vertices within half the smaller input width, clamped to 10 µm–3.1623 mm.
A small overlap between wide faces can collapse to the deepest contact. A thin feature with the
same overlap can retain both sides. The separate deepest-contact test still applies when the
two projected face normals differ. If one sampled surface spans multiple planes while the other
lies on a verified supporting face, the detector projects the individual surface vertices onto
that face. A slightly warped resting hull therefore retains each penetrating corner at its own depth.

Enabling `speculative_contact_gap_max` admits a separated witness if its
normal closing velocity brings it into contact by the next collision query, up to the chosen
cap. See [the feature comparison](NewtonFeatureParity.md).

## 13. Tests

`SteelCollisionTests` (no solver dependency):

- `ProducerStatelessnessTests`: identical bytes for identical poses whatever came before; torus
  and hull validation by export worlds.

- `ProducerParityTests`: CPU and Metal on all 24 supported ordered shape pairs (normal, deepest
  depth, exact witnesses where the algorithms match), separated pairs, static partners, compound
  offset colliders, materials.
- `AnalyticContactTests`: sphere-plane depth and normal, box face/edge/vertex/edge-edge, capsule
  lying/standing/crossed, hull-hull face.
- `BatchedWorldTests`: four overlapping worlds equal four single-world runs on both producers,
  world origins, per-world capacity, identity validation.
- `CapacityAndDeterminismTests`: pair overflow and header, host stream overflow, determinism.
- `FilteringTests`: both group rules, shape-pair filters (also in compounds), joints, exclusions.
- `CapturedNarrowPhaseTests`, `ConvexNarrowPhaseTests`: avbd-metal's captured regressions and its
  CPU convex narrow-phase tests.

`SteelMetalTests.SteelResidentProducerTests` covers the resident path: snapshot/restore replay,
branch and one-world restore into other worlds, per-world isolation of the
solver's pair capacity and of the producer's `worldPairCapacity` under all three policies,
pipelined runs, and the look-ahead.
