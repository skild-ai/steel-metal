# From a scene folder to the solver model

> **Superseded in part.** This is the import-time analysis of how Newton's scene format maps onto
> Steel. The compiler now works on the native `SceneDescription` (Documentation/Assets.md); scene
> folders reach it through the Newton adapter (`SteelNewtonScene`, Documentation/Conformance.md,
> "The compiler"). Rows below marked "solver gap" for convex hulls, meshes, cylinders, several or
> offset shapes per body and non-z = 0 planes are now handled by SteelCollision's producer; the
> remaining gaps and their scene counts are the coverage table in Assets.md.

This maps every concept of the scene format (Documentation/SceneFormat.md, read by `SteelSceneIO`)
onto the solver in this repository, as it stands at import: `SteelModel`, `SteelArticulation`,
`SteelJoint`, `SteelBody`, `SteelLoopClosure`, `SteelOptions`, `SteelState` (Sources/PhysicsSteel) and the
backend-neutral `PhysicsScene` (Sources/SimCore/Scenes/Scene.swift) with its compiler
`SteelSceneCompiler`. It is the input to workstream E (compile a loaded scene into the solver model).

Each row says one of:

- **direct**: the value goes into the named field unchanged;
- **conversion**: it maps after the stated conversion;
- **solver gap**: the solver has no equivalent today;
- **format gap**: the solver has it, the format does not carry it (a default must be chosen).

## Which route to compile through

There are two ways in:

1. **Scene -> `SteelModel` directly** (`SteelArticulation` + `SteelJoint` + `SteelBody`, then patch the
   public per-dof and per-body arrays of the built `SteelModel`).
2. **Scene -> `PhysicsScene` -> `SteelSceneCompiler.compile`.**

Route 1 is recommended. The scene is already a Newton model: joints are in topological order,
grouped into articulations, with Newton's `X_p`/`X_c` frames and the same forward kinematics as
Steel (`X_wc = X_wp * X_p * J(q) * X_c^-1`, SteelCPUSolver.forwardKinematics). `PhysicsScene` speaks a
different joint language (anchors `rA`/`rB`, a child-local hinge axis, stiffness flags, one motor per
joint), rebuilds topology with its own spanning forest, derives mass from density unless both
`mass` and `diagonalInertia` are given, and only takes the first collider of each body. Going through
it would lose frames, per-dof data and Newton's articulation split, which the conformance tests
need. Route 2 remains useful for its helpers: `SteelBodyMap` (public init) for the scene-to-Steel
body order, and the closure and collision-exclusion logic as a reference.

`SteelModel(articulations:worlds:gravity:closures:)` replicates one template into `worlds` copies;
the scene is that template (one world).

## Global and timing

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `gravity` | `SteelModel.gravity` (`compile(gravity:)`) | direct | float64 -> Float. |
| `fps`, `substeps` | `dt` argument of `SteelCPUSolver.step` / `SteelMetalSolver.run(steps:dt:)` | conversion | `dt = 1 / fps / substeps`; one scene frame = `substeps` solver steps. Steel has no frame/substep split. |
| `iterations` | `SteelOptions.iterations` | direct | Use the top-level key (as sim.js). |
| `demo`, `info` | none | not needed | Metadata. |
| `joint_type_names`, `geo_type_names` | none | conversion | Already checked by the reader; Newton codes differ from Steel codes (below). |

## Bodies

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| body index | Steel body index | conversion | Steel stores bodies articulation by articulation, child == joint index within each. Keep a `SteelBodyMap(sceneBodyOfSteelBody:)`. |
| `mass` | `SteelBody.mass` / `SteelModel.bodyMass` | direct | |
| `com` | `SteelBody.com` / `bodyCom` | direct | Same convention: COM in the body origin frame. |
| `inertia` (3x3) | `SteelBody.inertia` / `bodyInertia` (`F3`, principal) | conversion | Steel stores only a diagonal in the body frame. Diagonal tensors map directly. A tensor with off-diagonal terms (27 of 42 scenes, often only rounding noise from rotated capsules) needs its eigen-decomposition and the body frame rotated onto the principal axes: then every `X_c` and `X_p` naming the body, its shapes' `xf`, `com` and `bodies.q` must be re-expressed in the rotated frame. Dropping the off-diagonals is a lossy shortcut, acceptable only below a stated tolerance. |
| `q` | `SteelModel.initialQ` (through the joints) | conversion | Steel state is generalized: body poses follow from `joints.q` by forward kinematics. `bodies.q` is redundant except to place free roots and to check FK. |
| `twist` of a free root | `SteelModel.initialQd[ds ..< ds+6]` | direct | Steel free-root qd is (COM linear velocity, angular velocity), world frame (SteelIntegrate reconstructs the COM with `v`), which is exactly the scene twist. (sim.js converts to the origin velocity because its port differs; Steel does not need that.) |
| `twist` of other bodies | none | not needed | Not used by sim.js either. |
| `kinematic` | none | solver gap | No prescribed-motion body. `SteelBody.mass = 0` gives a static participant, and `SteelKinematicRotation` (via `PhysicsScene.spinners`) gives constant rotation of a static collider about its body origin; a kinematic body with zero linear velocity spinning about its origin could map to that. General prescribed twists, and kinematic articulation links (sim.js: armature 1e9), are a gap. |
| `no_gravity` | `SteelBody.gravityScale` / `bodyGravityScale` | conversion | true -> 0, false -> 1. |
| `angular_damping` | `SteelModel.authoredAngularDamping` (one value for all bodies) and `SteelOptions.angularDamping` (free roots) | conversion / solver gap | Uniform values map (Steel default 0.05 equals the Steel free-root default). Different values per body are a gap. |
| `max_linear_velocity`, `max_angular_velocity` | none | solver gap | No per-body speed caps. |
| `max_depenetration_velocity` | `SteelOptions.maxDepenetrationVelocity` (global) | conversion / solver gap | One global cap only (Steel default 1.0 m/s; Steel default unbounded, so set it to `.infinity` when absent if Steel accepts that, else document the clamp). Per-body values are a gap. |
| `label` | none | not needed | Keep for diagnostics. |

## Joints

### Types

Newton and Steel number joint types differently:

| Newton (scene) | Steel `SteelJointType` | Kind |
| --- | --- | --- |
| 0 PRISMATIC | 0 `.prismatic` | direct |
| 1 REVOLUTE | 1 `.revolute` | direct |
| 2 BALL | 4 `.ball` | conversion (code) |
| 3 FIXED | 2 `.fixed` | conversion (code) |
| 4 FREE | 3 `.free` | conversion (code); only as an articulation root (SteelModel precondition) |
| 5 DISTANCE | none | solver gap (sim.js steps it as FREE: map to `.free` the same way, losing the distance limits) |
| 6 D6 | none | solver gap. A D6 with exactly one dof can be compiled as a revolute (angular) or prismatic (linear) joint on that axis; three unlimited, undriven angular dofs behave like a ball. Anything else (ragdoll, d6 scenes) has no equivalent. |
| 7 CABLE | none | solver gap (also rejected by sim.js) |

### Structure

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `articulation` >= 0, grouped | `SteelArticulation` | conversion | One `SteelArticulation` per scene articulation, joints in file order, `parent`/`child` renumbered to articulation-local body indices so that `child == joint index` (SteelModel precondition); scene order is already topological. |
| single-FREE-joint articulation | `SteelArticulation` with one `.free` joint | direct | A free rigid body. |
| FIXED or other joint with `parent == -1` | first joint of an articulation | direct | World-rooted tree. |
| `articulation == -1` (loop joint) BALL | `SteelLoopClosure(lockRotation: false)` | conversion | `bodyA` = Steel index of `parent` (-1 world), `rA` = `X_p.position`, `rB` = `X_c.position`; `armature`, `passiveDamping` from the joint's dofs (isotropic). |
| loop joint FIXED | `SteelLoopClosure(lockRotation: true)` | conversion | `restRotation` = relative orientation of the joint frames, `(R_p X_p.q)^-1 (R_c X_c.q)` at the initial pose. |
| loop joint REVOLUTE | none | solver gap / conversion | Steel closures cannot carry a hinge axis (`closureLimitation`). Two ball closures at the anchor and at anchor + axis * L leave exactly the hinge rotation (the compiler's paired-ball idea); limits and drives on it are lost. linkages uses one (pelican_bicycle's two loop joints are balls). |
| `articulation_start` | `SteelModel.articulationJointStart` | not needed | Rebuilt by SteelModel; ignore Newton's (it includes loop joints). |
| tree size | Metal limit | gap check | `SteelSceneCompiler.TreeBudget.metal`: 58 joint dofs plus a free root, 28 joints per articulation on Metal. A larger scene articulation must be rejected or split into closures. |

### Frames, axes and coordinates

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `X_p` | `SteelJoint.parentAnchor` / `jointXp` | direct | Same meaning (joint frame in the parent body frame). For a FREE root Steel forces `jointXp = identity` and keeps the world pose in `q`: exported scenes always have identity `X_p` there. |
| `X_c` | `SteelJoint.childAnchor` / `jointXc` | direct | |
| `axis` (per dof) | `SteelJoint.axis` / `jointAxis` (per joint) | direct for 1-dof joints | Steel normalizes it. Ball and free axes are the implicit basis. |
| `q` | `SteelModel.initialQ` | conversion | SteelModel fills neutral coordinates; overwrite with `joints.q` per joint in Steel joint order. Ball (qx qy qz qw) and free (px py pz qx qy qz qw) use the same order in both. |
| `q_start`, `qd_start` | `jointQStart`, `jointQdStart` | not needed | Rebuilt by SteelModel from types. |
| `dof_dim` | none | not needed | Only matters for D6. |

### Per-dof dynamics

SteelJoint takes one value per joint for each of these; SteelModel copies it to every dof of the joint.
The arrays on `SteelModel` are public and per dof, so per-dof values can be written after
construction.

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `armature` | `SteelModel.armature` | direct | |
| `ke`, `kd` | `targetKe`, `targetKd` | direct on revolute/prismatic | Steel applies drives on revolute and prismatic joints only. Ball (and D6) drives are a solver gap. |
| `effort` | `effortLimit` | conversion | Steel treats a finite effort as bounded impulse rows and `.infinity` as the unbounded implicit drive. Newton's default 1e6 should map to `.infinity` (threshold 1e5, as for limits) so ordinary drives keep the implicit path; real limits stay finite. |
| `target_q` (coordinate layout) | `SteelModel.initialTargetPos` / `SteelState.targetPos` (per dof) | conversion | One coordinate per dof for scalar joints: `target_q[q_start[j]]` -> dof `qd_start[j]`. Ball targets: gap. |
| `target_qd` | `initialTargetVel` / `targetVel` | direct (scalar dofs) | |
| `target_mode` | none | not needed | Like sim.js, drive when `ke > 0 || kd > 0`. |
| drive error convention | | conversion note | Steel wraps the revolute position error to (-pi, pi]; Newton and sim.js do not. Equal for targets within pi of q. |
| `lower`, `upper` | `limitLower`, `limitUpper` | conversion | Only when `solver.enable_joint_limits` is true (sim.js default false); values beyond +-1e5 -> `-/+ .infinity`. Steel keeps limits on 1-dof joints only; ball/D6 limits are a gap. |
| `vel_limit` | `velocityLimit` | conversion | Only when `solver.enable_joint_velocity_limits`; >= 1e5 -> `.infinity`. 1-dof joints only. |
| `friction` | `SteelJoint.friction` / `SteelModel.jointFriction` | direct | With `solver.enable_joint_friction` (Documentation/Friction.md). |
| `friction_load_coefficient` | none | solver gap | Load-dependent joint friction; rejected. |
| `passive_damping` | `passiveDamping` | direct | Revolute, prismatic, ball (isotropic for ball). SteelJoint's precondition forbids it on free/fixed joints. |
| `spring_stiffness` | `passiveStiffness` | conversion / solver gap | Steel springs rest at coordinate 0 (ball: identity). `spring_ref == 0` maps directly; a nonzero rest coordinate is a gap (or fold it into a constant generalized force, which is only exact for a linear spring: `tau = k * ref`, applied through the control path). |
| `mimic_joint` / `mimics` | none | solver gap | No mimic constraint. |
| `damping` (legacy `kd`) | none | not needed | |

## Shapes and contacts

Steel has two contact paths:

- **Built-in narrow phase** (SteelSolve `generateContacts`): one `SteelShape` per body (`.sphere`,
  `.box`, `.capsule`, `.none`) centred on the body ORIGIN with the body's orientation (no local
  offset), `staticShapes` with world poses, and an analytic ground plane at z = 0.
- **External contact stream** (`RigidContactStream`, `contactBodyOfShape`): any contact producer
  emitting Newton-convention contacts. No producer for convex hulls exists in this repository yet
  (the AVBD pipeline that had one was not imported; see Collision.md).

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `body` | `SteelModel.bodyShape` (dynamic) / `staticShapes` (body -1) | conversion | Built-in path: at most one shape per dynamic body. 28 of 42 scenes have bodies with several shapes: a gap for the built-in path. |
| `xf` | none for body shapes; `staticPoses` for static shapes | conversion / solver gap | A dynamic body's shape must sit at the body origin with identity rotation. Otherwise: if it is the body's only shape, rebase the body frame onto the shape frame (adjust `com`, `inertia` rotation, `X_c`, `X_p` of child joints, `q`); with several offset shapes it is a gap. Static: compose with nothing (body -1) -> `staticPoses` direct. |
| `prim` kind 1 (sphere) | `SteelShape.sphere(radius: r)` | direct | |
| `prim` kind 2 (capsule) | `SteelShape.capsule(radius: r, halfLength: h)` | direct | Same axis (local Z) and same meaning of `h` (caps excluded). |
| `type` BOX (7) | `SteelShape.box(halfExtents)` | conversion | Half extents from the hull's bounding box (as sim.js), since the format does not store them. |
| `type` CYLINDER (6), CONE, MESH (8), CONVEX_MESH (10) | none | solver gap | Convex hull collision needs a contact producer. `SceneCollider.convexHullVertices` / `ConvexAssets` (SimCore) can hold the hull data for one. |
| `hull` | none (built-in); `SceneCollider.convexHullVertices` / ConvexAssets for a producer | solver gap | `SteelScene.hulls` provides vertices, face planes and polygons ready for a producer. |
| `plane` with identity `xf`, body -1 | `SteelModel.groundEnabled = true` | direct | The analytic ground is the z = 0 plane. |
| `plane` elsewhere | `staticShapes` `.box` | conversion | A large, thin static box whose top face is the plane (robot scenes use z = -0.8 or -0.75; no exported plane is tilted). Exact for contact within the box's extent. |
| `mu` | `bodyFriction`, `staticFriction`, `groundFriction` | direct | One value per body/static shape/ground in the built-in path. |
| friction combine | `SteelOptions.frictionCombine` | direct | average, min, multiply, max. |
| `restitution` | `bodyRestitution`, `staticRestitution`, `groundRestitution` | direct | Combine: average, like sim.js's default. With `solver.enable_restitution == false` write 0. |
| `restitution_combine` | `SteelOptions.restitutionCombine` | direct | Coefficients clamped to [0, 1] first. |
| `gap` (per shape) | `SteelOptions.contactMargin` (global) | conversion / solver gap | One global margin; per-shape gaps are a gap. 17 scenes mix values (2.5e-5 to 0.001 in the robot scenes); the feature scenes use a single 0.01. |
| `group`, `world` | `SteelModel.collisionExcluded` / `collisionExcludedStatic` (built-in); `collisionGroup` on `SceneCollider` for a producer | conversion | Built-in: evaluate Newton's rule (`SceneShape.groupsCollide`, `worldsMeet`) for every pair and add body-pair exclusions; group 0 shapes can be dropped. Exact while each body has one shape. Newton worlds >= 0: Steel worlds are replicas of one template, so a multi-world Newton model is a gap (exported scenes use world -1 only). |
| `filters` | `collisionExcluded` (body pairs), `collisionExcludedStatic` | conversion | Shape pair -> body pair; exact while each body has one shape. |
| `mu_torsional`, `mu_rolling`, `condim` | `SteelBody.torsionalFriction` / `rollingFriction`, static and ground equivalents | conversion | Gated by condim 4 / 6; free-body contacts only, as Steel. `torsion_radius` (articulated contact torsion): solver gap. |
| `ke`, `kd` (contact stiffness) | none | solver gap | Compliant contact (`contact_compliance`) is not in Steel. |
| (none) | `SteelOptions.contactSpeculativeScale` | format gap | Steel default 1; Steel default 1.5: set 1 unless the scene's `contact_speculative_scale` says otherwise. |

## Solver options

| Scene `solver` key | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `iterations` | `SteelOptions.iterations` | direct | (top-level key) |
| `velocity_iterations` | `velocityIterations` | direct | |
| `contact_regularization` | `contactRegularization` | direct | Defaults differ: sim.js/Steel 0, Steel 0.01. Always set it (0 when absent). |
| `baumgarte` | `beta` | direct | Defaults differ: Steel 0.2, Steel 0.1. Always set it. |
| `cfm` | `cfm` | direct | Both 1e-6. |
| `relaxation` | `omega` | direct | Both 1. |
| `restitution_velocity_threshold` | `restitutionVelocityThreshold` | direct | Both 0.5. |
| `contact_speculative_scale` | `contactSpeculativeScale` | direct | Defaults differ (1 vs 1.5). |
| `velocity_limit_activation_fraction` | `velocityLimitActivationFraction` | direct | Defaults differ (0 vs 0.9). |
| `update_mass_matrix_interval` | `massMatrixInterval` | direct | |
| `enable_sleeping` | `sleepEnabled` | direct | |
| `sleep_linear_threshold`, `sleep_angular_threshold` | `sleepLinearSpeed`, `sleepAngularSpeed` | direct | Defaults differ (0.05/0.15 vs 0.004/0.04). |
| `sleep_quiet_time` (s) | `sleepSteps` | conversion | `ceil(time / dt)`. |
| `enable_joint_limits`, `enable_joint_velocity_limits` | per-dof limit arrays | conversion | Gates applied at compile time (above). |
| `enable_joint_friction` | `SteelModel.jointFriction` | conversion | false -> zero joint friction. |
| `enable_restitution` | material restitution | conversion | false -> zero restitution. |
| `drive_mode` "rows" | finite `effortLimit` rows | conversion note | Steel already solves finite-effort drives as rows and unbounded ones implicitly; there is no switch. |
| `friction_mode` (non-default), `contact_warmstart(_decay)`, `nesterov_momentum`, `contact_compliance`, `enable_torsional_rolling_friction`, `contact_response`, `row_schedule`, `propagation_color_order`, `body_pair_cell_size`, `contact_gap_gate`, `contact_friction_gap_max`, `contact_friction_position_iterations`, `joint_limit_activation_gap`, `velocity_drive_mode`, `fuse_joint_velocity_limits` | none | solver gap | Steel algorithm switches with no Steel counterpart. The compiler should report each non-default value. (Steel has its own friction anchors, patch wrenches and Colored/Serial scheduling, which are not these options.) |
| `friction_anchor_beta`, `contact_friction_scale`, `contact_(friction_)shared_anchor`, `free_rigid_*_friction` | `SteelOptions.frictionAnchorBeta`, folded coefficients, `contactSharedAnchor`/`contactFrictionSharedAnchor`, `freeRigid*Friction` | direct | Documentation/Friction.md. |

## Targets and control

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `targets`, `target_frames`, `driven` | `SteelState.targetPos` per dof, written by the host each step | conversion | Not part of the model. A runtime controller samples `SceneTargets` (60 Hz; per substep at the midpoint time, see SceneFormat.md) and writes the target of driven dof k, which is the k-th dof of the first simulated (non-free-body) articulation, i.e. Steel dof `articulationDofStart[that articulation] + k` (after skipping a free root, if any, which no exported robot has). |
| `targets_held` | same controller | conversion | Hold instead of interpolate. |
| `integral_count` | same controller | conversion | Port-specific integral correction (SceneFormat.md); reproduce in the controller if conformance with sim.js matters. Newton's own runs do not have it. |
| `control` (fader) | none | solver gap | Demo controller; could be a host-side controller writing `targetVel`. |

## Rendering-only data

`visuals`, shape `color`/`visible`, `info.camera`, `mouse_drag`, `info.compare`: not mapped
(simulation only). They remain readable through `SteelScene.rendering`.

## Gaps at a glance

| Feature | Status | Scenes affected (of the 42 exported) |
| --- | --- | --- |
| Convex hull / mesh / cylinder collision | solver gap (needs a contact producer) | 21 scenes with cylinder, mesh or convex-mesh shapes: every robot scene and lava_fall |
| Several shapes per body, offset shapes | solver gap in the built-in narrow phase | 28 scenes with multi-shape bodies; offset single shapes need a frame rebase |
| D6 joints | solver gap (1-dof D6 converts) | d6, ragdoll |
| Mimic joints / mimic constraints | solver gap | linkages (and any Newton model with mimics) |
| Revolute loop closures | solver gap (two-ball approximation possible) | linkages |
| Kinematic bodies with prescribed twist | solver gap (pure spin of a static body converts) | kinematic |
| Load-dependent joint friction (joint Coulomb friction is supported) | solver gap | load_friction, wrecking_ball (the scenes with `enable_joint_friction`) |
| Spring with nonzero rest coordinate | solver gap | none exported today |
| Ball/D6 drives and limits | solver gap | d6, ragdoll |
| Per-body angular damping (non-uniform), per-body speed caps | solver gap | body_limits, spin_roll, torsion, load_friction carry the arrays |
| Articulated contact torsion (torsion radius); free-rigid torsional/rolling friction is supported | solver gap | cup_unpacking, drawer_fork, dumbbells, plate_rack, spin_roll, toaster, torsion |
| Compliant contact (shape ke/kd) | solver gap | compliance |
| Per-shape contact gap | solver gap (one global margin) | 17 scenes mix gap values |
| Friction/restitution combine other than average | supported | `incline_combine` golden |
| Multi-world Newton models (`world` >= 0) | solver gap (Steel replicates one template) | none exported today |
| Steel algorithm options (friction modes, warm start, Nesterov, compliance, anchors...) | solver gap | 20 scenes set at least one |
| DISTANCE, CABLE joints | solver gap (DISTANCE as free, like sim.js) | none exported today |
| Full inertia tensors | conversion (principal-axis rebase) | 27 scenes |
| Non-z=0 ground planes | conversion (static box) | all robot scenes |
| Box sizes | format gap filled by conversion (hull bounds) | all scenes with boxes |
| Steel defaults differing from Steel (regularization, Baumgarte, speculative scale, velocity-limit activation, sleep thresholds, depenetration cap) | format gap: set explicitly | all scenes |

Not verified: whether Steel accepts a world-rooted FIXED joint as the only joint of an articulation
(no test does that today), whether `maxDepenetrationVelocity = .infinity` is accepted, and the exact
numerical match of Steel's free-joint integration with Newton's for non-identity `X_c`.
