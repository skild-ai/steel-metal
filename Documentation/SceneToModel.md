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
| `kinematic` | `SteelBody.kinematic` | per child joint | Newton integration retains the supplied joint coordinates and rates. Contact rows see the prescribed velocity. A dynamic parent can carry a prescribed child, and a dynamic child of a prescribed parent retains its own response. |
| `no_gravity` | `SteelBody.gravityScale` / `bodyGravityScale` | conversion | true -> 0, false -> 1. |
| `angular_damping` | `SteelBody.angularDamping` | free roots | Newton integration applies an individual angular decay after the pose update. The solver option supplies the default. |
| `linear_damping` | `SteelBody.linearDamping` | free roots | Newton integration applies an individual linear decay after the pose update. |
| `max_linear_velocity`, `max_angular_velocity` | `SteelBody.maxLinearSpeed`, `SteelBody.maxAngularSpeed` | independent free bodies | Unilateral rows bound the corresponding world-axis velocity components. |
| `max_depenetration_velocity` | `SteelBody.maxDepenetrationSpeed` | direct | The tightest positive endpoint cap bounds contact recovery speed. The solver option supplies the default for a body with no authored cap. |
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
| 5 DISTANCE | none | rejected by the scene compiler and colored packer |
| 6 D6 | `.d6` | direct | Up to three translations followed by up to three intrinsic rotations. The compiled starts preserve the per-axis coordinate and velocity layout. A one-axis D6 uses the corresponding scalar joint fast path. |
| 7 CABLE | none | solver gap (also rejected by sim.js) |

### Structure

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `articulation` >= 0, grouped | `SteelArticulation` | conversion | One `SteelArticulation` per scene articulation, joints in file order, `parent`/`child` renumbered to articulation-local body indices so that `child == joint index` (SteelModel precondition); scene order is already topological. |
| single-FREE-joint articulation | `SteelArticulation` with one `.free` joint | direct | A free rigid body. |
| FIXED or other joint with `parent == -1` | first joint of an articulation | direct | World-rooted tree. |
| `articulation == -1` (loop joint) BALL | `SteelLoopClosure(lockRotation: false)` | conversion | `bodyA` = Steel index of `parent` (-1 world), `rA` = `X_p.position`, `rB` = `X_c.position`; `armature`, `passiveDamping` from the joint's dofs (isotropic). |
| loop joint FIXED | `SteelLoopClosure(lockRotation: true)` | conversion | `restRotation` = relative orientation of the joint frames, `(R_p X_p.q)^-1 (R_c X_c.q)` at the initial pose. |
| loop joint REVOLUTE | `SteelLoopClosure.hingeAxes` | direct | Three rows join the anchors and two rows align the hinge axes. Rotation about that axis is free. |
| `articulation_start` | `SteelModel.articulationJointStart` | not needed | Rebuilt by SteelModel; ignore Newton's (it includes loop joints). |
| tree size | solver and device capacity | direct | Serial Metal sizes the dense factors and wide dynamics/row workspace to the model. Factor offsets must fit signed 32-bit float indices and each buffer must fit the device. The immediate solver also requires a world's rates to fit threadgroup memory. Narrow trees keep their thread-private workspace. Eligible chains deeper than 64 DOFs use cooperative reverse Cholesky. |

The opt-in Release `testWideArticulationThroughput` stepped a 132-joint, 128-DOF contact-free articulation at 64 worlds and 64 steps per trial. The five retained trials had a 367.443 ms median wall time and 361.519 ms median GPU time with mass refactorization every step, or 11,147 world-steps per second end to end on the test Mac. The first world's maximum coordinate and velocity errors against the same Steel CPU model were `1.49e-8` and `5.96e-8`. Separate physical tests cover a mixed 256-joint model and a 300-joint, 300-DOF chain on CPU and both Metal modes.

Colored spherical joints and trees wider than 64 DOFs assemble the articulated-inertia Schur complement in Joseph form. The equivalent expression avoids repeated subtraction of nearly equal inertia blocks while carrying the same armature, damping and implicit drive terms. The bridge regression exercises a 249-DOF tree over 12 full frames with its authored contacts and closures.

Authored articulations retain their topology. When `SteelSceneCompiler` builds a forest from a loose graph of body constraints, its automatic Metal budget keeps open chains intact up to the hardware limit. Inside a closed mechanism it prefers compact factors. Joints that require tree coordinates can use the larger budget. If compact cuts would exceed the colored solver’s articulation slots, the compiler retries with its full budget. The Gaudí funicular packs into 166 slots this way. `TreeBudget.maximumMetal` explicitly requests the full-width partition.

The table compares the two partitions on the same M5, with the stable inertia update in both. Each run covered 240 frames at two substeps per frame. Times are medians after the first 12 frames. The gap is the largest distance between authored joint anchors during the run.

| Mechanism | Automatic wall ms/frame | Full-width wall ms/frame | Automatic peak gap | Full-width peak gap |
| --- | ---: | ---: | ---: | ---: |
| Suspension bridge, 16 planks and four falling loads | 25.98 | 104.79 | 72.75 mm | 184.34 mm |
| Tensegrity | 4.41 | 4.84 | 8.59 mm | 3.80 mm |

### Frames, axes and coordinates

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `X_p` | `SteelJoint.parentAnchor` / `jointXp` | direct | Same meaning (joint frame in the parent body frame). For a FREE root Steel forces `jointXp = identity` and keeps the world pose in `q`: exported scenes always have identity `X_p` there. |
| `X_c` | `SteelJoint.childAnchor` / `jointXc` | direct | |
| `axis` (per dof) | `SteelJoint.axis` / `jointAxis` (per joint) | direct for 1-dof joints | Steel normalizes it. Ball and free axes are the implicit basis. |
| `q` | `SteelModel.initialQ` | conversion | SteelModel fills neutral coordinates; overwrite with `joints.q` per joint in Steel joint order. Ball (qx qy qz qw) and free (px py pz qx qy qz qw) use the same order in both. |
| `q_start`, `qd_start` | `jointQStart`, `jointQdStart` | not needed | Rebuilt by SteelModel from types. |
| `dof_dim` | `SteelModel.jointD6LinearDofCount`, coordinate and DOF starts | direct | Splits a D6 joint into its translation and rotation axes. |

### Per-dof dynamics

SteelJoint takes one value per joint for each of these; SteelModel copies it to every dof of the joint.
The arrays on `SteelModel` are public and per dof, so per-dof values can be written after
construction.

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `armature` | `SteelModel.armature` | direct | |
| `ke`, `kd` | `targetKe`, `targetKd` | direct | Stiffness and damping on revolute, prismatic and D6 coordinates. |
| `effort` | `effortLimit`, `clampsExplicitDriveEffort` | direct | Augmented drives clamp the explicit effort and retain the implicit tangent. Row drives bound the full motor impulse. |
| `target_q` (coordinate layout) | `SteelModel.initialTargetPos` / `SteelState.targetPos` (per DOF) | direct | Revolute, prismatic and D6 coordinates each have one scalar target. |
| `target_qd` | `initialTargetVel` / `targetVel` | direct (scalar dofs) | |
| `target_mode` | none | not needed | Like sim.js, drive when `ke > 0 || kd > 0`. |
| drive error convention | | direct | Newton integration uses the scalar coordinate error. The native scalar revolute drive uses the shortest angular error. |
| `lower`, `upper` | `limitLower`, `limitUpper` | direct | Revolute, prismatic and D6 bounds honor `enable_joint_limits`. |
| `vel_limit` | `velocityLimit` | direct | With `enable_joint_velocity_limits`, prismatic, revolute and D6 DOFs have signed velocity-limit rows. |
| `friction` | `SteelJoint.friction` / `SteelModel.jointFriction` | direct | With `solver.enable_joint_friction` (Documentation/Friction.md). |
| `friction_load_coefficient` | `jointFrictionLoadCoefficient` | direct | Each dry friction bound adds the coefficient times the force norm plus torque norm of the joint wrench from unconstrained dynamics. |
| `passive_damping` | `passiveDamping` | direct | Per-axis damping for revolute, prismatic, ball and D6 joints. Newton integration evaluates this material explicitly. |
| `spring_stiffness`, `spring_ref` | `passiveStiffness`, `springReference` | direct | Revolute, prismatic and D6 springs use the authored reference. Newton integration evaluates this material explicitly. |
| `mimic_joint` / `mimics` | `SteelMimicConstraint` | direct | Each scalar follower coordinate has a bilateral row with its own offset and multiplier. |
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
| `plane` elsewhere | `SceneCollider.isInfinitePlane` | direct | The producer transforms the local XY plane by the shape and body poses. |
| `mu` | `bodyFriction`, `staticFriction`, `groundFriction` | direct | One value per body/static shape/ground in the built-in path. |
| friction combine | `SteelOptions.frictionCombine` | direct | average, min, multiply, max. |
| `restitution` | `bodyRestitution`, `staticRestitution`, `groundRestitution` | direct | Combine: average, like sim.js's default. With `solver.enable_restitution == false` write 0. |
| `restitution_combine` | `SteelOptions.restitutionCombine` | direct | Coefficients clamped to [0, 1] first. |
| `gap` (per shape) | `SceneCollider.contactGap`, native body/static/ground gap tables | direct | Both shapes contribute their authored distance to the pair. |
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
| `sleep_quiet_time` (s) | `sleepQuietTime` | direct | Quiet time accumulates on supported islands in seconds. |
| `enable_joint_limits`, `enable_joint_velocity_limits` | per-dof limit arrays | conversion | Gates applied at compile time (above). |
| `enable_joint_friction` | `SteelModel.jointFriction` | conversion | false -> zero joint friction. |
| `enable_restitution` | material restitution | conversion | false -> zero restitution. |
| `drive_mode`, `velocity_drive_mode` | bounded drive rows | direct / default only | `drive_mode` selects augmented or row drives. `velocity_drive_mode` is accepted only as `freeze` (bounded rows stop during velocity relaxation) and rejected otherwise. |
| `friction_mode`, `nesterov_momentum` | `SteelOptions` | direct | The solve configuration validates dependencies between the selected response and contact law. |
| `propagation_same_articulation_rows`, `enable_bilateral_preelimination`, `bilateral_preelimination_include_mimics`, `row_schedule`, `propagation_color_order`, `sleep_skip_constraints`, `contact_matching*` | none | default only | Accepted only at Newton's defaults (`false`, `false`, `true`, `"interleaved"`, `"contact"`, `true`, disabled) and rejected otherwise. |
| `contact_warmstart`, `contact_warmstart_decay`, `contact_friction_position_iterations`, `contact_friction_gap_max` | `SteelOptions` | direct | Newton warm-start transport, late position friction and signed friction gap. Delayed friction requires warm starting to be disabled. |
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
| D6 joints | native per-axis coordinates and controls | d6, ragdoll |
| Mimic joints / mimic constraints | Native bilateral rows for scalar coordinates | linkages |
| Revolute loop closures | Native five-row hinge | linkages |
| Kinematic bodies with prescribed twist | Prescribed joint coordinates and rates for free roots and articulated links. | kinematic |
| Load-dependent joint friction | native dry friction rows with predicted load bounds | load_friction, wrecking_ball (the scenes with `enable_joint_friction`) |
| Spring with nonzero rest coordinate | Native scalar spring references, including current Newton coordinate-to-DOF conversion | A five-second damped-hinge export and a mixed free/slider/hinge/D6 export exercise rest coordinates. |
| D6 drives and limits | native per-axis rows or augmented drives | d6, ragdoll |
| Per-body angular damping and speed caps | free-root damping and independent free-body speed rows | body_limits, spin_roll, torsion, load_friction carry the arrays |
| Articulated contact torsion (torsion radius); free-rigid torsional/rolling friction is supported | solver gap | cup_unpacking, drawer_fork, dumbbells, plate_rack, spin_roll, toaster, torsion |
| Compliant contact (shape ke/kd) | solver gap | compliance |
| Per-shape contact gap | direct | Built-in, producer, and colored contact generation use the pair sum. |
| Friction/restitution combine other than average | supported | `incline_combine` golden |
| Multi-world Newton models (`world` >= 0) | solver gap (Steel replicates one template) | none exported today |
| Other algorithm options, including compliant contact and nondefault row schedules | Coverage varies by solver mode | Refer to the option mapping and import report for a particular scene. |
| DISTANCE, CABLE joints | Rejected: Steel does not provide distance or cable joints. | none exported today |
| Full inertia tensors | conversion (principal-axis rebase) | 27 scenes |
| Non-z=0 ground planes | direct | Automatic contact selection uses the analytic plane producer. |
| Box sizes | format gap filled by conversion (hull bounds) | all scenes with boxes |
| Steel defaults differing from Steel (regularization, Baumgarte, speculative scale, velocity-limit activation, sleep thresholds, depenetration cap) | format gap: set explicitly | all scenes |

Not verified: whether Steel accepts a world-rooted FIXED joint as the only joint of an articulation
(no test does that today), whether `maxDepenetrationVelocity = .infinity` is accepted, and a long-horizon rigid contact trajectory under changing free-joint frames. The short-horizon rotated parent and child frame checks use exported Newton poses and generalized velocities. [Source and trajectory results](NewtonFeatureParity.md)
