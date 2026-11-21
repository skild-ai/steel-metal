# Scene folder format

The optional `equalities` array retains the original MuJoCo rows alongside their Newton loop joints and mimics. An enabled connect or weld must reference a loop of the matching type and bodies. A zero-torque weld references a ball closure. A scalar joint equality must reference the mimic with the same follower and leader. Disabled unprojected rows can be loaded; they cannot be enabled after construction.

A scene is a folder holding `scene.json` and `scene.bin`, written by Newton's exporter for the
WebGPU port of Steel. One exported folder runs in the browser (steel-webgpu) and is read here by
`SteelSceneIO`. This document describes the format as verified against:

- the exporter, `steel-webgpu/tools/newton_export.py` (`export_model` and `share_assets`), with the
  feature scenes of `tools/scenes.py`;
- the loader and simulator, `steel-webgpu/packages/steel-webgpu/src/sim.js` (`loadScene`,
  `Sim.build`, `writeParams`), the target sampling in `wgsl.js`, and the typed subset in
  `sceneTypes.ts`;
- the in-browser builder, `builder.js` (`SceneBuilder.finalize`), which produces the same object
  without files;
- all 42 scenes under `steel-webgpu/assets/scenes` (steel-webgpu commit `8c09905`), every one of which
  `SteelScene.load` reads, including their visual meshes.

"Required" below means sim.js cannot run without the key, and `SteelScene.load` fails with a
`missingKey` error when it is absent. "Optional" keys are missing from some exports (older scenes,
or models without the Newton attribute); the default given is the value sim.js uses instead.
Unknown keys are ignored by both loaders.

## Conventions

- **Units.** SI: metres, kilograms, seconds, radians. Forces in N, torques in N m.
- **Up axis.** +Z. The exporter always writes `gravity` = (0, 0, -9.81), whatever the Newton model's
  gravity was (see "Disagreements").
- **Transforms.** 7 numbers `[px, py, pz, qx, qy, qz, qw]`: a position, then a unit quaternion with
  the real part LAST. A transform maps points from the child frame into the parent frame:
  `p_parent = R(q) p_child + p`.
- **Body frames.** A body's frame is its ORIGIN frame, not its centre of mass. `bodies.q` is the
  world pose of the origin; `bodies.com` is the COM in that frame; `bodies.inertia` is about the COM,
  expressed in the body frame. The world pose of the COM is `q.p + R(q.q) com`.
- **Velocities.** `bodies.twist` is `[vx, vy, vz, wx, wy, wz]`: the linear velocity of the COM and
  the angular velocity, both in world coordinates (Newton's `body_qd` convention).
- **Joint kinematics** (Newton's): the child body's world pose is
  `X_wc = X_wp * X_p * J(q) * X_c^-1`, where `X_wp` is the parent body's world pose (identity for
  the world), `X_p` and `X_c` are the joint frame in the parent and child body frames, and `J(q)` is
  the joint motion: a translation `axis * q` (prismatic), a rotation by `q` about `axis` (revolute),
  the quaternion `q` (ball), the pose `q` (free). Axes are in the joint frame.
- **D6 motion.** Translations along the linear axes (in order), then rotations about the angular
  axes, each axis carried through the rotations before it (builder.js reproduces Newton's
  `eval_fk`). `dof_dim = [linear, angular]` and the linear dofs come first.
- **Arrays of structs** are written as arrays of plain arrays: a transform is 7 numbers, a vector 3,
  an inertia 9 (row-major 3x3).
- **JSON numbers** were float32 in Newton and are printed as doubles (so `0.3` appears as
  `0.30000001192092896`).

## Binary references

Large arrays live in `scene.bin` and are referenced from the JSON as `{"off": <bytes>, "n": <elements>}`:

- `off` is a BYTE offset from the start of `scene.bin`; `n` counts ELEMENTS, not bytes.
- Every element is 4 bytes, little-endian: float32 (`f32`) or uint32 (`u32`). Which one is implied
  by the key (listed below), not stored.
- Every `off` is a multiple of 4 (`put` pads, `share_assets` repacks 4-byte blocks). An empty range
  may sit at the end of the file (`off == file size`, `n == 0`).
- Ranges may be shared: identical hulls are written once and referenced by several shapes.
- `scene.bin` holds nothing but these ranges: after `share_assets` repacks it, every byte belongs to
  some referenced range (true of all 42 scenes).

`SteelScene.load` checks every range for alignment and bounds and reports the file, the field and the
sizes involved.

## `scene.json` top level

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `gravity` | vec3 | yes | m/s^2. Always (0, 0, -9.81) from the exporter. |
| `fps` | number | yes | Frames per second of the scene clock; always 60. |
| `substeps` | int | yes | Substeps per frame. The loader uses this, not `solver.substeps`. Substep length = `1 / fps / substeps`. sim.js allows at most 32. |
| `iterations` | int | yes | Solver iterations per substep. The loader uses this, not `solver.iterations`. |
| `bodies` | object | yes | Per-body arrays, below. |
| `joints` | object | yes | Joint arrays, below. |
| `shapes` | array | yes | Collision shapes and planes, below. |
| `visuals` | array | yes | Visual-only geometry (rendering), below. |
| `filters` | array of `[a, b]` | yes | Shape pairs that never collide; indices into `shapes` (not Newton shape ids). Sorted pairs, no duplicates. Includes Newton's joint parent/child filters. |
| `mimics` | array | no (`[]`) | Equality mimics, below. Absent in 8 of 42 scenes. |
| `targets` | `{off, n}` f32 | yes | Baked drive targets, below. |
| `target_frames` | int | yes | Rows in `targets`. |
| `driven` | int | yes | Columns in `targets`: how many dofs they drive. 0 = no baked targets. |
| `targets_held` | bool | no (false) | Hold each sample for its frame instead of interpolating. |
| `integral_count` | int | yes | The first `integral_count` driven dofs get an integral correction (below). |
| `mouse_drag` | bool or `"all"` | no (true) | Viewer only: false = nothing draggable; true = free bodies and links of undriven articulations; `"all"` = also links of driven articulations. Never kinematic bodies. |
| `demo` | string | yes (by the exporter) | Scene name. sim.js does not read it. |
| `control` | object or null | yes (may be null) | A per-substep demo controller. Only `{"type": "fader", "fader_q", "wheel_v", "travel", "max_speed"}` exists (pelican_bicycle): the target velocity of Newton dof `wheel_v` is `max_speed * clamp(q[fader_q] / travel, 0, 1)`. |
| `solver` | object | no (`{}`) | Steel solver options, below. |
| `info` | object | no | Free-form metadata: `about`, `camera {eye, target}` (viewer), `compare {option, off, label}` (viewer A/B toggle), and task data of the robot scenes. Not read by the simulation. |
| `joint_type_names` | object | no | Newton `JointType` name to code at export time. |
| `geo_type_names` | object | no | Newton `GeoType` name to code at export time. sim.js indexes it (`GT.BOX` etc.), so it is effectively required there. |

## `bodies`

Every array has `count` entries.

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `count` | int | yes | Number of bodies. |
| `mass` | number | yes | kg. 0 with no joint drive = static-like. |
| `inertia` | 9 numbers | yes | Row-major 3x3 inertia about the COM in the body frame, kg m^2. Not necessarily diagonal: 27 of 42 scenes have bodies with off-diagonal terms (even simple ones, from rotated capsules). |
| `com` | vec3 | yes | COM in the body frame, m. |
| `q` | transform | yes | Initial world pose of the body origin, from Newton's `eval_fk` on the initial `joints.q`. |
| `twist` | 6 numbers | no (zeros) | Initial COM linear and angular velocity, world frame. sim.js uses it for free bodies and floating-base roots only (it converts it to a free joint's origin velocity, `v - w x R com`). |
| `label` | string | no | Newton body label. |
| `kinematic` | bool | no (all false; may be `[]`) | Newton `BodyFlags.KINEMATIC`: infinite mass, motion prescribed by its twist. sim.js zeroes the inverse mass and inertia, and gives an articulated kinematic link armature 1e9. |
| `no_gravity` | bool | no (all false; may be `[]`) | Newton `body_disable_gravity`. |
| `angular_damping` | number or null | no (0.05 each) | Steel `steel:rigid_body_angular_damping`, 1/s. |
| `max_linear_velocity` | number or null | no (unbounded) | Steel per-body speed cap, m/s; null = unbounded (Newton: non-finite). |
| `max_angular_velocity` | number or null | no (unbounded) | rad/s; null = unbounded. |
| `max_depenetration_velocity` | number or null | no (unbounded) | m/s; null = unbounded. |

The four Steel per-body arrays appear together, only when the Newton model registered Steel's
custom attributes (4 of 42 scenes).

## `joints`

Newton's flattened joint arrays. Three index spaces:

- per joint (`count` entries);
- per coordinate, `q_start[count]` entries, indexed through `q_start`;
- per dof, `qd_start[count]` entries, indexed through `qd_start`.

Joint `j` owns coordinates `q_start[j] ..< q_start[j+1]` and dofs `qd_start[j] ..< qd_start[j+1]`.

### Joint type codes (Newton `JointType`)

| Code | Name | Coordinates | Dofs | sim.js |
| --- | --- | --- | --- | --- |
| 0 | PRISMATIC | 1 (m) | 1 | yes |
| 1 | REVOLUTE | 1 (rad) | 1 | yes |
| 2 | BALL | 4 (`qx qy qz qw`) | 3 (angular velocity) | yes |
| 3 | FIXED | 0 | 0 | yes |
| 4 | FREE | 7 (`px py pz qx qy qz qw`) | 6 | yes |
| 5 | DISTANCE | 7 | 6 | stepped as FREE; its distance limits are not enforced. Steel's scene compiler and colored packer reject it. |
| 6 | D6 | one per dof | `dof_dim[0] + dof_dim[1]` (up to 6) | yes |
| 7 | CABLE | from `dof_dim` | from `dof_dim` | no (throws) |

`SteelScene.load` checks that the starts give exactly these counts for every type with a fixed
layout, one coordinate per dof for D6, and that `dof_dim` adds up to the dof count.

### Per-joint arrays

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `count` | int | yes | |
| `type` | int | yes | Code above. |
| `parent` | int | yes | Parent body, -1 = world. |
| `child` | int | yes | Child body. Every body is the child of at most one tree joint; a body that is the child of a second joint is closed by a loop joint. |
| `X_p` | transform | yes | Joint frame in the parent body frame (world frame for parent -1). |
| `X_c` | transform | yes | Joint frame in the child body frame. |
| `dof_dim` | `[linear, angular]` | no | Absent in 6 older scenes; then it is implied by the type (sim.js reads `nlin` from it for D6 only, 0 when absent). |
| `articulation` | int | yes | Articulation of the joint; -1 = outside every articulation, which sim.js treats as a loop closure (BALL or REVOLUTE only, inside one articulation or to the world). |
| `articulation_start` | int | no | Newton's CSR over joints: articulation count + 1 entries, last = joint count. Not read by sim.js; it includes trailing loop joints in the last range (linkages: `[0, 3, 7]` with joint 6 at articulation -1). |
| `q_start`, `qd_start` | int | yes | `count + 1` CSR starts. |
| `mimic_joint` | int | no (`[]`) | Mimic leader joint, -1 none (Newton `joint_mimic_joint`). |
| `mimic_coeffs` | `[c0, c1]` | no (`[]`) | `q_follower = c0 + c1 * q_leader` per coordinate. `[0, 1]` when unused. |
| `label` | string | no | |

Articulations: sim.js groups joints by `articulation` (in file order within each group). An
articulation that is a single FREE (or DISTANCE) joint is a free rigid body; any other is simulated
as an articulation, possibly with a free root (floating base). Joints are in topological order
(parents before children) within an articulation, as Newton requires.

### Per-coordinate arrays

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `q` | number | yes | Initial joint coordinates (Newton `joint_q`). For a FREE joint: the child origin's world pose when `X_p`, `X_c` are identity (always so in the exported scenes). |
| `target_q` | number | no (`q`) | Initial position targets, in COORDINATE layout: one per coordinate (a ball joint has 4 entries, identity). sim.js uses it for scalar joints (revolute, prismatic, D6) only. |

### Per-dof arrays

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `axis` | vec3 | yes | Dof axis in the joint frame. For FREE and BALL it is just the basis (x, y, z). |
| `armature` | number | yes | Rotor inertia added to the mass-matrix diagonal (kg m^2 or kg). |
| `ke` | number | yes | Drive stiffness (Newton `joint_target_ke`), N/m or N m/rad. |
| `kd` | number | yes | Drive damping (`joint_target_kd`), N s/m or N m s/rad. |
| `effort` | number | yes | Drive effort limit (`joint_effort_limit`), N or N m. Newton default 1e6. |
| `lower`, `upper` | number | yes | Position limits. Newton writes +-1e10 for unlimited; sim.js treats a dof as limited only when `lower > -1e5 && upper < 1e5`, and only on scalar joints and only with `solver.enable_joint_limits`. |
| `vel_limit` | number | yes | Velocity limit; >= 1e5 is unlimited (Newton default 1e6). Used on scalar dofs with `solver.enable_joint_velocity_limits`. |
| `friction` | number | yes | Coulomb joint friction (`joint_friction`), used with `solver.enable_joint_friction`. |
| `friction_load_coefficient` | number | no (0; may be `[]`) | Steel load-dependent joint friction, used with `enable_joint_friction` on scalar dofs. |
| `spring_stiffness`, `spring_ref` | number | no (0; may be `[]`) | Newton passive joint spring and its rest coordinate (scalar dofs). |
| `passive_damping` | number | no (0) | Newton passive joint damping (`joint_damping`). |
| `target_qd` | number | no (0) | Initial velocity target. |
| `target_mode` | int | no | Newton `JointTargetMode`: 0 NONE, 1 POSITION, 2 VELOCITY, 3 POSITION_VELOCITY. Not read by sim.js. |
| `damping` | number | no | A duplicate of `kd` kept for old readers. Not read by sim.js. |

**Drives.** sim.js drives a dof whenever `ke > 0` or `kd > 0` (it ignores `target_mode`): an
implicit PD towards (`target_q`, `target_qd`), bounded by `effort`, or constraint rows when
`solver.drive_mode` is `"rows"`. A "driven" articulation, for the viewer, is one with any such dof.

## `shapes`

Only shapes that collide, plus every plane, are written here; Newton shapes that are only visible go
to `visuals` and invisible non-colliding ones are dropped. So `sid` (Newton's index) and the array
index differ in general; `filters` uses the array index.

| Key | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `sid` | int | no | Newton shape index. |
| `body` | int | yes | Owning body, -1 = static world geometry. |
| `xf` | transform | yes | Shape frame in the body frame (world for body -1). |
| `type` | int | yes | Newton `GeoType` of the source shape (below). |
| `plane` | bool | for planes | `true` marks an infinite plane: the XY plane of `xf`, normal +Z of `xf`. Planes have no hull. |
| `hull` | hull ref | for polygonal geometry | The collision geometry (below). |
| `heightfield` | object | not supported | Sampled terrain (`rows`, `columns`, half extents `hx`, `hy`, binary `heights`). Steel's scene loader and importers reject a shape that carries it; model terrain as convex pieces instead. |
| `prim` | `{kind, r, h}` | no | Analytic form kept for spheres (`kind` 1, radius `r`, `h` 0) and capsules (`kind` 2, radius `r`, cylinder half height `h` along local Z, caps excluded). |
| `visible` | bool | no | Newton VISIBLE flag (viewer only). |
| `color` | vec3 | yes (exporter) | RGB in [0, 1] (viewer only). |
| `mu` | number | yes | Coulomb friction. Pair value by `solver.friction_combine` (default average). |
| `gap` | number | no (0.001) | Contact gap (speculative margin), m. |
| `restitution` | number | no (0) | Pair value by `solver.restitution_combine` (default average). |
| `mu_torsional`, `mu_rolling` | number | no (0) | Torsional and rolling friction coefficients (rows only with `condim >= 4` or `enable_torsional_rolling_friction`). |
| `group` | int | no (-1) | Newton collision group: 0 collides with nothing; a positive group with itself and negative groups; a negative group with everything except the same negative group (Newton `test_group_pair`). |
| `world` | int | no (-1) | Newton world; shapes meet when they share a world or either is -1. |
| `condim` | int | no (3) | Steel contact dimension; >= 4 adds torsional and rolling rows. |
| `ke`, `kd` | number | no (0) | Contact stiffness and damping (Newton `shape_material_ke/kd`). |
| `torsion_radius` | number | no (0) | Steel `min_torsional_patch_radius`, m. |

Some material keys (`restitution` through `world`) are missing from older exports; d6's plane has no
`group`, so it collides as group -1.

An optional `worlds.gravity` array stores a separate acceleration vector in m/s² for each
local world. The top-level `gravity` supplies the uniform default and the global gravity vector.
A global articulation interacts with world zero using its own acceleration.

### Geometry type codes (Newton `GeoType`)

0 NONE, 1 PLANE, 2 HFIELD, 3 SPHERE, 4 CAPSULE, 5 ELLIPSOID, 6 CYLINDER, 7 BOX, 8 MESH, 9 CONE,
10 CONVEX_MESH, 11 GAUSSIAN.

The exporter turns every colliding non-plane shape into a convex hull of points sampled from it
(`shape_points`): a box's 8 corners; a cylinder's two 24-gons (radius `r`, half height `h`, axis Z);
a capsule's two hemispheres (12 azimuths x 4 elevations each); a sphere's 7 x 12 lattice; a mesh's or
convex mesh's vertices (scaled). Exported scenes contain types 1, 3, 4, 6, 7, 8 and 10. Consequences:

- A non-convex MESH collides as its convex hull.
- A box's half extents are not stored; sim.js recovers them from the hull's bounding box (and a
  cylinder's radius and half height likewise). The hull is centred on the shape frame.
- Spheres and capsules also carry `prim`, and sim.js collides them analytically.
- The original WebGPU exporter rejects ellipsoid, cone, heightfield and Gaussian shapes. Steel's
  conformance exporter preserves analytic scale for cylinder, cone and ellipsoid. Heightfields are
  not supported: Steel's scene loader and importers reject them.

### Hulls

`hull` = `{verts, face_planes, face_start, face_verts, nv, nf}`, in the shape frame, scale applied:

| Key | Element | Count | Meaning |
| --- | --- | --- | --- |
| `verts` | f32 | `3 nv` | Vertex positions, xyz. |
| `face_planes` | f32 | `4 nf` | Per face `(nx, ny, nz, d)`: outward unit normal, `n . x = d` on the face (from SciPy's `ConvexHull.equations`, `d = -offset`). Collision hulls only. |
| `face_start` | u32 | `nf + 1` | CSR starts into `face_verts`; `face_start[0] = 0`, last = `face_verts.n`. |
| `face_verts` | u32 | sum of face sizes | Each face's vertex indices, counter-clockwise seen from outside (sorted by angle about the outward normal). Coplanar triangles are merged into one polygon. |
| `nv`, `nf` | int | | Vertex and face counts. |

sim.js identifies a hull by `verts.off` (shapes with the same scale and source share it) and
derives the hull's edges from the face polygons.

## `filters`

Pairs of `shapes` indices that never collide, beyond the group and world rules: Newton's
`shape_collision_filter_pairs`, which include each joint's parent/child shape pairs unless the
joint was added with `collision_filter_parent=False`.

## `mimics`

`{follower, leader, c0, c1, enabled}`: joint indices and `q_follower = c0 + c1 q_leader` for each
coordinate (Newton `constraint_mimic_*`). sim.js applies the enabled ones and `joints.mimic_joint`
alike; follower and leader must lie in the same articulation.

## Baked targets

`targets` holds `target_frames` rows of `max(driven, 1)` float32 values, row-major
(`targets[frame * driven + k]`); with no baked targets it is empty. Row `f` is the target at time
`f / 60` s: the exporter's contract is 60 Hz samples, and sim.js samples at 60 Hz regardless of `fps`.

Which dofs: the k-th column drives dof k of the port's dof numbering, which is the dofs of the
simulated articulations in order, skipping free-body articulations (single FREE joints). In every
exported robot scene the robot is the first simulated articulation and starts with scalar joints,
so column k is Newton dof `qd_start[first robot joint] + k`. The exporter's docstring states this as
"the first `driven` dofs of the first articulation".

Sampling (wgsl.js): at substep `s` of a frame starting at time `t`, the sample index is
`(t + (s + 0.5) dt) * 60 - 0.5`, clamped to `[0, target_frames - 1]`, and the target is the linear
interpolation between its neighbours. With `targets_held`, the index is `t * 60` and the sample is
held (floor). The resulting value replaces the position target of the dof; velocity targets keep
their initial `target_qd`.

Integral correction, for the first `integral_count` driven dofs: at substep 0 of every frame,
`I += 3 * frame_dt * clamp(target - q, -0.08, 0.08)`, clamped to `[-0.12, 0.12]`, and the drive
target becomes `target + I`. (`q` is read at the port's coordinate index equal to the dof index,
which matches only while the driven dofs are scalar.)

Calling `setJointTarget` in sim.js replaces the baked trajectory from then on.

## `solver`

Newton `SolverSteel` options by Steel's names. The exporter starts from
`{substeps: 4, iterations: 12, enable_joint_friction: false, enable_joint_velocity_limits: false,
enable_joint_limits: true}` and adds the scene's own. Options seen in the 42 scenes:

| Option | Values seen | sim.js default when absent |
| --- | --- | --- |
| `substeps`, `iterations` | 2-8, 8-16 | (top-level keys are used) |
| `enable_joint_limits` | true | false |
| `enable_joint_friction` | false, true | false |
| `enable_joint_velocity_limits` | false, true | false |
| `contact_regularization` | 0, 0.005, 0.01 | 0 |
| `friction_anchor_beta` | 0, 0.2 | 0.2 (forced 0 by coupled friction modes, compliance, torsional rolling) |
| `contact_warmstart` | true | false |
| `enable_sleeping` | true | false |
| `contact_response` | "immediate", "propagation_colored" | not read by sim.js; steel-metal rejects "propagation_colored" (Newton's colored mode) |
| `friction_mode` | "bisection_desaxce" | "fixed_normal" |
| `drive_mode` | "rows" | implicit drives |
| `nesterov_momentum` | true | false |
| `contact_compliance` | true | false |
| `enable_restitution` | false | true |
| `enable_torsional_rolling_friction` | true | false |
| `velocity_iterations` | 4 | 0 |

sim.js also reads, with these defaults: `body_pair_cell_size` 0.06, `cfm` 1e-6, `relaxation` 1,
`baumgarte` 0.2, `contact_speculative_scale` 1, `contact_gap_gate` null (off),
`velocity_limit_activation_fraction` 0, `contact_friction_gap_max` null, `contact_friction_scale` 1,
`contact_shared_anchor` false, `contact_friction_shared_anchor` false, `contact_warmstart_decay` 1,
`restitution_velocity_threshold` 0.5, `contact_friction_position_iterations` -1 (all),
`joint_limit_activation_gap` null, `friction_combine` / `restitution_combine` "average" (also
"min", "multiply", "max"), `row_schedule`, `velocity_drive_mode`, `fuse_joint_velocity_limits`
true, `sleep_linear_threshold` 0.05, `sleep_angular_threshold` 0.15, `sleep_quiet_time` 0.5,
`torsional_rolling_friction_cone`, `torsional_rolling_friction_creep_speed` 0,
`free_rigid_torsional_friction` / `free_rigid_rolling_friction` -1 (off),
`propagation_color_order` "contact", `deterministic` (0 for the default, 1 for same-GPU run-to-run repeatability), and `update_mass_matrix_interval`
(a positive integer, default 1). With interval greater than one, current forces and contact Jacobians
use the last mass factor until the next scheduled refresh, reset, inertial edit or time-step change.
Both Steel importers accept `row_schedule` only as "interleaved", `propagation_color_order` only as
"contact", `velocity_drive_mode` only as "freeze", `sleep_skip_constraints` only as true,
`enable_bilateral_preelimination` only as false, `bilateral_preelimination_include_mimics` only as
true, `propagation_same_articulation_rows` only as false, `reduce_heightfield_contacts` only as true
and `contact_matching` only as "disabled" (with its thresholds at 0.0005 and 0.995 and
`contact_matching_body_frame` false); other values are rejected. `SteelSceneIO` checks the JSON type of each of these
names and keeps any other key readable through `SceneSolverOptions.raw`.

## `visuals` (rendering only)

`{body, xf, color, mesh | hull}`: geometry drawn with body `body` (-1 world) in frame `xf`.

- `hull`: a visual-only primitive (box, sphere, capsule, cylinder) drawn as a flat-shaded hull; same
  layout as a collision hull but without `face_planes` (and `nv` present).
- `mesh` in `scene.bin`: `{v, i, uv?, texture?, crease?}`: `v` f32 xyz positions, `i` u32 triangle
  indices, `uv` f32 pairs. Only hand_stairs still has one.
- `mesh` in a shared file: `{file, nv, ni, index, uv, texture?, crease?}`. `file` is relative to
  the scene folder (`../shared/meshes/<sha1 prefix>.bin`, content-addressed, shared across scenes).
  Layout: `nv` f32 xyz positions at byte 0; `ni` indices (`index` "u16" or "u32") at byte `12 nv`;
  when `uv`, `nv` f32 uv pairs at the next 4-byte boundary after the indices.
- `texture`: a PNG path relative to the scene folder (usually `../shared/textures/...`).
- `crease`: vertices are shared across hard edges (the mesh was decimated), so normals should be
  split at creases.

Large untextured meshes may have been decimated by `share_assets`; visual meshes never collide.

## Versions and compatibility

There is no version key. The format has grown by adding keys, and readers default absent ones:

- older exports lack `bodies.twist`, `kinematic`, `no_gravity`, `joints.dof_dim`, `mimic_joint`,
  `mimic_coeffs`, `friction_load_coefficient`, `spring_*` and top-level `mimics` (d6 and vel_limit
  are examples); six robot scenes (bolt_sweep, cup_unpacking, pelican_bicycle, plate_rack, toy_well,
  wrecking_ball) lack some shape material keys after `mu`/`gap`;
- `targets_held` and `mouse_drag` appear only when set by the scene script;
- visual meshes moved from `scene.bin` into shared files (`share_assets`; running
  `newton_export.py <folder>` migrates an old folder).

`joint_type_names` and `geo_type_names` record Newton's enum codes at export time. `SteelSceneIO`
rejects a file whose codes differ from the ones it knows, rather than misreading it.

## Disagreements and open points

Between the exporter, the loader and Newton:

1. **Gravity and fps are constants.** The exporter writes (0, 0, -9.81) and 60 whatever the model
   says; a Newton model with other gravity is exported wrongly. Targets are sampled at 60 Hz in sim.js
   even if `fps` were changed.
2. **Substeps and iterations are written twice** (top level and inside `solver`). sim.js reads the top
   level; they always agree in the exported scenes.
3. **`target_mode` and `damping` are written but ignored.** sim.js drives every dof with `ke > 0` or
   `kd > 0`, whatever its mode; a Newton dof with mode NONE but nonzero gains would be driven.
4. **DISTANCE joints** are exported and stepped by sim.js as FREE joints; their distance constraint
   is lost. Steel rejects them. CABLE joints are exported but rejected by sim.js.
5. **Joint limits default.** sim.js turns limits off when `enable_joint_limits` is absent (Steel's
   default); the exporter always writes `true`, so files are consistent, but builder.js-made scenes
   depend on its own default.
6. **Box and cylinder sizes** are not stored; they come back from the hull bounds. A cylinder's
   sampled 24-gon gives the exact radius only at the sampled azimuths.
7. **`bodies.twist` for non-root links** is written but only used for free bodies and free roots.
8. **Collision of planes** is decided by the plane flag, not Newton's COLLIDE flag: a non-colliding
   plane is still exported into `shapes` and collides.
9. **`articulation_start`** follows Newton's layout, in which loop joints with articulation -1 fall in
   the last articulation's range; readers should group by `articulation` instead (as sim.js does).
10. **Target dof numbering** is the port's (simulated articulations only), not Newton's; the two agree
    for every exported scene but not in general. The integral correction reads the coordinate with
    the same index, which is only right for scalar joints.
11. **`sceneTypes.ts`** types only the subset the viewer reads; it omits most physics keys and does
    not mark which are optional. This document and `SceneDocument` follow the exporter instead.

The current exporter runs against pinned Newton. Multiple worlds and rotated free-joint parent and child frames have round-trip coverage. A CABLE trajectory comparison remains open. [Source and trajectory results](NewtonFeatureParity.md)
