# Assets: scene descriptions, importers and the compiler

Everything that simulates in steel-metal starts as a **`SceneDescription`** (`Sources/SteelScene`):
this repository's own description of a rigid multibody scene. `SceneCompiler` turns it into the
solver model (`SteelModel`) and, when the solver's built-in narrow phase cannot hold the collision
geometry, into the inputs of SteelCollision's contact producer. There are five ways to get one:

| Way in | Code | Command |
| --- | --- | --- |
| Write it in Swift | `SceneDescription` (`SteelScene`) | `SimulationContent.description(_:)` in the viewer |
| URDF | `URDFImporter` (`SteelAssets`) | `steel-viewer urdf <file> [--floating] [--worlds n]` |
| MJCF | `MJCFImporter` (`SteelAssets`) | `steel-viewer mjcf <file> [--fixed\|--floating] [--worlds n]` |
| USD (text `.usda`, UsdPhysics subset) | `USDAImporter` (`SteelAssets`) | `steel-viewer usd <file> [--worlds n]` |
| Newton scene folder (`scene.json` + `scene.bin`) | `NewtonSceneConversion` (`SteelNewtonScene`, optional interop) | `steel-viewer scene <folder> [--worlds n]` |

The importers are native Swift (Foundation `XMLParser`, no third-party dependencies). Each
returns an `ImportedAsset`: the description and an `AssetImportReport` listing **every** element or
attribute it did not carry (`ignored`) and every lossy conversion (`conversions`). Errors are typed
(`AssetImportError`) and name the file and the element (`robot/joint[@name='elbow']`,
`worldbody/body[@name='torso']/geom[@name='foot']`, a USD prim path) or line.

## Scripting an arm doing X

The test of this layer is that a few lines make a robot do something. The worked example
(`Viewer/Examples/ArmPushBox`, `swift run -c release --package-path Viewer arm-push-box`) imports a
hand-written three-joint arm, adds a box to the scene and sweeps the box aside with keyframes
addressed by joint name:

```swift
var asset = try URDFImporter().load(urdf)                         // welded base, position drives
let box = asset.scene.bodies.count
asset.scene.bodies.append(.box(name: "box", mass: 0.5, halfExtents: SIMD3(repeating: 0.07)))
asset.scene.joints.append(.free("box", child: box, pose: .translation(0.45, -0.3, 0.07)))
asset.scene.shapes.append(.init(name: "box", body: box, geometry: .box(halfExtents: SIMD3(repeating: 0.07))))

let content = try SimulationContent.asset(asset, name: "arm-push-box") { compiled in
    try KeyframeController(dofs: ["yaw", "shoulder", "elbow"].compactMap { compiled.dof(ofJoint: $0) },
                           keyframes: [JointKeyframe(time: 0, positions: [0, 0, 0]),
                                       JointKeyframe(time: 1, positions: [0.3, 0.6, 1.2]),
                                       JointKeyframe(time: 2, positions: [0.3, 1.0, 1.5]),
                                       JointKeyframe(time: 4, positions: [-1.0, 1.0, 1.5])])
}
let stage = try ViewerStage.session(content, backend: .metal, playing: true)
ViewerWindow.run(stage: stage, title: "arm-push-box")
```

What makes it short: names survive import (`Body.name`, `Joint.name`, `Shape.name`;
`SceneDescription.joint(named:)`), the compiled scene resolves a joint name to the per-world dof a
controller writes (`CompiledScene.dof(ofJoint:)`, `dofs(ofJoint:)`, `body(named:)`), the source
model's actuators are listed (`SceneDescription.actuators`: name, joint, dof, position / velocity
/ force, gear, control range), and any `SteelControl` controller (set-points, keyframes, a
closure) runs unchanged. `ImportedContentTests.testScriptedArmPushesTheBox` runs the same script
and checks the box moved. `CompiledSceneRunner` (`SteelDemos`) steps any compiled scene headless,
with producer contacts, for scripts and tests that do not want the viewer.

## The scene description

`SceneDescription` (SI units, +Z up, `simd_quatd`; Documentation in the source):

| Part | Fields |
| --- | --- |
| `bodies` | name, mass, inertia (3x3 about the COM in the body frame, need not be diagonal), centre of mass, world, gravity on/off, kinematic, free-body angular/linear damping, speed and depenetration caps |
| `joints` | name, kind (`revolute`, `prismatic`, `ball`, `fixed`, `free`, `distance`, `d6(linear:angular:)`, `cable`), parent (nil: world), child, `parentFrame`, `childFrame`, `dofs`, initial `position` / `velocity`, `isLoopClosure`, `mimic` |
| `Dof` | axis (joint frame), armature, `drive` (stiffness, damping, target position and velocity, `maxForce`), lower/upper limits, velocity limit, passive stiffness / spring reference / damping, Coulomb friction |
| `shapes` | name, body (nil: static), pose, geometry (`sphere`, `capsule`, `box`, `cylinder`, `cone`, `ellipsoid`, `convexHull`, `plane`), material (friction, restitution, torsional/rolling), gap, collision group, world (statics), display color and visibility |
| `excludedShapePairs` | shape pairs that never collide |
| `visuals` | drawn-only meshes (`TriangleMesh`) or shapes on a body or the world, with a color |
| `actuators` | the source model's actuators (informational) |
| `worldCount`, `timing`, `solver`, `gravity`, `camera` | worlds; frame duration and substeps; `SteelOptions` and articulated contact response; a suggested view |

Kinematics are Newton's, which is also the convention of URDF and MJCF once frames are placed:
`X_world_child = X_world_parent * parentFrame * J(q) * childFrame^-1`, `J(q)` a translation along
or a rotation about the dof axes. Coordinates per joint: revolute/prismatic 1, ball `qx qy qz qw`,
free `px py pz qx qy qz qw` (the child origin's world pose), D6 one per dof. A body's frame is
its origin frame; the compiler rotates the solver's body frame onto the inertia's principal axes
and maps everything back (`CompiledScene.bodyStates`, `descriptionFramePose`).

Trees are derived from the joints: every body must be the child of exactly one non-closure joint,
and each tree hangs from a world-rooted joint (a free joint makes a floating base). Joint order
does not matter. `isLoopClosure` joints close loops (ball and fixed are supported).
`replicated(worlds:)` turns a single-world description into N independent worlds (bodies, joints
and body shapes copied, statics shared, exclusions copied); the viewer's `--worlds` uses it.
`validate()` checks indices, lengths and numbers and names the element in a
`SceneDescriptionError`.

## Compiling

`SceneCompiler.compile(_:options:)`; `SceneCompileOptions(lenient:contacts:maxHullVertices:)`.

**Contact source** (`SceneContactSource`): `.automatic` (default) dry-runs the built-in mapping
and keeps Steel's built-in narrow phase when it represents the geometry exactly (spheres, boxes,
capsules, one per body at its origin, static shapes, the z = 0 ground); otherwise the scene goes to
SteelCollision's producer and `CompiledScene.contacts` holds a `RigidContactBinding`: the
collision scene, the solver-body to collision-body map, the per-world export identities and the
filter. The demos use the same binding (`DemoContacts(binding:)`), so there is one way to wire a
producer to the solver; `DemoSolver` and the viewer's session take it as is. `.builtIn` and
`.producer` force one path.

On the producer path:

| Description | Producer | Exactness |
| --- | --- | --- |
| sphere, capsule, box | analytic collider at the shape's pose in the body's (principal) frame | exact |
| several shapes per body, offset and rotated shapes | one collider each (compound bodies) | exact |
| cylinder (including barrel), cone, ellipsoid | analytic local support map | exact curved surfaces |
| convex hull, mesh | raw support vertices and indexed face polygons | CPU and Metal retain the full source hull by default. An explicit `maxHullVertices` rejects a larger hull in strict mode or reduces it from inside and reports the deviation in lenient mode |
| sampled heightfield | two convex triangle prisms per grid cell, in the terrain frame | preserves the sampled surface, finite boundary, source shape ID and collision filters |
| unbounded plane | analytic plane in the collider frame, with local +Z outward | exact for static and body-attached planes |
| bounded plane | zero-thickness rectangle in the local XY frame | Newton’s two authored half extents define its edges |
| friction, restitution per shape | per collider | exact |
| gap per shape | sum of the two authored distances at each pair’s physical witnesses | each collider sets its own generation distance |
| collision group | Newton's group rule per collider (`RigidCollisionFilter.newton`) | exact |
| world | export identity per collider; worlds replicate world 0 | exact for replicated topologies |
| excluded shape pairs | `excludedShapePairs` per collider, replicated per world | exact (Newton's parent/child filters arrive as exclusions) |
| torsional / rolling friction | per solver body (`SteelModel.bodyAngularFriction`); the static side of a contact counts as the ground's (Documentation/Friction.md) | exact for one value per body |
| friction / restitution combine | the solver options' `frictionCombine` / `restitutionCombine` (average, min, multiply, max) | exact |

### Historical importer limitations

The tables below record the original asset survey. For current coverage of joints, contacts and solver options, see the [Newton feature comparison](NewtonFeatureParity.md).

Strict mode throws `SceneCompileError.unsupported` naming a `SceneFeature` and the element; lenient
mode applies the approximation in brackets and lists it in `CompiledScene.issues`; features marked
"always" throw in both. These are solver (or ABI) gaps, ranked by the coverage below.

| `SceneFeature` | Rejected |
| --- | --- |
| `jointType` | D6 with more than one dof (always), cable (always), distance (lenient: free) |
| `freeJoint` | a free joint below its tree root |
| `articulationTopology` | a body that is the child of two tree joints or of none, joints forming a cycle (always) |
| `loopJoint` | closures other than ball/fixed (always); drives, limits, anisotropic armature/damping on closures |
| `multiDofDrive`, `multiDofLimit` | drives or finite limits on ball/free dofs |
| `mimic` | mimic joints |
| `jointFriction` | joint friction on a free or fixed joint, or non-finite / negative (always) |
| `passiveSpring`, `passiveDamping` | spring with a nonzero rest coordinate, anisotropic ball material, spring or damping on free/fixed joints |
| `driveEffortLimit` | a non-positive drive bound (always) |
| `kinematicBody` | kinematic bodies (lenient: simulated as dynamic) |
| `linearDamping` | nonzero linear damping |
| `angularDamping` | free bodies with different angular damping (lenient: the largest) |
| `speedCap` | finite per-body speed caps |
| `depenetrationCap` | per-body depenetration caps that differ |
| `shapeType`, `multipleShapes`, `shapeOffset`, `plane`, `collisionFilter` | built-in contacts only: geometry the built-in narrow phase cannot hold (lenient: dropped or a static box); `.automatic` moves such scenes to the producer |
| `contactGap` | different gaps (lenient: twice the largest) |
| `contactMaterial` | non-finite or negative torsional/rolling friction; shapes of one body (or static shapes, on the producer path) with different torsional/rolling friction, which the solver holds per body (lenient: the larger); restitution outside [0, 1] |
| `hullSize` | hulls above `maxHullVertices` (lenient: reduced from inside) |
| `worlds` | worlds with different structure or filters, world-specific static geometry that differs (always) |
| `solverOption` | (Newton adapter) a Steel option without an Steel counterpart at a non-default value |
| `malformed` | a description that fails `validate()` (always) |

## URDF

Conventions (ROS REP 103 and the URDF specification): X forward, Y left, Z up; metres, radians;
`rpy` is fixed-axis roll, pitch, yaw (`R = Rz(yaw) Ry(pitch) Rx(roll)`); a joint's `origin` is the
joint frame in the parent link frame and the child link frame is the joint frame; `axis` is in the
joint frame (default `1 0 0`); `inertial/origin` places the COM and rotates the inertia tensor's
frame, which the importer rotates into the link frame (`R I R^T`). The description uses the same
axes: nothing else converts.

| Supported | Mapping |
| --- | --- |
| `link`, `inertial` (`origin`, `mass`, `inertia`) | body; a link without `inertial` gets 1 g (reported) |
| `joint` `revolute`, `continuous`, `prismatic`, `fixed`, `floating`, `planar` | revolute (continuous: no limits), prismatic, fixed, free (compiler: roots only), D6 2+1 (the compiler rejects it) |
| `limit` lower/upper/velocity/effort | dof limits, velocity limit, drive bound and actuator control range |
| `dynamics/@damping`, `dynamics/@friction` | passive damping, Coulomb joint friction |
| `mimic` | `Joint.mimic` (the compiler rejects it) |
| `collision` / `visual` `box`, `sphere`, `cylinder`, `capsule` (common extension), `mesh` (OBJ, STL; `scale`; `package://` resolved against `Options.packages` or a folder of that name above the file) | shapes (meshes as convex hulls) / visuals (meshes as meshes) |
| `material` color (inline or named at the top level) | visual color |
| root link | welded to the world at `basePose`, or on a free joint (`base: .floating`) |
| (none in URDF) | `Options.drive`: position drives (default stiffness 400, damping 40) targeting the initial position; parent/child links never collide; robot self-collisions off by default (one negative collision group), `selfCollisions: true` turns them on; a ground plane |

Ignored and reported: `transmission`, `gazebo` and any other top-level
element, `calibration`, `safety_controller`, textures, unknown link elements.

## MJCF

Conventions (MuJoCo XML reference): Z up, metres; `compiler/@angle` is **degrees** unless
`radian` (euler, axisangle, hinge ranges, `ref`, `springref`); quaternions are written **w
first** (`quat="w x y z"`); `euler` follows `compiler/@eulerseq` (default `xyz`; lower case are
moving axes, upper case fixed); `axisangle`, `xyaxes` and `zaxis` are read too; body `pos` and
orientation are relative to the parent body; joints sit at `pos` with `axis` (default `0 0 1`) in
the body frame (`parentFrame = bodyPose * T(pos)`, `childFrame = T(pos)`); `fromto` places capsules,
cylinders and boxes between two points; `autolimits` (default true) turns a range into a limit.

| Supported | Mapping |
| --- | --- |
| `<include>` (recursive), `<default>` classes, `class`, `childclass` | inlined; class attributes under element attributes |
| `<compiler>` angle, eulerseq, meshdir/assetdir, autolimits, inertiafromgeom | as above |
| `<option>` gravity, timestep | gravity; substeps of a 1/60 s frame (reported) |
| `<worldbody>` tree, `<body>` | bodies; a body without joints is welded to its parent |
| `<inertial>` mass, pos, quat, `diaginertia`, `fullinertia` | mass properties (rotated into the body frame) |
| inertia from geoms when `<inertial>` is absent | density (default 1000) or `mass`; closed meshes by their volume, open ones by their hull |
| `<joint>` hinge, slide, ball, free; `<freejoint>` | revolute, prismatic, ball, free; range, limited, damping, armature, stiffness, springref, ref, frictionloss (Coulomb joint friction) |
| several joints in one body | a chain through massless frames (reported) |
| `<geom>` plane, sphere, capsule, cylinder, box, ellipsoid, mesh (OBJ, STL; collision as hull, drawn as the mesh) | shapes; friction (slide, and torsional/rolling with condim > 3), margin -> gap, rgba / material color; contype = conaffinity = 0 -> drawn only |
| `<actuator>` `position` (kp, kv, forcerange), `velocity` (kv), `motor` (gear, ctrlrange) on joints | position or velocity drives on the dof; motors are listed as force actuators |
| `<equality>` `connect` and `weld` | body or named site endpoints, explicit weld reference position/orientation and initial enabled state. A zero torque scale leaves rotation free. |
| `<equality><joint>` between scalar joints | toggleable mimic with constant and linear polynomial terms, including slide scaling |
| `<contact><exclude>` | shape-pair exclusions; parent and child bodies never collide (MuJoCo's default) |
| base option | as authored, `fixed` (the first top-level body's free joint removed) or `floating` (one added) |

Ignored and reported: `<sensor>`, `<tendon>`, `<keyframe>`, `<visual>`, `<size>`, `<statistic>`,
`<extension>`; sites, cameras, lights; ball
joint cone limits, `solref`/`solimp`/`priority`/`solmix`, contype/conaffinity bitmasks other than
0/0 and 1/1 (collide as the default), `general`, `muscle`, `cylinder`, `adhesion` actuators,
tendon/site/body transmissions, `joint`/`tendon` equalities, inactive equalities, `relpose`,
explicit `<pair>`s, height fields and SDF geoms, textures and skins, `mocap` (simulated as an
ordinary body). A mesh geom with an explicit `pos`/`quat` is placed relative to the mesh file's
coordinates (MuJoCo first recentres a mesh on its inertial frame; reported). `coordinate="global"`
is an error.

## USD

`USDAImporter` reads text USD layers (`.usda`) natively: a tokenizer and prim-tree parser, then the
UsdPhysics schema by its attribute names:

| Prim / schema | Attributes read |
| --- | --- |
| stage | `metersPerUnit` (fallback 0.01, UsdGeom's), `kilogramsPerUnit`, `upAxis` (fallback Y, rotated to Z) |
| any `Xformable` | `xformOpOrder` with `xformOp:translate`, `xformOp:orient` (written `(w, x, y, z)`), `xformOp:rotateXYZ`/`rotateZYX`/`rotateX`/`Y`/`Z` (degrees), `xformOp:scale` (folded into geometry sizes), `xformOp:transform` |
| `PhysicsScene` | `physics:gravityDirection`, `physics:gravityMagnitude` |
| `PhysicsRigidBodyAPI` | `physics:rigidBodyEnabled`, `physics:kinematicEnabled`, `physics:velocity`, `physics:angularVelocity` (degrees/s) |
| `PhysicsMassAPI` | `physics:mass`, `physics:density`, `physics:centerOfMass`, `physics:diagonalInertia`, `physics:principalAxes`; without mass, from the collision shapes |
| `PhysicsCollisionAPI` on `Cube` (`size`), `Sphere` (`radius`), `Capsule`, `Cylinder`, `Cone` (`radius`, `height`, `axis`), `Mesh` (`points`, `faceVertexCounts`, `faceVertexIndices`), `Plane` (`axis`) | shapes on the nearest rigid-body ancestor, static without one; `physics:collisionEnabled`; meshes as their convex hull whatever `physics:approximation` says (reported) |
| `material:binding:physics` -> `PhysicsMaterialAPI` | `physics:dynamicFriction`, `physics:restitution` (`physics:staticFriction` reported: one coefficient) |
| `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`, `PhysicsSphericalJoint`, `PhysicsFixedJoint` | `physics:body0`, `physics:body1`, `physics:localPos0/1`, `physics:localRot0/1`, `physics:axis`, `physics:lowerLimit`/`upperLimit` (degrees for revolute), `physics:jointEnabled`, `physics:excludeFromArticulation` (a loop closure), `physics:collisionEnabled`; the initial coordinate reproduces the authored body poses |
| `PhysicsDriveAPI:angular` / `:linear` | `drive:*:physics:stiffness`, `damping` (per degree converted to per radian), `targetPosition`, `targetVelocity`, `maxForce`; `type = "acceleration"` is applied as a force drive (reported) |
| geometry without `PhysicsCollisionAPI` | visuals (`primvars:displayColor`) |
| rigid bodies no joint holds | free joints at their authored pose |

Not read, and why: binary `.usdc` and `.usdz` (a typed error says to convert with `usdcat`;
ModelIO can read their geometry and transforms but not the UsdPhysics schema, so it would give
meshes without bodies, joints or drives); composition (references, payloads, inherits,
specializes, variants, sublayers: reported per prim; `over` and `class` prims are skipped);
generic `PhysicsJoint` D6 joints with `PhysicsLimitAPI`, `PhysicsDistanceJoint`,
`PhysicsFilteredPairsAPI`, `PhysicsCollisionGroup`, articulation-level settings and the PhysX
schemas (unread physics attributes are reported); time samples (the default value is used);
`!resetXformStack!` (parent transforms are kept).

**The Python `usd-core` route** (for the C/Python owner): `pxr.Usd` composes a stage (references,
payloads, variants, binary layers) and `pxr.UsdPhysics` gives typed access to the same schema
(`UsdPhysics.RigidBodyAPI`, `MassAPI` with `ComputeMassProperties`, `CollisionAPI`,
`MeshCollisionAPI`, `RevoluteJoint`/`PrismaticJoint`/`SphericalJoint`/`FixedJoint`/`Joint` with
`LimitAPI` per axis, `DriveAPI`, `ArticulationRootAPI`, `FilteredPairsAPI`, `CollisionGroup`, and
`UsdPhysics.LoadUsdPhysicsFromRange`, which parses a whole stage into rigid bodies, shapes and joints
in one call). A Python importer built on it would add composition, `.usdc`/`.usdz`, collision
groups and filtered pairs, D6 joints (rejected by the compiler unless one dof), and exact
world-space transforms through `UsdGeom.XformCache`; it would build the same description through
the C API once that accepts one (request below). It needs the optional `usd-core` wheel (about
100 MB).

## Newton scene folders (optional interop)

The folders Newton exports for steel-webgpu (Documentation/SceneFormat.md) enter through an
adapter that depends on the main targets, never the reverse:

| Separable file set | What |
| --- | --- |
| `Sources/SteelSceneIO/` | the folder reader (now also decoding the conformance exporter's `worlds`, `joints.qd`, `shapes[].box`, `bodies.linear_damping`) |
| `Sources/SteelNewtonScene/` | `NewtonSceneConversion` (type codes, sentinels, solver-option names via `SolverOptionsMapping.swift`, visuals), `SceneCompiler.compile(SteelScene)` and the `newtonJointQ`-style names, `BakedTargetPlayback` |
| `Tests/SteelSceneIOTests/`, `Tests/SteelNewtonSceneTests/` | reader tests, golden replays, Newton compiler tests, baked targets, the external scene corpus |
| `Conformance/` | goldens, tolerances, exporter scripts |
| `Viewer/Sources/SteelViewerNewton/`, `Viewer/Tests/SteelViewerNewtonTests/` | `steel-viewer scene`, registered by one line in `Viewer/Sources/steel-viewer/main.swift` |
| `Package.swift` lines | the `SteelSceneIO`, `SteelNewtonScene` products and targets and their test targets; in `Viewer/Package.swift` the `SteelViewerNewton` target, its test target and the executable's dependency on it |

Moving them out leaves every other target building: nothing in SteelScene, SteelAssets,
SteelDemos, SteelControl, SteelC or the viewer's `SteelViewer` imports `SteelSceneIO`.

The conversion keeps indices (body, joint and shape `i` stay `i`) and Newton's coordinate and dof
layout, so `CompiledScene`'s maps read as Newton `joint_q`, `joint_qd`, `body_q`. The adapter maps finite-effort drives, joint friction, contact dimensions and torsional
patch radii. Joint limits, velocity limits and restitution follow their individual solver switches.
The adapter records options that a selected runtime cannot represent. The feature table lists
the available routes and their restrictions. [Newton feature comparison](NewtonFeatureParity.md)
Several world-rooted trees inside one Newton
articulation (linkages) compile as separate trees.

### Historical coverage of 42 exported scenes

The [current qualification](ParityQualification.md) covers the expanded scene set, strict import and both native stepping paths. The table below records the November 13 baseline.

`SteelNewtonSceneTests/SceneCorpusCoverageTests` (opt-in): `STEEL_WEBGPU_SCENES=<steel-webgpu>/assets/scenes
swift test -c release -Xswiftc -enable-testing --filter SceneCorpusCoverageTests`
(`STEEL_COVERAGE_OUT=<file>` writes the table). Each scene is loaded, compiled strictly (first
unsupported feature) and leniently (approximations), and stepped 120 frames from the lenient
compilation on the CPU oracle and on Metal serial (`CompiledSceneRunner`, no controller: drives
hold their initial targets). Release build, Apple M-series, 2026-11-13.

| Scene | Loads | Strict compile (first unsupported feature) | Contacts | Lenient compile (approximations) | CPU, 120 frames | Metal serial, 120 frames |
| --- | --- | --- | --- | --- | --- | --- |
| `air_hockey` | yes | `driveEffortLimit` (joints[1].effort) | producer | `driveEffortLimit` x6 | ok (0.0 s) | ok (0.5 s) |
| `balance_board` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `driveEffortLimit` x9, `hullSize` x8, `mimic`, `solverOption` | ok (0.0 s) | ok (0.9 s) |
| `beer_pong` | yes | `driveEffortLimit` (joints[2].effort) | producer | `contactGap`, `driveEffortLimit` x9, `mimic` | ok (0.0 s) | ok (0.6 s) |
| `body_limits` | yes | `speedCap` (bodies[1] (body_1).maxLinearSpeed) | built-in | `angularDamping`, `speedCap` x2 | ok (0.0 s) | ok (0.4 s) |
| `bolt_sweep` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `driveEffortLimit` x6, `solverOption` x3 | ok (1.3 s) | ok (9.6 s) |
| `bounce` | yes | yes | built-in | exact | ok (0.0 s) | ok (0.2 s) |
| `box_turn` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactGap`, `driveEffortLimit` x16, `mimic` x2 | ok (0.0 s) | ok (0.7 s) |
| `brick_pour` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactGap`, `driveEffortLimit` x6, `hullSize` x90 | ok (1.1 s) | ok (14.3 s) |
| `card_house` | yes | yes | built-in | exact | ok (0.3 s) | ok (2.9 s) |
| `cereal` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `driveEffortLimit` x8, `mimic`, `solverOption` x2 | ok (13.9 s) | ok (51.9 s) |
| `compliance` | yes | `solverOption` (solver.contact_compliance) | built-in | `solverOption` | ok (0.0 s) | ok (0.3 s) |
| `cup_unpacking` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `contactMaterial` x8, `driveEffortLimit` x8, `hullSize`, `solverOption` | ok (1.7 s) | ok (10.5 s) |
| `d6` | yes | `jointType` (joints[0] (joint_1).kind) | - | no: `jointType` (joints[0] (joint_1).kind) | - | - |
| `dominoes` | yes | yes | built-in | exact | ok (25.0 s) | ok (53.7 s) |
| `drawer_fork` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `driveEffortLimit` x9, `hullSize` x2, `mimic`, `solverOption` x3 | ok (0.2 s) | ok (2.3 s) |
| `drives` | yes | yes | producer | exact | ok (0.0 s) | ok (0.3 s) |
| `dumbbells` | yes | `solverOption` (solver.enable_torsional_rolling_friction) | producer | `solverOption` x2 | ok (0.0 s) | ok (0.5 s) |
| `hand_stairs` | yes | `solverOption` (solver.contact_warmstart) | producer | `driveEffortLimit` x20, `hullSize` x21, `solverOption` | ok (0.0 s) | ok (1.3 s) |
| `incline` | yes | yes | built-in | exact | ok (0.1 s) | ok (0.7 s) |
| `jenga` | yes | `solverOption` (solver.contact_warmstart) | producer | `driveEffortLimit` x9, `mimic`, `solverOption` | ok (0.2 s) | ok (1.6 s) |
| `kinematic` | yes | `kinematicBody` (bodies[0] (body_0).kinematic) | built-in | `kinematicBody` | ok (0.1 s) | ok (1.3 s) |
| `lava_fall` | yes | `solverOption` (solver.friction_anchor_beta) | producer | `contactGap`, `solverOption` | ok (5.9 s) | ok (78.5 s) |
| `linkages` | yes | `mimic` (joints[1] (joint_2).mimic) | - | no: `loopJoint` (joints[6] (joint_7)) | - | - |
| `load_friction` | yes | `jointFriction` (solver.enable_joint_friction) | producer | `jointFriction` | ok (0.0 s) | ok (0.8 s) |
| `overlap` | yes | yes | built-in | exact | ok (0.4 s) | ok (6.7 s) |
| `pelican_bicycle` | yes | `solverOption` (solver.friction_anchor_beta) | producer | `contactGap`, `driveEffortLimit` x9, `solverOption` | ok (0.1 s) | ok (3.8 s) |
| `plate_rack` | yes | `driveEffortLimit` (joints[2].effort) | producer | `contactGap`, `contactMaterial` x8, `driveEffortLimit` x9, `hullSize` x3 | ok (0.2 s) | ok (2.8 s) |
| `ragdoll` | yes | `jointType` (joints[1] (joint_2).kind) | - | no: `jointType` (joints[1] (joint_2).kind) | - | - |
| `ratio_stack` | yes | `solverOption` (solver.nesterov_momentum) | built-in | `solverOption` | ok (0.1 s) | ok (1.2 s) |
| `rods` | yes | `solverOption` (solver.friction_mode) | built-in | `solverOption` | ok (0.0 s) | ok (1.2 s) |
| `sleeping` | yes | yes | built-in | exact | ok (0.4 s) | ok (5.0 s) |
| `spin_roll` | yes | `contactMaterial` (shapes[3].condim) | built-in | `contactMaterial` x2 | ok (0.0 s) | ok (0.9 s) |
| `spinning_top` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactGap`, `driveEffortLimit` x9, `hullSize`, `mimic` | ok (0.0 s) | ok (1.3 s) |
| `toaster` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `contactMaterial` x8, `driveEffortLimit` x8, `hullSize` x38, `mimic`, `passiveSpring` x2, `solverOption` | ok (0.1 s) | ok (2.7 s) |
| `torsion` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactMaterial` x2, `driveEffortLimit` x4 | ok (0.0 s) | ok (1.6 s) |
| `toy_piano` | yes | `solverOption` (solver.contact_warmstart) | producer | `driveEffortLimit` x26, `hullSize` x21, `passiveSpring` x20, `solverOption` | fails: convex query failed for colliders 27 and 54: didNotConverge(stage: SteelCollision.ConvexNarrowPhase.Stage.gjk) | ok (2.9 s) |
| `toy_train` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactGap`, `driveEffortLimit` x6, `hullSize` x8 | ok (0.0 s) | ok (1.9 s) |
| `toy_well` | yes | `solverOption` (solver.contact_warmstart) | producer | `contactGap`, `driveEffortLimit` x8, `solverOption` x2 | ok (0.0 s) | fails: articulation 1 joint count 47 exceeds the Metal kernel cap (32) |
| `trebuchet` | yes | `solverOption` (solver.nesterov_momentum) | producer | `solverOption` | ok (1.4 s) | ok (5.5 s) |
| `vel_limit` | yes | yes | producer | exact | ok (0.0 s) | ok (0.9 s) |
| `viaduct_kit` | yes | `driveEffortLimit` (joints[1].effort) | producer | `contactGap`, `driveEffortLimit` x9, `hullSize`, `mimic` | ok (0.1 s) | ok (1.4 s) |
| `wrecking_ball` | yes | `solverOption` (solver.nesterov_momentum) | producer | `contactGap`, `driveEffortLimit` x8, `hullSize` x7, `jointFriction` x2, `solverOption` | ok (0.4 s) | ok (8.5 s) |

42 scenes: 42 load, 8 compile strictly, 39 compile leniently, 38 step on the CPU, 38 step on Metal.

First strict rejection, by feature: `solverOption` 18, `driveEffortLimit` 9, `jointType` 2, `contactMaterial` 1, `jointFriction` 1, `kinematicBody` 1, `mimic` 1, `speedCap` 1

Scenes approximated or rejected per feature (lenient): `driveEffortLimit` 21, `solverOption` 18, `contactGap` 17, `hullSize` 12, `mimic` 9, `contactMaterial` 5, `jointFriction` 2, `jointType` 2, `passiveSpring` 2, `angularDamping` 1, `kinematicBody` 1, `loopJoint` 1, `speedCap` 1

Reading it: "Contacts" says where the lenient compilation takes contacts from; 28 of the 39
compiled scenes need the producer. The two step failures are not compiler gaps: toy_piano's CPU
run stops at a convex query the CPU narrow phase does not converge on (Metal runs it), and
toy_well has a 47-joint articulation above the Metal kernel cap of 32 (the CPU runs it). No scene
went non-finite.

Solver and ABI gaps ranked by the scenes they touch (lenient column; a scene can count under
several):

| Gap | Feature | Scenes | Owner |
| --- | --- | --- | --- |
| Steel's augmented drive with a finite effort limit (clamps only the explicit part) | `driveEffortLimit` | 21 | solver |
| Steel algorithm switches (`contact_warmstart`, `nesterov_momentum`, `friction_anchor_beta`, `friction_mode`, `contact_compliance`, `enable_torsional_rolling_friction`) | `solverOption` | 18 | solver |
| Per-shape contact gap | `contactGap` | 17 | collision + ABI |
| Hulls above 64 vertices on the CPU narrow phase (Metal takes 256) | `hullSize` | 12 | collision |
| Mimic joints | `mimic` | 9 (blocks linkages strictly) | solver |
| Torsional / rolling friction (`condim >= 4`, torsion radius) | `contactMaterial` | 5 | solver + ABI |
| D6 joints with several dofs | `jointType` | 2 (d6, ragdoll: not compiled) | solver |
| Joint Coulomb friction | `jointFriction` | 2 | solver |
| Springs with a nonzero rest coordinate | `passiveSpring` | 2 | solver |
| Revolute loop closures | `loopJoint` | 1 (linkages: not compiled) | solver |
| Kinematic bodies with a prescribed twist | `kinematicBody` | 1 | solver |
| Per-body speed caps; per-free-body angular damping | `speedCap`, `angularDamping` | 1 each | solver |
| More than 32 joints per articulation on Metal | (runtime) | 1 (toy_well) | solver |
| CPU convex query convergence | (runtime) | 1 (toy_piano) | collision |

Before this work 6 scenes compiled strictly (bounce, card_house, dominoes, incline, overlap,
sleeping); now 8 (drives and vel_limit, whose shapes sit off their body origins, join). In
lenient mode the old compiler dropped every cylinder, mesh, convex mesh, extra and offset shape
and replaced offset ground planes by boxes: the 28 producer scenes ran without most of their
collision geometry.

## How visuals reach the viewer

`VisualScene(description:compiled:)` (`Viewer/Sources/SteelViewer/DescriptionVisuals.swift`):
the description's visuals (meshes as meshes, shapes analytically: cylinders and cones as 32-sided
solids, hulls flat-shaded) attached to the solver's bodies, moved into the principal-axis body
frames; bodies without visuals show their visible collision shapes in their colors; bodies with
neither, their inertia box; a static plane at z = 0 facing up becomes the renderer's ground plane.
Worlds after the first are drawn as instances of world 0 on a grid. Importers put URDF `visual`,
MJCF mesh geoms and visual-only geoms, and USD non-colliding geometry in `visuals`.

## Commands

```bash
swift build --build-tests
swift test --filter "SteelSceneTests|SteelAssetsTests"                 # description, compiler, importers
swift test --filter "SteelSceneIOTests|SteelNewtonSceneTests"           # Newton interop and goldens

cd Viewer   # see Documentation/Viewer.md for STEEL_METAL_PATH / METAL_SIM_RENDERER_PATH in worktrees
swift run -c release steel-viewer urdf ../Tests/SteelAssetsTests/Fixtures/two_link_arm.urdf --worlds 4
swift run -c release steel-viewer mjcf ../Tests/SteelAssetsTests/Fixtures/hopper.xml --fixed
swift run -c release steel-viewer usd ../Tests/SteelAssetsTests/Fixtures/pendulum_and_cube.usda
swift run -c release steel-viewer scene <steel-webgpu>/assets/scenes/box_turn --worlds 2 --headless --frames 120 --output box_turn.png
swift run -c release arm-push-box
```

## Historical component requests from the November 13 survey

- **Solver (SteelMetal)**, ranked by the scenes they block (coverage above): Steel's augmented drive
  with a finite effort limit (clamp only the explicit part; 21 scenes); the Steel algorithm switches
  `contact_warmstart`, `nesterov_momentum`, `friction_anchor_beta`, `friction_mode`,
  `contact_compliance`, `enable_torsional_rolling_friction` (18); mimic joints (9); torsional and
  rolling friction in the contact ABI (5); joint Coulomb friction (2); multi-dof D6 joints (2:
  d6, ragdoll); revolute loop closures (1: linkages); kinematic bodies with a prescribed twist (1);
  per-body speed caps (1); per-body linear damping; nonzero spring rest coordinates (2: toaster,
  toy_piano). The Metal kernel cap of 32 joints per articulation stops toy_well (47 joints) on
  Metal. Massless intermediate bodies (MJCF multi-joint chains) rely on composite inertia; a
  check that Steel handles a zero-mass link with zero inertia in every path would help.
- **Collision (SteelCollision)**: the CPU convex narrow phase accepts at most 64 hull vertices
  (`ConvexNarrowPhase.maximumHullVertices`) against 256 on Metal, which is why the default hull
  budget is 64; and it fails GJK on toy_piano (colliders 28 and 54, `didNotConverge(stage: gjk)`)
  where Metal succeeds. Per-shape gaps (Collision.md §11 item 3) would remove `contactGap` from 17
  scenes. Friction and restitution combine modes other than average are supported by the
  producer, but `SolverOptionsMapping` (friction owner) still rejects them.
- **C/Python** (done in the integration): `steel_model_load` imports URDF, MJCF and USDA into a
  `SceneDescription` that each `steel_sim_create` compiles with `SceneCompiler` (the model handle
  keeps the description, not a link list), so libSteelC, the viewer and Swift scripts share one
  compile path; `sm.load` returns it with `import_report`. A C description covering everything
  `SceneDescription` holds (loop closures, D6, per-shape gaps) would let Python build any scene;
  a Python USD importer on `usd-core` could then fill it.
