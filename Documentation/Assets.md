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
filter. The viewer passes this binding to the solver directly. `.builtIn` and
`.producer` force one path.

On the producer path:

| Description | Producer | Exactness |
| --- | --- | --- |
| sphere, capsule, box | analytic collider at the shape's pose in the body's (principal) frame | exact |
| several shapes per body, offset and rotated shapes | one collider each (compound bodies) | exact |
| cylinder (including barrel), cone, ellipsoid | analytic local support map | exact curved surfaces |
| convex hull, mesh | raw support vertices and indexed face polygons | CPU and Metal retain the full source hull by default. An explicit `maxHullVertices` rejects a larger hull in strict mode or reduces it from inside and reports the deviation in lenient mode |
| sampled heightfield | not supported | rejected; model terrain as convex pieces |
| unbounded plane | analytic plane in the collider frame, with local +Z outward | exact for static and body-attached planes |
| bounded plane | zero-thickness rectangle in the local XY frame | Newton’s two authored half extents define its edges |
| friction, restitution per shape | per collider | exact |
| gap per shape | sum of the two authored distances at each pair’s physical witnesses | each collider sets its own generation distance |
| collision group | Newton's group rule per collider (`RigidCollisionFilter.newton`) | exact |
| world | export identity per collider; worlds replicate world 0 | exact for replicated topologies |
| excluded shape pairs | `excludedShapePairs` per collider, replicated per world | exact (Newton's parent/child filters arrive as exclusions) |
| torsional / rolling friction | per solver body (`SteelModel.bodyAngularFriction`); the static side of a contact counts as the ground's (Documentation/Friction.md) | exact for one value per body |
| friction / restitution combine | the solver options' `frictionCombine` / `restitutionCombine` (average, min, multiply, max) | exact |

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
| `<geom>` plane, sphere, capsule, cylinder, box, ellipsoid, mesh (OBJ, STL; collision as hull, drawn as the mesh) | shapes; friction (slide, and torsional/rolling with condim > 3), gap -> gap, margin -> surface margin, rgba / material color; contype = conaffinity = 0 -> drawn only |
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
| `PhysicsCollisionAPI` on `Cube` (`size`), `Sphere` (`radius`), `Capsule`, `Cylinder`, `Cone` (`radius`, `height`, `axis`), `Mesh` (`points`, `faceVertexCounts`, `faceVertexIndices`), `Plane` (`axis`) | shapes on the nearest rigid-body ancestor, static without one; `physics:collisionEnabled`; meshes as convex hulls by default or distance fields with `steel:sdfResolution` |
| `material:binding:physics` -> `PhysicsMaterialAPI` | `physics:dynamicFriction`, `physics:restitution` (`physics:staticFriction` reported: one coefficient) |
| `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`, `PhysicsSphericalJoint`, `PhysicsFixedJoint` | `physics:body0`, `physics:body1`, `physics:localPos0/1`, `physics:localRot0/1`, `physics:axis`, `physics:lowerLimit`/`upperLimit` (degrees for revolute), `physics:jointEnabled`, `physics:excludeFromArticulation` (a loop closure), `physics:collisionEnabled`; the initial coordinate reproduces the authored body poses |
| `PhysicsDriveAPI:angular` / `:linear` | `drive:*:physics:stiffness`, `damping` (per degree converted to per radian), `targetPosition`, `targetVelocity`, `maxForce`; `type = "acceleration"` is applied as a force drive (reported) |
| geometry without `PhysicsCollisionAPI` | visuals (`primvars:displayColor`) |
| rigid bodies no joint holds | free joints at their authored pose |

To select the mesh collision producer, author `custom int steel:sdfResolution` (8–256 cells on
the largest dimension) on a colliding mesh. `custom float steel:sdfPadding` sets the grid padding in
stage length units. The collision shape retains the original mesh, including cavities. Native
code can also build a `MeshSDF` and use `SceneDescription.Geometry.meshSDF` directly.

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
| `Tests/SteelSceneIOTests/`, `Tests/SteelNewtonSceneTests/` | reader tests, Newton compiler tests, baked targets, the external scene corpus |
| `Viewer/Sources/SteelViewer/NewtonSceneFolderLoader.swift` | Loads scene folders for the viewer and gallery. |

Tests that use reference scenes exported by Newton read them from the directory set in `STEEL_GOLDEN_ROOT`.

The conversion keeps indices (body, joint and shape `i` stay `i`) and Newton's coordinate and dof
layout, so `CompiledScene`'s maps read as Newton `joint_q`, `joint_qd`, `body_q`. The adapter maps finite-effort drives, joint friction, contact dimensions and torsional
patch radii. Joint limits, velocity limits and restitution follow their individual solver switches.
The adapter records options that a selected runtime cannot represent. The feature table lists
the available routes and their restrictions. [Newton feature comparison](NewtonFeatureParity.md)
Several world-rooted trees inside one Newton
articulation (linkages) compile as separate trees.

### External scene coverage

Run the corpus checks against a separate steel-webgpu checkout:

```sh
STEEL_WEBGPU_SCENES=/path/to/steel-webgpu/assets/scenes swift test -c release --filter SceneCorpusCoverageTests
```

Set `STEEL_COVERAGE_SCENES` to a comma-separated list to limit the run, or `STEEL_COVERAGE_OUT` to write the report.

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
```
