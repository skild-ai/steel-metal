# Newton scene folders

A folder contains `scene.json` and `scene.bin`. The JSON describes bodies, joints, collision shapes, solver settings and playback. Large arrays live in the binary file. Visual and collision meshes and textures may also refer to files shared between folders, so preserve the relative paths when moving scenes. [Example folder](../Tests/AssetsTests/Fixtures/d6) · [Swift reader](../Sources/Assets/Newton/IO)

| Field | Convention |
| --- | --- |
| `fps`, `substeps`, `iterations` | Frame rate, substeps per frame and solver sweeps per substep. The nominal substep lasts `1 / (fps × substeps)` seconds. |
| `bodies` | SI units. Pose is the world transform of the body origin, stored as xyz followed by a quaternion in xyzw order. Center of mass is in the body frame. Inertia is about that center. |
| `joints` | Parent and child body indices, attachment frames, axes and coordinate/DOF ranges. The child transform is `worldFromParent × X_p × jointMotion(q) × inverse(X_c)`. D6 linear axes precede angular axes. |
| `shapes`, `filters`, `visuals` | Collider geometry, material and local pose. `MESH` shapes may carry triangle mesh data (`mesh`, with optional `sdf_resolution` and `sdf_padding`) to cook a `MeshSDF` ([Mesh SDF grid](#mesh-sdf-grid)). A `MESH` shape without `mesh` collides as its `hull`, which fills the mesh's holes and cavities. [Hull-only mesh colliders](#hull-only-mesh-colliders) Filters exclude pairs of shape indices. Visuals are separate rendering geometry. |
| `worlds` | Optional assignments of bodies, joints and articulations. World −1 denotes global entities. |
| `solver` | Optional Newton settings. Import checks whether the chosen solve path can represent them. [Newton feature parity](NewtonFeatureParity.md) |

A binary reference such as `{"off": 32, "n": 6}` starts at byte 32 and spans six four-byte elements, ending at byte 56. The field determines whether those elements are little-endian float32 or uint32. Offsets must be four-byte aligned and the range must fit the file. [Binary reader](../Sources/Assets/Newton/IO/SceneBinary.swift)

## Saving an imported model from Swift

Import a model and write its initial scene to a new folder in an existing directory:

```swift
import Assets

let scene = try MJCFImporter().load(modelURL).scene
try SceneFolderWriter.write(scene, to: destinationURL)
let saved = try SteelScene.load(from: destinationURL)
```

You can move the resulting folder as a unit. The writer embeds visual triangles and convex hulls in
`scene.bin`, including geometry that came from an external mesh. It keeps shape and visual colors,
local transforms, joint coordinates and velocities, body poses and the initial camera. It only
publishes the new folder after validating its contents. An existing destination is preserved.

The initial writer supports a single serial world with boxes, planes, spheres, capsules, cylinders and convex hulls. Curved colliders carry their analytic dimensions and a fallback hull. Mesh visuals are embedded. The optional `steel_metal_actuators` metadata records the names, joint and DOF indices, kinds, gears and control ranges of imported actuators. Their physical drives are stored in the standard joint arrays. Unsupported geometry, source equality records and passthrough bodies produce an error. This API exports an initial configuration.

The writer stores the clock, iterations, joint drive/limit settings, `baumgarte`, `contact_speculative_scale`,
`velocity_limit_activation_fraction` and `contact_warmstart` in the standard Newton fields.
The optional top-level `steel_metal_solver` object records `frictionModel`, `impactModel`
and `massMatrixRelativeLoad`. Additional entries preserve authored options that differ from the settings obtained
by reading the standard fields. Keys match the Swift option names. A null clears an optional value and
`"Infinity"` denotes an unbounded gap. Direct Metal folder imports restore these settings and reject unknown keys. An `integrator` entry from
earlier folders is accepted only as `"semiImplicitEuler"`, the one integrator left. Folders without the
extension keep their existing Newton defaults.

Texture references, UVs and baked playback belong to
the source format and are currently absent from `SceneDescription`. Saving from that description
preserves the mesh geometry and color only. The MJCF importer currently ignores texture assets.

## Saving an existing Newton folder with its textures

```swift
try SceneFolderWriter.write(from: sourceFolder, to: destinationURL)
```

This overload copies `scene.bin` and the files referenced by `shapes[].mesh` and
`visuals[].mesh`. It keeps mesh and texture bytes, UVs, baked playback, and additional JSON
metadata. Copied asset references point inside the destination. Textures on inline meshes and on
external meshes both resolve relative to the original scene folder.

For an exporter that shares meshes or textures between sibling scenes, pass the common directory
as `assetRoot`. By default, the allowed root is the source scene folder. Absolute paths and
references resolving outside the selected root are rejected.

```swift
try SceneFolderWriter.write(from: sourceFolder, to: destinationURL, assetRoot: libraryFolder)
```

## Mesh SDF grid

A `MESH` shape with `mesh` data cooks its distance field on the reference engine's grid:

- the domain is the mesh bounds grown by `sdf_padding` (metres, default 0.01) on every side;
- the target cell is the domain's longest side divided by `sdf_resolution` (8 to 256, default 96);
- each axis has `ceil(extent / cell) + 1` samples spread evenly across its extent, so samples sit on the
  domain faces.

These are the reference engine's `sdf_max_resolution` and SDF margin, so the same settings give the same cell size
and sample positions. The largest grid is 257 x 257 x 257 samples, whatever the padding. USD meshes use the same
grid for `steel:sdfResolution` and `steel:sdfPadding`.

## Hull-only mesh colliders

The reference engine collides a `MESH` shape as its concave triangle mesh. Without the triangle data, import uses the shape's convex hull instead, so a peg can no longer enter a hole and a cup's cavity is solid. The data cannot tell a deliberately convex piece from a mesh whose triangles were not exported, so every such shape is reported. Import records one `meshHull` entry at `shapes` per scene, such as `26 mesh colliders have no triangle data and collide as their convex hulls, which fills holes and cavities: shapes [22...47]`. The entry appears in strict and lenient mode alike, in `CompiledScene.issues`, `ColoredSceneInput.issues` and Python's `model.import_report`, and it never fails the import. The viewer lists it in its notes and `steel-bench` prints it to stderr at load. Export the triangle data (`mesh`) where the concave shape matters. Export a deliberately convex piece as `CONVEX_MESH`, which is not reported.

## Baked targets

`targets` stores row-major float32 position targets sampled at 60 Hz. `target_frames` counts rows and `driven` counts driven DOFs. Playback maps columns in articulation order, skipping standalone free bodies. Held targets use the preceding sample. Interpolated targets are sampled at the substep midpoint. [Playback implementation](../Sources/Assets/Newton/Conversion/BakedTargetPlayback.swift)

For the complete field definitions, see the [scene document](../Sources/Assets/Newton/IO/SceneDocument.swift), [body and joint arrays](../Sources/Assets/Newton/IO/SceneArrays.swift) and [solver option types](../Sources/Assets/Newton/IO/SceneSolverOptions.swift).
