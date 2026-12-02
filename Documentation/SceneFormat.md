# Newton scene folders

A folder contains `scene.json` and `scene.bin`. The JSON describes bodies, joints, collision shapes, solver settings and playback. Large arrays live in the binary file. Visual and collision meshes and textures may also refer to files shared between folders, so preserve the relative paths when moving scenes. [Example folder](../Tests/AssetsTests/Fixtures/d6) · [Swift reader](../Sources/Assets/Newton/IO)

| Field | Convention |
| --- | --- |
| `fps`, `substeps`, `iterations` | Frame rate, substeps per frame and solver sweeps per substep. The nominal substep lasts `1 / (fps × substeps)` seconds. |
| `bodies` | SI units. Pose is the world transform of the body origin, stored as xyz followed by a quaternion in xyzw order. Center of mass is in the body frame. Inertia is about that center. |
| `joints` | Parent and child body indices, attachment frames, axes and coordinate/DOF ranges. The child transform is `worldFromParent × X_p × jointMotion(q) × inverse(X_c)`. D6 linear axes precede angular axes. |
| `shapes`, `filters`, `visuals` | Collider geometry, material and local pose. `MESH` shapes may carry triangle mesh data (`mesh`, with optional `sdf_resolution` and `sdf_padding`) to cook a `MeshSDF`. A `MESH` shape without `mesh` collides as its `hull`, which fills the mesh's holes and cavities. [Hull-only mesh colliders](#hull-only-mesh-colliders) Filters exclude pairs of shape indices. Visuals are separate rendering geometry. |
| `worlds` | Optional assignments of bodies, joints and articulations. World −1 denotes global entities. |
| `solver` | Optional Newton settings. Import checks whether the chosen solve path can represent them. [Newton feature parity](NewtonFeatureParity.md) |

A binary reference such as `{"off": 32, "n": 6}` starts at byte 32 and spans six four-byte elements, ending at byte 56. The field determines whether those elements are little-endian float32 or uint32. Offsets must be four-byte aligned and the range must fit the file. [Binary reader](../Sources/Assets/Newton/IO/SceneBinary.swift)

## Hull-only mesh colliders

The reference engine collides a `MESH` shape as its concave triangle mesh. Without the triangle data, import uses the shape's convex hull instead, so a peg can no longer enter a hole and a cup's cavity is solid. The data cannot tell a deliberately convex piece from a mesh whose triangles were not exported, so every such shape is reported. Import records one `meshHull` entry at `shapes` per scene, such as `26 mesh colliders have no triangle data and collide as their convex hulls, which fills holes and cavities: shapes [22...47]`. The entry appears in strict and lenient mode alike, in `CompiledScene.issues`, `ColoredSceneInput.issues` and Python's `model.import_report`, and it never fails the import. The viewer lists it in its notes and `steel-bench` prints it to stderr at load. Export the triangle data (`mesh`) where the concave shape matters. Export a deliberately convex piece as `CONVEX_MESH`, which is not reported.

## Baked targets

`targets` stores row-major float32 position targets sampled at 60 Hz. `target_frames` counts rows and `driven` counts driven DOFs. Playback maps columns in articulation order, skipping standalone free bodies. Held targets use the preceding sample. Interpolated targets are sampled at the substep midpoint. [Playback implementation](../Sources/Assets/Newton/Conversion/BakedTargetPlayback.swift)

For the complete field definitions, see the [scene document](../Sources/Assets/Newton/IO/SceneDocument.swift), [body and joint arrays](../Sources/Assets/Newton/IO/SceneArrays.swift) and [solver option types](../Sources/Assets/Newton/IO/SceneSolverOptions.swift).
