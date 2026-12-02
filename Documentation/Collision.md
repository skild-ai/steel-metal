# Collision

The collision stage turns body poses and collider geometry into contact witnesses. Each witness has a point on each shape, a normal, a signed gap and shape or feature identifiers. The solver uses them to build contact rows and match history within each world.

| Geometry | Representation |
| --- | --- |
| Sphere, box, capsule | Primitive pair tests. The serial built-in path handles simple centered shapes and ground. |
| Cylinder, cone, ellipsoid, convex hull | Convex support maps. A compound body carries multiple colliders, each with its own pose and material. |
| Plane | An infinite plane or a bounded rectangle with an authored transform. |
| Triangle mesh | Swift, USD (`steel:sdfResolution`), and exported Newton scenes (`shapes[].mesh`) can cook and attach a `MeshSDF`. Collision uses the mesh and its sampled distance field. Importers fall back to a convex hull when no SDF mesh is authored. |
| Heightfield | Supply an alternative collision representation, such as convex terrain pieces. |

In Python, `contacts="auto"` selects the contact source for a serial simulation. Use `"pipeline"` for compound shapes, local offsets or pair filters. Use `"built-in"` to require the simpler path and get an error for incompatible geometry. The colored solver packs its own collision data. [Python API](PythonAPI.md) · [Metal contact producer](../Sources/Collision/Stream/RigidContactGPUProducer.swift)

A shape’s **gap** controls how far away to look for a witness. The two shapes’ gaps add. A surface margin moves the physical witness. Speculative contacts act on closing pairs before they overlap. Contact detection frequency determines when a newly approaching pair can enter the solve. [Solve modes](Modes.md)

Each world has bounded pair and row storage. Check the reported capacity when a dense scene fails, increase the exhausted budget, and restart from the same initial state. [Newton feature parity](NewtonFeatureParity.md)
