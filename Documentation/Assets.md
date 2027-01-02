# Loading models

```python
import steel_metal as sm

arm = sm.load("Tests/AssetsTests/Fixtures/two_link_arm.urdf", fixed_base=True)
with sm.Sim(arm, worlds=4) as sim:
    print(sim.joint_names)
```

| Input | What the importer reads |
| --- | --- |
| URDF (`.urdf`) | Link inertias, joint frames and axes, limits, collision and visual geometry. In Python, `fixed_base=True` welds the root to the world. |
| MJCF (`.xml`) | Body trees, defaults and includes, primitive or mesh geoms, joint actuators and supported connect, weld and scalar joint equalities. Position and velocity targets use joint units. The importer multiplies servo gains by `gear²` and force bounds by the magnitude of `gear`. |
| USDA (`.usda`) | A subset of UsdPhysics in ASCII layers, including rigid bodies, colliders, mass properties and supported physics joints. |
| Newton / `steel-webgpu` scene folder | A directory with `scene.json` and `scene.bin` (including all [steel-webgpu example scenes](https://github.com/skild-ai/steel-webgpu/tree/main/assets/scenes)). For a multi-world folder, `sm.load(path)` loads all worlds together for serial heterogeneous batching, while `sm.load(path, world=i)` selects one local world with its shared scenery for `Sim(..., worlds=n)` replication or `solve_mode="colored"`. [Scene format](SceneFormat.md) |

The import report lists conversions and ignored elements. Inspect `model.import_report` when importing a new asset. Strict compilation reports unsupported features. Passing `lenient=True` permits the documented approximations and records them in the report. Imported triangle meshes commonly collide as convex hulls, which can fill concavities. A scene folder's mesh colliders that collide as hulls are listed in the report in both modes. [Hull-only mesh colliders](SceneFormat.md#hull-only-mesh-colliders) [Collision geometry](Collision.md)

MJCF hinge and slide coordinates and drive targets measure displacement from the authored reference pose. A joint at its MJCF `ref` starts at zero in Steel. The importer subtracts the same reference from each limit and from `springref` after converting hinge angles to radians. A position actuator's `ctrlrange` is in actuator units, `gear` times the joint coordinate, so the importer also subtracts `gear * ref` from both of its bounds, with `ref` in radians for hinges and metres for slides. `ctrlrange / gear` and the joint limits are then measured from the same reference, but their bounds can differ. For example, a slide with `ref="0.25"` and `range="0.2 0.3"`, driven by a `gear="2"` position actuator with `ctrlrange="0.4 0.6"`, imports joint limits of ±0.05 and a control range of ±0.1. In this example, `ctrlrange / gear` matches the joint limits. A position `ctrlrange` is the one imported number that differs from the MJCF file in actuator units. Velocity and motor `ctrlrange` values are read as written.

## MJCF mass properties

With the default `inertiafromgeom="auto"`, an explicit `<inertial>` takes precedence over geometry. With `true`, geometry supplies mass and inertia. With `false`, collision shapes still participate in contacts, but their mass and density contribute nothing. A moving frame can carry no mass of its own if a descendant connected entirely by fixed joints supplies explicit mass and inertia. Each body keeps its authored mass and COM offset.

## Swift

The `Assets` product provides `URDFImporter`, `MJCFImporter` and `USDAImporter`. They return an `ImportedAsset` containing a native scene description and an import report. A Swift program can also author a `SceneDescription` directly.

`SceneCompiler.compile` builds a serial model from the description. It rotates full inertia tensors into principal axes and retains the maps back to the authored frames. Newton folders can also be loaded with `SteelScene.load(from:)` and packed directly for the colored solver. [Importers](../Sources/Assets) · [Scene compiler](../Sources/Solver/Compiler) · [Solve modes](Modes.md)
