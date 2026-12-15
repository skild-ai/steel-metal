# steel-metal

A Metal port of Newton’s Steel rigid-body solver for Apple silicon. Simulate batches of articulated robots and rigid bodies from Swift, C or Python. [Steel in Newton](https://github.com/skild-ai/newton/tree/main/newton/_src/solvers/steel) · [Newton feature parity](Documentation/NewtonFeatureParity.md) · [steel-webgpu examples](https://github.com/skild-ai/steel-webgpu/tree/main/assets/scenes)

## Open the scene editor

On an Apple silicon Mac, double-click **New Scene.command** in the cloned repository. The first launch builds the viewer and opens an empty checkerboard floor. Choose **Add Object → Table**, **Add Robot → SO-101**, then **Add Object → Cube**. The first time you choose SO-101, the editor downloads its model and meshes (15.4 MiB). Select an item to place or rotate it, press **Play** to simulate, or use **Save As…** to keep an editable copy. [Editor controls and command-line launch](Documentation/Viewer.md#scene-editor)

## Requirements

An Apple silicon Mac with macOS 14 or later, and Xcode 16 or later or its Command Line Tools (Swift 6 and the macOS 15 SDK). The package uses Swift tools version 5.10 and the Swift 5 language mode. The Python bindings require Python 3.10 or later and use NumPy. MLX is optional.

## Quick start

From the repository root, build the native library and install the Python bindings.

```sh
swift build -c release --product SteelC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./python
```

Release 32 three-link pendulums from horizontal and read the first world’s joint angles in radians.

```python
import steel_metal as sm

with sm.Sim(sm.pendulum_chain(3), worlds=32, dt=1 / 240) as sim:
    sim.step(24)
    print(sim.joint_q.numpy()[0])
```

To simulate a robot, replace the pendulum with `sm.load("robot.urdf", fixed_base=True)`. MJCF, USDA and exported Newton / `steel-webgpu` scene folders also load through `sm.load`. [Asset import](Documentation/Assets.md)

## Examples (`steel-webgpu` scenes)

`steel-metal` reads the same `scene.json` / `scene.bin` scene folders used by [steel-webgpu](https://github.com/skild-ai/steel-webgpu), so you can run all of its example scenes (Jenga, dominoes, ragdoll, brick pour, etc.) directly on Metal.

Clone `steel-webgpu` alongside this repo and open the interactive gallery in the viewer:

```sh
git clone https://github.com/skild-ai/steel-webgpu ../steel-webgpu
swift run -c release --package-path Viewer steel-viewer gallery ../steel-webgpu/assets/scenes
```

Or launch a single scene (add `--mode colored` for the colored solver):

```sh
swift run -c release --package-path Viewer steel-viewer scene ../steel-webgpu/assets/scenes/jenga --mode colored
```

The same folders also load in Python:

```python
import steel_metal as sm

model = sm.load("../steel-webgpu/assets/scenes/jenga")
with sm.Sim(model, worlds=16) as sim:
    sim.step(60)
```

## Interfaces

| Interface | Entry point |
| --- | --- |
| Python | Batched state, controls and zero-copy NumPy or MLX views. [Python API](Documentation/PythonAPI.md) |
| Swift | The `Scene`, `Solver` and `Assets` SwiftPM products. [Solver example and modes](Documentation/Modes.md) |
| C | The `SteelC` dynamic library. [Public header](Sources/SteelC/CSteel/include/steel.h) |
| Viewer | Double-click **New Scene.command** to edit a scene. [Editor and viewer controls](Documentation/Viewer.md) |

See [Contributing](CONTRIBUTING.md) for development checks. Licensed under [Apache-2.0](LICENSE). Third-party code and assets carry their own notices. [Notices](NOTICE) · [Third-party licenses](Documentation/THIRD_PARTY_NOTICES.md)
