# steel-metal

A Metal port of Newton’s Steel rigid-body solver for Apple silicon. Simulate batches of articulated robots and rigid bodies from Swift, C or Python. [Steel in Newton](https://github.com/skild-ai/newton/tree/main/newton/_src/solvers/steel) · [Newton feature parity](Documentation/NewtonFeatureParity.md)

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

To simulate a robot, replace the pendulum with `sm.load("robot.urdf", fixed_base=True)`. MJCF, USDA and exported Newton scene folders also load through `sm.load`. [Asset import](Documentation/Assets.md)

## Interfaces

| Interface | Entry point |
| --- | --- |
| Python | Batched state, controls and zero-copy NumPy or MLX views. [Python API](Documentation/PythonAPI.md) |
| Swift | The `Scene`, `Solver` and `Assets` SwiftPM products. [Solver example and modes](Documentation/Modes.md) |
| C | The `SteelC` dynamic library. [Public header](Sources/SteelC/CSteel/include/steel.h) |
| Viewer | An optional Swift package with a separate renderer dependency. [Viewer setup](Documentation/Viewer.md) |

See [Contributing](CONTRIBUTING.md) for development checks. Licensed under [Apache-2.0](LICENSE). Third-party code and assets carry their own notices. [Notices](NOTICE) · [Third-party licenses](Documentation/THIRD_PARTY_NOTICES.md)
