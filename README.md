# steel-metal

steel-metal is the [Steel](https://github.com/skild-ai/steel) rigid-body solver on Apple's Metal API,
for Apple silicon. It simulates batches of independent worlds of articulated robots and rigid bodies
with contact on the GPU, and exposes them through Swift, C and Python APIs. The Python API gives
zero-copy NumPy and [MLX](https://github.com/ml-explore/mlx) views of the simulator state.

Steel was created by Skild AI in collaboration with NVIDIA. Its reference implementation is
`SolverSteel` in [Newton](https://github.com/newton-physics/newton), the open-source physics engine
hosted by the Linux Foundation. steel-metal follows the same equations, and its Newton preset is
checked against Newton exports. [Steel's documentation](https://steel.skild.ai/) covers the solver's
concepts and settings; [steel-webgpu](https://github.com/skild-ai/steel-webgpu) is the browser
implementation.

## Status

steel-metal is early and under active development. The Swift, C and Python APIs may change between
commits, and there are no releases yet.

- Two solve modes: serial (one SIMD group per world) and colored (graph-colored contacts, for larger
  scenes). [Documentation/Modes.md](Documentation/Modes.md) describes both.
- Parity with Newton's `SolverSteel` is tracked feature by feature in
  [Documentation/NewtonFeatureParity.md](Documentation/NewtonFeatureParity.md), including what is
  partial or missing.
- Scenes load from URDF, MJCF, the UsdPhysics subset of USDA text files, and Newton scene folders
  ([Documentation/Assets.md](Documentation/Assets.md)).
- Results are bitwise repeatable for the same inputs on the same machine, not across GPU families or
  OS versions ([Documentation/Control.md](Documentation/Control.md)).
- Performance figures in the documentation were measured on an Apple M5 with the scene and settings
  given next to each one. Other chips will differ.
- Contactless reduced (deformable) bodies need Metal 4 and macOS 26
  ([Documentation/ReducedDynamics.md](Documentation/ReducedDynamics.md)).
- The interactive viewer in `Viewer/` depends on a renderer package that is not published yet, so it
  does not build from this repository alone.

## Requirements

- A Mac with Apple silicon.
- macOS 14 or later. Some features need a newer macOS, as noted in their documentation.
- Swift 6, from Xcode or the Command Line Tools.
- For the Python package: Python 3.10 or later, NumPy, and optionally MLX.

## Python

Build the C library and install the Python package in editable mode:

```bash
swift build -c release --product SteelC
pip install -e python
```

```python
import steel_metal as sm

# Load a robot asset (URDF, MJCF, or USDA) and add a prop next to it
model = sm.load("Tests/SteelAssetsTests/Fixtures/two_link_arm.urdf", fixed_base=True)
model.add_body(sm.Box((0.05, 0.05, 0.05)), mass=0.5, position=(0.4, 0.0, 0.2))

sim = sm.Sim(model, worlds=1024, dt=1 / 60)
sim.set_targets({"shoulder": 0.5})
q = sim.joint_q.numpy()  # zero-copy view; use .mlx() for MLX

for _ in range(100):
    sim.step()

print(q[0])
```

[python/README.md](python/README.md) covers the virtual environment, the tests and the benchmark;
[Documentation/PythonAPI.md](Documentation/PythonAPI.md) is the API reference.

## Swift

Add `steel-metal` as a Swift Package Manager dependency and import `SteelMetal`:

```swift
import SteelCore
import SteelMetal

let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.1))
let art = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
let model = SteelModel(articulations: [art], worlds: 1)

let solver = try SteelMetalSolver(model: model, options: .newtonSteel)
var state = SteelState(model: model)
state.q[2] = 1.0  // start 1 m above the ground plane

solver.upload(state)
try solver.run(steps: 240, dt: 1.0 / 240.0)
solver.download(into: &state)

print("z =", state.q[2])
```

## Build and test

```bash
swift build -c release
swift test -c release --filter SteelMetalTests      # solver regression suite
swift test -c release                               # every Swift test target
cd python && python -m pytest -q                    # Python tests, after the Python setup above
```

Tests that use the GPU need a Mac with Metal; nothing here runs on Linux. Long-horizon tests are
opt-in with `STEEL_HEAVY=1`. [Documentation/Performance.md](Documentation/Performance.md) describes
`steel-bench` and how to compare two builds.

## Documentation

[Documentation/](Documentation/) has the solver design ([Solver.md](Documentation/Solver.md),
[Colored.md](Documentation/Colored.md), [Friction.md](Documentation/Friction.md)), collision
([Collision.md](Documentation/Collision.md)), the scene format, the Python and C APIs, the viewer and
the validation of each feature against Newton.

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first; it lists the
checks to run on a Mac and the terms contributions are accepted under. Changes to Steel's reference
behavior belong in Newton; changes to the Metal implementation belong here.

## License

Copyright 2026 Skild AI and the Steel contributors. The authors are listed in [AUTHORS](AUTHORS).
steel-metal is licensed under the [Apache License, Version 2.0](LICENSE). Files ported from Newton
and other projects keep their original notices; see [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Skild, Skild AI and the Skild logo are trademarks of Skild AI and are not licensed under Apache-2.0.
