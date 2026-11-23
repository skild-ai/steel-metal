# steel-metal

GPU-accelerated reduced-coordinate rigid-body physics on Apple silicon (Metal), with zero-copy Python (NumPy / MLX) and Swift APIs. Supports batched parallel rollouts, URDF/MJCF/USDA scene loading, and Newton Steel parity.

## Python

Build the C ABI library and install the editable Python package:

```bash
swift build -c release --product SteelC
pip install -e python
```

```python
import steel_metal as sm

sim = sm.Sim(sm.pendulum_chain(3), worlds=1024, dt=1 / 240, substeps=4)
q = sim.joint_q.numpy()  # zero-copy view, shape (1024, 3); use .mlx() for MLX

for _ in range(100):
    sim.step()

print(q[0])
```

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

See [Documentation/](Documentation/) for the full Python API, solver modes, collision, asset importers, and viewer guides.
