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

# Load a robot asset (URDF, MJCF, or USDA) and add a prop next to it
model = sm.load("Tests/SteelAssetsTests/Fixtures/two_link_arm.urdf", fixed_base=True)
model.add_body(sm.Box((0.05, 0.05, 0.05)), mass=0.5, position=(0.4, 0.0, 0.2))

sim = sm.Sim(model, worlds=1024, dt=1 / 240, substeps=4)
sim.set_targets({"shoulder": 0.5})
q = sim.joint_q.numpy()  # zero-copy view; use .mlx() for MLX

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
