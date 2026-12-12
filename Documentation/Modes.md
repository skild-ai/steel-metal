# Solving rigid bodies and articulations

Both Metal solvers advance joint coordinates and velocities. A substep computes free motion, builds constraint rows for contacts, drives and limits, solves for impulses with projected Gauss–Seidel, and integrates the pose. In Python, `dt` is the duration of **one substep**.

| Solve mode | Articulated contact response | Nesterov momentum | How it runs |
| --- | --- | --- | --- |
| Serial | Immediate (`"auto"` default) | Supported | Each world sweeps its rows in order. Every impulse updates the articulation’s generalized velocity before the next row. |
| Serial | Propagation | Unsupported | Contacts update body velocities. Each sweep propagates those impulses through the articulation. Same-articulation contacts use dense rows. Serial propagation rejects loop closures and `nesterov=True`. |
| Colored | Propagation (`"auto"` default; `"immediate"` rejected) | Supported | Independent contacts run in parallel within a color. Shared responding bodies impose an order between colors. Compatible copies of a scene can be batched. Supports `steel_sim_step_encoded` device step encoders. |

Choose `solve_mode="serial"` or `"colored"` when constructing a Python `Sim`. The default options (`preset="default"`, Swift’s `SteelOptions()`) are Newton `SolverSteel`’s: semi-implicit Euler, Newton’s contact bias and fixed-normal friction, with impulse warm starts off. [Newton feature parity](NewtonFeatureParity.md) · [Contact materials](Friction.md)

## Swift

Add the `Scene` and `Solver` products to your SwiftPM target. This example releases a sphere from one metre and reads its height after a tenth of a second.

```swift
import Scene
import Solver

let sphere = SteelBody(mass: 1, inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1))
let tree = SteelArticulation(bodies: [sphere], joints: [.init(type: .free, parent: -1, child: 0)])
let model = SteelModel(articulations: [tree], worlds: 1)
let solver = try SteelMetalSolver(model: model, options: SteelOptions())

var state = SteelState(model: model)
state.q[2] = 1
solver.upload(state)
try solver.run(steps: 24, dt: 1.0 / 240)
solver.download(into: &state)
print(state.q[2])
```

Use `SteelCPUSolver` to inspect a serial solve on the CPU. For colored execution, construct a `ColoredSceneInput` from a model or scene, pack it with `ColoredScenePacker` and step a `ColoredSolver`. The viewer and benchmark accept `--mode colored`. [Colored solver](../Sources/Solver/Constraints/PGSColored)

## Control and contact cadence

A Swift `Controller` reads world-major state and writes position targets, velocity targets or joint efforts. Its host calls `prepare(for:)` on startup and reset, and holds commands across the configured control period. Views passed to the controller are valid during that call. [Controller protocol](../Sources/Solver/World/Controller.swift)

Colored scene playback can detect contacts once per frame and refresh cached witnesses during the substeps. Use `--contacts-every-substep` in the benchmark when new contacts must be discovered during the frame. Match detection cadence and solver iterations when comparing results. [Benchmarking](Performance.md)
