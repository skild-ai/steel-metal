# Solving rigid bodies and articulations

Both Metal solvers advance joint coordinates and velocities. A substep computes free motion, builds constraint rows for contacts, drives and limits, solves for impulses with projected Gauss–Seidel, and integrates the pose. In Python, `dt` is the duration of **one substep**.

| Solve mode | Articulated contact response | How it runs |
| --- | --- | --- |
| Serial | Immediate | Each world sweeps its rows in order. Every impulse updates the articulation’s generalized velocity before the next row. |
| Serial | Propagation | Contacts update body velocities. Each sweep propagates those impulses through the articulation. Same-articulation contacts use dense rows. Serial propagation rejects loop closures. |
| Colored | Propagation | Independent contacts run in parallel within a color. Shared responding bodies impose an order between colors. Compatible copies of a scene can be batched. |

Choose `solve_mode="serial"` or `"colored"` when constructing a Python `Sim`. For comparisons with Newton, use `preset="newton"` or Swift’s `SteelOptions.newtonSteel`. The serial preset selects semi-implicit Euler, Newton’s contact bias and fixed-normal friction, and disables impulse warm starts by default. [Newton feature parity](NewtonFeatureParity.md) · [Contact materials](Friction.md)

## Swift

Add the `Scene` and `Solver` products to your SwiftPM target. This example releases a sphere from one metre and reads its height after a tenth of a second.

```swift
import Scene
import Solver

let sphere = SteelBody(mass: 1, inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1))
let tree = SteelArticulation(bodies: [sphere], joints: [.init(type: .free, parent: -1, child: 0)])
let model = SteelModel(articulations: [tree], worlds: 1)
let solver = try SteelMetalSolver(model: model, options: .newtonSteel)

var state = SteelState(model: model)
state.q[2] = 1
solver.upload(state)
try solver.run(steps: 24, dt: 1.0 / 240)
solver.download(into: &state)
print(state.q[2])
```

Both solve modes repeat bit for bit: the same inputs on the same GPU and build give the same results on every run, with no setting to choose. Every order the solve depends on (contacts, colors, rows within a color, warm-start winners, dense rows) is a function of the state, not of thread timing. This holds while the broad-phase pairs and detected contacts fit their capacities: a colored step that overflows them stops, or with constraint family budgets reports the loss, and which pairs or contacts were dropped then depends on timing. A scene file's `deterministic` key is accepted and ignored, as is `propagation_color_order`: every colored scene colors its contacts the same way.

Use `SteelCPUSolver` to inspect a serial solve on the CPU. For colored execution, construct a `ColoredSceneInput` from a model or scene, pack it with `ColoredScenePacker` and step a `ColoredSolver`. The viewer and benchmark accept `--mode colored`. [Colored solver](../Sources/Solver/Constraints/PGSColored)

## Control and contact cadence

A Swift `Controller` reads world-major state and writes position targets, velocity targets or joint efforts. Its host calls `prepare(for:)` on startup and reset, and holds commands across the configured control period. Views passed to the controller are valid during that call. [Controller protocol](../Sources/Solver/World/Controller.swift)

Colored scene playback can detect contacts once per frame and refresh cached witnesses during the substeps. Use `--contacts-every-substep` in the benchmark when new contacts must be discovered during the frame. Match detection cadence and solver iterations when comparing results. [Benchmarking](Performance.md)
