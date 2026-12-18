# Solving rigid bodies and articulations

Both Metal solvers advance joint coordinates and velocities. A substep computes free motion, builds constraint rows for contacts, drives and limits, solves for impulses with projected Gauss–Seidel, and integrates the pose. In Python, `dt` is the duration of **one substep**.

| Solve mode | Articulated contact response | Nesterov momentum | How it runs |
| --- | --- | --- | --- |
| Serial | Immediate (`"auto"` default) | Supported | Each world sweeps its rows in order. Every impulse updates the articulation’s generalized velocity before the next row. |
| Serial | Propagation | Unsupported | Contacts update body velocities. Each sweep propagates those impulses through the articulation. Same-articulation contacts use dense rows. Serial propagation rejects loop closures and `nesterov=True`. |
| Colored | Immediate | Supported | Groups independent solve units by articulation. Retains direct closure factorization, response correction and reaction recovery. |
| Colored | Propagation (usual `"auto"` default) | Supported | Independent contacts run in parallel within a color. Shared responding bodies impose an order between colors. Compatible copies of a scene can be batched. Supports `steel_sim_step_encoded` device step encoders. |

Choose `solve_mode="serial"` or `"colored"` when constructing a Python `Sim`. The default options (`preset="default"`, Swift’s `SteelOptions()`) are Newton `SolverSteel`’s: semi-implicit Euler, Newton’s contact bias and fixed-normal friction, with impulse warm starts off. [Newton feature parity](NewtonFeatureParity.md) · [Contact materials](Friction.md)

## Colored immediate

Select `solve_mode="colored", contact_response="immediate"` in Python or pass `--mode colored --response immediate` to `steel-bench`. For Newton scene folders, use `solve_mode="colored"` with `articulated_contact_response="immediate"`. Keep the existing `closureDirectSolve` option enabled on models that use direct closures. Explicit propagation still selects the packed colored solver. C and Python auto selection normally use propagation with colored scheduling. Auto selects immediate when the model has loops and the options request direct closures, the closure eigenbasis or closure warm starting. These options leave the default unchanged on loop-free models. A response authored in the scene is used with `contact_response="scene"` when its schedule matches.

For a single Newton folder, `steel-bench --mode colored <folder>` and the native viewer use the folder's colored response. Explicitly requesting packed propagation for direct, eigenbasis or warm-started loops raises an error. Use a separate invocation for each immediate benchmark. The multi-folder driver is for packed propagation.

An immediate impulse can change every generalized velocity in either responding articulation. The GPU assigns a whole solve unit, including coupled normals and tangents, to a color after the last color that touched either articulation. Hash collisions and a bounded scheduling window may serialize extra work. This preserves serial order on shared coordinates. Up to four SIMD groups share one world's velocity, synchronize between colors and make the same world-wide friction, convergence and Nesterov decisions. Each sweep finishes with the iterative closure blocks in a separate range of colors. Blocks handled by the direct solve never enter that range.

The useful parallelism is between independent articulations. Single-articulation worlds, lane-packed batches and worlds packed into a fraction of a SIMD group retain the original ordered sweep. Profile both schedules on the same workload, especially for heavily coupled scenes.

## Warm starting loops and cable attachments

Enable `SteelOptions.closureWarmStart` at construction for the CPU or either Metal immediate schedule. A scene folder can set `steel_metal_solver.closureWarmStart` or `solver.closure_warmstart`. The default is off. With the option off, `contactWarmStart` retains its existing behavior, including raw row reuse for closures. With the option on, contact warm starting controls contacts independently. Models with loops require immediate response and cannot use the backward tape in this mode.

The cache holds the preceding position solve’s load in the constraint’s original axes. For normalized rows `J′ = diag(s) E J`, the solver stores `f = Eᵀ diag(s) λ / dt` and seeds each supported row with `dt_new (E_new f)ᵢ / s_newᵢ`. This accounts for changes in axis order, sign, normalization and substep duration. Hinge and cable components follow the parent frame. Cable bending components are conjugate to the angular strain coordinates. A tree cable joint already contributes its impedance to the dynamics. Only iterative closures, including end attachments and cable cuts, receive a seed.

When direct solves and iterative closures coexist, the solver factors the remaining blocks against the corrected response before applying the seed. Direct blocks, dropped pivots, disabled axes, sleeping and broken closures contribute no history. Fracture checks use the raw position impulses before conversion. Reset history when replacing a trajectory. Masked resets, resident snapshots and branches carry the six existing closure slots per world.

Warm starting can reduce low-iteration drift under sustained loads. Compare your target iteration count against a converged solve, particularly around impacts and reversals. Metal uses six extra temporary basis vectors per closure and one additional dispatch per substep with the option enabled on a model with loops.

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

Use `SteelCPUSolver` to inspect a serial solve on the CPU. For colored immediate, pass `configuration: .coloredImmediate` to `SteelMetalSolver` or `SteelResidentSolver`. For colored propagation, construct a `ColoredSceneInput` from a model or scene, pack it with `ColoredScenePacker` and step a `ColoredSolver`. The viewer and benchmark accept `--mode colored`. [Colored solver](../Sources/Solver/Constraints/PGSColored)

## Control and contact cadence

A Swift `Controller` reads world-major state and writes position targets, velocity targets or joint efforts. Its host calls `prepare(for:)` on startup and reset, and holds commands across the configured control period. Views passed to the controller are valid during that call. [Controller protocol](../Sources/Solver/World/Controller.swift)

Colored scene playback can detect contacts once per frame and refresh cached witnesses during the substeps. Use `--contacts-every-substep` in the benchmark when new contacts must be discovered during the frame. Match detection cadence and solver iterations when comparing results. [Benchmarking](Performance.md)
