# Contactless reduced dynamics

Steel's serial resident solver can advance rigid articulations and reduced bodies
on the same substep clock. A reduced asset supplies a prepared skeletal tree,
displacement modes, volume quadrature and an optional free frame. Fixed material
probes support point forces, damped springs, Jacobian readback and display.
Lengths are in metres, forces in newtons and material coefficients in pascals.

## Scene setup and stepping

Pass a directory containing the `steel_reduced_v1` header and binary material
tables to `SteelReducedAsset(contentsOf:)`. Attach one `SteelReducedBody` per
body slot to a `SteelResidentSolver`. Each slot shares its asset across worlds.
It accepts either a broadcast initial state or one initial state per world.

```swift
import Foundation
import Metal
import SteelMetal

let asset = try SteelReducedAsset(contentsOf: assetDirectory)
let body = SteelReducedBody(
    asset: asset, dampingTime: 0.003,
    pointLoads: [.init(point: 0, stiffness: 50_000, damping: 20)])
var model = SteelModel(articulations: [], worlds: 2)
model.groundEnabled = false
let solver = try SteelResidentSolver(
    model: model, initialState: SteelState(model: model), reducedBodies: [body])
try solver.run(steps: 4, dt: 1.0 / 240.0)
let result = try solver.reducedSnapshot(body: 0, world: 1)
```

The substep encoder begins reduced integration, evaluates the material map and
assembles and solves its reduced system. Each body keeps its Cholesky factor
and diagonal scales in device memory. The encoder commits reduced coordinates
and velocity history at the end of the common substep. Backward Euler starts
the history for two steps at a new timestep, followed by BDF2.

Reduced bodies use the scene's world gravity. Resident masks, snapshots and
restore include their coordinates, material history and last accepted surface.
A reduced failure rolls back the affected body and is reported through the
resident world failure policy. Contact currently operates on the rigid bodies.

A full `upload(_ state: SteelState)` installs the supplied rigid state and
returns every reduced body to its configured initial state. Use
`writeState(.current, ...)` for rigid coordinates and velocities in selected
worlds while preserving the reduced state. A resident `snapshot` and `restore`
carry the current state of both body types.

Readback through `reducedSnapshot(body:world:)` is explicit. Probe Jacobians have
three rows per probe, with columns for the internal coordinates and any free
frame coordinates. The asset supports up to 384 coordinates, 48 tree nodes and
16 map contributions per material sample. Reduced dynamics require Metal 4.

## Display

List the visual mesh's rest vertices as material probes in mesh order. The
resident solver publishes positions in world-major, then body-slot order.
The viewer uses the same `SessionPlayer` as rigid scenes and updates normals
from the resident position buffer.

```sh
swift run -c release --package-path Viewer steel-viewer deformables
```

Pass `beam`, `sheet` or `solid` after `deformables` to show one specimen.
The command also supports `--paused` and the regular headless capture options.

Run `swift test --filter SteelReducedTests` on a compatible Metal device.
