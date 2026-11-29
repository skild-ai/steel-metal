# Contactless reduced dynamics

`SteelReducedSolver` is an opt-in Metal 4 solver for a single deformable body. It reads
prepared material maps, including a skeletal tree, displacement modes and optional free
frame. Volume samples carry mass, material coefficients and cubature weights. Fixed
material probes support point loads, damped springs and deformation Jacobian readback.
All lengths are in metres, forces in newtons and material coefficients in pascals.

Each substep updates inertia targets, then evaluates the material map, assembles the
reduced gradient and positive-semidefinite Gauss–Newton tangent, factors the reduced
system and updates the coordinates. The GPU commits accepted positions and velocity
history after the iterations. The first two substeps use backward Euler, then BDF2.
`dampingTime` sets the Kelvin–Voigt time constant in seconds. `velocityDrag` is in inverse
seconds. The GPU rolls a failed substep back and skips later passes. `snapshot()` reports the failure.
The accumulated free-frame rotation is re-orthonormalized after each committed substep.

This API requires the Metal 4 SDK and a compatible Apple GPU. The asset supports up to
384 coordinates, 48 tree nodes and 16 map contributions per material sample. It runs
independently of Steel's rigid solvers. Collision rows, mixed-body integration, and the
Python, scene and viewer bindings belong to later changes.

## Load and step

Pass a CMG checkout with a built compiler as the first argument to
`Tools/reduced/export_cmg_asset.py`. The tool builds against that checkout's
pack reader and header. The exporter accepts compiled skeletal assets and
`cmg_modal_pack_v1` assets. The parity fixtures use CMG revision `6add693f`. Use `--points` with a JSON array of rest-space coordinates to
export probes, and `--framed` to retain the six free-frame coordinates. All exported
table files are little-endian 32-bit words. The resulting directory is self-contained.

```swift
import Foundation
import Metal
import SteelMetal

let asset = try SteelReducedAsset(contentsOf: assetDirectory)
let solver = try SteelReducedSolver(
    asset: asset,
    device: device,
    timeStep: 1.0 / 240.0,
    dampingTime: 0.003,
    pointLoads: [.init(point: 0, stiffness: 50_000, damping: 20)])
try solver.advance(substeps: 4)
let result = try solver.snapshot()
```

The example assumes an exported material probe at index 0 and a Metal device.
`advance(substeps:)` returns after submission. Material history, free motion and
coordinate updates stay on the GPU. `snapshot()` waits on an explicit queued copy.
Probe Jacobians are laid out as three rows per point, with one column per reduced
coordinate. A free frame appends three rotation and three translation columns.

## Compare with CMG

Run the focused tests with `swift test --filter SteelReducedTests`. To include the
beam and three-member fork trajectories, use the compiled CMG assets and run:

```sh
python Tools/reduced/prepare_cmg_parity.py "$CMG_ROOT" "$COMPILED_BEAM" "$COMPILED_FORK" "$PARITY_DIR"
STEEL_REDUCED_PARITY="$PARITY_DIR" swift test --filter SteelReducedTests
```

The reference generator uses the same material and support points on both sides.
The comparisons use four substeps per 60 Hz frame and three nonlinear iterations per
substep. They check three probe positions at frames 0, 1, 10, 35 and 90.
