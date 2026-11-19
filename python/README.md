# steel_metal (Python)

Python front door to steel-metal, the Steel rigid-body solver on Metal. The API, the ownership
rules for zero-copy buffers, and the C ABI are described in
[Documentation/PythonAPI.md](../Documentation/PythonAPI.md).

This package is pure Python. It loads `libSteelC.dylib`, which SwiftPM builds from
`Sources/SteelC`, through ctypes. It looks for the library at `$STEEL_METAL_LIB`, then in
`steel_metal/_lib/` (a copy staged by `stage_native.py`), then in this repository's
`.build/release/` and `.build/debug/`. Set `STEEL_METAL_BUILD=debug` (or `release`) to pick
a specific repository build even when a packaged library is present.

## Requirements

Apple silicon, macOS 14 or later, Swift 6 (Xcode or the command-line tools), and
[uv](https://docs.astral.sh/uv/) or any Python 3.10+.

## Build and test

All commands run from the repository root.

```sh
# 1. Build the C ABI library (.build/release/libSteelC.dylib)
swift build -c release --product SteelC

# 2. Create the virtual environment (python/.venv is git-ignored) and install the package in
#    editable mode with mlx, numpy and pytest: examples and scripts then run from any directory
#    without PYTHONPATH (the package finds this checkout's .build/release/libSteelC.dylib)
uv venv python/.venv
uv pip install --python python/.venv/bin/python -e python mlx numpy pytest

# 3. Run the tests
cd python && .venv/bin/python -m pytest -q

# Optional: the viewer hook (steel_metal.viewer), built from the Viewer package
swift build -c release --package-path Viewer --product SteelViewerC

# Examples
python/.venv/bin/python python/examples/push_box_urdf.py     # a URDF arm pushing a box, by joint name
python/.venv/bin/python python/examples/push_box.py

# 4. Run the coupling benchmark
.venv/bin/python bench.py
.venv/bin/python bench.py --links 16 --worlds 1024 16384 65536 --rounds 5
```

For a debug build, use `swift build --product SteelC`, then run the tests with
`STEEL_METAL_BUILD=debug .venv/bin/python -m pytest -q`. The first sim on a machine compiles
Metal shaders (about 10 s). After that, Metal's shader cache makes sim creation fast, and a second
sim of the same configuration in one process reuses the compiled libraries.

To use the package from another environment, run `uv pip install -e python` in it (step 2). To make it independent of this checkout's `.build` directory, stage
the library with its shaders into the package (`python stage_native.py`, or `--out DIR` and
`STEEL_METAL_LIB=DIR/libSteelC.dylib`): the library finds the shader bundle next to itself.

## What the tests cover

- `tests/test_load.py`: URDF, MJCF (mesh feet) and USDA files load with names and dof layout,
  step with contacts, scale and base options, typed errors naming the element, strict vs lenient
  features, and links added to a loaded model.

- `tests/test_sim.py`: stepping changes state; worlds are independent (bitwise); deterministic
  replay; substeps; masked reset restores only the masked worlds, and they replay the
  trajectory from the reset state; `set_state` sets the reset state; reset leaves controls
  alone; a PD drive tracks its target.
- `tests/test_zero_copy.py`: numpy views alias the simulator's memory and keep it alive;
  `mx.from_dlpack(copy=False)` imports the simulator's own MTLBuffer; writes on either side are
  visible on the other; MLX actions are bound without a host copy and give trajectories
  identical to numpy actions; MLX neither donates nor writes simulator memory; MLX views alias
  while `mx.array` snapshots; DLPack exports are released; MLX reset masks work.
- `tests/test_errors.py`: non-finite state, then failed until `set_state`; row-capacity
  overflow; invalid models, sim arguments and inputs; models beyond Metal limits; closed sims.
- `tests/test_body_poses.py`: body poses are the forward kinematics of `joint_q` through step,
  reset and `set_state`, zero-copy in MLX.
- `tests/test_contacts.py`: a free box rests on the ground plane (and falls without one); a
  quadruped stands on its feet; shapes are validated.
- `tests/test_state_control.py`: immediate masked reset replays bitwise; branch and snapshot
  restore replay bitwise and a state-only copy does not; state writes of chosen worlds from
  numpy and MLX, validated; per-world reset states; Newton's history reset; the isolate and reset
  failure policies keep the other worlds bitwise; strict recovery by resetting the failed world;
  an unknown contact response is rejected and propagation runs; pipelined steps equal blocking
  steps.
- `tests/test_mpc.py`: random shooting over branched worlds swings a pendulum upright.
- `tests/test_randomization.py`: per-world masses, frictions and gains; seeded and reproducible.
- `tests/test_relocation.py`: a staged copy runs from a temporary directory with its own shaders.
- `tests/test_viewer.py`: the viewer hook (skipped unless `libSteelViewerC.dylib` is built),
  including the collision shapes as visuals.
- `tests/test_collision_pipeline.py`: the collision pipeline (automatic selection, built-in
  rejection naming the shape, resting heights of boxes, tori and hulls, filters, groups, posed
  colliders, per-world contact pair capacity, branch and snapshot replay, per-world friction).
- `tests/test_names.py`: joint and link names, layout, named views and targets, `load` (a typed
  `NotAvailableError` until the native importer is wired) and Python importers.
- `tests/test_controllers.py`: `examples/push_box.py` (an arm pushes a box by keyframes) and the
  scripted, numpy and MLX controllers of `examples/controllers.py` on the quadruped.

## Examples

- `examples/push_box.py [--view]`: a keyframed arm sweeps a box, addressed by joint name.
- `examples/controllers.py [scripted|numpy|mlx] [--view]`: three external controllers on the
  same `Sim` API.

## Benchmark

Pipelined submission (`step(wait=False)`, ABI 2), same 3-link chain with constant controls, on a
GPU shared with other jobs (so treat 5-10% differences as noise):

| worlds | open-loop (blocking) ms | pipelined ms | speed-up |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.894 | 0.514 | 1.74x |
| 4,096 | 1.656 | 1.252 | 1.32x |
| 16,384 | 6.855 | 6.396 | 1.07x |

With ABI 2 the C buffers are the solver's own memory, so a step no longer copies observations
and controls; step times are unchanged within that noise (numpy mode, before -> after:
1,024 0.885 -> 0.908 ms, 4,096 1.539 -> 1.558 ms, 16,384 5.615 -> 5.60 to 6.10 ms over two runs).
The tables below are from before ABI 2.

`bench.py` reports world-steps per second for N-link pendulum chains. Every mode runs the same
PD controller, so the physics work is identical. Each step is split into *coupling*
(observation to action to simulator input) and *step* (the GPU submission and the wait).

Results on an Apple M5 (macOS 26, MLX 0.32.4, release build), with 4 substeps per step and the
median of interleaved rounds:

3-link chain:

| worlds | mode | total ms | coupling ms | step ms | world-steps/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | numpy | 0.866 | 0.008 | 0.858 | 1,182,000 |
| 1,024 | mlx (zero-copy) | 1.073 | 0.216 | 0.857 | 954,000 |
| 1,024 | mlx-copy | 1.074 | 0.214 | 0.860 | 953,000 |
| 4,096 | numpy | 1.473 | 0.012 | 1.461 | 2,780,000 |
| 4,096 | mlx (zero-copy) | 1.674 | 0.204 | 1.470 | 2,448,000 |
| 4,096 | mlx-copy | 1.686 | 0.205 | 1.481 | 2,430,000 |
| 16,384 | numpy | 5.399 | 0.023 | 5.375 | 3,035,000 |
| 16,384 | mlx (zero-copy) | 5.631 | 0.242 | 5.389 | 2,909,000 |
| 16,384 | mlx-copy | 5.575 | 0.258 | 5.317 | 2,939,000 |

16-link chain (32 floats of observation per world). The step dominates here; the per-step
variation across rounds is about 3%:

| worlds | mode | total ms | coupling ms | step ms | world-steps/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | numpy | 4.917 | 0.022 | 4.895 | 208,000 |
| 1,024 | mlx (zero-copy) | 5.130 | 0.238 | 4.892 | 200,000 |
| 1,024 | mlx-copy | 5.143 | 0.239 | 4.905 | 199,000 |
| 16,384 | numpy | 83.48 | 0.101 | 83.38 | 196,000 |
| 16,384 | mlx (zero-copy) | 83.65 | 0.307 | 83.35 | 196,000 |
| 16,384 | mlx-copy | 83.71 | 0.386 | 83.32 | 196,000 |
| 65,536 | numpy | 338.4 | 0.689 | 337.7 | 194,000 |
| 65,536 | mlx (zero-copy) | 342.6 | 0.657 | 341.9 | 191,000 |
| 65,536 | mlx-copy | 330.4 | 1.135 | 329.3 | 198,000 |

What the numbers show:

- The MLX round trip costs about 0.2–0.25 ms per step, whatever the world count. That time is
  `mx.eval`: MLX encoding, committing and waiting on its own command queue. Moving data is not
  the cost. Below roughly 1,000 worlds the step itself is under 1 ms and GPU clock ramp-up
  makes timings noisy, so those rows are omitted here; `bench.py` prints them.
- Zero-copy and copying differ only when observations are large. At 65,536 worlds × 32 floats
  (8 MB of observations, 4 MB of actions), coupling costs 0.66 ms zero-copy and 1.14 ms with
  copies. Either way it is under 0.4% of a 16-link step.
