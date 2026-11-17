# Serial throughput: where it stands (handoff, 2026-11-16)

Goal: thousands of worlds of a robot plus a few objects at well over MuJoCo's rate, at least 2x
MuJoCo 4 at the same time step. Not reached. This page is the state to continue from with Xcode's
GPU tools (shader profiler, per-line costs, stall reasons), which this session could not use.

## Baselines

All on an M5 (10 GPU cores, 1.30 GHz measured), macOS, quiet machine unless noted.

| workload | MuJoCo 4.0.1, 10 CPU threads | steel-metal serial (4,096 worlds unless noted) |
| --- | --- | --- |
| G1 + 2 boxes, 10 ms steps (2 a 50 Hz frame) | 201,700 physics steps/s = **100,900 env steps/s** | 2 substeps x 8 iterations: ~53,000-57,000 env steps/s (0.55x) |
| G1 + 2 boxes, 5 ms steps | 201,000 physics steps/s = 50,300 env steps/s | not run |
| plate_rack whole 901-frame path, 4.17 ms steps | 50,000 physics steps/s (elliptic cones, impratio 10) | 47,000 (0.94x); 88,000-92,000 with `--reduce-contacts` (1.8x, but that option loses bricks in brick_pour: off by default) |

Both engines see the same contacts on G1 (16) and do the same plate task (lift 0.18 m, set in the
rack within 2 cm).

Reproduce:

```
# MuJoCo 4 venv (any machine): uv venv ~/Library/Caches/steel-metal/mujoco4 && uv pip install --python ... mujoco==4.0.1 numpy
python Tools/reference/mujoco_g1.py <g1_29dof.xml> --worlds 1024 --threads 10 --dt 0.01
python Tools/reference/scene_mujoco.py <scenes>/plate_rack --worlds 256 --threads 10 --track 17

# steel-metal (G1 at 2 x 10 ms, sized capacities; STEEL_LAYOUT=lane is the fastest layout today)
STEEL_LAYOUT=lane .build/release/steel-bench <scenes>/g1_boxes --worlds 4096 --substeps 2 \
    --rows-per-world 64 --contact-pairs-per-world 24 --no-sleep --profile 3
.build/release/steel-bench <scenes>/plate_rack --worlds 1024 --task --placement 0.226,0.27,0.106 \
    --rows-per-world 448 --contact-pairs-per-world 96 --pairs-per-body 4 --touching-pairs-per-body 8
```

Scenes live in steel-webgpu `assets/scenes`. `g1_boxes` is generated, not committed there: run
`Tools/scenes/g1_boxes.py <g1_29dof.xml> <scenes dir>` with Newton's venv (the G1 MJCF comes with
Newton's assets, `newton-assets_unitree_g1`). It now has one colliding floor and a 2 mm contact gap;
the MuJoCo reference uses `implicitfast` and kp 500 / kd 10 (the earlier reference diverged and
reset worlds, and both scenes had two floors).

## Where a G1 frame goes (4,096 worlds, 2 substeps, lane layout)

About 70 ms a frame quiet (it swings to 100-150 ms under load): `steel_gs_solve` ~28-32 ms,
`steel_friction_patch_fill` (row building, one thread a contact pair) ~12, `steel_dynamics` ~9
(one thread an articulation, a dense 47x47 factor in private arrays), `steel_response` ~4, the
collision kernels together ~8-13, the rest small. A trace of one step (1 substep, 8 iterations,
4,096 worlds, lane layout) was captured with `METAL_CAPTURE_ENABLED=1 steel-bench ...
--capture-gputrace <file> --substeps 1`.

## What is proven

- **The hardware is not the limit.** `Tools/gpu-probe/calibrate.swift`: dependent FMA 2 cycles,
  dependent load 84 (L1-sized) / 272 (4 MB) / 536 (DRAM) cycles, threadgroup load 64 cycles; a full
  row step (8 entries, gather, impulse read-modify-write, scatter) ~560 cycles alone. G1's whole
  solve workload (4,096 worlds x 768 dependent row steps) runs in **1.55 ms**. The real solve takes
  ~30 ms on the same row count.
- **Occupancy is not the limit.** `STEEL_COUNT_RESIDENT=1` counts the solve's resident SIMD groups
  with atomics: all of them (128 of 128 at 4,096 worlds one world a lane; ~960 one world a SIMD
  group).
- **Row access is most of the lane solve.** Shadow solves (`STEEL_SHADOW=<n>`: the solve compiled
  with `STEEL_EXPERIMENT n`, run on copies of the real inputs every pass, results discarded; the
  control, an unused n such as 99, matches the real solve) on the same rows: a minimal inline loop
  over the real units (load entries, dot, clamp, update) 6.5-7 ms with 8 entries a row, ~10 ms with
  all 16; the same minimal math through `steel_row_dot` / `steel_row_add` 27 ms. Added one at a
  time to the inline loop: reading the entry count plus the tail loop +2.4 ms, reloading the entries
  for the update +5.7 ms, passing entries in a struct between functions 2.4x (25 ms against 10.7).
- **Friction and anchors are not it in the lane layout.** Removing, one at a time, the Newton disk
  projection, slip events, anchor reads, anchor history: no change.
- **Results are untouched by all of the above.** `Tools/serial_reference.sh check` (35 cases)
  bitwise identical to the last recorded reference; SteelMetalTests pass.

## What is not proven (read these off the shader profiler)

1. Why the real solve still takes ~30 ms when the same units through a minimal inline loop take
   ~10: this session moved the row helpers to straight-line loads, dropped the count read when no
   row can exceed the batch (`STEEL_ROW_TAIL`), and kept a row's entries in scope for the dot and
   the update in the scalar row and the tangent pair. Each step kept results bitwise and changed
   nothing measurable. Candidates: register spills in the large inlined unit functions (private
   memory is device memory), the world-minor views' index arithmetic, divergence between worlds at
   the same unit index, the scalar logic around the rows. The profiler's per-line cost and spill
   statistics settle this directly.
2. Whether the remaining ~6x between the minimal loop (~10 ms) and the calibration (1.6 ms) is the
   world-minor indexing, the unit list, or the 16-entry rows.
3. In the one-world-a-SIMD-group layout, the unit functions do cost ~2.7x over the lean twins
   (scalar row and tangent pair both); not dissected.

## Withdrawn claims

- "Anchors are 80% of the solve": an experiment guard (`>= 20`) ran a lean loop for every shadow
  numbered 20 and up, including the control. Fixed; anchors make no difference.
- "Gauss-Seidel cannot be fast on this GPU, switch to a Newton solver": the calibration shows the
  dependent row steps themselves are cheap. The waste is in the kernel code.

## Where we are moving

1. Profile `steel_gs_solve` in Xcode (per-line cost, stalls, spills, occupancy) on the lane layout
   and on one world a SIMD group; fix what it shows until the real solve is near the minimal loop
   (~10 ms), then toward the calibration (~2 ms).
2. The same treatment for the rest of the frame: dynamics (tree-sparse LTL instead of the dense
   private 47x47; one SIMD group or lane a world), row building and response (one world a lane,
   world-minor), collision (capacities, passes). Budget for 2x MuJoCo: ~20 ms a 4,096-world G1 frame.
3. Contact reduction: right for plate_rack, wrong for brick_pour (keeps speculative points over
   touching ones); fix selection, then make it default.

## Tools this work added

- `steel-bench`: `--rows` (rows by type and nonzeros), `--substeps`, `--dump-state`, `--placement`,
  `--reduce-contacts`, `--no-patch-wrenches`, `throughput` line (mean frame over the run).
- `STEEL_SHADOW=<n>` (plus `STEEL_SHADOW_AFTER`, `STEEL_SHADOW_REAL`, `STEEL_SHADOW_SHARED`), measurement
  experiments in `steel.metal` under exact `STEEL_EXPERIMENT` numbers: 30-32 lean unit twins, 60-70
  the inline-to-helper morph.
- `STEEL_LAYOUT=lane`, `STEEL_WORLD_LANES=8|16|32`, `STEEL_COUNT_RESIDENT=1`.
- `Tools/gpu-probe/calibrate.swift`, `Tools/gpu-probe/rowprobe.swift`.
- `Tools/reference/mujoco_g1.py`, `Tools/reference/scene_mujoco.py`, `Tools/scenes/g1_boxes.py`.
