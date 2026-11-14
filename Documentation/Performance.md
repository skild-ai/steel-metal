# Performance: single-world latency on Metal

Status 2026-11-13 (branch `ws/perf`). Target set by the owner: at most **5 ms of wall time per
displayed frame** (all substeps, collision included) for a single world under about 10k active
bodies, and ahead of steel-webgpu on its own scene set. This document is the handover of the perf
workstream: how to measure, what was found, what was changed, and the design that the next step
(a fused colored solve, "design C") has to implement. Today the target is **met on the
contact-light arm scenes and missed by an order of magnitude on every multi-hundred-body scene**;
the reason is structural and is explained in "Where the time goes".

## Measuring

Rules (agreed with the other agents on this machine):

- Every GPU measurement, trace or capture holds the shared lock:
  `STEEL_GPU_LOCK=<scratchpad>/gpu.lock Tools/gpu_lock.sh <command>` (atomic `mkdir`, owner file,
  released on exit; it also waits while `xctest`, a WebGPU browser or a dev server runs).
  Numbers taken without the lock are marked as such below.
- Report per **frame** (one frame = the scene's substeps). Wall time is the host time of one
  frame including the blocking wait; GPU time is `gpuEndTime - gpuStartTime` of the frame's
  command buffer(s).
- Accept a speedup only from uninstrumented, interleaved runs: `Tools/ab_bench.py` (ABBA order,
  cooldown before every run, round 1 discarded, medians and paired ratios). Profiles rank work;
  they do not measure it.

Tools (all in this repository):

| Tool | What it does |
| --- | --- |
| `swift build -c release --product steel-bench` | builds `.build/release/steel-bench` |
| `steel-bench <scene folder or demo> [--backend metal-serial\|metal-colored\|latency] [--frames N --warmup W --repeats R]` | wall and GPU ms per frame through the same solver construction as the viewer; prints the contact source, the detection cadence, rows and a state hash |
| `--cadence substep` | one advance per substep with a download after each (the viewer's baked-target cadence) |
| `--pipelined`, `--idle <ms>` | non-blocking submission throughput; a sleep before each frame (GPU clock-down effect) |
| `--contacts automatic\|producer\|builtin`, `--no-sleep`, `--contacts-every-substep`, `--iterations N` | explicit variants |
| `--profile N` | per-dispatch GPU time (median of N instrumented frames) through `SteelDispatchProfiler`: one encoder per dispatch with stage-boundary timestamps; pipelines are labelled with their kernel names |
| `METAL_CAPTURE_ENABLED=1 steel-bench ... --capture-gputrace x.gputrace --capture-step F` | exactly one frame step in an `MTLCaptureScope`, with labelled command buffer, encoders and debug groups (substep > stage > sweep) |
| `xcrun xctrace record --template 'Metal System Trace' --all-processes ...` + `Tools/trace_frames.py <trace> steel-bench` | per command buffer: GPU span, busy/idle, gap between frames, host encoding, driver time, GPU performance state (`--launch` does not record the process's GPU work; `--all-processes` does) |
| `Tools/all_scenes.py <steel-bench> <scenes dir> out.jsonl` | every steel-webgpu scene folder |
| `Tools/capture_readme.py` | the README next to a capture |

steel-webgpu was measured with headless Chrome (playwright-core, `--enable-unsafe-webgpu`) under
the lock, 30 warm-up + 120 frames from `sim.reset()`, default scene settings; scripts and
`all_scenes.json` are in the session scratchpad (`perf/webgpu/`). steel-webgpu always runs Steel's
colored scheme: per substep 8 dispatches (`shapes`, `broad`, `args`, `narrow`, two sort stages,
`prepare`, `solve`; the last two one workgroup each), one submit and one compute pass per frame,
no readback.

### What the Xcode 27 tools would add

`metal-perf` (github.com/computer-graphics-tools/metal-perf) needs Xcode 27 (`gpucapture`,
`gpudebug`) and cargo; neither exists here (Xcode 26.6, no Rust). With them, per scene:
`metal-perf capture --out s.gputrace -- .build/release/steel-bench <scene> --frames 3 --warmup 30 --repeats 1`,
`metal-perf profile s.gputrace --out prof`, `metal-perf shaders prof` (per-kernel time, registers,
spills), `metal-perf counters prof --group 'kernel=steel_gs_solve' --group 'kernel=steel_prop_prepare'
--group 'kernel=np_collide_convex'` (latency vs. bandwidth vs. issue limiters). Until then the
`.gputrace` captures open in Xcode's Metal debugger (Profile replay gives per-pipeline time,
limiters and the shader profiler).

## steel-metal against steel-webgpu (per frame)

steel-webgpu: locked, single run. steel-metal: as the viewer runs the scene unless noted; "before"
is the base commit `1331049` (`steel-bench` only), "after" this branch.

| Scene (substeps x iterations) | steel-webgpu ms/frame | steel-metal before | steel-metal after | meets 5 ms |
| --- | ---: | ---: | ---: | --- |
| box_turn (4 x 16), serial | 4.10 | 3.2 (unlocked) | 2.4 (unlocked) | yes |
| hand_stairs (4 x 12), serial | 7.00 | 4.6 (unlocked) | 3.3 (unlocked) | yes |
| dominoes (4 x 12), 480 boxes | 2.40 | 236 (built-in, serial, locked) | 110 (producer, colored+propagation, no sleep, locked) | no |
| cup_unpacking (2 x 8), 287 bodies | 4.00 | 64 (host feed: sleeping, locked) | 55.7 (resident, colored+propagation, no sleep, locked) | no |
| drawer_fork (4 x 8) | 14.75 | 26 (host feed: sleeping) | 25 (resident serial, no sleep; unlocked) | no |
| cereal (3 x 8), 182 bodies | 13.70 | 558 (serial; unlocked) | not re-measured | no |
| chainmail (demo) | n/a | known poorly conditioned scene (dense resting torus contacts), **not a target** | | |

The full 42-scene table was not produced in this session (the owner redirected to dominoes and
cup_unpacking); `Tools/all_scenes.py` produces it.

## Where the time goes

Per-dispatch profile (instrumented, 3-frame median, locked) and Metal System Trace.

**Frame structure.** One command buffer per frame on the resident path; GPU busy for the whole
span (box_turn: 4.13 ms span, 0.05 ms idle inside); between frames the GPU idles ~1.0 ms, of which
~0.98 ms is host encoding of ~206 dispatches (blocking cadence); the GPU sits in the Medium
performance state 60% of the span. Before this branch every substep ran full collision: 206
dispatches per box_turn frame; after, 101.

**Arm scenes (box_turn, hand_stairs).** `steel_gs_solve` (one SIMD group walking the rows) 37-50%,
convex narrow phase 16-26% before the cadence change, `steel_dynamics` (one thread per
articulation: FK, mass matrix, factor) 8-25%. Rows used vs allocated: box_turn 26 of 1,380.

**dominoes.** Built-in narrow phase (all boxes, so `.automatic` chose it): it has no broad phase,
visits every body pair (~115k) and the compiler sizes 6,917,760 rows per world: `steel_pair_scan`
26 ms/frame, `steel_gs_solve` 178 ms/frame (84%), response/warm kernels dispatched over 27,023 x 256
threads. With the producer (broad phase): serial 324 ms/frame, `steel_gs_solve` 99.3% (~7k rows x
12 sweeps x 4 substeps, ~1.4 us per row: a latency-bound dependent device-memory chain in one
SIMD group). Colored + propagation: 110 ms/frame = `steel_prop_prepare` 57.6 ms (one thread per
world, ~14 ms per substep) + `steel_prop_solve_colored` 52.6 ms (dependency levels that reproduce
the serial order form a chain along the domino line: hundreds of barrier-separated levels per
sweep, each unit a single-thread device-memory chain).

**cup_unpacking.** Serial 63.9 ms/frame (`steel_gs_solve` 96.7%); colored + propagation 55.7 ms/frame
(prepare 21.0 + solve 31.1).

**Free bodies.** Rows carry (start, width) blocks per side; a free body is a 6-dof block in both
paths. The world-wide dense walks were the propagation apply (fixed, below) and the ordered warm
start (parallelised, below).

Conclusion: neither existing schedule can reach 5 ms on the multi-hundred-body scenes. Even with
prepare parallelised, colored + propagation stays at >= ~50 ms (dominoes) / ~30 ms (cup) because of
the level count and single-thread units in device memory. Design C below is required.

## What changed in this branch

All numbers per frame. Bitwise checks compare state hashes after N frames against the base binary
with contacts detected every substep.

| Change | Effect | Results |
| --- | --- | --- |
| Contacts detected once per frame step (`SteelContactCadence.perRun`, default, at most 4 substeps per detection; `.everySubstep` explicit) for the resident producer and the built-in narrow phase | collision dispatches /4; box_turn 3.2 -> 2.4 ms, hand_stairs 4.6 -> 3.3 ms (unlocked) | not bitwise (intended): see below |
| Device-colored sweeps of one world run as one threadgroup walking all colors (was one indirect launch per color slot, 64 per sweep) | pyramid sweep share 11.4 -> 4.2 ms/frame, rubegoldberg 4.8 -> 1.4 ms/frame (instrumented) | bitwise equal |
| Ordered generalized warm-start apply: one thread per coordinate, SIMD-broadcast row metadata (was one SIMD group walking all rows) | chainmail 3.8 -> 2.4 ms/frame, pyramid 1.2 -> 0.56 (instrumented) | bitwise equal |
| Propagation apply walks per-articulation row lists built in prepare (was every row for every coordinate) | small next to prepare and levels | bitwise equal |
| `SceneCompiler` `.automatic` takes the producer above 64 shaped bodies | removes the O(bodies^2) built-in pair list (dominoes) | different contact source (visible in `CompiledScene.contactSource`, printed by steel-bench) |
| Resident `completionEvent` and `pendingWorkCompleted` | frame loop without a main-thread wait | none |

**Contact reuse across substeps.** The producer and the built-in narrow phase now run once per run
with the speculative look-ahead covering the interval. Substeps in between keep the prepared pair
identities and re-anchor the staged witnesses (`steel_contacts_capture_local`,
`steel_contacts_refresh` in `Shaders/steel.metal`): witness = body translation + detection-time
world-axis offset; the detection-time tangential separation of the two witnesses is restored; the
world normal is kept. Two simpler variants failed maintained tests and are documented in the
kernel comment: body-local (rotating) witnesses broke spinning bodies (GyroFlight, 3 rad errors);
plain translated witnesses made an undamped rolling capsule gain 60% energy in 5 s (position-pass
friction read the tangential witness drift as slip). A reuse interval of 8 made the 20-link
pendulum diverge; 4 passes. A reset mask forces detection every substep. Steel-webgpu and Newton's
examples detect every substep; this is a deliberate departure requested by the owner.

Tests run at the per-substep cadence explicitly (they compare against the CPU oracle, which
detects every substep, or are sized for it): `SteelModeParityTests.stepMetal` (CPU parity),
`SteelContactTreeTests.testMixedBatchesHoldReleaseAndSlideIndependently` (row capacity sized for one
substep's margin: the larger look-ahead demanded 639 of 645 rows),
`SteelResidentProducerTests.testRunSetsProducerTimeStepToSubstep` (now asserts both cadences),
`testBranchCopiesContactHistoryBitwiseWithProducer` (uses `.perRun(maxSubsteps: 10)` so split and
uninterrupted runs detect at the same substeps).

## Solver-side frame API for the viewer

One frame: `resident.run(steps: substeps, dt: dt, waitUntilCompleted: false)` (one command buffer,
no CPU wait); the body poses are published on the GPU into `resident.state.bodyPositions` /
`bodyRotations` at the end of the run. Set `resident.completionEvent` (an `MTLSharedEvent`): each
run signals it with the value `resident.stepCount` has after the run, so the renderer encodes
`encodeWaitForEvent(event, value:)` and reads the poses without a CPU wait. Poll
`resident.pendingWorkCompleted` before `synchronize()` (which reports failures) so the main thread
never blocks. Controls change through a `beforeStep` blit or between synchronized runs. The viewer
currently runs one advance per substep with a download after each for scenes with baked targets
(`NewtonSceneFolderLoader`, `controlSubsteps: 1`) and sleeping scenes on the host contact feed
(`DemoSolver.residentEligible`); both are the viewer agent's files.

## Design C: the fused colored latency solve (next workstream)

Goal: one colored implementation, for single interactive worlds, that reaches 5 ms/frame on
dominoes and cup_unpacking and beats steel-webgpu on its scene set; then delete A and B.

**Start from B's parts, not A's.** B already has greedy device coloring over articulations with 64
colors in two mask words and an overflow bucket (`steel_color_roots`, `steel_color_survivors`,
`steel_color_greedy`, `steel_color_prefix`, `steel_color_body_scatter`, `steel_order_overflow`),
register-resident pair units (`steel_solve_pair_unit`, `steel_gs_solve_contact_pairs`) and, in this
branch, a one-threadgroup sweep over all colors (the `[tail]` variants with
`fusedColoredSweepMaxWorlds`). A's dependency levels are the cause of its cost (hundreds of levels
on a domino chain) and are not reused.

**Unit and conflict node.** Unit = one contact pair (manifold) with its normal and friction rows:
Newton fixed-normal friction patches (`steel_friction_patch_fill`, two anchors per region) span a
manifold's points, so a per-point unit would split a patch across threads; webgpu's per-point
units do not have patches. Conflict node = articulation (a free body is its own articulation),
because an immediate row writes the whole generalized block of each articulation it touches.
Articulated robots then color their own contacts serially, which is cheap (few contacts); the
many-body cost is in free bodies.

**Greedy order.** Contact order of the prepared pairs (canonical only once the producer order is
deterministic: CarryOverAudit S3-1). The CPU oracle (`SteelSolve.swift`, `gsSolve`) must run the
same greedy order (color by color, units in contact order within a color) so parity stays
testable; today it runs the serial order for every mode.

**Where state lives.** Per world, threadgroup memory holds the generalized velocity of every
articulation that appears in a unit (free body: 6 floats). M5: 32,768 bytes per threadgroup, so
6 floats x 4 B = 24 B per free body gives 1,365 bodies; with 6 more floats for accumulated
split/propagation impulses (48 B) 682 bodies (dominoes 480 x 48 = 23 KB, cup 287 -> 13.8 KB fit).
Over budget: the same kernel with device-memory velocities (the row law is already templated on
the velocity view: `steel_gs_iterations<Lanes, Velocity, Scratch>` runs on threadgroup memory in
the serial path and device memory in the colored path). The budgets are computed in
`SteelMetalSolver.encodeGS` (`perWorldBytes`, `worldsPerTg`, `serialClosureBytes`),
`STEEL_SERIAL_WORLD_DOFS` / `serialWorldDofs` (8,144-float on-chip velocity budget), and
`cooperativeScratchBytes` / `closureScratchBytes`; C needs its own
`steelColoredOnChipBytes(model:)` there.

**Threads.** One threadgroup of 1,024 threads (32 SIMD groups) per world; one SIMD group per unit
(lanes over the 2 x BLOCK_DOFS block coordinates, as `steel_solve_pair_unit`); a color with more
units than 32 loops. `threadgroup_barrier(mem_flags::mem_threadgroup)` between colors (no device
fence needed while state is on chip).

**What to fuse (one dispatch per substep after the row build):** warm start (the ordered
per-coordinate apply from this branch), all position sweeps, closures (`steel_solve_closure_block`
after each sweep, as serial), the velocity/impact pass (`steel_velocity_rhs` then sweeps), the
friction-patch finish, and writing velocities back once. Keep `steel_dynamics`, `steel_build_rows`,
the pair count/scan/fill and `steel_response` as separate dispatches (they are parallel and short
except `steel_dynamics` on robots). Integration and pose publication can follow in the same
kernel for free bodies only; articulations keep `steel_integrate`.

**Shared row law (entry points, `Shaders/steel.metal`):** `steel_solve_row<Lanes>` (dispatch on
row type: limits, drives, contact normals, tangent pairs, patches), `steel_solve_tangents`
(coupled Coulomb disk), `steel_solve_normals` and `steel_solve_patch_friction` (patch wrenches),
`steel_solve_closure_block`, `steel_gs_iterations` (the serial sweep driver),
`steel_solve_pair_unit` / `steel_solve_colored_unit` (colored units), `steel_warm_seed`,
`steel_warm_apply_generalized_prefix`, `steel_velocity_rhs`, `steel_friction_patch_finish`. Swift:
`SteelMetalSolver.encodeStep` (stage order K1-K6), `encodeGS`, `dispatchColoredWaves`;
`SteelDeviceContactPreparation` (pair identities; `grouped` parameter for colored);
`SteelSolverConfiguration` (`.latency`); CPU: `SteelSolve.swift` (`gsSolve`, `solveRow`,
`tangentBlock`).

**Articulations and propagation.** With C's articulation conflict node the immediate response is
exact and no propagation is needed for correctness. Newton's colored mode requires propagation
(`SteelConfigurationError.coloredRequiresPropagation`); keep serial + propagation (the
`steel_prop_solve_serial` path, `SteelMetalPropagation.prepare`) as the Newton-conformant option and
define C as the latency schedule of the immediate response, documented as a Steel extension in
`Documentation/Modes.md`, or (if Newton conformance of colored is required) add per-body units
with split responses inside the fused kernel (the split response `Ysplit` is formed in
`steel_prop_prepare`; that kernel must then be parallelised: today it is one thread per world,
14 ms per substep on dominoes).

**Deletion list once C wins (owner: losers go in the same branch).** B: kernels
`steel_color_body_units`, `steel_precolored_meta/count/scatter` (host-colored path),
`steel_gs_solve_contact_units` (+ `[tail]`), `steel_gs_solve_contact_overflow`,
`steel_gs_solve_generalized`, `steel_warm_apply_generalized_rows`, the per-color indirect dispatch in
`dispatchColoredWaves`, `steel_build_rows[parallel]` / `steel_build_closure_rows` if unused by C,
cooperative dynamics if unused; Swift `usesColoredSchedule`, `hostColored`, `externalColoredWaveCount`,
`coloredFreeRigidOnly`, `SteelClosureSchedule` if unused, `SteelScheduleOverrides`, steel-bench
`--legacy-schedule`; the `solveMode: .colored` historical constructor semantics. A (colored part):
`steel_prop_solve_colored`, levels in `steel_prop_prepare` (`levelStart`, `units`, `worldMeta.z`).
Tests that pin B or A's colored order: `SteelColorChurnTests`, `SteelPairScheduleTests`,
`SteelColoredCoordinateTests`, `SteelColoredArticulationTests`, `SteelColoredProductionParityTests`,
`SteelClosureScheduleTests`, `SteelModeParityTests.testColoredPropagationReproducesSerialSweep`;
re-point behaviour tests that loop over `["serial", "colored"]` (about 40 files under
`Tests/SteelMetalTests`, plus `SteelDemosTests/DemoSmokeTests`, `SteelNewtonSceneTests/GoldenReplayTests`,
`Viewer/Tests/SteelViewerTests/ControlsTests`, `python/tests/test_state_control.py`) to C. Closure
scenes (bridge, chain, trebuchet castles) and sleeping must have a C answer or a typed error.

**Acceptance.** Under the lock, uninstrumented, ABBA (`Tools/ab_bench.py`): dominoes and
cup_unpacking at most 5 ms/frame; every steel-webgpu scene ahead of `perf/webgpu/all_scenes.json`;
serial batch throughput not regressed (`STEEL_MODE_BENCH=1 swift test -c release --filter
SteelModeBenchmarkTests` at 1/64/1024/4096 worlds).

## Open items

- The resident loop rejects sleeping, so sleeping scenes (drawer_fork, cup_unpacking, dominoes,
  plate_rack, ...) run the host contact feed in the viewer (state download, CPU kinematics and an
  upload per substep). Until GPU sleep exists, `DemoSolver.residentEligible` should take them with
  sleep off and say so.
- The built-in narrow phase has no broad phase and sizes rows quadratically
  (`CompileBuiltInShapes.capacity`); `.automatic` now avoids it above 64 shaped bodies.
- Row capacity is sized far above use (box_turn 26 of 1,380 rows; producer scenes 60 rows per
  body), and several kernels dispatch `worldCount x maxRows` threads; `steel_fill_zero` clears the
  whole warm store every substep when warm start is off.
- `steel_dynamics` runs one thread per articulation (hand_stairs: 1.5 ms/frame); the cooperative
  variant is enabled only on the colored schedule.
- Serial batch throughput (`SteelModeBenchmarkTests`) before/after was not re-measured in this
  session; the changes that touch batches are the detection cadence (fewer detections) and the
  warm-start apply thread count (unchanged at 32 threads for worlds of up to 32 coordinates).

### Silent substitutions known today

| Place | Behaviour | State |
| --- | --- | --- |
| CPU oracle with colored selected | runs the serial order | unchanged; C must fix (same greedy order) |
| Colored units beyond 64 colors | serial overflow bucket | unchanged, not reported |
| `SceneContactSource.automatic` | built-in or producer | reported by `CompiledScene.contactSource`; steel-bench prints it and the >64-body rule |
| Lenient compile, hull reduction to 64 vertices | approximations | listed in `CompiledScene.issues` |
| Row-capacity overflow | viewer/steel-demo/steel-bench regrow and restart | viewer counts regrowths; steel-bench does not print them (todo) |
| `DemoSolver` with sleeping or kinematic rotations | host contact feed instead of the resident loop | not reported (viewer agent's file) |
| Contact cadence with a reset mask | detection every substep | documented on `SteelContactCadence`, not reported |
| World-count-dependent schedules | serial lane packing (`serialWorldDofs`), fused colored sweep (1 world), pair-parallel preparation (<= 4 worlds) | bitwise-equal schedules except lane packing (not verified) |
| No velocity iterations with impacts | automatic terminal pass | documented in Solver.md |
