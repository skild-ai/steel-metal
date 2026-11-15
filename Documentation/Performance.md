# Performance: single-world latency on Metal

Status 2026-11-13 (branch `ws/perf`). Target set by the owner: at most **5 ms of wall time per
displayed frame** (all substeps, collision included) for a single world under about 10k active
bodies, and ahead of steel-webgpu on its own scene set. This document is the handover of the perf
workstream: how to measure, what was found and what was changed. Today the target is **met on the
contact-light arm scenes and missed by an order of magnitude on every multi-hundred-body scene**;
the reason is structural and is explained in "Where the time goes". The latency path for those
scenes is the colored step (Documentation/Colored.md).

## Measuring

Rules (agreed with the other agents on this machine):

- Every GPU measurement, trace, capture or GPU test run holds the shared lock:
  `Tools/gpu_lock.sh <command>` (atomic `mkdir` at `~/Library/Caches/steel-metal/gpu.lock`, or
  `STEEL_GPU_LOCK`; an owner file naming the process and the command; released on exit). A
  waiter never waits blindly: it takes over a lock whose owner process is gone, and fails after
  `STEEL_GPU_LOCK_WAIT` seconds (900) naming the owner. Numbers taken without the lock are
  marked as such below.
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
| `steel-bench <scene folder or demo> [--frames N --warmup W --repeats R]` | wall and GPU ms per frame through the same solver construction as the viewer; prints the contact source, the detection cadence, rows and a state hash |
| `steel-bench <demo> --mode colored ...` | the same for a demo on the colored step, packed from its compiled model (`--profile`, `--pipelined`, `--capture-gputrace`, `--contacts-every-substep` and `--cadence substep` time the serial solvers and are refused) |
| `steel-bench --mode colored <scene folder>...` | a scene folder on the colored step with its exact geometry: paced frames, keep-warm, `--profile N` per stage (Documentation/Colored.md) |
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
`all_scenes.json` are in the session scratchpad (`perf/webgpu/`). steel-webgpu runs a colored
schedule: per substep 8 dispatches (`shapes`, `broad`, `args`, `narrow`, two sort stages,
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
| dominoes (4 x 12), 480 boxes | 2.40 | 236 (built-in, serial, locked) | 324 (producer, serial, locked) | no |
| cup_unpacking (2 x 8), 287 bodies | 4.00 | 64 (host feed: sleeping, locked) | 63.9 (serial, locked) | no |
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
SIMD group).

**cup_unpacking.** Serial 63.9 ms/frame (`steel_gs_solve` 96.7%).

**Free bodies.** Rows carry (start, width) blocks per side; a free body is a 6-dof block in both
paths. The world-wide dense walks were the propagation apply (fixed, below) and the ordered warm
start (parallelised, below).

Conclusion: the serial schedule cannot reach 5 ms on the multi-hundred-body scenes: one SIMD group
walks every row of the world in order. Those scenes need the colored step (Documentation/Colored.md).

## What changed in this branch

All numbers per frame. Bitwise checks compare state hashes after N frames against the base binary
with contacts detected every substep.

| Change | Effect | Results |
| --- | --- | --- |
| Contacts detected once per frame step (`SteelContactCadence.perRun`, default, at most 4 substeps per detection; `.everySubstep` explicit) for the resident producer and the built-in narrow phase | collision dispatches /4; box_turn 3.2 -> 2.4 ms, hand_stairs 4.6 -> 3.3 ms (unlocked) | not bitwise (intended): see below |
| Ordered generalized warm-start apply (linked kinetic flow): one thread per coordinate, SIMD-broadcast row metadata (was one SIMD group walking all rows) | | bitwise equal |
| Propagation apply walks per-articulation row lists built in prepare (was every row for every coordinate) | small next to prepare | bitwise equal |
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
- `steel_dynamics` runs one thread per articulation (hand_stairs: 1.5 ms/frame).
- Serial batch throughput (`SteelModeBenchmarkTests`) before/after was not re-measured in this
  session; the changes that touch batches are the detection cadence (fewer detections) and the
  warm-start apply thread count (unchanged at 32 threads for worlds of up to 32 coordinates).

### Silent substitutions known today

| Place | Behaviour | State |
| --- | --- | --- |
| `SceneContactSource.automatic` | built-in or producer | reported by `CompiledScene.contactSource`; steel-bench prints it and the >64-body rule |
| Lenient compile, hull reduction to 64 vertices | approximations | listed in `CompiledScene.issues` |
| Row-capacity overflow | viewer/steel-demo/steel-bench regrow and restart | viewer counts regrowths; steel-bench does not print them (todo) |
| `DemoSolver` with sleeping or kinematic rotations | host contact feed instead of the resident loop | not reported (viewer agent's file) |
| Contact cadence with a reset mask | detection every substep | documented on `SteelContactCadence`, not reported |
| World-count-dependent schedules | serial lane packing (`serialWorldDofs`), pair-parallel preparation (<= 4 worlds) | bitwise-equal schedules except lane packing (not verified) |
| No velocity iterations with impacts | automatic terminal pass | documented in Solver.md |
