# Colored Metal throughput

For replicas of a common scene, `ColoredScenePacker.packReplicas` chooses independent buffer planes when the base scene fits the non-wide solve and has no built-in controller. Each world owns its contacts, poses and joint state. Worlds share topology, time, gravity and the step schedule. Use the returned scene and batch count to initialize `ColoredSolver`, and its world-indexed methods to read state and set drive targets. The viewer adapter operates on world zero.

The benchmark uses this selection for `--worlds`. Pose export and tracking preserve the chosen layout. Independent planes export world-local positions in world-major body order. Request explicit spacing for a shared spatial coordinate system. Per-world finite-state checks, capacity checks and the lift and placement gates cover the complete baked task.

```sh
Tools/gpu_lock.sh .build/release/steel-bench --mode colored ../steel-webgpu/assets/scenes/cup_unpacking \
  --worlds 64 --task --no-keep-warm
```

## Full-task comparison

On the Apple M5, four alternating rounds compared 64 worlds over 901 frames. The first round was discarded. All worlds passed the lift and placement gates in each run.

Each candidate pair already occupies 32 threads. When these form one SIMD
group, the narrow phase now uses a lane-zero broadcast for agreement and
SIMD extrema to select face, edge, and closest-segment features. A second
minimum selects the first winning lane on a tie, preserving the existing
scan order. Other execution widths take the threadgroup path.

The final direct three-way metal-perf comparison used the same frozen binary
for accepted and integrated, changing only shader resources. All 12 runs
passed the complete task, finite-state and capacity gates. After discarding
round 1, whole-frame wall times were:

| Variant | Round 2 ms/frame | Round 3 | Round 4 | Paired throughput vs original |
|---|---:|---:|---:|---:|
| Original merged worlds | 33.77 | 32.80 | 33.39 | 1.0000× |
| Previously accepted batching | 17.002477 | 17.010985 | 17.051580 | 1.9574× |
| Integrated feature selection | 16.613683 | 16.680876 | 16.662206 | 2.0008× |

The integrated shader improved throughput over accepted in every retained
round, with a geometric mean of 1.0222×. Its paired ratios against original
were 2.0327×, 1.9663× and 2.0039×. The mean just clears 2× on this workload,
but individual runs straddle that threshold. All eight accepted and integrated
pose dumps shared SHA-256
`281cbea8c74f94fb53dec83034cfdb9e77141499a386692306fd1eb7fce11ce8`.

## MuJoCo cup reference

MuJoCo 4.0.1 ran the same 901-frame baked control path on ten CPU threads
with 64 independent worlds. At the Steel budget of two 8.33 ms substeps
and eight solver iterations, MuJoCo achieved 2,497 world-frames/s and
lifted and placed zero cups. With four 4.17 ms substeps, 32 PGS iterations,
pyramidal friction, calibrated fingertip friction and foam damping, it lifted
and placed 64/64 cups in 439.61 s (131.17 world-frames/s). Minimum rise was
0.32349 m and maximum placement error was 0.01143 m. Across all worlds, the
275 packing pieces had zero measured position span during the last second.
Both finite-state and simulation-clock checks passed.

The tuned result measures successful task throughput at a different solver
budget. Timing overlapped other activity on the Mac. The reference records
the full state trajectory. Steel's 3,840 world-frames/s measures its colored
GPU simulation. The 2.0008× result above compares two Steel implementations.

```sh
python Tools/reference/scene_mujoco.py ../steel-webgpu/assets/scenes/cup_unpacking \
  --tuned-cup --worlds 64 --threads 10 --repeats 1
# Native viewer on macOS with the same calibration
mjpython Tools/reference/scene_mujoco.py ../steel-webgpu/assets/scenes/cup_unpacking --tuned-cup --view
```
