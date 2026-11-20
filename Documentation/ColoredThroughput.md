# Colored Metal throughput

For replicas of a common scene, `ColoredScenePacker.packReplicas` chooses independent buffer planes when the base scene has no built-in controller. Each world owns its contacts, poses and joint state. Worlds share topology, time, gravity and the step schedule. Use the returned scene and batch count to initialize `ColoredSolver`, and its world-indexed methods to read state and set drive targets. The shared solver interface publishes poses and joint state in world-major order. Mouse pulls select world zero.
Both single-workgroup and sequenced solves dispatch across the independent planes. The sequenced solver shares dispatch sizes across worlds and selects the largest recent contact and color counts.

The opt-in Release `testWideBatchSteadyStateThroughput` compares two independent 2,402-body worlds with 2,400 contacts per world against two separate sequenced solvers. It uses the same physics and drive targets, with 12 warmup frames and 32 timed frames per variant, and checks each world's state and capacity every round. A loaded-system diagnostic with preflight utilization `[33, 0, 0]%` measured median wall times of 30.50 ms batched and 52.38 ms separate, and GPU times of 21.21 ms and 33.80 ms. The corresponding ratios were 1.717× wall and 1.593× GPU for this fixture.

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

The table gives wall time per frame over the three retained rounds. All 12 runs passed the task, state and capacity checks.

| Variant | Round 2 ms/frame | Round 3 | Round 4 | Paired throughput vs original |
|---|---:|---:|---:|---:|
| Original merged worlds | 33.77 | 32.80 | 33.39 | 1.0000× |
| Previously accepted batching | 17.002477 | 17.010985 | 17.051580 | 1.9574× |
| Integrated feature selection | 16.613683 | 16.680876 | 16.662206 | 2.0008× |
