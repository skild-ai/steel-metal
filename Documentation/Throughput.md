# Serial Metal throughput

## G1 on the Apple M5

The workload runs 4,096 independent robot worlds, each with a floor and two boxes. Each 20 ms control frame contains two collision and physics steps with eight solver iterations.

For batches of at least 1,024 worlds the Metal producer enumerates the topology-allowed collider pairs
for each world once. Moving bodies still undergo narrow-phase collision
detection at each requested substep. The G1 asset excludes 705 of its 820
possible shape pairs before other filters. Scenes with more than 64 enabled
shapes per world, more than four permitted pairs per enabled shape, or more permitted pairs than the configured candidate
capacity fall back to the spatial grid. Body-pair contact reduction uses
a single owner for each pair of bodies and preserves the slot selection
order for compact, aligned contact groups. The mass-matrix interval controls
how often Steel refactors the articulated inertia.

```sh
export DEVELOPER_DIR=/Applications/Xcode-beta.app/Contents/Developer
Tools/gpu_lock.sh .build/release/steel-bench ../steel-webgpu/assets/scenes/g1_boxes \
  --worlds 4096 --substeps 2 --iterations 8 --contacts-every-substep --no-sleep \
  --rows-per-world 64 --contact-pairs-per-world 24 \
  --mass-matrix-interval 1 --pipelined --warmup 0 --frames 68 --repeats 1
```

The replicated binding now maps shape exclusions against shared static
colliders to their live copy. Previously later worlds could contact a
fully filtered duplicate floor. The corrected G1 schedule has 114 pairs
per world (466,944 total) and peaked at 10 touching pairs per world. The
earlier 20-pair result included the replication defect.

For a source-to-source comparison, the unmodified `4aea451` release was
built in a separate checkout. Both binaries used an asset copy in which the
fully excluded floor shape was explicitly disabled (Newton group zero), so
even the old compiler honored the single-floor geometry in every world.
Both retained full contacts, refreshed the mass matrix each step, disabled
sleep, and detected collisions every 10 ms. The original reached 71,962 /
68,516 / 65,577 world-frames/s. The integrated precomputed path reached
128,390 / 119,458 / 117,210, a paired **1.772×** increase. The old benchmark
excluded final readback from its pipelined timer. The integrated timer
includes it. Final pelvis displacement between implementations was at most
0.582 mm after 68 frames across all 4,096 worlds.

With full contacts and per-step mass refresh, instrumentation recorded
116 GPU dispatches and 40.48 ms of summed dispatch time on the grid path
versus 78 and 32.59 ms with precomputed pairs. Both had 16 normal and 32
friction rows in the sampled world. The largest remaining GPU costs on the
precomputed path were dynamics (9.66 ms/frame), the iterative solve
(6.30 ms), and friction-patch construction (4.16 ms). These instrumented times exclude host work.

See [Colored throughput](ColoredThroughput.md) for the cup task.
