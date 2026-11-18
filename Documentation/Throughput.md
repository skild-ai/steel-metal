# Serial Metal throughput

## G1 and MuJoCo on the M5 (2026-11-17)

The 4,096-world G1 benchmark holds the standing 29-joint robot over a floor
with two free boxes. A world-frame is 20 ms of simulated time. Both engines
take two 10 ms physics steps and run collision detection on every step in
the strict comparison. Both return final states to CPU memory. Steel uses
eight solver iterations. MuJoCo 4.0.1 uses its native Newton solver, 10 CPU
threads, and a constant position target. The engines have different contact
laws and convex geometry representations. Steel's importer reports hull
simplification; equality of trajectories across engines is not expected.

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
python Tools/reference/mujoco_g1.py /path/to/unitree_g1/mjcf/g1_29dof.xml \
  --worlds 4096 --threads 10 --control-steps 68 --dt 0.01 --pelvis-height 0.793 --final-state-only
```

The replicated binding now maps shape exclusions against shared static
colliders to their live copy. Previously later worlds could contact a
fully filtered duplicate floor. The corrected G1 schedule has 114 pairs
per world (466,944 total) and peaked at 10 touching pairs per world. The
earlier 20-pair result included the replication defect.

In an alternating four-round metal-perf run with 15 s cooldowns and round 1
discarded, world-frames per wall second were:

| Strict G1 path | Round 2 | Round 3 | Round 4 | Paired throughput vs MuJoCo |
|---|---:|---:|---:|---:|
| MuJoCo final-state-only | 114,578 | 117,236 | 117,860 | 1.000× |
| Steel spatial grid, full contacts, mass each step | 110,605 | 108,174 | 109,086 | 0.938× |
| Steel precomputed pairs, reduction on, mass every four steps | 141,453 | 138,582 | 138,636 | 1.197× |

Model construction and compilation are outside both timers. MuJoCo reuses one data object per worker and times each world's reset, initial-state load and control initialization. Steel initializes its worlds before timing. Steel queued 68 control
frames, synchronized and downloaded final state. MuJoCo issued native
136-step calls on ten threads, retaining one final state per world. The
Metal state was finite in every run. In two 400-frame, 128-world checks
the optimized robot stood at 0.791745 m (quiet start) and 0.792049 m
(after a 3° roll and 2 cm drop). Its greatest final pelvis differences
from the corrected full-contact grid solver were 0.4552 mm and 0.1053 mm,
respectively. The largest final hinge differences were 0.02263° and
0.00422°.

A separate final-state comparison retained **all contacts**. With the command
above, Steel refreshed the mass matrix every step and reached 121,692 /
122,422 / 121,333 world-frames/s. MuJoCo reached 115,009 / 114,582 /
114,604. The paired geometric mean was **1.062×** with the timing boundaries above. The cost of MuJoCo's timed initialization was not isolated, so the steady-state ratio remains unmeasured. Setting
only `--mass-matrix-interval 4` gave 132,404 / 132,877 / 134,354, or
**1.161× MuJoCo**. These four alternating rounds used 10 s cooldowns
and discarded round 1. In both 400-frame standing checks (quiet and
perturbed), the full-contact and reduced-contact interval-four final states
were byte-identical. The grid and precomputed list enumerate pairs in
different orders, which can change an iterative solver's trajectory.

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
