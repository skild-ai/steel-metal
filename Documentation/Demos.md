# Demos

`SteelDemos` holds the demo scenes of `avbd-metal`'s `GPUSimDemos` that the Steel/FPGS solver
can run: rigid bodies, stacks, articulations, joints, drives and robots built from primitives.
They are headless (this repository has no renderer). `steel-demo` runs them from the command
line, and a trajectory file lets a future viewer play a run back.

Source: `avbd-metal`, branch `codex/fpgs-ordered-colored-solve`, commit `2f70381`,
`Sources/GPUSimDemos`.

## What was ported

The scene files were copied unchanged apart from the `SimCore` → `SteelCore` import. The
scene definitions (sizes, masses, frictions, joint settings, `settings.iterations`, `dt`,
damping) were not retuned. `Demos.swift` lost the asset-bundle lookup and the entries for
the scenes below that were left out (in `Demos.all`, `make(_:scale:res:params:)` and
`tunables(_:)`); `supportsScale(_:)` is now true for every ported demo, since the fixed
showcases it excluded were not ported.

| File | Builders |
| --- | --- |
| `Demos.swift` | `ground`, `addGround`, `stack`, `boxOfBoxes`, `wall`, `slopefriction`, `ratiostack`, `pyramid`, `pendulum`, `chain`, `boxpile`, `springRatio`, `cardhouse`, `fractureWall` |
| `Demos2.swift` | `bridge`, `tensegrity`, `chainmail`, `swirl`, `treadmill`, `jenga`, `dominoes`, `buildCar`, `car`, `addGear`, `gearclock` |
| `Demos3.swift` | `marblerun` |
| `Demos4.swift` | `wreckingball`, `trebuchet` (and the castle builders), `rubegoldberg` |
| `Demos6.swift` | `android`, `androidCoaster` |
| `Demos9.swift` | `gaudiFunicular` (`GaudiFunicularBlueprint`) |
| `Demos10.swift` | `cargo`, `robotDrop` |
| `DemosActuatorLoad.swift`, `DemosContactFriction.swift`, `DemosDamping.swift`, `DemosFourBar.swift`, `DemosRestitution.swift`, `DemosSpinFlight.swift` | `actuatorLoad`, `seamSlide`, `loadedSlide`, `stickSlip`, `patchFriction`, `dragPayload`, `fourBar`, `restitution`, `precisionFall`, `gyroFlight`, `spinFlight` |

`Demos.all` lists the 36 ported catalogue names in their original order, then the demos added in
steel-metal: `armsweep` (`DemosArmSweep.swift`), a keyframed servo arm that shows the control
seam (Documentation/Control.md). `chain`,
`springRatio`, `swirl`, `gearclock` and `androidCoaster` were never in the catalogue but are
public builders, kept for tests; `springRatio` uses finite springs, which FPGS does not support.

## What was left out, and why

| Demo or file | Why |
| --- | --- |
| `cableethernet`, `cabletwisting`, `cablegrippers`, `cableplastic`, `cables` (`CableDemo.swift`, `CableEthernet.swift`, `CablePlaygrounds.swift`, `EthernetInsertionRun.swift`, `EthernetVisuals.swift`) | Cables: AVBD-only elastic rods |
| `clothfold`, `boxoncloth`, `hammock`, `drape`, `multidrape`, `clothcombo`, `flagwhip`, `ribbons`, `twist`, `bed` (`Demos5.swift`, `Demos7.swift`, `Demos8.swift`) | Cloth: AVBD-only |
| `softbody`, `softwheel`, `meshclothdrop`, `skinnedbunny` (`Demos5.swift`, `Demos8.swift`, `SoftMeshSkinning+Demos.swift`, `SkinBindGPU.swift`) | Soft bodies and skinning: AVBD-only; `skinnedbunny` also needs the Stanford bunny |
| `classicrigids` (`ClassicRigidBodiesDemo.swift`) | Needs the bundled Stanford bunny, armadillo, dragon and Utah teapot meshes and their convex decompositions |
| `convexdecomp` (`ConvexDecompositionDemo.swift`) | Needs a bundled convex-decomposition asset (`concave-u`) |
| `meshgrasp` (`MeshGraspShowcase.swift`) | Procedural, but every payload is a convex-hull mesh (which needs the external contact producer) and the scene is driven by an app-side scripted controller (`commands(at:)`) that is not part of the scene |
| `Assets/` | Third-party meshes are not redistributed here |

## The catalogue

`DemoCatalog.entries` lists all 36 ported demos plus `armsweep`, each with a name, a one-line
summary, tags and `makeScene(scale:params:)`. `DemoCatalog.unavailable` is empty: `treadmill`,
whose paddle wheels are prescribed rotating surfaces (`PhysicsScene.spinners`), runs once contacts
come from SteelCollision's producer, refreshed every substep (FPGS rejects it on built-in contacts
with `FPGSInputError.kinematicContactsRequireExternalStream`).


### Contacts

`DemoRunConfiguration.contacts` (`steel-demo run --contacts automatic|built-in|producer`) picks
the contact source. FPGS's built-in narrow phase covers analytic boxes, spheres and capsules, one
shape per dynamic body at the body origin, static shapes at their own pose, and a ground plane.
`DemoContactSupport.classify(_:)` reports which scenes this reproduces exactly; with the default
`automatic`, every other scene runs on SteelCollision's producers (`RigidContactCPUProducer` for
the CPU backend, `RigidContactGPUProducer` for Metal, see `Documentation/Collision.md`), as every
demo did with avbd-metal's AVBD pipeline:

| Built-in coverage | Demos | With the producer |
| --- | --- | --- |
| exact | all others | built-in contacts (unchanged) |
| approximated | `chainmail` (torus rings), `car` (torus hubs and tires), `cargo` (each tote is a compound of 9 offset boxes) | producer |
| external only | `treadmill` (moving surfaces) | producer |

The contact source is chosen in `DemoSetup` and applied by `DemoSolver`, so `steel-demo` and
`steel-viewer demo` behave alike. On Metal the producer runs inside the resident loop
(`FPGSResidentSolver` with `RigidContactGPUProducer`): poses are published, contacts detected and
the step solved on the GPU, every substep, in one command buffer per `advance`, with no host
round trip. Scenes the resident loop does not take (prescribed rotating surfaces: `treadmill`;
sleeping) keep the host path (state read back each substep), as does the CPU oracle with
`RigidContactCPUProducer`. In batched runs, static geometry that no joint, spring or exclusion
refers to is shared by all worlds (one ground, not one per world). The Metal
producer's speculative look-ahead (`timeStep`) is the solver substep, since contacts are
regenerated before every solver step. With `--contacts built-in` the three approximated
demos run as before. What changed, 120 frames of 4 substeps, release build, 2026-11-13:

| Demo | Built-in contacts | Producer contacts |
| --- | --- | --- |
| `chainmail` | rings pass through each other and fall to z = -12 at the 20 m/s speed cap | rings collide and stay up: lowest body at z = 2.4, peak speed 1.3 (CPU) to 7 m/s (Metal) |
| `car` | wheels have no contacts; the car rests on its chassis, peak speed about 2 m/s | the tires touch the track: lowest body 0.03 (CPU) to 0.28 m (Metal) lower, peak speed 4 (CPU) to 7 m/s (Metal) |
| `cargo` | only each tote's centred base collides; all totes end at the same height (top body z = 0.35) | totes stack on each other (top body z = 1.69) |
| `treadmill` | not runnable | runs on CPU and both Metal modes with finite state and no solver error (peak speed 5 to 10 m/s) |

Cost per solver step on the producer: `chainmail` 1.7 ms (CPU), 16.7 ms (Metal serial), 2.5 ms
(Metal colored); `car` 0.1 / 2.1 / 2.4 ms; `cargo` 0.2 / 1.8 / 1.1 ms; `treadmill` 0.2 / 2.9 /
2.3 ms (Metal look-ahead = one substep). The Metal numbers include a host round trip per substep; the GPU was shared with other
work.

Host round trip (before) against the resident loop (after), wall-clock ms per solver step
(`steel-demo run <demo> --backend <b> --worlds <w>`, release build, 2026-11-13, Apple silicon GPU
shared with other agents' jobs, so differences under about 20% are noise; 60 frames at 1 world,
20 to 30 at 64, 5 at 1,024; one run per row). "Before" also replicated the static geometry per world:

| Demo | Backend | Worlds | Before | After | World-steps/s after |
| --- | --- | ---: | ---: | ---: | ---: |
| `chainmail` | metal-serial | 1 | 28.9 | 28.1 | 36 |
| `chainmail` | metal-colored | 1 | 6.1 | 5.7 | 177 |
| `cargo` | metal-serial | 1 | 3.5 | 2.9 | 341 |
| `cargo` | metal-colored | 1 | 1.9 | 2.1 | 467 |
| `car` | metal-serial | 1 | 3.9 | 3.2 | 310 |
| `car` | metal-colored | 1 | 3.3 | 3.9 | 257 |
| `chainmail` | metal-serial | 64 | 42.7 | 36.6 | 1,750 |
| `cargo` | metal-serial | 64 | 4.2 | 3.6 | 17,600 |
| `car` | metal-serial | 64 | 18.9 | 5.9 | 10,900 |
| `cargo` | metal-serial | 1,024 | 56.7 | 13.4 | 76,700 |
| `car` | metal-serial | 1,024 | 1,478 | 28.0 | 36,600 |
| `chainmail` | metal-serial | 1,024 | 1,419 | 479 | 2,140 |

At one world the step is GPU-bound (chainmail's 155 rings in one SIMD group per world on the
serial path), so removing the round trip changes little; the gain grows with the worlds, where the
host forward kinematics and pose upload per substep dominated, and `car` gains most from sharing
its track. The "after" GPU time includes detection, which "before" timed separately. The timing table below predates the producer and shows the built-in path for the
approximated demos.

## steel-demo

```bash
swift run -c release steel-demo list [--verbose]
swift run -c release steel-demo run <name> [options]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--backend <b>` | `cpu` (`FPGSCPUSolver`, the oracle) or `metal-<mode>` for each `FPGSGPUSolveMode` (`metal-serial`: one SIMD group per world, the throughput path; `metal-colored`: colored contact groups, the latency path). A bare mode name also works | `metal-serial` |
| `--mode <m>` | GPU solve mode; implies Metal | |
| `--worlds <n>` | Batched copies of the scene in one model (`FPGSSceneCompiler.compile(worlds:)`) | 1 |
| `--steps <n>` | Scene frames to simulate | 120 |
| `--dt <s>` | Frame length | the scene's `settings.dt` |
| `--substeps <n>` | Solver steps per frame (solver `dt` = frame `dt` / substeps) | 4 |
| `--iterations <n>`, `--velocity-iterations <n>` | FPGS position and velocity iterations | 6, 1 |
| `--scale <n>` | `avbd-metal` size picker: 1 (original), 2, 4, 8, 16 | 1 |
| `--param key=value` | Demo tunable (only `gaudifunicular` has any) | |
| `--rows <n>` | Constraint rows per world | compiler recommendation |
| `--submit <n>` | Frames per Metal command buffer when not recording | 60 |
| `--record <dir>`, `--record-every <n>` | Write a trajectory | off, 1 |
| `--json` | Machine-readable result | |
| `--no-controller` | Do not run the demo's default controller | the controller runs |

Solver settings default to the FPGS preset of `avbd-metal`'s demo app: 4 substeps per scene
frame, 6 position iterations, 1 velocity iteration, 1 impact-completion sweep and point
contacts (`patchWrenchContacts = false`); everything else is `FPGSOptions()`. The scenes'
own `settings.iterations` are AVBD settings and are not used by FPGS (the app ignored them
too). Like the app, the runner grows the row capacity when a step overflows it; it restarts
the run from the initial state, so the reported run is complete and exact.

Demos meant to be actuated have a default controller (`DemoCatalogEntry.makeDefaultController`,
see Documentation/Control.md): `actuatorload` holds its authored servo set-points and `armsweep`
plays keyframes. The runner calls it once per frame, before the frame's substeps; a controlled run
therefore submits one frame per Metal command buffer.

The runner steps through `DemoSolver`, which wraps the CPU oracle or the Metal solver behind one
interface (`advance`, `download`, `uploadControls`, `upload`); the viewer uses the same type.

Backends and modes come from `FPGSGPUSolveMode.allCases`, so a new solve mode becomes a new
`metal-<mode>` backend without changes here. A solver option that is not a solve mode (for
example an articulated-contact response choice) would need one new flag that sets the
corresponding `FPGSOptions` field in `DemoRunConfiguration.options()`.

Output: the schedule, ms per frame, ms per solver step, world-steps per second (solver steps
times worlds per wall-clock second), real-time factor and, on Metal, GPU time per step; a state
summary (finite, lowest and highest body origin, mean position, peak linear and angular speed,
broken loop closures, peak constraint rows); and the first solver error, if any. The run stops
at the first error and the exit status is 1. Timing covers stepping only: compilation, solver
construction, state download and trajectory writing are excluded. On Metal, steps are submitted
`--submit` frames per command buffer (one command buffer per recorded frame when recording),
so the numbers include one commit and wait per submission.

Example:

```text
$ swift run -c release steel-demo run pyramid --backend metal-colored
demo        pyramid (scale 1)
backend     metal-colored  worlds 1  bodies/world 36  dofs/world 216
schedule    120/120 frames x 4 substeps, frame dt 0.01667 s, iterations 6+1
setup       compile 0.1 ms, solver 38.8 ms
timing      6.558 ms/frame (4 × 1.640 ms), GPU 6.008 ms/frame, 610 world-steps/s, could run at 2.54x real time
state       t=2.000 s, 36 bodies, finite true, z [0.475, 7.124], mean (-0.499, 0.001, 2.691)
            max |v| 0.027 m/s, max |w| 0.008 rad/s, broken closures 0, peak rows 834/2160
errors      none
```

## Trajectory files

`--record <dir>` writes two files.

`trajectory.bin`: little-endian `float32`, frame-major, `[frame][world][body][7]` with
`px py pz qx qy qz qw` per body (position of the body origin and its unit orientation
quaternion, world frame, z up). Body order inside a world is the order of `bodies` in the index
(FPGS order: articulation-first, not authoring order). Size: `frames * worlds * bodiesPerWorld * 28`
bytes. Worlds are batched copies at the same place; a viewer offsets them itself.

`trajectory.json`:

| Key | Meaning |
| --- | --- |
| `format`, `version` | `"steel-demo-trajectory"`, 1 |
| `demo`, `scale`, `backend`, `worlds`, `bodiesPerWorld` | The run |
| `frameDt`, `substeps`, `recordEvery`, `gravity`, `upAxis` | Timing (seconds) and frame; `upAxis` is `"z"` |
| `frames`, `frameIndices`, `frameTimes` | Number of recorded frames, their scene frame numbers and simulated times |
| `framesSimulated`, `error` | How far the run got; `error` only if it stopped early |
| `data`, `layout` | `"trajectory.bin"` and the layout string above |
| `bodies` | One entry per recorded body: `sceneBody` (index in the authored scene), `shape`, `size`, `colliders` |
| `staticBodies` | Static scene bodies with their fixed `position` and `rotation` (`[x, y, z, w]`), `shape`, `size`, `colliders` |

A collider entry has `shape` (`box`, `sphere`, `capsule`, `torus`), `size`, `localPosition`,
`localRotation` (`[x, y, z, w]`), `collisionEnabled`, and optionally `color` and
`convexHull: true` (hull vertices are not written). `size` follows `SceneCollider`: full box
extents; sphere `x` = diameter; capsule `x` = cylinder length, `y` = radius; torus `x` = major
radius, `y` = minor radius.

## Results

Every catalogued demo was run with `swift run -c release steel-demo run <name> --backend <b>
--steps 120` (scale 1, one world, defaults above: 120 frames of 4 substeps) on the CPU oracle and
in both Metal modes, on an Apple-silicon Mac on 2026-11-13. Times are wall-clock ms per solver
step. Other processes were using the GPU at the same time, so treat the numbers as indicative.
All 105 runs finished without solver errors and with finite state, with two exceptions:

- `gaudifunicular` on `metal-serial`: 9564 DOFs in one world exceed the serial schedule's
  on-chip velocity budget (8144 floats); `FPGSMetalSolver` reports
  `FPGSMetalModelError.worldDofs` and asks for colored solving. It runs colored.
- `boxofboxes` overflowed the compiler's recommended row capacity (2700 rows; the dense lattice
  demands about 2900-3000) on all three backends. The runner now grows the capacity and restarts,
  as the app did; the numbers below are from that rerun (4050 rows).

| Demo | Bodies | Contacts | CPU | Metal serial | Metal colored |
| --- | ---: | --- | ---: | ---: | ---: |
| `gaudifunicular` | 3092 | built-in | 235.026 | Metal model limit | 314.637 |
| `boxofboxes` | 45 | built-in | 2.445 | 17.969 | 4.198 |
| `stack` | 10 | built-in | 0.117 | 0.943 | 0.963 |
| `ratiostack` | 4 | built-in | 0.041 | 0.393 | 0.645 |
| `wall` | 48 | built-in | 1.009 | 6.398 | 1.681 |
| `pyramid` | 36 | built-in | 1.193 | 4.505 | 1.698 |
| `pendulum` | 21 | built-in | 0.080 | 0.859 | 0.896 |
| `boxpile` | 200 | built-in | 2.169 | 7.962 | 2.564 |
| `cardhouse` | 26 | built-in | 0.278 | 1.747 | 1.165 |
| `fracture` | 81 | built-in | 1.533 | 9.076 | 2.770 |
| `bridge` | 264 | built-in | 6.187 | 11.520 | 6.845 |
| `tensegrity` | 37 | built-in | 0.277 | 3.318 | 1.715 |
| `chainmail` | 155 | approximated | 0.112 | 0.148 | 0.367 |
| `jenga` | 54 | built-in | 1.704 | 12.072 | 2.341 |
| `dominoes` | 81 | built-in | 1.115 | 7.552 | 1.577 |
| `car` | 25 | approximated | 0.296 | 1.174 | 1.642 |
| `marblerun` | 18 | built-in | 0.557 | 1.283 | 1.098 |
| `wreckingball` | 129 | built-in | 1.846 | 10.478 | 9.288 |
| `trebuchet` | 957 | built-in | 44.880 | 146.991 | 50.233 |
| `rubegoldberg` | 13 | built-in | 0.133 | 0.937 | 0.619 |
| `cargo` | 8 | approximated | 0.074 | 0.693 | 0.647 |
| `robotdrop` | 18 | built-in | 0.110 | 2.101 | 1.662 |
| `spinflight` | 3 | built-in | 0.006 | 0.119 | 0.294 |
| `gyroflight` | 3 | built-in | 0.004 | 0.093 | 0.288 |
| `precisionfall` | 2 | built-in | 0.002 | 0.084 | 0.266 |
| `dragpayload` | 2 | built-in | 0.003 | 0.192 | 0.448 |
| `actuatorload` | 3 | built-in | 0.003 | 0.095 | 0.279 |
| `fourbar` | 3 | built-in | 0.004 | 0.124 | 0.349 |
| `restitution` | 6 | built-in | 0.013 | 0.199 | 0.421 |
| `slopefriction` | 8 | built-in | 0.082 | 0.669 | 0.515 |
| `patchfriction` | 3 | built-in | 0.029 | 0.310 | 0.467 |
| `stickslip` | 3 | built-in | 0.026 | 0.305 | 0.451 |
| `seamslide` | 2 | built-in | 0.085 | 0.544 | 1.203 |
| `loadedslide` | 10 | built-in | 0.146 | 1.148 | 1.097 |
| `android` | 92 | built-in | 1.194 | 7.957 | 2.736 |

Batched worlds show the other side. `robotdrop --worlds 256 --steps 60`: serial 4.06 ms/step,
63,031 world-steps/s; colored 5.33 ms/step, 48,005 world-steps/s. With one world the same demo
takes 2.15 ms/step serial and 1.85 ms/step colored, and `pyramid` 4.94 ms/step serial and
1.54 ms/step colored.

A single world is the latency case; the serial schedule is built for many batched worlds (one
SIMD group per world), which `--worlds` exercises. Observations from the state summaries, not
regressions of this port: `chainmail` rings fall through the floor (tori have no built-in
contacts); `car`'s torus wheels do not touch the track either; the `wall`'s overhanging end bricks
and the `cardhouse` fall, as they do physically or at this iteration budget; `trebuchet` breaks
86 (serial) and 91 (colored) castle closures on Metal but none on the CPU within two seconds. The
CPU compiles with the larger `TreeBudget.cpu`, so the two backends get different trees and
closures; this was not investigated further.

## Tests

- `Tests/SteelDemosTests` (`swift test --filter SteelDemosTests`): every catalogued demo compiles
  for both tree budgets and runs two frames of two substeps on the CPU oracle and on Metal in
  every `FPGSGPUSolveMode` without solver errors or non-finite state; a scene too wide for the
  serial schedule's on-chip velocity array (`FPGSMetalModelError.worldDofs`) is accepted on
  serial and must then run colored. Also: catalogue consistency, backend names, batched worlds
  stay identical, and a trajectory round trip. `STEEL_DEMO_SMOKE_FRAMES` raises the frame count.
- Restored solver tests that only needed demo scenes now run in `SteelMetalTests`; see
  [Tests/Quarantine/README.md](../Tests/Quarantine/README.md).
