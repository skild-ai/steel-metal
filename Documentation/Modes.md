# Solve modes: parity with Newton

Newton's `SolverSteel` has two orthogonal switches, `solve_mode` and `articulated_contact_response`.
The serial Metal solver implements Newton's default solve mode. One SIMD group per world walks that
world's rows in order, and one dispatch covers the whole batch and every sweep of a pass. It is
the batch-throughput path, for large batches of small worlds. The contact response is selectable:

| Newton | steel-metal |
| --- | --- |
| `solve_mode="serial"` (default) | the only solve mode of `SteelMetalSolver` and `SteelCPUSolver` |
| `solve_mode="colored"` | `ColoredSolver` packs a scene folder, scene description or Swift model. Python and the C API also expose this mode. |
| `articulated_contact_response`: `"immediate"` (default) or `"propagation"` | `SteelArticulatedContactResponse`: `.immediate`, `.propagation`, carried by `SteelSolverConfiguration` |

```swift
let training = try SteelMetalSolver(model: model, configuration: .immediate)   // Newton default
let bodySpace = try SteelMetalSolver(model: model, configuration: .propagation)
let oracle   = try SteelCPUSolver(model: model, configuration: .propagation)
```

The colored solver groups contacts that can be solved in parallel. Select it in Python with
`solve_mode="colored"`, in the Viewer with `--mode colored`, or in `steel-bench` with
`--mode colored`. [Colored solver](Colored.md)

References below are `file:line` at the commits of this change. Newton sources are `skild-ai/newton`
commit `a7a32688`, `newton/_src/solvers/steel/` (installed in `Conformance/.venv`):
`solver_steel.py` is abbreviated `ss`, `kernels.py` `k`, `cpu_fallback.py` `cf`.

## One interface for every solver

Every solver shares `SteelSolving` (Sources/SteelMetal/SteelSolving.swift) with whoever drives it:
the CPU reference, the serial Metal solver, the resident loop and the colored step. Through it a
driver advances frames, reads the joint state (`download`), sets the drive targets and applied
forces (`uploadControls`), resets (`upload`), takes body poses (`publishPoses`, into two buffers
of `float4` the driver owns), pulls a body (`setPull`, for the solvers that do it themselves) and
changes options and gravity in place where the solver allows. The shared state has one layout, the
model's: a `SteelState` and the body order of the solver's bodies. Everything else (rows,
contacts, schedules, warm starts, the colored step's buffer table and kernel constants) belongs to
each solver, which allocates it when it is made; none of it is public.

`DemoSolver.make` picks the solver for a mode and a backend, and nothing that steps one depends
on which it got: the headless runner, the benchmark and the viewer's one `SimulationSession` drive
any of them the same way. Content says where its solver comes from: a compiled model, which every
solver takes (the colored step packs it, `ColoredSceneInput(model:)`), or a scene packed for the
colored step from its own source (a scene folder, a scene description), which may have no model.

## Parity matrix

### Feature coverage

This table compares the Metal implementation with `skild-ai/newton` at `8e248b6`.
The evidence column distinguishes analytical checks, integration tests and trajectory replays.

| Feature | Steel Metal behavior | Evidence or remaining limit |
| --- | --- | --- |
| Tree joints and drives | Fixed, free, ball, revolute, prismatic, D6 and distance joints. D6 supports per-axis targets and bounds. Distance bounds preserve tangential motion. | The five-D6 ragdoll loads and steps in the Viewer. Both solvers exclude cable joints. [Joint tests](../Tests/SteelMetalTests/SteelGeneralJointTests.swift) |
| Mimics and loops | Scalar mimic rows and ball, revolute and weld closures, including edits to enabled rows. A hinge leaves axial rotation free. | Serial and colored tests exercise authored constraints. Colored replicas sharing one constraint table share edits. [Constraint edits](#editing-authored-constraints) |
| Contact friction | Fixed-normal, bisection, De Saxcé and Coulomb-Newton on Metal. As in Newton, dense articulated rows use bisection for De Saxcé and fixed-normal for Coulomb-Newton. | Analytical tests check normal speed, impulse magnitude and slip direction. The CPU reference supports fixed-normal friction. [Contact tests](../Tests/SteelMetalTests/SteelContactParityTests.swift) |
| Adhesion and angular friction | Metal supports tensile contact impulses and free-rigid rolling and torsional friction. | Holding and pull-off are tested. Articulated torsion and compliant contacts are available in colored mode. Serial still lacks both and Newton’s patch-impulse warm start. [Friction coverage](Friction.md) |
| Articulated response | Serial immediate and propagation responses, plus colored propagation with contacts between links of one articulation. | Self-contact tests check the combined impulse and reaction. Colored supports contact-order coloring. Newton also offers longest-first ordering. The floating-base propagation replay differs at first contact. [Self-contact tests](../Tests/SteelMetalTests/SteelColoredSameArticulationPropagationTests.swift) |
| Solver acceleration | Nesterov momentum and optional bilateral pre-elimination. Serial pre-elimination uses immediate response with zero velocity iterations. | Newton and Steel Metal both cap pre-elimination at eight rows per articulation. [Serial constraint tests](../Tests/SteelMetalTests/SteelSerialConstraintParityTests.swift) |
| Sleeping | Supported contact islands sleep and wake. Closure owners and independent bodies are tracked separately. | Serial propagation with sleeping is rejected by both implementations. [Closure and sleep tests](../Tests/SteelNewtonSceneTests/ColoredClosureSleepTests.swift) |
| Articulation size | CPU, serial and colored Metal step the tested 300-joint, 300-DOF chain. | Large serial workspaces use device buffers. Device buffer length, signed factor offsets and the immediate solver's threadgroup budget bound the problem size. |
| Python and force readback | Model construction, both solve modes, live mimic and loop edits, per-contact forces and parent-body wrenches. | Python tests exercise force signs, reset behavior and constraint edits. [Python parity tests](../python/tests/test_solver_parity.py) |
| Trajectory agreement | Newton scene replays and one-step checks cover selected fixtures. | The passive and driven chains retain small one-step velocity residuals. The suite records these as expected failures. [Replay tests](../Tests/SteelNewtonSceneTests/GoldenReplayTests.swift) |

Status: **same** (same algorithm), **equivalent** (same algorithm structure, differences listed),
**missing**.

### Mode switches

| Newton option | steel-metal | Status |
| --- | --- | --- |
| `articulated_contact_response` (`ss:387-401`), default `immediate` (`ss:2060`) | `SteelSolverConfiguration` (`SteelSolverConfiguration.swift:41`), `.newtonDefault`; `SteelMetalSolver.init(configuration:)` (`SteelMetalSolver.swift:324`), `SteelCPUSolver.init(configuration:)` | same |
| `solve_mode`, default `serial` | `SteelMetalSolver` runs serial sweeps. `ColoredSolver` takes a packed scene from a scene folder, Swift model, or the C/Python model interface. | The scene-to-model compiler reports colored mode because it returns a serial model. |
| Deprecated spellings `matrix_free`, `split`, `propagation_colored` (`ss:311-384`) | not accepted | missing (not needed) |
| `serial` + `immediate` (`ss:6900` `_launch_pgs_solve`, kernel `ss:16124`) | Metal `steel_gs_solve` (`steel.metal:5025`) over `steel_gs_iterations` (`steel.metal:4959`); CPU `gsSolve` (`SteelSolve.swift:2077`) | equivalent, see "Serial + immediate" |
| `serial` + `propagation` (`ss:12737` `_launch_propagation_solve`, CUDA kernel, CPU `cf:450`) | Metal `steel_prop_solve` (`steel_propagation.metal:292`); CPU `gsSolve` propagation branch (`SteelSolve.swift:2585`) | equivalent, see "Propagation" |

### Nesterov on a coupled mimic chain

On an M5, a release build stepped 1,024 worlds with the same eight slider DOFs, seven mimic
rows and one world per GPU lane. The first-step maximum equality velocity residual reached
0.01 in 15 PGS sweeps and 12 Nesterov sweeps. Steady-state timing used those respective sweep
counts. Five alternating rounds used five-second cooldowns and discarded the first round.
Every measured run passed the finite-state and row-capacity checks. [Timing fixture](../Tests/SteelMetalTests/SteelNesterovTimingTests.swift)

| | PGS, 15 sweeps | Nesterov, 12 sweeps | Paired Nesterov / PGS time |
| --- | ---: | ---: | ---: |
| Wall time (ms/substep) | 0.373–0.418 | 0.401–0.422 | 1.058× |
| Position solve (ms/substep) | 0.136–0.137 | 0.167–0.168 | 1.225× |
| First-step maximum residual | 0.00866167 | 0.00879805 | |

## Editing authored constraints

Use `updateMimic` with a compiled scalar row index and `updateLoopClosure` with a compiled
closure index. Edits can change the coefficients, enable flags, closure anchors, hinge axes
or a weld's rest rotation. The resident solver waits for queued substeps before changing
their buffers. A disabled mimic retains its row slot and contributes no impulse. The
pre-elimination pass rebuilds its factor from enabled rows and current Jacobians.

A closure edit clears that closure's retained impulse. An enable flag is independent of a
closure's physical fracture. State resets preserve constraint edits. The colored solver
uses the input's closure order even when it packs several constraint kinds separately.
Omitting `world` applies the edit to all replicas. Editing one replica preserves the other
replicas’ current constraint parameters and closure impulses.

## Propagation options

| Newton option | steel-metal | Status |
| --- | --- | --- |
| Loop-closing joints rejected with propagation (`ss:3046-3050`, `NotImplementedError`) | Serial propagation and colored with `propagation_same_articulation_rows` reject loop-closing joints, including initially released joints. The default native colored route retains its loop support. | same for the opt-in paths |
| `propagation_same_articulation_rows=False` (default): same-articulation contacts stay dense (`k:5018-5023`) | same rule (`SteelPropagation.swift:45`, `steel_propagation.metal:107`) | same |
| `propagation_same_articulation_rows=True` (exact cross response of two links) | `SteelOptions.propagationSameArticulationRows` and `ColoredSceneInput.Options.propagationSameArticulationRows` evaluate both endpoint wrenches through one mass factor. The colored path uses the resulting responses in its contact law and colors by responding endpoint. Rows beyond its palette run in contact order. | serial and colored propagation |
| `propagation_cached_response` / `_body_max` (cached `R`/`B` blocks instead of the tree walk; "equals the tree walk up to float reassociation") | not applicable: the response is formed once per step in generalized coordinates (see below), there is no per-iteration tree walk to cache | equivalent (performance option only) |
| `propagation_color_order` (colored mode only) | the colored step colors in contact order; `longest_first` is refused by its packer | `longest_first` missing |
| `propagation_constraint_max` (default `free_body_constraint_max + articulation_constraint_max`; overflow drops rows and flags the world, `ss:2909-2920`, `k:5076-5080`) | one row family per world, `SteelCapacity.maxRowsPerWorld` (default 64); overflow throws `SteelMetalRunError.rowCapacityExceeded` | equivalent, different capacity model |
| Sleeping and coupled friction with serial propagation | Construction rejects these combinations. Sleeping uses immediate-response contact islands. Coupled laws use the immediate contact response. | Explicit validation |

## Serial + immediate

Both codebases build, per world, rows over the generalized coordinates of the touched articulations
(at most two blocks), compute `Y = H^-1 J^T` and `diag = J Y + cfm` once per step, and sweep the rows
in order, recomputing `J v` and updating `v += Y dλ` after every row (Newton docstring `ss:1435-1460`;
steel-metal `computeResponses` `SteelSolve.swift:1791`, Metal `steel_response` `steel.metal:3650`,
`steel_solve_row` `steel.metal:4741`). One SIMD group owns a world; one dispatch per pass covers the
batch and all sweeps (`encodeGS`, `SteelMetalSolver.swift:2235`). Free bodies are 6-DOF articulations here,
so their rows are generalized rows with the body's 6x6 response; Newton has a separate free-body
row family with the same response.

That is the same algorithm structure. The equations around it differ; these are listed so the
conformance work (golden replay) can close them one by one. None of them is changed by this work.

| Topic | Newton | steel-metal |
| --- | --- | --- |
| Row order | `row_schedule="interleaved"`: joint rows then contacts then velocity limits | limits and finite-effort drives, closures (block-solved after the contacts), contacts, velocity limits (`SteelSolve.swift:1003-1100`) |
| Contact bias | `baumgarte=0.2`; speculative `contact_speculative_scale=1.0` | `beta=0.1` (`SteelModel.swift:486`), `contactSpeculativeScale=1.5` (`:529`), `maxDepenetrationVelocity=1` |
| Regularization | `contact_regularization=0` | `contactRegularization=0.01` (`SteelModel.swift:550`), position pass only |
| Friction | `friction_mode="fixed_normal"` with persistent friction patches (two anchors per region, `friction_anchor_beta=0.2`); point friction only with `friction_anchor_beta=0` | per-contact coupled 2x2 tangent block with Coulomb disk, static/kinetic band, slip events (`tangentBlock` `SteelSolve.swift:2180`, `steel_solve_tangents` `steel.metal:4338`); optional patch-wrench rows (normal, tipping, torsion; `patchWrenchContacts=true` by default) and direct contact-tree solves (`steel_contact_trees` `steel.metal:5696`) |
| Warm start | off (`contact_warmstart=False`) | on, by persistent contact identity, with an acceptance test against the zero start (`SteelSolve.swift:2774`, `steel_warm_seed` `steel.metal:5140`) |
| Joint limits | only with `enable_joint_limits=True` (default off), speed-aware activation gap | always on for finite limits, one unilateral row per side |
| Drives | `drive_mode="augmented"`: implicit PD stays in `H` when the explicit force saturates | Serial and colored Newton imports retain the implicit diagonal and clamp the explicit force. Native finite-effort drive rows bound the solved impulse. |
| Velocity pass | `velocity_iterations` (default 0) | `velocityIterations` (default 0) plus an automatic terminal pass for impacts and joint stops (`SteelSolve.swift:2821`) |
| Integration | symplectic Euler from the solved velocity (`ss:7895`) | CPU: its own integrator; Metal: adaptive kinetic integration (Heun/SSPRK3) with up to two contact curvature corrections (`SteelLinkedFlow.swift`, Documentation/Solver.md) |
| Loop closures | bilateral rows, optional pre-elimination | Ball, revolute and fixed closures use 3-, 5- and 6-row blocks after contacts. Revolute closures pin the anchors and align the hinge line, leaving axial spin free. |
| Mimics | bilateral equality rows between scalar coordinates | Joint-owned rows and enabled legacy constraints compile to `q_follower = offset + scale * q_leader`; Swift serial can also couple trees within one world. |
| Bilateral pre-elimination | regularized Schur complement per articulation | Optional serial immediate projection of the predictor and other row responses. Up to eight rows per articulation, with mimic inclusion independently selectable. Requires Newton integration and bias, zero velocity iterations, and same-articulation dynamic endpoints for projected closures. Steel Metal’s physical loop rotor extension is iterative. Unsupported options in Newton scene files are recorded as compilation issues; explicit Swift/C/Python solver options are rejected. |
| Nesterov momentum | serial immediate interleaved sweep with gradient restart | `SteelOptions.nesterovMomentum` uses the same extrapolation coefficient and gradient restart for each position and velocity pass. |
| Capacity | `articulation_constraint_max=32`, `free_body_constraint_max=512`; overflow drops rows and sets `constraint_overflow` | `maxRowsPerWorld=64`; overflow throws |

## Newton-compatible options: `SteelOptions.newtonSteel`

The table above is steel-metal's default behaviour, which stays unchanged. `SteelOptions.newtonSteel`
selects Newton's equations for the differences diagnosed by the golden replays
(Documentation/Conformance.md, D1-D4); `SceneCompiler` starts every Steel scene from it.

| Field | Default | `.newtonSteel` | Closes |
| --- | --- | --- | --- |
| `integrator` (construction time) | `.kineticFlows` | `.semiImplicitEuler`: no passive-tree kinetic drift, centroidal translation, free-rotation flow or Metal linked flow on either backend | D2, and D3 under the preset |
| `massMatrixRelativeLoad` | `1e-5` | `0` (the `1e-5` pivot clamp stays) | D4 |
| `impactModel` | `.analyticTargets` | `.steelBias`: `beta*phi/dt` / `contactSpeculativeScale*phi/dt` (limits `phi/dt`), no impact targets, no forced terminal pass; restitution is Steel's rebound target `-e u_start` (Documentation/Friction.md) | D1 |
| `jointLimitActivationGap` / `...SpeedScale` | `inf` / `0` (every finite limit, every step) | `0.05` / `2`, gated on `v_hat` (`kernels.py:8418`) | D1 (limits) |
| `contactWarmStart` | `true` | `false` (Newton `contact_warmstart=False`) | |
| `frictionModel`, `frictionAnchorBeta` | `.steelMetal` | `.newtonFixedNormal`, `0.2`: Steel's fixed_normal friction with persistent friction patches (Documentation/Friction.md) | D6 |
| free-root damping and rotation update (with `integrator`) | implicit drag in the solve, exponential map | explicit `w *= max(1 - d dt, 0)` after the pose update, `normalize(r + 0.5 w r dt)` | D5 |
| gains | `beta 0.1`, regularization `0.01`, speculative `1.5`, velocity-limit fraction `0.9`, patch wrenches on, depenetration cap 1 m/s | `0.2`, `0`, `1`, `0`, point rows, unbounded | |

Golden replay with the preset (both backends), after ws/friction: every free-running golden passes
(Documentation/Conformance.md). `floating_base_propagation` asks for `solve_mode="colored"` and is
an unsupported-configuration check, not a replay. The paragraph below is the state
after ws/parity: `chain`, `chain_limits_drive`, `incline_stick`,
`incline_slip` and `reset_worlds` pass (before: only `incline_slip`). Still out of tolerance:
`box_drop` at its landing step (3.2e-6 m > 2e-6), `floating_base` in flight (5.1e-5 m > 5e-5 at step
33, D5 suspected), `multi_world` at the box landings. With drive rows
(`drive_mode="rows"`) the compiler keeps every limit row, as Steel does.

D3 for the default options is not unified: Metal's linked flow covers driven and limited trees and
the CPU oracle does not. Restricting Metal to the CPU rule breaks maintained tests that pin the
linked flow on limited trees (`SteelLinkedFlowTests`, `SteelSplitTransportTests`,
`SteelWarmAcceptanceTests`); extending the CPU drift to driven trees is the other way and is not done.
`SteelNewtonPresetTests.testPresetDrivenLimitedChainAgreesAcrossBackends` checks CPU/Metal agreement
under the preset.

## Masked history reset

`resetHistory(worldMask:)` on `SteelCPUSolver` and `SteelMetalSolver` (`SteelWorldReset.swift`) is
Newton's `reset(state, world_mask)` for the history: the mask has `world_count + 1` entries (the last
for global articulations, which Steel does not have) or `world_count`. For the selected worlds it
clears warm-start impulses of contacts and closures, friction-patch anchors (on Metal re-stamped so a
cleared anchor reads as at the start of a run), built-in contact feature slots and staged contacts,
external pair identities, row and position impulses, broken closures, sleep state and Metal's
kinetic-flow step control. The caller writes the worlds' state as before. Bitwise checks:
`ResetReplayTests.testMaskedResetWithMaskedHistoryReset` (Metal, `reset_worlds`) and
`SteelNewtonPresetTests.testMaskedResetReplaysBitwiseOnBothBackends` (CPU and Metal). With
`massMatrixInterval > 1` the reset refreshes every world's factor at the next step.

## Propagation

Newton (`ss:12108` setup, `ss:12737` sweep, `k:8848` row response, `k:10014` body response,
`k:10274` tree propagation, `cf:450` CPU sweep) solves a contact row against the COM twist of each
touched body with that body's 6x6 response from the articulated-body factorization, accumulates the
row impulses on the bodies, and after every sweep propagates them through the trees to the joint
velocities, which also refreshes every twist. The row step uses the *split* response: with `n_j` the
number of contact-bearing bodies whose root path contains joint `j`, the response is
`sum_j n_j u_j^T D_j^-1 u_j` instead of `sum_j u_j^T D_j^-1 u_j` (`k:8812`, `k:10159-10186`).

steel-metal implements the same iteration in generalized coordinates (`SteelPropagation.swift`,
`steel_propagation.metal`):

- The body twist `A_b v` is replaced by a private copy of the articulation velocity per
  contact-bearing body; a row reads `J v_b`, which equals Newton's `j . twist_b` because
  `J = A_b^T j`.
- The 6x6 response becomes `Ysplit = Y + L^-1 diag((n_j - 1) / D_j) L^-T J^T`, from the leaf-first
  factorization `H = L^T D L` (Featherstone, RBDA table 6.3), which is the factorization the
  articulated-body algorithm performs; `J Ysplit = sum_j n_j u_j^T D_j^-1 u_j`. `H` is reconstructed
  from the factor the immediate response uses, so without shared joints `Ysplit = Y` exactly.
  Newton forms the diagonal from the split response as well (`k:8896-8928`).
- The tree propagation is `v += Y (λ_end - λ_start)` over the sweep's propagation rows, the exact
  response of the same impulses.
- Phase order per iteration is Newton's: dense rows (limits, drives, and same-articulation contacts by default),
  then the propagation rows, then the propagation, then velocity limits (`ss:12796-12879`).
- All contacts, free bodies included, use propagation rows, as in Newton.

Differences from Newton's propagation:

- The per-row contact law is steel-metal's (the table above): the propagation and immediate paths
  share one row solver (`solveRow` in `SteelSolve.swift`, `steel_solve_row` on Metal). Patch-wrench
  rows and contact trees are an immediate-only extension; with propagation every contact is a point
  normal row plus a coupled tangent pair (`usesPatchWrenches`).
- Regularized rows: Newton recomputes the regularization weight against the unsplit diagonal
  (`k:8966-8970`); steel-metal applies its own regularization term with the split diagonal.
- Float32 factorization on Metal; the CPU oracle factors in double.

Consequences that the tests check (`SteelModeParityTests`):

- One contact-bearing body per articulation: propagation equals immediate up to rounding, on CPU
  and on Metal (`testPropagationEqualsImmediateWithoutSharedJoints`).
- A joint shared by two feet gives the split diagonal `2/(M+2m)` instead of `1/(M+2m)`
  (`testSplitResponseWeightsSharedJointsByContactBodies`).
- With shared joints and two sweeps, propagation differs from immediate by more than 1e-3 on the
  CPU oracle; converged 60-step runs on Metal match the oracle to 1e-4
  (`testSharedJointPropagationMetalMatchesCPU`).
- A dense multi-body world: Metal propagation follows the CPU oracle to 1e-3 over 40 steps
  (`testPropagationMetalMatchesCPUOnDenseWorld`).

Serial + propagation currently has no Newton golden: the only propagation golden,
`floating_base_propagation`, was recorded with `solve_mode="colored"` and now checks that the
scene compiler rejects it. The parity evidence for propagation is the CPU oracle and the checks
above.

## Not done

- The serial scene-to-model compiler reports a request for `solve_mode="colored"`. The colored packer runs same-articulation contacts in the dense sweep by default and in the colored propagation sweep when `propagation_same_articulation_rows` is enabled.
- The serial + immediate equations listed in the first table remain steel-metal's own; matching
  Newton trajectories needs those closed (golden replay is workstream E).
- No Newton-produced reference was replayed for the propagation modes here; the parity evidence is
  the CPU oracle and the structural checks above.

## Batch throughput: serial against colored

> **Being remeasured; the table below is superseded.** Its serial rows were taken before
> `steel-bench` played a scene folder's baked joint path on the serial solvers (the arm stood
> still), over the first frames only, and `hand_stairs` is not the Wuji comparison wanted.

### The task, run whole (2026-11-15, M5)

`steel-bench <folder> --task` (serial, `--no-sleep`, targets once a frame) and
`steel-bench --mode colored <folder> --task` (targets every substep, the scene's sleeping) run the
901-frame path from the start and check each world: the mug within 35 mm of its mark after rising
0.25 m. Wall time per frame.

| `cup_unpacking` (gripper) | worlds | ms a frame | world-frames a second | mug placed |
| --- | --- | --- | --- | --- |
| colored | 1 | 3.5 | 283 | 1 of 1 |
| colored | 16 | 11.8 | 1,359 | 16 of 16 |
| colored | 64 | 33.7 | 1,900 | 64 of 64 |
| serial immediate | 1 | 91 | 11 | 1 of 1 |
| serial immediate | 16 | 108 | 148 | 16 of 16 |
| serial propagation | 1 | 162 | 6 | 1 of 1 |
| serial propagation | 16 | 193 | 83 | **1 of 16** |

### Serial memory (2026-11-15)

The serial solver could not run 512 worlds of `cup_unpacking`: 74 MB of GPU memory a world,
18.8 GB at 256 worlds on a 24 GB machine. `steel-bench --memory` lists the buffers by name
(`BufferLedger`), and the bench prints the most rows and contact pairs any world asked for.

- The scene compiler reserves 60 rows a body and as many contact pairs as rows: 17,220 of each a
  world. Over the whole task a world asks for at most 5,699 rows and 1,465 pairs.
- The contact producer reserves 48 candidate pairs a body, and every candidate has room for a
  manifold and eight contact records, about 1.3 KB: 20 MB a world. Candidates (boxes that
  overlap) peak above 17 a collider when the pieces land; pairs with contacts stay under 5.
- With `--rows-per-world 7000 --contact-pairs-per-world 1800 --pairs-per-body 28`: 19 MB a world,
  and the whole task at 256 worlds places the mug in 256 of 256 at 473 ms a frame, 542
  world-frames a second (16 worlds: 148). 512 worlds fit; 1,024 do not yet.
- Capacity does not change the time of a frame. An earlier note here said it did; it compared
  different frames. Over frames 30 to 50 (the pile landed, the arm still), 64 worlds take 118 ms a
  frame with the default capacities and 116 ms sized.
- Serial throughput has peaked by 512 worlds. Same window, sized capacities, immediate response:
  877 world-frames a second at 256 worlds, 910 at 512, 832 at 768. More worlds than that need
  cheaper frames, not less memory.
- Where the memory is: a contact pair has eight contact slots in each of seven buffers (the
  producer's manifold, records, materials and features; the solver's staged contacts, anchors and
  friction patches, 992 bytes a pair), and a pair of this scene has 1.1 contacts. The producer
  keeps all of that for every candidate pair, touching or not. The solver's own copy of the
  records is used only when contacts are fed from the host, and is allocated regardless.
- Not done: defaults still reserve the worst case; the producer's records and manifolds are sized
  by candidates where pairs with contacts would do; the per-step work that follows capacity.

### Producer memory (2026-11-15)

The contact producer kept a manifold, eight records, materials and features for every candidate
pair, and 256 bytes of cached hierarchy leaf pairs for every proxy pair. Now:

- The stream holds only pairs that have contacts, in candidate order (a flag per candidate, a
  scan, each pair written at its place). Its capacity is `maxContactPairsPerBody` (12 a collider,
  `steel-bench --touching-pairs-per-body`); more pairs than that fail naming it. The header is
  [pairs with contacts kept, pairs with contacts demanded, failure bits], with a new bit for
  more candidates than the broad phase holds.
- Manifolds come from a pool of the same size; a candidate keeps a four-byte place in it.
- The hierarchy's emit pass repeats the count pass's short walk; the cache is gone.
- The solver's own copy of the records is made when the first host-fed stream arrives.

`cup_unpacking`, sized capacities and six touching pairs a collider: 8.3 MB a world from 19.5
(74 by default before). The whole task at 256 worlds ends in the same state, bit for bit
(`Tools/serial_reference.sh`: 35 cases identical), and takes 390 ms a frame against 472: 656
world-frames a second.

What the 8.3 MB is: the solver's eight contact slots a pair (friction patches 1.7 MB, staged
contacts 0.9, anchors 0.7), rows 1.5, the producer's records 1.1 and manifolds 0.7, candidate
lists 0.4. Under 5 MB needs the solver's slots pooled by contact (a pair here has 1.1 contacts);
that is 66 sites in `steel.metal` and has not been started.

`hand_stairs` gives a different state on every run of the serial solvers (found recording the
reference; not caused by this change).

### Serial frame cost (2026-11-15)

Where a serial frame of `cup_unpacking` goes at 256 worlds (frames 30 to 40, 311 ms): the row
solve 185 ms, friction patch rows 32 ms, the broad phase's pairs 25 ms, the convex narrow phase
14 ms.

- **The broad phase grew with the square of the worlds.** Large items (far above the median
  radius) and shared statics are tested against every item; with worlds replicated in place the
  list held every world's large items. An item now walks the shared list merged with its own
  world's, in the same order: 400 ms down to 47 ms at 1,024 worlds, 25 to 10 at 256,
  bit-identical results.
- **The row solve gives a world a SIMD group of 32 lanes**, of which a row of 8-dof blocks uses 8,
  and an M5 runs about 256 SIMD groups at a time: past 256 worlds they queue (319 ms at 512
  worlds, about 640 at 1,024). One world a lane, with the world's velocity in private storage
  (the layout small worlds already had), keeps the solve nearly flat: 232 ms at 256 worlds, 246
  at 512, 317 at 1,024. From 512 worlds a world of up to 4,096 dofs with no articulation wider
  than 16 now takes that layout (`SteelMetalSolver.packWorlds`; `steel-bench` prints `layout`).
  Its sums run in another order, so its states differ in the last bits from the SIMD group's.
  The whole task at 512 worlds places the mug in 512 of 512.
- Tried and dropped: the same layout solving in place in the velocity buffer. Slower than private
  storage (480 ms against 317 at 1,024 worlds).
- Throughput over frames 30 to 50, sized capacities, immediate response, the machine nearly
  quiet (load 5): 866 world-frames a second at 256 worlds (a SIMD group a world), 1,097 at 512
  and 1,272 at 1,024 (a lane a world). Before these two changes it peaked at 910 at 512 worlds
  and 1,024 worlds did not fit. Colored is at 1,900 over the whole task.
- Next in a frame at 1,024 worlds: friction patch rows 139 ms (each pair copies eight 112-byte
  anchor records to its stack for 1.1 contacts), the convex narrow phase 59 ms.
- A 26-dof hand makes every row's blocks 32 wide, which rules this layout out (it needs no
  articulation wider than 16): the Wuji scene stays on a SIMD group a world.

### Hand workloads and corrections (2026-11-15, late)

`Tools/scenes/cup_unpacking_wuji.py --pieces 24 --name wuji_objects` (one arm and Wuji hand, the
mug and 24 pieces, 53 bodies) and `--pieces 24 --hands 2 --name wuji_objects_two` (a second arm
and hand across the box, 81 bodies). All three solvers run both through the whole 901 frames.
Whole task at 16 worlds, wall time a frame, the machine shared with another project's jobs:

| | colored | serial immediate | serial propagation |
| --- | --- | --- | --- |
| `wuji_objects` | 7.7 ms | 22.9 ms | 118 ms |
| `wuji_objects_two` | 22.8 ms (worst frame 120 ms) | 29.1 ms | 50.6 ms |

The mug is lifted in every serial immediate world of both; elsewhere the grasp is hit and miss
(it was never tuned for these). These are not batch-size results.

Corrections to the section above:

- A lane a world is not flat with the worlds. With the machine quiet the solve took about 290 ms
  at 512 worlds, 380 at 1,024 and 600 at 1,536: it saturates near a thousand threads in flight,
  far below the 8,192 a SIMD group a world reaches, most likely for the 6.6 KB of private storage
  a thread carries. The threadgroup's shape matters little (32, 128 or 256 threads within 10%),
  except that one group of 1,024 is much slower.
- The 512-world threshold and "in place is slower" were measured while another project loaded the
  machine and need repeating.
- `SteelMetalTests` (380) pass on the layout rule.
- `hand_stairs` differs between runs from the first frame, only with the contact producer and
  only in the last bits (worlds agree to 1e-6). Not found yet.

### Throughput against MuJoCo, and what bounds the serial solve (2026-11-16)

Reference: `Tools/reference/mujoco_g1.py`, MuJoCo 3.3.7 on this M5's CPU, the m1mic-mlx workload
(Unitree G1, 29 dofs, 5 ms steps) standing on a floor with two boxes, 1,024 worlds: 6,900 physics
steps a second on one thread, 41,600 on ten. The same scene for steel-metal is
`Tools/scenes/g1_boxes.py` (exported through Newton): serial immediate, capacities sized, 37,000
steps a second at 1,024 and 4,096 worlds. Parity with a CPU, not the orders of magnitude wanted.

Where it goes (G1, 1,024 worlds): the row solve 56%, rows' responses 13%, friction patch rows 13%,
articulation dynamics 7%. A world asks for 212 rows (30 contact pairs) against MuJoCo's 16 contacts.

Inside the row solve (temporary ablation switch, interleaved runs): the full solve 60 to 65 ms, every
row as a plain scalar row 68 ms, the loop over rows alone 3.9 ms. The contact and friction logic
costs nothing; a row's plain dot product and update do: a chain of dependent device-memory loads
(metadata, Jacobian, response) with a SIMD-group barrier after every row, about 3 microseconds a
row a world at the occupancy reached.

`Tools/gpu-probe/rowprobe.swift` runs that row loop (G1's 212 rows, 47 dofs, 12 dofs touched of a
35-dof block, 8 iterations) in each layout, on the same rows, results checked against each other.
Row visits a second, millions, at 1,024 / 4,096 / 16,384 worlds:

| layout | | | |
| --- | --- | --- | --- |
| dense 35-dof rows in device memory, a SIMD group a world (today's) | 205 | 367 | 355 |
| sparse rows (12 entries), a SIMD group a world | 456 | 751 | 725 |
| the same, next row prefetched | 506 | 845 | 832 |
| sparse, prefetched, 16 lanes a world (two worlds a SIMD group) | 476 | 830 | 775 |
| sparse, one world a lane | 269 | 689 | 678 |
| **half-precision J and Y, 8-bit index, 16 lanes a world, prefetched** | 720 | **1,271** | **1,317** |
| the same rows held in threadgroup memory for all iterations | 153 | 314 | 417 |

- The solve is bound by memory traffic once latency is hidden: about 100 GB/s at the best layout.
  Bytes per row visit set the speed: 76 compressed against about 300 dense.
- Keeping rows on chip loses: 16 KB a world leaves too few worlds resident to hide anything.
- Rows in factor coordinates (Z = J L^-T, Newton's sparse path; a row is its own response, one
  float an entry, 8-bit index, 16 lanes a world, prefetched) reach 1,211 / 1,358 / 1,362 at full
  precision: as fast as the half-precision layout, so half precision is not needed.
- The probe's dense layout with the real kernel's scattered per-row arrays still runs at 292 / 351 /
  342, three times the real solve: the real kernel's gap is elsewhere (not register-limited by
  Metal's count, 1,024 threads a threadgroup) and is not yet found.
- Hand-sized (24 rows, 32 dofs, 12 iterations; noisy at load 12): factor rows 2,200 to 2,900, eight
  lanes a world at support 6 up to 3,600.
- The real solve does 116 million row visits a second on G1; the best layout 1,300. At G1's 212 rows
  and 8 iterations that bounds the solve alone near 770,000 world-steps a second (hand: 24 rows x 12
  iterations, near 4.5 million). Half precision for J and Y is a physics change to gate on quality.

Open, found by these runs:

- **Serial worlds are not alike.** Copies of one scene agree bit for bit while the pieces fall
  and differ by 1e-3 at the first frame with contacts, with either response; worlds after the
  first then agree with each other and not with the first (under propagation they all end with
  the mug at the same wrong place, 0.106 m off). The first world is treated differently by
  something in the contact path. Immediate still places the mug in every world; propagation only
  in the first.
- **`cup_unpacking_wuji`** (`Tools/scenes/cup_unpacking_wuji.py`: the same task with a 20-joint
  Wuji hand on the arm, 304 bodies, 26 robot dofs) is not yet a fair task. On colored the hand
  digs the mug out, lifts it 0.32 m and carries it, then drops it 7 cm off the mark. On serial
  immediate the mug is not lifted. Serial propagation stops at frame 225: the contact producer
  reports a failure (bit 1 of the preparation: a convex query without a certified witness, or
  pair candidates over capacity; raising `--pairs-per-body` to 128 does not change it), and that
  failure stops every world. The error names the pair: a mug wall hull against a foam capsule
  (0.66 g pieces pressed into the 139 g mug). The grasp was tuned on colored alone and is
  marginal: a second attempt with the gripper pads' friction and torsion radius on the hand and
  finger gains three times stiffer places the mug in 1 of 16 colored copies at best, and on serial
  immediate hits the same query failure between a foam capsule and a finger hull.
- Not yet equal between the modes: sleeping (off for serial, the scene's for colored) and how
  often targets are applied (a frame against a substep).

### Against MuJoCo 4, and the solve rebuilt in factor coordinates (2026-11-16, later)

**Baselines corrected.** The first MuJoCo reference was invalid: under explicit Euler the PD servos
(kd on light wrist joints) diverged within 25 steps and MuJoCo reset the worlds, so it timed
resets. The G1 scene also had two floors in both engines (the MJCF's own and one added), and in
steel-metal Newton's default 10 cm contact gap made every shin and ankle mesh near the floor a
contact. Now: `implicitfast`, kp 500 / kd 10 (the G1 stands past the timed second in both), one
floor, 2 mm gap. Both engines see 16 contacts.

Best of three, machine quiet (load 1.6); env steps are 50 Hz control steps:

| workload (this M5) | MuJoCo 4.0.1, 10 threads | steel-metal serial |
| --- | --- | --- |
| G1 + 2 boxes, 5 ms steps | 201,000 physics steps/s = 50,300 env steps/s | (not run at 5 ms) |
| G1 + 2 boxes, 10 ms steps (G1 stands in both) | 201,700 physics steps/s = **100,900 env steps/s** | 2 substeps x 8 iterations, 16 lanes a world (`STEEL_WORLD_LANES=16`): 52,500 env steps/s at 1,024 worlds, 57,700 at 4,096 (32 lanes: 48,800 / 53,200): **0.57x MuJoCo** |
| plate_rack whole path (901 frames, 4 steps of 4.17 ms) | 50,000 physics steps/s, elliptic, impratio 10 | default: 47,000 physics steps/s at 1,024 worlds, 47,300 at 4,096 (0.94x); with `contactReduction`: 87,900 at 1,024, 91,700 at 4,096 (1.8x) |

steel-metal figures are the mean frame over the whole timed run (`steel-bench` prints it as
`throughput`), as MuJoCo's are a total.

`Tools/reference/scene_mujoco.py` rebuilds any scene folder in MuJoCo (same hulls, inertias, joint
tree, drives, filters) and plays its baked path; on plate_rack MuJoCo needs elliptic cones and
impratio 10 to keep the plate in the pinch (pyramidal lets it slip). Both engines then lift the
plate 0.18 m and set it in the rack (steel-metal 0.223 / 0.279 / 0.119, MuJoCo 0.224 / 0.251 /
0.120). `steel-bench --placement x,y,z` checks a tracked body against a target.

**What changed in the serial solve** (states agree with the previous solver to 2.5e-4 after 120
frames, within the spread between identical worlds; SteelMetalTests pass):

- The mass factor is Featherstone's LTL (H = L^T L, eliminated from the last dof up): L keeps the
  tree's zeros exactly. Rows are kept in factor coordinates, Z = J L^-1, their own response; the
  solve's velocity is w = L qd. A row stores only its nonzero entries, (value, world dof) pairs, in
  its rowY slice (count in meta word 7); the host sizes BLOCK_DOFS for the two longest ancestor
  chains. Propagation, the linked flow and contact trees keep M^-1 J^T (`factorRows` false).
  Response -27%, dynamics -12%.
- `steel_solve_plan` decides each pass's units (scalar row, tangent pair, patch normals, patch
  friction) once, instead of re-deriving them through dependent loads on every sweep; impulses
  stay in threadgroup memory for the solve. Neither changed the solve's time.
- The solve's lanes a world are a compile-time choice (`STEEL_WORLD_LANES`, 32 by default):
  16 lanes (two worlds a SIMD group) is 22% faster on G1, slower on wuji_objects.

**What bounds the solve, measured.** A shadow solve (`STEEL_SHADOW=<n>`: the solve compiled with
`STEEL_EXPERIMENT n`, run on copies of the real inputs, results discarded) times variants on the
same rows. Removing bytes (sparse rows: no change), dependent unit decisions (no change), device
round trips of impulses (no change) and prefetching (slower) all failed; dropping any one piece
of the friction pair saves at most 15%. The leading hypothesis is that the solve is bound by
instruction issue: at an assumed issue rate the per-unit time is about 370 SIMD instructions a
scalar unit and 820 a tangent pair, and a SIMD group a world issues each for one world. Supporting
it: fewer units help (48 rows instead of 132 to 210 on G1 halved the frame), and two worlds a SIMD
group helped G1; against it, 16 lanes lost on wuji_objects and tied on hand_stairs. The next test
is a probe-style minimal kernel run in the shadow on the real packed rows, which gives the floor
for these rows.

**Contact reduction by body pair** (`SteelOptions.contactReduction`, off by default;
`steel-bench --reduce-contacts`; `steel_reduce_support_polygon`, after staging, one owner per body pair):
a body pair's contacts from all its shape pairs are grouped by normal (within ~18 degrees of a
group's deepest contact, up to four groups) and each group keeps four (deepest, farthest from it,
widest triangle, the point across its first edge); the rest are switched off in place, so kept
contacts keep their pair, slot, warm start and anchor. plate_rack: 100 contact points a world to
37, 322 rows to 133; the plate ends 1.8 cm from the slot target (1.6 cm before), rising 0.18 m as
before and as in MuJoCo. Over the whole 901-frame path, sized capacities (320 rows, 96 pairs, 4
pairs a body): 87,900 physics steps/s at 1,024 worlds, 91,700 at 4,096, against MuJoCo 4's
50,000 (1.8x). It is off by default because it is not yet right everywhere: in brick_pour (bricks
of 6 to 35 shapes, a 145-hull jar) three bricks end on the floor, out of the chutes, with
reduction and none without, even when only identical normals are grouped. The likely cause is the
selection within a plane, which can keep speculative points hovering over a lower surface and drop
touching ones while collision runs once a frame; it needs to choose among touching contacts first
and be validated on every compound scene. cup_unpacking still places in 8 of 8 worlds with it
(worst 2.5 cm against 1.8); wuji_objects stops at frame 409 on the producer's known
uncertified-witness failure (it lifted nothing before either).

Next: the dynamics (one thread an articulation, a dense 47 x 47 factor in private memory) and the
row builder (one thread a contact pair) are 17% and 16% of the G1 frame at 4,096 worlds; joint
velocity-limit rows are built every substep whether or not a joint is near its limit (18 of
plate_rack's 133 rows); the solve's per-unit logic (about 400 to 800 SIMD instructions) is the
remaining bound on the solve.

### Why the serial solve cannot reach 2x MuJoCo, measured (2026-11-16, evening)

G1, 4,096 worlds, 2 substeps x 8 iterations, shadow solves on the real rows (`STEEL_SHADOW`, which
now also covers the world-minor layout):

| change | result |
| --- | --- |
| dynamics threads ordered by articulation size (no 35-dof robot beside two 6-dof boxes in a SIMD group) | dynamics 11.7 -> 8.8 ms (kept) |
| one world a lane on world-minor rows (`steel_pack_rows`; element `row` of all worlds contiguous) | solve 31.4 -> 27.5 ms, frame +5% (kept; default for small worlds, `STEEL_LAYOUT=lane` forces it) |
| velocity in threadgroup memory, dof-major or lane-major | no change |
| loads batched, count read in parallel with entries (rows zero-padded to eight entries) | no change |
| next unit's rows cached in registers (prefetch) | slower in every layout (reverted) |
| patch units compiled out | no change (removed: a solver may switch patch wrenches on) |

Lean variants on the same rows (lane layout): no unit work 0.09 ms; every row reduced to dot,
clamp, update 22.6 ms against the full solve's 27.5; dots alone 10.9 ms, while entry loads alone are
1.9 ms and velocity reads at fixed dofs 0.4 ms. The lean solve takes 12.2 ms at 256 worlds and 13.3
at 1,024: it is latency, about 16 microseconds a dependent row step for a SIMD group on an almost
idle GPU (the standalone probe's lane kernel shows the same). A Gauss-Seidel sweep is hundreds of
dependent row steps a world; the GPU cannot keep enough worlds resident to hide them. The friction
and contact logic is not what costs.

The GPU engines that reach millions of steps a second (MJX, MuJoCo Warp) do not sweep rows: they
run MuJoCo's Newton solver, a few iterations a step, each dense per-world algebra (J v for all rows
at once, H = M + J^T D J, its Cholesky, a line search) with no row-to-row dependency. That is the
form that fits this hardware; it is a different contact solver (MuJoCo's soft constraints and
cones, not steel-metal's PGS with anchors and a static/kinetic band).

### Calibration: what this GPU charges, and how far the solve is from it (2026-11-16, night)

`Tools/gpu-probe/calibrate.swift` measures the pieces of a dependent row step on this M5, one chain a
lane, and counts resident SIMD groups with atomics (a group increments a counter when it starts and
decrements it when it ends; the peak is kept):

| quantity | measured |
| --- | --- |
| clock (peak FMA throughput / 10 cores x 128 lanes) | 1.30 GHz |
| dependent FMA | 2 cycles |
| dependent device load: 16 KB / 4 MB / 256 MB footprint, one SIMD group | 84 / 272 / 536 cycles |
| dependent threadgroup load | 64 cycles |
| a full row step (8 entries, velocity gather and scatter in threadgroup memory, impulse read-modify-write), one SIMD group | 431 ns (~560 cycles) |
| 4,096 worlds x 768 dependent row steps (G1's solve: 48 rows x 8 iterations x 2 passes) | 1.55 ms, all 128 SIMD groups resident |
| 65,536 worlds, same | 28 ms (about 1.8 G row steps/s, about 400 SIMD groups resident) |

The real solve (`STEEL_COUNT_RESIDENT=1` counts its resident SIMD groups) keeps every group
resident too: 128 of 128 at 4,096 worlds one world a lane, 512 at 16,384; up to about 960 one
world a SIMD group. Residency is not what limits it.

Against the calibration, on the same rows (shadow solves, lane layout, 4,096 G1 worlds): the real
solve about 32 ms; the same units with each row as dot, clamp, update (eight entries, inline) 6.5
ms; the same through `steel_row_dot` / `steel_row_add` (count read, then conditional loads, entries
loaded twice) 27 ms. No anchor reads at all: no change (an earlier "anchors are 80%" reading came from
an experiment guard that ran the lean loop; withdrawn). Rows held in registers with counts from the
plan, rows padded to 16, the anchor flag carried in the unit, private versus shared buffers,
dispatch order: no change, and reverted. The hardware runs this workload's row steps in 1.6 ms;
the solve takes 32. The 5x between the lean loop and the real units, and what remains between the
lean loop and the calibration, is the next thing to read in the shader profiler of a GPU trace
(`--capture-gputrace`).

### Earlier table (superseded)

| scene | per world | serial immediate | serial propagation | colored |
| --- | --- | --- | --- | --- |
| `hand_stairs`, a Wuji hand | 21 bodies, 26 dofs, 11 contacts, 4 x 12 | **50,700** at 1,024 (30,600 at 256) | 28,900 at 1,024 (12,700 at 256) | 8,900 at 256 |
| `plate_rack`, a gripper on an arm | 18 bodies, 9 dofs, 658 shapes, 54 contacts, 4 x 12 | 5,900 at 256 | **6,900** at 256 | 4,600 at 64 |
| `cup_unpacking`, a gripper in 276 loose pieces | 287 bodies, 8 dofs, 1,200 contacts, 2 x 8 | 1,020 at 256 | 850 at 256 | **2,100** at 64 to 128 |

- **Few contacts, many dofs: serial, immediate.** One thread per world walks a short row list, and
  a thousand worlds fill the GPU. The colored step pays its fixed stages per frame and its
  articulation solve is not the batched one. Propagation costs 1.75 times immediate on the 26-dof
  hand.
- **Many contacts: colored.** A serial world of 1,200 contacts is one thread walking thousands of
  rows, eight times a substep; the GPU runs out of worlds to run side by side at about a hundred.
  Colored spreads each color over every copy.
- **In between (the gripper with a 658-shape rack): serial, and propagation beats immediate**, by
  1.16 times at 256 worlds: with 9 dofs the body-space response is cheap and the contact rows are
  most of the work.
- Limits met: serial fails to allocate at 1,024 worlds of `plate_rack` (`rigidContactRecords`) and
  slows 12 times from 1,024 to 4,096 worlds of `hand_stairs`. The measured colored build had a
  256-articulation ceiling and a 65,534-body index limit, admitting 128 copies of `plate_rack`,
  256 of `hand_stairs`, and 228 of `cup_unpacking`. Current colored workers stride across trees.
- Colored at 64 copies of `cup_unpacking` (33 ms summed over stages): solve 34%, prepare 26%,
  narrow phase 16%, broad phase 7%, contact reduction 6%. Serial at 64 worlds: the row solve
  (`steel_gs_solve`) is 69%.
- Inside those stages (`steel-bench --mode colored <folder> --worlds 64 --profile-parts N`, each
  dispatch timed in its own command buffer): the colors' rows are 6.0 ms in 198 dispatches, 30
  microseconds each, about 5 ns a contact solve. The parts one threadgroup does are what does not
  widen with the copies: between two sweeps 3.2 ms (20 dispatches), prepare's opening 2.9 ms (0.9
  ms a substep of it is the sleeping islands) and its closing 2.7 ms. Together 8.8 ms of 24: the
  next thing to spread over threadgroups.

## Measured throughput

`STEEL_MODE_BENCH=1 swift test -c release --filter SteelModeBenchmarkTests` (optional
`STEEL_MODE_BENCH_WORLDS`, `STEEL_MODE_BENCH_OUTPUT`) measures step latency, GPU time per step and
world-steps/s of the immediate and propagation responses on a two-footed slider walker, a
two-link arm and a free box per world.
