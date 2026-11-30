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
commit `a7a32688`, `newton/_src/solvers/steel/`:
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

`SteelBackend.makeSolver` picks the solver for a mode and a backend, and nothing that steps one depends
on which it got. The compiled scene runner and the viewer's `SimulationSession` use this interface. Content says where its solver comes from: a compiled model, which every
solver takes (the colored step packs it, `ColoredSceneInput(model:)`), or a scene packed for the
colored step from its own source (a scene folder, a scene description), which may have no model.

## Parity matrix

Feature coverage against Newton, with the evidence for each row, is in
[Newton Steel feature parity](NewtonFeatureParity.md). The tables below map Newton options to
steel-metal.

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

## Authored constraints

Mimic coefficients, enable flags, closure anchors, hinge axes and a weld's rest rotation are
fixed at construction; there are no between-step edits for them. Author the values on the model.
A closure's physical fracture is independent of its authored enable flag. The colored solver uses
the input's closure order even when it packs several constraint kinds separately.

## Propagation options

| Newton option | steel-metal | Status |
| --- | --- | --- |
| Loop-closing joints rejected with propagation (`ss:3046-3050`, `NotImplementedError`) | Serial propagation rejects loop-closing joints, including initially released joints. The native colored route retains its loop support. | same for serial propagation |
| `propagation_same_articulation_rows=False` (default): same-articulation contacts stay dense (`k:5018-5023`) | same rule (`SteelPropagation.swift:45`, `steel_propagation.metal:107`) | same |
| `propagation_same_articulation_rows=True` (exact cross response of two links) | not provided: the option is accepted only at `False` and rejected otherwise; same-articulation contacts use dense articulation rows | missing (rejected) |
| `propagation_cached_response` / `_body_max` (cached `R`/`B` blocks instead of the tree walk; "equals the tree walk up to float reassociation") | not applicable: the response is formed once per step in generalized coordinates (see below), there is no per-iteration tree walk to cache | equivalent (performance option only) |
| `propagation_color_order` (colored mode only) | Newton input is accepted only with `contact`, and the colored step colors in contact order; `longest_first` and `rotating` are rejected. Steel's native colored order remains the default for non-Newton colored input. | `longest_first` and `rotating` missing (rejected) |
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
| Loop closures | bilateral rows, optional pre-elimination (not provided in Steel) | Ball, revolute and fixed closures use 3-, 5- and 6-row blocks after contacts. Revolute closures pin the anchors and align the hinge line, leaving axial spin free. |
| Mimics | bilateral equality rows between scalar coordinates | Joint-owned rows and enabled legacy constraints compile to `q_follower = offset + scale * q_leader`; Swift serial can also couple trees within one world. |
| Bilateral pre-elimination | regularized Schur complement per articulation | Not provided. `enable_bilateral_preelimination` is accepted only at `false` and `bilateral_preelimination_include_mimics` only at `true`; other values are rejected by both scene importers, C and Python. Bilateral rows use the iterative solve. |
| Nesterov momentum | serial immediate interleaved sweep with gradient restart | `SteelOptions.nesterovMomentum` uses the same extrapolation coefficient and gradient restart for each position and velocity pass. |
| Capacity | `articulation_constraint_max=32`, `free_body_constraint_max=512`; overflow drops rows and sets `constraint_overflow` | `maxRowsPerWorld=64`; overflow throws |

## Newton-compatible options: `SteelOptions.newtonSteel`

The table above is steel-metal's default behaviour, which stays unchanged. `SteelOptions.newtonSteel`
selects Newton's equations for the differences diagnosed by the [original Newton comparisons](https://github.com/skild-ai/steel-metal/blob/6849a2db6fdbab7010ba07270a203ce0a7fce0c9/Documentation/Conformance.md) (D1–D4); `SceneCompiler` starts every Steel scene from it.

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

Golden replay with the preset (both backends), after ws/friction: every free-running golden passed.
`floating_base_propagation` asks for `solve_mode="colored"` and is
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
- Phase order per iteration is Newton's: dense rows (limits, drives, and same-articulation contacts),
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

- The serial scene-to-model compiler reports a request for `solve_mode="colored"`. The colored packer runs same-articulation contacts in the dense sweep.
- The serial + immediate equations listed in the first table remain steel-metal's own; matching
  Newton trajectories needs those closed (golden replay is workstream E).
- No Newton-produced reference was replayed for the propagation modes here; the parity evidence is
  the CPU oracle and the structural checks above.

## Measured throughput

`STEEL_MODE_BENCH=1 swift test -c release --filter SteelModeBenchmarkTests` (optional
`STEEL_MODE_BENCH_WORLDS`, `STEEL_MODE_BENCH_OUTPUT`) measures step latency, GPU time per step and
world-steps/s of the immediate and propagation responses on a two-footed slider walker, a
two-link arm and a free box per world.
