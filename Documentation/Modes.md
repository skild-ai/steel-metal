# Solve modes: parity with Newton

Newton's `SolverSteel` has two orthogonal switches. steel-metal names them the same way:

| Newton | steel-metal |
| --- | --- |
| `solve_mode`: `"serial"` (default) or `"colored"` | `SteelSolveMode` (= `SteelGPUSolveMode`): `.serial`, `.colored` |
| `articulated_contact_response`: `"immediate"` (default) or `"propagation"` | `SteelArticulatedContactResponse`: `.immediate`, `.propagation` |
| `ValueError` for `colored` without `propagation` | `SteelSolverConfiguration.init` throws `SteelConfigurationError.coloredRequiresPropagation` |

```swift
let training = try SteelMetalSolver(model: model, configuration: .throughput) // serial + immediate (Newton default)
let latency  = try SteelMetalSolver(model: model, configuration: .latency)    // colored + propagation
let other    = try SteelMetalSolver(model: model,
    configuration: SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .propagation))
let oracle   = try SteelCPUSolver(model: model, configuration: .serialPropagation)
```

- **Throughput** (`serial`): one SIMD group per world walks that world's rows in order; one dispatch
  covers the whole batch and every sweep of a pass. Use it for large batches of small worlds.
- **Latency** (`colored` + `propagation`): within one world, contact units that share no responding
  body run on separate threads, one batch after another. Use it for one or a few worlds with many
  contacts.

The old constructor `SteelMetalSolver(model:..., solveMode: .colored)` is unchanged: it runs the
historical colored schedule of dense (immediate) rows, which Newton does not offer
(`configuration` reports `nil` for it). It is kept for source compatibility; the Newton-named API
never selects it.

References below are `file:line` at the commits of this change. Newton sources are `skild-ai/newton`
commit `a7a32688`, `newton/_src/solvers/steel/` (installed in `Conformance/.venv`):
`solver_steel.py` is abbreviated `ss`, `kernels.py` `k`, `cpu_fallback.py` `cf`.

## Parity matrix

Status: **same** (same algorithm), **equivalent** (same algorithm structure, differences listed),
**missing**.

### Mode switches

| Newton option | steel-metal | Status |
| --- | --- | --- |
| `solve_mode` / `articulated_contact_response` validation (`ss:387-401`), defaults `serial`/`immediate` (`ss:2012`, `ss:2060`) | `SteelSolverConfiguration` (`SteelSolverConfiguration.swift:73-80`), `.newtonDefault`; `SteelMetalSolver.init(configuration:)` (`SteelMetalSolver.swift:376`), `SteelCPUSolver.init(configuration:)` | same |
| Deprecated spellings `matrix_free`, `split`, `propagation_colored` (`ss:311-384`) | not accepted | missing (not needed: no legacy callers) |
| `serial` + `immediate` (`ss:6900` `_launch_pgs_solve`, kernel `ss:16124`) | Metal `steel_gs_solve` (`steel.metal:4368`) over `steel_gs_iterations` (`steel.metal:4302`); CPU `gsSolve` (`SteelSolve.swift:2077`) | equivalent, see "Serial + immediate" |
| `serial` + `propagation` (`ss:12737` `_launch_propagation_solve`, CUDA kernel, CPU `cf:450`) | Metal `steel_prop_solve_serial` (`steel_propagation.metal:451`); CPU `gsSolve` propagation branch (`SteelSolve.swift:2585`) | equivalent, see "Propagation" |
| `colored` + `propagation` (`ss:12882` `_prepare_colored_sweep`, `ss:13135` `_launch_colored_sweep`) | Metal `steel_prop_solve_colored` (`steel_propagation.metal:456`); CPU oracle runs the serial order, as Newton does on CPU (`ss:2650`) | equivalent, see "Colored" |
| `colored` + `immediate` | rejected by `SteelSolverConfiguration`; the historical colored dense-row schedule stays reachable through the old `solveMode:` constructor (`steel_color_body_units` `steel.metal:4498`, `steel_gs_solve_contact_units` `steel.metal:5060`) | not a Newton mode |

### Propagation options

| Newton option | steel-metal | Status |
| --- | --- | --- |
| Loop-closing joints rejected with propagation (`ss:3046-3050`, `NotImplementedError`) | `SteelConfigurationError.unsupported` from both solvers (`SteelSolverConfiguration.swift`, `propagationUnsupportedReason`) | same |
| `propagation_same_articulation_rows=False` (default): same-articulation contacts stay dense (`k:5018-5023`) | same rule (`SteelPropagation.swift:45`, `steel_propagation.metal:107`) | same |
| `propagation_same_articulation_rows=True` (exact cross response of two links) | not implemented, no option | missing |
| `propagation_cached_response` / `_body_max` (cached `R`/`B` blocks instead of the tree walk; "equals the tree walk up to float reassociation") | not applicable: the response is formed once per step in generalized coordinates (see below), there is no per-iteration tree walk to cache | equivalent (performance option only) |
| `propagation_color_order="contact"` (greedy coloring in contact order, uncolored contacts last) | units grouped by dependency level, which reproduces the serial sweep exactly | equivalent, different batch order (see "Colored") |
| `propagation_color_order="longest_first"`, `"rotating"` | no option | missing |
| `propagation_constraint_max` (default `free_body_constraint_max + articulation_constraint_max`; overflow drops rows and flags the world, `ss:2909-2920`, `k:5076-5080`) | one row family per world, `SteelCapacity.maxRowsPerWorld` (default 64); overflow throws `SteelMetalRunError.rowCapacityExceeded` | equivalent, different capacity model |
| Sleeping, contact torsion, compliance, non-`fixed_normal` friction modes with propagation (`ss:2927-2961`) | steel-metal has none of these Newton features in either response (sleeping exists for free bodies only and is orthogonal); friction patches, joint friction and free-rigid angular friction work with propagation (Documentation/Friction.md) | n/a |
| `sweepResidualTolerance` (steel-metal-only early exit) | rejected with propagation at run (`SteelMetalSolver.validateSolveSchedule`) | steel-metal extension, immediate only |

## Serial + immediate

Both codebases build, per world, rows over the generalized coordinates of the touched articulations
(at most two blocks), compute `Y = H^-1 J^T` and `diag = J Y + cfm` once per step, and sweep the rows
in order, recomputing `J v` and updating `v += Y dλ` after every row (Newton docstring `ss:1435-1460`;
steel-metal `computeResponses` `SteelSolve.swift:1791`, Metal `steel_response` `steel.metal:3012`,
`steel_solve_row` `steel.metal:4093`). One SIMD group owns a world; one dispatch per pass covers the
batch and all sweeps (`SteelMetalSolver.swift:2738-2770`). Free bodies are 6-DOF articulations here,
so their rows are generalized rows with the body's 6x6 response; Newton has a separate free-body
row family with the same response.

That is the same algorithm structure. The equations around it differ; these are listed so the
conformance work (golden replay) can close them one by one. None of them is changed by this work.

| Topic | Newton | steel-metal |
| --- | --- | --- |
| Row order | `row_schedule="interleaved"`: joint rows then contacts then velocity limits | limits and finite-effort drives, closures (block-solved after the contacts), contacts, velocity limits (`SteelSolve.swift:1003-1100`) |
| Contact bias | `baumgarte=0.2`; speculative `contact_speculative_scale=1.0` | `beta=0.1` (`SteelModel.swift:486`), `contactSpeculativeScale=1.5` (`:529`), `maxDepenetrationVelocity=1` |
| Regularization | `contact_regularization=0` | `contactRegularization=0.01` (`SteelModel.swift:550`), position pass only |
| Friction | `friction_mode="fixed_normal"` with persistent friction patches (two anchors per region, `friction_anchor_beta=0.2`); point friction only with `friction_anchor_beta=0` | per-contact coupled 2x2 tangent block with Coulomb disk, static/kinetic band, slip events (`tangentBlock` `SteelSolve.swift:2180`, `steel_solve_tangents` `steel.metal:3689`); optional patch-wrench rows (normal, tipping, torsion; `patchWrenchContacts=true` by default) and direct contact-tree solves (`steel_contact_trees` `steel.metal:6266`) |
| Warm start | off (`contact_warmstart=False`) | on, by persistent contact identity, with an acceptance test against the zero start (`SteelSolve.swift:2774`, `steel_warm_seed` `steel.metal:5681`) |
| Joint limits | only with `enable_joint_limits=True` (default off), speed-aware activation gap | always on for finite limits, one unilateral row per side |
| Drives | `drive_mode="augmented"`: implicit PD in `H`, explicit force clamped to effort | implicit PD in `H` for unbounded effort; a finite effort becomes a bounded drive row (comparable to `drive_mode="rows"` but a different law) |
| Velocity pass | `velocity_iterations` (default 0) | `velocityIterations` (default 0) plus an automatic terminal pass for impacts and joint stops (`SteelSolve.swift:2821`) |
| Integration | symplectic Euler from the solved velocity (`ss:7895`) | CPU: its own integrator; Metal: adaptive kinetic integration (Heun/SSPRK3) with up to two contact curvature corrections (`SteelLinkedFlow.swift`, Documentation/Solver.md) |
| Loop closures | bilateral rows, optional pre-elimination | bilateral rows with relative compliance, solved as 3x3/6x6 blocks after the contacts |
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
except `floating_base_propagation` (Documentation/Conformance.md). The paragraph below is the state
after ws/parity: `chain`, `chain_limits_drive`, `incline_stick`,
`incline_slip` and `reset_worlds` pass (before: only `incline_slip`). Still out of tolerance:
`box_drop` at its landing step (3.2e-6 m > 2e-6), `floating_base` in flight (5.1e-5 m > 5e-5 at step
33, D5 suspected), `multi_world` at the box landings, `floating_base_propagation` (body_rot 2.05e-4 >
2e-4 at step 25, same in-flight drift as `floating_base`; CPU and Metal agree). With drive rows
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
- Phase order per iteration is Newton's: dense rows (limits, drives, same-articulation contacts),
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
- With shared joints and two sweeps, propagation differs from immediate by more than 1e-3 and Metal
  (serial and colored) matches the CPU oracle to 1e-5; converged 60-step runs match to 1e-4
  (`testSharedJointPropagationMetalMatchesCPU`).

## Colored

Newton colors a world's propagation units greedily by contact index so that no two units of a color
share a responding body, and solves each color as one parallel launch across all worlds (or one
fused launch per world when the worlds fit the device, `ss:12919`); units without a color run last.
Greedy coloring can move a later unit before an earlier one that shares a body, so Newton's colored
result differs from its serial propagation result.

steel-metal gives every unit the level `1 + max(level of its bodies' previous units)` and runs the
levels in order, the units of a level on separate threads of one threadgroup per world
(`steel_prop_prepare`, `steel_prop_solve_colored`). Units of a level share no body, and every body
sees its units in row order, so the colored sweep is exactly the serial propagation sweep executed in
parallel: `testColoredPropagationReproducesSerialSweep` checks agreement to 2e-5 on a dense world.
The price is more batches than a greedy coloring on graphs where the order allows reuse of colors.

The latency path is therefore: one threadgroup (up to 256 threads) per world, dense rows by its first
SIMD group, propagation units of each level in parallel, the propagation and velocity limits in
parallel over coordinates.

## Not done

- `propagation_same_articulation_rows=True`, `propagation_color_order` other than the level order,
  Newton's deprecated spellings.
- The serial + immediate equations listed in the first table remain steel-metal's own; matching
  Newton trajectories needs those closed (golden replay is workstream E).
- No Newton-produced reference was replayed for the propagation modes here; the parity evidence is
  the CPU oracle and the structural checks above.

## Measured latency and throughput

`STEEL_MODE_BENCH=1 swift test -c release --filter SteelModeBenchmarkTests` (optional
`STEEL_MODE_BENCH_WORLDS`, `STEEL_MODE_BENCH_OUTPUT`). Scene per world: the two-footed slider walker,
a two-link revolute arm resting on the ground and a free box (about 13 contacts, 12 iterations,
dt 1/240, point contacts). Step latency is the median wall time of `run(steps: 1)` (encode, commit,
wait); GPU/step and world-steps/s come from batched `run(steps: n)`. Apple M5, 2026-11-13, other
agents were using the GPU, so treat differences under about 20 % as noise.

| Mode | Worlds | Step latency (ms) | GPU per step (ms) | World-steps/s |
| --- | ---: | ---: | ---: | ---: |
| serial+immediate | 1 | 0.70 | 0.47 | 2,051 |
| serial+propagation | 1 | 0.91 | 0.73 | 1,325 |
| colored+propagation | 1 | 0.85 | 0.59 | 1,629 |
| legacy colored+immediate | 1 | 1.55 | 1.23 | 682 |
| serial+immediate | 64 | 1.06 | 0.82 | 76,038 |
| serial+propagation | 64 | 1.01 | 0.86 | 73,052 |
| colored+propagation | 64 | 0.96 | 0.81 | 77,693 |
| legacy colored+immediate | 64 | 1.44 | 1.12 | 45,411 |
| serial+immediate | 1024 | 1.67 | 1.58 | 639,442 |
| serial+propagation | 1024 | 4.63 | 4.31 | 236,465 |
| colored+propagation | 1024 | 7.33 | 6.04 | 168,949 |
| legacy colored+immediate | 1024 | 3.93 | 3.97 | 242,828 |
| serial+immediate | 4096 | 8.69 | 8.95 | 456,654 |
| serial+propagation | 4096 | 19.4 | 17.4 | 234,540 |
| colored+propagation | 4096 | 26.8 | 24.0 | 170,524 |
| legacy colored+immediate | 4096 | 18.0 | 17.2 | 232,507 |

Reading: `serial+immediate` is the throughput path (2.7x the propagation modes at 1024-4096
worlds). On this small world (13 contacts, at most a few independent units per level) the colored
propagation sweep is faster than the serial propagation sweep at 1 world but not faster than
`serial+immediate`; its parallelism pays off only when a world has many contacts on independent
bodies. The propagation preparation runs one thread per world (tree factorization, split
responses, levels) and is the main cost at large batches; it is a first implementation, not tuned.
