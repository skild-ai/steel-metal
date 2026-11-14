# Friction: Newton's Steel and steel-metal

Every friction-related feature and option of Newton's `SolverSteel`, what steel-metal does with it,
and how it is validated. Newton is the spec (`skild-ai/newton` commit `a7a32688`, installed in
`Conformance/.venv`). Newton paths are relative to `newton/_src/solvers/steel/`: `ss`
`solver_steel.py`, `k` `kernels.py`, `fp` `friction_patches.py`, `fr` `friction.py`, `cf`
`cpu_fallback.py`, `caf` `contact_angular_friction.py`, `cc` `contact_compliance.py`, `ct`
`contact_torsion.py`. steel-metal paths are relative to `Sources/`; "before" refers to commit
`a70d2b3` (the start of this work), "now" to the commits that added this file.

Everything below is selected by `SteelOptions.newtonSteel` (`SteelMetal/SteelModel.swift:642`), the
options `SceneCompiler` starts every Steel scene from. The default `SteelOptions()` keeps steel-metal's
own friction law (`SteelFrictionModel.steelMetal`: coupled tangent disk with a static/kinetic band,
slip events, Steel's material anchors, patch-wrench rows) and every maintained test unchanged.

## Inventory

Status: **same** = Newton's algorithm reproduced; **equivalent** = same law, a documented difference
in arithmetic or row order; **missing** = not implemented, rejected by the compiler.
"Golden" = replayed against a Newton trajectory on CPU and Metal serial; "analytic" = a test against a
closed-form result; "CUDA only" = Newton rejects it on CPU (`cf:32-56`), so no golden can be exported
from this Mac and the evidence is the analytic tests plus the line-by-line comparison listed.

| Feature | Newton | Before | Now | Validated |
| --- | --- | --- | --- | --- |
| Contact friction law `friction_mode="fixed_normal"`: coupled tangent pair on the disk `mu * load` (`fr:30-136` `friction_pair_candidate`, used `cf:252-282`, `cf:337-379`) | default | different: static/kinetic band, slip events, Steel anchors (`SteelMetal/SteelSolve.swift:2192` before) | equivalent: `SteelFrictionModel.newtonFixedNormal` (`SteelMetal/SteelContactMaterial.swift:17`); CPU `tangentBlock` (`SteelMetal/SteelSolve.swift:2363`), Metal `steel_solve_tangents` (`SteelMetal/Shaders/steel.metal:4465`) with one coefficient | goldens (all contact goldens) |
| `friction_mode` `bisection`, `bisection_desaxce`, `coulomb_newton` (`ss:2322-2342`, `fr:238-440`) | CUDA only | missing | missing: `SceneCompiler` rejects (`SteelScene/SolverOptionsMapping.swift:153`) | |
| Persistent friction patches `friction_anchor_beta` (default `None` = 0.2): regions, one or two anchors per region sharing the region's normal load, carried displacement, release (`fp:113-235` `_prepare`, `fp:237` `_compatible`, `fp:598-1005` `_build`, `fp:1608` `patch_normal_load`, `fp:1624` `link_patch_rows`, `fp:1746` `finish_patch_impulses`; bias `k:6141`) | default | missing (D6: point rows, Steel's own anchors `SteelMetal/SteelFrictionAnchors.swift:12`) | same / equivalent (see "Patches"): CPU `SteelMetal/SteelFrictionPatches.swift:120` (regions), `:277` (`_build`), `:401` (release), `:462` (load), rows `SteelMetal/SteelSolve.swift:1285`; Metal `SteelMetal/Shaders/steel.metal:2264`, `:2467`, `:2556`, `:2742`, `:2453` | goldens `box_drop`, `multi_world`, `floating_base`, `incline_*`, `reset_worlds`, `box_slide`, `box_spin`; analytic `SteelNewtonFrictionTests` |
| Point friction `friction_anchor_beta=0` (`ss:2284-2286`) | CPU | different (Steel anchors and static band) | same: `frictionAnchorBeta = 0` | golden `box_slide_point` |
| Contact tangent basis (`fr:19` `contact_tangent_basis`) | | Steel basis | equivalent: rows use Steel's basis (the disk is rotation invariant); patch footprints use Newton's (`SteelMetal/SteelFrictionPatches.swift:59`) | goldens |
| Contact order of the built-in box-plane collision (row order of a pair) | collision pipeline | x outer | same for box-plane: corners x fastest (`SteelMetal/SteelSolve.swift:548`, Metal `steel_contacts`) | golden `box_drop` (fails with the old order: 2.2e-6 > 2e-6) |
| `friction_combine` `average`/`min`/`multiply`/`max` (`ss:2065`, `ss:2596`; `k:5360-5386`) | CPU | average only, other modes rejected | same: `SteelOptions.frictionCombine` (`SteelMetal/SteelContactMaterial.swift:23`; CPU `SteelMetal/SteelSolve.swift:201`, Metal `SteelMetal/Shaders/steel.metal:1168`) | golden `incline_combine` (`min`), `SceneCompilerTests.testMapsFrictionOptions` |
| `restitution_combine`, restitution clamped to `[0, 1]` (`ss:2066`, `ss:2601`; `k:5390-5411`) | CPU | average only, no clamp | same: `SteelOptions.restitutionCombine`; clamp in `SteelScene/SceneCompiler.swift:414` | `SceneCompilerTests.testMapsFrictionOptions` (no golden with a non-average mode) |
| Per-shape `mu` (`shape_material_mu`) | | per body/static/ground | same (one shape per body) | goldens |
| `contact_friction_scale` (`ss:2048`, `ss:2398`) | CPU | rejected | same: folded into the compiled coefficients (`SteelScene/SceneCompiler.swift:414`) | `SceneCompilerTests.testMapsFrictionOptions` |
| Static vs dynamic coefficient | Newton has one `mu` | static band (`staticFriction`) | same under the preset: one coefficient (`rowRest = mu`) | goldens |
| Restitution with `enable_restitution`, `restitution_velocity_threshold`: rebound `-e u_start` replaces the bias when the contact touches or arrives (`k:5415-5455`, `k:6156-6200`) | CPU | different: dropped under `steelBias` (`SteelMetal/SteelSolve.swift:1994` before) | same: `steelSteelRebound` (`SteelMetal/SteelImpact.swift:11`; CPU `SteelMetal/SteelSolve.swift:2128`, Metal `SteelMetal/Shaders/steel.metal:1939`) | golden `bounce`; analytic `SteelRestitutionTests` |
| Velocity-only iterations' right-hand side (`k:6203-6260`: rebound kept, open speculative contacts `phi/dt`, limits `phi/dt`, friction without anchor bias) | CPU | different (analytic impact targets) | same under `steelBias` (`SteelMetal/SteelSolve.swift:2190`, Metal `steel_velocity_rhs`) | not exercised by a golden (all use `velocity_iterations=0`) |
| `contact_shared_anchor`, `contact_friction_shared_anchor` (`ss:2415-2421`, `k:4740-4757` `contact_row_points`) | CPU | rejected | same (`SteelMetal/SteelSolve.swift:1285`, Metal `SteelMetal/Shaders/steel.metal:2649`) | golden `box_slide_shared` |
| `contact_friction_position_iterations` (`ss:2403`, `ss:8552` `_friction_start_iteration`, `cf:220-223`) | CPU | rejected | missing (rejected) | |
| `contact_friction_gap_max` (`ss:2409`, `k:5026`, `fp:_build` carry-only regions) | CPU | rejected | missing (rejected) | |
| `contact_warmstart` with patch impulse transport (`ss:2042`, `fp:1674` `seed_patch_impulses`) | CPU | Steel's own warm start, Newton's rejected | missing (rejected; the preset keeps Newton's default `False`) | |
| Free-rigid torsional and rolling friction: `steel:condim` 4/6, `shape_material_mu_torsional`/`_rolling`, `free_rigid_torsional_friction`/`free_rigid_rolling_friction`; rows `[normal, t1, t2, roll1, roll2, spin]` on a patch's first anchor, bounded by the pooled load (`caf:1-316`, `k:5032-5040`, `k:7104-7199`, `ss:2067-2068`, `ss:2604-2611`) | CUDA only | missing (rejected) | same (not validated against a Newton trajectory): `SteelBody.torsionalFriction`/`rollingFriction` (`SteelMetal/SteelModel.swift:131`), `SteelCPUSolver.freeRigidAngularFriction` (`SteelMetal/SteelFrictionPatches.swift:433`), rows `SteelMetal/SteelSolve.swift:1285`, solve `:2363` and `:2706`; Metal `SteelMetal/Shaders/steel.metal:2415`, `:4982`; compiler `SteelScene/SceneCompiler.swift:399` | analytic `SteelAngularFrictionTests` (spinning sphere stops at `mu_t m g / I`, rolling sphere decelerates at `mu_r g / (1.4 r)`), CPU and three Metal configurations |
| Contact torsion for articulated bodies: `steel:min_torsional_patch_radius` (`ct:59-96`, `ss:1806-1809`, `ss:2422`) | CUDA only | missing (rejected) | missing (rejected, `SteelScene/SceneCompiler.swift:412`) | |
| Contact compliance `contact_compliance`, shape `ke`/`kd` (`cc`, `ss:2474-2490`) | CUDA only | missing (rejected) | missing (rejected) | |
| Dry joint friction `enable_joint_friction`, `joint_friction`: one row per prismatic/revolute/ball/D6 DOF, impulse in `[-f dt, f dt]` around zero velocity, after the limits (`ss:2146-2160`, `ss:13522-13660`, `ss:16507-16513`) | CUDA only | missing (rejected) | same (not validated against a Newton trajectory): `SteelJoint.friction` (`SteelMetal/SteelModel.swift:81`), `RowType.jointFriction` (CPU `SteelMetal/SteelSolve.swift:1076`, `:2696`; Metal `SteelMetal/Shaders/steel.metal:1837`, `:4978`); compiler `SteelScene/SceneCompiler.swift:662` | analytic `SteelJointFrictionTests` (slider and hinge break-away, ball joint), CPU and three Metal configurations |
| Load-dependent joint friction `steel:joint_friction_load_coefficient` (`ss:1857-1870`, `k:1930-2010`) | CUDA only | missing | missing (rejected) | |
| Free-root angular damping placement (`k:953-955`; D5) and Newton's rotation update (`k:894-950` `jcalc_integrate`) | | different: implicit drag in the solve, exact exponential | same under `semiImplicitEuler`: explicit `w *= max(1 - d dt, 0)` after the pose update (`SteelMetal/SteelIntegrate.swift:119`, Metal `SteelMetal/Shaders/steel.metal:6915`), `steelRotationStep` (`SteelMetal/SteelIntegrate.swift:11`, Metal `:6755`) | goldens `floating_base`, `multi_world` |

Not friction, listed for completeness: `steel:adhesion` (`contact_adhesion.py`) and `nesterov_momentum`
are rejected; `contact_regularization`, `cfm`, `relaxation`, `contact_speculative_scale` are mapped
(Documentation/Modes.md).

## Patches

`SteelFrictionModel.newtonFixedNormal` with `frictionAnchorBeta > 0`:

1. **Regions** (`fp:_compatible`, `fp:_build`). Per collider pair (Steel bodies carry one shape, so a
   Newton body pair is one Steel pair and Newton's shape-adjacency flood reduces to "the seed and every
   later unowned contact compatible with it"): normals within `0.995`, planes within `0.02 r`, centers
   within `2 r`, equal coefficients; `r` is the smaller body radius.
2. **Anchors.** The lexicographically first member and the member farthest from it; if the
   footprint is anisotropic (`spread > 1e-6 (xx + yy)`), the two ends of its principal axis, each at
   the axial extreme with the mean transverse offset and height of the members within 5 % of the
   extent of that end. Each anchor carries two friction rows at its location (both bodies), with
   coefficient `mu / anchors` and the Coulomb disk of the region's summed normal impulses. Every
   contact keeps its normal row.
3. **History.** Anchors are matched, in Newton's order (first, then second), to the nearest unused
   anchor of the previous step of the same pair that passes Newton's gates (normal, `2 r`, `0.1 r`
   separation, `0.05 r` plane offset, support envelope, `0.1 r` carried slip). The displacement is
   parallel-transported to the new normal; a two-anchor region's planar rigid displacement field is
   evaluated at the new anchor; the SE(3) logarithm of each body's pose increment is added. The
   friction rows' bias is `frictionAnchorBeta * displacement / dt`.
4. **Release** after the solve: an unloaded region drops its anchors; so does an anchor whose
   friction is within 5 % of its Coulomb radius while the motion at the anchor opposes it.

The CPU oracle and the Metal kernels follow `fp` statement by statement; `SteelNewtonFrictionTests`
checks the region and anchor geometry directly and the CPU oracle against `.throughput`,
`.serialPropagation` and `.latency` on tumbling, landing boxes.

Differences that remain (equivalent):

- **Release motion.** Newton evaluates the anchor's velocity from the published end-of-step body
  velocities at the end-of-step pose; steel-metal uses `J v` of the anchor's friction rows with the
  final generalized velocity. Both feed a sign test at saturation only.
- **Row order of several regions.** steel-metal emits a region's rows contiguously, Newton in contact
  order; identical when a pair has one region, the usual case.
- **Footprint moments.** Newton and the CPU oracle sum them in double; Metal, which has no double,
  uses centered moments in two float passes. A footprint on the isotropy threshold can be decided
  differently: a square box landing flat with a tilt of about 1e-3 rad is one (`spread / trace` of
  1.01e-6 was measured); float32 round-off in Newton decides such a case as well.
- **Disk solver.** `steelFrictionDisk` against `friction_pair_candidate`: the same minimizer on the
  same disk (identical relaxation for `relaxation=1`), different iterations and rank-deficient
  fallbacks.
- **Capacity.** A pair is emitted whole or not at all when a world's row capacity runs out; Newton
  drops rows per contact and flags `constraint_overflow`.
- **Legacy colored schedule.** `SteelMetalSolver(solveMode: .colored)` with the immediate response
  (not a Newton mode) rejects Newton's friction; `.latency` (colored + propagation) supports it.

## Goldens

The friction goldens added by this work (Conformance/README.md lists all scenes); tolerances derived
by `Conformance/tolerance_study.py` like the others, replayed by `GoldenReplayTests`:

| Golden | Exercises | CPU | Metal serial |
| --- | --- | --- | --- |
| `box_slide` | sliding to rest with spin: anchors released while sliding, re-anchored at rest | pass (1.4e-7 m) | pass (2.1e-7 m) |
| `box_slide_point` | the same with point friction (`friction_anchor_beta=0`) | pass | pass |
| `box_slide_shared` | point friction with `contact_shared_anchor=True` | pass | pass |
| `box_spin` | the friction couple of two anchors stopping a spin | pass | pass |
| `incline_combine` | `friction_combine="min"` | pass | pass |
| `bounce` | restitution 0.6 under Steel's rebound target, then rolling | pass (1.5e-8 m) | pass (4.5e-8 m) |

CUDA-only features (joint friction, free-rigid torsional and rolling friction) have no golden; their
evidence is the analytic tests and the table's line references to Newton's kernels.

## Remaining gaps

- **Missing, CUDA only in Newton:** load-dependent joint friction, articulated contact torsion
  (`min_torsional_patch_radius`), contact compliance, the coupled `friction_mode`s. All are rejected
  by `SceneCompiler`.
- **Missing, also on Newton's CPU:** `contact_friction_position_iterations`,
  `contact_friction_gap_max`, `contact_warmstart` with patch impulse transport. Rejected.
- **External contact streams** carry no angular coefficients for static geometry: their static side
  counts as the ground's for free-rigid torsional and rolling friction.
- `floating_base_propagation` still leaves tolerance at its first contact under the propagation
  response (Documentation/Conformance.md).
