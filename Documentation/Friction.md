# Friction: Newton's Steel and steel-metal

Every friction-related feature and option of Newton's `SolverSteel`, what steel-metal does with it,
and how it is validated. Historical golden references use `skild-ai/newton` at `a7a32688`. The
Metal anchor-history comparison uses the PR pin `8e248b6`. Newton paths are relative to `newton/_src/solvers/steel/`: `ss`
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
| `friction_mode` `bisection`, `bisection_desaxce`, `coulomb_newton` | CUDA only | colored contact blocks | serial and colored Metal use the shared point-cone solve in `SteelMetal/Shaders/ContactCone.metal` | analytic `SteelContactParityTests` |
| Persistent friction patches, `friction_anchor_beta` | One or two anchors share the final normal load. `friction_patches.py` builds the spring field, seeds tangential impulses and releases slipping or unloaded anchors. | Serial implemented the 5% release band. Colored used a narrower band and the mid-sweep normal load. | Both Metal backends use `FrictionAnchorHistory.metal` for geometric gates, displacement transport, two-anchor resampling and the final release decision. Their scheduling and history indexing differ. | `SteelFrictionAnchorHistoryTests` exercises both production GPU finish stages with the same eight inputs and advances a loaded, translating, rotating box on both solvers. `SteelNewtonFrictionTests` covers footprint geometry and serial trajectories. |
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
| `contact_friction_position_iterations` (`ss:2403`, `ss:8552` `_friction_start_iteration`, `cf:220-223`) | CPU | rejected | The final configured number of position sweeps includes friction. All velocity sweeps include friction. | `SteelContactParityTests.testFrictionGapAndPositionScheduleKeepTheNormalConstraint` |
| `contact_friction_gap_max` (`ss:2409`, `k:5026`, `fp:_build` carry-only regions) | CPU | rejected | Contacts outside the signed cutoff retain their normal rows. An eligible subset of the region supplies its friction anchors. | `SteelContactParityTests`, `SteelNewtonFrictionTests` |
| `contact_warmstart` with patch impulse transport (`ss:2042`, `fp:1674` `seed_patch_impulses`) | CPU | Steel's own warm start, Newton's rejected | Newton point and patch impulse transport, timestep scaling, decay and Coulomb clamping. The preset defaults to off. | `SteelContactParityTests.testPatchWarmStartTransportsLocalImpulseAndScalesByStepDuration` |
| Free-rigid torsional and rolling friction: `steel:condim` 4/6, `shape_material_mu_torsional`/`_rolling`, `free_rigid_torsional_friction`/`free_rigid_rolling_friction`; rows `[normal, t1, t2, roll1, roll2, spin]` on a patch's first anchor, bounded by the pooled load (`caf:1-316`, `k:5032-5040`, `k:7104-7199`, `ss:2067-2068`, `ss:2604-2611`) | CUDA only | missing (rejected) | same (not validated against a Newton trajectory): `SteelBody.torsionalFriction`/`rollingFriction` (`SteelMetal/SteelModel.swift:131`), `SteelCPUSolver.freeRigidAngularFriction` (`SteelMetal/SteelFrictionPatches.swift:433`), rows `SteelMetal/SteelSolve.swift:1285`, solve `:2363` and `:2706`; Metal `SteelMetal/Shaders/steel.metal:2415`, `:4982`; compiler `SteelScene/SceneCompiler.swift:399` | analytic `SteelAngularFrictionTests` (spinning sphere stops at `mu_t m g / I`, rolling sphere decelerates at `mu_r g / (1.4 r)`), CPU and three Metal configurations |
| Contact torsion for articulated bodies, `steel:min_torsional_patch_radius` (`ct`) | CUDA only | missing | Serial immediate and propagation Metal use one spin row per touching contact group and share the Coulomb budget with sliding. | `SteelArticulatedTorsionTests` checks spin deceleration and sliding saturation for both responses and friction anchor settings. |
| Contact compliance (`cc:start_step`, `ss:2474-2490`) | CUDA with per-contact hydroelastic material arrays | missing | Ordinary serial rigid contact streams reject compliance, matching Newton. Colored Metal also exposes its shape-based compliance. | Hydroelastic contact generation is outside scope. |
| Dry joint friction `enable_joint_friction`, `joint_friction`: one row per prismatic/revolute/ball/D6 DOF, impulse in `[-f dt, f dt]` around zero velocity, after the limits (`ss:2146-2160`, `ss:13522-13660`, `ss:16507-16513`) | CUDA only | missing (rejected) | same (not validated against a Newton trajectory): `SteelJoint.friction` (`SteelMetal/SteelModel.swift:81`), `RowType.jointFriction` (CPU `SteelMetal/SteelSolve.swift:1076`, `:2696`; Metal `SteelMetal/Shaders/steel.metal:1837`, `:4978`); compiler `SteelScene/SceneCompiler.swift:662` | analytic `SteelJointFrictionTests` (slider and hinge break-away, ball joint), CPU and three Metal configurations |
| Load-dependent joint friction `steel:joint_friction_load_coefficient` (`ss:1857-1870`, `k:1930-2010`) | CUDA only | missing | The predicted joint load increases the dry-friction impulse bound. | The loaded-hinge test checks the expected velocity change on CPU and serial Metal. |
| Free-root angular damping placement (`k:953-955`; D5) and Newton's rotation update (`k:894-950` `jcalc_integrate`) | | different: implicit drag in the solve, exact exponential | same under `semiImplicitEuler`: explicit `w *= max(1 - d dt, 0)` after the pose update (`SteelMetal/SteelIntegrate.swift:119`, Metal `SteelMetal/Shaders/steel.metal:6915`), `steelRotationStep` (`SteelMetal/SteelIntegrate.swift:11`, Metal `:6755`) | goldens `floating_base`, `multi_world` |

### Articulated contact torsion on Metal

A positive minimum torsional patch radius on either collider enables resistance to relative spin about the contact normal. The maximum spin impulse is `radius × max(0, μ × normal impulse − sliding impulse)`. An open contact has no normal load, and sliding can spend the entire budget. Both cases can legitimately produce zero spin impulse. Independent free bodies use the separate torsional friction material coefficient.

| Requested configuration | Behavior |
| --- | --- |
| Serial Metal, immediate response | Supports touching contact groups, including a velocity pass. |
| Serial or colored Metal, propagation response | Requires zero velocity iterations. A Newton export selecting propagation requires `contact_torsion_device=true`. Metal prepares these rows on the GPU. An explicit request for host preparation fails. |
| Any Metal torsion solve | Requires fixed-normal Newton friction, positive solver iterations, interleaved rows, rigid contacts, no adhesion and contact warm starting off. |
| Two movable links of the same articulation in colored mode | An actual touching, frictional self-contact with a positive patch radius requires same-articulation propagation. The dense path raises on that step, including after live edits. Separated links can still grasp other objects. |
| CPU, a scene containing only independent free bodies, or a radius authored on a heightfield | Rejected. A supported articulated shape can still carry a radius when its partner is terrain. |
| Mixed radii within one persistent friction patch | If a touching patch pools marked and unmarked shape pairs, its shared sliding load cannot be assigned to the marked pairs. The step raises. Give each participating pair a positive radius or use point friction. |
| Insufficient contact or constraint row capacity | With torsion active the checked step raises, even when overflow warnings are disabled. Incomplete contact loads cannot supply a valid spin budget. |
| Live radius edit | Requires a positive radius at construction. Zero turns off that shape's contribution. The other shape can still supply a radius. |


## Coupled friction modes

The coupled modes replace a point's normal and two sliding impulses together. The bisection modes
solve for the normal impulse and recompute the tangent pair at each probe. They expand the upper
bound when tangential coupling moves the residual outside the initial bracket. De Saxcé adds
`mu * |tangential velocity|` to the normal target. Coulomb Newton uses the tangent Schur complement
and a safeguarded Newton iteration on the cone multiplier.

The coupled laws require rigid point contacts with zero contact regularization.
An omitted friction anchor gain selects point friction. Torsional and rolling rows require the
fixed-normal law. Serial coupled friction uses immediate response. On dense articulated rows,
de Saxcé uses plain bisection and Coulomb Newton uses fixed-normal friction. Colored propagation
rows use the selected coupled mode on free and articulated bodies. Contacts between links of
one articulation stay on dense rows. Only a standalone world-rooted free joint uses the free-rigid
contact law. A six-axis D6 joint and a free root with welded children both use dense articulated
rows in the immediate solver. The Swift CPU reference reports coupled friction and adhesion as
unsupported; both are available in Metal.

## Adhesion

A shape's `adhesion` is a pull in newtons per retained contact point. The two shapes contribute
additively. Within the pair's contact gap, `pull = (adhesionA + adhesionB) * dt`. The normal row can
carry a signed net impulse as low as `-pull`. The friction disk uses the non-negative load
`netNormalImpulse + pull`, summed across the region when friction patches are active. An open gap
that the pull cannot close in the step reaches the tensile bound and has zero friction. Warm starts
and force readback carry signed net normal impulses.

Newton scene folders read a shape's `adhesion` field, MJCF reads geom `adhesion` including default
classes, and USDA reads `newton:steel:adhesion`. The serial built-in collision path uses its
configured scene contact margin. The external stream path uses the two shapes' authored gaps,
and the colored path uses the pair gap from collision detection.

On serial Metal, select a Newton contact law with zero contact regularization and sleeping off.
On colored Metal, adhesion requires sleeping, contact compliance, positive contact regularization
and torsion patches to be disabled. These cases change how the solver builds or softens the normal
constraint and require a separate adhesive law.

## Force observables

Set `SteelOptions.observables` or `ColoredSceneInput.Options.observables` before construction.
`contactForces()` reports the retained contacts at the last completed substep, with the world-frame
force on A and a normal pointing from A to B. Side B receives the opposite force. The output has
no torque component. A native pressure patch reports its resultant at the patch centre.

`bodyParentForces()` reports inbound joint reactions in world axes about each body's centre of
mass at the start of that substep. It uses the final solved generalized velocities before damping,
the original geometry and velocity-product bias, and the solved loads at their actual row
anchors. Full or masked resets clear the corresponding observations until those worlds take
another step. Sleeping bodies retain their previous solved reaction, or the reaction of the
transition substep if none has been captured since reset. Serial capture requires the ordinary
articulated dynamics path.

## Patches

`SteelFrictionModel.newtonFixedNormal` with `frictionAnchorBeta > 0`:

1. **Regions.** Compatible contacts have matching material, a normal dot product of at least `0.995`,
   a plane offset up to `0.02 r` and centres within `2 r`, where `r` is the smaller body radius.
   Newton can flood a region through adjacent compound leaves. Serial Metal partitions the producer's
   contact stream into collider groups and builds regions inside each group. Colored Metal forms a
   primary patch within each scheduled body pair. Eligible rows outside that primary region retain
   point friction. Arbitrary changes in compound
   producer order can give different anchor identities.
2. **Anchors.** The lexicographically first member and the member farthest from it define the initial
   endpoints. An anisotropic footprint uses the extremes of its principal axis and averages nearby
   edge members. Each anchor receives `mu / anchorCount` times the region's normal load. Every contact
   keeps its normal row.
3. **Matching and carry.** Each new anchor consumes the closest unused previous anchor that meets the
   normal, distance (`2 r`), normal separation (`0.1 r`), plane offset (`0.05 r`), support-envelope
   and accumulated-slip (`0.1 r`) gates. Both Metal solvers use the real support witnesses for the
   envelope check. They parallel-transport the old spring onto the new tangent plane, resample the
   two-point displacement field at the new location and add the relative rigid motion there.
   The resulting row bias is `frictionAnchorBeta * displacement / dt`. A filtered contact with a
   solved supporting load can carry an existing spring and tangential impulse. A filtered contact
   cannot start a spring. A solved region with zero net supporting load loses its anchors.
4. **Release.** Set `R = max(muAnchor * finalPooledLoad, 0)`. For positive `R`, an anchor releases
   when `|impulse| >= 0.95 R` and `dot(relativeVelocity, impulse) < -R * (1e-5 r / dt)`. The two
   inequalities use the final solved state, including normal rows visited later than the tangents.
   Resting at the Coulomb limit or moving at exactly the opposing-speed threshold retains the spring.
   The serial solver projects the final generalized velocity through its row Jacobian. The colored
   solver samples both final body twists at the contact levers. Newton evaluates the levers at its
   published end-of-step poses, so a rapidly turning body's projected speed can still differ.

Serial stores eight 112-byte records and the frame header in a persistent collider-pair slot.
Colored reuses its two-generation anchor hash table. A patch-enabled value uses 24 32-bit words per
slot, including both local support witnesses, material coefficients and leaf identifiers. The second
material anchor follows from the prior body frames. A point-friction scene keeps its 14-word value.
Geometry edits and selective resets invalidate the affected table entries. Newton also defines
carry across capacity rejection and frozen contact sets that repeat in sorted shape order. The
release tests exercise active allocated rows. They do not establish identical skipped-row or frozen
history across the two native schedules.

`SteelFrictionAnchorHistoryTests.testReleaseAgainstFinalLoadOnBothSolvers` feeds eight sets of solved
impulses and velocities to both production finish kernels. Newton's pinned Warp CPU finish agrees
on 98%, exactly 95%, the float below 95%, the speed threshold and the adjacent opposing float,
rest, assisting velocity and loss of supporting load. The sustained-contact test checks translation,
rotation, final height and creep over 240 substeps under a lateral load. [Newton patch construction and finish](https://github.com/skild-ai/newton/blob/8e248b653e8f5ca92eb6c2109cb8614181c9757f/newton/_src/solvers/steel/friction_patches.py)

On Apple M5, eight interleaved release-build pairs compared this change with `23213bf`. Four boxes
started in translation and rotation on a plane. Each frame used four 1/240 s substeps, eight position
sweeps, contact detection every substep and warm starts. With sleeping disabled, the first 16 frames
warmed the GPU and the next 96 frames supplied the per-run median GPU time. The percentage is the
median of the eight paired timing changes.

| Metal solver and load | Previous ms/substep | Shared history ms/substep | Paired GPU change |
| --- | ---: | ---: | ---: |
| Serial, holding | 0.3022 | 0.3015 | −0.21% |
| Serial, sliding | 0.3069 | 0.3072 | +0.08% |
| Colored, holding | 0.1749 | 0.1804 | +3.08% |
| Colored, sliding | 0.1770 | 0.1779 | +0.79% |

Two interleaved pairs of complete colored tasks measured 3.027 → 3.080 ms/frame for the 901-frame
cup and 5.429 → 5.436 ms/frame for the 841-frame drawer. The cup rose 0.328 m and finished
4.25 mm from its placement target. The drawer's 1,676 fork witnesses retained 35.08 mm of pad
clearance and zero final drift. The cup's Metal allocation rose from 22.734 to 24.047 MiB. The
drawer's point-friction allocation remained 26.297 MiB. These whole-task times include the changed
cup trajectory.

Other numerical differences include the following.

- **Row order of several regions.** Serial emits each region's rows together. Newton emits rows in
  contact order, which agrees for a single region.
- **Footprint moments.** Newton and the CPU oracle sum them in double; Metal, which has no double,
  uses centered moments in two float passes. A footprint on the isotropy threshold can be decided
  differently: a square box landing flat with a tilt of about 1e-3 rad is one (`spread / trace` of
  1.01e-6 was measured); float32 round-off in Newton decides such a case as well.
- **Disk solver.** `steelFrictionDisk` against `friction_pair_candidate`: the same minimizer on the
  same disk (identical relaxation for `relaxation=1`), different iterations and rank-deficient
  fallbacks.
- **Capacity.** A pair is emitted whole or not at all when a world's row capacity runs out; Newton
  drops rows per contact and flags `constraint_overflow`.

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

- `floating_base_propagation` still leaves tolerance at its first contact under the propagation
  response (Documentation/Conformance.md).
