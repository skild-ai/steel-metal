# Conformance: replaying Newton's goldens

The `SteelScene` target compiles a scene folder (read by `SteelSceneIO`) into the Steel solver model,
and `Tests/SteelNewtonSceneTests` replays every golden of `Conformance/golden` (Conformance/README.md)
through it on the CPU oracle and on Metal. Newton is the spec: a replay that leaves the tolerances of
`Conformance/tolerances.json` is a difference to explain, never a tolerance to widen.

## Running

```bash
swift build --build-tests
Tools/gpu_lock.sh swift test --filter SteelNewtonSceneTests
```

The goldens are read in place (`Conformance/golden/<scene>`, located from the test file's
`#filePath`), nothing is copied. Each replay prints one line, for example

```
GOLDEN box_drop [Metal serial] rows 0...240: FAIL; first out of tolerance: body_lin_vel at step 48 (1.89 > 0.0005); max body_pos 3.61e-06@49, ...
```

| Test class | What it does |
| --- | --- |
| `GoldenReplayTests` | Free-running replay of every golden on `SteelCPUSolver` and on `SteelMetalSolver` (`.serial`): start from row 0, step with the golden's recorded timestep and iteration budget, apply the golden's events, compare joint_q, joint_qd, body_q, body_qd with `trajectory.bin` at every row up to the scene's `horizon` against its `accumulated` tolerances. Metrics are those of `check_golden.diff_series` (body_q is Newton's body frame, body_qd the COM velocity; quaternion coordinates in joint_q are compared up to sign). |
| `GoldenOneStepTests` | Teacher-forced replay of the contact-free goldens (`chain`, `chain_limits_drive`): golden row k, one step, compared with row k + 1 against the `one_step` tolerances. Localizes a difference to one step. |
| `ResetReplayTests` | Reset correctness by bitwise replay on Metal (RESET.md): `reset_worlds` stepped with and without restoring worlds 1 and 3 after step 120. |
| `SceneCompilerTests` | The compiler's mapping and every rejection, on the goldens and on edited copies of their `scene.json` (edited in memory). Includes a bitwise check that world 0 of the 4-world `multi_world` batch equals the same world compiled alone (Metal serial). |

A replay that fails because of a diagnosed solver difference is recorded with
`XCTExpectFailure(reason, strict: true)`: the suite is green, the failure and its reason show in the
test log, and the test fails loudly as soon as the solver matches Newton (the expectation is then
unmet). The reasons are the `Known` strings in `GoldenReplayTests.swift`, keyed D1 to D6 below.

Both oracle and Metal replays restore the selected worlds’ coordinates and clear those worlds’
solver history at each recorded reset. `ResetReplayTests` also compares the selected worlds
with a fresh run and the other worlds with an uninterrupted run, bit for bit.

## Current replay status

The [qualification report](ParityQualification.md) gives the measured errors, full-suite results and performance on the current PR.

**Update (ws/friction):** the preset now also selects Newton's `fixed_normal` friction with persistent
friction patches (D6 closed), Steel's rebound target for restitution, and Newton's free-root
integration (explicit angular damping after the pose update and the first-order rotation update, D5
closed); the built-in box-plane collision emits corners in Newton's order. Result on CPU and Metal
serial: every free-running serial golden passes. The colored backend replays
`floating_base_propagation` and `driven_four_bar` directly from their exported folders. The one-step replays of
`chain` / `chain_limits_drive` keep their expected failures. Documentation/Friction.md has the friction
inventory and the new friction goldens (`box_slide`, `box_slide_point`, `box_slide_shared`,
`box_spin`, `incline_combine`, `bounce`).

| Golden | CPU | Metal serial | Max over horizon (CPU) |
| --- | --- | --- | --- |
| `box_drop` | pass | pass | body_pos 9.5e-8 m (was 3.2e-6 > 2e-6 at step 49) |
| `multi_world` | pass | pass | body_pos 1.08e-5 m at step 49 on Newton `8e248b6` |
| `floating_base` | pass | pass | body_pos 1.13e-5 m at step 120 on Newton `8e248b6` |
| `floating_base_propagation` | reference | colored configuration | Native Metal colored passes the 120-step CPU reference (below). |
| others (`chain`, `chain_limits_drive`, `incline_*`, `reset_worlds`, friction goldens) | pass | pass | |

How the remaining causes were isolated (experiments, not kept as tests): `box_drop` replayed against a
Newton run with `friction_anchor_beta=0` passed at 7.7e-8 m before patches existed here, which located
D6; with patches the landing still turned the box's yaw the other way until the box-plane corners
were emitted in Newton's order (the two diagonal anchors' rows were swapped). `floating_base` matched
to 1e-7 m per body in flight except for a 1e-4 rad/s per step drift of the angular velocity, the size
of the free-root damping `d dt w`; moving the damping after integration (D5) closed it and
`multi_world`'s spinning boxes with it. Before the colored schedule was removed,
`floating_base_propagation` (replayed then on the serial propagation sweep) matched in flight; its
error started at the first leg contact (5.8e-5 m > 5e-5 at step 52, identical on CPU and Metal, also
with point friction), while the same contacts under the immediate response matched: the difference is
in the propagation sweep and was not isolated.

## Historical results before the friction and fixture updates

At the earlier `ws/parity` revision, the compiler started from `SteelOptions.newtonSteel` (semi-implicit Euler,
no diagonal load, Steel's bias without impact targets, speed-aware limit gate, no warm start) and
mapped `articulated_contact_response="propagation"`. On that revision, `chain`, `chain_limits_drive`,
`incline_stick`, `incline_slip` and `reset_worlds` pass on CPU and Metal; `box_drop`, `floating_base`,
`multi_world` and `floating_base_propagation` were still expected failures, and the
masked reset `resetHistory(worldMask:)` passes the bitwise test. See Documentation/Modes.md. The
table below is the state before that change.


Steel goldens of Newton `a7a32688` (Conformance/README.md); Steel of this branch. "First" is the first
step and metric that leaves tolerance, with the error and the tolerance. CPU and Metal agree to the
digits shown unless both are given.

| Golden | Horizon | CPU | Metal serial | First out of tolerance | Max over horizon | Cause |
| --- | --- | --- | --- | --- | --- | --- |
| `box_drop` | 240 | fail (expected) | fail (expected) | body_lin_vel, step 48: 1.89 m/s > 5e-4 | body_pos 3.6e-6 m; body_lin_vel 1.89 m/s at step 48 only | D1 |
| `incline_stick` | 240 | fail (expected) | fail (expected) | body_lin_vel, step 4: 9.8e-3 > 5e-3 | body_pos 1.6e-6 m; lin vel 9.8e-3 at step 4 only | D1 |
| `incline_slip` | 240 | **pass** | **pass** | none | body_pos 1.7e-5 m (tol 1e-4); lin vel 1.0e-2 (tol 2e-2) at step 4 | (D1 within tolerance) |
| `chain` | 240 | fail (expected) | fail (expected) | joint_qd, step 2: 1.5e-3 > 1e-3 | body_pos 1.3e-2 m, joint_qd 1.05 rad/s at step 240 | D2, D4 |
| `chain_limits_drive` | 240 | fail (expected) | fail (expected) | CPU: body_pos, step 2: 4.2e-3 m > 1e-5. Metal: body_pos, step 1: 2.8e-4 m | CPU joint_qd 15.2 rad/s at step 2; Metal 22 rad/s at step 1, body_pos 5.1e-2 m | D1 (limits), D3 (Metal) |
| `floating_base` | 120 | fail (expected) | fail (expected) | body_pos, step 1: 8.5e-5 m > 5e-5 | CPU body_pos 1.4e-2 m, Metal 1.7e-2 m (step 86) | D2 (centroidal), then D1 |
| `floating_base_propagation` | 120 | not compiled (expected) | not compiled (expected) | compiler rejects `articulated_contact_response="propagation"` | | missing option |
| `multi_world` | 240 | fail (expected) | fail (expected) | joint_q, step 10: 2.6e-4 > 2e-4 | body_pos 3.1e-2 m, body_rot 0.74 rad (step 133) | D2 (chains), D1 (boxes) |
| `reset_worlds` | 240 | fail (expected) | fail (expected) | joint_qd, step 8: 1.3e-2 > 1e-2 | body_pos 1.0e-2 m (step 240) | D2, D4 (chains); boxes pass |

One-step (teacher-forced) replays:

| Golden | CPU | Metal | First out of tolerance | Max | Cause |
| --- | --- | --- | --- | --- | --- |
| `chain` | fail (expected) | fail (expected) | body_lin_vel, step 1: 1.4e-5 (Metal 1.6e-5) > 1e-5 | joint_qd 8.1e-2 rad/s in one step (step 89) | D2, D4 |
| `chain_limits_drive` | fail (expected) | fail (expected) | CPU body_lin_vel step 1: 6.3e-5 > 5e-5; Metal body_pos step 1: 2.8e-4 > 5e-6 | joint_qd 15.2 (CPU) / 22 (Metal) rad/s | D1, D3 |

No compiler mapping error remains. The first steps prove the mapping where nothing else interferes:
free fall of `box_drop` matches to 2e-6 m for 47 steps, the first step of `chain_limits_drive`
(two violated limits, implicit drives, initial joint velocities) matches Newton on the CPU to
8.5e-4 rad/s out of 15 (6e-5 relative, consistent with D4; joint 0's Baumgarte recovery of -9.6 rad/s
needs Steel's 0.2, Steel's default 0.1 would give -4.8), `incline_slip` passes over the whole
second, and with D2 switched off (experiment below) the chains of `multi_world` and `reset_worlds`
stay inside tolerance. The compiled initial state reproduces Newton's `bodies.q`, twists, joint_q
and joint_qd of every golden (`testGoldensCompileAndReproduceInitialBodies`).

How the causes were isolated (experiments run on modified copies of the compiled model; not kept as tests):

- Disabling Steel's kinetic drift (by giving the passive dofs an unreachable finite velocity limit,
  which takes them out of `scalarKineticArticulations`) brings `chain` from 1.05 to 0.046 rad/s and
  from step 2 to step 16, the `multi_world` chains inside tolerance, and `reset_worlds` from step 8 to
  step 99 (joint_q 1.02e-4 against 1e-4).
- The remaining one-step error of `chain` from rest, (-2.2, 2.6, 3.0, -5.7)e-5 rad/s, equals the
  difference between solving `H` and `H + 1e-5 diag(H)` in float64 to two digits; Newton's step is
  within 4e-7 of the float64 solution of `H` (computed with numpy from scene.json).
- `box_drop` at the landing step: positions agree to 5e-8 m, Newton's velocity is -1.893 m/s, Steel's
  -1.2e-7 m/s. One step later both rest.
- `floating_base`, step 1 in free flight: rotation and joint coordinates agree to 1e-7, the torso
  height differs by 8.5e-5 m = g dt^2 / 2.
- Steel's `patchWrenchContacts` on or off changes no golden result by more than 1e-6 (the goldens
  do not discriminate D6).
- CPU vs Metal on the first step of `chain_limits_drive` with limits removed and only `ke`: 8.2 vs
  10.7 rad/s; with neither drives nor limits the two agree to 4e-4.

## Diagnosed differences

Ranked by how much of the golden set they explain. Newton paths are relative to
`newton/_src/solvers/steel/` in the conformance venv (`Conformance/.venv/lib/python3.12/site-packages`),
Steel paths to `Sources/SteelMetal/`.

### D1. Impact model and split velocity pass (contacts and joint limits)

- **Newton**: one biased PGS pass (`velocity_iterations=0`). Contact rows: `rhs = beta phi / dt` for
  `phi <= 0`, `contact_speculative_scale * phi / dt` for a separated contact
  (`kernels.py:6127-6146`, `compute_world_contact_bias`); joint limits likewise, `phi / dt` or
  `beta phi / dt`, and only inside a speed-aware activation gap (`kernels.py:8418-8422`,
  `8466-8476`). The velocity reported for the step is the velocity of that pass, so the landing step
  reports the closing velocity `-phi/dt` and the body stops one step later. A velocity-only pass
  exists only with `velocity_iterations > 0` (`kernels.py:6215-6226`, `solver_steel.py:2312`).
- **Steel**: rows predicted to make contact within the step get analytic impact targets (a quadratic
  gap trajectory, a displacement target and a separate terminal velocity: `SteelImpact.swift:13-71`,
  applied in `SteelSolve.swift:1955-1984`, Metal `Shaders/steel.metal:1869` and `3122-3147`), and any
  world with an impact row runs a terminal-velocity pass even with `velocityIterations == 0`
  (`SteelSolve.swift:2726-2760`). Every finite joint limit emits a row every step
  (`SteelSolve.swift:996-1016`).
- **Effect**: `box_drop` 1.89 m/s and `incline_stick` 9.8e-3 m/s at the landing step (positions
  agree); `chain_limits_drive` diverges at step 2 when joint 1 runs into its limit at 11.5 rad/s
  (Newton stops at the limit, q 0.35, qd 0.46; Steel reports q 0.32, qd -14.8); `floating_base` and
  the `multi_world` boxes at their landings (steps 41, 50, 60, 69).
- **To change in the solver**: an option (Steel-compatible contact response) that, with
  `velocityIterations == 0`, builds contact and limit rows with Steel's bias only, skips the impact
  targets and the forced terminal pass, reports the position-pass velocity, and gates limit rows by
  Steel's activation gap (`joint_limit_effective_gap`). The compiler would set it for every Steel
  scene.

### D2. Nonlinear kinetic drift instead of semi-implicit Euler

- **Newton**: semi-implicit (symplectic) Euler for every joint: `qd += qdd dt; q += qd_new dt`
  (`kernels.py:827-861`, `jcalc_integrate`); free roots integrate the COM with the new velocity and
  the orientation with `r + 0.5 w r dt` (`kernels.py:894-955`).
- **Steel**: three exact or higher-order flows replace it: passive scalar trees (no drive, no limit, no
  closure) get an embedded third-order kinetic drift (`SteelScalarDrift.swift:6-25` eligibility,
  `33-60` predictor, `SteelPhysicalMass.swift`); floating bases integrate translation in centroidal
  momentum, `x += v dt + g dt^2 / 2` in flight (`SteelCentroidalTranslation.swift:7-16`, `26-70`; Metal
  `Shaders/steel.metal:851-900`, `6032-6141`); single free bodies with anisotropic inertia take a
  torque-free rotation flow (`SteelFreeRotation.swift:7-19`, not exercised by the goldens, whose free
  bodies are cubes). Metal runs the same idea as `SteelLinkedFlow` (see D3).
- **Effect**: `chain` (step 2, 1.05 rad/s at the end), the chains of `multi_world` (step 10) and
  `reset_worlds` (step 8), `floating_base` from step 1 (8.5e-5 m, growing linearly in flight).
- **To change**: an integration option selecting Steel's semi-implicit Euler (no scalar drift, no
  centroidal flow, no free-rotation flow, no linked flow) for conformance runs.

### D3. Metal and CPU integrate driven/limited chains differently

- **Steel only**: Metal enables `SteelLinkedFlow` for every multi-dof tree with a revolute joint,
  driven and limited ones included (`SteelLinkedFlow.swift:26-47`), while the CPU oracle restricts its
  kinetic drift to passive trees (`SteelScalarDrift.swift:6-25`). The CPU oracle and Metal therefore
  disagree on `chain_limits_drive` from step 1 (joint_qd 22 rad/s on Metal vs 1e-5 on CPU, against
  Newton); with drives only, no limits, 8.2 vs 10.7 rad/s after one step.
- **To change**: one eligibility rule for both backends (and a CPU/Metal parity test on a driven,
  limited chain with initial velocities: `chain_limits_drive` row 0 is a ready-made one). Under D2's
  Steel-compatible integration option both flows would be off and the point is moot.

### D4. Diagonal loading of the mass matrix

- **Newton**: Cholesky of `H + diag(armature)` (`kernels.py:2297-2330`, `cholesky_loop`).
- **Steel**: factors the equilibrated matrix plus a relative load, `D (B + 1e-5 I) D` with
  `B = D^-1 H D^-1` (`SteelCPUSolver.swift:939-947`, Metal `Shaders/steel.metal:740-749`).
- **Effect**: 2e-4 relative velocity error per step on the 4-link chain (condition number 850):
  (-2.2, 2.6, 3.0, -5.7)e-5 rad/s from rest, exactly the float64 solution with the load. Alone it is
  just over the `reset_worlds` tolerance (joint_q 1.02e-4 > 1e-4 at step 99) once D2 is removed.
- **To change**: make the load optional or much smaller (Newton runs float32 without it), or apply it
  only to articulations whose pivot actually collapses.

### D5. Angular damping of free roots: explicit after the solve vs implicit in the solve (closed under the preset)

- **Newton**: `w *= max(1 - d dt, 0)` on free-root bodies after integration (`kernels.py:953-955`,
  docstring `solver_steel.py:1791-1794`).
- **Steel**: the same rate (`SteelOptions.angularDamping`, free roots only, as compiled) acts as an
  implicit drag inside the articulated solve (`SteelCPUSolver.swift:714-746`).
- **Effect**: second order in `d dt = 2e-4`; not separable in the goldens (masked by D1/D2).
- **To change**: nothing unless a golden with strong damping shows it.

### D6. Contact friction formulation (closed under the preset, Documentation/Friction.md)

- **Newton**: individual normal rows per contact, friction at up to two locations per contact region
  with persistent anchors (`friction_patches.py:4-27`, `friction_anchor_beta = 0.2`).
- **Steel**: a 6-row patch wrench block per coplanar manifold (`SteelOptions.patchWrenchContacts`) and
  its own anchors (`staticFrictionMaxRecoveryVelocity`).
- **Effect**: none measurable in these goldens (switching the patch wrench off changes nothing beyond
  1e-6; the incline boxes match to 1.6e-6 m). A golden with a box tipping on an edge or a sliding
  patch under torque would be needed to tell them apart.

### The two remaining one-step chain comparisons

The CPU and Metal tests for `chain` and `chain_limits_drive` are strict expected failures at a
joint-rate tolerance of 1e-5 rad/s. Each starts a single substep from Newton's saved coordinates
and rates. Across all 240 single-step comparisons on the final release build, the largest
passive-chain joint-rate errors were 2.03e-5 rad/s on CPU and 3.15e-5 rad/s on serial Metal.
For the driven chain they were 5.91e-5 and 5.25e-5 rad/s, respectively. The first failing
metric on the passive Metal run was body angular velocity at step 93 (1.19e-5 rad/s).
Separate assertions keep the angular-rate residual bounded and preserve the original tolerances
for every other measured quantity. Both free-running trajectories pass their accumulated bounds.

A controlled CPU comparison against Newton revision `8e248b6` isolated the leading residual.
Both calculations used the same initial rates, Newton generalized force and double-precision
linear solve. For the driven step both imposed the first joint's identical binding upper-limit
velocity. Changing only the Float32 mass matrix gave these maximum joint-rate errors relative
to Newton's saved result.

| Case | Newton matrix | Steel CPU matrix | Actual Steel CPU step |
| --- | ---: | ---: | ---: |
| Passive chain, step 87 | 6.69e-7 rad/s | 1.24e-5 rad/s | 1.43e-5 rad/s |
| Limited driven chain, step 1 | 5.85e-6 rad/s | 6.14e-5 rad/s | 5.91e-5 rad/s |

The largest matrix-entry difference was 2.98e-8 in each case. Steel's CPU solver accumulates
inertia around subtree centres of mass. Newton's CPU reference accumulates spatial inertia
about the articulation origin. The passive matrix had condition number 954, the driven matrix
130. The Metal residuals are measured by their own tests. The matrix substitution above isolates
the CPU path only.

A CPU prototype matched Newton’s quaternion operations in forward kinematics, projected
origin-frame inertia in Newton’s six-term order, and used its unscaled Cholesky factorization.
Across all 240 one-step comparisons per fixture, the maximum joint-rate error fell to
2.86e-6 rad/s for the passive chain and 2.68e-6 rad/s for the driven chain. Every original
one-step and free-running tolerance passed. The prototype selected the existing COM-based,
equilibrated solve for a 50 km translation, nearly coincident hinge modes, their combination
and a long lever with low rotational inertia. Each control reproduced the existing solver’s
joint velocities bit for bit over 32 steps. In 24 paired ABBA timing rounds, the complete
Newton CPU step was slower by a median 6.48% on the passive chain (middle half 4.57–10.51%)
and 3.97% on the driven chain (1.84–6.87%). The production CPU solver retains its COM-based
mass assembly and equilibrated factorization.

### Floating-base colored propagation

`GoldenReplayTests.testFloatingBaseColoredPropagation` runs the colored Metal backend with
detection every substep. It compares joint coordinates, rates, GPU body poses and COM twists
published by the solver against the pinned Newton CPU trajectory. The test uses the
existing 120-step tolerances. The CPU reference implements serial-order propagation for this
configuration. CUDA color-order agreement requires a separate reference. The serial-only
compiler continues to report an explicitly colored scene at `solver.solve_mode`.

## Reset

The Metal masked-reset test restores worlds 1 and 3 after step 120. It compares their next
120 steps bitwise with a fresh episode and compares worlds 0 and 2 bitwise with uninterrupted
execution. Two partial reset operations serve as negative controls for this fixture.

| Operation after restoring selected coordinates | Selected worlds replay | Other worlds continue |
| --- | --- | --- |
| Upload coordinates and preserve solver history | Different | Bitwise equal |
| Upload coordinates and clear every world's history | Bitwise equal | Different |
| Upload coordinates and call `resetHistory(worldMask:)` for the selected worlds | Bitwise equal | Bitwise equal |

## The compiler

Scene folders compile in two stages since the native scene description
(Documentation/Assets.md): `NewtonSceneConversion` (`Sources/SteelNewtonScene`) maps the folder
onto a `SceneDescription` (Newton type codes, sentinels, solver options, the conformance
exporter's `worlds`, `joints.qd`, `shapes[].box`, `bodies.linear_damping`, now decoded by
`SteelSceneIO`), and `SceneCompiler.compile(_ description:)` compiles that. The extension
`SceneCompiler.compile(_ scene: SteelScene, options:)` runs both and keeps the folder's indices and
Newton's coordinate layout, so the replays read `newtonJointQ`, `newtonJointQd`,
`newtonBodyStates` and `write(newtonJointQ:jointQd:into:)` unchanged. The golden replays, their
tests and this folder are part of the separable Newton interop set listed in Assets.md.

The export retains Newton’s coordinate, velocity, body and shape indexing. Serial import can
rotate off-diagonal body inertias into principal axes and convert the resulting body poses back
to the source frame. Both import routes carry joint frames, rest coordinates and per-world
attributes. Strict import reports unsupported combinations with their source field. The feature
comparison lists supported joints, material and contact generation routes, world layouts,
live edits and construction restrictions. [Newton feature comparison](NewtonFeatureParity.md)

## Limits of the recorded trajectories

The CPU goldens cover the listed scenes, settings and horizons. The pinned four-bar uses a ball
closure. Further configurations, such as the upstream breakable weld, need independent
trajectories. A direct Newton CUDA replay is still outstanding. The colored tests compare the
Metal solver with pinned Newton CPU output, which uses serial-order propagation.

The replay regenerates contact witnesses from each scene. It measures combined collision and
solver behavior. External-contact tests exercise prescribed witnesses independently.
