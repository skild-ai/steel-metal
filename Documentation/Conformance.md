# Conformance: replaying Newton's goldens

The `SteelScene` target compiles a scene folder (read by `SteelSceneIO`) into the FPGS solver model,
and `Tests/SteelSceneTests` replays every golden of `Conformance/golden` (Conformance/README.md)
through it on the CPU oracle and on Metal. Newton is the spec: a replay that leaves the tolerances of
`Conformance/tolerances.json` is a difference to explain, never a tolerance to widen.

## Running

```bash
swift build --build-tests
swift test --filter SteelSceneTests          # about 20 s on an M-series Mac
```

The goldens are read in place (`Conformance/golden/<scene>`, located from the test file's
`#filePath`), nothing is copied. Each replay prints one line, for example

```
GOLDEN box_drop [Metal serial] rows 0...240: FAIL; first out of tolerance: body_lin_vel at step 48 (1.89 > 0.0005); max body_pos 3.61e-06@49, ...
```

| Test class | What it does |
| --- | --- |
| `GoldenReplayTests` | Free-running replay of every golden on `FPGSCPUSolver` and on `FPGSMetalSolver` (`.serial`): start from row 0, step with the golden's `dt` (1/240 s) and `iterations` (12), apply the golden's events, compare joint_q, joint_qd, body_q, body_qd with `trajectory.bin` at every row up to the scene's `horizon` against its `accumulated` tolerances. Metrics are those of `check_golden.diff_series` (body_q is Newton's body frame, body_qd the COM velocity; quaternion coordinates in joint_q are compared up to sign). |
| `GoldenOneStepTests` | Teacher-forced replay of the contact-free goldens (`chain`, `chain_limits_drive`): golden row k, one step, compared with row k + 1 against the `one_step` tolerances. Localizes a difference to one step. |
| `ResetReplayTests` | Reset correctness by bitwise replay on Metal (RESET.md): `reset_worlds` stepped with and without restoring worlds 1 and 3 after step 120. |
| `SceneCompilerTests` | The compiler's mapping and every rejection, on the goldens and on edited copies of their `scene.json` (edited in memory). Includes a bitwise check that world 0 of the 4-world `multi_world` batch equals the same world compiled alone (Metal serial). |

A replay that fails because of a diagnosed solver difference is recorded with
`XCTExpectFailure(reason, strict: true)`: the suite is green, the failure and its reason show in the
test log, and the test fails loudly as soon as the solver matches Newton (the expectation is then
unmet). The reasons are the `Known` strings in `GoldenReplayTests.swift`, keyed D1 to D6 below.

Reset events: FPGS has no per-world history reset (see "Reset"), so the golden replays restore the
reset worlds by writing their initial joint state only. Newton measured the history leak of that
shortcut at 9.9e-7 m / 3.8e-4 m/s (RESET.md), below the `reset_worlds` tolerances; the bitwise
reset tests are where the missing history reset shows.

## Status

**Update (ws/friction):** the preset now also selects Newton's `fixed_normal` friction with persistent
friction patches (D6 closed), Steel's rebound target for restitution, and Newton's free-root
integration (explicit angular damping after the pose update and the first-order rotation update, D5
closed); the built-in box-plane collision emits corners in Newton's order. Result on CPU and Metal
serial: every free-running golden passes except `floating_base_propagation`; the one-step replays of
`chain` / `chain_limits_drive` keep their expected failures. Documentation/Friction.md has the friction
inventory and the new friction goldens (`box_slide`, `box_slide_point`, `box_slide_shared`,
`box_spin`, `incline_combine`, `bounce`).

| Golden | CPU | Metal serial | Max over horizon (CPU) |
| --- | --- | --- | --- |
| `box_drop` | pass | pass | body_pos 9.5e-8 m (was 3.2e-6 > 2e-6 at step 49) |
| `multi_world` | pass | pass | body_pos 2.4e-6 m (was 2.6e-4 at step 41) |
| `floating_base` | pass | pass | body_pos 1.7e-6 m (was 5.1e-5 > 5e-5 at step 33) |
| `floating_base_propagation` | fail (expected) | fail (expected) | body_pos 5.8e-5 > 5e-5 at step 52, the first leg contact; flight matches to 1e-7 m |
| others (`chain`, `chain_limits_drive`, `incline_*`, `reset_worlds`, friction goldens) | pass | pass | |

How the remaining causes were isolated (experiments, not kept as tests): `box_drop` replayed against a
Newton run with `friction_anchor_beta=0` passed at 7.7e-8 m before patches existed here, which located
D6; with patches the landing still turned the box's yaw the other way until the box-plane corners
were emitted in Newton's order (the two diagonal anchors' rows were swapped). `floating_base` matched
to 1e-7 m per body in flight except for a 1e-4 rad/s per step drift of the angular velocity, the size
of the free-root damping `d dt w`; moving the damping after integration (D5) closed it and
`multi_world`'s spinning boxes with it. `floating_base_propagation` matches in flight; its error starts
at the first leg contact (one capsule-end anchor on an articulated link) and is identical on CPU and
Metal, while the same contacts under the immediate response match, and it is unchanged when both
Newton and steel-metal use point friction (`friction_anchor_beta=0`: 5.9e-5 m at step 52): the
difference is in the propagation sweep, not in the friction formulation, and is not yet isolated.

**Update (ws/parity):** the compiler now starts from `FPGSOptions.newtonSteel` (semi-implicit Euler,
no diagonal load, Steel's bias without impact targets, speed-aware limit gate, no warm start) and
maps `articulated_contact_response="propagation"`. With it `chain`, `chain_limits_drive`,
`incline_stick`, `incline_slip` and `reset_worlds` pass on CPU and Metal; `box_drop`, `floating_base`,
`multi_world` and `floating_base_propagation` remain expected failures with updated reasons, and the
masked reset `resetHistory(worldMask:)` passes the bitwise test. See Documentation/Modes.md. The
table below is the state before that change.


Steel goldens of Newton `a7a32688` (Conformance/README.md); FPGS of this branch. "First" is the first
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
needs Steel's 0.2, FPGS's default 0.1 would give -4.8), `incline_slip` passes over the whole
second, and with D2 switched off (experiment below) the chains of `multi_world` and `reset_worlds`
stay inside tolerance. The compiled initial state reproduces Newton's `bodies.q`, twists, joint_q
and joint_qd of every golden (`testGoldensCompileAndReproduceInitialBodies`).

How the causes were isolated (experiments run on modified copies of the compiled model; not kept as tests):

- Disabling FPGS's kinetic drift (by giving the passive dofs an unreachable finite velocity limit,
  which takes them out of `scalarKineticArticulations`) brings `chain` from 1.05 to 0.046 rad/s and
  from step 2 to step 16, the `multi_world` chains inside tolerance, and `reset_worlds` from step 8 to
  step 99 (joint_q 1.02e-4 against 1e-4).
- The remaining one-step error of `chain` from rest, (-2.2, 2.6, 3.0, -5.7)e-5 rad/s, equals the
  difference between solving `H` and `H + 1e-5 diag(H)` in float64 to two digits; Newton's step is
  within 4e-7 of the float64 solution of `H` (computed with numpy from scene.json).
- `box_drop` at the landing step: positions agree to 5e-8 m, Newton's velocity is -1.893 m/s, FPGS's
  -1.2e-7 m/s. One step later both rest.
- `floating_base`, step 1 in free flight: rotation and joint coordinates agree to 1e-7, the torso
  height differs by 8.5e-5 m = g dt^2 / 2.
- FPGS's `patchWrenchContacts` on or off changes no golden result by more than 1e-6 (the goldens
  do not discriminate D6).
- CPU vs Metal on the first step of `chain_limits_drive` with limits removed and only `ke`: 8.2 vs
  10.7 rad/s; with neither drives nor limits the two agree to 4e-4.

## Diagnosed differences

Ranked by how much of the golden set they explain. Newton paths are relative to
`newton/_src/solvers/steel/` in the conformance venv (`Conformance/.venv/lib/python3.12/site-packages`),
FPGS paths to `Sources/SteelMetal/`.

### D1. Impact model and split velocity pass (contacts and joint limits)

- **Newton**: one biased PGS pass (`velocity_iterations=0`). Contact rows: `rhs = beta phi / dt` for
  `phi <= 0`, `contact_speculative_scale * phi / dt` for a separated contact
  (`kernels.py:6127-6146`, `compute_world_contact_bias`); joint limits likewise, `phi / dt` or
  `beta phi / dt`, and only inside a speed-aware activation gap (`kernels.py:8418-8422`,
  `8466-8476`). The velocity reported for the step is the velocity of that pass, so the landing step
  reports the closing velocity `-phi/dt` and the body stops one step later. A velocity-only pass
  exists only with `velocity_iterations > 0` (`kernels.py:6215-6226`, `solver_steel.py:2312`).
- **FPGS**: rows predicted to make contact within the step get analytic impact targets (a quadratic
  gap trajectory, a displacement target and a separate terminal velocity: `FPGSImpact.swift:13-71`,
  applied in `FPGSSolve.swift:1955-1984`, Metal `Shaders/fpgs.metal:1869` and `3122-3147`), and any
  world with an impact row runs a terminal-velocity pass even with `velocityIterations == 0`
  (`FPGSSolve.swift:2726-2760`). Every finite joint limit emits a row every step
  (`FPGSSolve.swift:996-1016`).
- **Effect**: `box_drop` 1.89 m/s and `incline_stick` 9.8e-3 m/s at the landing step (positions
  agree); `chain_limits_drive` diverges at step 2 when joint 1 runs into its limit at 11.5 rad/s
  (Newton stops at the limit, q 0.35, qd 0.46; FPGS reports q 0.32, qd -14.8); `floating_base` and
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
- **FPGS**: three exact or higher-order flows replace it: passive scalar trees (no drive, no limit, no
  closure) get an embedded third-order kinetic drift (`FPGSScalarDrift.swift:6-25` eligibility,
  `33-60` predictor, `FPGSPhysicalMass.swift`); floating bases integrate translation in centroidal
  momentum, `x += v dt + g dt^2 / 2` in flight (`FPGSCentroidalTranslation.swift:7-16`, `26-70`; Metal
  `Shaders/fpgs.metal:851-900`, `6032-6141`); single free bodies with anisotropic inertia take a
  torque-free rotation flow (`FPGSFreeRotation.swift:7-19`, not exercised by the goldens, whose free
  bodies are cubes). Metal runs the same idea as `FPGSLinkedFlow` (see D3).
- **Effect**: `chain` (step 2, 1.05 rad/s at the end), the chains of `multi_world` (step 10) and
  `reset_worlds` (step 8), `floating_base` from step 1 (8.5e-5 m, growing linearly in flight).
- **To change**: an integration option selecting Steel's semi-implicit Euler (no scalar drift, no
  centroidal flow, no free-rotation flow, no linked flow) for conformance runs.

### D3. Metal and CPU integrate driven/limited chains differently

- **FPGS only**: Metal enables `FPGSLinkedFlow` for every multi-dof tree with a revolute joint,
  driven and limited ones included (`FPGSLinkedFlow.swift:26-47`), while the CPU oracle restricts its
  kinetic drift to passive trees (`FPGSScalarDrift.swift:6-25`). The CPU oracle and Metal therefore
  disagree on `chain_limits_drive` from step 1 (joint_qd 22 rad/s on Metal vs 1e-5 on CPU, against
  Newton); with drives only, no limits, 8.2 vs 10.7 rad/s after one step.
- **To change**: one eligibility rule for both backends (and a CPU/Metal parity test on a driven,
  limited chain with initial velocities: `chain_limits_drive` row 0 is a ready-made one). Under D2's
  Steel-compatible integration option both flows would be off and the point is moot.

### D4. Diagonal loading of the mass matrix

- **Newton**: Cholesky of `H + diag(armature)` (`kernels.py:2297-2330`, `cholesky_loop`).
- **FPGS**: factors the equilibrated matrix plus a relative load, `D (B + 1e-5 I) D` with
  `B = D^-1 H D^-1` (`FPGSCPUSolver.swift:939-947`, Metal `Shaders/fpgs.metal:740-749`).
- **Effect**: 2e-4 relative velocity error per step on the 4-link chain (condition number 850):
  (-2.2, 2.6, 3.0, -5.7)e-5 rad/s from rest, exactly the float64 solution with the load. Alone it is
  just over the `reset_worlds` tolerance (joint_q 1.02e-4 > 1e-4 at step 99) once D2 is removed.
- **To change**: make the load optional or much smaller (Newton runs float32 without it), or apply it
  only to articulations whose pivot actually collapses.

### D5. Angular damping of free roots: explicit after the solve vs implicit in the solve (closed under the preset)

- **Newton**: `w *= max(1 - d dt, 0)` on free-root bodies after integration (`kernels.py:953-955`,
  docstring `solver_steel.py:1791-1794`).
- **FPGS**: the same rate (`FPGSOptions.angularDamping`, free roots only, as compiled) acts as an
  implicit drag inside the articulated solve (`FPGSCPUSolver.swift:714-746`).
- **Effect**: second order in `d dt = 2e-4`; not separable in the goldens (masked by D1/D2).
- **To change**: nothing unless a golden with strong damping shows it.

### D6. Contact friction formulation (closed under the preset, Documentation/Friction.md)

- **Newton**: individual normal rows per contact, friction at up to two locations per contact region
  with persistent anchors (`friction_patches.py:4-27`, `friction_anchor_beta = 0.2`).
- **FPGS**: a 6-row patch wrench block per coplanar manifold (`FPGSOptions.patchWrenchContacts`) and
  its own anchors (`staticFrictionMaxRecoveryVelocity`).
- **Effect**: none measurable in these goldens (switching the patch wrench off changes nothing beyond
  1e-6; the incline boxes match to 1.6e-6 m). A golden with a box tipping on an edge or a sliding
  patch under torque would be needed to tell them apart.

### Missing option: articulated contact response "propagation"

`floating_base_propagation` uses `articulated_contact_response="propagation"` with
`solve_mode="colored"` (which Newton's CPU path runs as the serial propagation sweep). FPGS on this
branch has the immediate response only, so the compiler rejects the scene with
`SceneFeature.solverOption` at `solver.articulated_contact_response`. When FPGSOptions gains the
propagation response, map it in `SceneCompiler.applyArticulatedContactResponse`
(`Sources/SteelScene/SolverOptionsMapping.swift`); `testFloatingBasePropagation` then replays the
golden on CPU and on Metal serial without further change, and its expected failure becomes unmet.

## Reset

`ResetReplayTests` steps `reset_worlds` on Metal (serial) twice: run A without reset, run B
restoring worlds 1 and 3 to their initial joint state after step 120. Required (RESET.md): B's reset
worlds at rows 120 + i equal A's rows i bitwise, and B's other worlds equal A bitwise. Two runs
without reset are bitwise equal (checked first). `FPGSMetalSolver` has no per-world history reset,
so each available operation fails one of the two requirements:

| Restore | Reset worlds replay their first 120 steps | Untouched worlds equal the run without reset |
| --- | --- | --- |
| state write + `upload` (history kept) | **no**: first differing row 121, max 2.9e-5 (expected failure) | yes, bitwise |
| state write + `upload(resetSolverHistory: true)` | yes, bitwise | **no**: first differing row 121, max 2.9e-5 (expected failure) |

The leak is the friction-patch anchor and warm-start history of the box/slab contacts
(`bPatchFrictionAnchor`, `bWarmStore`, `bRowLambda`, `bPositionLambda`). Needed: a masked history
reset (`resetHistory(worldMask:)` on `FPGSMetalSolver` and `FPGSCPUSolver`, Newton's
`world_count + 1` mask layout, RESET.md section 3). A device kernel for it exists only inside the
resident external-contact domain (`FPGSDeviceContactPreparation.encodeReset`, used by
`FPGSResidentSolver`), which needs a contact producer this repository does not have.

## The compiler

`SceneCompiler.compile(scene, extensions:, options:)` returns a `CompiledScene`: the `FPGSModel`,
the `FPGSOptions`, the initial `FPGSState`, `dt`, a row capacity, and the maps between the scene's
Newton layout and FPGS's (`newtonJointQ`, `newtonJointQd`, `newtonBodyStates`, `write(newtonJointQ:)`).
It compiles directly into `FPGSModel` (SceneToModel.md route 1).

| Scene | FPGS | Notes |
| --- | --- | --- |
| joint types | PRISMATIC 0 -> 0, REVOLUTE 1 -> 1, BALL 2 -> 4, FIXED 3 -> 2, FREE 4 -> 3 (root only); D6 with one dof -> revolute/prismatic, with none -> fixed | |
| articulations | one `FPGSArticulation` per Newton articulation, joints in file order, child == joint index | |
| loop joints (articulation -1) | BALL -> ball closure, FIXED -> weld closure (`restRotation = X_p.q X_c.q^-1`) | |
| `joints.q`, `joints.qd` | `initialQ`, `initialQd` per world | without `joints.qd`: free-root twists |
| inertia | principal moments; a tensor with off-diagonal terms rotates the body frame onto its principal axes and re-expresses `X_p`, `X_c`, `com` and shape frames; `CompiledScene.principalRotation` maps body poses back | diagonal tensors keep the frame exactly |
| limits | `enable_joint_limits` gates; `|bound| >= 1e10` (Newton `MAXVAL`) is unlimited, anything smaller a real limit | 1-dof joints |
| velocity limits | `enable_joint_velocity_limits` gates; `<= 0` or `>= 1e6` (`JOINT_VELOCITY_LIMIT_UNSET`) unlimited | 1-dof joints |
| drives | `ke`, `kd`, `target_q` (coordinate layout), `target_qd`; augmented: effort `<= 0` or `>= 1e5` -> unbounded implicit drive; `drive_mode="rows"`: finite effort -> bounded drive row | Steel ignores `target_mode` |
| passive spring / damping | `passiveStiffness` (rest 0 only), `passiveDamping` | |
| shapes | sphere, capsule, box (half extents from `shapes[].box` or the centered hull) on the body origin; static boxes/spheres/capsules; the identity plane -> analytic ground | group-0 shapes ignored |
| contact gap | `contactMargin = 2 * gap` (Newton sums the two shapes' gaps) | |
| collision filters | Newton's group, world and `filters` rules evaluated per shape pair -> body-pair / body-static exclusions | |
| worlds | `worlds.count` replicas of world 0's topology; every per-joint, per-dof and per-body value written per world; identical world-specific static shapes shared | |
| damping | free-root `angular_damping` -> `FPGSOptions.angularDamping`; `authoredAngularDamping = 0` | |
| solver options | `iterations`, `velocity_iterations`, `baumgarte` (0.2), `contact_regularization` (0), `cfm`, `relaxation`, `restitution_velocity_threshold`, `contact_speculative_scale` (1), `velocity_limit_activation_fraction` (0), `update_mass_matrix_interval`, sleeping (0.05 m/s, 0.15 rad/s, `ceil(0.5 s / dt)` steps), depenetration cap unbounded (1e6 m/s) | each FPGS default that differs from Steel's is written explicitly |

### Rejected scene features

Strict mode (default) throws `SceneCompileError.unsupported` naming a `SceneFeature` and the scene
location. Lenient mode (`SceneCompileOptions(lenient: true)`) applies the approximation in brackets
and lists each decision in `CompiledScene.issues`; features without an approximation throw in both
modes (marked "always").

| `SceneFeature` | Rejected |
| --- | --- |
| `jointType` | D6 with more than one dof (always), CABLE (always), DISTANCE (lenient: FREE, as sim.js) |
| `freeJoint` | FREE below an articulation root, free root with non-identity `X_p` (always) |
| `articulationTopology` | several world-rooted joints in one articulation, a parent in another articulation, a body that is the child of two joints or of none (always) |
| `loopJoint` | loop joints other than BALL/FIXED (always); drives, limits or anisotropic armature/damping on loop joints |
| `multiDofDrive`, `multiDofLimit` | drives or finite limits on BALL/FREE dofs |
| `mimic` | mimic joints and enabled mimic constraints |
| `jointFriction` | `enable_joint_friction` |
| `passiveSpring`, `passiveDamping` | spring with a nonzero `spring_ref`, anisotropic ball material, spring or damping on FREE/FIXED joints |
| `driveEffortLimit` | augmented drive with a finite effort below 1e5 (Steel clamps only the explicit part); non-positive effort with `drive_mode="rows"` |
| `kinematicBody` | kinematic bodies |
| `linearDamping` | nonzero linear damping on a free root (FPGS's linear drag acts on every body) |
| `angularDamping` | free roots with different angular damping (lenient: the largest) |
| `speedCap` | finite `max_linear_velocity` / `max_angular_velocity` |
| `depenetrationCap` | per-body depenetration caps that differ (a uniform cap maps) |
| `shapeType` | cylinder, cone, mesh, convex mesh, ellipsoid, height field (lenient: shape dropped) |
| `multipleShapes` | a second collision shape on a body (lenient: dropped) |
| `shapeOffset` | a body shape off the body origin or rotated against the (principal) body frame, beyond a box axis permutation or a capsule axis flip (lenient: dropped) |
| `plane` | a plane not at z = 0 with +Z normal (lenient: a 200 x 200 x 2 m static box under it), a plane on a dynamic body, several ground planes with different materials |
| `contactGap` | different `gap` values (lenient: twice the largest) |
| `contactMaterial` | `condim >= 4`, a positive `torsion_radius` |
| `collisionFilter` | a body excluded from the ground plane (FPGS's analytic ground collides with every body) |
| `worlds` | global dynamic bodies or joints in a multi-world scene, worlds with different topology or filters, world-specific static geometry not shared by every world (always) |
| `solverOption` | any Steel option without an FPGS counterpart at a non-default value (`friction_mode`, `contact_warmstart`, `nesterov_momentum`, `contact_compliance`, `friction_combine`/`restitution_combine` other than "average", `articulated_contact_response="propagation"`, `joint_limit_activation_gap`, ...), and unknown options. Non-physical options (capacities, determinism, scheduling of host work) are accepted with any value |
| `malformed` | arrays inconsistent with the joint types (always) |

The conformance exporter adds keys the scene reader does not decode (`worlds`, `joints.qd`,
`shapes[].box`, `bodies.linear_damping`); `SceneExtensions` reads them from the same `scene.json`.

## Not verified

- Compiler features no golden exercises are covered by unit tests of the mapping only, not by a
  Newton trajectory: ball joints, loop closures, prismatic and D6 joints, spheres, static spheres and
  capsules, restitution, velocity limits, `drive_mode="rows"`, passive springs, sleeping, principal
  axis rebasing (checked for frame consistency, not against Newton dynamics), lenient approximations.
- The Newton contact arrays in `trajectory.bin` are not replayed through FPGS's external contact
  stream; collision and solve differences are separated by the experiments above, not by a
  contact-for-contact replay.
- D5 and D6 are argued from the sources, not isolated by a measurement.
- Colored Metal mode is not replayed (the goldens are Newton's serial order).
