# Serial backward validation

The default serial pullback uses the current articulated state and a scene-derived contact manifold. The configured hard solver supplies every forward trajectory. A separate detector can expand the candidate gap without changing the collision thickness, hard rows or warm-start history. The backward solve combines one normal and two Coulomb tangent impulses per witness, with off-diagonal coupling between witnesses and between articulations. A world with active rolling, spin or torsion rows uses the extended hard-row derivative to include its angular impulse budget.

## Backward support matrix

| Quantity | Scope and evidence |
|---|---|
| Rigid articulation and drives | Fixed, revolute, prismatic, ball, ordered D6 and floating-root joints in Newton semi-implicit trees. Tests cover a ball pendulum, a mixed-axis D6 pendulum, multiple floating roots, quadrupeds, scalar motor saturation and position stops. Kinetic-flow scalar trees with constant mass support the tested prismatic chains and single-axis rotors. |
| Isolated anisotropic floating body | The tape uses the continuous gyroscopic differential. Short signed tests cover a moderately spinning rectangular box in air and in contact. The separate nonlinear Cayley microsteps in the hard gyroscopic solve are approximated at larger rates. |
| Two moving endpoints | A single generalized contact Jacobian includes both endpoints. Tests exercise parallel and oblique rails, sibling links, two arms and a shared payload. Sphere, box, capsule, cylinder, cone, ellipsoid and convex-hull faces have signed tests in selected directions. |
| Touchdown and near misses | A smooth normal response uses the signed gap and incident velocity inside the query band. Tests cover approach and separation, a remote sphere, and opposite sides of a box edge with no user-authored probe. A scalar frictionless test differentiates the positive root of the barrier equation independently. |
| Friction, redundant supports and normal regularization | The two tangent impulses share a Coulomb disk conditional on the normal impulse. All simultaneous supports interact through the articulated mass. The captured hard normal regularizer respects the forward hard-target flag. Tests cover load sharing, sticking, sliding, anisotropic rails and friction edits in individual worlds. |
| Angular friction | When rolling, spin or patch torsion is active, the selected hard-row derivative covers the whole world to preserve shared load and friction budgets. Tests cover both rotation signs and stick/slide. In such a world the extended-row derivative has no pre-contact response for an absent row. |
| Persistent anchors | Fresh anchors have zero displacement derivative. A retained anchor differentiates both current material motion and the two body-local points at its recorded birth. The sequence VJP accumulates those contributions at the birth state. Tested before and after anchor creation at two perturbation widths, with a warmed simulator, partial-world reset and native/MLX agreement. Feature reassignment, hard two-sample patch resampling and normal transport at a changing contact frame are approximate. |
| Geometry | The shadow detector supplies each actual surface witness. The pose derivative includes articulated witness velocity and material levers on the captured feature. General derivatives of moving normals, changing closest points, mesh feature switches and changes of candidate membership are incomplete. |
| Impulse losses | Per-link hard impulses are apportioned to authored sites, with a local sphere/plane or sphere/box derivative for the readout. State losses use the coupled scene derivative. |
| Optional contact finite differences | A dedicated hard-Steel scratch batch measures vertical gap and three incoming velocity directions per support. Raw columns support one or two links on stationary geometry. The MLX replacement supports two equally sampled links on horizontal ground and subtracts the corresponding analytic columns once. |
| Other solver features | Nonlinear kinetic-flow integration, non-root free joints, prescription, passive material and joint friction, closure/mimic sensitivities, restitution, adhesion, changed regularization parameters and a separate impact-velocity pass lack complete derivatives. The tape approximates a converged response; a deliberately short PGS solve may have a different local slope. |
| Backend and size | Serial Metal. Each world's dense contact solve uses quadratic preparation storage in its candidate count and a device-capacity check. The tape discards Newton scratch after recording. Forward-only simulators allocate row observations when first needed. |

The default requires no G1 asset, foot list, plane height or actor. Capturing a hard interval preserves its contact cadence. NumPy and MLX sequence pullbacks both resolve retained anchor cotangents against their birth tapes. The Python API gives the [usage examples](PythonAPI.md#serial-backward-proxy).

## Current short tests

The rollout-batching change passed 336 Python tests across resumed test groups. Two optional cases and the viewer module were skipped. The correctness fixtures include mixed worlds with 3, 6, 12 and 18 candidate contacts, frictional and frictionless supports, hard-state parity, tape reuse and material-anchor pullbacks. On the preceding release, a second run enabled cooperative forward dynamics and precomputed collision pairs and passed all 98 selected backward, finite-difference, MLX and packaging tests. In a two-world G1 smoke test, the default found eight sole witnesses in each world at each of four 5 ms substeps, produced finite pullbacks and reproduced every hard position and velocity bit for bit. The G1 optimizer forks and the from-scratch walking evaluation appear below.

The planted-box fixture distinguishes two experiments that the old one-step composition treated alike. Translating the box before its friction anchor forms translates the anchor with it. Translating the box after contact creates a restoring friction velocity. Steel's hard slopes agreed at perturbation widths of ±25 and ±50 µm. The table reports the derivative of horizontal velocity with respect to initial horizontal displacement in s⁻¹.

| Steps after anchor formation | Hard, moved before birth | Default, moved before birth | Hard, moved after birth | Default, moved after birth |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | −40.00 | −39.76 |
| 2 | 0 | 0.0000038 | −32.00 | −32.10 |
| 3 | 0 | 0.0000019 | −25.60 | −25.67 |

Additional fixtures cover approaching and separating spheres, a box edge, anisotropic spin, ball and D6 pendulums, global yaw before contact formation, a masked world reset, and NumPy/MLX sequence agreement. [Short scene tests](../python/tests/test_scene_contact_blocks.py)

## Bounded coupled contact solve

The release build passed 104 serial backward, contact finite-difference, history and MLX tests on Apple silicon. A seven-sphere foot with a grazing impact shares a batch with an airborne body. The regression checks that each hard state matches ordinary Steel, every returned gradient is finite, and the airborne body's horizontal velocity derivative is one.

The default GPU solve starts from the hard normal and tangential impulses projected into each matching witness frame. An approaching witness without a hard row starts from its scalar normal barrier solution. One SIMD group solves all contacts in a world together. The same implementation uses threadgroup storage for up to 32 equations and device storage for larger systems.

At each witness the normal impulse and slack obey `n s = e`. With radius `r = μn`, tangent impulse `t`, tangent velocity `v` and dual cone scalar `η`, the friction equations are `r η + t·v = 2e` and `r v + η t = 0`. The solver takes at most 24 primal-dual iterations. It uses a common pivoted factorization for each predictor and corrector and compensated sums when subtracting nearly equal coupled responses. At the best iterate it computes the coupled implicit derivative. A scaled residual above 1e-4 or an unsuccessful final factorization selects a row-scaled, diagonally damped derivative for that world. A nonfinite or unusable derivative raises an error.

In the saved seven-contact G1 configuration at seed 0, update 211, world 23, control 6, the relative Frobenius error in the contact-velocity derivative fell from 55.66% with the previous continuation to 1.70%. The reference used the same generalized mass and contact Jacobian with an independent double-precision solution of the conditional equations. The new solver used the undamped derivative on the target and selected damping on 7 of 384 world-controls in the surrounding replay. A four-support rail test independently reduces the redundant contacts to a scalar sliding-disk equation and checks the velocity derivative in stick, at crossover, and in both sliding directions.

Six seed-0 update-750 forks restored the same one-substep actor, critic, Adam state, starts and action noise. All six hard training trajectories matched bit for bit. Each held-out result below is the mean over 24 worlds and 64 controls in hard Steel with four 5 ms substeps and 12 PGS iterations.

| Batch | Starting actor | Old 5 ms proxy | Bounded 3×3 | Bounded minus old |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.08468 | 2.10555 | 2.11240 | +0.00685 |
| 2 | 1.83719 | 1.85739 | 1.85656 | −0.00083 |
| 3 | 1.59190 | 1.59298 | 1.57632 | −0.01666 |
| 4 | 1.49198 | 1.48204 | 1.47780 | −0.00424 |
| 5 | 1.64543 | 1.62719 | 1.64832 | +0.02113 |
| 6 | 1.76689 | 1.77086 | 1.76763 | −0.00323 |
| Mean | 1.73634 | 1.73934 | 1.73984 | +0.00050 |

The bounded update improved the starting policy on four of six batches and exceeded the old proxy on two. The archived previous batched 3×3 update scored 1.73685 on the same starts. The redesign scored higher than that update on three batches. The mixed signs and small mean differences leave these batches inconclusive for policy quality.

Two warmed timing runs on the shared Apple M5 used opposite arm order and one 20 ms substep with eight PGS iterations in both arms. Complete timing covered schedule positions 1,126–1,250 twice per arm and included collection, the actor, the critic, scheduled probes, logging and checkpointing.

| Wall time | Old 5 ms proxy | Bounded 3×3 | Bounded / old |
| --- | ---: | ---: | ---: |
| Complete training update, bounded arm first | 230.0 ms | 184.3 ms | 0.801× |
| Complete training update, old arm first | 195.7 ms | 161.8 ms | 0.827× |
| Complete training update, both orders | 212.9 ms | 173.0 ms | 0.813× |
| Isolated actor update, both orders | 137.7 ms | 119.0 ms | 0.864× |

For the isolated actor, each of the six batches contributed the median of six warm, synchronized repetitions per run. The table averages these twelve values per arm. The bounded actor was faster on five of six batches after averaging the orders.

## Earlier coupled contact solve on G1

A 35-DOF regression embeds a free sphere alongside 29 independent rotors. On 24 worlds it checks the normal velocity slope against the scalar barrier solution at positive and negative gaps and verifies hard-forward parity. The test caught a Metal inverse-mass solve that returned zero mobility on the larger articulation. Incident velocity and contact responses now perform triangular solves directly in their output buffers.

Two loaded G1 configurations exercise convergence when several witnesses share the same load. The earlier GPU solver used a contact-local proximal initial guess or a diagonal change of slip coordinates when Newton stalled. Four signed perturbation directions at each of two widths were compared with an independent double-precision solution of the contact equations. The largest relative error in generalized velocity response was 0.00000113 with four witnesses and 0.000592 with eight. These measurements establish local accuracy for the smooth backward equations. The hard forward step still uses Steel's configured solver.

Six one-update forks used the old 5 ms proxy's seed-0 actor at update 750, its critic and Adam state, and identical starts and exploration noise. Each update used 24 worlds and 16 controls. Every updated policy was evaluated on the same separate 64-control hard-Steel rollouts. The Steel arms reproduced the archived hard trajectories bit for bit. The full MLP used its own differentiable rollout and its contemporaneous world model trained on Steel.

| One actor update | Mean 64-control Steel return | Batches above the starting policy |
| --- | ---: | ---: |
| Starting actor | 1.88574 | — |
| Old 5 ms proxy | 1.87077 | 1/6 |
| Previous coupled contact pass with anchor history | 1.89507 | 4/6 |
| Full learned MLP | 1.89395 | 4/6 |

The earlier coupled solver exceeded the old proxy on 6/6 batches and the full MLP on 4/6. Its paired mean advantages were 0.02429 and 0.00112, respectively. In the original four-substep Apple M5 repeat, before batching the contact solves across the rollout, the median synchronized actor update took 1.877 s with the scalar implementation of that coupled solver, 0.450 s with the old proxy and 0.0313 s with the full MLP. The timings include rollout, backward preparation, the actor pullback and Adam. Collection, critic training, MLP dynamics fitting and held-out evaluation are outside this timing.

From a fresh seed-0 initialization, the earlier coupled solver ran for 2,000 optimizer updates on `walk1_subject1`. All three saved 2,000-update actors were evaluated in the same serial Steel configuration on `walk1_subject2`, with four 5 ms substeps and 12 PGS iterations per control. The normalized tracking score counts a missed control after a fall as zero.

| Actor at update 2,000 | Mean tracking over 16 windows of 250 controls | Windows completed | Full-walk tracking | Full-walk controls |
| --- | ---: | ---: | ---: | ---: |
| Old 5 ms proxy | 0.63478 | 16/16 | 0.33680 | 6,699/13,065 |
| Previous coupled contact pass with anchor history | 0.65148 | 16/16 | 0.63113 | 13,065/13,065 |
| Full learned MLP | 0.65920 | 16/16 | 0.62130 | 13,065/13,065 |

That policy used Steel for collection and for all actor rollouts. Its exported policy SHA-256 is `8e30a2c36911ae539bacbd92423c0348330354cef2b4fcd3ae500eedda57572d`. The independently repeated evaluations reproduced both archived comparator policies' scores and termination steps in all 34 trials per policy.

## Previous batched solver on Apple M5

The timing comparison uses one 20 ms substep with eight PGS iterations per control in both arms. The old proxy uses its original 5 ms contact response. The coupled 3×3 arm uses `sim.backward_batch()` to record each hard step and its anchor lineage in forward order. After the rollout the GPU solves the independent world and timestep systems together. That implementation selected the solver by active contact count and used a constitutive residual cutoff of 1e-4.

| Synchronized measurement | Old proxy | Batched 3×3 | 3×3 / old |
|---|---:|---:|---:|
| Complete training update, 250 schedule positions in reversed-order windows | 191.7 ms | 163.6 ms | 0.853× |
| Complete training update, 125 schedule positions alternating the GPU every five updates | 213.1 ms | 200.4 ms | 0.940× |
| Isolated actor update, six saved batches | 111.9 ms | 100.9 ms | 0.902× |

Each complete-update fixture starts from identical seed-0 weights and RNG state, fills its collection buffer, takes six warm-up updates and then runs the training loop with the schedule counter set to the measured phase. Times include 64-world collection, the 24-world 16-control actor update, the critic, logging every 50 updates, the scheduled probes and the checkpoint. Across positions 1,001–1,125 the old-then-new pair measured 159.9 and 180.6 ms per update (1.130×). Across positions 1,126–1,250 the order-reversed pair measured 223.5 and 146.5 ms (0.655×). The alternating comparison controls for the shared Mac's changing load. It combines the first 100 paired positions from 1,126 with a fresh matched 25-update fixture for 1,226–1,250 after a memory-guard interruption. These short windows measure throughput.

The isolated actor test restores the one-substep seed-0 training state at update 750 with the same critic, Adam state, starts and noise for both arms. Each batch contributes the median of six interleaved warm trials, including the hard rollout, MLX pullback, Adam and synchronization. The 3×3 actor update was faster on all six batches, and every hard state trajectory matched bit for bit. On the separate 64-control hard-Steel evaluator with four 5 ms substeps and 12 iterations, the mean return was 1.73634 before the update, 1.73934 after the old update, and 1.73685 after 3×3. The next section reports the seed-0 training run at this cadence.

### One-substep policy through 5,000 updates on the previous solver

At seed 0, a seven-contact configuration encountered during training exceeded the original Newton residual cutoff. The previous GPU retry reduced barrier energy over 64 smaller increments and accepted the original contact equations at their existing tolerance. The saved system reached a scaled residual of 2.46e-6. Nearly redundant supports still made the local derivative sensitive: its relative Frobenius error against an independent double-precision derivative was about 56% on this configuration.

Training resumed from its own actor, critic, optimizer, RNGs, replay buffer and native histories at update 200. It reached update 2,000 in 342.7 seconds of active training with zero nonfinite updates. On held-out `walk1_subject2`, the coupled policy scored 0.65533 over 16 windows and 0.62899 over the full walk, completing all 13,065 controls. The one-substep old proxy scored 0.61036 and 0.32341 and completed 7,189 controls. The archived four-substep full MLP scored 0.65920 and 0.62130 and completed the full walk. All three policies completed 16/16 windows and used the same four-substep hard-Steel evaluator.

The run continued from its full training state at update 2,000 using commit `c48333e`. It reached 5,000 updates in 1,047.1 seconds of cumulative active training with zero nonfinite updates. The archived MLP trained at four 5 ms substeps with 12 PGS iterations. Both policies used the same 16 held-out starts and the same full hard-Steel walk at that four-substep cadence.

| Seed-0 update | 3×3 mean window return | MLP mean window return | 3×3 full return | MLP full return | Completed controls, each |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 0.65533 | 0.65920 | 0.62899 | 0.62130 | 13,065 |
| 3,500 | 0.66631 | 0.67497 | 0.63163 | 0.64691 | 13,065 |
| 5,000 | 0.69341 | 0.68637 | 0.66095 | 0.64728 | 13,065 |

At update 5,000 the 3×3 policy scored higher on five of the 16 matched windows. Both policies finished every window. Full held-out joint-angle RMSE was 0.15802 rad for 3×3 and 0.18224 rad for the MLP. This comparison covers one training seed and one held-out motion.

## Historical experiments

The experiments below used the methods and parameter settings named in each table. The previous eight-sphere G1 prototype used 0.01 J per foot. It did not use the generalized scene detector or this anchor-history adjoint. Its policy returns and timings do not measure the current implementation.

## G1 contact audit

The pinned G1 scene builder retained 13 colliders, including eight sole spheres and the ground. The imported contact dimension defaults to three on every collider. The largest authored minimum torsional patch radius was zero.

Starting from the imported scene pose, 96 substeps at 5 ms on the serial Metal solver with GPU collision detection emitted 48 normal rows and 96 tangential friction rows. Six substeps had contact rows. Eight normal and 16 tangential impulses exceeded 1e-7 N·s in magnitude. The solver emitted **zero rolling, free-spin, or articulated torsion rows**. Steel's CPU solver independently returned the same counts.

## Numerical checks

The original 40-test Metal suite produced the measurements below. Each error is the largest absolute difference between a one-step pullback and centered perturbations of the corresponding forward Steel step within each fixture. Units depend on the input and output. The two-arm fixture uses planar chains with seven revolute joints each. The box uses isotropic inertia.

| Fixture | Quantity | Maximum absolute error |
|---|---|---:|
| Two floating roots after a fixed joint | Orientation sensitivity to incoming pose and angular velocity | 1.98e-05 |
| Rolling in both directions | Sticking and sliding disk response | 3.70e-05 |
| Free-body spin in both directions | Sticking and saturated spin response | 3.77e-05 |
| Articulated patch spin in both directions | Sticking and saturated response, including tangential budget | 3.08e-05 |
| Tilted rotor with patch torsion | Final spin sensitivity to incoming tilt | 3.16e-05 |
| Floating trunk with four three-joint legs | Generalized velocity response to distal torque | 2.27e-07 |
| Fixed seven-joint arm | Generalized velocity response to distal torque | 2.79e-07 |
| Two actuators pushing one box | Payload velocity response | 1.17e-05 |
| Two seven-joint arms pushing one box | Payload velocity response | 5.39e-05 |

With a 0.12 m minimum torsional patch radius, the tilted rotor's predicted spin sensitivity was 0.402422 and Steel measured 0.402391. With the radius zero, Steel measured -0.003546. Perturbing either shoulder of the two-arm fixture gave a predicted payload velocity derivative of 0.103590. Steel measured 0.103593 and 0.103578.

## G1 matched policy updates

After the contact-row and friction-anchor fixes, 84 backward tests passed on the default serial GPU path. A second run with cooperative dynamics and precomputed pairs passed 74 tests. The selected Swift collision and scene suites passed all 23 tests.

The seed-0 update-750 experiment restores the same actor, critic, Adam state, starts and noise for each of six batches. Each update uses 24 worlds and 16 controls. Each held-out score uses 64 controls in hard Steel. All methods reproduce the archived hard trajectory and the per-world score of the unchanged actor. The starting mean was 1.88574.

| Backward pass | Mean held-out return after one update | Wins against corrected analytic |
|---|---:|---:|
| Corrected analytic with 5 ms normal response | 1.87077 | — |
| Signed differences at ±0.1 mm and ±0.02 m/s | 1.87010 | 3/6 |
| Signed differences at ±2 mm and ±0.1 m/s | 1.87423 | 2/6 |
| Research GPU solver with one normal and two conditional Coulomb tangents per sole sphere | 1.88669 | 5/6 |
| Analytic with only the retained-anchor pose derivative disabled | 1.90455 | 6/6 |
| Analytic with response-time smoothing restored on tangential rows | 1.89493 | 6/6 |

The 3×3 solver and the last two analytic variants were research controls. Hard forward friction and persistent anchors remained active in every arm. The research solver used eight candidate spheres at every physics substep, including 772 of 9,216 world-substeps with zero hard rows. It used an interior impulse solution, articulated contact coupling and a total barrier energy of 0.01 J per foot. Its tangential target used instantaneous slip. These one-update results measure local policy improvement at one checkpoint.

The analytic and 3×3 passes took 556 and 626 ms per complete update on M5, with a median paired cost of 1.14×. In a separate order-reversed timing sweep the analytic, narrow-FD and wide-FD passes took 560, 867 and 849 ms. The median paired cost was 1.57× for either FD width. Each timing is the median across six batches after averaging two warmed repeats per method and batch. Every update includes hard capture, backward preparation, the MLX pullback, Adam and synchronization.

Increasing the FD width reduced the largest observed gap-to-pelvis-vertical-speed slope from 752 to 88 s⁻¹. The two widths gave similar mean policy returns. Replaying the old row smoothing with expanded storage found at most 23 accepted rows in any G1 substep, below the previous 35-row cap. The separate low-DOF regression exercises the overflow.

## Contact finite differences

The GPU unit tests compare scratch lanes to independently perturbed hard Steel worlds. They sweep the default detector and touchdown at two perturbation widths, check the closed-form sticking and sliding sphere response, and exercise two-support load transfer, bounded drives, persistent friction history, and a moving tree on imported fixed terrain. The nominal position and velocity are compared bit for bit.

The following historical measurements precede the normal-only smoothing, capacity and anchor fixes. Six G1 optimizer forks reused seed 0 at update 750. Each method had the same actor, critic, optimizer, starts and noise. The actor update used 24 worlds, 16 controls and four 5 ms substeps per control with 12 solver iterations. Two supports added 16 signed lanes per world. Each updated actor was scored for 64 controls in hard Steel. Times on Apple M5 include recording, probe setup, collision, PGS, the actor pullback, Adam and synchronization. Each batch’s timing is the median of three warm runs. Ratios are paired within batch.

| Contact derivative | Mean return after update | Median complete update | Paired cost vs analytic |
| --- | ---: | ---: | ---: |
| Analytic, 5 ms response | 1.89905 | 484 ms | 1.00× |
| Signed differences, one submission per substep | 1.88376 | 744 ms | 1.55× |

The starting mean return was 1.88574. Finite differences beat the analytic update on one of six batches. Median probe preparation was 253 ms. Nominal positions and velocities matched a separate hard solver bit for bit at all 384 substeps across the six batches.

## Held-out walking

A separate Steel-only experiment using the predecessor contact derivative trained an analytic-proxy policy and an end-to-end MLP world-model policy from scratch for 5,000 updates on LAFAN1 G1 `walk1_subject1`. Both used 64 collection worlds, 24 actor worlds and 16-control updates. The evaluator used four 5 ms substeps with 12 solver iterations and scored `walk1_subject2`. The table gives mean normalized tracking return on 16 windows of 250 controls and the return on one 13,065-control rollout. Both policies completed all 16 windows in every row.

| Seed | Actor weights | Analytic windows / full | MLP windows / full | Full controls, analytic / MLP |
| ---: | --- | ---: | ---: | ---: |
| 0 | Update 5,000 | .69179 / .57602 | .68637 / .64728 | 11,606 / 13,065 |
| 2 | Update 5,000 | .69910 / .35926 | .71980 / .68921 | 6,668 / 13,065 |
| 0 | Late average | .69547 / .66180 | .70322 / .66637 | 13,065 / 13,065 |
| 2 | Late average | .68792 / .66546 | .70708 / .68112 | 13,065 / 13,065 |

The late average uses equal weights at updates 4,000, 4,250, 4,500, 4,750 and 5,000 with the final normalizers. Averaging recovered completion in both analytic runs. The MLP retained higher averaged tracking scores in both seeds. The runs used the research adapter's quaternion transport. This PR implements that derivative inside the native tape. The checkpoint SHA-256 prefixes below identify the measured actors.

| Seed | Analytic final / average | MLP final / average |
| ---: | --- | --- |
| 0 | `96e728143ede093e` / `90242b40c02879b4` | `62f52118ffe8884f` / `7bff97f46056845b` |
| 2 | `0af38dbfa1bbb62f` / `036a41f7b8081f08` | `29864ac85d753424` / `e2982ec30ee88195` |

## Reproduce

From this checkout, with NumPy, pytest and MLX installed on an Apple silicon Mac, run the following commands.

```sh
swift build -c release --product SteelC -j 1
export STEEL_METAL_LIB="$PWD/.build/release/libSteelC.dylib"
export STEEL_METAL_RESOURCES="$PWD/.build/release"
export PYTHONPATH="$PWD/python"
python -m pytest -q python/tests/test_*proxy.py python/tests/test_general_backward.py python/tests/test_contact_fd.py python/tests/test_contact_branches.py python/tests/test_scene_contact_blocks.py
```

Use `sim.backward_proxy()` for the scene contact pullback. Pass pose tangents directly to the tape. An older G1 adapter that transports quaternion gradients itself must disable its extra correction when paired with this solver.

The shape and anchor tests exercise the public default. The separate FD suite checks signed probe lanes and replacement of their analytic responses. [Scene contacts and anchor history](../python/tests/test_scene_contact_blocks.py) · [Articulation fixtures](../python/tests/test_general_backward.py) · [Contact branch and shape fixtures](../python/tests/test_contact_branches.py) · [Contact finite differences](../python/tests/test_contact_fd.py)
