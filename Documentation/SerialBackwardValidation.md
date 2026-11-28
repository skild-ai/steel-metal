# Serial backward validation

The native Metal solver identifies each floating root from its joint and DOF layout. Its normalized quaternion step uses the angular velocity supplied to the pose integrator. The velocity output uses its own damping derivative. The same recorded step feeds the native and MLX pullbacks.

A world's articulated mass factor is block diagonal before contact. A contact row can span two blocks and send a gradient to both robots through the payload. Newton rolling uses a two-axis impulse disk. Free-body spin uses a scalar bound proportional to the supporting normal impulse. Articulated patch torsion also differentiates the part of the friction budget spent on tangential impulses.

## G1 contact audit

The pinned G1 scene builder retained 13 colliders, including eight sole spheres and the ground. The imported contact dimension defaults to three on every collider. The largest authored minimum torsional patch radius was zero.

Starting from the imported scene pose, 96 substeps at 5 ms on the serial Metal solver with GPU collision detection emitted 48 normal rows and 96 tangential friction rows. Six substeps had contact rows. Eight normal and 16 tangential impulses exceeded 1e-7 N·s in magnitude. The solver emitted **zero rolling, free-spin, or articulated torsion rows**. Steel's CPU solver independently returned the same counts.

## Numerical checks

The 40-test backward suite passed on the Metal device. The errors below are the largest absolute differences between a one-step pullback and centered perturbations of the corresponding forward Steel step within each fixture. Units depend on the input and output. The two-arm fixture uses planar chains with seven revolute joints each. The box uses isotropic inertia.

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

## Contact finite differences

The GPU unit tests compare scratch lanes to independently perturbed hard Steel worlds. They sweep the default detector and touchdown at two perturbation widths, check the closed-form sticking and sliding sphere response, and exercise two-support load transfer, bounded drives, persistent friction history, and a moving tree on imported fixed terrain. The nominal position and velocity are compared bit for bit.

Six G1 optimizer forks reused seed 0 at update 750. Each method had the same actor, critic, optimizer, starts and noise. The actor update used 24 worlds, 16 controls and four 5 ms substeps per control with 12 solver iterations. Two supports added 16 signed lanes per world. Each updated actor was scored for 64 controls in hard Steel. Times on Apple M5 include recording, probe setup, collision, PGS, the actor pullback, Adam and synchronization. Each batch’s timing is the median of three warm runs. Ratios are paired within batch.

| Contact derivative | Mean return after update | Median complete update | Paired cost vs analytic |
| --- | ---: | ---: | ---: |
| Analytic, 5 ms response | 1.89905 | 484 ms | 1.00× |
| Signed differences, one submission per substep | 1.88376 | 744 ms | 1.55× |
| Signed differences, four substeps per submission | 1.88376 | 717 ms | 1.50× |
| Four substeps with shared drive responses | 1.88376 | 725 ms | 1.49× |

The starting mean return was 1.88574. All three finite-difference variants beat the analytic update on one batch. Grouping reduced median probe preparation from 253 to 224 ms, and sharing brought it to 221 ms. The nominal positions and velocities matched a separate hard solver bit for bit at all 384 substeps across the six batches. An earlier run with the predecessor training adapter measured a 1.64× finite-difference cost. Grouping and sharing each reproduced the reference finite-difference actor weights and individual held-out returns exactly. Across 30 additional held controls, all 806,400 grouped column values matched separate substeps and an independent float32 reduction bit for bit. Sharing saved 1.4% of scratch GPU time on the median paired batch and had little effect on complete update time in this run.

## Held-out walking

A separate Steel-only experiment trained an analytic-proxy policy and an end-to-end MLP world-model policy from scratch for 5,000 updates on LAFAN1 G1 `walk1_subject1`. Both used 64 collection worlds, 24 actor worlds and 16-control updates. The evaluator used four 5 ms substeps with 12 solver iterations and scored `walk1_subject2`. The table gives mean normalized tracking return on 16 windows of 250 controls and the return on one 13,065-control rollout. Both policies completed all 16 windows in every row.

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
python -m pytest -q python/tests/test_*proxy.py python/tests/test_general_backward.py python/tests/test_contact_fd.py
```

Use `sim.backward_proxy(contact_geometry=True)` for the analytic one-substep path with active contacts. Pass pose tangents directly to the tape. An older G1 adapter that transports quaternion gradients itself must disable its extra correction when paired with this solver.

The contact derivative is local to a fixed witness and stick/slip branch. The joint reprojection when a multi-contact torsion budget is exhausted, moving contact normals, and the isolated anisotropic rigid-body gyroscopic solve remain outside this coverage. The fixtures validate local derivatives independently of policy training.
