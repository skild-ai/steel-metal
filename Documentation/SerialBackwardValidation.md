# Serial backward validation

The native Metal solver identifies each floating root from its joint and DOF layout. Its normalized quaternion step uses the angular velocity supplied to the pose integrator. The velocity output uses its own damping derivative. The same recorded step feeds the native and MLX pullbacks.

A world's articulated mass factor is block diagonal before contact. A contact row can span two blocks and send a gradient to both robots through the payload. Newton rolling uses a two-axis impulse disk. Free-body spin uses a scalar bound proportional to the supporting normal impulse. Articulated patch torsion also differentiates the part of the friction budget spent on tangential impulses.

## Backward support matrix

The table describes gradients with respect to the incoming pose tangent, velocity, drive targets and applied joint torque. **Supported** means the listed direction has a numerical or closed-form test. **Partial** names the approximation or missing direction. **Unsupported** means this implementation does not supply the derivative, even if the forward scene runs. Coverage depends on the contact feature. A box resting on one face and a box tipping onto another edge have different pose derivatives.

| Scene or quantity | Status | What the backward pass computes |
|---|---|---|
| Serial Newton trees with fixed, revolute and prismatic links, and floating roots | **Supported** | One semi-implicit physics step per tape. Articulated mass, gravity, velocity bias, scalar motor and position-stop branches, free-root quaternion integration and post-step root damping. Tested on arms, a quadruped and multiple floating roots. |
| Contacts between moving articulations or sibling links | **Supported on a fixed branch** | Both endpoint Jacobians enter the same solve. Tests include two arms pushing a payload, contact between sibling links of one tree, and two translating bodies in oblique world coordinates. The translating-body test checks incoming position and speed against signed Steel steps for a box contacting a second box, capsule, cylinder, cone, ellipsoid or convex hull. |
| Persistent planar face, floor, wall or incline | **Supported for the tested directions** | Normal relative speed, penetration bias and reaction on a stable feature. A centered sphere on an inclined box checks that rotating the sphere leaves its normal reaction unchanged. Non-spherical witnesses use the captured material lever. |
| Surface friction, rolling and spin | **Supported on the selected branch** | Stick, slide, transverse sliding response and normal-to-friction coupling. Two moving boxes test tangential momentum transfer in stick and slip. Other fixtures cover both rolling directions, free spin and articulated torsion with a positive remaining budget. Near a stick/slip transition, the finite response depends on perturbation size. |
| Persistent friction anchors | **Partial** | For a retained, sticking Newton anchor, the tangent target differentiates relative displacement at fixed previous history. A fresh anchor has zero position stiffness. Anchor selection, resampling, normal transport and the previous step’s stored state have no adjoint. |
| Multiple contact points and softened normals | **Partial** | The tape uses the forward row budget, including cases with more accepted rows than DOFs. Ordinary position-pass normals use Steel’s regularization and hard-target flag. A positive `contact_response_time` softens each normal. Multiple loaded witnesses on one patch can therefore increase its effective stiffness. Tangential and angular rows keep their own laws. |
| Curved surfaces, edges, corners and mixed-radius compounds | **Partial for emitted rows** | Velocity projection can use emitted rows. Pose derivatives hold the normal, tangent frame and feature identity fixed. Changes of closest point, rolling directions on curved surfaces, depth-dependent midpoint shifts and feature switches have no full geometry derivative. |
| Detector misses, impact and optional solver passes | **Unsupported by the analytic row solve** | Absent or unloaded rows contribute zero. Restitution, a separate velocity pass, exhausted patch-budget reprojection, adhesion, closure constraints and configuration-dependent changes in the regularizer have no complete pullback. The row solve differentiates a converged branch. A short PGS run can produce a different slope. |
| Per-site impulse losses and interval probes | **Partial** | The hard link load is apportioned to the caller’s sites. The incoming-velocity and gap sensitivities use the local sphere/plane or sphere/axis-aligned-box proxy. Differentiating the exact impulse distribution of a coupled stack is unsupported. The interval proxy can supply a near-miss signal inside its band. |
| Contact-only signed finite differences | **Supported in a restricted mode** | One moving tree of up to 64 DOFs against stationary terrain. Each of one or two links has eight signed lanes for vertical displacement and incident world x/y/z speed. The MLX replacement requires two equally sampled links on a horizontal plane. Multiple samples on a link use the mean point Jacobian, so heel/toe and other off-center rotations are approximate. Perturbations across a detector switch give a width-dependent secant. |
| Triangle meshes and sampled heightfields | **Unsupported as terrain geometry in this revision** | The Python collision path supports terrain represented as convex pieces. Derivatives of mesh vertices, triangle feature selection and height samples are unavailable. |
| Other joints, solvers and gradient inputs | **Unsupported by the detailed analytic mode** | Ball/D6 joint dynamics, prescribed motion, passive springs and dry joint friction, independent speed caps, and the isolated anisotropic free-body gyroscopic solve. No gradients with respect to scene geometry, mass, friction coefficients or timestep. Colored and CPU solvers have no recording API here. |

`contact_geometry=True` enables the free-motion and solved-row paths. The native and MLX pullbacks cover all supported trees in a replica. The optional `MLXRecording.grouped_root()` view exposes just the quaternion of the first moving articulation when its root is free.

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
python -m pytest -q python/tests/test_*proxy.py python/tests/test_general_backward.py python/tests/test_contact_fd.py python/tests/test_contact_branches.py
```

Use `sim.backward_proxy(contact_geometry=True)` for the analytic one-substep path with active contacts. Pass pose tangents directly to the tape. An older G1 adapter that transports quaternion gradients itself must disable its extra correction when paired with this solver.

The contact derivative is local to a fixed witness and stick/slip branch. The joint reprojection when a multi-contact torsion budget is exhausted, moving contact normals, and the isolated anisotropic rigid-body gyroscopic solve remain outside this coverage. The fixtures validate local derivatives independently of policy training. [Articulation fixtures](../python/tests/test_general_backward.py) · [Contact branch and shape fixtures](../python/tests/test_contact_branches.py) · [Contact finite differences](../python/tests/test_contact_fd.py)
