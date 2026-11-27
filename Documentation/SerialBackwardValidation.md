# Serial backward validation

The native Metal solver identifies each floating root from its joint and DOF layout. Its normalized quaternion step uses the angular velocity supplied to the pose integrator. The velocity output uses its own damping derivative. The same recorded step feeds the native and MLX pullbacks.

A world's articulated mass factor is block diagonal before contact. A contact row can span two blocks and send a gradient to both robots through the payload. Newton rolling uses a two-axis impulse disk. Free-body spin uses a scalar bound proportional to the supporting normal impulse. Articulated patch torsion also differentiates the part of the friction budget spent on tangential impulses.

Real-task policy validation is pending. The outstanding comparison is held-out tracking and episode completion for the proxy and the end-to-end learned world model under a matched training budget.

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

## Reproduce

From this checkout, with NumPy, pytest and MLX installed on an Apple silicon Mac, run the following commands.

```sh
swift build -c release --product SteelC -j 1
export STEEL_METAL_LIB="$PWD/.build/release/libSteelC.dylib"
export STEEL_METAL_RESOURCES="$PWD/.build/release"
export PYTHONPATH="$PWD/python"
python -m pytest -q python/tests/test_*proxy.py python/tests/test_general_backward.py
```

Use `sim.backward_proxy(contact_geometry=True)` for the analytic one-substep path with active contacts. Pass pose tangents directly to the tape. An older G1 adapter that transports quaternion gradients itself must disable its extra correction when paired with this solver.

The contact derivative is local to a fixed witness and stick/slip branch. The joint reprojection when a multi-contact torsion budget is exhausted, moving contact normals, and the isolated anisotropic rigid-body gyroscopic solve remain outside this coverage. The fixtures validate local derivatives independently of policy training.
