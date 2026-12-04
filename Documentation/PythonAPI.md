# Python API

Build `SteelC` and install `./python` from the repository root. To enable MLX, install the extra with `python -m pip install -e './python[mlx]'`. [Runnable quick start](../README.md#quick-start)

## Models and stepping

Build a model with `sm.Model` and `sm.Link`, use a helper such as `sm.free_box()`, or load a robot with `sm.load(path)`. A `Sim` owns a batch of independent copies of the model. `dt` is the substep duration in seconds. `sim.step(n)` holds controls across `n` substeps. With no argument it uses the configured `substeps`. [Asset import](Assets.md) · [Model types](../python/steel_metal/model.py)

| Buffer | Shape | Contents |
| --- | --- | --- |
| `joint_q` | (worlds, coordinates) | Joint positions. A free joint uses position xyz and quaternion xyzw. |
| `joint_qd` | (worlds, DOFs) | Generalized velocities. A free joint has six DOFs. |
| `body_position`, `body_rotation` | (worlds, links, 4) | World-space body poses. Read the first three position elements and all four quaternion elements. |
| `target_pos`, `target_vel`, `joint_torque` | (worlds, DOFs) | Writable control inputs. Joint targets use DOF layout even when coordinate counts differ. |

Use `sim.joint_names` and `sim.joint("elbow")` for named views. `sim.set_targets({"elbow": 0.3})` sets a position target for an authored drive. Use `sim.step(joint_torque=array)` to apply generalized efforts directly.

## Buffer lifetime

`.numpy()` and `.mlx()` expose live views. A completed step updates the same memory. Copy any state you want to keep and read the views while the simulation is open. On serial, `step(wait=False)` queues work. Call `sim.synchronize()` before reading borrowed outputs or modifying inputs in place. Evaluate lazy MLX expressions that depend on an observation before advancing again. Colored stepping is synchronous. [Buffer and simulation API](../python/steel_metal/sim.py)

## Worlds, contacts and failures

- `reset(mask)` restores selected worlds to their reset states. `reset_history(mask)` clears solver history while retaining published coordinates and velocities. For serial rollout branching, `snapshot` and `restore` capture and reinstate state, and `branch(source, targets)` copies one world into other replicas.
- `set_gravity`, `set_body_inertia`, `update_joint_dof` and `update_shape_material` change supported parameters between steps. The optional `world` argument selects a replica. [Newton parity and edit limits](NewtonFeatureParity.md)
- Request `observables="contact_f"` to read contact forces or `"body_awake"` to read sleeping state. The default failure policy raises on a failed step. For serial batches, `on_failure="isolate"` leaves failed worlds flagged in `sim.failed`, and `"reset"` restores them. [Collision](Collision.md)
- For serial batches using the GPU collision pipeline (`contacts="pipeline"`, or `contacts="auto"` when meshes or convex hulls select it), `collision_pair_budget` caps the aggregate manifold and export buffers across all worlds independently of `max_contact_pairs_per_world`. Exceeding it raises `CapacityError`.

## Serial backward tape

The tape records the hard forward step and computes an approximate derivative of the supported dynamics and contacts. Pose and velocity seeds use tangent-space DOFs per world, so a quaternion rotation takes three seed entries. For a sequence of actions, use one tape per action and `backward_sequence` to propagate gradients through contact history.

```python
import numpy as np
import steel_metal as sm

with sm.Sim(sm.free_box(), worlds=1, preset="newton", contacts="pipeline") as sim:
    tape = sim.backward_tape()
    tape.step(1)
    seed = np.zeros((sim.worlds, sim.dofs_per_world), dtype=np.float32)
    seed[:, 2] = 1
    gradients = tape.backward(np.zeros_like(seed), seed)
```

The native and MLX tapes include the analytic midpoint rotation of an isolated free body with asymmetric inertia, including rotated joint frames, COM offset and angular drag. Passive scalar and ball-joint spring, damping and constant dry-friction terms are differentiated on the active branch. For a quaternion, supply the pose seed in the three-dimensional left tangent frame.

Under the default preset, the native and MLX tapes differentiate adaptive kinetic drift for unconstrained fixed-base and floating-base articulated trees. The forward integrator carries its proposed internal step size into the next physics step. A multi-step tape differentiates each adaptive solve with its entering proposal held fixed, so the gradient omits the dependence of later proposals on earlier states and controls. Independent isolated rigid bodies can share the same world with those trees. For linked trees with joint limits and motor rows, the immediate solver also differentiates the executed constraint iterations. Native backward transposes the supplied seed directly. MLX borrows the recorded state and control Jacobian for repeated graph evaluations. The immediate tape also records linked contact and closure rows, including the selected convex portal witnesses and the current motion of matched friction anchors. With zero probes it uses the hard solver's own contact stream. One-step gradients are conditional on the entering warm state and the selected collision and projection branches. For linked contact sequences the endpoint pullback carries the position and terminal impulse gradients between physics steps. It differentiates timestep scaling, changes of tangent basis at fixed geometry, and projection onto both the point and patch friction disks. For consecutive solved anchors it also carries cotangents through both matched material samples, the creating body frames and the stored tangential displacement. Friction anchors that persist across a step without an allocated tangent row and changes to the warm impulse basis with moving geometry still have incomplete derivatives. An MLX sequence retains a linear map for graphs, including compiled calls. Use `matrix_free=True` for an eager device-resident VJP with one reverse sweep per physics step.

For fixed and prismatic joint trees with bilateral rows, both tapes differentiate the executed position and terminal constraint iterations, including weld and mimic force transfer and the closure impulses carried between steps. Other row combinations use the regularized contact model. For pipeline sphere pairs, both tapes differentiate the rotating normal and surface witnesses on the active contact, including when both centers move. Impact timing, other changing contact features and normals, and friction history still have incomplete derivatives. Inspect `tape.contact_solve_diagnostics` for per-world residuals and damping. [Tape API](../python/steel_metal/backward_tape.py) · [MLX pullback](../python/steel_metal/backward_mlx.py)
