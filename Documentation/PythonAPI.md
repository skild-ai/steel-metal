# Python API

Build `SteelC` and install `./python` from the repository root. To enable MLX, install the extra with `python -m pip install -e './python[mlx]'`. [Runnable quick start](../README.md#quick-start)

## Choosing the schedule

Use `sm.Sim(model, 1, solve_mode="colored", contact_response="immediate", preset="scene")` to retain an imported scene’s direct loop closures while scheduling independent articulations together. For Python-built models omit `preset="scene"`. Colored immediate uses the compiled solver's collision pipeline, capacities and failure policies. See [solver modes](Modes.md) for response selection and batch behavior.

To reuse the previous substep’s loads for iterative loops and cable closures while leaving contact history off, use

```python
sim = sm.Sim(model, 1, solve_mode="colored", contact_response="immediate",
             closure_warmstart=True, contact_warmstart=False)
```

`closure_warmstart=None` inherits the preset. `False` preserves legacy behavior, including raw closure impulses when contact warm starting is enabled. `True` transports loads across basis and timestep changes. It works with serial and colored immediate, including mixed direct and iterative models. See [which rows are seeded](Modes.md#warm-starting-loops-and-cable-attachments). Older native libraries support the inherited setting only.

## Models and stepping

Build a model with `sm.Model` and `sm.Link`, use a helper such as `sm.free_box()`, or load a robot with `sm.load(path)`. A `Sim` owns a batch of independent copies of the model. `dt` is the substep duration in seconds. `sim.step(n)` holds controls across `n` substeps. With no argument it uses the configured `substeps`. [Asset import](Assets.md) · [Model types](../python/steel_metal/model.py)

| Buffer | Shape | Contents |
| --- | --- | --- |
| `joint_q` | (worlds, coordinates) | Joint positions. A free joint uses position xyz and quaternion xyzw. |
| `joint_qd` | (worlds, DOFs) | Generalized velocities. A free root stores its body COM velocity xyz (m/s), then angular velocity xyz (rad/s), in world axes. |
| `body_position`, `body_rotation` | (worlds, links, 4) | World-space link poses in the frames the links were authored in, as Newton's `body_q`, whatever their inertia tensors. Read the first three position elements and all four quaternion elements. |
| `target_pos`, `target_vel`, `joint_torque` | (worlds, DOFs) | Writable control inputs. Joint targets use DOF layout even when coordinate counts differ. |
| `body_parent_f` | (worlds, links, 6) | With `observables="body_parent_f"`: the wrench each link receives from its parent through its joint in the last substep, Newton's `body_parent_f`. Force xyz [N], then torque xyz [N·m] about the link's center of mass, in world axes. |

Use `sim.joint_names` and `sim.joint("elbow")` for named views. `sim.set_targets({"elbow": 0.3})` sets a position target for an authored drive. Use `sim.step(joint_torque=array)` to apply generalized efforts directly.

### Floating roots and velocity reference points

For a free pelvis, `joint_q` locates the pelvis frame origin. The first three entries of its `joint_qd` slice give the velocity of the **pelvis body's center of mass (COM)**. The whole robot's COM velocity is a separate mass-weighted average over all bodies.

Use the same convention when calling `sim.set_state`. Let `R` rotate body vectors into world axes, `c` be the local COM offset, and `omega` be angular velocity in world axes.

```python
v_com = v_origin + np.cross(omega, R @ c)
v_origin = v_com - np.cross(omega, R @ c)
```

For an upright pelvis with the COM 0.1 m below its origin, angular velocity (0, 2, 0) rad/s and origin velocity (1, 0, 0) m/s give COM velocity (0.8, 0, 0) m/s. When reading a MuJoCo free joint's raw `qvel`, rotate its body-frame angular velocity into world axes before shifting the linear velocity from the origin to the COM.

In Swift, `SteelCPUSolver.worldBodyStates` reports origin velocity. [`CompiledScene.bodyStates`](../Sources/Solver/Compiler/CompiledScene.swift) takes those states and reports COM velocity. Both positions refer to the body origin.

## Buffer lifetime

`.numpy()` and `.mlx()` expose live views. A completed step updates the same memory. Copy any state you want to keep and read the views while the simulation is open. On serial and colored immediate, `step(wait=False)` queues work. Call `sim.synchronize()` before reading borrowed outputs or modifying inputs in place. Evaluate lazy MLX expressions that depend on an observation before advancing again. Colored propagation steps synchronously. [Buffer and simulation API](../python/steel_metal/sim.py)

## Worlds, contacts and failures

- `reset(mask)` restores selected worlds to their reset states. `reset_history(mask)` clears solver history while retaining published coordinates and velocities. For serial rollout branching, `snapshot` and `restore` capture and reinstate state, and `branch(source, targets)` copies one world into other replicas.
- `set_gravity`, `set_body_inertia`, `set_body_mass_properties`, `update_joint_dof` and `update_shape_material` change supported parameters between steps. The optional `world` argument selects a replica. `set_body_inertia` sets principal moments along a link's compiled axes; `set_body_mass_properties` sets the mass, the center of mass and the full inertia tensor in the frame the link was authored in. With `update_mass_matrix_interval` greater than one, an edit refreshes the cached mass factor of the edited worlds at the next step, as does a `branch` or `restore` onto a world whose mass properties differ from the copied ones; the other worlds keep their schedule and step bitwise as without the edit. [Newton parity and edit limits](NewtonFeatureParity.md)
- Request `observables="contact_f"` to read contact forces, `"body_awake"` to read sleeping state or `"body_parent_f"` to read joint reaction wrenches. A tuple requests several. `body_parent_f` is the inverse dynamics of the solved motion less gravity, `body_wrench` (except on kinematic links, as in Newton) and the contact forces on the link's subtree, so drives, limits and joint torques act through the motion. It requires a model without loop closures and either serial or colored immediate, and adds no work unless requested. [Newton feature parity](NewtonFeatureParity.md)
- A world needs more constraint rows than `max_rows_per_world` (default 64) when it has many joints, limits, drives and contacts. The `CapacityError` message reports the largest demand; pass that or more as `max_rows_per_world`.
- The default failure policy raises on a failed step. For serial batches, `on_failure="isolate"` leaves failed worlds flagged in `sim.failed`, and `"reset"` restores them. [Collision](Collision.md)
- For serial batches using the GPU collision pipeline (`contacts="pipeline"`, or `contacts="auto"` when meshes or convex hulls select it), `collision_pair_budget` caps the aggregate manifold and export buffers across all worlds independently of `max_contact_pairs_per_world`. Exceeding it raises `CapacityError`.

## Serial backward tape

The tape records the ordinary serial step. A recorded step runs kernels from a separately compiled library, so its state can differ from an unrecorded step at float32 roundoff; compare the two with a tolerance, not bitwise. For supported immediate constraints it differentiates the final active equations. This includes pinch blocks when enabled in Swift, with the detected groups and active branches fixed. It does not differentiate detector decisions or individual APG iterations. The tape rejects `patchWrenchContacts` and articulated contact torsion. Pose and velocity seeds use tangent-space DOFs per world, so a quaternion rotation takes three seed entries. For a sequence of actions, use one tape per action and `backward_sequence` to propagate gradients through contact history.

After a finite number of solver sweeps a separating contact can still carry a small positive impulse. The position-pass adjoint checks the coupled normal equations with the other impulses held fixed. It releases a normal only if the check converges and the contact is strictly separating at its lower bound. It retains support if a previously loaded, sticking friction patch would reach or exceed its remaining friction bound. When sliding friction applied an impulse in the recorded step, the tape keeps its tangential response even if the normal releases. The check leaves the recorded forward step unchanged.

```python
import numpy as np
import steel_metal as sm

with sm.Sim(sm.free_box(), worlds=1, contacts="pipeline") as sim:
    tape = sim.backward_tape()
    tape.step(1)
    seed = np.zeros((sim.worlds, sim.dofs_per_world), dtype=np.float32)
    seed[:, 2] = 1
    gradients = tape.backward(np.zeros_like(seed), seed)
```

Contact gradients follow the recorded active contact configuration. With MLX endpoint seeds, `MLXRecording(tape).apply(pose_seed, velocity_seed)` runs one GPU adjoint immediately. Use `MLXRecording(tape).backward(pose_seed, velocity_seed)` for a differentiable MLX graph. This materializes the response columns. Changing `tape.implicit_regularization` invalidates those columns for subsequent calls. Rebuild compiled MLX graphs after changing the tape or regularization. [Tape API](../python/steel_metal/backward_tape.py) · [MLX pullback](../python/steel_metal/backward_mlx.py)

For a closed-loop rollout, create one `steel_metal.backward_mlx.EndpointReverseCursor(tapes)` after recording the forward states. Call `cursor.apply(start, count, pose_seed, velocity_seed)` on consecutive intervals from last to first. Add the local loss and policy feedback to the incoming state gradient at each control boundary. The cursor carries warm-impulse and friction-anchor gradients between calls. The result has shape `(count, 5, worlds, dofs)` in chronological order. Close the cursor after the traversal. A `set_body_mass_properties` edit clears the edited worlds' contact warm starts, so tapes recorded before and after it do not form one contiguous rollout: a cursor or `backward_sequence` spanning the edit raises `UnsupportedModelError`. Differentiate each side separately.

For a hard endpoint tape, request residuals with `gradients, residuals = tape.backward(q_seed, qd_seed, return_solver_residuals=True)`. The same keyword works on `BackwardTape.backward_sequence`. Each reported array has shape `(substeps, worlds)` in chronological order. Each entry is the maximum over executed solve passes.

- `normal_m_s`, `tangent_m_s` and `angular_rad_s` measure contact normal, tangential friction and rolling/spin friction equations at the recorded forward solution. They measure the projected impulse correction divided by its row step size, in m/s or rad/s. A channel is zero when the solver executed no rows of that family. Joint, drive and auxiliary patch equations are outside these three channels.
- `roundoff_accepted` marks worlds where the adjoint solve passed only after accounting for float32 cancellation.
- `adjoint_relative` measures the relative L2 residual of the equilibrated active linear system for the supplied loss seed. A zero active seed contributes zero. This measures linear solve accuracy. Agreement with the derivative of the finite forward iteration also depends on forward convergence and contact mode stability. For example, one sweep can retain a substantial dependence on the incoming weld impulse that the equilibrium derivative omits.

Requesting the report selects a diagnostic Metal specialization for that backward call. Both forward stepping and ordinary GPU pullbacks omit the residual reductions and report buffer.

The serial tape reports `implicit_endpoint` through `tape.method`. It requires immediate contact response with sleep disabled. The Python package and native library must both use C ABI 9. Rebuild the library when upgrading. Create the tape with `sim.backward_tape()` or set `implicit_regularization` by keyword. The two inputs to the pullback are the pose tangent and velocity seeds. The C entry point is `steel_backward_create` and a single step uses the same endpoint sequence pullback with count 1.
