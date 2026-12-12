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
| `body_parent_f` | (worlds, links, 6) | With `observables="body_parent_f"`: the wrench each link receives from its parent through its joint in the last substep, Newton's `body_parent_f`. Force xyz [N], then torque xyz [N·m] about the link's center of mass, in world axes. |

Use `sim.joint_names` and `sim.joint("elbow")` for named views. `sim.set_targets({"elbow": 0.3})` sets a position target for an authored drive. Use `sim.step(joint_torque=array)` to apply generalized efforts directly.

## Buffer lifetime

`.numpy()` and `.mlx()` expose live views. A completed step updates the same memory. Copy any state you want to keep and read the views while the simulation is open. On serial, `step(wait=False)` queues work. Call `sim.synchronize()` before reading borrowed outputs or modifying inputs in place. Evaluate lazy MLX expressions that depend on an observation before advancing again. Colored stepping is synchronous. [Buffer and simulation API](../python/steel_metal/sim.py)

## Worlds, contacts and failures

- `reset(mask)` restores selected worlds to their reset states. `reset_history(mask)` clears solver history while retaining published coordinates and velocities. For serial rollout branching, `snapshot` and `restore` capture and reinstate state, and `branch(source, targets)` copies one world into other replicas.
- `set_gravity`, `set_body_inertia`, `update_joint_dof` and `update_shape_material` change supported parameters between steps. The optional `world` argument selects a replica. [Newton parity and edit limits](NewtonFeatureParity.md)
- Request `observables="contact_f"` to read contact forces, `"body_awake"` to read sleeping state or `"body_parent_f"` to read joint reaction wrenches. A tuple requests several. `body_parent_f` is the inverse dynamics of the solved motion less gravity, `body_wrench` (except on kinematic links, as in Newton) and the contact forces on the link's subtree, so drives, limits and joint torques act through the motion. It requires the serial solver and a model without loop closures, and adds no work unless requested. [Newton feature parity](NewtonFeatureParity.md)
- A world needs more constraint rows than `max_rows_per_world` (default 64) when it has many joints, limits, drives and contacts. Exceeding it raises `RowCapacityError` (a subclass of `CapacityError`) whose message and `largest_demand` attribute report the required row count; pass that or more as `max_rows_per_world`.
- The default failure policy raises on a failed step. For serial batches, `on_failure="isolate"` leaves failed worlds flagged in `sim.failed`, and `"reset"` restores them. [Collision](Collision.md)
- For serial batches using the GPU collision pipeline (`contacts="pipeline"`, or `contacts="auto"` when meshes or convex hulls select it), `collision_pair_budget` caps the aggregate manifold and export buffers across all worlds independently of `max_contact_pairs_per_world`. Exceeding it raises `CapacityError`.

## Serial backward tape

The tape records the hard forward step and computes an approximate derivative of the supported dynamics and contacts. Pose and velocity seeds use tangent-space DOFs per world, so a quaternion rotation takes three seed entries. For a sequence of actions, use one tape per action and `backward_sequence` to propagate gradients through contact history.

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

Contact feature switches, changing normals, impacts and closure or mimic sensitivities have incomplete derivatives. Inspect `tape.contact_solve_diagnostics` for per-world residuals and damping. [Tape API](../python/steel_metal/backward_tape.py) · [MLX pullback](../python/steel_metal/backward_mlx.py)
