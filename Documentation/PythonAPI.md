# Python API

`sim.imported_equality_count` and `sim.set_imported_equality_enabled(row, enabled)` expose the original MuJoCo equality records from an MJCF or Newton scene. Enabling a row without a matching Newton constraint raises an error. Use `update_mimic` or `update_loop_closure` to change the constraint that applies forces.

Python is the front door to steel-metal. Experiments are written in Python, and learning code
uses Python MLX (`mlx.core`). The simulator core (Swift and Metal) does not depend on MLX. The two
share memory: state, observation and action arrays are the solver's own shared-storage Metal
buffers, which MLX and numpy read and write without copying.

```
your experiment (Python, mlx.core, numpy, a planner, a viewer)
        |  steel_metal: Model, Sim, Buffer, Snapshot   python/steel_metal (pure Python, ctypes)
        |  C ABI: steel.h (ABI version 6)              Sources/SteelC (Swift, @_cdecl)
        v
SteelResidentSolver on Metal                            Sources/SteelMetal
  + RigidContactGPUProducer (collision pipeline)       Sources/SteelCollision
```

The package is pure Python. DLPack capsules are built with ctypes, so no compiled extension is
needed. Build and test commands are in [python/README.md](../python/README.md).

## Contact identity and reduction

Set `speculative_contact_gap_max` to a nonnegative distance in metres to enable Newton's predictive contact test. A pair within its authored shape gaps remains present. A more distant witness must close within the detection interval at the current linear and angular velocities, with its distance bounded by the cap. Zero retains contacts within the authored gaps. Omitting the option preserves the native detection policy.

Both Metal modes accept `contact_matching="latest"` or `"sticky"`. Latest matches new witnesses to the nearest previous witness on the same authored shape pair. Sticky also restores the previous local witnesses and normal for touching contacts within both thresholds. Set `contact_matching_pos_threshold` (default 0.0005 m), `contact_matching_normal_dot_threshold` (default 0.995), and `contact_matching_body_frame=True` to include body-local motion in the distance test. Matching is disabled by default.

After `sim.step()`, `sim.contact_matches` returns structured arrays named `current`, `new`, and `broken`. Each current row includes the world, shape IDs, feature, and index in the previous detection. A previous index of −1 means the pair is new. A value of −2 means the pair existed but the witness moved beyond a threshold or another witness claimed the match. World resets clear the selected worlds' history.

`reduce_heightfield_contacts` controls terrain shape-pair reduction. `body_pair_reduction=True` separately reduces ordinary compound contacts with equal materials, using the spatial cell width in `body_pair_cell_size`. Sticky matching requires body-pair reduction to be disabled.

## Status

You build a model of revolute, prismatic, ball, fixed and free-root links with names and
collision shapes (spheres, boxes, capsules, tori and convex hulls, several per link with local
poses, per-shape material and collision group, shape-pair filters) and an optional ground plane,
create a batched sim with a Newton solve configuration, and step it on Metal. Joints and links are
addressed by name (`sim.joint("elbow").target_pos[:] = 0.3`). Joint positions and velocities and the link poses are the
solver's own memory, shared with numpy and MLX without copying; drive targets and joint torques
are written the same way. Around the step there is everything an external controller needs,
learned or not: immediate masked reset, per-world reset states, state writes of chosen worlds
from the host or the GPU, branching one world's complete state into many, snapshots that replay
bitwise, per-world failure handling, pipelined submission and per-world model parameters.
Contacts come from the solver's built-in analytic narrow phase when the model fits it, and from
SteelCollision's Metal producer inside the resident loop otherwise (see [Collision](#collision)).
URDF, MJCF and USDA files load with `sm.load` (see
[Loading robot descriptions](#loading-robot-descriptions)).

## Usage in one screen

```python
import numpy as np, mlx.core as mx
import steel_metal as sm

model = sm.quadruped()                             # or sm.Model(ground=sm.Ground()).add_articulation([...])
sim = sm.Sim(model, worlds=4096, dt=1/240, substeps=4, on_failure="reset")

q, qd = sim.joint_q.mlx(), sim.joint_qd.mlx()      # MLX arrays over the solver's own memory
for t in range(1000):
    action = policy(mx.concatenate([q, qd], axis=1))   # reads simulator memory directly
    sim.step(target_pos=action)                    # 4 substeps; the action goes in without a host copy
    done = episode_done(q, qd)                     # [4096] bool
    sim.reset(done)                                # those worlds are back at their reset state on return
```

## Model

| Name | Meaning |
| --- | --- |
| `Pose(position=(x,y,z), rotation=(x,y,z,w))` | A rigid transform. |
| `Link(joint, parent, parent_anchor, child_anchor, axis, mass, inertia, com, gravity_scale, armature, stiffness, damping, passive_stiffness, passive_damping, effort_limit, limits, velocity_limit, shape=None, friction=0.8, restitution=0.0)` | One body and the joint that attaches it to `parent` (a link index, or -1 for the world). `joint` is `revolute`, `prismatic`, `ball`, `fixed`, or `free` (roots only). `stiffness` and `damping` are the implicit PD drive gains. `shape` is its collision shape. |
| `Sphere(radius)`, `Box(half_extents)`, `Capsule(radius, half_length)` | Collision shapes; a capsule runs along local z and `half_length` excludes the caps. As `Link.shape` they are centred on the body frame. A link never collides with its parent. |
| `Torus(major_radius, minor_radius)`, `ConvexHull(vertices)` | A torus about local z; the convex hull of four or more points. Collision pipeline only. A torus never pairs with a hull (no support map): filter such pairs. |
| `Collider(shape, pose=Pose(), friction=None, restitution=None, group=0)` | A shape placed by `pose` in the link's body frame. Material defaults to the link's. `group` 0 collides with everything; nonzero groups collide only with the same group. |
| `Link(..., name="", joint_name="", colliders=())` | Names of the body and of its joint (unique when set), and more collision shapes. A link's shapes are `shape` (if any) then `colliders`, in that order. |
| `Model.filter((link, k), (link, k))` | Two shapes never collide; `link` is a name or model-wide index, `k` indexes that link's shapes. `Model.links`, `link_index(name)`, `link_count`, `dof_count`. |
| `Ground(friction=0.8, restitution=0.0)` | The analytic plane z = 0 of every world. |
| `Model(articulations, gravity, ground=None)` / `Model.add_articulation(links)` | What one world contains. A sim replicates it into every world. Links are listed parents first. |
| `pendulum_chain(links, length, mass, stiffness=0, damping=0, axis)` | An N-link chain hanging from the origin; starts horizontal (q = 0) and swings under gravity. No collision. |
| `free_box(half_extents=(0.1,)*3, mass=1, height=0.5, friction=0.8, ground=Ground())` | A box on a free joint above a ground plane. q: position, quaternion (7); qd: linear, angular (6). |
| `quadruped(stiffness=80, damping=2, height=0.47, ground=Ground(friction=1))` | A box torso on a free joint with four PD-driven legs (hip and knee about y, capsule links) on a ground plane. 15 coordinates, 14 DOFs. |
| `pushing_arm(stiffness=300, damping=30, box_position=(0.55, 0.25))` | Named joints `shoulder`, `elbow` (revolute about z, driven) and `box` (free); links `upper_arm`, `forearm` (capsules and a paddle as posed colliders) and `box`. Runs on the collision pipeline. |

Every model is checked before it reaches the solver: topology, finiteness, quaternions, axes,
limits, shape sizes, friction and restitution. A bad model raises `InvalidArgumentError` and
does not crash the process.

## Sim

```python
sim = sm.Sim(model, worlds, *, dt=1/240, substeps=1, iterations=12, velocity_iterations=0,
             contact_response="immediate", preset="default",
             on_failure="raise", max_rows_per_world=64, max_contact_pairs_per_world=16,
             world_parameters=None, contacts="auto", solve_mode="serial")
```

`contacts`: `"auto"` (built-in narrow phase when every link has at most one centred sphere, box or
capsule, no groups and no filters; the collision pipeline otherwise), `"built-in"` (a model
beyond it raises `UnsupportedModelError` naming the shape) or `"pipeline"`. `sim.contact_pipeline`
says which one runs (`"built-in"` or `"pipeline"`); `max_contact_pairs_per_world` bounds the
pipeline's pairs per world (see [Failures](#failures)).

Creating a sim compiles Metal shaders. The first sim of a configuration on a machine takes
seconds; Metal's shader cache makes later processes fast, and compiled libraries are cached per
process, so a second sim of the same configuration takes about 20 ms.

| Attribute | Shape / type | Direction |
| --- | --- | --- |
| `joint_q` | `[worlds, coords_per_world]` float32 | output: joint coordinates (a free root is 7 values, a ball joint 4) |
| `joint_qd` | `[worlds, dofs_per_world]` float32 | output: joint velocities |
| `body_position` | `[worlds, links_per_world, 4]` float32 | output: each link's body origin in the world frame (x, y, z, 0) |
| `body_rotation` | `[worlds, links_per_world, 4]` float32 | output: each link's orientation, a unit quaternion (x, y, z, w) |
| `target_pos` | `[worlds, dofs_per_world]` float32 | input: drive position targets |
| `target_vel` | `[worlds, dofs_per_world]` float32 | input: drive velocity targets |
| `joint_torque` | `[worlds, dofs_per_world]` float32 | input: joint forces and torques |
| `failed`, `last_step_failures` | `[worlds]` bool | see [Failures](#failures) |
| `worlds`, `coords_per_world`, `dofs_per_world`, `links_per_world`, `dt`, `substeps` | int / float | |
| `time`, `substep_count` | float / int | since creation or the last full `set_state` |
| `model`, `world_parameters` | | what the sim was built from |
| `links`, `link_names`, `joint_names`, `shapes_per_world`, `contact_pipeline` | | layout and names, see [Joints by name](#joints-by-name) |

The seven `Buffer` objects expose stable Metal shared memory. Serial exposes its
resident state and controls directly. Colored maps controls and publishes its
packed results into the shared buffers at each synchronous step. Both modes
publish body poses in model order with the same float4 layout after state
changes. The renderer reads that layout to draw a live `Sim` (Documentation/Viewer.md).
A `Buffer` exposes its memory in three ways: `numpy()` returns an ndarray view (read-only for
outputs), `mlx()` returns an `mlx.core` array, and `__dlpack__` serves any DLPack consumer on
the Metal device, or on the CPU when `dl_device=(1, 0)` is requested.

### Stepping

`sim.step(substeps=None, *, wait=True, **inputs)` advances every world by `substeps` solver
substeps of `dt` (the sim's default if you pass none). Inputs are held constant across those
substeps, which is how decimation works. Everything runs as one GPU command buffer. Keyword
inputs (`target_pos=`, `target_vel=`, `joint_torque=`) are applied first, and
`sim.set_inputs(**inputs)` does the same thing without stepping:

- A numpy-compatible value is copied into the input buffer with one host memcpy. Scalars and
  broadcastable shapes are accepted.
- In serial mode an MLX array (float32, shape `[worlds, dofs]`) is evaluated, and its MTLBuffer is *bound* to
  the next step. That step copies it on the GPU, inside its own command buffer, into the
  solver's control buffer. Nothing goes through the CPU. A non-contiguous array is made
  contiguous first.
- Writing into `sim.joint_torque.numpy()` directly also works. Inputs persist until you change
  them.

With `wait=True` (the default) the call blocks until the GPU is done. **Pipelined submission:**
`wait=False` commits the step and returns at once; at most two steps are queued, a third waits
for the oldest. `sim.synchronize()` waits and raises the queued steps' failures as `step` would;
every other `Sim` call synchronizes first. Until then the GPU owns the sim's memory: do not read
outputs (numpy or MLX views) or write inputs in place, because queued steps read the inputs when
they execute. Pass per-step inputs as MLX arrays, which are copied inside each step; a numpy
input synchronizes first. Open-loop rollouts with precomputed actions are where this pays:
`bench.py` (3-link chain, 4 substeps) measures 1.74x the throughput of blocking steps at 1,024
worlds, 1.32x at 4,096 and 1.07x at 16,384, where the GPU work dominates (see python/README.md).

### Joints by name

Every link carries the joint that attaches it, so a joint and its link share one index (the
model-wide link order). Names come from `Link(name=..., joint_name=...)` (or, later, from a loaded
file); a lookup accepts either name, or an index.

| Call | Result |
| --- | --- |
| `sim.joint(name)` | a `Joint` with zero-copy numpy views: `q` [worlds, coords], `qd` [worlds, dofs] (read-only), `target_pos`, `target_vel`, `joint_torque` [worlds, dofs] (writable: `elbow.target_pos[:] = 0.3`) |
| `sim.set_targets({"shoulder": 0.4, "elbow": per_world}, velocity=False, worlds=None)` | write drive targets by name; a value broadcasts to [rows, dofs], and a 1-D array is one value per world for a one-dof joint |
| `sim.joint_index(name)` / `sim.link_index(name)` | the model-wide index (row of `body_position[w]`) |
| `sim.dof_slice(name)`, `sim.coord_slice(name)` | the columns of `joint_qd` / inputs, and of `joint_q` |
| `sim.links` | a `LinkLayout` per link: `index, name, joint_name, joint, parent, articulation, coords, dofs, shape_count, driven, limits, effort_limit` |

The layout comes from the library (`steel_sim_get_link_info`), so it is right for loaded models
too. An unknown name raises `KeyError` listing the known ones.

#### An arm pushing a box

`python/examples/push_box.py` (tested by `tests/test_controllers.py`): a two-joint arm follows
keyframes and sweeps a box across the ground. The whole controller is the keyframe table and two
named targets per step:

```python
import numpy as np
import steel_metal as sm

KEYFRAMES = np.array([[0.0, 1.3, 0.0],    # time, shoulder, elbow
                      [0.5, 1.3, 0.0],
                      [2.5, -0.4, 0.2],
                      [3.0, -0.4, 0.2]])

sim = sm.Sim(sm.pushing_arm(), worlds=1, dt=1 / 240, substeps=4)   # posed colliders: collision pipeline
q = sim.joint_q.numpy().copy()
q[:, sim.coord_slice("shoulder")] = 1.3                            # start clear of the box
sim.set_state(q)

def control():
    t = sim.time
    sim.set_targets({"shoulder": np.interp(t, KEYFRAMES[:, 0], KEYFRAMES[:, 1]),
                     "elbow": np.interp(t, KEYFRAMES[:, 0], KEYFRAMES[:, 2])})
    sim.step()
    return t < 3.0

while control():
    pass
print(sim.joint("box").q[0, :3])   # the box moved from y = 0.25 to about y = -0.33
# from steel_metal import viewer; viewer.show(sim, control)   # the same loop, watched
```

### Reset and state control

These follow Newton's reset contract (Conformance/RESET.md). None of them advances physics; all
of them leave the other worlds bitwise untouched and refresh the body poses.

| Call | What it does |
| --- | --- |
| `sim.reset(mask=None)` | Put the masked worlds (bool or 0/1, numpy or MLX, length `worlds`; None = all) back to their reset state *now*: q and qd from their reset templates, all solver history cleared, failures dropped. Controls are not touched; time keeps counting. |
| `sim.reset_history(mask=None)` | Newton's `SolverSteel.reset(state, world_mask)`: clear the solver history of the masked worlds (warm starts, friction anchors, staged contacts, row impulses, closure fracture, integrator step control) and leave their state alone. |
| `sim.set_state(joint_q, joint_qd=None, *, worlds=...)` | Write the state of chosen worlds: rows are `[len(worlds), n]` or broadcast to it; `joint_qd=None` means zero velocity. numpy values come from the host; MLX arrays are copied on the GPU. Rows are validated (finite, unit quaternions) before anything is written, and the written worlds' history and failures are cleared: Newton's write of joint_q/joint_qd, `eval_fk` and `reset(world_mask)` in one call. |
| `sim.set_state(joint_q, joint_qd=None)` | Without `worlds`: a full re-initialization. Every world gets the state, which also becomes every world's reset template; all history, failures, time and substep_count are cleared. |
| `sim.set_reset_state(joint_q, joint_qd=None, *, worlds=None)` | Set the reset templates of chosen worlds (per-world initial conditions, for example randomized). The live state is not touched. |

`worlds` is a sequence or array of indices, or a bool mask of length `worlds`. Indices must be in
range and appear once. A rejected call raises `InvalidArgumentError` and changes nothing.

### Branching and snapshots

| Call | What it does |
| --- | --- |
| `sim.branch(source, targets)` | Copy the complete state of world `source` to `targets` on the GPU: q, qd and all solver history (warm-start impulses, friction anchors with their step stamps, staged contacts, row impulses, closure fracture, kinetic integrator step control, mass factor). Under identical controls the targets then step bitwise as the source does, and the source's own trajectory is unchanged. A target equal to the source is ignored; controls and reset templates are not copied; a failed source makes its targets failed. |
| `snap = sim.snapshot(worlds=None)` | Capture that complete state of chosen worlds into GPU memory (a `Snapshot`, freed with the object). |
| `sim.restore(snap, worlds=None)` | Write it back: the snapshot's i-th world into `worlds[i]` (default: where it came from). A one-world snapshot may be restored into any number of worlds. Step stamps in the history are shifted by the steps taken since the capture, so a restored world replays bitwise what followed the snapshot. Time keeps counting. |

Why history matters: restoring q and qd alone (`set_state`) clears the history, and the next
steps differ (friction anchors and warm starts are gone). The tests check both: branched and
restored worlds replay bitwise, a state-only copy does not. Bitwise replay holds on one machine
and build (see [Determinism](#determinism-and-seeds)); with
`massMatrixInterval > 1` (not exposed in Python) a restore whose step shift is not a multiple of
the interval refreshes every world's mass factor.

#### Sampling MPC with branched worlds

The planner below is the complete test `python/tests/test_mpc.py`: random shooting swings a
torque-limited pendulum (2.5 N m against a 4.9 N m gravity torque) from hanging to upright.
World 0 is the real system; every MPC step branches it into the other worlds, rolls out random
torque sequences, keeps the best, puts world 0 back with a one-world snapshot and applies the
first action.

```python
import numpy as np
import steel_metal as sm

def swing_up(samples=256, horizon=40, iterations=240, max_torque=2.5, seed=0):
    sim = sm.Sim(sm.pendulum_chain(1, length=1.0), worlds=samples, dt=1 / 120, substeps=2)
    sim.set_state(np.full((samples, 1), np.pi / 2, np.float32))  # hanging down (q = 0 is horizontal)
    q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()
    upright, rng = -np.pi / 2, np.random.default_rng(seed)
    plan = np.zeros(horizon, np.float32)  # the best sequence so far, shifted each step
    trace = []
    for _ in range(iterations):
        real = sim.snapshot(worlds=[0])
        sim.branch(0, np.arange(1, samples))  # every rollout starts from the real state
        noise = rng.normal(0.0, 1.5, (samples, horizon)).astype(np.float32)
        noise[0] = 0.0  # keep the previous plan as a candidate
        actions = np.clip(plan + noise, -max_torque, max_torque)
        cost = np.zeros(samples)
        for h in range(horizon):
            sim.step(joint_torque=actions[:, h:h + 1])
            error = np.angle(np.exp(1j * (q[:, 0] - upright)))  # wrapped angle error
            cost += error ** 2 + 0.01 * qd[:, 0] ** 2
        best = actions[np.argmin(cost)]
        sim.restore(real, worlds=[0])  # undo the rollout of world 0
        sim.step(joint_torque=best[0])  # apply the first action (world 0 is what counts)
        plan = np.append(best[1:], 0.0).astype(np.float32)
        trace.append(float(np.angle(np.exp(1j * (q[0, 0] - upright)))))
    return np.array(trace)
```

It runs 240 MPC steps of 256 rollouts of 40 steps (about 9,600 batched steps) in about 4 s on an
Apple M5. With MLX the cost accumulation stays on the GPU, and when the action sequences are
known up front (no feedback inside a rollout), `step(..., wait=False)` pipelines the rollout.

### Failures

A world *fails* when its constraint rows exceed `max_rows_per_world`, when (collision pipeline)
it needs more contact pairs in a substep than `max_contact_pairs_per_world` (its pairs are dropped
for that substep, so it is wrong from there on), or when its state becomes non-finite. Worlds never share state, so a failed world cannot disturb another under any policy;
the tests check that the others stay bitwise equal to a run without the failure. `on_failure`
chooses what a step does:

| `on_failure` | The step | Afterwards |
| --- | --- | --- |
| `"raise"` (default, strict) | raises `CapacityError` (rows or contact pairs) or `NonFiniteStateError`, naming the worlds; outputs show the failed state | `step` raises `SimFailedError` until every failed world is restored: `reset(sim.failed)`, `set_state(..., worlds=...)`, `branch`, `restore` or a full `set_state` |
| `"isolate"` | succeeds | `sim.failed` flags the worlds; they keep stepping on their own state until you restore them |
| `"reset"` | succeeds after resetting the failed worlds to their reset state | `sim.last_step_failures` reports them; `sim.failed` is clear |

`sim.failed` is the bool mask of worlds that failed and have not been restored since;
`sim.last_step_failures` is the mask of worlds that failed during the last step (including those
`"reset"` already reset); `sim.last_step_contact_failures` the subset whose contacts were
incomplete.

### Solve configuration

`solve_mode="serial"` sweeps each world's rows in order. `solve_mode="colored"`
uses the colored contact schedule. Independent copies share GPU dispatches across world planes, including wide scenes.
The colored schedule uses propagation. Serial defaults to immediate response and also accepts propagation.
`sim.contact_response` reports the resolved response. Both modes use world-major joint state, body poses and controls. `step(n)`
holds the input for all `n` substeps.

A Python model can combine `Link(joint="d6", linear_axes=[...], angular_axes=[...])`
with `JointAxis` drive and limit settings, or use `Link(joint="distance", limits=(lower, upper))`
for a radial bound between frame origins. `Model.add_constraint(Mimic(follower, leader, offset, scale))`
couples joint coordinates. `Closure("revolute", parent, child, parent_frame, child_frame)`
constrains both anchors and aligns the frames' Z axes. `"ball"` holds their
positions and `"fixed"` also locks their relative orientation. Indices are
model-wide. `-1` identifies the world on a closure's parent side.

`sim.mimic_rows` and `sim.loop_closures` give the per-world counts. Between steps,
`sim.update_mimic(row, offset=..., scale=..., enabled=...)` edits one scalar row.
`sim.update_loop_closure(index, ...)` accepts an enable flag, endpoint anchors,
hinge axes and a weld rest quaternion. Both methods accept `world=i` to select
one replica. Omitting `world` applies the supplied fields to every replica and
preserves each replica's remaining fields. Edits survive a state reset. Anchors
and axes use the authored endpoint body frames. A world parent uses world coordinates.

`load(path)` accepts a scene folder containing `scene.json` and `scene.bin`,
as well as URDF, MJCF and USDA files. For a folder, `preset="scene"` takes
the file's solver options, solve mode and contact response. An explicit `solve_mode` takes precedence. `Sim` still sets the timestep
and iteration counts from its own arguments. `friction_law` accepts
`fixed_normal`, `bisection`, `bisection_desaxce` and `coulomb_newton`.
The spelling `bisection_de_saxce` also selects the De Saxcé law.
A contact shape's `adhesion` is tensile force in newtons per retained point.
Adhesive material settings require a compatible contact law. For example,
`preset="newton", friction_law="fixed_normal", contact_regularization=0`
selects point/patch friction with the reference regularization setting.

`nesterov`, `propagation_same_articulation_rows`, `bilateral_preelimination`
and `bilateral_include_mimics` select the corresponding solver options.
With `contact_response="propagation"`, both schedules accept
`propagation_same_articulation_rows=True`. Each self-contact then uses the
combined response of the two links through their shared articulation. The
default treats self-contacts as dense rows. Bilateral pre-elimination uses
serial immediate response and accommodates up to eight projected rows per
articulation.

`sleeping=True` enables island sleeping. Closure and mimic owners remain awake,
and touching dynamic bodies inherit their island's wake state. Independent
passive islands can sleep. The Newton preset requires physical support even in
zero gravity and uses a 0.5 s quiet time by default. `sleep_quiet_time` sets
the threshold in seconds. An explicit `sleep_steps`
sets a substep-count threshold. `sim.body_awake` is a synchronized Boolean array of
shape `(worlds, links)`. Use `observables=("contact_f", "body_parent_f")` to
capture forces. `sim.contact_forces` includes contact IDs, the witness midpoint,
the A-to-B normal and the force on A. `sim.body_parent_f` holds each parent
joint's force and moment at the child centre of mass, both in world axes.
Sleeping bodies retain their last solved reaction. A world reset clears that
world's force observations until another step.

Colored mode uses its own contact generator and capacities. It accepts
programmatic and imported models, synchronous controls, state writes and
masked resets. Device-bound step inputs, asynchronous steps, world parameter
randomization, branching and history snapshots use the serial backend. An
incompatible explicit solve request raises an error.

For serial mode, `contact_response` is Newton's `articulated_contact_response`:
`"immediate"` (dense rows over the articulation's coordinates) or `"propagation"` (body-space rows
propagated through the trees). `preset="newton"` selects
`SteelOptions.newtonSteel`, Newton's equations for the golden-replay differences
(semi-implicit Euler, Steel bias, no warm start, ...); `iterations` and `velocity_iterations`
apply on top of either preset.

### Between-step updates

`sim.update_step_settings(baumgarte=0.2, relaxation=1.0, contact_gap_gate=None)` changes the
next step and preserves the clock, state buffers and contact history. Other accepted keys are
`velocity_drive_mode`, `contact_warmstart_decay`, `restitution_velocity_threshold`,
`contact_speculative_scale`, `contact_friction_gap_max` and `warn_constraint_overflow`.
A contact gap gate of `None` removes the normal-row cutoff. The friction cutoff can move within
its configured layout. Switching between finite cutoff and every-contact friction requires
constructing a new simulation. Use `set_body_inertia`, `update_joint_dof`, `set_joint_limits`
and `update_shape_material` for supported physical changes in selected worlds.
`sim.set_body_inertia(link, mass=..., inertia=..., world=...)` accepts three moments in
the compiled principal axes or a symmetric positive definite 3×3 matrix in the authored
link frame. Both forms measure inertia about the center of mass. The Newton preset allows
the principal axes to change while the simulation is running.
`sim.set_joint_axis(dof, direction, world=...)` changes a slider, hinge or individual
D6 direction in its joint frame. Other authored directions and the live coordinates remain
available across a reset.

`sim.set_joint_limits(dof, effort=..., world=...)` changes the maximum drive force or
torque between steps. A positive finite cap limits the applied force in augmented mode
and the step impulse in row mode. A nonpositive or infinite cap removes the bound.

`sim.set_joint_friction(dof, friction=..., load_coefficient=..., world=...)` changes dry
or load-dependent joint friction. A positive load coefficient must be present on at least one
DOF at construction to enable the load calculation. It can then be turned off and on between
steps. Omitting `world` applies the edit to every replica.

Use `sim.update_shape_geometry(link, slot, pose=..., source=(donor_link, donor_slot), world=...)`
to move a collider in its owner’s frame or select a different authored primitive or convex hull.
A donor supplies geometry while the destination retains its material and collision filters.
The serial solver exposes this through `contacts="pipeline"`. Colored uses its native collision
path. Both routes keep simulation time and joint state during the edit.

Pass `gap=` to change how far a collider searches and `margin=` to move its physical support surface.
Positive margins extend the surface and negative margins inset it. The serial collision pipeline and
native colored accept either edit per replica, including after reset.

`sim.update_shape_material(link, slot, world=..., adhesion=..., torsional_friction=...,
rolling_friction=..., contact_dimension=...)` changes the selected properties of an authored
collider. Omitted values persist. State resets retain the edited material. Adhesion is a force
in newtons. A positive adhesion value on at least one shape at construction enables later
release and reattachment. Torsional and rolling coefficients are lengths in metres.
Author `contact_dimension=6` on a `Link`, `Collider` or `Ground` to allocate angular rows
with zero initial coefficients. Between steps use dimension 3 for point friction, 4 for spin
resistance, or 6 for spin and rolling resistance. A solver-wide coefficient overrides the
corresponding shape coefficient.

For articulated contact torsion, `sim.update_shape_material(link, min_torsional_patch_radius=r,
world=w)` changes the effective spin radius in metres. Give at least one shape a positive radius
at construction. The larger radius of the two contacting shapes sets the spin impulse bound.
Setting both radii to zero disables their contact's torsion.

### Per-world model parameters

`world_parameters=sm.WorldParameters(link_mass_scale=..., link_friction=..., drive_gain_scale=...)`
sets per-world values when the sim is created: `[worlds, links_per_world]` mass scales (mass and
inertia), `[worlds, links_per_world]` friction coefficients and `[worlds, dofs_per_world]` drive
gain scales (stiffness and damping); None keeps the model's values. The simulator draws nothing:
`sm.randomize(model, worlds, seed, mass_scale=(lo, hi), friction=(lo, hi), gain_scale=(lo, hi))`
draws them uniformly from `numpy.random.default_rng(seed)`, and the same seed gives the same
values. They are fixed for the sim's lifetime.

### Errors

Every error is a `steel_metal.SteelError`. Each maps one C status code:

| Exception | When | State afterwards |
| --- | --- | --- |
| `InvalidArgumentError` (also a `ValueError`) | Bad model, shape, dtype, mask, world index, non-finite or non-unit-quaternion state, unknown configuration value, closed sim | Unchanged |
| `UnsupportedModelError` | A valid model or request beyond what this build supports (for example, a serial immediate world whose DOF rates exceed the Metal device’s threadgroup memory) | No sim is created |
| `CapacityError` | Constraint rows exceeded `max_rows_per_world`, or contact pairs exceeded `max_contact_pairs_per_world` (strict policy). The message names the worlds and the demand. | Those worlds are failed |
| `NonFiniteStateError` (also a `FloatingPointError`) | The step produced NaN or infinite state (strict policy). The message names the worlds. | Those worlds are failed |
| `SimFailedError` | You stepped with failed worlds under the strict policy | Restore them |
| `MetalError` | Device, allocation, shader or command failure | |
| `NotAvailableError` | A component this build does not include (an importer for the file's suffix in `sm.load`) | Nothing created |
| `AssetError` (also a `ValueError`) | `sm.load`: an unreadable or malformed file, a missing mesh, an unknown joint type; `.element` names the file element | Nothing created |
| `UnsupportedFeatureError` (an `UnsupportedModelError`) | `sm.load` (strict): a feature the solver cannot represent; `.element` names it | Nothing created |

### Determinism and seeds

Set `Sim(..., deterministic="run_to_run")` to request bitwise repeatability for identical
inputs, including contact-buffer order, on the same GPU model, driver and build. Read
`sim.deterministic` for the active mode. The default is `"not_guaranteed"`. Ordered runs
reserve joint rows in articulation order and retain the earliest complete contact blocks
when a row-family capacity is exhausted. Colored orders contact ties and warm-start table
claims, and processes contact, longest-first or rotating color walks reproducibly.
Newton excludes `body_parent_f` from its repeatability guarantee.

The simulator has no random number generator and takes no seed. Randomness belongs to the
experiment: draw initial states, actions and model parameters with `mx.random` or numpy under
your own seed, and pass them in with `set_state`, `set_reset_state`, the inputs and
`world_parameters`. The reset, branch and restore tests compare repeated trajectories bitwise.
Each independent world
depends only on its own inputs, so changing one world's actions leaves every other world bitwise
unchanged. Pipelined steps give the same results as blocking ones. The tests check all of this.

`step(substeps=4)` and four `step(substeps=1)` calls agree to within float rounding (the test
uses 1e-6).

## Zero-copy ownership rules

All seven buffers are the solver's memory. They are shared-storage MTLBuffers, so the CPU address
and the Metal buffer are the same memory on Apple silicon, and they never move while the sim
exists.

1. **Lifetime.** A numpy view, MLX array, DLPack capsule or `Snapshot` keeps the sim's memory
   alive, even after `sim.close()` or `del sim`. A closed sim refuses new calls.
2. **Outputs** (`joint_q`, `joint_qd`, `body_position`, `body_rotation`) are written only by
   `step`, `reset`, `set_state`, `branch` and `restore`, and are stable between those calls. Views
   see new values in place: there is nothing to re-fetch after a step. Do not write them through
   other means (numpy views are read-only): the state calls validate, clear history and refresh
   the poses.
3. **Inputs** (`target_pos`, `target_vel`, `joint_torque`) are yours. Write them any time no sim
   call is running and no pipelined step is queued. The solver reads them on the GPU during
   `step`, and the sim writes them only when it copies a bound MLX input into them. Resets and
   state writes leave them alone.
4. **Pipelined steps own the memory.** After `step(wait=False)` and until `synchronize()` (or any
   other sim call), neither read outputs nor write inputs.
5. **MLX evaluates lazily.** An MLX expression over a sim view reads the memory when it is
   *evaluated*, not when it is written. Evaluate what you need (`mx.eval`) before the next call
   that changes state, and do not use `mx.async_eval` on expressions that read sim views across
   those calls.
6. **Views alias, copies snapshot.** In MLX, `q[:, 0]`, `reshape`, `astype(float32)`,
   `mx.contiguous` and `mx.stop_gradient` return arrays that still point at the sim's memory, so
   they change at the next step. Arithmetic (`q * 1`) and `mx.array(q)` copy. Snapshot anything
   you store in a rollout buffer.
7. **MLX never writes sim memory.** MLX arrays are immutable. `x[:] = ...` and `x += ...` build
   new buffers, and MLX 0.32 does not donate an imported buffer to an op's output. Both are
   tested. `Buffer.mlx()` also keeps one reference cached, so donation could not happen even if
   MLX started allowing it. To write actions from MLX, pass the array to `step` / `set_inputs`.
8. **One thread per sim.** No call on a sim is thread-safe. Different sims can run on different
   threads.

The Swift side states the same rules on `SteelResidentState`: between calls the host may read
every buffer and write the controls; q, qd and the reset templates change only through the
solver's state calls; inside run callbacks only GPU work in the run's command touches them.

### How the MLX coupling works

Verified against MLX 0.32.4:

- MLX exports and imports Metal arrays through DLPack with device type `kDLMetal` (8). The
  DLTensor's `data` field holds the `id<MTLBuffer>`, not a CPU address. `byte_offset` locates
  element 0. `mx.from_dlpack(x, copy=False)` imports without copying, and refuses if the buffer
  uses private storage. `Buffer.mlx()` is exactly `mx.from_dlpack(buffer, copy=False)`. The
  tests check that the resulting MLX array points at the sim's MTLBuffer, that writes from
  numpy are visible in MLX, and that the GPU's writes are visible too.
- `mx.array(buffer)` copies.
- MLX has no way to write into an existing buffer. So actions travel the other way: the sim reads
  MLX's MTLBuffer from the array's own DLPack export and copies it on the GPU inside the step,
  straight into the solver's control buffer.
  The cost is one GPU copy of `worlds * dofs * 4` bytes, in a command buffer that is being
  submitted anyway. The alternative would be one host memcpy from `np.array(action)`, after MLX
  has already synchronized.

Measured on an Apple M5 with `python/bench.py` (release build, 3-link chain, 4 substeps, a PD
controller in every mode, median of 7 interleaved rounds):

| worlds | step only (ms) | numpy coupling (ms) | MLX zero-copy coupling (ms) | MLX copy coupling (ms) | world-steps/s, MLX zero-copy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.86 | 0.008 | 0.216 | 0.214 | 954,000 |
| 4,096 | 1.47 | 0.012 | 0.204 | 0.205 | 2,448,000 |
| 16,384 | 5.39 | 0.023 | 0.242 | 0.258 | 2,909,000 |

The MLX coupling costs a near-constant 0.2–0.25 ms per step, and almost all of that is MLX
dispatching and waiting on its own command queue (`mx.eval`). Moving the bytes is not the cost.
At 3 floats per world, copying observations and actions costs nothing measurable. With a
16-link chain at 65,536 worlds (8 MB of observations), coupling costs 0.66 ms zero-copy and
1.14 ms with copies, against a 340 ms step. The full tables are in
[python/README.md](../python/README.md). To go further,
synchronize the two command queues on the GPU with a shared event instead of `mx.eval`. That
would let the policy and the physics pipeline without a CPU round trip. MLX does not expose its
stream's command queue or events from Python, so it is left out.


## Usage sketches

### numpy loop

```python
import numpy as np
import steel_metal as sm

sim = sm.Sim(sm.pendulum_chain(3), worlds=256, dt=1/240, substeps=4)
q, qd = sim.joint_q.numpy(), sim.joint_qd.numpy()      # read-only views, updated in place
tau = sim.joint_torque.numpy()                         # writable view of the input buffer
rng = np.random.default_rng(0)
sim.set_state(rng.uniform(-0.3, 0.3, q.shape).astype(np.float32))   # randomized reset state

for t in range(500):
    tau[:] = -5.0 * q - 0.5 * qd                       # write actions in place
    sim.step()
    done = np.abs(qd).max(axis=1) > 20.0
    if done.any():
        sim.reset(done)
```

### MLX policy loop, zero-copy both ways

```python
import mlx.core as mx, mlx.nn as nn
import steel_metal as sm

sim = sm.Sim(sm.pendulum_chain(3), worlds=4096, dt=1/240, substeps=4)
q, qd = sim.joint_q.mlx(), sim.joint_qd.mlx()          # MLX arrays over the simulator's memory
policy = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 3))

observations, actions = [], []
for t in range(256):
    obs = mx.concatenate([q, qd], axis=1)              # a new array: a snapshot of this step
    action = policy(obs)
    sim.step(joint_torque=action)                      # evaluates action, GPU-copies it into the sim
    observations.append(obs); actions.append(action)   # both are evaluated already
    sim.reset(mx.abs(q).max(axis=1) > 3.0)             # reset accepts MLX masks
```

### gymnasium-style vector env (sketch; the adapter lives in a later repo)

```python
import numpy as np, mlx.core as mx
import steel_metal as sm

class SteelVectorEnv:
    """Autoreset vector env over one Sim. Observations and actions are MLX arrays."""

    def __init__(self, model, num_envs, *, dt=1/240, decimation=4, horizon=500, seed=0):
        self.sim = sm.Sim(model, worlds=num_envs, dt=dt, substeps=decimation, on_failure="reset")
        self.num_envs, self.horizon = num_envs, horizon
        self.q, self.qd = self.sim.joint_q.mlx(), self.sim.joint_qd.mlx()
        self.t = mx.zeros(num_envs, dtype=mx.int32)
        self.key = mx.random.key(seed)

    def _obs(self):
        return mx.concatenate([self.q, self.qd], axis=1)   # copy: safe to keep

    def randomize_starts(self):
        """Fresh per-world initial conditions for the next autoresets (GPU copy)."""
        self.key, sub = mx.random.split(self.key)
        self.sim.set_reset_state(mx.random.uniform(-0.1, 0.1, self.q.shape, key=sub))

    def reset(self, *, seed=None):
        if seed is not None:
            self.key = mx.random.key(seed)
        self.key, sub = mx.random.split(self.key)
        q0 = mx.random.uniform(-0.1, 0.1, self.q.shape, key=sub)
        self.sim.set_state(q0)                            # new state and reset state for every world
        self.t = mx.zeros(self.num_envs, dtype=mx.int32)
        return self._obs(), {}

    def step(self, action):
        self.sim.step(joint_torque=action)
        self.t = self.t + 1
        # Worlds that failed this step (on_failure="reset") count as terminated.
        reward = -mx.sum(self.q * self.q, axis=1)
        failed = mx.array(self.sim.last_step_failures)
        terminated = (mx.abs(self.qd).max(axis=1) > 50.0) | failed
        truncated = self.t >= self.horizon
        done = terminated | truncated
        final_obs = self._obs()                          # before reset, for bootstrapping
        mx.eval(reward, done, final_obs)
        self.sim.reset(done)                             # same-step autoreset
        self.t = mx.where(done, 0, self.t)
        return self._obs(), reward, terminated, truncated, {"final_obs": final_obs}
```

## Collision

`sm.Plane()` represents the unbounded local XY plane with +Z as its outward normal.
Use `sm.Plane(half_width, half_length)` for a bounded rectangular sheet.
Place either on a link with `sm.Collider(shape, pose=...)`. Set `gap` on `Link`,
`Collider`, or `Ground` to define that shape’s contribution to contact generation distance.

Add a sampled heightfield with `sm.Model(heightfields=[sm.Heightfield(heights, (hx, hy))])`.
Rows run along local Y and columns along local X. Each cell is split along its lower-left to
upper-right diagonal. The half extents and heights are in metres. The optional `pose` locates
the grid in the world. Both Metal modes report the terrain's shape ID for contacts on any cell.

Two contact sources, chosen per sim (`contacts=`), both inside the resident loop every substep:

- **Built-in**: the solver's analytic narrow phase, the generator `SteelMetalSolver.run(steps:dt:)`
  uses: the ground plane, and one centred sphere, box or capsule per link, all pairs within a
  world except a link and its parent, with friction and restitution averaged.
- **Collision pipeline**: SteelCollision's `RigidContactGPUProducer` (Documentation/Collision.md)
  built from the model: one collision scene holds every world (shape ids are the model-wide shape
  indices, the world is the export identity), the ground is an unbounded XY plane at
  z = 0, shared by all worlds; links never collide with their parent; `Model.filters` become
  shape-pair filters; groups follow SteelCore's rule; friction and restitution are averaged like
  the built-in path, and `WorldParameters.link_friction` replaces the friction of every shape of
  a link per world. The resident solver publishes the poses into the producer's buffers,
  detection and solve share one command buffer per step, and nothing goes through the host. The
  producer's speculative look-ahead is the substep.

With the pipeline, reset, state writes, branching and snapshots work exactly as above, and replay
bitwise: the producer keeps no state between queries (tested), and the contact identity history
(pair keys, feature slots, warm starts, anchors) lives in the solver, which copies it with the
world. A world that needs more contact pairs than `max_contact_pairs_per_world` in a substep fails
alone (`CapacityError` under `"raise"`); the other worlds are bitwise unaffected (tested).

Cylinders, cones, ellipsoids, sampled heightfields and per-shape contact gaps are supported.
For arbitrary solids use convex hulls or compound convex shapes. The serial producer rejects
a torus paired with a convex hull.

## Loading robot descriptions

```python
model = sm.load("arm.urdf", fixed_base=True)   # or "robot.xml" (MJCF), "scene.usda" (USD text)
for entry in model.import_report:              # what the importer did not carry, or changed
    print(entry.kind, entry.element, entry.attribute, entry.reason)
model.add_articulation([sm.Link(joint="free", name="box", mass=0.5, inertia=(1.6e-3,) * 3,
                                shape=sm.Box((0.07,) * 3), parent_anchor=sm.Pose((0.45, -0.3, 0.07)))])
sim = sm.Sim(model, worlds=64)
sim.set_targets({"shoulder": 0.5, "elbow": 1.2})
```

`sm.load(path, *, fixed_base=False, scale=1.0, lenient=False)` returns a model a `Sim` accepts,
with link names, joint names and the dof layout (`sim.joint(name)`, `sim.dof_slice(name)`). Two
routes:

- A **Python importer** registered for the suffix wins: `sm.register_importer(".usd", fn)` where
  `fn(path, *, fixed_base, scale)` returns a `Model` built from `Link` and `Collider`. This is the
  hook for formats read in Python, for example USD with composition and binary layers through
  `pxr` (`usd-core`, Documentation/Assets.md "USD"); steel_metal does not depend on it.
- The **native importers** of libSteelC, `steel_model_load`: URDF (`.urdf`), MJCF (`.xml`,
  `.mjcf`) and USD text (`.usda`) through the `SteelAssets` importers into SteelScene's
  `SceneDescription`, which `SceneCompiler` compiles when a `Sim` is created. That is the same
  path `steel-viewer urdf|mjcf|usd` takes, so there is one compile path for every way in. The
  result is a `NativeModel` (`link_names`, `joint_names`, `link_count`, `dof_count`,
  `shape_count`, `import_report`, `add_articulation`). Links are numbered in the solver's body
  order; links added with `add_articulation` (new trees, for example objects to manipulate) join
  the description and compile with it.

`fixed_base` welds a URDF root link (otherwise it floats) or an MJCF model's first body (otherwise
as authored); USD joints say how bodies attach. `scale` multiplies every length (masses kept).
Errors are typed and carry `.element`: `AssetError` (unreadable or malformed file, missing mesh,
unknown joint type; the element is the file element, for example `robot/joint[@name='elbow']`),
`UnsupportedFeatureError` (a subclass of `UnsupportedModelError`: a feature the solver cannot
represent, such as a self-referential mimic joint; the element is the description path, for example
`joints[2] (j2).mimic`; `lenient=True` approximates instead and lists it in `import_report` with
kind `"approximated"`), `NotAvailableError` (no importer for the suffix). Supported features per
format and what each ignores: Documentation/Assets.md.

Newton scene folders load through the native scene reader. Pass the directory or its `scene.json` file.

## Controllers

A controller is any callable run once per control step before `sim.step()`: it reads state
(zero-copy numpy or MLX views) and writes inputs. `python/examples/controllers.py` has three on
the quadruped, which touches the ground every step, tested in `tests/test_controllers.py`:

```python
def run(sim, controller, steps):
    for _ in range(steps):
        controller(sim)
        sim.step()

class ScriptedPD:                       # keyframes / set-points by joint name
    def __call__(self, sim):
        phase = 2 * np.pi * sim.time / 0.6
        sim.set_targets({"front_left_hip": 0.35 * np.sin(phase), ...})

class NumpyPolicy:                      # observation -> action in numpy
    def __call__(self, sim):
        obs = np.concatenate([sim.joint_q.numpy(), sim.joint_qd.numpy()], axis=1)
        sim.set_inputs(target_pos=self.mlp(obs))

class MLXPolicy:                        # the same in MLX, no host copy either way
    def __init__(self, sim):
        self.q, self.qd = sim.joint_q.mlx(), sim.joint_qd.mlx()
    def __call__(self, sim):
        obs = mx.concatenate([self.q, self.qd], axis=1)
        sim.set_inputs(target_pos=self.mlp(obs))   # bound to the next step, copied on the GPU
```

The policies are stubs with fixed random weights: the point is the plumbing. The viewer is
optional: `viewer.show(sim, lambda: (controller(sim), sim.step()))` runs the same loop in a
window, and draws the links' collision shapes (a torus as a ring of spheres, a hull as its
bounding box).

## Design: a GPU-resident task hook (not built)

A task (observation, reward, termination, auto-reset with a per-world RNG) can run entirely on
the GPU inside the resident loop, with no task code in the core. The seam already exists in
`SteelResidentSolver.run`: `beforeStep`, `afterStep` and `afterReset` callbacks receive the run's
command buffer and the `SteelResidentState` buffers, and `run` takes a device `resetMask`
(UInt32 per world) that the reset kernel consumes. A task is then a small object outside the
core that owns its kernels and buffers:

1. `beforeStep(step == 0)`: a kernel writes actions (policy output or scripted targets) into
   `state.controls`.
2. `afterStep` (every `afterStepInterval` substeps, poses fresh): a kernel reads q, qd and the
   body poses, writes observations, rewards and terminations into task buffers, and writes the
   reset mask for terminated worlds.
3. The resident loop consumes the mask right after `afterStep`: the masked worlds are reset to
   their templates with history cleared, poses refreshed.
4. `afterReset`: a kernel draws new initial conditions for the reset worlds from a per-world
   counter-based RNG (Philox keyed by seed and world, counter = episode index) and writes them,
   so they take effect at the next substep. Writing the reset templates instead (as
   `writeState(.reset, ...)` does) would make them the state of the next reset.

Everything is one command buffer per `run`, so a whole rollout of many control steps needs no
host round trip. The Python side would expose it as `Sim.attach_task(task)` where `task` is a
compiled Metal library plus buffer descriptions, or as an MLX-compiled function once MLX can
share a command queue. Nothing in the core depends on any task.

## Design: an interactive point spring (not built)

The viewer's mouse spring wants a force at a body point every substep. Specification for the
resident loop: one record per world `{body, local point (float3), target (float3), stiffness,
damping, enabled}` in a shared buffer, applied by a resident kernel in `beforeStep` of every
substep that converts the spring force at the point into generalized forces (`J^T f` for the
body's root path, from the current FK) and adds them to a resident-owned copy of the joint torque
block, so the caller's controls stay untouched. It needs only the joint motion subspaces the
pose publication already computes; it does not touch the solve kernels. Not built in this
workstream: the per-articulation `J^T` walk is the open piece.

## Deliberately left out

- **Simulator-side observation, reward and termination.** Those belong to the experiment, in
  MLX; see the task hook design above for the GPU-resident form.
- **Selecting a subset of worlds to step, CPU fallback, a gym adapter.** Out of scope.
  Rendering is the optional `steel_metal.viewer` module, built from `Viewer/`
  (Documentation/Viewer.md).

## C ABI

`Sources/SteelC/CSteel/include/steel.h` (ABI version 6) is the full contract. In short:

```c
steel_model_create / destroy / set_gravity / set_ground / begin_articulation / add_link(steel_link_desc{..., name, joint_name})
steel_model_add_shape(model, link, steel_shape_desc{type, size, pose, friction, restitution,
                      collision_group, vertices}, &shape) / steel_model_filter_shape_pair(model, a, b)
steel_model_link_count / shape_count / get_link_info(model, link, &steel_link_info)
steel_model_load(path, steel_load_options{fixed_base, scale, lenient}, &model)   // URDF, MJCF, USDA
steel_model_get_import_report(model, &text)          // kind \t element \t attribute \t reason per line
steel_sim_create(model, steel_sim_desc{worlds, dt, contact_response, options_preset,
                 failure_policy, contacts, iterations, ..., per-world parameter arrays}, &sim) / destroy
steel_sim_get_info(sim, &info)                       // worlds, widths, dt, time, substep_count, shapes, pipeline
steel_sim_get_link_info(sim, link, &info)            // names, joint type, parent, coord/dof ranges, drive, limits
steel_sim_get_buffer(sim, STEEL_BUFFER_*, &buffer)   // JOINT_Q ... BODY_ROTATION: the solver's memory
steel_sim_bind_device_input(sim, id, mtl_buffer, byte_offset, byte_length)   // one-shot GPU source
steel_sim_step(sim, substeps) / steel_sim_step_async / steel_sim_synchronize
steel_sim_reset(sim, mask, count) / steel_sim_reset_history(sim, mask, count)
steel_sim_set_state(sim, q, q_count, qd, qd_count)                    // full re-initialization
steel_sim_write_state(sim, STEEL_STATE_CURRENT | STEEL_STATE_RESET, worlds, count, &q, &qd)
steel_sim_branch(sim, source, targets, count)
steel_sim_snapshot(sim, worlds, count, &snapshot) / steel_sim_restore / steel_snapshot_destroy
steel_sim_get_world_status(sim, status, worlds)      // FAILED, LAST_CAPACITY, LAST_NON_FINITE, LAST_CONTACTS bits
steel_version_string / steel_abi_version / steel_last_error_message / steel_last_error_element / steel_shader_directory
```

Opaque handles are used throughout, and no Swift type crosses the boundary. Structs carry
`struct_size`. Every fallible call returns a `steel_status` code. `steel_source` carries state
rows from host floats or from an MTLBuffer read on the GPU. Only
`Sources/SteelC/Swift/Core.swift` and `Collision.swift` (the pipeline) import the solver and
collision modules, and `Import.swift`/`ImportEditing.swift` the importers and SteelScene's
compiler; libSteelC does not depend on SteelSceneIO or SteelNewtonScene.

ABI 3 changed `steel_link_desc` (names), `steel_sim_desc` (`contacts`) and `steel_sim_info`
(`shapes_per_world`, `contact_pipeline`), and added the shape, layout and loading calls,
`STEEL_ERROR_NOT_AVAILABLE` and `STEEL_WORLD_LAST_CONTACTS`. ABI 4 wired `steel_model_load`
(URDF, MJCF, USDA), added `steel_load_options.lenient` (version-3 callers' smaller struct is
still accepted), `STEEL_ERROR_ASSET`, `STEEL_ERROR_UNSUPPORTED_FEATURE`,
`steel_last_error_element` and `steel_model_get_import_report`; links and shapes added to a
loaded model join its description. ABI 5 removed `steel_sim_desc.solve_mode` and
`STEEL_SOLVE_SERIAL`/`STEEL_SOLVE_COLORED`. The additive
`steel_sim_create_colored` constructor uses the same descriptor and opaque
`steel_sim` handle without changing the ABI layout.

## Distribution: finding the shaders

The solver and the collision pipeline compile their Metal shader sources at run time.
`libSteelC.dylib` finds them in `steel-metal_SteelMetal.bundle` and
`steel-metal_SteelCollision.bundle` next to itself, wherever it is copied, so a folder holding all
three is self-contained. The search order, reported by `sm.shader_directory()`:

1. `STEEL_METAL_RESOURCES`: the bundle, or a directory containing it. If set, it must be valid.
2. The bundle next to the binary that contains the solver (the dylib).
3. The main bundle (an app that embeds it).
4. The source checkout the library was built from.

Nothing found is a `MetalError` that lists the searched paths. `python/stage_native.py` copies
the dylib and both bundles into a folder (by default `steel_metal/_lib`, as a wheel would ship
them); the package loads `$STEEL_METAL_LIB`, then that staged copy, then the SwiftPM build.
`tests/test_relocation.py` stages into a temporary directory and checks that a sim there compiles
from the staged bundle.
