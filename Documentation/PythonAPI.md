# Python API

Python is the front door to steel-metal. Experiments are written in Python, and learning code
uses Python MLX (`mlx.core`). The simulator core (Swift and Metal) does not depend on MLX. The two
share memory: state, observation and action arrays are the solver's own shared-storage Metal
buffers, which MLX and numpy read and write without copying.

```
your experiment (Python, mlx.core, numpy, a planner, a viewer)
        |  steel_metal: Model, Sim, Buffer, Snapshot   python/steel_metal (pure Python, ctypes)
        |  C ABI: steel.h (ABI version 1)              Sources/SteelC (Swift, @_cdecl)
        v
SteelResidentSolver on Metal                            Sources/SteelMetal
  + RigidContactGPUProducer (collision pipeline)       Sources/SteelCollision
```

The package is pure Python. DLPack capsules are built with ctypes, so no compiled extension is
needed. Build and test commands are in [python/README.md](../python/README.md).

## Contact identity and reduction

Set `speculative_contact_gap_max` to a nonnegative distance in metres to enable Newton's predictive contact test. A pair within its authored shape gaps remains present. A more distant witness must close within the detection interval at the current linear and angular velocities, with its distance bounded by the cap. Zero retains contacts within the authored gaps. Omitting the option preserves the native detection policy.

Steel does not perform geometric contact matching. `contact_matching`, `contact_matching_pos_threshold`, `contact_matching_normal_dot_threshold` and `contact_matching_body_frame` are accepted only at Newton's defaults (`"disabled"`, 0.0005, 0.995 and `False`) and rejected otherwise. Friction-anchor history and warm starts follow the producer's contact identities.

`body_pair_reduction=True` reduces ordinary compound contacts with equal materials, using the spatial cell width in `body_pair_cell_size`. Heightfields are not supported; model terrain as convex pieces, for example a convex decomposition of a triangle mesh. `reduce_heightfield_contacts` is accepted only at its default `True`.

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

On a colored sim, solver history is kept per batch plane. A call that clears the history of
selected worlds (`reset`, `reset_history`, `set_state(..., worlds=...)`) clears it for the whole
plane of any selected local world of a combined plane: warm starts, anchors, sleep, closure
impulses and mass factors. Serial sims clear history per world.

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
with `JointAxis` drive and limit settings. `Link(joint="distance")` is rejected: Steel does not
provide distance joints. `Model.add_constraint(Mimic(follower, leader, offset, scale))`
couples joint coordinates. `Closure("revolute", parent, child, parent_frame, child_frame)`
constrains both anchors and aligns the frames' Z axes. `"ball"` holds their
positions and `"fixed"` also locks their relative orientation. Indices are
model-wide. `-1` identifies the world on a closure's parent side. Mimics and
closures are fixed when the sim is built; there are no between-step edits for them.

Row budgets (`articulation_constraint_max`, `free_body_constraint_max`, `propagation_constraint_max`)
drop rows past the budget and set `sim.constraint_overflow` (one flag per world plus a global
entry, kept until that world is reset). `sim.check_constraint_capacity()` raises `CapacityError`
when any flag is set. A scene folder's Newton `row_watermark` option is accepted with any value and
ignored: Steel keeps no row high-water marks. So is `warn_constraint_overflow`: overflow is
reported by `sim.constraint_overflow` and `sim.check_constraint_capacity()`, never printed.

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

`nesterov` selects Nesterov momentum. `propagation_same_articulation_rows`,
`bilateral_preelimination` and `bilateral_include_mimics` are accepted only at Newton's
defaults (`False`, `False`, `True`) and rejected otherwise: self-contacts always use dense
articulation rows, and Steel has no bilateral pre-elimination. The same holds for
`row_schedule` (`"interleaved"` only), `propagation_color_order` (`"contact"` only) and
`sleep_skip_constraints` (`True` only).

`sleeping=True` enables island sleeping. Closure and mimic owners remain awake,
and touching dynamic bodies inherit their island's wake state. Independent
passive islands can sleep. The Newton preset requires physical support even in
zero gravity and uses a 0.5 s quiet time by default. `sleep_quiet_time` sets
the threshold in seconds. An explicit `sleep_steps`
sets a substep-count threshold. `sim.body_awake` is a synchronized Boolean array of
shape `(worlds, links)`. Use `observables=("contact_f",)` to
capture contact forces. `sim.contact_forces` includes contact IDs, the witness midpoint,
the A-to-B normal and the force on A. Requesting `"body_parent_f"` raises an
unsupported error: Steel does not report joint parent reactions. A world reset
clears that world's force observations until another step.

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

`sim.set_iterations(n)` changes the position iteration count for the next
step and preserves the clock, state buffers and contact history. The other solver settings
(Baumgarte, relaxation, contact and friction gap gates, warm-start decay, restitution speed,
speculative scale and velocity drive mode) are fixed when the sim is built; build a new `Sim`
to change them. Restitution cannot be toggled at runtime because the coefficients are compiled;
set restitution per shape with `update_shape_material`.

The other between-step edits work on serial and colored sims. Each accepts `world=i` to edit one
replica; omitting `world` edits every replica. Keyword values omitted from an `update_*` call keep
their current settings.

- `sim.update_shape_material(link, slot, friction=..., restitution=..., world=...)` changes one
  collider's friction and restitution and clears that collider's contact history.
- `sim.update_joint_dof(dof, armature=..., stiffness=..., damping=..., effort=..., friction=..., world=...)`
  changes rotor inertia, drive gains, the drive effort bound and dry friction. A positive finite
  effort limits the applied force in augmented mode and the step impulse in row mode. A
  nonpositive or infinite effort removes the bound.
- `sim.update_link_frames(link, parent=..., child=..., world=...)` changes a joint's parent and
  child attachment frames. It does not move the center of mass. On colored sims it applies to
  retained articulation joints, not to free roots.
- `sim.set_body_inertia(link, mass=..., inertia=(ixx, iyy, izz), world=...)` sets the mass and
  the three principal moments about the center of mass, along the link's compiled principal axes.
- `sim.set_gravity(...)` sets gravity for all worlds or one world, and the `body_wrench` input
  applies body forces.

Everything else is fixed when the sim is built: collider geometry, pose, gap and margin;
prescribed (kinematic) bodies; body drag and speed caps; per-body gravity flags; mimic and closure
parameters; joint axes; load-dependent joint friction; the center of mass and off-diagonal inertia;
and adhesion, torsional and rolling coefficients, contact dimension and torsion patch radius.
Author these on the model. Edits persist through resets.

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
claims, and processes the contact color walk reproducibly.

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

Heightfields are not supported. Model terrain as convex pieces, for example a convex decomposition of a triangle mesh.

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

Cylinders, cones, ellipsoids and per-shape contact gaps are supported.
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
A folder with several worlds requires `world=k`, which loads that world (with the shared scenery) as a
one-world model; `Sim(model, worlds=N)` replicates it. Loading such a folder without `world=` raises
`InvalidArgumentError`.

## Controllers

Call the controller before each `sim.step()`. It can read joint state through NumPy or MLX views and write named targets with `sim.set_targets` or batched actions with `sim.set_inputs`. [Controller tests](../python/tests/test_controllers.py)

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

`Sources/SteelC/CSteel/include/steel.h` (ABI version 1) is the full contract. In short:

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

All simulation options, solve mode (`STEEL_SOLVE_SERIAL` / `STEEL_SOLVE_COLORED`),
solver overrides, and constraint family limits live in `steel_sim_desc` and are
passed to the single `steel_sim_create` constructor. Contact material fields live
on `steel_link_desc`, `steel_shape_desc`, and `steel_ground_desc`.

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

## Serial backward proxy

A serial Sim can record one held-action interval and apply an approximate vector–Jacobian
product (VJP) on Metal. The forward step still uses the configured collision and constraint
solver. This example differentiates a quadruped’s upward base velocity through one physics step.

```python
import numpy as np
import steel_metal as sm

with sm.Sim(
    sm.quadruped(), worlds=64, preset="newton", solve_mode="serial", observables="contact_f"
) as sim:
    tape = sim.backward_proxy(contact_geometry=True)
    tape.step(1)
    pose_seed = np.zeros((sim.worlds, sim.dofs_per_world), dtype=np.float32)
    velocity_seed = np.zeros_like(pose_seed)
    velocity_seed[:, 2] = 1
    inputs = tape.backward(pose_seed, velocity_seed)
    target_gradient = inputs["target_pos"]
```

The tape assembles the mass factors of all articulations in each replica. A contact between two moving trees acts on both trees.

For a cost on contact impulse, pass optional probes as `(link, local_center_xyz, radius_m)` tuples.
Each link can be named or indexed. Supply the terrain's plane height or an axis-aligned
`box=(center_xyz, half_extents_xyz)` in replica-local world coordinates.
Multiple probes on a link split its projected load equally.
`normal_impulses` reads those loads in N·s over all substeps. Pass `grad_normal_impulse`
with shape `(worlds, probes)` to differentiate a cost on these loads.

For an MLX training loop, construct `steel_metal.proxy_mlx.MLXRecording(tape)` after
the forward interval. Its `contact` property returns views of accumulated normal impulse,
accumulated world-space impulse xyz, and final-substep impulse magnitude per probe.
`recording.backward(pose_seed, velocity_seed, normal_seed, vector_seed)` runs on the MLX
Metal stream and returns the five input gradients stacked on axis zero. Evaluate dependent
MLX work before reusing that tape. Keep a separate recording for each interval in a differentiated rollout.

An optional `contact_delta` argument adds a float32 Jacobian of shape
`(worlds, probes, 3, 4)` to the MLX pullback. Rows are world-space impulse xyz;
columns are incident world velocity xyz and signed gap. The caller supplies the
active-contact mask and physical bounds.

State seeds and returned `q_tangent` and `qd` use the generalized DOF layout, with three
rotation tangents for a ball or floating joint. Control gradients have keys `target_pos`,
`target_vel`, and `joint_torque`. Reuse a tape after consuming its gradients, or keep one
per control step and compose VJPs in reverse. Ordinary steps and resets leave prior tapes
available. Each call to `tape.step()` replaces that tape. Serialize operations on a Sim and
its tapes. Swift callers can encode VJPs directly with Metal buffers via
`SteelBackwardProxy.encodeBackward`. The Python method stages NumPy arrays and waits for
completion. `backward_gpu_seconds` exposes the GPU duration of that call.

Pass `free_motion=True` to record an articulated free-motion derivative for one
Newton physics step. Chain one tape per substep for a held action. The Metal
recording differentiates configuration-dependent inertia, gravity, Coriolis and
gyroscopic forces, and the local motor and scalar position-stop branches.
It uses the converged derivative on the selected branch of the joint solve.
At a torque-limit or stop transition, a finite perturbation can switch branches.
This mode supports fixed, revolute, and prismatic links and floating roots.
The solver discovers each free root from joint metadata. It differentiates
Newton's normalized quaternion step in left tangent coordinates using the same
angular velocity as the pose integrator. Native and MLX consumers pass the pose
seed directly. Remove any application-side quaternion-step correction when using
this version. The analytic mode requires zero passive material and dry joint friction.
The root velocity pullback includes Newton's post-integration damping. Independent
speed-cap rows, velocity prescaling, and the standalone anisotropic rigid body's
special rotation solve fall outside this derivative.
With `free_motion=True` alone, contact uses the foot-probe approximation described below.

Pass `contact_rows=True` to differentiate the active normal and friction rows
from the solved Steel step. This enables the free-motion derivative. The pullback
couples sticking rows through the articulated inverse mass and differentiates
the friction bound with respect to normal load on sliding contacts.
For Newton contact, a rolling pair has a disk bound, free-body spin has a scalar
bound, and articulated patch torsion uses the normal load left after tangential
impulses. Pure angular contact impulses act on relative angular velocity and
apply a moment to each moving endpoint. The derivative assumes the current
stick/slip branch and positive residual budget. Switching contacts and the
joint reprojection at exhaustion of the torsional budget require separate treatment.
`contact_geometry=True` also includes the changing contact lever arm, the
loaded contact wrench and the velocity of the contact point as the robot moves.
The G1 flat-ground case uses Steel's spherical foot colliders. A state-only
loss can use an empty probe list with this mode.

The default `contact_response_time=0.0` differentiates the selected contact
branch. A positive value, in seconds, gives its derivative a critically damped
spring response. The forward solver still applies its original contact law.
These local derivatives assume the active contact features and plane normal
persist through the perturbation. Use separate sensitivity tests for a switch
in supporting foot, slip direction or contact feature.

### Finite differences for support contacts

The MLX pullback can replace the analytic response to a support's vertical gap and incident world-space velocity with signed differences of the hard solver. Use a separate serial scratch simulator. Its nominal lanes and all signed lanes need the same initial states, controls, per-world model parameters, solver settings and contact history as the differentiated worlds. Keep the two simulators in step. Each scratch substep copies the nominal solver history, shares its free-motion factors, rebuilds collision candidates and solves all coupled rows for each perturbation.

For two supports, list all sites on the first link followed by an equal number on the second. This example uses one sphere on each link. `model` is a supported robot with links named `left` and `right`; `q`, `qd` and `targets` are NumPy batches. `pose_seed` and `velocity_seed` are float32 MLX arrays in the tape's tangent coordinates.

```python
import mlx.core as mx
import numpy as np
import steel_metal as sm
from steel_metal.contact_fd import ContactProbeBatch
from steel_metal.proxy_mlx import MLXRecording

worlds = len(q)
sites = [("left", (0, 0, 0), 0.05), ("right", (0, 0, 0), 0.05)]
settings = dict(dt=0.005, substeps=1, iterations=12, preset="newton",
                solve_mode="serial", contacts="pipeline", observables="contact_f")
with sm.Sim(model, worlds, **settings) as sim, sm.Sim(
    model, worlds * 17, contact_probe_kernels=True, **settings
) as scratch:
    fd = ContactProbeBatch(scratch, worlds, ["left", "right"], gap=0.0001, speed=0.02)
    sim.set_state(q, qd)
    scratch.set_state(np.tile(q, (fd.lanes, 1)), np.tile(qd, (fd.lanes, 1)))
    tape = sim.backward_proxy(sites, support_modes=True, contact_response_time=sim.dt)
    tape.step(1, target_pos=targets)
    scratch.step(1, target_pos=np.tile(targets, (fd.lanes, 1)))
    record = MLXRecording(tape)
    result = record.backward(pose_seed, velocity_seed, mx.zeros((worlds, 2)),
                             mx.zeros((worlds, 2, 3)), support_difference=fd.correction(tape))
    mx.eval(result)
```

`fd.columns()` returns the raw derivative of solved generalized velocity, shaped `(worlds, 4 * supports, dofs)`. Each support contributes gap, then incident x, y and z velocity. `fd.correction(tape)` subtracts the matching analytic contact columns before insertion in the VJP. Other motion, geometry and contact directions retain their analytic treatment. Losses on the reported contact impulses also use the analytic impulse proxy.

For a control held across multiple physics steps, set `sim.set_contact_refresh_substeps(1)` on the nominal simulator to match the scratch simulator’s collision cadence. Record the signed columns on the GPU in one submission. Each returned array owns its storage across later calls. With one nominal tape per substep, the matching corrections can stay on the MLX stream.

```python
tapes[0].step_sequence(tapes, target_pos=targets)
columns = fd.record(len(tapes), target_pos=np.tile(targets, (fd.lanes, 1)))
corrections = columns - mx.stack([MLXRecording.support_modes(t) for t in tapes])
mx.eval(corrections)  # Before reusing the nominal tapes.
```

For the factor-row solver, setting `STEEL_FD_SHARED_DRIVES=1` before constructing the scratch simulator lets signed lanes reuse a matching bounded joint drive’s prepared Jacobian response, diagonal and target. Each lane still projects its own drive impulse together with its own contact and friction rows.

The scratch implementation supports one moving articulation of up to 64 DOFs with stationary terrain, one or two probed links, and external collision detection each substep. One support uses eight signed lanes plus one nominal lane. Two use sixteen plus one nominal lane. The integrated MLX replacement currently uses two equally sampled supports on a horizontal plane. The default half-widths are 0.1 mm and 0.02 m/s. At a contact switch the answer is a secant across that interval and depends on the widths.

For a held control, allocate one tape per physics substep on the same simulator.
`tapes[0].step_sequence(tapes, target_pos=target)` records those steps in one
GPU submission with collision refresh at each substep. Consume the tapes in
reverse order and sum the target cotangents for the held control.

The default interval proxy freezes the starting effective mass factor, probe Jacobians, surface normals, and
actuator slopes. It uses identity tangent transport, a semi-implicit held kick, smooth normal
recovery, and load-limited slip. For probes carrying a measured normal impulse, the
slip-velocity derivative is capped using the largest eigenvalue of the two-dimensional
tangential contact mobility. Loaded probes share a per-world damping budget so their
combined sliding-velocity term can remove at most the incident response in the
mass-weighted velocity norm defined by the saved factor. The forward solver still uses
its usual friction law. Nearby geometry contributes a backward signal inside the
configured band. Joint limits, changes in inertia and bias forces, patch torques, contact
history and coupling between simultaneous contact impulse solves are omitted. The surrogate
can give a nonzero direction at a missed contact even when small perturbations leave the
forward return flat. Costs involving fast rotations or changes of contact within an interval
may need shorter intervals.

The [solver validation report](SerialBackwardValidation.md) gives the finite-difference checks, supported contact regimes, and reproduction commands.
