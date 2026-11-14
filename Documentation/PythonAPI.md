# Python API

Python is the front door to steel-metal. Experiments are written in Python, and learning code
uses Python MLX (`mlx.core`). The simulator core (Swift and Metal) does not depend on MLX. The two
share memory: state, observation and action arrays are shared-storage Metal buffers that MLX and
numpy read and write without copying.

```
your experiment (Python, mlx.core, numpy)
        |  steel_metal: Model, Sim, Buffer          python/steel_metal (pure Python, ctypes)
        |  C ABI: steel.h                           Sources/SteelC (Swift, @_cdecl)
        v
FPGSResidentSolver on Metal                         Sources/PhysicsFPGS (to be renamed SteelMetal)
```

The package is pure Python. DLPack capsules are built with ctypes, so no compiled extension is
needed. Build and test commands are in [python/README.md](../python/README.md).

## Status

The vertical slice runs: you build a model of revolute, prismatic, ball, fixed and free-root
links through the C API, create a batched sim, step it on Metal, read joint positions and
velocities, write drive targets and joint torques, reset a masked subset of worlds, and share all
of these buffers with MLX and numpy without copying. Collision is not wired up yet (see
[Limits](#limits-of-the-vertical-slice)), so the slice uses articulations that do not collide,
such as `pendulum_chain`.

## Usage in one screen

```python
import numpy as np, mlx.core as mx
import steel_metal as sm

model = sm.pendulum_chain(links=3)                 # or sm.Model().add_articulation([sm.Link(...), ...])
sim = sm.Sim(model, worlds=4096, dt=1/240, substeps=4)

q, qd = sim.joint_q.mlx(), sim.joint_qd.mlx()      # [4096, 3] MLX arrays over the simulator's memory
for t in range(1000):
    action = policy(mx.concatenate([q, qd], axis=1))   # reads simulator memory directly
    sim.step(joint_torque=action)                  # 4 substeps; the action goes in without a host copy
    done = episode_done(q, qd)                     # [4096] bool
    sim.reset(done)                                # q/qd of those worlds show the reset state on return
```

## Model

| Name | Meaning |
| --- | --- |
| `Pose(position=(x,y,z), rotation=(x,y,z,w))` | A rigid transform. |
| `Link(joint, parent, parent_anchor, child_anchor, axis, mass, inertia, com, gravity_scale, armature, stiffness, damping, passive_stiffness, passive_damping, effort_limit, limits, velocity_limit)` | One body and the joint that attaches it to `parent` (a link index, or -1 for the world). `joint` is `revolute`, `prismatic`, `ball`, `fixed`, or `free` (roots only). `stiffness` and `damping` are the implicit PD drive gains. |
| `Model(articulations, gravity)` / `Model.add_articulation(links)` | What one world contains. A sim replicates it into every world. Links are listed parents first. |
| `pendulum_chain(links, length, mass, stiffness=0, damping=0, axis)` | The vertical-slice model: an N-link chain that starts horizontal and swings under gravity. |

Every model is checked before it reaches the solver: topology, finiteness, quaternions, axes and
limits. A bad model raises `InvalidArgumentError` and does not crash the process. The solver
itself uses preconditions, so these checks are what keep the process alive. Loading a scene
(Newton's `scene.json` + `scene.bin`) comes later as `Model.from_scene(path)`, in workstream E.

## Sim

```python
sim = sm.Sim(model, worlds, *, dt=1/240, substeps=1, iterations=12, velocity_iterations=0,
             solve_mode="serial", max_rows_per_world=64, max_contact_pairs_per_world=16)
```

Creating a sim compiles Metal shaders. The first time on a machine this takes seconds; after
that Metal's shader cache makes it fast.

| Attribute | Shape / type | Direction |
| --- | --- | --- |
| `joint_q` | `[worlds, coords_per_world]` float32 | output: joint coordinates (a free root is 7 values, a ball joint 4) |
| `joint_qd` | `[worlds, dofs_per_world]` float32 | output: joint velocities |
| `target_pos` | `[worlds, dofs_per_world]` float32 | input: drive position targets |
| `target_vel` | `[worlds, dofs_per_world]` float32 | input: drive velocity targets |
| `joint_torque` | `[worlds, dofs_per_world]` float32 | input: joint forces and torques |
| `body_position` | `[worlds, links_per_world, 4]` float32 | output: each link's body origin in the world frame (x, y, z, unused) |
| `body_rotation` | `[worlds, links_per_world, 4]` float32 | output: each link's orientation, a unit quaternion (x, y, z, w) |
| `worlds`, `coords_per_world`, `dofs_per_world`, `links_per_world`, `dt`, `substeps` | int / float | |
| `time`, `substep_count` | float / int | since creation or the last `set_state` |

All seven buffers are `Buffer` objects. The body poses are forward kinematics of `joint_q`,
written on the GPU at the end of every step (and for the reset state by `reset`, `set_state` and
creation); links are in model order. Their `float4` layout is what the renderer reads, which is how
`steel_metal.viewer` draws a live `Sim` without copying (Documentation/Viewer.md). `sim.model` is
the `Model` the sim was built from. A `Buffer` exposes the same memory in three ways:
`numpy()` returns an ndarray view (read-only for outputs), `mlx()` returns an `mlx.core` array,
and `__dlpack__` serves any DLPack consumer on the Metal device, or on the CPU when
`dl_device=(1, 0)` is requested.

### Stepping

`sim.step(substeps=None, **inputs)` advances every world by `substeps` solver substeps of `dt`
(the sim's default if you pass none). Inputs are held constant across those substeps, which is
how decimation works. Everything runs as one GPU command buffer, and the call blocks until it
completes. Keyword inputs (`target_pos=`, `target_vel=`, `joint_torque=`) are applied first, and
`sim.set_inputs(**inputs)` does the same thing without stepping:

- A numpy-compatible value is copied into the input buffer with one host memcpy. Scalars and
  broadcastable shapes are accepted.
- An MLX array (float32, shape `[worlds, dofs]`) is evaluated, and its MTLBuffer is *bound* to
  the next step. That step copies it on the GPU, inside its own command buffer, into the input
  buffer and from there into the solver. Nothing goes through the CPU. A non-contiguous array is
  made contiguous first.
- Writing into `sim.joint_torque.numpy()` directly also works. Inputs persist until you change
  them.

### Reset

`sim.reset(mask=None)` takes a mask of length `worlds` (bool, 0/1, numpy or MLX), or `None` for
every world. For the masked worlds it restores:

- `joint_q` and `joint_qd` to the *reset state*: the model's initial state (zero joint angles,
  zero velocity, the root pose for free joints), or whatever the last `set_state` gave.
- All solver history: warm-start impulses, contact and limit impulses, friction anchors, the
  integrator's adaptive state, and broken closures.

When `reset` returns, `joint_q` and `joint_qd` already show the reset state. The solver applies
the reset on the GPU at the start of the next step, before anything else runs, so nothing can
observe the difference. Unmasked worlds are untouched. Controls are inputs you own, so reset
leaves them alone; set them for the next step as usual. `time` and `substep_count` keep
counting.

`sim.set_state(joint_q, joint_qd=None)` replaces the state of every world and makes it the new
reset state. It also clears all solver history, any pending reset, a failed status, `time` and
`substep_count`. Use it for custom initial states, and to recover after an error.

This matches Newton's `reset(world_mask)` in what it restores: initial coordinates and
velocities plus cleared solver history, for the masked worlds only. Workstream C pins the exact
semantics down in conformance tests.

### Errors

Every error is a `steel_metal.SteelError`. Each maps one C status code:

| Exception | When | State afterwards |
| --- | --- | --- |
| `InvalidArgumentError` (also a `ValueError`) | Bad model, shape, dtype, mask length, non-finite `set_state`, closed sim | Unchanged |
| `UnsupportedModelError` | A valid model beyond a Metal kernel limit (more than 32 joints or 64 DOFs in one articulation; a free root counts 6) | No sim is created |
| `CapacityError` | Constraint rows exceeded `max_rows_per_world`. The message names the worlds, as `emitted/demanded`. | The sim is failed |
| `NonFiniteStateError` (also a `FloatingPointError`) | The step produced NaN or infinite state. The message names the worlds. | The sim is failed |
| `SimFailedError` | You stepped a failed sim | Call `set_state` |
| `MetalError` | Device, allocation, shader or command failure | |

After a `CapacityError` or `NonFiniteStateError`, the output buffers show the state the step
produced, so you can inspect it.

### Determinism and seeds

The simulator has no random number generator and takes no seed. Randomness belongs to the
experiment: draw initial states and actions with `mx.random` or numpy under your own seed, and
pass them in with `set_state` and the inputs. With the serial solve mode, the same inputs on the
same machine and build give bitwise-identical trajectories. Each world depends only on its own
inputs, so changing one world's actions leaves every other world bitwise unchanged. The tests
check both properties.

What is not guaranteed: bitwise equality across GPU families or OS and driver versions, or
between serial and colored mode. Colored mode reduces in parallel, and with
`concurrentContactsPerBody > 1` it accumulates atomically, which is not reproducible.
`step(substeps=4)` and four `step(substeps=1)` calls agree to within float rounding (the test
uses 1e-6). Bitwise equality is not promised, because inputs are re-applied at each call.

## Zero-copy ownership rules

All seven buffers are allocated by the sim. They are shared-storage MTLBuffers, so the CPU address
and the Metal buffer are the same memory on Apple silicon, and they never move while the sim
exists.

1. **Lifetime.** A numpy view, MLX array or DLPack capsule keeps the sim's memory alive, even
   after `sim.close()` or `del sim`. A closed sim refuses new calls.
2. **Outputs** (`joint_q`, `joint_qd`, `body_position`, `body_rotation`) are written only during `step`, `reset` and `set_state`,
   and are stable between those calls. Views see new values in place: there is nothing to
   re-fetch after a step.
3. **Inputs** (`target_pos`, `target_vel`, `joint_torque`) are yours. Write them any time you
   are not inside a sim call. The sim reads them at the start of `step`, and writes them only
   when it copies a bound MLX input into them.
4. **MLX evaluates lazily.** An MLX expression over a sim view reads the memory when it is
   *evaluated*, not when it is written. Evaluate what you need (`mx.eval`) before the next
   `step`, `reset` or `set_state`, and do not use `mx.async_eval` on expressions that read sim
   views across those calls.
5. **Views alias, copies snapshot.** In MLX, `q[:, 0]`, `reshape`, `astype(float32)`,
   `mx.contiguous` and `mx.stop_gradient` return arrays that still point at the sim's memory, so
   they change at the next step. Arithmetic (`q * 1`) and `mx.array(q)` copy. Snapshot anything
   you store in a rollout buffer.
6. **MLX never writes sim memory.** MLX arrays are immutable. `x[:] = ...` and `x += ...` build
   new buffers, and MLX 0.32 does not donate an imported buffer to an op's output. Both are
   tested. `Buffer.mlx()` also keeps one reference cached, so donation could not happen even if
   MLX started allowing it. To write actions from MLX, pass the array to `step` / `set_inputs`.
7. **One thread per sim.** No call on a sim is thread-safe. Different sims can run on different
   threads.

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
  MLX's MTLBuffer from the array's own DLPack export and copies it on the GPU inside the step.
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
        self.sim = sm.Sim(model, worlds=num_envs, dt=dt, substeps=decimation)
        self.num_envs, self.horizon = num_envs, horizon
        self.q, self.qd = self.sim.joint_q.mlx(), self.sim.joint_qd.mlx()
        self.t = mx.zeros(num_envs, dtype=mx.int32)
        self.key = mx.random.key(seed)

    def _obs(self):
        return mx.concatenate([self.q, self.qd], axis=1)   # copy: safe to keep

    def reset(self, *, seed=None):
        if seed is not None:
            self.key = mx.random.key(seed)
        self.key, sub = mx.random.split(self.key)
        q0 = mx.random.uniform(-0.1, 0.1, self.q.shape, key=sub)
        self.sim.set_state(np.array(q0))                  # new reset state for every world
        self.t = mx.zeros(self.num_envs, dtype=mx.int32)
        return self._obs(), {}

    def step(self, action):
        self.sim.step(joint_torque=action)
        self.t = self.t + 1
        reward = -mx.sum(self.q * self.q, axis=1)
        terminated = mx.abs(self.qd).max(axis=1) > 50.0
        truncated = self.t >= self.horizon
        done = terminated | truncated
        final_obs = self._obs()                          # before reset, for bootstrapping
        mx.eval(reward, done, final_obs)
        self.sim.reset(done)                             # same-step autoreset
        self.t = mx.where(done, 0, self.t)
        return self._obs(), reward, terminated, truncated, {"final_obs": final_obs}
```

## Deliberately left out

- **Contact forces, body velocities (maximal state).** Body poses are exposed
  (`body_position`, `body_rotation`); body velocities and contact forces are not yet.
- **Observations, rewards and terminations computed in the simulator.** Those belong to the
  experiment, in MLX. The core's GPU callbacks (`beforeStep` / `afterStep` / `afterReset`)
  could fuse them into the step later without changing this API.
- **Simulator-side automatic reset.** The core supports a mask written on the GPU in `afterStep`
  and applied immediately. The Python API keeps reset explicit (`reset(done)` after `step`),
  because a mask computed in MLX already costs one evaluation.
- **Per-world parameters (domain randomization of masses, gains, gravity).** The model is
  immutable once a sim exists.
- **Selecting a subset of worlds to step, CPU fallback, a scene loader, a gym adapter, async
  stepping.** These are either out of scope (the adapter) or depend on other workstreams (the
  scene loader). Rendering is the optional `steel_metal.viewer` module, built from `Viewer/`
  (Documentation/Viewer.md).
- **Changing gains or solver options at runtime.** Create a new sim.

## C ABI

`Sources/SteelC/CSteel/include/steel.h` is the full contract. In short:

```c
steel_model_create / destroy / set_gravity / begin_articulation / add_link(steel_link_desc)
steel_sim_create(model, steel_sim_desc{worlds, dt, solve_mode, iterations, ...}, &sim) / destroy
steel_sim_get_info(sim, &info)                       // worlds, widths, dt, time, substep_count
steel_sim_get_buffer(sim, STEEL_BUFFER_*, &buffer)   // JOINT_Q ... BODY_ROTATION; data, byte_length, mtl_buffer, byte_offset,
                                                     // dtype, ndim, shape[4], strides[4], writable
steel_sim_bind_device_input(sim, id, mtl_buffer, byte_offset, byte_length)   // one-shot GPU source
steel_sim_step(sim, substeps)
steel_sim_reset(sim, uint8 mask[worlds] or NULL, count)
steel_sim_set_state(sim, q, q_count, qd, qd_count)
steel_version_string / steel_abi_version / steel_last_error_message (thread-local)
```

Opaque handles are used throughout, and no Swift type crosses the boundary. Structs carry
`struct_size`, so the ABI can grow without breaking callers. Every fallible call returns a
`steel_status` code. Only `Sources/SteelC/Swift/Core.swift` imports the solver modules.

## Limits of the vertical slice

These come from what the core exposes today (`FPGSResidentSolver`). They are the core changes
this API needs next:

1. **No collision on the resident path.** `FPGSResidentSolver` requires a
   `RigidContactMetalProducer`, and no producer exists in this repository: the AVBD pipeline that
   provided one was not imported. For now the C layer passes a producer that never emits a
   contact. That covers articulations without collision, but a box on a ground plane does not
   work yet. Needed: a resident producer for the solver's analytic primitives, or the
   scene-format collision pipeline.
2. **State buffers are reachable only inside run callbacks.** `FPGSResidentState` is documented
   as not escaping its callbacks. So the C layer owns separate observation and control buffers,
   and copies them on the GPU inside each step: controls into the solver before the first
   substep, `q`/`qd` out after the last. That costs two small blits per step. Needed: public,
   persistent access to the resident `q`, `qd` and `controls` buffers, with the same
   between-runs host-access rule. Then the sim's own state would be the shared buffer.
3. **No reset without a step.** The resident reset kernel runs only at the start of `run`.
   `reset()` therefore queues the mask for the next step, and publishes the reset state to the
   observation buffers from the host copy of the reset state it holds. Needed:
   `FPGSResidentSolver.reset(mask:)`, which would encode the reset kernel and pose publication
   without advancing physics.
4. **Reset state is set for all worlds at once.** `upload(_:)` is the only way to set the reset
   snapshots, and it replaces every world's state and history. Needed: per-world reset-state
   writes, for initial states randomized per world without disturbing running worlds.
5. **One bad world fails the whole sim.** After a non-finite or capacity error, the resident
   solver refuses to run until `upload`. Needed: a recovery path that resets only the failing
   worlds.
6. **Shader location.** `Bundle.module` resolves the shader bundle next to the main executable,
   or at the absolute build path compiled into the library. A relocated `libSteelC.dylib`, such
   as one inside a wheel, needs the shaders embedded or passed in explicitly.
