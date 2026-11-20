# Conformance: Newton `SolverSteel` goldens

Golden trajectories of small scenes, stepped by the reference implementation of Steel
(`newton.solvers.SolverSteel`) on CPU, for steel-metal to replay. Newton is the spec.

| | |
| --- | --- |
| Newton | `skild-ai/newton`. The driven four-bar, both floating-base landings and the four-world drop use `8e248b653e8f5ca92eb6c2109cb8614181c9757f`. The other fixtures retain `a7a32688f162d7fc6b2933b9beccca0d9321d5ab`. |
| Warp | `warp-lang 1.19.0`, CPU device (`"cpu"`, arm64). Warp has no Metal backend, so Newton runs on CPU here |
| Python | CPython 3.12.14, numpy 2.5.4, scipy 1.18.1 (scipy only for the convex hulls in `scene.json`) |
| Machine | Apple M5, macOS (Darwin 25.6.0) |

Every `golden.json` records these versions (`versions`) as well.

## Files

| File | Purpose |
| --- | --- |
| `golden_scenes.py` | The scenes: builders, initial states, per-scene solver options, events |
| `export_golden.py` | Steps every scene and writes `golden/<scene>/` |
| `scene_export.py` | Writes the steel-webgpu scene folder (adapted from steel-webgpu `tools/newton_export.py`, see its header) |
| `functional_workloads.py` | Runs public-API feature pairs for a pushing arm, four-bar, spring-damper and applied load, with physical checks and per-frame timing |
| `check_golden.py` | Checks the structure of every golden and that a rerun reproduces it |
| `tolerance_study.py` | Perturbation study; writes `tolerance_study.json` (raw numbers) and `tolerances.json` |
| `tolerances.json` | Per-scene tolerances for a float32 implementation (machine readable) |
| `RESET.md` | Newton's reset semantics, the browser port's reset, and the proposed steel-metal reset API |
| `requirements.txt` | Exact package set of the environment that produced the goldens |

## Regenerate

From `Conformance/` (uv at `~/.local/bin/uv`; the `.venv` is git-ignored):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python export_golden.py        # all scenes (about 25 s, first run compiles Warp kernels)
.venv/bin/python check_golden.py         # structure + bitwise rerun; exit status 1 on failure
.venv/bin/python tolerance_study.py      # optional: re-derive tolerances.json (about 40 s)
```

`export_golden.py box_drop chain` exports selected scenes and `--out DIR` writes elsewhere.
`check_golden.py --no-rerun` checks structure only. `--tolerant` judges the rerun by
`tolerances.json` instead of bitwise, which is the rule it applies by itself when the installed
Newton commit or Warp version differs from the golden's.

## Scenes

All scenes: Z up, gravity (0, 0, -9.81) m/s^2, `dt = 1/240` s (the browser's 60 fps x 4 substeps),
240 steps (1 s), shape contact gap 0.01 m. Sizes are the whole folder.

| Scene | Content | Bodies / worlds | Max contacts | Size |
| --- | --- | --- | --- | --- |
| `box_drop` | 0.2 m box (8 kg), yawed 0.3 rad, dropped from 0.3 m onto the ground plane, lands at about step 48 and rests | 1 / 1 | 4 | 106 KiB |
| `incline_stick` | 0.1 m box (0.5 kg) 1 mm above a static 20 deg slab (a box shape on the world body), mu 0.8 > tan 20 deg: settles and sticks | 1 / 1 | 4 | 107 KiB |
| `incline_slip` | Same with mu 0.2: slides at 1.51 m/s^2 (1.51 m/s after 1 s) | 1 / 1 | 4 | 107 KiB |
| `chain` | 4 revolute links (0.2 m, axis y) on a fixed base at 1 m, released from q = (0.5, -0.3, 0.2, 0.1); no contacts, no limits | 4 / 1 | 0 | 85 KiB |
| `chain_limits_drive` | Same chain with limits (-0.2, 0.6), (+-0.35) x 3 and implicit PD drives (ke 20, kd 0.5, targets +-0.3), starting outside two limits with joint velocities | 4 / 1 | 0 | 85 KiB |
| `driven_four_bar` | Powered crank, 40 cm coupler and passive rocker joined by a ball closure. 720 steps (3 s), 0.6 rad crank target | 3 / 1 | 0 | 212 KiB |
| `floating_base` | Box torso on a free joint with two limited revolute capsule legs, thrown (0.3 m/s, 1.5 rad/s) onto the ground; default `articulated_contact_response="immediate"` | 3 / 1 | 4 | 141 KiB |
| `floating_base_propagation` | Same with `articulated_contact_response="propagation"`, `solve_mode="colored"` | 3 / 1 | 4 | 141 KiB |
| `multi_world` | 4 worlds of {free box dropped on the shared ground plane, 2-link chain}, all at the same place, different initial state per world | 12 / 4 | 16 | 518 KiB |
| `reset_worlds` | 4 worlds of {box resting on the slab, 2-link chain}; after step 120, worlds 1 and 3 get their initial state back and `SolverSteel.reset(state, world_mask)` | 12 / 4 | 16 | 521 KiB |
| `box_slide` | 0.3 x 0.2 x 0.1 m box thrown along the ground at (1.5, 0.6) m/s spinning 0.8 rad/s, mu 0.5: slides to rest | 1 / 1 | 4 | 106 KiB |
| `box_slide_point` | `box_slide` with point friction (`friction_anchor_beta=0`) | 1 / 1 | 4 | 106 KiB |
| `box_slide_shared` | `box_slide_point` with `contact_shared_anchor=True` | 1 / 1 | 4 | 106 KiB |
| `box_spin` | the same box spinning at 4 rad/s about the vertical on the ground: stopped by the patch anchors' couple | 1 / 1 | 4 | 106 KiB |
| `incline_combine` | 10 cm box (mu 0.2) on the 20 deg slab (mu 0.8), `friction_combine="min"`: slides | 1 / 1 | 4 | 107 KiB |
| `bounce` | 0.1 m sphere, restitution 0.6 on a ground of restitution 0.6, dropped from 0.3 m moving at 0.5 m/s | 1 / 1 | 1 | 55 KiB |

Total 2.5 MB. The contact arrays are most of each folder.

### Solver options

Every scene passes `iterations=12, enable_joint_limits=True` plus the per-scene options above;
everything else is the constructor default. `golden.json` holds both the passed options
(`solver_options`) and every constructor option as read back from the solver
(`solver_options_effective`). Defaults that matter for a reimplementation:

- `solve_mode="serial"`, `articulated_contact_response="immediate"`, `drive_mode="augmented"` (implicit PD in the mass matrix);
- `baumgarte=0.2`, `cfm=1e-6`, `relaxation=1.0`, `contact_regularization=0`, `velocity_iterations=0`;
- `friction_mode="fixed_normal"` with persistent friction patches (`friction_anchor_beta=None` gives 0.2), `friction_combine="average"`;
- `contact_warmstart=False`, `enable_restitution=True` but every restitution coefficient is 0;
- `contact_speculative_scale=1.0`, `joint_limit_activation_gap=None` (speed-aware gap);
- free bodies and floating bases get Steel's built-in angular damping of 0.05 1/s (`w *= max(1 - 0.05 dt, 0)`),
  linear damping 0. `scene.json` writes the effective per-body values into `bodies.angular_damping` / `linear_damping`.

Collision: `newton.CollisionPipeline(model, deterministic=True)`, everything else default (contact
reduction on, contact matching off, so the pipeline has no history between steps). Control:
`model.control()`, constant. Drive targets and gains come from the model, `joint_f = 0`.

The step loop (`golden.json` `step_loop`), for k = 1..steps:

```
pipeline.collide(state[k-1], contacts)      # contacts of row k
state[k-1].clear_forces()
solver.step(state[k-1], state[k], control, contacts, dt)
events with after_step == k                 # reset_worlds only
record row k
```

## Golden folder layout

`golden/<scene>/` holds:

- `scene.json` + `scene.bin`: the scene in the steel-webgpu folder format, with the initial state of
  row 0. Additions to the original format, which the browser ignores: `joints.qd` (initial joint
  velocities), `bodies.angular_damping`/`linear_damping` (always present), `shapes[].box` (half
  extents), `worlds` (`count` and the world of every body, joint, articulation and shape, `-1` =
  global), and `gravity`/`fps`/`substeps`/`solver` set from the golden run (`solver` holds the
  passed options, `iterations` and `substeps`).
- `golden.json`: the index described below.
- `trajectory.bin`: every array of the run, concatenated.

### golden.json

| Key | Content |
| --- | --- |
| `format_version` | 1 |
| `versions` | `newton` {version, url, commit}, `warp`, `numpy`, `python`, `platform`, `device` |
| `dt`, `fps`, `substeps`, `steps`, `gravity` | Time step [s] (= 1 / (fps x substeps)), number of steps, gravity [m/s^2] |
| `solver_options`, `solver_options_effective`, `collision_pipeline`, `control`, `step_loop` | See above |
| `events` | `[{"after_step": 120, "type": "reset", "worlds": [1, 3]}]` for `reset_worlds`, else empty |
| `counts` | `world_count`, `body_count`, `joint_count`, `joint_coord_count`, `joint_dof_count`, `articulation_count`, `shape_count` |
| `body_world`, `joint_world`, `joint_type`, `joint_q_start`, `joint_qd_start`, `body_label`, `joint_label` | Model layout (`joint_*_start` have `joint_count + 1` entries) |
| `trajectory` | `file`, `byte_order` ("little"), `sha256` of the file, `arrays`: list of {`name`, `dtype` ("float32" or "int32"), `shape`, `offset`, `nbytes`} |
| `self_checks` | `world_independence` (multi_world) and `reset_replay` (reset_worlds) results, see Determinism |

### trajectory.bin

Raw little-endian arrays, C order, each starting at a 16-byte aligned `offset` (zero padding in
between). To read one without third-party code, take `nbytes` bytes at `offset` and reinterpret as
`Float32` / `Int32` with the given `shape`. T = `steps`; row 0 is the initial state, row k the state
after step k (after any event of step k).

| Array | dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `joint_q` | float32 | [T+1, joint_coord_count] | Joint coordinates, Newton layout (`joint_q_start`) |
| `joint_qd` | float32 | [T+1, joint_dof_count] | Joint velocities (`joint_qd_start`) |
| `body_q` | float32 | [T+1, body_count, 7] | Body frame pose in world: px, py, pz, qx, qy, qz, qw |
| `body_qd` | float32 | [T+1, body_count, 6] | vx, vy, vz (COM velocity, world), wx, wy, wz (world) |
| `contact_count` | int32 | [T+1] | Rigid contacts used by step k (row 0 = 0) |
| `contact_shape0`, `contact_shape1` | int32 | [T+1, C] | Shape indices into the model's shapes (`scene.json` `shapes[].sid`); -1 pads rows beyond the count |
| `contact_point0`, `contact_point1` | float32 | [T+1, C, 3] | Contact point on shape 0 / 1 in its **body** frame [m] |
| `contact_offset0`, `contact_offset1` | float32 | [T+1, C, 3] | Friction-anchor offset in the body frame (normal x (radius + margin)) |
| `contact_normal` | float32 | [T+1, C, 3] | Unit normal from shape 0 to shape 1, world |
| `contact_margin0`, `contact_margin1` | float32 | [T+1, C] | Surface thickness (effective radius + margin) [m] |

C is the run's maximum contact count (at least 1). Contacts are Newton's, so a mismatch in the
solved trajectory can be traced to collision or to the solve. The contact arrays describe the
contacts of row k computed from row k-1; replaying them is optional.

### Conventions

- SI units: m, kg, s, rad. Z up. Quaternions are **xyzw** (Warp order) in `body_q`, free-joint
  `joint_q` and `scene.json`.
- `body_q` is the pose of the body frame, not the COM (`scene.json` `bodies.com` gives the COM in the
  body frame; every golden body has its COM at the body origin).
- Joint coordinates (`joint_type` values: `scene.json` `joint_type_names`; FREE = 4, REVOLUTE = 1):
  REVOLUTE has 1 coordinate [rad] and 1 DOF [rad/s]. FREE has 7 coordinates (position, quaternion
  xyzw) and 6 DOFs (linear, angular). Per Steel's docstring, free-joint `joint_qd` is
  `(v_com, omega)` in the frame of the joint's parent anchor `joint_X_p`, which is the world here
  (identity anchors). Free joint `joint_q` with identity anchors equals the child's `body_q`.
- Body and joint coordinates are two views of one state. Steel's state is `joint_q`/`joint_qd`; after
  every step it publishes `body_q`/`body_qd` with forward kinematics. Compare both:
  joint coordinates test the solver, body coordinates also test its kinematics.
- Worlds: `replicate` lays the model out world by world. The bodies, joints, coordinates and DOFs
  of world 0 come first, then world 1, and so on. Global entities have world -1; here that is only
  the shared ground plane of `multi_world` (a shape on body -1). Use `body_world`, `joint_world` and
  `joint_*_start` to slice a world; worlds do not collide with each other even when they overlap in
  space, as in `multi_world`.

## Determinism

All measured with `check_golden.py` and the exporter's self-checks:

- **Rerun:** a fresh process reproduces every array of every golden **bitwise** (max abs diff 0.0).
  Warp's CPU kernels run one thread per world in a fixed order and the collision pipeline runs with
  `deterministic=True`.
- **World independence** (`multi_world`): each world of the 4-world batch equals the same world
  simulated as a 1-world model, **bitwise**, for all 240 steps.
- **Reset** (`reset_worlds`): the reset worlds replay their first 120 steps bitwise, and the other
  worlds are bitwise equal to a run without the reset. Skipping `SolverSteel.reset` (state written
  back only) leaves up to 9.9e-7 m / 3.8e-4 m/s of carried friction-anchor history. See `RESET.md`.

## Tolerances for a Metal float32 implementation

### What can be expected

A second float32 implementation will not reproduce Newton bitwise. Summation order, FMA contraction,
`sqrt`/`sin`/`cos`/`atan2`, the order of contacts and Gauss-Seidel rows, and the 12-iteration PGS
cutoff all differ. Bitwise equality is therefore the wrong target. The question is how far
float32-sized differences carry. `tolerance_study.py` measures it on Newton itself, three seeds per
disturbance:

- `start`: the initial `joint_q`/`joint_qd` moved by U(-1e-7, 1e-7), about 1 ulp at 1 m;
- `every_step`: after every step `x -> x (1 + U(-1e-7, 1e-7)) + U(-1e-8, 1e-8)` on
  `joint_q`/`joint_qd`, a stand-in for per-step round-off of another implementation.

A float64 reference run was not possible. Newton's Steel kernels are float32 throughout and have no
float64 switch.

Max deviation from the unperturbed run over steps 0..h, `every_step` disturbance (`tolerance_study.json` has every window and both modes):

| Scene | h | pos [m] | rot [rad] | v [m/s] | w [rad/s] | joint_q | joint_qd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| box_drop | 240 | 1.9e-7 | 5.9e-7 | 3.7e-5 | 1.7e-4 | 1.9e-7 | 1.4e-4 |
| incline_stick | 240 | 1.5e-6 | 2.7e-6 | 3.0e-4 | 7.6e-4 | 1.4e-6 | 7.6e-4 |
| incline_slip | 240 | 8.1e-6 | 3.4e-6 | 1.3e-3 | 5.0e-4 | 7.6e-6 | 1.2e-3 |
| chain | 240 | 3.9e-6 | 6.8e-6 | 8.2e-6 | 5.3e-5 | 5.9e-6 | 8.2e-5 |
| chain_limits_drive | 240 | 6.7e-7 | 1.1e-6 | 1.3e-5 | 8.6e-5 | 7.9e-7 | 1.3e-4 |
| floating_base | 60 | 8.3e-7 | 4.3e-6 | 6.2e-5 | 4.8e-4 | 2.4e-6 | 5.1e-4 |
| floating_base | 240 | **7.1e-4** | **6.8e-3** | **7.3e-2** | **6.8e-1** | 6.8e-3 | 6.7e-1 |
| floating_base_propagation | 240 | 1.4e-4 | 1.5e-3 | 3.8e-2 | 3.5e-1 | 1.4e-3 | 3.5e-1 |
| multi_world | 240 | 1.0e-5 | 3.9e-5 | 4.8e-4 | 4.4e-3 | 1.2e-5 | 3.7e-3 |
| reset_worlds | 240 | 1.6e-6 | 8.2e-6 | 2.9e-4 | 7.3e-4 | 9.0e-6 | 7.0e-4 |

The `start` disturbance gives the same picture (`box_drop` 1.7e-7 m, `floating_base` 5.5e-3 m at
step 240). Four conclusions:

1. **Positions are tight, velocities are not.** Positions agree to 1e-7 to 1e-5 m. Velocities of
   bodies in contact scatter by 1e-4 to 1e-3 m/s even when the body rests: with 12 PGS
   iterations the contact and friction impulses are not converged, and a 1e-7 change moves the
   unconverged remainder. Velocity tolerances must be about 100x looser than position tolerances.
2. **Error stays bounded in dissipative scenes.** Resting boxes, the damped drive chain and the
   sticking slab do not drift: the deviation at step 240 equals the one at step 60.
3. **Some scenes are chaotic at float32 round-off.** `floating_base` (a tumbling articulated body
   with intermittent contacts) is reproducible to 1e-6 m for the first 60 steps, then the landing
   amplifies differences to millimetres and radians per second. A free-running comparison is only
   meaningful up to its `horizon`. The propagation variant is less sensitive but still diverges.
   Before tilting world 0's box, `multi_world` showed the same thing: a box landing nearly flat on an
   edge picks a slightly different slide (1.6e-4 m).
4. **One step is at round-off.** A single step from the same state differs by the injected noise
   (1e-7) plus at most a few 1e-6. A one-step mismatch above the `one_step` tolerances is a bug,
   not round-off.

### Proposed tolerances (`tolerances.json`)

Per scene: `horizon` = the longest window (from 1, 10, 60, 120, 240) whose `every_step` position
deviation stays at most 1e-4 m; `accumulated` = 10 x the observed maximum over that window, rounded
up to 1, 2 or 5 x 10^n, with floors of 1e-6 (m, rad, joint_q) and 1e-5 (velocities); `one_step` =
the same rule applied to the 1-step window. The metrics are those of `check_golden.diff_series`:
`body_pos` = max over bodies of |p_a - p_b|, `body_rot` = angle of q_a^-1 q_b, `body_lin_vel` /
`body_ang_vel` = norm of the difference of the linear / angular part of `body_qd`, `joint_q` /
`joint_qd` = max abs difference over entries.

| Scene | horizon | pos [m] | rot [rad] | v [m/s] | w [rad/s] | joint_q | joint_qd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| box_drop | 240 | 2e-6 | 1e-5 | 5e-4 | 2e-3 | 2e-6 | 2e-3 |
| incline_stick | 240 | 2e-5 | 5e-5 | 5e-3 | 1e-2 | 2e-5 | 1e-2 |
| incline_slip | 240 | 1e-4 | 5e-5 | 2e-2 | 5e-3 | 1e-4 | 2e-2 |
| chain | 240 | 5e-5 | 1e-4 | 1e-4 | 1e-3 | 1e-4 | 1e-3 |
| chain_limits_drive | 240 | 1e-5 | 2e-5 | 2e-4 | 1e-3 | 1e-5 | 2e-3 |
| floating_base | 120 | 5e-5 | 5e-4 | 1e-2 | 5e-2 | 5e-4 | 5e-2 |
| floating_base_propagation | 120 | 5e-5 | 2e-4 | 5e-3 | 2e-2 | 2e-4 | 2e-2 |
| multi_world | 240 | 1e-4 | 5e-4 | 5e-3 | 5e-2 | 2e-4 | 5e-2 |
| reset_worlds | 240 | 2e-5 | 1e-4 | 5e-3 | 1e-2 | 1e-4 | 1e-2 |
| box_slide | 240 | 5e-6 | 5e-6 | 2e-4 | 2e-4 | 5e-6 | 2e-4 |
| box_slide_point | 240 | 1e-5 | 5e-6 | 2e-4 | 5e-4 | 1e-5 | 5e-4 |
| box_slide_shared | 240 | 1e-5 | 5e-6 | 2e-4 | 5e-4 | 1e-5 | 5e-4 |
| box_spin | 240 | 1e-6 | 5e-6 | 1e-4 | 1e-3 | 2e-6 | 1e-3 |
| incline_combine | 240 | 1e-4 | 5e-5 | 2e-2 | 5e-3 | 1e-4 | 2e-2 |
| bounce | 240 | 5e-6 | 5e-5 | 1e-3 | 5e-4 | 2e-5 | 1e-3 |

`one_step` is 1e-6 to 5e-6 for positions and 1e-5 to 5e-5 for velocities in every scene
(`tolerances.json`).

How to use them in steel-metal:

- **Free-running replay** (all scenes): start from row 0 and step; compare every row up to `horizon`
  against `accumulated`. After the horizon of a chaotic scene, check only coarse outcomes, for example
  that the body comes to rest above the ground and every value stays finite.
- **One-step (teacher-forced) replay**: load row k, step once, compare with row k+1 against `one_step`.
  This is exact only for scenes without solver history: `chain` and `chain_limits_drive`. Contact
  scenes carry friction-patch anchors from step to step (warm start is off), so a teacher-forced
  contact step also needs the anchors, which the goldens do not export.
  Use one-step replay first, to localize a bug to a single step.
- **Contacts**: compare the solver with Newton's contacts (the `contact_*` arrays) before relying on
  steel-metal's own collision; contact sets differ by construction (counts, reduction, order).
- **Reset and world independence**: a tolerance cannot detect them (see Determinism). Test them
  inside steel-metal: bitwise (or 1 ulp) equality between a batch and its single worlds, and between
  a reset world and its own first steps.
- **Newton reruns elsewhere** (`reproduce` in `tolerances.json`, the same values as `accumulated`):
  another CPU or another Warp/LLVM build can change FMA contraction and so the last bits.
  `check_golden.py` then applies `reproduce` up to `horizon`.

These numbers measure the problem's sensitivity, not an implementation's error. If Metal exceeds them
on a non-chaotic scene, look for a real difference (row order, a missing term, a different
convention) before widening a tolerance.

## Not covered

### Rejected by Newton's CPU path

From `solvers/steel/cpu_fallback.py:32-56` (`reject_cpu_unsupported_features`) and the class docstring
(`solver_steel.py:1553-1559`, constructor `:2089-2091`). On CPU these raise, so no golden covers them:

- `nesterov_momentum=True` (NotImplementedError);
- `contact_compliance=True` (NotImplementedError);
- `friction_mode` other than `"fixed_normal"`: `"bisection"`, `"bisection_desaxce"`, `"coulomb_newton"` (NotImplementedError);
- `enable_joint_friction=True`, dry joint friction and load-dependent joint friction (NotImplementedError);
- free-rigid torsional and rolling friction: `steel:condim >= 4` on a shape, or
  `free_rigid_torsional_friction` / `free_rigid_rolling_friction` (NotImplementedError);
- contact torsion: a positive `steel:min_torsional_patch_radius` on a shape, either preparation path (ValueError);
- `enable_sleeping=True` together with `solve_mode="colored"` (NotImplementedError).

Also not covered: **the CUDA colored sweep**. On CPU `solve_mode="colored"` runs the serial propagation
sweep (Newton warns: "its row order and results differ from CUDA"). `floating_base_propagation`
therefore pins down the propagation response in serial order, not the colored order of a GPU.
The native colored Metal replay compares this landing through step 120. Its scene, solver options
and input state are unchanged. Its reference trajectory comes from Newton commit
`8e248b653e8f5ca92eb6c2109cb8614181c9757f`. To reproduce it, install that Newton revision
in the reference environment and run `python export_golden.py floating_base_propagation`.
The serial `floating_base` and `multi_world` trajectories also come from this revision.
Regenerate them with `python export_golden.py floating_base multi_world`. Newton added
a nearest-to-touching condition to friction anchors after the original `a7a32688`
export. Over the tested horizons the two reference revisions differ by 2.50 mm
and 16.99 mm in maximum body position, respectively. The existing per-channel
tolerances and horizons apply to the refreshed fixtures. The serial CPU and Metal
solvers retain a touching corner's anchor when a separated corner belongs to another
patch. They resolve the projected long axis of a nearly horizontal square from its
face normal to keep roundoff from switching two support edges to diagonal corners.

The driven four-bar uses the same Newton revision. Its full three-second trajectory records the motion of the powered crank, coupler and passive rocker. Native replay checks a 2 mm maximum body-position difference, 0.015 rad attitude/joint error and separate velocity bounds. The public-API test measures the distance between the closure anchors, then releases the same bearing to check that the rocker stops following the crank. Each fixture records its producer in its own manifest.

### Welded four-bar and body reaction forces

The `test_link_break` model from pinned Newton `8e248b6` uses a shadow coupler and a fixed loop. The exporter checks the reference crank angle against the upstream analytic solution, then saves all four body positions, joint speeds and parent wrenches for 250 steps. The Metal comparison resolves each link by name and reports maximum errors across the whole trajectory. Run the first command with the pinned CPU Newton environment and the second with the Steel Metal Python environment.

```sh
python Conformance/check_weld_four_bar.py export /tmp/steel-weld-four-bar
Tools/gpu_lock.sh python Conformance/check_weld_four_bar.py compare /tmp/steel-weld-four-bar
```

### Public-API workload pairs

With the Python package and release library configured, run from the repository root:

```sh
Tools/gpu_lock.sh python Conformance/functional_workloads.py four-bar --mode colored --worlds 2 --feature on
```

Repeat with `--feature off` and with `--mode serial`. Both runs use the same geometry, timestep, iteration count and number of simulated frames. The JSON includes median and 95th-percentile synchronous frame time after 15 warm-up frames. Every frame contributes to the physical checks. Timing ends before reading back observations. These small scenes measure latency on the public interface. The asset benchmarks exercise larger contact sets.

| Case | Off | On | Physical measurements |
| --- | --- | --- | --- |
| `arm-push` | Park the paddle | Sweep the paddle through the box | Box displacement and support height after 4 s |
| `four-bar` | Release the closure | Engage the closure | Anchor separation, rocker travel and deviation from Newton over 3 s |
| `slider-decay` | Spring by itself | Same spring with damping | Position, velocity and retained energy over 5 s against discrete reference dynamics |
| `constant-load` | Generalized root effort | Same net force through a body wrench | Velocity in every direction against the constant-acceleration solution |

### Supported on CPU but not in these goldens

Contact warm start (needs `contact_matching` in the pipeline), `restitution_combine` other than
"average", `drive_mode="rows"`, joint velocity limits, passive springs and joint damping, BALL /
PRISMATIC / D6 / DISTANCE joints, mimic joints, weld and hinge closures, bilateral pre-elimination,
kinematic bodies, sleeping, contact regularization, velocity iterations, adhesion, shared anchors,
`update_mass_matrix_interval > 1`, a time-varying control,
spheres, cylinders and meshes, and global (world -1) articulations. Add a scene to `golden_scenes.py`
to cover one.
