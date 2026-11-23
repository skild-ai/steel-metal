# Reset semantics: Newton `SolverSteel` and the steel-webgpu port

This note fixes what a reset has to do in steel-metal. Newton is the spec. All references are to
[skild-ai/newton](https://github.com/skild-ai/newton) at commit
`a7a32688f162d7fc6b2933b9beccca0d9321d5ab` (package `newton 1.9.0.dev0`), paths relative to
`newton/_src/`. The browser port is `steel-webgpu/packages/steel-webgpu/src/sim.js`.

## 1. Newton: what `SolverSteel.reset(state, world_mask=None, flags=None)` is

`solvers/steel/solver_steel.py:3778-3868`.

**It clears solver-owned history only; it never touches the simulation state.** The docstring says
so (`:3785-3787`, "The simulation state is not modified"), `flags` is ignored (`:3815`, `:3817`) and
`state` is read only by the sleeping bookkeeping (`:3843`). Putting a world back to an initial
state is the caller's job, in this order (the order the goldens use, `Conformance/export_golden.py`):

1. write `state.joint_q` / `state.joint_qd` for the worlds being reset (Steel's state is the joint
   coordinates, class docstring `:1468-1474`);
2. `newton.eval_fk(model, state.joint_q, state.joint_qd, state, mask=<articulations of those worlds>)`
   so that `body_q` / `body_qd` agree. The collision pipeline runs on `body_q` before the next step,
   so skipping this gives one step of contacts at the old poses;
3. `solver.reset(state, world_mask)`.

### The mask

`world_mask` is a `wp.array(dtype=wp.bool)` of length `world_count + 1` on the model's device:
entries `0..world_count-1` select worlds, the last entry selects global entities (world `-1`).
`None` means everything. Validation (`core/reset.py:19-43`): a Warp array, dtype bool, 1-D, same
device, length `world_count + 1`, else `TypeError` / `ValueError`. Selection of an entity of world
`w` (`core/reset.py:12-16`): `mask[w]` for `0 <= w < world_count`, `mask[world_count]` for `w == -1`.
`SolverBase.reset` only validates the mask (`solvers/solver.py:1103-1129`).

### What every reset does, masked or not

| What | Where | Masked reset | Full reset (`None`) |
| --- | --- | --- | --- |
| Pending coupling patch-history snapshot / restore flags | `:3819-3820` | cleared (solver-wide) | cleared |
| Contact-compliance counters and status | `:3831-3834` | cleared (solver-wide, any mask) | cleared |
| Device contact-torsion input error | `:3835-3837` | cleared (solver-wide, any mask) | cleared |
| Sleeping (only with `enable_sleeping`) | `:3839-3843` | `wake_worlds(mask, state)`, see below | `wake()` |
| `constraint_overflow`, `_disabled_tree_joint`, `_joint_friction_invalid` status entries | `_reset_solver_status`, `:631-657`, launched `:3850-3864` | selected entries (`world_count + 1` layout) set False | all |
| Mass-matrix refresh request `_mass_update_requested[a] = 1` | same kernel | articulations whose world is selected | all |
| Carried kinematics `_fk_id_valid[a] = 0` (matters only with `reuse_kinematics`) | same kernel | articulations whose world is selected | all |
| Friction-patch anchors (`friction_anchor_beta > 0`, the default 0.2) | `friction_patches.py:1597-1604` -> `_reset_history`, `:1149-1169` | an anchor is invalidated (`prev.valid = 0`) when **either** of its two bodies is in a selected world (a global body is selected by the last entry) | every anchor |
| Contact warm-start impulses (`contact_warmstart=True` only, off by default) | `_clear_warmstart_history`, `:3717-3745` -> `kernels.py:6540-6566` | `prev_impulses = 0`, `prev_row_type = prev_row_parent = -1` for every row of the selected worlds, in each row family (dense, free-body, propagation). World 0's rows are also cleared when the global entry is selected and a dynamic global articulation exists, because global articulations are solved in world 0's rows | all rows |
| Re-snapshot of a checked constraint status | `:3868`, `:3870-3874` | yes | yes |

### What only a full reset does

`:3821-3830`, host-side cadence, so CUDA graphs captured earlier keep their own copy:

- `_step = 0`: the counter that drives `update_mass_matrix_interval` (`:8884`, `:9171`);
- `_last_step_dt = None`: the dt-change detector that forces a mass-matrix refresh (`:7443-7446`);
- `_buffer_index = 0`: the double-buffer schedule;
- warm-start history metadata: `_ws_history_dt = 0`, `_ws_history_generation = CONTACT_GENERATION_NONE`,
  `_ws_history_stream = 0` (the contact-generation bookkeeping that decides whether carried impulses
  can be matched at all);
- `_color_step = 0` (colored propagation sweep rotation).

A masked reset leaves these alone: "other worlds keep their refresh cadence and history" (`:3792`).

### Sleeping (`enable_sleeping=True` only)

- Full reset, `sleeping.py:143-150`: every articulation awake (and a mass refresh requested for those that
  were asleep), every body awake, and the quiet-time ages, the asleep-step counters and the
  state-change validity all zeroed.
- Masked reset, `sleeping.py:152-217`: the selected worlds' articulations are woken with age and
  asleep-step counters zeroed (`_wake_worlds`, `:672-687`), their bodies marked awake
  (`_wake_world_bodies`, `:774-780`), and their state-change history restarted from the `state`
  passed to `reset` (`last_q`, `last_qd`, `last` joint coordinates; `_restart_world_body_history`
  `:735-756`, `_restart_world_history` `:759-770`). Exception: a kinematic or prescribed body whose
  shapes can still touch a shape of an unselected island keeps its pose history, so a move made before
  the reset still wakes the islands resting on it (`:3806-3810`). Hence the state passed to `reset`
  must already be the post-reset state.

### What a reset does not touch

- The simulation state, the model and the control (see above).
- The collision pipeline and its `Contacts` buffer. With `contact_matching` enabled the pipeline keeps
  its own matching history across steps; it is not solver state. The goldens use
  `contact_matching="disabled"` (the default, and the only value Steel accepts), so the pipeline is
  stateless between steps.
- The friction-patch pose history `previous_q` (`friction_patches.py:1353`, written every step by
  `_store_history`, `:1116-1125`). It only serves to transport live anchors and every anchor of a
  selected world is already invalid.
- Row high-water marks (`row_watermark`): "accumulated since construction" (`:8558-8567`). Steel accepts
  and ignores `row_watermark`, so it keeps no such marks.
- The effective armature, materials and other construction-time or `notify_model_changed` data.

### Related: `notify_state_changed(state, world_mask=None)`

`:3747-3776`. Same mask validation; with `reuse_kinematics` on it drops the carried kinematics of the
selected worlds (otherwise a no-op). `reset` already does this for its worlds. A caller that edits
`joint_q`/`joint_qd`/`body_q` outside `step` without a reset must call it when `reuse_kinematics` is on.

### Verified on CPU (`Conformance/golden/reset_worlds`)

Four worlds of {box resting on a 20 deg slab with mu 0.8, 2-link chain}, default options (friction
patches on, warm start off). After step 120, worlds 1 and 3 get their initial `joint_q`/`joint_qd`
back, `eval_fk` with their articulation mask, then `reset(state, [F, T, F, T, F])`
(`golden.json`, `self_checks.reset_replay`):

- worlds 1 and 3 replay their first 120 steps **bitwise** (rows 120..240 == rows 0..120 of a run
  without the reset);
- worlds 0 and 2 are **bitwise** identical to a run without the reset (no cross-world leak);
- negative control, same write-back without `solver.reset`: the replay is off by up to 9.9e-7 m in
  position and 3.8e-4 m/s in velocity. The carried friction-patch anchor is the only history
  in this configuration, and it leaks into the next steps.

The leak is smaller than the trajectory tolerances in `tolerances.json`, so a golden comparison
alone cannot catch a missing anchor reset. Test reset in steel-metal by replay equality on the
Metal side itself: reset worlds must reproduce their own first steps, unselected worlds must equal
a run without the reset, both bitwise or within 1 float32 ulp.

## 2. steel-webgpu: `Sim.reset()`

`sim.js:615-625`, also called once at the end of construction (`:523`). It is a whole-simulation
rewind. There is no world mask, since the port simulates one world.

- **State is restored** from `this.initial`, the snapshot taken at build (`:504`):
  - `poses` (body poses) from the scene's `bodies.q`;
  - `vel` (free-body velocities) from `bodies.twist` (`:492-493`);
  - the whole `art` buffer from `artInit` (`:488-503`). `artInit` holds the joint coordinates `A_Q`
    (scene `joints.q`), the drive targets `A_TGT`/`A_TGTV`, and the free-root `qd` converted from the
    root body twist. Every other `art` slot is zero: integrators, sleep counters `A_SLP`, snapshots,
    load and dense-row scratch, and the qd of non-root joints (the scene format has no initial joint
    velocities).
- **Solver history is zeroed**: the whole `warm` buffer, which holds both the contact warm-start
  impulses and the friction anchors (`:515`), plus `counters` and `stats`.
- **Host clock reset**: `phase`, `time`, `frame`, `substepCount` = 0 (`phase` indexes the scene's
  target trajectory), and the mouse pick is dropped (`pick = null`).
- **Kept**: static model buffers (`statF`, `statU`), compiled pipelines, `opts` (substeps,
  iterations, warm-start scale, regularization), the solver option set, and user targets set through
  the API. Per-substep scratch (`pairs`, `contacts`, `rows`, `sched`) is not cleared because every
  substep rebuilds it.

Differences from Newton: the port restores state as part of reset (Newton leaves state to the
caller), always resets everything (Newton resets per world), and zeroes all history in one buffer
write. For a single world, "write initial state + `reset(None)`" in Newton matches the port, except
that Newton keeps the user's state choice and leaves the collision pipeline and row watermarks alone.

## 3. Recommendation for the steel-metal reset API

- `reset(worldMask)` with Newton's layout (`world_count + 1` booleans, last = global), selecting
  worlds in a device buffer so a resident GPU loop can reset without a host round trip. It clears per
  selected world: the friction anchors whose body pair touches a selected world, the warm-start
  impulses (and world 0's when the global entry is selected and global articulations are dynamic),
  the overflow/status flags, any carried kinematics or factorization (force a mass-matrix refresh),
  and the sleep state (wake, restart change history from the current state).
- A full reset (`nil` mask) additionally restarts the host cadence: step counter for the
  mass-matrix interval, last-dt detector, warm-start generation bookkeeping, color rotation.
- Keep state writes separate, as Newton does: the caller writes joint coordinates for the selected
  worlds and runs forward kinematics for them (or the API offers a helper that does both, then calls
  `reset`). Reset must not modify state of unselected worlds, bitwise.
- Order inside a fused GPU step: apply the state write and FK, then clear history, then the next
  collision pass. This is what Newton's eager sequence amounts to.
