# Control

`SteelControl` is the seam between the simulator and whatever decides the controls: a scripted
trajectory, a PD set-point, and later inverse kinematics, sampling-based model-predictive control
(MPC) or a neural policy. It is simulation-only (it depends on `SteelMetal`, `SteelScene` and
`SteelSceneIO`, never on a renderer), so the headless runner (`steel-demo`), the viewer
(`steel-viewer`) and tests all drive controllers the same way.

## The protocol

```swift
public protocol Controller: AnyObject {
    func prepare(for layout: ControlLayout) throws          // default: does nothing
    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands)
}
```

A controller reads state and writes controls once per control step, for every world of a batch at
once. The host calls `prepare(for:)` before the first step and after every reset, then
`control(_:state:commands:)` before each control step; the solver holds the commands for
`time.period` seconds (one or more solver substeps).

| Type | Contents |
| --- | --- |
| `ControlLayout` | `worlds`, `coordinatesPerWorld`, `dofsPerWorld`. Arrays are world-major: element `world * perWorld + i`. Indices a controller is configured with are per world. `ControlLayout(model:)` reads an `SteelModel`. |
| `ControlTime` | `time` (simulated seconds at the step's start), `step` (count since `prepare`), `period`, and `midpoint`. |
| `ControlState` | Read-only `jointQ` and `jointQd` (`UnsafeBufferPointer<Float>`), with `q(world:coordinate:)` and `qd(world:dof:)`. |
| `ControlCommands` | Writable `targetPosition`, `targetVelocity`, `jointForce` (`UnsafeMutableBufferPointer<Float>`), with `set...(_:world:dof:)`. Drives are the model's implicit PD terms (`targetKe`, `targetKd`, `effortLimit`); `jointForce` is a generalized force. |
| `ControlError` | `dofOutOfRange`, `invalid`: thrown by initializers and `prepare`. |

Rules, stated on the protocol:

- `state` and `commands` are views of memory the host owns, valid only during the call. The host
  may back them with CPU arrays (`SteelState`, via `Controller.control(_:state:layout:)`) or with
  shared-storage Metal buffers; a controller cannot tell and does not copy.
- Commands persist between steps. A controller writes only the dofs it drives; the rest keep the
  targets authored in the model.
- `control` must not allocate in steady state: allocate in `init` or `prepare`. The built-in
  controllers write directly into the command arrays, with no temporary arrays per call.

Why this shape covers the later controllers without changing the protocol: inverse kinematics
reads `q` and writes position targets; a neural policy reads `q`/`qd` (and, later, more
observations) and writes targets or forces; sampling MPC reads the current state, runs rollouts on
a simulator it owns, and writes the first action of the best plan. What differs between them is what
they hold (a trajectory, a network, a rollout simulator), which belongs in their initializers. New
observations (body poses, contact forces) would be added as fields of `ControlState`, which is
source-compatible for every existing controller.

## Built-in controllers

| Controller | Does | Construction |
| --- | --- | --- |
| `SetPointController` | Constant PD set-points: holds the position (and velocity) targets of chosen dofs in every world. | `init(dofs:positions:velocities:)` |
| `KeyframeController` | Keyframed joint targets, the same in every world, sampled at each control step's midpoint. `.step`, `.linear` or `.smooth` (cubic ease) between keyframes, optional looping; velocity targets follow the trajectory's slope. | `init(dofs:keyframes:interpolation:loops:)` with `JointKeyframe(time:positions:)` |
| `BakedTargetPlayback` | Plays a scene folder's baked targets (`SceneTargets`) exactly as Documentation/SceneFormat.md specifies: 60 Hz rows, linear interpolation at `midpoint * 60 - 0.5`, or the floor row when held. Run it with a control period of one substep to match sim.js. sim.js's integral correction is not reproduced (it is a quirk of the port, not Newton). | `init(targets:dofs:)`, or `init(scene:compiled:)` which maps column `k` to the k-th dof of the simulated articulations |
| `ClosureController` | Any control law as a closure, with an optional `prepare` closure. | `init(prepare:control:)` |

## Demos

`DemoCatalogEntry.makeDefaultController(scene:compiled:)` gives the demos that are meant to be
actuated their controller; passive demos return nil. `steel-demo run` and `steel-viewer demo` run it
once per frame (`--no-controller` turns it off).

- avbd-metal scripted only one demo from its app (`meshgrasp`, through `MeshGraspShowcase.commands(at:)`),
  and it was not ported (convex-hull payloads). No ported demo lost a script.
- `actuatorload`: a `SetPointController` holding the authored servo targets. It reproduces the
  authored run bit for bit (tested) while making the actuation replaceable.
- `armsweep` (new in steel-metal): a three-joint servo arm whose `KeyframeController` sweeps it
  through a row of block towers. Without the controller the arm holds still (tested).

## What planners need from the simulator

Sampling-based control is rollouts over worlds: copy the current state into many worlds, perturb
the controls per world, step, score, and act. Inverse kinematics and gradient MPC need cheap
state writes and replay. These are the simulator capabilities that requires, checked against the
code as of this change.

| Capability | Status | Where, and what is missing |
| --- | --- | --- |
| Batched, independent worlds | Exists | `SteelModel(articulations:worlds:)`; worlds do not interact (`SteelSystemTests.testWorldsAreIndependentAndDeterministic`, Python `test_worlds_are_independent`). |
| Read the state of every world | Exists | `SteelMetalSolver.download(into:)` (`q`, `qd`, time) on the host; Python `joint_q` / `joint_qd` zero-copy views. Body poses: `SteelCPUSolver.worldPoses` (CPU forward kinematics), and in Python the new `body_position` / `body_rotation` buffers. |
| Write the state of chosen worlds | Partial | Swift: download, edit the chosen worlds (`CompiledScene.write(newtonJointQ:jointQd:into:worlds:)` helps for scene folders), `upload`. But `upload` rewrites every world, and solver history is either kept for all worlds or cleared for all (`resetSolverHistory`). The resident solver resets chosen worlds on the GPU (`SteelResidentSolver.run(resetMask:)`), but only back to its one stored reset state. Python: `set_state` replaces every world and clears all history; `reset(mask)` restores masked worlds to the reset state. Missing: a per-world state write that also clears (or sets) that world's history only. |
| Copy one world's full state, including solver history, to many worlds | Missing | Solver history (warm-start impulses, contact and limit impulses, friction anchors, closure fracture state, the integrator's adaptive state) lives in internal Metal buffers (`SteelMetalSolver.bWarmStore`, `bPositionLambda`, `bRowLambda`, `bPatchFrictionAnchor`, closure records) with no public per-world layout or copy. Needed: `copyWorld(from:to: [Int])` on the GPU, covering `q`, `qd`, controls and every history buffer. |
| Snapshot and restore | Partial | `q`, `qd`, controls and time round-trip through `download` / `upload`. History cannot be exported, so a restore must clear it (`resetSolverHistory: true`), and a restored run differs from the original continuation wherever warm starts matter (contacts, limits, closures). `SteelCPUSolver.debugSnapshot` is a read-only debugging view of one world. Needed: an opaque `SteelSnapshot` (all state and history, per world or whole batch) with `snapshot()` / `restore(_:)`. |
| Deterministic replay | Exists, with limits | Serial Metal mode is bitwise deterministic for the same inputs, model and machine (`SteelMetalSolverTests.testMetalDeterminism`, Python `test_deterministic_replay`); the colored schedule is tested deterministic for a small scene (`testColoredScheduleIsDeterministic`) but is not promised in general (atomics when `concurrentContactsPerBody > 1`; Documentation/PythonAPI.md). Replay is exact only from a state with cleared history, that is from the initial state or a `set_state`/`upload`, because history cannot be snapshotted. Not across GPU families, OS or driver versions. |
| Per-world model parameters (masses, gains, friction) for domain randomization | Missing | The model is immutable once a solver exists, and every world shares it. |
| Collision on the resident GPU path | Missing | `SteelResidentSolver` needs a `RigidContactMetalProducer`; none exists in this repository, so GPU-resident rollouts (and the Python `Sim`) run articulations without contacts. The demo path (`SteelMetalSolver.run`) has built-in primitive contacts but no resident callbacks. |

The `Controller` protocol needs none of these: a sampling planner takes a rollout simulator in its
initializer and uses the capabilities above on it, while `control` stays the same.
