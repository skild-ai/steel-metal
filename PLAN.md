# steel-metal plan

A Metal-native build of the Steel rigid-body solver for Apple silicon, for reinforcement-learning
training and simulation engineering on a Mac. Simulation only: no renderer, no demos, no learning
code. A later `mlx-robotics` repo sits on top of it.

## Where the code comes from

| Source | What is taken | Why |
| --- | --- | --- |
| `avbd-metal`, branch `codex/fpgs-ordered-colored-solve` (commit `2f70381`) | `SimCore`, `PhysicsFPGS`, their tests and docs | A working Metal implementation of the solver: Featherstone articulations, contact rows, serial sweep with one SIMD group per world, colored sweep, batched worlds, a resident GPU loop with a per-world reset mask |
| `steel-webgpu` | The scene folder format (`scene.json` + `scene.bin`) and its loader logic | It is the format Newton already exports to, so one exported scene runs in the browser and here |
| `skild-ai/newton`, `SolverSteel` | Reference behaviour: golden trajectories and the reset semantics | Newton is the spec. Every backend has to match it |

Not taken: the AVBD solver, the renderer, demos, the RL and MLX code, policy bundles.

## Decisions

- **Swift and Metal for the core.** The code exists in Swift and the shaders are Metal either way.
- **Python is the front door.** Experiments are defined in Python against a small, tidy API, and
  learning code uses Python MLX. The core does not depend on MLX; the mlx-swift coupling in
  `avbd-metal` is not carried over.
- **A small C API under the Python package** (create, step, reset with a mask, buffer handles).
- **Efficient coupling stays possible.** State, observation and action buffers are shared-storage
  Metal buffers exposed through DLPack, which Python MLX imports without a copy.
- **Newton is the spec.** Conformance tests replay golden trajectories exported from Newton.
- **Shaders stay hand-written Metal.** The serial sweep depends on SIMD-group operations, which
  cross-compilers handle unevenly.

## Workstreams

Wave 1, in parallel, each on its own branch and worktree:

- **A. Core** (`ws/core`): rename the modules to `SteelCore` and `SteelMetal`, restore the test
  targets, set aside tests that need the AVBD solver or the demo scenes, get build and tests green.
- **B. Scene I/O** (`ws/scene-io`): a Swift reader for the steel-webgpu scene format, with
  fixtures, and a document mapping scene fields onto the solver's model.
- **C. Conformance** (`ws/conformance`): a script that runs small scenes through Newton's
  `SolverSteel` and writes golden trajectories, the file format, and a note on Newton's reset
  semantics.

- **D. Python API** (`ws/python-api`): the C API, the Python package and a working zero-copy
  round trip with Python MLX on a small model, with reset matching Newton's `reset(world_mask)`.

Wave 2, after wave 1 is merged:

- **E. Scene to model, and the conformance tests**: compile a loaded scene into the solver's
  model, then replay the golden trajectories in Swift tests.

Later:

- Collision for general convex shapes and meshes. The imported solver has analytic sphere, box and
  capsule contacts of its own; richer collision lived in the AVBD pipeline and has to be brought
  over or rebuilt.
- Rename the `FPGS` type prefix.
- A licence for this repository.

## Known gaps at import

- Tests that import `PhysicsAVBD` or `GPUSimDemos` do not build here until their scenes are ported.
- No test yet compares against Newton.
- 58 joint degrees of freedom plus a free root per articulation on Metal.
