# SteelRef — Unified C++20 Reference Engine, Collision Producer & Specialization Toolkit

`SteelRef` is the standalone C++20 reference implementation of the Steel collision detection and articulated rigid-body physics pipeline, with strict C99 ABIs for SwiftPM, C, and Python callers. It is organized as a single tree with **four compiler-enforced dependency layers** matching the Metal engine 1:1 (`base -> collision -> solver`), plus an optional compiler/tracing layer (`tools`):

```text
  steel_ref_base       (math, 64B contact ABI, FeatureSlots, Status, Registry)
        ▲
        │
  steel_ref_collision  (broadphase, analytic/convex/MeshSDF narrowphase, CollisionProducer)
        ▲
        │
  steel_ref_solver     (articulated dynamics, rods/Dahl, closures, PGS, sleep, observables)
        ▲
        │  (optional: -DSTEEL_REF_BUILD_TOOLS=ON/OFF)
  steel_ref_tools      (TraceScalar SSA DAG, C++20/MetalSL/CUDA codegen, runtime-dt baker)
```

---

## Module Layout

```text
Sources/SteelRef/
├── CMakeLists.txt
├── README.md
├── base/
│   ├── include/
│   │   ├── module.modulemap
│   │   ├── steel_ref_base.h                 # Public C99 base ABI: status, error, PODs, 64B contact stream, Registry
│   │   └── steel_ref/
│   │       ├── abi/                         # Registry, canonical ContactRecord/ContactMaterial, FeatureSlots
│   │       └── math/                        # ScalarOps<S>, Vec/Mat3/Quat/Transform, SpatialVec/Inertia, sym3
│   └── src/base_abi.cpp
├── collision/
│   ├── include/
│   │   ├── module.modulemap
│   │   ├── steel_ref_collision.h            # Public C99 collision ABI (scene, producer, convex, MeshSDF, hooks)
│   │   └── steel_ref/collision/             # Filtering, 1D SAP broadphase, analytic/GJK/MPR/MeshSDF, hooks, producer
│   └── src/                                 # Zero dependency on solver/ or tools/
├── solver/
│   ├── include/
│   │   ├── module.modulemap
│   │   ├── steel_ref.h                      # Public C99 solver ABI (model, config, step, edits, grasps, snapshots, reduction)
│   │   ├── steel_ref_internal.h             # Internal C99 stage entry points & zero-copy buffer/row/debug views
│   │   └── steel_ref/
│   │       ├── core/                        # ModelData, Options, Capacity, WorldRows, ContactPoint, SpecializationRegistry
│   │       ├── dynamics/                    # Templated FK, ID, RNEA+drives, CRBA, Cholesky, gyroscopic predictor, rods/Dahl
│   │       ├── constraints/                 # Contact import, reduction, friction laws, patches, closures, direct solve, PGS
│   │       └── runtime/                     # RefSolver, sleep islands, observables, bitwise snapshots
│   └── src/                                 # Zero dependency on tools/
├── tools/                                   # Optional (disabled cleanly with -DSTEEL_REF_BUILD_TOOLS=OFF)
│   ├── include/
│   │   ├── module.modulemap
│   │   ├── steel_ref_tools.h                # Public C99 tracing, codegen, stage hooks & solver verifier controls
│   │   └── steel_ref/tools/                 # TraceScalar/TraceTape, C++20/MetalSL/CUDA codegen, articulation baker
│   └── src/
└── tests/                                   # Layer-enforced C++20 and strict C99 test suites
```

---

## Canonical Cross-Module Contact ABI

Collision and solver share a single canonical contact stream definition in `base/include/steel_ref_base.h` (re-exported in C++ as `steel_ref::ContactRecord` and `steel_ref::ContactMaterial`):

- `steel_ref_contact_record`: exact **64-byte** layout (`shape_a`, `shape_b`, `world_index`, `feature`, `point_a[3]`, `thickness_a`, `point_b[3]`, `thickness_b`, `normal[3]`, `friction`), keeping standard **4-byte alignment** in both C and C++ so C callers incur zero alignment undefined behavior while matching 16-byte-aligned Swift/Metal buffers byte-for-byte.
- `steel_ref_contact_material`: exact **8-byte** layout (`restitution`, `static_friction`), 4-byte aligned.
- `steel_ref_contact_stream`: non-owning `(records, materials, count, candidate_count)` stream passed directly from `steel_ref_col_producer_detect` into `steel_ref_step_with_contacts` with zero copies or casts.

---

## Public vs. Internal C99 Headers

| Header | Target | Audience & Contents |
|---|---|---|
| `steel_ref_base.h` | `steel_ref_base` | Public. Unified `steel_ref_status`, `steel_ref_error`, math PODs, 64B contact stream ABI, `steel_ref_registry` lifecycle. |
| `steel_ref_collision.h` | `steel_ref_collision` | Public. `steel_ref_col_scene`, `steel_ref_col_producer`, standalone convex/MeshSDF queries, collision registry hooks & verifier. |
| `steel_ref.h` | `steel_ref_solver` | Public. Model builder, `steel_ref_solver_config` (`strict_validation`), `step` / `step_with_contacts`, observables, live edits, grasps, snapshots/branching, `steel_ref_reduce_contact_indices`. |
| `steel_ref_internal.h` | `steel_ref_solver` | Internal / Swift bridge. Stage-by-stage entry points (`prepare_step`, `forward_kinematics`, ..., `integrate`), buffer & `steel_ref_row_view_mut` accessors, `steel_ref_debug_snapshot`. |
| `steel_ref_tools.h` | `steel_ref_tools` | Optional public. Runtime-`dt` symbolic FK/dynamics tracing, C++20/MetalSL/CUDA codegen, solver stage hooks & differential verifier controls. |

A single `steel_ref_registry` (`steel_ref::Registry`) can be shared across both a `CollisionProducer` (`collision_hooks(reg)`) and a `RefSolver` (`solver_registry(reg)`).

---

## Stage Pipeline, Sleep Timing, Differential Verification & Thread Safety

`RefSolver::step` and `RefSolver::step_with_contacts` execute 14 explicit `StageId` stages (`PrescaleVelocities`, `ForwardKinematics`, `InverseDynamics`, `ComputeTau`, `MassMatrix`, `Factorize`, `Predictor`, `CollideAndReduce`, `BuildRows`, `ComputeResponses`, `ComputeRhs`, `SolveConstraints`, `Integrate`, `SleepAndObservables`).

- **Sleep-island timing**: When `Options::sleep_enabled` is true, sleep islands are evaluated immediately after Stage 7 (`CollideAndReduce`) and before Stage 8 (`BuildRows`) so waking collisions emit contact rows on the same step while sleeping islands skip row assembly. Sleeping non-kinematic articulations are frozen across Stage 12 (`Integrate`) (bit-exact `q`, zero `qd`, skipping Dahl updates and twist carry). Stage 13 (`SleepAndObservables`) computes post-step force observables (`compute_contact_forces` and `compute_body_parent_forces`).
- **Differential verification scope**: When `SpecializationRegistry::verifier.enabled` is true, specialized stage overrides, scene-conditional rules, per-articulation kernels (including hybrid `any_fused` fallback articulations), and `fused_prepare` kernels (including `body_q`, `body_com_world`, `H`, `L`, `tau`, `v_hat`, `v_out`, and `v_snap`) are shadow-checked against the unspecialized reference across all 14 stages. Setting `abort_on_failure = true` returns `Status::InternalError` immediately on any mismatch.
- **Registry thread safety**: A shared `steel_ref::Registry` (`CollisionHooks` and `SpecializationRegistry`) guards concurrent verifier report and stage-checkpoint appends with internal mutexes (`verifier_mutex`). Registering, replacing, or unregistering hooks and kernels is not synchronized against active `detect()` or `step()` calls and must complete before concurrent execution (or be externally synchronized).

---

## Runtime-`dt` Symbolic Tracing & Code Generation (`steel_ref_tools`)

All kinematic and articulated dynamics kernels in `solver/include/steel_ref/dynamics/` are templated on scalar type `S` (`float`, `double`, or `TraceScalar`).

`bake_articulation` / `trace_articulation_free_dynamics` trace unconstrained articulation preparation (FK -> ID -> RNEA+Drives -> CRBA -> Equilibrated Cholesky -> Trisolve -> Predictor) into a sparse-pruned, CSE/DCE-compacted SSA DAG (`TraceTape`) with **runtime `dt` as an explicit symbolic input slot (`dt[1]`)** — one baked kernel executes accurately at any timestep without re-tracing:

```cpp
#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/codegen.hpp"

auto baked = steel_ref::bake_articulation(model, options, /*art=*/0);

steel_ref::CodegenOptions cg;
cg.function_name = "robot_free_dynamics";
cg.target = steel_ref::CodegenTarget::MetalSL;  // or Cpp20 / Cuda
std::string source = steel_ref::emit_kernel(baked.dynamics_tape, cg);
```

---

## Building & Running Tests (CMake)

### Core Engine Only (Zero Tracing / Codegen Dependency)

```bash
cmake -S Sources/SteelRef -B build-core \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTEEL_REF_BUILD_TOOLS=OFF \
  -DSTEEL_REF_BUILD_TESTS=ON \
  -DSTEEL_REF_WARNINGS_AS_ERRORS=ON
cmake --build build-core -j
ctest --test-dir build-core --output-on-failure
```

### Full Build (Including `steel_ref_tools`)

```bash
cmake -S Sources/SteelRef -B build-full \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTEEL_REF_BUILD_TOOLS=ON \
  -DSTEEL_REF_BUILD_TESTS=ON \
  -DSTEEL_REF_WARNINGS_AS_ERRORS=ON
cmake --build build-full -j
ctest --test-dir build-full --output-on-failure
```

### Debug + UndefinedBehaviorSanitizer (UBSan)

```bash
cmake -S Sources/SteelRef -B build-ubsan \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all" \
  -DCMAKE_CXX_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=undefined" \
  -DSTEEL_REF_BUILD_TOOLS=ON \
  -DSTEEL_REF_BUILD_TESTS=ON
cmake --build build-ubsan -j
ctest --test-dir build-ubsan --output-on-failure
```
