// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>

namespace steel_ref {

/// Returns the shared compiler version tag string mixed into compilation hashes and binary cache keys.
const char* compiler_version_tag() noexcept;

/// Bitmask controlling which physical parameters remain runtime symbolic `TraceInput`
/// buffers (e.g., for per-world RL domain randomization) instead of being folded as
/// compile-time literals.
enum BakeDynamicMask : uint32_t {
    BAKE_DYNAMIC_NONE         = 0u,
    BAKE_DYNAMIC_MASS_INERTIA = 1u << 0,  // runtime body_mass[nb], body_inertia[3*nb]
    BAKE_DYNAMIC_DRIVES       = 1u << 1,  // runtime target_ke[nd], target_kd[nd], effort_limit[nd]
    BAKE_DYNAMIC_LIMITS       = 1u << 2,  // runtime limit_lower[nd], limit_upper[nd], velocity_limit[nd]
    BAKE_DYNAMIC_DAMPING      = 1u << 3,  // runtime passive_damping[nd]
};

/// Configuration for tracing & baking articulations or full worlds.
struct BakeConfig {
    /// Use fill-free reverse tree Cholesky (`H = L^T L`) on multi-joint articulations.
    bool use_reverse_cholesky = true;
    /// Roll iterative PGS joint-constraint sweeps into a structured `TraceLoop`
    /// instead of unrolling `iterations` copies into the flat DAG.
    bool loop_rolled_pgs = true;
    /// Reorder emitted SSA ops to minimize peak live registers.
    bool schedule_live_range = true;
    /// Bitmask of `BakeDynamicMask` parameters kept as runtime symbolic inputs.
    uint32_t dynamic_mask = BAKE_DYNAMIC_NONE;
    /// Auto-fission dynamics into 2 stages above this per-world DOF threshold.
    int32_t fission_dof_threshold = 28;
    /// Auto-fission dynamics into 2 stages above this scheduled peak-live register threshold.
    int32_t fission_live_threshold = 420;
};

/// Baked SSA tapes for a single articulation produced by symbolic tracing.
struct BakedArticulationTape {
    TraceTape fk_tape;
    TraceTape dynamics_tape;
    uint64_t morphology_hash = 0;
    uint64_t options_hash = 0;
    int32_t art_dof_count = 0;
    int32_t art_coord_count = 0;
    int32_t art_joint_count = 0;
};

/// Deterministic profitability strategy returned by `choose_compilation_plan`.
enum class CompilationStrategy : int32_t {
    FallbackGeneral = 0,
    FullStep1TPerWorld = 1,
    DynamicsStage1TPerWorld = 2,
    StagedDynamics = 3,
};

struct CompilationDecision {
    CompilationStrategy strategy = CompilationStrategy::FallbackGeneral;
    int32_t dofs_per_world = 0;
    int32_t world_count = 1;
    size_t estimated_nodes = 0;
    size_t estimated_peak_live = 0;
    std::string rationale;
};

/// Deterministic profitability & execution-mode selector for a scene/world.
CompilationDecision choose_compilation_plan(
    const ModelData& m,
    const Options& opt,
    int32_t world_count,
    bool has_dynamic_contacts,
    const BakeConfig& cfg = {}
);

/// Compute a deterministic 64-bit cache key for a compiled world covering morphology,
/// baked model constants, solver options, dynamic mask, and compiler version.
uint64_t compute_world_compilation_hash(
    const ModelData& m,
    const Options& opt,
    int32_t world,
    const BakeConfig& cfg = {}
);

/// Trace forward kinematics of articulation `art` into a compacted SSA tape.
///   Inputs:  q[nq]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], origin[3]
TraceTape trace_articulation_fk(const ModelData& m, int32_t art);

/// Trace the full unconstrained dynamics preparation (FK -> ID -> RNEA+Drives -> CRBA ->
/// Equilibrated Cholesky -> Trisolve -> Predictor) of articulation `art` into a compacted SSA tape
/// with runtime `dt` traced as an explicit symbolic input slot.
///   Inputs:  q[nq], qd[nd], target_pos[nd], target_vel[nd], applied_tau[nd], gravity[3], dt[1]
///            [, optional dynamic parameter slots when `cfg.dynamic_mask != 0`]
///   Outputs: body_pos[3*nb], body_rot[4*nb], body_com[3*nb], H[nd*nd], L[nd*nd], tau[nd], v_hat[nd]
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, const BakeConfig& cfg);

/// Default overload using standard forward Cholesky (preserving existing `L` layout in `SteelRef`).
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored).
TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Trace one complete world substep (prescale -> FK -> ID -> Tau -> CRBA -> Cholesky ->
/// Predictor -> Joint Limits/Drives/VelLimits/Mimics PGS -> Integrate) for contact-free worlds.
///   Inputs:  q[nq], qd[nd], target_pos[nd], target_vel[nd], applied_tau[nd], gravity[3], dt[1]
///            [, optional drive_lam[n_drives] when `cfg.dynamic_mask == 0` and finite drives exist]
///            [, optional dynamic slots when `cfg.dynamic_mask != 0`]
///   Outputs: q_next[nq], qd_next[nd]
///            [, optional drive_lam_next[n_drives] when `drive_lam` input slot is present]
TraceTape trace_world_full_step(
    const ModelData& m, const Options& opt, int32_t world = 0, const BakeConfig& cfg = {});

/// Convenience builder that traces both FK and runtime-`dt` free dynamics for articulation `art`.
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art);

/// Convenience overload forwarding to the runtime-`dt` overload (`dt_hint` is ignored).
BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float dt_hint);

/// Wrap a `BakedArticulationTape` as an `ArticulationKernelSet` ready for immediate injection
/// into `SpecializationRegistry` and differential verification.
ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked);

}  // namespace steel_ref
