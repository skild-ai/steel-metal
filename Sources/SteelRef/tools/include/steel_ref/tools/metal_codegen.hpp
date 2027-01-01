// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref {

/// 2-stage fissioned Metal dynamics tapes for a single articulation class,
/// operating in place over `SteelMetalDynamicsContext`'s existing `L` and `vHat`
/// buffers with zero extra GPU scratch allocations.
///
/// Precondition: Staged 2-pass kernels require `mass_matrix_interval == 1` (`refreshMass != 0`).
/// Stage 0 unconditionally writes all ancestor-chain `H` entries into `bL` and `tau` into `bVHat`;
/// Stage 1 unconditionally factors `H -> L` in place and writes every ancestor-chain `L` entry
/// and `v_hat`. Callers must zero-initialize `bL` before first use and after any fallback to
/// general dynamics (non-ancestor entries are structurally zero and not rewritten).
struct StagedArticulationMetalDynamics {
    TraceTape stage0_fk_id_crba;
    TraceTape stage1_cholesky_predict;
    /// Flat row-major lower-triangle `r * nd + c` indices in `L` for structural nonzeros.
    std::vector<uint32_t> h_l_indices;
    int32_t nq = 0;
    int32_t nd = 0;
    int32_t nb = 0;
    bool root_is_free = false;
};

/// Compute a deterministic content hash for a single articulation's unconstrained dynamics
/// so identical articulations within a multi-articulation world share one compiled kernel.
uint64_t compute_articulation_metal_hash(
    const ModelData& m,
    const Options& opt,
    int32_t art
);

/// Trace a single articulation's complete unconstrained dynamics stage matching
/// `SteelMetalSolver`'s `steel_dynamics` buffer contract (1 thread per articulation instance).
///
/// Note on sparse `L_ltl`: Only ancestor-chain lower-triangle entries `(r, p)` are recorded
/// (including entries that symbolically evaluate to `0.0f`); non-ancestor entries are
/// structurally zero and omitted. Callers must ensure `bL` / `L_ltl` is zero-initialized
/// before first use and after any fallback to general dynamics.
TraceTape trace_articulation_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
);

/// Trace a single articulation into 2 in-place fissioned Metal stages:
///   - stage0: FK -> ID -> Tau -> CRBA -> (bodyQ, bodyCom, artOrigin, jointS, qdWork,
///             tau->vHat, H_nz->L, bodySpeed, bodyMotion)
///   - stage1: Sparse reverse equilibrated Cholesky + Predictor -> (L_nz->L, vHat->vHat)
/// Requires `mass_matrix_interval == 1` (`refreshMass != 0`).
StagedArticulationMetalDynamics trace_articulation_metal_staged_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
);

/// Emit a standalone Metal compute kernel for a single articulation morphology class
/// dispatching 1 thread per `(world, instance)` via a small GPU offset table (`buffer(15)`).
///
/// Precondition: Callers must ensure `bL` is zero-initialized before first use and after any
/// fallback to general dynamics, because only ancestor-chain lower-triangle entries are stored.
/// Returns `""` if tape slots or caller-supplied world dimensions fail validation.
std::string emit_metal_articulation_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
);

/// Emit `<prefix>_stage0` and `<prefix>_stage1` Metal compute kernels for an in-place
/// 2-stage fissioned articulation dynamics class (`buffer(0..15)` ABI).
///
/// Precondition: Requires `mass_matrix_interval == 1` (`refreshMass != 0`); both stages
/// unconditionally overwrite all ancestor-chain `h_l_indices` entries in `bL`. Callers must
/// ensure `bL` is zero-initialized before first use and after any fallback to general dynamics.
/// Returns `""` if plan tapes, indices, or caller-supplied world dimensions fail validation.
std::string emit_metal_articulation_staged_dynamics_kernels(
    const StagedArticulationMetalDynamics& plan,
    const std::string& prefix,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
);

/// Emit compile-time static ancestor-tree sparse triangular solve helpers injected into
/// `Solver.metal`'s `steel_response` (`#define STEEL_COMPILED_SPARSE_RESPONSE 1`).
/// Returns empty string if ineligible (non-uniform multi-world layout, topology mismatch across
/// worlds, `nd < 0`, `max_art_nd > 48`, or `> 12` distinct sparsity classes).
std::string emit_metal_sparse_response_helpers(
    const ModelData& m,
    int32_t world
);

/// Trace world `world`'s complete unconstrained dynamics stage (FK -> ID -> Tau -> CRBA ->
/// Featherstone reverse L^T L equilibrated Cholesky -> Predictor -> body speeds) matching
/// `SteelMetalSolver`'s `steel_dynamics` buffer contract.
///
/// Inputs:
///   0: q[nq_w], 1: qd[nd_w], 2: target_pos[nd_w], 3: target_vel[nd_w],
///   4: applied_tau[nd_w], 5: gravity[3], 6: dt[1], 7: body_radius[nb_w]
/// Outputs:
///   0: body_q[8 * nb_w], 1: body_com[4 * nb_w], 2: art_origin[4 * na_w],
///   3: joint_s[6 * nd_w], 4: qd_work[nd_w], 5: v_hat[nd_w],
///   6: L_ltl[l_stride_w] (sparse ancestor-chain entries only), 7: body_speed[nb_w],
///   8: body_motion[6 * nb_w]
TraceTape trace_world_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t world
);

/// Trace world `world`'s complete unconstrained substep (fused prepare_step + integrate)
/// into a single straight-line SSA tape for 1-thread-per-world Metal rollout execution.
/// Returns an empty tape if the world has any constraints, contacts, limits, friction,
/// bounded drives, closures, mimics, kinematic bodies, or speed limits.
///
/// Inputs:
///   0: q[nq_w], 1: qd[nd_w], 2: target_pos[nd_w], 3: target_vel[nd_w],
///   4: applied_tau[nd_w], 5: gravity[3], 6: dt[1]
/// Outputs:
///   0: q_next[nq_w], 1: qd_next[nd_w]
TraceTape trace_world_metal_full_step(
    const ModelData& m,
    const Options& opt,
    int32_t world
);

/// Emit a standalone Metal compute kernel implementing `SteelMetalDynamicsEncoder`'s buffer ABI
/// from a tape produced by `trace_world_metal_dynamics`.
/// Precondition: Callers must ensure `bL` is zero-initialized before first use and after any
/// fallback to general dynamics. Returns `""` on slot/dimension validation mismatch.
std::string emit_metal_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
);

/// Emit a standalone Metal compute kernel implementing `SteelMetalFullStepEncoder`'s buffer ABI
/// (multi-substep in-register loop, 1 thread per world) from a tape produced by
/// `trace_world_metal_full_step`. Returns `""` on slot/dimension validation mismatch.
std::string emit_metal_full_step_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
);

}  // namespace steel_ref
