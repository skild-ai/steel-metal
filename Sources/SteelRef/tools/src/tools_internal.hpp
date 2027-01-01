// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/hash.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace steel_ref::tools_detail {

// ── Shared Compiler Version Tag ────────────────────────────────────────────

inline constexpr const char* kCompilerVersionTagStr = "steel-compiler-v7";

constexpr uint64_t fnv1a_cstr(const char* s) noexcept {
    uint64_t h = kFnv1aOffsetBasis;
    if (s != nullptr) {
        for (size_t i = 0; s[i] != '\0'; ++i) {
            h ^= static_cast<uint64_t>(static_cast<unsigned char>(s[i]));
            h *= kFnv1aPrime;
        }
    }
    return h;
}

inline constexpr uint64_t kCompilerVersionTagHash = fnv1a_cstr(kCompilerVersionTagStr);

// ── TraceOp Metadata ───────────────────────────────────────────────────────

inline bool op_is_bool(TraceOp op) noexcept {
    switch (op) {
        case TraceOp::CmpLt:
        case TraceOp::CmpLe:
        case TraceOp::CmpGt:
        case TraceOp::CmpGe:
        case TraceOp::CmpEq:
        case TraceOp::CmpNe:
        case TraceOp::And:
        case TraceOp::Or:
        case TraceOp::Not:
            return true;
        default:
            return false;
    }
}

inline int op_arity(TraceOp op) noexcept {
    switch (op) {
        case TraceOp::Const:
        case TraceOp::Input:
        case TraceOp::CallResult:
        case TraceOp::LoopResult:
            return 0;
        case TraceOp::Neg:
        case TraceOp::Sqrt:
        case TraceOp::Rsqrt:
        case TraceOp::Abs:
        case TraceOp::Sin:
        case TraceOp::Cos:
        case TraceOp::Exp:
        case TraceOp::Expm1:
        case TraceOp::Log:
        case TraceOp::Log1p:
        case TraceOp::Floor:
        case TraceOp::Ceil:
        case TraceOp::Not:
            return 1;
        case TraceOp::Select:
            return 3;
        default:
            return 2;
    }
}

// ── Tape Validation & Liveness (tape_scheduler.cpp) ────────────────────────

void compute_liveness(
    const TraceTape& tape,
    std::vector<uint8_t>& live,
    std::vector<uint8_t>& in_used,
    bool& need_expm1,
    bool& need_log1p
);

bool validate_tape_slot_bounds(const TraceTape& tape) noexcept;
bool tape_inputs_fit(const TraceTape& tape, size_t expected_slots) noexcept;

// ── Unified SSA Emitter (ssa_emitter.cpp) ──────────────────────────────────

struct SsaOutputGuard {
    uint32_t slot = UINT32_MAX;
    const char* condition = nullptr;
};

struct SsaEmitOptions {
    CodegenTarget target = CodegenTarget::MetalSL;
    bool single_precision = true;
    bool schedule_live_range = true;
    bool enable_sincos_fusion = true;
    bool eager_output_stores = true;
    bool emit_outputs = true;
    std::vector<SsaOutputGuard> output_guards;
    const std::vector<std::vector<uint32_t>>* in_index_remap = nullptr;
    const std::vector<std::vector<uint32_t>>* out_index_remap = nullptr;
    uint32_t skip_zero_const_out_slot = UINT32_MAX;
};

std::string sanitize_ident(const std::string& raw, const std::string& fallback);
std::string format_literal(double v, bool single_precision);

void emit_metal_math_helpers(std::ostringstream& os, bool need_expm1, bool need_log1p);

void emit_ssa_body(
    std::ostringstream& os,
    const TraceTape& tape,
    const SsaEmitOptions& opts,
    const std::vector<std::string>& in_expr_prefix,
    const std::vector<std::string>& out_expr_prefix,
    const std::string& indent,
    const std::string& var_prefix
);

// ── Shared Dynamics Tracing Primitives (dynamics_tracer.cpp) ───────────────

struct DynamicParamInputs {
    const TraceScalar* body_mass = nullptr;     // indexed by (child - body_base)
    const TraceScalar* body_inertia = nullptr;  // 3 scalars per body, indexed by 3*(child - body_base)
    const TraceScalar* target_ke = nullptr;     // indexed by (d - dof_base)
    const TraceScalar* target_kd = nullptr;
    const TraceScalar* effort_limit = nullptr;
    const TraceScalar* limit_lower = nullptr;
    const TraceScalar* limit_upper = nullptr;
    const TraceScalar* velocity_limit = nullptr;
    const TraceScalar* passive_damping = nullptr;
    int32_t body_base = 0;
    int32_t dof_base = 0;
};

void compute_art_body_span(
    const ModelData& m,
    int32_t art,
    int32_t& out_body_offset,
    int32_t& out_body_span
);

std::vector<int32_t> build_art_dof_parent(const ModelData& m, int32_t art);
std::vector<uint32_t> build_art_hl_indices(const std::vector<int32_t>& dof_parent);

/// Fill-free reverse equilibrated Cholesky factorization (`H = L^T L`, lower-triangular `L`)
/// strictly along kinematic-tree ancestor paths. Zero fill-in across independent branches.
template <typename S>
inline void equilibrated_reverse_cholesky_sparse(
    const S* H,
    S* L,
    S* scale,
    const std::vector<int32_t>& dof_parent,
    int32_t n,
    const S& relative_load
) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S scale_floor = ops::constant<S>(1.0e-30);
    const S norm_floor = ops::constant<S>(1.0e-5);
    const S load = ops::max(relative_load, zero);

    std::vector<S> inv_scale(static_cast<size_t>(n), one);
    for (int32_t i = 0; i < n * n; ++i) L[i] = zero;
    for (int32_t d = 0; d < n; ++d) {
        scale[d] = ops::sqrt(ops::max(H[d * n + d], scale_floor));
        inv_scale[static_cast<size_t>(d)] = one / scale[d];
    }
    for (int32_t d = 0; d < n; ++d) {
        L[d * n + d] = one + load;
        const S& inv_sd = inv_scale[static_cast<size_t>(d)];
        for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0;
             p = dof_parent[static_cast<size_t>(p)]) {
            L[d * n + p] = H[d * n + p] * inv_sd * inv_scale[static_cast<size_t>(p)];
        }
    }
    for (int32_t k = n - 1; k >= 0; --k) {
        const S root = ops::sqrt(ops::max(L[k * n + k], norm_floor));
        L[k * n + k] = root;
        const S inv_root = one / root;
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0;
             i = dof_parent[static_cast<size_t>(i)]) {
            L[k * n + i] = L[k * n + i] * inv_root;
        }
        for (int32_t i = dof_parent[static_cast<size_t>(k)]; i >= 0;
             i = dof_parent[static_cast<size_t>(i)]) {
            const S lki = L[k * n + i];
            if constexpr (is_traced_v<S>) {
                if (lki.id == TraceTape::active().zero_id()) continue;
            }
            for (int32_t j = i; j >= 0; j = dof_parent[static_cast<size_t>(j)]) {
                L[i * n + j] = L[i * n + j] - lki * L[k * n + j];
            }
        }
    }
    for (int32_t d = 0; d < n; ++d) {
        L[d * n + d] = L[d * n + d] * scale[d];
        for (int32_t p = dof_parent[static_cast<size_t>(d)]; p >= 0;
             p = dof_parent[static_cast<size_t>(p)]) {
            L[d * n + p] = L[d * n + p] * scale[p];
        }
    }
}

/// Fill-free triangular solve `(L^T L) x = x` in place for reverse factor `L`.
template <typename S>
inline void reverse_cholesky_solve_in_place(
    const S* L,
    const std::vector<int32_t>& dof_parent,
    S* x,
    int32_t n
) {
    // 1. Solve L^T y = x (backward, leaves to root)
    for (int32_t k = n - 1; k >= 0; --k) {
        const S yk = x[k] / L[k * n + k];
        x[k] = yk;
        for (int32_t p = dof_parent[static_cast<size_t>(k)]; p >= 0;
             p = dof_parent[static_cast<size_t>(p)]) {
            const S lkp = L[k * n + p];
            if constexpr (is_traced_v<S>) {
                if (lkp.id == TraceTape::active().zero_id()) continue;
            }
            x[p] = x[p] - lkp * yk;
        }
    }
    // 2. Solve L out = y (forward, root to leaves)
    for (int32_t k = 0; k < n; ++k) {
        S val = x[k];
        for (int32_t p = dof_parent[static_cast<size_t>(k)]; p >= 0;
             p = dof_parent[static_cast<size_t>(p)]) {
            const S lkp = L[k * n + p];
            if constexpr (is_traced_v<S>) {
                if (lkp.id == TraceTape::active().zero_id()) continue;
            }
            val = val - lkp * x[p];
        }
        x[k] = val / L[k * n + k];
    }
}

/// Unified velocity prescaling matching `solver_core.cpp:866-910` and `Solver.metal:789-806`.
void prescale_art_velocities_traced(
    const ModelData& m,
    const Options& opt,
    int32_t art,
    const DynamicParamInputs& dyn,
    const TraceScalar& dt,
    TraceScalar* qd_work_art
);

/// Unified gyroscopic velocity predictor for single-body anisotropic free articulations.
void apply_free_gyro_traced(
    const ModelData& m,
    int32_t art,
    const TraceScalar* L_art,
    bool is_reverse_cholesky,
    const Transform<TraceScalar>* body_q,
    const TraceScalar* qd_work,
    TraceScalar* v_hat,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t dof_offset,
    int32_t body_offset
);

/// Unified unconstrained articulation predictor supporting both reverse-tree sparse Cholesky
/// (`H = L^T L`) and standard forward Cholesky (`H = L L^T`), prescribed joints, kinematic
/// articulations, and anisotropic free-body gyroscopic coupling.
void predictor_art_traced(
    const ModelData& m,
    int32_t art,
    const TraceScalar* L_art,
    const std::vector<int32_t>& dof_parent,
    bool use_reverse_cholesky,
    const Transform<TraceScalar>* body_q,
    const TraceScalar* qd_work,
    TraceScalar* tau,
    TraceScalar* v_hat,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t dof_offset,
    int32_t body_offset
);

/// Intermediate results from running the unified per-articulation FK -> ID -> Tau -> CRBA pipeline.
struct TracedArtKinDyn {
    Vec3<TraceScalar> origin;
    std::vector<TraceScalar> qd_work;
    std::vector<Transform<TraceScalar>> body_q;
    std::vector<Vec3<TraceScalar>> body_com;
    std::vector<SpatialVec<TraceScalar>> joint_s;
    std::vector<SpatialVec<TraceScalar>> body_v;
    std::vector<TraceScalar> tau;
    std::vector<TraceScalar> H;
    std::vector<TraceScalar> body_speed;
    std::vector<Vec3<TraceScalar>> body_v_com;
    std::vector<Vec3<TraceScalar>> body_va;
};

/// Shared per-articulation symbolic tracing pipeline: optional velocity prescaling ->
/// forward kinematics -> inverse dynamics -> optional body speed/motion bounds ->
/// RNEA+drive tau -> CRBA mass matrix.
TracedArtKinDyn trace_art_kin_id_tau_crba(
    const ModelData& m,
    const Options& opt,
    int32_t art,
    const TraceScalar* q_art,
    const TraceScalar* qd_art,
    const TraceScalar* tpos_art,
    const TraceScalar* tvel_art,
    const TraceScalar* atau_art,
    const Vec3<TraceScalar>& gravity,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t q_offset,
    int32_t dof_offset,
    int32_t body_offset,
    int32_t body_span,
    int32_t joint_offset,
    bool prescale_velocities,
    const TraceScalar* body_radius_art = nullptr
);

}  // namespace steel_ref::tools_detail
