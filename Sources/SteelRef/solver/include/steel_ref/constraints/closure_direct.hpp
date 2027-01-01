// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace steel_ref {

/// Host-side symbolic analysis and numerical kernels for the sparse direct loop-closure
/// solve `K = H + J_c^T W J_c`, matching `SteelClosureDirectPlan.swift`.
struct ClosureDirectPlan {
    int32_t n = 0;
    int32_t na_max = 1;
    std::vector<int32_t> ancestors;                 // n * na_max
    std::vector<int32_t> na;                        // n
    std::vector<std::vector<int32_t>> supports;     // per closure sorted local DOFs
    int32_t max_support = 1;

    std::vector<int32_t> perm;                      // perm[new_idx] = old_dof
    std::vector<int32_t> iperm;                     // iperm[old_dof] = new_idx

    int32_t supernode_count = 0;
    int32_t level_count = 0;
    std::vector<int32_t> sn_c0;                     // S + 1
    std::vector<int32_t> sn_w;                      // S
    std::vector<int32_t> sn_q;                      // S
    std::vector<int32_t> lvl_sn;                    // S
    std::vector<int32_t> lvl_start;                 // level_count + 1

    int32_t nnz = 0;
    std::vector<int32_t> col_off;                   // n + 1
    std::vector<int32_t> row_idx;                   // nnz

    std::vector<int32_t> upd_start;                 // S + 1
    std::vector<std::array<int32_t, 4>> pairs;      // (d, p0, p1, rel_base)
    std::vector<int32_t> rel;

    std::vector<int32_t> row_ptr;                   // n + 1
    std::vector<int32_t> row_col;
    std::vector<int32_t> row_ent;

    std::vector<int32_t> h_idx;                     // nnz
    std::vector<int32_t> asm_ptr;                   // nnz + 1
    std::vector<std::array<int32_t, 3>> asm_rec;    // (closure_idx, support_pos_a, support_pos_b)

    std::vector<int32_t> g_ptr;                     // n + 1
    std::vector<std::array<int32_t, 2>> g_list;     // (closure_idx, support_pos_a)

    std::vector<int32_t> h_ptr;                     // n + 1
    std::vector<std::array<int32_t, 2>> h_list;     // (ha_idx, perm_col)

    struct FactorResult {
        std::vector<float> L;
        std::vector<float> diag_k;
        bool shifted = false;
    };

    static ClosureDirectPlan build(
        const std::vector<int32_t>& parent,
        const std::vector<std::vector<int32_t>>& supports,
        const std::vector<int32_t>* order = nullptr);

    /// Extract ancestor-layout `Ha[d * na_max + s]` from a dense `n x n` matrix `H`.
    std::vector<float> extract_ancestor_h(const float* dense_h) const;

    /// Assemble packed lower triangle of `P K P^T` from ancestor-layout `Ha` and scaled closure rows.
    std::vector<float> assemble(
        const std::vector<float>& ha,
        const std::vector<std::vector<float>>& scaled_j,
        const std::vector<int32_t>& row_counts) const;

    /// Left-looking supernodal Cholesky with automatic diagonal-shift refactor on near-singular poses.
    FactorResult factor(
        const std::vector<float>& assembled_k,
        float pivot_floor, float pivot_shift) const;

    /// Solve `(P K P^T) x = b` in place on `x` (permuted order) via `L y = b`, `L^T x = y`.
    void trisolve(const std::vector<float>& L, std::vector<float>& x) const;

    /// Multiply `y = H * x` in permuted order, optionally adding `pivot_shift * diag_k * x`.
    std::vector<float> mul_h(
        const std::vector<float>& ha,
        const std::vector<float>& x,
        const std::vector<float>& diag_k,
        bool shifted, float pivot_shift) const;
};

/// Model-wide collection of direct closure plans for all looped articulations across worlds.
struct ClosureDirectModelPlan {
    struct LoopedArticulation {
        int32_t articulation = 0;
        int32_t world = 0;
        int32_t dof_start = 0;
        int32_t dof_count = 0;
        int32_t plan_index = 0;
        std::vector<int32_t> closure_indices;
    };

    std::vector<ClosureDirectPlan> plans;
    std::vector<LoopedArticulation> instances;
    std::vector<int32_t> instance_of_art;
    std::vector<uint8_t> is_factored_closure;
};

/// Build direct closure plans for all eligible looped articulations, or return `nullptr` if none.
std::shared_ptr<ClosureDirectModelPlan> build_closure_direct_model_plan(const ModelData& m);

/// Per-instance state captured by the direct closure solve and consumed by the post-sweep reaction pass.
struct DirectClosureStepState {
    ClosureDirectModelPlan::LoopedArticulation instance;
    std::vector<int32_t> closure_row_start;
    std::vector<int32_t> closure_row_count;
    std::vector<std::vector<float>> scaled_j;
    std::vector<std::vector<float>> sqrt_w;
    std::vector<std::vector<float>> init_lambda;
    std::vector<float> v_closure;
    std::unordered_map<int32_t, std::vector<float>> refined_z;
    bool has_refined_z = false;
};

/// Run coupled direct loop-closure solve `K = H + J_c^T W J_c`, update `ws.v_out`,
/// zero factored closure diagonals/lambdas, and replace swept rows' `Y` and `diag`.
std::vector<DirectClosureStepState> solve_direct_closures(
    const ModelData& m, const Options& opt, Workspace& ws, RowStorage& rows,
    bool unbiased,
    const std::vector<DirectClosureStepState>* prev_states = nullptr,
    const std::vector<uint8_t>* active_worlds = nullptr);

/// Post-sweep closure reaction pass restoring `H (v - v_hat) = J^T lambda` globally.
void apply_direct_closure_reaction(
    const ModelData& m, const Workspace& ws, RowStorage& rows,
    const std::vector<DirectClosureStepState>& states);

}  // namespace steel_ref
