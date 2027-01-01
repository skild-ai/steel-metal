// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

/// Accumulate linear-point Jacobian block onto `r` by walking `body`'s ancestor chain.
void accumulate_point_block(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& point, const Vec3f& dir, float sign);

/// Variant taking `point` already referenced relative to `ws.art_origin[art]` (Newton PR #41).
void accumulate_point_block_relative(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& rel_point, const Vec3f& dir, float sign);

/// Accumulate pure-angular Jacobian block onto `r` by walking `body`'s ancestor chain.
void accumulate_angular_block(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& dir, float sign);

/// Evaluate `J_row * v` over the row's populated articulation blocks.
float row_dot_velocity(const WorldRows& r, int32_t row, const float* v) noexcept;

/// Evaluate off-diagonal Delassus coupling `J_test * Y_response` across overlapping blocks.
float row_coupling_jy(
    const WorldRows& r, int32_t test, int32_t response, bool use_split = false) noexcept;

/// Apply `v += (use_split ? Y_split : Y)_row * delta` over the row's populated blocks.
void apply_row_impulse(
    const WorldRows& r, int32_t row, float delta, float* v, bool use_split = false) noexcept;

/// Compute unbiased velocity-pass RHS (`r.rhs_unbiased`) using `ws.v_snap`, finalize
/// end-gap impact flags into `world_impact`, and zero non-touching torsion radii.
void compute_velocity_pass_rhs(
    const ModelData& m, const Options& opt, float dt, Workspace& ws,
    RowStorage& rows, std::vector<uint8_t>& world_impact);

namespace stages {

/// Pipeline Stage 8: assemble mimics, joint limits, finite drives, joint friction,
/// loop closures, contacts/friction/rolling/spin/articulated-torsion, and velocity limits.
Status build_rows(StepContext& ctx, void* = nullptr);

/// Pipeline Stage 9: compute `Y = H^{-1} J^T`, diagonals, coupled 3x3 contact Delassus
/// blocks, propagation split responses, and local closure Cholesky factors.
Status compute_responses(StepContext& ctx, void* = nullptr);

/// Pipeline Stage 10: compute position-pass RHS (`r.rhs`) with Baumgarte, compliance,
/// restitution/analytic impact targets, and incoming slip classification.
Status compute_rhs(StepContext& ctx, void* = nullptr);

}  // namespace stages

}  // namespace steel_ref
