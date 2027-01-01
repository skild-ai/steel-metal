// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>

namespace steel_ref {

/// Matrix-free projected Gauss-Seidel solver for one world (Immediate or Propagation),
/// supporting all 5 friction laws (Patch, Point, Bisection, BisectionDeSaxce, CoulombNewton),
/// adhesion, contact compliance, articulated patch torsion, coupled closure blocks,
/// Nesterov momentum, and fused driven velocity clamping.
void gs_solve_world(
    const ModelData& m, const Options& opt, ContactResponse response,
    int32_t world, int32_t iterations, int32_t closure_iters_per_iter,
    bool unbiased, bool reset_lambda, float dt,
    Workspace& ws, RowStorage& rows, bool supports_nesterov);

namespace stages {

/// Pipeline Stage 11: full constraint solve (direct closures -> warm realization ->
/// position PGS -> pinch blocks -> direct reaction -> snapshot & warm persistence ->
/// closure fracture -> canonical closure load storage -> optional velocity pass ->
/// persistent friction patch update).
Status solve_constraints(StepContext& ctx, void* = nullptr);

}  // namespace stages

}  // namespace steel_ref
