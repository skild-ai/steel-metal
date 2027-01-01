// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>

namespace steel_ref {

/// Detect opposed grasps on light bodies in `world` via 8-step Frank-Wolfe convex-hull
/// opposition testing, build coupling-graph connected components with static-contact
/// attachment, assemble exact Delassus blocks `G = J Y`, compute 20-step power-iteration
/// Lipschitz bounds, and solve each block with Nesterov Accelerated Projected Gradient
/// (gradient restart), updating `r.lambda` and `ws.v_out`.
/// Exact mirror of `PinchBlockCore.metal` + `PinchBlocks.metal`.
void solve_pinch_blocks_world(
    const ModelData& m, const Options& opt, float dt,
    Workspace& ws, WorldRows& r, int32_t world);

}  // namespace steel_ref
