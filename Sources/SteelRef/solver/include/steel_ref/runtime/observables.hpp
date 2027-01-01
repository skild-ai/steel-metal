// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

/// Compute live contact + friction forces (side A linear force in world axes) from
/// the solved constraint rows of the last completed substep, matching
/// `SteelMetalSolver.contactForces()`.
void compute_contact_forces(
    const ModelData& m, float dt,
    Workspace& ws, const RowStorage& rows
);

/// Compute Newton's post-solve `body_parent_f`: the world-frame spatial wrench each
/// body receives from its parent through its inbound joint (force at COM, torque about COM),
/// matching `Solver.metal::steel_parent_wrenches`. Sleeping articulations retain their
/// last published wrenches.
void compute_body_parent_forces(
    const ModelData& m, const Options& opt, const StateView& state,
    float dt, Workspace& ws, const RowStorage& rows
);

/// Project live `ContactForce` rows onto caller-supplied `(world, shapeA, shapeB, feature)`
/// keys (4 `int32_t`s per key). Missing keys produce zero; swapped shape sides return the
/// negated world force, matching `SteelContactForce.indexed(_:by:)`.
std::vector<SpatialForce> indexed_contact_forces(
    const std::vector<ContactForce>& forces,
    const int32_t* keys_xyzw, int32_t count
);

}  // namespace steel_ref
