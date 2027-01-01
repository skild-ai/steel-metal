// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

struct ReducibleContact {
    int32_t index = 0;       // caller's original index
    int32_t world = 0;
    int32_t body_a = -1;
    int32_t body_b = -1;
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    uint32_t reduction_group_a = 0;
    uint32_t reduction_group_b = 0;
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();  // A -> B
    float gap = 0.0f;
};

/// Reduce a batch of contacts under `SupportPolygon`, `SpatialExtremes`, or `AllWitnesses`.
/// Returns a sorted subset of the retained contacts' original `index` values.
std::vector<int32_t> reduce_contact_indices(
    ContactReductionPolicy policy,
    const ReducibleContact* contacts,
    int32_t count,
    float cell_size,
    const Vec3f* body_positions,
    int32_t body_count
);

/// Overload allowing explicit `activation_gap` for `SpatialExtremes` approaching-contact bucketing.
std::vector<int32_t> reduce_contact_indices(
    ContactReductionPolicy policy,
    const ReducibleContact* contacts,
    int32_t count,
    float cell_size,
    const Vec3f* body_positions,
    int32_t body_count,
    float activation_gap
);

}  // namespace steel_ref
