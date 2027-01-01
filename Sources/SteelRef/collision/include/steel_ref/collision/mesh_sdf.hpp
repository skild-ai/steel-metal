// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/collision/types.hpp"

#include <string>
#include <vector>

namespace steel_ref::collision {

/// Validate cooked MeshSDFData grid dimensions, buffer sizes, brick IDs, triangle indices,
/// and strictly positive finite cell sizes (overflow-safe).
bool validate_mesh_sdf_data(const MeshSDFData& field, std::string* err = nullptr);

/// Trilinear distance and analytic gradient in the centered mesh frame.
/// Uses the fine 8x8x8 brick when allocated (with coarse fallback across active/empty brick seams),
/// falling back to the dense 2x coarse grid otherwise. Returns false outside the cooked grid.
bool mesh_sdf_sample(
    const MeshSDFData& field,
    const Vec3f& point,
    float& out_dist,
    Vec3f& out_grad) noexcept;

/// Signed distance extended outside the cooked grid box: distance to the grid AABB plus
/// the nearest grid sample value. Returns `FLT_MAX` if sampling fails.
float mesh_sdf_sample_clamped(const MeshSDFData& field, const Vec3f& point) noexcept;

/// CPU reference narrow phase for pairs containing at least one MeshSDF collider:
/// - Mesh vs infinite plane (support vertices + MeshReduction)
/// - Mesh vs Mesh (feature edge Brent search + tiered MeshReduction)
/// - Mesh vs convex shape (front-facing nearby triangles via `convex_query_validated` + MeshReduction)
void collide_mesh_sdf(
    const CollisionScene& scene,
    const ColliderDesc& a,
    const CollisionProxy& body_a,
    const ColliderDesc& b,
    const CollisionProxy& body_b,
    float margin,
    float surface_margins,
    std::vector<RawContactPoint>& out_contacts);

}  // namespace steel_ref::collision
