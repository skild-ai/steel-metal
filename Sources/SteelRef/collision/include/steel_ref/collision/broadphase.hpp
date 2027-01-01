// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/hooks.hpp"
#include "steel_ref/collision/types.hpp"

#include <vector>

namespace steel_ref::collision {

/// Compute world pose of collider `c` attached to owner body pose `(body_pos, body_rot)`.
inline Transformf collider_world_pose(const ColliderDesc& c, const Transformf& body_pose) noexcept {
    return Transformf(
        body_pose.pos + body_pose.rot.act(c.local_position),
        (body_pose.rot * c.local_rotation).normalized());
}

/// Compute world AABB of collider `c` (infinite planes return [-inf, +inf]).
WorldAABB collider_world_bounds(const ColliderDesc& c, const Transformf& body_pose) noexcept;

/// Default general 1D X-axis Sweep-and-Prune broadphase (mirrors `RigidContactCPUProducer`).
void broadphase_sap_1d(const BroadphaseContext& ctx, std::vector<CandidatePair>& out_pairs, void* = nullptr);

/// Adaptive refresh timestep upper bound across all candidate pairs (`detect(..., maximumTimeStep:)`).
float broadphase_adaptive_timestep(
    const CollisionScene& scene,
    const PairPolicy& policy,
    const int32_t* active_collider_indices,
    int32_t active_count,
    const WorldAABB* aabbs,
    const Vec3f* body_lin_vel,
    const float* body_ang_speed,
    float contact_margin,
    float max_time_step);

/// Initial manifold point estimate at authored poses (`RigidContactCPUProducer.initialManifoldPointEstimate`).
int32_t estimate_initial_manifold_points(
    const CollisionScene& scene,
    const PairPolicy& policy,
    const int32_t* active_collider_indices,
    int32_t active_count,
    float broad_margin);

}  // namespace steel_ref::collision
