// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace steel_ref {

/// Newton SolverSteel's persistent friction patch tolerances (`friction_patches.py`).
/// Lengths scale with the smaller body's bounding radius `r`.
struct FrictionPatchTolerance {
    static constexpr float kNormalCosine = 0.995f;
    static constexpr float kPlaneOffset = 0.02f;
    static constexpr float kRegionRadiusSquared = 4.0f;
    static constexpr float kMinimumRadius = 1.0e-4f;
    static constexpr float kTwoAnchorSeparation = 1.0e-8f;
    static constexpr float kIsotropicSpread = 1.0e-6f;
    static constexpr float kSupportEdgeFraction = 0.05f;
    static constexpr float kSupportEdgeMinimum = 1.0e-5f;
    static constexpr float kAnchorNormalSeparation = 0.1f;
    static constexpr float kAnchorPlaneOffset = 0.05f;
    static constexpr float kSupportGapSlack = 1.0e-5f;
    static constexpr float kCarriedSlipSquared = 0.01f;
    static constexpr float kPartnerSpanSquared = 1.0e-8f;
    static constexpr float kSlipSaturation = 0.05f;
    static constexpr float kSlipSpeed = 1.0e-5f;
};

/// Newton's tangent basis (`friction.py` `contact_tangent_basis`) used exclusively
/// for patch footprint PCA moments so the principal axis matches Newton's.
inline void newton_tangent_basis(const Vec3f& n, Vec3f& t0, Vec3f& t1) noexcept {
    t0 = cross(n, Vec3f(1.0f, 0.0f, 0.0f));
    if (length_sq(t0) < 1.0e-12f) {
        t0 = cross(n, Vec3f(0.0f, 1.0f, 0.0f));
    }
    t0 = normalized(t0);
    t1 = normalized(cross(n, t0));
}

/// SE(3) logarithm of a rigid pose increment evaluated at a world point (midpoint form).
/// Exact mirror of `steelPoseMotion` (`_pose_motion`).
inline Vec3f pose_motion(
    const Transformf& current, const Transformf& previous, const Vec3f& point
) noexcept {
    const Vec3f x0 = previous.pos;
    const Vec3f x1 = current.pos;
    const Quatf r0 = previous.rot;
    const Quatf r1 = current.rot;
    if (x0.x == x1.x && x0.y == x1.y && x0.z == x1.z &&
        r0.x == r1.x && r0.y == r1.y && r0.z == r1.z && r0.w == r1.w) {
        return Vec3f::zero();
    }
    Quatf rotation = r1 * r0.inverse();
    if (rotation.w < 0.0f) {
        rotation = Quatf(-rotation.x, -rotation.y, -rotation.z, -rotation.w);
    }
    const Vec3f vec = rotation.imag();
    const float sine = length(vec);
    Vec3f angular = 2.0f * vec;
    const Vec3f translation = x1 - x0;
    Vec3f linear = translation;
    if (sine > 1.0e-6f) {
        const float half_angle = std::atan2(sine, rotation.w);
        const Vec3f axis = vec / sine;
        angular = (2.0f * half_angle) * axis;
        const float scale = half_angle * rotation.w / sine;
        linear = scale * translation + (1.0f - scale) * dot(axis, translation) * axis;
    }
    return linear + cross(angular, point - 0.5f * (x0 + x1));
}

/// Parallel-transports a stored tangential spring displacement from `old_normal`
/// into the tangent plane of `normal` via Rodrigues rotation.
/// Exact mirror of `steelCarriedDisplacement`.
inline Vec3f carried_displacement(
    Vec3f error, const Vec3f& old_normal, const Vec3f& normal
) noexcept {
    const float cosine = dot(old_normal, normal);
    if (cosine > 0.0f) {
        const Vec3f axis = cross(old_normal, normal);
        const Vec3f cross_error = cross(axis, error);
        error += cross_error + cross(axis, cross_error) / (1.0f + cosine);
    }
    return error;
}

/// Total normal load carried by contact rows in `[start, end)` (including adhesion pull shift).
inline float patch_normal_load(const WorldRows& r, int32_t start, int32_t end) noexcept {
    float load = 0.0f;
    for (int32_t row = start; row < end; ++row) {
        const size_t idx = static_cast<size_t>(row);
        if (r.type[idx] == RowType::Contact) {
            load += std::max(r.lambda[idx] + r.adhesion_pull[idx], 0.0f);
        }
    }
    return load;
}

/// Normal load for a friction row's Coulomb disk: its patch region's normal load
/// when persistent patches are active, else its own parent contact's load.
inline float friction_normal_load(const WorldRows& r, int32_t friction_row) noexcept {
    const size_t fi = static_cast<size_t>(friction_row);
    const int32_t start = r.friction_load[fi * 2 + 0];
    const int32_t end = r.friction_load[fi * 2 + 1];
    if (end != 0) {
        return patch_normal_load(r, start, end);
    }
    const int32_t p = r.parent[fi];
    if (p < 0) {
        return 0.0f;
    }
    const size_t pi = static_cast<size_t>(p);
    return std::max(r.lambda[pi] + r.adhesion_pull[pi], 0.0f);
}

struct FrictionAnchorPlan {
    int32_t world = 0;
    FrictionPairKey pair{};
    int32_t body_a = -1;
    int32_t body_b = -1;
    int32_t region_id = -1;
    int32_t anchor_index = 0;
    int32_t anchor_count = 0;
    Vec3f location = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    float mu = 0.0f;
    float static_mu = 0.0f;
    Vec3f displacement = Vec3f::zero();
    bool matched = false;
    bool flipped = false;
    Vec2f angular_friction = Vec2f::zero();
    int32_t first_contact_idx = -1;
    int32_t last_contact_idx = -1;
    float torsion_radius = 0.0f;
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    SurfaceRotation motion_a{};
    SurfaceRotation motion_b{};
};

struct FrictionPatchRegion {
    int32_t world = 0;
    FrictionPairKey pair{};
    int32_t body_a = -1;
    int32_t body_b = -1;
    std::vector<int32_t> contact_indices;
    Vec3f normal = Vec3f::zero();
    float mu = 0.0f;
    float static_mu = 0.0f;
    Vec2f angular_friction = Vec2f::zero();
    float torsion_radius = 0.0f;
    bool carry_only = false;
    int32_t anchor_count = 0;
    Vec3f anchor_locations[2] = {Vec3f::zero(), Vec3f::zero()};
    Vec3f anchor_displacements[2] = {Vec3f::zero(), Vec3f::zero()};
    bool anchor_matched[2] = {false, false};
    Vec3f anchor_warm_impulse[2] = {Vec3f::zero(), Vec3f::zero()};
    int32_t history_record_idx[2] = {-1, -1};
    bool flipped = false;
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    SurfaceRotation motion_a{};
    SurfaceRotation motion_b{};
};

bool is_free_rigid_or_static(const ModelData& m, int32_t body) noexcept;

Vec2f free_rigid_angular_friction(const ModelData& m, const ContactPoint& c) noexcept;

FrictionPairKey make_friction_pair(const ModelData& m, const ContactPoint& c, bool& out_flipped) noexcept;

std::vector<FrictionPatchRegion> build_friction_patches(
    const ModelData& m, const Options& opt,
    const std::vector<ContactPoint>& contacts, Workspace& ws
);

void seed_friction_patch_impulses(
    const ModelData& m, const Options& opt, float dt,
    Workspace& ws, RowStorage& rows
);

void finish_friction_patches(
    const ModelData& m, const Options& opt,
    const float* velocity, float dt,
    Workspace& ws, const RowStorage& rows
);

}  // namespace steel_ref
