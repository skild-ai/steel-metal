// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-FileCopyrightText: Copyright (c) 2025 Chris Giles
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once

#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/types.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref::collision {

// ── Producer Anchor & Hull Helpers ─────────────────────────────────────────

/// Convert a world-space contact witness into owner-body anchor coordinates.
/// Exact mirror of `CPUNarrowPhase.ownerAnchor` in `AnalyticNarrowPhase.swift`.
inline Vec3f owner_anchor(
    const Vec3f& world_pt, const CollisionProxy& body, const ColliderDesc& col
) noexcept {
    if (col.uses_world_space_round_anchor) {
        return world_pt - body.position;
    }
    return body.rotation.inverse().act(world_pt - body.position);
}

/// Build the world-pose collider proxy seen by `collide_analytic_proxies`.
/// Exact mirror of `CPUNarrowPhase.proxyBody` in `AnalyticNarrowPhase.swift`.
inline CollisionProxy make_collider_proxy(
    const ColliderDesc& col, const CollisionProxy& owner
) noexcept {
    const Transformf body_pose(owner.position, owner.rotation);
    const Transformf pose = collider_world_pose(col, body_pose);
    CollisionProxy proxy{};
    proxy.position = pose.pos;
    proxy.rotation = pose.rot;
    proxy.size = col.size;
    proxy.shape = col.shape;
    proxy.velocity_lin = owner.velocity_lin + cross(owner.velocity_ang, pose.pos - owner.position);
    proxy.velocity_ang = owner.velocity_ang;
    return proxy;
}

/// Recover a world-space witness point from the per-shape anchor convention
/// produced by `collide_analytic_proxies` (box: local frame; round shapes:
/// world-space offset from shape centre).
inline Vec3f proxy_anchor_world(const CollisionProxy& proxy, const Vec3f& anchor) noexcept {
    if (proxy.shape == ShapeKind::Box) {
        return proxy.rotation.act(anchor) + proxy.position;
    }
    return proxy.position + anchor;
}

/// Resolve a collider's convex hull vertices (shared asset or inline vertices),
/// or `nullptr` if the collider is not a convex hull.
const std::vector<Vec3f>* collider_hull_vertices(
    const CollisionScene& scene, const ColliderDesc& col
) noexcept;

// ── Producer Analytic Narrowphase (AnalyticNarrowPhase.swift) ──────────────

/// Shape-dispatching analytic narrowphase (sphere, box, capsule pairs).
/// Returns contact count; fills basis `(basis_n, basis_t1, basis_t2)` with
/// `basis_n` pointing from B toward A.
///
/// Anchor convention for `out_contacts`: witnesses on boxes are in the box's
/// local frame; witnesses on spheres/capsules are world offsets from the shape
/// centre. Callers map both into owner-body anchors via `proxy_anchor_world`
/// and `owner_anchor`.
int32_t collide_analytic_proxies(
    const CollisionProxy& a,
    const CollisionProxy& b,
    float margin,
    std::vector<RawContactPoint>& out_contacts,
    Vec3f& basis_n,
    Vec3f& basis_t1,
    Vec3f& basis_t2);

/// Analytic infinite-plane collision against sphere, capsule, curved convex
/// (cylinder, cone, ellipsoid), box, or convex hull (4-point greedy spread +
/// 8-point cap). Returns contact count; `out_contacts` anchors are already in
/// owner-body coordinates (`owner_anchor`), and `basis_n` points B -> A.
int32_t collide_infinite_plane(
    const CollisionScene& scene,
    const ColliderDesc& col_a,
    const CollisionProxy& body_a,
    const ColliderDesc& col_b,
    const CollisionProxy& body_b,
    float margin,
    std::vector<RawContactPoint>& out_contacts,
    Vec3f& basis_n,
    Vec3f& basis_t1,
    Vec3f& basis_t2);

// ── Steel Built-In Primitive & Ground Narrowphase ──────────────────────────

namespace primitive {

/// Built-in primitive shape descriptor:
/// `type`: 1 = Sphere (`size.x = radius`),
///         2 = Box (`size = half_extents`),
///         3 = Capsule (`size.x = radius`, `size.y = half_length`).
struct PrimitiveShape {
    int32_t type = 0;
    Vec3f size = Vec3f::zero();
};

/// Single world-space contact emitted by Steel built-in primitive narrowphase.
struct PrimitiveContact {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal_ab = Vec3f::zero();
    int32_t slot = 0;
    uint32_t feature = 0;
};

/// Built-in primitive vs z = 0 ground plane (`collideWithGroundPlane` / Newton box corner order).
void collide_primitive_ground(
    const PrimitiveShape& shape,
    const Transformf& pose,
    float margin,
    std::vector<PrimitiveContact>& out);

/// Built-in primitive pair narrowphase (sphere/box/capsule + box-box SAT with
/// B-hysteresis, edge preference, Sutherland-Hodgman quad clipping, and
/// persistent feature-slot assignment using `steel_ref::FeatureSlots`).
void collide_primitive_pair(
    const PrimitiveShape& sa,
    const Transformf& pa,
    const PrimitiveShape& sb,
    const Transformf& pb,
    float margin,
    FeatureSlots* box_slots,
    uint8_t* out_reset_mask,
    std::vector<PrimitiveContact>& out);

}  // namespace primitive

// ── Traceable Analytic Contact Templates ───────────────────────────────────

/// Traceable signed separation gap between two spheres:
///   gap = ||center_b - center_a|| - (radius_a + radius_b)
/// Negative values indicate penetration; positive values indicate separation.
template <typename S>
inline S sphere_sphere_signed_gap(
    const Vec3<S>& center_a, const S& radius_a,
    const Vec3<S>& center_b, const S& radius_b
) {
    return length(center_b - center_a) - (radius_a + radius_b);
}

/// Traceable signed separation gap between a sphere and an infinite plane
/// passing through `plane_point` with unit outward normal `plane_normal`:
///   gap = dot(sphere_center - plane_point, plane_normal) - sphere_radius
/// Negative values indicate penetration; positive values indicate separation.
template <typename S>
inline S sphere_plane_signed_gap(
    const Vec3<S>& sphere_center, const S& sphere_radius,
    const Vec3<S>& plane_point, const Vec3<S>& plane_normal
) {
    return dot(sphere_center - plane_point, plane_normal) - sphere_radius;
}

}  // namespace steel_ref::collision
