// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/math/algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace steel_ref::collision {

// ── Shape Enums ────────────────────────────────────────────────────────────

enum class ShapeKind : int32_t {
    Box = 0,          // size = full extents (sx, sy, sz); size.z == 0 => rectangular plane
    Sphere = 1,       // size.x = diameter
    Capsule = 2,      // size.x = cylinder length along local Z, size.y = radius
    Cylinder = 3,     // size.x = end radius, size.y = half-height along Z, size.z = barrel radius (0=flat)
    Cone = 4,         // size.x = base radius, size.y = half-height along Z (apex +h, base -h)
    Ellipsoid = 5,    // size = local semi-axes (rx, ry, rz)
    ConvexHull = 6,   // uses hull_vertices / convex_asset_id
    InfinitePlane = 7,// local XY plane, outward normal +Z
    MeshSDF = 8,      // uses MeshSDFData
};

inline bool is_curved_convex(ShapeKind k) noexcept {
    return k == ShapeKind::Cylinder || k == ShapeKind::Cone || k == ShapeKind::Ellipsoid;
}

// ── Internal Narrow-Phase Proxy & Contact Point ────────────────────────────

struct CollisionProxy {
    Vec3f position = Vec3f::zero();
    Quatf rotation = Quatf::identity();
    Vec3f size = Vec3f::zero();
    ShapeKind shape = ShapeKind::Box;
    Vec3f velocity_lin = Vec3f::zero();
    Vec3f velocity_ang = Vec3f::zero();
};

struct RawContactPoint {
    int32_t feature_key = 0;
    Vec3f r_a = Vec3f::zero();
    Vec3f r_b = Vec3f::zero();
    bool has_normal_ab = false;
    Vec3f normal_ab = Vec3f::zero();
};

// ── MeshSDF & Convex Asset Descriptors ─────────────────────────────────────

struct MeshFeatureEdge {
    Vec3f v0 = Vec3f::zero();
    Vec3f v1 = Vec3f::zero();
    uint32_t owned = 0;  // bit 0: owns v0, bit 1: owns v1
};

struct MeshSDFData {
    Vec3f center = Vec3f::zero();
    Vec3f size = Vec3f::zero();
    Vec3f origin = Vec3f::zero();
    float voxel_size = 0.0f;
    Vec3f cell_size = Vec3f::zero();
    int32_t dims[3] = {0, 0, 0};
    int32_t brick_dims[3] = {0, 0, 0};
    int32_t coarse_dims[3] = {0, 0, 0};

    std::vector<float> coarse_distances;
    std::vector<uint32_t> brick_table;     // 0xFFFFFFFF = empty brick
    std::vector<float> brick_distances;    // active_bricks * 512

    std::vector<Vec3f> vertices;
    std::vector<uint32_t> triangles;       // flat 3 * tri_count
    std::vector<int32_t> support_vertex_indices;
    std::vector<MeshFeatureEdge> contact_edges;
};

struct ConvexHullAssetData {
    std::vector<Vec3f> vertices;
    Vec3f bounds_min = Vec3f::zero();
    Vec3f bounds_max = Vec3f::zero();
    Vec3f support_center = Vec3f::zero();
    float bounding_radius = 0.0f;
};

// ── Scene Descriptors for CollisionProducer ────────────────────────────────

struct BodyDesc {
    bool is_dynamic = true;
    Vec3f initial_position = Vec3f::zero();
    Quatf initial_rotation = Quatf::identity();
};

struct ColliderDesc {
    int32_t body = 0;
    ShapeKind shape = ShapeKind::Box;
    Vec3f size = Vec3f::zero();
    Vec3f local_position = Vec3f::zero();
    Quatf local_rotation = Quatf::identity();
    float friction = 0.8f;           // static friction
    float dynamic_friction = 0.8f;   // sliding friction
    float restitution = 0.0f;
    uint32_t collision_group = 0;
    bool collides_with_shared_geometry = true;
    bool collision_enabled = true;
    bool is_infinite_plane = false;
    bool uses_world_space_round_anchor = false;
    float surface_margin = 0.0f;
    float contact_gap = std::numeric_limits<float>::quiet_NaN();  // NaN => unset
    int32_t convex_asset_id = -1;
    std::vector<Vec3f> convex_hull_vertices;
    std::shared_ptr<const MeshSDFData> mesh_sdf;

    // Derived in validate_and_prepare_scene()
    Vec3f local_bounds_center = Vec3f::zero();
    Vec3f local_bounds_half = Vec3f::zero();
    float bounding_radius = 0.0f;
    Vec3f prediction_center = Vec3f::zero();
    float prediction_radius = 0.0f;

    bool has_convex_hull() const noexcept {
        return convex_asset_id >= 0 || !convex_hull_vertices.empty() || shape == ShapeKind::ConvexHull;
    }

    float contact_core_radius() const noexcept {
        if (has_convex_hull() || is_infinite_plane || shape == ShapeKind::InfinitePlane || mesh_sdf) {
            return 0.0f;
        }
        if (shape == ShapeKind::Sphere) return size.x * 0.5f;
        if (shape == ShapeKind::Capsule) return size.y;
        return 0.0f;
    }
};

struct PairIndex {
    int32_t a = 0;
    int32_t b = 0;
};

struct ProducerSettings {
    float collision_margin = 0.004f;
    float dt = 1.0f / 240.0f;
    float speculative_contact_gap_max = -1.0f;  // < 0 => disabled
    FrictionCombineMode friction_combine = FrictionCombineMode::GeometricMean;
    RestitutionCombineMode restitution_combine = RestitutionCombineMode::Average;
};

struct CollisionScene {
    ProducerSettings settings{};
    std::vector<BodyDesc> bodies;
    std::vector<ColliderDesc> colliders;
    std::vector<ConvexHullAssetData> convex_assets;
    std::vector<PairIndex> excluded_body_pairs;  // from non-colliding joints, springs, exclusions
};

// ── Curved Convex Exact Support & Bounds (Traceable) ───────────────────────

inline bool valid_curved_size(ShapeKind kind, const Vec3f& s) noexcept {
    if (!is_finite_vec(s) || !(s.x > 0.0f)) return false;
    switch (kind) {
        case ShapeKind::Ellipsoid: return s.y > 0.0f && s.z > 0.0f;
        case ShapeKind::Cone: return s.y >= 0.0f;
        case ShapeKind::Cylinder: return s.y >= 0.0f && (s.z == 0.0f || s.z >= s.y);
        default: return true;
    }
}

template <typename S>
inline Vec3<S> curved_support(ShapeKind kind, const Vec3<S>& d, const Vec3<S>& s) {
    if (kind == ShapeKind::Ellipsoid) {
        const Vec3<S> ad = hadamard(s, d);
        const S l2 = length_sq(ad);
        if constexpr (!is_traced_v<S>) {
            if (l2 > ops::constant<S>(1e-30)) {
                return hadamard(s, ad * (ops::one<S>() / ops::sqrt(l2)));
            }
            return Vec3<S>(s.x, ops::zero<S>(), ops::zero<S>());
        } else {
            const auto valid = ops::gt(l2, ops::constant<S>(1e-30));
            const S inv = ops::one<S>() / ops::sqrt(ops::select(valid, l2, ops::one<S>()));
            return select(valid, hadamard(s, ad * inv), Vec3<S>(s.x, ops::zero<S>(), ops::zero<S>()));
        }
    }
    const Vec2<S> xy(d.x, d.y);
    const S lateral = length(xy);
    Vec2<S> radial;
    if constexpr (!is_traced_v<S>) {
        radial = lateral > ops::zero<S>() ? (xy / lateral) : Vec2<S>(ops::one<S>(), ops::zero<S>());
    } else {
        const auto has_lat = ops::gt(lateral, ops::zero<S>());
        const S safe_lat = ops::select(has_lat, lateral, ops::one<S>());
        radial = Vec2<S>(
            ops::select(has_lat, xy.x / safe_lat, ops::one<S>()),
            ops::select(has_lat, xy.y / safe_lat, ops::zero<S>()));
    }
    if (kind == ShapeKind::Cone) {
        const auto apex = ops::ge(ops::constant<S>(2.0) * s.y * d.z, s.x * lateral);
        return select(
            apex,
            Vec3<S>(ops::zero<S>(), ops::zero<S>(), s.y),
            Vec3<S>(radial.x * s.x, radial.y * s.x, -s.y));
    }
    // Cylinder
    if constexpr (!is_traced_v<S>) {
        if (s.z == ops::zero<S>()) {
            const S z = d.z == ops::zero<S>()
                ? ops::zero<S>()
                : (d.z > ops::zero<S>() ? s.y : -s.y);
            return Vec3<S>(radial.x * s.x, radial.y * s.x, z);
        }
        const S len = length(d);
        S z = ops::zero<S>();
        if (len > ops::zero<S>()) {
            const S raw = s.z * d.z / len;
            z = raw < -s.y ? -s.y : (raw > s.y ? s.y : raw);
        }
        const S t1 = (s.z - z) * (s.z + z);
        const S t2 = (s.z - s.y) * (s.z + s.y);
        const S denom =
            ops::sqrt(ops::max(t1, ops::zero<S>())) +
            ops::sqrt(ops::max(t2, ops::zero<S>()));
        const S r = denom > ops::zero<S>() ? (s.x + (s.y - z) * (s.y + z) / denom) : s.x;
        return Vec3<S>(radial.x * r, radial.y * r, z);
    } else {
        const auto is_flat = ops::eq(s.z, ops::zero<S>());
        const S flat_z = ops::select(
            ops::eq(d.z, ops::zero<S>()),
            ops::zero<S>(),
            ops::select(ops::gt(d.z, ops::zero<S>()), s.y, -s.y));
        const Vec3<S> flat_res(radial.x * s.x, radial.y * s.x, flat_z);

        const S len = length(d);
        const auto has_len = ops::gt(len, ops::zero<S>());
        const S safe_len = ops::select(has_len, len, ops::one<S>());
        const S z = ops::select(has_len, ops::clamp(s.z * d.z / safe_len, -s.y, s.y), ops::zero<S>());
        const S t1 = (s.z - z) * (s.z + z);
        const S t2 = (s.z - s.y) * (s.z + s.y);
        const S denom =
            ops::sqrt(ops::max(t1, ops::zero<S>())) +
            ops::sqrt(ops::max(t2, ops::zero<S>()));
        const auto has_denom = ops::gt(denom, ops::zero<S>());
        const S safe_denom = ops::select(has_denom, denom, ops::one<S>());
        const S r = ops::select(has_denom, s.x + (s.y - z) * (s.y + z) / safe_denom, s.x);
        const Vec3<S> barrel_res(radial.x * r, radial.y * r, z);
        return select(is_flat, flat_res, barrel_res);
    }
}

inline Vec3f curved_bounds_half(ShapeKind kind, const Vec3f& s) noexcept {
    if (kind == ShapeKind::Ellipsoid) return s;
    if (kind == ShapeKind::Cylinder && s.z > 0.0f) {
        const float r = curved_support(kind, Vec3f(1.0f, 0.0f, 0.0f), s).x;
        return Vec3f(r, r, s.y);
    }
    return Vec3f(s.x, s.x, s.y);
}

inline float curved_bounding_radius(ShapeKind kind, const Vec3f& s) noexcept {
    if (kind == ShapeKind::Ellipsoid) return max_comp(s);
    const float diag = std::sqrt(s.x * s.x + s.y * s.y);
    return std::max(diag, curved_bounds_half(kind, s).x);
}

/// Validate scene collision geometry and compute derived collider bounds/prediction radii.
Status validate_and_prepare_scene(CollisionScene& scene, std::string* err = nullptr);

}  // namespace steel_ref::collision
