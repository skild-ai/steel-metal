// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/collision/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref::collision {

enum class ConvexShapeKind : int32_t {
    Box,
    RectangularPlane,
    Sphere,
    Capsule,
    Cylinder,
    Cone,
    Ellipsoid,
    ConvexHull,
};

/// Local-space convex shape descriptor matching `ConvexNarrowPhase.Shape`:
/// - Box:              size = (hx, hy, hz) half-extents
/// - RectangularPlane: size = (hx, hy, 0) half-extents in local XY
/// - Sphere:           size.x = radius
/// - Capsule:          size = (radius, half_height, 0) along local Z
/// - Cylinder:         size = (radius, half_height, barrel_radius) along local Z
/// - Cone:             size = (radius, half_height, 0) along local Z
/// - Ellipsoid:        size = (rx, ry, rz) semi-axes
/// - ConvexHull:       hull_vertices / hull_vertex_count
struct ConvexShapeDesc {
    ConvexShapeKind kind = ConvexShapeKind::Box;
    Vec3f size = Vec3f::zero();
    const Vec3f* hull_vertices = nullptr;
    size_t hull_vertex_count = 0;
};

struct ConvexQueryOptions {
    float margin_a = 0.0f;
    float margin_b = 0.0f;
    float contact_threshold = 0.02f;
    int32_t max_iterations = 30;
};

enum class ConvexAlgorithm : int32_t {
    Gjk = 0,
    Mpr = 1,
    BoxFeature = 2,
};

enum class ConvexFailureKind : int32_t {
    None = 0,
    NonFiniteParameter,
    NegativeParameter,
    InvalidOrientation,
    DegenerateHull,
    InvalidIterationLimit,
    DidNotConvergeGjk,
    DidNotConvergeMpr,
    NonFiniteResult,
};

struct ConvexFailure {
    ConvexFailureKind kind = ConvexFailureKind::None;
    int32_t operand = 0;
    std::string detail;
};

struct ConvexContact {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal_a_to_b = Vec3f::zero();
    float signed_distance = 0.0f;
    uint8_t sort_key = 0;

    Vec3f center() const noexcept { return (point_a + point_b) * 0.5f; }
};

struct ConvexManifold {
    ConvexAlgorithm algorithm = ConvexAlgorithm::Gjk;
    Vec3f normal_a_to_b = Vec3f::zero();
    float signed_distance = 0.0f;
    std::vector<ConvexContact> contacts;

    bool intersects() const noexcept { return signed_distance <= 0.0f; }
};

struct ValidatedConvexShape {
    ConvexShapeKind kind = ConvexShapeKind::Box;
    Vec3f half_or_size = Vec3f::zero();
    std::vector<Vec3f> centered_vertices;
    Vec3f source_center = Vec3f::zero();
    float characteristic_scale = 0.0f;
    bool is_polytope = false;
};

/// Validate a convex shape descriptor and center convex hulls around their arithmetic mean.
bool convex_validate(
    const ConvexShapeDesc& desc,
    int32_t operand,
    ValidatedConvexShape& out,
    ConvexFailure* fail = nullptr);

/// Deterministic GJK/MPR + sampled-manifold query between two convex shapes.
bool convex_query(
    const ConvexShapeDesc& a,
    const Transformf& pose_a,
    const ConvexShapeDesc& b,
    const Transformf& pose_b,
    const ConvexQueryOptions& opt,
    ConvexManifold& out,
    ConvexFailure* fail = nullptr);

/// Query two already-validated convex shapes (including flat mesh triangles).
bool convex_query_validated(
    const ValidatedConvexShape& a,
    const Transformf& pose_a,
    const ValidatedConvexShape& b,
    const Transformf& pose_b,
    const ConvexQueryOptions& opt,
    ConvexManifold& out,
    ConvexFailure* fail = nullptr);

/// Signed distance and outward gradient from a validated convex shape to a local-space point.
bool convex_point_distance(
    const ValidatedConvexShape& shape,
    const Vec3f& local_point,
    float& out_distance,
    Vec3f& out_gradient);

/// Convert a scene collider descriptor into a `ConvexShapeDesc` (mirrors `CPUNarrowPhase.convexShape`).
ConvexShapeDesc collider_to_convex_shape(const CollisionScene& scene, const ColliderDesc& col) noexcept;

}  // namespace steel_ref::collision
