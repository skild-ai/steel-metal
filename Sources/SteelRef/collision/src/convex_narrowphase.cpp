// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// This file is an altered C++ reference implementation inspired by Newton's
// support-map, MPR, GJK, and multi-contact code at commit
// 37b75a212112cebc35bdbfb521357b8a2900d6be, plus centered-box MPR support from
// commit 8e2f385a. The MPR, GJK simplex, and manifold algorithms in Newton are
// derived from Jitter Physics 2 (MIT), and MPR is in turn based on XenoCollide
// (zlib). See Documentation/THIRD_PARTY_NOTICES.md.

#include "steel_ref/collision/convex.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace steel_ref::collision {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kAntiFlickerEpsilon = 1.0e-4f;
constexpr float kMprEpsilon = 1.0e-5f;
constexpr float kGjkEpsilon = 1.0e-4f;
constexpr float kMinimumVectorLengthSquared = 1.0e-16f;
constexpr float kMprNumericEpsilon = 1.0e-16f;
constexpr float kGjkSimplexEpsilon = 1.0e-8f;
constexpr int32_t kMaximumContacts = 5;
constexpr float kBoxSupportDeadband = 1.0e-10f;
constexpr float kCenteredBoxTieEpsilon = 1.0e-6f;
constexpr size_t kMaximumRawHullVertices = static_cast<size_t>(std::numeric_limits<uint32_t>::max());

inline bool set_failure(ConvexFailure* fail, ConvexFailureKind kind, int32_t operand, const char* detail) {
    if (fail != nullptr) {
        fail->kind = kind;
        fail->operand = operand;
        fail->detail = detail != nullptr ? detail : "";
    }
    return false;
}

inline bool is_finite_quat(const Quatf& q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

inline Vec3f safe_normalize(const Vec3f& value, const Vec3f& fallback) noexcept {
    const float sq = length_sq(value);
    if (std::isfinite(sq) && sq > kMinimumVectorLengthSquared) {
        return value / std::sqrt(sq);
    }
    return fallback;
}

inline bool is_box_like(ConvexShapeKind k) noexcept {
    return k == ConvexShapeKind::Box || k == ConvexShapeKind::RectangularPlane;
}

inline Vec3f box_half_extents(const ValidatedConvexShape& s) noexcept {
    if (s.kind == ConvexShapeKind::RectangularPlane) {
        return Vec3f(s.half_or_size.x, s.half_or_size.y, 0.0f);
    }
    return s.half_or_size;
}

Vec3f shape_support(const ValidatedConvexShape& shape, const Vec3f& direction, bool centered_box_ties = false) noexcept {
    switch (shape.kind) {
        case ConvexShapeKind::Box:
        case ConvexShapeKind::RectangularPlane: {
            const Vec3f half = box_half_extents(shape);
            const float direction_scale =
                std::max(std::fabs(direction.x), std::max(std::fabs(direction.y), std::fabs(direction.z)));
            const float threshold = kBoxSupportDeadband * direction_scale;
            Vec3f result(
                direction.x >= -threshold ? half.x : -half.x,
                direction.y >= -threshold ? half.y : -half.y,
                direction.z >= -threshold ? half.z : -half.z);
            if (centered_box_ties) {
                const Vec3f contribution = hadamard(cwise_abs(direction), half);
                const float tie = kCenteredBoxTieEpsilon * (contribution.x + contribution.y + contribution.z);
                if (contribution.x <= tie) result.x = 0.0f;
                if (contribution.y <= tie) result.y = 0.0f;
                if (contribution.z <= tie) result.z = 0.0f;
            }
            return result;
        }
        case ConvexShapeKind::Sphere:
            return safe_normalize(direction, Vec3f(1.0f, 0.0f, 0.0f)) * shape.half_or_size.x;
        case ConvexShapeKind::Capsule: {
            Vec3f result = safe_normalize(direction, Vec3f(1.0f, 0.0f, 0.0f)) * shape.half_or_size.x;
            result.z += direction.z >= 0.0f ? shape.half_or_size.y : -shape.half_or_size.y;
            return result;
        }
        case ConvexShapeKind::Cylinder:
            return curved_support(ShapeKind::Cylinder, direction, shape.half_or_size);
        case ConvexShapeKind::Cone:
            return curved_support(ShapeKind::Cone, direction, shape.half_or_size);
        case ConvexShapeKind::Ellipsoid:
            return curved_support(ShapeKind::Ellipsoid, direction, shape.half_or_size);
        case ConvexShapeKind::ConvexHull: {
            if (shape.centered_vertices.empty()) return Vec3f::zero();
            Vec3f best = shape.centered_vertices[0];
            float best_dot = dot(best, direction);
            for (size_t i = 1; i < shape.centered_vertices.size(); ++i) {
                const float candidate = dot(shape.centered_vertices[i], direction);
                if (candidate > best_dot) {
                    best = shape.centered_vertices[i];
                    best_dot = candidate;
                }
            }
            return best;
        }
    }
    return Vec3f::zero();
}

bool has_three_dimensional_rank(const Vec3f* vertices, size_t count, float scale) noexcept {
    const float tolerance = std::max(scale * 1.0e-6f, 1.0e-7f);
    const float tolerance_sq = tolerance * tolerance;
    const Vec3f p0 = vertices[0];

    Vec3f p1 = p0;
    float best_d1 = -1.0f;
    for (size_t i = 0; i < count; ++i) {
        const float d2 = length_sq(vertices[i] - p0);
        if (d2 > best_d1) {
            best_d1 = d2;
            p1 = vertices[i];
        }
    }
    if (!(best_d1 > tolerance_sq)) {
        return false;
    }

    const Vec3f line = p1 - p0;
    const float line_sq = length_sq(line);
    Vec3f p2 = p0;
    float best_d2 = -1.0f;
    for (size_t i = 0; i < count; ++i) {
        const float c2 = length_sq(cross(line, vertices[i] - p0));
        if (c2 > best_d2) {
            best_d2 = c2;
            p2 = vertices[i];
        }
    }
    if (!(best_d2 > tolerance_sq * line_sq)) {
        return false;
    }

    const Vec3f plane_normal = cross(line, p2 - p0);
    const float plane_length = length(plane_normal);
    if (!(plane_length > 0.0f)) {
        return false;
    }
    float max_plane_distance = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const float dist = std::fabs(dot(vertices[i] - p0, plane_normal)) / plane_length;
        if (dist > max_plane_distance) {
            max_plane_distance = dist;
        }
    }
    return max_plane_distance > tolerance;
}

bool validate_options(const ConvexQueryOptions& opt, ConvexFailure* fail) {
    if (!std::isfinite(opt.margin_a)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, 0, "margin_a is non-finite");
    }
    if (!std::isfinite(opt.margin_b)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, 0, "margin_b is non-finite");
    }
    if (opt.margin_a < 0.0f || opt.margin_b < 0.0f) {
        return set_failure(fail, ConvexFailureKind::NegativeParameter, opt.margin_a < 0.0f ? 0 : 1, "negative margin");
    }
    if (!std::isfinite(opt.contact_threshold)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, 0, "contact_threshold is non-finite");
    }
    if (opt.contact_threshold < 0.0f) {
        return set_failure(fail, ConvexFailureKind::NegativeParameter, 0, "negative contact_threshold");
    }
    if (opt.max_iterations < 1 || opt.max_iterations > 128) {
        return set_failure(fail, ConvexFailureKind::InvalidIterationLimit, 0, "max_iterations out of [1, 128]");
    }
    return true;
}

bool normalize_orientation(const Quatf& q, int32_t operand, Quatf& out, ConvexFailure* fail) {
    if (!is_finite_quat(q)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite orientation");
    }
    const float norm_sq = q.norm_sq();
    if (!std::isfinite(norm_sq) || !(norm_sq > 1.0e-12f)) {
        return set_failure(fail, ConvexFailureKind::InvalidOrientation, operand, "degenerate orientation");
    }
    const float inv = 1.0f / std::sqrt(norm_sq);
    out = Quatf(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
    return true;
}

struct RelativeTransform {
    Vec3f position_a = Vec3f::zero();
    Quatf orientation_a = Quatf::identity();
    Vec3f relative_position_b = Vec3f::zero();
    Quatf relative_orientation_b = Quatf::identity();
};

bool compute_relative_transform(
    const Transformf& pose_a,
    const Vec3f& source_center_a,
    const Transformf& pose_b,
    const Vec3f& source_center_b,
    RelativeTransform& out,
    ConvexFailure* fail
) {
    if (!is_finite_vec(pose_a.pos)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, 0, "non-finite position A");
    }
    if (!is_finite_vec(pose_b.pos)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteParameter, 1, "non-finite position B");
    }
    Quatf orient_a = Quatf::identity();
    Quatf orient_b = Quatf::identity();
    if (!normalize_orientation(pose_a.rot, 0, orient_a, fail)) return false;
    if (!normalize_orientation(pose_b.rot, 1, orient_b, fail)) return false;

    const Vec3f centered_pos_a = pose_a.pos + orient_a.act(source_center_a);
    const Vec3f centered_pos_b = pose_b.pos + orient_b.act(source_center_b);
    if (!is_finite_vec(centered_pos_a) || !is_finite_vec(centered_pos_b)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "non-finite centered position");
    }
    const Quatf inv_a = orient_a.inverse();
    out.position_a = centered_pos_a;
    out.orientation_a = orient_a;
    out.relative_position_b = inv_a.act(centered_pos_b - centered_pos_a);
    out.relative_orientation_b = (inv_a * orient_b).normalized();
    return true;
}

// ── Support mapping and MPR ────────────────────────────────────────────────

struct SupportVertex {
    Vec3f point_b = Vec3f::zero();
    Vec3f delta = Vec3f::zero();  // point_a - point_b in A-local space

    Vec3f point_a() const noexcept { return point_b + delta; }
};

struct SupportContext {
    const ValidatedConvexShape& a;
    const ValidatedConvexShape& b;
    Quatf orientation_b = Quatf::identity();
    Vec3f position_b = Vec3f::zero();

    SupportVertex center_vertex() const noexcept {
        // Both validated shapes are centered at local origin.
        return SupportVertex{position_b, -position_b};
    }

    Vec3f support_b(const Vec3f& direction_in_a, bool centered_box_ties = false) const noexcept {
        const Vec3f direction_in_b = orientation_b.inverse().act(direction_in_a);
        return orientation_b.act(shape_support(b, direction_in_b, centered_box_ties)) + position_b;
    }

    SupportVertex minkowski_support(const Vec3f& direction, float extend, bool centered_box_ties) const noexcept {
        Vec3f point_a = shape_support(a, direction, centered_box_ties);
        Vec3f point_b = support_b(-direction, centered_box_ties);
        if (extend != 0.0f) {
            const Vec3f offset = safe_normalize(direction, Vec3f(1.0f, 0.0f, 0.0f)) * (0.5f * extend);
            point_a += offset;
            point_b -= offset;
        }
        return SupportVertex{point_b, point_a - point_b};
    }
};

struct LocalQuery {
    ConvexAlgorithm algorithm = ConvexAlgorithm::Gjk;
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    float signed_distance = 0.0f;

    bool is_finite() const noexcept {
        return is_finite_vec(point_a) && is_finite_vec(point_b) &&
               is_finite_vec(normal) && std::isfinite(signed_distance);
    }

    LocalQuery with_normalized_normal() const noexcept {
        LocalQuery copy = *this;
        copy.normal = safe_normalize(normal, Vec3f(1.0f, 0.0f, 0.0f));
        return copy;
    }
};

// Closest point in the closed flat-ended cylinder, in its local frame.
inline Vec3f cylinder_projection(const Vec3f& p, float radius, float half_height) noexcept {
    const float radial = std::hypot(p.x, p.y);
    const float scale = radial > radius ? (radius / radial) : 1.0f;
    return Vec3f(p.x * scale, p.y * scale, std::clamp(p.z, -half_height, half_height));
}

// For an exterior sphere or capsule axis, its nearest point to the solid flat cylinder is also
// the center of its spherical witness. The derivative of half the squared distance is
// dot(axis, p - projection(p)); monotonicity brackets the minimizing segment point.
bool round_cylinder_witness(const SupportContext& ctx, LocalQuery& out) noexcept {
    const bool cylinder_first = (ctx.a.kind == ConvexShapeKind::Cylinder);
    const ValidatedConvexShape& cylinder = cylinder_first ? ctx.a : ctx.b;
    const ValidatedConvexShape& round = cylinder_first ? ctx.b : ctx.a;
    if (cylinder.kind != ConvexShapeKind::Cylinder || cylinder.half_or_size.z != 0.0f ||
        (round.kind != ConvexShapeKind::Sphere && round.kind != ConvexShapeKind::Capsule)) {
        return false;
    }

    Vec3f middle = Vec3f::zero();
    Vec3f axis = Vec3f::zero();
    if (cylinder_first) {
        middle = ctx.position_b;
        axis = ctx.orientation_b.act(Vec3f(0.0f, 0.0f, 1.0f));
    } else {
        const Quatf inv_b = ctx.orientation_b.inverse();
        middle = inv_b.act(-ctx.position_b);
        axis = inv_b.act(Vec3f(0.0f, 0.0f, 1.0f));
    }

    const float radius = round.half_or_size.x;
    const float half_length = (round.kind == ConvexShapeKind::Capsule) ? round.half_or_size.y : 0.0f;
    const float cr = cylinder.half_or_size.x;
    const float ch = cylinder.half_or_size.y;

    float lo = -half_length;
    float hi = half_length;
    Vec3f p = middle + axis * lo;
    Vec3f nearest = cylinder_projection(p, cr, ch);
    if (half_length > 0.0f && dot(axis, p - nearest) < 0.0f) {
        p = middle + axis * hi;
        nearest = cylinder_projection(p, cr, ch);
        if (dot(axis, p - nearest) > 0.0f) {
            for (int iter = 0; iter < 24; ++iter) {
                const float t = 0.5f * (lo + hi);
                p = middle + axis * t;
                nearest = cylinder_projection(p, cr, ch);
                const float derivative = dot(axis, p - nearest);
                if (derivative == 0.0f) break;
                if (derivative < 0.0f) {
                    lo = t;
                } else {
                    hi = t;
                }
            }
        }
    }

    const float distance = length(p - nearest);
    if (!std::isfinite(distance) || distance <= 1.0e-7f) {
        return false;
    }
    const Vec3f n = (p - nearest) / distance;
    const Vec3f cylinder_pt = nearest;
    const Vec3f round_pt = p - n * radius;
    const float signed_dist = distance - radius;
    const ConvexAlgorithm alg = (signed_dist <= 0.0f) ? ConvexAlgorithm::Mpr : ConvexAlgorithm::Gjk;

    if (cylinder_first) {
        out = LocalQuery{alg, cylinder_pt, round_pt, n, signed_dist};
    } else {
        out = LocalQuery{
            alg,
            ctx.position_b + ctx.orientation_b.act(round_pt),
            ctx.position_b + ctx.orientation_b.act(cylinder_pt),
            -ctx.orientation_b.act(n),
            signed_dist};
    }
    return out.is_finite();
}

// A convex segment joining the other shape's axial extrema spans the cap plane until it has
// moved the nearer axial escape distance. If both ends are at least that far inside the rim,
// no shorter translation can remove the segment from the cylinder, including across the side.
bool cylinder_penetration_witness(const SupportContext& ctx, LocalQuery& out) noexcept {
    const bool cap_a = (ctx.a.kind == ConvexShapeKind::Cylinder && ctx.a.half_or_size.z == 0.0f &&
                        ctx.b.kind != ConvexShapeKind::RectangularPlane &&
                        ctx.b.kind != ConvexShapeKind::Cylinder);
    const bool cap_b = (ctx.b.kind == ConvexShapeKind::Cylinder && ctx.b.half_or_size.z == 0.0f &&
                        ctx.a.kind != ConvexShapeKind::RectangularPlane &&
                        ctx.a.kind != ConvexShapeKind::Cylinder);
    if (!cap_a && !cap_b) return false;

    const ValidatedConvexShape& cap = cap_a ? ctx.a : ctx.b;
    const ValidatedConvexShape& other = cap_a ? ctx.b : ctx.a;

    const Quatf other_rot = cap_a ? ctx.orientation_b : ctx.orientation_b.inverse();
    const Vec3f other_pos = cap_a ? ctx.position_b : other_rot.act(-ctx.position_b);
    const Quatf other_rot_inv = other_rot.inverse();

    auto other_support = [&](const Vec3f& dir_in_cap) noexcept -> Vec3f {
        return other_pos + other_rot.act(shape_support(other, other_rot_inv.act(dir_in_cap), false));
    };

    const Vec3f z(0.0f, 0.0f, 1.0f);
    const Vec3f lo = other_support(-z);
    const Vec3f hi = other_support(z);
    const float cr = cap.half_or_size.x;
    const float ch = cap.half_or_size.y;
    const float top = ch - lo.z;
    const float bottom = hi.z + ch;
    const float depth = std::min(top, bottom);
    const float rim_clearance = cr - std::max(std::hypot(lo.x, lo.y), std::hypot(hi.x, hi.y));
    const float error = 16.0f * std::numeric_limits<float>::epsilon() *
                        (1.0f + cr + length(other_pos) + other.characteristic_scale);
    if (!is_finite_vec(lo) || !is_finite_vec(hi) ||
        !(depth > error) || !(rim_clearance > depth + error)) {
        return false;
    }

    const Vec3f point = (top <= bottom) ? lo : hi;
    const Vec3f normal = (top <= bottom) ? z : -z;
    const Vec3f on_cap = point + normal * depth;
    if (cap_a) {
        out = LocalQuery{ConvexAlgorithm::Mpr, on_cap, point, normal, -depth};
    } else {
        out = LocalQuery{
            ConvexAlgorithm::Mpr,
            ctx.position_b + ctx.orientation_b.act(point),
            ctx.position_b + ctx.orientation_b.act(on_cap),
            -ctx.orientation_b.act(normal),
            -depth};
    }
    return out.is_finite();
}

bool box_hull_feature(const SupportContext& ctx, LocalQuery& out) noexcept {
    Vec3f half = Vec3f::zero();
    const ValidatedConvexShape* hull = nullptr;
    Vec3f center = Vec3f::zero();
    Quatf rotation = Quatf::identity();
    bool box_first = false;

    if (is_box_like(ctx.a.kind) && ctx.b.kind == ConvexShapeKind::ConvexHull) {
        half = box_half_extents(ctx.a);
        hull = &ctx.b;
        center = ctx.position_b;
        rotation = ctx.orientation_b;
        box_first = true;
    } else if (ctx.a.kind == ConvexShapeKind::ConvexHull && is_box_like(ctx.b.kind)) {
        half = box_half_extents(ctx.b);
        hull = &ctx.a;
        const Quatf inv = ctx.orientation_b.inverse();
        center = inv.act(-ctx.position_b);
        rotation = inv;
        box_first = false;
    } else {
        return false;
    }

    auto support = [&](const Vec3f& n) noexcept -> Vec3f {
        return center + rotation.act(shape_support(*hull, rotation.inverse().act(-n), false));
    };
    auto make_witness = [&](const Vec3f& box_pt, const Vec3f& hull_pt, const Vec3f& n, float gap) noexcept -> LocalQuery {
        if (box_first) {
            return LocalQuery{ConvexAlgorithm::BoxFeature, box_pt, hull_pt, n, gap};
        }
        return LocalQuery{
            ConvexAlgorithm::BoxFeature,
            ctx.position_b + ctx.orientation_b.act(hull_pt),
            ctx.position_b + ctx.orientation_b.act(box_pt),
            -ctx.orientation_b.act(n),
            gap};
    };

    const float error = 8.0f * std::numeric_limits<float>::epsilon() *
                        (1.0f + length(center) + length(half) + hull->characteristic_scale);
    const Vec3f side(
        center.x < 0.0f ? -1.0f : 1.0f,
        center.y < 0.0f ? -1.0f : 1.0f,
        center.z < 0.0f ? -1.0f : 1.0f);

    for (int axis = 0; axis < 3; ++axis) {
        const int j = (axis + 1) % 3;
        const int k = (axis + 2) % 3;
        Vec3f normal = Vec3f::zero();
        normal[axis] = side[axis];
        const Vec3f point = support(normal);
        const float gap = dot(normal, point) - half[axis];
        const float clearance = std::min(
            half[j] - std::fabs(point[j]),
            std::min(half[k] - std::fabs(point[k]), half[axis] + dot(normal, point)));
        if (clearance > std::max(-gap, 0.0f) + error) {
            out = make_witness(point - gap * normal, point, normal, gap);
            return true;
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        const int j = (axis + 1) % 3;
        const int k = (axis + 2) % 3;
        if (!(std::fabs(std::fabs(center[j]) - half[j]) <= hull->characteristic_scale &&
              std::fabs(std::fabs(center[k]) - half[k]) <= hull->characteristic_scale)) {
            continue;
        }
        Vec3f edge = Vec3f::zero();
        Vec3f low = Vec3f::zero();
        Vec3f high = Vec3f::zero();
        low[j] = side[j];
        high[k] = side[k];
        edge[j] = half[j] * side[j];
        edge[k] = half[k] * side[k];
        Vec3f left = support(low);
        Vec3f right = support(high);
        if (!((left[k] - edge[k]) * side[k] >= 0.0f && (right[j] - edge[j]) * side[j] >= 0.0f)) {
            continue;
        }
        for (int iter = 0; iter < 18; ++iter) {
            const Vec3f sum = low + high;
            const Vec3f normal = sum / length(sum);
            const Vec3f p = support(normal);
            const float slope =
                (p[k] - edge[k]) * side[k] * std::fabs(normal[j]) -
                (p[j] - edge[j]) * side[j] * std::fabs(normal[k]);
            if (slope > 0.0f) {
                low = normal;
                left = p;
            } else {
                high = normal;
                right = p;
            }
        }
        Vec3f segment = right - left;
        Vec3f offset = left - edge;
        segment[axis] = 0.0f;
        offset[axis] = 0.0f;
        const float squared = length_sq(segment);
        const float t = squared > 0.0f ? std::min(1.0f, std::max(0.0f, -dot(offset, segment) / squared)) : 0.0f;
        const Vec3f p = left + t * (right - left);
        if (!(std::fabs(p[axis]) < half[axis] - error)) {
            continue;
        }
        edge[axis] = p[axis];
        const Vec3f delta = p - edge;
        const float gap = length(delta);
        if (!(gap > error && delta[j] * side[j] >= 0.0f && delta[k] * side[k] >= 0.0f)) {
            continue;
        }
        const Vec3f normal = delta / gap;
        if (std::fabs(dot(normal, support(normal) - edge) - gap) <= error) {
            out = make_witness(edge, p, normal, gap);
            return true;
        }
    }
    return false;
}

struct MprOverlap {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    float penetration = 0.0f;
};

struct MprResult {
    enum class Kind { Overlap, Separated, Inconclusive };
    Kind kind = Kind::Inconclusive;
    MprOverlap overlap{};
};

MprResult solve_mpr(const SupportContext& ctx, float extend, int32_t max_iterations) noexcept {
    SupportVertex v0 = ctx.center_vertex();
    if (length_sq(v0.delta) < kMprNumericEpsilon) {
        float best_dot = -std::numeric_limits<float>::max();
        Vec3f best_direction(1.0f, 0.0f, 0.0f);
        const Vec3f axes[3] = {Vec3f(1.0f, 0.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f), Vec3f(0.0f, 0.0f, 1.0f)};
        for (const Vec3f& axis : axes) {
            const SupportVertex probe = ctx.minkowski_support(axis, extend, true);
            const float candidate = dot(probe.delta, axis);
            if (candidate > best_dot) {
                best_dot = candidate;
                best_direction = axis;
            }
        }
        v0.delta = best_direction * 1.0e-5f;
    }

    Vec3f normal = -v0.delta;
    SupportVertex v1 = ctx.minkowski_support(normal, extend, true);
    if (dot(v1.delta, normal) <= 0.0f) {
        return MprResult{MprResult::Kind::Separated, {}};
    }

    normal = cross(v1.delta, v0.delta);
    if (length_sq(normal) < kMprNumericEpsilon * kMprNumericEpsilon) {
        normal = safe_normalize(v1.delta - v0.delta, Vec3f(1.0f, 0.0f, 0.0f));
        const float penetration = dot(v1.delta, normal);
        if (!std::isfinite(penetration)) {
            return MprResult{MprResult::Kind::Inconclusive, {}};
        }
        return MprResult{MprResult::Kind::Overlap, MprOverlap{v1.point_a(), v1.point_b, normal, penetration}};
    }

    SupportVertex v2 = ctx.minkowski_support(normal, extend, true);
    if (dot(v2.delta, normal) <= 0.0f) {
        return MprResult{MprResult::Kind::Separated, {}};
    }

    Vec3f temp1 = v1.delta - v0.delta;
    Vec3f temp2 = v2.delta - v0.delta;
    normal = cross(temp1, temp2);
    if (dot(normal, v0.delta) > 0.0f) {
        std::swap(v1, v2);
        normal = -normal;
    }

    SupportVertex v3{};
    bool found_portal = false;
    for (int32_t iter = 0; iter <= max_iterations; ++iter) {
        v3 = ctx.minkowski_support(normal, extend, true);
        if (dot(v3.delta, normal) <= 0.0f) {
            return MprResult{MprResult::Kind::Separated, {}};
        }

        temp1 = cross(v1.delta, v3.delta);
        if (dot(temp1, v0.delta) < 0.0f) {
            v2 = v3;
            normal = cross(v1.delta - v0.delta, v3.delta - v0.delta);
            continue;
        }

        temp1 = cross(v3.delta, v2.delta);
        if (dot(temp1, v0.delta) < 0.0f) {
            v1 = v3;
            normal = cross(v3.delta - v0.delta, v2.delta - v0.delta);
            continue;
        }
        found_portal = true;
        break;
    }
    if (!found_portal) {
        return MprResult{MprResult::Kind::Inconclusive, {}};
    }

    bool hit = false;
    for (int32_t phase = 1; phase <= max_iterations + 1; ++phase) {
        temp1 = v2.delta - v1.delta;
        temp2 = v3.delta - v1.delta;
        normal = cross(temp1, temp2);
        const float normal_sq = length_sq(normal);
        if (!(normal_sq >= kMprNumericEpsilon * kMprNumericEpsilon)) {
            return MprResult{MprResult::Kind::Inconclusive, {}};
        }

        if (!hit) {
            hit = dot(normal, v1.delta) >= 0.0f;
        }

        const SupportVertex v4 = ctx.minkowski_support(normal, extend, true);
        const float delta = dot(v4.delta - v3.delta, normal);
        float penetration = dot(v4.delta, normal);

        if (delta * delta <= kMprEpsilon * kMprEpsilon * normal_sq ||
            penetration <= 0.0f ||
            phase > max_iterations) {
            if (!hit) {
                return MprResult{MprResult::Kind::Separated, {}};
            }
            const float inv_normal = 1.0f / std::sqrt(normal_sq);
            penetration *= inv_normal;
            normal *= inv_normal;

            Vec3f temp3 = cross(v1.delta, temp1);
            const float gamma = dot(temp3, normal) * inv_normal;
            temp3 = cross(temp2, v1.delta);
            const float beta = dot(temp3, normal) * inv_normal;
            const float alpha = 1.0f - gamma - beta;
            const Vec3f point_a = alpha * v1.point_a() + beta * v2.point_a() + gamma * v3.point_a();
            const Vec3f point_b = alpha * v1.point_b + beta * v2.point_b + gamma * v3.point_b;
            if (!is_finite_vec(point_a) || !is_finite_vec(point_b) ||
                !is_finite_vec(normal) || !std::isfinite(penetration)) {
                return MprResult{MprResult::Kind::Inconclusive, {}};
            }
            return MprResult{MprResult::Kind::Overlap, MprOverlap{point_a, point_b, normal, penetration}};
        }

        temp1 = cross(v4.delta, v0.delta);
        if (dot(temp1, v1.delta) >= 0.0f) {
            if (dot(temp1, v2.delta) >= 0.0f) {
                v1 = v4;
            } else {
                v3 = v4;
            }
        } else if (dot(temp1, v3.delta) >= 0.0f) {
            v2 = v4;
        } else {
            v1 = v4;
        }
    }
    return MprResult{MprResult::Kind::Inconclusive, {}};
}

LocalQuery corrected_mpr_query(const MprOverlap& overlap, float enlarge) noexcept {
    const Vec3f correction = overlap.normal * (0.5f * enlarge);
    return LocalQuery{
        ConvexAlgorithm::Mpr,
        overlap.point_a - correction,
        overlap.point_b + correction,
        overlap.normal,
        -overlap.penetration + enlarge};
}

bool is_consistent_corrected_mpr(const LocalQuery& query) noexcept {
    if (!query.is_finite()) return false;
    const float tolerance = 5.0f * kMprEpsilon;
    const float normal_sq = length_sq(query.normal);
    if (!std::isfinite(normal_sq) || !(std::fabs(normal_sq - 1.0f) <= tolerance)) {
        return false;
    }
    const Vec3f delta = query.point_b - query.point_a;
    const float projected_residual = std::fabs(dot(delta, query.normal) - query.signed_distance);
    const Vec3f tangent_residual = delta - query.normal * query.signed_distance;
    return std::isfinite(projected_residual) && is_finite_vec(tangent_residual) &&
           projected_residual <= tolerance && length(tangent_residual) <= tolerance;
}

bool bounded_mpr_fallback(
    const SupportContext& ctx,
    int32_t max_iterations,
    bool has_failed_gjk_upper_bound,
    float failed_gjk_upper_bound,
    float max_dilation,
    LocalQuery& out
) noexcept {
    const Quatf inv_rel = ctx.orientation_b.inverse();
    const SupportContext swapped_ctx{ctx.b, ctx.a, inv_rel, inv_rel.act(-ctx.position_b)};

    const MprResult swapped_res = solve_mpr(swapped_ctx, kAntiFlickerEpsilon, max_iterations);
    if (swapped_res.kind == MprResult::Kind::Overlap) {
        const MprOverlap mapped{
            ctx.orientation_b.act(swapped_res.overlap.point_b) + ctx.position_b,
            ctx.orientation_b.act(swapped_res.overlap.point_a) + ctx.position_b,
            -ctx.orientation_b.act(swapped_res.overlap.normal),
            swapped_res.overlap.penetration};
        const LocalQuery query = corrected_mpr_query(mapped, kAntiFlickerEpsilon);
        if (is_consistent_corrected_mpr(query)) {
            out = query;
            return true;
        }
    }

    const float upper = has_failed_gjk_upper_bound ? failed_gjk_upper_bound : 0.0f;
    if (!std::isfinite(upper) || upper < 0.0f || !std::isfinite(max_dilation) || !(max_dilation > 0.0f)) {
        return false;
    }
    const float retry_enlarge = std::min(max_dilation, std::max(1.0e-3f, 2.0f * upper + kAntiFlickerEpsilon));
    if (!(retry_enlarge > upper + 0.5f * kAntiFlickerEpsilon)) {
        return false;
    }
    const MprResult retry_res = solve_mpr(ctx, retry_enlarge, max_iterations);
    if (retry_res.kind == MprResult::Kind::Overlap) {
        const LocalQuery query = corrected_mpr_query(retry_res.overlap, retry_enlarge);
        if (is_consistent_corrected_mpr(query)) {
            out = query;
            return true;
        }
    }
    return false;
}

// ── GJK distance ───────────────────────────────────────────────────────────

struct SimplexClosest {
    Vec3f point = Vec3f::zero();
    std::array<float, 4> barycentric = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t mask = 0;
};

struct GjkSeparation {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    float distance = 0.0f;
};

struct GjkResult {
    enum class Kind { Separated, Overlap, DidNotConverge };
    Kind kind = Kind::DidNotConverge;
    GjkSeparation sep{};
    bool has_upper_bound = false;
    float upper_bound = 0.0f;
};

SimplexClosest closest_segment(const std::array<SupportVertex, 4>& vertices, int i0, int i1) noexcept {
    const Vec3f a = vertices[static_cast<size_t>(i0)].delta;
    const Vec3f b = vertices[static_cast<size_t>(i1)].delta;
    const Vec3f edge = b - a;
    const float edge_sq = length_sq(edge);
    const bool degenerate = edge_sq < kGjkSimplexEpsilon;
    const float t = -dot(a, edge) / (degenerate ? kGjkSimplexEpsilon : edge_sq);
    float lambda0 = 1.0f - t;
    float lambda1 = t;
    uint8_t mask = static_cast<uint8_t>((1u << i0) | (1u << i1));
    if (lambda0 < 0.0f || degenerate) {
        lambda0 = 0.0f;
        lambda1 = 1.0f;
        mask = static_cast<uint8_t>(1u << i1);
    } else if (lambda1 < 0.0f) {
        lambda0 = 1.0f;
        lambda1 = 0.0f;
        mask = static_cast<uint8_t>(1u << i0);
    }
    std::array<float, 4> bc = {0.0f, 0.0f, 0.0f, 0.0f};
    bc[static_cast<size_t>(i0)] = lambda0;
    bc[static_cast<size_t>(i1)] = lambda1;
    return SimplexClosest{lambda0 * a + lambda1 * b, bc, mask};
}

SimplexClosest closest_triangle(const std::array<SupportVertex, 4>& vertices, int i0, int i1, int i2) noexcept {
    const Vec3f a = vertices[static_cast<size_t>(i0)].delta;
    const Vec3f b = vertices[static_cast<size_t>(i1)].delta;
    const Vec3f c = vertices[static_cast<size_t>(i2)].delta;
    const Vec3f u = a - b;
    const Vec3f w = a - c;
    const Vec3f normal = cross(u, w);
    const float normal_sq = length_sq(normal);
    const bool degenerate = normal_sq < kGjkSimplexEpsilon;
    const float inv = 1.0f / (degenerate ? kGjkSimplexEpsilon : normal_sq);
    const float lambda2 = dot(cross(u, a), normal) * inv;
    const float lambda1 = dot(cross(a, w), normal) * inv;
    const float lambda0 = 1.0f - lambda2 - lambda1;

    bool has_best = false;
    SimplexClosest best{};
    float best_dist_sq = 0.0f;
    auto consider = [&](const SimplexClosest& cand) noexcept {
        const float d2 = length_sq(cand.point);
        if (!has_best || d2 < best_dist_sq) {
            best = cand;
            best_dist_sq = d2;
            has_best = true;
        }
    };

    if (lambda0 < 0.0f || degenerate) consider(closest_segment(vertices, i1, i2));
    if (lambda1 < 0.0f || degenerate) consider(closest_segment(vertices, i0, i2));
    if (lambda2 < 0.0f || degenerate) consider(closest_segment(vertices, i0, i1));
    if (has_best) {
        return best;
    }

    std::array<float, 4> bc = {0.0f, 0.0f, 0.0f, 0.0f};
    bc[static_cast<size_t>(i0)] = lambda0;
    bc[static_cast<size_t>(i1)] = lambda1;
    bc[static_cast<size_t>(i2)] = lambda2;
    return SimplexClosest{
        lambda0 * a + lambda1 * b + lambda2 * c,
        bc,
        static_cast<uint8_t>((1u << i0) | (1u << i1) | (1u << i2))};
}

inline float determinant(const Vec3f& a, const Vec3f& b, const Vec3f& c, const Vec3f& d) noexcept {
    return dot(b - a, cross(c - a, d - a));
}

SimplexClosest closest_tetrahedron(const std::array<SupportVertex, 4>& vertices) noexcept {
    const Vec3f v0 = vertices[0].delta;
    const Vec3f v1 = vertices[1].delta;
    const Vec3f v2 = vertices[2].delta;
    const Vec3f v3 = vertices[3].delta;
    const float det = determinant(v0, v1, v2, v3);
    const bool degenerate = std::fabs(det) < kGjkSimplexEpsilon;
    const float inv = 1.0f / (degenerate ? kGjkSimplexEpsilon : det);
    const Vec3f zero = Vec3f::zero();
    const float lambda0 = determinant(zero, v1, v2, v3) * inv;
    const float lambda1 = determinant(v0, zero, v2, v3) * inv;
    const float lambda2 = determinant(v0, v1, zero, v3) * inv;
    const float lambda3 = 1.0f - lambda0 - lambda1 - lambda2;

    bool has_best = false;
    SimplexClosest best{};
    float best_dist_sq = 0.0f;
    auto consider = [&](const SimplexClosest& cand) noexcept {
        const float d2 = length_sq(cand.point);
        if (!has_best || d2 < best_dist_sq) {
            best = cand;
            best_dist_sq = d2;
            has_best = true;
        }
    };

    if (lambda0 < 0.0f || degenerate) consider(closest_triangle(vertices, 1, 2, 3));
    if (lambda1 < 0.0f || degenerate) consider(closest_triangle(vertices, 0, 2, 3));
    if (lambda2 < 0.0f || degenerate) consider(closest_triangle(vertices, 0, 1, 3));
    if (lambda3 < 0.0f || degenerate) consider(closest_triangle(vertices, 0, 1, 2));
    if (has_best) {
        return best;
    }

    return SimplexClosest{
        Vec3f::zero(),
        {lambda0, lambda1, lambda2, lambda3},
        0x0Fu};
}

void simplex_witnesses(
    const std::array<SupportVertex, 4>& vertices,
    const std::array<float, 4>& barycentric,
    uint8_t mask,
    Vec3f& out_point_a,
    Vec3f& out_point_b
) noexcept {
    Vec3f pa = Vec3f::zero();
    Vec3f pb = Vec3f::zero();
    for (int i = 0; i < 4; ++i) {
        if ((mask & static_cast<uint8_t>(1u << i)) != 0u) {
            pa += vertices[static_cast<size_t>(i)].point_a() * barycentric[static_cast<size_t>(i)];
            pb += vertices[static_cast<size_t>(i)].point_b * barycentric[static_cast<size_t>(i)];
        }
    }
    out_point_a = pa;
    out_point_b = pb;
}

GjkResult solve_gjk(const SupportContext& ctx, int32_t max_iterations) noexcept {
    std::array<SupportVertex, 4> simplex{};
    std::array<float, 4> barycentric = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t usage_mask = 0;
    Vec3f v = ctx.center_vertex().delta;
    float distance_sq = length_sq(v);
    Vec3f last_search_direction(1.0f, 0.0f, 0.0f);
    bool converged = false;

    for (int32_t iter = 0; iter < max_iterations; ++iter) {
        if (distance_sq < kGjkEpsilon * kGjkEpsilon) {
            return GjkResult{GjkResult::Kind::Overlap, {}, false, 0.0f};
        }

        const Vec3f search_direction = -v;
        last_search_direction = search_direction;
        const SupportVertex support = ctx.minkowski_support(search_direction, 0.0f, false);
        const Vec3f support_delta = support.delta;
        const float duality_gap = dot(v, v - support_delta);
        if (duality_gap <= 0.0f ||
            duality_gap * duality_gap < kGjkEpsilon * kGjkEpsilon * distance_sq) {
            converged = true;
            break;
        }

        bool duplicate = false;
        for (int idx = 0; idx < 4; ++idx) {
            if ((usage_mask & static_cast<uint8_t>(1u << idx)) != 0u) {
                if (length_sq(simplex[static_cast<size_t>(idx)].delta - support_delta) < kGjkEpsilon * kGjkEpsilon) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (duplicate) {
            const bool has_upper = std::isfinite(distance_sq) && distance_sq >= 0.0f;
            return GjkResult{
                GjkResult::Kind::DidNotConverge, {}, has_upper, has_upper ? std::sqrt(distance_sq) : 0.0f};
        }

        int indices[4];
        int count = 0;
        int free_slot = 0;
        for (int idx = 0; idx < 4; ++idx) {
            if ((usage_mask & static_cast<uint8_t>(1u << idx)) != 0u) {
                indices[count++] = idx;
            } else {
                free_slot = idx;
            }
        }
        indices[count++] = free_slot;
        simplex[static_cast<size_t>(free_slot)] = support;

        SimplexClosest closest{};
        switch (count) {
            case 1: {
                std::array<float, 4> bc = {0.0f, 0.0f, 0.0f, 0.0f};
                bc[static_cast<size_t>(indices[0])] = 1.0f;
                closest = SimplexClosest{
                    simplex[static_cast<size_t>(indices[0])].delta,
                    bc,
                    static_cast<uint8_t>(1u << indices[0])};
                break;
            }
            case 2:
                closest = closest_segment(simplex, indices[0], indices[1]);
                break;
            case 3:
                closest = closest_triangle(simplex, indices[0], indices[1], indices[2]);
                break;
            case 4:
                closest = closest_tetrahedron(simplex);
                if (closest.mask == 0x0Fu) {
                    return GjkResult{GjkResult::Kind::Overlap, {}, false, 0.0f};
                }
                break;
            default:
                return GjkResult{GjkResult::Kind::DidNotConverge, {}, false, 0.0f};
        }

        barycentric = closest.barycentric;
        usage_mask = closest.mask;
        v = closest.point;
        distance_sq = length_sq(v);
        if (!is_finite_vec(v) || !std::isfinite(distance_sq)) {
            return GjkResult{GjkResult::Kind::DidNotConverge, {}, false, 0.0f};
        }
    }

    if (!converged) {
        const bool has_upper = std::isfinite(distance_sq) && distance_sq >= 0.0f;
        return GjkResult{
            GjkResult::Kind::DidNotConverge, {}, has_upper, has_upper ? std::sqrt(distance_sq) : 0.0f};
    }

    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    simplex_witnesses(simplex, barycentric, usage_mask, point_a, point_b);
    const Vec3f delta = point_b - point_a;
    const float delta_sq = length_sq(delta);
    float dist = 0.0f;
    Vec3f normal = Vec3f::zero();
    if (delta_sq > kMinimumVectorLengthSquared) {
        dist = std::sqrt(delta_sq);
        normal = delta / dist;
    } else {
        dist = std::sqrt(std::max(distance_sq, 0.0f));
        if (dist > kGjkEpsilon) {
            normal = -v / dist;
        } else {
            normal = safe_normalize(last_search_direction, Vec3f(1.0f, 0.0f, 0.0f));
        }
    }
    if (!is_finite_vec(point_a) || !is_finite_vec(point_b) || !is_finite_vec(normal) || !std::isfinite(dist)) {
        return GjkResult{GjkResult::Kind::DidNotConverge, {}, false, 0.0f};
    }
    return GjkResult{GjkResult::Kind::Separated, GjkSeparation{point_a, point_b, normal, dist}, false, 0.0f};
}

// ── Deterministic sampled manifold ─────────────────────────────────────────

struct LocalContact {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    float signed_distance = 0.0f;

    Vec3f center() const noexcept { return (point_a + point_b) * 0.5f; }
    bool is_finite() const noexcept {
        return is_finite_vec(point_a) && is_finite_vec(point_b) && std::isfinite(signed_distance);
    }
};

inline bool point2_order(const Vec2f& a, const Vec2f& b) noexcept {
    return a.x == b.x ? (a.y < b.y) : (a.x < b.x);
}

std::vector<Vec2f> deduplicated(const std::vector<Vec2f>& points, float epsilon) {
    const float eps_sq = epsilon * epsilon;
    std::vector<Vec2f> result;
    result.reserve(points.size());
    for (const Vec2f& pt : points) {
        bool exists = false;
        for (const Vec2f& existing : result) {
            const Vec2f d = pt - existing;
            if (d.x * d.x + d.y * d.y <= eps_sq) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            result.push_back(pt);
        }
    }
    return result;
}

std::vector<Vec2f> convex_hull_2d(std::vector<Vec2f> points, float epsilon) {
    std::sort(points.begin(), points.end(), point2_order);
    const std::vector<Vec2f> sorted = deduplicated(points, epsilon);
    if (sorted.size() <= 2) {
        return sorted;
    }

    std::vector<Vec2f> lower;
    lower.reserve(sorted.size());
    for (const Vec2f& pt : sorted) {
        while (lower.size() >= 2 &&
               cross2(lower[lower.size() - 1] - lower[lower.size() - 2], pt - lower[lower.size() - 1]) <= epsilon) {
            lower.pop_back();
        }
        lower.push_back(pt);
    }

    std::vector<Vec2f> upper;
    upper.reserve(sorted.size());
    for (size_t idx = sorted.size(); idx > 0; --idx) {
        const Vec2f& pt = sorted[idx - 1];
        while (upper.size() >= 2 &&
               cross2(upper[upper.size() - 1] - upper[upper.size() - 2], pt - upper[upper.size() - 1]) <= epsilon) {
            upper.pop_back();
        }
        upper.push_back(pt);
    }

    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}

bool segment_line_intersection(
    const Vec2f& p0,
    const Vec2f& p1,
    const Vec2f& line_point,
    const Vec2f& line_direction,
    float epsilon,
    Vec2f& out
) noexcept {
    const Vec2f segment = p1 - p0;
    const float denom = cross2(line_direction, segment);
    if (!(std::fabs(denom) > epsilon * epsilon)) {
        return false;
    }
    const float t = -cross2(line_direction, p0 - line_point) / denom;
    out = p0 + segment * std::min(std::max(t, 0.0f), 1.0f);
    return true;
}

std::vector<Vec2f> intersect_convex_polygons(
    const std::vector<Vec2f>& subject,
    const std::vector<Vec2f>& clip,
    float epsilon
) {
    std::vector<Vec2f> output = subject;
    for (size_t idx = 0; idx < clip.size(); ++idx) {
        if (output.empty()) break;
        const Vec2f clip_a = clip[idx];
        const Vec2f clip_b = clip[(idx + 1) % clip.size()];
        const Vec2f edge = clip_b - clip_a;
        const std::vector<Vec2f> input = std::move(output);
        output.clear();
        Vec2f previous = input.back();
        bool previous_inside = cross2(edge, previous - clip_a) >= -epsilon;
        for (const Vec2f& current : input) {
            const bool current_inside = cross2(edge, current - clip_a) >= -epsilon;
            if (current_inside != previous_inside) {
                Vec2f hit{};
                if (segment_line_intersection(previous, current, clip_a, edge, epsilon, hit)) {
                    output.push_back(hit);
                }
            }
            if (current_inside) {
                output.push_back(current);
            }
            previous = current;
            previous_inside = current_inside;
        }
        output = deduplicated(output, epsilon);
    }
    return output;
}

float polygon_area(const std::vector<Vec2f>& polygon) noexcept {
    if (polygon.size() < 3) return 0.0f;
    float twice_area = 0.0f;
    for (size_t i = 0; i < polygon.size(); ++i) {
        const Vec2f& next = polygon[(i + 1) % polygon.size()];
        twice_area += cross2(polygon[i], next);
    }
    return 0.5f * twice_area;
}

std::vector<Vec2f> select_at_most_four(const std::vector<Vec2f>& polygon) {
    if (polygon.size() <= 4) {
        return polygon;
    }
    std::vector<Vec2f> best(polygon.begin(), polygon.begin() + 4);
    float best_area = std::fabs(polygon_area(best));
    std::vector<Vec2f> candidate(4);
    const size_t n = polygon.size();
    for (size_t i = 0; i < n - 3; ++i) {
        candidate[0] = polygon[i];
        for (size_t j = i + 1; j < n - 2; ++j) {
            candidate[1] = polygon[j];
            for (size_t k = j + 1; k < n - 1; ++k) {
                candidate[2] = polygon[k];
                for (size_t l = k + 1; l < n; ++l) {
                    candidate[3] = polygon[l];
                    const float area = std::fabs(polygon_area(candidate));
                    if (area > best_area) {
                        best = candidate;
                        best_area = area;
                    }
                }
            }
        }
    }
    return best;
}

std::vector<LocalContact> build_manifold(
    const SupportContext& ctx,
    const LocalQuery& query,
    float threshold
) {
    const LocalContact deepest{query.point_a, query.point_b, query.signed_distance};
    if (!(query.signed_distance <= threshold) || !ctx.a.is_polytope || !ctx.b.is_polytope) {
        return {deepest};
    }

    Vec3f tangent1 = Vec3f::zero();
    Vec3f tangent2 = Vec3f::zero();
    orthonormal_basis(query.normal, tangent1, tangent2);

    const float tilt = kPi * 2.0f / 180.0f;
    const float sine = std::sin(tilt);
    const float cosine = std::cos(tilt);

    std::vector<Vec2f> projected_a;
    std::vector<Vec2f> projected_b;
    projected_a.reserve(5);
    projected_b.reserve(5);
    float offsets_a[5];
    float offsets_b[5];

    for (int sample = 0; sample < 5; ++sample) {
        const float angle = 2.0f * kPi * static_cast<float>(sample) / 5.0f;
        const Vec3f tangent = tangent1 * std::cos(angle) + tangent2 * std::sin(angle);
        const Vec3f point_a = shape_support(ctx.a, query.normal * cosine + tangent * sine, false);
        const Vec3f point_b = ctx.support_b(-query.normal * cosine + tangent * sine, false);
        projected_a.push_back(Vec2f(dot(point_a, tangent1), dot(point_a, tangent2)));
        projected_b.push_back(Vec2f(dot(point_b, tangent1), dot(point_b, tangent2)));
        offsets_a[sample] = dot(point_a, query.normal);
        offsets_b[sample] = dot(point_b, query.normal);
    }

    const float plane_a = dot(shape_support(ctx.a, query.normal, false), query.normal);
    const float plane_b = dot(ctx.support_b(-query.normal, false), query.normal);
    const float scale = std::max(ctx.a.characteristic_scale, ctx.b.characteristic_scale);
    const float plane_tolerance = std::max(5.0e-5f, scale * 1.0e-4f);

    for (int sample = 0; sample < 5; ++sample) {
        if (!(std::fabs(offsets_a[sample] - plane_a) <= plane_tolerance) ||
            !(std::fabs(offsets_b[sample] - plane_b) <= plane_tolerance)) {
            return {deepest};
        }
    }

    const std::vector<Vec2f> polygon_a = convex_hull_2d(std::move(projected_a), plane_tolerance);
    const std::vector<Vec2f> polygon_b = convex_hull_2d(std::move(projected_b), plane_tolerance);
    if (polygon_a.size() < 3 || polygon_b.size() < 3) {
        return {deepest};
    }

    std::vector<Vec2f> intersection = intersect_convex_polygons(polygon_a, polygon_b, plane_tolerance);
    intersection = deduplicated(intersection, plane_tolerance);
    if (intersection.size() < 3 || !(std::fabs(polygon_area(intersection)) > plane_tolerance * plane_tolerance)) {
        return {deepest};
    }

    const std::vector<Vec2f> selected = select_at_most_four(intersection);
    std::vector<LocalContact> contacts;
    contacts.reserve(static_cast<size_t>(kMaximumContacts));
    for (const Vec2f& projected : selected) {
        const Vec3f tangent_pt = tangent1 * projected.x + tangent2 * projected.y;
        const Vec3f pt_a = tangent_pt + query.normal * plane_a;
        const Vec3f pt_b = tangent_pt + query.normal * plane_b;
        contacts.push_back(LocalContact{pt_a, pt_b, dot(pt_b - pt_a, query.normal)});
    }

    const float merge_dist_sq = std::max(1.0e-10f, scale * scale * 1.0e-10f);
    if (static_cast<int32_t>(contacts.size()) < kMaximumContacts) {
        bool already_present = false;
        for (const LocalContact& c : contacts) {
            if (length_sq(c.center() - deepest.center()) <= merge_dist_sq) {
                already_present = true;
                break;
            }
        }
        if (!already_present) {
            contacts.push_back(deepest);
        }
    }
    if (contacts.empty()) {
        return {deepest};
    }
    return contacts;
}

bool deterministic_contact_order(const ConvexContact& a, const ConvexContact& b) noexcept {
    const Vec3f ac = a.center();
    const Vec3f bc = b.center();
    if (ac.x != bc.x) return ac.x < bc.x;
    if (ac.y != bc.y) return ac.y < bc.y;
    if (ac.z != bc.z) return ac.z < bc.z;
    if (a.point_a.x != b.point_a.x) return a.point_a.x < b.point_a.x;
    if (a.point_a.y != b.point_a.y) return a.point_a.y < b.point_a.y;
    return a.point_a.z < b.point_a.z;
}

}  // namespace

// ── Public API ─────────────────────────────────────────────────────────────

bool convex_validate(
    const ConvexShapeDesc& desc,
    int32_t operand,
    ValidatedConvexShape& out,
    ConvexFailure* fail
) {
    out = ValidatedConvexShape{};
    switch (desc.kind) {
        case ConvexShapeKind::RectangularPlane: {
            if (!std::isfinite(desc.size.x) || !std::isfinite(desc.size.y)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite plane half-extents");
            }
            const float lo = std::min(desc.size.x, desc.size.y);
            const float hi = std::max(desc.size.x, desc.size.y);
            if (!(lo >= 0.0f && hi > 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "non-positive plane half-extents");
            }
            out.kind = ConvexShapeKind::Box;
            out.half_or_size = Vec3f(desc.size.x, desc.size.y, 0.0f);
            out.source_center = Vec3f::zero();
            out.characteristic_scale = hi * 2.0f;
            out.is_polytope = true;
            return true;
        }
        case ConvexShapeKind::Box: {
            if (!is_finite_vec(desc.size)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite box half-extents");
            }
            if (!(desc.size.x > 0.0f && desc.size.y > 0.0f && desc.size.z > 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "non-positive box half-extents");
            }
            out.kind = ConvexShapeKind::Box;
            out.half_or_size = desc.size;
            out.source_center = Vec3f::zero();
            out.characteristic_scale = max_comp(desc.size) * 2.0f;
            out.is_polytope = true;
            return true;
        }
        case ConvexShapeKind::Sphere: {
            if (!std::isfinite(desc.size.x)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite sphere radius");
            }
            if (!(desc.size.x > 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "non-positive sphere radius");
            }
            out.kind = ConvexShapeKind::Sphere;
            out.half_or_size = Vec3f(desc.size.x, 0.0f, 0.0f);
            out.source_center = Vec3f::zero();
            out.characteristic_scale = desc.size.x * 2.0f;
            out.is_polytope = false;
            return true;
        }
        case ConvexShapeKind::Ellipsoid: {
            if (!is_finite_vec(desc.size)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite ellipsoid radii");
            }
            if (!(min_comp(desc.size) > 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "non-positive ellipsoid radii");
            }
            out.kind = ConvexShapeKind::Ellipsoid;
            out.half_or_size = desc.size;
            out.source_center = Vec3f::zero();
            out.characteristic_scale = 2.0f * curved_bounding_radius(ShapeKind::Ellipsoid, desc.size);
            out.is_polytope = false;
            return true;
        }
        case ConvexShapeKind::Capsule:
        case ConvexShapeKind::Cylinder:
        case ConvexShapeKind::Cone: {
            const float radius = desc.size.x;
            const float half_height = desc.size.y;
            if (!std::isfinite(radius)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite radius");
            }
            if (!std::isfinite(half_height)) {
                return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite half_height");
            }
            if (!(radius > 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "non-positive radius");
            }
            if (!(half_height >= 0.0f)) {
                return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "negative half_height");
            }
            if (desc.kind == ConvexShapeKind::Cylinder) {
                const float barrel = desc.size.z;
                if (!std::isfinite(barrel)) {
                    return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite barrel radius");
                }
                if (!(barrel == 0.0f || barrel >= half_height)) {
                    return set_failure(fail, ConvexFailureKind::NegativeParameter, operand, "invalid barrel radius");
                }
                out.kind = ConvexShapeKind::Cylinder;
                out.half_or_size = Vec3f(radius, half_height, barrel);
                out.characteristic_scale = 2.0f * curved_bounding_radius(ShapeKind::Cylinder, out.half_or_size);
            } else if (desc.kind == ConvexShapeKind::Cone) {
                out.kind = ConvexShapeKind::Cone;
                out.half_or_size = Vec3f(radius, half_height, 0.0f);
                out.characteristic_scale = 2.0f * curved_bounding_radius(ShapeKind::Cone, out.half_or_size);
            } else {
                out.kind = ConvexShapeKind::Capsule;
                out.half_or_size = Vec3f(radius, half_height, 0.0f);
                out.characteristic_scale = 2.0f * (radius + half_height);
            }
            out.source_center = Vec3f::zero();
            out.is_polytope = false;
            return true;
        }
        case ConvexShapeKind::ConvexHull: {
            if (desc.hull_vertices == nullptr ||
                desc.hull_vertex_count < 4 ||
                desc.hull_vertex_count > kMaximumRawHullVertices) {
                return set_failure(fail, ConvexFailureKind::DegenerateHull, operand, "invalid hull vertex count");
            }
            for (size_t i = 0; i < desc.hull_vertex_count; ++i) {
                if (!is_finite_vec(desc.hull_vertices[i])) {
                    return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "non-finite hull vertex");
                }
            }
            Vec3f lower = desc.hull_vertices[0];
            Vec3f upper = lower;
            for (size_t i = 1; i < desc.hull_vertex_count; ++i) {
                lower = cwise_min(lower, desc.hull_vertices[i]);
                upper = cwise_max(upper, desc.hull_vertices[i]);
            }
            const float scale = length(upper - lower);
            if (!std::isfinite(scale) || !(scale > 0.0f) ||
                !has_three_dimensional_rank(desc.hull_vertices, desc.hull_vertex_count, scale)) {
                return set_failure(fail, ConvexFailureKind::DegenerateHull, operand, "degenerate convex hull");
            }
            const Vec3f support_center = stable_convex_support_center(desc.hull_vertices, desc.hull_vertex_count);
            out.kind = ConvexShapeKind::ConvexHull;
            out.half_or_size = Vec3f::zero();
            out.centered_vertices.resize(desc.hull_vertex_count);
            for (size_t i = 0; i < desc.hull_vertex_count; ++i) {
                out.centered_vertices[i] = desc.hull_vertices[i] - support_center;
            }
            out.source_center = support_center;
            out.characteristic_scale = scale;
            out.is_polytope = true;
            return true;
        }
    }
    return set_failure(fail, ConvexFailureKind::NonFiniteParameter, operand, "unknown convex shape kind");
}

bool convex_query(
    const ConvexShapeDesc& a,
    const Transformf& pose_a,
    const ConvexShapeDesc& b,
    const Transformf& pose_b,
    const ConvexQueryOptions& opt,
    ConvexManifold& out,
    ConvexFailure* fail
) {
    ValidatedConvexShape va{};
    ValidatedConvexShape vb{};
    if (!convex_validate(a, 0, va, fail)) return false;
    if (!convex_validate(b, 1, vb, fail)) return false;
    return convex_query_validated(va, pose_a, vb, pose_b, opt, out, fail);
}

bool convex_query_validated(
    const ValidatedConvexShape& a,
    const Transformf& pose_a,
    const ValidatedConvexShape& b,
    const Transformf& pose_b,
    const ConvexQueryOptions& opt,
    ConvexManifold& out,
    ConvexFailure* fail
) {
    if (a.kind == ConvexShapeKind::ConvexHull && a.centered_vertices.empty()) {
        return set_failure(fail, ConvexFailureKind::DegenerateHull, 0, "empty validated hull A");
    }
    if (b.kind == ConvexShapeKind::ConvexHull && b.centered_vertices.empty()) {
        return set_failure(fail, ConvexFailureKind::DegenerateHull, 1, "empty validated hull B");
    }

    RelativeTransform transforms{};
    if (!compute_relative_transform(pose_a, a.source_center, pose_b, b.source_center, transforms, fail)) {
        return false;
    }
    if (!validate_options(opt, fail)) {
        return false;
    }

    const SupportContext ctx{a, b, transforms.relative_orientation_b, transforms.relative_position_b};
    const float margin_sum = opt.margin_a + opt.margin_b;
    float enlarge = 0.0f;
    if (margin_sum <= 0.0f) {
        enlarge = kAntiFlickerEpsilon;
    } else if (margin_sum < kAntiFlickerEpsilon) {
        enlarge = 2.0f * kAntiFlickerEpsilon;
    }

    const float adaptive_dilation_cap = std::min(
        a.characteristic_scale + b.characteristic_scale,
        2.0f * (opt.contact_threshold + 0.25f) + kAntiFlickerEpsilon);

    LocalQuery local_query{};
    const bool analytic = round_cylinder_witness(ctx, local_query);
    if (!analytic) {
        bool has_standard_mpr = false;
        LocalQuery standard_mpr_query{};
        {
            const MprResult mpr_res = solve_mpr(ctx, enlarge, opt.max_iterations);
            if (mpr_res.kind == MprResult::Kind::Overlap) {
                const LocalQuery corrected = corrected_mpr_query(mpr_res.overlap, enlarge);
                if (is_consistent_corrected_mpr(corrected)) {
                    has_standard_mpr = true;
                    standard_mpr_query = corrected;
                }
            }
        }

        if (has_standard_mpr) {
            if (!box_hull_feature(ctx, local_query)) {
                local_query = standard_mpr_query;
            }
        } else {
            const GjkResult gjk_res = solve_gjk(ctx, opt.max_iterations);
            if (gjk_res.kind == GjkResult::Kind::Separated) {
                local_query = LocalQuery{
                    ConvexAlgorithm::Gjk,
                    gjk_res.sep.point_a,
                    gjk_res.sep.point_b,
                    gjk_res.sep.normal,
                    gjk_res.sep.distance};
            } else if (gjk_res.kind == GjkResult::Kind::Overlap) {
                if (!box_hull_feature(ctx, local_query) &&
                    !bounded_mpr_fallback(ctx, opt.max_iterations, true, 0.0f, adaptive_dilation_cap, local_query) &&
                    !cylinder_penetration_witness(ctx, local_query)) {
                    return set_failure(fail, ConvexFailureKind::DidNotConvergeMpr, 0, "MPR did not converge on overlap");
                }
            } else {
                if (!box_hull_feature(ctx, local_query) &&
                    !bounded_mpr_fallback(
                        ctx, opt.max_iterations, gjk_res.has_upper_bound, gjk_res.upper_bound,
                        adaptive_dilation_cap, local_query) &&
                    !cylinder_penetration_witness(ctx, local_query)) {
                    return set_failure(fail, ConvexFailureKind::DidNotConvergeGjk, 0, "GJK did not converge");
                }
            }
        }

        if (local_query.signed_distance <= 0.0f) {
            LocalQuery cap_query{};
            if (cylinder_penetration_witness(ctx, cap_query) &&
                cap_query.signed_distance > local_query.signed_distance) {
                local_query = cap_query;
            }
        }
    }

    if (!local_query.is_finite()) {
        return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "non-finite local query result");
    }
    const float normal_len_sq = length_sq(local_query.normal);
    if (!(normal_len_sq > kMinimumVectorLengthSquared)) {
        return set_failure(
            fail,
            local_query.algorithm == ConvexAlgorithm::Mpr
                ? ConvexFailureKind::DidNotConvergeMpr
                : ConvexFailureKind::DidNotConvergeGjk,
            0,
            "degenerate contact normal");
    }

    const LocalQuery normalized_query = local_query.with_normalized_normal();
    const std::vector<LocalContact> local_contacts = build_manifold(ctx, normalized_query, opt.contact_threshold);
    if (local_contacts.empty() || static_cast<int32_t>(local_contacts.size()) > kMaximumContacts) {
        return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "invalid manifold contact count");
    }
    for (const LocalContact& lc : local_contacts) {
        if (!lc.is_finite()) {
            return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "non-finite manifold contact");
        }
    }

    const Vec3f world_normal = transforms.orientation_a.act(normalized_query.normal);
    std::vector<ConvexContact> contacts;
    contacts.reserve(local_contacts.size());
    for (const LocalContact& lc : local_contacts) {
        contacts.push_back(ConvexContact{
            transforms.orientation_a.act(lc.point_a) + transforms.position_a,
            transforms.orientation_a.act(lc.point_b) + transforms.position_a,
            world_normal,
            lc.signed_distance,
            0});
    }
    std::sort(contacts.begin(), contacts.end(), deterministic_contact_order);
    for (size_t i = 0; i < contacts.size(); ++i) {
        contacts[i].sort_key = static_cast<uint8_t>(i);
    }

    if (!is_finite_vec(world_normal)) {
        return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "non-finite world normal");
    }
    for (const ConvexContact& c : contacts) {
        if (!is_finite_vec(c.point_a) || !is_finite_vec(c.point_b) ||
            !is_finite_vec(c.normal_a_to_b) || !std::isfinite(c.signed_distance)) {
            return set_failure(fail, ConvexFailureKind::NonFiniteResult, 0, "non-finite world contact");
        }
    }

    out.algorithm = normalized_query.algorithm;
    out.normal_a_to_b = world_normal;
    out.signed_distance = normalized_query.signed_distance;
    out.contacts = std::move(contacts);
    return true;
}

bool convex_point_distance(
    const ValidatedConvexShape& shape,
    const Vec3f& local_point,
    float& out_distance,
    Vec3f& out_gradient
) {
    if (shape.kind == ConvexShapeKind::ConvexHull && shape.centered_vertices.empty()) {
        return false;
    }
    ValidatedConvexShape point_shape{};
    point_shape.kind = ConvexShapeKind::Sphere;
    point_shape.half_or_size = Vec3f::zero();
    point_shape.source_center = Vec3f::zero();
    point_shape.characteristic_scale = 0.0f;
    point_shape.is_polytope = false;

    const SupportContext ctx{shape, point_shape, Quatf::identity(), local_point - shape.source_center};
    const int32_t iterations = ConvexQueryOptions{}.max_iterations;

    const GjkResult gjk_res = solve_gjk(ctx, iterations);
    if (gjk_res.kind == GjkResult::Kind::Separated) {
        out_distance = gjk_res.sep.distance;
        out_gradient = gjk_res.sep.normal;
        return true;
    }
    const MprResult mpr_res = solve_mpr(ctx, kAntiFlickerEpsilon, iterations);
    if (mpr_res.kind == MprResult::Kind::Overlap) {
        const LocalQuery witness = corrected_mpr_query(mpr_res.overlap, kAntiFlickerEpsilon);
        if (is_consistent_corrected_mpr(witness)) {
            out_distance = witness.signed_distance;
            out_gradient = witness.normal;
            return true;
        }
    }
    return false;
}

ConvexShapeDesc collider_to_convex_shape(const CollisionScene& scene, const ColliderDesc& col) noexcept {
    ConvexShapeDesc desc{};
    if (col.convex_asset_id >= 0 &&
        static_cast<size_t>(col.convex_asset_id) < scene.convex_assets.size()) {
        const auto& verts = scene.convex_assets[static_cast<size_t>(col.convex_asset_id)].vertices;
        desc.kind = ConvexShapeKind::ConvexHull;
        desc.hull_vertices = verts.empty() ? nullptr : verts.data();
        desc.hull_vertex_count = verts.size();
        return desc;
    }
    if (!col.convex_hull_vertices.empty() || col.shape == ShapeKind::ConvexHull) {
        desc.kind = ConvexShapeKind::ConvexHull;
        desc.hull_vertices = col.convex_hull_vertices.empty() ? nullptr : col.convex_hull_vertices.data();
        desc.hull_vertex_count = col.convex_hull_vertices.size();
        return desc;
    }
    switch (col.shape) {
        case ShapeKind::Box:
            if (col.size.z == 0.0f) {
                desc.kind = ConvexShapeKind::RectangularPlane;
                desc.size = Vec3f(col.size.x * 0.5f, col.size.y * 0.5f, 0.0f);
            } else {
                desc.kind = ConvexShapeKind::Box;
                desc.size = col.size * 0.5f;
            }
            return desc;
        case ShapeKind::Sphere:
            desc.kind = ConvexShapeKind::Sphere;
            desc.size = Vec3f(col.size.x * 0.5f, 0.0f, 0.0f);
            return desc;
        case ShapeKind::Capsule:
            desc.kind = ConvexShapeKind::Capsule;
            desc.size = Vec3f(col.size.y, col.size.x * 0.5f, 0.0f);
            return desc;
        case ShapeKind::Cylinder:
            desc.kind = ConvexShapeKind::Cylinder;
            desc.size = col.size;
            return desc;
        case ShapeKind::Cone:
            desc.kind = ConvexShapeKind::Cone;
            desc.size = Vec3f(col.size.x, col.size.y, 0.0f);
            return desc;
        case ShapeKind::Ellipsoid:
            desc.kind = ConvexShapeKind::Ellipsoid;
            desc.size = col.size;
            return desc;
        default:
            desc.kind = ConvexShapeKind::Box;
            desc.size = col.size * 0.5f;
            return desc;
    }
}

}  // namespace steel_ref::collision
