// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-FileCopyrightText: Copyright (c) 2025 Chris Giles
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// CPU analytic narrow phase: the reference (oracle) for the Metal kernels.
//
// OBB vs OBB SAT collision with face clipping and edge-edge closest points is
// an altered port of avbd-demo3d/collide.cpp by Chris Giles (MIT; see
// Documentation/THIRD_PARTY_NOTICES.md). Sphere and capsule routines follow
// the same conventions.

#include "steel_ref/collision/analytic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace steel_ref::collision {

// ── Producer Analytic Narrowphase ──────────────────────────────────────────

namespace {

constexpr int32_t kMaxContacts = 8;
constexpr size_t kMaxPolyVerts = 16;
constexpr float kSatAxisEpsilon = 1.0e-6f;
constexpr float kPlaneEpsilon = 1.0e-5f;
constexpr float kContactMergeDistSq = 1.0e-6f;

enum class AxisType : int32_t {
    FaceA = 0,
    FaceB = 1,
    Edge = 2,
};

struct OBB {
    Vec3f center = Vec3f::zero();
    Vec3f half = Vec3f::zero();
    Vec3f axis[3] = {Vec3f::unit(0), Vec3f::unit(1), Vec3f::unit(2)};

    explicit OBB(const CollisionProxy& body) noexcept
        : center(body.position),
          half(body.size * 0.5f),
          axis{
              body.rotation.act(Vec3f(1.0f, 0.0f, 0.0f)),
              body.rotation.act(Vec3f(0.0f, 1.0f, 0.0f)),
              body.rotation.act(Vec3f(0.0f, 0.0f, 1.0f))} {}
};

struct SatAxis {
    AxisType type = AxisType::FaceA;
    int32_t index_a = -1;
    int32_t index_b = -1;
    float separation = -std::numeric_limits<float>::max();
    Vec3f normal_ab = Vec3f::zero();
    bool valid = false;
};

struct FaceAxes {
    Vec3f u;
    Vec3f v;
    float eu;
    float ev;
};

inline Vec3f support_point(const OBB& box, const Vec3f& dir) noexcept {
    const float sx = dot(dir, box.axis[0]) >= 0.0f ? 1.0f : -1.0f;
    const float sy = dot(dir, box.axis[1]) >= 0.0f ? 1.0f : -1.0f;
    const float sz = dot(dir, box.axis[2]) >= 0.0f ? 1.0f : -1.0f;
    return box.center +
           box.axis[0] * (box.half.x * sx) +
           box.axis[1] * (box.half.y * sy) +
           box.axis[2] * (box.half.z * sz);
}

inline FaceAxes get_face_axes(const OBB& box, int32_t axis_index) noexcept {
    if (axis_index == 0) return {box.axis[1], box.axis[2], box.half.y, box.half.z};
    if (axis_index == 1) return {box.axis[0], box.axis[2], box.half.x, box.half.z};
    return {box.axis[0], box.axis[1], box.half.x, box.half.y};
}

inline bool test_axis(
    const OBB& box_a, const OBB& box_b, const Vec3f& delta, const Vec3f& axis,
    AxisType type, int32_t index_a, int32_t index_b,
    float margin, SatAxis& best
) noexcept {
    const float len_sq = length_sq(axis);
    if (len_sq < kSatAxisEpsilon) return true;

    Vec3f n = axis / std::sqrt(len_sq);
    if (dot(n, delta) < 0.0f) n = -n;

    const float distance = std::fabs(dot(delta, n));
    const float r_a =
        box_a.half.x * std::fabs(dot(n, box_a.axis[0])) +
        box_a.half.y * std::fabs(dot(n, box_a.axis[1])) +
        box_a.half.z * std::fabs(dot(n, box_a.axis[2]));
    const float r_b =
        box_b.half.x * std::fabs(dot(n, box_b.axis[0])) +
        box_b.half.y * std::fabs(dot(n, box_b.axis[1])) +
        box_b.half.z * std::fabs(dot(n, box_b.axis[2]));

    const float separation = distance - (r_a + r_b);
    if (separation > margin) return false;

    if (!best.valid || separation > best.separation) {
        best.valid = true;
        best.type = type;
        best.index_a = index_a;
        best.index_b = index_b;
        best.separation = separation;
        best.normal_ab = n;
    }
    return true;
}

std::vector<Vec3f> clip_polygon_against_plane(
    const std::vector<Vec3f>& in_verts, const Vec3f& plane_normal, float plane_offset
) {
    if (in_verts.empty()) return {};
    std::vector<Vec3f> out;
    out.reserve(kMaxPolyVerts);

    Vec3f a = in_verts.back();
    float da = dot(plane_normal, a) - plane_offset;

    for (const Vec3f& b : in_verts) {
        const float db = dot(plane_normal, b) - plane_offset;
        const bool a_inside = da <= kPlaneEpsilon;
        const bool b_inside = db <= kPlaneEpsilon;

        if (a_inside != b_inside) {
            float t = 0.0f;
            const float denom = da - db;
            if (std::fabs(denom) > kSatAxisEpsilon) {
                t = std::clamp(da / denom, 0.0f, 1.0f);
            }
            if (out.size() < kMaxPolyVerts) {
                out.push_back(a + (b - a) * t);
            }
        }
        if (b_inside && out.size() < kMaxPolyVerts) {
            out.push_back(b);
        }
        a = b;
        da = db;
    }
    return out;
}

std::pair<Vec3f, Vec3f> closest_points_on_segments(
    const Vec3f& p0, const Vec3f& p1, const Vec3f& q0, const Vec3f& q1
) noexcept {
    const Vec3f d1 = p1 - p0;
    const Vec3f d2 = q1 - q0;
    const Vec3f r = p0 - q0;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);

    float s = 0.0f;
    float t = 0.0f;

    if (a <= 1.0e-20f && e <= 1.0e-20f) {
        return {p0, q0};
    }
    if (a <= 1.0e-20f) {
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= 1.0e-20f) {
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2);
            const Vec3f normal = cross(d1, d2);
            const float denom = dot(normal, normal);
            if (denom > 1.0e-12f * a * e) {
                s = std::clamp(dot(cross(d2, r), normal) / denom, 0.0f, 1.0f);
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    return {p0 + d1 * s, q0 + d2 * t};
}

std::pair<Vec3f, Vec3f> support_edge(const OBB& box, int32_t axis_index, const Vec3f& dir) noexcept {
    const int32_t axis1 = (axis_index + 1) % 3;
    const int32_t axis2 = (axis_index + 2) % 3;
    const float sign1 = dot(dir, box.axis[axis1]) >= 0.0f ? 1.0f : -1.0f;
    const float sign2 = dot(dir, box.axis[axis2]) >= 0.0f ? 1.0f : -1.0f;

    const Vec3f edge_center =
        box.center +
        box.axis[axis1] * (box.half[axis1] * sign1) +
        box.axis[axis2] * (box.half[axis2] * sign2);

    return {
        edge_center - box.axis[axis_index] * box.half[axis_index],
        edge_center + box.axis[axis_index] * box.half[axis_index]};
}

void add_box_contact(
    const CollisionProxy& body_a, const CollisionProxy& body_b,
    std::vector<RawContactPoint>& contacts, std::vector<Vec3f>& midpoints,
    const Vec3f& x_a, const Vec3f& x_b, int32_t feature_key
) {
    const Vec3f midpoint = (x_a + x_b) * 0.5f;
    for (const Vec3f& m : midpoints) {
        if (length_sq(midpoint - m) < kContactMergeDistSq) return;
    }
    if (static_cast<int32_t>(contacts.size()) >= kMaxContacts) return;

    RawContactPoint c{};
    c.feature_key = feature_key;
    c.r_a = body_a.rotation.conjugate().act(x_a - body_a.position);
    c.r_b = body_b.rotation.conjugate().act(x_b - body_b.position);
    contacts.push_back(c);
    midpoints.push_back(midpoint);
}

void build_face_manifold(
    const CollisionProxy& body_a, const CollisionProxy& body_b,
    const OBB& box_a, const OBB& box_b,
    bool reference_is_a, int32_t reference_axis,
    float margin, const Vec3f& normal_ab,
    std::vector<RawContactPoint>& contacts
) {
    const OBB& reference_box = reference_is_a ? box_a : box_b;
    const OBB& incident_box = reference_is_a ? box_b : box_a;
    const Vec3f reference_outward = reference_is_a ? normal_ab : -normal_ab;

    const float sign_r = dot(reference_outward, reference_box.axis[reference_axis]) >= 0.0f ? 1.0f : -1.0f;
    const Vec3f ref_normal = reference_box.axis[reference_axis] * sign_r;
    const Vec3f ref_center = reference_box.center + ref_normal * reference_box.half[reference_axis];
    const FaceAxes ref_axes = get_face_axes(reference_box, reference_axis);

    int32_t incident_axis = 0;
    float best_d = -std::numeric_limits<float>::max();
    for (int32_t i = 0; i < 3; ++i) {
        const float d = std::fabs(dot(incident_box.axis[i], ref_normal));
        if (d > best_d) {
            best_d = d;
            incident_axis = i;
        }
    }

    const float sign_i = dot(incident_box.axis[incident_axis], ref_normal) > 0.0f ? -1.0f : 1.0f;
    const Vec3f inc_normal = incident_box.axis[incident_axis] * sign_i;
    const Vec3f inc_center = incident_box.center + inc_normal * incident_box.half[incident_axis];
    const FaceAxes inc_axes = get_face_axes(incident_box, incident_axis);

    std::vector<Vec3f> poly = {
        inc_center + inc_axes.u * inc_axes.eu + inc_axes.v * inc_axes.ev,
        inc_center - inc_axes.u * inc_axes.eu + inc_axes.v * inc_axes.ev,
        inc_center - inc_axes.u * inc_axes.eu - inc_axes.v * inc_axes.ev,
        inc_center + inc_axes.u * inc_axes.eu - inc_axes.v * inc_axes.ev,
    };

    poly = clip_polygon_against_plane(poly, ref_axes.u, dot(ref_axes.u, ref_center) + ref_axes.eu);
    if (poly.empty()) return;
    poly = clip_polygon_against_plane(poly, -ref_axes.u, dot(-ref_axes.u, ref_center) + ref_axes.eu);
    if (poly.empty()) return;
    poly = clip_polygon_against_plane(poly, ref_axes.v, dot(ref_axes.v, ref_center) + ref_axes.ev);
    if (poly.empty()) return;
    poly = clip_polygon_against_plane(poly, -ref_axes.v, dot(-ref_axes.v, ref_center) + ref_axes.ev);
    if (poly.empty()) return;

    std::vector<Vec3f> midpoints;
    midpoints.reserve(kMaxContacts);
    int32_t feature_prefix =
        static_cast<int32_t>(reference_is_a ? AxisType::FaceA : AxisType::FaceB) << 24;
    feature_prefix |= (reference_axis & 0xFF) << 16;
    feature_prefix |= (incident_axis & 0xFF) << 8;

    for (size_t i = 0; i < poly.size() && static_cast<int32_t>(contacts.size()) < kMaxContacts; ++i) {
        const Vec3f& p_incident = poly[i];
        const float distance = dot(p_incident - ref_center, ref_normal);
        if (distance > std::max(margin, kPlaneEpsilon)) continue;

        const Vec3f p_reference = p_incident - ref_normal * distance;
        const Vec3f x_a = reference_is_a ? p_reference : p_incident;
        const Vec3f x_b = reference_is_a ? p_incident : p_reference;
        add_box_contact(
            body_a, body_b, contacts, midpoints, x_a, x_b,
            feature_prefix | static_cast<int32_t>(i & 0xFFu));
    }

    if (contacts.empty()) {
        const Vec3f x_a = support_point(box_a, normal_ab);
        const Vec3f x_b = support_point(box_b, -normal_ab);
        add_box_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_prefix);
    }
}

void build_edge_contact(
    const CollisionProxy& body_a, const CollisionProxy& body_b,
    const OBB& box_a, const OBB& box_b,
    int32_t axis_a, int32_t axis_b,
    const Vec3f& normal_ab, std::vector<RawContactPoint>& contacts
) {
    const auto [a0, a1] = support_edge(box_a, axis_a, normal_ab);
    const auto [b0, b1] = support_edge(box_b, axis_b, -normal_ab);
    auto [x_a, x_b] = closest_points_on_segments(a0, a1, b0, b1);

    std::vector<Vec3f> midpoints;
    const int32_t feature_key =
        (static_cast<int32_t>(AxisType::Edge) << 24) |
        ((axis_a & 0xFF) << 8) | (axis_b & 0xFF);
    add_box_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_key);

    if (contacts.empty()) {
        x_a = support_point(box_a, normal_ab);
        x_b = support_point(box_b, -normal_ab);
        add_box_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_key);
    }
}

inline void capsule_segment(const CollisionProxy& c, Vec3f& p0, Vec3f& p1, float& r) noexcept {
    const float half = c.size.x * 0.5f;
    const Vec3f axis = c.rotation.act(Vec3f(0.0f, 0.0f, 1.0f));
    p0 = c.position - axis * half;
    p1 = c.position + axis * half;
    r = c.size.y;
}

inline Vec3f closest_on_segment(const Vec3f& p, const Vec3f& a, const Vec3f& b) noexcept {
    const Vec3f ab = b - a;
    const float denom = std::max(dot(ab, ab), 1.0e-12f);
    const float t = std::clamp(dot(p - a, ab) / denom, 0.0f, 1.0f);
    return a + ab * t;
}

inline Vec3f round_anchor(const CollisionProxy& body, const Vec3f& x) noexcept {
    if (body.shape == ShapeKind::Box) {
        return body.rotation.conjugate().act(x - body.position);
    }
    return x - body.position;
}

int32_t collide_sphere_sphere(
    const CollisionProxy& a, const CollisionProxy& b, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    const float r_a = a.size.x * 0.5f;
    const float r_b = b.size.x * 0.5f;
    const Vec3f d = a.position - b.position;
    const float dist = length(d);
    if (dist > r_a + r_b + margin) return 0;

    const Vec3f n = dist > 1.0e-9f ? d / dist : Vec3f(0.0f, 0.0f, 1.0f);  // B -> A
    basis_n = n;
    orthonormal_basis(n, basis_t1, basis_t2);

    RawContactPoint c{};
    c.feature_key = 0;
    const Vec3f x_a = a.position - n * r_a;
    const Vec3f x_b = b.position + n * r_b;
    c.r_a = x_a - a.position;
    c.r_b = x_b - b.position;
    contacts.push_back(c);
    return 1;
}

int32_t collide_sphere_box(
    const CollisionProxy& sphere, const CollisionProxy& box,
    bool sphere_is_a, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    const float r = sphere.size.x * 0.5f;
    const Vec3f half = box.size * 0.5f;
    const Quatf qc = box.rotation.conjugate();
    const Vec3f local = qc.act(sphere.position - box.position);
    const Vec3f clamped = cwise_clamp(local, -half, half);

    Vec3f n_local = Vec3f::zero();
    Vec3f q_local = Vec3f::zero();
    if (clamped.x == local.x && clamped.y == local.y && clamped.z == local.z) {
        const Vec3f pen = half - cwise_abs(local);
        int axis = 0;
        if (pen.y < pen[axis]) axis = 1;
        if (pen.z < pen[axis]) axis = 2;
        Vec3f n = Vec3f::zero();
        n[axis] = local[axis] >= 0.0f ? 1.0f : -1.0f;
        n_local = n;
        q_local = local;
        q_local[axis] = n[axis] * half[axis];
    } else {
        const Vec3f d = local - clamped;
        const float dist = length(d);
        if (dist > r + margin) return 0;
        n_local = d / std::max(dist, 1.0e-9f);
        q_local = clamped;
    }

    const Vec3f n_w = box.rotation.act(n_local);  // box -> sphere
    const Vec3f q_w = box.rotation.act(q_local) + box.position;
    const Vec3f x_sphere = sphere.position - n_w * r;
    const Vec3f n = sphere_is_a ? n_w : -n_w;  // B -> A
    basis_n = n;
    orthonormal_basis(n, basis_t1, basis_t2);

    RawContactPoint c{};
    c.feature_key = 0;
    const Vec3f x_a = sphere_is_a ? x_sphere : q_w;
    const Vec3f x_b = sphere_is_a ? q_w : x_sphere;
    const CollisionProxy& body_a = sphere_is_a ? sphere : box;
    const CollisionProxy& body_b = sphere_is_a ? box : sphere;
    c.r_a = body_a.shape == ShapeKind::Sphere
                ? (x_a - body_a.position)
                : body_a.rotation.conjugate().act(x_a - body_a.position);
    c.r_b = body_b.shape == ShapeKind::Sphere
                ? (x_b - body_b.position)
                : body_b.rotation.conjugate().act(x_b - body_b.position);
    contacts.push_back(c);
    return 1;
}

int32_t collide_box_box(
    const CollisionProxy& body_a, const CollisionProxy& body_b, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    const OBB box_a(body_a);
    const OBB box_b(body_b);
    const Vec3f delta = box_b.center - box_a.center;

    SatAxis best_face{};
    SatAxis best_edge{};

    for (int32_t i = 0; i < 3; ++i) {
        if (!test_axis(box_a, box_b, delta, box_a.axis[i], AxisType::FaceA, i, -1, margin, best_face)) {
            return 0;
        }
    }
    for (int32_t i = 0; i < 3; ++i) {
        if (!test_axis(box_a, box_b, delta, box_b.axis[i], AxisType::FaceB, -1, i, margin, best_face)) {
            return 0;
        }
    }
    for (int32_t i = 0; i < 3; ++i) {
        for (int32_t j = 0; j < 3; ++j) {
            const Vec3f axis = cross(box_a.axis[i], box_b.axis[j]);
            if (!test_axis(box_a, box_b, delta, axis, AxisType::Edge, i, j, margin, best_edge)) {
                return 0;
            }
        }
    }

    if (!best_face.valid) return 0;

    SatAxis best = best_face;
    if (best_edge.valid) {
        constexpr float kEdgeRelTol = 0.95f;
        constexpr float kEdgeAbsTol = 0.01f;
        const bool fast = length(body_b.velocity_lin - body_a.velocity_lin) > 1.0f;
        const bool prefer_edge =
            fast ? (kEdgeRelTol * best_edge.separation > best_face.separation + kEdgeAbsTol)
                 : (best_edge.separation > kEdgeRelTol * best_face.separation + kEdgeAbsTol);
        if (prefer_edge) {
            best = best_edge;
        }
    }

    basis_n = -best.normal_ab;
    orthonormal_basis(basis_n, basis_t1, basis_t2);

    if (best.type == AxisType::Edge) {
        build_edge_contact(body_a, body_b, box_a, box_b, best.index_a, best.index_b, best.normal_ab, contacts);
    } else if (best.type == AxisType::FaceA) {
        build_face_manifold(body_a, body_b, box_a, box_b, true, best.index_a, margin, best.normal_ab, contacts);
    } else {
        build_face_manifold(body_a, body_b, box_a, box_b, false, best.index_b, margin, best.normal_ab, contacts);
    }
    return static_cast<int32_t>(contacts.size());
}

int32_t collide_capsule_sphere(
    const CollisionProxy& cap, const CollisionProxy& sph,
    bool capsule_is_a, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    Vec3f p0 = Vec3f::zero();
    Vec3f p1 = Vec3f::zero();
    float rc = 0.0f;
    capsule_segment(cap, p0, p1, rc);
    const float rs = sph.size.x * 0.5f;
    const Vec3f q = closest_on_segment(sph.position, p0, p1);
    const Vec3f d = sph.position - q;
    const float dist = length(d);
    if (dist > rc + rs + margin) return 0;

    const Vec3f n_cs = dist > 1.0e-6f ? d / dist : Vec3f(0.0f, 0.0f, 1.0f);  // capsule -> sphere
    const Vec3f n = capsule_is_a ? -n_cs : n_cs;  // B -> A
    basis_n = n;
    orthonormal_basis(n, basis_t1, basis_t2);

    RawContactPoint c{};
    const Vec3f x_cap = q + n_cs * rc;
    const Vec3f x_sph = sph.position - n_cs * rs;
    const CollisionProxy& body_a = capsule_is_a ? cap : sph;
    const CollisionProxy& body_b = capsule_is_a ? sph : cap;
    const Vec3f x_a = capsule_is_a ? x_cap : x_sph;
    const Vec3f x_b = capsule_is_a ? x_sph : x_cap;
    c.r_a = round_anchor(body_a, x_a);
    c.r_b = round_anchor(body_b, x_b);
    contacts.push_back(c);
    return 1;
}

int32_t collide_capsule_box(
    const CollisionProxy& cap, const CollisionProxy& box,
    bool capsule_is_a, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    Vec3f p0 = Vec3f::zero();
    Vec3f p1 = Vec3f::zero();
    float rc = 0.0f;
    capsule_segment(cap, p0, p1, rc);
    const Vec3f half = box.size * 0.5f;
    const Quatf qc = box.rotation.conjugate();

    struct Sample {
        Vec3f q;
        Vec3f b;
        Vec3f n;
        float separation;
    };
    std::vector<Sample> found;
    found.reserve(3);

    constexpr float kSeeds[3] = {0.0f, 0.5f, 1.0f};
    const float dedup_r = 0.3f * rc + std::min(0.05f, 0.25f * length(p1 - p0) * 0.5f);

    for (float seed : kSeeds) {
        Vec3f q = p0 + (p1 - p0) * seed;
        Vec3f bw = Vec3f::zero();
        for (int iter = 0; iter < 5; ++iter) {
            const Vec3f lb = cwise_clamp(qc.act(q - box.position), -half, half);
            bw = box.rotation.act(lb) + box.position;
            q = closest_on_segment(bw, p0, p1);
        }
        const Vec3f d = q - bw;
        const float dist = length(d);
        Vec3f n = Vec3f::zero();
        float separation = 0.0f;
        if (dist < 1.0e-6f) {
            const Vec3f lb = qc.act(q - box.position);
            const Vec3f pen = half - cwise_abs(lb);
            int axis_i = 0;
            if (pen.y < pen[axis_i]) axis_i = 1;
            if (pen.z < pen[axis_i]) axis_i = 2;
            Vec3f nl = Vec3f::zero();
            nl[axis_i] = lb[axis_i] >= 0.0f ? 1.0f : -1.0f;
            n = box.rotation.act(nl);
            bw = q + n * pen[axis_i];
            separation = -pen[axis_i] - rc;
        } else {
            if (dist - rc > margin) continue;
            n = d / dist;
            separation = dist - rc;
        }

        bool duplicate = false;
        for (const Sample& f : found) {
            if (length(f.q - q) < dedup_r) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        found.push_back(Sample{q, bw, n, separation});
    }

    if (found.empty()) return 0;

    size_t ref_idx = 0;
    for (size_t i = 1; i < found.size(); ++i) {
        if (found[i].separation < found[ref_idx].separation) {
            ref_idx = i;
        }
    }
    const Vec3f box_to_capsule = found[ref_idx].n;
    const Vec3f n = capsule_is_a ? box_to_capsule : -box_to_capsule;
    basis_n = n;
    orthonormal_basis(n, basis_t1, basis_t2);

    const CollisionProxy& body_a = capsule_is_a ? cap : box;
    const CollisionProxy& body_b = capsule_is_a ? box : cap;
    for (size_t i = 0; i < found.size(); ++i) {
        const Sample& f = found[i];
        if (dot(f.n, box_to_capsule) <= 0.5f) continue;
        RawContactPoint c{};
        c.feature_key = static_cast<int32_t>(i);
        const Vec3f x_cap = f.q - box_to_capsule * rc;
        const Vec3f x_a = capsule_is_a ? x_cap : f.b;
        const Vec3f x_b = capsule_is_a ? f.b : x_cap;
        c.r_a = round_anchor(body_a, x_a);
        c.r_b = round_anchor(body_b, x_b);
        contacts.push_back(c);
    }
    return static_cast<int32_t>(contacts.size());
}

int32_t collide_capsule_capsule(
    const CollisionProxy& a, const CollisionProxy& b, float margin,
    std::vector<RawContactPoint>& contacts,
    Vec3f& basis_n, Vec3f& basis_t1, Vec3f& basis_t2
) {
    contacts.clear();
    Vec3f a0 = Vec3f::zero(), a1 = Vec3f::zero();
    Vec3f b0 = Vec3f::zero(), b1 = Vec3f::zero();
    float ra = 0.0f, rb = 0.0f;
    capsule_segment(a, a0, a1, ra);
    capsule_segment(b, b0, b1, rb);
    const auto [pa, pb] = closest_points_on_segments(a0, a1, b0, b1);
    const Vec3f d = pa - pb;
    const float dist = length(d);
    if (dist > ra + rb + margin) return 0;

    const Vec3f n = dist > 1.0e-6f ? d / dist : Vec3f(0.0f, 0.0f, 1.0f);  // B -> A
    basis_n = n;
    orthonormal_basis(n, basis_t1, basis_t2);

    RawContactPoint c{};
    c.feature_key = 0;
    c.r_a = pa - n * ra - a.position;
    c.r_b = pb + n * rb - b.position;
    contacts.push_back(c);
    return 1;
}

inline Vec3f compute_hull_half_extents(const std::vector<Vec3f>& hull) noexcept {
    if (hull.empty()) return Vec3f::zero();
    Vec3f lo = hull[0];
    Vec3f hi = hull[0];
    for (const Vec3f& v : hull) {
        lo = cwise_min(lo, v);
        hi = cwise_max(hi, v);
    }
    return (hi - lo) * 0.5f;
}

inline void quat_axes_mat3(const Quatf& q, Vec3f axes[3]) noexcept {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    axes[0] = Vec3f(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy));
    axes[1] = Vec3f(2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx));
    axes[2] = Vec3f(2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy));
}

}  // namespace

const std::vector<Vec3f>* collider_hull_vertices(
    const CollisionScene& scene, const ColliderDesc& col
) noexcept {
    if (col.convex_asset_id >= 0) {
        if (static_cast<size_t>(col.convex_asset_id) < scene.convex_assets.size()) {
            return &scene.convex_assets[static_cast<size_t>(col.convex_asset_id)].vertices;
        }
        return nullptr;
    }
    return col.convex_hull_vertices.empty() ? nullptr : &col.convex_hull_vertices;
}

int32_t collide_analytic_proxies(
    const CollisionProxy& a,
    const CollisionProxy& b,
    float margin,
    std::vector<RawContactPoint>& out_contacts,
    Vec3f& basis_n,
    Vec3f& basis_t1,
    Vec3f& basis_t2
) {
    if (a.shape == ShapeKind::Sphere && b.shape == ShapeKind::Sphere) {
        return collide_sphere_sphere(a, b, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Sphere && b.shape == ShapeKind::Box) {
        return collide_sphere_box(a, b, true, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Box && b.shape == ShapeKind::Sphere) {
        return collide_sphere_box(b, a, false, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Box && b.shape == ShapeKind::Box) {
        return collide_box_box(a, b, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Capsule && b.shape == ShapeKind::Sphere) {
        return collide_capsule_sphere(a, b, true, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Sphere && b.shape == ShapeKind::Capsule) {
        return collide_capsule_sphere(b, a, false, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Capsule && b.shape == ShapeKind::Box) {
        return collide_capsule_box(a, b, true, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Box && b.shape == ShapeKind::Capsule) {
        return collide_capsule_box(b, a, false, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    if (a.shape == ShapeKind::Capsule && b.shape == ShapeKind::Capsule) {
        return collide_capsule_capsule(a, b, margin, out_contacts, basis_n, basis_t1, basis_t2);
    }
    out_contacts.clear();
    return 0;
}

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
    Vec3f& basis_t2
) {
    out_contacts.clear();
    const bool plane_a = col_a.is_infinite_plane || col_a.shape == ShapeKind::InfinitePlane;
    const bool plane_b = col_b.is_infinite_plane || col_b.shape == ShapeKind::InfinitePlane;
    if (plane_a == plane_b) return 0;

    const Transformf pose_body_a(body_a.position, body_a.rotation);
    const Transformf pose_body_b(body_b.position, body_b.rotation);
    const Transformf plane =
        plane_a ? collider_world_pose(col_a, pose_body_a) : collider_world_pose(col_b, pose_body_b);
    const ColliderDesc& shape = plane_a ? col_b : col_a;
    const Transformf pose = collider_world_pose(shape, plane_a ? pose_body_b : pose_body_a);
    const Vec3f normal = plane.rot.act(Vec3f(0.0f, 0.0f, 1.0f));
    const Vec3f n = pose.rot.inverse().act(normal);
    const Vec3f size = shape.size;
    const std::vector<Vec3f>* hull = collider_hull_vertices(scene, shape);

    struct PlaneWitness {
        float gap;
        int32_t key;
        Vec3f point;
    };
    std::vector<PlaneWitness> witnesses;
    witnesses.reserve(8);

    auto consider = [&](const Vec3f& local, int32_t key) {
        const Vec3f point = pose.pos + pose.rot.act(local);
        const float gap = dot(point - plane.pos, normal);
        if (gap <= margin) {
            witnesses.push_back(PlaneWitness{gap, key, point});
        }
    };

    if (hull != nullptr) {
        const float offset = dot(pose.pos - plane.pos, normal);
        float deepest = std::numeric_limits<float>::infinity();
        for (const Vec3f& vertex : *hull) {
            deepest = std::min(deepest, dot(n, vertex) + offset);
        }
        if (deepest <= margin) {
            const Vec3f half = length_sq(shape.local_bounds_half) > 0.0f
                                   ? shape.local_bounds_half
                                   : compute_hull_half_extents(*hull);
            const float tangent_extent = std::sqrt(
                std::max(0.0f, dot(hadamard(half, half), Vec3f::splat(1.0f) - hadamard(n, n))));
            const float depth_scale =
                std::max(kPlaneEpsilon, std::max(0.1f * margin, 0.02f * tangent_extent));

            int32_t selected[4] = {-1, -1, -1, -1};
            Vec3f projections[4] = {};

            for (int count = 0; count < 4; ++count) {
                float best = -std::numeric_limits<float>::infinity();
                int32_t winner = -1;
                Vec3f best_projection = Vec3f::zero();

                for (size_t idx = 0; idx < hull->size(); ++idx) {
                    const Vec3f& vertex = (*hull)[idx];
                    const float height = dot(n, vertex);
                    const float gap = height + offset;
                    if (gap > margin) continue;
                    const Vec3f tangent = vertex - height * n;
                    float score = (count == 0) ? -gap : std::numeric_limits<float>::infinity();
                    bool already_selected = false;
                    const int32_t idx32 = static_cast<int32_t>(idx);
                    for (int j = 0; j < count; ++j) {
                        if (idx32 == selected[j]) {
                            already_selected = true;
                            break;
                        }
                        const Vec3f delta = tangent - projections[j];
                        score = std::min(score, dot(delta, delta));
                    }
                    if (already_selected) continue;
                    if (count != 0) {
                        const float depth_weight = 1.0f + std::max(0.0f, gap - deepest) / depth_scale;
                        score /= depth_weight * depth_weight;
                    }
                    if (score > best) {
                        best = score;
                        winner = idx32;
                        best_projection = tangent;
                    }
                }
                if (winner < 0 || (count != 0 && best <= kPlaneEpsilon * kPlaneEpsilon)) {
                    break;
                }
                selected[count] = winner;
                projections[count] = best_projection;
                consider((*hull)[static_cast<size_t>(winner)], winner);
            }
        }
    } else {
        switch (shape.shape) {
            case ShapeKind::Sphere:
                consider(-n * (0.5f * size.x), 0);
                break;
            case ShapeKind::Capsule:
                for (int32_t k = 0; k < 2; ++k) {
                    consider(Vec3f(0.0f, 0.0f, (static_cast<float>(k) - 0.5f) * size.x) - size.y * n, k);
                }
                break;
            case ShapeKind::Cylinder:
            case ShapeKind::Cone:
            case ShapeKind::Ellipsoid: {
                const Vec3f support = curved_support(shape.shape, -n, size);
                const float radial = length(Vec3f(n.x, n.y, 0.0f));
                if (radial <= 1.0e-6f &&
                    (shape.shape == ShapeKind::Cylinder || (shape.shape == ShapeKind::Cone && n.z > 0.0f))) {
                    const Vec3f kAxes[4] = {
                        Vec3f(1.0f, 0.0f, 0.0f),
                        Vec3f(0.0f, 1.0f, 0.0f),
                        Vec3f(-1.0f, 0.0f, 0.0f),
                        Vec3f(0.0f, -1.0f, 0.0f),
                    };
                    for (int32_t k = 0; k < 4; ++k) {
                        consider(kAxes[k] * size.x + Vec3f(0.0f, 0.0f, support.z), k);
                    }
                } else if (shape.shape == ShapeKind::Cylinder && size.z == 0.0f && std::fabs(n.z) <= 1.0e-6f) {
                    consider(Vec3f(support.x, support.y, -size.y), 0);
                    consider(Vec3f(support.x, support.y, size.y), 1);
                } else {
                    consider(support, 0);
                }
                break;
            }
            case ShapeKind::Box:
                for (int32_t k = 0; k < 8; ++k) {
                    const Vec3f signs(
                        (k & 1) == 0 ? -1.0f : 1.0f,
                        (k & 2) == 0 ? -1.0f : 1.0f,
                        (k & 4) == 0 ? -1.0f : 1.0f);
                    consider(hadamard(0.5f * size, signs), k);
                }
                break;
            case ShapeKind::ConvexHull:
            case ShapeKind::InfinitePlane:
            case ShapeKind::MeshSDF:
                break;
        }
    }

    basis_n = plane_a ? -normal : normal;
    orthonormal_basis(basis_n, basis_t1, basis_t2);

    if (witnesses.size() > 8) {
        std::sort(witnesses.begin(), witnesses.end(), [](const PlaneWitness& a, const PlaneWitness& b) {
            if (a.gap != b.gap) return a.gap < b.gap;
            return a.key < b.key;
        });
        witnesses.resize(8);
        std::sort(witnesses.begin(), witnesses.end(), [](const PlaneWitness& a, const PlaneWitness& b) {
            return a.key < b.key;
        });
    }

    out_contacts.reserve(witnesses.size());
    for (const PlaneWitness& w : witnesses) {
        const Vec3f surface = w.point - normal * w.gap;
        RawContactPoint cp{};
        cp.feature_key = w.key;
        cp.r_a = owner_anchor(plane_a ? surface : w.point, body_a, col_a);
        cp.r_b = owner_anchor(plane_a ? w.point : surface, body_b, col_b);
        out_contacts.push_back(cp);
    }
    return static_cast<int32_t>(out_contacts.size());
}

// ── Steel Built-In Primitive & Ground Narrowphase ──────────────────────────

namespace primitive {

namespace {

constexpr int32_t kTypeSphere = 1;
constexpr int32_t kTypeBox = 2;
constexpr int32_t kTypeCapsule = 3;
constexpr int32_t kContactsPerPair = 8;

inline void assign_box_slots(
    FeatureSlots* box_slots,
    uint8_t* out_reset_mask,
    const int32_t* features,
    int32_t count,
    int32_t* out_slots
) noexcept {
    if (box_slots != nullptr) {
        const uint8_t reset = box_slots->assign(features, count, out_slots);
        if (out_reset_mask != nullptr) *out_reset_mask = reset;
    } else {
        for (int32_t i = 0; i < count; ++i) out_slots[i] = i;
        if (out_reset_mask != nullptr) *out_reset_mask = 0;
    }
}

void append_primitive_box_box(
    const Transformf& xa, const Vec3f& half_a,
    const Transformf& xb, const Vec3f& half_b,
    float margin,
    FeatureSlots* box_slots,
    uint8_t* out_reset_mask,
    std::vector<PrimitiveContact>& out
) {
    Vec3f axes_a[3];
    Vec3f axes_b[3];
    quat_axes_mat3(xa.rot, axes_a);
    quat_axes_mat3(xb.rot, axes_b);
    const Vec3f d = xb.pos - xa.pos;

    auto overlap = [&](const Vec3f& axis) noexcept -> float {
        const float pa =
            half_a.x * std::fabs(dot(axis, axes_a[0])) +
            half_a.y * std::fabs(dot(axis, axes_a[1])) +
            half_a.z * std::fabs(dot(axis, axes_a[2]));
        const float pb =
            half_b.x * std::fabs(dot(axis, axes_b[0])) +
            half_b.y * std::fabs(dot(axis, axes_b[1])) +
            half_b.z * std::fabs(dot(axis, axes_b[2]));
        return pa + pb - std::fabs(dot(axis, d));
    };

    float best_face = std::numeric_limits<float>::max();
    Vec3f best_face_axis = Vec3f::zero();
    bool best_face_is_a = true;
    for (int k = 0; k < 3; ++k) {
        const float o_a = overlap(axes_a[k]);
        if (o_a < -margin) return;
        if (o_a < best_face) {
            best_face = o_a;
            best_face_axis = axes_a[k];
            best_face_is_a = true;
        }
        const float o_b = overlap(axes_b[k]);
        if (o_b < -margin) return;
        if (o_b < best_face - 1.0e-5f) {
            best_face = o_b;
            best_face_axis = axes_b[k];
            best_face_is_a = false;
        }
    }

    float best_edge = std::numeric_limits<float>::max();
    Vec3f best_edge_axis = Vec3f::zero();
    int best_edge_i = 0;
    int best_edge_j = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Vec3f axis = cross(axes_a[i], axes_b[j]);
            const float len = length(axis);
            if (!(len > 1.0e-6f)) continue;
            axis = axis / len;
            const float o = overlap(axis);
            if (o < -margin) return;
            if (o < best_edge) {
                best_edge = o;
                best_edge_axis = axis;
                best_edge_i = i;
                best_edge_j = j;
            }
        }
    }

    // Prefer faces unless an edge wins by relative + absolute margin.
    if (best_edge < best_face - 0.05f * std::fabs(best_face) - 1.0e-4f) {
        Vec3f n = best_edge_axis;
        if (dot(n, d) < 0.0f) n = -n;
        Vec3f p_a = xa.pos;
        Vec3f dir_a = axes_a[best_edge_i];
        for (int k = 0; k < 3; ++k) {
            if (k != best_edge_i) {
                p_a += axes_a[k] * (half_a[k] * (dot(axes_a[k], n) > 0.0f ? 1.0f : -1.0f));
            }
        }
        Vec3f p_b = xb.pos;
        Vec3f dir_b = axes_b[best_edge_j];
        for (int k = 0; k < 3; ++k) {
            if (k != best_edge_j) {
                p_b -= axes_b[k] * (half_b[k] * (dot(axes_b[k], n) > 0.0f ? 1.0f : -1.0f));
            }
        }
        dir_a *= half_a[best_edge_i];
        dir_b *= half_b[best_edge_j];

        const Vec3f r = p_b - p_a;
        const float a11 = dot(dir_a, dir_a);
        const float a22 = dot(dir_b, dir_b);
        const float a12 = -dot(dir_a, dir_b);
        const float b1 = dot(dir_a, r);
        const float b2 = -dot(dir_b, r);
        const float det = a11 * a22 - a12 * a12;
        float t1 = 0.0f;
        float t2 = 0.0f;
        if (std::fabs(det) > 1.0e-9f) {
            t1 = std::clamp((b1 * a22 - b2 * a12) / det, -1.0f, 1.0f);
            t2 = std::clamp((b2 * a11 - b1 * a12) / det, -1.0f, 1.0f);
        }
        const Vec3f c_a = p_a + dir_a * t1;
        const Vec3f c_b = p_b + dir_b * t2;
        int32_t edge_feature = (1 << 20) | best_edge_i | (best_edge_j << 2);
        for (int k = 0; k < 3; ++k) {
            if (k != best_edge_i && dot(axes_a[k], n) > 0.0f) edge_feature |= (1 << (4 + k));
            if (k != best_edge_j && dot(axes_b[k], n) > 0.0f) edge_feature |= (1 << (7 + k));
        }
        int32_t edge_features[8] = {edge_feature, 0, 0, 0, 0, 0, 0, 0};
        int32_t edge_slots[8] = {};
        assign_box_slots(box_slots, out_reset_mask, edge_features, 1, edge_slots);
        out.push_back(PrimitiveContact{c_a, c_b, n, edge_slots[0], static_cast<uint32_t>(edge_feature)});
        return;
    }

    // Face contact: clip the incident face against the reference face's 4 side planes.
    Vec3f n = best_face_axis;
    if (best_face_is_a) {
        if (dot(n, d) < 0.0f) n = -n;
    } else {
        if (dot(n, d) > 0.0f) n = -n;
    }
    const bool ref_is_a = best_face_is_a;
    const Transformf& xr = ref_is_a ? xa : xb;
    const Vec3f& half_r = ref_is_a ? half_a : half_b;
    const Vec3f* axes_r = ref_is_a ? axes_a : axes_b;
    const Transformf& xi = ref_is_a ? xb : xa;
    const Vec3f& half_i = ref_is_a ? half_b : half_a;
    const Vec3f* axes_i = ref_is_a ? axes_b : axes_a;
    const Vec3f ref_out = n;

    // Incident face: most anti-parallel to ref_out.
    int inc_axis = 0;
    float inc_sign = 1.0f;
    float min_dot = std::numeric_limits<float>::max();
    for (int k = 0; k < 3; ++k) {
        const float dv = dot(axes_i[k], ref_out);
        if (dv < min_dot) {
            min_dot = dv;
            inc_axis = k;
            inc_sign = 1.0f;
        }
        if (-dv < min_dot) {
            min_dot = -dv;
            inc_axis = k;
            inc_sign = -1.0f;
        }
    }
    const Vec3f inc_center = xi.pos + axes_i[inc_axis] * (half_i[inc_axis] * inc_sign);
    const int u = (inc_axis + 1) % 3;
    const int v = (inc_axis + 2) % 3;

    std::vector<Vec3f> poly = {
        inc_center + axes_i[u] * half_i[u] + axes_i[v] * half_i[v],
        inc_center - axes_i[u] * half_i[u] + axes_i[v] * half_i[v],
        inc_center - axes_i[u] * half_i[u] - axes_i[v] * half_i[v],
        inc_center + axes_i[u] * half_i[u] - axes_i[v] * half_i[v],
    };
    const int incident_offset = ref_is_a ? 6 : 0;
    const int32_t up = int32_t(1) << (incident_offset + 2 * u);
    const int32_t vp = int32_t(1) << (incident_offset + 2 * v);
    const int32_t un = up << 1;
    const int32_t vn = vp << 1;
    std::vector<int32_t> boundary = {up | vp, un | vp, un | vn, up | vn};

    // Reference face axis/sign.
    int ref_axis = 0;
    float ref_sign = 1.0f;
    float max_dot = -std::numeric_limits<float>::max();
    for (int k = 0; k < 3; ++k) {
        const float dv = dot(axes_r[k], ref_out);
        if (dv > max_dot) {
            max_dot = dv;
            ref_axis = k;
            ref_sign = 1.0f;
        }
        if (-dv > max_dot) {
            max_dot = -dv;
            ref_axis = k;
            ref_sign = -1.0f;
        }
    }
    const Vec3f ref_center = xr.pos + axes_r[ref_axis] * (half_r[ref_axis] * ref_sign);
    const int reference_offset = ref_is_a ? 0 : 6;

    std::vector<Vec3f> clipped;
    std::vector<int32_t> clipped_boundary;
    clipped.reserve(8);
    clipped_boundary.reserve(8);
    constexpr float kClipSigns[2] = {1.0f, -1.0f};
    for (int k = 0; k < 3; ++k) {
        if (k == ref_axis) continue;
        for (float sgn : kClipSigns) {
            const int clip_plane = reference_offset + 2 * k + (sgn < 0.0f ? 1 : 0);
            const Vec3f plane_n = axes_r[k] * sgn;
            const float plane_d = dot(plane_n, xr.pos) + half_r[k];
            clipped.clear();
            clipped_boundary.clear();
            const size_t n_poly = poly.size();
            for (size_t idx = 0; idx < n_poly; ++idx) {
                const size_t next = (idx + 1) % n_poly;
                const Vec3f& p0 = poly[idx];
                const Vec3f& p1 = poly[next];
                const float d0 = plane_d - dot(plane_n, p0);
                const float d1 = plane_d - dot(plane_n, p1);
                if (d0 >= 0.0f) {
                    clipped.push_back(p0);
                    clipped_boundary.push_back(boundary[idx]);
                }
                if (d0 * d1 < 0.0f) {
                    clipped.push_back(p0 + (p1 - p0) * (d0 / (d0 - d1)));
                    clipped_boundary.push_back(
                        (boundary[idx] & boundary[next]) | (int32_t(1) << clip_plane));
                }
            }
            poly.swap(clipped);
            boundary.swap(clipped_boundary);
            if (poly.empty()) return;
        }
    }

    const Vec3f plane_n = axes_r[ref_axis] * ref_sign;
    const float plane_d = dot(plane_n, ref_center);
    const int ref_face = 2 * ref_axis + (ref_sign < 0.0f ? 1 : 0);
    const int inc_face = 2 * inc_axis + (inc_sign < 0.0f ? 1 : 0);
    const int32_t face = static_cast<int32_t>(
        ref_is_a ? (6 * ref_face + inc_face) : (6 * inc_face + ref_face));

    int32_t features[8] = {};
    Vec3f kept_pts[8];
    float kept_depths[8];
    int32_t kept_count = 0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const float depth = dot(plane_n, poly[i]) - plane_d;
        if (depth < margin && kept_count < kContactsPerPair) {
            features[kept_count] = (face << 12) | boundary[i];
            kept_pts[kept_count] = poly[i];
            kept_depths[kept_count] = depth;
            ++kept_count;
        }
    }
    if (kept_count == 0) return;

    int32_t slots[8] = {};
    assign_box_slots(box_slots, out_reset_mask, features, kept_count, slots);

    int32_t order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::stable_sort(order, order + kept_count, [&](int32_t lhs, int32_t rhs) {
        return slots[lhs] < slots[rhs];
    });
    out.reserve(static_cast<size_t>(kept_count));
    for (int32_t oi = 0; oi < kept_count; ++oi) {
        const int32_t i = order[oi];
        const Vec3f& point = kept_pts[i];
        const float depth = kept_depths[i];
        const Vec3f on_ref = point - plane_n * depth;
        out.push_back(PrimitiveContact{
            ref_is_a ? on_ref : point,
            ref_is_a ? point : on_ref,
            ref_is_a ? plane_n : -plane_n,
            slots[i],
            static_cast<uint32_t>(features[i])});
    }
}

}  // namespace

void collide_primitive_ground(
    const PrimitiveShape& shape,
    const Transformf& pose,
    float margin,
    std::vector<PrimitiveContact>& out
) {
    out.clear();
    switch (shape.type) {
        case kTypeSphere: {
            const float radius = shape.size.x;
            const Vec3f& c = pose.pos;
            if (c.z - radius < margin) {
                out.push_back(PrimitiveContact{
                    c - Vec3f(0.0f, 0.0f, radius),
                    Vec3f(c.x, c.y, 0.0f),
                    Vec3f(0.0f, 0.0f, -1.0f),
                    0,
                    0u});
            }
            break;
        }
        case kTypeBox: {
            const Vec3f& half = shape.size;
            const Vec3f down = pose.rot.inverse().act(Vec3f(0.0f, 0.0f, -1.0f));
            constexpr float kSigns[2] = {-1.0f, 1.0f};
            for (float sz : kSigns) {
                for (float sy : kSigns) {
                    for (float sx : kSigns) {
                        const int32_t k =
                            (sz > 0.0f ? 4 : 0) + (sy > 0.0f ? 2 : 0) + (sx > 0.0f ? 1 : 0);
                        if (!(sx * down.x > 0.0f || sy * down.y > 0.0f || sz * down.z > 0.0f)) {
                            continue;
                        }
                        const Vec3f corner = pose.point(Vec3f(sx * half.x, sy * half.y, sz * half.z));
                        if (!(corner.z < margin)) continue;
                        out.push_back(PrimitiveContact{
                            corner,
                            Vec3f(corner.x, corner.y, 0.0f),
                            Vec3f(0.0f, 0.0f, -1.0f),
                            k,
                            static_cast<uint32_t>(k)});
                    }
                }
            }
            break;
        }
        case kTypeCapsule: {
            const float radius = shape.size.x;
            const float half_length = shape.size.y;
            constexpr float kSigns[2] = {-1.0f, 1.0f};
            for (int32_t k = 0; k < 2; ++k) {
                const Vec3f end = pose.point(Vec3f(0.0f, 0.0f, kSigns[k] * half_length));
                if (!(end.z - radius < margin)) continue;
                out.push_back(PrimitiveContact{
                    end - Vec3f(0.0f, 0.0f, radius),
                    Vec3f(end.x, end.y, 0.0f),
                    Vec3f(0.0f, 0.0f, -1.0f),
                    k,
                    static_cast<uint32_t>(k)});
            }
            break;
        }
        default:
            break;
    }
}

void collide_primitive_pair(
    const PrimitiveShape& sa,
    const Transformf& pa,
    const PrimitiveShape& sb,
    const Transformf& pb,
    float margin,
    FeatureSlots* box_slots,
    uint8_t* out_reset_mask,
    std::vector<PrimitiveContact>& out
) {
    out.clear();
    if (out_reset_mask != nullptr) *out_reset_mask = 0;

    auto sphere_sphere = [&](const Vec3f& c_a, float ra, const Vec3f& c_b, float rb, int32_t slot) {
        const Vec3f d = c_b - c_a;
        const float dist = length(d);
        if (!(dist > 1.0e-9f && dist - ra - rb < margin)) return;
        const Vec3f n = d / dist;
        out.push_back(PrimitiveContact{
            c_a + n * ra, c_b - n * rb, n, slot, static_cast<uint32_t>(slot)});
    };

    auto sphere_box = [&](const Vec3f& c, float radius, const Transformf& box_pose,
                          const Vec3f& half, int32_t slot, bool flip) {
        const Vec3f local = box_pose.inv_point(c);
        const Vec3f clamped = cwise_clamp(local, -half, half);
        Vec3f n = Vec3f::zero();
        Vec3f surf = clamped;
        const Vec3f diff = local - clamped;
        const float diff_len = length(diff);
        if (diff_len > 1.0e-9f) {
            n = diff / diff_len;  // box -> sphere
        } else {
            int axis = 0;
            float best = std::numeric_limits<float>::max();
            for (int k = 0; k < 3; ++k) {
                const float pen = half[k] - std::fabs(local[k]);
                if (pen < best) {
                    best = pen;
                    axis = k;
                }
            }
            n[axis] = local[axis] >= 0.0f ? 1.0f : -1.0f;
            surf = local;
            surf[axis] = n[axis] * half[axis];
        }
        const Vec3f p_box = box_pose.point(surf);
        const Vec3f n_world = box_pose.rot.act(n);
        const float gap = dot(n_world, c - p_box) - radius;
        if (!(gap < margin)) return;
        const Vec3f p_sphere = c - n_world * radius;
        if (flip) {
            out.push_back(PrimitiveContact{
                p_box, p_sphere, n_world, slot, static_cast<uint32_t>(slot)});
        } else {
            out.push_back(PrimitiveContact{
                p_sphere, p_box, -n_world, slot, static_cast<uint32_t>(slot)});
        }
    };

    auto prim_capsule_segment = [](const Transformf& pose, float hl, Vec3f& p0, Vec3f& p1) noexcept {
        p0 = pose.point(Vec3f(0.0f, 0.0f, -hl));
        p1 = pose.point(Vec3f(0.0f, 0.0f, hl));
    };

    const int32_t ta = sa.type;
    const int32_t tb = sb.type;
    if (ta == kTypeBox && tb == kTypeBox) {
        append_primitive_box_box(pa, sa.size, pb, sb.size, margin, box_slots, out_reset_mask, out);
    } else if (ta == kTypeSphere && tb == kTypeSphere) {
        sphere_sphere(pa.pos, sa.size.x, pb.pos, sb.size.x, 0);
    } else if (ta == kTypeSphere && tb == kTypeBox) {
        sphere_box(pa.pos, sa.size.x, pb, sb.size, 0, false);
    } else if (ta == kTypeBox && tb == kTypeSphere) {
        sphere_box(pb.pos, sb.size.x, pa, sa.size, 0, true);
    } else if (ta == kTypeCapsule && tb == kTypeCapsule) {
        Vec3f a0 = Vec3f::zero(), a1 = Vec3f::zero();
        Vec3f b0 = Vec3f::zero(), b1 = Vec3f::zero();
        prim_capsule_segment(pa, sa.size.y, a0, a1);
        prim_capsule_segment(pb, sb.size.y, b0, b1);
        Vec3f ca = (a0 + a1) * 0.5f;
        Vec3f cb = (b0 + b1) * 0.5f;
        for (int iter = 0; iter < 4; ++iter) {
            ca = closest_on_segment(cb, a0, a1);
            cb = closest_on_segment(ca, b0, b1);
        }
        sphere_sphere(ca, sa.size.x, cb, sb.size.x, 0);
    } else if (ta == kTypeCapsule && tb == kTypeSphere) {
        Vec3f a0 = Vec3f::zero(), a1 = Vec3f::zero();
        prim_capsule_segment(pa, sa.size.y, a0, a1);
        const Vec3f ca = closest_on_segment(pb.pos, a0, a1);
        sphere_sphere(ca, sa.size.x, pb.pos, sb.size.x, 0);
    } else if (ta == kTypeSphere && tb == kTypeCapsule) {
        Vec3f b0 = Vec3f::zero(), b1 = Vec3f::zero();
        prim_capsule_segment(pb, sb.size.y, b0, b1);
        const Vec3f cb = closest_on_segment(pa.pos, b0, b1);
        sphere_sphere(pa.pos, sa.size.x, cb, sb.size.x, 0);
    } else if (ta == kTypeCapsule && tb == kTypeBox) {
        Vec3f a0 = Vec3f::zero(), a1 = Vec3f::zero();
        prim_capsule_segment(pa, sa.size.y, a0, a1);
        const Vec3f samples[3] = {a0, a1, closest_on_segment(pb.pos, a0, a1)};
        for (int32_t slot = 0; slot < 3; ++slot) {
            sphere_box(samples[slot], sa.size.x, pb, sb.size, slot, false);
        }
    } else if (ta == kTypeBox && tb == kTypeCapsule) {
        Vec3f b0 = Vec3f::zero(), b1 = Vec3f::zero();
        prim_capsule_segment(pb, sb.size.y, b0, b1);
        const Vec3f samples[3] = {b0, b1, closest_on_segment(pa.pos, b0, b1)};
        for (int32_t slot = 0; slot < 3; ++slot) {
            sphere_box(samples[slot], sb.size.x, pa, sa.size, slot, true);
        }
    }
}

}  // namespace primitive

}  // namespace steel_ref::collision
