// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// CPU reference for mesh SDF narrowphase and contact reduction, inspired by
// Newton's `newton/_src/geometry/sdf_contact.py`, `contact_reduction.py`, and
// `narrow_phase.py`. See Documentation/THIRD_PARTY_NOTICES.md.

#include "steel_ref/collision/mesh_sdf.hpp"
#include "steel_ref/collision/analytic.hpp"
#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/convex.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

namespace steel_ref::collision {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int32_t kCoarseStride = 2;
constexpr size_t kBrickSampleCount = 512;
constexpr uint32_t kEmptyBrick = 0xFFFFFFFFu;

/// Exact 20 icosahedron bin normals from `CollisionGPUTypes.swift::meshReductionNormals`.
constexpr float kMeshReductionNormalsData[20][3] = {
    { 0.80103071f,  0.29640806f, -0.52008851f}, { 0.29640808f,  0.80103070f, -0.52008851f},
    {-0.29640806f,  0.52008851f, -0.80103071f}, {-0.15816595f, -0.15816596f, -0.97466254f},
    { 0.52008851f, -0.29640808f, -0.80103070f}, { 0.80103070f, -0.52008851f,  0.29640808f},
    { 0.52008851f, -0.80103071f, -0.29640806f}, { 0.57735027f,  0.57735027f,  0.57735027f},
    { 0.97466254f,  0.15816595f,  0.15816596f}, {-0.52008851f,  0.80103071f,  0.29640806f},
    { 0.15816596f,  0.97466254f,  0.15816595f}, {-0.97466254f, -0.15816595f, -0.15816596f},
    {-0.80103070f,  0.52008851f, -0.29640808f}, {-0.15816596f, -0.97466254f, -0.15816595f},
    {-0.57735027f, -0.57735027f, -0.57735027f}, { 0.15816595f,  0.15816596f,  0.97466254f},
    {-0.52008851f,  0.29640808f,  0.80103070f}, {-0.80103071f, -0.29640806f,  0.52008851f},
    {-0.29640808f, -0.80103070f,  0.52008851f}, { 0.29640806f, -0.52008851f,  0.80103071f},
};

inline Vec3f mesh_reduction_normal(int32_t i) noexcept {
    return Vec3f(
        kMeshReductionNormalsData[i][0],
        kMeshReductionNormalsData[i][1],
        kMeshReductionNormalsData[i][2]);
}

inline float lerp_f(float a, float b, float t) noexcept {
    return a + t * (b - a);
}

inline void trilinear_eval(
    float d000, float d100, float d010, float d110,
    float d001, float d101, float d011, float d111,
    const Vec3f& f,
    const Vec3f& inv_cell,
    float& out_dist,
    Vec3f& out_grad
) noexcept {
    const float z0y0 = lerp_f(d000, d100, f.x);
    const float z0y1 = lerp_f(d010, d110, f.x);
    const float z1y0 = lerp_f(d001, d101, f.x);
    const float z1y1 = lerp_f(d011, d111, f.x);
    const float z0 = lerp_f(z0y0, z0y1, f.y);
    const float z1 = lerp_f(z1y0, z1y1, f.y);
    const float dx = lerp_f(lerp_f(d100 - d000, d110 - d010, f.y), lerp_f(d101 - d001, d111 - d011, f.y), f.z);
    const float dy = lerp_f(z0y1 - z0y0, z1y1 - z1y0, f.z);
    out_dist = lerp_f(z0, z1, f.z);
    out_grad = hadamard(Vec3f(dx, dy, z1 - z0), inv_cell);
}

inline float round_to_nearest_even(float x) noexcept {
    const float fl = std::floor(x);
    const float diff = x - fl;
    if (diff > 0.5f) return fl + 1.0f;
    if (diff < 0.5f) return fl;
    const float half = fl * 0.5f;
    return (half == std::floor(half)) ? fl : (fl + 1.0f);
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool coarse_grid_size_valid(const int32_t coarse_dims[3], size_t coarse_distances_size) noexcept {
    if (coarse_dims[0] < 2 || coarse_dims[1] < 2 || coarse_dims[2] < 2) return false;
    uint64_t xy = 0;
    uint64_t total = 0;
    if (!mul_u64_checked(static_cast<uint64_t>(coarse_dims[0]), static_cast<uint64_t>(coarse_dims[1]), xy)) {
        return false;
    }
    if (!mul_u64_checked(xy, static_cast<uint64_t>(coarse_dims[2]), total)) {
        return false;
    }
    return total <= static_cast<uint64_t>(coarse_distances_size);
}

inline bool cell_size_positive_finite(const Vec3f& cs) noexcept {
    return std::isfinite(cs.x) && cs.x > 0.0f &&
           std::isfinite(cs.y) && cs.y > 0.0f &&
           std::isfinite(cs.z) && cs.z > 0.0f;
}

// ── MeshReduction (20 bins x 7 + 100 voxels = 240 slots) ───────────────────

struct MeshCandidate {
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    uint64_t id = 0;

    Vec3f point() const noexcept { return 0.5f * (point_a + point_b); }
    float gap() const noexcept { return dot(point_b - point_a, normal); }
};

struct MeshReduction {
    static constexpr int32_t kNormalBins = 20;
    static constexpr int32_t kDirections = 6;
    static constexpr int32_t kVoxels = 100;
    static constexpr int32_t kTotalSlots = kNormalBins * (kDirections + 1) + kVoxels;

    Vec3f center = Vec3f::zero();
    Quatf orientation = Quatf::identity();
    Vec3f size = Vec3f::splat(1e-8f);
    std::array<int32_t, 3> grid = {1, 1, 1};
    float beta = 0.0f;

    std::array<bool, kTotalSlots> occupied{};
    std::array<uint32_t, kTotalSlots> ranks{};
    std::array<MeshCandidate, kTotalSlots> candidates{};

    MeshReduction(const Vec3f& center_, const Quatf& orientation_, const Vec3f& authored_size) noexcept
        : center(center_),
          orientation(orientation_),
          size(cwise_max(authored_size, Vec3f::splat(1e-8f))),
          grid(voxel_grid(size)),
          beta(1e-4f * length(authored_size)) {}

    static std::array<int32_t, 3> voxel_grid(const Vec3f& s) noexcept {
        const float vol = std::max(s.x * s.y * s.z, 1e-30f);
        const float cell = std::pow(vol / static_cast<float>(kVoxels), 1.0f / 3.0f);
        const float denom = std::max(cell, 1e-30f);
        auto axis_count = [&](float v) noexcept -> int32_t {
            const float r = round_to_nearest_even(v / denom);
            const float c = std::min(std::max(r, 1.0f), static_cast<float>(kVoxels));
            return static_cast<int32_t>(c);
        };
        std::array<int32_t, 3> g = {axis_count(s.x), axis_count(s.y), axis_count(s.z)};
        while (g[0] * g[1] * g[2] > kVoxels) {
            const int longest = (g[0] >= std::max(g[1], g[2])) ? 0 : (g[1] >= g[2] ? 1 : 2);
            g[static_cast<size_t>(longest)] -= 1;
        }
        return g;
    }

    static uint32_t ordered_score(float value) noexcept {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(uint32_t));
        return bits ^ ((bits >> 31) != 0u ? 0xFFFFFFFFu : 0x80000000u);
    }

    static uint32_t slot_rank(float score) noexcept {
        return ordered_score(score) >> 10;
    }

    static int32_t bin_of(const Vec3f& normal) noexcept {
        int32_t best_bin = 0;
        float best = -std::numeric_limits<float>::max();
        for (int32_t i = 0; i < kNormalBins; ++i) {
            const float d = dot(normal, mesh_reduction_normal(i));
            if (d > best) {
                best = d;
                best_bin = i;
            }
        }
        return best_bin;
    }

    std::array<float, kDirections> spatial_scores(const Vec3f& pt, int32_t bin) const noexcept {
        const Vec3f pole = mesh_reduction_normal(bin);
        const Vec3f seed = std::fabs(pole.y) < 0.9f ? Vec3f(0.0f, 1.0f, 0.0f) : Vec3f(1.0f, 0.0f, 0.0f);
        const Vec3f raw_u = seed - pole * dot(seed, pole);
        const Vec3f u = raw_u / length(raw_u);
        const Vec3f v = cross(pole, u);
        const Vec3f offset = pt - center;
        const Vec2f pos(dot(offset, u), dot(offset, v));
        std::array<float, kDirections> scores{};
        for (int i = 0; i < kDirections; ++i) {
            const float angle = static_cast<float>(i) * (2.0f * kPi / static_cast<float>(kDirections));
            scores[static_cast<size_t>(i)] = dot(pos, Vec2f(std::cos(angle), std::sin(angle)));
        }
        return scores;
    }

    static int32_t voxel_slot(
        const Vec3f& pt,
        const Vec3f& c,
        const Quatf& orient,
        const Vec3f& s,
        const std::array<int32_t, 3>& g
    ) noexcept {
        const Vec3f local = orient.inverse().act(pt - c);
        const Vec3f gf(static_cast<float>(g[0]), static_cast<float>(g[1]), static_cast<float>(g[2]));
        const Vec3f hi(static_cast<float>(g[0] - 1), static_cast<float>(g[1] - 1), static_cast<float>(g[2] - 1));
        const Vec3f scaled = hadamard(cwise_div(local, s) + Vec3f::splat(0.5f), gf);
        const Vec3f clamped = cwise_clamp(scaled, Vec3f::zero(), hi);
        const int32_t cx = static_cast<int32_t>(clamped.x);
        const int32_t cy = static_cast<int32_t>(clamped.y);
        const int32_t cz = static_cast<int32_t>(clamped.z);
        const int32_t voxel = std::min(cx + g[0] * (cy + g[1] * cz), kVoxels - 1);
        return kNormalBins * (kDirections + 1) + voxel;
    }

    void offer_slot(int32_t slot, uint32_t r, const MeshCandidate& c) noexcept {
        const size_t idx = static_cast<size_t>(slot);
        if (occupied[idx] &&
            (ranks[idx] > r || (ranks[idx] == r && candidates[idx].id <= c.id))) {
            return;
        }
        occupied[idx] = true;
        ranks[idx] = r;
        candidates[idx] = c;
    }

    void offer(const MeshCandidate& c) noexcept {
        const Vec3f pt = c.point();
        const float g = c.gap();
        const int32_t bin = bin_of(c.normal);
        const int32_t base = bin * (kDirections + 1);
        offer_slot(base + kDirections, slot_rank(-g), c);
        if (g < beta) {
            const auto scores = spatial_scores(pt, bin);
            for (int32_t i = 0; i < kDirections; ++i) {
                offer_slot(base + i, slot_rank(scores[static_cast<size_t>(i)]), c);
            }
        }
        offer_slot(voxel_slot(pt, center, orientation, size, grid), slot_rank(-g), c);
    }

    void offer_tiered(
        const MeshCandidate& c,
        bool inner,
        const Vec3f& owner_pos,
        const Quatf& owner_rot,
        const Vec3f& owner_size,
        const std::array<int32_t, 3>& owner_grid
    ) noexcept {
        const Vec3f pt = c.point();
        const float g = c.gap();
        const int32_t bin = bin_of(c.normal);
        const int32_t base = bin * (kDirections + 1);
        const uint32_t tier = inner ? (1u << 21) : 0u;
        const auto scores = spatial_scores(pt, bin);
        for (int32_t i = 0; i < kDirections; ++i) {
            offer_slot(base + i, tier | (ordered_score(scores[static_cast<size_t>(i)]) >> 11), c);
        }
        offer_slot(base + kDirections, tier | (ordered_score(-g) >> 11), c);
        offer_slot(
            voxel_slot(pt, owner_pos, owner_rot, owner_size, owner_grid),
            tier | (ordered_score(-g) >> 11),
            c);
    }

    std::vector<MeshCandidate> winners() const {
        std::vector<MeshCandidate> result;
        std::unordered_set<uint64_t> seen;
        for (int32_t slot = 0; slot < kTotalSlots; ++slot) {
            const size_t idx = static_cast<size_t>(slot);
            if (!occupied[idx]) continue;
            if (seen.insert(candidates[idx].id).second) {
                result.push_back(candidates[idx]);
            }
        }
        return result;
    }
};

// ── Triangle & Edge Queries ────────────────────────────────────────────────

Vec3f closest_point_on_triangle(const Vec3f& p, const Vec3f& a, const Vec3f& b, const Vec3f& c) noexcept {
    const Vec3f ab = b - a;
    const Vec3f ac = c - a;
    const Vec3f ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const Vec3f bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        return a + (d1 / (d1 - d3)) * ab;
    }

    const Vec3f cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        return a + (d2 / (d2 - d6)) * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    }

    const float denom = 1.0f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

bool build_triangle_shape(
    const Vec3f t[3],
    const Vec3f& toward_point,
    ValidatedConvexShape& out
) {
    const Vec3f crossed = cross(t[1] - t[0], t[2] - t[0]);
    const float scale_sq = std::max(
        length_sq(t[1] - t[0]),
        std::max(length_sq(t[2] - t[0]), length_sq(t[2] - t[1])));
    if (!(scale_sq > 0.0f && length_sq(crossed) > 1e-12f * scale_sq * scale_sq)) {
        return false;
    }
    const Vec3f n = crossed / length(crossed);
    Vec3f seed = closest_point_on_triangle(toward_point, t[0], t[1], t[2]);
    Vec3f to_centroid = (t[0] + t[1] + t[2]) / 3.0f - seed;
    to_centroid -= dot(to_centroid, n) * n;
    const float centroid_distance = length(to_centroid);
    if (centroid_distance > 1e-12f) {
        seed += to_centroid * (0.01f * std::min(centroid_distance, std::fabs(dot(toward_point - t[0], n))) / centroid_distance);
    }
    out.kind = ConvexShapeKind::ConvexHull;
    out.half_or_size = Vec3f::zero();
    out.centered_vertices = {t[0] - seed, t[1] - seed, t[2] - seed};
    out.source_center = seed;
    out.characteristic_scale = std::sqrt(scale_sq);
    out.is_polytope = true;
    return true;
}

Vec3f contact_gradient(const MeshSDFData& field, const Vec3f& point) noexcept {
    const Vec3f upper = field.origin + hadamard(
        Vec3f(static_cast<float>(field.dims[0] - 1),
              static_cast<float>(field.dims[1] - 1),
              static_cast<float>(field.dims[2] - 1)),
        field.cell_size);
    const Vec3f outside = point - cwise_clamp(point, field.origin, upper);
    if (outside.x != 0.0f || outside.y != 0.0f || outside.z != 0.0f) {
        const float away = length(outside);
        if (away > 0.0f) return outside / away;
    }
    Vec3f gradient = Vec3f::zero();
    for (int axis = 0; axis < 3; ++axis) {
        const float h = 0.5f * field.cell_size[axis];
        Vec3f step = Vec3f::zero();
        step[axis] = h;
        gradient[axis] =
            (mesh_sdf_sample_clamped(field, point + step) - mesh_sdf_sample_clamped(field, point - step)) / (2.0f * h);
    }
    return gradient;
}

bool closest_surface_point(const MeshSDFData& field, const Vec3f& point, float radius, Vec3f& out_closest) noexcept {
    float best = radius * radius;
    bool has_best = false;
    Vec3f closest = Vec3f::zero();
    const Vec3f pad = Vec3f::splat(radius);
    const size_t tri_count = field.triangles.size() / 3;
    for (size_t i = 0; i < tri_count; ++i) {
        const Vec3f& a = field.vertices[field.triangles[3 * i]];
        const Vec3f& b = field.vertices[field.triangles[3 * i + 1]];
        const Vec3f& c = field.vertices[field.triangles[3 * i + 2]];
        const Vec3f lower = cwise_min(cwise_min(a, b), c) - pad;
        const Vec3f upper = cwise_max(cwise_max(a, b), c) + pad;
        if (!(max_comp(cwise_max(lower - point, point - upper)) <= 0.0f)) continue;
        const Vec3f q = closest_point_on_triangle(point, a, b, c);
        const float sq = length_sq(point - q);
        if (sq < best) {
            best = sq;
            closest = q;
            has_best = true;
        }
    }
    if (has_best) {
        out_closest = closest;
    }
    return has_best;
}

struct EdgeSearchResult {
    float gap = 0.0f;
    Vec3f point = Vec3f::zero();
    uint32_t endpoint = 0;
    float f0 = 0.0f;
    float f1 = 0.0f;
};

EdgeSearchResult edge_search(
    const MeshSDFData& field,
    const Vec3f& v0,
    const Vec3f& v1,
    float midpoint,
    float precision
) noexcept {
    constexpr float golden = 0.381966011f;
    const Vec3f edge = v1 - v0;
    const float len2 = length_sq(edge);
    const float inv_length = len2 > 0.0f ? (1.0f / std::sqrt(len2)) : 1e12f;
    const float floor_val = 0.5f * std::min(precision, 0.5f * length(field.cell_size)) * inv_length;

    auto f = [&](float t) noexcept -> float {
        return mesh_sdf_sample_clamped(field, v0 + edge * t);
    };

    float a = 0.0f;
    float b = 1.0f;
    float x = 0.5f;
    float w = 0.5f;
    float v = 0.5f;
    float fx = midpoint;
    float fw = midpoint;
    float fv = midpoint;
    float d = 0.0f;
    float e = 0.0f;

    if (floor_val < 0.25f) {
        const float left = 0.5f - 0.5f * golden;
        const float right = 0.5f + 0.5f * golden;
        const float fl = f(left);
        const float fr = f(right);
        if (fl < fx && fl <= fr) {
            b = 0.5f;
            x = left;
            fx = fl;
            w = 0.5f;
            fw = midpoint;
            v = right;
            fv = fr;
        } else if (fr < fx) {
            a = 0.5f;
            x = right;
            fx = fr;
            w = 0.5f;
            fw = midpoint;
            v = left;
            fv = fl;
        } else {
            a = left;
            b = right;
            w = left;
            fw = fl;
            v = right;
            fv = fr;
        }
    }

    const int iters = (floor_val < 0.25f) ? 3 : 5;
    for (int iter = 0; iter < iters; ++iter) {
        const float m = 0.5f * (a + b);
        const float tol = std::max(1e-2f * std::fabs(x) + 1e-8f, floor_val);
        const float tol2 = 2.0f * tol;
        if (std::fabs(x - m) <= tol2 - 0.5f * (b - a)) break;

        bool parabolic = false;
        float trial = 0.0f;
        if (std::fabs(e) > tol) {
            const float r = (x - w) * (fx - fv);
            float q = (x - v) * (fx - fw);
            float p = (x - v) * q - (x - w) * r;
            q = 2.0f * (q - r);
            if (q > 0.0f) {
                p = -p;
            } else {
                q = -q;
            }
            if (std::fabs(p) < 0.5f * std::fabs(q * e)) {
                trial = p / q;
                const float u = x + trial;
                parabolic = (u - a >= tol2) && (b - u >= tol2);
            }
        }
        if (parabolic) {
            e = d;
            d = trial;
        } else {
            e = (x >= m) ? (a - x) : (b - x);
            d = golden * e;
        }
        const float u = (std::fabs(d) >= tol) ? (x + d) : (d > 0.0f ? (x + tol) : (x - tol));
        const float fu = f(u);
        if (fu <= fx) {
            if (u < x) b = x;
            else a = x;
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if (u < x) a = u;
            else b = u;
            if (fu <= fw || w == x) {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }

    float best_t = x;
    float best = fx;
    uint32_t endpoint = 0;
    const float f0 = f(0.0f);
    if (f0 < best) {
        best_t = 0.0f;
        best = f0;
        endpoint = 1u;
    }
    const float f1 = f(1.0f);
    if (f1 < best) {
        best_t = 1.0f;
        best = f1;
        endpoint = 2u;
    }
    return EdgeSearchResult{best, v0 + edge * best_t, endpoint, f0, f1};
}

struct EdgeHit {
    Vec3f local = Vec3f::zero();
    float gap = 0.0f;
    Vec3f direction = Vec3f::zero();
    uint32_t endpoint = 0;
};

EdgeHit make_edge_contact(const MeshSDFData& field, const Vec3f& local, float gap, uint32_t endpoint) noexcept {
    Vec3f direction = contact_gradient(field, local);
    if (gap < 0.0f && length_sq(direction) < 1e-6f) {
        const float tolerance = 0.5f * length(field.cell_size);
        Vec3f closest = Vec3f::zero();
        if (closest_surface_point(field, local, (tolerance - gap) * 1.01f, closest)) {
            const Vec3f offset = closest - local;
            const float span = length(offset);
            if (span > 0.0f && std::fabs(span + gap) <= tolerance) {
                direction = offset;
                gap = -span;
            }
        }
    }
    const float magnitude = length(direction);
    if (magnitude > 0.0f) {
        direction = direction / magnitude;
    } else {
        const Vec3f fallback = local + Vec3f(0.0f, 0.0f, 1e-12f);
        direction = fallback / length(fallback);
    }
    return EdgeHit{local, gap, direction, endpoint};
}

int32_t edge_contacts(
    const MeshSDFData& field,
    const Vec3f& v0,
    const Vec3f& v1,
    uint32_t owned,
    float reach,
    float precision,
    std::array<EdgeHit, 3>& out_hits
) noexcept {
    const Vec3f center = 0.5f * (v0 + v1);
    const float midpoint = mesh_sdf_sample_clamped(field, center);
    const float half_length = 0.5f * length(v1 - v0);
    if (!(midpoint <= half_length + reach)) {
        return 0;
    }

    const EdgeSearchResult sr = edge_search(field, v0, v1, midpoint, precision);
    if (sr.gap < precision) {
        const float cull = half_length + precision;
        const Vec3f upper = field.origin + hadamard(
            Vec3f(static_cast<float>(field.dims[0] - 1),
                  static_cast<float>(field.dims[1] - 1),
                  static_cast<float>(field.dims[2] - 1)),
            field.cell_size);
        if (length_sq(center - cwise_clamp(center, field.origin, upper)) > cull * cull || midpoint > cull) {
            return 0;
        }
    }

    int32_t count = 0;
    if ((sr.endpoint == 0u || (owned & sr.endpoint) != 0u) && sr.gap <= reach) {
        out_hits[static_cast<size_t>(count++)] = make_edge_contact(field, sr.point, sr.gap, sr.endpoint);
    }
    const float tie = std::max(0.5f * std::min(precision, 0.5f * length(field.cell_size)), 2e-5f * half_length);
    for (uint32_t part : {1u, 2u}) {
        if (part == sr.endpoint || (owned & part) == 0u) continue;
        const float depth = (part == 1u) ? sr.f0 : sr.f1;
        if (depth <= sr.gap + tie && depth <= reach) {
            out_hits[static_cast<size_t>(count++)] =
                make_edge_contact(field, part == 1u ? v0 : v1, depth, part);
        }
    }
    return count;
}

}  // namespace

// ── Public API ─────────────────────────────────────────────────────────────

bool validate_mesh_sdf_data(const MeshSDFData& field, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };

    if (!is_finite_vec(field.center) || !is_finite_vec(field.size) ||
        !is_finite_vec(field.origin) || !std::isfinite(field.voxel_size)) {
        return fail("mesh SDF has non-finite metadata");
    }
    if (!cell_size_positive_finite(field.cell_size)) {
        return fail("mesh SDF cell_size components must be strictly positive and finite");
    }
    if (field.dims[0] < 2 || field.dims[1] < 2 || field.dims[2] < 2) {
        return fail("mesh SDF dims must be at least 2 along every axis");
    }
    if (!coarse_grid_size_valid(field.coarse_dims, field.coarse_distances.size())) {
        return fail("mesh SDF coarse_dims overflow or exceed coarse_distances length");
    }
    const bool has_bricks = !field.brick_table.empty() || !field.brick_distances.empty();
    if (has_bricks) {
        if (field.brick_dims[0] <= 0 || field.brick_dims[1] <= 0 || field.brick_dims[2] <= 0) {
            return fail("mesh SDF brick_dims must be strictly positive when bricks are present");
        }
        uint64_t bxy = 0;
        uint64_t btotal = 0;
        if (!mul_u64_checked(static_cast<uint64_t>(field.brick_dims[0]),
                             static_cast<uint64_t>(field.brick_dims[1]), bxy) ||
            !mul_u64_checked(bxy, static_cast<uint64_t>(field.brick_dims[2]), btotal)) {
            return fail("mesh SDF brick_dims product overflows");
        }
        const uint64_t brick_dist_count = static_cast<uint64_t>(field.brick_distances.size());
        for (uint32_t brick_id : field.brick_table) {
            if (brick_id == kEmptyBrick) continue;
            uint64_t end_idx = 0;
            if (!mul_u64_checked(static_cast<uint64_t>(brick_id) + 1ULL,
                                 static_cast<uint64_t>(kBrickSampleCount), end_idx) ||
                end_idx > brick_dist_count) {
                return fail("mesh SDF brick_table references out-of-range brick_id");
            }
        }
    }
    for (const Vec3f& v : field.vertices) {
        if (!is_finite_vec(v)) {
            return fail("mesh SDF contains non-finite vertex");
        }
    }
    if (field.triangles.size() % 3 != 0) {
        return fail("mesh SDF triangles length must be a multiple of 3");
    }
    const size_t vertex_count = field.vertices.size();
    for (uint32_t tri_idx : field.triangles) {
        if (static_cast<size_t>(tri_idx) >= vertex_count) {
            return fail("mesh SDF triangle index out of vertex bounds");
        }
    }
    for (const MeshFeatureEdge& edge : field.contact_edges) {
        if (!is_finite_vec(edge.v0) || !is_finite_vec(edge.v1)) {
            return fail("mesh SDF contact edge contains non-finite endpoint");
        }
    }
    return true;
}

bool mesh_sdf_sample(
    const MeshSDFData& field,
    const Vec3f& point,
    float& out_dist,
    Vec3f& out_grad
) noexcept {
    if (!is_finite_vec(point) || !is_finite_vec(field.origin) ||
        !cell_size_positive_finite(field.cell_size) ||
        field.dims[0] < 2 || field.dims[1] < 2 || field.dims[2] < 2 ||
        !coarse_grid_size_valid(field.coarse_dims, field.coarse_distances.size())) {
        return false;
    }

    const Vec3f p = cwise_div(point - field.origin, field.cell_size);
    const Vec3f maximum(
        static_cast<float>(field.dims[0] - 1),
        static_cast<float>(field.dims[1] - 1),
        static_cast<float>(field.dims[2] - 1));
    if (!(p.x >= 0.0f && p.x <= maximum.x &&
          p.y >= 0.0f && p.y <= maximum.y &&
          p.z >= 0.0f && p.z <= maximum.z)) {
        return false;
    }

    const int32_t bx = std::min(static_cast<int32_t>(p.x), field.dims[0] - 2);
    const int32_t by = std::min(static_cast<int32_t>(p.y), field.dims[1] - 2);
    const int32_t bz = std::min(static_cast<int32_t>(p.z), field.dims[2] - 2);
    const int32_t bix = bx >> 3;
    const int32_t biy = by >> 3;
    const int32_t biz = bz >> 3;

    const int32_t bd0 = field.brick_dims[0];
    const int32_t bd1 = field.brick_dims[1];
    const int32_t bd2 = field.brick_dims[2];
    const int32_t cd0 = field.coarse_dims[0];
    const int32_t cd1 = field.coarse_dims[1];
    const int32_t cd2 = field.coarse_dims[2];
    const size_t cy = static_cast<size_t>(cd0);
    const size_t cz = cy * static_cast<size_t>(cd1);
    const float* coarse = field.coarse_distances.data();

    auto sample_coarse_value = [&](const Vec3f& cp) noexcept -> float {
        const int32_t cbx = std::min(static_cast<int32_t>(cp.x), cd0 - 2);
        const int32_t cby = std::min(static_cast<int32_t>(cp.y), cd1 - 2);
        const int32_t cbz = std::min(static_cast<int32_t>(cp.z), cd2 - 2);
        const Vec3f cf = cp - Vec3f(static_cast<float>(cbx), static_cast<float>(cby), static_cast<float>(cbz));
        const size_t ci =
            static_cast<size_t>(cbx) + cy * static_cast<size_t>(cby) + cz * static_cast<size_t>(cbz);
        const float z0y0 = lerp_f(coarse[ci], coarse[ci + 1], cf.x);
        const float z0y1 = lerp_f(coarse[ci + cy], coarse[ci + cy + 1], cf.x);
        const float z1y0 = lerp_f(coarse[ci + cz], coarse[ci + cz + 1], cf.x);
        const float z1y1 = lerp_f(
            coarse[ci + cz + cy],
            coarse[ci + cz + cy + 1],
            cf.x);
        return lerp_f(lerp_f(z0y0, z0y1, cf.y), lerp_f(z1y0, z1y1, cf.y), cf.z);
    };

    const bool has_valid_brick_dims = (bd0 > 0 && bd1 > 0 && bd2 > 0);
    auto lookup_brick_id = [&](int32_t ix, int32_t iy, int32_t iz) noexcept -> uint32_t {
        if (!has_valid_brick_dims ||
            ix < 0 || ix >= bd0 || iy < 0 || iy >= bd1 || iz < 0 || iz >= bd2) {
            return kEmptyBrick;
        }
        uint64_t flat = 0;
        uint64_t row_off = 0;
        if (!mul_u64_checked(static_cast<uint64_t>(bd1), static_cast<uint64_t>(iz), row_off)) {
            return kEmptyBrick;
        }
        const uint64_t yz = static_cast<uint64_t>(iy) + row_off;
        if (!mul_u64_checked(static_cast<uint64_t>(bd0), yz, flat)) {
            return kEmptyBrick;
        }
        flat += static_cast<uint64_t>(ix);
        if (flat >= static_cast<uint64_t>(field.brick_table.size())) {
            return kEmptyBrick;
        }
        return field.brick_table[static_cast<size_t>(flat)];
    };

    auto brick_id_in_bounds = [&](uint32_t bid) noexcept -> bool {
        uint64_t end_idx = 0;
        return mul_u64_checked(static_cast<uint64_t>(bid) + 1ULL,
                               static_cast<uint64_t>(kBrickSampleCount), end_idx) &&
               end_idx <= static_cast<uint64_t>(field.brick_distances.size());
    };

    const uint32_t brick_id = lookup_brick_id(bix, biy, biz);

    if (brick_id != kEmptyBrick) {
        if (!brick_id_in_bounds(brick_id)) {
            return false;
        }
        const Vec3f f = p - Vec3f(static_cast<float>(bx), static_cast<float>(by), static_cast<float>(bz));
        const int32_t lx = bx & 7;
        const int32_t ly = by & 7;
        const int32_t lz = bz & 7;
        const float* bricks = field.brick_distances.data();
        const Vec3f inv_cell(1.0f / field.cell_size.x, 1.0f / field.cell_size.y, 1.0f / field.cell_size.z);

        if (lx < 7 && ly < 7 && lz < 7) {
            const size_t i =
                static_cast<size_t>(brick_id) * kBrickSampleCount +
                static_cast<size_t>(lx + 8 * (ly + 8 * lz));
            trilinear_eval(
                bricks[i], bricks[i + 1], bricks[i + 8], bricks[i + 9],
                bricks[i + 64], bricks[i + 65], bricks[i + 72], bricks[i + 73],
                f, inv_cell, out_dist, out_grad);
            return true;
        }

        bool corners_valid = true;
        auto fine_corner = [&](int32_t gx, int32_t gy, int32_t gz) noexcept -> float {
            const uint32_t cid = lookup_brick_id(gx >> 3, gy >> 3, gz >> 3);
            if (cid != kEmptyBrick) {
                if (!brick_id_in_bounds(cid)) {
                    corners_valid = false;
                    return 0.0f;
                }
                const size_t idx =
                    static_cast<size_t>(cid) * kBrickSampleCount +
                    static_cast<size_t>((gx & 7) + 8 * ((gy & 7) + 8 * (gz & 7)));
                return bricks[idx];
            }
            return sample_coarse_value(
                Vec3f(static_cast<float>(gx), static_cast<float>(gy), static_cast<float>(gz)) *
                (1.0f / static_cast<float>(kCoarseStride)));
        };

        const float d000 = fine_corner(bx, by, bz);
        const float d100 = fine_corner(bx + 1, by, bz);
        const float d010 = fine_corner(bx, by + 1, bz);
        const float d110 = fine_corner(bx + 1, by + 1, bz);
        const float d001 = fine_corner(bx, by, bz + 1);
        const float d101 = fine_corner(bx + 1, by, bz + 1);
        const float d011 = fine_corner(bx, by + 1, bz + 1);
        const float d111 = fine_corner(bx + 1, by + 1, bz + 1);
        if (!corners_valid) return false;
        trilinear_eval(d000, d100, d010, d110, d001, d101, d011, d111, f, inv_cell, out_dist, out_grad);
        return true;
    }

    const Vec3f cp = p * (1.0f / static_cast<float>(kCoarseStride));
    const int32_t cbx = std::min(static_cast<int32_t>(cp.x), cd0 - 2);
    const int32_t cby = std::min(static_cast<int32_t>(cp.y), cd1 - 2);
    const int32_t cbz = std::min(static_cast<int32_t>(cp.z), cd2 - 2);
    const Vec3f cf = cp - Vec3f(static_cast<float>(cbx), static_cast<float>(cby), static_cast<float>(cbz));
    const size_t ci =
        static_cast<size_t>(cbx) + cy * static_cast<size_t>(cby) + cz * static_cast<size_t>(cbz);
    const Vec3f coarse_cell = field.cell_size * static_cast<float>(kCoarseStride);
    const Vec3f inv_coarse_cell(1.0f / coarse_cell.x, 1.0f / coarse_cell.y, 1.0f / coarse_cell.z);
    trilinear_eval(
        coarse[ci], coarse[ci + 1],
        coarse[ci + cy], coarse[ci + cy + 1],
        coarse[ci + cz], coarse[ci + cz + 1],
        coarse[ci + cz + cy], coarse[ci + cz + cy + 1],
        cf, inv_coarse_cell, out_dist, out_grad);
    return true;
}

float mesh_sdf_sample_clamped(const MeshSDFData& field, const Vec3f& point) noexcept {
    if (!is_finite_vec(point) || !is_finite_vec(field.origin) ||
        !cell_size_positive_finite(field.cell_size) ||
        field.dims[0] < 2 || field.dims[1] < 2 || field.dims[2] < 2) {
        return std::numeric_limits<float>::max();
    }
    const Vec3f upper = field.origin + hadamard(
        Vec3f(static_cast<float>(field.dims[0] - 1),
              static_cast<float>(field.dims[1] - 1),
              static_cast<float>(field.dims[2] - 1)),
        field.cell_size);
    const Vec3f clamped = cwise_clamp(point, field.origin, upper);
    float dist = 0.0f;
    Vec3f grad = Vec3f::zero();
    if (!mesh_sdf_sample(field, clamped, dist, grad)) {
        return std::numeric_limits<float>::max();
    }
    return dist + length(point - clamped);
}

void collide_mesh_sdf(
    const CollisionScene& scene,
    const ColliderDesc& a,
    const CollisionProxy& body_a,
    const ColliderDesc& b,
    const CollisionProxy& body_b,
    float margin,
    float surface_margins,
    std::vector<RawContactPoint>& out_contacts
) {
    const Transformf pose_a = collider_world_pose(a, Transformf(body_a.position, body_a.rotation));
    const Transformf pose_b = collider_world_pose(b, Transformf(body_b.position, body_b.rotation));
    const bool mesh_a = (a.mesh_sdf != nullptr);
    const ColliderDesc& mesh = mesh_a ? a : b;
    const ColliderDesc& other = mesh_a ? b : a;
    const Transformf& mesh_pose = mesh_a ? pose_a : pose_b;
    const Transformf& other_pose = mesh_a ? pose_b : pose_a;
    if (!mesh.mesh_sdf) return;
    const MeshSDFData& field = *mesh.mesh_sdf;

    MeshReduction reduction(mesh_pose.pos, mesh_pose.rot, mesh.size);

    if (other.is_infinite_plane || other.shape == ShapeKind::InfinitePlane) {
        const Vec3f n = other_pose.rot.act(Vec3f(0.0f, 0.0f, 1.0f));
        for (int32_t index : field.support_vertex_indices) {
            if (index < 0 || static_cast<size_t>(index) >= field.vertices.size()) continue;
            const Vec3f point = mesh_pose.pos + mesh_pose.rot.act(field.vertices[static_cast<size_t>(index)]);
            const float gap = dot(point - other_pose.pos, n);
            if (!(gap <= margin)) continue;
            const Vec3f on_plane = point - gap * n;
            reduction.offer(MeshCandidate{
                mesh_a ? point : on_plane,
                mesh_a ? on_plane : point,
                mesh_a ? -n : n,
                static_cast<uint64_t>(static_cast<uint32_t>(index))});
        }
    } else if (other.mesh_sdf != nullptr) {
        for (int side = 0; side < 2; ++side) {
            const ColliderDesc& source = (side == 0) ? a : b;
            const ColliderDesc& target = (side == 0) ? b : a;
            const Transformf& source_pose = (side == 0) ? pose_a : pose_b;
            const Transformf& target_pose = (side == 0) ? pose_b : pose_a;
            if (!source.mesh_sdf || !target.mesh_sdf) continue;
            const MeshSDFData& source_field = *source.mesh_sdf;
            const MeshSDFData& target_field = *target.mesh_sdf;

            const Quatf inverse = target_pose.rot.inverse();
            const Quatf rotation = inverse * source_pose.rot;
            const Vec3f offset = inverse.act(source_pose.pos - target_pose.pos);

            const float radius = 0.5f * length(target_field.cell_size);
            const float inner = surface_margins + std::min(radius, std::max(margin - surface_margins, 0.0f));
            const Vec3f owner_size = cwise_max(source.size, Vec3f::splat(1e-8f));
            const auto owner_grid = MeshReduction::voxel_grid(owner_size);

            const size_t edge_limit = std::min<size_t>(source_field.contact_edges.size(), 0x03FFFFFFu);
            std::array<EdgeHit, 3> hits{};
            for (size_t index = 0; index < edge_limit; ++index) {
                const MeshFeatureEdge& edge = source_field.contact_edges[index];
                const Vec3f v0 = offset + rotation.act(edge.v0);
                const Vec3f v1 = offset + rotation.act(edge.v1);
                const int32_t hit_count = edge_contacts(target_field, v0, v1, edge.owned, margin, surface_margins, hits);
                for (int32_t h = 0; h < hit_count; ++h) {
                    const EdgeHit& found = hits[static_cast<size_t>(h)];
                    const Vec3f outward = target_pose.rot.act(found.direction);
                    const Vec3f point = target_pose.pos + target_pose.rot.act(found.local);
                    const Vec3f on_target = point - found.gap * outward;
                    const uint64_t id =
                        (static_cast<uint64_t>(side) << 28) |
                        (static_cast<uint64_t>(index) << 2) |
                        static_cast<uint64_t>(found.endpoint);
                    const MeshCandidate cand{
                        side == 0 ? point : on_target,
                        side == 0 ? on_target : point,
                        side == 0 ? -outward : outward,
                        id};
                    reduction.offer_tiered(
                        cand, cand.gap() < inner, source_pose.pos, source_pose.rot, owner_size, owner_grid);
                }
            }
        }
    } else {
        ValidatedConvexShape other_validated{};
        if (!convex_validate(collider_to_convex_shape(scene, other), 1, other_validated, nullptr)) {
            return;
        }
        const ConvexQueryOptions query_opts{0.0f, 0.0f, margin, 30};
        const Vec3f local = mesh_pose.rot.inverse().act(other_pose.pos - mesh_pose.pos);
        const float reach = other.bounding_radius + length(other.local_bounds_center) + margin;

        const size_t tri_count = field.triangles.size() / 3;
        for (size_t index = 0; index < tri_count; ++index) {
            const Vec3f& l0 = field.vertices[field.triangles[3 * index]];
            const Vec3f& l1 = field.vertices[field.triangles[3 * index + 1]];
            const Vec3f& l2 = field.vertices[field.triangles[3 * index + 2]];
            const Vec3f lower = cwise_min(cwise_min(l0, l1), l2);
            const Vec3f upper = cwise_max(cwise_max(l0, l1), l2);
            if (!(max_comp(cwise_max(lower - local, local - upper)) <= reach)) continue;
            if (dot(cross(l1 - l0, l2 - l0), local - l0) < 0.0f) continue;

            const Vec3f t[3] = {
                mesh_pose.pos + mesh_pose.rot.act(l0),
                mesh_pose.pos + mesh_pose.rot.act(l1),
                mesh_pose.pos + mesh_pose.rot.act(l2),
            };
            ValidatedConvexShape flat{};
            if (!build_triangle_shape(t, other_pose.pos, flat)) continue;

            ConvexManifold manifold{};
            if (!convex_query_validated(flat, Transformf::identity(), other_validated, other_pose, query_opts, manifold)) {
                continue;
            }
            const size_t max_k = std::min<size_t>(manifold.contacts.size(), 8);
            for (size_t k = 0; k < max_k; ++k) {
                const ConvexContact& contact = manifold.contacts[k];
                if (!(contact.signed_distance <= margin)) continue;
                reduction.offer(MeshCandidate{
                    mesh_a ? contact.point_a : contact.point_b,
                    mesh_a ? contact.point_b : contact.point_a,
                    mesh_a ? contact.normal_a_to_b : -contact.normal_a_to_b,
                    (static_cast<uint64_t>(index) << 3) | static_cast<uint64_t>(k)});
            }
        }
    }

    const std::vector<MeshCandidate> winners = reduction.winners();
    out_contacts.reserve(out_contacts.size() + winners.size());
    for (const MeshCandidate& w : winners) {
        RawContactPoint cp{};
        cp.feature_key = static_cast<int32_t>(static_cast<uint32_t>(w.id));
        cp.r_a = owner_anchor(w.point_a, body_a, a);
        cp.r_b = owner_anchor(w.point_b, body_b, b);
        cp.has_normal_ab = true;
        cp.normal_ab = w.normal;
        out_contacts.push_back(cp);
    }
}

}  // namespace steel_ref::collision
