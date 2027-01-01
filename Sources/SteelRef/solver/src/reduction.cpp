// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Standalone CPU contact reduction matching `SupportPolygon.metal` and
// `ContactReduction.metal`.

#include "steel_ref/constraints/reduction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

struct BodyPairKey {
    int32_t world = 0;
    int32_t lo = -1;
    int32_t hi = -1;

    bool operator==(const BodyPairKey& o) const noexcept {
        return world == o.world && lo == o.lo && hi == o.hi;
    }
};

struct BodyPairKeyHash {
    size_t operator()(const BodyPairKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.world));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.lo);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.hi);
        return static_cast<size_t>(h);
    }
};

/// Exact mirror of `reduce_support_polygon` in `SupportPolygon.metal`.
void reduce_support_polygon_group(
    const ReducibleContact* contacts,
    const std::vector<int32_t>& indices,
    int32_t lo,
    std::vector<uint8_t>& kept_mask
) {
    constexpr int kReduceKeep = 4;
    constexpr int kReduceGroups = 4;
    constexpr float kReduceCos = 0.95f;
    constexpr int kShortLimit = 16;

    const int active = static_cast<int>(indices.size());
    if (active <= kReduceKeep) return;

    // Only reduce compound body pairs (touching through >= 2 distinct shape pairs),
    // matching `steel_reduce_support_polygon` in `Solver.metal`.
    // Synthetic test contacts (no shape IDs) bypass this single-source skip.
    bool has_source_id = false;
    std::unordered_set<uint64_t> distinct_sources;
    for (int32_t ci : indices) {
        const ReducibleContact& c = contacts[ci];
        if (c.shape_a >= 0 || c.shape_b >= 0) {
            has_source_id = true;
            const uint64_t key =
                (static_cast<uint64_t>(static_cast<uint32_t>(c.shape_a)) << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(c.shape_b));
            distinct_sources.insert(key);
        }
    }
    if (has_source_id && distinct_sources.size() < 2) {
        return;
    }

    auto read_point = [&](int local_idx, Vec3f& n, Vec3f& p, float& gap) noexcept {
        const ReducibleContact& c = contacts[indices[static_cast<size_t>(local_idx)]];
        n = (c.body_a == lo ? 1.0f : -1.0f) * c.normal;
        p = 0.5f * (c.point_a + c.point_b);
        gap = c.gap;
    };

    if (active <= kShortLimit) {
        Vec3f points[kShortLimit];
        Vec3f normals[kShortLimit];
        int deepest_slot = 0;
        float min_gap = std::numeric_limits<float>::infinity();
        for (int k = 0; k < active; ++k) {
            float gap = 0.0f;
            read_point(k, normals[k], points[k], gap);
            if (gap < min_gap) {
                min_gap = gap;
                deepest_slot = k;
            }
        }
        const Vec3f nr = normals[deepest_slot];
        const Vec3f origin = points[deepest_slot];
        bool single = true;
        int farthest = -1;
        float far_score = -1.0f;
        for (int k = 0; k < active; ++k) {
            single = single && (dot(normals[k], nr) >= kReduceCos);
            Vec3f d = points[k] - origin;
            d -= dot(d, nr) * nr;
            const float score = dot(d, d);
            if (k != deepest_slot && score > far_score) {
                farthest = k;
                far_score = score;
            }
        }
        if (single && farthest >= 0) {
            const Vec3f edge = points[farthest] - origin;
            int widest = -1;
            float best = -1.0f;
            float side = 0.0f;
            for (int k = 0; k < active; ++k) {
                const float area = dot(cross(edge, points[k] - origin), nr);
                if (k != deepest_slot && k != farthest && std::fabs(area) > best) {
                    best = std::fabs(area);
                    side = area;
                    widest = k;
                }
            }
            int across = -1;
            int fallback = -1;
            float far = -1.0f;
            best = -1.0f;
            for (int k = 0; k < active; ++k) {
                if (k == deepest_slot || k == farthest || k == widest) continue;
                Vec3f d = points[k] - origin;
                const float area = dot(cross(edge, d), nr);
                if (area * side < 0.0f && std::fabs(area) > best) {
                    best = std::fabs(area);
                    across = k;
                }
                d -= dot(d, nr) * nr;
                if (dot(d, d) > far) {
                    far = dot(d, d);
                    fallback = k;
                }
            }
            if (across < 0) across = fallback;
            for (int k = 0; k < active; ++k) {
                if (k == deepest_slot || k == farthest || k == widest || k == across) continue;
                kept_mask[static_cast<size_t>(indices[static_cast<size_t>(k)])] = 0;
            }
            return;
        }
    }

    Vec3f group_normal[kReduceGroups];
    int kept[kReduceGroups * kReduceKeep];
    for (int i = 0; i < kReduceGroups * kReduceKeep; ++i) kept[i] = -1;
    int groups = 0;

    auto group_of = [&](const Vec3f& n, int num_groups) noexcept -> int {
        for (int g2 = 0; g2 < num_groups; ++g2) {
            if (dot(n, group_normal[g2]) >= kReduceCos) return g2;
        }
        return -1;
    };

    for (; groups < kReduceGroups; ++groups) {
        int deepest = -1;
        float deepest_gap = std::numeric_limits<float>::infinity();
        Vec3f deepest_normal = Vec3f::zero();
        Vec3f deepest_point = Vec3f::zero();
        for (int k = 0; k < active; ++k) {
            Vec3f n = Vec3f::zero();
            Vec3f point = Vec3f::zero();
            float gap = 0.0f;
            read_point(k, n, point, gap);
            if (group_of(n, groups) < 0 && gap < deepest_gap) {
                deepest_gap = gap;
                deepest = k;
                deepest_normal = n;
                deepest_point = point;
            }
        }
        if (deepest < 0) break;

        group_normal[groups] = deepest_normal;
        const int me = groups;
        int* keep = kept + me * kReduceKeep;
        keep[0] = deepest;
        const Vec3f nr = deepest_normal;
        const Vec3f p1 = deepest_point;
        const int groups_so_far = groups + 1;

        float best = -1.0f;
        Vec3f p2 = p1;
        for (int k = 0; k < active; ++k) {
            Vec3f n = Vec3f::zero();
            Vec3f point = Vec3f::zero();
            float gap = 0.0f;
            read_point(k, n, point, gap);
            const int g = group_of(n, groups_so_far);
            Vec3f d = point - p1;
            d -= dot(d, nr) * nr;
            const float score = dot(d, d);
            if (g == me && k != deepest && score > best) {
                best = score;
                keep[1] = k;
                p2 = point;
            }
        }

        float side = 0.0f;
        best = -1.0f;
        const Vec3f edge = p2 - p1;
        for (int k = 0; k < active; ++k) {
            Vec3f n = Vec3f::zero();
            Vec3f point = Vec3f::zero();
            float gap = 0.0f;
            read_point(k, n, point, gap);
            const int g = group_of(n, groups_so_far);
            const float area = dot(cross(edge, point - p1), nr);
            if (g == me && k != keep[0] && k != keep[1] && std::fabs(area) > best) {
                best = std::fabs(area);
                keep[2] = k;
                side = area;
            }
        }

        best = -1.0f;
        int fallback = -1;
        float fallback_score = -1.0f;
        for (int k = 0; k < active; ++k) {
            Vec3f n = Vec3f::zero();
            Vec3f point = Vec3f::zero();
            float gap = 0.0f;
            read_point(k, n, point, gap);
            const int g = group_of(n, groups_so_far);
            if (g == me && k != keep[0] && k != keep[1] && k != keep[2]) {
                const float area = dot(cross(edge, point - p1), nr);
                if (area * side < 0.0f && std::fabs(area) > best) {
                    best = std::fabs(area);
                    keep[3] = k;
                }
                Vec3f d = point - p1;
                d -= dot(d, nr) * nr;
                if (dot(d, d) > fallback_score) {
                    fallback_score = dot(d, d);
                    fallback = k;
                }
            }
        }
        if (keep[3] < 0) keep[3] = fallback;
    }

    for (int k = 0; k < active; ++k) {
        Vec3f n = Vec3f::zero();
        Vec3f point = Vec3f::zero();
        float gap = 0.0f;
        read_point(k, n, point, gap);
        const int g = group_of(n, groups);
        if (g >= 0) {
            bool keep_it = false;
            for (int j = 0; j < kReduceKeep; ++j) {
                if (kept[g * kReduceKeep + j] == k) {
                    keep_it = true;
                    break;
                }
            }
            if (!keep_it) {
                kept_mask[static_cast<size_t>(indices[static_cast<size_t>(k)])] = 0;
            }
        }
    }
}

/// Exact 20 icosahedral normal direction bins from `ContactReduction.metal`.
constexpr float kReductionBins[20][3] = {
    {-0.57095543f,  0.75026579f,  0.33333337f},
    {-0.64404845f,  0.17218052f,  0.74535593f},
    {-0.86918069f, -0.36525859f,  0.33333330f},
    {-0.93522697f, -0.11932883f, -0.33333339f},
    {-0.75091368f,  0.57010308f, -0.33333336f},
    { 0.36427171f,  0.86959472f, -0.33333337f},
    {-0.17291149f,  0.64385240f, -0.74535609f},
    { 0.47113684f,  0.47167205f,  0.74535599f},
    { 0.11826704f,  0.93536185f,  0.33333335f},
    { 0.17291155f, -0.64385245f,  0.74535603f},
    { 0.0f,         0.0f,         1.0f       },
    {-0.11826707f, -0.93536184f, -0.33333335f},
    {-0.36427169f, -0.86959473f,  0.33333337f},
    { 0.0f,         0.0f,        -1.0f       },
    {-0.47113677f, -0.47167196f, -0.74535609f},
    { 0.93522695f,  0.11932898f,  0.33333339f},
    { 0.75091367f, -0.57010306f,  0.33333340f},
    { 0.57095545f, -0.75026579f, -0.33333334f},
    { 0.64404840f, -0.17218051f, -0.74535597f},
    { 0.86918063f,  0.36525872f, -0.33333332f},
};

inline uint32_t sortable_float(float f) noexcept {
    uint32_t i = 0;
    std::memcpy(&i, &f, sizeof(uint32_t));
    return i ^ (((i >> 31) != 0u ? 0xFFFFFFFFu : 0u) | 0x80000000u);
}

struct SpatialReductionKey {
    uint32_t g0 = 0;
    uint32_t g1 = 0;
    uint32_t g2 = 0;
    Vec2f position = Vec2f::zero();
    float gap = 0.0f;
    uint32_t identity = 0;
};

struct SpatialBucketKey {
    uint32_t g0 = 0;
    uint32_t g1 = 0;
    uint32_t g2 = 0;

    bool operator==(const SpatialBucketKey& o) const noexcept {
        return g0 == o.g0 && g1 == o.g1 && g2 == o.g2;
    }
};

struct SpatialBucketKeyHash {
    size_t operator()(const SpatialBucketKey& k) const noexcept {
        uint64_t h = k.g0;
        h = (h * 0x9e3779b97f4a7c15ULL) ^ k.g1;
        h = (h * 0x9e3779b97f4a7c15ULL) ^ k.g2;
        return static_cast<size_t>(h);
    }
};

inline SpatialReductionKey compute_spatial_reduction_key(
    const Vec3f& midpoint,
    float gap,
    const Vec3f& witness_normal,
    const Vec3f& origin,
    uint32_t ga,
    uint32_t gb,
    float activation_gap,
    float cell_size
) noexcept {
    const Vec3f normal = (gb < ga) ? -witness_normal : witness_normal;
    uint32_t bin = 0;
    float best = -2.0f;
    for (uint32_t i = 0; i < 20u; ++i) {
        const Vec3f bvec(kReductionBins[i][0], kReductionBins[i][1], kReductionBins[i][2]);
        const float d = dot(normal, bvec);
        if (d > best) {
            best = d;
            bin = i;
        }
    }
    const Vec3f axis(kReductionBins[bin][0], kReductionBins[bin][1], kReductionBins[bin][2]);
    const Vec3f seed = std::fabs(axis.y) < 0.9f ? Vec3f(0.0f, 1.0f, 0.0f) : Vec3f(1.0f, 0.0f, 0.0f);
    const Vec3f u = normalized_or(seed - dot(seed, axis) * axis, Vec3f::unit(0));
    const Vec3f v = cross(axis, u);
    const Vec3f x = midpoint - origin;
    const Vec2f position(dot(x, u), dot(x, v));
    const uint32_t cx = static_cast<uint32_t>(
        static_cast<int32_t>(std::clamp(std::floor(position.x / cell_size + 0.5f), -31.0f, 31.0f)) + 31);
    const uint32_t cy = static_cast<uint32_t>(
        static_cast<int32_t>(std::clamp(std::floor(position.y / cell_size + 0.5f), -31.0f, 31.0f)) + 31);
    const Vec2f local = position / cell_size - Vec2f(
        static_cast<float>(static_cast<int32_t>(cx) - 31),
        static_cast<float>(static_cast<int32_t>(cy) - 31));
    const uint32_t qx = static_cast<uint32_t>(
        std::clamp(std::floor(local.x * 32768.0f), -16384.0f, 16383.0f) + 16384.0f);
    const uint32_t qy = static_cast<uint32_t>(
        std::clamp(std::floor(local.y * 32768.0f), -16384.0f, 16383.0f) + 16384.0f);
    const uint32_t approaching = (gap > activation_gap) ? (1u << 17) : 0u;
    SpatialReductionKey key{};
    key.g0 = std::min(ga, gb);
    key.g1 = std::max(ga, gb);
    key.g2 = bin | (cx << 5) | (cy << 11) | approaching;
    key.position = position;
    key.gap = gap;
    key.identity = (qx << 16) | (qy << 1) | 1u;
    return key;
}

inline std::pair<uint32_t, uint32_t> reduction_score(
    const SpatialReductionKey& key,
    uint32_t q
) noexcept {
    if (q == 6u) {
        return {sortable_float(-key.gap), key.identity};
    }
    if (q > 6u && key.gap > 0.0f) {
        return {0u, 0u};
    }
    const float angle = static_cast<float>(q > 6u ? q - 7u : q) * 1.0471975511965976f;
    return {
        sortable_float(dot(key.position, Vec2f(std::cos(angle), std::sin(angle)))),
        key.identity,
    };
}

/// Exact mirror of `retain_spatial_extremes` in `ContactReduction.metal`.
void reduce_spatial_extremes_group(
    const ReducibleContact* contacts,
    const std::vector<int32_t>& indices,
    int32_t lo,
    int32_t hi,
    float cell_size,
    float activation_gap,
    const Vec3f* body_positions,
    int32_t body_count,
    std::vector<uint8_t>& kept_mask
) {
    if (indices.size() <= 1) return;
    const float effective_cell_size = (cell_size > 0.0f && std::isfinite(cell_size))
        ? cell_size
        : 0.06f;
    const int32_t reference = lo >= 0 ? lo : hi;
    Vec3f origin = Vec3f::zero();
    if (body_positions != nullptr && reference >= 0 && reference < body_count) {
        origin = body_positions[reference];
    }

    struct Entry {
        int32_t contact_idx = 0;
        SpatialReductionKey key{};
    };

    const uint32_t body_count_u = static_cast<uint32_t>(std::max(body_count, 0));
    std::unordered_map<SpatialBucketKey, std::vector<Entry>, SpatialBucketKeyHash> buckets;
    for (int32_t ci : indices) {
        const ReducibleContact& c = contacts[ci];
        uint32_t ga = c.reduction_group_a;
        uint32_t gb = c.reduction_group_b;
        if (ga == 0u && gb == 0u && c.body_a != c.body_b) {
            ga = c.body_a >= 0
                ? static_cast<uint32_t>(c.body_a)
                : body_count_u + static_cast<uint32_t>(-1 - c.body_a);
            gb = c.body_b >= 0
                ? static_cast<uint32_t>(c.body_b)
                : body_count_u + static_cast<uint32_t>(-1 - c.body_b);
        }
        if (((ga | gb) & 0x80000000u) != 0u) {
            continue;
        }
        const Vec3f midpoint = 0.5f * (c.point_a + c.point_b);
        const SpatialReductionKey key = compute_spatial_reduction_key(
            midpoint, c.gap, c.normal, origin, ga, gb, activation_gap, effective_cell_size);
        buckets[SpatialBucketKey{key.g0, key.g1, key.g2}].push_back(Entry{ci, key});
    }

    for (const auto& [bkey, members] : buckets) {
        (void)bkey;
        if (members.size() <= 1) continue;
        std::array<std::pair<uint32_t, uint32_t>, 13> best{};
        for (const Entry& entry : members) {
            for (uint32_t q = 0; q < 13u; ++q) {
                const auto score = reduction_score(entry.key, q);
                if (score.first > best[q].first ||
                    (score.first == best[q].first && score.second > best[q].second)) {
                    best[q] = score;
                }
            }
        }
        for (const Entry& entry : members) {
            bool wins = false;
            for (uint32_t q = 0; q < 13u && !wins; ++q) {
                if (best[q].second != 0u && reduction_score(entry.key, q) == best[q]) {
                    wins = true;
                }
            }
            if (!wins) {
                kept_mask[static_cast<size_t>(entry.contact_idx)] = 0;
            }
        }
    }
}

}  // namespace

// ── Public API ─────────────────────────────────────────────────────────────

std::vector<int32_t> reduce_contact_indices(
    ContactReductionPolicy policy,
    const ReducibleContact* contacts,
    int32_t count,
    float cell_size,
    const Vec3f* body_positions,
    int32_t body_count
) {
    return reduce_contact_indices(policy, contacts, count, cell_size, body_positions, body_count, 0.0f);
}

std::vector<int32_t> reduce_contact_indices(
    ContactReductionPolicy policy,
    const ReducibleContact* contacts,
    int32_t count,
    float cell_size,
    const Vec3f* body_positions,
    int32_t body_count,
    float activation_gap
) {
    std::vector<int32_t> result;
    if (contacts == nullptr || count <= 0) {
        return result;
    }

    if (policy == ContactReductionPolicy::AllWitnesses || count <= 1) {
        result.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            result.push_back(contacts[i].index);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    std::unordered_map<BodyPairKey, std::vector<int32_t>, BodyPairKeyHash> by_pair;
    std::vector<BodyPairKey> order;
    for (int32_t i = 0; i < count; ++i) {
        const ReducibleContact& c = contacts[i];
        const BodyPairKey key{c.world, std::min(c.body_a, c.body_b), std::max(c.body_a, c.body_b)};
        auto it = by_pair.find(key);
        if (it == by_pair.end()) {
            order.push_back(key);
            it = by_pair.emplace(key, std::vector<int32_t>{}).first;
        }
        it->second.push_back(i);
    }

    std::vector<uint8_t> kept_mask(static_cast<size_t>(count), 1);
    if (policy == ContactReductionPolicy::SupportPolygon) {
        for (const BodyPairKey& key : order) {
            reduce_support_polygon_group(contacts, by_pair[key], key.lo, kept_mask);
        }
    } else if (policy == ContactReductionPolicy::SpatialExtremes) {
        for (const BodyPairKey& key : order) {
            reduce_spatial_extremes_group(
                contacts, by_pair[key], key.lo, key.hi, cell_size, activation_gap,
                body_positions, body_count, kept_mask);
        }
    }

    result.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        if (kept_mask[static_cast<size_t>(i)] != 0) {
            result.push_back(contacts[i].index);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

}  // namespace steel_ref
