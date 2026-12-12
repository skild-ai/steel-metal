// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Newton friction_patches.py: _build, _pose_motion, _carried_displacement and
// finish_patch_impulses. Inputs are in a consistent pair orientation and world frame.
inline void contact_patch_basis(float3 n, thread float3& u, thread float3& v);

namespace friction_anchor {
constant constexpr float normal_cosine = 0.995f;
constant constexpr float plane_offset = 0.02f;
constant constexpr float radius_squared = 4.0f;
constant constexpr float minimum_radius = 1.0e-4f;
constant constexpr float two_anchor_span_squared = 1.0e-8f;
constant constexpr float isotropic_spread = 1.0e-6f;
constant constexpr float support_edge_fraction = 0.05f;
constant constexpr float support_edge_minimum = 1.0e-5f;
constant constexpr float touch_tolerance = 0.01f;
constant constexpr float support_gap_slack = 1.0e-5f;

// Region geometry stays relative to the seed during a flood; adjacency is tested
// against each new leaf pair so a connected chain of convex pieces can share load.
inline bool region(float3 normal, float3 seedNormal, float3 offset, float2 mu, float2 seedMu,
                   float2 angular, float2 seedAngular, float r,
                   bool torsion = false, bool seedTorsion = false) {
    return dot(normal, seedNormal) >= normal_cosine && all(mu == seedMu) && all(angular == seedAngular)
        && torsion == seedTorsion
        && abs(dot(offset, seedNormal)) <= plane_offset * r && length_squared(offset) <= radius_squared * r * r;
}
inline bool adjacent(float3 separation, float radiusSum) {
    return length_squared(separation) <= (1.0f + 1.0e-5f) * radiusSum * radiusSum;
}

// Claim a complete, transitive Newton region in the ordered stream. During
// flooding the links are a queue. Afterwards they serve footprint sums and the
// pooled normal load in original contact order, independently of flood order.
template<typename Data>
inline uint flood(thread Data& data, uint seed, uint end, float r) {
    data.claim(seed, seed);
    uint tail = seed;
    uint2 expanded(~0u);
    const float3 n = data.normal(seed);
    const float3 origin = data.center(seed);
    const float2 mu = data.mu(seed);
    const float2 angular = data.angular(seed);
    const bool seedTorsion = data.has_torsion(seed);
    // Most pairs fit in one word. Reject incompatible witnesses once per seed;
    // grow connectivity with register masks, and visit the same sorted members
    // without dependent reads from the linked list during each footprint pass.
    if (end - seed <= 32u) {
        uint candidates = 0u;
        for (uint i = seed + 1u; i < end; ++i) {
            if (data.available(i) && region(data.normal(i), n, data.center(i) - origin,
                                            data.mu(i), mu, data.angular(i), angular, r,
                                            data.has_torsion(i), seedTorsion)) {
                candidates |= 1u << (i - seed);
            }
        }
        uint members = 1u;
        uint wave = 1u;
        while (wave && candidates) {
            const uint q = seed + ctz(wave);
            wave &= wave - 1u;
            const uint2 shapes = data.shapes(q);
            if (all(expanded == shapes)) continue;
            expanded = shapes;
            uint connected = 0u;
            for (uint bits = candidates; bits; bits &= bits - 1u) {
                const uint k = ctz(bits);
                if (data.adjacent(shapes, data.shapes(seed + k))) {
                    connected |= 1u << k;
                }
            }
            candidates &= ~connected;
            wave |= connected;
            members |= connected;
        }
        for (uint bits = members & ~1u; bits; bits &= bits - 1u) {
            const uint i = seed + ctz(bits);
            data.claim(i, seed);
            data.link(tail, i);
            tail = i;
        }
        data.link(tail, end);
        return members;
    }
    for (uint q = seed; q < end; q = data.next(q)) {
        const uint2 shapes = data.shapes(q);
        if (all(expanded == shapes)) continue;
        expanded = shapes;
        for (uint i = seed + 1u; i < end; ++i) {
            if (!data.available(i)
                || !region(data.normal(i), n, data.center(i) - origin,
                           data.mu(i), mu, data.angular(i), angular, r,
                           data.has_torsion(i), seedTorsion)
                || !data.adjacent(shapes, data.shapes(i))) {
                continue;
            }
            data.claim(i, seed);
            data.link(tail, i);
            tail = i;
        }
    }
    tail = seed;
    for (uint i = seed + 1u; i < end; ++i) {
        if (data.owner(i) != seed) continue;
        data.link(tail, i);
        tail = i;
    }
    data.link(tail, end);
    return 0u;
}

struct Footprint {
    uint first, second, count;
    bool carry_only;
    float3 location0, location1;
};

template<typename Data>
inline float3 projected_square_axis(thread Data& data, thread const uint* corners, float3 normal, float3 axis, thread int4& square) {
    int base = corners[0];
    for (int side = 0; side < 2; ++side) {
        float3 edges[3];
        float lengths[3];
        int diagonal = 0;
        for (int k = 0; k < 3; ++k) {
            int c = corners[k + 1];
            edges[k] = data.center(c) - data.center(base) + (side == 0 ? 0.5f : -0.5f) * (data.gap(c) - data.gap(base)) * normal;
            lengths[k] = length_squared(edges[k]);
            if (lengths[k] > lengths[diagonal]) diagonal = k;
        }
        float3 u = edges[(diagonal + 1) % 3], v = edges[(diagonal + 2) % 3];
        float size = lengths[diagonal], tol = 32.0f * FLT_EPSILON;
        if (!(size > 0) || length_squared(u + v - edges[diagonal]) > tol * tol * size
            || fabs(dot(u, v)) > tol * size || fabs(length_squared(u) - length_squared(v)) > tol * size) continue;
        float3 direction = cross(cross(u, v), normal);
        if (length_squared(direction) > FLT_EPSILON * size * size) {
            square = int4(base, corners[1 + (diagonal + 1) % 3], corners[1 + (diagonal + 2) % 3], side);
            return normalize(direction) * (dot(direction, axis) < 0 ? -1.0f : 1.0f);
        }
    }
    return axis;
}

template<typename Data>
inline uint next_member(thread Data& data, uint c, uint first, uint end, thread uint& bits) {
    if (!bits) return data.next(c);
    bits &= bits - 1u;
    return bits ? first + ctz(bits) : end;
}

// The optional recorder observes the same support edges and axis branch as the primal.
struct IgnoreFootprint {
    template<typename Data>
    void projection(thread Data&, uint, uint, uint, uint2, float3, float3, float3, float, float2, float,
                    float3, float3, int2, int4) const {}
};

template<typename Data, typename Recorder>
inline Footprint footprint(thread Data& data, uint seed, uint end, float radius, uint members, thread Recorder& record) {
    uint first = end;
    for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
        if (!data.eligible(c)) continue;
        if (first == end) first = c;
        const float3 p = data.center(c);
        const float3 f = data.center(first);
        if (p.x < f.x || (p.x == f.x && (p.y < f.y || (p.y == f.y && p.z < f.z)))) first = c;
    }
    const bool carryOnly = first == end;
    if (carryOnly) first = seed;
    uint second = first;
    float separation = two_anchor_span_squared * radius * radius;
    for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
        if (!carryOnly && !data.eligible(c)) continue;
        const float d = length_squared(data.center(c) - data.center(first));
        if (d > separation) {
            separation = d;
            second = c;
        }
    }
    if (second == first || carryOnly) {
        return {first, second, second == first ? 1u : 2u, carryOnly, data.center(first), data.center(second)};
    }
    float3 location0 = data.center(first);
    float3 location1 = data.center(second);
    const float3 origin = location0;
    const float3 normal = data.normal(seed);
    float3 t0, t1;
    contact_patch_basis(normal, t0, t1);
    float n = 0;
    float2 mean = 0;
    float3 centroid = 0;
    for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
        if (!data.eligible(c)) continue;
        float3 offset = data.center(c) - origin;
        mean += float2(dot(offset, t0), dot(offset, t1));
        centroid += data.center(c);
        n += 1;
    }
    mean /= n;
    centroid /= n;
    float xx = 0, xy = 0, yy = 0;
    for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
        if (!data.eligible(c)) continue;
        float3 offset = data.center(c) - origin;
        float2 p = float2(dot(offset, t0), dot(offset, t1)) - mean;
        xx += p.x * p.x;
        xy += p.x * p.y;
        yy += p.y * p.y;
    }
    float spread = sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
    if (spread > friction_anchor::isotropic_spread * (xx + yy)) {
        float largest = 0.5f * (xx + yy + spread);
        float2 axis2 = normalize(xx >= yy ? float2(largest - yy, xy) : float2(xy, largest - xx));
        float3 axis = axis2.x * t0 + axis2.y * t1;
        int4 square(-1);
        if (n == 4 && spread < sqrt(FLT_EPSILON) * (xx + yy)) {
            uint corners[4], count = 0;
            for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
                if (data.eligible(c)) corners[count++] = c;
            }
            axis = projected_square_axis(data, corners, normal, axis, square);
        }
        float low = 1.0e30f, high = -1.0e30f;
        for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
            if (!data.eligible(c)) continue;
            float projection = dot(data.center(c) - origin, axis);
            if (projection < low) {
                low = projection;
                first = c;
            }
            if (projection > high) {
                high = projection;
                second = c;
            }
        }
        location0 = centroid + dot(data.center(first) - centroid, axis) * axis;
        location1 = centroid + dot(data.center(second) - centroid, axis) * axis;
        float3 across = cross(normal, axis);
        across = normalize(across - axis * dot(across, axis));
        float3 sum0 = 0, sum1 = 0;
        int count0 = 0, count1 = 0;
        float tolerance = max(friction_anchor::support_edge_minimum * radius, friction_anchor::support_edge_fraction * (high - low));
        for (uint bits = members, c = seed; c < end; c = next_member(data, c, seed, end, bits)) {
            if (!data.eligible(c)) continue;
            float3 point = data.center(c);
            float projection = dot(point - origin, axis);
            if (projection <= low + tolerance) {
                sum0 += point;
                count0++;
            }
            if (projection >= high - tolerance) {
                sum1 += point;
                count1++;
            }
        }
        float3 end0 = sum0 / float(count0), end1 = sum1 / float(count1);
        location0 += dot(end0 - centroid, across) * across;
        location1 += dot(end1 - centroid, across) * across;
        location0 += dot(end0 - centroid, normal) * normal;
        location1 += dot(end1 - centroid, normal) * normal;
        if (count0 > 1 || count1 > 1)
            record.projection(data, seed, end, members, uint2(first, second), axis, centroid, origin, spread,
                              float2(low, high), tolerance, end0, end1, int2(count0, count1), square);
    }
    return {first,second,2u,false,location0,location1};
}

template<typename Data>
inline Footprint footprint(thread Data& data, uint seed, uint end, float radius, uint members = 0u) {
    IgnoreFootprint ignore;
    return footprint(data, seed, end, radius, members, ignore);
}

template <typename V, typename Q> inline V pose_increment(V old_position, Q old_q, V position, Q q, V point) {
    V v = old_q.w * q.xyz - q.w * old_q.xyz - cross(q.xyz, old_q.xyz);
    auto w = dot(q, old_q);
    if (w < 0) { v = -v; w = -w; }
    const auto sine = length(v);
    V angular = 2.0f * v;
    const V translation = position - old_position;
    V linear = translation;
    if (sine > 1.0e-6f) {
        const auto half_angle = atan2(sine, w);
        const V axis = v / sine;
        angular = (2.0f * half_angle) * axis;
        const auto scale = half_angle * w / sine;
        linear = scale * translation + (1.0f - scale) * dot(axis, translation) * axis;
    }
    return linear + cross(angular, point - 0.5f * (old_position + position));
}

inline float3 motion(float3 old_position, float4 old_q, float3 position, float4 q, float3 point) {
    if (all(old_position == position) && all(old_q == q))
        return 0;
    return pose_increment(old_position, old_q, position, q, point);
}

template <typename V> inline V transport(V error, V old_normal, V normal) {
    const auto cosine = dot(old_normal, normal);
    if (cosine > 0) {
        const V axis = cross(old_normal, normal), turn = cross(axis, error);
        error += turn + cross(axis, turn) / (1.0f + cosine);
    }
    return error;
}

template <typename V> inline V tangent(V v, V n) {
    return v - n * dot(n, v);
}

inline bool within_support(float gap, float current_gap, float support_limit, float r, bool carry_only) {
    const float slack = support_gap_slack * r;
    return gap <= max(current_gap, support_limit) + slack
        && !(carry_only && current_gap > touch_tolerance * r && gap < current_gap - slack);
}

inline bool nearby(float3 separation, float3 offset, float3 normal, float distance, float best, float r) {
    return distance < best && distance <= radius_squared * r * r
        && abs(dot(separation, normal)) <= 0.1f * r && abs(dot(offset, normal)) <= 0.05f * r;
}

inline bool carries(float3 error, float3 motion, float3 n, float r) {
    return length_squared(tangent(error + motion, n)) <= 0.01f * r * r;
}

// Two samples define the translation and twist of a planar rigid spring field.
// Evaluate it at the new contact location when the footprint changes.
template <typename V>
inline V resample(V error, V other_error, V center, V other_center, V location, V normal, float r) {
    const V span = tangent(other_center - center, normal);
    const auto span_sq = dot(span, span);
    if (span_sq <= two_anchor_span_squared * r * r) return error;
    const auto spin = dot(other_error - error, cross(normal, span)) / span_sq;
    return 0.5f * (error + other_error) + spin * cross(normal, location - 0.5f * (center + other_center));
}

// Newton's five-percent band accounts for the final normal load changing after
// the tangent row was solved. Impending slip at rest keeps the anchor.
template<typename T>
inline bool slips(T impulse, T velocity, float coulomb_radius, float r, float dt) {
    if (coulomb_radius <= 0 || length(impulse) < 0.95f * coulomb_radius) return false;
    // Preserve the rounded Newton speed boundary under fast math. Equality sticks.
    const float speed = precise::divide(1.0e-5f * r, dt);
    return dot(velocity, impulse) < precise::fma(-coulomb_radius, speed, 0.0f);
}
}
