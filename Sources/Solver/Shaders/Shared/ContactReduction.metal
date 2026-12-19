// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

constant float3 reduction_bins[20] = {float3(-0.57095543f, 0.75026579f, 0.33333337f),
                                      float3(-0.64404845f, 0.17218052f, 0.74535593f),
                                      float3(-0.86918069f, -0.36525859f, 0.33333330f),
                                      float3(-0.93522697f, -0.11932883f, -0.33333339f),
                                      float3(-0.75091368f, 0.57010308f, -0.33333336f),
                                      float3(0.36427171f, 0.86959472f, -0.33333337f),
                                      float3(-0.17291149f, 0.64385240f, -0.74535609f),
                                      float3(0.47113684f, 0.47167205f, 0.74535599f),
                                      float3(0.11826704f, 0.93536185f, 0.33333335f),
                                      float3(0.17291155f, -0.64385245f, 0.74535603f),
                                      float3(0.0f, 0.0f, 1.0f),
                                      float3(-0.11826707f, -0.93536184f, -0.33333335f),
                                      float3(-0.36427169f, -0.86959473f, 0.33333337f),
                                      float3(0.0f, 0.0f, -1.0f),
                                      float3(-0.47113677f, -0.47167196f, -0.74535609f),
                                      float3(0.93522695f, 0.11932898f, 0.33333339f),
                                      float3(0.75091367f, -0.57010306f, 0.33333340f),
                                      float3(0.57095545f, -0.75026579f, -0.33333334f),
                                      float3(0.64404840f, -0.17218051f, -0.74535597f),
                                      float3(0.86918063f, 0.36525872f, -0.33333332f)};

// A contact's reduction key: (smaller group, larger group, direction bin and cell), its position in
// the bin's plane, signed gap and a 31-bit identity of the position.
struct ReductionKey {
    uint3 group;
    float2 position;
    float gap;
    uint identity;
};

// Maps floats to unsigned integers that sort the same way.
static inline uint sortable(float f) {
    const uint i = as_type<uint>(f);
    return i ^ (((i >> 31) != 0u ? 0xffffffffu : 0u) | 0x80000000u);
}

inline ReductionKey contact_reduction_key(ManifoldWitness witness, float3 origin,
                                           uint ga, uint gb, float activationGap, float cellSize) {
    const float4 point = witness.pointGap;
    const float3 normal = gb < ga ? -witness.normal : witness.normal;
    uint bin = 0u;
    float best = -2.0f;
    for (uint i = 0; i < 20u; i++) {
        const float d = dot(normal, reduction_bins[i]);
        if (d > best) {
            best = d;
            bin = i;
        }
    }
    const float3 axis = reduction_bins[bin];
    const float3 seed = abs(axis.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 u = normalize(seed - dot(seed, axis) * axis), v = cross(axis, u);
    const float3 x = point.xyz - origin;
    const float2 position = float2(dot(x, u), dot(x, v));
    const uint cx = uint(int(clamp(floor(position.x / cellSize + 0.5f), -31.0f, 31.0f)) + 31);
    const uint cy = uint(int(clamp(floor(position.y / cellSize + 0.5f), -31.0f, 31.0f)) + 31);
    const float2 local = position / cellSize - float2(int(cx) - 31, int(cy) - 31);
    const uint2 quantized = uint2(clamp(floor(local * 32768.0f), -16384.0f, 16383.0f) + 16384.0f);
    // The candidates that are not within their gaps yet are reduced apart from
    // those that are: they would take the extreme slots from the contacts that carry the
    // bodies now, and a body resting on a rounded hull would rock between detections.
    const uint approaching = point.w > activationGap ? 1u << 17 : 0u;
    return ReductionKey{uint3(min(ga, gb), max(ga, gb), bin | (cx << 5) | (cy << 11) | approaching), position, point.w,
                        (quantized.x << 16) | (quantized.y << 1) | 1u};
}
constant float2 reduction_dirs[6] = {
    float2(1.0f, 0.0f),
    float2(0.5f, 0.8660254037844386f),
    float2(-0.5f, 0.8660254037844386f),
    float2(-1.0f, 0.0f),
    float2(-0.5f, -0.8660254037844386f),
    float2(0.5f, -0.8660254037844386f),
};

// The packed (score, identity) of slot q for a contact: slots 0-5 are the extremes along six
// directions 60 degrees apart, 6 the deepest, 7-12 the extremes over touching contacts
// (gap <= 0). Zero when the contact does not enter the slot.
inline uint2 reduction_score(ReductionKey key, uint q) {
    if (q == 6u) {
        return uint2(sortable(-key.gap), key.identity);
    }
    if (q > 6u && key.gap > 0) {
        return uint2(0u);
    }
    return uint2(sortable(dot(key.position, reduction_dirs[q > 6u ? q - 7u : q])), key.identity);
}

template <typename Group>
inline void retain_spatial_extremes(Group group, int head) {
    uint2 best[13] = {};
    for (int j = head; j >= 0; j = group.next(j)) {
        const ReductionKey key = group.key(j);
        for (uint q = 0; q < 13; ++q) {
            const uint2 score = reduction_score(key, q);
            if (score.x > best[q].x || (score.x == best[q].x && score.y > best[q].y))
                best[q] = score;
        }
    }
    for (int j = head; j >= 0; j = group.next(j)) {
        const ReductionKey key = group.key(j);
        bool wins = false;
        for (uint q = 0; q < 13 && !wins; ++q)
            wins = best[q].y != 0 && all(reduction_score(key, q) == best[q]);
        if (!wins) group.drop(j);
    }
}
