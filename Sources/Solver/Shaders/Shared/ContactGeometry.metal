// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// One metadata record accompanies each witness. The body pair uses the same
// two 16-bit body indices as the unit schedule (zero denotes static geometry).
// Shape and feature IDs retain all 32 bits through detection, sort and refresh.
struct ManifoldContactIDs {
    uint4 words;
    static ManifoldContactIDs from_storage(float4 stored) { return ManifoldContactIDs{as_type<uint4>(stored)}; }
    static ManifoldContactIDs make(int a, int b, uint sa, uint sb, uint feature) {
        return ManifoldContactIDs{uint4(uint(a + 1) | (uint(b + 1) << 16), sa, sb, feature)};
    }
    int a() const { return int(words.x & 65535u) - 1; }
    int b() const { return int(words.x >> 16) - 1; }
    ContactIdentity identity() const { return ContactIdentity{int2(words.yz), words.w}; }
};

// World-space surface witnesses. The normal points from A to B.
inline float contact_gap(float3 a, float3 b, float3 normal) {
    return dot(normal, b - a);
}

inline float3 contact_midpoint(float3 a, float3 b) {
    return 0.5f * (a + b);
}

// World-space geometry read by both reduction policies. Producers can supply
// a midpoint and signed gap directly or retain their two surface witnesses.
struct ManifoldWitness {
    float4 pointGap;
    float3 normal;

    static ManifoldWitness from_surfaces(float3 a, float3 b, float3 normal) {
        return ManifoldWitness{float4(contact_midpoint(a, b), contact_gap(a, b, normal)), normal};
    }
};

// Basis of the friction patch used for its principal-axis fit.
inline void contact_patch_basis(float3 n, thread float3& u, thread float3& v) {
    u = cross(n, float3(1, 0, 0));
    if (dot(u, u) < 1e-6f)
        u = cross(n, float3(0, 1, 0));
    u = normalize(u);
    v = normalize(cross(n, u));
}

// SteelMaterialCombine (Newton combine_coefficient_pair).
constant constexpr uint COMBINE_MIN = 1, COMBINE_MULTIPLY = 2, COMBINE_MAX = 3;
inline float steel_combine(float a, float b, uint mode) {
    if (mode == COMBINE_MIN)
        return min(a, b);
    if (mode == COMBINE_MULTIPLY)
        return a * b;
    if (mode == COMBINE_MAX)
        return max(a, b);
    return 0.5f * (a + b);
}
