// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Node observations are accumulated by island root. Storage, union-find
// scheduling, and the unit of quiet time belong to the calling execution path.
constant constexpr uint sleep_supported = 1u;
constant constexpr uint sleep_vetoed = 2u;
constant constexpr uint sleep_pending = 4u;
// A previously sleeping member must start a new quiet period when its island
// meets a member that was awake at the start of this substep.
constant constexpr uint sleep_previously_awake = 8u;

template <typename Age>
inline Age sleep_initial_age(Age oldAge, bool wasAsleep, uint islandFlags) {
    return wasAsleep && (islandFlags & sleep_previously_awake) != 0u ? Age(0) : oldAge;
}


inline bool sleep_is_supported_contact(float signedGap) {
    return signedGap <= 1e-5f;
}

inline bool sleep_motion_quiet(float3 linear, float3 angular, float linearLimit, float angularLimit) {
    return length(linear) <= linearLimit && length(angular) <= angularLimit;
}

// Mass-weighted mean squared displacement of a rigid body's material points
// between two poses. `startCom` and `endCom` are world-space centers of mass;
// `startRot` and `endRot` are body-to-world quaternions (x, y, z, w);
// `inertia` is the body's inertia tensor about COM in the body frame.
inline float sleep_material_displacement_sq(
    float3 startCom, float4 startRot,
    float3 endCom, float4 endRot,
    float3x3 inertia, float invMass) {
    const float3 delta = endCom - startCom;
    // q = startRot^{-1} * endRot; chord = 2 * q.xyz (magnitude 2 sin(angle/2)),
    // sign-invariant under q <-> -q because (-c)^T I (-c) == c^T I c.
    const float4 qa = float4(-startRot.xyz, startRot.w);
    const float4 qb = endRot;
    const float3 qv = qa.w * qb.xyz + qb.w * qa.xyz + cross(qa.xyz, qb.xyz);
    const float3 chord = 2.0f * qv;
    return dot(delta, delta) + invMass * dot(chord, inertia * chord);
}

inline float sleep_material_displacement_sq_diag(
    float3 startCom, float4 startRot,
    float3 endCom, float4 endRot,
    float3 inertiaDiag, float invMass) {
    const float3 delta = endCom - startCom;
    const float4 qa = float4(-startRot.xyz, startRot.w);
    const float4 qb = endRot;
    const float3 qv = qa.w * qb.xyz + qb.w * qa.xyz + cross(qa.xyz, qb.xyz);
    const float3 chord = 2.0f * qv;
    return dot(delta, delta) + invMass * dot(chord, inertiaDiag * chord);
}

inline float sleep_first_order_displacement_sq(
    float3 linearVel, float3 localAngularVel, float dt,
    float3x3 inertia, float invMass) {
    const float3 delta = linearVel * dt;
    const float3 rot = localAngularVel * dt;
    return dot(delta, delta) + invMass * dot(rot, inertia * rot);
}

inline float sleep_first_order_displacement_sq_diag(
    float3 linearVel, float3 localAngularVel, float dt,
    float3 inertiaDiag, float invMass) {
    const float3 delta = linearVel * dt;
    const float3 rot = localAngularVel * dt;
    return dot(delta, delta) + invMass * dot(rot, inertiaDiag * rot);
}

inline bool sleep_displacement_quiet(float displacementSq, float thresholdSq) {
    return isfinite(displacementSq) && displacementSq < thresholdSq;
}

inline bool sleep_needs_support(float3 gravity, bool requirePhysicalSupport) {
    return requirePhysicalSupport || any(gravity != 0.0f);
}

// Island flags contributed by one node after inspecting its current inputs.
inline uint sleep_node_flags(bool supported, bool needsSupport, bool wake) {
    return ((supported || !needsSupport) ? sleep_supported : 0u) | (wake ? sleep_vetoed : 0u);
}

inline int sleep_supported_node(int a, int b, bool touching) {
    return touching && min(a, b) < 0 ? max(a, b) : -1;
}

inline bool sleep_can_age(uint flags) {
    return (flags & sleep_vetoed) == 0u && (flags & sleep_supported) != 0u;
}

template <typename Age>
inline Age sleep_advance_age(Age age, Age elapsed, Age limit, uint flags) {
    return sleep_can_age(flags) ? min(age + elapsed, limit) : Age(0);
}

inline bool sleep_is_ready(uint flags) {
    return sleep_can_age(flags) && (flags & sleep_pending) == 0u;
}
