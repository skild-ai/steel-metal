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
