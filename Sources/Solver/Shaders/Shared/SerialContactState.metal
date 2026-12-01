// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Row target classification shared by the serial solver and its backward tape.
constant constexpr uint CONTACT_HARD_TARGET = 1u << 0;

namespace steel_patch {
constant constexpr int slots = 8;
constant constexpr int warmRows = 3 * slots + 6;

struct FrictionAnchorRecord {
    float4 anchorA;  // xyz: anchor on body a (local); w: combined mu
    float4 anchorB;  // xyz: anchor on body b (local)
    float4 surfaceA; // support witnesses of the anchor's contact (local)
    float4 surfaceB;
    float4 normal;       // frame normal, body-a local
    float4 displacement; // carried tangential displacement, body-a local
    int4 meta;           // valid, owner (region seed position), first friction row, matched previous anchor
};
template<typename Transform>
struct SteelFrictionPatch {
    Transform poseA; // frame bodies' poses at the build (Newton previous_q)
    Transform poseB;
    uint4 meta;   // build step, world, canonical flip, number of supporting witnesses
    float4 extra; // body radius, frozen witness mask and its step (the last two are uint bit patterns)
    FrictionAnchorRecord records[slots];
};
} // namespace steel_patch
