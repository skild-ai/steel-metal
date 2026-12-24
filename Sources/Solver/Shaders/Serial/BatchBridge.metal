// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Per-local-world mapping between a bucket's contiguous resident state buffers and the
// batch orchestrator's unified flat user-order CSR buffers.
struct BatchWorldMap {
    uint userWorld;
    uint userCoordBase;
    uint bucketCoordBase;
    uint coordCount;
    uint userDofBase;
    uint bucketDofBase;
    uint dofCount;
    uint userBodyBase;
    uint bucketBodyBase;
    uint bodyCount;
    uint pad0;
    uint pad1;
};

struct BatchBridgeParams {
    uint bucketWorlds;
    uint userTotalDofs;
    uint bucketTotalDofs;
    uint maxWidth;
    uint consumeMask;
    uint scatterWrenches;
    uint pad1;
    uint pad2;
};

// Scatter unified user-order controls [targetPos(userTotalDofs), targetVel(userTotalDofs),
// appliedTau(userTotalDofs), bodyWrenches(6 * userTotalBodies)] into one bucket's controls.
// Grid: (max(maxDofsInBucket, scatterWrenches ? maxBodiesInBucket : 0), bucketWorlds, 1)
kernel void batch_scatter_controls(
    const device BatchWorldMap* map [[buffer(0)]],
    const device float* userControls [[buffer(1)]],
    device float* bucketControls [[buffer(2)]],
    constant BatchBridgeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint item = gid.x;
    const uint lw = gid.y;
    if (lw >= p.bucketWorlds) return;
    const BatchWorldMap m = map[lw];
    if (item < m.dofCount) {
        const uint uIdx = m.userDofBase + item;
        const uint bIdx = m.bucketDofBase + item;
        bucketControls[bIdx] = userControls[uIdx];
        bucketControls[p.bucketTotalDofs + bIdx] = userControls[p.userTotalDofs + uIdx];
        bucketControls[2u * p.bucketTotalDofs + bIdx] = userControls[2u * p.userTotalDofs + uIdx];
    }
    if (p.scatterWrenches != 0u && item < m.bodyCount) {
        const uint uBase = 3u * p.userTotalDofs + (m.userBodyBase + item) * 6u;
        const uint bBase = 3u * p.bucketTotalDofs + (m.bucketBodyBase + item) * 6u;
        for (uint k = 0u; k < 6u; ++k) {
            bucketControls[bBase + k] = userControls[uBase + k];
        }
    }
}

// Scatter user-order resetMask[userWorld] -> bucketResetMask[lw], optionally zeroing
// consumed entries in userResetMask.
// Grid: (bucketWorlds, 1, 1)
kernel void batch_scatter_reset_mask(
    const device BatchWorldMap* map [[buffer(0)]],
    device uint* userResetMask [[buffer(1)]],
    device uint* bucketResetMask [[buffer(2)]],
    constant BatchBridgeParams& p [[buffer(3)]],
    uint lw [[thread_position_in_grid]])
{
    if (lw >= p.bucketWorlds) return;
    const uint uw = map[lw].userWorld;
    const uint v = userResetMask[uw];
    bucketResetMask[lw] = v;
    if (p.consumeMask != 0u && v != 0u) {
        userResetMask[uw] = 0u;
    }
}

// Gather one bucket's published state (q, qd, bodyPos, bodyRot, linkRot) into the
// unified user-order CSR buffers.
// Grid: (max(maxCoords, maxDofs, maxBodies), bucketWorlds, 1)
kernel void batch_gather_state(
    const device BatchWorldMap* map [[buffer(0)]],
    const device float* bucketQ [[buffer(1)]],
    const device float* bucketQd [[buffer(2)]],
    const device float4* bucketPos [[buffer(3)]],
    const device float4* bucketRot [[buffer(4)]],
    const device float4* bucketLinkRot [[buffer(5)]],
    device float* userQ [[buffer(6)]],
    device float* userQd [[buffer(7)]],
    device float4* userPos [[buffer(8)]],
    device float4* userRot [[buffer(9)]],
    device float4* userLinkRot [[buffer(10)]],
    constant BatchBridgeParams& p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint item = gid.x;
    const uint lw = gid.y;
    if (lw >= p.bucketWorlds) return;
    const BatchWorldMap m = map[lw];
    if (item < m.coordCount) {
        userQ[m.userCoordBase + item] = bucketQ[m.bucketCoordBase + item];
    }
    if (item < m.dofCount) {
        userQd[m.userDofBase + item] = bucketQd[m.bucketDofBase + item];
    }
    if (item < m.bodyCount) {
        const uint ub = m.userBodyBase + item;
        const uint bb = m.bucketBodyBase + item;
        userPos[ub] = bucketPos[bb];
        userRot[ub] = bucketRot[bb];
        userLinkRot[ub] = bucketLinkRot[bb];
    }
}

// Scatter unified user-order (q, qd) into one bucket's (q, qd).
// Grid: (max(maxCoords, maxDofs), bucketWorlds, 1)
kernel void batch_scatter_state(
    const device BatchWorldMap* map [[buffer(0)]],
    const device float* userQ [[buffer(1)]],
    const device float* userQd [[buffer(2)]],
    device float* bucketQ [[buffer(3)]],
    device float* bucketQd [[buffer(4)]],
    constant BatchBridgeParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint item = gid.x;
    const uint lw = gid.y;
    if (lw >= p.bucketWorlds) return;
    const BatchWorldMap m = map[lw];
    if (item < m.coordCount) {
        bucketQ[m.bucketCoordBase + item] = userQ[m.userCoordBase + item];
    }
    if (item < m.dofCount) {
        bucketQd[m.bucketDofBase + item] = userQd[m.userDofBase + item];
    }
}
