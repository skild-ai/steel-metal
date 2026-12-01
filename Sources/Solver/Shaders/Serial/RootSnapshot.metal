// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

kernel void backward_root_snapshot(device const float* q [[buffer(0)]],
                                device float4* saved [[buffer(1)]],
                                constant uint2& layout [[buffer(2)]],
                                constant uint& worlds [[buffer(3)]],
                                device const uint* offsets [[buffer(4)]],
                                uint slot [[thread_position_in_grid]]) {
    uint world = slot / layout.y;
    if (world < worlds) {
        uint i = world * layout.x + offsets[slot % layout.y];
        saved[slot] = float4(q[i], q[i + 1], q[i + 2], q[i + 3]);
    }
}
