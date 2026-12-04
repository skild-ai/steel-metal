// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Seed q and the kicked speed independently. Scalar-coordinate forests have
// identical coordinate and velocity layouts. Even and odd replicas form a pair.
kernel void kinetic_seed_state(constant uint4& layout [[buffer(0)]],
                               const device float* q [[buffer(1)]], const device float* incoming [[buffer(2)]],
                               const device float* kicked [[buffer(3)]], device FlowScalar* q0 [[buffer(4)]],
                               device FlowScalar* qWork [[buffer(5)]], device FlowScalar* v0 [[buffer(6)]],
                               device FlowScalar* u [[buffer(7)]], device FlowScalar* position [[buffer(8)]],
                               device FlowScalar* terminal [[buffer(9)]], uint id [[thread_position_in_grid]]) {
    uint d = id % layout.x, seed = id / layout.x;
    float unit = float(d % layout.y == layout.z + seed / 2);
    FlowScalar pose(q[d], (seed & 1) ? 0.f : unit);
    FlowScalar velocity(kicked[d], (seed & 1) ? unit : 0.f);
    q0[id] = pose;
    qWork[id] = pose;
    v0[id] = FlowScalar(incoming[d]);
    u[id] = velocity;
    position[id] = velocity;
    terminal[id] = velocity;
}

kernel void kinetic_seed_schedule(constant uint& articulations [[buffer(0)]],
                                  const device float* suggested [[buffer(1)]], const device uint* failed [[buffer(2)]],
                                  device FlowScalar* proposals [[buffer(3)]], device uint* failures [[buffer(4)]],
                                  uint id [[thread_position_in_grid]]) {
    proposals[id] = FlowScalar(suggested[id % articulations]);
    failures[id] = failed[id % articulations];
}

kernel void kinetic_pack_response(constant uint4& layout [[buffer(0)]],
                                  const device FlowScalar* position [[buffer(1)]],
                                  const device FlowScalar* terminal [[buffer(2)]],
                                  device float4* columns [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    uint d = id % layout.x, column = id / layout.x, seed = 2 * column * layout.x + d;
    uint w = d / layout.y, row = d % layout.y, n = layout.y;
    uint pos = (w * 2 * n + row) * n + layout.z + column;
    columns[pos] = float4(position[seed].tangent, 0, position[seed + layout.x].tangent, 1);
    columns[pos + n*n] = float4(terminal[seed].tangent, 0, terminal[seed + layout.x].tangent, 1);
}
