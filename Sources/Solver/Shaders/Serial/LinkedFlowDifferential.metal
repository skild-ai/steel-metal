// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The public tape uses world-left rotation tangents for ball and free joints.
// One thread initializes each joint for one direction in every world.
kernel void kinetic_seed_state(constant uint4& layout [[buffer(0)]],
                               constant Params& P [[buffer(1)]],
                               const device int* topo [[buffer(2)]],
                               const device float* q [[buffer(3)]],
                               const device float* incoming [[buffer(4)]],
                               const device float* kicked [[buffer(5)]],
                               device FlowScalar* q0 [[buffer(6)]],
                               device FlowScalar* qWork [[buffer(7)]],
                               device FlowScalar* v0 [[buffer(8)]],
                               device FlowScalar* u [[buffer(9)]],
                               device FlowScalar* position [[buffer(10)]],
                               device FlowScalar* terminal [[buffer(11)]],
                               device FlowScalar* forces [[buffer(12)]],
                               constant uint& localBasis [[buffer(13)]],
                               const device int* owners [[buffer(14)]],
                               device FlowScalar* stage [[buffer(15)]],
                               uint id [[thread_position_in_grid]]) {
    uint j = id % P.jointCount, seed = id / P.jointCount, column = layout.z + seed / layout.w;
    int kind = T_JT(j), c = T_JQS(j), d = T_JQD(j);
    int base = localBasis ? T_ADS(owners[j]) : (d / int(layout.y)) * int(layout.y);
    int direction = seed % layout.w;
    bool pose = direction == 0, speed = direction == int(layout.w) - 1;
    uint qo = seed * layout.x, vo = seed * P.dofCount;
    for (int k = 0; k < T_JQS(j + 1) - c; ++k) {
        FlowScalar x(q[c + k], float(pose && uint(d + k - base) == column));
        q0[qo + c + k] = qWork[qo + c + k] = x;
    }
    if (kind == JOINT_FREE || kind == JOINT_BALL) {
        int skip = kind == JOINT_FREE ? 3 : 0, qc = c + skip;
        float4 before(q[qc], q[qc + 1], q[qc + 2], q[qc + 3]);
        int k = int(column) - (d + skip - base);
        float4 dq = pose ? 0.5f * qmul(float4(k == 0, k == 1, k == 2, 0), before) : float4(0);
        for (int i = 0; i < 4; ++i) {
            FlowScalar x(before[i], dq[i]);
            q0[qo + qc + i] = qWork[qo + qc + i] = x;
        }
    }
    for (int i = d; i < T_JQD(j + 1); ++i) {
        bool unit = uint(i - base) == column;
        stage[vo + i] = FlowScalar(0);
        FlowScalar v(kicked[i], float(speed && unit));
        v0[vo + i] = FlowScalar(incoming[i], float(!pose && !speed && unit));
        u[vo + i] = position[vo + i] = terminal[vo + i] = forces[vo + i] = v;
    }
}

kernel void kinetic_seed_schedule(constant uint& articulations [[buffer(0)]],
                                  const device float* suggested [[buffer(1)]],
                                  const device uint* failed [[buffer(2)]],
                                  device FlowScalar* proposals [[buffer(3)]],
                                  device uint* failures [[buffer(4)]],
                                  uint id [[thread_position_in_grid]]) {
    proposals[id] = FlowScalar(suggested[id % articulations]);
    failures[id] = failed[id % articulations];
}

// Pack derivatives of the public pose in its tangent frame. For floating
// roots the split kick retains separate incoming and kicked velocities.
kernel void kinetic_pack_response(constant uint4& layout [[buffer(0)]],
                                  constant Params& P [[buffer(1)]],
                                  const device int* topo [[buffer(2)]],
                                  const device FlowScalar* pose [[buffer(3)]],
                                  const device FlowScalar* terminal [[buffer(4)]],
                                  device float4* columns [[buffer(5)]],
                                  uint id [[thread_position_in_grid]]) {
    uint j = id % P.jointCount, col = id / P.jointCount, n = layout.y;
    int d = T_JQD(j), c = T_JQS(j), kind = T_JT(j);
    for (int k = 0; k < T_JQD(j + 1) - d; ++k) {
        float4 qBar(0), vBar(0);
        for (uint a = 0; a < layout.w; ++a) {
            uint seed = col * layout.w + a, axis = (a + 1 == layout.w) ? 2 : a;
            const device FlowScalar* q = pose + seed * layout.x + c;
            int rot = kind == JOINT_FREE ? k - 3 : kind == JOINT_BALL ? k : -1;
            if (rot < 0)
                qBar[axis] = q[k].tangent;
            else {
                q += kind == JOINT_FREE ? 3 : 0;
                float4 value(q[0].value, q[1].value, q[2].value, q[3].value);
                float4 delta(q[0].tangent, q[1].tangent, q[2].tangent, q[3].tangent);
                qBar[axis] = 2 * qmul(delta, qconj(value))[rot];
            }
            vBar[axis] = terminal[seed * P.dofCount + d + k].tangent;
        }
        uint i = ((uint(d + k) / n) * 2 * n + (d + k) % n) * n + layout.z + col;
        qBar.w = vBar.w = 2;
        columns[i] = qBar;
        columns[i + n * n] = vBar;
    }
}

kernel void kinetic_seed_centroidal(constant Params& P [[buffer(0)]],
                                    constant uint2& sizes [[buffer(1)]],
                                    const device int* topo [[buffer(2)]],
                                    const device uint* active [[buffer(3)]],
                                    const device XForm* xp [[buffer(4)]],
                                    const device XForm* xc [[buffer(5)]],
                                    const device float4* axes [[buffer(6)]],
                                    const device float4* com [[buffer(7)]],
                                    const device float* mass [[buffer(8)]],
                                    const device FlowScalar* q0 [[buffer(9)]],
                                    device FlowVector4* centers [[buffer(10)]],
                                    device FlowScalar* motion [[buffer(11)]],
                                    const device float4* centerValue [[buffer(12)]],
                                    const device float* motionValue [[buffer(13)]],
                                    uint id [[thread_position_in_grid]]) {
    uint seed = id / sizes.x, art = active[2 * (id % sizes.x)];
    int start = T_AJS(art), end = T_AJS(art + 1);
    if (T_JT(start) != JOINT_FREE)
        return;
    FlowFrame poses[STEEL_ABA_MAX_JOINTS];
    FlowVector4 subtree[STEEL_ABA_MAX_JOINTS];
    FlowVector origin = steel_centroidal_frames<FlowVector, FlowVector4, FlowFrame>(
        P, topo, xp, xc, axes, com, mass, q0 + seed * sizes.y, start, end, poses, subtree);
    for (int j = start; j < end; ++j) {
        int ancestor = T_JA(j), b = T_JC(j), d = T_JQD(j);
        FlowVector point = xpoint(poses[j - start], com[b].xyz);
        for (int k = 0; k < 3; ++k)
            point[k].value = centerValue[b][k];
        centers[seed * P.bodyCount + b] = FlowVector4(point, 0);
        FlowFrame anchor = ancestor >= 0 ? xmul(poses[ancestor - start], xp[j]) : FlowFrame(xp[j]);
        for (int i = d; i < T_JQD(j + 1); ++i) {
            FlowVector v, w;
            steel_centroidal_axis(T_JT(j), i - d, anchor, axes[j].xyz, origin, v, w);
            for (int k = 0; k < 6; ++k)
                motion[(seed * P.dofCount + i) * 6 + k] =
                    FlowScalar(motionValue[6 * i + k], k < 3 ? v[k].tangent : w[k - 3].tangent);
        }
    }
}

// Differentiate the public integration, including the short-travel branch
// where the adaptive integrator returns its entering rate unchanged.
kernel void kinetic_finish_state(constant Params& P [[buffer(0)]],
                                 constant uint2& sizes [[buffer(1)]],
                                 const device int* topo [[buffer(2)]],
                                 const device XForm* xp [[buffer(3)]],
                                 const device XForm* xc [[buffer(4)]],
                                 const device float4* axes [[buffer(5)]],
                                 const device float4* com [[buffer(6)]],
                                 const device float* mass [[buffer(7)]],
                                 const device FlowScalar* before [[buffer(8)]],
                                 device FlowScalar* after [[buffer(9)]],
                                 const device FlowScalar* position [[buffer(10)]],
                                 device FlowScalar* terminal [[buffer(11)]],
                                 const device FlowVector4* targets [[buffer(12)]],
                                 const device uint* asleep [[buffer(13)]],
                                 uint id [[thread_position_in_grid]]) {
    uint art = id % P.articulationCount, seed = id / P.articulationCount;
    int start = T_AJS(art), end = T_AJS(art + 1);
    before += seed * sizes.y;
    after += seed * sizes.y;
    position += seed * P.dofCount;
    terminal += seed * P.dofCount;
    if (asleep[art]) {
        for (int c = T_JQS(start); c < T_JQS(end); ++c)
            after[c] = before[c];
        for (int d = T_JQD(start); d < T_JQD(end); ++d)
            terminal[d] = FlowScalar(0);
        return;
    }
    for (int j = start; j < end; ++j) {
        int kind = T_JT(j), c = T_JQS(j), d = T_JQD(j);
        if (kind == JOINT_FIXED)
            continue;
        if (kind == JOINT_PRISMATIC || kind == JOINT_REVOLUTE) {
            after[c] = before[c] + P.dt * position[d];
            continue;
        }
        int skip = kind == JOINT_FREE ? 3 : 0, qc = c + skip, vd = d + skip;
        FlowVector4 r(before[qc], before[qc + 1], before[qc + 2], before[qc + 3]);
        FlowVector w(position[vd], position[vd + 1], position[vd + 2]);
        FlowScalar angle = length(w) * P.dt;
        FlowVector4 next = r;
        if (angle > 1e-9f)
            next = normalize(qmul(FlowVector4(w / length(w) * sin(.5f * angle), cos(.5f * angle)), r));
        if (kind == JOINT_FREE) {
            FlowVector arm = xpoint(xinv(xc[j]), com[T_JC(j)].xyz);
            FlowVector shift = qrot(r, arm) - qrot(next, arm);
            for (int k = 0; k < 3; ++k)
                after[c + k] = before[c + k] + P.dt * position[d + k] + shift[k];
#if STEEL_HAS_BODY_DAMPING
            float4 material = com[P.bodyCount + T_JC(j)];
            for (int k = 0; k < 3; ++k) {
                terminal[d + k] = terminal[d + k] * max(1.f - P.dt * material.y, 0.f);
                if (material.x >= 0)
                    terminal[vd + k] = terminal[vd + k] * max(1.f - P.dt * material.x, 0.f);
            }
#endif
        }
        for (int k = 0; k < 4; ++k)
            after[qc + k] = next[k];
    }
    if (T_JT(start) != JOINT_FREE || (T_ARF(art) & 8) == 0)
        return;
    FlowFrame poses[STEEL_ABA_MAX_JOINTS];
    FlowVector4 subtree[STEEL_ABA_MAX_JOINTS];
    targets += 2 * (seed * P.articulationCount + art);
    steel_reconstruct_root<FlowVector, FlowVector4, FlowFrame>(P, topo, xp, xc, axes, com, mass, after, terminal, start,
                                                               end, targets[0].xyz, targets[1].xyz, poses, subtree);
}

// Independent articulations share a direction. One column represents a local
// coordinate of every participating tree without duplicating whole worlds.
kernel void kinetic_pack_prediction(constant uint4& layout [[buffer(0)]],
                                    constant Params& P [[buffer(1)]],
                                    const device FlowScalar* curve [[buffer(2)]],
                                    device float2* columns [[buffer(3)]],
                                    uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, col = i / P.dofCount, offset = 2 * col * P.dofCount + d;
    columns[d * layout.y + layout.z + col] = float2(curve[offset].tangent, curve[offset + P.dofCount].tangent);
}
