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
                               const device float* positional [[buffer(16)]],
                               const device float* force [[buffer(17)]],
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
        bool independent = layout.w == 5;
        FlowScalar v(kicked[i], float(speed && unit));
        v0[vo + i] = FlowScalar(incoming[i], float(direction == 1 && layout.w > 2 && unit));
        u[vo + i] = terminal[vo + i] = v;
        position[vo + i] = independent ? FlowScalar(positional[i], float(direction == 3 && unit)) : v;
        forces[vo + i] = independent ? FlowScalar(force[i], float(direction == 2 && unit)) : v;
    }
}

kernel void kinetic_seed_schedule(constant uint& articulations [[buffer(0)]],
                                  const device float* suggested [[buffer(1)]],
                                  const device uint* failed [[buffer(2)]],
                                  device FlowScalar* proposals [[buffer(3)]],
                                  device uint* failures [[buffer(4)]],
                                  constant float& tangent [[buffer(5)]],
                                  uint id [[thread_position_in_grid]]) {
    proposals[id] = FlowScalar(suggested[id % articulations], tangent);
    failures[id] = failed[id % articulations];
}

inline float kinetic_pose_tangent(const device FlowScalar* q, int kind, int k) {
    int rot = kind == JOINT_FREE ? k - 3 : kind == JOINT_BALL ? k : -1;
    if (rot < 0)
        return q[k].tangent;
    q += kind == JOINT_FREE ? 3 : 0;
    float4 value(q[0].value, q[1].value, q[2].value, q[3].value);
    float4 delta(q[0].tangent, q[1].tangent, q[2].tangent, q[3].tangent);
    return 2 * qmul(delta, qconj(value))[rot];
}

// Outgoing interval with respect to the visible inputs of the same tree.
kernel void kinetic_pack_interval_inputs(constant Params& P [[buffer(0)]],
                                         constant uint4& layout [[buffer(1)]],
                                         const device int* topo [[buffer(2)]],
                                         const device int* owners [[buffer(3)]],
                                         const device FlowScalar* proposals [[buffer(4)]],
                                         device float* inputs [[buffer(5)]],
                                         constant uint& count [[buffer(6)]],
                                         uint d [[thread_position_in_grid]]) {
    uint art = owners[d], column = layout.w == 5 ? d - T_ADS(art) : d % layout.y;
    if (column < layout.z || column - layout.z >= count)
        return;
    for (uint f = 0; f < layout.w; ++f) {
        uint seed = (column - layout.z) * layout.w + f;
        inputs[d * layout.w + f] = proposals[seed * P.articulationCount + art].tangent;
    }
}

kernel void kinetic_pack_interval_state(constant Params& P [[buffer(0)]],
                                        const device int* topo [[buffer(1)]],
                                        const device FlowScalar* pose [[buffer(2)]],
                                        const device FlowScalar* terminal [[buffer(3)]],
                                        const device FlowScalar* proposals [[buffer(4)]],
                                        device float2* state [[buffer(5)]],
                                        device float* carry [[buffer(6)]],
                                        uint j [[thread_position_in_grid]]) {
    if (j < P.articulationCount)
        carry[j] = proposals[j].tangent;
    if (j < P.jointCount) {
        int start = T_JQD(j);
        for (int d = start; d < T_JQD(j + 1); ++d)
            state[d] = float2(kinetic_pose_tangent(pose + T_JQS(j), T_JT(j), d - start), terminal[d].tangent);
    }
}

// The dense public interface uses a speed-equivalent position response and
// three kick inputs. Expand only at that interface. Hard solves keep sparse
// scalar histories and transpose them directly.
kernel void kinetic_expand_interval(constant Params& P [[buffer(0)]],
                                    constant uint2& layout [[buffer(1)]],
                                    const device int* owners [[buffer(2)]],
                                    const device float* inputs [[buffer(3)]],
                                    const device float2* state [[buffer(4)]],
                                    const device float* carry [[buffer(5)]],
                                    device float4* local [[buffer(6)]],
                                    device float* transport [[buffer(7)]],
                                    const device uint* localArts [[buffer(8)]],
                                    uint i [[thread_position_in_grid]]) {
    uint families = layout.x, slots = layout.y, n = P.dofCount / P.worldCount;
    uint slot = i % slots, out = (i / slots) % (2 * n + slots), w = i / (slots * (2 * n + slots));
    uint art = w * (P.articulationCount / P.worldCount) + localArts[slot];
    float value = 0;
    if (out < 2 * n) {
        uint d = w * n + out % n;
        bool same = owners[d] == int(art);
        if (same)
            value = out < n ? state[d].x / P.dt : state[d].y;
        if (out < n) {
            const device float* g = inputs + d * families;
            local[slot * P.dofCount + d] = same ? float4(g[0], families == 3 ? g[1] : 0, g[families - 1], 0) : float4(0);
        }
    } else if (out - 2 * n == slot) {
        value = carry[art];
    }
    transport[i] = value;
}

kernel void kinetic_pack_clocks(constant uint4& layout [[buffer(0)]],
                                constant Params& P [[buffer(1)]],
                                const device int* topo [[buffer(2)]],
                                const device FlowScalar* pose [[buffer(3)]],
                                const device FlowScalar* terminal [[buffer(4)]],
                                device float2* columns [[buffer(5)]],
                                uint id [[thread_position_in_grid]]) {
    uint j = id % P.jointCount, col = id / P.jointCount, d = T_JQD(j), c = T_JQS(j), width = layout.y;
    for (int k = 0; k < T_JQD(j + 1) - int(d); ++k)
        for (uint a = 0; a < 5; ++a) {
            uint seed = col * 5 + a;
            columns[((d + k) * width + layout.z + col) * 5 + a] =
                float2(kinetic_pose_tangent(pose + seed * layout.x + c, T_JT(j), k),
                       terminal[seed * P.dofCount + d + k].tangent);
        }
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
            qBar[axis] = kinetic_pose_tangent(q, kind, k);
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
                                    const device FlowScalar* incoming [[buffer(14)]],
                                    const device FlowScalar* force [[buffer(15)]],
                                    const device FlowScalar* position [[buffer(16)]],
                                    const device FlowScalar* terminal [[buffer(17)]],
                                    device FlowVector4* targets [[buffer(18)]],
                                    const device float4* biasValue [[buffer(19)]],
                                    uint id [[thread_position_in_grid]]) {
    uint seed = id / P.articulationCount, art = id % P.articulationCount;
    int start = T_AJS(art), end = T_AJS(art + 1);
    if ((T_ARF(art) & 4) == 0)
        return;
    FlowFrame poses[STEEL_CENTROIDAL_JOINTS];
    FlowVector4 subtree[STEEL_CENTROIDAL_JOINTS];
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
    if (T_ARF(art) & 8)
        return;
    incoming += seed * P.dofCount;
    force += seed * P.dofCount;
    position += seed * P.dofCount;
    terminal += seed * P.dofCount;
    FlowVector wp[STEEL_CENTROIDAL_JOINTS], ap[STEEL_CENTROIDAL_JOINTS], alpha[STEEL_CENTROIDAL_JOINTS];
    FlowVector oldMomentum(0), positionMomentum(0), terminalMomentum(0), bias(0);
    bool unconstrained = true;
    for (int j = start; j < end; ++j) {
        int i = j - start, kind = T_JT(j), parent = T_JA(j) - start, body = T_JC(j);
        FlowVector jLinear(0), jAngular(0);
        for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) {
            const device FlowScalar* axis = motion + 6 * (seed * P.dofCount + d);
            FlowVector v(axis[0], axis[1], axis[2]), w(axis[3], axis[4], axis[5]);
            FlowVector jac = subtree[i].w * v + cross(w, subtree[i].xyz);
            oldMomentum += jac * incoming[d];
            positionMomentum += jac * position[d];
            terminalMomentum += jac * terminal[d];
            jLinear += v * incoming[d];
            jAngular += w * incoming[d];
            unconstrained = unconstrained && position[d] == force[d] && terminal[d] == force[d];
        }
        wp[i] = jAngular;
        ap[i] = FlowVector(0);
        alpha[i] = FlowVector(0);
        if (parent >= 0) {
            FlowVector parentOmega = wp[parent];
            wp[i] += parentOmega;
            FlowVector r = centers[seed * P.bodyCount + body].xyz - centers[seed * P.bodyCount + T_JP(j)].xyz;
            FlowVector arm = qrot(poses[i].q, com[body].xyz - xc[j].p.xyz);
            FlowVector relative = kind == JOINT_PRISMATIC ? jLinear : cross(jAngular, arm);
            ap[i] = ap[parent] + cross(alpha[parent], r) + cross(parentOmega, cross(parentOmega, r))
                    + 2 * cross(parentOmega, relative) + cross(jAngular, cross(jAngular, arm));
            alpha[i] = alpha[parent] + cross(parentOmega, jAngular);
        }
        bias += mass[body] * ap[i];
    }
    for (int k = 0; k < 3; ++k)
        bias[k].value = biasValue[art][k];
    float theta = steel_drag_time(max(max(P.linearDamping, P.jointAngularDamping), P.angularDamping), P.dt);
    bias = bias * (P.dt / (1 + theta * P.linearDamping));
    FlowVector displacement =
        unconstrained
            ? (P.dt * oldMomentum + steel_drag_time(P.linearDamping, P.dt) * (positionMomentum + bias - oldMomentum))
                  / subtree[0].w
            : P.dt * (positionMomentum + bias) / subtree[0].w;
    targets[2 * id] = FlowVector4(origin + subtree[0].xyz / subtree[0].w + displacement, subtree[0].w);
    targets[2 * id + 1] = FlowVector4(terminalMomentum + bias, 0);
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
                                 const device float4* principal [[buffer(14)]],
                                 const device float* dofParams [[buffer(15)]],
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
        if (kind == JOINT_PRISMATIC || kind == JOINT_REVOLUTE || kind == JOINT_D6) {
            for (int k = 0; k < T_JQD(j + 1) - d; ++k)
                after[c + k] = before[c + k] + P.dt * position[d + k];
            continue;
        }
        int skip = kind == JOINT_FREE ? 3 : 0, qc = c + skip, vd = d + skip;
        FlowVector4 r(before[qc], before[qc + 1], before[qc + 2], before[qc + 3]);
        FlowVector w(position[vd], position[vd + 1], position[vd + 2]);
        FlowVector4 next = steel_exponential_rotation<FlowScalar, FlowVector, FlowVector4>(r, w, P.dt);
        bool rigid = (T_ARF(art) & 2) && kind == JOINT_FREE;
        FlowVector4 initialBody = normalize(qmul(r, qconj(xc[j].q)));
        float3 inertia;
        if (rigid) {
            inertia = principal[T_JC(j)].xyz + dofParams[d + 3];
            FlowVector wb = qrot(qconj(initialBody), w);
            float3x3 derivative;
            float4 delta =
                rigid_drift::drift<true>(inertia, float3(wb.x.value, wb.y.value, wb.z.value), P.dt, derivative);
            float3 omega = derivative * float3(wb.x.tangent, wb.y.tangent, wb.z.tangent);
            float4 dq = 0.5f * qmul(float4(omega, 0), delta);
            FlowVector4 increment(FlowScalar(delta.x, dq.x), FlowScalar(delta.y, dq.y), FlowScalar(delta.z, dq.z),
                                  FlowScalar(delta.w, dq.w));
            next = normalize(qmul(qmul(initialBody, increment), xc[j].q));
        }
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
            if (rigid) {
                FlowVector finalW(terminal[vd], terminal[vd + 1], terminal[vd + 2]);
                FlowVector momentum = qrot(initialBody, FlowVector(inertia) * qrot(qconj(initialBody), finalW));
                FlowVector4 finalBody = normalize(qmul(next, qconj(xc[j].q)));
                finalW = qrot(finalBody, FlowVector(1 / inertia) * qrot(qconj(finalBody), momentum));
                for (int k = 0; k < 3; ++k)
                    terminal[vd + k] = finalW[k];
            }
        }
        for (int k = 0; k < 4; ++k)
            after[qc + k] = next[k];
    }
    if ((T_ARF(art) & 4) == 0)
        return;
    FlowFrame poses[STEEL_CENTROIDAL_JOINTS];
    FlowVector4 subtree[STEEL_CENTROIDAL_JOINTS];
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
