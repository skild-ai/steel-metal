// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// With Y = H^-1 J^T, a response cotangent B contributes
// -H^-1 B Y^T to the mass cotangent. The solve uses the recorded H = L^T L.
kernel void steel_mass_response_solve(constant Params& P [[buffer(0)]],
                                      const device int* topo [[buffer(1)]],
                                      const device int* counts [[buffer(2)]],
                                      const device int* meta [[buffer(3)]],
                                      const device int* owners [[buffer(4)]],
                                      const device float* factors [[buffer(5)]],
                                      const device float* cotangent [[buffer(6)]],
                                      device float* solved [[buffer(7)]],
                                      device float* jacobian [[buffer(8)]],
                                      constant uint& accumulate [[buffer(9)]],
                                      uint i [[thread_position_in_grid]]) {
    uint slot = i % 2, row = i / 2 % (P.worldCount * MAX_ROWS);
    if (row % MAX_ROWS >= uint(counts[row / MAX_ROWS]))
        return;
    int width = meta[8 * row + 2 * slot + 1];
    if (!width)
        return;
    int art = owners[meta[8 * row + 2 * slot]];
    if (T_ARF(art) & 16)
        return;
    const device float* L = factors + T_ALS(art);
    uint offset = (i / 2) * ROW_STRIDE + slot * BLOCK_DOFS;
    device float* x = solved + offset;
    for (int d = 0; d < width; ++d)
        x[d] = cotangent[offset + d];
    for (int d = width - 1; d >= 0; --d) {
        x[d] /= L[d * width + d];
        for (int k = 0; k < d; ++k)
            x[k] -= L[d * width + k] * x[d];
    }
    for (int d = 0; d < width; ++d) {
        float z = x[d];
        for (int k = 0; k < d; ++k)
            z -= L[d * width + k] * x[k];
        x[d] = z / L[d * width + d];
        if (accumulate)
            jacobian[offset + d] += x[d];
    }
}

// Each body is queried for one articulated column at a time. Include both
// transposed entries because the spatial kinetic energy is symmetric.
kernel void steel_mass_response_matrix(constant Params& P [[buffer(0)]],
                                       const device int* topo [[buffer(1)]],
                                       const device int* owners [[buffer(2)]],
                                       const device int* counts [[buffer(3)]],
                                       const device int* meta [[buffer(4)]],
                                       const device float* Y [[buffer(5)]],
                                       const device float* solved [[buffer(6)]],
                                       device float* matrix [[buffer(7)]],
                                       constant uint2& layout [[buffer(8)]],
                                       uint id [[thread_position_in_grid]]) {
    uint k = id % layout.x, dof = (id / layout.x) % P.dofCount, seed = id / (layout.x * P.dofCount);
    int art = owners[dof], start = T_ADS(art), n = T_ADC(art), j = int(dof) - start;
    if (k >= uint(n) || (T_ARF(art) & 16))
        return;
    uint w = dof / (P.dofCount / P.worldCount), first = w * MAX_ROWS;
    float sum = 0;
    for (uint r = first; r < first + uint(counts[w]); ++r)
        for (int side = 0; side < 2; ++side) {
            if (meta[8 * r + 2 * side] != start || meta[8 * r + 2 * side + 1] == 0)
                continue;
            uint o = r * ROW_STRIDE + side * BLOCK_DOFS;
            const device float* z = solved + seed * P.worldCount * MAX_ROWS * ROW_STRIDE + o;
            sum -= z[j] * Y[o + k] + z[k] * Y[o + j];
        }
    matrix[seed * layout.y + T_ALS(art) + j * n + k] = sum * (j == int(k) ? 1.f + P.massLoad : 1.f);
}

inline float3 steel_screw_linear(const device packed_float3* axes, int d, float3 center) {
    return float3(axes[2 * d]) + cross(float3(axes[2 * d + 1]), center);
}

kernel void steel_mass_body_momenta(constant Params& P [[buffer(0)]],
                                    const device int* topo [[buffer(1)]],
                                    const device int* owners [[buffer(2)]],
                                    const device float4* centers [[buffer(3)]],
                                    const device XForm* poses [[buffer(4)]],
                                    const device packed_float3* axes [[buffer(5)]],
                                    const device float* mass [[buffer(6)]],
                                    const device float4* inertia [[buffer(7)]],
                                    const device float4* com [[buffer(8)]],
                                    const device float* matrix [[buffer(9)]],
                                    device float4* momenta [[buffer(10)]],
                                    constant uint2& layout [[buffer(11)]],
                                    uint id [[thread_position_in_grid]]) {
    uint col = id % layout.x, joint = (id / layout.x) % P.jointCount, seed = id / (layout.x * P.jointCount);
    int art = owners[joint], n = T_ADC(art), root = T_AJS(art), body = T_JC(joint);
    if (col >= uint(n) || (T_ARF(art) & 16))
        return;
    int start = T_ADS(art);
    const device float* row = matrix + seed * layout.y + T_ALS(art) + col * n;
    float3 center = centers[body].xyz - centers[T_JC(root)].xyz, lin = 0, ang = 0;
    for (int j = int(joint); j >= 0; j = T_JA(j))
        for (int d = T_JQD(j); d < T_JQD(j + 1); ++d) {
            float factor = row[d - start];
            lin += factor * steel_screw_linear(axes, d, center);
            ang += factor * float3(axes[2 * d + 1]);
        }
    float rootRate = P.newtonIntegrator ? 0.f : P.angularDamping;
#if STEEL_HAS_BODY_DAMPING
    if (com[P.bodyCount + T_JC(root)].x >= 0)
        rootRate = 0;
#endif
    float dragTime = steel_drag_time(max(max(P.linearDamping, P.jointAngularDamping), rootRate), P.dt);
    float angularRate = max(P.jointAngularDamping, joint == uint(root) && T_JT(joint) == JOINT_FREE ? rootRate : 0.f);
    float4 rotation = poses[body].q;
    momenta[2 * id] = float4(lin * (mass[body] * (1 + dragTime * max(P.linearDamping, 0.f))), 0);
    momenta[2 * id + 1] = float4(
        qrot(rotation, inertia[body].xyz * qrot(qconj(rotation), ang)) * (1 + dragTime * max(angularRate, 0.f)), 0);
}

// Differentiate body Jacobians in the body's moving frame. A downstream
// screw and the body transform together, so only the upstream columns remain.
kernel void steel_mass_pose_pull(constant Params& P [[buffer(0)]],
                                 const device int* topo [[buffer(1)]],
                                 const device int* owners [[buffer(2)]],
                                 const device float4* centers [[buffer(3)]],
                                 const device packed_float3* axes [[buffer(4)]],
                                 const device float4* momenta [[buffer(5)]],
                                 constant uint& width [[buffer(6)]],
                                 device float* pose [[buffer(7)]],
                                 uint id [[thread_position_in_grid]]) {
    uint d = id % P.dofCount, seed = id / P.dofCount;
    int art = owners[d], start = T_ADS(art), root = T_AJS(art), end = T_AJS(art + 1);
    if ((T_ARF(art) & 16) || (T_JT(root) == JOINT_FREE && d < uint(start + 3)))
        return;
    int joint = root;
    while (T_JQD(joint + 1) <= int(d))
        ++joint;
    float3 angular = axes[2 * d + 1];
    float bar = 0;
    for (int leaf = joint; leaf < end; ++leaf) {
        int ancestor = leaf;
        while (ancestor > joint)
            ancestor = T_JA(ancestor);
        if (ancestor != joint)
            continue;
        float3 center = centers[T_JC(leaf)].xyz - centers[T_JC(root)].xyz;
        float3 lin = steel_screw_linear(axes, int(d), center);
        for (int j = joint; j >= 0; j = T_JA(j)) {
            int last = T_JQD(j + 1);
            if (j == joint && T_JT(j) == JOINT_D6)
                last = min(last, int(d) + 1);
            for (int k = T_JQD(j); k < last; ++k) {
                float3 omega = axes[2 * k + 1];
                float3 dl = cross(omega, lin) - cross(angular, steel_screw_linear(axes, k, center));
                float3 da = cross(omega, angular);
                uint offset = 2 * ((seed * P.jointCount + leaf) * width + uint(k - start));
                bar += dot(dl, momenta[offset].xyz) + dot(da, momenta[offset + 1].xyz);
            }
        }
    }
    pose[id] += bar;
}
