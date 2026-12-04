// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Differentiate a body's material point and the weighted screw columns at
// that point. A downstream screw and its material witness rotate together.
// An upstream screw stays fixed while the witness moves through its field.
struct SteelRowEndpointJet {
    float3 point, rotation;
    float3 linear, angular;
    float3 dLinear, dAngular;
};

inline SteelRowEndpointJet steel_row_endpoint_jet(constant Params& P,
                                                  const device int* topo,
                                                  const device packed_float3* axes,
                                                  const device float4* centers,
                                                  const device XForm* poses,
                                                  const device float4* com,
                                                  const device XForm* childFrames,
                                                  int joint,
                                                  int art,
                                                  int inputJoint,
                                                  int input,
                                                  float3 point,
                                                  const device float* weights) {
    SteelRowEndpointJet jet = {};
    int root = T_AJS(art), start = T_ADS(art), baseBody = T_JC(root);
    float3 offset = point - centers[baseBody].xyz;
    int ancestor = joint;
    while (ancestor > inputJoint)
        ancestor = T_JA(ancestor);
    bool moved = ancestor == inputJoint;
    float3 rootChange = 0;
    if (moved) {
        jet.rotation = axes[2 * input + 1];
        jet.point = steel_screw_linear(axes, input, offset);
        if (inputJoint == root && T_JT(root) == JOINT_FREE) {
            // Generalized velocity is at the free root COM. Its pose tangent
            // rotates about the translated joint frame, which can be offset.
            float3 arm = qrot(poses[baseBody].q, com[baseBody].xyz - childFrames[root].p.xyz);
            rootChange = float3(axes[2 * input]) + cross(jet.rotation, arm);
            jet.point += cross(jet.rotation, arm);
        }
    }
    bool downstream = moved;
    for (int j = joint; j >= 0; j = T_JA(j)) {
        if (j == inputJoint)
            downstream = false;
        for (int k = T_JQD(j); k < T_JQD(j + 1); ++k) {
            float coefficient = weights[k - start];
            float3 omega = axes[2 * k + 1], linear = steel_screw_linear(axes, k, offset);
            jet.linear += coefficient * linear;
            jet.angular += coefficient * omega;
            if (!moved)
                continue;
            if (downstream || (j == inputJoint && T_JT(j) == JOINT_D6 && k > input)) {
                jet.dAngular += coefficient * cross(jet.rotation, omega);
                jet.dLinear += coefficient * cross(jet.rotation, linear);
            } else {
                jet.dLinear +=
                    coefficient
                    * cross(omega, jet.point - (j == root && T_JT(j) == JOINT_FREE ? rootChange : float3(0)));
            }
        }
    }
    return jet;
}

kernel void steel_closure_geometry_pull(constant Params& P [[buffer(0)]],
                                        const device int* topo [[buffer(1)]],
                                        const device int* count [[buffer(2)]],
                                        const device int* meta [[buffer(3)]],
                                        const device int* types [[buffer(4)]],
                                        const device int* bodyJoint [[buffer(5)]],
                                        const device int* jointArt [[buffer(6)]],
                                        const device int* dofArt [[buffer(7)]],
                                        const device ClosureGPU* closures [[buffer(8)]],
                                        const device XForm* poses [[buffer(9)]],
                                        const device float4* centers [[buffer(10)]],
                                        const device packed_float3* axes [[buffer(11)]],
                                        const device float4* com [[buffer(12)]],
                                        const device XForm* childFrames [[buffer(13)]],
                                        const device float* jacobian [[buffer(14)]],
                                        const device float4* targets [[buffer(15)]],
                                        device float* pose [[buffer(16)]],
                                        uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, seed = i / P.dofCount, world = d / (P.dofCount / P.worldCount);
    uint begin = world * MAX_ROWS;
    int inputJoint = T_AJS(dofArt[d]);
    while (T_JQD(inputJoint + 1) <= int(d))
        ++inputJoint;
    float sum = 0;
    for (uint r = begin; r < begin + uint(count[world]); ++r) {
        if (!steel_closure_row(types[r]))
            continue;
        ClosureGPU closure = closures[meta[8 * r + 5]];
        int axis = meta[8 * r + 4] - closure.meta.w;
        bool angular = axis >= 3;
        int component = angular ? axis - 3 : axis;
        uint item = seed * P.worldCount * MAX_ROWS + r;
        SteelRowEndpointJet end[2] = {};
        for (int side = 0; side < 2; ++side) {
            int body = closure.meta[side];
            if (body < 0)
                continue;
            int joint = bodyJoint[body], art = jointArt[joint];
            int slot = meta[8 * r] == T_ADS(art) ? 0 : 1;
            end[side] = steel_row_endpoint_jet(P, topo, axes, centers, poses, com, childFrames, joint, art, inputJoint,
                                               d, xpoint(poses[body], side == 0 ? closure.rA.xyz : closure.rB.xyz),
                                               jacobian + item * ROW_STRIDE + slot * BLOCK_DOFS);
        }
        if (!angular) {
            sum += targets[item].x * (end[0].point[component] - end[1].point[component]) + end[0].dLinear[component]
                   - end[1].dLinear[component];
            continue;
        }
        float4 qA = closure.meta.x < 0 ? float4(0, 0, 0, 1) : poses[closure.meta.x].q;
        float4 qB = poses[closure.meta.y].q;
        float3 a = end[0].rotation, b = end[1].rotation;
        float3 direction = float3(component == 0, component == 1, component == 2), dDirection = 0;
        float gap = 0;
        if (closure.meta.z == 2) {
            float3 local = closure.hingeAxisA.xyz;
            float3 t = normalize(cross(local, abs(local.z) > 0.9f ? float3(1, 0, 0) : float3(0, 0, 1)));
            direction = qrot(qA, component == 0 ? t : cross(local, t));
            dDirection = cross(a, direction);
            float3 A = qrot(qA, local), B = qrot(qB, closure.restRotation.xyz);
            float sign = dot(A, B) < 0 ? -1.f : 1.f;
            gap = sign * (dot(dDirection, cross(A, B)) + dot(direction, cross(cross(a, A), B) + cross(A, cross(b, B))));
        } else {
            float4 error = normalize(qmul(qB, qconj(normalize(qmul(qA, closure.restRotation)))));
            float4 de = qmul(float4(b, 0), error) - qmul(error, float4(a, 0));
            gap = (error.w < 0 ? -1.f : 1.f) * de[component];
        }
        sum += dot(direction, end[1].dAngular - end[0].dAngular) + dot(dDirection, end[1].angular - end[0].angular)
               + targets[item].x * gap + targets[item].w * dot(dDirection, closure.targetAngular.xyz);
    }
    pose[i] += sum;
}
