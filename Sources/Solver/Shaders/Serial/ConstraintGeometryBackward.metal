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

// Row construction can use the material surface or a shared midpoint. Keep
// the unshifted collision witnesses as well as the actual force application points.
struct SweepContact {
    int4 bodies;       // A, B, normal/tangent axis, analytic feature kind
    float4 rowA, rowB; // xyz application point
    float4 normal;
    float4 a, b; // xyz raw surface witnesses, w round radius
};

kernel void steel_record_contact_geometry(constant Params& P [[buffer(0)]],
                                          const device int* counts [[buffer(1)]],
                                          const device int* meta [[buffer(2)]],
                                          const device int* types [[buffer(3)]],
                                          const device int* parents [[buffer(4)]],
                                          const device SteelObservedRow* observed [[buffer(5)]],
                                          const device int4* features [[buffer(6)]],
                                          const device StagedPair* staged [[buffer(7)]],
                                          const device int* type [[buffer(8)]],
                                          const device float4* size [[buffer(9)]],
                                          const device int* staticType [[buffer(10)]],
                                          const device float4* staticSize [[buffer(11)]],
                                          const device float* leafRadius [[buffer(12)]],
                                          constant uint2& leaves [[buffer(13)]],
                                          device SweepContact* contacts [[buffer(14)]],
                                          uint i [[thread_position_in_grid]]) {
    uint w = i / MAX_ROWS;
    if (i % MAX_ROWS >= uint(counts[w]))
        return;
    SweepContact site = {};
    site.bodies.w = -1;
    if (types[i] == ROW_CONTACT || types[i] == ROW_FRICTION) {
        int normalRow = types[i] == ROW_CONTACT ? int(i) : int(w * MAX_ROWS) + parents[i];
        int index = normalRow >= int(w * MAX_ROWS) && normalRow < int(w * MAX_ROWS) + counts[w]
                            && types[normalRow] == ROW_CONTACT
                        ? observed[normalRow].ids.z
                        : -1;
        if (index >= 0 && (types[i] == ROW_CONTACT || (i > uint(normalRow) && i <= uint(normalRow + 2)))) {
            StagedContact c = staged[uint(index) / SLOTS_PER_PAIR].contacts[uint(index) % SLOTS_PER_PAIR];
            int4 key = features[index];
            int2 bodies = observed[normalRow].ids.xy;
            float2 radius = 0;
            bool plane[2] = {false, false};
            for (int end = 0; end < 2; ++end) {
                int body = bodies[end];
                if (key.z >= 0) {
                    int shape = key[end];
                    plane[end] = shape < 0;
                    if (shape >= 0 && uint(shape) < leaves.x)
                        radius[end] = leafRadius[w * leaves.y + shape];
                } else if (body >= 0) {
                    int kind = type[body];
                    if (kind == SHAPE_SPHERE || kind == SHAPE_CAPSULE)
                        radius[end] = size[body].x;
                } else if (body < -1) {
                    int shape = -2 - body;
                    if (staticType[shape] == SHAPE_SPHERE)
                        radius[end] = staticSize[shape].x;
                } else
                    plane[end] = true;
            }
            int geometry = plane[0] ? 1 : (plane[1] ? 2 : 0);
            // The rounded tip of a capsule has the same plane witness as a sphere.
            // Two finite capsules can instead have an interior segment witness.
            if (!geometry && all(radius > 0)
                && (key.z >= 0
                    || ((bodies.x < 0 || type[bodies.x] == SHAPE_SPHERE)
                        && (bodies.y < 0 || type[bodies.y] == SHAPE_SPHERE))))
                geometry = 3;
            site.bodies = int4(bodies, int(i) - normalRow, geometry);
            site.rowA = observed[i].pointA;
            site.rowB = observed[i].pointB;
            site.normal = observed[normalRow].direction;
            site.a = float4(c.pointA.xyz, radius.x);
            site.b = float4(c.pointB.xyz, radius.y);
        }
    }
    contacts[i] = site;
}

kernel void steel_contact_geometry_pull(constant Params& P [[buffer(0)]],
                                        const device int* topo [[buffer(1)]],
                                        const device int* counts [[buffer(2)]],
                                        const device int* meta [[buffer(3)]],
                                        const device SweepContact* contacts [[buffer(4)]],
                                        const device int* bodyJoint [[buffer(5)]],
                                        const device int* jointArt [[buffer(6)]],
                                        const device int* dofArt [[buffer(7)]],
                                        const device XForm* poses [[buffer(8)]],
                                        const device float4* centers [[buffer(9)]],
                                        const device packed_float3* axes [[buffer(10)]],
                                        const device float4* com [[buffer(11)]],
                                        const device XForm* childFrames [[buffer(12)]],
                                        const device float* jacobian [[buffer(13)]],
                                        const device float4* targets [[buffer(14)]],
                                        device float* pose [[buffer(15)]],
                                        uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, seed = i / P.dofCount, w = d / (P.dofCount / P.worldCount);
    int inputJoint = T_AJS(dofArt[d]);
    while (T_JQD(inputJoint + 1) <= int(d))
        ++inputJoint;
    float total = 0;
    for (uint r = w * MAX_ROWS; r < w * MAX_ROWS + uint(counts[w]); ++r) {
        SweepContact site = contacts[r];
        int kind = site.bodies.w, axis = site.bodies.z;
        if (kind < 0)
            continue;
        uint row = seed * P.worldCount * MAX_ROWS + r;
        float3 n = site.normal.xyz, dn = 0;
        float3 at[2] = {site.rowA.xyz, site.rowB.xyz};
        float4 surface[2] = {site.a, site.b};
        float3 witness[2] = {};
        SteelRowEndpointJet ends[2] = {};
        for (int side = 0; side < 2; ++side) {
            int body = site.bodies[side];
            if (body < 0)
                continue;
            int joint = bodyJoint[body], art = jointArt[joint];
            int slot = T_ADS(art) == meta[8 * r] ? 0 : 1;
            ends[side] = steel_row_endpoint_jet(P, topo, axes, centers, poses, com, childFrames, joint, art, inputJoint,
                                                d, at[side], jacobian + row * ROW_STRIDE + slot * BLOCK_DOFS);
            float3 lever = surface[side].xyz - at[side];
            if (kind > 0)
                lever += (side == 0 ? 1.f : -1.f) * surface[side].w * n;
            witness[side] = ends[side].point + cross(ends[side].rotation, lever);
        }
        if (kind == 3) {
            float distance = dot(surface[0].xyz - surface[1].xyz, n) + surface[0].w + surface[1].w;
            float3 relative = witness[0] - witness[1];
            if (distance > 0)
                dn = (relative - n * dot(n, relative)) / distance;
            witness[0] -= surface[0].w * dn;
            witness[1] += surface[1].w * dn;
        } else if (kind > 0) {
            int plane = kind - 1, other = 1 - plane;
            witness[plane] = witness[other] - n * dot(n, witness[other]);
        }
        if (!axis)
            total += targets[row].x * (dot(n, witness[0] - witness[1]) + dot(dn, surface[0].xyz - surface[1].xyz));
        float3 direction = n, change = dn;
        if (axis) {
            float3 ref = abs(n.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0);
            float3 basis = cross(ref, n), t = normalize(basis), dt = cross(ref, dn);
            dt = (dt - t * dot(dt, t)) / length(basis);
            direction = axis == 1 ? t : cross(n, t);
            change = axis == 1 ? dt : cross(dn, t) + cross(n, dt);
        }
        for (int side = 0; side < 2; ++side) {
            if (site.bodies[side] < 0)
                continue;
            SteelRowEndpointJet e = ends[side];
            float3 motion = e.dLinear;
            if (kind > 0) {
                bool shared =
                    P.newtonFriction > 0
                    && (P.contactSharedAnchor || (axis && (P.contactFrictionSharedAnchor || P.newtonFriction == 2)));
                float3 actual = shared ? .5f * (witness[0] + witness[1]) : witness[side];
                motion += cross(e.angular, actual - e.point);
            }
            total += (side == 0 ? 1.f : -1.f) * (dot(direction, motion) + dot(change, e.linear));
        }
    }
    pose[i] += total;
}
