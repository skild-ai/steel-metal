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

// Empty articulations can share their DOF start with the following articulation.
// Only a nonempty row block at that start contains its Jacobian cotangents.
inline int steel_geometry_block(const device int* rowMeta, int dofStart) {
    return rowMeta[1] > 0 && rowMeta[0] == dofStart ? 0 : 1;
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
            int slot = steel_geometry_block(meta + 8 * r, T_ADS(art));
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
enum SteelContactFeature {
    CONTACT_MATERIAL = 0,
    CONTACT_PLANE_A,
    CONTACT_PLANE_B,
    CONTACT_SPHERES,
    CONTACT_BOX_FACE,
    CONTACT_BOX_EDGE,
    CONTACT_BOX_VERTEX,
    CONTACT_BOX_IS_B = 16
};
struct SteelContactGeometry {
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
                                          const device float4* shapes [[buffer(12)]],
                                          constant uint2& leaves [[buffer(13)]],
                                          device SteelContactGeometry* contacts [[buffer(14)]],
                                          const device XForm* bodyPose [[buffer(15)]],
                                          const device XForm* staticPose [[buffer(16)]],
                                          constant uint& capturePortals [[buffer(17)]],
                                          device int2* portalRequests [[buffer(18)]],
                                          const device int* sourcePair [[buffer(19)]],
                                          constant uint& captureAnchors [[buffer(20)]],
                                          device int* anchorRows [[buffer(21)]],
                                          device SteelAnchorInput* anchors [[buffer(22)]],
                                          uint i [[thread_position_in_grid]]) {
    uint w = i / MAX_ROWS;
    if (captureAnchors)
        anchorRows[i] = -1;
    if (capturePortals)
        portalRequests[i] = int2(-1);
    if (i % MAX_ROWS >= uint(counts[w]))
        return;
    SteelContactGeometry site = {};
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
            if (captureAnchors) {
                anchorRows[i] = index;
                if (int(i) == normalRow + 1)
                    anchors[index].footprint.tangentRow = int(i);
            }
            if (capturePortals && int(i) == normalRow && key.z >= 0)
                portalRequests[i] = int2(sourcePair[uint(index) / SLOTS_PER_PAIR], key.w);
            int2 bodies = observed[normalRow].ids.xy;
            float2 radius = 0, margin = 0;
            bool plane[2] = {false, false}, sphere[2] = {false, false};
            float3 halfBox[2] = {};
            XForm frame[2] = {};
            for (int end = 0; end < 2; ++end) {
                int body = bodies[end];
                if (key.z >= 0) {
                    int shape = key[end];
                    plane[end] = shape < 0;
                    if (shape >= 0 && uint(shape) < leaves.x) {
                        uint offset = 3 * (w * leaves.y + shape);
                        float4 center = shapes[offset], size = shapes[offset + 1];
                        plane[end] = center.w < 0;
                        sphere[end] = center.w > 0;
                        radius[end] = max(0.f, center.w);
                        margin[end] = size.w;
                        halfBox[end] = size.xyz;
                        frame[end] = XForm{center, shapes[offset + 2]};
                        if (body >= 0)
                            frame[end] = xmul(bodyPose[body], frame[end]);
                    }
                } else if (body >= 0 || body < -1) {
                    bool dynamic = body >= 0;
                    int idx = dynamic ? body : -2 - body;
                    int kind = dynamic ? type[idx] : staticType[idx];
                    float4 dimensions = dynamic ? size[idx] : staticSize[idx];
                    sphere[end] = kind == SHAPE_SPHERE;
                    if (sphere[end] || kind == SHAPE_CAPSULE)
                        radius[end] = dimensions.x;
                    if (kind == SHAPE_BOX)
                        halfBox[end] = dimensions.xyz;
                    frame[end] = dynamic ? bodyPose[idx] : staticPose[idx];
                } else
                    plane[end] = true;
            }
            int geometry = plane[0] ? CONTACT_PLANE_A : (plane[1] ? CONTACT_PLANE_B : CONTACT_MATERIAL);
            float3 edge = 0;
            int box = sphere[0] ? 1 : 0, ball = 1 - box;
            if (sphere[0] && sphere[1])
                geometry = CONTACT_SPHERES;
            else if (sphere[ball] && all(halfBox[box] > 0)) {
                // The closest point on an oriented box clamps each coordinate
                // separately. An interior center projects to the selected exit face.
                float3 local = xpoint(xinv(frame[box]), frame[ball].p.xyz);
                bool3 free = abs(local) < halfBox[box];
                int dimensions = int(free.x) + int(free.y) + int(free.z);
                geometry = dimensions >= 2 ? CONTACT_BOX_FACE : (dimensions ? CONTACT_BOX_EDGE : CONTACT_BOX_VERTEX);
                if (dimensions == 1)
                    edge = qrot(frame[box].q, float3(free));
            }
            if (geometry >= CONTACT_BOX_FACE && box == 1)
                geometry |= CONTACT_BOX_IS_B;
            site.bodies = int4(bodies, int(i) - normalRow, geometry);
            site.rowA = float4(observed[i].pointA.xyz, edge.x);
            site.rowB = float4(observed[i].pointB.xyz, edge.y);
            site.normal = float4(observed[normalRow].direction.xyz, edge.z);
            site.a = float4(c.pointA.xyz, radius.x + margin.x);
            site.b = float4(c.pointB.xyz, radius.y + margin.y);
        }
    }
    contacts[i] = site;
}

inline float steel_contact_row_differential(constant Params& P,
                                            SteelContactGeometry site,
                                            bool moving,
                                            thread const SteelRowEndpointJet* ends,
                                            thread const float3* witness,
                                            float3 dn,
                                            float target) {
    int axis = site.bodies.z;
    float3 n = site.normal.xyz;
    float result = 0;
    if (!axis)
        result += target * (dot(n, witness[0] - witness[1]) + dot(dn, site.a.xyz - site.b.xyz));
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
        if (moving) {
            bool shared =
                P.newtonFriction > 0
                && (P.contactSharedAnchor || (axis && (P.contactFrictionSharedAnchor || P.newtonFriction == 2)));
            float3 actual = shared ? .5f * (witness[0] + witness[1]) : witness[side];
            motion += cross(e.angular, actual - e.point);
        }
        result += (side == 0 ? 1.f : -1.f) * (dot(direction, motion) + dot(change, e.linear));
    }
    return result;
}

inline float steel_anchor_target_bar(constant Params& p, float4 target) {
#if STEEL_HAS_KINEMATIC_ROTATION
    return (p.frictionAnchorBeta / p.dt) * target.x;
#else
    return -(p.frictionAnchorBeta / p.dt) * target.w;
#endif
}

// A support edge can receive force at both tangent rows. Accumulate their
// common location adjoint once before distributing it to the region witnesses.
kernel void steel_footprint_location_bar(constant Params& P [[buffer(0)]],
                                         const device int* topo [[buffer(1)]],
                                         const device int* counts [[buffer(2)]],
                                         const device int* meta [[buffer(3)]],
                                         const device SteelContactGeometry* contacts [[buffer(4)]],
                                         const device int* bodyJoint [[buffer(5)]],
                                         const device int* jointArt [[buffer(6)]],
                                         const device packed_float3* axes [[buffer(7)]],
                                         const device float* jacobian [[buffer(8)]],
                                         const device float4* targets [[buffer(9)]],
                                         const device int* slots [[buffer(10)]],
                                         const device SteelAnchorInput* anchors [[buffer(11)]],
                                         const device XForm* poses [[buffer(12)]],
                                         const device SteelAnchorAdjoint* stored [[buffer(13)]],
                                         constant uint& hasStored [[buffer(14)]],
                                         device float4* bars [[buffer(15)]],
                                         uint i [[thread_position_in_grid]]) {
    const uint r = i % (P.worldCount * MAX_ROWS);
    if (r % MAX_ROWS >= uint(counts[r / MAX_ROWS]) || slots[r] < 0 || contacts[r].bodies.z != 1)
        return;
    const device SteelAnchorInput& a = anchors[slots[r]];
    if (all(a.footprint.anchors != slots[r])) return;
    float3 n = contacts[r].normal.xyz, t0, t1;
    steel_warm_tangents(n, t0, t1);
    float3 bar = hasStored ? stored[i].field[anchorLocation].xyz : float3(0);
    float3 errorBar = hasStored ? stored[i].field[anchorError].xyz : float3(0);
    for (int k = 0; k < 2; ++k) {
        const float3 dir = k ? t1 : t0;
        for (int side = 0; side < 2; ++side) {
            const int body = contacts[r].bodies[side];
            if (body < 0) continue;
            const int joint = bodyJoint[body], art = jointArt[joint], start = T_ADS(art);
            const uint slot = steel_geometry_block(meta + 8 * (r + k), start);
            const device float* weights = jacobian + (i + k) * ROW_STRIDE + slot * BLOCK_DOFS;
            float3 omega = 0;
            for (int j = joint; j >= 0; j = T_JA(j))
                for (int d = T_JQD(j); d < T_JQD(j + 1); ++d)
                    omega += weights[d - start] * float3(axes[2 * d + 1]);
            bar += (side ? -1.f : 1.f) * cross(dir, omega);
        }
        if (a.selection.x) {
            float3 zeros[2] = {};
            const float gain = steel_anchor_target_bar(P, targets[i + k]);
            for (int j = 0; j < 3; ++j) {
                float3 basis = 0;
                basis[j] = 1;
                bar[j] += steel_anchor_bias_tangent(a, poses, 1 + k, n, float3(0), basis, zeros, zeros,
                                                    k == 0 ? errorBar : float3(0), gain);
            }
        }
    }
    bars[i] = float4(bar, 0);
}

struct SteelFootprintBars { float3 center, normal; float gap; };

inline SteelFootprintBars steel_footprint_member_bar(const device SteelAnchorInput* anchors, int slot,
                                                     const device float4* bars) {
    const device friction_anchor::FootprintInput& member = anchors[slot].footprint;
    SteelFootprintBars result = {};
    float3 axisBar = 0;
    for (int k = 0; k < 2; ++k) {
        if (member.anchors[k] < 0) continue;
        const device auto& anchor = anchors[member.anchors[k]].footprint;
        if (anchor.tangentRow < 0) continue;
        float3 bar = bars[anchor.tangentRow].xyz, axis = anchor.axis.xyz, arm = anchor.arm.xyz;
        result.center += member.edgeWeights[k] * (bar - axis * dot(axis, bar));
        axisBar += dot(axis, arm) * bar + dot(bar, axis) * arm;
    }
    for (int j = 0; j < 3; ++j) {
        result.center[j] += dot(member.centerColumns[j].xyz, axisBar);
        result.normal[j] = dot(member.normalColumns[j].xyz, axisBar);
        result.gap += member.centerColumns[j].w * axisBar[j];
    }
    return result;
}

// One row owns the material state. A load-bearing normal can retain an anchor
// across a step even when the friction-gap gate suppresses both tangent rows.
inline bool steel_material_row(int axis, const device SteelAnchorInput& a) {
    return a.material.x != -1 && (axis == 1 || (axis == 0 && a.footprint.tangentRow < 0));
}

// Transpose material transport into the world-space fields of each matched
// sample. The two samples share their creating body frames.
kernel void steel_anchor_history_fields(constant Params& p [[buffer(0)]],
                                        const device int* counts [[buffer(1)]],
                                        const device SteelContactGeometry* contacts [[buffer(2)]],
                                        const device int* indices [[buffer(3)]],
                                        const device SteelAnchorInput* anchors [[buffer(4)]],
                                        const device XForm* poses [[buffer(5)]],
                                        const device float4* targets [[buffer(6)]],
                                        const device SteelAnchorAdjoint* future [[buffer(7)]],
                                        constant uint& hasFuture [[buffer(8)]],
                                        device SteelAnchorAdjoint* outgoing [[buffer(9)]],
                                        uint tid [[thread_position_in_grid]]) {
    const uint row = tid / (2 * anchorFields), sample = (tid / anchorFields) % 2, field = tid % anchorFields,
               world = row / MAX_ROWS;
    if (row % MAX_ROWS >= uint(counts[world]) || indices[row] < 0)
        return;
    const device SteelAnchorInput& a = anchors[indices[row]];
    int axis = contacts[row].bodies.z;
    if (!steel_material_row(axis, a) || sample >= uint(a.selection.x) || (sample && field >= anchorPositionA))
        return;
    float3 n = contacts[row].normal.xyz, u, v;
    steel_warm_tangents(n, u, v);
    float sign = a.selection.y ? -1.f : 1.f;
    float3 seed = axis ? sign * (u * steel_anchor_target_bar(p, targets[row]) + v * steel_anchor_target_bar(p, targets[row + 1]))
                       : float3(0);
    if (hasFuture)
        seed += future[row].field[anchorError].xyz;
    float3 zero[2] = {}, bar = 0;
    for (uint j = 0; j < 3; ++j) {
        float3 axis = 0;
        axis[j] = 1;
        auto value = steel_anchor_error_jet<true>(a, poses, n, float3(0), float3(0), zero, zero, sample, field, axis);
        bar[j] = dot(seed, float3(value.x.tangent, value.y.tangent, value.z.tangent));
    }
    outgoing[2 * row + sample].field[field] = float4(bar, 0);
}

kernel void steel_gather_anchor_history(const device int* oldCount [[buffer(0)]],
                                        const device int* count [[buffer(1)]],
                                        const device SteelContactGeometry* contacts [[buffer(2)]],
                                        const device int* indices [[buffer(3)]],
                                        const device SteelAnchorInput* anchors [[buffer(4)]],
                                        const device SteelAnchorAdjoint* outgoing [[buffer(5)]],
                                        device SteelAnchorAdjoint* stored [[buffer(6)]],
                                        const device SteelContactGeometry* previousContacts [[buffer(7)]],
                                        const device int* previousSlots [[buffer(8)]],
                                        const device SteelAnchorInput* previousAnchors [[buffer(9)]],
                                        uint tid [[thread_position_in_grid]]) {
    uint g = tid / anchorFields, field = tid % anchorFields, w = g / MAX_ROWS, base = w * MAX_ROWS;
    int oldRow = int(g - base);
    float4 bar = 0;
    if (oldRow < oldCount[w] && previousSlots[g] >= 0) {
        const device SteelAnchorInput& previous = previousAnchors[previousSlots[g]];
        if (steel_material_row(previousContacts[g].bodies.z, previous)) {
            for (int j = 0; j < count[w]; ++j) {
                uint r = base + j;
                if (indices[r] < 0) continue;
                const device SteelAnchorInput& a = anchors[indices[r]];
                if (!steel_material_row(contacts[r].bodies.z, a)) continue;
                for (int s = 0; s < a.selection.x; ++s)
                    if (a.material[1 + s] == previous.material.x && (!s || field < anchorPositionA))
                        bar += outgoing[2 * r + s].field[field];
            }
        }
    }
    stored[g].field[field] = bar;
}

kernel void steel_contact_geometry_pull(constant Params& P [[buffer(0)]],
                                        const device int* topo [[buffer(1)]],
                                        const device int* counts [[buffer(2)]],
                                        const device int* meta [[buffer(3)]],
                                        const device SteelContactGeometry* contacts [[buffer(4)]],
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
                                        constant uint& hasPortals [[buffer(16)]],
                                        const device PortalGeometryRecord* portals [[buffer(17)]],
                                        const device float* velocity [[buffer(18)]],
                                        device float* velocityBar [[buffer(19)]],
                                        constant uint& hasAnchors [[buffer(20)]],
                                        const device int* anchorRows [[buffer(21)]],
                                        const device SteelAnchorInput* anchors [[buffer(22)]],
                                        const device SteelAnchorAdjoint* stored [[buffer(23)]],
                                        constant uint& hasStored [[buffer(24)]],
                                        constant uint2& warmFlags [[buffer(25)]],
                                        const device SteelWarmTransfer* warm [[buffer(26)]],
                                        const device float* impulses [[buffer(27)]],
                                        const device float4* priorFrame [[buffer(28)]],
                                        const device float4* locationBars [[buffer(29)]],
                                        uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, seed = i / P.dofCount, w = d / (P.dofCount / P.worldCount);
    int inputArt = dofArt[d], inputJoint = T_AJS(inputArt);
    while (T_JQD(inputJoint + 1) <= int(d))
        ++inputJoint;
    float total = 0, totalSpeed = 0;
    for (uint r = w * MAX_ROWS; r < w * MAX_ROWS + uint(counts[w]); ++r) {
        SteelContactGeometry site = contacts[r];
        int feature = site.bodies.w, axis = site.bodies.z;
        if (feature < 0)
            continue;
        const int bodyA = site.bodies.x, bodyB = site.bodies.y;
        if ((bodyA < 0 || jointArt[bodyJoint[bodyA]] != inputArt)
            && (bodyB < 0 || jointArt[bodyJoint[bodyB]] != inputArt))
            continue;
        int kind = feature & ~CONTACT_BOX_IS_B;
        const device PortalGeometryRecord* portal = hasPortals ? portals + r - uint(axis) : nullptr;
        bool isPortal = portal && portal->center[0].w != 0;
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
            int slot = steel_geometry_block(meta + 8 * r, T_ADS(art));
            ends[side] = steel_row_endpoint_jet(P, topo, axes, centers, poses, com, childFrames, joint, art, inputJoint,
                                                d, at[side], jacobian + row * ROW_STRIDE + slot * BLOCK_DOFS);
            float3 lever = surface[side].xyz - at[side];
            if (kind > 0)
                lever += (side == 0 ? 1.f : -1.f) * surface[side].w * n;
            witness[side] = ends[side].point + cross(ends[side].rotation, lever);
        }
        float3 core[2] = {surface[0].xyz + surface[0].w * n, surface[1].xyz - surface[1].w * n};
        float speedReach = 0;
        if (isPortal) {
            int base = int(portal->center[0].w < 0), other = 1 - base;
            float3 center = portal->center[other].xyz;
            float3 relative = ends[other].point + cross(ends[other].rotation, center - at[other]) - ends[base].point
                              - cross(ends[base].rotation, center - at[base]);
            float3 spin = ends[other].rotation - ends[base].rotation;
            float reach = 0;
            for (int side = 0; side < 2; ++side) {
                int body = site.bodies[side];
                if (body < 0)
                    continue;
                int joint = bodyJoint[body], art = jointArt[joint];
                float3 atCenter = portal->center[side].xyz, linGain = (side ? 1.f : -1.f) * portal->linearReach.xyz;
                float3 angGain = portal->angularReach[side].xyz;
                if (!any(linGain != 0) && !any(angGain != 0))
                    continue;
                SteelRowEndpointJet field =
                    steel_row_endpoint_jet(P, topo, axes, centers, poses, com, childFrames, joint, art, inputJoint, d,
                                           atCenter, velocity + T_ADS(art));
                reach += dot(linGain, field.dLinear) + dot(angGain, field.dAngular);
                int ancestor = joint;
                while (ancestor > inputJoint)
                    ancestor = T_JA(ancestor);
                if (ancestor == inputJoint) {
                    int rootBody = T_JC(T_AJS(art));
                    speedReach += dot(linGain, steel_screw_linear(axes, d, atCenter - centers[rootBody].xyz))
                                  + dot(angGain, float3(axes[2 * d + 1]));
                }
            }
            dn = cross(ends[base].rotation, n);
            for (int side = 0; side < 2; ++side)
                witness[side] = ends[base].point + cross(ends[base].rotation, core[side] - at[base]);
            for (int col = 0; col < 7; ++col) {
                float change = col < 3 ? relative[col] : (col < 6 ? spin[col - 3] : reach);
                dn += change * portal->column[col].normal.xyz;
                witness[0] += change * portal->column[col].witnessA.xyz;
                witness[1] += change * portal->column[col].witnessB.xyz;
            }
        } else if (kind == CONTACT_SPHERES) {
            float distance = dot(core[0] - core[1], n);
            float3 relative = witness[0] - witness[1];
            if (distance > 0)
                dn = (relative - n * dot(n, relative)) / distance;
        } else if (kind > CONTACT_MATERIAL) {
            int support =
                kind == CONTACT_PLANE_A ? 0 : (kind == CONTACT_PLANE_B ? 1 : int((feature & CONTACT_BOX_IS_B) != 0));
            int other = 1 - support;
            float3 omega = ends[support].rotation;
            // Express the relative velocity in the moving support frame before
            // projecting onto the active face, line or vertex.
            float3 relative = witness[other] - witness[support] - cross(omega, core[other] - core[support]);
            float3 slide = relative - n * dot(n, relative);
            dn = cross(omega, n);
            if (kind == CONTACT_BOX_EDGE || kind == CONTACT_BOX_VERTEX) {
                float3 e = float3(site.rowA.w, site.rowB.w, site.normal.w);
                slide = e * dot(e, relative); // zero for a vertex
                float signedDistance = dot(core[other] - core[support], n);
                if (abs(signedDistance) > 1e-9f) {
                    float3 radial = relative - slide;
                    dn += (radial - n * dot(n, radial)) / signedDistance;
                }
            }
            witness[support] += slide;
        }
        witness[0] -= surface[0].w * dn;
        witness[1] += surface[1].w * dn;
        if (hasAnchors && !axis && anchorRows[r] >= 0 && any(anchors[anchorRows[r]].footprint.anchors >= 0)) {
            const SteelFootprintBars bars =
                steel_footprint_member_bar(anchors, anchorRows[r], locationBars + seed * P.worldCount * MAX_ROWS);
            float3 separation = site.a.xyz - site.b.xyz;
            float3 normalBar = bars.normal + bars.gap * separation;
            float3 barA = .5f * bars.center + bars.gap * n, barB = .5f * bars.center - bars.gap * n;
            total += dot(barA, witness[0]) + dot(barB, witness[1]) + dot(normalBar, dn);
            if (isPortal && speedReach != 0) {
                const auto range = portal->column[6];
                totalSpeed += speedReach * (dot(barA, range.witnessA.xyz) + dot(barB, range.witnessB.xyz)
                              + dot(normalBar - surface[0].w * barA + surface[1].w * barB, range.normal.xyz));
            }
        }
        if (axis && warmFlags.x) {
            float3 normalBar = impulses[row] * warm[r].frame.normal.xyz;
            float3 angularBar = impulses[row] * warm[r].frame.angular.xyz;
            if (warmFlags.y) {
                normalBar += priorFrame[2 * r].xyz;
                angularBar += priorFrame[2 * r + 1].xyz;
            }
            total += dot(normalBar, dn);
            if (hasAnchors && anchorRows[r] >= 0) {
                int side = anchors[anchorRows[r]].selection.y ? 1 : 0;
                total += dot(angularBar, ends[side].rotation);
            }
            if (isPortal)
                totalSpeed += speedReach * dot(normalBar, portal->column[6].normal.xyz);
        }
        if (hasAnchors && anchorRows[r] >= 0 && (axis || hasStored) && (anchors[anchorRows[r]].selection.x || hasStored)
            && (axis || steel_material_row(axis, anchors[anchorRows[r]]))) {
            const device SteelAnchorInput& anchor = anchors[anchorRows[r]];
            float3 rotation[2] = {ends[0].rotation, ends[1].rotation};
            float3 translation[2] = {};
            for (int side = 0; side < 2; ++side) {
                int body = site.bodies[side];
                if (body >= 0)
                    translation[side] = ends[side].point + cross(rotation[side], poses[body].p.xyz - at[side]);
            }
            float3 dLocation = .5f * (witness[0] + witness[1]);
            float gain = axis ? steel_anchor_target_bar(P, targets[row]) : 0;
            bool hasHistory = hasStored && steel_material_row(axis, anchor);
            float3 storedError = 0;
            if (hasHistory) {
                const device SteelAnchorAdjoint& h = stored[row];
                float sign = anchor.selection.y ? -1.f : 1.f;
                total += dot(h.field[anchorLocation].xyz, dLocation) + sign * dot(h.field[anchorNormal].xyz, dn);
                for (int side = 0; side < 2; ++side) {
                    int c = anchor.selection.y ? 1 - side : side;
                    total += dot(h.field[anchorPositionA + 2 * c].xyz, translation[side])
                             + dot(h.field[anchorRotationA + 2 * c].xyz, rotation[side]);
                }
                storedError = h.field[anchorError].xyz;
            }
            if (anchor.selection.x)
                total += steel_anchor_bias_tangent(anchor, poses, max(axis, 1), n, dn, dLocation, rotation, translation,
                                                   storedError, gain);
            if (isPortal && speedReach != 0) {
                float3 dz = portal->column[6].normal.xyz;
                float3 location = .5f
                                  * (portal->column[6].witnessA.xyz + portal->column[6].witnessB.xyz
                                     + (surface[1].w - surface[0].w) * dz);
                float3 zero[2] = {};
                if (anchor.selection.x)
                    totalSpeed += speedReach
                                  * steel_anchor_bias_tangent(anchor, poses, max(axis, 1), n, dz, location, zero, zero,
                                                              storedError, gain);
                if (hasHistory)
                    totalSpeed +=
                        speedReach
                        * (dot(stored[row].field[anchorLocation].xyz, location)
                           + (anchor.selection.y ? -1.f : 1.f) * dot(stored[row].field[anchorNormal].xyz, dz));
            }
        }
        total += steel_contact_row_differential(P, site, kind > 0 || isPortal || (axis && P.newtonFriction == 2), ends, witness, dn, targets[row].x);
        if (isPortal && speedReach != 0) {
            float3 rangeNormal = portal->column[6].normal.xyz;
            float3 rangePoints[2] = {portal->column[6].witnessA.xyz - surface[0].w * rangeNormal,
                                     portal->column[6].witnessB.xyz + surface[1].w * rangeNormal};
            for (int side = 0; side < 2; ++side) {
                ends[side].dLinear = 0;
                ends[side].point = 0;
            }
            totalSpeed +=
                speedReach
                * steel_contact_row_differential(P, site, true, ends, rangePoints, rangeNormal, targets[row].x);
        }
    }
    pose[i] += total;
    velocityBar[i] += totalSpeed;
}
