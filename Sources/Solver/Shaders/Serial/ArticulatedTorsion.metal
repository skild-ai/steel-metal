// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// One thread owns a world's ordered contacts. Point friction groups touching witnesses
// of one shape pair by coplanarity. Anchor friction reuses its exact load region.
struct TorsionWitness {
    float4 pointRadius;
    float4 normalGap;
    int2 shapes;
    int owner;
    int representative;
    int tail;
    int next;
    int lead;
    int anchor;
};

inline device TorsionWitness& torsion_witness(device TorsionWitness* workspace, uint w, int n, uint worlds) {
    return workspace[steel_row_slot(w, uint(n), worlds)];
}

kernel void steel_articulated_torsion(constant Params& P [[buffer(0)]],
                                      const device StagedPair* staged [[buffer(1)]],
                                      const device int* pairA [[buffer(2)]],
                                      const device int* pairB [[buffer(3)]],
                                      const device int* sourcePair [[buffer(4)]],
                                      const device RigidContactRecordGPU* records [[buffer(5)]],
                                      const device float* builtInRadii [[buffer(6)]],
                                      const device float* externalRadii [[buffer(7)]],
                                      constant int2& externalLayout [[buffer(8)]],
                                      const device float4* bodyAngular [[buffer(9)]],
                                      device TorsionWitness* workspace [[buffer(10)]],
                                      device int* rowCount [[buffer(11)]],
                                      device int* rowType [[buffer(12)]],
                                      device int* rowParent [[buffer(13)]],
                                      device int* meta [[buffer(14)]],
                                      device float* rowJ [[buffer(15)]],
                                      device float* phi [[buffer(16)]],
                                      device float* mu [[buffer(17)]],
                                      device float* rest [[buffer(18)]],
                                      device float* targets [[buffer(19)]],
                                      device int2* rowBodies [[buffer(20)]],
                                      const device int* bodyJoint [[buffer(21)]],
                                      const device int* jointArt [[buffer(22)]],
                                      const device int* jointStart [[buffer(23)]],
                                      const device int* ancestor [[buffer(24)]],
                                      const device int* artStart [[buffer(25)]],
                                      const device int* artWidth [[buffer(26)]],
                                      const device float4* origin [[buffer(27)]],
                                      const device float* motion [[buffer(28)]],
#if STEEL_FAMILY_CAPACITY
                                      device atomic_uint* accounting [[buffer(29)]],
#endif
                                      uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount) return;
    const int externalShapeCount = externalLayout.x;
    externalRadii += w * uint(externalLayout.y);
    const int m = rowCount[w];
    if (m != rowCount[P.worldCount + w]) return; // incomplete contact groups
    const int base = w * MAX_ROWS;
    const bool patched = P.useFrictionPatches != 0;
    const uint worlds = P.worldCount;
    for (int n = 0; n < m; ++n) {
        const int row = base + n;
        torsion_witness(workspace, w, n, worlds).representative = -1;
        if (rowType[row] != ROW_CONTACT) continue;
        const int index = meta[row * 8 + 6], pair = index / SLOTS_PER_PAIR;
        const int a = pairA[pair], b = pairB[pair];
        if (steel_free_rigid_or_static(a, bodyAngular) && steel_free_rigid_or_static(b, bodyAngular)) continue;
        const device StagedContact& sc = staged[pair].contacts[index % SLOTS_PER_PAIR];
        int2 shapes;
        float radius;
        if (externalShapeCount >= 0) {
            shapes = records[sourcePair[pair] * SLOTS_PER_PAIR + index % SLOTS_PER_PAIR].metadata.xy;
            if (any(shapes < 0) || any(shapes >= externalShapeCount)) continue;
            radius = max(externalRadii[shapes.x], externalRadii[shapes.y]);
        } else {
            shapes = int2(a, b);
            int sideA = a >= 0 ? a : int(P.bodyCount) - 1 - a;
            int sideB = b >= 0 ? b : int(P.bodyCount) - 1 - b;
            radius = max(builtInRadii[sideA], builtInRadii[sideB]);
        }
        const bool anchor = n + 2 < m && rowType[row + 1] == ROW_FRICTION && rowParent[row + 1] == n
                            && rowType[row + 2] == ROW_FRICTION && rowParent[row + 2] == n;
        const bool touching = phi[row] <= 1.0e-5f;
        if (!patched && (!anchor || !touching || radius <= 0)) continue;
        const int owner = meta[row * 8 + 5];
        float3 normal = -sc.normal.xyz, point = contact_midpoint(sc.pointA.xyz, sc.pointB.xyz);
        int rep = n;
        for (int r = 0; r < n; ++r) {
            const device TorsionWitness& wr = torsion_witness(workspace, w, r, worlds);
            if (wr.representative != r) continue;
            if (patched) {
                if (wr.owner != owner) continue;
            } else {
                if (any(wr.shapes != shapes)) continue;
                bool coplanar = true;
                for (int j = r; j >= 0; j = torsion_witness(workspace, w, j, worlds).next) {
                    const device TorsionWitness& wj = torsion_witness(workspace, w, j, worlds);
                    if (dot(normal, wj.normalGap.xyz) < 0.999f
                        || abs(dot(normal, point - wj.pointRadius.xyz)) > 1.0e-5f) {
                        coplanar = false;
                        break;
                    }
                }
                if (!coplanar) continue;
            }
            rep = r;
            break;
        }
        device TorsionWitness& wn = torsion_witness(workspace, w, n, worlds);
        wn.shapes = shapes;
        wn.normalGap = float4(normal, phi[row]);
        wn.pointRadius = float4(point, radius);
        wn.representative = rep;
        wn.owner = owner;
        wn.next = -1;
        device TorsionWitness& wrep = torsion_witness(workspace, w, rep, worlds);
        if (rep == n) {
            wn.lead = -1;
            wn.anchor = -1;
        } else {
            torsion_witness(workspace, w, wrep.tail, worlds).next = n;
        }
        wrep.tail = n;
        if (touching && wrep.lead < 0) wrep.lead = n;
        if (anchor && wrep.anchor < 0) wrep.anchor = n;
    }
    int count = m, requested = m;
    for (int r = 0; r < m; ++r) {
        const device TorsionWitness& wr = torsion_witness(workspace, w, r, worlds);
        if (wr.representative != r || wr.anchor < 0 || wr.lead < 0) continue;
        const int lead = wr.lead;
        const float coefficient = mu[base + wr.anchor]; // undivided surface coefficient
        if (coefficient <= 0) continue;
        float radius = 0;
        for (int n = r; n >= 0; n = torsion_witness(workspace, w, n, worlds).next) {
            radius = max(radius, torsion_witness(workspace, w, n, worlds).pointRadius.w);
        }
        if (radius <= 0) continue;
        ++requested;
#if !STEEL_FAMILY_CAPACITY
        if (count >= int(P.mappedMaxRows)) continue;
#endif
        const int gi = base + count, index = meta[(base + lead) * 8 + 6], pair = index / SLOTS_PER_PAIR;
        int bodies[2] = {pairA[pair], pairB[pair]};
#if STEEL_FAMILY_CAPACITY
        int a = bodies[0], b = bodies[1];
        const int ja = a >= 0 ? bodyJoint[a] : -1, jb = b >= 0 ? bodyJoint[b] : -1;
        bool propagated = P.propagation && (ja < 0 || jb < 0 || jointArt[ja] != jointArt[jb]);
        uint f = propagated ? 2u : 0u, cap = propagated ? STEEL_PROP_CAP : STEEL_DENSE_CAP;
        device atomic_uint* tally = accounting + P.worldCount + 1u + 3u * w + f;
        uint used = atomic_load_explicit(tally, memory_order_relaxed);
        if (used >= cap) {
            atomic_fetch_or_explicit(accounting + w, 1u << f, memory_order_relaxed);
            continue;
        }
        atomic_store_explicit(tally, used + 1u, memory_order_relaxed);
#endif
        const device StagedContact& sc = staged[pair].contacts[index % SLOTS_PER_PAIR];
        float3 points[2] = {sc.pointA.xyz, sc.pointB.xyz};
        float3 axis = torsion_witness(workspace, w, lead, worlds).normalGap.xyz;
        steel_contact_row(P, w, count, bodies, points, axis, bodyJoint, jointArt, jointStart, ancestor,
                          artStart, artWidth, origin, motion, meta, rowJ, phi, mu, rest, targets, rowParent, rowBodies, true);
        rowType[gi] = ROW_TORSION;
        rowParent[gi] = lead;
        mu[gi] = coefficient;
        meta[gi * 8 + 4] = -1; // torsion has no impulse history
        meta[gi * 8 + 5] = as_type<int>(radius);
        meta[gi * 8 + 6] = r;
#if STEEL_HAS_KINEMATIC_ROTATION
        targets[gi] = dot(axis, staged[pair].motionB.angular.xyz - staged[pair].motionA.angular.xyz);
#endif
        for (int n = r; n >= 0; n = torsion_witness(workspace, w, n, worlds).next) {
            meta[(base + n) * 8 + 6] = torsion_witness(workspace, w, n, worlds).next;
        }
        ++count;
    }
    rowCount[w] = count;
#if STEEL_FAMILY_CAPACITY
    rowCount[P.worldCount + w] = count;
#else
    rowCount[P.worldCount + w] = requested;
    if (P.mappedMaxRows < MAX_ROWS && requested > int(P.mappedMaxRows)) {
        atomic_fetch_max_explicit((device atomic_int*)(rowCount + 4 * P.worldCount), requested, memory_order_relaxed);
    }
#endif
}
