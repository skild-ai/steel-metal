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
                                      device uint* materialError [[buffer(30)]],
                                      uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount) return;
    const int externalShapeCount = externalLayout.x;
    externalRadii += w * uint(externalLayout.y);
    const int m = rowCount[w];
    if (m != rowCount[P.worldCount + w]) return; // incomplete contact groups
    const int base = w * MAX_ROWS;
    const bool patched = P.newtonFriction == 2;
    device TorsionWitness* contact = workspace + base;
    for (int n = 0; n < m; ++n) {
        const int row = base + n;
        contact[n].representative = -1;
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
            if (contact[r].representative != r) continue;
            if (patched) {
                if (contact[r].owner != owner) continue;
            } else {
                if (any(contact[r].shapes != shapes)) continue;
                bool coplanar = true;
                for (int j = r; j >= 0; j = contact[j].next) {
                    if (dot(normal, contact[j].normalGap.xyz) < 0.999f
                        || abs(dot(normal, point - contact[j].pointRadius.xyz)) > 1.0e-5f) {
                        coplanar = false;
                        break;
                    }
                }
                if (!coplanar) continue;
            }
            rep = r;
            break;
        }
        contact[n].shapes = shapes;
        contact[n].normalGap = float4(normal, phi[row]);
        contact[n].pointRadius = float4(point, radius);
        contact[n].representative = rep;
        contact[n].owner = owner;
        contact[n].next = -1;
        if (rep == n) {
            contact[n].lead = -1;
            contact[n].anchor = -1;
        } else {
            contact[contact[rep].tail].next = n;
        }
        contact[rep].tail = n;
        if (touching && contact[rep].lead < 0) contact[rep].lead = n;
        if (anchor && contact[rep].anchor < 0) contact[rep].anchor = n;
    }
    int count = m, requested = m;
    for (int r = 0; r < m; ++r) {
        if (contact[r].representative != r || contact[r].anchor < 0 || contact[r].lead < 0) continue;
        const int lead = contact[r].lead;
        const float coefficient = mu[base + contact[r].anchor]; // undivided surface coefficient
        if (coefficient <= 0) continue;
        float radius = 0;
        bool unmarked = false;
        for (int n = r; n >= 0; n = contact[n].next) {
            unmarked |= contact[n].pointRadius.w <= 0;
            radius = max(radius, contact[n].pointRadius.w);
        }
        if (radius <= 0) continue;
        if (unmarked) { materialError[w] = 1; continue; }
        ++requested;
#if !STEEL_FAMILY_CAPACITY
        if (count >= MAX_ROWS) continue;
#endif
        const int gi = base + count, index = meta[(base + lead) * 8 + 6], pair = index / SLOTS_PER_PAIR;
        int bodies[2] = {pairA[pair], pairB[pair]};
#if STEEL_FAMILY_CAPACITY
        int a = bodies[0], b = bodies[1];
        const int ja = a >= 0 ? bodyJoint[a] : -1, jb = b >= 0 ? bodyJoint[b] : -1;
        bool propagated = P.propagation && (ja < 0 || jb < 0 || jointArt[ja] != jointArt[jb] || P.propagationSameArticulationRows);
        uint f = propagated ? 2u : 0u, cap = propagated ? STEEL_PROP_CAP : STEEL_DENSE_CAP;
        device atomic_uint* tally = accounting + 2 * P.worldCount + 17u + 9u * w + 3u * f;
        uint used = atomic_load_explicit(tally, memory_order_relaxed);
        uint raw = 1u + atomic_fetch_add_explicit(tally + 1, 1u, memory_order_relaxed);
#if STEEL_CAP_WATERMARK
        device atomic_uint* marks = accounting + 2 * P.worldCount + 1u + 5u * f;
        atomic_fetch_max_explicit(marks + 1, raw, memory_order_relaxed);
        if (raw > cap) atomic_fetch_max_explicit(marks + 3, raw - cap, memory_order_relaxed);
        if (raw == cap + 1u) atomic_fetch_add_explicit(marks + 4, 1u, memory_order_relaxed);
#endif
        if (used >= cap) {
            atomic_fetch_or_explicit(accounting + w, 1u << f, memory_order_relaxed);
#if STEEL_CAP_WATERMARK
            uint dropped = 1u + atomic_fetch_add_explicit(tally + 2, 1u, memory_order_relaxed);
            atomic_fetch_max_explicit(marks + 2, dropped, memory_order_relaxed);
#endif
            continue;
        }
        atomic_store_explicit(tally, used + 1u, memory_order_relaxed);
#if STEEL_CAP_WATERMARK
        atomic_fetch_max_explicit(marks, used + 1u, memory_order_relaxed);
#endif
#endif
        const device StagedContact& sc = staged[pair].contacts[index % SLOTS_PER_PAIR];
        float3 points[2] = {sc.pointA.xyz, sc.pointB.xyz};
        float3 axis = contact[lead].normalGap.xyz;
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
        for (int n = r; n >= 0; n = contact[n].next) meta[(base + n) * 8 + 6] = contact[n].next;
        ++count;
    }
    rowCount[w] = count;
#if STEEL_FAMILY_CAPACITY
    rowCount[P.worldCount + w] = count;
#else
    rowCount[P.worldCount + w] = requested;
#endif
}
