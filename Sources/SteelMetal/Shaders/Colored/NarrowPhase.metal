// Reads colored solver buffers and exports raw contacts from SteelCollision.
constant uint geometry_plane = 1u;
constant uint geometry_sphere = 3u;
constant uint geometry_capsule = 4u;
constant uint geometry_ellipsoid = 5u;
constant uint geometry_cylinder = 6u;
constant uint geometry_box = 7u;
constant uint geometry_cone = 9u;
constant uint geometry_mesh_sdf = 11u;
// Marks a queued manifold job whose hull is large enough for the SIMD-group pass.
constant uint LARGE_HULL_JOB = 0x80000000u;
#ifndef HAS_LARGE_HULLS
#define HAS_LARGE_HULLS 0
#endif
#ifndef WIDE_MANIFOLDS
#define WIDE_MANIFOLDS 0
#endif

// Adaptive detection only runs again if a body leaves its predicted path.
inline float mesh_detection_interval(float dt, float frameDt, float detectionSlack, uint substep) {
    return detectionSlack < 0.f ? dt : max(dt, frameDt - float(substep) * dt);
}

struct ColoredNarrowPhase {
    device const float4* scene_f;
    device const uint* scene_u;
    device const float4* poses;
    device const float4* twists;
    constant StepParams& params;
    device const uint2* pairs;
    device atomic_uint* counters;
    device float4* raw;
    bool accepts_pick;
#if MESH_SDF_PASS
    device const float* articulation;
#endif

    float4 shape_field(uint shape, uint k) const { return scene_f[SF_SHAPE + shape * 7u + k]; }
    uint2 pair_shapes(uint pair) const { return pairs[pair]; }
    uint order_key(uint shape) const { return uint(shape_field(shape, 6u).x); }
    bool is_mesh(uint shape) const { return order_key(shape) == geometry_mesh_sdf; }
    float surface_margin(uint a, uint b) const { return shape_field(a, 1u).w + shape_field(b, 1u).w; }
    float pair_gap(uint a, uint b) const { return min(shape_field(a, 0u).w + shape_field(b, 0u).w, params.contact_gap); }
    float detection_interval(uint a, uint b) const {
        return is_mesh(a) || is_mesh(b)
            ? mesh_detection_interval(params.dt, params.frame_dt, params.detection_slack, params.substep)
            : params.frame_dt;
    }

    float3 hull_centre(uint hull) const { return scene_f[SF_HAABB + hull * 2u].xyz; }
    float3 hull_half(uint hull) const { return scene_f[SF_HAABB + hull * 2u + 1u].xyz; }
    device const float4* sdf_hull_vertices() const { return scene_f + SF_VERTS; }
    // The velocity of the point of a body that is at world position p.
    float3 point_velocity(int body, float3 p) const {
        if (body < 0) {
            return float3(0);
        }
        return twists[uint(body) * 2u].xyz
               + cross(twists[uint(body) * 2u + 1u].xyz, p - poses[P_BODY + uint(body) * 2u].xyz);
    }

    // Append one contact of shapes a and b: point p, normal n from a to b, distance phi.
    void emit(uint sa, uint sb, float3 p, float3 n, float phi, uint key) const {
        const int ba = int(shape_field(sa, 0u).x);
        const int bb = int(shape_field(sb, 0u).x);
        const Bodies bodies{scene_f};
        const float ma_surface = shape_field(sa, 1u).w, mb_surface = shape_field(sb, 1u).w;
        phi -= ma_surface + mb_surface;
        p += (0.5f * (ma_surface - mb_surface)) * n;
        // A candidate (ContactRefresh.metal): within the shapes' gaps, or closing fast enough at
        // the contact point to get there before the next detection. Half a frame of free fall
        // covers a pair that starts closing from rest.
        const float gap = pair_gap(sa, sb);
        const float interval = detection_interval(sa, sb);
        const float closing = dot(n, point_velocity(ba, p) - point_velocity(bb, p));
#if HAS_PREDICT_CONTACTS
        const float predictedGap = max(gap, min(F_PREDICT_CAP, max(0.f, closing) * interval));
        const float candidateGap = is_mesh(sa) || is_mesh(sb) ? predictedGap : min(params.contact_gap, predictedGap);
        if (phi > candidateGap) return;
        const float impact = phi > gap ? max(0.f, interval - phi / closing) : -1.f;
#else
        const float reach = max(closing, 0.0f) * interval
                            + 0.5f * max(length(world_gravity(params, poses, scene_f, ba)), length(world_gravity(params, poses, scene_f, bb))) * interval * interval;
        if (phi > gap + reach) {
            return;
        }
        const float candidateGap = gap, impact = 0;
#endif
#if GLOBAL_CONTACT_WORLDS
        const uint domain_a = scene_u[SU_CONTACT_WORLD + sa], domain_b = scene_u[SU_CONTACT_WORLD + sb];
        const uint low = min(domain_a >> 1, domain_b >> 1), high = max(domain_a >> 1, domain_b >> 1);
        const bool responds = (domain_a != 0u && !bodies.is_fixed(ba)) || (domain_b != 0u && !bodies.is_fixed(bb));
        if (low == 1u && high > 2u && responds) {
            if (phi <= params.contact_gap) {
                store(&counters[16u + high - 2u], 1u);
                store(&counters[16u + GLOBAL_CONTACT_WORLDS], 1u);
            }
            return;
        }
#endif
        // Pair materials by Steel's friction_combine (mu, torsional, rolling) and restitution_combine.
        const float4 ma = shape_field(sa, 4u), mb = shape_field(sb, 4u);
        const float mu = steel_combine(shape_field(sa, 0u).z, shape_field(sb, 0u).z, FRICTION_COMBINE);
        // Angular coefficients: articulated contacts combine them when the scene enables torsional
        // and rolling friction; free-body contacts take the larger of the shapes' condim >= 4 (spin)
        // and 6 (rolling) values.
        const bool articulated = (ba >= 0 && bodies.kind(ba) >= 2u) || (bb >= 0 && bodies.kind(bb) >= 2u);
        float torsional = 0, rolling = 0;
        if (articulated) {
            if (ANG_ART == 1u) {
                torsional = steel_combine(ma.y, mb.y, FRICTION_COMBINE);
                rolling = steel_combine(ma.z, mb.z, FRICTION_COMBINE);
            }
        } else {
            torsional = max(ma.w >= 4.0f ? ma.y : 0.0f, mb.w >= 4.0f ? mb.y : 0.0f);
            rolling = max(ma.w >= 6.0f ? ma.z : 0.0f, mb.w >= 6.0f ? mb.z : 0.0f);
            if (F_FR_MUT >= 0.0f) {
                torsional = F_FR_MUT;
            }
            if (F_FR_MUR >= 0.0f) {
                rolling = F_FR_MUR;
            }
        }
        // Contact torsion radius (articulated contacts only): the larger of the two shapes'.
        const float torsion_radius = articulated ? max(shape_field(sa, 3u).w, shape_field(sb, 3u).w) : 0.0f;
        const float3 material =
            float3(steel_combine(clamp(ma.x, 0.0f, 1.0f), clamp(mb.x, 0.0f, 1.0f), RESTITUTION_COMBINE), torsional, rolling);
        int a = ba, b = bb;
        float3 normal = n;
        float2 shape_mu = float2(shape_field(sa, 0u).z, shape_field(sb, 0u).z);
        if (a > b) {
            a = bb;
            b = ba;
            normal = -n;
            shape_mu = shape_mu.yx;
        }
        const uint k = fetch_add(&counters[1], 1u);
        if (k >= MAXC) {
            return;
        }
        raw[MAXC * 5u + k] = float4(shape_mu, candidateGap, impact);
        raw[k * 5u] = float4(p, phi);
        raw[k * 5u + 1u] = float4(normal, mu);
        raw[k * 5u + 2u] = as_type<float4>(ManifoldContactIDs::make(a, b, sa, sb, key).words);
        raw[k * 5u + 3u] = float4(material, torsion_radius);
        // Contact compliance: the shapes' stiffnesses in series, dampings summed.
        const float ka = shape_field(sa, 5u).x, kb = shape_field(sb, 5u).x;
        const float kc = (ka > 0 && kb > 0) ? ka * kb / (ka + kb) : 0.0f;
        // Reduction groups of the two shapes (body-pair contact reduction).
        float ga = shape_field(sa, 5u).z, gb = shape_field(sb, 5u).z;
        if (ba > bb) {
            const float t = ga;
            ga = gb;
            gb = t;
        }
        raw[k * 5u + 4u] = float4(kc, shape_field(sa, 5u).y + shape_field(sb, 5u).y, ga, gb);
    }

    float candidate_threshold(uint sa, uint sb) const {
        // The detection margin: the shapes' gaps, plus the most the pair can close before the next
        // detection (each shape's reach, the bodies' relative travel, half a frame of free fall).
        // This bounds which pairs are examined; `emit` then keeps the contacts that can close.
        const int body_a = int(shape_field(sa, 0u).x), body_b = int(shape_field(sb, 0u).x);
        const float3 va = body_a >= 0 ? twists[uint(body_a) * 2u].xyz : float3(0);
        const float3 vb = body_b >= 0 ? twists[uint(body_b) * 2u].xyz : float3(0);
        const float gap = shape_field(sa, 0u).w + shape_field(sb, 0u).w;
        const float surface = shape_field(sa, 1u).w + shape_field(sb, 1u).w;
        const float gravity = max(length(world_gravity(params, poses, scene_f, body_a)),
                                  length(world_gravity(params, poses, scene_f, body_b)));
        const bool meshPair = is_mesh(sa) || is_mesh(sb);
        const float interval = detection_interval(sa, sb);
        const float closing = poses[P_SHAPE + sa * 2u].w + poses[P_SHAPE + sb * 2u].w
                            + (length(vb - va) + 0.5f * gravity * interval) * interval;
        return (meshPair ? min(gap, params.contact_gap) + closing : min(gap + closing, params.contact_gap)) + surface;
    }

    NPCShape shape_at(uint shape) const {
        const float4 g = shape_field(shape, 6u);
        uint kind = SHAPE_HULL;
        float3 size = g.yzw;
        const uint hull = uint(shape_field(shape, 0u).y);
        float reach = 0.0f;
        switch (uint(g.x)) {
            case geometry_plane: kind = SHAPE_PLANE; break;
            case geometry_box: kind = SHAPE_BOX; size *= 2.0f; break;
            case geometry_sphere: kind = SHAPE_SPHERE; size = float3(2.0f * g.y); break;
            case geometry_capsule: kind = SHAPE_CAPSULE; size = float3(2.0f * g.z, g.y, g.y); break;
            case geometry_cylinder: kind = SHAPE_CYLINDER; break;
            case geometry_cone: kind = SHAPE_CONE; break;
            case geometry_ellipsoid: kind = SHAPE_ELLIPSOID; break;
            case geometry_mesh_sdf: kind = SHAPE_MESH_SDF; break;
        }
        if (kind != SHAPE_PLANE) reach = length(abs(hull_centre(hull)) + hull_half(hull));
        return NPCShape{shape, kind, poses[P_SHAPE + shape * 2u].xyz,
                        poses[P_SHAPE + shape * 2u + 1u], float4(size, reach)};
    }

#if MESH_SDF_PASS
    uint2 sdf_hull_range(uint shape, uint kind) const {
        if (kind != SHAPE_HULL) return uint2(0);
        const uint hull = uint(shape_field(shape, 0u).y);
        return uint2(scene_u[SU_HULL + 2u * hull], scene_u[SU_HULL + 2u * hull + 1u]);
    }

    MeshSDFMotion sdf_motion(thread const MeshSDFPair& query, uint sa, uint sb) const {
        MeshSDFMotion motion = {};
        const float interval = detection_interval(sa, sb);
        if (query.a.kind == SHAPE_MESH_SDF && query.b.kind == SHAPE_MESH_SDF) {
            const Bodies bodies{scene_f};
            for (uint j = 0; j < 2; ++j) {
                const int body = int(shape_field(j ? sb : sa, 0u).x);
                const float3 center = j ? query.b.center : query.a.center;
                if (body >= 0 && bodies.kind(body) == body_free) {
                    const Twist v = free_body_velocity(uint(body), twists, poses, bodies, params, articulation, accepts_pick);
                    motion.spin[j] = interval * v.angular;
                    motion.shift[j] = interval * v.linear + cross(motion.spin[j], center - poses[P_BODY + 2u * uint(body)].xyz);
                } else {
                    motion.shift[j] = interval * point_velocity(body, center);
                    motion.spin[j] = body < 0 ? float3(0) : interval * twists[2u * uint(body) + 1u].xyz;
                }
            }
        }
        return motion;
    }

#endif

#if !MESH_SDF_PASS
    NPCShape ordinary_shape(uint shape, device const float4* hullCenters) const {
        NPCShape result = shape_at(shape);
        if (result.kind == SHAPE_HULL) {
            const uint hull = uint(shape_field(shape, 0u).y);
            const float4 center = hullCenters[shape];
            result.center += q_rotate(result.rotation, center.xyz);
            result.dimensions = float4(2.f * hull_half(hull), center.w);
        }
        return result;
    }

    void collide_ordinary(uint2 shapes, device const float4* hullCenters,
                          thread const NPCollisionHullTables& hulls, bool writes = true) const {
        const NPCShape a = ordinary_shape(shapes.x, hullCenters), b = ordinary_shape(shapes.y, hullCenters);
        const int ba = int(shape_field(shapes.x, 0u).x), bb = int(shape_field(shapes.y, 0u).x);
        NPPair pair = {};
        pair.ia = a.collider; pair.ib = b.collider;
        pair.stA = a.kind; pair.stB = b.kind;
        pair.centerA = a.center; pair.centerB = b.center;
        pair.qA = a.rotation; pair.qB = b.rotation;
        pair.shapeA = a.dimensions; pair.shapeB = b.dimensions;
        pair.vA = point_velocity(ba, a.center);
        pair.vB = point_velocity(bb, b.center);
        pair.relVel = pair.vB - pair.vA;
        pair.omegaA = ba < 0 ? float3(0) : twists[2u * uint(ba) + 1u].xyz;
        pair.omegaB = bb < 0 ? float3(0) : twists[2u * uint(bb) + 1u].xyz;
        pair.A = npOrientedBox(a.center, a.rotation, a.dimensions.xyz);
        pair.B = npOrientedBox(b.center, b.rotation, b.dimensions.xyz);
        // The packed broad phase supplies an upper bound over this detection interval.
        // Per-witness reach and surface offsets are applied by the raw contact adapter.
        CollisionParams query = {};
        query.collisionMargin = candidate_threshold(shapes.x, shapes.y);
        query.queryMargin = query.collisionMargin;
        NPPairContacts found = {};
        if (!npQueryOrdinaryPair<HAS_CURVED != 0>(pair, query, hulls, nullptr, nullptr, found)) {
#if HAS_CURVED
            store(&counters[CURVED_QUERY_STATUS], 1u);
#endif
            return;
        }
        if (!writes) return;
        const uint seed = hash(shapes.x * 7919u + shapes.y * 104729u);
        const float3 normal = -found.normalBA;
        for (int i = 0; i < found.count; ++i) {
            const NPContact row = found.contacts[i];
            emit(shapes.x, shapes.y, .5f * (row.xA + row.xB), normal,
                 dot(normal, row.xB - row.xA), hash(seed ^ row.feature));
        }
    }

#endif
};

kernel void narrow_phase(device const float4* scene_f [[buffer(0)]],
                         device const uint* scene_u [[buffer(1)]],
                         device const float4* poses [[buffer(2)]],
                         device const float4* twists [[buffer(3)]],
                         device atomic_uint* counters [[buffer(4)]],
                         device const uint2* pairs [[buffer(5)]],
                         device float4* raw [[buffer(6)]],
                         constant StepParams& params [[buffer(15)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
#if !MESH_SDF_PASS || MESH_WORK_PASS
                         uint3 groups [[threadgroups_per_grid]],
#endif
#if PACK_MANIFOLDS && !MESH_SDF_PASS
                         device uint2* jobs [[buffer(19)]],
#endif
#if !MESH_SDF_PASS
                         uint3 threads [[threads_per_threadgroup]],
#endif
#if MESH_SDF_PASS
                         uint width [[threads_per_simdgroup]],
                         device const float* art [[buffer(10)]],
                         device const MeshSDFCollider* fields [[buffer(21)]],
                         device const float* distances [[buffer(22)]],
                         device const float4* samples [[buffer(23)]],
                         device uint4* meshOffsets [[buffer(24)]],
                         device uint* meshJobs [[buffer(25)]],
                         device MeshSDFCachedWitness* meshScratch [[buffer(26)]],
#elif NP_HAS_HULLS
                         device const float4* hullCenters [[buffer(21)]],
                         device const uint2* hullRanges [[buffer(22)]],
                         device const float4* hullVertices [[buffer(23)]],
                         device const uint* hullAssets [[buffer(24)]],
                         device const ConvexHullGPU* hullHeaders [[buffer(25)]],
                         device const ConvexFaceGPU* hullFaces [[buffer(26)]],
                         device const uint* hullCorners [[buffer(27)]],
                         device const ConvexEdgeGPU* hullEdges [[buffer(28)]],
#endif
                         constant ulong* planeStrides [[buffer(20)]]) {
    const ColoredNarrowPhase adapter{
        batch_const_plane(scene_f, planeStrides[0], group.z),
        batch_const_plane(scene_u, planeStrides[1], group.z),
        batch_const_plane(poses, planeStrides[2], group.z),
        batch_const_plane(twists, planeStrides[3], group.z), params,
        batch_const_plane(pairs, planeStrides[5], group.z),
        batch_plane(counters, planeStrides[4], group.z),
        batch_plane(raw, planeStrides[6], group.z), group.z == 0u
#if MESH_SDF_PASS
        , batch_const_plane(art, planeStrides[10], group.z)
#endif
    };
    const uint pairCount = min(load(&adapter.counters[0]), uint(MAXP));
#if MESH_SDF_PASS
    threadgroup atomic_uint edgeBins[meshEdgeSlots];
    meshOffsets = batch_plane(meshOffsets, planeStrides[24], group.z);
    meshJobs = batch_plane(meshJobs, planeStrides[25], group.z);
    meshScratch = batch_plane(meshScratch, planeStrides[26], group.z);
    const MeshNarrowPhaseWork<ColoredNarrowPhase, MESH_WORK_CAPACITY, MESH_WORK_TILES> work{adapter};
#if MESH_WORK_PASS
    work.run<MESH_WORK_PASS>(pairCount, group.x, groups.x, lane, width, meshOffsets, meshJobs,
                             meshScratch, edgeBins, fields, distances, samples);
#else
    threadgroup MeshContactRow rows[MESH_MANIFOLD_CAPACITY];
    for (uint pair = group.x; pair < pairCount; pair += params.narrow_groups) {
        MeshContactOutput found{rows, 0u, float3(0)};
        uint2 shapes;
        if (work.query_pair(pair, lane, width, fields, distances, samples, edgeBins,
                            meshOffsets, meshScratch, shapes, found)) {
            const uint seed = hash(shapes.x * 7919u + shapes.y * 104729u);
            for (uint i = lane; i < found.count; i += width) {
                const MeshContactRow row = rows[i];
                const float3 a = row.pointA, b = row.pointB, normal = row.normal;
                adapter.emit(shapes.x, shapes.y, .5f * (a + b), normal, dot(normal, b - a), hash(seed ^ row.feature));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
#else
#if NP_HAS_HULLS
    const NPCollisionHullTables hulls{hullRanges, hullVertices, hullAssets, hullHeaders, hullFaces, hullCorners, hullEdges};
#else
    device const float4* hullCenters = nullptr;
    const NPCollisionHullTables hulls = {};
#endif
#if PACK_MANIFOLDS
    jobs = batch_plane(jobs, planeStrides[19], group.z);
    constexpr uint capacity = MAXC * 6u * sizeof(float4) / sizeof(uint2);
#if BUILD_MANIFOLDS
    const uint count = min(load(&adapter.counters[15]), capacity);
#if WIDE_MANIFOLDS
    // One SIMD group per large-hull job. Every lane runs the same query; the
    // support scans split across lanes and lane 0 writes the contacts.
    for (uint i = group.x; i < count; i += groups.x) {
        const uint2 job = jobs[i];
        if ((job.x & LARGE_HULL_JOB) == 0u) continue;
        adapter.collide_ordinary(uint2(job.x & ~LARGE_HULL_JOB, job.y), hullCenters, hulls, lane == 0u);
    }
#else
    for (uint i = group.x * threads.x + lane; i < count; i += groups.x * threads.x) {
        const uint2 job = jobs[i];
        if (job.x & LARGE_HULL_JOB) continue;
        adapter.collide_ordinary(job, hullCenters, hulls);
    }
#endif
    return;
#endif
#endif
    for (uint pair = group.x * threads.x + lane; pair < pairCount; pair += groups.x * threads.x) {
        uint2 shapes = adapter.pair_shapes(pair);
        if (adapter.is_mesh(shapes.x) || adapter.is_mesh(shapes.y)) continue;
        if (adapter.order_key(shapes.x) > adapter.order_key(shapes.y)) shapes = shapes.yx;
#if PACK_MANIFOLDS
        const uint kindA = adapter.shape_at(shapes.x).kind, kindB = adapter.shape_at(shapes.y).kind;
        bool largePlanePair = false;
#if HAS_LARGE_HULLS && NP_HAS_HULLS
        // A plane under a large hull scans every vertex: one SIMD group per pair, as other large hulls.
        largePlanePair = (kindA == SHAPE_PLANE && kindB == SHAPE_HULL && hulls.ranges[shapes.y].y > NPC_COOPERATIVE_VERTICES)
                         || (kindB == SHAPE_PLANE && kindA == SHAPE_HULL && hulls.ranges[shapes.x].y > NPC_COOPERATIVE_VERTICES);
#endif
        if (largePlanePair || (kindA != SHAPE_PLANE && kindB != SHAPE_PLANE && ((kindA == SHAPE_BOX && kindB == SHAPE_BOX) || npUsesConvexQuery(kindA, kindB)))) {
            const uint slot = fetch_add(&adapter.counters[15], 1u);
            if (slot < capacity) {
                bool large = false;
#if HAS_LARGE_HULLS && NP_HAS_HULLS
                large = (kindA == SHAPE_HULL && hulls.ranges[shapes.x].y > NPC_COOPERATIVE_VERTICES)
                        || (kindB == SHAPE_HULL && hulls.ranges[shapes.y].y > NPC_COOPERATIVE_VERTICES);
#endif
                jobs[slot] = uint2(shapes.x | (large ? LARGE_HULL_JOB : 0u), shapes.y);
                continue;
            }
        }
#endif
        adapter.collide_ordinary(shapes, hullCenters, hulls);
    }
#endif
}
