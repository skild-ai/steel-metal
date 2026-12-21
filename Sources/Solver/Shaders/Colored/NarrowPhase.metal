// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The colored narrow phase. Ordinary pairs: one threadgroup of 32 threads per candidate pair runs
// the shared packed narrow phase (SteelCollision/Shaders/PackedNarrowPhase.metal). Mesh SDF pairs:
// one threadgroup of up to eight SIMD groups per pair runs SteelCollision's mesh query (MeshContacts.metal), below.

// The colored step's view of its packed tables, for the shared narrow phase: hull and shape
// records in scene_f/scene_u, shape poses in `poses`, and contacts written to `raw` (the layout in
// PackedNarrowPhase.metal's header).
struct ColoredPackedScene {
    const device float4* scene_f;
    const device uint* scene_u;
    const device float4* poses;
    const device float4* twists;
    constant StepParams& params;
    const device uint2* pairs;
    device atomic_uint* counters;
    device float4* raw;

    // Hull tables: a hull record in scene_u is (first vertex, vertex count, first face, face
    // count); faces are planes in scene_f plus a vertex loop in scene_u; edges carry their two
    // vertices and two faces.
    float3 hull_vertex(uint hull, uint i) const { return scene_f[SF_VERTS + scene_u[SU_HULL + hull * 4u] + i].xyz; }
    uint vertex_count(uint hull) const { return scene_u[SU_HULL + hull * 4u + 1u]; }
    uint first_face(uint hull) const { return scene_u[SU_HULL + hull * 4u + 2u]; }
    uint face_count(uint hull) const { return scene_u[SU_HULL + hull * 4u + 3u]; }
    float4 face_plane(uint face) const { return scene_f[SF_FPLANE + face]; }
    uint loop_start(uint face) const { return scene_u[SU_FACE + face * 2u]; }
    uint loop_count(uint face) const { return scene_u[SU_FACE + face * 2u + 1u]; }
    uint loop_vertex(uint k) const { return scene_u[SU_FV + k]; }
    uint edge_count(uint hull) const { return scene_u[SU_HEDGE + hull * 2u + 1u]; }
    uint4 edge(uint hull, uint k) const {
        const uint o = SU_EDGE + (scene_u[SU_HEDGE + hull * 2u] + k) * 4u;
        return uint4(scene_u[o], scene_u[o + 1u], scene_u[o + 2u], scene_u[o + 3u]);
    }
    float3 hull_centre(uint hull) const { return scene_f[SF_HAABB + hull * 2u].xyz; }
    float3 hull_half(uint hull) const { return scene_f[SF_HAABB + hull * 2u + 1u].xyz; }

    // Shape records.
    float4 shape_field(uint shape, uint k) const { return scene_f[SF_SHAPE + shape * 7u + k]; }
    uint2 pair_shapes(uint pair) const { return pairs[pair]; }
    float4 primitive(uint shape) const { return shape_field(shape, 3u); }
    float4 geometry_record(uint shape) const { return shape_field(shape, 6u); }
    uint hull_of(uint shape) const { return uint(shape_field(shape, 0u).y); }
    float gap(uint shape) const { return shape_field(shape, 0u).w; }
    float3 position(uint shape) const { return poses[P_SHAPE + shape * 2u].xyz; }
    float4 rotation(uint shape) const { return poses[P_SHAPE + shape * 2u + 1u]; }
    bool fixed(uint shape) const {
        const Bodies bodies{scene_f};
        return bodies.is_fixed(int(shape_field(shape, 0u).x));
    }
    float3 gravity(uint shape) const { return world_gravity(params, poses, scene_f, int(shape_field(shape, 0u).x)); }

    float detection_interval() const {
#if HAS_PREDICT_CONTACTS
        return params.detection_slack < 0.0f ? params.dt : params.frame_dt;
#else
        return params.detection_slack < 0.0f ? 0.0f : params.frame_dt;
#endif
    }

    // The detection margin: the shapes' gaps, plus the most the pair can close before the next
    // detection (each shape's reach, the bodies' relative travel, half a frame of free fall).
    float threshold(uint sa, uint sb) const {
        const float interval = detection_interval();
        const int body_a = int(shape_field(sa, 0u).x), body_b = int(shape_field(sb, 0u).x);
        const float3 va = body_a >= 0 ? twists[uint(body_a) * 2u].xyz : float3(0);
        const float3 vb = body_b >= 0 ? twists[uint(body_b) * 2u].xyz : float3(0);
        const float closing =
            poses[P_SHAPE + sa * 2u].w + poses[P_SHAPE + sb * 2u].w
            + (length(vb - va) + 0.5f * max(length(world_gravity(params, poses, scene_f, body_a)), length(world_gravity(params, poses, scene_f, body_b))) * interval) * interval;
        return min(shape_field(sa, 0u).w + shape_field(sb, 0u).w + closing, params.contact_gap)
               + shape_field(sa, 1u).w + shape_field(sb, 1u).w;
    }

    // The seed of a pair's contact keys.
    uint key_seed(uint sa, uint sb) const { return sa * 7919u + sb * 104729u; }
    // Support-mapped queries read the hull headers as (first vertex, count) ranges.
    uint query_collider(uint shape) const { return 2u * hull_of(shape); }
#if HAS_CURVED
    NPCShape query_shape(uint shape, Geometry g, float3 position, float4 rotation) const {
        return ::query_shape(g, query_collider(shape), position, rotation);
    }
#endif
    device const uint2* query_ranges() const { return reinterpret_cast<device const uint2*>(scene_u + SU_HULL); }
    device const float4* query_vertices() const { return scene_f + SF_VERTS; }
#if HAS_CURVED
    // A pair without a certified witness fails the step (ColoredSolver.checkCapacity).
    bool query_failed(thread const NPCShape&, thread const NPCShape&, device const uint2*, device const float4*,
                      thread NPCResult&) {
        store(&counters[CURVED_QUERY_STATUS], 1u);
        return false;
    }
#endif

    // The velocity of the point of a body that is at world position p.
    float3 point_velocity(int body, float3 p) const {
        if (body < 0) {
            return float3(0);
        }
        return twists[uint(body) * 2u].xyz
               + cross(twists[uint(body) * 2u + 1u].xyz, p - poses[P_BODY + uint(body) * 2u].xyz);
    }

    // Append one contact of shapes a and b: point p, normal n from a to b, distance phi. `interval`
    // is the time to the pair's next detection; a mesh pair's predicted gap is not capped by the
    // contact gap.
    void emit_contact(uint sa, uint sb, float3 p, float3 n, float phi, uint key, float interval, bool meshPair) const {
        const int ba = int(shape_field(sa, 0u).x);
        const int bb = int(shape_field(sb, 0u).x);
        const Bodies bodies{scene_f};
        const float ma_surface = shape_field(sa, 1u).w, mb_surface = shape_field(sb, 1u).w;
        phi -= ma_surface + mb_surface;
        p += (0.5f * (ma_surface - mb_surface)) * n;
        // A candidate (ContactRefresh.metal): within the shapes' gaps, or closing fast enough at
        // the contact point to get there before the next detection. Half a frame of free fall
        // covers a pair that starts closing from rest.
        const float gap = min(shape_field(sa, 0u).w + shape_field(sb, 0u).w, params.contact_gap);
        const float closing = dot(n, point_velocity(ba, p) - point_velocity(bb, p));
#if HAS_PREDICT_CONTACTS
        const float predicted = max(gap, min(F_PREDICT_CAP, max(0.0f,closing)*interval));
        const float candidateGap = meshPair ? predicted : min(params.contact_gap, predicted);
        if (phi > candidateGap) return;
        const float impact = phi > gap ? max(0.0f, interval-phi/closing) : -1.0f;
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

    // A contact from the shared packed narrow phase: detected once a frame, or every substep when configured.
    void emit(uint sa, uint sb, float3 p, float3 n, float phi, uint key) {
        emit_contact(sa, sb, p, n, phi, key, detection_interval(), false);
    }
};

#if MESH_SDF_PASS
// Adaptive detection only runs again if a body leaves its predicted path.
inline float mesh_detection_interval(float dt, float frameDt, float detectionSlack, uint substep) {
    return detectionSlack < 0.f ? dt : max(dt, frameDt - float(substep) * dt);
}

// The mesh pass's additions to the packed scene: which shapes are meshes, a mesh pair's detection
// interval and threshold, and its shapes as the mesh query reads them. The scene itself is the
// mesh query's hull accessor (MeshContacts.metal) and writes its contacts.
struct ColoredMeshPairs {
    ColoredPackedScene scene;

    uint order_key(uint shape) const { return uint(scene.shape_field(shape, 6u).x); }
    bool is_mesh(uint shape) const { return order_key(shape) == geometry_mesh_sdf; }
    float surface_margin(uint a, uint b) const { return scene.shape_field(a, 1u).w + scene.shape_field(b, 1u).w; }
    float interval() const {
        const constant StepParams& params = scene.params;
        return mesh_detection_interval(params.dt, params.frame_dt, params.detection_slack, params.substep);
    }

    // The detection margin: the shapes' gaps, plus the most the pair can close before the next
    // detection (each shape's reach, the bodies' relative travel, half a frame of free fall).
    // This bounds which candidates are examined; `emit` then keeps the contacts that can close.
    float candidate_threshold(uint sa, uint sb) const {
        const float gap = min(scene.shape_field(sa, 0u).w + scene.shape_field(sb, 0u).w, scene.params.contact_gap);
#if !HAS_PREDICT_CONTACTS && !GLOBAL_CONTACT_WORLDS
        // A row beyond the authored gap cannot be solved on this substep. Keep it out of the
        // reduction when there is no later substep to reuse it on.
        if (scene.params.detection_slack < 0.f || scene.params.substep + 1u >= scene.params.substeps) {
            return gap + surface_margin(sa, sb);
        }
#endif
        const int body_a = int(scene.shape_field(sa, 0u).x), body_b = int(scene.shape_field(sb, 0u).x);
        const float3 va = body_a >= 0 ? scene.twists[uint(body_a) * 2u].xyz : float3(0);
        const float3 vb = body_b >= 0 ? scene.twists[uint(body_b) * 2u].xyz : float3(0);
        const float gravity = max(length(world_gravity(scene.params, scene.poses, scene.scene_f, body_a)),
                                  length(world_gravity(scene.params, scene.poses, scene.scene_f, body_b)));
        const float dt = interval();
        const float closing = scene.poses[P_SHAPE + sa * 2u].w + scene.poses[P_SHAPE + sb * 2u].w
                            + (length(vb - va) + 0.5f * gravity * dt) * dt;
        return gap + closing + surface_margin(sa, sb);
    }

    NPCShape shape_at(uint shape) const {
        const float4 g = scene.shape_field(shape, 6u);
        uint kind = SHAPE_HULL;
        float3 size = g.yzw;
        const uint hull = scene.hull_of(shape);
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
        if (kind != SHAPE_PLANE) reach = length(abs(scene.hull_centre(hull)) + scene.hull_half(hull));
        return NPCShape{shape, kind, scene.position(shape), scene.rotation(shape), float4(size, reach)};
    }

    MeshQueryData query_data(device const MeshSDFCollider* fields, device const float* distances,
                             device const float4* samples) const {
        return {fields, distances, samples, scene.query_ranges(), scene.query_vertices()};
    }

    void emit(uint sa, uint sb, float3 p, float3 n, float phi, uint key) const {
        scene.emit_contact(sa, sb, p, n, phi, key, interval(), true);
    }
};

static_assert(meshReductionSlots == 240u, "ColoredSolver mesh chunk scratch slot count");
constant uint meshChunkMaxSimdGroups = meshMaxSimdGroups;

// Pass 1 of mesh-mesh pairs: dedicated lightweight kernel without `rows[MESH_MANIFOLD_CAPACITY]`
// (saves 9.6 KB TG memory) or triangle-convex / plane paths, so multiple threadgroups stay
// resident per core and compile fast.
kernel void mesh_sdf_chunks(device const float4* scene_f [[buffer(0)]],
                            device const uint* scene_u [[buffer(1)]],
                            device const float4* poses [[buffer(2)]],
                            device const float4* twists [[buffer(3)]],
                            device atomic_uint* counters [[buffer(4)]],
                            device const uint2* pairs [[buffer(5)]],
                            device float4* raw [[buffer(6)]],
                            constant StepParams& params [[buffer(15)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 grid [[threadgroups_per_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint width [[threads_per_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint simd_groups [[simdgroups_per_threadgroup]],
                            device const MeshSDFCollider* fields [[buffer(21)]],
                            device const float* distances [[buffer(22)]],
                            device const float4* samples [[buffer(23)]],
                            device uint2* chunkScratch [[buffer(24)]],
                            constant ulong* planeStrides [[buffer(20)]]) {
    const ColoredMeshPairs adapter{ColoredPackedScene{
        batch_const_plane(scene_f, planeStrides[0], group.z),
        batch_const_plane(scene_u, planeStrides[1], group.z),
        batch_const_plane(poses, planeStrides[2], group.z),
        batch_const_plane(twists, planeStrides[3], group.z), params,
        batch_const_plane(pairs, planeStrides[5], group.z),
        batch_plane(counters, planeStrides[4], group.z),
        batch_plane(raw, planeStrides[6], group.z)}};
    chunkScratch = batch_plane(chunkScratch, planeStrides[24], group.z);
    const uint pairCount = min(load(&adapter.scene.counters[0]), uint(MAXP));
    const uint pair = group.x;
    if (pair >= pairCount) return;
    const uint2 shapes = adapter.scene.pair_shapes(pair);
    if (!adapter.is_mesh(shapes.x) || !adapter.is_mesh(shapes.y)) return;
    threadgroup atomic_uint bins[meshChunkMaxSimdGroups * meshReductionSlots];
    threadgroup uint winners[2u * meshReductionSlots];
    const MeshQueryData data = adapter.query_data(fields, distances, samples);
    const uint groups = min(simd_groups, meshChunkMaxSimdGroups);
    if (simd_group >= groups) return;
    const bool swap = adapter.order_key(shapes.x) > adapter.order_key(shapes.y);
    const uint sa = swap ? shapes.y : shapes.x, sb = swap ? shapes.x : shapes.y;
    const MeshSDFPair query{adapter.shape_at(sa), adapter.shape_at(sb), adapter.scene.query_collider(sa),
                            adapter.scene.query_collider(sb)};
    meshPairEdgeChunk(query, adapter.candidate_threshold(sa, sb), adapter.surface_margin(sa, sb), data,
                      adapter.scene, lane, width, simd_group, groups, group.y, grid.y, bins, winners,
                      chunkScratch + 1u + (pair * grid.y + group.y) * meshReductionSlots);
}

kernel void narrow_phase(device const float4* scene_f [[buffer(0)]],
                         device const uint* scene_u [[buffer(1)]],
                         device const float4* poses [[buffer(2)]],
                         device const float4* twists [[buffer(3)]],
                         device atomic_uint* counters [[buffer(4)]],
                         device const uint2* pairs [[buffer(5)]],
                         device float4* raw [[buffer(6)]],
                         constant StepParams& params [[buffer(15)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_in_group [[thread_position_in_threadgroup]],
                         uint3 group_size [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]],
                         uint simd_groups [[simdgroups_per_threadgroup]],
                         device const MeshSDFCollider* fields [[buffer(21)]],
                         device const float* distances [[buffer(22)]],
                         device const float4* samples [[buffer(23)]],
                         device uint2* chunkScratch [[buffer(24)]],
                         constant ulong* planeStrides [[buffer(20)]]) {
    const ColoredMeshPairs adapter{ColoredPackedScene{
        batch_const_plane(scene_f, planeStrides[0], group.z),
        batch_const_plane(scene_u, planeStrides[1], group.z),
        batch_const_plane(poses, planeStrides[2], group.z),
        batch_const_plane(twists, planeStrides[3], group.z), params,
        batch_const_plane(pairs, planeStrides[5], group.z),
        batch_plane(counters, planeStrides[4], group.z),
        batch_plane(raw, planeStrides[6], group.z)}};
    chunkScratch = batch_plane(chunkScratch, planeStrides[24], group.z);
    const uint pairCount = min(load(&adapter.scene.counters[0]), uint(MAXP));
    // One threadgroup per pair merges chunk winners from `mesh_sdf_chunks` or runs single-group mesh queries.
    threadgroup atomic_uint bins[meshMaxSimdGroups * meshReductionSlots];
    threadgroup uint winners[3u * meshReductionSlots];
    threadgroup MeshContactRow rows[MESH_MANIFOLD_CAPACITY];
    const MeshQueryData data = adapter.query_data(fields, distances, samples);
    const uint groups = min(simd_groups, meshMaxSimdGroups);
    const uint2 split = chunkScratch[0];
    for (uint pair = group.x; pair < pairCount; pair += params.narrow_groups) {
        const uint2 shapes = adapter.scene.pair_shapes(pair);
        const bool meshA = adapter.is_mesh(shapes.x), meshB = adapter.is_mesh(shapes.y);
        if (!meshA && !meshB) continue;
        // The lower geometry kind is shape A.
        const bool swap = adapter.order_key(shapes.x) > adapter.order_key(shapes.y);
        const uint sa = swap ? shapes.y : shapes.x, sb = swap ? shapes.x : shapes.y;
        const MeshSDFPair query{adapter.shape_at(sa), adapter.shape_at(sb), adapter.scene.query_collider(sa),
                                adapter.scene.query_collider(sb)};
        MeshContactOutput found{rows, 0u, float3(0)};
        if (meshA && meshB && pair < split.x && split.y > 1u) {
            meshPairContactsFromChunks(query, adapter.candidate_threshold(sa, sb), adapter.surface_margin(sa, sb),
                                       data, adapter.scene, lane, width, simd_group, groups, split.y,
                                       chunkScratch + 1u + pair * split.y * meshReductionSlots, found, winners);
        } else {
            meshPairContacts(query, adapter.candidate_threshold(sa, sb), adapter.surface_margin(sa, sb), data,
                             adapter.scene, lane, width, simd_group, groups, found, bins, winners);
        }
        const uint seed = hash(sa * 7919u + sb * 104729u);
        for (uint i = thread_in_group.x; i < found.count; i += group_size.x) {
            const MeshContactRow row = rows[i];
            const float3 a = row.pointA, b = row.pointB, normal = row.normal;
            adapter.emit(sa, sb, .5f * (a + b), normal, dot(normal, b - a), hash(seed ^ row.feature));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#else
// One threadgroup of 32 threads per candidate pair.
kernel void narrow_phase(const device float4* scene_f [[buffer(0)]],
                         const device uint* scene_u [[buffer(1)]],
                         const device float4* poses [[buffer(2)]],
                         const device float4* twists [[buffer(3)]],
                         device atomic_uint* counters [[buffer(4)]],
                         const device uint2* pairs [[buffer(5)]],
                         device float4* raw [[buffer(6)]],
                         constant StepParams& params [[buffer(15)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint simd_width [[threads_per_simdgroup]],
#if PACK_MANIFOLDS
                         device ManifoldJob* jobs [[buffer(19)]],
                         uint3 groups [[threadgroups_per_grid]],
                         uint3 threads [[threads_per_threadgroup]],
#endif
                         constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], group.z);
    poses = batch_const_plane(poses, planeStrides[2], group.z);
    twists = batch_const_plane(twists, planeStrides[3], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    pairs = batch_const_plane(pairs, planeStrides[5], group.z);
    raw = batch_plane(raw, planeStrides[6], group.z);
    threadgroup float lane_value[32];
    threadgroup uint lane_index[32];
    threadgroup float2 shared_best;
    threadgroup EdgeQuery shared_edge;
    threadgroup uint shared_flag;
    threadgroup SegmentQuery shared_segment;
    PackedNarrowPhase<ColoredPackedScene> narrow{
        ColoredPackedScene{scene_f, scene_u, poses, twists, params, pairs, counters, raw},
        simd_width == lanes, lane_value, lane_index, &shared_best, &shared_edge, &shared_flag, &shared_segment, ManifoldJob{}};
#if PACK_MANIFOLDS
    // Sorting writes the new canonical contact list after all jobs have finished. When the
    // queue fills, the pair's original lane finishes its own patch immediately.
    jobs = batch_plane(jobs, planeStrides[19], group.z);
    constexpr uint capacity = MAXC * 6u * sizeof(float4) / sizeof(ManifoldJob);
#if BUILD_MANIFOLDS
    const uint count = min(load(&counters[15]), capacity);
    for (uint i = group.x * threads.x + lane; i < count; i += groups.x * threads.x) {
        narrow.job = jobs[i];
        narrow.run_manifold();
    }
    return;
#endif
#endif
    // The host dispatches a number of threadgroups it chooses, without knowing how many pairs the
    // broad phase found (reading that back would make the frame wait for the CPU). Each
    // threadgroup takes every narrow_groups-th pair, so every pair is examined whatever that
    // number is; it is fastest when there is a threadgroup per pair.
    const uint pair_count = min(load(&counters[0]), uint(MAXP));
    for (uint pair = group.x; pair < pair_count; pair += params.narrow_groups) {
        // Mesh SDF pairs belong to the mesh passes.
        const uint2 shapes = pairs[pair];
        if (narrow.geometry_type(shapes.x) == geometry_mesh_sdf || narrow.geometry_type(shapes.y) == geometry_mesh_sdf) {
            continue;
        }
        narrow.job = ManifoldJob{};
        narrow.collide(pair, lane);
        if (narrow.job.pending) {
#if PACK_MANIFOLDS
            const uint slot = fetch_add(&counters[15], 1u);
            if (slot < capacity) {
                jobs[slot] = narrow.job;
                continue;
            }
#endif
            narrow.run_manifold();
        }
    }
}
#endif
