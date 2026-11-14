// The broad phase: candidate shape pairs. Every ordered pair (i < j) is one thread; a pair survives when
// the shapes belong to different bodies, at least one of them can move, the scene does not filter
// the pair, and the boxes overlap at some time before the next detection: box i is swept along the
// travel of body i relative to body j (Shapes.metal). counters[0] counts the pairs found, including those beyond
// the buffer's capacity MAXP, which the host reads to report an overflow.

kernel void broad_phase(const device float4* scene_f [[buffer(0)]],
                        const device uint* scene_u [[buffer(1)]],
                        const device float4* poses [[buffer(2)]],
                        const device float4* twists [[buffer(3)]],
                        device atomic_uint* counters [[buffer(4)]],
                        device uint2* pairs [[buffer(5)]],
                        constant StepParams& params [[buffer(15)]],
                        uint3 cell [[thread_position_in_grid]]) {
    const uint i = cell.x, j = cell.y;
    if (i >= NS || j >= NS || i >= j) { return; }
    // counters[3] says whether contacts are detected this substep (Solve.metal); a host that
    // dispatches the detection stages in every substep relies on this.
    if (load(&counters[3]) == 0u) { return; }
    const Bodies bodies{scene_f};
    const int body_i = int(scene_f[SF_SHAPE + i * 7u].x);
    const int body_j = int(scene_f[SF_SHAPE + j * 7u].x);
    if (body_i == body_j) { return; }
    if (bodies.is_fixed(body_i) && bodies.is_fixed(body_j)) { return; }
    const uint bit = i * NS + j;
    if ((scene_u[SU_FILTER + (bit >> 5)] & (1u << (bit & 31u))) != 0u) { return; }
    const float3 min_i = poses[P_AABB + i * 2u].xyz, max_i = poses[P_AABB + i * 2u + 1u].xyz;
    const float3 min_j = poses[P_AABB + j * 2u].xyz, max_j = poses[P_AABB + j * 2u + 1u].xyz;
    float3 travel = float3(0);
    if (body_i >= 0 && bodies.kind(body_i) != body_immovable) { travel += twists[uint(body_i) * 2u].xyz; }
    if (body_j >= 0 && bodies.kind(body_j) != body_immovable) { travel -= twists[uint(body_j) * 2u].xyz; }
    travel *= params.frame_dt;
    if (any(min_i + min(travel, float3(0)) > max_j) || any(min_j > max_i + max(travel, float3(0)))) { return; }
    const uint slot = fetch_add(&counters[0], 1u);
    if (slot < MAXP) { pairs[slot] = uint2(i, j); }
}
