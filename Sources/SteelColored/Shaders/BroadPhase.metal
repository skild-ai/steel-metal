// Stage 2: candidate shape pairs. Every ordered pair (i < j) is one thread; a pair survives when
// the shapes belong to different bodies, at least one of them can move, the scene does not filter
// the pair, and the boxes overlap. counters[0] counts the pairs found, including those beyond
// the buffer's capacity MAXP, which the host reads to report an overflow.

kernel void broad_phase(const device float4* scene_f [[buffer(0)]],
                        const device uint* scene_u [[buffer(1)]],
                        const device float4* poses [[buffer(2)]],
                        device atomic_uint* counters [[buffer(4)]],
                        device uint2* pairs [[buffer(5)]],
                        uint3 cell [[thread_position_in_grid]]) {
    const uint i = cell.x, j = cell.y;
    if (i >= NS || j >= NS || i >= j) { return; }
    const Bodies bodies{scene_f};
    const int body_i = int(scene_f[SF_SHAPE + i * 7u].x);
    const int body_j = int(scene_f[SF_SHAPE + j * 7u].x);
    if (body_i == body_j) { return; }
    if (bodies.is_fixed(body_i) && bodies.is_fixed(body_j)) { return; }
    const uint bit = i * NS + j;
    if ((scene_u[SU_FILTER + (bit >> 5)] & (1u << (bit & 31u))) != 0u) { return; }
    const float3 min_i = poses[P_AABB + i * 2u].xyz, max_i = poses[P_AABB + i * 2u + 1u].xyz;
    const float3 min_j = poses[P_AABB + j * 2u].xyz, max_j = poses[P_AABB + j * 2u + 1u].xyz;
    if (any(min_i > max_j) || any(min_j > max_i)) { return; }
    const uint slot = fetch_add(&counters[0], 1u);
    if (slot < MAXP) { pairs[slot] = uint2(i, j); }
}

// Stage 3: the narrow phase runs one threadgroup per pair; this writes its dispatch size.
kernel void narrow_phase_arguments(device atomic_uint* counters [[buffer(4)]],
                                   device uint* arguments [[buffer(12)]]) {
    arguments[0] = min(load(&counters[0]), uint(MAXP));
    arguments[1] = 1u;
    arguments[2] = 1u;
}
