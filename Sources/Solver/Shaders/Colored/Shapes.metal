// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Shape poses: the world pose and bounding box of every shape, from the bodies' centre-of-mass poses.
//
// poses holds, as float4 pairs: body centre and orientation at P_BODY, shape position (with the
// shape's reach in w) and orientation at P_SHAPE, shape box minimum and maximum at P_AABB.
//
// `twists` here is every body's twist as the solve last published it, links included.
//
// Contacts are detected about once per frame, so a pair must be found when its shapes can meet
// before the next detection. A shape's box is grown by the shape's reach, the distance its rotation
// can add; the broad phase sweeps one box of a pair along the bodies' relative travel, and the
// narrow phase widens the pair's margin by both reaches and that travel. Sweeping each box along
// its own body's velocity instead would pair up everything that moves together: a poured stream.

constant float shape_plane = 4.0f;

kernel void shape_poses(const device float4* scene_f [[buffer(0)]],
                        device float4* poses [[buffer(2)]],
                        const device float4* twists [[buffer(3)]],
                        constant StepParams& params [[buffer(15)]],
                        uint3 cell [[thread_position_in_grid]],
                        uint3 batchGroup [[threadgroup_position_in_grid]],
                        constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_const_plane(twists, planeStrides[3], batchGroup.z);
    const uint shape = cell.x;
    if (shape >= NS) {
        return;
    }
    const Bodies bodies{scene_f};
    const uint record = SF_SHAPE + shape * 7u;
    const int body = int(scene_f[record].x);
    const uint hull = uint(scene_f[record].y);

#if HAS_PREDICT_CONTACTS
    const float interval = params.detection_slack < 0.0f ? params.dt : params.frame_dt;
#else
    const float interval = params.detection_slack < 0.0f ? 0.0f : params.frame_dt;
#endif
    float3 origin = float3(0);
    float4 orientation = float4(0, 0, 0, 1);
    float swing = 0;
    if (body >= 0) {
        if (bodies.kind(body) != body_immovable) {
            swing = length(twists[uint(body) * 2u + 1u].xyz) * bodies.radius(body) * interval;
        }
        const float3 centre = poses[P_BODY + uint(body) * 2u].xyz;
        orientation = poses[P_BODY + uint(body) * 2u + 1u];
        origin = centre - rotate(orientation, bodies.centre_local(body));
    }
    const float3 position = origin + rotate(orientation, scene_f[record + 1].xyz);
    const float4 rotation = normalize(multiply(orientation, scene_f[record + 2]));
    poses[P_SHAPE + shape * 2u] = float4(position, swing);
    poses[P_SHAPE + shape * 2u + 1u] = rotation;

    if (scene_f[record + 3].x == shape_plane) { // unbounded
        poses[P_AABB + shape * 2u] = float4(float3(-FLT_MAX), 0);
        poses[P_AABB + shape * 2u + 1u] = float4(float3(FLT_MAX), 0);
        return;
    }
    const float3 hull_centre = scene_f[SF_HAABB + hull * 2u].xyz;
    float3 hull_half = scene_f[SF_HAABB + hull * 2u + 1u].xyz;
#if HAS_CURVED
    const float4 g = scene_f[record + 6];
    if (g.x == 5.0f) hull_half = g.yzw; // ellipsoid semi-axes
    if (g.x == 6.0f || g.x == 9.0f) {
        float r = g.y;
        if (g.x == 6.0f && g.w > 0)
            r += g.z * g.z / (g.w + sqrt(max(0.0f, (g.w - g.z) * (g.w + g.z))));
        hull_half = float3(r, r, g.z);
    }
#endif
    const float3x3 axes = rotation_matrix(rotation);
    const float3 centre = position + axes * hull_centre;
    const float3 extent = abs(axes[0]) * hull_half.x + abs(axes[1]) * hull_half.y + abs(axes[2]) * hull_half.z
                          + float3(max(0.0f, scene_f[record].w + scene_f[record + 1].w) + swing);
    poses[P_AABB + shape * 2u] = float4(centre - extent, 0);
    poses[P_AABB + shape * 2u + 1u] = float4(centre + extent, 0);
}
