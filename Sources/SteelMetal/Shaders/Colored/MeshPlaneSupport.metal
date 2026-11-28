inline float meshPlaneClearance(const device float4* scene,
                                const device uint* meshes,
                                uint4 job,
                                const device MeshSDFCollider* fields,
                                const device float4* vertices,
                                float3 centerOfMass,
                                float4 orientation,
                                float3 normal,
                                float planeDistance,
                                uint lane,
                                uint width) {
    const float3 origin = centerOfMass - rotate(orientation, Bodies{scene}.centre_local(job.x));
    float clearance = FLT_MAX;
    for (uint i = job.z; i < job.z + job.w; ++i) {
        const uint shape = meshes[i];
        const uint row = SF_SHAPE + 7u * shape;
        const float3 center = origin + rotate(orientation, scene[row + 1u].xyz);
        const float4 rotation = normalize(multiply(orientation, scene[row + 2u]));
        const float3 localNormal = rotate_inverse(rotation, normal);
        const float offset = dot(center, normal) - planeDistance;
        if (offset - dot(abs(localNormal), 0.5f * scene[row + 6u].yzw) >= clearance)
            continue;
        const auto support = meshPlaneSupport(localNormal, offset, fields[shape].sampleRange.zw, vertices, lane, width);
        clearance = min(clearance, support.gap);
    }
    return clearance;
}

// The impulse solve linearizes the contact rows before integration. The
// rotated mesh can still cross a stationary plane, especially when contacts
// on an articulated body drive it down. Re-evaluate exact support at the new
// orientation and remove the residual penetration without adding velocity.
kernel void project_mesh_plane_support(const device float4* scene [[buffer(0)]],
                                       const device uint* words [[buffer(1)]],
                                       device float4* poses [[buffer(2)]],
                                       device atomic_uint* counters [[buffer(4)]],
                                       device float4* motion [[buffer(6)]],
                                       constant StepParams& params [[buffer(15)]],
                                       const device MeshSDFCollider* fields [[buffer(21)]],
                                       const device float4* vertices [[buffer(23)]],
                                       constant ulong* strides [[buffer(20)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]],
                                       uint width [[threads_per_simdgroup]]) {
    scene = batch_const_plane(scene, strides[0], group.z);
    words = batch_const_plane(words, strides[1], group.z);
    poses = batch_plane(poses, strides[2], group.z);
    const device uint* jobs = words + SU_MESH_PLANE_JOBS;
    const device uint* meshes = jobs + MESH_PLANE_JOBS * 4u;
    const auto entry = jobs + 4u * group.x;
    const uint4 job(entry[0], entry[1], entry[2], entry[3]);
    const uint bodyPose = P_BODY + 2u * job.x;
    const float4 position = poses[bodyPose], orientation = poses[bodyPose + 1u];
    const uint plane = SF_SHAPE + 7u * job.y;
    const float3 normal = rotate(scene[plane + 2u], float3(0, 0, 1));
    const float planeDistance = dot(scene[plane + 1u].xyz, normal);
    const float clearance = meshPlaneClearance(scene, meshes, job, fields, vertices, position.xyz, orientation,
                                               normal, planeDistance, lane, width);
    if (lane == 0u && clearance < 0.f) {
        const float4 supported = float4(position.xyz - clearance * normal, position.w);
        poses[bodyPose] = supported;
        if (params.detection_slack > 0.f) {
            motion = batch_plane(motion, strides[6], group.z);
            motion[4u * NB + job.x] = supported;
            store(batch_plane(counters, strides[4], group.z) + 3u, 1u);
        }
    }
}
