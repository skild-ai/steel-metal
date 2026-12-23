// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The mouse spring on a free body: a damped point spring, applied as the impulse that gives
// the grab point exactly the spring's velocity change. Using the point's effective mass keeps
// light bodies grabbed far from their centre stable.
inline Twist free_body_pick(uint body, float3 v, float3 w, Bodies table, device const float4* poses,
                            constant StepParams& params) {
    const float3 c = poses[P_BODY + body * 2u].xyz;
    const float4 q = poses[P_BODY + body * 2u + 1u];
    const float3x3 R = rotation_matrix(q);
    float3x3 inverse_inertia = R * table.inverse_inertia(int(body)) * transpose(R);
    float3x3 inverse_mass = float3x3(table.inverse_mass(int(body)));
#if HAS_FREE_ARMATURE
    const FreeRotor rotor = free_rotor(table, int(body));
    if (rotor.active) {
        inverse_mass = rotor_inverse_mass(table, int(body), rotor);
        inverse_inertia = rotor_inverse_inertia(table, int(body), R, rotor);
    }
#endif
    const float3 r = rotate(q, params.pick_local.xyz);
    const float wn = 2.0f * 3.14159265f * 5.0f;
    float3 dv = (wn * wn * (params.pick_target.xyz - (c + r)) - 2.0f * wn * (v + cross(w, r))) * params.dt;
    const float limit = 60.0f * params.dt; // at most about 6 g of pull
    if (length(dv) > limit) {
        dv *= limit / length(dv);
    }
    const float3x3 S = skew(r);
    const float3x3 K = inverse_mass - S * inverse_inertia * S;
    const float3 j = inverse(K) * dv;
    return Twist{v + inverse_mass * j, w + inverse_inertia * cross(r, j)};
}

// Unconstrained end-of-step velocity used by both the swept contact query and the solve.
inline Twist free_body_velocity(uint b, device const float4* twists, device const float4* poses, Bodies table,
                                constant StepParams& params, device const float* art, bool acceptsPick = true) {
    // Kinematic bodies keep their prescribed twist; gravity skips them, bodies with gravity
    // disabled and sleeping bodies.
    const bool asleep = SLEEP && art[A_SLP + b * 4u + 1u] > 0.5f;
    const uint flags = table.flags(int(b));
    if ((flags & 8u) != 0u) {
        return Twist{float3(0), float3(0)};
    }
#if HAS_FREE_ARMATURE
    const FreeRotor rotor = free_rotor(table, int(b));
#endif
    float3 v = twists[b * 2u].xyz
               + ((asleep || flags != 0u) ? float3(0) : world_gravity(params, poses, table.scene_f, int(b)) * params.dt);
    float3 w = twists[b * 2u + 1u].xyz;
    // Applied wrench: force and torque at the centre of mass, world frame.
    const device float* wrench = art + A_BF + b * 8u;
    const float3 force = float3(wrench[0], wrench[1], wrench[2]);
    const float3 moment = float3(wrench[4], wrench[5], wrench[6]);
#if HAS_FREE_ARMATURE
    if (rotor.active) {
        const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
        const float3x3 L = rotor_inverse_mass(table, int(b), rotor);
        const float3x3 A = rotor_inverse_inertia(table, int(b), R, rotor);
        const float3 oldV = twists[b * 2u].xyz;
        const float3 grav = flags == 0u && !asleep ? world_gravity(params, poses, table.scene_f, int(b)) : float3(0);
        const float3 transport = cross(w, oldV);
        const float3 F = force + table.mass(int(b)) * (grav - transport);
        const float3 torque = moment;
        v = oldV + params.dt * (L * F + transport);
        w += params.dt * (A * torque);
    } else
#endif
    if ((flags & 1u) == 0u
        && (any(force != float3(0)) || any(moment != float3(0)))) {
        const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
        v += force * table.inverse_mass(int(b)) * params.dt;
        w += R * (table.inverse_inertia(int(b)) * (transpose(R) * moment)) * params.dt;
    }
    const float3x3 I = table.inertia(int(b));
    const bool isotropic =
        I[0][0] == I[1][1] && I[1][1] == I[2][2] && I[0][1] == 0 && I[0][2] == 0 && I[1][2] == 0;
    if ((flags & 1u) == 0u && !isotropic && any(w != float3(0))) {
        const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
        float3x3 effective = I;
#if HAS_FREE_ARMATURE
        if (rotor.active)
            effective += rotated_diagonal(transpose(R) * rotor.axes, rotor.angular);
#endif
        w = R * steel_gyroscopic_velocity(I, effective, transpose(R) * w, params.dt);
    }
    if (acceptsPick && params.pick_target.w > 0.5f && uint(params.pick_local.w) == b) {
        const Twist pulled = free_body_pick(b, v, w, table, poses, params);
        v = pulled.linear;
        w = pulled.angular;
    }
    return Twist{v, w};
}
