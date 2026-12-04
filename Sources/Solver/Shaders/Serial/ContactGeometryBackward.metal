// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The loaded step satisfies H du = df + d(J^T) lambda + J^T d(lambda).
// Differentiate this equation on Steel's realized drive/stop/contact branch.
kernel void contact_realized_drives(constant Config& c [[buffer(0)]],
                                    device const int* counts [[buffer(1)]],
                                    device const int* types [[buffer(2)]],
                                    device const int* meta [[buffer(3)]],
                                    device const float* jac [[buffer(4)]],
                                    device const float* lambda [[buffer(5)]],
                                    device const float* phi [[buffer(6)]],
                                    device const float* params [[buffer(7)]],
                                    device const float* vin [[buffer(8)]],
                                    device const float* vout [[buffer(9)]],
                                    device const int* coord [[buffer(10)]],
                                    device const float2* direct [[buffer(11)]],
                                    device float4* active [[buffer(12)]],
                                    device float* acceleration [[buffer(13)]],
                                    device const float4* com [[buffer(14)]],
                                    constant FreeParameters& settings [[buffer(15)]],
                                    constant uint& stride [[buffer(16)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= c.worlds * N)
        return;
    uint w = i / N, d = i % N, size = c.worlds * N;
    int motor = -1;
    float jointVelocitySlope = 0, stopMode = 0;
    bool ball = coord[i] <= INT_MIN + 2;
    if (!ball && coord[i] <= -2) {
        float4 material = c.hasBodyDamping ? com[settings.totalBodies + w * c.bodies + (-2 - coord[i]) / 6] : float4(-1, 0, 0, 0);
        float angular = material.x >= 0 ? material.x : (settings.newtonIntegrator ? settings.rootAngularDamping : 0.f);
        active[i] = float4(0, 0, max(1 - c.dt * ((-2 - coord[i]) % 6 < 3 ? material.y : angular), 0.f), -1);
    } else {
        for (int j = 0; j < counts[w]; ++j) {
            uint r = w * c.maxRows + j;
            int kind = types[r];
            if ((kind != 3 && kind != 4 && kind != 8 && kind != 10) || joint_row(jac, meta, r, d, w * N, stride) == 0)
                continue;
            if (kind == 8)
                motor = int(r);
            else if (kind == 10) {
                // An interior dry-friction impulse constrains the rate to zero.
                // At the bound the impulse is locally constant. Preserve any
                // position-limit slope already recorded on this coordinate.
                float bound = c.dt * params[9 * size + i];
                // Accumulating a saturated impulse can round one ULP inside the box.
                if (abs(lambda[r]) < nextafter(bound, 0.f))
                    stopMode = 1;
            } else if (lambda[r] > 1e-8f) {
                jointVelocitySlope = kind == 4 ? 0.f : -(phi[r] < 0 ? settings.beta : 1.f) / c.dt;
                stopMode = 1;
            }
        }
        float2 gain = direct[i];
        if (motor >= 0) {
            float impulse = lambda[motor], cap = c.dt * params[3 * size + i];
            gain = abs(impulse) < cap ? float2(params[size + i], params[2 * size + i]) : float2(0);
        }
        active[i] = ball ? float4(0, 0, 1, stopMode > 0 ? 1 : -1)
                         : float4(gain, jointVelocitySlope, stopMode);
    }
    acceleration[i] = (vout[i] - vin[i]) / c.dt;
}

// The surface point of a sphere on a plane is center minus radius times the
// world normal. Only the center lever rotates. Other witnesses use a material point.
inline float3 contact_material_lever(float3 lever, float3 normal, float radius) {
    return lever + radius * normal;
}

kernel void contact_wrenches(constant Config& c [[buffer(0)]],
                             device const int* counts [[buffer(1)]],
                             device const int* types [[buffer(2)]],
                             device const int* parent [[buffer(3)]],
                             device const float* lambda [[buffer(4)]],
                             device const float4* com [[buffer(5)]],
                             device const float* radii [[buffer(6)]],
                             device float4* output [[buffer(7)]],
                             device const Observed* observed [[buffer(9)]],
                             uint body [[thread_position_in_grid]]) {
    if (body >= c.worlds * c.bodies)
        return;
    uint w = body / c.bodies, first = w * c.maxRows;
    float3 force = 0, moment = 0, columns[3] = {};
    for (int j = 0; j < counts[w]; ++j) {
        uint r = first + j;
        if ((types[r] != normalRow && types[r] != tangentRow && types[r] != rollingRow && types[r] != spinRow
             && types[r] != torsionRow)
            || lambda[r] == 0)
            continue;
        Observed row = observed[r];
        float sign = row.ids.x == int(body) ? 1.f : (row.ids.y == int(body) ? -1.f : 0.f);
        if (sign == 0)
            continue;
        float3 load = sign * (lambda[r] / c.dt) * row.direction.xyz;
        if (row.ids.w != 0) {
            moment += load;
            continue;
        }
        float3 lever = (sign > 0 ? row.pointA.xyz : row.pointB.xyz) - com[body].xyz;
        uint normal = types[r] == 0 ? r : first + uint(parent[r]);
        float3 material = contact_material_lever(lever, sign * observed[normal].direction.xyz, radii[body % c.bodies]);
        force += load;
        moment += cross(lever, load);
        for (int k = 0; k < 3; ++k) {
            columns[k] += material * load[k];
            columns[k][k] -= dot(material, load);
        }
    }
    output[5 * body] = float4(force, 0);
    output[5 * body + 1] = float4(moment, 0);
    for (int k = 0; k < 3; ++k)
        output[5 * body + 2 + k] = float4(columns[k], 0);
}

struct WitnessMotion {
    float3 theta, displacement;
    MotionDual angular, linear;
};

inline void contact_motion(constant Config& c,
                           uint w,
                           uint col,
                           device const FreeLink* tree,
                           device const Pose* poses,
                           device const float4* comWorld,
                           device const Pose* xc,
                           device const float4* com,
                           device const packed_float3* S,
                           device const float* vel,
                           thread WitnessMotion* links) {
    int start = w * BACKWARD_JOINTS;
    const MotionDual zero = {float3(0), float3(0)};
    for (int j = 0; j < BACKWARD_JOINTS; ++j) {
        FreeLink t = tree[j];
        int body = w * c.bodies + t.child, base = w * N + t.dof;
        float3 tp = t.parent < 0 ? float3(0) : links[t.parent].theta, theta = tp;
        MotionDual wp = t.parent < 0 ? zero : links[t.parent].angular,
                   vp = t.parent < 0 ? zero : links[t.parent].linear;
        MotionDual ja = zero, slide = zero;
        float3 shift = 0, displacement = t.parent < 0 ? float3(0) : links[t.parent].displacement;
        MotionDual axis = zero;
        if (t.type == 3) {
            for (int k = 0; k < 3; ++k) {
                float3 lin = S[2 * (base + k)], ang = S[2 * (base + 3 + k) + 1];
                vp.x += lin * vel[base + k];
                if (int(col) == t.dof + k)
                    displacement += lin;
                ja.x += ang * vel[base + 3 + k];
                if (int(col) == t.dof + 3 + k)
                    theta += ang;
            }
        } else if (t.type >= 4) {
            MotionDual angularAcc = zero, slideAcc = zero;
            general_motion(t, w, int(col), -1, tp, S, vel, nullptr, theta, shift, ja, slide, angularAcc, slideAcc);
        } else if (t.type == 1 || t.type == 0) {
            axis = moving_vector(S[2 * base + (t.type == 1)], tp);
            if (t.type == 1) {
                ja = vel[base] * axis;
                if (int(col) == t.dof)
                    theta += axis.x;
            } else
                slide = vel[base] * axis;
        }
        MotionDual vc = vp;
        MotionDual arm = moving_vector(frotate(poses[body].q, com[body].xyz - xc[start + j].p.xyz), theta);
        if (t.type != 3) {
            float3 r =
                comWorld[body].xyz - (t.parent < 0 ? float3(0) : comWorld[w * c.bodies + tree[t.parent].child].xyz);
            MotionDual sep = {r, cross(tp, r - arm.x) + arm.d + shift};
            if (t.type == 0 && int(col) == t.dof)
                sep.d += axis.x;
            displacement += sep.d;
            vc = vp + mcross(wp, sep) + slide + mcross(ja, arm);
        } else {
            displacement += arm.d;
        }
        links[j] = {theta, displacement, wp + ja, vc};
    }
}

// At fixed post-solve generalized velocity, differentiate each active constraint's
// witness velocity with respect to the incoming pose, including the kinetic tree.
kernel void contact_velocity_columns(constant Config& c [[buffer(0)]],
                                     device const FreeLink* tree [[buffer(1)]],
                                     device const Pose* poses [[buffer(2)]],
                                     device const float4* comWorld [[buffer(3)]],
                                     device const Pose* xc [[buffer(4)]],
                                     device const float4* com [[buffer(5)]],
                                     device const packed_float3* S [[buffer(6)]],
                                     device const float* vel [[buffer(7)]],
                                     device const int* bodyJoint [[buffer(8)]],
                                     device const float* radii [[buffer(9)]],
                                     device const float2* basis [[buffer(10)]],
                                     device const float4* sources [[buffer(11)]],
                                     device float* columns [[buffer(12)]],
                                     device const int* parentRow [[buffer(13)]],
                                     device const Observed* observed [[buffer(14)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i >= c.worlds * N)
        return;
    uint w = i / N, col = i % N, first = w * c.maxRows;
    int count = int(basis[w * (c.maxRows * (N + 1) + 1)].x);
    if (count == 0)
        return;
    WitnessMotion links[BACKWARD_JOINTS];
    contact_motion(c, w, col, tree, poses, comWorld, xc, com, S, vel, links);
    for (int k = 0; k < count; ++k) {
        float4 src = sources[w * c.maxRows + k];
        float result = 0;
        for (int slot = 0; slot < 2; ++slot) {
            if (src[slot + 2] == 0)
                continue;
            uint r = first + uint(src[slot]);
            Observed row = observed[r];
            uint normal = src.y == src.x ? r : first + uint(parentRow[r]);
            for (int side = 0; side < 2; ++side) {
                int body = row.ids[side];
                if (body < int(w * c.bodies) || body >= int((w + 1) * c.bodies))
                    continue;
                int link = bodyJoint[body % c.bodies];
                if (link < 0)
                    continue;
                float sign = side == 0 ? 1.f : -1.f;
                WitnessMotion m = links[link];
                if (row.ids.w != 0) {
                    result += src[slot + 2] * sign * dot(row.direction.xyz, m.angular.d);
                    continue;
                }
                float3 lever = (side == 0 ? row.pointA.xyz : row.pointB.xyz) - comWorld[body].xyz;
                float3 material =
                    contact_material_lever(lever, sign * observed[normal].direction.xyz, radii[body % c.bodies]);
                float3 dv = m.linear.d + cross(m.angular.d, lever) + cross(m.angular.x, cross(m.theta, material));
                result += src[slot + 2] * sign * dot(row.direction.xyz, dv);
            }
        }
        columns[(w * c.maxRows + k) * N + col] = result;
    }
}

// Response of the existing row derivative to a uniform vertical displacement
// or incident translation of one support. Used to remove this same partial
// before inserting the finite difference. Other rows still participate.
kernel void contact_analytic_support_modes(constant Config& c [[buffer(0)]],
                                           device const float2* tape [[buffer(1)]],
                                           device const float4* sources [[buffer(2)]],
                                           device const Probe* sites [[buffer(3)]],
                                           device float* output [[buffer(4)]],
                                           device const Observed* rows [[buffer(5)]],
                                           constant uint& extendedOnly [[buffer(6)]],
                                           device const float2* selected [[buffer(7)]],
                                           constant uint& capacity [[buffer(8)]],
                                           uint id [[thread_position_in_grid]]) {
    uint w = id / 12, axis = id % 6, side = id % 12 / 6;
    if (w >= c.worlds)
        return;
    if (extendedOnly && selected[w * (1 + capacity * (N + 1))].y < 0)
        return;
    int body = int(w * c.bodies + sites[side == 0 ? 0 : c.probes - 1].body);
    device const float2* header = tape + w * (c.maxRows * (N + 1) + 1);
    float v[N] = {};
    for (int k = 0; k < int(header[0].x); k++) {
        float4 s = sources[w * c.maxRows + k];
        device const float2* row = header + 1 + k * (N + 1);
        float3 direction = 0;
        for (int i = 0; i < 2; i++) {
            if (s[i + 2] == 0 || s[i] < 0)
                continue;
            Observed r = rows[w * c.maxRows + uint(s[i])];
            if (r.ids.w != 0)
                continue; // Angular-only rows have no incident translation.
            float sign = float(r.ids.x == body) - float(r.ids.y == body);
            direction += s[i + 2] * sign * r.direction.xyz;
        }
        float residual = axis < 3 ? row[N].x * direction[axis] : -direction[axis - 3];
        for (int d = 0; d < N; d++)
            residual -= row[d].x * v[d];
        for (int d = 0; d < N; d++)
            v[d] += row[d].y * residual;
    }
    for (int d = 0; d < N; d++)
        output[id * N + d] = v[d];
}
