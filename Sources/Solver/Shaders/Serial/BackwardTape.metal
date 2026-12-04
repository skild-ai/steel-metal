// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;
constant int N = BACKWARD_DOFS;

// Local linearization in generalized tangent coordinates. N is the number of
// moving DOFs in a replica. All snapshots belong to one held control interval.
struct Config {
    uint worlds, bodies, probes, maxRows;
    float duration, dt, band, friction;
    float4 center, halfSize; // halfSize.w = 0 for a horizontal plane
    uint rigidRotations, hasBodyDamping, hasConstraintResponse;
};
struct Probe {
    float4 pointRadius;
    uint body;
    float share;
    uint2 padding;
};
struct Sample {
    float4 normalGap, velocityMass;
    float load;
    float tangentMass, share; // in the existing padding before impulse
    float4 impulse;           // accumulated world impulse xyz, latest substep impulse norm in w
};
struct Pose {
    float4 p, q;
};
struct Observed {
    int4 ids;
    float4 direction, pointA, pointB;
};

inline void inverse_mass(device const float* L, thread float* x) {
    for (int k = N - 1; k >= 0; --k) {
        x[k] /= L[k * N + k];
        for (int j = 0; j < k; ++j)
            x[j] -= L[k * N + j] * x[k];
    }
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < k; ++j)
            x[k] -= L[k * N + j] * x[j];
        x[k] /= L[k * N + k];
    }
}

kernel void backward_factors(constant Config& c [[buffer(0)]],
                          device const float* live [[buffer(1)]],
                          device const int4* block [[buffer(2)]],
                          device float* saved [[buffer(3)]],
                          uint id [[thread_position_in_grid]]) {
    uint w = id / (N * N);
    if (w >= c.worlds)
        return;
    int row = (id / N) % N, col = id % N;
    int4 b = block[w * N + row];
    saved[id] = (col >= b.y && col < b.y + b.z) ? live[b.x + (row - b.y) * b.z + col - b.y] : 0;
}

// Local PD slopes at the first state. Scalar finite-effort drives are
// approximated with a clipped PD law. Unactuated rotational bases have no gains.
kernel void backward_drives(constant Config& c [[buffer(0)]],
                         device const float* params [[buffer(1)]],
                         device const float* ctrl [[buffer(2)]],
                         device const float* q [[buffer(3)]],
                         device const float* v [[buffer(4)]],
                         device const int* coord [[buffer(5)]],
                         device float2* gain [[buffer(6)]],
                         device const int* wrapped [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
    uint total = c.worlds * N;
    if (i >= total)
        return;
    float2 k = float2(params[total + i], params[2 * total + i]);
    if (coord[i] < 0)
        k = 0;
    else {
        float cap = params[3 * total + i];
        float error = ctrl[i] - q[coord[i]];
        if (wrapped[i] && cap > 0)
            error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
        float requested = k.x * (error - c.dt * v[i]) + k.y * (ctrl[total + i] - v[i]);
        if (abs(requested) >= abs(cap))
            k = 0;
    }
    gain[i] = k;
}

// Distance and world-space outward normal at a spherical probe center.
inline float4 terrain(float3 point, constant Config& c) {
    if (c.halfSize.w == 0)
        return float4(0, 0, 1, point.z - c.center.z);
    float3 local = point - c.center.xyz;
    float3 d = abs(local) - c.halfSize.xyz;
    float3 s = select(float3(1), float3(-1), local < 0);
    float3 outside = max(d, 0.0f);
    float dist = length(outside);
    if (dist > 0)
        return float4(s * outside / dist, dist);
    uint k = d.x >= d.y && d.x >= d.z ? 0 : (d.y >= d.z ? 1 : 2);
    float3 n = 0;
    n[k] = s[k];
    return float4(n, d[k]);
}

kernel void backward_probes(constant Config& c [[buffer(0)]],
                         device const Probe* sites [[buffer(1)]],
                         device const Pose* poses [[buffer(2)]],
                         device const float4* origin [[buffer(3)]],
                         device const int* arts [[buffer(4)]],
                         device const int* bodyJoint [[buffer(5)]],
                         device const int* ancestor [[buffer(6)]],
                         device const int* starts [[buffer(7)]],
                         device const packed_float3* motion [[buffer(8)]],
                         device const float* vhat [[buffer(9)]],
                         device const float* L [[buffer(10)]],
                         device float4* jac [[buffer(11)]],
                         device Sample* samples [[buffer(12)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * c.probes)
        return;
    uint w = id / c.probes;
    Probe site = sites[id % c.probes];
    uint body = w * c.bodies + site.body;
    Pose pose = poses[body];
    float3 local = site.pointRadius.xyz;
    float3 point = pose.p.xyz + local + 2 * cross(pose.q.xyz, cross(pose.q.xyz, local) + pose.q.w * local);
    float3 arm = point - origin[arts[bodyJoint[body]]].xyz;
    float4 ng = terrain(point, c);
    ng.w -= site.pointRadius.w;
    float3 u = 0;
    float normalJ[N] = {};
    float2 tangentJ[N] = {};
    float3 axis = abs(ng.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 t1 = normalize(cross(ng.xyz, axis)), t2 = cross(ng.xyz, t1);
    device float4* J = jac + id * N;
    for (int d = 0; d < N; ++d)
        J[d] = 0;
    for (int j = bodyJoint[body]; j >= 0; j = ancestor[j]) {
        for (int d = starts[j]; d < starts[j + 1]; ++d) {
            float3 col = float3(motion[2 * d]) + cross(float3(motion[2 * d + 1]), arm);
            J[d - w * N] = float4(col, 0);
            normalJ[d - w * N] = dot(ng.xyz, col);
            tangentJ[d - w * N] = float2(dot(t1, col), dot(t2, col));
            u += col * vhat[d];
        }
    }
    device const float* factor = L + w * N * N;
    inverse_mass(factor, normalJ);
    float mobility = 0;
    for (int d = 0; d < N; ++d)
        mobility += dot(ng.xyz, J[d].xyz) * normalJ[d];
    samples[id].normalGap = ng;
    samples[id].velocityMass = float4(u, mobility > 1e-8f ? site.share / mobility : 0);
    // Whiten both tangent Jacobian rows with the same inverse-mass factor.
    // Their Gram matrix is the 2x2 tangential contact mobility.
    float xx = 0, xy = 0, yy = 0;
    for (int k = N - 1; k >= 0; --k) {
        float2 z = tangentJ[k] / factor[k * N + k];
        for (int j = 0; j < k; ++j)
            tangentJ[j] -= factor[k * N + j] * z;
        xx += z.x * z.x;
        xy += z.x * z.y;
        yy += z.y * z.y;
    }
    float maxMobility = 0.5f * (xx + yy + length(float2(xx - yy, 2 * xy)));
    samples[id].tangentMass = maxMobility > 0 ? 1.0f / maxMobility : 0;
    samples[id].share = site.share;
    samples[id].load = 0;
    samples[id].impulse = 0;
}

kernel void backward_load(constant Config& c [[buffer(0)]],
                       device const Probe* sites [[buffer(1)]],
                       device const Observed* rows [[buffer(2)]],
                       device const int* count [[buffer(3)]],
                       device const int* type [[buffer(4)]],
                       device const float* lambda [[buffer(5)]],
                       device Sample* samples [[buffer(6)]],
                       device const int* parent [[buffer(7)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * c.probes)
        return;
    uint w = id / c.probes;
    Probe p = sites[id % c.probes];
    int body = int(w * c.bodies + p.body);
    float load = 0;
    float3 impulse = 0;
    for (int i = 0; i < count[w]; ++i) {
        uint r = w * c.maxRows + i;
        if (type[r] != 0 && type[r] != 2)
            continue;
        int localNormal = type[r] == 2 ? parent[r] : i;
        if (localNormal < 0 || localNormal >= count[w])
            continue;
        int2 sides = rows[w * c.maxRows + uint(localNormal)].ids.xy;
        float sign = sides.x == body ? 1 : (sides.y == body ? -1 : 0);
        float3 value = sign * lambda[r] * rows[r].direction.xyz;
        impulse += value;
        if (type[r] == 0)
            load += max(0.0f, dot(value, samples[id].normalGap.xyz));
    }
    samples[id].load += p.share * load;
    samples[id].impulse = float4(samples[id].impulse.xyz + p.share * impulse, p.share * length(impulse));
}

// Returns the pullback to (relative velocity, signed gap) of the surrogate
// impulse. Its normal channel is also available to an impact/support reward.
inline float4 contact_pullback(Sample s, thread const Config& c, float3 seed, float normalSeed, float loadedShare) {
    float gap = s.normalGap.w, mass = s.velocityMass.w;
    if (gap >= c.band || mass == 0)
        return 0;
    float3 n = s.normalGap.xyz, v = s.velocityMass.xyz;
    float vn = dot(n, v);
    float t = saturate(gap / c.band);
    float gate = 1 - t * t * (3 - 2 * t), gateSlope = -6 * t * (1 - t) / c.band;
    // Smooth positive part of the closing speed including positional recovery.
    constexpr float softness = 0.03f, recovery = 0.25f;
    float a = -vn - recovery * gap / c.duration;
    float hyp = sqrt(a * a + softness * softness);
    float positive = 0.5f * (a + hyp), slope = 0.5f * (1 + a / hyp);
    float scale = mass * gate * slope;
    float virtualLoad = mass * gate * positive;
    float load = s.load > 0 ? s.load : virtualLoad;
    float3 vt = v - vn * n;
    // Limit the small-slip slope to one effective mass. Slip scale is frozen.
    float slip = max(0.03f, c.friction * load / mass);
    float denom = sqrt(dot(vt, vt) + slip * slip);
    float3 slipDir = vt / denom;
    float normalBar = normalSeed + dot(seed, n - c.friction * slipDir);
    float3 tangentSeed = seed - dot(seed, n) * n;
    float slipSlope = (c.friction * load / denom);
    if (s.load > 0)
        slipSlope = min(slipSlope, s.tangentMass * s.share / loadedShare);
    float3 vBar = -scale * normalBar * n - slipSlope * (tangentSeed - slipDir * dot(slipDir, tangentSeed));
    return float4(vBar, normalBar * (mass * gateSlope * positive - scale * recovery / c.duration));
}

// Advertise the optional split contraction to MLX bindings loading this shader.
#define STEEL_BACKWARD_SPLIT_COLUMNS 1
inline void contract_free_motion_column(uint w, int d, uint total, device const float* columns, device float* out) {
    float product = 0;
    for (int j = 0; j < N; ++j)
        product += columns[(w * 2 * N + d) * N + j] * out[4 * total + w * N + j];
    out[(d / N) * total + w * N + (d % N)] -= product;
}

// Shared by the serial command encoder and the MLX Metal stream.
// The sign records a sticking (+) or free (-) axis. The magnitude identifies
// a scalar stop (1), the three normalized-Euler axes (2..4), or exponential axes (5..7).
inline bool rotation_start(float tag) {
    return abs(tag) == 2 || abs(tag) == 5;
}
struct TapeRotation {
    float4 delta;
    float3 axisAngle;
    bool exponential;
};
inline TapeRotation tape_rotation(device const float4* axes) {
    float3 x = float3(axes[0].x, axes[1].x, axes[2].x);
    if (abs(axes[0].w) == 2) return {float4(x, axes[0].y), float3(0), false};
    float angle = length(x);
    float halfAngle = .5f * angle;
    float scale = angle > 1e-4f ? sin(halfAngle) / angle : .5f - angle * angle / 48;
    return {float4(x * scale, cos(halfAngle)), x, true};
}
// Jacobian of a left rotation increment wrt dt * angular velocity, or its transpose.
inline float3 rotation_rate(TapeRotation r, float3 x, bool transpose) {
    float sign = transpose ? -1.f : 1.f;
    if (!r.exponential) return r.delta.w * (r.delta.w * x + sign * cross(r.delta.xyz, x));
    float theta2 = dot(r.axisAngle, r.axisAngle);
    float a = .5f - theta2 / 24, b = 1.f / 6 - theta2 / 120;
    if (theta2 > .0025f) {
        float theta = sqrt(theta2);
        a = 2 * dot(r.delta.xyz, r.delta.xyz) / theta2;
        b = (1 - sin(theta) / theta) / theta2;
    }
    float3 first = cross(r.axisAngle, x);
    return x + sign * a * first + b * cross(r.axisAngle, first);
}

inline void backward_force_kick(Config c, uint w, device const float* H, device const float2* gains,
                                device const float4* freeGains, device const float* freeColumns,
                                const thread float* position, const thread float* kick, device float* out,
                                bool contractColumns) {
    uint base = w*N, total = c.worlds*N;
    float adj[N];
    // v_free = v + H^-1 * driveImpulse, H symmetric.
    for (int d = 0; d < N; ++d)
        adj[d] = freeGains && freeGains[base + d].w > 0 ? 0 : kick[d];
    inverse_mass(H, adj);
    for (int d = 0; d < N; ++d) {
        uint i = base + d;
        float forceBar = c.duration * adj[d];
        float2 k = freeGains ? ((freeGains[i].w < 0 || freeGains[i].w >= 2) ? float2(0) : freeGains[i].xy) : gains[i];
        out[i] = position[d] - k.x * forceBar;
        out[total + i] += kick[d] - (k.y + c.dt * k.x) * forceBar;
        out[2 * total + i] = k.x * forceBar;
        out[3 * total + i] = k.y * forceBar;
        out[4 * total + i] = forceBar;
    }
    if (freeColumns) {
        for (int d = 0; d < N; ++d)
            if (freeGains[base + d].w > 0) {
                float eta = kick[d];
                for (int j = 0; j < N; ++j)
                    if (j != d)
                        eta -= H[min(d, j) * N + max(d, j)] * (out[4 * total + base + j] / c.dt);
                if (freeGains[base + d].w == 1)
                    out[base + d] += freeGains[base + d].z * eta;
                out[total + base + d] -= eta;
            }
        if (contractColumns)
            for (int d = 0; d < 2 * N; ++d)
                contract_free_motion_column(w, d, total, freeColumns, out);
    }
}

// A persisted impulse is an additional output of the ordinary physics step.
// The impulse's input velocity cotangent goes through the very same force kick.
kernel void backward_impulse_force(constant Config& c [[buffer(0)]], const device float4* local [[buffer(1)]],
                                   const device float* effective [[buffer(2)]], const device float4* active [[buffer(3)]],
                                   const device float* columns [[buffer(4)]], device float* result [[buffer(5)]],
                                   uint id [[thread_position_in_grid]]) {
    uint w = id % c.worlds, slot = id / c.worlds, total = c.worlds*N;
    result += slot * 5 * total;
    local += id*N;
    float position[N], kick[N];
    for (int d=0; d<N; ++d) {
        position[d] = local[d].x;
        result[total+w*N+d] = local[d].y;
        kick[d] = local[d].z;
    }
    backward_force_kick(c,w,effective+w*N*N,nullptr,active,columns,position,kick,result,true);
}

inline void backward_vjp(thread const Config& c,
                      device const float* factors,
                      device const float4* jac,
                      device const Sample* samples,
                      device const float2* gains,
                      device const float* seeds,
                      device const float* impulseSeeds,
                      device const float* vectorSeeds,
                      device float* out,
                      uint w,
                      device const float* freeColumns = nullptr,
                      device const float* freeFactors = nullptr,
                      device const float4* freeGains = nullptr,
                      device const float2* contactRows = nullptr,
                      device const float* geometry = nullptr,
#if BACKWARD_CONTACT_FD
                      device const float* supportDifference = nullptr,
#endif
                      bool contractColumns = true, device const float4* rigid = nullptr,
                      device const float4* constraintResponse = nullptr) {
    if (w >= c.worlds)
        return;
    uint base = w * N, total = c.worlds * N;
    device const float* L = factors + w * N * N;
    // A held kick integrated with semi-implicit Euler over equal substeps.
    float drift = 0.5f * (c.duration + c.dt);
    float adj[N], kick[N], position[N];
    for (int d = 0; d < N; ++d) {
        position[d] = seeds[base + d];
        kick[d] = seeds[total + base + d] + drift * position[d];
        if (freeGains && freeGains[base + d].w < 0)
            kick[d] = freeGains[base + d].z * seeds[total + base + d] + drift * position[d];
    }
    // Pull rotation seeds back in world-left tangents.
    if (freeGains)
        for (int d = 0; d + 2 < N; ++d) {
            uint i = base + d;
            if (!rotation_start(freeGains[i].w))
                continue;
            TapeRotation r = tape_rotation(freeGains + i);
            float3 v = r.delta.xyz;
            float s = r.delta.w;
            float3 g = float3(position[d], position[d + 1], position[d + 2]);
            float3 crossed = cross(v, g);
            float3 prior = g + 2 * (cross(v, crossed) - s * crossed);
            float3 rate = c.dt * rotation_rate(r, g, true);
            for (int axis = 0; axis < 3; ++axis) {
                position[d + axis] = prior[axis];
                kick[d + axis] = freeGains[i + axis].z * seeds[total + i + axis] + rate[axis];
            }
        }
    for (uint r = 0; rigid && r < c.rigidRotations; ++r) {
        device const float4* record = rigid + 16 * (w * c.rigidRotations + r);
        int d = int(record[0].x);
        if (d < 0) continue;
        uint i = base + d;
        float3 translation(seeds[i-3], seeds[i-2], seeds[i-1]);
        float3 pose(seeds[i], seeds[i+1], seeds[i+2]);
        float3 rate(seeds[total+i], seeds[total+i+1], seeds[total+i+2]);
        float3 oldArm(record[1].w, record[6].w, record[11].w);
        float3 newArm(record[2].w, record[7].w, record[12].w);
        // Advance the COM and reconstruct the free joint's translation.
        pose -= cross(newArm, translation);
        float3 prior = cross(oldArm, translation);
        for (int k = 0; k < 3; ++k) {
            device const float4* a = record + 1 + 5*k;
            position[d+k] = prior[k] + dot(pose, a[0].xyz) + dot(rate, a[1].xyz);
            kick[d+k] = dot(pose, a[2].xyz) + dot(rate, a[3].xyz + a[4].xyz);
        }
    }
#if BACKWARD_CONTACT_FD
    // Contract with the post-solve velocity cotangent before any contact pullback.
    float supportSeeds[12] = {};
    if (supportDifference) {
        for (uint mode = 0; mode < 12; ++mode)
            for (uint d = 0; d < N; ++d)
                supportSeeds[mode] += supportDifference[(w * 12 + mode) * N + d] * kick[d];
    }
#endif
    if (!contactRows && c.probes > 0) {
        for (int d = 0; d < N; ++d)
            adj[d] = kick[d];
        inverse_mass(L, adj);
    }
    // Only the post-solve state seed goes through the contact projection.
    // Probe impulse losses below already differentiate incoming velocity.
    // The finite position and terminal solves have distinct targets. Each entry
    // maps one output speed to incoming pose, incoming speed and kicked speed.
    device const float4* solved = constraintResponse && c.hasConstraintResponse
                                    ? constraintResponse + w * 2 * N * N : nullptr;
    bool executed = solved && solved[0].w != 0;
    if (executed) {
        // A kinetic response includes final pose reconstruction in public
        // tangent coordinates. A bilateral response records solved speeds.
        bool finalPose = solved[0].w == 2;
        float scale = finalPose ? 1.f : c.dt;
        for (int d = 0; d < N; ++d) {
            float3 bar = 0;
            for (int k = 0; k < N; ++k)
                bar += scale * seeds[base+k] * solved[k*N+d].xyz
                       + seeds[total+base+k] * solved[(N+k)*N+d].xyz;
            position[d] = (finalPose ? 0.f : position[d]) + bar.x;
            kick[d] = bar.z;
            out[total + base + d] = bar.y;
        }
    } else if (contactRows) {
        device const float2* header = contactRows + w * (c.maxRows * (N + 1) + 1);
        float post[N];
        for (int d = 0; d < N; ++d)
            post[d] = kick[d];
        for (int k = int(header[0].x) - 1; k >= 0; --k) {
            device const float2* row = header + 1 + k * (N + 1);
            float impulseBar = 0;
            for (int d = 0; d < N; ++d)
                impulseBar += row[d].y * (header[0].y < 0 ? post[d] : kick[d]);
            for (int d = 0; d < N; ++d) {
                float constrained = row[d].x * impulseBar;
                kick[d] -= constrained;
                position[d] += row[N].x * constrained;
                if (geometry)
                    position[d] -= geometry[(w * c.maxRows + k) * N + d] * impulseBar;
            }
        }
    }
    // Each loaded site's normalized tangential damping has operator norm at
    // most its share. The sum can remove at most one incident velocity response.
    float loadedShare = 0;
    for (uint p = 0; p < c.probes; ++p) {
        Sample s = samples[w * c.probes + p];
        if (s.load > 0 && s.normalGap.w < c.band && s.velocityMass.w > 0)
            loadedShare += s.share;
    }
    loadedShare = max(1.0f, loadedShare);
    for (uint p = 0; p < c.probes; ++p) {
        uint id = w * c.probes + p;
        device const float4* J = jac + id * N;
        float3 impulseBar =
            vectorSeeds ? float3(vectorSeeds[id * 3], vectorSeeds[id * 3 + 1], vectorSeeds[id * 3 + 2]) : float3(0);
        if (!contactRows)
            for (int d = 0; d < N; ++d)
                impulseBar += J[d].xyz * adj[d];
        float4 pull = contact_pullback(samples[id], c, impulseBar, impulseSeeds[id], loadedShare);
        for (int d = 0; d < N; ++d) {
            kick[d] += dot(J[d].xyz, pull.xyz);
            position[d] += dot(J[d].xyz, samples[id].normalGap.xyz) * pull.w;
        }
    }
#if BACKWARD_CONTACT_FD
    if (supportDifference) {
        uint count = c.probes / 2;
        for (uint mode = 0; mode < 12; ++mode) {
            uint side = mode / 6, axis = mode % 6;
            for (uint site = side * count; site < (side + 1) * count; ++site) {
                device const float4* point = jac + (w * c.probes + site) * N;
                for (int d = 0; d < N; ++d) {
                    float contribution = (supportSeeds[mode] / float(count)) * point[d][axis % 3];
                    if (axis < 3)
                        position[d] += contribution;
                    else
                        kick[d] += contribution;
                }
            }
        }
    }
#endif
    for (int d=0; d<N; ++d) {
        uint i = base+d;
        out[total+i] = (executed ? out[total+i] : 0.f) + (c.duration-drift)*seeds[i];
    }
    backward_force_kick(c,w,freeFactors ? freeFactors+w*N*N : L,gains,freeGains,freeColumns,
                        position,kick,out,contractColumns);
}

kernel void backward_backward(constant Config& c [[buffer(0)]],
                           device const float* factors [[buffer(1)]],
                           device const float4* jac [[buffer(2)]],
                           device const Sample* samples [[buffer(3)]],
                           device const float2* gains [[buffer(4)]],
                           device const float* seeds [[buffer(5)]],
                           device const float* impulseSeeds [[buffer(6)]],
                           device float* out [[buffer(7)]],
                           uint w [[thread_position_in_grid]]) {
    Config local = c;
    backward_vjp(local, factors, jac, samples, gains, seeds, impulseSeeds, nullptr, out, w);
}

kernel void backward_backward_free(constant Config& c [[buffer(0)]],
                                device const float* factors [[buffer(1)]],
                                device const float4* jac [[buffer(2)]],
                                device const Sample* samples [[buffer(3)]],
                                device const float2* gains [[buffer(4)]],
                                device const float* seeds [[buffer(5)]],
                                device const float* normal [[buffer(6)]],
                                device float* out [[buffer(7)]],
                                device const float* columns [[buffer(8)]],
                                device const float* effective [[buffer(9)]],
                                device const float4* active [[buffer(10)]],
                                uint w [[thread_position_in_grid]]) {
    Config local = c;
    backward_vjp(local, factors, jac, samples, gains, seeds, normal, nullptr, out, w, columns, effective, active);
}

kernel void backward_backward_rows(constant Config& c [[buffer(0)]],
                                device const float* factors [[buffer(1)]],
                                device const float4* jac [[buffer(2)]],
                                device const Sample* samples [[buffer(3)]],
                                device const float2* gains [[buffer(4)]],
                                device const float* seeds [[buffer(5)]],
                                device const float* normal [[buffer(6)]],
                                device float* out [[buffer(7)]],
                                device const float* columns [[buffer(8)]],
                                device const float* effective [[buffer(9)]],
                                device const float4* active [[buffer(10)]],
                                device const float2* rows [[buffer(11)]],
                                uint w [[thread_position_in_grid]]) {
    Config local = c;
    backward_vjp(local, factors, jac, samples, gains, seeds, normal, nullptr, out, w, columns, effective, active, rows);
}

kernel void backward_backward_geometry(constant Config& c [[buffer(0)]],
                                    device const float* factors [[buffer(1)]],
                                    device const float4* jac [[buffer(2)]],
                                    device const Sample* samples [[buffer(3)]],
                                    device const float2* gains [[buffer(4)]],
                                    device const float* seeds [[buffer(5)]],
                                    device const float* normal [[buffer(6)]],
                                    device float* out [[buffer(7)]],
                                    device const float* columns [[buffer(8)]],
                                    device const float* effective [[buffer(9)]],
                                    device const float4* active [[buffer(10)]],
                                    device const float2* rows [[buffer(11)]],
                                    device const float* geometry [[buffer(12)]],
                                    device const float4* rigid [[buffer(13)]],
                                    device const float4* constraintResponse [[buffer(14)]],
                                    uint w [[thread_position_in_grid]]) {
    Config local = c;
    backward_vjp(local, factors, jac, samples, gains, seeds, normal, nullptr, out, w, columns, effective, active, rows,
              geometry,
#if BACKWARD_CONTACT_FD
              nullptr,
#endif
              true, rigid, constraintResponse);
}
