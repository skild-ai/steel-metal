// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Compiled after BackwardTape.metal with BACKWARD_JOINTS equal to the moving tree size.
// Cache the differential of inverse dynamics at the contact-free acceleration.
// A direction is either a generalized pose tangent or an incoming velocity.
struct FreeParameters {
    float4 gravity; // w selects per-articulation gravity
    uint totalBodies, totalDofs, wrenches, iterations;
    float beta, gap, reach, cfm;
    float rootAngularDamping;
    uint newtonIntegrator;
};
struct FreeLink {
    int parent, child, type, dof;
};

kernel void free_joint_solve(constant Config& c [[buffer(0)]],
                             device const float* Lall [[buffer(1)]],
                             device const float* params [[buffer(2)]],
                             device const float* targets [[buffer(3)]],
                             device const float* q [[buffer(4)]],
                             device const float* v [[buffer(5)]],
                             device const float* vhat [[buffer(6)]],
                             device const int* coords [[buffer(7)]],
                             device float* response [[buffer(8)]],
                             device float4* slopes [[buffer(9)]],
                             device float* acceleration [[buffer(10)]],
                             constant FreeParameters& settings [[buffer(11)]],
                             device const float4* bodyCom [[buffer(12)]],
                             uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    uint base = w * N, size = c.worlds * N;
    device const float* L = Lall + w * N * N;
    device float* mobility = response + w * N * N;
    float predicted[N], impulse[N], invGain[N], desired[N], cap[N];
    float lower[N], upper[N], stopImpulse[N], lowerSlope[N], upperSlope[N];
    bool hasRows = false;
    for (int d = 0; d < N; ++d) {
        uint i = base + d;
        int coord = coords[i];
        float2 k = coord < 0 ? float2(0) : float2(params[size + i], params[2 * size + i]);
        float gain = k.y + c.dt * k.x, bound = params[3 * size + i];
        predicted[d] = vhat[i];
        impulse[d] = 0;
        invGain[d] = 0;
        cap[d] = 0;
        desired[d] = 0;
        lower[d] = -FLT_MAX;
        upper[d] = FLT_MAX;
        stopImpulse[d] = 0;
        lowerSlope[d] = upperSlope[d] = 0;
        if (gain > 0 && isfinite(bound) && bound > 0) {
            invGain[d] = 1 / (c.dt * gain);
            desired[d] = (k.x * (targets[i] - q[coord]) + k.y * targets[size + i]) / gain;
            cap[d] = c.dt * bound;
        } else if (coord >= 0 && isfinite(bound)) {
            float effort = k.x * (targets[i] - q[coord] - c.dt * v[i]) + k.y * (targets[size + i] - v[i]);
            if (abs(effort) >= abs(bound))
                k = 0;
        }
        if (coord >= 0) {
            float reach = settings.gap + settings.reach * c.dt * abs(vhat[i]);
            float l = q[coord] - params[5 * size + i], u = params[6 * size + i] - q[coord];
            if (l <= reach) {
                lowerSlope[d] = -(l < 0 ? settings.beta : 1) / c.dt;
                lower[d] = l * lowerSlope[d];
            }
            if (u <= reach) {
                upperSlope[d] = -(u < 0 ? settings.beta : 1) / c.dt;
                upper[d] = -u * upperSlope[d];
            }
        }
        if (invGain[d] > 0 || lower[d] > -FLT_MAX || upper[d] < FLT_MAX) {
            hasRows = true;
            float col[N] = {};
            col[d] = 1;
            inverse_mass(L, col);
            for (int j = 0; j < N; ++j)
                mobility[d * N + j] = col[j];
        }
        slopes[i] = float4(k, 0, 0);
        if (coord <= INT_MIN + 2) {
            slopes[i] = float4(0, 0, 1, -1);
        } else if (coord <= -2) {
            // The pose uses the undamped velocity. Newton damps the stored root velocity afterwards.
            float4 material = c.hasBodyDamping ? bodyCom[settings.totalBodies + w * c.bodies + (-2 - coord) / 6] : float4(-1, 0, 0, 0);
            float angular = material.x >= 0 ? material.x : (settings.newtonIntegrator ? settings.rootAngularDamping : 0.f);
            float rate = (-2 - coord) % 6 < 3 ? material.y : angular;
            slopes[i] = float4(0, 0, max(1 - rate * c.dt, 0.0f), -1);
        }
    }
    if (hasRows)
        for (uint pass = 0; pass < settings.iterations; ++pass) {
            // Native scalar stop rows precede the bounded implicit drives.
            for (int d = 0; d < N; ++d)
                if (lower[d] > -FLT_MAX || upper[d] < FLT_MAX) {
                    float diag = mobility[d * N + d] + settings.cfm;
                    float freeRate = predicted[d] - stopImpulse[d] * diag;
                    float next = (clamp(freeRate, lower[d], upper[d]) - freeRate) / diag;
                    float delta = next - stopImpulse[d];
                    stopImpulse[d] = next;
                    for (int j = 0; j < N; ++j)
                        predicted[j] += mobility[d * N + j] * delta;
                }
            for (int d = 0; d < N; ++d)
                if (invGain[d] > 0) {
                    float step =
                        (desired[d] - predicted[d] - invGain[d] * impulse[d]) / (mobility[d * N + d] + invGain[d]);
                    float next = clamp(impulse[d] + step, -cap[d], cap[d]);
                    float delta = next - impulse[d];
                    impulse[d] = next;
                    for (int j = 0; j < N; ++j)
                        predicted[j] += mobility[d * N + j] * delta;
                }
        }
    for (int d = 0; d < N; ++d) {
        acceleration[base + d] = (predicted[d] - v[base + d]) / c.dt;
        float4 k = slopes[base + d];
        if (invGain[d] > 0 && abs(impulse[d]) >= cap[d])
            k.xy = 0;
        if (stopImpulse[d] != 0) {
            k.z = stopImpulse[d] > 0 ? lowerSlope[d] : upperSlope[d];
            k.w = 1;
        }
        slopes[base + d] = k;
    }
}

// Active-set implicit derivative. The lower triangle factors H restricted to
// free coordinates. The upper triangle keeps each original coupling for the
// adjoint of a prescribed stop velocity.
kernel void free_effective_factor(constant Config& c [[buffer(0)]],
                                  device const float* Lall [[buffer(1)]],
                                  device const float* params [[buffer(2)]],
                                  device const float4* slopes [[buffer(3)]],
                                  device float* effective [[buffer(4)]],
                                  uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    uint base = w * N, size = c.worlds * N;
    device const float* L = Lall + w * N * N;
    device float* H = effective + w * N * N;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j <= i; ++j) {
            float h = 0;
            for (int k = i; k < N; ++k)
                h += L[k * N + i] * L[k * N + j];
            if (i != j)
                H[j * N + i] = h;
            if (slopes[base + i].w > 0 || slopes[base + j].w > 0)
                h = float(i == j);
            else if (i == j && isfinite(params[3 * size + base + i]) && params[3 * size + base + i] > 0) {
                float2 gain = slopes[base + i].xy;
                h += c.dt * (gain.y + c.dt * gain.x);
            }
            H[i * N + j] = h;
        }
    for (int i = N - 1; i >= 0; --i) {
        H[i * N + i] = sqrt(max(H[i * N + i], 1e-12f));
        for (int j = 0; j < i; ++j)
            H[i * N + j] /= H[i * N + i];
        for (int j = 0; j < i; ++j)
            for (int k = 0; k <= j; ++k)
                H[j * N + k] -= H[i * N + j] * H[i * N + k];
    }
}

// A SIMD group owns one matrix. Each dot product and each pivot update
// retains the scalar order; only independent matrix entries run in parallel.
#if BACKWARD_DOFS >= 8 && BACKWARD_DOFS <= 64
// One 32-lane threadgroup builds and factors one world's effective mass.
// Each matrix element follows the scalar kernel's accumulation order.
inline void factor_group(thread const Config& c,
                         device const float* Lall,
                         device const float* params,
                         device const float4* active,
                         device float* effective,
                         threadgroup float* H,
                         uint world,
                         uint lane) {
    uint base = world * N, size = c.worlds * N;
    device const float* L = Lall + world * N * N;
    device float* result = effective + world * N * N;
    for (int index = int(lane); index < N * N; index += 32) {
        int i = index / N, j = index % N;
        if (j > i)
            continue;
        float h = 0;
        for (int k = i; k < N; ++k)
            h += L[k * N + i] * L[k * N + j];
        if (i != j)
            result[j * N + i] = h;
        if (active[base + i].w > 0 || active[base + j].w > 0)
            h = float(i == j);
        else if (i == j && isfinite(params[3 * size + base + i]) && params[3 * size + base + i] > 0) {
            float2 gain = active[base + i].xy;
            h += c.dt * (gain.y + c.dt * gain.x);
        }
        H[index] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = N - 1; i >= 0; --i) {
        float diagonal = simd_broadcast(lane == 0 ? sqrt(max(H[i * N + i], 1e-12f)) : 0.0f, 0);
        if (lane == 0)
            result[i * N + i] = diagonal;
        for (int j = int(lane); j < i; j += 32) {
            float x = H[i * N + j] / diagonal;
            H[i * N + j] = x;
            result[i * N + j] = x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q = int(lane); q < i * i; q += 32) {
            int j = q / i, k = q % i;
            if (k <= j)
                H[j * N + k] -= H[i * N + j] * H[i * N + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void free_effective_factor_group(constant Config& c [[buffer(0)]],
                                        device const float* L [[buffer(1)]],
                                        device const float* params [[buffer(2)]],
                                        device const float4* active [[buffer(3)]],
                                        device float* effective [[buffer(4)]],
                                        uint world [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float H[N * N];
    Config local = c;
    factor_group(local, L, params, active, effective, H, world, lane);
}
#endif

struct MotionDual {
    float3 x, d;
};
inline MotionDual operator+(MotionDual a, MotionDual b) {
    return {a.x + b.x, a.d + b.d};
}
inline MotionDual operator-(MotionDual a, MotionDual b) {
    return {a.x - b.x, a.d - b.d};
}
inline MotionDual operator*(float k, MotionDual a) {
    return {k * a.x, k * a.d};
}
inline MotionDual mcross(MotionDual a, MotionDual b) {
    return {cross(a.x, b.x), cross(a.d, b.x) + cross(a.x, b.d)};
}
inline float mdot(MotionDual a, MotionDual b) {
    return dot(a.d, b.x) + dot(a.x, b.d);
}
inline float3 frotate(float4 q, float3 x) {
    return x + 2 * cross(q.xyz, cross(q.xyz, x) + q.w * x);
}
inline float4 compose_rotation(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
inline MotionDual moving_vector(float3 x, float3 theta) {
    return {x, cross(theta, x)};
}
inline float3 apply_inertia(float4 r, float3 principal, float3 x) {
    return frotate(r, principal * frotate(float4(-r.xyz, r.w), x));
}
inline MotionDual inertia_dual(float4 r, float3 principal, float3 theta, MotionDual x) {
    float3 y = apply_inertia(r, principal, x.x);
    return {y, cross(theta, y) + apply_inertia(r, principal, x.d - cross(theta, x.x))};
}
// Ball rates use the parent joint frame. For a D6 the linear axes precede
// an ordered product of rotations: each angular axis sees all prior angles.
inline int general_count(FreeLink t) {
    return t.type == 4 ? 3 : t.type / 128;
}
inline int general_linear(FreeLink t) {
    return t.type == 4 ? 0 : (t.type / 16) % 8;
}
inline void general_motion(FreeLink t,
                           int w,
                           int dq,
                           int dv,
                           float3 parentTheta,
                           device const packed_float3* S,
                           device const float* vel,
                           device const float* acceleration,
                           thread float3& theta,
                           thread float3& shift,
                           thread MotionDual& ja,
                           thread MotionDual& slide,
                           thread MotionDual& angularAcc,
                           thread MotionDual& slideAcc) {
    for (int k = 0; k < general_count(t); k++) {
        int d = t.dof + k, i = w * N + d;
        bool angular = k >= general_linear(t);
        MotionDual axis = moving_vector(S[2 * i + int(angular)], t.type == 4 ? parentTheta : theta);
        MotionDual rate = vel[i] * axis;
        if (dv == d)
            rate.d += axis.x;
        if (angular) {
            if (t.type != 4)
                angularAcc = angularAcc + mcross(ja, rate);
            ja = ja + rate;
            if (acceleration)
                angularAcc = angularAcc + acceleration[i] * axis;
            if (dq == d)
                theta += axis.x;
        } else {
            slide = slide + rate;
            if (acceleration)
                slideAcc = slideAcc + acceleration[i] * axis;
            if (dq == d)
                shift += axis.x;
        }
    }
}

struct LinkMotion {
    float3 theta;
    MotionDual w, angular, linear, force, moment, arm, separation, axis;
};

kernel void free_inverse_differential(constant Config& c [[buffer(0)]],
                                      device const FreeLink* tree [[buffer(1)]],
                                      device const Pose* poses [[buffer(2)]],
                                      device const float4* comWorld [[buffer(3)]],
                                      device const Pose* xc [[buffer(4)]],
                                      device const float4* com [[buffer(5)]],
                                      device const float* mass [[buffer(6)]],
                                      device const float4* principal [[buffer(7)]],
                                      device const packed_float3* S [[buffer(8)]],
                                      device const float* vel [[buffer(9)]],
                                      device const float* acceleration [[buffer(10)]],
                                      device const float* controls [[buffer(11)]],
                                      constant FreeParameters& p [[buffer(12)]],
                                      device const float4* gravity [[buffer(13)]],
                                      device const int* jointArt [[buffer(14)]],
                                      device float* columns [[buffer(15)]],
#if CONTACT_GEOMETRY
                                      device const float4* applied [[buffer(16)]],
#endif
                                      device const float* dofParams [[buffer(17)]],
                                      device const Pose* xp [[buffer(18)]],
                                      device const int* rootFlags [[buffer(19)]],
                                      uint id [[thread_position_in_grid]]) {
    const uint w = id / (2 * N), col = id % (2 * N);
    if (w >= c.worlds)
        return;
    const int dq = col < N ? int(col) : -1, dv = int(col) - N;
    const int first = w * BACKWARD_JOINTS;
    device float* result = columns + id * N;
    LinkMotion b[BACKWARD_JOINTS];
    const MotionDual zero = {float3(0), float3(0)};
    for (int j = 0; j < BACKWARD_JOINTS; ++j) {
        FreeLink t = tree[j];
        int body = w * c.bodies + t.child, d = t.dof, base = w * N + d;
        int parent = t.parent;
        float3 thetaP = parent < 0 ? float3(0) : b[parent].theta;
        MotionDual wp = parent < 0 ? zero : b[parent].w;
        MotionDual alphaP = parent < 0 ? zero : b[parent].angular;
        MotionDual aP = parent < 0 ? zero : b[parent].linear;
        MotionDual ja = zero, angularAcc = zero, slide = zero, slideAcc = zero;
        float3 theta = thetaP, shift = 0;
        MotionDual axis = zero;
        if (t.type == 3) {
            for (int k = 0; k < 3; ++k) {
                float3 lin = S[2 * (base + k)], ang = S[2 * (base + 3 + k) + 1];
                if (dq == d + 3 + k)
                    theta += ang;
                ja.x += ang * vel[base + 3 + k];
                if (dv == d + 3 + k)
                    ja.d += ang;
                angularAcc.x += ang * acceleration[base + 3 + k];
                aP.x += lin * acceleration[base + k];
            }
        } else if (t.type >= 4) {
            general_motion(t, w, dq, dv, thetaP, S, vel, acceleration, theta, shift, ja, slide, angularAcc, slideAcc);
        } else if (t.type == 1 || t.type == 0) {
            axis = moving_vector(S[2 * base + (t.type == 1)], thetaP);
            MotionDual rate = vel[base] * axis;
            if (dv == d)
                rate.d += axis.x;
            if (t.type == 1) {
                if (dq == d)
                    theta += axis.x;
                ja = rate;
                angularAcc = acceleration[base] * axis;
            } else {
                slide = rate;
                slideAcc = acceleration[base] * axis;
            }
        }
        float4 rot = poses[body].q;
        MotionDual arm = moving_vector(frotate(rot, com[body].xyz - xc[first + j].p.xyz), theta);
        MotionDual sep = zero;
        if (t.type != 3) {
            float3 r = comWorld[body].xyz - (parent < 0 ? float3(0) : comWorld[w * c.bodies + tree[parent].child].xyz);
            sep = {r, cross(thetaP, r - arm.x) + arm.d + shift};
            if (t.type == 0 && dq == d)
                sep.d += axis.x;
        }
        MotionDual wBody = wp + ja, alpha = alphaP + angularAcc + mcross(wp, ja);
        MotionDual rel = slide + mcross(ja, arm);
        MotionDual ac = aP + mcross(alphaP, sep) + mcross(wp, mcross(wp, sep)) + 2 * mcross(wp, rel)
                        + mcross(angularAcc, arm) + mcross(ja, mcross(ja, arm)) + slideAcc;
        // In the split kinetic integrator, convective acceleration and angular
        // momentum transport belong to the drift. The kick differentiates M(q)a.
        const bool linked = (rootFlags[jointArt[first + j]] & 8) != 0;
        if (linked) {
            alpha = alphaP + angularAcc;
            ac = aP + mcross(alphaP, sep) + mcross(angularAcc, arm) + slideAcc;
        }
        if (t.type == 3)
            ac = aP; // free coordinates use the root COM velocity
        MotionDual momentum = inertia_dual(rot, principal[body].xyz, theta, wBody);
        MotionDual moment = inertia_dual(rot, principal[body].xyz, theta, alpha);
        if ((rootFlags[jointArt[first + j]] & 2) != 0) {
            // Gyroscopic transport is in the Lie-Poisson drift. Only physical
            // drag and the drag-augmented inertia enter the preceding kick.
            float rate = c.hasBodyDamping && com[p.totalBodies + body].x >= 0 ? 0.f : p.rootAngularDamping;
            float x = c.dt * rate;
            float h = x < .01f ? c.dt * (.5f + x * (1.f / 12 - x*x / 720))
                               : (x / (1 - exp(-x)) - 1) / rate;
            moment = (1 + h * rate) * moment + rate * momentum;
        } else if (!linked) {
            moment = moment + mcross(wBody, momentum);
        }
        MotionDual force = mass[body] * ac;
        float3 g = p.gravity.w != 0 ? gravity[jointArt[first + j]].xyz : p.gravity.xyz;
        force.x -= mass[body] * principal[body].w * g;
#if CONTACT_GEOMETRY
        device const float4* load = applied + 5 * body;
        force.x -= load[0].xyz;
        moment.x -= load[1].xyz;
        moment.d -= load[2].xyz * theta.x + load[3].xyz * theta.y + load[4].xyz * theta.z;
#endif
        if (p.wrenches) {
            device const packed_float3* wrench = (device const packed_float3*)(controls + 3 * p.totalDofs);
            force.x -= float3(wrench[2 * body]);
            moment.x -= float3(wrench[2 * body + 1]);
        }
        b[j] = {theta, wBody, alpha, ac, force, moment, arm, sep, axis};
    }
    for (int j = BACKWARD_JOINTS - 1; j >= 0; --j) {
        FreeLink t = tree[j];
        LinkMotion s = b[j];
        int d = t.dof;
        if (t.type == 3) {
            for (int k = 0; k < 3; ++k) {
                result[d + k] = dot(float3(S[2 * (w * N + d + k)]), s.force.d);
                result[d + 3 + k] = dot(float3(S[2 * (w * N + d + 3 + k) + 1]), s.moment.d);
            }
        } else if (t.type >= 4) {
            float3 parentTheta = t.parent < 0 ? float3(0) : b[t.parent].theta, theta = parentTheta;
            for (int k = 0; k < general_count(t); k++) {
                bool angular = k >= general_linear(t);
                MotionDual axis = moving_vector(S[2 * (w * N + d + k) + int(angular)], theta);
                result[d + k] = mdot(axis, angular ? s.moment + mcross(s.arm, s.force) : s.force);
                if (t.type != 4 && angular && dq == d + k)
                    theta += axis.x;
            }
        } else if (t.type == 1) {
            result[d] = mdot(s.axis, s.moment + mcross(s.arm, s.force));
        } else if (t.type == 0)
            result[d] = mdot(s.axis, s.force);
        // Scalar spring displacement is q - springReference. Newton's
        // ball-joint update has no displacement spring.
        if ((t.type == 0 || t.type == 1) && dq == d)
            result[d] += dofParams[7 * p.totalDofs + w * N + d];
        if (t.type >= 128 && dq >= d && dq < d + general_count(t))
            result[dq] += dofParams[7 * p.totalDofs + w * N + dq];
        if (t.type == 4 && !p.newtonIntegrator && dq >= d && dq < d + 3) {
            float stiffness = dofParams[7 * p.totalDofs + w * N + d];
            if (stiffness > 0) {
                // Differentiate the principal rotation vector in the joint's left tangent frame.
                // The FK buffers retain the pre-step frames. The coordinate buffer
                // already holds the integrated state when contact capture runs.
                float4 parent = xp[first + j].q;
                if (t.parent >= 0)
                    parent = compose_rotation(poses[w * c.bodies + tree[t.parent].child].q, parent);
                float4 child = compose_rotation(poses[w * c.bodies + t.child].q, xc[first + j].q);
                float4 r = normalize(compose_rotation(float4(-parent.xyz, parent.w), child));
                if (r.w < 0) r = -r;
                float s = length(r.xyz);
                float halfAngle = atan2(s, r.w);
                float3 phi = s > 1e-7f ? r.xyz * (2 * halfAngle / s) : 2 * r.xyz;
                float3 axis = 0;
                axis[dq - d] = 1;
                float a = halfAngle < .01f ? 1.f / 12.f + halfAngle * halfAngle / 180.f
                    : (1 - halfAngle * r.w / s) / (4 * halfAngle * halfAngle);
                float3 firstCross = cross(phi, axis);
                float3 column = axis - .5f * firstCross + a * cross(phi, firstCross);
                for (int k = 0; k < 3; ++k) result[d + k] += stiffness * column[k];
            }
        }
        if (t.parent >= 0) {
            b[t.parent].force = b[t.parent].force + s.force;
            b[t.parent].moment = b[t.parent].moment + s.moment + mcross(s.separation, s.force);
        }
    }
    // Forward already included the implicit material diagonal in the mass
    // factor. Differentiate the material force on the right-hand side here.
    if (dv >= 0) {
        uint index = w * N + dv;
        float stiffness = dofParams[7 * p.totalDofs + index];
        result[dv] += max(dofParams[8 * p.totalDofs + index], 0.f) + (p.newtonIntegrator ? 0.f : c.dt * stiffness);
    }
}

// Negative coordinates encode a free root's body and axis. Its angular
// coordinates have no drive gains, so their two unused tape lanes hold the
// increment's vector and scalar. The z lane retains the velocity damping.
kernel void free_root_rotation(constant Config& c [[buffer(0)]],
                               device const int* coord [[buffer(1)]],
                               device const float* velocity [[buffer(2)]],
                               device float4* active [[buffer(3)]],
                               constant uint& newton [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= c.worlds * N
        || (coord[i] != INT_MIN && (coord[i] <= INT_MIN + 2 || coord[i] > -2 || (-2 - coord[i]) % 6 != 3)))
        return;
    float3 omega = float3(velocity[i], velocity[i + 1], velocity[i + 2]);
    float4 delta = normalize(float4(0.5f * c.dt * omega, 1));
    for (int axis = 0; axis < 3; ++axis) {
        active[i + axis].xy = newton ? float2(delta[axis], delta.w) : float2(c.dt * omega[axis], 0);
        // Preserve a sticking angular coordinate through rotation capture.
        int tag = (newton ? 2 : 5) + axis;
        active[i + axis].w = active[i + axis].w > 0 ? tag : -tag;
    }
}
