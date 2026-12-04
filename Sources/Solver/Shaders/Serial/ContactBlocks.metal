// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Per-witness normal complementarity and conditional Coulomb friction. All
// witnesses in a world couple through the same drive-effective articulated
// mass.
struct BlockSite {
    int4 key;
    int4 ids;                // endpoint bodies (world-local), birth flag, real slot
    float4 a, b;             // body-local witnesses, including round thickness
    float4 normal;           // away from B, mu
    float4 radii;            // sphere radii for the material lever, per endpoint
    float4 anchorA, anchorB; // material points in body frames
    float4 offset;           // hard tangential displacement and normal compliance
    float4 warm;             // matched hard impulse in witness coordinates; w marks an emitted normal
    float4 settings;         // energy per witness, anchor coefficient / dt
};
struct BlockLayout {
    uint points, slots;
    float beta, dt;
    uint sharedNormal, sharedTangent;
};

inline float3 block_rotate(float4 q, float3 x) {
    return x + 2 * cross(q.xyz, cross(q.xyz, x) + q.w * x);
}
inline float3 block_point(int body, float3 x, device const Pose* poses) {
    return body < 0 ? x : poses[body].p.xyz + block_rotate(poses[body].q, x);
}
struct BlockContactRecord {
    int4 key;
    float4 a, b, normal;
};
struct BlockAnchor {
    float4 localA, localB, normal;
    int4 key;
    ulong generation;
    int ordinal;
    uint retained;
};
struct BlockPackLayout {
    uint points, shapes, pairs, stride;
    float energy, gain, materialAnchor, friction;
    ulong generation;
};
inline bool block_key_less(int4 a, int4 b) {
    return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.w < b.w;
}
inline float3 block_local(int body, float3 x, device const Pose* poses) {
    if (body < 0)
        return x;
    Pose p = poses[body];
    return block_rotate(float4(-p.q.xyz, p.q.w), x - p.p.xyz);
}

// One SIMD group packs each world. Preserve stream order for equal keys so
// contact slots and persistent friction anchors remain deterministic.
kernel void block_pack_sites(constant Config& c [[buffer(0)]],
                             device const uint* header [[buffer(1)]],
                             device const int* pairWorld [[buffer(2)]],
                             device const uint* pairCounts [[buffer(3)]],
                             device const BlockContactRecord* records [[buffer(4)]],
                             device const uint2* shapes [[buffer(5)]],
                             device const Pose* poses [[buffer(6)]],
                             device const BlockAnchor* previous [[buffer(7)]],
                             device BlockSite* sites [[buffer(8)]],
                             device BlockAnchor* fresh [[buffer(9)]],
                             device BlockAnchor* lineage [[buffer(10)]],
                             device uint* invalid [[buffer(11)]],
                             constant BlockPackLayout& l [[buffer(12)]],
                             uint w [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
    sites += w * l.points;
    fresh += w * l.points;
    previous += w * l.points;
    lineage += w * l.points;
    uint n = 0;
    bool bad = header[0] != header[1] || header[2] != 0 || header[0] > l.pairs;
    // Stage record indices and keys in the output scratch before filling anchors.
    for (uint tile = 0; !bad && tile < header[0]; tile += 32) {
        uint pair = tile + lane;
        uint count = pair < header[0] && pairWorld[pair] == int(w) ? pairCounts[pair] : 0;
        if (simd_any(count > l.stride || count > l.points)) {
            bad = true;
            break;
        }
        uint total = simd_sum(count);
        if (total > l.points - n) {
            bad = true;
            break;
        }
        uint start = n + simd_prefix_exclusive_sum(count);
        for (uint j = 0; j < count; ++j) {
            uint index = pair * l.stride + j;
            fresh[start + j].ordinal = int(index);
            fresh[start + j].key = records[index].key;
        }
        n += total;
    }
    simdgroup_barrier(mem_flags::mem_device);
    bool invalidRecord = false;
    for (uint i = lane; i < n; i += 32) {
        BlockContactRecord r = records[fresh[i].ordinal];
        float norm = dot(r.normal.xyz, r.normal.xyz);
        if (r.key.z != int(w) || any(r.key.xy < -1) || any(r.key.xy >= int(l.shapes))
            || !all(isfinite(r.a)) || !all(isfinite(r.b)) || !all(isfinite(r.normal))
            || r.normal.w < 0 || abs(norm - 1) >= .001f) {
            invalidRecord = true;
            continue;
        }
        int2 bodies = int2(-1);
        float2 radii = 0;
        for (uint j = 0; j < 2; ++j) {
            if (r.key[j] < 0) continue;
            uint2 shape = shapes[r.key[j]];
            bodies[j] = as_type<int>(shape.x);
            radii[j] = as_type<float>(shape.y);
        }
        if (any(bodies < -1) || any(bodies >= int(c.bodies))) {
            invalidRecord = true;
            continue;
        }
        BlockSite site = {};
        site.key = r.key;
        site.ids = int4(bodies, 0, 1);
        site.a = r.a;
        site.b = r.b;
        site.normal = float4(-r.normal.xyz, l.friction * r.normal.w);
        site.radii.xy = radii;
        uint rank = 0, featureCount = 0;
        for (uint j = 0; j < n; ++j) {
            int4 key = fresh[j].key;
            bool samePair = all(key.xy == r.key.xy);
            rank += uint(block_key_less(key, r.key) || (samePair && key.w == r.key.w && j < i));
            featureCount += uint(samePair);
        }
        site.settings = float4(l.energy / float(featureCount), l.gain, l.materialAnchor, 0);
        sites[rank] = site;
    }
    bad |= simd_any(invalidRecord);
    if (lane == 0) invalid[w] = uint(bad);
    if (bad) n = 0;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint p = lane; p < n; p += 32) {
        device BlockSite& s = sites[p];
        int a = s.ids.x < 0 ? -1 : int(w * c.bodies) + s.ids.x;
        int b = s.ids.y < 0 ? -1 : int(w * c.bodies) + s.ids.y;
        float3 normal = s.normal.xyz;
        float3 mid = .5f * (block_point(a, s.a.xyz, poses) + block_point(b, s.b.xyz, poses)
                           + (s.b.w - s.a.w) * normal);
        BlockAnchor current = {float4(block_local(a, mid, poses), 0), float4(block_local(b, mid, poses), 0),
                               float4(normal, 0), s.key, l.generation, int(w * l.points + p), 1};
        BlockAnchor anchor = {};
        for (uint j = 0; j < l.points; ++j) {
            BlockAnchor candidate = previous[j];
            if (candidate.retained && all(candidate.key == s.key))
                anchor = candidate;
        }
        if (dot(anchor.normal.xyz, normal) <= .9f)
            anchor = BlockAnchor{};
        fresh[p] = current;
        lineage[p] = anchor;
        if (!anchor.retained)
            anchor = current;
        s.anchorA = anchor.localA;
        s.anchorB = anchor.localB;
        s.ids.z = int(lineage[p].retained);
    }
    for (uint p = n + lane; p < l.points; p += 32) {
        sites[p] = BlockSite{};
        fresh[p] = BlockAnchor{};
        lineage[p] = BlockAnchor{};
    }
}

kernel void block_retain_anchors(constant Config& c [[buffer(0)]],
                                  device const int* status [[buffer(1)]],
                                  device const BlockAnchor* fresh [[buffer(2)]],
                                  device BlockAnchor* lineage [[buffer(3)]],
                                  device BlockAnchor* anchors [[buffer(4)]],
                                  constant BlockLayout& l [[buffer(5)]],
                                  uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * l.points)
        return;
    int state = status[id];
    BlockAnchor old = state & 1 ? lineage[id] : BlockAnchor{};
    lineage[id] = old;
    BlockAnchor next = {};
    if (state & 2) {
        next = old.retained ? old : fresh[id];
        if ((state & 1) && !old.retained) {
            // The hard friction patch was born before this recording.
            next.generation = 0;
            next.ordinal = 0;
        }
    }
    anchors[id] = next;
}

inline float3 block_basis_reference(float3 normal) {
    return abs(normal.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0);
}

inline float3 block_axis(float3 normal, int axis) {
    float3 t = normalize(cross(block_basis_reference(normal), normal));
    return axis == 0 ? normal : (axis == 1 ? t : cross(normal, t));
}
kernel void block_witnesses(constant Config& c [[buffer(0)]],
                            device const BlockSite* sites [[buffer(1)]],
                            device const Pose* poses [[buffer(2)]],
                            device const float4* origins [[buffer(3)]],
                            device const int* arts [[buffer(4)]],
                            device const int* joints [[buffer(5)]],
                            device const int* parents [[buffer(6)]],
                            device const int* starts [[buffer(7)]],
                            device const packed_float3* motion [[buffer(8)]],
                            device float2* basis [[buffer(9)]],
                            device float* poseRows [[buffer(10)]],
                            device float* birth [[buffer(11)]],
                            constant BlockLayout& l [[buffer(12)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * l.points)
        return;
    uint w = id / l.points, p = id % l.points, nrows = l.slots;
    BlockSite site = sites[id];
    device float2* row = basis + w * (1 + nrows * (N + 1)) + 1 + 3 * p * (N + 1);
    device float* geo = poseRows + (w * nrows + 3 * p) * N;
    device float* reference = birth + id * 6 * N;
    for (int k = 0; k < 3; k++) {
        for (int j = 0; j < N; j++) {
            row[k * (N + 1) + j] = 0;
            geo[k * N + j] = 0;
        }
        row[k * (N + 1) + N] = 0;
    }
    for (int j = 0; j < 6 * N; j++)
        reference[j] = 0;
    if (!site.ids.w)
        return;
    int bodies[2] = {site.ids.x, site.ids.y};
    for (int z = 0; z < 2; z++)
        if (bodies[z] >= 0)
            bodies[z] += w * c.bodies;
    float3 n = site.normal.xyz;
    float3 a = block_point(bodies[0], site.a.xyz, poses) - site.a.w * n;
    float3 b = block_point(bodies[1], site.b.xyz, poses) + site.b.w * n;
    float3 mid = .5f * (a + b);
    float3 aa = block_point(bodies[0], site.anchorA.xyz, poses), ab = block_point(bodies[1], site.anchorB.xyz, poses);
    for (int s = 0; s < 2; s++) {
        int body = bodies[s];
        if (body < 0)
            continue;
        float sign = s == 0 ? 1.f : -1.f;
        float3 origin = origins[arts[joints[body]]].xyz;
        for (int j = joints[body]; j >= 0; j = parents[j])
            for (int dof = starts[j]; dof < starts[j + 1]; dof++) {
                int d = dof - int(w) * N;
                float3 v = motion[2 * dof], omega = motion[2 * dof + 1];
                float3 incidentPoint = s == 0 ? a : b;
                float3 midpointJac = v + cross(omega, mid - origin);
                float3 surfaceJac = v + cross(omega, incidentPoint - origin);
                float3 surfaceMotion = surfaceJac + cross(omega, sign * site.radii[s] * n);
                float3 material = v + cross(omega, (s == 0 ? aa : ab) - origin);
                for (int k = 0; k < 3; k++) {
                    float3 dir = block_axis(n, k);
                    float3 jac = (k == 0 ? l.sharedNormal : l.sharedTangent) ? midpointJac : surfaceJac;
                    row[k * (N + 1) + d].x += sign * dot(dir, jac);
                    if (k > 0)
                        geo[k * N + d] += sign * site.settings.y * dot(dir, material);
                }
                // At birth both anchors share the midpoint. Localizing that point
                // differentiates the midpoint and the inverse pose of each endpoint.
                for (int z = 0; z < 2; z++) {
                    float3 local = .5f * surfaceMotion - (s == z ? midpointJac : float3(0));
                    if (bodies[z] >= 0) {
                        float4 q = poses[bodies[z]].q;
                        local = block_rotate(float4(-q.xyz, q.w), local);
                    }
                    for (int k = 0; k < 3; k++)
                        reference[(3 * z + k) * N + d] += local[k];
                }
            }
    }
    row[N].y = dot(n, a - b);
    for (int k = 1; k < 3; k++)
        row[k * (N + 1) + N].y = site.settings.y * dot(block_axis(n, k), site.offset.xyz);
}

// Apply (LᵀL)⁻¹ in the output lane. Incident motion uses contiguous scalars;
// contact responses use component y of each (Jacobian, response) pair.
template <uint stride> inline void block_inverse_mass(device const float* L, device float* x) {
    for (int k = N - 1; k >= 0; --k) {
        x[stride * k] /= L[k * N + k];
        for (int j = 0; j < k; ++j)
            x[stride * j] -= L[k * N + j] * x[stride * k];
    }
    for (int k = 0; k < N; ++k) {
        float value = x[stride * k];
        for (int j = 0; j < k; ++j)
            value -= L[k * N + j] * x[stride * j];
        x[stride * k] = value / L[k * N + k];
    }
}

// The hard motor/contact solution supplies incident motion, holding the
// realized motor and stop branch. Only the hard contact impulses are removed.
kernel void block_incident(constant Config& c [[buffer(0)]],
                           device const int* counts [[buffer(1)]],
                           device const int* types [[buffer(2)]],
                           device const int* meta [[buffer(3)]],
                           device const float* jac [[buffer(4)]],
                           device const float* lambda [[buffer(5)]],
                           device const float* factor [[buffer(6)]],
                           device const float4* active [[buffer(7)]],
                           device const float* velocity [[buffer(8)]],
                           device float* incident [[buffer(9)]],
                           constant uint& stride [[buffer(10)]],
                           uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    device float* force = incident + w * N;
    for (int j = 0; j < N; j++)
        force[j] = 0;
    for (int i = 0; i < counts[w]; i++) {
        uint r = w * c.maxRows + i;
        int kind = types[r];
        if (kind != 0 && kind != 2 && kind != 11 && kind != 12 && kind != 14)
            continue;
        for (int j = 0; j < N; j++)
            force[j] += joint_row(jac, meta, r, j, w * N, stride) * lambda[r];
    }
    for (int j = 0; j < N; j++)
        if (active[w * N + j].w > 0)
            force[j] = 0;
    block_inverse_mass<1>(factor + w * N * N, force);
    for (int j = 0; j < N; j++)
        incident[w * N + j] = velocity[w * N + j] - force[j];
}

#if BACKWARD_DOFS >= 8 && BACKWARD_DOFS <= 64
kernel void block_incident_group(constant Config& c [[buffer(0)]],
                           device const int* counts [[buffer(1)]],
                           device const int* types [[buffer(2)]],
                           device const int* meta [[buffer(3)]],
                           device const float* jac [[buffer(4)]],
                           device const float* lambda [[buffer(5)]],
                           device const float* factor [[buffer(6)]],
                           device const float4* active [[buffer(7)]],
                           device const float* velocity [[buffer(8)]],
                           device float* incident [[buffer(9)]],
                           constant uint& stride [[buffer(10)]],
                           uint w [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float x[N];
    device const float* L = factor + w * N * N;
    for (int j = int(lane); j < N; j += 32) {
        float force = 0;
        for (int i = 0; i < counts[w]; ++i) {
            uint r = w * c.maxRows + i;
            int kind = types[r];
            if (kind == 0 || kind == 2 || kind == 11 || kind == 12 || kind == 14)
                force += joint_row(jac, meta, r, j, w * N, stride) * lambda[r];
        }
        x[j] = active[w * N + j].w > 0 ? 0 : force;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = N - 1; k >= 0; --k) {
        float pivot = simd_broadcast(lane == uint(k % 32) ? x[k] / L[k * N + k] : 0.0f, ushort(k % 32));
        if (lane == uint(k % 32))
            x[k] = pivot;
        for (int j = int(lane); j < k; j += 32)
            x[j] -= L[k * N + j] * pivot;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Eliminating one pivot at a time preserves the scalar sum order.
    for (int k = 0; k < N; ++k) {
        float pivot = simd_broadcast(lane == uint(k % 32) ? x[k] / L[k * N + k] : 0.0f, ushort(k % 32));
        if (lane == uint(k % 32))
            incident[w * N + k] = velocity[w * N + k] - pivot;
        for (int j = k + 1 + int(lane); j < N; j += 32)
            x[j] -= L[j * N + k] * pivot;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#endif

kernel void block_responses(constant Config& c [[buffer(0)]],
                            device float2* basis [[buffer(1)]],
                            device const float* factor [[buffer(2)]],
                            device const float4* active [[buffer(3)]],
                            device const float* freeVelocity [[buffer(4)]],
                            device const BlockSite* sites [[buffer(5)]],
                            device float* bias [[buffer(6)]],
                            constant BlockLayout& l [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
    uint count = 3 * l.points, w = id / count, k = id % count;
    if (w >= c.worlds)
        return;
    device float2* row = basis + w * (1 + l.slots * (N + 1)) + 1 + k * (N + 1);
    float incoming = 0;
    for (int j = 0; j < N; j++) {
        row[j].y = active[w * N + j].w > 0 ? 0.f : row[j].x;
        incoming += row[j].x * freeVelocity[w * N + j];
    }
    block_inverse_mass<2>(factor + w * N * N, reinterpret_cast<device float*>(row) + 1);
    float mobility = 0;
    for (int j = 0; j < N; j++) {
        mobility += row[j].x * row[j].y;
    }
    float offset = row[N].y;
    if (k % 3 == 0) {
        float width = l.dt * sqrt(max(mobility, 1.e-9f) * sites[id / 3].settings.x);
        float t = offset / width;
        float soft = max(offset, 0.f) + width * (log(1.f + exp(-abs(t))) - log(2.f));
        float slope = (l.beta + (1 - l.beta) / (1 + exp(-t))) / l.dt;
        row[N].x = -slope;
        offset = (l.beta * offset + (1 - l.beta) * soft) / l.dt;
    }
    bias[id] = incoming + offset;
}

// The normal impulse n and normal slack s satisfy n*s=e. For the
// conditional disk of radius r=mu*n, the primal cone (r,t) and dual
// cone (eta,v_t) satisfy (r*eta+t·v_t, r*v_t+eta*t)=(2e,0).
// Keeping the dual cone scalar independent avoids division by the vanishing
// slack at a sliding contact. Each Newton step eliminates it locally.
inline void contact_barrier(threadgroup float*) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
inline void contact_barrier(device float*) {
    simdgroup_barrier(mem_flags::mem_device);
}

template <typename P> struct ContactWorkspace {
    int k;
    // Each scalar triplet stores the dual cone scalar, its Newton direction, and its elimination RHS.
    P W, A, p, v, dp, dv, mismatch, scalar, pivot, bestP, bestV, bestEta;
    ContactWorkspace(int count, P store)
        : k(count), W(store), A(W + k * k), p(A + k * k), v(p + k), dp(v + k), dv(dp + k), mismatch(dv + k),
          scalar(mismatch + k), pivot(scalar + k), bestP(pivot + k), bestV(bestP + k), bestEta(bestV + k) {}
};
template <typename P> inline float3 contact_vec(P p, int i) {
    return float3(p[i], p[i + 1], p[i + 2]);
}
template <typename P> inline void contact_put(P p, int i, float3 v) {
    for (int d = 0; d < 3; d++)
        p[i + d] = v[d];
}

// Q multiplies the free-velocity differential in the reduced three impulse equations.
inline float3 contact_compliance(float3 p, float mu, float3 z) {
    float r = mu * p.x;
    if (r == 0)
        return float3(p.x * z.x, 0, 0);
    float2 t = p.yz / r;
    return float3(p.x * z.x, r * (z.yz - t * dot(t, z.yz)));
}
template <typename P>
inline bool contact_factor(thread ContactWorkspace<P>& s, device const BlockSite* sites, float damping, uint lane) {
    int k = s.k;
    for (int i = lane; i < k; i += 32) {
        int a = i - i % 3, d = i % 3;
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a);
        float mu = sites[a / 3].normal.w, eta = s.scalar[a], r = mu * p.x;
        float2 t = r > 0 ? p.yz / r : float2(0);
        float sum = 0;
        for (int j = 0; j < k; j++) {
            float3 aj = contact_compliance(p, mu, float3(s.W[a * k + j], s.W[(a + 1) * k + j], s.W[(a + 2) * k + j]));
            if (j == a) {
                aj.x += v.x;
                aj.yz += mu * (v.yz - eta * t);
            } else if (j == a + 1 || j == a + 2) {
                aj[j - a] += eta;
                aj.yz -= t * v[j - a];
            }
            float f = aj[d];
            if (s.W[a * k + a] < 1.e-10f || (mu == 0 && d != 0))
                f = float(i == j);
            s.A[i * k + j] = f;
            sum += abs(f);
        }
        // Row-relative damping leaves units and scaling of each equation intact.
        s.A[i * k + i] += damping * max(sum, 1.e-12f);
    }
    contact_barrier(s.W);
    for (int j = 0; j < k; j++) {
        float best = -1;
        uint row = UINT_MAX;
        for (int i = j + lane; i < k; i += 32) {
            float z = abs(s.A[i * k + j]);
            if (z > best) {
                best = z;
                row = i;
            }
        }
        float m = simd_max(best);
        if (!isfinite(m) || !(m > 1.e-22f))
            return false;
        uint p = simd_min(best == m ? row : UINT_MAX);
        if (lane == 0)
            s.pivot[j] = float(p);
        if (p != uint(j))
            for (int c = lane; c < k; c += 32) {
                float z = s.A[j * k + c];
                s.A[j * k + c] = s.A[p * k + c];
                s.A[p * k + c] = z;
            }
        contact_barrier(s.W);
        for (int i = j + 1 + lane; i < k; i += 32) {
            float z = s.A[i * k + j] / s.A[j * k + j];
            s.A[i * k + j] = z;
            for (int c = j + 1; c < k; c++)
                s.A[i * k + c] -= z * s.A[j * k + c];
        }
        contact_barrier(s.W);
    }
    return true;
}

template <typename P> inline void contact_solve(thread ContactWorkspace<P>& s, uint lane) {
    int k = s.k;
    if (lane == 0)
        for (int i = 0; i < k; i++) {
            int p = int(s.pivot[i]);
            float z = s.dp[i];
            s.dp[i] = s.dp[p];
            s.dp[p] = z;
        }
    contact_barrier(s.W);
    for (int j = 0; j < k; j++) {
        for (int i = j + 1 + lane; i < k; i += 32)
            s.dp[i] -= s.A[i * k + j] * s.dp[j];
        contact_barrier(s.W);
    }
    for (int j = k - 1; j >= 0; j--) {
        if (lane == 0)
            s.dp[j] /= s.A[j * k + j];
        contact_barrier(s.W);
        for (int i = lane; i < j; i += 32)
            s.dp[i] -= s.A[i * k + j] * s.dp[j];
        contact_barrier(s.W);
    }
}

// Exact product residuals and compensated sums for the small complementarity
// residuals, which can be orders of magnitude below the individual impulses.
struct ContactSum {
    float hi, lo;
    ContactSum(float x) : hi(x), lo(0) {}
    void add(float x) {
#pragma clang fp reassociate(off) contract(off)
        float sum = hi + x, temp = sum - hi;
        lo += (hi - (sum - temp)) + (x - temp);
        hi = sum;
    }
    void product(float x, float y) {
#pragma clang fp reassociate(off) contract(off)
        float z = x * y;
        add(z);
        lo += fma(x, y, -z);
    }
    float value() { return hi + lo; }
};
inline float contact_sum_products(float init, float3 a, float3 b) {
    ContactSum sum(init);
    for (int i = 0; i < 3; i++)
        sum.product(a[i], b[i]);
    return sum.value();
}

template <typename P>
inline void contact_direction(
    thread ContactWorkspace<P>& s, device const BlockSite* sites, float targetScale, bool correct, uint lane) {
    int k = s.k;
    for (int a = 3 * lane; a < k; a += 96) {
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a), rd = contact_vec(s.mismatch, a);
        float mu = sites[a / 3].normal.w, r = mu * p.x, eta = s.scalar[a], e = targetScale * sites[a / 3].settings.x;
        float4 corr = 0;
        if (correct) {
            float3 dp = contact_vec(s.dp, a), dv = contact_vec(s.dv, a);
            float dh = s.scalar[a + 1];
            corr = float4(dp.x * dv.x, mu * dp.x * dh + dot(dp.yz, dv.yz), mu * dp.x * dv.yz + dh * dp.yz);
        }
        float r0 = contact_sum_products(2 * e - corr.y, float3(r, p.yz), -float3(eta, v.yz)) + dot(p.yz, rd.yz);
        s.scalar[a + 2] = r0;
        float3 rhs = float3(e - p.x * v.x - corr.x + p.x * rd.x, 0, 0);
        if (r > 0) {
            for (int j = 0; j < 2; j++)
                rhs[j + 1] =
                    contact_sum_products(-corr[j + 2], float3(-r, -eta, r), float3(v[j + 1], p[j + 1], rd[j + 1]))
                    - p[j + 1] * (r0 / r);
        } else
            rhs.yz = -p.yz;
        if (s.W[a * k + a] < 1.e-10f)
            rhs = 0;
        contact_put(s.dp, a, rhs);
    }
    contact_barrier(s.W);
    contact_solve(s, lane);
    for (int i = lane; i < k; i += 32) {
        ContactSum velocity(-s.mismatch[i]);
        for (int j = 0; j < k; j++)
            velocity.product(s.W[i * k + j], s.dp[j]);
        s.dv[i] = velocity.value();
    }
    contact_barrier(s.W);
    for (int a = 3 * lane; a < k; a += 96) {
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a), dp = contact_vec(s.dp, a);
        float mu = sites[a / 3].normal.w, r = mu * p.x;
        s.scalar[a + 1] = r > 0 ? (s.scalar[a + 2] - mu * s.scalar[a] * dp.x - dot(v.yz, dp.yz)
                                   - dot(p.yz, contact_vec(s.dv, a).yz + contact_vec(s.mismatch, a).yz))
                                      / r
                                : 0;
    }
    contact_barrier(s.W);
}

// Maximum feasible step in a Lorentz cone. Convexity makes the test along
// the segment monotone. The common unit step avoids bisection in the interior.
inline float cone_step(float3 z, float3 dz, float cap) {
    float3 end = z + cap * dz;
    if (end.x > length(end.yz))
        return cap;
    float lo = 0, hi = cap;
    for (int i = 0; i < 20; i++) {
        float mid = (lo + hi) * .5f;
        float3 y = z + mid * dz;
        if (y.x > length(y.yz))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}
template <typename P>
inline float contact_step(thread ContactWorkspace<P>& s, device const BlockSite* sites, uint lane) {
    float cap = 1;
    for (int a = 3 * lane; a < s.k; a += 96) {
        if (s.W[a * s.k + a] < 1.e-10f)
            continue;
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a), dp = contact_vec(s.dp, a), dv = contact_vec(s.dv, a);
        if (dp.x < 0)
            cap = min(cap, -p.x / dp.x);
        if (dv.x < 0)
            cap = min(cap, -v.x / dv.x);
        float mu = sites[a / 3].normal.w;
        if (mu > 0) {
            cap = cone_step(float3(mu * p.x, p.yz), float3(mu * dp.x, dp.yz), cap);
            cap = cone_step(float3(s.scalar[a], v.yz), float3(s.scalar[a + 1], dv.yz), cap);
        }
    }
    return simd_min(cap);
}
template <typename P>
inline float contact_gap(thread ContactWorkspace<P>& s, device const BlockSite* sites, float step, uint lane) {
    float sum = 0;
    for (int a = 3 * lane; a < s.k; a += 96) {
        if (s.W[a * s.k + a] < 1.e-10f)
            continue;
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a);
        float eta = s.scalar[a], mu = sites[a / 3].normal.w;
        if (step > 0) {
            p += step * contact_vec(s.dp, a);
            v += step * contact_vec(s.dv, a);
            eta += step * s.scalar[a + 1];
        }
        float gap = p.x * v.x;
        if (mu > 0)
            gap = (gap + mu * p.x * eta + dot(p.yz, v.yz)) / 3;
        sum += gap;
    }
    return simd_sum(sum);
}
template <typename P>
inline float
contact_error(thread ContactWorkspace<P>& s, device const BlockSite* sites, device const float* b, uint lane) {
    int k = s.k;
    for (int i = lane; i < k; i += 32) {
        ContactSum value(s.v[i]);
        value.add(-b[i]);
        for (int j = 0; j < k; j++)
            value.product(-s.W[i * k + j], s.p[j]);
        s.mismatch[i] = value.value();
    }
    contact_barrier(s.W);
    float worst = 0;
    for (int a = 3 * lane; a < k; a += 96) {
        if (s.W[a * k + a] < 1.e-10f)
            continue;
        float3 p = contact_vec(s.p, a), v = contact_vec(s.v, a), m = contact_vec(s.mismatch, a);
        float mu = sites[a / 3].normal.w, e = sites[a / 3].settings.x, eta = s.scalar[a];
        // Residuals in velocity units. Normalize each constitutive equation by
        // the local impulse magnitude to keep small near-miss loads well scaled.
        float z = abs(p.x * v.x - e) / (p.x + sqrt(e / max(s.W[a * k + a], 1.e-9f)));
        if (mu > 0) {
            float r = mu * p.x, scale = r + sqrt(e / max(s.W[a * k + a], 1.e-9f));
            z = max(z, abs(contact_sum_products(-2 * e, float3(r, p.yz), float3(eta, v.yz))) / scale);
            z = max(z, length(r * v.yz + eta * p.yz) / scale);
        }
        z = max(z, max(abs(m.x), max(abs(m.y), abs(m.z))));
        z /= 1 + length(float3(b[a], b[a + 1], b[a + 2]));
        worst = max(worst, isfinite(z) ? z : INFINITY);
    }
    return simd_max(worst);
}

// Columns of the generalized response are right-hand sides of M^T.
// After solving, Q^T maps each result back to the incoming contact velocities.
template <typename P>
inline bool
contact_adjoint(thread ContactWorkspace<P>& s, device const BlockSite* sites, device float2* rows, uint lane) {
    int k = s.k;
    bool valid = true;
    for (uint d = lane; d < N; d += 32) {
        device float2* rhs = rows + d;
        for (int i = 0; i < k; i++) {
            float v = rhs[i * (N + 1)].y;
            for (int j = 0; j < i; j++)
                v -= s.A[j * k + i] * rhs[j * (N + 1)].y;
            rhs[i * (N + 1)].y = v / s.A[i * k + i];
        }
        for (int i = k - 1; i >= 0; i--) {
            float v = rhs[i * (N + 1)].y;
            for (int j = i + 1; j < k; j++)
                v -= s.A[j * k + i] * rhs[j * (N + 1)].y;
            rhs[i * (N + 1)].y = v;
        }
        for (int i = k - 1; i >= 0; i--) {
            int p = int(s.pivot[i]);
            float v = rhs[i * (N + 1)].y;
            rhs[i * (N + 1)].y = rhs[p * (N + 1)].y;
            rhs[p * (N + 1)].y = v;
        }
        for (int i = 0; i < k; i += 3) {
            float3 z = float3(rhs[i * (N + 1)].y, rhs[(i + 1) * (N + 1)].y, rhs[(i + 2) * (N + 1)].y);
            // d lambda / d b = -M^-1 Q. The tape stores its negative transpose.
            z = s.W[i * k + i] < 1.e-10f ? float3(0)
                                         : contact_compliance(contact_vec(s.p, i), sites[i / 3].normal.w, z);
            valid = valid && all(isfinite(z));
            for (int j = 0; j < 3; j++)
                rhs[(i + j) * (N + 1)].y = z[j];
        }
    }
    return simd_all(valid);
}
template <typename P>
inline void solve_contact_world(P workspace,
                                int k,
                                device float2* rows,
                                device const BlockSite* sites,
                                device const float* b,
                                device float& error,
                                uint lane) {
    ContactWorkspace<P> s(k, workspace);
    for (int i = 0; i < k; i++)
        for (int j = lane; j < k; j += 32) {
            float w = 0;
            for (int d = 0; d < N; d++)
                w += rows[i * (N + 1) + d].x * rows[j * (N + 1) + d].y;
            s.W[i * k + j] = w + ((i == j && i % 3 == 0) ? sites[i / 3].offset.w : 0.f);
        }
    contact_barrier(s.W);
    float energy = 0;
    for (int a = 3 * lane; a < k; a += 96) {
        float w = s.W[a * k + a], e = sites[a / 3].settings.x, bn = b[a], mu = sites[a / 3].normal.w;
        // Lift the matched hard impulse into the cone interior. Near misses use the scalar normal root.
        float3 p = sites[a / 3].warm.xyz;
        float root = length(float2(bn, 2 * sqrt(max(w, 1.e-9f) * e)));
        float normal = bn < 0 ? (root - bn) / (2 * max(w, 1.e-9f)) : 2 * e / (root + bn);
        p.x = max(sites[a / 3].warm.w ? p.x : normal, sqrt(e / max(w, 1.e-9f)));
        p.yz *= min(1.f, .99f * mu * p.x / max(1.e-20f, length(p.yz)));
        if (w < 1.e-10f)
            p = 0;
        else
            energy += e;
        contact_put(s.p, a, p);
    }
    energy = simd_sum(energy);
    contact_barrier(s.W);
    for (int i = lane; i < k; i += 32) {
        float v = b[i];
        for (int j = 0; j < k; j++)
            v += s.W[i * k + j] * s.p[j];
        if (i % 3 == 0 && s.p[i] > 0)
            v = max(abs(v), max(sites[i / 3].settings.x / s.p[i], sqrt(s.W[i * k + i] * sites[i / 3].settings.x)));
        s.v[i] = v;
    }
    contact_barrier(s.W);
    for (int a = 3 * lane; a < k; a += 96)
        s.scalar[a] = length(float2(s.v[a + 1], s.v[a + 2]))
                      + max(s.v[a], sqrt(max(s.W[a * k + a], 1.e-9f) * sites[a / 3].settings.x));
    contact_barrier(s.W);
    float best = INFINITY;
    for (int it = 0; it <= 24; it++) {
        float norm = contact_error(s, sites, b, lane);
        if (norm < best || it == 0) {
            best = norm;
            for (int i = lane; i < k; i += 32) {
                s.bestP[i] = s.p[i];
                s.bestV[i] = s.v[i];
            }
            for (int a = 3 * lane; a < k; a += 96)
                s.bestEta[a] = s.scalar[a];
            contact_barrier(s.W);
        }
        if (norm < 1.e-7f || it == 24 || !contact_factor(s, sites, 0, lane))
            break;
        // Predict the attainable complementarity, then reuse the factors for the centered direction.
        float gap = contact_gap(s, sites, 0, lane);
        contact_direction(s, sites, 0, false, lane);
        float affine = contact_step(s, sites, lane);
        float ratio = clamp(contact_gap(s, sites, affine, lane) / max(gap, 1.e-25f), 0.f, 1.f);
        float scale = max(1.f, ratio * ratio * ratio * gap / max(energy, 1.e-25f));
        contact_direction(s, sites, scale, scale > 1, lane);
        float alpha = contact_step(s, sites, lane);
        if (alpha < 1)
            alpha *= .98f;
        if (!(alpha > 1.e-10f))
            break;
        for (int i = lane; i < k; i += 32) {
            s.p[i] += alpha * s.dp[i];
            s.v[i] += alpha * s.dv[i];
        }
        for (int a = 3 * lane; a < k; a += 96)
            s.scalar[a] += alpha * s.scalar[a + 1];
        contact_barrier(s.W);
    }
    for (int i = lane; i < k; i += 32) {
        s.p[i] = s.bestP[i];
        s.v[i] = s.bestV[i];
    }
    for (int a = 3 * lane; a < k; a += 96)
        s.scalar[a] = s.bestEta[a];
    contact_barrier(s.W);
    // A finite unconverged state still supplies a bounded-work, world-local damped adjoint.
    bool damped = best > 1.e-4f;
    bool ready = !damped && contact_factor(s, sites, 0, lane);
    if (!ready) {
        damped = true;
        ready = contact_factor(s, sites, 1.e-4f, lane) || contact_factor(s, sites, 2, lane);
    }
    bool valid = ready && contact_adjoint(s, sites, rows, lane);
    if (lane == 0)
        error = valid && isfinite(best) ? copysign(best, damped ? -1.f : 1.f) : INFINITY;
}

inline void contact_world(threadgroup float* local,
                          device float* scratch,
                          device float2* header,
                          device const BlockSite* sites,
                          device const float* bias,
                          device float& error,
                          uint points,
                          uint lane) {
    uint count = 0;
    for (uint i = lane; i < points; i += 32)
        count += uint(sites[i].ids.w != 0);
    int k = 3 * int(simd_sum(count));
    if (lane == 0) {
        header[0] = float2(k, -1);
        error = 0;
    }
    if (k > 0 && k <= 32)
        solve_contact_world(local, k, header + 1, sites, bias, error, lane);
    else if (k > 32)
        solve_contact_world(scratch, k, header + 1, sites, bias, error, lane);
}
kernel void block_coulomb(constant Config& c [[buffer(0)]],
                          device float2* basis [[buffer(1)]],
                          device const BlockSite* sites [[buffer(2)]],
                          device const float* bias [[buffer(3)]],
                          device float* scratch [[buffer(4)]],
                          device float* errors [[buffer(5)]],
                          constant BlockLayout& l [[buffer(6)]],
                          uint w [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float local[2 * 32 * 32 + 10 * 32];
    uint k = 3 * l.points;
    contact_world(local, scratch + (k > 32 ? w * (2 * k * k + 10 * k) : 0), basis + w * (1 + l.slots * (N + 1)),
                  sites + w * l.points, bias + w * k, errors[w], l.points, lane);
}

// Match to the hard solver's retained material patch. A miss is still a
// normal/friction candidate, but cannot inherit an anchor after lift-off.
kernel void block_anchor_status(constant Config& c [[buffer(0)]],
                                device BlockSite* sites [[buffer(1)]],
                                device const int* counts [[buffer(2)]],
                                device const int* types [[buffer(3)]],
                                device const int* meta [[buffer(4)]],
                                device const Observed* obs [[buffer(5)]],
                                device const steel_patch::SteelFrictionPatch<Pose>* patches [[buffer(6)]],
                                device int* status [[buffer(7)]],
                                device const Pose* poses [[buffer(8)]],
                                constant BlockLayout& l [[buffer(9)]],
                                device const float* diag [[buffer(10)]],
                                device const uint* flags [[buffer(11)]],
                                constant float2& compliance [[buffer(12)]],
                                device const float* lambda [[buffer(13)]],
                                device const int* parent [[buffer(14)]],
                                uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * l.points)
        return;
    device BlockSite& s = sites[id];
    uint w = id / l.points;
    int a = s.ids.x, b = s.ids.y;
    if (a >= 0)
        a += w * c.bodies;
    if (b >= 0)
        b += w * c.bodies;
    float3 mid =
        .5f * (block_point(a, s.a.xyz, poses) + block_point(b, s.b.xyz, poses) + (s.b.w - s.a.w) * s.normal.xyz);
    int state = 0, normalRowIndex = -1;
    float best = INFINITY;
    s.anchorA.w = -1;
    s.offset = 0;
    device const int4* features = (device const int4*)(obs + c.worlds * c.maxRows);
    for (int k = 0; s.ids.w && k < counts[w]; k++) {
        uint r = w * c.maxRows + k;
        if (types[r] != normalRow)
            continue;
        Observed o = obs[r];
        bool same = a == o.ids.x && b == o.ids.y, rev = a == o.ids.y && b == o.ids.x;
        if (!(same || rev) || dot(same ? s.normal.xyz : -s.normal.xyz, o.direction.xyz) < .95f)
            continue;
        float dist = distance_squared(mid, .5f * (o.pointA.xyz + o.pointB.xyz));
        if (o.ids.z >= 0) {
            int4 f = features[o.ids.z];
            if (f.x >= 0 || f.y >= 0) {
                if (!((f.x == s.key.x && f.y == s.key.y) || (f.y == s.key.x && f.x == s.key.y)) || f.w != s.key.w)
                    continue;
                dist = 0;
            }
        }
        if (dist < best && dist < 1.e-8f) {
            normalRowIndex = k;
            best = dist;
        }
    }
    s.warm = 0;
    if (normalRowIndex >= 0) {
        int r = w * c.maxRows + normalRowIndex;
        s.warm = float4(max(0.f, lambda[r]), 0, 0, 1);
        float3 tangent = 0;
        for (int j = 0; j < counts[w]; j++) {
            int t = w * c.maxRows + j;
            if (types[t] == tangentRow && parent[t] == normalRowIndex) {
                float sign = obs[t].ids.x == a ? 1.f : -1.f;
                tangent += sign * lambda[t] * obs[t].direction.xyz;
            }
        }
        s.warm.yz = float2(dot(tangent, block_axis(s.normal.xyz, 1)), dot(tangent, block_axis(s.normal.xyz, 2)));
        if (!(flags[r] & CONTACT_HARD_TARGET))
            s.offset.w = compliance.x * max(diag[r] - compliance.y, 0.f);
    }
    best = INFINITY;
    if (normalRowIndex >= 0 && s.settings.z > 0)
        for (int k = 0; k + 1 < counts[w]; k++) {
            uint r = w * c.maxRows + k;
            if (types[r] != 2 || types[r + 1] != 2)
                continue;
            Observed row = obs[r];
            bool same = (a == row.ids.x && b == row.ids.y) || (a == row.ids.y && b == row.ids.x);
            int warm = meta[8 * r + 4];
            if (!same || warm < 0)
                continue;
            const device auto& patch = patches[warm / steel_patch::warmRows];
            for (int j = 0; j < steel_patch::slots; j++) {
                int4 record = patch.records[j].meta;
                if (record.z != k)
                    continue;
                float dist = distance_squared(mid, .5f * (row.pointA.xyz + row.pointB.xyz));
                if (dist < best) {
                    best = dist;
                    state = (record.w != 0 ? 1 : 0) | (record.x != 0 ? 2 : 0);
                    float flip = (patch.meta.z != 0 ? -1.f : 1.f) * (a == row.ids.x ? 1.f : -1.f);
                    s.offset.xyz = flip * block_rotate(patch.poseA.q, patch.records[j].displacement.xyz);
                    s.anchorA.w = float(k);
                    s.anchorB.w = a == row.ids.x ? 1.f : -1.f;
                }
            }
            ++k;
        }
    if (!(state & 1))
        s.settings.y = 0;
    status[id] = state;
}

// Transpose coefficients for the two body-local material points that were
// localized at anchor birth. The free-root increment matches
// free_root_rotation.
// Apply the same kinetic drift tangent used by the state VJP to an anchor
// velocity response. q currently holds dt * du in generalized coordinates.
inline void block_rigid_anchor(device float* q, device float* v, float dt, uint world,
                               uint rotations, device const float4* records) {
    for (uint root = 0; root < rotations; ++root) {
        const device float4* record = records + 16 * (world * rotations + root);
        int d = int(record[0].x);
        if (d < 0) continue;
        float3 u = float3(q[d], q[d + 1], q[d + 2]) / dt;
        float3 turn = 0, rate = 0;
        for (int k = 0; k < 3; ++k) {
            device const float4* a = record + 1 + 5 * k;
            turn += u[k] * a[2].xyz;
            rate += u[k] * (a[3].xyz + a[4].xyz);
        }
        float3 arm(record[2].w, record[7].w, record[12].w);
        float3 translation = cross(arm, turn);
        for (int k = 0; k < 3; ++k) {
            q[d - 3 + k] += translation[k];
            q[d + k] = turn[k];
            v[d + k] = rate[k];
        }
    }
}

kernel void block_anchor_response(constant Config& c [[buffer(0)]],
                                  device const BlockSite* sites [[buffer(1)]],
                                  device const float2* basis [[buffer(2)]],
                                  device const Pose* poses [[buffer(3)]],
                                  device const float4* active [[buffer(4)]],
                                  device float* output [[buffer(5)]],
                                  constant BlockLayout& l [[buffer(6)]],
                                  device const float4* sources [[buffer(7)]],
                                  device const Observed* obs [[buffer(8)]],
                                  constant uint& deferred [[buffer(9)]],
                                  device const float4* rigid [[buffer(10)]],
                                  uint id [[thread_position_in_grid]]) {
    uint i = id / 6, side = (id % 6) / 3, component = id % 3, w = i / l.points;
    if (w >= c.worlds)
        return;
    BlockSite s = sites[i];
    device const float2* rows = basis + w * (1 + l.slots * (N + 1)) + 1 + 3 * (i % l.points) * (N + 1);
    device float* q = output + id * 2 * N;
    device float* v = q + N;
    float3 axis = 0;
    axis[component] = side == 0 ? 1.f : -1.f;
    int body = s.ids[side];
    if (body >= 0)
        axis = block_rotate(poses[w * c.bodies + body].q, axis);
    float2 coeff =
        s.settings.y * float2(dot(axis, block_axis(s.normal.xyz, 1)), dot(axis, block_axis(s.normal.xyz, 2)));
    if (deferred) {
        q[0] = s.ids.w && s.settings.y > 0 ? coeff.x : 0.f;
        q[1] = s.ids.w && s.settings.y > 0 ? coeff.y : 0.f;
        return;
    }
    device const float2* header = basis + w * (1 + l.slots * (N + 1));
    float extended[N] = {};
    if (header->y >= 0 && s.settings.y > 0) {
        int members = 0;
        for (uint p = 0; p < l.points; p++) {
            BlockSite other = sites[w * l.points + p];
            members += other.ids.w && other.anchorA.w == s.anchorA.w && other.settings.y > 0;
        }
        for (int k = 0; k < int(header->x); k++) {
            device const float2* row = header + 1 + k * (N + 1);
            float4 source = sources[w * c.maxRows + k];
            float residual = 0;
            for (int j = 0; j < 2; j++) {
                int r = int(source[j]);
                float weight = source[j + 2];
                if (weight && (r == int(s.anchorA.w) || r == int(s.anchorA.w) + 1))
                    residual += s.anchorB.w * weight * row[N].x * dot(axis, obs[w * c.maxRows + r].direction.xyz)
                                / float(members);
            }
            for (int d = 0; d < N; d++)
                residual -= row[d].x * extended[d];
            for (int d = 0; d < N; d++)
                extended[d] += row[d].y * residual;
        }
    }
    for (int d = 0; d < N; d++) {
        float du = header->y >= 0                ? extended[d]
                   : s.ids.w && s.settings.y > 0 ? -dot(coeff, float2(rows[N + 1 + d].y, rows[2 * (N + 1) + d].y))
                                                 : 0;
        q[d] = c.dt * du;
        v[d] = du * (active[w * N + d].w < 0 ? active[w * N + d].z : 1.f);
    }
    for (int d = 0; d + 2 < N; d++)
        if (rotation_start(active[w * N + d].w)) {
            float3 delta = float3(q[d], q[d + 1], q[d + 2]);
            delta = rotation_rate(tape_rotation(active + w * N + d), delta, false);
            for (int k = 0; k < 3; k++)
                q[d + k] = delta[k];
        }
    block_rigid_anchor(q, v, c.dt, w, c.rigidRotations, rigid);
}

kernel void block_support_modes(constant Config& c [[buffer(0)]],
                                device const BlockSite* sites [[buffer(1)]],
                                device const float2* basis [[buffer(2)]],
                                device const Probe* probes [[buffer(3)]],
                                device float* output [[buffer(4)]],
                                constant BlockLayout& l [[buffer(5)]],
                                uint id [[thread_position_in_grid]]) {
    uint w = id / 12, axis = id % 6, side = id % 12 / 6;
    if (w >= c.worlds)
        return;
    int body = probes[side == 0 ? 0 : c.probes - 1].body;
    device const float2* header = basis + w * (1 + l.slots * (N + 1));
    float v[N] = {};
    for (int k = 0; k < int(header[0].x); k++) {
        BlockSite s = sites[w * l.points + k / 3];
        float sign = float(s.ids.x == body) - float(s.ids.y == body);
        float3 dir = block_axis(s.normal.xyz, k % 3);
        device const float2* row = header + 1 + k * (N + 1);
        float bias = axis < 3 ? (k % 3 == 0 ? -row[N].x : s.settings.y) * dir[axis] : dir[axis - 3];
        for (int d = 0; d < N; d++)
            v[d] -= sign * bias * row[d].y;
    }
    for (int d = 0; d < N; d++)
        output[id * N + d] = v[d];
}

// Differentiate the frame chosen by block_axis on its active basis branch.
inline float3 block_axis_tangent(float3 n, float3 dn, int k) {
    if (k == 0)
        return dn;
    float3 ref = block_basis_reference(n);
    float3 crossAxis = cross(ref, n), t = normalize(crossAxis);
    float3 change = cross(ref, dn);
    float3 dt = (change - t * dot(t, change)) / length(crossAxis);
    return k == 1 ? dt : cross(dn, t) + cross(n, dt);
}

// A sphere witness lies on the line between centers, even when the material spins.
struct SpherePairTangent {
    float3 normal;
    float3 witness[2];
};

inline SpherePairTangent block_sphere_pair_tangent(BlockSite s,
                                                   thread const float3* witness,
                                                   uint bodyBase,
                                                   device const int* joints,
                                                   device const float4* comWorld,
                                                   thread const WitnessMotion* links) {
    float3 n = s.normal.xyz;
    float3 center[2], motion[2] = {};
    for (int side = 0; side < 2; ++side) {
        center[side] = witness[side] + (side == 0 ? 1.f : -1.f) * s.radii[side] * n;
        int body = s.ids[side];
        if (body >= 0 && joints[body] >= 0) {
            WitnessMotion m = links[joints[body]];
            motion[side] = m.displacement + cross(m.theta, center[side] - comWorld[bodyBase + body].xyz);
        }
    }
    float dist = dot(center[0] - center[1], n);
    float3 relative = motion[0] - motion[1];
    float3 dn = dist > 0 ? (relative - n * dot(n, relative)) / dist : float3(0);
    return {dn, {motion[0] - s.radii.x * dn, motion[1] + s.radii.y * dn}};
}

kernel void block_velocity_columns(constant Config& c [[buffer(0)]],
                                   device const FreeLink* tree [[buffer(1)]],
                                   device const Pose* poses [[buffer(2)]],
                                   device const float4* comWorld [[buffer(3)]],
                                   device const Pose* xc [[buffer(4)]],
                                   device const float4* com [[buffer(5)]],
                                   device const packed_float3* S [[buffer(6)]],
                                   device const float* vel [[buffer(7)]],
                                   device const int* joints [[buffer(8)]],
                                   device const BlockSite* sites [[buffer(9)]],
                                   device float* columns [[buffer(10)]],
                                   device const float2* basis [[buffer(11)]],
                                   constant BlockLayout& l [[buffer(12)]],
                                   device float* forceColumns [[buffer(13)]],
                                   device const float* bodyRadii [[buffer(14)]],
                                   uint id [[thread_position_in_grid]]) {
    uint w = id / N, col = id % N;
    if (w >= c.worlds)
        return;
    int count = int(basis[w * (1 + l.slots * (N + 1))].x) / 3;
    if (!count)
        return;
    WitnessMotion links[BACKWARD_JOINTS];
    contact_motion(c, w, col, tree, poses, comWorld, xc, com, S, vel, links);
    for (int p = 0; p < count; p++) {
        BlockSite s = sites[w * l.points + p];
        float3 relative = 0, relativeMid = 0;
        int a = s.ids.x < 0 ? -1 : int(w * c.bodies) + s.ids.x;
        int b = s.ids.y < 0 ? -1 : int(w * c.bodies) + s.ids.y;
        float3 n = s.normal.xyz;
        float3 witness[2] = {block_point(a, s.a.xyz, poses) - s.a.w * n, block_point(b, s.b.xyz, poses) + s.b.w * n};
        float3 mid = 0.5f * (witness[0] + witness[1]);
        bool roundPair = s.radii.x > 0 && s.radii.y > 0;
        SpherePairTangent tangent = {};
        if (roundPair)
            tangent = block_sphere_pair_tangent(s, witness, w * c.bodies, joints, comWorld, links);
        for (int side = 0; side < 2; side++) {
            int body = s.ids[side];
            if (body < 0 || joints[body] < 0)
                continue;
            int b = w * c.bodies + body;
            float sign = side == 0 ? 1.f : -1.f;
            float3 lever = witness[side] - comWorld[b].xyz;
            float3 material = contact_material_lever(lever, sign * s.normal.xyz, s.radii[side]);
            WitnessMotion m = links[joints[body]];
            relative += sign * (m.linear.d + cross(m.angular.d, lever) + cross(m.angular.x, cross(m.theta, material)));
            float3 centerLever = mid - comWorld[b].xyz;
            relativeMid += sign
                           * (m.linear.d + cross(m.angular.d, centerLever)
                              + cross(m.angular.x, cross(m.theta, centerLever + sign * s.radii[side] * s.normal.xyz)));
            if (roundPair) {
                int tip = joints[body], root = tip;
                while (tree[root].parent >= 0)
                    root = tree[root].parent;
                float3 origin = comWorld[w * c.bodies + tree[root].child].xyz;
                for (int k = 0; k < 3; ++k) {
                    bool shared = k == 0 ? l.sharedNormal : l.sharedTangent;
                    float3 direction = block_axis(n, k), directionChange = block_axis_tangent(n, tangent.normal, k);
                    float3 at = shared ? mid : witness[side];
                    float3 arm = at - comWorld[b].xyz;
                    float3 actual = shared ? .5f * (tangent.witness[0] + tangent.witness[1]) : tangent.witness[side];
                    // The material-lever rotation is already in the base wrench
                    // and velocity columns. Add the motion of the contact feature.
                    float3 armCorrection = actual - m.displacement - cross(m.theta, arm + sign * s.radii[side] * n);
                    float3 velocity = m.linear.x + cross(m.angular.x, arm);
                    float rowChange =
                        dot(directionChange, velocity) + dot(direction, cross(m.angular.x, armCorrection));
                    columns[((w * l.slots + 3 * p + k) * N) + col] += sign * rowChange;
                    float load = sign * s.warm[k] / c.dt;
                    if (!load)
                        continue;
                    // contact_wrenches stores its material moment per body. Mixed-shape
                    // bodies can have a different reference radius from this leaf.
                    float3 forceArmCorrection =
                        armCorrection + cross(m.theta, sign * (s.radii[side] - bodyRadii[body]) * n);
                    for (int j = tip; j >= 0; j = tree[j].parent) {
                        int end = j + 1 == BACKWARD_JOINTS ? N : tree[j + 1].dof;
                        for (int d = tree[j].dof; d < end; ++d) {
                            float3 omega = S[2 * (w * N + d) + 1];
                            float3 jac = float3(S[2 * (w * N + d)]) + cross(omega, at - origin);
                            forceColumns[(2 * w * N + col) * N + d] -=
                                load * (dot(directionChange, jac) + dot(direction, cross(omega, forceArmCorrection)));
                        }
                    }
                }
            }
        }
        for (int k = 0; k < 3; k++)
            columns[((w * l.slots + 3 * p + k) * N) + col] +=
                dot(block_axis(s.normal.xyz, k), (k == 0 ? l.sharedNormal : l.sharedTangent) ? relativeMid : relative);
    }
}

// Rows with spin or rolling friction have more than three impulse components.
// Preserve their shared normal load and friction budget by differentiating the
// whole world's extended hard system, including the other coupled supports.
kernel void block_extended_rows(constant Config& c [[buffer(0)]],
                                device const int* counts [[buffer(1)]],
                                device const int* types [[buffer(2)]],
                                device const float2* hard [[buffer(3)]],
                                device const float* hardPose [[buffer(4)]],
                                device float2* out [[buffer(5)]],
                                device float* pose [[buffer(6)]],
                                device BlockSite* sites [[buffer(7)]],
                                device float* errors [[buffer(8)]],
                                constant BlockLayout& l [[buffer(9)]],
                                uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    bool angular = false;
    for (int i = 0; i < counts[w]; i++) {
        int k = types[w * c.maxRows + i];
        angular |= k == spinRow || k == rollingRow || k == torsionRow;
    }
    if (!angular)
        return;
    device const float2* src = hard + w * (1 + c.maxRows * (N + 1));
    device float2* dst = out + w * (1 + l.slots * (N + 1));
    uint n = uint(src->x);
    for (uint i = 0; i < 1 + n * (N + 1); i++)
        dst[i] = src[i];
    for (uint i = 0; i < n * N; i++)
        pose[w * l.slots * N + i] = hardPose[w * c.maxRows * N + i];
    // Anchor derivatives for extended rows are filled from the exact row factors.
    errors[w] = 0;
}
// These addresses refer to per-substep buffers owned by the tapes. Neither the
// command nor its resources refer to the simulator's mutable positions,
// velocities or contact history.
struct ContactBatchEntry {
    device float2* basis;
    device const BlockSite* sites;
    device const float* bias;
    device float* scratch;
    device float* errors;
    device float* anchors;
    device const float4* active;
    device const float4* rigid;
    BlockLayout layout;
    uint rigidRotations;
};
kernel void block_headers(constant Config& c [[buffer(0)]],
                          device const BlockSite* sites [[buffer(1)]],
                          device float2* basis [[buffer(2)]],
                          constant BlockLayout& l [[buffer(6)]],
                          uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    uint n = 0;
    while (n < l.points && sites[w * l.points + n].ids.w)
        ++n;
    basis[w * (1 + l.slots * (N + 1))] = float2(3 * n, -1);
}
kernel void block_batch_solve(device const ContactBatchEntry* entries [[buffer(0)]],
                              constant uint& worlds [[buffer(1)]],
                              uint system [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    auto t = entries[system / worlds];
    uint w = system % worlds, p = t.layout.points;
    threadgroup float local[2 * 32 * 32 + 10 * 32];
    uint k = 3 * p;
    contact_world(local, t.scratch + (k > 32 ? w * (2 * k * k + 10 * k) : 0),
                  t.basis + w * (1 + t.layout.slots * (N + 1)), t.sites + w * p, t.bias + w * k, t.errors[w], p, lane);
}
kernel void block_batch_anchors(device const ContactBatchEntry* entries [[buffer(0)]],
                                constant uint& worlds [[buffer(1)]],
                                uint system [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    auto t = entries[system / worlds];
    uint w = system % worlds, p = t.layout.points;
    device const float2* rows = t.basis + w * (1 + t.layout.slots * (N + 1)) + 1;
    device const float4* gains = t.active + w * N;
    for (uint id = lane; id < 6 * p; id += 32) {
        device float* q = t.anchors + (w * p * 6 + id) * 2 * N;
        device float* v = q + N;
        float2 coeff = float2(q[0], q[1]);
        uint offset = (3 * (id / 6) + 1) * (N + 1);
        for (int d = 0; d < N; d++) {
            float du = -dot(coeff, float2(rows[offset + d].y, rows[offset + N + 1 + d].y));
            q[d] = t.layout.dt * du;
            v[d] = du * (gains[d].w < 0 ? gains[d].z : 1.f);
        }
        for (int d = 0; d + 2 < N; d++)
            if (rotation_start(gains[d].w)) {
                float3 z = float3(q[d], q[d + 1], q[d + 2]);
                z = rotation_rate(tape_rotation(gains + d), z, false);
                for (int k = 0; k < 3; k++)
                    q[d + k] = z[k];
            }
        block_rigid_anchor(q, v, t.layout.dt, w, t.rigidRotations, t.rigid);
    }
}
