// Per-witness normal complementarity and conditional Coulomb friction. All
// witnesses in a world couple through the same drive-effective articulated mass.
struct BlockSite {
    int4 key;
    int4 ids;                // endpoint bodies (world-local), birth flag, real slot
    float4 a, b;             // body-local witnesses, including round thickness
    float4 normal;           // away from B, mu
    float4 radii;            // sphere radii for the material lever, per endpoint
    float4 anchorA, anchorB; // material points in body frames
    float4 offset;           // hard tangential displacement and normal compliance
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
inline float3 block_axis(float3 normal, int axis) {
    float3 t = normalize(cross(abs(normal.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0), normal));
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

// Diagonal preconditioning in both slip directions. At the root
// x_t = v_t - a * lambda_t and the physical friction law is unchanged.
inline float block_shift(int K, device const float* W, int i) {
    int base = i - i % 3;
    if (i == base)
        return W[i * K + i];
    return max(1.e-9f, .5f * (W[(base + 1) * K + base + 1] + W[(base + 2) * K + base + 2]));
}
// x contains unconstrained contact speeds. The scalar normal root and the
// conditional tangent disk parameterization keep every Newton iterate inside
// the cone. The residual couples all contacts, including different trees.
inline float block_system(int K,
                          device const float* x,
                          device const float* b,
                          device const float* W,
                          device const BlockSite* sites,
                          float energyScale,
                          float muScale,
                          bool shifted,
                          device float* impulse,
                          device float* D,
                          device float* residual) {
    for (int i = 0; i < K; i += 3) {
        BlockSite site = sites[i / 3];
        float mu = site.normal.w * muScale, e = site.settings.x * energyScale;
        float a = max(W[i * K + i], 1.e-9f), root = length(float2(x[i], 2 * sqrt(a * e)));
        float n = x[i] < 0 ? (root - x[i]) / (2 * a) : 2 * e / (root + x[i]);
        if (!site.ids.w || W[i * K + i] < 1.e-10f)
            n = 0;
        float dn = -n / root, r = mu * n;
        float2 u = float2(x[i + 1], x[i + 2]);
        float h;
        if (shifted) {
            float speed = length(u), tang = block_shift(K, W, i + 1);
            float2 unit = speed > 0 ? u / speed : float2(0);
            float across = 0.f, along = 0.f, dr = 0.f;
            if (r > 0) {
                // z=|lambda_t|/r. The monotone speed law is
                // speed = a*r*z + (2e/r)*z/(1-z*z), 0 <= z < 1.
                float ar = tang * r, tau = 2 * e / r, lo = 0, hi = 1;
                float z = min(1.f, speed / (ar + tau));
                for (int k = 0; k < 32; k++) {
                    float c = (1 - z) * (1 + z), d = ar * z - speed;
                    float f = d * c + tau * z, df = ar * c - 2 * z * d + tau;
                    float nz = z - f / df;
                    if (nz == z || abs(f) <= 2e-7f * (tau * z + abs(d * c)))
                        break;
                    if (f > 0)
                        hi = z;
                    else
                        lo = z;
                    z = (nz > lo && nz < hi) ? nz : (lo + hi) * .5f;
                }
                float c = (1 - z) * (1 + z);
                float denom = tang * r * r * c * c + 2 * e * (1 + z * z);
                along = r * r * c * c / denom;
                across = speed > 0 ? r * z / speed : r * r / (tang * r * r + 2 * e);
                dr = 4 * e * z / denom;
            }
            float2 coupling = -mu * dr * unit;
            device float* d = D + 3 * i;
            d[0] = dn;
            d[1] = d[2] = 0.f;
            d[3] = coupling.x * dn;
            d[6] = coupling.y * dn;
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 2; k++)
                    d[3 * (j + 1) + k + 1] = -across * float(j == k) + (across - along) * unit[j] * unit[k];
            h = across;
        } else {
            float speed = length(u), y = length(float2(e, r * speed));
            h = r * r / (e + y);
            float2 unit = speed > 0 ? u / speed : float2(0), coupling = -mu * r * u / y;
            device float* d = D + 3 * i;
            d[0] = dn;
            d[1] = d[2] = 0;
            d[3] = coupling.x * dn;
            d[6] = coupling.y * dn;
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 2; k++)
                    d[3 * (j + 1) + k + 1] = -h * (float(j == k) - (1 - e / y) * unit[j] * unit[k]);
        }
        impulse[i] = n;
        impulse[i + 1] = -h * u.x;
        impulse[i + 2] = -h * u.y;
    }
    float norm = 0;
    for (int i = 0; i < K; i++) {
        float v = x[i] - b[i];
        for (int j = 0; j < K; j++)
            if (i != j || i % 3)
                v -= (W[i * K + j] - ((shifted && i == j) ? block_shift(K, W, i) : 0.f)) * impulse[j];
        residual[i] = v;
        norm = max(norm, abs(v) / (1 + abs(b[i])));
    }
    return norm;
}
inline bool
block_factor(int K, device const float* W, device const float* D, device float* A, device int* piv, bool shifted) {
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) {
            int base = j - j % 3;
            float g = float(i == j);
            for (int t = 0; t < 3; t++)
                if (i != base + t || i % 3)
                    g -= (W[i * K + base + t] - ((shifted && i == base + t) ? block_shift(K, W, i) : 0.f))
                         * D[3 * base + 3 * t + j % 3];
            A[i * K + j] = g;
        }
    for (int j = 0; j < K; j++) {
        int best = j;
        for (int i = j + 1; i < K; i++)
            if (abs(A[i * K + j]) > abs(A[best * K + j]))
                best = i;
        if (!(abs(A[best * K + j]) > 1.e-14f))
            return false;
        piv[j] = best;
        if (best != j)
            for (int c = 0; c < K; c++) {
                float z = A[j * K + c];
                A[j * K + c] = A[best * K + c];
                A[best * K + c] = z;
            }
        for (int i = j + 1; i < K; i++) {
            float z = A[i * K + j] / A[j * K + j];
            A[i * K + j] = z;
            for (int c = j + 1; c < K; c++)
                A[i * K + c] -= z * A[j * K + c];
        }
    }
    return true;
}
inline void block_solve(int K, device const float* A, device const int* piv, device float* v, bool transpose) {
    if (transpose) {
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < i; j++)
                v[i] -= A[j * K + i] * v[j];
            v[i] /= A[i * K + i];
        }
        for (int i = K - 1; i >= 0; i--)
            for (int j = i + 1; j < K; j++)
                v[i] -= A[j * K + i] * v[j];
        for (int i = K - 1; i >= 0; i--) {
            float t = v[i];
            v[i] = v[piv[i]];
            v[piv[i]] = t;
        }
    } else {
        for (int i = 0; i < K; i++) {
            float t = v[i];
            v[i] = v[piv[i]];
            v[piv[i]] = t;
        }
        for (int i = 0; i < K; i++)
            for (int j = 0; j < i; j++)
                v[i] -= A[i * K + j] * v[j];
        for (int i = K - 1; i >= 0; i--) {
            for (int j = i + 1; j < K; j++)
                v[i] -= A[i * K + j] * v[j];
            v[i] /= A[i * K + i];
        }
    }
}
// Initialize the same residual with contact-local proximal updates. A Newton
// residual line search can stall at a change of sliding direction when several
// supports carry load. Each block here reads the latest impulses on all other
// blocks and keeps its own update inside the conditional Coulomb disk.
inline void block_proximal_sweeps(int K,
                                  device const float* W,
                                  device const float* b,
                                  device const BlockSite* sites,
                                  device float* lambda,
                                  device float* x,
                                  int sweeps,
                                  bool shifted) {
    for (int it = 0; it < sweeps; ++it) {
        for (int i = 0; i < K; i += 3) {
            float3 u;
            float shift = 1.e-9f;
            for (int k = 0; k < 3; ++k) {
                device const float* row = W + (i + k) * K;
                shift = max(shift, abs(row[i]) + abs(row[i + 1]) + abs(row[i + 2]));
                float v = b[i + k];
                for (int j = 0; j < K; ++j)
                    v += row[j] * lambda[j];
                u[k] = v;
            }
            u -= shift * float3(lambda[i], lambda[i + 1], lambda[i + 2]);
            float e = sites[i / 3].settings.x, a = W[i * K + i];
            float root = length(float2(u.x, 2 * sqrt(shift * e)));
            float n = a < 1.e-10f ? 0.f : (u.x < 0 ? (root - u.x) / (2 * shift) : 2 * e / (root + u.x));
            float r = n * sites[i / 3].normal.w;
            float speed = length(u.yz);
            float2 unit = speed > 0 ? u.yz / speed : float2(0);
            float lo = 0, hi = 1;
            if (r > 0 && speed > 0) {
                // speed = shift*r*z + 2e*z/(r*(1-z²)), z = |lambda_t|/r.
                for (int j = 0; j < 24; ++j) {
                    float z = .5f * (lo + hi);
                    if ((shift * r * z - speed) * (1 - z) * (1 + z) + (2 * e / r) * z > 0)
                        hi = z;
                    else
                        lo = z;
                }
            } else
                hi = 0;
            float z = .5f * (lo + hi);
            lambda[i] = n;
            lambda[i + 1] = -r * z * unit.x;
            lambda[i + 2] = -r * z * unit.y;
            x[i] = u.x + (shift - a) * n;
            float slip = z < .5f && r > 0 ? 2 * e * z / (r * (1 - z * z)) : speed - shift * r * z;
            if (shifted)
                slip += block_shift(K, W, i + 1) * r * z;
            x[i + 1] = slip * unit.x;
            x[i + 2] = slip * unit.y;
        }
    }
}

// Solve the coupled contact equations and record their implicit derivative.
// The shifted tangent coordinate is used only when the ordinary residual
// stalls on redundant, heavily loaded supports. Specialize the two coordinate
// choices so the ordinary Newton loop keeps its closed-form tangent response.
template <bool shifted>
inline bool block_contact_root(int K,
                               device float2* rows,
                               device const BlockSite* sites,
                               device const float* b,
                               device float* W,
                               device float& error) {
    device float* A = W + K * K;
    device float* D = A + K * K;
    device float* x = D + 3 * K;
    device float* candidate = x + K;
    device float* impulses = candidate + K;
    device float* res = impulses + K;
    device float* dx = res + K;
    device int* piv = (device int*)(dx + K);
    for (int i = 0; i < K; i++)
        x[i] = b[i];
    float norm = INFINITY;
    for (int stage = 0; stage < 33; stage++) {
        if ((stage == 3 || stage == 20) && norm < 1.e-5f)
            break;
        float scale = stage == 0 ? 16.f : (stage == 1 ? 4.f : 1.f);
        float muScale = 1;
        if (stage >= 3 && stage < 20) {
            if (stage == 3)
                for (int k = 0; k < K; k++)
                    x[k] = b[k];
            muScale = float(stage - 3) / 16;
        }
        if (stage >= 20 && stage < 28) {
            scale = float(1 << (27 - stage));
            if (stage == 20)
                for (int k = 0; k < K; k += 3) {
                    float a = max(W[k * K + k], 1.e-9f), n = max(1.f, -b[k] / a);
                    x[k] = sites[k / 3].settings.x * scale / n - a * n;
                    x[k + 1] = x[k + 2] = 0;
                }
        }
        if (stage >= 28) {
            if (norm < 1.e-5f)
                break;
            device float* warm = (device float*)(piv + K);
            if (stage == 28)
                for (int k = 0; k < K; ++k)
                    warm[k] = 0;
            block_proximal_sweeps(K, W, b, sites, warm, x, 16 << (2 * (stage - 28)), shifted);
        }
        for (int it = 0; it < 45; it++) {
            norm = block_system(K, x, b, W, sites, scale, muScale, shifted, impulses, D, res);
            if (norm < 1.e-5f || !block_factor(K, W, D, A, piv, shifted))
                break;
            for (int i = 0; i < K; i++)
                dx[i] = -res[i];
            block_solve(K, A, piv, dx, false);
            bool improved = false;
            float rate = 1;
            for (int j = 0; j < 20; j++, rate *= .5f) {
                for (int i = 0; i < K; i++)
                    candidate[i] = x[i] + rate * dx[i];
                if (block_system(K, candidate, b, W, sites, scale, muScale, shifted, impulses, D, res) < norm) {
                    for (int i = 0; i < K; i++)
                        x[i] = candidate[i];
                    improved = true;
                    break;
                }
            }
            if (!improved)
                break;
        }
    }
    norm = block_system(K, x, b, W, sites, 1, 1, shifted, impulses, D, res);
    if (!block_factor(K, W, D, A, piv, shifted)) {
        error = INFINITY;
        return false;
    }
    error = norm;
    if (!(norm <= 1.e-4f))
        return false;
    // -(d impulse/db)^T J H^-1, one transpose solve per generalized
    // velocity output. The backward application contracts all rows once.
    for (int d = 0; d < N; d++) {
        for (int k = 0; k < K; k++) {
            int base = k - k % 3;
            float value = 0;
            for (int t = 0; t < 3; t++)
                value += D[3 * base + 3 * t + k % 3] * rows[(base + t) * (N + 1) + d].y;
            dx[k] = value;
        }
        block_solve(K, A, piv, dx, true);
        for (int k = 0; k < K; k++)
            rows[k * (N + 1) + d].y = -dx[k];
    }
    return true;
}
kernel void block_coulomb(constant Config& c [[buffer(0)]],
                          device float2* tape [[buffer(1)]],
                          device const BlockSite* allSites [[buffer(2)]],
                          device const float* bias [[buffer(3)]],
                          device float* scratch [[buffer(4)]],
                          device float* errors [[buffer(5)]],
                          constant BlockLayout& l [[buffer(6)]],
                          uint w [[thread_position_in_grid]]) {
    if (w >= c.worlds)
        return;
    int maxK = 3 * l.points;
    device const BlockSite* sites = allSites + w * l.points;
    int K = 0;
    while (K < maxK && sites[K / 3].ids.w)
        K += 3;
    device float2* header = tape + w * (l.slots * (N + 1) + 1);
    header[0] = float2(K, -1);
    errors[w] = 0;
    if (K == 0)
        return;
    device float2* rows = header + 1;
    device const float* b = bias + w * maxK;
    device float* W = scratch + w * (2 * maxK * maxK + 10 * maxK);
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) {
            float val = 0;
            for (int d = 0; d < N; d++)
                val += rows[i * (N + 1) + d].x * rows[j * (N + 1) + d].y;
            W[i * K + j] = val + ((i == j && i % 3 == 0) ? sites[i / 3].offset.w : 0.f);
        }
    }
    if (!block_contact_root<false>(K, rows, sites, b, W, errors[w]))
        block_contact_root<true>(K, rows, sites, b, W, errors[w]);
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
    if (normalRowIndex >= 0) {
        int r = w * c.maxRows + normalRowIndex;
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
// localized at anchor birth. The free-root increment matches free_root_rotation.
kernel void block_anchor_response(constant Config& c [[buffer(0)]],
                                  device const BlockSite* sites [[buffer(1)]],
                                  device const float2* basis [[buffer(2)]],
                                  device const Pose* poses [[buffer(3)]],
                                  device const float4* active [[buffer(4)]],
                                  device float* output [[buffer(5)]],
                                  constant BlockLayout& l [[buffer(6)]],
                                  device const float4* sources [[buffer(7)]],
                                  device const Observed* obs [[buffer(8)]],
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
        if (active[w * N + d].w == -2) {
            float3 delta = float3(q[d], q[d + 1], q[d + 2]);
            float3 t = float3(active[w * N + d].x, active[w * N + d + 1].x, active[w * N + d + 2].x);
            float scalar = active[w * N + d].y;
            delta = scalar * (scalar * delta + cross(t, delta));
            for (int k = 0; k < 3; k++)
                q[d + k] = delta[k];
        }
}

kernel void block_support_modes(constant Config& c [[buffer(0)]],
                                device const BlockSite* sites [[buffer(1)]],
                                device const float2* basis [[buffer(2)]],
                                device const Probe* probes [[buffer(3)]],
                                device float* output [[buffer(4)]],
                                constant BlockLayout& l [[buffer(5)]],
                                uint id [[thread_position_in_grid]]) {
    uint w = id / 8, axis = id % 4, side = id % 8 / 4;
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
        float bias = axis == 0 ? (k % 3 == 0 ? -row[N].x : s.settings.y) * dir.z : dir[axis - 1];
        for (int d = 0; d < N; d++)
            v[d] -= sign * bias * row[d].y;
    }
    for (int d = 0; d < N; d++)
        output[id * N + d] = v[d];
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
                                   uint id [[thread_position_in_grid]]) {
    uint w = id / N, col = id % N;
    if (w >= c.worlds)
        return;
    int count = int(basis[w * (1 + l.slots * (N + 1))].x) / 3;
    if (!count)
        return;
    WitnessMotion links[PROXY_JOINTS];
    contact_motion(c, w, col, tree, poses, comWorld, xc, com, S, vel, links);
    for (int p = 0; p < count; p++) {
        BlockSite s = sites[w * l.points + p];
        float3 relative = 0, relativeMid = 0;
        int a = s.ids.x < 0 ? -1 : int(w * c.bodies) + s.ids.x;
        int b = s.ids.y < 0 ? -1 : int(w * c.bodies) + s.ids.y;
        float3 mid =
            .5f * (block_point(a, s.a.xyz, poses) + block_point(b, s.b.xyz, poses) + (s.b.w - s.a.w) * s.normal.xyz);
        for (int side = 0; side < 2; side++) {
            int body = s.ids[side];
            if (body < 0 || joints[body] < 0)
                continue;
            int b = w * c.bodies + body;
            float sign = side == 0 ? 1.f : -1.f;
            float4 point = side == 0 ? s.a : s.b;
            float3 lever = block_point(b, point.xyz, poses) - sign * point.w * s.normal.xyz - comWorld[b].xyz;
            float3 material = contact_material_lever(lever, sign * s.normal.xyz, s.radii[side]);
            WitnessMotion m = links[joints[body]];
            relative += sign * (m.linear.d + cross(m.angular.d, lever) + cross(m.angular.x, cross(m.theta, material)));
            float3 centerLever = mid - comWorld[b].xyz;
            relativeMid += sign
                           * (m.linear.d + cross(m.angular.d, centerLever)
                              + cross(m.angular.x, cross(m.theta, centerLever + sign * s.radii[side] * s.normal.xyz)));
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
