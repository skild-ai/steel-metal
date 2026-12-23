// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The solve: warm start, every sweep over the row colors with propagation through the
// articulations after each, the velocity pass, integration, and the tables the next substep
// warm-starts from.
//
// Up to a few thousand bodies one threadgroup solves a substep in one dispatch, `solve`, with a
// barrier between the colors of a sweep. Body twists and the impulses accumulated on link bodies
// are in threadgroup memory while the scene fits there (Common.metal, BODY_SCRATCH), so a row
// touches device memory only for its own record.
//
// Past that (WIDE) one threadgroup is too few threads, and the host sequences the solve
// (SolveStep): the rows of each exact color are a dispatch of their own, `solve_wide`, over as
// many threadgroups as the host chose for them, and between two sweeps one threadgroup runs `solve` for
// what is not a row of an exact color: the colors the host did not dispatch, the batches, joint
// and articulation rows, propagation, and the opening and closing of the solve. The solve's
// state is then all in device memory. The rows solved and their order within a sweep are the
// same either way.


// Steel's torsional and rolling friction cone for articulated contacts. The five rows (t1, t2,
// spin, roll 1, roll 2) minimize their quadratic over the cone in coefficient-normalized impulses
// y = lambda / mu: the elliptic ball by a More-Sorensen trust region with a proximal fallback, the
// pyramidal set by an accelerated projected gradient for the face and then weighted trust regions.
// The answer is relaxed by omega and line-searched from the current impulses moved into the cone.
struct Vector5 {
    float v[5];
};
struct Matrix5 {
    float m[25];
};
struct Active5 {
    bool v[5];
};
struct BallSolve {
    Vector5 y;
    bool ok;
    bool interior;
    float alpha;
};

static inline float euclidean_norm(const thread Vector5& y) {
    float s = 0;
    for (uint k = 0; k < 5u; k++) {
        s += y.v[k] * y.v[k];
    }
    return sqrt(s);
}
static inline float cone_norm(const thread Vector5& y) {
    return euclidean_norm(y);
}
// Projection onto the elliptic friction cone.
static inline void project_to_cone(thread Vector5& y, float3, float load) {
    const float n = cone_norm(y);
    if (n > load) {
        for (uint k = 0; k < 5u; k++) {
            y.v[k] *= load / n;
        }
    }
}
// The live rows of a block as a packed symmetric system (lower triangle, row by row). A row is live
// when it is active and has a positive diagonal; a dead row becomes an identity row with a zero
// right side, so its solution is zero and the factorization needs no case for it.
struct BallSystem {
    float m[15];
    float b[5];
    bool live[5];
};
static inline uint packed(uint k, uint l) {
    return k * (k + 1u) / 2u + l;
}

static inline BallSystem live_system(const thread Matrix5& H, const thread Vector5& c, const thread Active5& active) {
    BallSystem s;
    for (uint k = 0; k < 5u; k++) {
        s.live[k] = active.v[k] && H.m[k * 5u + k] > 0;
    }
    for (uint k = 0; k < 5u; k++) {
        s.b[k] = s.live[k] ? c.v[k] : 0.0f;
        for (uint l = 0; l < k; l++) {
            s.m[packed(k, l)] = (s.live[k] && s.live[l]) ? H.m[k * 5u + l] : 0.0f;
        }
        s.m[packed(k, k)] = s.live[k] ? H.m[k * 5u + k] : 1.0f;
    }
    return s;
}

// Cholesky of the system with alpha added to its live diagonals: L below the diagonal, and the
// reciprocals of L's diagonal in d. Fails when a pivot keeps under 1e-6 of its diagonal.
static inline bool factor(const thread BallSystem& s, float alpha, thread float* L, thread float* d) {
    for (uint k = 0; k < 5u; k++) {
        for (uint l = 0; l < k; l++) {
            float v = s.m[packed(k, l)];
            for (uint m = 0; m < l; m++) {
                v -= L[packed(k, m)] * L[packed(l, m)];
            }
            L[packed(k, l)] = v * d[l];
        }
        const float diagonal = s.m[packed(k, k)] + (s.live[k] ? alpha : 0.0f);
        float v = diagonal;
        for (uint m = 0; m < k; m++) {
            v -= L[packed(k, m)] * L[packed(k, m)];
        }
        if (!(v > 1e-6f * diagonal)) {
            return false;
        }
        d[k] = rsqrt(v);
    }
    return true;
}
static inline void solve_lower(const thread float* L, const thread float* d, thread float* x) {
    for (uint k = 0; k < 5u; k++) {
        for (uint m = 0; m < k; m++) {
            x[k] -= L[packed(k, m)] * x[m];
        }
        x[k] *= d[k];
    }
}
static inline void solve_upper(const thread float* L, const thread float* d, thread float* x) {
    for (uint kk = 0; kk < 5u; kk++) {
        const uint k = 4u - kk;
        for (uint m = k + 1u; m < 5u; m++) {
            x[k] -= L[packed(m, k)] * x[m];
        }
        x[k] *= d[k];
    }
}

// y = -(H + alpha I)^-1 c, with alpha by Newton's method on 1 / |y(alpha)| inside a bracket. ok
// when it met the 1e-5 boundary residual or found an interior minimizer. The search starts from
// `start`, the multiplier the same block ended on at its previous visit (0 when there is none): a
// contact that keeps sliding then needs one or two factorizations instead of a search from zero.
static inline BallSolve
solve_in_ball(const thread Matrix5& H, const thread Vector5& c, const thread Active5& active, float load, float start) {
    BallSolve r = {};
    const BallSystem s = live_system(H, c, active);
    float cn = 0;
    for (uint k = 0; k < 5u; k++) {
        cn += s.b[k] * s.b[k];
    }
    cn = sqrt(cn);
    r.interior = !(cn > 0);
    r.ok = true;
    if (!(load > 0 && cn > 0)) {
        return r;
    }
    r.ok = false;
    float lo = 0, hi = cn / load, alpha = clamp(start, 0.0f, hi);
    // An interior minimizer shows only at alpha = 0, which a warm start has not tried yet.
    bool zero_tried = alpha == 0;
    float L[15], d[5];
    for (uint it = 0; it < 40u; it++) {
        float next = -1.0f;
        if (factor(s, alpha, L, d)) {
            float y[5], w[5];
            for (uint k = 0; k < 5u; k++) {
                y[k] = -s.b[k];
            }
            solve_lower(L, d, y);
            solve_upper(L, d, y);
            float nn = 0;
            for (uint k = 0; k < 5u; k++) {
                r.y.v[k] = y[k];
                w[k] = y[k];
                nn += y[k] * y[k];
            }
            const float n = sqrt(nn);
            if (alpha == 0 && n <= load) {
                r.interior = true;
                r.ok = true;
                return r;
            }
            if (abs(n - load) <= 1e-5f * load) {
                r.ok = true;
                r.alpha = alpha;
                break;
            }
            if (n < load) {
                hi = alpha;
            } else {
                lo = alpha;
            }
            solve_lower(L, d, w);
            float wn = 0;
            for (uint k = 0; k < 5u; k++) {
                wn += w[k] * w[k];
            }
            next = alpha + nn / wn * (n - load) / load;
        } else {
            lo = alpha;
        }
        if (hi - lo <= 1e-4f * hi) {
            break;
        }
        if (next > lo && next < hi) {
            alpha = next;
        } else if (lo > 0) {
            alpha = sqrt(lo * hi);
        } else {
            alpha = zero_tried ? 1e-3f * hi : 0.0f;
        }
        zero_tried = zero_tried || alpha == 0;
    }
    const float n = euclidean_norm(r.y);
    if (n > load) {
        for (uint k = 0; k < 5u; k++) {
            r.y.v[k] *= load / n;
        }
    }
    return r;
}

// The same minimizer from the block's spectrum (H = V diag(values) V', which prepare stores with
// the row): in the eigenbasis y(alpha) = -e / (values + alpha), so each step of the search costs
// five terms instead of a factorization and three solves. Directions H does not act on take no
// part unless the right side pushes along them.
struct Spectrum5 {
    float values[5];
    float vectors[25];
};

static inline BallSolve
solve_in_ball(const thread Spectrum5& spectrum, const thread Vector5& c, float load, float start) {
    BallSolve r = {};
    float e[5], z[5] = {};
    float cn = 0, largest = 0;
    for (uint i = 0; i < 5u; i++) {
        e[i] = 0;
        for (uint k = 0; k < 5u; k++) {
            e[i] += spectrum.vectors[k * 5u + i] * c.v[k];
        }
        cn += e[i] * e[i];
        largest = max(largest, spectrum.values[i]);
    }
    cn = sqrt(cn);
    r.interior = !(cn > 0);
    r.ok = true;
    if (!(load > 0 && cn > 0)) {
        return r;
    }
    r.ok = false;
    float lo = 0, hi = cn / load, alpha = clamp(start, 0.0f, hi);
    bool zero_tried = alpha == 0;
    for (uint it = 0; it < 40u; it++) {
        float next = -1.0f;
        // Singular where a direction the right side pushes along has (nearly) no stiffness.
        bool regular = true;
        float nn = 0, wn = 0;
        for (uint i = 0; i < 5u; i++) {
            const float d = spectrum.values[i] + alpha;
            if (d > 1e-6f * (largest + alpha)) {
                z[i] = -e[i] / d;
                nn += z[i] * z[i];
                wn += z[i] * z[i] / d;
            } else {
                z[i] = 0;
                regular = regular && e[i] == 0;
            }
        }
        if (regular) {
            const float n = sqrt(nn);
            if (alpha == 0 && n <= load) {
                r.interior = true;
                r.ok = true;
                break;
            }
            if (abs(n - load) <= 1e-5f * load) {
                r.ok = true;
                r.alpha = alpha;
                break;
            }
            if (n < load) {
                hi = alpha;
            } else {
                lo = alpha;
            }
            next = alpha + nn / wn * (n - load) / load;
        } else {
            lo = alpha;
        }
        if (hi - lo <= 1e-4f * hi) {
            break;
        }
        if (next > lo && next < hi) {
            alpha = next;
        } else if (lo > 0) {
            alpha = sqrt(lo * hi);
        } else {
            alpha = zero_tried ? 1e-3f * hi : 0.0f;
        }
        zero_tried = zero_tried || alpha == 0;
    }
    for (uint k = 0; k < 5u; k++) {
        r.y.v[k] = 0;
        for (uint i = 0; i < 5u; i++) {
            r.y.v[k] += spectrum.vectors[k * 5u + i] * z[i];
        }
    }
    const float n = euclidean_norm(r.y);
    if (n > load) {
        for (uint k = 0; k < 5u; k++) {
            r.y.v[k] *= load / n;
        }
    }
    return r;
}

// Whether the block is solved from its spectrum: the elliptic cone without creep compliance, whose
// matrix does not change between visits.
constant bool spectral_block = true;

// Minimize 0.5 y'Hy + c'y over |y| <= load. When dependent rows defeat the factorization, add a
// proximal term 0.5 rho (y - centre / scale)' diag(H) (y - centre / scale), with rho raised tenfold
// until the ball solve converges.
static inline BallSolve trust_region(const thread Matrix5& H,
                                     const thread Vector5& c,
                                     const thread Active5& active,
                                     float load,
                                     const thread Vector5& centre,
                                     const thread Vector5& scale,
                                     float start) {
    const BallSolve first = solve_in_ball(H, c, active, load, start);
    if (first.ok) {
        return first;
    }
    Vector5 ce = {};
    for (uint k = 0; k < 5u; k++) {
        ce.v[k] = (active.v[k] && scale.v[k] > 0) ? centre.v[k] / scale.v[k] : 0.0f;
    }
    float rho = 1e-5f;
    for (uint it = 0; it < 7u; it++) {
        Matrix5 K = H;
        Vector5 g = {};
        for (uint k = 0; k < 5u; k++) {
            const float weight = (active.v[k] && H.m[k * 5u + k] > 0) ? rho * H.m[k * 5u + k] : 0.0f;
            K.m[k * 5u + k] += weight;
            g.v[k] = c.v[k] - weight * ce.v[k];
        }
        rho *= 10.0f;
        const BallSolve t = solve_in_ball(K, g, active, load, 0.0f);
        if (!t.ok) {
            continue;
        }
        bool finite = true;
        for (uint k = 0; k < 5u; k++) {
            finite = finite && abs(t.y.v[k]) < 3.0e38f;
        }
        if (finite) {
            return t;
        }
    }
    return first;
}

// The face of the pyramidal minimizer: accelerated projected gradient from y0 in group-scaled
// coordinates.
static inline Vector5 descend_on_pyramid(const thread Matrix5& H,
                                         const thread Vector5& c,
                                         const thread Active5& active,
                                         float load,
                                         const thread Vector5& y0) {
    Vector5 s = {};
    float3 w = float3(1.0f);
    for (uint g = 0; g < 3u; g++) {
        const uint first = g == 0u ? 0u : (g == 1u ? 2u : 3u);
        const uint n = g == 1u ? 1u : 2u;
        float largest = 0;
        for (uint k = first; k < first + n; k++) {
            largest = max(largest, active.v[k] ? H.m[k * 5u + k] : 0.0f);
        }
        const float scale = largest > 0 ? sqrt(largest) : 1.0f;
        w[g] = 1.0f / scale;
        for (uint k = first; k < first + n; k++) {
            s.v[k] = scale;
        }
    }
    Matrix5 Hu = {};
    Vector5 cu = {}, u = {}, z = {};
    float lipschitz = 0;
    for (uint k = 0; k < 5u; k++) {
        float row_sum = 0;
        for (uint l = 0; l < 5u; l++) {
            Hu.m[k * 5u + l] = H.m[k * 5u + l] / (s.v[k] * s.v[l]);
            row_sum += abs(Hu.m[k * 5u + l]);
        }
        lipschitz = max(lipschitz, active.v[k] ? row_sum : 0.0f);
        cu.v[k] = c.v[k] / s.v[k];
        u.v[k] = y0.v[k] * s.v[k];
    }
    project_to_cone(u, w, load);
    z = u;
    float momentum = 1.0f;
    for (uint it = 0; it < 64u && lipschitz > 0; it++) {
        Vector5 next = {};
        for (uint k = 0; k < 5u; k++) {
            float gradient = cu.v[k];
            for (uint l = 0; l < 5u; l++) {
                gradient += Hu.m[k * 5u + l] * z.v[l];
            }
            next.v[k] = active.v[k] ? z.v[k] - gradient / lipschitz : 0.0f;
        }
        project_to_cone(next, w, load);
        const float r0 = length(float2(next.v[0] - z.v[0], next.v[1] - z.v[1])) * w[0];
        const float r1 = abs(next.v[2] - z.v[2]) * w[1];
        const float r2 = length(float2(next.v[3] - z.v[3], next.v[4] - z.v[4])) * w[2];
        const float residual = max(r0, max(r1, r2));
        float ascent = 0;
        for (uint k = 0; k < 5u; k++) {
            ascent += (z.v[k] - next.v[k]) * (next.v[k] - u.v[k]);
        }
        if (ascent > 0) {
            momentum = 1.0f;
        }
        const float next_momentum = 0.5f * (1.0f + sqrt(1.0f + 4.0f * momentum * momentum));
        const float blend = (momentum - 1.0f) / next_momentum;
        for (uint k = 0; k < 5u; k++) {
            z.v[k] = next.v[k] + blend * (next.v[k] - u.v[k]);
            u.v[k] = next.v[k];
        }
        momentum = next_momentum;
        if (residual <= 1e-5f * load) {
            break;
        }
    }
    Vector5 y = {};
    for (uint k = 0; k < 5u; k++) {
        y.v[k] = u.v[k] / s.v[k];
    }
    return y;
}

// One visit of the block: H0 and g0 are the rows' response and current velocity residual, mu_in
// the row coefficients, lambda the current impulses, load_in the normal impulse. Returns the new
// impulses. `multiplier` carries the block's trust-region multiplier from one visit to the next.
static inline Vector5 solve_angular_block(const thread Matrix5& H0,
                                          const thread Spectrum5& spectrum,
                                          const thread Vector5& g0,
                                          const thread Vector5& mu_in,
                                          const thread Vector5& lambda,
                                          float load_in,
                                          float relaxation, thread float& multiplier) {
    const float load = max(load_in, 0.0f);
    // Without load the cone is a point: every impulse of the block is zero.
    if (!(load > 0)) {
        multiplier = 0;
        return Vector5{};
    }
    Vector5 mu = {};
    Matrix5 H = H0;
    Vector5 gradient = g0;
    float largest = 0;
    for (uint k = 0; k < 5u; k++) {
        mu.v[k] = max(mu_in.v[k], 0.0f);
        largest = max(largest, H.m[k * 5u + k]);
    }
    Active5 active = {};
    Vector5 compliance = {};
    for (uint k = 0; k < 5u; k++) {
        active.v[k] = mu.v[k] > 0 && H.m[k * 5u + k] > 1e-12f * largest;
        compliance.v[k] = 0.0f;
    }
    Vector5 y0 = {}, c = {}, y = {};
    BallSolve region;
    if (spectral_block) {
        // In y = lambda / mu the right side is mu (g - H lambda), over the active rows.
        for (uint k = 0; k < 5u; k++) {
            float v = g0.v[k];
            for (uint l = 0; l < 5u; l++) {
                v -= H0.m[k * 5u + l] * (active.v[l] ? lambda.v[l] : 0.0f);
            }
            c.v[k] = active.v[k] ? v * mu.v[k] : 0.0f;
        }
        region = solve_in_ball(spectrum, c, load, multiplier);
    } else {
        for (uint k = 0; k < 5u; k++) {
            y0.v[k] = active.v[k] ? lambda.v[k] / mu.v[k] : 0.0f;
            gradient.v[k] = active.v[k] ? gradient.v[k] * mu.v[k] : 0.0f;
            for (uint l = 0; l < 5u; l++) {
                H.m[k * 5u + l] *= mu.v[k] * mu.v[l];
            }
        }
        for (uint k = 0; k < 5u; k++) {
            float v = gradient.v[k];
            for (uint l = 0; l < 5u; l++) {
                v -= H.m[k * 5u + l] * y0.v[l];
            }
            c.v[k] = active.v[k] ? v : 0.0f;
        }
        region = trust_region(H, c, active, load, lambda, mu_in, multiplier);
    }
    y = region.y;
    multiplier = region.alpha;
    const bool sticks = region.interior && cone_norm(y) <= load;
    if (!sticks) {
        project_to_cone(y, float3(1.0f), load);
    }
    // Relax by omega, then line-search from the current impulses moved into the cone.
    Vector5 step = {}, shift = {};
    for (uint k = 0; k < 5u; k++) {
        step.v[k] = lambda.v[k] + relaxation * (mu.v[k] * y.v[k] - lambda.v[k]);
    }
    if (relaxation != 1.0f) {
        for (uint k = 0; k < 5u; k++) {
            y.v[k] = active.v[k] ? step.v[k] / mu_in.v[k] : 0.0f;
        }
        project_to_cone(y, float3(1.0f), load);
        for (uint k = 0; k < 5u; k++) {
            step.v[k] = mu.v[k] * y.v[k];
        }
    }
    for (uint k = 0; k < 5u; k++) {
        y.v[k] = active.v[k] ? lambda.v[k] / mu_in.v[k] : 0.0f;
    }
    project_to_cone(y, float3(1.0f), load);
    for (uint k = 0; k < 5u; k++) {
        const float b = mu.v[k] * y.v[k];
        shift.v[k] = b - lambda.v[k];
        step.v[k] -= b;
    }
    float slope = 0, curvature = 0;
    for (uint k = 0; k < 5u; k++) {
        float hs = 0, hp = 0;
        for (uint l = 0; l < 5u; l++) {
            hs += H0.m[k * 5u + l] * shift.v[l];
            hp += H0.m[k * 5u + l] * step.v[l];
        }
        slope += step.v[k] * (g0.v[k] + hs + compliance.v[k] * (lambda.v[k] + shift.v[k]));
        curvature += step.v[k] * (hp + compliance.v[k] * step.v[k]);
    }
    const float t = slope < 0 ? (curvature > -slope ? -slope / curvature : 1.0f) : 0.0f;
    Vector5 out = {};
    for (uint k = 0; k < 5u; k++) {
        out.v[k] = lambda.v[k] + shift.v[k] + (t > 0 ? t * step.v[k] : 0.0f);
    }
    return out;
}

// The fixed-point unit of the shared bodies' accumulators: 2^-22 m/s (or rad/s).
constant float velocity_quantum = 2.384185791015625e-07f;

struct Solve {
    const device float4* scene_f;
    const device uint* scene_u;
    device float4* poses;
    device float4* twists;
    device atomic_uint* counters;
    device atomic_uint* schedule;
    device float4* rows;
    device atomic_uint* warm;
    device atomic_uint* stats;
    // The joint-rate change of an articulation per unit impulse on each dof: one column of the
    // inverse joint-space inertia per dof, NDA entries each, rebuilt at the start of the solve.
    device float* joint_response;
    // For contact detection: every body's twist after the last substep (two records per body),
    // every body's twist when contacts were last detected, and where that twist would have carried
    // each body's centre by now.
    device float4* motion;
    // Three records per body: the rows of a free body's world inverse inertia, with its inverse
    // mass in the first one's w. Written at the start of the solve.
    device float4* body_response;
    // What the links answer to each row (Common.metal, ResponseBase).
    const device float4* responses;
    Articulations links;
    constant StepParams& params;
    // Shared by the threadgroup for the whole solve.
    BODY_SCRATCH float4* body_twist;   // (linear, angular) per body
    BODY_SCRATCH float4* link_impulse; // accumulated (force, torque) per link body
    SOLVE_SCRATCH float* joint_rate;   // joint velocities being solved
    threadgroup uint2& shared_pair;
    threadgroup uint* color_start;
    threadgroup float* reduction;    // one per thread
    SOLVE_SCRATCH float2* momentum;  // (k, beta), one record
    threadgroup uint& shared_bodies; // bodies the coloring made shared
    threadgroup uint& exact_colors;  // colors before the batches
    // The velocity pass solves rows without position bias or regularization.
    bool velocity_pass;
    // The rows of the closures between bodies (Common.metal, ClosureRecord).
    device float4* pins = nullptr;

    // Kernels with threadgroup storage cache per-world unit loads here.
    // Other kernels read the loads directly from device memory.
    threadgroup float* cached_unit_loads = nullptr;
    threadgroup uint* device_colors = nullptr;
    threadgroup atomic_uint* tg_shared_acc = nullptr;
    threadgroup float* pinch_sram = nullptr;
    bool unit_cache_active = false;
    uint region_cache_offset = 0;
    // Specialize the disabled path so tracking cannot change fast-math
    // contraction or introduce a reduction in a fixed-iteration sweep.
    float sweep_max_dv = 0.0f;

    inline void record_dv_scalar(float dv) {
        sweep_max_dv = max(sweep_max_dv, abs(dv));
    }
    inline void record_dv(float3 dv) {
        const float3 a = abs(dv);
        sweep_max_dv = max(sweep_max_dv, max(a.x, max(a.y, a.z)));
    }
    bool sweep_converged(uint worker) {
        if (!TRACK_CONVERGENCE || params.convergence_epsilon <= 0.0f) {
            return false;
        }
        const float simd_m = simd_max(sweep_max_dv);
        if ((worker & 31u) == 0u) {
            reduction[worker >> 5u] = simd_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint simd_groups = (solve_threads + 31u) / 32u;
        if (worker == 0u) {
            float m = reduction[0];
            for (uint g = 1u; g < simd_groups; g++) {
                m = max(m, reduction[g]);
            }
            reduction[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool done = reduction[0] <= params.convergence_epsilon;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return done;
    }

    Bodies bodies() const { return Bodies{scene_f}; }

    // A body's twist at the start of the step, kept for the rows that need it.
    Twist start_twist(int body) const {
        if (body < 0) {
            return Twist{float3(0), float3(0)};
        }
        const uint o = A_SNAP + uint(body) * 8u;
        return Twist{links.load3(o), links.load3(o + 4u)};
    }
    Twist twist(int body) const {
        if (body < 0) {
            return Twist{float3(0), float3(0)};
        }
        return Twist{body_twist[uint(body) * 2u].xyz, body_twist[uint(body) * 2u + 1u].xyz};
    }
    // Impulses on link bodies are accumulated and propagated through the tree after the sweep.
    bool is_articulated(int a, int b) const {
        const Bodies table = bodies();
        return (a >= 0 && table.kind(a) >= body_link) || (b >= 0 && table.kind(b) >= body_link);
    }

    // A body's index if it is an articulation link, otherwise -1.
    int link_or_none(int body) const { return (NA != 0u && body >= 0 && bodies().kind(body) == body_link) ? body : -1; }

    // Accumulate a contact impulse on a link (`body` from `link_or_none`) for the articulation's
    // propagation pass. Free bodies need none: their twists already carry it. A shared link takes
    // it through its accumulator, like its twist.
    void add_link_impulse(int body, uint share, float3 force, float3 torque) {
        if (body < 0) {
            return;
        }
        if (share != not_shared) {
            const float2 quanta = impulse_quanta(body);
            accumulate(share, 6u, force, quanta.x);
            accumulate(share, 9u, torque, quanta.y);
            return;
        }
        link_impulse[uint(body) * 2u] += float4(force, 0);
        link_impulse[uint(body) * 2u + 1u] += float4(torque, 0);
    }

    // The pooled normal load of a unit's friction patch. A unit's rows share both bodies, so they
    // never run concurrently and plain updates suffice.
    float unit_load(uint unit) const {
        return unit_cache_active ? cached_unit_loads[unit] : links.art[A_ULOAD + unit];
    }
    void add_unit_load(uint unit, float delta) {
        if (unit_cache_active) cached_unit_loads[unit] += delta;
        else links.art[A_ULOAD + unit] += delta;
    }
    void store_unit_load(uint unit, float value) {
        if (unit_cache_active) cached_unit_loads[unit] = value;
        else links.art[A_ULOAD + unit] = value;
    }

    float patch_load(uint unit, uint row) const {
        const uint group = as_type<uint>(rows[row * ROWS + PO + 3u].x);
        if (!(group & patch_multi)) return unit_load(unit);
        const uint owner = group & ~patch_multi;
        return region_cache_offset ? cached_unit_loads[region_cache_offset + owner] : rows[owner * ROWS + PO + 2u].w;
    }

    void add_patch_load(uint unit, uint row, float delta) {
        const uint group = as_type<uint>(rows[row * ROWS + PO + 3u].x);
        if (!(group & patch_multi)) {
            add_unit_load(unit, delta);
            return;
        }
        const uint owner = group & ~patch_multi;
        if (region_cache_offset) cached_unit_loads[region_cache_offset + owner] += delta;
        else rows[owner * ROWS + PO + 2u].w += delta;
    }
    // Called after begin(): the schedule and immutable slot table are now visible.
    // The runtime decision is uniform across this world's threadgroup. Unit indices
    // are compact [0, shared_pair.x); exceeding the bound keeps the original path.
    void begin_unit_cache(uint worker) {
        unit_cache_active = cached_unit_loads != nullptr && shared_pair.x <= 2048u;
        if (!unit_cache_active) return;
        // Disjoint colors share these sums between sweeps. A compact scene stores region
        // loads after its unit loads in the existing 8 KiB cache, avoiding a device
        // fence after every exact color of an ordinary compound contact.
        if (PATCH == 1u && load(schedule + S_USTART + shared_pair.x) <= 2048u - shared_pair.x)
            region_cache_offset = shared_pair.x;
        for (uint unit = worker; unit < shared_pair.x; unit += solve_threads) {
            cached_unit_loads[unit] = links.art[A_ULOAD + unit];
        }
        for (uint color = worker; color < NCOL; color += solve_threads) {
            uint needs_device = 0u;
            if ((TORS == 1u || (PATCH == 1u && !region_cache_offset)) && color < shared_pair.y) {
                for (uint slot = color_start[color]; slot < color_start[color + 1u]; slot++) {
                    const Slot row = slot_at(slot);
                    if ((TORS == 1u && uint(rows[row.first * ROWS + TO + 5u].w) < row.end)
                        || (PATCH == 1u && !region_cache_offset && (as_type<uint>(rows[row.first * ROWS + PO + 3u].x) & patch_multi))) {
                        needs_device = 1u;
                        break;
                    }
                }
            }
            device_colors[color] = needs_device;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Every `stride`-th row/unit from `first`: the unit's (or region's) load is the sum of its
    // members' normal impulses. Multi-region units sum each region owner in parallel across rows so
    // a single large body pair does not serialize on one thread.
    void sum_unit_loads(uint first, uint stride, uint units) {
        const uint contact_rows = min(atomic_load_explicit(&schedule[S_USTART + units], memory_order_relaxed), uint(MAXC));
        for (uint m = first; m < contact_rows; m += stride) {
            const uint o = m * ROWS;
            const uint group = as_type<uint>(rows[o + PO + 3u].x);
            if (group == ~0u || !(group & patch_multi) || (group & ~patch_multi) != m) continue;
            const uint unit = unit_of_row(m);
            const uint stop = atomic_load_explicit(&schedule[S_USTART + unit], memory_order_relaxed)
                            + atomic_load_explicit(&schedule[S_USIZE + unit], memory_order_relaxed);
            float regional = 0;
            for (uint j = m; j < stop; j = as_type<uint>(rows[j * ROWS + PO + 3u].y)) {
                regional += rows[j * ROWS + 6u].x + row_adhesive_pull(rows, j * ROWS);
            }
            if (region_cache_offset) cached_unit_loads[region_cache_offset + m] = regional;
            else rows[o + PO + 2u].w = regional;
        }
        for (uint unit = first; unit < units; unit += stride) {
            const uint start = atomic_load_explicit(&schedule[S_USTART + unit], memory_order_relaxed);
            const uint size = atomic_load_explicit(&schedule[S_USIZE + unit], memory_order_relaxed);
            float sum = 0;
            for (uint m = start; m < start + size; m++) {
                const uint o = m * ROWS;
                const uint group = as_type<uint>(rows[o + PO + 3u].x);
                if (group == ~0u) continue;
                if (group & patch_multi) {
                    sum = 0;
                    break;
                }
                if (rows[o + PO].w != 1.0f) {
                    sum += rows[o + 6u].x + row_adhesive_pull(rows, o);
                }
            }
            store_unit_load(unit, sum);
        }
    }

    // How one body answers a row. A free body's twist changes by its inverse mass times the force
    // and its world inverse inertia times the torque, scaled by the rows it carries in the row's
    // batch; a link's answer is stored with the row; the world and what nothing moves do not answer.
    enum SideKind : uint { side_fixed = 0, side_free = 1, side_stored = 2 };
    struct Side {
        uint kind;
        float inverse_mass, scale;
        float3 x, y, z;
#if HAS_FREE_ARMATURE
        int body;
#endif
    };
    struct Sides {
        Side a, b;
    };
    // The directions and arms of a row: the normal acts at ra and rb, friction at fra and frb.
    struct RowFrame {
        float3 n, t1, t2, ra, rb, fra, frb;
    };

    // `link` is the body where it is an articulation link, otherwise negative. A body that is
    // neither a link nor free has no record in the table, which then reads as no answer.
    Side side(int body, int link, uint share, float inverse_share) const {
        if (body < 0) {
            return Side{side_fixed, 0.0f, 0.0f, float3(0), float3(0), float3(0)};
        }
        if (link >= 0) {
            return Side{side_stored, 0.0f, 0.0f, float3(0), float3(0), float3(0)};
        }
        const float4 x = body_response[uint(body) * 3u];
        Side side = Side{side_free,
                    x.w,
                    share == not_shared ? 1.0f : 1.0f / inverse_share,
                    x.xyz,
                    body_response[uint(body) * 3u + 1u].xyz,
                    body_response[uint(body) * 3u + 2u].xyz};
#if HAS_FREE_ARMATURE
        side.body = body;
#endif
        return side;
    }
    RowFrame frame(uint row) const {
        const uint o = row * ROWS;
        const float3 ra = rows[o + 3u].xyz, rb = rows[o + 4u].xyz;
        RowFrame f{rows[o].xyz, rows[o + 1u].xyz, rows[o + 2u].xyz, ra, rb, ra, rb};
        if (EXTRA == 1u) {
            f.fra = rows[o + PO].xyz;
            f.frb = rows[o + PO + 1u].xyz;
        }
        return f;
    }
    Twist answer(const thread Side& s, uint stored, float3 force, float3 torque) const {
        if (s.kind == side_free) {
#if HAS_FREE_ARMATURE
            const uint ix = (NB + uint(s.body)) * 3u;
            const float3 linear = float3(dot(body_response[ix].xyz, force), dot(body_response[ix + 1u].xyz, force),
                                         dot(body_response[ix + 2u].xyz, force)) * s.scale;
#else
            const float3 linear = force * (s.inverse_mass * s.scale);
#endif
            return Twist{linear,
                         float3(dot(s.x, torque), dot(s.y, torque), dot(s.z, torque)) * s.scale};
        }
        if (s.kind == side_stored) {
            return Twist{responses[stored].xyz, responses[stored + 1u].xyz};
        }
        return Twist{float3(0), float3(0)};
    }
    // Applies an impulse change `delta` along one of a row's directions to the two twists.
    void apply(thread Twist& ta,
               thread Twist& tb,
               const thread Sides& s,
               const thread RowFrame& f,
               uint row,
               uint base,
               float delta) const {
        const float3 d = (base == response_normal || base == response_spin)
                             ? f.n
                             : ((base == response_tangent1 || base == response_roll1) ? f.t1 : f.t2);
        float3 torque_a = -d, torque_b = d, force = float3(0);
        if (base < response_spin) {
            force = d;
            torque_a = -cross(base == response_normal ? f.ra : f.fra, d);
            torque_b = cross(base == response_normal ? f.rb : f.frb, d);
        }
        const Twist ma = answer(s.a, row * RSP + base, -force, torque_a),
                    mb = answer(s.b, row * RSP + base + 2u, force, torque_b);
        ta.linear += ma.linear * delta;
        ta.angular += ma.angular * delta;
        tb.linear += mb.linear * delta;
        tb.angular += mb.angular * delta;
    }
    static float3 point_velocity(Twist a, float3 ra, Twist b, float3 rb) {
        return (b.linear + cross(b.angular, rb)) - (a.linear + cross(a.angular, ra));
    }

    enum SolveMode : uint { apply_warm_start = 0, solve_rows = 1 };

    // One scheduled row as the slot table holds it, after the row records: everything a sweep
    // needs to start the row without touching the schedule or the body table.
    struct Slot {
        uint row, unit;
        int a, b;           // bodies, -1 for the world
        uint first, end;    // the unit's rows
        int link_a, link_b; // the same bodies where they are articulation links, otherwise -1
        // In a batch (Prepare.metal, "Colors"), for a body that carries several rows
        // of the batch: the body again, as the index of its accumulator, and one over that number
        // of rows. not_shared and 1 otherwise.
        uint share_a, share_b;
        float inverse_share_a, inverse_share_b;
        bool in_batch;
        // Whether the row hands its twist back to the body: not to a side nothing moves, which
        // conflicts with nothing (Common.metal, contact_conflict_body), so rows of one color may
        // share it.
        bool writes_a, writes_b;
    };
    enum : uint { not_shared = 0xffffffffu };
    // The slot table keeps three records per scheduled row; the unit index carries flags: whether
    // the row is in a batch, and whether the third record (the shares) has to be read. Units stay
    // below batch_flag.
    enum : uint { batch_flag = 1u << 20, shares_a = 1u << 21, shares_b = 1u << 22, slot_stride = 3u };
    // A body the row does not write is stored as -(body + 2) (the world stays -1).
    static int stored_side(int body, bool writes) { return writes || body < 0 ? body : -(body + 2); }
    static int side_body(int stored) { return stored >= -1 ? stored : -stored - 2; }
    Slot slot_at(uint index) const {
        const uint o = MAXC * ROWS + slot_stride * index;
        const float4 left = rows[o], right = rows[o + 1u];
        const uint flags = uint(left.y);
        Slot slot{uint(left.x),
                  flags & (batch_flag - 1u),
                  side_body(int(left.z)),
                  side_body(int(left.w)),
                  uint(right.x),
                  uint(right.y),
                  int(right.z),
                  int(right.w),
                  not_shared,
                  not_shared,
                  1.0f,
                  1.0f,
                  (flags & batch_flag) != 0u,
                  int(left.z) >= 0,
                  int(left.w) >= 0};
        if (flags >= shares_a) {
            const float4 shares = rows[o + 2u];
            if ((flags & shares_a) != 0u) {
                slot.share_a = uint(shares.z);
                slot.inverse_share_a = shares.x;
            }
            if ((flags & shares_b) != 0u) {
                slot.share_b = uint(shares.w);
                slot.inverse_share_b = shares.y;
            }
        }
        return slot;
    }
    // The slot of a scheduled row, from the schedule (the slot table is built from this). A body
    // with one row in the row's batch is not shared there: the row writes it directly.
    Slot scheduled(uint row) const {
        const uint unit = unit_of_row(row);
        const uint key = atomic_load_explicit(&schedule[S_UKEY + unit], memory_order_relaxed);
        const uint first = atomic_load_explicit(&schedule[S_USTART + unit], memory_order_relaxed);
        const int a = int(key & 0xffffu) - 1, b = int(key >> 16) - 1;
        Slot slot{row,
                  unit,
                  a,
                  b,
                  first,
                  first + atomic_load_explicit(&schedule[S_USIZE + unit], memory_order_relaxed),
                  link_or_none(a),
                  link_or_none(b),
                  not_shared,
                  not_shared,
                  1.0f,
                  1.0f,
                  false,
                  bodies().contact_conflict_body(a) >= 0,
                  bodies().contact_conflict_body(b) >= 0};
        if (shared_bodies == 0u) {
            return slot;
        }
        const uint color = min(atomic_load_explicit(&schedule[S_PCOL + row], memory_order_relaxed), NCOL - 1u);
        slot.in_batch = color >= exact_colors && color != tail_color;
        if (!slot.in_batch) {
            return slot;
        }
        for (uint side = 0; side < 2u; side++) {
            const int body = side == 0u ? a : b;
            if (body < 0) {
                continue;
            }
            const uint count = atomic_load_explicit(&schedule[S_SHCNT + uint(body) * NBATCH + (color - exact_colors)],
                                                    memory_order_relaxed);
            if (count < 2u) {
                continue;
            }
            if (side == 0u) {
                slot.share_a = uint(body);
                slot.inverse_share_a = 1.0f / float(count);
            } else {
                slot.share_b = uint(body);
                slot.inverse_share_b = 1.0f / float(count);
            }
        }
        return slot;
    }

    // Shared bodies are updated through fixed-point accumulators: integer sums do not depend on the
    // order in which the rows of a color add to them, so a step repeats exactly. The unit is
    // 2^-22 m/s (or rad/s) of the body's velocity; impulses on links use the momentum that gives
    // the body that velocity.
    void accumulate(uint share, uint field, float3 value, float quantum) {
        const int3 steps = int3(round(value / quantum));
        if (tg_shared_acc != nullptr) {
            for (uint k = 0; k < 3u; k++) {
                atomic_fetch_add_explicit(&tg_shared_acc[share * 12u + field + k], uint(steps[k]),
                                          memory_order_relaxed);
            }
            return;
        }
        for (uint k = 0; k < 3u; k++) {
            atomic_fetch_add_explicit(&schedule[S_SHACC + share * 12u + field + k], uint(steps[k]),
                                      memory_order_relaxed);
        }
    }
    float3 take(uint share, uint field, float quantum) {
        int3 steps;
        if (tg_shared_acc != nullptr) {
            for (uint k = 0; k < 3u; k++) {
                steps[k] = int(atomic_exchange_explicit(&tg_shared_acc[share * 12u + field + k], 0u,
                                                        memory_order_relaxed));
            }
            return float3(steps) * quantum;
        }
        for (uint k = 0; k < 3u; k++) {
            steps[k] =
                int(atomic_exchange_explicit(&schedule[S_SHACC + share * 12u + field + k], 0u, memory_order_relaxed));
        }
        return float3(steps) * quantum;
    }
    float2 impulse_quanta(int body) const {
        const Bodies table = bodies();
        const float mass = max(table.mass(body), 1e-6f);
        return float2(mass, mass * max(table.radius(body), 1e-3f)) * velocity_quantum;
    }

    // Hands a row's twists back to its bodies. A shared body takes the row's change divided by
    // the rows it has in this color, through its accumulator, and moves at the end of the color.
    void finish_row(const thread Slot& slot, Twist ta, Twist tb, Twist start_a, Twist start_b) {
        if (slot.writes_a) {
            if (slot.share_a == not_shared) {
                record_dv(ta.linear - start_a.linear);
                record_dv(ta.angular - start_a.angular);
                body_twist[uint(slot.a) * 2u] = float4(ta.linear, 0);
                body_twist[uint(slot.a) * 2u + 1u] = float4(ta.angular, 0);
            } else {
                accumulate(slot.share_a, 0u, (ta.linear - start_a.linear) * slot.inverse_share_a, velocity_quantum);
                accumulate(slot.share_a, 3u, (ta.angular - start_a.angular) * slot.inverse_share_a, velocity_quantum);
            }
        }
        if (slot.writes_b) {
            if (slot.share_b == not_shared) {
                record_dv(tb.linear - start_b.linear);
                record_dv(tb.angular - start_b.angular);
                body_twist[uint(slot.b) * 2u] = float4(tb.linear, 0);
                body_twist[uint(slot.b) * 2u + 1u] = float4(tb.angular, 0);
            } else {
                accumulate(slot.share_b, 0u, (tb.linear - start_b.linear) * slot.inverse_share_b, velocity_quantum);
                accumulate(slot.share_b, 3u, (tb.angular - start_b.angular) * slot.inverse_share_b, velocity_quantum);
            }
        }
    }

    // After a batch: every shared body takes what its rows accumulated.
    void fold_shared(uint worker) {
        for (uint i = worker; i < shared_bodies; i += solve_threads) {
            const uint body = atomic_load_explicit(&schedule[S_SHLIST + i], memory_order_relaxed);
            const float3 dv = take(body, 0u, velocity_quantum);
            const float3 dw = take(body, 3u, velocity_quantum);
            record_dv(dv);
            record_dv(dw);
            body_twist[body * 2u] += float4(dv, 0);
            body_twist[body * 2u + 1u] += float4(dw, 0);
            if (bodies().kind(int(body)) == body_link) {
                const float2 quanta = impulse_quanta(int(body));
                link_impulse[body * 2u] += float4(take(body, 6u, quanta.x), 0);
                link_impulse[body * 2u + 1u] += float4(take(body, 9u, quanta.y), 0);
            }
        }
        if (tg_shared_acc == nullptr) threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // One contact point of a body-pair unit: normal, then friction at the contact or at a patch
    // anchor, then the angular rows, and the unit's torsion row after its last point.
    void solve_row(Slot slot, uint mode, uint iteration) {
        const uint row = slot.row, unit = slot.unit;
        const int a = slot.a, b = slot.b, link_a = slot.link_a, link_b = slot.link_b;
        const uint share_a = slot.share_a, share_b = slot.share_b;
        // A candidate that is not in contact in this substep has a row that does nothing, and
        // must not hand twists back: in a batch its bodies' shares do not count it. Only the row a
        // unit's torsion is solved with still takes its turn (prepare counts that one).
        const bool inert = rows[row * ROWS + 1u].w == inert_bias;
        if (inert && !(TORS == 1u && row == atomic_load_explicit(&schedule[S_UTP + unit], memory_order_relaxed))) {
            return;
        }
        const Twist start_a = twist(a), start_b = twist(b);
        Twist ta = start_a, tb = start_b;
        const uint o = row * ROWS;
        const float4 r0 = rows[o], r1 = rows[o + 1u], r2 = rows[o + 2u];
        const float3 ra = rows[o + 3u].xyz, rb = rows[o + 4u].xyz;
        const float3 n = r0.xyz, t1 = r1.xyz, t2 = r2.xyz;
        float4 lambda = rows[o + 6u];
        const Sides s{side(a, link_a, share_a, slot.inverse_share_a), side(b, link_b, share_b, slot.inverse_share_b)};
        RowFrame f{n, t1, t2, ra, rb, ra, rb};
        float4 po0 = float4(0), po1 = float4(0);
        if (EXTRA == 1u) {
            po0 = rows[o + PO];
            po1 = rows[o + PO + 1u];
            f.fra = po0.xyz;
            f.frb = po1.xyz;
        }

        if (inert) {
        } else if (mode == apply_warm_start) {
            apply(ta, tb, s, f, row, response_normal, lambda.x);
            apply(ta, tb, s, f, row, response_tangent1, lambda.y);
            apply(ta, tb, s, f, row, response_tangent2, lambda.z);
            const float3 fn = n * lambda.x, ft = t1 * lambda.y + t2 * lambda.z;
            add_link_impulse(link_a, share_a, -fn - ft, -cross(ra, fn) - cross(f.fra, ft));
            add_link_impulse(link_b, share_b, fn + ft, cross(rb, fn) + cross(f.frb, ft));
        } else {
            // Normal row.
            const float weight = velocity_pass ? 1.0f : rows[o + 5u].w;
            float residual = dot(n, point_velocity(ta, ra, tb, rb)) + r1.w;
            if (COMPL == 1u) {
                residual += rows[o + CO].x * lambda.x;
            }
            const float pull = row_adhesive_pull(rows, o);
            const float normal =
                max(lambda.x + params.relaxation * (-residual * r0.w * weight - (1.0f - weight) * (lambda.x + pull)), -pull);
            const float dn = normal - lambda.x;
            lambda.x = normal;
            // The normal change is applied before friction.
            apply(ta, tb, s, f, row, response_normal, dn);
            add_link_impulse(link_a, share_a, -n * dn, -cross(ra, n * dn));
            add_link_impulse(link_b, share_b, n * dn, cross(rb, n * dn));

            // Friction acts at the contact, or at a patch anchor with the region's pooled load and
            // its displacement bias. Region members without an anchor carry none.
            const float3 fra = f.fra, frb = f.frb;
            float limit = r2.w * (normal + pull);
            float2 bias = float2(0);
            float role = 1.0f;
            bool multi_patch = false;
            float pooled = normal + pull;
            if (EXTRA == 1u) {
                role = po0.w;
                multi_patch = PATCH == 1u && (as_type<uint>(po1.w) & patch_multi) != 0u;
                uint patch_group = 0u;
                if (PATCH == 1u && multi_patch && ((role != 1.0f && !slot.in_batch) || role == 2.0f)) {
                    patch_group = as_type<uint>(rows[o + PO + 3u].x);
                }
                if (PATCH == 1u && role != 1.0f && !slot.in_batch) {
                    if (multi_patch) {
                        if (!(patch_group & patch_multi)) add_unit_load(unit, dn);
                        else {
                            const uint owner = patch_group & ~patch_multi;
                            if (region_cache_offset) cached_unit_loads[region_cache_offset + owner] += dn;
                            else rows[owner * ROWS + PO + 2u].w += dn;
                        }
                    } else {
                        add_unit_load(unit, dn);
                    }
                }
                if (PATCH == 1u && role == 2.0f) {
                    if (multi_patch && (patch_group & patch_multi)) {
                        const uint owner = patch_group & ~patch_multi;
                        pooled = region_cache_offset ? cached_unit_loads[region_cache_offset + owner]
                                                     : rows[owner * ROWS + PO + 2u].w;
                    } else {
                        pooled = unit_load(unit);
                    }
                    limit = r2.w * pooled;
                    const float3 e = rows[o + PO + 2u].xyz;
                    bias = velocity_pass ? float2(0) : F_ANCHOR_BETA * float2(dot(t1, e), dot(t2, e)) / params.dt;
                }
            }
            const bool elliptic = ANG_ART == 1u && ANG == 1u && is_articulated(a, b)
                                  && (rows[o + row_angular].x > 0 || rows[o + row_angular].y > 0);
            if (FMODE > 0u) {
                // Coupled (normal, t1, t2) re-solve, which overwrites all three impulses.
                const float3 vn = point_velocity(ta, ra, tb, rb), vt = point_velocity(ta, fra, tb, frb);
                float3 solved = contact_block(FMODE, dot(n, vn), float2(dot(t1, vt), dot(t2, vt)), rows[o + FMO],
                                              rows[o + FMO + 1u], -r1.w, r2.w, float3(lambda.x + pull, lambda.yz));
                solved.x -= pull;
                const float3 d = solved - lambda.xyz;
                if (PATCH == 1u && role != 1.0f && !slot.in_batch) {
                    if (multi_patch) add_patch_load(unit, row, d.x);
                    else add_unit_load(unit, d.x);
                }
                apply(ta, tb, s, f, row, response_normal, d.x);
                apply(ta, tb, s, f, row, response_tangent1, d.y);
                apply(ta, tb, s, f, row, response_tangent2, d.z);
                const float3 fn = n * d.x, ft = t1 * d.y + t2 * d.z;
                add_link_impulse(link_a, share_a, -fn - ft, -cross(ra, fn) - cross(fra, ft));
                add_link_impulse(link_b, share_b, fn + ft, cross(rb, fn) + cross(frb, ft));
                lambda = float4(solved, lambda.w);
            } else if (role != 0.0f) {
                const float3 slip = point_velocity(ta, fra, tb, frb);
                const float4 ki = rows[o + 5u];
                const float v1 = dot(t1, slip) + bias.x, v2 = dot(t2, slip) + bias.y;
                const float kd = ki.x * ki.z - ki.y * ki.y;
                const float2 lt =
                    friction_pair_solve(ki.z / kd, -ki.y / kd, ki.x / kd, v1, v2, lambda.y, lambda.z, limit, params.relaxation);
                const float d1 = lt.x - lambda.y, d2 = lt.y - lambda.z;
                lambda.y = lt.x;
                lambda.z = lt.y;
                apply(ta, tb, s, f, row, response_tangent1, d1);
                apply(ta, tb, s, f, row, response_tangent2, d2);
                const float3 f = t1 * d1 + t2 * d2;
                add_link_impulse(link_a, share_a, -f, -cross(fra, f));
                add_link_impulse(link_b, share_b, f, cross(frb, f));
            }
            if (elliptic) {
                // Articulated torsional and rolling friction: after the sliding pair, Steel's
                // block over sliding, spin and rolling together.
                const float4 angular = rows[o + row_angular + 2u];
                if (pooled > 0.0f || lambda.y != 0.0f || lambda.z != 0.0f || angular.x != 0.0f || angular.y != 0.0f
                    || angular.z != 0.0f) {
                    const Vector5 old = {{lambda.y, lambda.z, angular.x, angular.y, angular.z}};
                    float multiplier = 0.0f;
                    Vector5 solved = {};
                    if (pooled > 0.0f) {
                        // The block's response: the upper triangle, row by row, in four records.
                        const float4 h0 = rows[o + EO], h1 = rows[o + EO + 1u], h2 = rows[o + EO + 2u],
                                     h3 = rows[o + EO + 3u];
                        const float upper[15] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w,
                                                 h2.x, h2.y, h2.z, h2.w, h3.x, h3.y, h3.z};
                        Matrix5 H;
                        uint index = 0u;
                        for (uint x = 0; x < 5u; x++) {
                            for (uint y = x; y < 5u; y++) {
                                H.m[x * 5u + y] = upper[index];
                                H.m[y * 5u + x] = upper[index];
                                index++;
                            }
                        }
                        const float3 vt = point_velocity(ta, fra, tb, frb);
                        const float3 wr = tb.angular - ta.angular;
                        const Vector5 g = {{dot(t1, vt), dot(t2, vt), dot(n, wr), dot(t1, wr), dot(t2, wr)}};
                        const Vector5 mu5 = {
                            {r2.w, r2.w, rows[o + row_angular].x, rows[o + row_angular].y, rows[o + row_angular].y}};
                        multiplier = angular.w;
                        Spectrum5 spectrum;
                        if (spectral_block) {
                            // Five eigenvalues, then the eigenvectors, in eight records after the response.
                            const float4 r0 = rows[o + EO + 4u], r1 = rows[o + EO + 5u], r2s = rows[o + EO + 6u],
                                         r3 = rows[o + EO + 7u], r4 = rows[o + EO + 8u], r5 = rows[o + EO + 9u],
                                         r6 = rows[o + EO + 10u], r7 = rows[o + EO + 11u];
                            spectrum.values[0] = r0.x; spectrum.values[1] = r0.y; spectrum.values[2] = r0.z;
                            spectrum.values[3] = r0.w; spectrum.values[4] = r1.x;
                            spectrum.vectors[0] = r1.y;  spectrum.vectors[1] = r1.z;  spectrum.vectors[2] = r1.w;
                            spectrum.vectors[3] = r2s.x; spectrum.vectors[4] = r2s.y; spectrum.vectors[5] = r2s.z;
                            spectrum.vectors[6] = r2s.w; spectrum.vectors[7] = r3.x;  spectrum.vectors[8] = r3.y;
                            spectrum.vectors[9] = r3.z;  spectrum.vectors[10] = r3.w; spectrum.vectors[11] = r4.x;
                            spectrum.vectors[12] = r4.y; spectrum.vectors[13] = r4.z; spectrum.vectors[14] = r4.w;
                            spectrum.vectors[15] = r5.x; spectrum.vectors[16] = r5.y; spectrum.vectors[17] = r5.z;
                            spectrum.vectors[18] = r5.w; spectrum.vectors[19] = r6.x; spectrum.vectors[20] = r6.y;
                            spectrum.vectors[21] = r6.z; spectrum.vectors[22] = r6.w; spectrum.vectors[23] = r7.x;
                            spectrum.vectors[24] = r7.y;
                        }
                        solved = solve_angular_block(H, spectrum, g, mu5, old, pooled, params.relaxation, multiplier);
                    }
                    float d[5] = {};
                    for (uint k = 0; k < 5u; k++) {
                        d[k] = solved.v[k] - old.v[k];
                    }
                    apply(ta, tb, s, f, row, response_tangent1, d[0]);
                    apply(ta, tb, s, f, row, response_tangent2, d[1]);
                    apply(ta, tb, s, f, row, response_spin, d[2]);
                    apply(ta, tb, s, f, row, response_roll1, d[3]);
                    apply(ta, tb, s, f, row, response_roll2, d[4]);
                    const float3 f = t1 * d[0] + t2 * d[1];
                    const float3 torque = n * d[2] + t1 * d[3] + t2 * d[4];
                    add_link_impulse(link_a, share_a, -f, -cross(fra, f) - torque);
                    add_link_impulse(link_b, share_b, f, cross(frb, f) + torque);
                    lambda.y = solved.v[0];
                    lambda.z = solved.v[1];
                    rows[o + row_angular + 2u] = float4(solved.v[2], solved.v[3], solved.v[4], multiplier);
                } else if (angular.w != 0.0f) {
                    rows[o + row_angular + 2u] = float4(0.0f);
                }
            }
            rows[o + 6u] = lambda;
            if (ANG == 1u) {
                // Spin within mu_t N and rolling within a disk of mu_r N. Under friction patches
                // only the region's first anchor carries them, with the pooled load.
                const float4 g = rows[o + row_angular];
                // Delayed friction holds spin and rolling back with the tangents, as the serial
                // and CPU solves do; articulated torsion is not delayed.
                const bool angular_on =
                    !elliptic && (PATCH == 0u || role == 1.0f || (role == 2.0f && (as_type<uint>(rows[o + PO + 1u].w) & 1u) == 0u));
                if (angular_on && (g.x > 0 || g.y > 0)) {
                    const float4 la = rows[o + row_angular + 2u];
                    const float spin = clamp(la.x - dot(n, tb.angular - ta.angular) * g.z, -g.x * pooled, g.x * pooled);
                    const float ds = spin - la.x;
                    apply(ta, tb, s, f, row, response_spin, ds);
                    const float3 w2 = tb.angular - ta.angular;
                    const float4 ri = rows[o + row_angular + 1u];
                    const float u1 = dot(t1, w2), u2 = dot(t2, w2);
                    float2 roll = float2(la.y, la.z) - float2(ri.x * u1 + ri.y * u2, ri.y * u1 + ri.z * u2);
                    const float roll_limit = g.y * pooled;
                    if (length(roll) > roll_limit) {
                        roll *= roll_limit / max(length(roll), 1e-12f);
                    }
                    const float d1 = roll.x - la.y, d2 = roll.y - la.z;
                    apply(ta, tb, s, f, row, response_roll1, d1);
                    apply(ta, tb, s, f, row, response_roll2, d2);
                    rows[o + row_angular + 2u] = float4(spin, roll, 0);
                    const float3 torque = n * ds + t1 * d1 + t2 * d2;
                    add_link_impulse(link_a, share_a, float3(0), -torque);
                    add_link_impulse(link_b, share_b, float3(0), torque);
                }
            }
        }

        if (TORS == 1u && mode == solve_rows
            && row == atomic_load_explicit(&schedule[S_UTP + unit], memory_order_relaxed)) {
            for (uint g = uint(rows[slot.first * ROWS + TO + 5u].w); g < slot.end; g = uint(rows[g * ROWS + TO + 5u].x)) {
                solve_torsion(ta, tb, s, link_a, link_b, share_a, share_b, g, slot.end, iteration);
            }
        }
        finish_row(slot, ta, tb, start_a, start_b);
    }

    // Contact torsion: sliding and spin share the cluster's Coulomb budget mu N.
    void solve_torsion(thread Twist& ta,
                       thread Twist& tb,
                       const thread Sides& s,
                       int link_a,
                       int link_b,
                       uint share_a,
                       uint share_b,
                       uint first,
                       uint end,
                       uint iteration) {
        const uint L = first * ROWS;
        const float mu = rows[L + TO].w;
        float load = 0, slide = 0;
        for (uint m = first; m < end; m = uint(rows[m * ROWS + TO + 5u].y)) {
            const uint om = m * ROWS;
            const float4 lm = rows[om + 6u];
            load += max(lm.x, 0.0f);
            if (EXTRA == 0u || rows[om + PO].w != 0) {
                slide += length(lm.yz);
            }
        }
        const float budget = mu * load;
        if (slide > budget && slide > 0) {
            // Later normals lowered the load: project the members' tangent pairs onto it.
            const float scale = budget / slide;
            for (uint m = first; m < end; m = uint(rows[m * ROWS + TO + 5u].y)) {
                const uint om = m * ROWS;
                if (EXTRA == 1u && rows[om + PO].w == 0) {
                    continue;
                }
                const float4 lm = rows[om + 6u];
                const float d1 = lm.y * (scale - 1.0f), d2 = lm.z * (scale - 1.0f);
                const RowFrame member = frame(m);
                apply(ta, tb, s, member, m, response_tangent1, d1);
                apply(ta, tb, s, member, m, response_tangent2, d2);
                const float3 force = member.t1 * d1 + member.t2 * d2;
                add_link_impulse(link_a, share_a, -force, -cross(member.fra, force));
                add_link_impulse(link_b, share_b, force, cross(member.frb, force));
                rows[om + 6u] = float4(lm.x, lm.y * scale, lm.z * scale, lm.w);
            }
            slide = budget;
        }
        const float bound = rows[L + TO + 3u].w * max(budget - slide, 0.0f);
        const float3 axis = rows[L + TO + 4u].xyz;
        const float old = rows[L + TO + 2u].w;
        const float spin =
            clamp(old - params.relaxation * dot(axis, tb.angular - ta.angular) * rows[L + TO + 1u].w, -bound, bound);
        const float ds = spin - old;
        if (ds != 0) {
            ta.linear += rows[L + TO].xyz * ds;
            ta.angular += rows[L + TO + 1u].xyz * ds;
            tb.linear += rows[L + TO + 2u].xyz * ds;
            tb.angular += rows[L + TO + 3u].xyz * ds;
            rows[L + TO + 2u].w = spin;
            add_link_impulse(link_a, share_a, float3(0), -axis * ds);
            add_link_impulse(link_b, share_b, float3(0), axis * ds);
        }
    }

    void set_link_twist(uint link, Spatial v) {
        const uint body = uint(links.link_body(link));
        body_twist[body * 2u] = float4(v.linear, 0);
        body_twist[body * 2u + 1u] = float4(v.angular, 0);
    }
    // Link spatial velocities and body twists from the joint rates.
    void update_link_twists(uint a) {
        const uint4 info = links.articulation(a);
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            const int parent = links.link_parent(link);
            Spatial v = spatial_zero();
            if (parent >= 0) {
                v = shift_motion(links.load_spatial(links.block(uint(parent)) + link_velocity),
                                 links.arm_from_parent(link));
            }
            for (uint r = 0; r < links.link_dof_count(link); r++) {
                v = v + links.motion_column(link, r) * joint_rate[links.link_dof(link) + r];
            }
            links.store_spatial(links.block(link) + link_velocity, v);
            set_link_twist(link, v);
        }
    }
    // Propagate the spatial impulses in link_force_scratch and the generalized impulses in
    // link_test_impulse through the tree into the joint rates and link twists, and clear both.
    void apply_tree_impulses(uint a) {
        device float* art = links.art;
        const uint4 info = links.articulation(a);
#if MASS_INTERVAL > 1
        float tau[NDA], dq[NDA];
        for (uint k = info.y; k > 0; k--) {
            const uint link = info.x + k - 1u, L = links.block(link);
            const Spatial p = links.load_spatial(L + link_force_scratch);
            for (uint r = 0; r < links.link_dof_count(link); r++) {
                tau[links.link_dof(link) + r - info.z] = art[L + link_test_impulse + r] - dot(links.motion_column(link, r), p);
                art[L + link_test_impulse + r] = 0;
            }
            const int parent = links.link_parent(link);
            if (parent >= 0) {
                const uint out = links.block(uint(parent)) + link_force_scratch;
                links.store_spatial(out, links.load_spatial(out) + shift_force(p, links.arm_from_parent(link)));
            }
            links.store_spatial(L + link_force_scratch, spatial_zero());
        }
        links.solve_generalized(a, tau, dq);
        for (uint d = 0; d < info.w; d++) {
            joint_rate[info.z + d] += dq[d];
            record_dv_scalar(dq[d]);
        }
        update_link_twists(a);
#else
        for (uint kk = 0; kk < info.y; kk++) {
            const uint link = info.x + info.y - 1u - kk, L = links.block(link);
            const uint n = links.link_dof_count(link);
            const Spatial p = links.load_spatial(L + link_force_scratch);
            float u[6] = {};
            for (uint r = 0; r < n; r++) {
                u[r] = art[L + link_test_impulse + r] - dot(links.motion_column(link, r), p);
                art[L + link_joint_bias + r] = u[r];
            }
            const int parent = links.link_parent(link);
            if (parent >= 0) {
                Spatial pp = p;
                for (uint r = 0; r < n; r++) {
                    float du = 0;
                    for (uint c = 0; c < n; c++) {
                        du += links.d_inverse(link, r, c) * u[c];
                    }
                    pp = pp + links.force_column(link, r) * du;
                }
                const uint P0 = links.block(uint(parent)) + link_force_scratch;
                links.store_spatial(P0, links.load_spatial(P0) + shift_force(pp, links.arm_from_parent(link)));
            }
        }
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k, L = links.block(link);
            const int parent = links.link_parent(link);
            Spatial dv = spatial_zero();
            if (parent >= 0) {
                dv = shift_motion(links.load_spatial(links.block(uint(parent)) + link_velocity_change),
                                  links.arm_from_parent(link));
            }
            const uint n = links.link_dof_count(link);
            float dq[6] = {};
            for (uint r = 0; r < n; r++) {
                for (uint c = 0; c < n; c++) {
                    dq[r] += links.d_inverse(link, r, c)
                             * (art[L + link_joint_bias + c] - dot(links.force_column(link, c), dv));
                }
            }
            for (uint r = 0; r < n; r++) {
                dv = dv + links.motion_column(link, r) * dq[r];
                joint_rate[links.link_dof(link) + r] += dq[r];
                record_dv_scalar(dq[r]);
            }
            links.store_spatial(L + link_velocity_change, dv);
            const Spatial v = links.load_spatial(L + link_velocity) + dv;
            links.store_spatial(L + link_velocity, v);
            set_link_twist(link, v);
            links.store_spatial(L + link_force_scratch, spatial_zero());
            for (uint r = 0; r < JM; r++) {
                art[L + link_test_impulse + r] = 0;
            }
        }
#endif
    }

    // Dense rows of one articulation: exact Gauss-Seidel on its joint rates, by one SIMD group.
    // Lane k owns dofs k, k + 32, ..., so lanes never touch each other's rates, and dot products
    // over the dofs are SIMD-group sums. Returns whether the articulation has any dense row.
    bool solve_dense_rows(uint a, uint mode, uint lane, uint iteration, uint phase) {
        device float* art = links.art;
        const uint dense = min(atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed), uint(MAXDENSE));
        const uint4 info = links.articulation(a);
        bool touched = false;
        for (uint i = 0; i < dense; i++) {
            const uint o = A_DENSE + i * DPS;
            if (uint(art[o]) != a) {
                continue;
            }
            touched = true;
            const uint jo = o + DHDR, yo = o + DHDR + 3u * NDA;
            const float3 lambda = float3(art[o + 9u], art[o + 10u], art[o + 11u]);
            const bool torsion = art[o + 21u] < -0.5f;
            const bool bilateral = art[o + 21u] > 0.5f;
            if (bilateral == (phase == phase_contacts) && phase != phase_all) {
                continue;
            }
            if (torsion) {
                if (mode == apply_warm_start) {
                    continue;
                }
                float part = 0.0f;
                for (uint k = lane; k < info.w; k += 32u) {
                    part += art[jo + k] * joint_rate[info.z + k];
                }
                const float jv = simd_sum(part);
                const uint parent_o = A_DENSE + uint(art[o + 23u]) * DPS;
                const float load = max(art[parent_o + 9u], 0.0f);
                const float sliding = length(float2(art[parent_o + 10u], art[parent_o + 11u]));
                const float budget = art[o + 3u] * load;
                const float limit = art[o + 22u] * max(budget - sliding, 0.0f);
                const float next = clamp(lambda.x - params.relaxation * jv * art[o + 5u], -limit, limit);
                const float dl = next - lambda.x;
                for (uint k = lane; k < info.w; k += 32u) {
                    joint_rate[info.z + k] += art[yo + k] * dl;
                }
                if (lane == 0u) {
                    art[o + 9u] = next;
                }
                continue;
            }
            if (bilateral) {
                // Loop closures and mimics: unclamped, one row at a time.
                if (mode == apply_warm_start) {
                    continue;
                }
                float3 solved = lambda;
                for (uint r = 0; r < uint(art[o + 21u]); r++) {
                    float part = 0;
                    for (uint k = lane; k < info.w; k += 32u) {
                        part += art[jo + r * NDA + k] * joint_rate[info.z + k];
                    }
                    const float jv = simd_sum(part);
                    const float bias =
                        velocity_pass ? 0.0f : (r == 0u ? art[o + 4u] : (r == 1u ? art[o + 22u] : art[o + 23u]));
                    const float dl = -params.relaxation * (jv + bias) * art[o + 5u + r];
                    solved[r] += dl;
                    for (uint k = lane; k < info.w; k += 32u) {
                        joint_rate[info.z + k] += art[yo + r * NDA + k] * dl;
                    }
                }
                if (lane == 0u) {
                    art[o + 9u] = solved.x;
                    art[o + 10u] = solved.y;
                    art[o + 11u] = solved.z;
                }
                continue;
            }
            if (mode == apply_warm_start) {
                for (uint k = lane; k < info.w; k += 32u) {
                    joint_rate[info.z + k] +=
                        art[yo + k] * lambda.x + art[yo + NDA + k] * lambda.y + art[yo + 2u * NDA + k] * lambda.z;
                }
                continue;
            }
            float part = 0;
            for (uint k = lane; k < info.w; k += 32u) {
                part += art[jo + k] * joint_rate[info.z + k];
            }
            const float jv = simd_sum(part);
            const float weight = velocity_pass ? 1.0f : art[o + 24u];
            const float pull = dense_adhesive_pull(art, o);
            const float normal = max(
                lambda.x + params.relaxation * (-(jv + art[o + 4u]) * art[o + 5u] * weight - (1.0f - weight) * (lambda.x + pull)),
                -pull);
            const float dn = normal - lambda.x;
            float p1 = 0, p2 = 0;
            for (uint k = lane; k < info.w; k += 32u) {
                const float d0 = art[yo + k] * dn;
                joint_rate[info.z + k] += d0;
                record_dv_scalar(d0);
                p1 += art[jo + NDA + k] * joint_rate[info.z + k];
                p2 += art[jo + 2u * NDA + k] * joint_rate[info.z + k];
            }
            const float v1 = simd_sum(p1), v2 = simd_sum(p2);
            float solved_normal = normal;
            float2 lt;
#if DENSE_CONE
            // Dense articulated contacts use ordinary bisection for both bisection modes.
            const float4 g0 = float4(links.load3(o + DCONE), 0.0f);
            const float4 g1 = float4(links.load3(o + DCONE + 3u), 0.0f);
            const float3 solved = contact_block(
                contact_cone_dense_bisection, jv + g0.x * dn, float2(v1, v2), g0, g1,
                -art[o + 4u], art[o + 3u],
                float3(normal + pull, lambda.yz));
            solved_normal = solved.x - pull;
            lt = solved.yz;
#else
            const float limit = art[o + 3u] * (normal + pull);
            const float kd = art[o + 6u] * art[o + 8u] - art[o + 7u] * art[o + 7u];
            lt = friction_pair_solve(art[o + 8u] / kd, -art[o + 7u] / kd, art[o + 6u] / kd, v1, v2,
                                     lambda.y, lambda.z, limit, params.relaxation);
#endif
            const float d1 = lt.x - lambda.y, d2 = lt.y - lambda.z;
            for (uint k = lane; k < info.w; k += 32u) {
#if DENSE_CONE
                const float normalCorrection = art[yo + k] * (solved_normal - normal);
                joint_rate[info.z + k] += normalCorrection;
                record_dv_scalar(normalCorrection);
#endif
                const float tangentCorrection = art[yo + NDA + k] * d1 + art[yo + 2u * NDA + k] * d2;
                joint_rate[info.z + k] += tangentCorrection;
                record_dv_scalar(tangentCorrection);
            }
            if (lane == 0u) {
                art[o + 9u] = solved_normal;
                art[o + 10u] = lt.x;
                art[o + 11u] = lt.y;
            }
        }
        return touched;
    }
    // Dense rows of every articulation, one SIMD group each in rounds of solve_threads / 32, then
    // the twists of the articulations they moved.
    void dense_phase(uint worker, uint mode, uint iteration, uint phase) {
        if (atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed) == 0u) {
            return;
        }
        for (uint base = 0u; base < NA; base += solve_threads / 32u) {
            const uint a = base + worker / 32u;
            bool touched = false;
            if (a < NA) {
                touched = solve_dense_rows(a, mode, worker % 32u, iteration, phase);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (worker % 32u == 0u && a < NA && touched) {
                update_link_twists(a);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Exact update of an articulation from the contact impulses accumulated on its links.
    void propagate_contact_impulses(uint a) {
        const uint4 info = links.articulation(a);
        bool hit = false;
        for (uint k = 0; k < info.y; k++) {
            const uint link = info.x + k;
            const uint body = uint(links.link_body(link));
            const float3 f = link_impulse[body * 2u].xyz, t = link_impulse[body * 2u + 1u].xyz;
            if (any(f != float3(0)) || any(t != float3(0))) {
                hit = true;
                links.store_spatial(links.block(link) + link_force_scratch, Spatial{-t, -f}); // bias convention: -f_ext
                link_impulse[body * 2u] = float4(0);
                link_impulse[body * 2u + 1u] = float4(0);
            }
        }
        if (hit) {
            apply_tree_impulses(a);
        }
    }
    // An impulse on one dof moves every joint rate of its articulation by the dof's response
    // column. Link twists are refreshed once, after the articulation's joint rows.
    void apply_dof_impulse(uint a, uint d, float impulse) {
        const uint4 info = links.articulation(a);
        for (uint k = 0; k < info.w; k++) {
            const float delta = joint_response[d * NDA + k] * impulse;
            joint_rate[info.z + k] += delta;
            record_dv_scalar(delta);
        }
    }
    void build_joint_response(uint d) {
        const uint link = uint(links.dof_limit(d).w);
        const uint a = uint(bodies().articulation(links.link_body(link)));
        const uint4 info = links.articulation(a);
        float impulse[NDA + 1u] = {}, response[NDA + 1u] = {};
        impulse[d - info.z] = 1.0f;
        links.solve_generalized(a, impulse, response);
        for (uint k = 0; k < info.w; k++) {
            joint_response[d * NDA + k] = response[k];
        }
    }

    // The joint rows of an articulation after a sweep: drive, joint-friction and limit rows over
    // the dofs listed by prepare, and velocity limits, which Steel solves last.
    void solve_joint_rows(uint a, bool velocity_limits, bool joint_rows) {
        device float* art = links.art;
        const uint4 info = links.articulation(a);
        bool changed = false;
        if (joint_rows) {
            const uint listed = uint(art[A_RLN + a]);
            for (uint i = 0; i < listed; i++) {
                const uint d = uint(art[A_RL + info.z + i]);
                const uint link = uint(links.dof_limit(d).w);
                changed = solve_dof_rows(a, link, d - links.link_dof(link), d, false, true) || changed;
            }
        }
        if (velocity_limits && VLIM_ON == 1u && art[A_AVL + a] > 0.5f) {
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k;
                const uint type = links.link_type(link);
                if (type != JT_REVOLUTE && type != JT_PRISMATIC && type != JT_D6) {
                    continue;
                }
                for (uint r = 0; r < links.link_dof_count(link); r++) {
                    changed = solve_dof_rows(a, link, r, links.link_dof(link) + r, true, false) || changed;
                }
            }
        }
        if (changed) {
            update_link_twists(a);
        }
    }

    // Returns whether any row changed the joint rates.
    bool solve_dof_rows(uint a, uint link, uint r, uint d, bool velocity_limits, bool joint_rows) {
        bool changed = false;
        device float* art = links.art;
        const float dt = params.dt;
        const float4 limit = links.dof_limit(d);
        const float inverse_inertia = max(art[A_HINV + d], 1e-12f);
        // Newton loads the effective mass of non-drive rows. Force drives use the raw response.
        const float diagonal = inverse_inertia + F_CFM;
        const float4 passive = links.dof_passive(d), drive = links.dof_drive(d);
        const bool driven = joint_rows
#if FAMILY_STATUS
            && (load(counters + family_dofs + d) & family_drive)
#endif
            && links.dof_drives_as_row(d) && links.dof_has_positive_drive(d);
        // Drives as rows: Steel's drive row, cold-started each step, with no relaxation.
        if (driven && !(velocity_pass && params.active_velocity_drives == 0u)) {
            const float q = art[A_Q + links.link_coordinate(link) + r] + art[A_DQ_FROZEN + d];
            const float advanced = velocity_pass ? dt * art[A_SNAP + NB * 8u + d] : 0.0f;
            const float ca = dt * (dt * drive.y + drive.z);
            const float x = 1.0f / (1.0f + ca * inverse_inertia);
            const float bias = x * dt * drive.z * art[A_TGTV + d] + drive.y * x * dt * (art[A_TGT + d] - q - advanced);
            const float bound = drive.w > 0 ? drive.w * dt : 1e20f;
            const float old = art[A_DRV + d];
            const float impulse = clamp(old * (1.0f - x) - x * ca * joint_rate[d] + bias, -bound, bound);
            if (impulse != old) {
                art[A_DRV + d] = impulse;
                apply_dof_impulse(a, d, impulse - old);
                changed = true;
            }
        }
        // Joint friction: a velocity row with |impulse| <= friction dt, plus the load term.
        float friction = passive.y;
        if (JFL == 1u) {
            friction += art[A_JFL + d];
        }
        if (joint_rows && friction > 0 && diagonal > 0
#if FAMILY_STATUS
            && (load(counters + family_dofs + d) & family_friction)
#endif
        ) {
            const float old = art[A_FRIC + d];
            const float impulse = clamp(old - params.relaxation * joint_rate[d] / diagonal, -friction * dt, friction * dt);
            if (impulse != old) {
                art[A_FRIC + d] = impulse;
                apply_dof_impulse(a, d, impulse - old);
                changed = true;
            }
        }
        if (joint_rows && art[A_LG + d] > 0.5f && diagonal > 0) {
            const float q = art[A_Q + links.link_coordinate(link) + r] + art[A_DQ_FROZEN + d];
            for (uint side = 0; side < 2u; side++) {
#if FAMILY_STATUS
                if (!(load(counters + family_dofs + d) & (1u << side))) continue;
#endif
                if ((side == 0u && limit.x <= -1e10f) || (side == 1u && limit.y >= 1e10f))
                    continue;
                const float sign = side == 0u ? 1.0f : -1.0f; // +1 lower bound, -1 upper bound
                const float gap = side == 0u ? q - limit.x : limit.y - q;
                const float old = art[A_LIM + 2u * d + side];
                float bias = gap / dt;
                if (gap < 0) {
                    bias = velocity_pass ? 0.0f : max(params.beta * gap / dt, -params.max_depenetration);
                }
                const float impulse = max(old - params.relaxation * (sign * joint_rate[d] + bias) / diagonal, 0.0f);
                if (impulse == old) {
                    continue;
                }
                art[A_LIM + 2u * d + side] = impulse;
                apply_dof_impulse(a, d, sign * (impulse - old));
                changed = true;
            }
        }
        // Velocity limit: a stateless push back onto |rate| <= limit, with no bias. A driven dof
        // with the fused clamp gets the same push without dedicated rows.
        if (velocity_limits && passive.z >= 0 && art[A_VLG + d] > 0.5f) {
            const float over = joint_rate[d] - clamp(joint_rate[d], -passive.z, passive.z);
            const float response = links.dof_is_fused(d) ? inverse_inertia : diagonal;
            if (over != 0 && response > 0) {
                apply_dof_impulse(a, d, -over / response);
                changed = true;
            }
        }
        return changed;
    }

    uint row_in_order(uint slot) const { return atomic_load_explicit(&schedule[S_PORD + slot], memory_order_relaxed); }
    uint unit_of_row(uint row) const { return atomic_load_explicit(&schedule[S_RUNIT + row], memory_order_relaxed); }

    // Steel's Nesterov momentum on the contact rows of the colored sweep. Impulses are extrapolated
    // by beta along the previous sweep's change, and each row's represented change e = y - lambda
    // goes to the velocities through the row's own response, as a sweep update would. The row
    // record keeps lambda at the last extrapolation at MO and e at MO + 1.
    void extrapolate_row(uint unit, uint row, float beta, bool initialize) {
        const uint o = row * ROWS;
        const float4 lambda = rows[o + 6u];
        if (initialize) {
            rows[o + MO] = float4(lambda.xyz, 0);
            rows[o + MO + 1u] = float4(0);
            return;
        }
        const float3 y = lambda.xyz + beta * (lambda.xyz - rows[o + MO].xyz);
        const float3 e = y - lambda.xyz;
        rows[o + MO] = float4(lambda.xyz, 0);
        rows[o + MO + 1u] = float4(e, 0);
        if (all(e == float3(0))) {
            return;
        }
        rows[o + 6u] = float4(y, lambda.w);
        const Slot slot = scheduled(row);
        const int a = slot.a, b = slot.b;
        const Twist start_a = twist(a), start_b = twist(b);
        Twist ta = start_a, tb = start_b;
        const Sides s{side(a, slot.link_a, slot.share_a, slot.inverse_share_a),
                      side(b, slot.link_b, slot.share_b, slot.inverse_share_b)};
        const RowFrame f = frame(row);
        apply(ta, tb, s, f, row, response_normal, e.x);
        apply(ta, tb, s, f, row, response_tangent1, e.y);
        apply(ta, tb, s, f, row, response_tangent2, e.z);
        const float3 ra = rows[o + 3u].xyz, rb = rows[o + 4u].xyz;
        float3 fa = ra, fb = rb;
        if (EXTRA == 1u) {
            fa = rows[o + PO].xyz;
            fb = rows[o + PO + 1u].xyz;
        }
        const float3 fn = rows[o].xyz * e.x, ft = rows[o + 1u].xyz * e.y + rows[o + 2u].xyz * e.z;
        add_link_impulse(slot.link_a, slot.share_a, -fn - ft, -cross(ra, fn) - cross(fa, ft));
        add_link_impulse(slot.link_b, slot.share_b, fn + ft, cross(rb, fn) + cross(fb, ft));
        finish_row(slot, ta, tb, start_a, start_b);
    }
    // One momentum step at the start of a position sweep, with an O'Donoghue-Candes restart when
    // the last sweep's correction opposed its extrapolation or when friction switches on.
    void momentum_step(uint worker, uint colors, uint iteration) {
        const uint row_total = color_start[NCOL + 1u];
        if (iteration > 0u) {
            float agreement = 0;
            for (uint slot = worker; slot < row_total; slot += solve_threads) {
                const uint o = row_in_order(slot) * ROWS;
                const float3 e = rows[o + MO + 1u].xyz;
                agreement += dot(rows[o + 6u].xyz - rows[o + MO].xyz - e, e);
            }
            reduction[worker] = agreement;
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (worker == 0u) {
                float total = 0;
                for (uint i = 0; i < solve_threads; i++) {
                    total += reduction[i];
                }
                const float k = (total < 0 || iteration == 0u) ? 0.0f : momentum[0].x + 1.0f;
                momentum[0] = float2(k, k > 1.0f ? (k - 1.0f) / (k + 2.0f) : 0.0f);
            }
        } else if (worker == 0u) {
            momentum[0] = float2(0);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = momentum[0].y;
        const uint first_batch = exact_colors;
        const uint tail = tail_index();
        for (uint color = 0; color < NCOL && color < colors; color++) {
            // The tail's rows may share bodies: one thread takes them in order.
            const uint step = color == tail ? 1u : solve_threads;
            for (uint slot = color_start[color] + (color == tail ? 0u : worker);
                 slot < color_start[color + 1u] && (color != tail || worker == 0u); slot += step) {
                const uint row = row_in_order(slot);
                extrapolate_row(unit_of_row(row), row, beta, iteration == 0u);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (color >= first_batch && color != tail) {
                fold_shared(worker);
            }
        }
        for (uint a = worker; a < NA; a += solve_threads) {
            propagate_contact_impulses(a);
            solve_joint_rows(a, true, false);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // One sweep in Steel's interleaved order: joint rows, dense rows, the contact colors one after
    // another with a barrier between them, then propagation and velocity limits.
    void start_sweep(uint worker, uint mode, uint iteration, uint phase) {
        // Newton warm-start replays saved impulses only. Joint rows start at the first requested sweep.
        const bool solve_joints = phase != phase_contacts && mode == solve_rows;
        for (uint a = worker; solve_joints && a < NA; a += solve_threads) {
            solve_joint_rows(a, false, true);
        }
        // The loads a sweep's contact rows read. A solve the host sequences sums them in a
        // dispatch of their own (solve_wide).
        if (PATCH == 1u && mode == solve_rows && phase != phase_joints && WIDE == 0u && shared_pair.y > 0u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum_unit_loads(worker, solve_threads, shared_pair.x);
            if (!unit_cache_active || region_cache_offset == 0u) {
                threadgroup_barrier(mem_flags::mem_device);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (mode == solve_rows) dense_phase(worker, solve_rows, iteration, phase);
        if (NPIN != 0u && phase != phase_joints) {
            solve_closures(worker, mode);
        }
    }

    // The closures between bodies, a color at a time: the closures of a color share no body and
    // no articulation, so each thread solves its own without waiting. A color's impulses on links
    // then go through their articulations, so the next color, and the contacts after the last,
    // meet twists that have them.
    void solve_closures(uint worker, uint mode) {
        for (uint color = 0; color < NPINCOL; color++) {
            for (uint i = scene_u[SU_PINCOL + color] + worker; i < scene_u[SU_PINCOL + color + 1u];
                 i += solve_threads) {
                solve_closure(i, mode);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint a = worker; a < NA; a += solve_threads) {
                propagate_contact_impulses(a);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // One closure: the impulse that takes the relative velocity of its two bodies to what closes
    // its error, on top of what it has accumulated (Common.metal, ClosureRecord).
    void solve_closure(uint i, uint mode) {
#if FAMILY_STATUS
        if (!load(counters + family_pins + i)) return;
#endif
        device float4* row = pins + i * PINR;
        if (row[pin_state].x != 0.0f) {
            return;
        }
        const float4 head = scene_f[SF_PIN + i * 4u];
        if ((uint(head.z) & pin_disabled) != 0u)
            return;
        const int a = int(head.x), b = int(head.y);
        const uint directions = uint(row[1].w);
#if PIN_HINGES
        const bool hinge = (uint(head.z) & pin_hinge) != 0u;
        float3x3 hingeBasis;
        if (hinge) {
            const float4 qa = a < 0 ? float4(0, 0, 0, 1) : poses[P_BODY + uint(a) * 2u + 1u];
            hingeBasis = pin_hinge_basis(scene_f[SF_PIN_AXIS + i * 2u].xyz, qa);
        }
#endif
        const float3 arm_a = row[0].xyz, arm_b = row[1].xyz;
        float3 held = row[pin_impulse].xyz, twisted = row[pin_impulse + 1u].xyz;
        float3 push = float3(0), twist_by = float3(0);
        if (mode == apply_warm_start) {
            held *= params.warm_scale;
            twisted *= params.warm_scale;
            push = held;
            twist_by = twisted;
        } else {
            const Twist ta = twist(a), tb = twist(b);
            const float3 dv = point_velocity(ta, arm_a, tb, arm_b);
            float3 dw = tb.angular - ta.angular;
#if PIN_HINGES
            if (hinge)
                dw = float3(dot(hingeBasis[0], dw), dot(hingeBasis[1], dw), 0);
#endif
            const float3 bias_v = velocity_pass ? float3(0) : row[pin_bias].xyz;
            const float3 bias_w = velocity_pass && row[pin_bias + 1u].w == 0.0f ? float3(0) : row[pin_bias + 1u].xyz;
            const float4 soft_low = row[pin_soft], soft_high = row[pin_soft + 1u];
            float needed[6];
            for (uint k = 0; k < 3u; k++) {
                needed[k] = -(dv[k] + bias_v[k]) - soft_low[k] * held[k];
                needed[k + 3u] = -(dw[k] + bias_w[k]) - (k == 0u ? soft_low.w : soft_high[k - 1u]) * twisted[k];
            }
            for (uint r = 0; r < directions; r++) {
                float sum = 0;
                for (uint c = 0; c < directions; c++) {
                    const uint f = r * 6u + c;
                    sum += row[pin_inverse + f / 4u][f % 4u] * needed[c];
                }
                if (r < 3u) {
                    push[r] = sum;
                } else {
                    twist_by[r - 3u] = sum;
                }
            }
            held += push;
            twisted += twist_by;
        }
        row[pin_impulse] = float4(held, 0);
        row[pin_impulse + 1u] = float4(twisted, 0);
        float3 linear_a = float3(0), angular_a = float3(0), linear_b = float3(0), angular_b = float3(0);
        for (uint k = 0; k < directions; k++) {
            const float amount = k < 3u ? push[k] : twist_by[k - 3u];
            linear_a += row[pin_answer_a + 2u * k].xyz * amount;
            angular_a += row[pin_answer_a + 2u * k + 1u].xyz * amount;
            linear_b += row[pin_answer_b + 2u * k].xyz * amount;
            angular_b += row[pin_answer_b + 2u * k + 1u].xyz * amount;
        }
        if (a >= 0) {
            record_dv(linear_a);
            record_dv(angular_a);
            body_twist[uint(a) * 2u] += float4(linear_a, 0);
            body_twist[uint(a) * 2u + 1u] += float4(angular_a, 0);
        }
        record_dv(linear_b);
        record_dv(angular_b);
        body_twist[uint(b) * 2u] += float4(linear_b, 0);
        body_twist[uint(b) * 2u + 1u] += float4(angular_b, 0);
#if PIN_HINGES
        if (hinge)
            twist_by = hingeBasis * twist_by;
#endif
        // A link's articulation takes the impulse through its propagation, as a contact's.
        add_link_impulse(link_or_none(a), not_shared, -push, -cross(arm_a, push) - twist_by);
        add_link_impulse(link_or_none(b), not_shared, push, cross(arm_b, push) + twist_by);
    }
    // After the last sweep: a closure that carried more than its breaking load is gone for good.
    // The load is its impulse over the step; the linear part counts where the scene says so, and
    // a weld's angular part always.
    void break_closures(uint worker) {
        for (uint i = worker; i < NPIN; i += solve_threads) {
            const float4 head = scene_f[SF_PIN + i * 4u];
            device float4* row = pins + i * PINR;
            if (head.w < 0.0f || row[pin_state].x != 0.0f) {
                continue;
            }
            const uint flags = uint(head.z);
            if ((flags & pin_disabled) != 0u)
                continue;
            const float3 held = row[pin_impulse].xyz, twisted = row[pin_impulse + 1u].xyz;
            const float load = ((flags & pin_breaks_by_force) != 0u ? dot(held, held) : 0.0f)
                               + ((flags & (pin_weld | pin_resists_rotation | pin_hinge)) != 0u ? dot(twisted, twisted) : 0.0f);
            if (load > head.w * head.w * params.dt * params.dt) {
                row[pin_state] = float4(1, 0, 0, 0);
                row[pin_impulse] = float4(0);
                row[pin_impulse + 1u] = float4(0);
            }
        }
    }
    // The color after the exact colors that holds the tail (Prepare.metal, place_tail).
    uint tail_index() const { return atomic_load_explicit(&schedule[S_META + 8u], memory_order_relaxed); }
    // The colors from `first` on, one after another with a barrier between them. The rows of an
    // exact color share no moving body and run in parallel; the tail's may, so one thread takes
    // them in order (Gauss-Seidel, never an average).
    void sweep_colors(uint worker, uint mode, uint first, uint color_count, uint iteration, uint phase) {
        const uint colors = phase == phase_joints ? 0u : color_count;
        const uint first_batch = exact_colors;
        const uint limit = colors;
        const uint tail = tail_index();
        for (uint color = first; color < NCOL && color < limit; color++) {
            const uint begin = color_start[color], end = color_start[color + 1u];
            if (BIG == 0u && WIDE == 0u && TORS == 0u
                && color > first && color < first_batch && begin == end) continue;
            if (color == tail) {
                if (worker == 0u) {
                    for (uint slot = begin; slot < end; slot++) solve_row(slot_at(slot), mode, iteration);
                }
            } else {
                for (uint slot = begin + worker; slot < end; slot += solve_threads) {
                    solve_row(slot_at(slot), mode, iteration);
                }
            }
            // Exact colors exchange twists/link impulses and cached unit loads through
            // TG memory. Torsion can read/rewrite another row's device impulses: fence
            // both sides of every color containing any torsion-enabled unit. Batches
            // retain the device fence for their atomic accumulators and fold_shared.
            bool needs_device = true;
            if (unit_cache_active && (color < first_batch || tg_shared_acc != nullptr)) {
                needs_device = device_colors[color] != 0u
                    || (color + 1u < min(colors, uint(NCOL)) && device_colors[color + 1u] != 0u);
            }
            if (needs_device) threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (color >= first_batch && color != tail) {
                fold_shared(worker);
            }
        }
    }
    void finish_sweep(uint worker, uint mode, uint phase) {
        const bool solve_limits = phase != phase_contacts && mode == solve_rows;
        for (uint a = worker; a < NA; a += solve_threads) {
            propagate_contact_impulses(a);
            if (solve_limits) {
                solve_joint_rows(a, true, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (solve_limits && params.free_speed_limits) {
            limit_free_body_velocities(worker);
#if BIG
            threadgroup_barrier(mem_flags::mem_device);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    void sweep(uint worker, uint mode, uint color_count, uint iteration, uint phase) {
        start_sweep(worker, mode, iteration, phase);
        sweep_colors(worker, mode, 0u, color_count, iteration, phase);
        finish_sweep(worker, mode, phase);
    }

    // Free-body velocity limits: a per-axis box on the linear and angular velocity, pushed back
    // through the body's response, with no state.
    void limit_free_body_velocities(uint worker) {
        if (!params.free_speed_limits) {
            return;
        }
        const Bodies table = bodies();
        for (uint b = worker; b < NB; b += solve_threads) {
            if (table.kind(int(b)) != body_free || (table.flags(int(b)) & 1u) != 0u) {
                continue;
            }
            const float4 limit = table.limits(int(b));
            const uint gate = A_VLG + ND + b * 6u;
            if (limit.y > 0) {
                const float3 v0 = body_twist[b * 2u].xyz;
                float3 v = v0;
                for (uint k = 0; k < 3u; k++) {
                    if (links.art[gate + k] > 0.5f) {
#if HAS_FREE_ARMATURE
                        const float3 column = body_response[(NB + b) * 3u + k].xyz;
                        if (column[k] > 0 && column[k] + F_CFM > 0) v -= column * ((v[k] - clamp(v[k], -limit.y, limit.y)) / (column[k] + F_CFM));
#else
                        const float response = table.inverse_mass(int(b));
                        const float over = v[k] - clamp(v[k], -limit.y, limit.y);
                        if (response > 0 && response + F_CFM > 0) v[k] -= over * (response / (response + F_CFM));
#endif
                    }
                }
                record_dv(v - v0);
                body_twist[b * 2u] = float4(v, 0);
            }
            if (limit.z > 0) {
                const float3 w0 = body_twist[b * 2u + 1u].xyz;
                float3 w = w0;
                for (uint k = 0; k < 3u; k++) {
                    const float over = w[k] - clamp(w[k], -limit.z, limit.z);
                    if (over == 0 || links.art[gate + 3u + k] < 0.5f) {
                        continue;
                    }
                    float3 e = float3(0);
                    e[k] = 1.0f;
                    const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
#if HAS_FREE_ARMATURE
                    const float3 response = body_response[b * 3u + k].xyz;
#else
                    const float3 response = R * (table.inverse_inertia(int(b)) * (transpose(R) * e));
#endif
                    if (response[k] > 0 && response[k] + F_CFM > 0) w -= response * (over / (response[k] + F_CFM));
                }
                record_dv(w - w0);
                body_twist[b * 2u + 1u] = float4(w, 0);
            }
        }
    }

    // What the warm-start table stores for row i (contact rows first, then dense rows): the normal
    // impulse, then the tangent impulse as a world vector.
    float4 warm_value(uint i, uint contact_rows) const {
        if (i < contact_rows) {
            const uint o = i * ROWS;
            const float4 lambda = rows[o + 6u];
            return float4(lambda.x, rows[o + 1u].xyz * lambda.y + rows[o + 2u].xyz * lambda.z);
        }
        const uint o = A_DENSE + (i - contact_rows) * DPS;
        return float4(links.art[o + 9u],
                      links.load3(o + 12u) * links.art[o + 10u] + links.load3(o + 15u) * links.art[o + 11u]);
    }
    // Order among rows sharing a key: by the bits of the normal impulse (non-negative floats order
    // as unsigned integers), plus one.
    uint warm_rank(uint i, uint contact_rows) const {
        const float pull = i < contact_rows ? row_adhesive_pull(rows, i * ROWS)
                                           : dense_adhesive_pull(links.art, A_DENSE + (i - contact_rows) * DPS);
        return min(as_type<uint>(max(warm_value(i, contact_rows).x + pull, 0.0f)), 0xfffffffeu) + 1u;
    }
    bool writes_history(uint i, uint contact_rows) const {
        if (i < contact_rows) return rows[i * ROWS + 1u].w != inert_bias;
        return abs(links.art[A_DENSE + (i - contact_rows) * DPS + 21u]) <= 0.5f;
    }

    // The mouse spring on a free body: a damped point spring, applied as the impulse that gives
    // the grab point exactly the spring's velocity change. Using the point's effective mass keeps
    // light bodies grabbed far from their centre stable.
    Twist pull(uint body, float3 v, float3 w) const {
        const Bodies table = bodies();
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

    // What prepare decided, for the threadgroup: units and colors, the shared bodies, the first
    // batch, and where each color's rows start.
    void load_schedule(uint worker) {
        if (worker == 0u) {
            shared_pair = uint2(atomic_load_explicit(&schedule[S_META], memory_order_relaxed),
                                min(atomic_load_explicit(&schedule[S_META + 1u], memory_order_relaxed), uint(NCOL)));
            shared_bodies = atomic_load_explicit(&schedule[S_META + 6u], memory_order_relaxed);
            // Without shared bodies no color is a batch.
            exact_colors = shared_bodies == 0u
                ? uint(NCOL) : atomic_load_explicit(&schedule[S_META + 7u], memory_order_relaxed);
        }
        for (uint i = worker; i < NCOL + 2u; i += solve_threads) {
            color_start[i] = atomic_load_explicit(&schedule[S_CSTART + i], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Every `stride`-th body from `first`: a free body's response table and its velocity before
    // the rows (gravity, applied wrenches, gyroscopic torque, the mouse spring).
    void begin_bodies(uint first, uint stride) {
        const Bodies table = bodies();
        for (uint b = first; b < NB; b += stride) {
            link_impulse[b * 2u] = float4(0);
            link_impulse[b * 2u + 1u] = float4(0);
            if (table.kind(int(b)) != body_free) {
                continue;
            }
            {
                // The world inverse inertia is symmetric: its columns are its rows.
                const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
                float3x3 response = R * table.inverse_inertia(int(b)) * transpose(R);
#if HAS_FREE_ARMATURE
                const FreeRotor rotor = free_rotor(table, int(b));
                float3x3 linear = float3x3(table.inverse_mass(int(b)));
                if (rotor.active) {
                    response = rotor_inverse_inertia(table, int(b), R, rotor);
                    linear = rotor_inverse_mass(table, int(b), rotor);
                }
                const uint ix = (NB + b) * 3u;
                for (uint k = 0; k < 3; k++) body_response[ix + k] = float4(linear[k], 0);
#endif
                body_response[b * 3u] = float4(response[0], table.inverse_mass(int(b)));
                body_response[b * 3u + 1u] = float4(response[1], 0);
                body_response[b * 3u + 2u] = float4(response[2], 0);
            }
            // Kinematic bodies keep their prescribed twist; gravity skips them, bodies with gravity
            // disabled and sleeping bodies.
            const uint flags = table.flags(int(b));
#if HAS_FREE_ARMATURE
            const FreeRotor rotor = free_rotor(table, int(b));
#endif
            float3 v = twists[b * 2u].xyz
                       + ((links.node_solve_asleep(int(b)) || flags != 0u) ? float3(0) : world_gravity(params, poses, scene_f, int(b)) * params.dt);
            float3 w = twists[b * 2u + 1u].xyz;
            // Applied wrench: force and torque at the centre of mass, world frame.
            const uint wrench = A_BF + b * 8u;
#if HAS_FREE_ARMATURE
            if (rotor.active) {
                const uint li = (NB + b) * 3u, ai = b * 3u;
                const float3x3 L(body_response[li].xyz, body_response[li + 1u].xyz, body_response[li + 2u].xyz);
                const float3x3 A(body_response[ai].xyz, body_response[ai + 1u].xyz, body_response[ai + 2u].xyz);
                const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
                const float3 oldV = twists[b * 2u].xyz;
                const float3 grav = flags == 0u && !links.node_solve_asleep(int(b)) ? world_gravity(params, poses, scene_f, int(b)) : float3(0);
                const float3 transport = cross(w, oldV);
                const float3 F = links.load3(wrench) + table.mass(int(b)) * (grav - transport);
                const float3 torque = links.load3(wrench + 4u);
                v = oldV + params.dt * (L * F + transport);
                w += params.dt * (A * torque);
            } else
#endif
            if ((flags & 1u) == 0u
                && (any(links.load3(wrench) != float3(0)) || any(links.load3(wrench + 4u) != float3(0)))) {
                const float3x3 R = rotation_matrix(poses[P_BODY + b * 2u + 1u]);
                v += links.load3(wrench) * table.inverse_mass(int(b)) * params.dt;
                w += R * (table.inverse_inertia(int(b)) * (transpose(R) * links.load3(wrench + 4u))) * params.dt;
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
            if (params.pick_target.w > 0.5f && uint(params.pick_local.w) == b) {
                const Twist pulled = pull(b, v, w);
                v = pulled.linear;
                w = pulled.angular;
            }
            body_twist[b * 2u] = float4(v, 0);
            body_twist[b * 2u + 1u] = float4(w, 0);
        }
    }
    // Every `stride`-th slot from `first`: the slot table, which gives a sweep one load per row.
    void begin_slots(uint first, uint stride) {
        const uint slots = min(atomic_load_explicit(&schedule[S_CSTART + NCOL + 1u], memory_order_relaxed), uint(MAXC));
        for (uint index = first; index < slots; index += stride) {
            const Slot slot = scheduled(row_in_order(index));
            const uint o = MAXC * ROWS + slot_stride * index;
            const uint flags = slot.unit + (slot.in_batch ? uint(batch_flag) : 0u)
                               + (slot.share_a != not_shared ? uint(shares_a) : 0u)
                               + (slot.share_b != not_shared ? uint(shares_b) : 0u);
            rows[o] = float4(float(slot.row), float(flags), float(stored_side(slot.a, slot.writes_a)),
                             float(stored_side(slot.b, slot.writes_b)));
            rows[o + 1u] = float4(float(slot.first), float(slot.end), float(slot.link_a), float(slot.link_b));
            rows[o + 2u] = float4(slot.inverse_share_a, slot.inverse_share_b,
                                  float(slot.share_a != not_shared ? slot.share_a : 0u),
                                  float(slot.share_b != not_shared ? slot.share_b : 0u));
        }
    }
    // The opening of the solve: what prepare decided, the bodies' velocities before the rows,
    // cleared joint-row impulses, the slot table, which gives a sweep one load per row, the
    // shared bodies' accumulators, and the links' twists.
    void begin(uint worker) {
        device float* art = links.art;
        const Bodies table = bodies();
        load_schedule(worker);
        const bool prep_first = (params.amort.x == 0u) || ((params.amort.x & 4u) != 0u);
        const bool prep_frozen = (params.amort.x & 16u) != 0u;
        for (uint i = worker; i < ND; i += solve_threads) {
            joint_rate[i] = prep_frozen ? art[A_QD + i] : art[A_QDH + i];
            if (prep_first) {
                art[A_DQ_FROZEN + i] = 0.0f;
            }
        }
        for (uint d = worker; d < ND; d += solve_threads) {
            build_joint_response(d);
        }
        if (SLEEP == 1u) {
            // Another thread loaded these rates above: the zeros must come after.
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint a = worker; a < NA; a += solve_threads) {
                if (!links.node_solve_asleep(int(NB + a))) {
                    continue;
                }
                const uint4 info = links.articulation(a);
                for (uint d = info.z; d < info.z + info.w; d++) {
                    joint_rate[d] = 0;
                }
            }
        }
        // Frozen-prepare micro-step: advance contact gaps linearly with the preceding micro-step's
        // twists (gap += dt * (J * v)) before applying this micro-step's free-body external loads.
        if (WIDE == 0u && prep_frozen) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = worker; b < NB; b += solve_threads) {
                if (table.kind(int(b)) == body_free) {
                    body_twist[b * 2u] = twists[b * 2u];
                    body_twist[b * 2u + 1u] = twists[b * 2u + 1u];
                }
            }
            begin_links(worker);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint contact_rows = min(atomic_load_explicit(&schedule[S_USTART + shared_pair.x], memory_order_relaxed), uint(MAXC));
            for (uint idx = worker; idx < contact_rows; idx += solve_threads) {
                const uint o = idx * ROWS;
                if (rows[o].w <= 0.0f) continue;
                if (rows[o + 6u].w >= 1e29f) {
                    rows[o + 1u].w = 0.0f;
                    continue;
                }
                const float3 n = rows[o].xyz, ra = rows[o + 3u].xyz, rb = rows[o + 4u].xyz;
                const uint ukey = atomic_load_explicit(&schedule[S_UKEY + unit_of_row(idx)], memory_order_relaxed);
                const int a = int(ukey & 0xffffu) - 1, b = int(ukey >> 16) - 1;
                const Twist ta = twist(a), tb = twist(b);
                if (PATCH == 1u && EXTRA == 1u && rows[o + PO].w == 2.0f) {
                    const float3 fra = rows[o + PO].xyz, frb = rows[o + PO + 1u].xyz;
                    const float3 vrel_f = (tb.linear + cross(tb.angular, frb)) - (ta.linear + cross(ta.angular, fra));
                    rows[o + PO + 2u].xyz = friction_anchor::tangent(rows[o + PO + 2u].xyz + params.dt * vrel_f, n);
                }
                const float vrel_n = dot(n, (tb.linear + cross(tb.angular, rb)) - (ta.linear + cross(ta.angular, ra)));
                const float phi = rows[o + 6u].w + params.dt * vrel_n;
                bool rebounds = false;
                if (REST == 1u) {
                    const float restitution = as_type<float>(atomic_load_explicit(&schedule[S_RREST + idx], memory_order_relaxed));
                    if (restitution > 0.0f && vrel_n < -params.restitution_speed
                        && (phi <= 1e-6f || phi + params.dt * vrel_n <= 1e-6f)) {
                        rebounds = true;
                        rows[o + 1u].w = restitution * vrel_n;
                        rows[o + 5u].w = 1.0f;
                        rows[o + 6u].w = 1e30f;
                    }
                }
                if (!rebounds) {
                    rows[o + 6u].w = phi;
                    const float w_spring = as_type<float>(atomic_load_explicit(&schedule[S_RSPRING + idx], memory_order_relaxed));
                    rows[o + 5u].w = (phi > 0.0f) ? 1.0f : w_spring;
                    const float cap = min(params.max_depenetration, table.depenetration_cap(a, b));
                    rows[o + 1u].w = phi > 0.0f
                        ? params.speculative_scale * phi / params.dt
                        : max(params.contact_beta * phi / params.dt, -cap);
                }
            }
            const uint dense = min(atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed), uint(MAXDENSE));
            for (uint i = worker; i < dense; i += solve_threads) {
                const uint o = A_DENSE + i * DPS;
                if (abs(art[o + 21u]) > 0.5f || art[o + 5u] <= 0.0f) continue;
                if (art[o + 22u] >= 1e29f) {
                    art[o + 4u] = 0.0f;
                    continue;
                }
                const uint4 info = links.articulation(uint(art[o]));
                float vrel_n = 0.0f;
                for (uint k = 0; k < info.w; k++) {
                    vrel_n += art[o + DHDR + k] * joint_rate[info.z + k];
                }
                const float phi = art[o + 22u] + params.dt * vrel_n;
                bool rebounds = false;
                if (REST == 1u) {
                    const float restitution = art[o + 23u];
                    if (restitution > 0.0f && vrel_n < -params.restitution_speed
                        && (phi <= 1e-6f || phi + params.dt * vrel_n <= 1e-6f)) {
                        rebounds = true;
                        art[o + 4u] = restitution * vrel_n;
                        art[o + 24u] = 1.0f;
                        art[o + 22u] = 1e30f;
                    }
                }
                if (!rebounds) {
                    art[o + 22u] = phi;
                    art[o + 24u] = (phi > 0.0f) ? 1.0f : art[o + 26u];
                    const float cap = min(params.max_depenetration, art[o + 25u]);
                    art[o + 4u] = phi > 0.0f
                        ? params.speculative_scale * phi / params.dt
                        : max(params.contact_beta * phi / params.dt, -cap);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // A solve the host sequences runs these two loops over many threadgroups (solve_wide).
        if (WIDE == 0u) {
            begin_bodies(worker, solve_threads);
        }
        for (uint i = worker; i < 2u * ND; i += solve_threads) {
            art[A_LIM + i] = 0;
        }
        for (uint i = worker; i < ND; i += solve_threads) {
            art[A_FRIC + i] = 0;
            art[A_DRV + i] = 0;
        }
        if (WIDE == 0u) {
            begin_slots(worker, solve_threads);
        }
        for (uint i = worker; i < shared_bodies; i += solve_threads) {
            const uint body = atomic_load_explicit(&schedule[S_SHLIST + i], memory_order_relaxed);
            if (tg_shared_acc != nullptr) {
                for (uint k = 0; k < 12u; k++) {
                    atomic_store_explicit(&tg_shared_acc[body * 12u + k], 0u, memory_order_relaxed);
                }
            } else {
                for (uint k = 0; k < 12u; k++) {
                    atomic_store_explicit(&schedule[S_SHACC + body * 12u + k], 0u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (WIDE == 0u) {
            begin_links(worker);
        }
    }
    void begin_links(uint worker) {
        for (uint a = worker; a < NA; a += solve_threads) {
            update_link_twists(a);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The velocity pass: positions integrate with the velocities reached by the position sweeps;
    // further sweeps without bias, from the accumulated impulses, set the output velocities. This
    // snapshots those velocities and replaces each contact's bias with zero, or with a speculative
    // gap that is still open at the snapshot velocity.
    void enter_velocity_pass(uint worker, uint units) {
        device float* art = links.art;
        for (uint b = worker; b < NB; b += solve_threads) {
            links.store3(A_SNAP + b * 8u, body_twist[b * 2u].xyz);
            links.store3(A_SNAP + b * 8u + 4u, body_twist[b * 2u + 1u].xyz);
        }
        for (uint i = worker; i < ND; i += solve_threads) {
            art[A_SNAP + NB * 8u + i] = joint_rate[i];
        }
        for (uint unit = worker; unit < units; unit += solve_threads) {
            const uint key = atomic_load_explicit(&schedule[S_UKEY + unit], memory_order_relaxed);
            const int a = int(key & 0xffffu) - 1, b = int(key >> 16) - 1;
            const Twist ta = twist(a), tb = twist(b);
            const uint first = atomic_load_explicit(&schedule[S_USTART + unit], memory_order_relaxed);
            const uint size = atomic_load_explicit(&schedule[S_USIZE + unit], memory_order_relaxed);
            for (uint i = first; i < first + size; i++) {
                const uint o = i * ROWS;
                const float phi = rows[o + 6u].w;
                if (phi >= 1e29f) {
                    continue;
                }
                const float closing = dot(rows[o].xyz, point_velocity(ta, rows[o + 3u].xyz, tb, rows[o + 4u].xyz));
                rows[o + 1u].w = (phi > 0 && phi + params.dt * closing > 1e-6f) ? phi / params.dt : 0.0f;
            }
        }
        const uint dense = min(atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed), uint(MAXDENSE));
        for (uint i = worker; i < dense; i += solve_threads) {
            const uint o = A_DENSE + i * DPS;
            if (abs(art[o + 21u]) > 0.5f || art[o + 22u] >= 1e29f) {
                continue;
            }
            const uint4 info = links.articulation(uint(art[o]));
            float closing = 0;
            for (uint k = 0; k < info.w; k++) {
                closing += art[o + DHDR + k] * joint_rate[info.z + k];
            }
            const float phi = art[o + 22u];
            art[o + 4u] = (phi > 0 && phi + params.dt * closing > 1e-6f) ? phi / params.dt : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The warm-start table the next substep reads, in two passes over every `stride`-th row from
    // `first`: each row claims a slot for its key, then the row that won a slot writes its
    // impulses. Duplicate identities keep the largest normal impulse. The
    // earliest canonical row breaks a tie and writes all four impulse words.
    //
    // The claims run in parallel and need no order. Which slot a key lands in depends on which
    // colliding key arrived first, but nothing reads a slot by position: the next substep finds a
    // key by probing for its identity (ContactHistoryTable::find). Every key finds a slot: the
    // rows that keep a warm start are contact rows, ordinary or dense (bilateral and torsion rows
    // keep none), so there are at most MAXC of them, and the table has 2 MAXC slots. Duplicates of
    // one identity share its slot, and the winner that writes the values is chosen by rank, then
    // row: neither depends on arrival.
    void claim_warm_slots(uint first, uint stride, uint contact_rows) {
        const uint dense = min(atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed), uint(MAXDENSE));
        for (uint i = first; i < contact_rows + dense; i += stride) {
            atomic_store_explicit(&schedule[S_WSLOT + i], 0xffffffffu, memory_order_relaxed);
            if (!writes_history(i, contact_rows)) {
                continue;
            }
            const uint row = i < contact_rows ? i : MAXC + i - contact_rows;
            const uint h = contact_history(warm).claim(1u - params.parity, row);
            if (h < WH) {
                uint previous = 0u;
                while (!atomic_compare_exchange_weak_explicit(&schedule[S_WWIN + h], &previous, i + 1u,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                    if (previous == 0u) continue;
                    const uint oldRank = warm_rank(previous - 1u, contact_rows), rank = warm_rank(i, contact_rows);
                    if (oldRank > rank || (oldRank == rank && previous <= i + 1u)) break;
                }
                atomic_store_explicit(&schedule[S_WSLOT + i], h, memory_order_relaxed);
            }
        }
    }
    void store_warm_values(uint first, uint stride, uint contact_rows) {
        const uint dense = min(atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed), uint(MAXDENSE));
        const uint gen = 1u - params.parity;
        const uint base = gen * WH;
        const uint wh_cap = uint(MAXC) + uint(MAXDENSE);
        for (uint i = first; i < contact_rows + dense; i += stride) {
            if (!writes_history(i, contact_rows)) {
                continue;
            }
            const uint h = atomic_load_explicit(&schedule[S_WSLOT + i], memory_order_relaxed);
            if (h >= WH || atomic_load_explicit(&schedule[S_WWIN + h], memory_order_relaxed) != i + 1u) {
                continue;
            }
            const uint idx = atomic_fetch_add_explicit(&schedule[S_WH_COUNT + gen], 1u, memory_order_relaxed);
            if (idx < wh_cap) {
                atomic_store_explicit(&schedule[S_WH_SLOTS + gen * wh_cap + idx], h, memory_order_relaxed);
            }
            const float4 v = warm_value(i, contact_rows);
            const uint vo = 2u * WH + (base + h) * 4u;
            for (uint k = 0; k < 4u; k++) {
                atomic_store_explicit(&warm[vo + k], as_type<uint>(v[k]), memory_order_relaxed);
            }
        }
    }

    static float4 advance_rotation(float4 q, float3 w, float dt) {
        return normalize(q + 0.5f * dt * multiply(float4(w, 0), q));
    }

    // Anchors and sleeping islands compare against the poses the substep started from.
    void keep_start_poses(uint first, uint stride) {
        for (uint i = first; i < NB * 2u; i += stride) {
            poses[P_PREV + i] = poses[P_BODY + i];
        }
    }
    // Every `stride`-th body from `first`: a free body's new twist and pose.
    void integrate_bodies(uint first, uint stride) {
        const Bodies table = bodies();
        const uint block_len = max(params.amort.y, 1u);
        const float dt = params.dt * float(block_len);
        const bool use_vmean = block_len > 1u;
        for (uint b = first; b < NB; b += stride) {
            if (table.kind(int(b)) != body_free) {
                continue;
            }
            float3 v = body_twist[b * 2u].xyz, w = body_twist[b * 2u + 1u].xyz;
            const uint flags = table.flags(int(b));
            if ((flags & 8u) != 0u) {
                twists[b * 2u] = float4(0);
                twists[b * 2u + 1u] = float4(0);
                continue;
            }
            const bool kinematic = (flags & 1u) != 0u;
            if (kinematic && (flags & 4u) == 0u) continue;
            const float damping = kinematic ? 1.0f : max(1.0f - table.limits(int(b)).x * dt, 0.0f);
            const float linear_damping = kinematic ? 1.0f : max(1.0f - table.linear_damping(b) * dt, 0.0f);
            twists[b * 2u] = float4(v * linear_damping, 0);
            twists[b * 2u + 1u] = float4(w * damping, 0);
            if (VELITERS > 0u) {
                const Twist s = start_twist(int(b));
                v = s.linear;
                w = s.angular;
            }
            if (use_vmean) {
                v = links.load3(A_VMEAN + b * 8u);
                w = links.load3(A_VMEAN + b * 8u + 4u);
            }
            if (links.node_asleep(int(b))) {
                twists[b * 2u] = float4(0);
                twists[b * 2u + 1u] = float4(0);
                continue;
            }
            poses[P_BODY + b * 2u] = float4(poses[P_BODY + b * 2u].xyz + v * dt, 0);
            poses[P_BODY + b * 2u + 1u] = advance_rotation(poses[P_BODY + b * 2u + 1u], w, dt);
        }
    }
    // The joints' new rates and coordinates, and the links' poses from them.
    void integrate_joints(uint worker) {
        device float* art = links.art;
        const Bodies table = bodies();
        const uint block_len = max(params.amort.y, 1u);
        const float dt = params.dt * float(block_len);
        const bool use_vmean = block_len > 1u;
        for (uint i = worker; i < ND; i += solve_threads) {
            const uint linkFlags = table.flags(links.link_body(uint(links.dof_limit(i).w)));
            if ((linkFlags & 8u) != 0u) {
                art[A_QD + i] = 0.0f;
                continue;
            }
#if PRESCRIBED_JOINTS
            if ((linkFlags & 1u) != 0u) continue;
#endif
            art[A_QD + i] = joint_rate[i];
            if (use_vmean) {
                joint_rate[i] = art[A_VMEAN + NB * 8u + i];
            } else if (VELITERS > 0u) {
                joint_rate[i] = art[A_SNAP + NB * 8u + i];
            }
        }
        // Floating-base roots: Steel's angular damping on the stored angular velocity. Another
        // thread stored that velocity in the loop above, so this one waits for it.
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint link = worker; link < NL; link += solve_threads) {
            if (links.link_type(link) != JT_FREE || links.link_parent(link) >= 0) {
                continue;
            }
            const int body = links.link_body(link);
#if PRESCRIBED_JOINTS
            if ((table.flags(body) & 1u) != 0u) continue;
#endif
            const float k = max(1.0f - table.limits(body).x * dt, 0.0f);
            const float linear_damping = max(1.0f - table.linear_damping(uint(body)) * dt, 0.0f);
            const uint d = links.link_dof(link);
            for (uint axis = 0; axis < 3u; axis++)
                art[A_QD + d + axis] *= linear_damping;
            art[A_QD + d + 3u] *= k;
            art[A_QD + d + 4u] *= k;
            art[A_QD + d + 5u] *= k;
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a = worker; a < NA; a += solve_threads) {
            const uint4 info = links.articulation(a);
            if (info.y > 0u && table.is_inactive(links.link_body(info.x))) {
                continue;
            }
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k;
                const uint qs = A_Q + links.link_coordinate(link), d = links.link_dof(link);
#if PRESCRIBED_JOINTS
                if ((table.flags(links.link_body(link)) & 1u) != 0u) continue;
#endif
                const uint type = links.link_type(link);
                if (type == JT_REVOLUTE || type == JT_PRISMATIC || type == JT_D6) {
                    for (uint r = 0; r < links.link_dof_count(link); r++) {
                        art[qs + r] += joint_rate[d + r] * dt;
                    }
                }
                if (type == JT_BALL || (type == JT_CABLE && links.link_dof_count(link) == 3u)) {
                    const float4 q =
                        advance_rotation(float4(art[qs], art[qs + 1u], art[qs + 2u], art[qs + 3u]),
                                         float3(joint_rate[d], joint_rate[d + 1u], joint_rate[d + 2u]), dt);
                    art[qs] = q.x;
                    art[qs + 1u] = q.y;
                    art[qs + 2u] = q.z;
                    art[qs + 3u] = q.w;
                }
                if (type == JT_FREE || type == JT_DISTANCE || (type == JT_CABLE && links.link_dof_count(link) == 6u)) {
                    for (uint c = 0; c < 3u; c++) {
                        art[qs + c] += joint_rate[d + c] * dt;
                    }
                    const float4 q =
                        advance_rotation(float4(art[qs + 3u], art[qs + 4u], art[qs + 5u], art[qs + 6u]),
                                         float3(joint_rate[d + 3u], joint_rate[d + 4u], joint_rate[d + 5u]), dt);
                    art[qs + 3u] = q.x;
                    art[qs + 4u] = q.y;
                    art[qs + 5u] = q.z;
                    art[qs + 6u] = q.w;
                }
#if HAS_CABLE_DAHL
                if (type == JT_CABLE) {
                    const float4 dahlP = scene_f[SF_CABLE + link * 2u + 1u];
                    if (dahlP.x > 0.0f && dahlP.y > 0.0f) {
                        const uint angOff = (links.link_dof_count(link) == 6u) ? 3u : 0u;
                        const float4 qNew = float4(art[qs + angOff], art[qs + angOff + 1u], art[qs + angOff + 2u], art[qs + angOff + 3u]);
                        const float4 qRest = scene_f[SF_CABLE + link * 2u];
                        const float3 aNew = colored_rod_angle_delta(
                            colored_rod_angular_measure(qNew).alpha,
                            colored_rod_angular_measure(qRest).alpha);
                        const uint ds = A_CABLE_DAHL + link * 8u;
                        const float3 prevStrain = float3(art[ds], art[ds + 1u], art[ds + 2u]);
                        const float3 prevStress = float3(art[ds + 4u], art[ds + 5u], art[ds + 6u]);
                        const float3 delta = colored_rod_angle_delta(aNew, prevStrain);
                        float3 newStress = float3(0.0f);
                        for (uint i = 0; i < 3u; ++i) {
                            const float k = links.dof_spring(d + angOff + i).x;
                            newStress[i] = colored_rod_dahl_terms(prevStress[i], delta[i], dahlP.x, dahlP.y, k, 0.0f).x;
                        }
                        art[ds + 0u] = aNew.x; art[ds + 1u] = aNew.y; art[ds + 2u] = aNew.z; art[ds + 3u] = 1.0f;
                        art[ds + 4u] = newStress.x; art[ds + 5u] = newStress.y; art[ds + 6u] = newStress.z;
                    }
                }
#endif
            }
            links.forward_kinematics(a);
            for (uint k = 0; k < info.y; k++) {
                const uint link = info.x + k;
                const uint body = uint(links.link_body(link));
                poses[P_BODY + body * 2u] = float4(links.load3(links.block(link) + link_centre), 0);
                poses[P_BODY + body * 2u + 1u] = links.rotation(link);
            }
        }
    }

    // Retain each loaded sticking anchor in the starting frame. The next prepare step
    // evaluates this substep's rigid displacement at its newly selected contact location.
    void advance_anchors(uint first, uint stride, uint contact_rows) {
        const Bodies table = bodies();
        device uint* values_buffer = reinterpret_cast<device uint*>(warm);
        for (uint i = first; i < contact_rows; i += stride) {
            const uint o = i * ROWS;
            const float role = rows[o + PO].w;
            const bool carry_only = role == 4.0f, skipped = role == 5.0f;
            if (role != 2.0f && !carry_only && !skipped) continue;
            const uint4 origin = as_type<uint4>(rows[o + PO + 3u]);
            const uint pair = origin.w;
            const int a = int(pair & 0xffffu) - 1, b = int(pair >> 16) - 1;
            const float3 fra = rows[o + PO].xyz, frb = rows[o + PO + 1u].xyz;
            const float4 carried = rows[o + PO + 2u];
            const uint unit = unit_of_row(i);
            const uint stop = atomic_load_explicit(schedule + S_USTART + unit + 1u, memory_order_relaxed);
            float load = 0.0f;
            if (!skipped) {
                for (uint j = origin.x & ~patch_multi; j < stop; j = as_type<uint>(rows[j * ROWS + PO + 3u].y)) {
                    const uint jo = j * ROWS;
                    load += rows[jo + 6u].x + row_adhesive_pull(rows, jo);
                }
                if (load <= 0) continue;
            }
            const float limit = max(0.0f, rows[o + 2u].w * load);
            const float3 n = rows[o].xyz, t1 = rows[o + 1u].xyz, t2 = rows[o + 2u].xyz;
            const float3 slip = point_velocity(twist(a), fra, twist(b), frb);
            const float4 lambda = rows[o + 6u];
            const float3 friction = t1 * lambda.y + t2 * lambda.z;
            const float r = max(min(table.patch_radius(a), table.patch_radius(b)), friction_anchor::minimum_radius);
            if (!skipped && !carry_only && friction_anchor::slips(friction, slip, limit, r, params.dt)) continue;
            const float4 identity = float4(0, 0, 0, 1);
            const float4 qa = a >= 0 ? poses[P_PREV + uint(a) * 2u + 1u] : identity;
            const float4 qb = b >= 0 ? poses[P_PREV + uint(b) * 2u + 1u] : identity;
            const float3 local = rotate_inverse(qa, fra);
            const float3 surface_a = rotate_inverse(qa, rows[o + 3u].xyz);
            const float3 surface_b = rotate_inverse(qb, rows[o + 4u].xyz);
            float3 stored_impulse = rotate_inverse(qa, friction);
            if ((carry_only || skipped) && origin.z != MAXC) {
                const uint previous = patch_record(params.parity, origin.z);
                stored_impulse = as_type<float3>(uint3(
                    values_buffer[previous + 8u],
                    values_buffer[previous + 9u],
                    values_buffer[previous + 10u]));
            }
            float3 anchor_error = carried.xyz;
            if (role == 2.0f && params.amort.y > 1u) {
                const float3 location = (a >= 0 ? poses[P_PREV + uint(a) * 2u].xyz : float3(0)) + fra;
                const float3 block_motion = anchor_motion(poses, b, location) - anchor_motion(poses, a, location);
                anchor_error = friction_anchor::tangent(
                    carried.xyz + params.dt * friction_anchor::tangent(slip, n) - block_motion, n);
            }
            const float3 values[6] = {local, rotate_inverse(qa, anchor_error), stored_impulse, rotate_inverse(qa, n),
                                      surface_a, surface_b};
            const uint vo = patch_record(1u - params.parity, i);
            const uint sa = values_buffer[vo + 20u];
            const uint sb = values_buffer[vo + 21u];
            values_buffer[vo + 1u] = patch_present | patch_valid;
            values_buffer[vo + 22u] = as_type<uint>(scene_f[SF_SHAPE + 7u * sa].z);
            values_buffer[vo + 23u] = as_type<uint>(scene_f[SF_SHAPE + 7u * sb].z);
            for (uint v = 0; v < 6u; ++v) {
                for (uint k = 0; k < 3u; ++k) {
                    values_buffer[vo + 2u + v * 3u + k] = as_type<uint>(values[v][k]);
                }
            }
        }
    }

    // After the substep, every `stride`-th body from `first` publishes its twist for the detection
    // stages. Those always run in a frame's first substep: contacts are detected once per frame,
    // from each body's motion at that moment.
    //
    // With a detection slack set, a body also asks for a detection in the next substep when it has
    // left the path the last detection assumed for it by more than that fraction of its bounding
    // radius: its centre is that far from where its velocity then would have carried it, or its
    // spin has changed by enough to turn it that far in the rest of the frame. A contact the
    // candidates missed is then found while the bodies overlap by about that much at most.
    // With per-substep detection, the solve requests a new detection unconditionally.
    void publish_motion(uint first, uint stride) {
        const Bodies table = bodies();
        const float remaining = params.frame_dt * float(params.substeps - params.substep - 1u) / float(params.substeps);
        bool outran = false;
        for (uint b = first; b < NB; b += stride) {
            const float4 v = body_twist[b * 2u], w = body_twist[b * 2u + 1u];
            motion[b * 2u] = v;
            motion[b * 2u + 1u] = w;
            const float3 assumed = motion[4u * NB + b].xyz + motion[2u * NB + b * 2u].xyz * params.dt;
            motion[4u * NB + b] = float4(assumed, 0);
            const float slack = params.detection_slack * table.radius(int(b));
            const float turned = length(w.xyz - motion[2u * NB + b * 2u + 1u].xyz) * table.radius(int(b)) * remaining;
            outran = outran
                     || (params.detection_slack > 0
                         && (distance(poses[P_BODY + b * 2u].xyz, assumed) > slack || turned > slack));
        }
        if (outran) {
            store(&counters[3], 1u);
        }
    }
    // Whether the next substep detects contacts, and what that detection starts from.
    void request_detection(uint worker) {
        const uint col_int = max(params.amort.z, 1u);
        const uint next_sub = params.substep + 1u;
        const bool detect = params.detection_slack < 0 || next_sub >= params.substeps
                            || (next_sub % col_int == 0u) || load(&counters[3]) != 0u;
        if (detect) {
            for (uint b = worker; b < NB; b += solve_threads) {
                motion[2u * NB + b * 2u] = body_twist[b * 2u];
                motion[2u * NB + b * 2u + 1u] = body_twist[b * 2u + 1u];
                motion[4u * NB + b] = poses[P_BODY + b * 2u];
            }
        }
        // The detection stages read this (the refresh stage clears it once they have run).
        if (worker == 0u) {
            store(&counters[3], detect ? 1u : 0u);
        }
    }

    // Counters the host reads: the last substep's contacts, colors and sleeping bodies, and the
    // peaks of colors, broad-phase pairs and dense rows (prepare and the refresh stage record the
    // peaks of body pairs and detected contacts). Then the pair, contact and large-shape counts are reset for
    // the next substep.
    void record_statistics() {
        const uint contact_count = load(&counters[1]);
        atomic_fetch_max_explicit(&stats[2], shared_pair.y, memory_order_relaxed);
        const uint pairs = load(&counters[0]);
        atomic_fetch_max_explicit(&stats[4], pairs, memory_order_relaxed);
#if FAMILY_STATUS
        if (pairs > MAXP || load(&schedule[S_META + 3u]) > MAXDENSE) flag_global_contact_loss(counters);
#endif
        // The pairs of the last detection: the host sizes the narrow phase's dispatch by it.
        if (pairs != 0u) {
            atomic_store_explicit(&stats[11], pairs, memory_order_relaxed);
        }
        atomic_store_explicit(&stats[5], contact_count, memory_order_relaxed);
        atomic_store_explicit(&stats[6], shared_pair.y, memory_order_relaxed);
        // The colors whose rows share no body: a sequenced solve dispatches each of them.
        atomic_store_explicit(&stats[13], min(exact_colors, shared_pair.y), memory_order_relaxed);
        atomic_store_explicit(&stats[8], atomic_load_explicit(&schedule[S_META + 5u], memory_order_relaxed),
                              memory_order_relaxed);
        atomic_fetch_max_explicit(&stats[7], atomic_load_explicit(&schedule[S_META + 3u], memory_order_relaxed),
                                  memory_order_relaxed);
        atomic_fetch_max_explicit(&stats[12], load(&counters[2]), memory_order_relaxed);
        store(&counters[0], 0u);
        store(&counters[1], 0u);
        store(&counters[2], 0u);
    }

    void run(uint worker) {
        begin(worker);
        begin_unit_cache(worker);
        dense_phase(worker, apply_warm_start, 0u, phase_all);
        const uint units = shared_pair.x, colors = shared_pair.y;
        if (CTI == 1u) {
            sweep(worker, apply_warm_start, colors, 0u, phase_all);
            // Every contact iteration first, then the joint rows.
            for (uint it = 0; it < params.iterations; it++) {
                sweep_max_dv = 0.0f;
                if (NEST == 1u) {
                    momentum_step(worker, colors, it);
                }
                sweep(worker, solve_rows, colors, it, phase_contacts);
                if (sweep_converged(worker)) {
                    break;
                }
            }
            for (uint it = 0; it < params.iterations; it++) {
                sweep_max_dv = 0.0f;
                sweep(worker, solve_rows, colors, it, phase_joints);
                if (sweep_converged(worker)) {
                    break;
                }
            }
        } else {
            for (uint step_it = 0; step_it <= params.iterations; step_it++) {
                const uint mode = step_it == 0u ? uint(apply_warm_start) : uint(solve_rows);
                const uint it = step_it == 0u ? 0u : step_it - 1u;
                sweep_max_dv = 0.0f;
                if (NEST == 1u && step_it > 0u) {
                    momentum_step(worker, colors, it);
                }
                sweep(worker, mode, colors, it, phase_all);
                if (step_it > 0u && sweep_converged(worker)) {
                    break;
                }
            }
        }
#if PINCH_BLOCKS
        solve_pinch_blocks(worker, units);
#endif
        const bool prep_last = (params.amort.x == 0u) || ((params.amort.x & 8u) != 0u);
        if (VELITERS > 0u && prep_last) {
            enter_velocity_pass(worker, units);
            velocity_pass = true;
            for (uint it = 0; it < VELITERS; it++) {
                sweep_max_dv = 0.0f;
                sweep(worker, solve_rows, colors, params.iterations + it, phase_all);
                if (sweep_converged(worker)) {
                    break;
                }
            }
            velocity_pass = false;
        }
        finish(worker, units);
    }


#if PINCH_BLOCKS
    // Shared-body Delassus entry G[(rowP, dirP), (rowQ, dirQ)] for ColoredSolver contact rows.
    // Exact for shared free bodies and single links; omits cross-link coupling between two
    // distinct links of the same articulation (e.g., two fingers on one gripper).
    // dir: 0 = normal, 1 = tangent 1, 2 = tangent 2.
    float colored_pinch_dot(uint rowP, uint dirP, int aP, int bP,
                            uint rowQ, uint dirQ, int aQ, int bQ) const {
        if (aP != aQ && aP != bQ && bP != aQ && bP != bQ) {
            return 0.0f;
        }
        const RowFrame fP = frame(rowP);
        const RowFrame fQ = frame(rowQ);
        const float3 dP = (dirP == 0u) ? fP.n : ((dirP == 1u) ? fP.t1 : fP.t2);
        const float3 dQ = (dirQ == 0u) ? fQ.n : ((dirQ == 1u) ? fQ.t1 : fQ.t2);
        const float3 raP = (dirP == 0u) ? fP.ra : fP.fra;
        const float3 rbP = (dirP == 0u) ? fP.rb : fP.frb;
        const float3 raQ = (dirQ == 0u) ? fQ.ra : fQ.fra;
        const float3 rbQ = (dirQ == 0u) ? fQ.rb : fQ.frb;
        const uint baseQ = (dirQ == 0u) ? response_normal : ((dirQ == 1u) ? response_tangent1 : response_tangent2);
        const Side saQ = side(aQ, link_or_none(aQ), not_shared, 1.0f);
        const Side sbQ = side(bQ, link_or_none(bQ), not_shared, 1.0f);
        const Twist maQ = answer(saQ, rowQ * RSP + baseQ, -dQ, -cross(raQ, dQ));
        const Twist mbQ = answer(sbQ, rowQ * RSP + baseQ + 2u, dQ, cross(rbQ, dQ));
        float sum = 0.0f;
        if (aP >= 0 && aP == aQ) sum -= dot(dP, maQ.linear + cross(maQ.angular, raP));
        if (aP >= 0 && aP == bQ) sum -= dot(dP, mbQ.linear + cross(mbQ.angular, raP));
        if (bP >= 0 && bP == aQ) sum += dot(dP, maQ.linear + cross(maQ.angular, rbP));
        if (bP >= 0 && bP == bQ) sum += dot(dP, mbQ.linear + cross(mbQ.angular, rbP));
        return sum;
    }

    // GPU-resident Pinch Block detection and block solve for ColoredSolver (gated by PINCH_BLOCKS),
    // using Shared/PinchBlockCore.metal (zero extra buffers, zero extra dispatches).
    // Components larger than CKG (10 contacts / 30 rows) are truncated to the first CKG contacts.
    void solve_pinch_blocks(uint worker, uint units) {
        if (pinch_sram == nullptr || units == 0u || params.iterations == 0u) {
            return;
        }
        const uint contact_rows = atomic_load_explicit(&schedule[S_USTART + units], memory_order_relaxed);
        if (contact_rows < 2u) {
            return;
        }
        constexpr int CKMAX = 32;
        constexpr int CKG = 10; // 10 contacts * 3 rows = 30 <= 32 (always uses zero-barrier SIMD fast path)
        constexpr int CNB = 3 * CKG;

        threadgroup float* sMat = pinch_sram; // [30 * 33 = 990]
        threadgroup float3* candNorm = reinterpret_cast<threadgroup float3*>(pinch_sram + 992); // [32 * 4 = 128]
        threadgroup int* candRow = reinterpret_cast<threadgroup int*>(pinch_sram + 1120);
        threadgroup int* candFlag = candRow + CKMAX;
        threadgroup int* candBodyA = candFlag + CKMAX;
        threadgroup int* candBodyB = candBodyA + CKMAX;
        threadgroup int* candCore = candBodyB + CKMAX;
        threadgroup int* uf = candCore + CKMAX;
        threadgroup int* testedBodies = uf + CKMAX;
        threadgroup int* testedPinched = testedBodies + CKMAX;
        threadgroup int* blkRows = testedPinched + CKMAX; // ends at 1120 + 288 = 1408
        threadgroup float* gnnDiag = pinch_sram + 1408;   // [32]
        threadgroup float* sU = pinch_sram + 1440;
        threadgroup float* sL0 = sU + 32;
        threadgroup float* sMu = sL0 + 32;
        threadgroup float* sCreg = sMu + 32;
        threadgroup float* sX = sCreg + 32;
        threadgroup float* sY = sX + 32;
        threadgroup float* sGrad = sY + 32;
        threadgroup float* sG = sGrad + 32; // ends at 1440 + 256 = 1696
        threadgroup int* tgMeta = reinterpret_cast<threadgroup int*>(pinch_sram + 1696); // [4]: k, anyCore, solved, n
        threadgroup int* blkRowId = tgMeta + 4;        // [32]
        threadgroup int* blkDir = blkRowId + 32;       // [32], ends at 1764
        threadgroup ulong* sPatchMask = reinterpret_cast<threadgroup ulong*>(pinch_sram + 1764); // [32 * 2 = 64], ends at 1828

        if (worker == 0u) {
            tgMeta[0] = 0;
            tgMeta[1] = 0;
            tgMeta[2] = 0;
            tgMeta[3] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (worker < 32u) {
            const uint lane = worker;
            const Bodies table = bodies();
            // 1. Scan active moving-moving contact rows for diagonal share > PINCH_TAU.
            for (uint tile = 0u; tile < contact_rows; tile += 32u) {
                const uint r = tile + lane;
                int flag = 0;
                int ba = -1, bb = -1;
                float3 nrm = float3(0.0f);
                float diag = 0.0f;
                if (r < contact_rows) {
                    const uint o = r * ROWS;
                    if (rows[o + 1u].w != inert_bias) {
                        const uint unit = unit_of_row(r);
                        const uint key = atomic_load_explicit(&schedule[S_UKEY + unit], memory_order_relaxed);
                        ba = int(key & 0xffffu) - 1;
                        bb = int(key >> 16) - 1;
                        if (ba >= 0 && bb >= 0
                            && table.contact_conflict_body(ba) >= 0 && table.contact_conflict_body(bb) >= 0) {
                            const RowFrame f = frame(r);
                            const Side sa = side(ba, link_or_none(ba), not_shared, 1.0f);
                            const Side sb = side(bb, link_or_none(bb), not_shared, 1.0f);
                            const Twist ma = answer(sa, r * RSP + response_normal, -f.n, -cross(f.ra, f.n));
                            const Twist mb = answer(sb, r * RSP + response_normal + 2u, f.n, cross(f.rb, f.n));
                            const float g0 = -dot(f.n, ma.linear + cross(ma.angular, f.ra));
                            const float g1 = dot(f.n, mb.linear + cross(mb.angular, f.rb));
                            const float tot = g0 + g1;
                            if (tot > 0.0f && g0 > 0.0f && g1 > 0.0f) {
                                if (g0 > PINCH_TAU * tot) flag |= 1;
                                if (g1 > PINCH_TAU * tot) flag |= 2;
                                if (flag != 0) {
                                    nrm = f.n;
                                    diag = tot;
                                }
                            }
                        }
                    }
                }
                const uint has = (flag != 0) ? 1u : 0u;
                const uint off = simd_prefix_exclusive_sum(has);
                const uint tileTotal = simd_sum(has);
                const int baseK = tgMeta[0];
                if (has != 0u) {
                    const int slot = baseK + int(off);
                    if (slot < CKMAX) {
                        candRow[slot] = int(r);
                        candFlag[slot] = flag;
                        candBodyA[slot] = ba;
                        candBodyB[slot] = bb;
                        candNorm[slot] = nrm;
                        candCore[slot] = 0;
                        gnnDiag[slot] = diag;
                    }
                }
                if (lane == 0u) tgMeta[0] = min(baseK + int(tileTotal), CKMAX);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            const int k = tgMeta[0];
            if (k >= 2) {
                // 2. Shared Frank-Wolfe convex-hull opposition test.
                if (lane == 0u) {
                    tgMeta[1] = steel_pinch_fw_mark_core(k, candFlag, candBodyA, candBodyB, candNorm,
                                                         testedBodies, testedPinched, candCore, CKMAX);
                    for (int p = 0; p < k; ++p) uf[p] = p;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (tgMeta[1] != 0) {
                    // 3. Coupling graph Union-Find.
                    for (int p = 0; p < k; ++p) {
                        const uint rp = uint(candRow[p]);
                        const float dp = gnnDiag[p];
                        if (dp <= 0.0f) continue;
                        const int aP = candBodyA[p], bP = candBodyB[p];
                        const int q = p + 1 + int(lane);
                        bool coupled = false;
                        if (q < k && gnnDiag[q] > 0.0f) {
                            const float gpq = colored_pinch_dot(rp, 0u, aP, bP, uint(candRow[q]), 0u, candBodyA[q], candBodyB[q]);
                            const float denom = sqrt(dp * gnnDiag[q]);
                            if (denom > 1.0e-20f && fabs(gpq) >= PINCH_COUPLING * denom) coupled = true;
                        }
                        uint mask = simd_or(coupled ? (1u << lane) : 0u);
                        if (lane == 0u) {
                            while (mask != 0u) {
                                const uint bit = ctz(mask);
                                mask &= (mask - 1u);
                                const int qHit = p + 1 + int(bit);
                                const int fp = steel_pinch_uf_find(uf, p);
                                const int fq = steel_pinch_uf_find(uf, qHit);
                                if (fp != fq) { if (fp < fq) uf[fq] = fp; else uf[fp] = fq; }
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    // 4. Solve each qualifying connected component (with static-contact attachment for free bodies).
                    for (int root = 0; root < k; ++root) {
                        if (lane == 0u) {
                            tgMeta[3] = 0;
                            if (steel_pinch_uf_find(uf, root) == root) {
                                int size = 0, hasCore = 0, nOut = 0;
                                for (int p = 0; p < k; ++p) {
                                    if (steel_pinch_uf_find(uf, p) == root) {
                                        size++;
                                        if (candCore[p] != 0) hasCore = 1;
                                        if (nOut < CKG) blkRows[nOut++] = candRow[p];
                                    }
                                }
                                if (size >= 2 && hasCore != 0) {
                                    // Attach static contacts of any pinched free body in this component.
                                    bool hasFree = false;
                                    for (int i = 0; i < nOut; ++i) {
                                        const uint u = unit_of_row(uint(blkRows[i]));
                                        const uint key = atomic_load_explicit(&schedule[S_UKEY + u], memory_order_relaxed);
                                        const int ba = int(key & 0xffffu) - 1, bb = int(key >> 16) - 1;
                                        if ((ba >= 0 && table.kind(ba) == body_free) || (bb >= 0 && table.kind(bb) == body_free))
                                            hasFree = true;
                                    }
                                    if (hasFree) {
                                        for (uint r = 0u; r < contact_rows && nOut < CKG; ++r) {
                                            if (rows[r * ROWS + 1u].w == inert_bias) continue;
                                            const uint u = unit_of_row(r);
                                            const uint key = atomic_load_explicit(&schedule[S_UKEY + u], memory_order_relaxed);
                                            const int ba = int(key & 0xffffu) - 1, bb = int(key >> 16) - 1;
                                            const bool movA = ba >= 0 && table.contact_conflict_body(ba) >= 0;
                                            const bool movB = bb >= 0 && table.contact_conflict_body(bb) >= 0;
                                            if (movA == movB) continue;
                                            const int fb = movA ? ba : bb;
                                            if (table.kind(fb) != body_free) continue;
                                            bool inComp = false, already = false;
                                            for (int i = 0; i < nOut; ++i) {
                                                if (blkRows[i] == int(r)) { already = true; break; }
                                                const uint u2 = unit_of_row(uint(blkRows[i]));
                                                const uint k2 = atomic_load_explicit(&schedule[S_UKEY + u2], memory_order_relaxed);
                                                if (int(k2 & 0xffffu) - 1 == fb || int(k2 >> 16) - 1 == fb) inComp = true;
                                            }
                                            if (inComp && !already) blkRows[nOut++] = int(r);
                                        }
                                    }
                                    int n = 0;
                                    for (int c = 0; c < nOut && n < CNB; ++c) {
                                        const uint r = uint(blkRows[c]);
                                        const uint o = r * ROWS;
                                        const float mu = rows[o + 2u].w;
                                        bool hasFric = (mu > 0.0f);
                                        if (EXTRA == 1u) {
                                            const float role = rows[o + PO].w;
                                            if (role == 0.0f) hasFric = false;
                                        }
                                        const int need = hasFric ? 3 : 1;
                                        if (n + need > CNB) break;
                                        const int nLocal = n;
                                        blkRowId[n] = int(r);
                                        blkDir[n] = 0;
                                        sMu[n] = hasFric ? mu : 0.0f;
                                        sCreg[n] = (COMPL == 1u) ? rows[o + CO].x : 0.0f;
                                        sPatchMask[n] = 1ull << uint(nLocal);
                                        n++;
                                        if (hasFric) {
                                            blkRowId[n] = int(r); blkDir[n] = 1; sMu[n] = -float(nLocal + 1); sCreg[n] = 0.0f; sPatchMask[n] = 0ull; n++;
                                            blkRowId[n] = int(r); blkDir[n] = 2; sMu[n] = -float(nLocal + 1); sCreg[n] = 0.0f; sPatchMask[n] = 0ull; n++;
                                        }
                                    }
                                    // Pool friction load across all block normal rows in the same patch unit (role == 2).
                                    if (PATCH == 1u && EXTRA == 1u) {
                                        for (int a = 0; a < n; ++a) {
                                            if (sMu[a] >= 0.0f && a + 2 < n && sMu[a + 1] < 0.0f) {
                                                const uint rA = uint(blkRowId[a]);
                                                if (rows[rA * ROWS + PO].w == 2.0f) {
                                                    const uint uA = unit_of_row(rA);
                                                    ulong pm = 0ull;
                                                    for (int b = 0; b < n; ++b) {
                                                        if (sMu[b] >= 0.0f && unit_of_row(uint(blkRowId[b])) == uA) {
                                                            pm |= (1ull << uint(b));
                                                        }
                                                    }
                                                    if (pm != 0ull) sPatchMask[a] = pm;
                                                }
                                            }
                                        }
                                    }
                                    tgMeta[3] = n;
                                }
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        const int n = tgMeta[3];
                        if (n <= 0) continue;

                        // Assemble symmetric Delassus matrix transposed stride-33 in sMat.
                        for (int a = 0; a < n; ++a) {
                            const uint rA = uint(blkRowId[a]);
                            const uint dA = uint(blkDir[a]);
                            const uint uA = unit_of_row(rA);
                            const uint kA = atomic_load_explicit(&schedule[S_UKEY + uA], memory_order_relaxed);
                            const int aA = int(kA & 0xffffu) - 1, bA = int(kA >> 16) - 1;
                            const int b = a + int(lane);
                            if (b < n) {
                                const uint rB = uint(blkRowId[b]);
                                const uint dB = uint(blkDir[b]);
                                const uint uB = unit_of_row(rB);
                                const uint kB = atomic_load_explicit(&schedule[S_UKEY + uB], memory_order_relaxed);
                                const int aB = int(kB & 0xffffu) - 1, bB = int(kB >> 16) - 1;
                                const float val = colored_pinch_dot(rA, dA, aA, bA, rB, dB, aB, bB);
                                sMat[b * 33 + a] = val;
                                if (b != a) sMat[a * 33 + b] = val;
                            }
                        }
                        if (int(lane) < n) {
                            const uint r = uint(blkRowId[lane]);
                            const uint d = uint(blkDir[lane]);
                            const uint o = r * ROWS;
                            const uint u = unit_of_row(r);
                            const uint key = atomic_load_explicit(&schedule[S_UKEY + u], memory_order_relaxed);
                            const int ba = int(key & 0xffffu) - 1, bb = int(key >> 16) - 1;
                            const RowFrame f = frame(r);
                            const Twist ta = twist(ba), tb = twist(bb);
                            const float3 dir = (d == 0u) ? f.n : ((d == 1u) ? f.t1 : f.t2);
                            const float3 ra = (d == 0u) ? f.ra : f.fra;
                            const float3 rb = (d == 0u) ? f.rb : f.frb;
                            float bias = (d == 0u) ? rows[o + 1u].w : 0.0f;
                            if (EXTRA == 1u && d > 0u && rows[o + PO].w == 2.0f) {
                                const float3 e = rows[o + PO + 2u].xyz;
                                bias = F_ANCHOR_BETA * dot(dir, e) / params.dt;
                            }
                            sU[lane] = dot(dir, point_velocity(ta, ra, tb, rb)) + bias;
                            if (d == 0u) {
                                // Match colored sweep's position-pass regularization weight: creg = ((1 - w) / w) * diag + compliance.
                                const float w = rows[o + 5u].w;
                                const float gnn = sMat[lane * 33 + lane];
                                const float regW = (w > 1.0e-6f && w < 1.0f) ? ((1.0f - w) / w) * gnn : 0.0f;
                                sCreg[lane] = regW + ((COMPL == 1u) ? rows[o + CO].x : 0.0f);
                            }
                            const float4 lam = rows[o + 6u];
                            const float l0 = (d == 0u) ? lam.x : ((d == 1u) ? lam.y : lam.z);
                            sL0[lane] = l0;
                            sX[lane] = l0;
                            sY[lane] = l0;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        const float pinchL = steel_pinch_lipschitz(n, sMat, 33, sCreg, sG, sY, lane);
                        steel_pinch_apg_solve(n, pinchL, true, sMat, sU, sL0, sMu, sCreg, sPatchMask, sX, sY, sGrad, lane);

                        // Apply updated impulses to rows, body_twist, and link_impulse on lane 0 (race-free).
                        if (lane == 0u) {
                            tgMeta[2] = 1;
                            for (int a = 0; a < n; ++a) {
                                const float dl = sX[a] - sL0[a];
                                if (dl == 0.0f) continue;
                                const uint r = uint(blkRowId[a]);
                                const uint d = uint(blkDir[a]);
                                const uint o = r * ROWS;
                                if (d == 0u) {
                                    rows[o + 6u].x = sX[a];
                                    if (PATCH == 1u && EXTRA == 1u) {
                                        const float role = rows[o + PO].w;
                                        if (role != 1.0f) {
                                            const uint uPatch = unit_of_row(r);
                                            const bool multi = (as_type<uint>(rows[o + PO + 1u].w) & patch_multi) != 0u;
                                            const uint pg = multi ? as_type<uint>(rows[o + PO + 3u].x) : 0u;
                                            if (!multi || !(pg & patch_multi)) {
                                                add_unit_load(uPatch, dl);
                                            } else {
                                                const uint owner = pg & ~patch_multi;
                                                if (region_cache_offset) cached_unit_loads[region_cache_offset + owner] += dl;
                                                else rows[owner * ROWS + PO + 2u].w += dl;
                                            }
                                        }
                                    }
                                } else if (d == 1u) rows[o + 6u].y = sX[a];
                                else rows[o + 6u].z = sX[a];
                                const uint u = unit_of_row(r);
                                const uint key = atomic_load_explicit(&schedule[S_UKEY + u], memory_order_relaxed);
                                const int ba = int(key & 0xffffu) - 1, bb = int(key >> 16) - 1;
                                const int la = link_or_none(ba), lb = link_or_none(bb);
                                const RowFrame f = frame(r);
                                const Sides s{side(ba, la, not_shared, 1.0f), side(bb, lb, not_shared, 1.0f)};
                                const uint base = (d == 0u) ? response_normal : ((d == 1u) ? response_tangent1 : response_tangent2);
                                Twist ta = twist(ba), tb = twist(bb);
                                apply(ta, tb, s, f, r, base, dl);
                                if (ba >= 0 && table.contact_conflict_body(ba) >= 0) {
                                    body_twist[uint(ba) * 2u] = float4(ta.linear, 0);
                                    body_twist[uint(ba) * 2u + 1u] = float4(ta.angular, 0);
                                }
                                if (bb >= 0 && table.contact_conflict_body(bb) >= 0) {
                                    body_twist[uint(bb) * 2u] = float4(tb.linear, 0);
                                    body_twist[uint(bb) * 2u + 1u] = float4(tb.angular, 0);
                                }
                                const float3 dir = (d == 0u) ? f.n : ((d == 1u) ? f.t1 : f.t2);
                                const float3 ra = (d == 0u) ? f.ra : f.fra;
                                const float3 rb = (d == 0u) ? f.rb : f.frb;
                                const float3 imp = dir * dl;
                                add_link_impulse(la, not_shared, -imp, -cross(ra, imp));
                                add_link_impulse(lb, not_shared, imp, cross(rb, imp));
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tgMeta[2] != 0 && NA != 0u) {
            for (uint a = worker; a < NA; a += solve_threads) {
                propagate_contact_impulses(a);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif

    // After the last sweep: the warm-start tables, integration, and what the next substep and
    // the host read.
    void finish(uint worker, uint units) {
        const bool prep_first = (params.amort.x == 0u) || ((params.amort.x & 4u) != 0u);
        const bool prep_last = (params.amort.x == 0u) || ((params.amort.x & 8u) != 0u);
        const uint block_len = max(params.amort.y, 1u);
        if (block_len > 1u) {
            const float inv_k = 1.0f / float(block_len);
            const Bodies table = bodies();
            for (uint b = worker; b < NB; b += solve_threads) {
                if (table.kind(int(b)) != body_free) continue;
                const uint vo = A_VMEAN + b * 8u;
                float3 bv = body_twist[b * 2u].xyz, bw = body_twist[b * 2u + 1u].xyz;
                if (VELITERS > 0u && prep_last) {
                    const Twist s = start_twist(int(b));
                    bv = s.linear;
                    bw = s.angular;
                }
                const float3 v = bv * inv_k;
                const float3 w = bw * inv_k;
                if (prep_first) {
                    links.store3(vo, v);
                    links.store3(vo + 4u, w);
                } else {
                    links.store3(vo, links.load3(vo) + v);
                    links.store3(vo + 4u, links.load3(vo + 4u) + w);
                }
            }
            for (uint i = worker; i < ND; i += solve_threads) {
                const uint qdo = A_VMEAN + NB * 8u + i;
                const float qd_pos = (VELITERS > 0u && prep_last) ? links.art[A_SNAP + NB * 8u + i] : joint_rate[i];
                const float term = qd_pos * inv_k;
                links.art[qdo] = prep_first ? term : (links.art[qdo] + term);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!prep_last) {
            const Bodies table = bodies();
            for (uint b = worker; b < NB; b += solve_threads) {
                if (table.kind(int(b)) != body_free) continue;
                twists[b * 2u] = body_twist[b * 2u];
                twists[b * 2u + 1u] = body_twist[b * 2u + 1u];
            }
            for (uint i = worker; i < ND; i += solve_threads) {
                links.art[A_QD + i] = joint_rate[i];
                links.art[A_DQ_FROZEN + i] += params.dt * joint_rate[i];
            }
            return;
        }
        // The final sweep already synchronized TG state. Preserve the original art
        // buffer contents, publishing with the existing barrier after warm claims.
        if (unit_cache_active) {
            for (uint unit = worker; unit < units; unit += solve_threads) {
                links.art[A_ULOAD + unit] = cached_unit_loads[unit];
            }
        }
        const uint contact_rows = atomic_load_explicit(&schedule[S_USTART + units], memory_order_relaxed);
        claim_warm_slots(worker, solve_threads, contact_rows);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        store_warm_values(worker, solve_threads, contact_rows);
        if (PATCH == 1u || SLEEP == 1u) {
            keep_start_poses(worker, solve_threads);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        break_closures(worker);
        integrate_bodies(worker, solve_threads);
        integrate_joints(worker);
        if (PATCH == 1u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            advance_anchors(worker, solve_threads, contact_rows);
        }
        if (worker == 0u) {
            record_statistics();
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        publish_motion(worker, solve_threads);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        request_detection(worker);
    }

    // One step of a solve the host sequences, in one threadgroup. Between two sweeps: finish the
    // one before, start the one after. The opening and the closing of the solve are steps of their
    // own, around the loops over bodies and rows that run over many threadgroups (solve_wide).
    void run_between(uint worker, SolveStep step) {
        if (step.color == part_open) {
            begin(worker);
            return;
        }
        load_schedule(worker);
        const uint units = shared_pair.x, colors = shared_pair.y;
        if (step.color == part_joints) {
            break_closures(worker);
            integrate_joints(worker);
            return;
        }
        if (step.color == part_close) {
            if (worker == 0u) {
                record_statistics();
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            request_detection(worker);
            return;
        }
        const bool was_velocity = (step.previous & sweep_velocity) != 0u, velocity = (step.next & sweep_velocity) != 0u;
        if (step.previous == 0u) {
            begin_links(worker);
            dense_phase(worker, apply_warm_start, 0u, phase_all);
        } else {
            velocity_pass = was_velocity;
            sweep_colors(worker, sweep_mode(step.previous), min(step.dispatched, exact_colors), colors,
                         step.previous >> sweep_iteration_shift, sweep_phase(step.previous));
            finish_sweep(worker, sweep_mode(step.previous), sweep_phase(step.previous));
#if PINCH_BLOCKS
            if (!was_velocity && (step.next == 0u || velocity)) {
                solve_pinch_blocks(worker, units);
            }
#endif
        }
        if (step.next == 0u) {
            return;
        }
        if (velocity && !was_velocity) {
            enter_velocity_pass(worker, units);
        }
        velocity_pass = velocity;
        if (NEST == 1u && (step.next & sweep_momentum) != 0u) {
            momentum_step(worker, colors, step.next >> sweep_iteration_shift);
        }
        start_sweep(worker, sweep_mode(step.next), step.next >> sweep_iteration_shift, sweep_phase(step.next));
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
};

#if WIDE

// One threadgroup of solve_threads threads, between the sweeps of a solve the host sequences.
kernel void solve(const device float4* scene_f [[buffer(0)]],
                  const device uint* scene_u [[buffer(1)]],
                  device float4* poses [[buffer(2)]],
                  device float4* twists [[buffer(3)]],
                  device atomic_uint* counters [[buffer(4)]],
                  device float2* momentum [[buffer(5)]],
                  device float4* motion [[buffer(6)]],
                  device atomic_uint* schedule [[buffer(7)]],
                  device float4* rows [[buffer(8)]],
                  device atomic_uint* warm [[buffer(9)]],
                  device float* art [[buffer(10)]],
                  device atomic_uint* stats [[buffer(11)]],
                  device float* joint_response [[buffer(12)]],
                  device float4* body_response [[buffer(17)]],
                  const device float4* responses [[buffer(18)]],
                  device float* joint_rate [[buffer(13)]],
                  device float4* body_scratch [[buffer(14)]],
                  device float4* pin_rows [[buffer(19)]],
#if WIDE_BATCHED
                  constant StepParams* parameterPlanes [[buffer(15)]],
#else
                  constant StepParams& params [[buffer(15)]],
#endif
                  constant SolveStep& step [[buffer(16)]],
                  uint worker [[thread_index_in_threadgroup]],
                  uint3 batchGroup [[threadgroup_position_in_grid]],
                  constant ulong* planeStrides [[buffer(20)]]) {
#if WIDE_BATCHED
    constant StepParams& params = parameterPlanes[min(batchGroup.z, 1u)];
#endif
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    momentum = batch_plane(momentum, planeStrides[5], batchGroup.z);
    motion = batch_plane(motion, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    joint_response = batch_plane(joint_response, planeStrides[12], batchGroup.z);
    body_response = batch_plane(body_response, planeStrides[17], batchGroup.z);
    responses = batch_const_plane(responses, planeStrides[18], batchGroup.z);
    joint_rate = batch_plane(joint_rate, planeStrides[13], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[14], batchGroup.z);
    pin_rows = batch_plane(pin_rows, planeStrides[19], batchGroup.z);
    threadgroup uint2 shared_pair;
    threadgroup uint color_start[NCOL + 2u];
    threadgroup float reduction[solve_threads];
    threadgroup uint shared_bodies;
    threadgroup uint exact_colors;
    Solve stage{scene_f,
                scene_u,
                poses,
                twists,
                counters,
                schedule,
                rows,
                warm,
                stats,
                joint_response,
                motion,
                body_response,
                responses,
                Articulations{scene_f, scene_u, art, params},
                params,
                body_scratch,
                body_scratch + NBP2,
                joint_rate,
                shared_pair,
                color_start,
                reduction,
                momentum,
                shared_bodies,
                exact_colors,
                false};
    stage.pins = pin_rows;
#if PINCH_BLOCKS
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#endif
    stage.run_between(worker, step);
}

// The loops of a solve that need no order, over step.groups threadgroups: each thread takes every
// (step.groups * solve_threads)-th item, so all of it is done whatever number of threadgroups
// the host chose. step.color is an exact color, whose rows share no body, or one of the loops of
// the wide_* loops: the unit loads a sweep's rows read, and the loops over bodies and rows that open and
// close the solve.
kernel void solve_wide(const device float4* scene_f [[buffer(0)]],
                       const device uint* scene_u [[buffer(1)]],
                       device float4* poses [[buffer(2)]],
                       device float4* twists [[buffer(3)]],
                       device atomic_uint* counters [[buffer(4)]],
                       device float2* momentum [[buffer(5)]],
                       device float4* motion [[buffer(6)]],
                       device atomic_uint* schedule [[buffer(7)]],
                       device float4* rows [[buffer(8)]],
                       device atomic_uint* warm [[buffer(9)]],
                       device float* art [[buffer(10)]],
                       device atomic_uint* stats [[buffer(11)]],
                       device float* joint_response [[buffer(12)]],
                       device float4* body_response [[buffer(17)]],
                       const device float4* responses [[buffer(18)]],
                       device float* joint_rate [[buffer(13)]],
                       device float4* body_scratch [[buffer(14)]],
#if WIDE_BATCHED
                       constant StepParams* parameterPlanes [[buffer(15)]],
#else
                       constant StepParams& params [[buffer(15)]],
#endif
                       constant SolveStep& step [[buffer(16)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint worker [[thread_index_in_threadgroup]],
                       constant ulong* planeStrides [[buffer(20)]]) {
#if WIDE_BATCHED
    constant StepParams& params = parameterPlanes[min(group.z, 1u)];
#endif
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], group.z);
    poses = batch_plane(poses, planeStrides[2], group.z);
    twists = batch_plane(twists, planeStrides[3], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    momentum = batch_plane(momentum, planeStrides[5], group.z);
    motion = batch_plane(motion, planeStrides[6], group.z);
    schedule = batch_plane(schedule, planeStrides[7], group.z);
    rows = batch_plane(rows, planeStrides[8], group.z);
    warm = batch_plane(warm, planeStrides[9], group.z);
    art = batch_plane(art, planeStrides[10], group.z);
    stats = batch_plane(stats, planeStrides[11], group.z);
    joint_response = batch_plane(joint_response, planeStrides[12], group.z);
    body_response = batch_plane(body_response, planeStrides[17], group.z);
    responses = batch_const_plane(responses, planeStrides[18], group.z);
    joint_rate = batch_plane(joint_rate, planeStrides[13], group.z);
    body_scratch = batch_plane(body_scratch, planeStrides[14], group.z);
    threadgroup uint2 shared_pair;
    threadgroup uint color_start[NCOL + 2u];
    threadgroup float reduction[solve_threads];
    threadgroup uint shared_bodies;
    threadgroup uint exact_colors;
    Solve stage{scene_f,
                scene_u,
                poses,
                twists,
                counters,
                schedule,
                rows,
                warm,
                stats,
                joint_response,
                motion,
                body_response,
                responses,
                Articulations{scene_f, scene_u, art, params},
                params,
                body_scratch,
                body_scratch + NBP2,
                joint_rate,
                shared_pair,
                color_start,
                reduction,
                momentum,
                shared_bodies,
                exact_colors,
                (step.next & sweep_velocity) != 0u};
    const uint stride = step.groups * solve_threads, first = group.x * solve_threads + worker;
    if (step.color >= wide_begin_bodies) {
        const uint units = atomic_load_explicit(&schedule[S_META], memory_order_relaxed);
        const uint contact_rows = atomic_load_explicit(&schedule[S_USTART + units], memory_order_relaxed);
        if (step.color == wide_unit_loads) {
            stage.sum_unit_loads(first, stride, units);
        }
        if (step.color == wide_begin_bodies) {
            stage.begin_bodies(first, stride);
        }
        if (step.color == wide_begin_slots) {
            stage.load_schedule(worker);
            stage.begin_slots(first, stride);
        }
        if (step.color == wide_warm_claim) {
            stage.claim_warm_slots(first, stride, contact_rows);
        }
        if (step.color == wide_warm_store) {
            stage.store_warm_values(first, stride, contact_rows);
        }
        if (step.color == wide_start_poses) {
            stage.keep_start_poses(first, stride);
        }
        if (step.color == wide_integrate) {
            stage.integrate_bodies(first, stride);
        }
        if (step.color == wide_anchors) {
            stage.advance_anchors(first, stride, contact_rows);
        }
        if (step.color == wide_motion) {
            stage.publish_motion(first, stride);
        }
        return;
    }
    // The batches, and any color past those prepare used, are not rows of an exact color.
    const uint colors = min(atomic_load_explicit(&schedule[S_META + 1u], memory_order_relaxed), uint(NCOL));
    const uint first_batch = atomic_load_explicit(&schedule[S_META + 6u], memory_order_relaxed) == 0u
                                 ? uint(NCOL)
                                 : atomic_load_explicit(&schedule[S_META + 7u], memory_order_relaxed);
    if (step.color >= min(first_batch, colors)) {
        return;
    }
    const uint end = atomic_load_explicit(&schedule[S_CSTART + step.color + 1u], memory_order_relaxed);
    // The tail's rows may share bodies: one thread of the dispatch takes them in order.
    const bool tail = step.color == stage.tail_index();
    if (tail && first != 0u) {
        return;
    }
    for (uint slot = atomic_load_explicit(&schedule[S_CSTART + step.color], memory_order_relaxed) + (tail ? 0u : first);
         slot < end; slot += tail ? 1u : stride) {
        stage.solve_row(stage.slot_at(slot), sweep_mode(step.next), step.next >> sweep_iteration_shift);
    }
}

#else

// One threadgroup of solve_threads threads.
kernel void solve(const device float4* scene_f [[buffer(0)]],
                  const device uint* scene_u [[buffer(1)]],
                  device float4* poses [[buffer(2)]],
                  device float4* twists [[buffer(3)]],
                  device atomic_uint* counters [[buffer(4)]],
                  device atomic_uint* schedule [[buffer(7)]],
                  device float4* rows [[buffer(8)]],
                  device atomic_uint* warm [[buffer(9)]],
                  device float* art [[buffer(10)]],
                  device atomic_uint* stats [[buffer(11)]],
                  device float* joint_response [[buffer(12)]],
                  device float4* body_response [[buffer(17)]],
                  const device float4* responses [[buffer(18)]],
                  device float4* motion [[buffer(6)]],
                  device float4* body_scratch [[buffer(14)]],
                  device float4* pin_rows [[buffer(19)]],
                  constant StepParams& params [[buffer(15)]],
                  uint worker [[thread_index_in_threadgroup]],
                  uint3 batchGroup [[threadgroup_position_in_grid]],
                  constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    rows = batch_plane(rows, planeStrides[8], batchGroup.z);
    warm = batch_plane(warm, planeStrides[9], batchGroup.z);
    art = batch_plane(art, planeStrides[10], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    joint_response = batch_plane(joint_response, planeStrides[12], batchGroup.z);
    body_response = batch_plane(body_response, planeStrides[17], batchGroup.z);
    responses = batch_const_plane(responses, planeStrides[18], batchGroup.z);
    motion = batch_plane(motion, planeStrides[6], batchGroup.z);
    body_scratch = batch_plane(body_scratch, planeStrides[14], batchGroup.z);
    pin_rows = batch_plane(pin_rows, planeStrides[19], batchGroup.z);
#if BIG
    device float4* body_twist = body_scratch;
    device float4* link_impulse = body_scratch + NBP2;
#else
    threadgroup float4 body_twist[NBP2];
    threadgroup float4 link_impulse[NBP2];
#endif
    threadgroup float joint_rate[NDP];
    threadgroup uint2 shared_pair;
    threadgroup uint color_start[NCOL + 2u];
    threadgroup float reduction[solve_threads];
    threadgroup float2 momentum;
    threadgroup uint shared_bodies;
    threadgroup uint exact_colors;
    Solve stage{scene_f,       scene_u,
                poses,         twists,
                counters,      schedule,
                rows,          warm,
                stats,         joint_response,
                motion,        body_response,
                responses,     Articulations{scene_f, scene_u, art, params},
                params,        body_twist,
                link_impulse,  joint_rate,
                shared_pair,   color_start,
                reduction,     &momentum,
                shared_bodies, exact_colors,
                false};
    stage.pins = pin_rows;
#if WIDE == 0 && BIG == 0 && NEST == 0 && NPIN == 0 && PATCH == 1 \
    && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 2048 * 4 + NCOL * 4 <= 32768)
    // At cup's NB=287, ND=8, NCOL=64 the packer's conservative existing footprint
    // is 19,752 B. These arrays add 8,448 B => 28,200 B; validate compiled usage.
    threadgroup float unit_load_cache[2048];
    threadgroup uint torsion_color_mask[NCOL];
    stage.cached_unit_loads = unit_load_cache;
    stage.device_colors = torsion_color_mask;
#if (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 2048 * 4 + NCOL * 4 + NBP * 48 <= 32768)
    threadgroup atomic_uint shared_acc_cache[NBP * 12u];
    stage.tg_shared_acc = shared_acc_cache;
#if PINCH_BLOCKS && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 2048 * 4 + NCOL * 4 + NBP * 48 + 1828 * 4 <= 32768)
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#endif
#elif PINCH_BLOCKS && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 2048 * 4 + NCOL * 4 + 1828 * 4 <= 32768)
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#endif
#elif WIDE == 0 && BIG == 0 && NEST == 0 && NPIN == 0 \
    && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + NBP * 48 <= 32768)
    threadgroup atomic_uint shared_acc_cache[NBP * 12u];
    stage.tg_shared_acc = shared_acc_cache;
#if PINCH_BLOCKS && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + NBP * 48 + 1828 * 4 <= 32768)
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#endif
#elif PINCH_BLOCKS && BIG == 1 && (NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 1828 * 4 <= 32768)
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#elif PINCH_BLOCKS && BIG == 0 && (NBP2 * 32 + NDP * 4 + (NCOL + 2) * 4 + solve_threads * 4 + 64 + 1828 * 4 <= 32768)
    threadgroup float pinch_sram[1828];
    stage.pinch_sram = pinch_sram;
#endif
    stage.run(worker);
}

#endif
