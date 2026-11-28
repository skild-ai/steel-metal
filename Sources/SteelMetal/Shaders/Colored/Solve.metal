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
    if (PYRAMID == 1u) {
        return length(float2(y.v[0], y.v[1])) + abs(y.v[2]) + length(float2(y.v[3], y.v[4]));
    }
    return euclidean_norm(y);
}
// Projection onto the cone. For the pyramid: sum over the groups (t1, t2), (spin), (roll 1, roll 2)
// of w_g |y_g| <= load.
static inline void project_to_cone(thread Vector5& y, float3 w, float load) {
    if (PYRAMID == 0u) {
        const float n = cone_norm(y);
        if (n > load) {
            for (uint k = 0; k < 5u; k++) {
                y.v[k] *= load / n;
            }
        }
        return;
    }
    const float3 norms = float3(length(float2(y.v[0], y.v[1])), abs(y.v[2]), length(float2(y.v[3], y.v[4])));
    if (dot(w, norms) <= load) {
        return;
    }
    uint3 order = uint3(0u, 1u, 2u);
    for (uint a = 0; a < 2u; a++) {
        for (uint b = a + 1u; b < 3u; b++) {
            if (norms[order[b]] * w[order[a]] > norms[order[a]] * w[order[b]]) {
                const uint t = order[a];
                order[a] = order[b];
                order[b] = t;
            }
        }
    }
    float theta = 0, linear = 0, quadratic = 0;
    for (uint a = 0; a < 3u; a++) {
        const uint g = order[a];
        linear += w[g] * norms[g];
        quadratic += w[g] * w[g];
        theta = max(theta, (linear - load) / quadratic);
    }
    float total = 0;
    for (uint g = 0; g < 3u; g++) {
        const float scale = norms[g] > 0 ? max(norms[g] - theta * w[g], 0.0f) / norms[g] : 0.0f;
        if (g == 0u) {
            y.v[0] *= scale;
            y.v[1] *= scale;
        } else if (g == 1u) {
            y.v[2] *= scale;
        } else {
            y.v[3] *= scale;
            y.v[4] *= scale;
        }
        total += w[g] * norms[g] * scale;
    }
    if (total > load) {
        for (uint k = 0; k < 5u; k++) {
            y.v[k] *= load / total;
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
constant bool spectral_block = PYRAMID == 0u && F_CREEP == 0.0f;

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
        compliance.v[k] = (k >= 2u && active.v[k] && load > 0) ? F_CREEP / (mu.v[k] * mu.v[k] * load) : 0.0f;
        H.m[k * 5u + k] += compliance.v[k];
        gradient.v[k] += compliance.v[k] * lambda.v[k];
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
        if (PYRAMID == 1u) {
            // On the face, sum |y_g| <= load is sum |y_g|^2 / t_g <= load^2 at t_g = |y_g| / sum |y|;
            // alternating the weighted trust region with that t converges to the optimum.
            y = descend_on_pyramid(H, c, active, load, y0);
            for (uint it = 0; it < 8u; it++) {
                const float3 norms =
                    float3(length(float2(y.v[0], y.v[1])), abs(y.v[2]), length(float2(y.v[3], y.v[4])));
                const float total = norms.x + norms.y + norms.z;
                if (!(total > 0)) {
                    break;
                }
                const float3 rg = sqrt(norms / total);
                const Vector5 r = {{rg.x, rg.x, rg.y, rg.z, rg.z}};
                Vector5 cr = {};
                Matrix5 Hu = {};
                for (uint k = 0; k < 5u; k++) {
                    cr.v[k] = r.v[k] * c.v[k];
                    for (uint l = 0; l < 5u; l++) {
                        Hu.m[k * 5u + l] = r.v[k] * r.v[l] * H.m[k * 5u + l];
                    }
                }
                y = trust_region(Hu, cr, active, load, y, r, 0.0f).y;
                for (uint k = 0; k < 5u; k++) {
                    y.v[k] *= r.v[k];
                }
            }
        }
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
    bool unit_cache_active = false;
    uint region_cache_offset = 0;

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
    // Every `stride`-th unit from `first`: the unit's load is the sum of its members' normal impulses.
    void sum_unit_loads(uint first, uint stride, uint units) {
        for (uint unit = first; unit < units; unit += stride) {
            const uint first = atomic_load_explicit(&schedule[S_USTART + unit], memory_order_relaxed);
            const uint size = atomic_load_explicit(&schedule[S_USIZE + unit], memory_order_relaxed);
            float sum = 0;
            for (uint m = first; m < first + size; m++) {
                const uint o = m * ROWS;
                const uint group = as_type<uint>(rows[o + PO + 3u].x);
                if (group & patch_multi) {
                    if ((group & ~patch_multi) != m) continue;
                    float regional = 0;
                    for (uint j = m; j < first + size; j = as_type<uint>(rows[j * ROWS + PO + 3u].y)) {
                        regional += rows[j * ROWS + 6u].x + row_adhesive_pull(rows, j * ROWS);
                    }
                    if (region_cache_offset) cached_unit_loads[region_cache_offset + m] = regional;
                    else rows[o + PO + 2u].w = regional;
                } else if (rows[o + PO].w != 1.0f) {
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
        // In a batch (Prepare.metal, "Colors and batches"), for a body that carries several rows
        // of the batch: the body again, as the index of its accumulator, and one over that number
        // of rows. not_shared and 1 otherwise.
        uint share_a, share_b;
        float inverse_share_a, inverse_share_b;
        bool in_batch;
    };
    enum : uint { not_shared = 0xffffffffu };
    // The slot table keeps three records per scheduled row; the unit index carries flags: whether
    // the row is in a batch, and whether the third record (the shares) has to be read. Units stay
    // below batch_flag.
    enum : uint { batch_flag = 1u << 20, shares_a = 1u << 21, shares_b = 1u << 22, slot_stride = 3u };
    Slot slot_at(uint index) const {
        const uint o = MAXC * ROWS + slot_stride * index;
        const float4 left = rows[o], right = rows[o + 1u];
        const uint flags = uint(left.y);
        Slot slot{uint(left.x),
                  flags & (batch_flag - 1u),
                  int(left.z),
                  int(left.w),
                  uint(right.x),
                  uint(right.y),
                  int(right.z),
                  int(right.w),
                  not_shared,
                  not_shared,
                  1.0f,
                  1.0f,
                  (flags & batch_flag) != 0u};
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
                  false};
        if (shared_bodies == 0u) {
            return slot;
        }
        const uint color = min(atomic_load_explicit(&schedule[S_PCOL + row], memory_order_relaxed), NCOL - 1u);
        slot.in_batch = color >= exact_colors;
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
        for (uint k = 0; k < 3u; k++) {
            atomic_fetch_add_explicit(&schedule[S_SHACC + share * 12u + field + k], uint(steps[k]),
                                      memory_order_relaxed);
        }
    }
    float3 take(uint share, uint field, float quantum) {
        int3 steps;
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
        if (bodies().contact_conflict_body(slot.a) >= 0) {
            if (slot.share_a == not_shared) {
                body_twist[uint(slot.a) * 2u] = float4(ta.linear, 0);
                body_twist[uint(slot.a) * 2u + 1u] = float4(ta.angular, 0);
            } else {
                accumulate(slot.share_a, 0u, (ta.linear - start_a.linear) * slot.inverse_share_a, velocity_quantum);
                accumulate(slot.share_a, 3u, (ta.angular - start_a.angular) * slot.inverse_share_a, velocity_quantum);
            }
        }
        if (bodies().contact_conflict_body(slot.b) >= 0) {
            if (slot.share_b == not_shared) {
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
            body_twist[body * 2u] += float4(take(body, 0u, velocity_quantum), 0);
            body_twist[body * 2u + 1u] += float4(take(body, 3u, velocity_quantum), 0);
            if (bodies().kind(int(body)) == body_link) {
                const float2 quanta = impulse_quanta(int(body));
                link_impulse[body * 2u] += float4(take(body, 6u, quanta.x), 0);
                link_impulse[body * 2u + 1u] += float4(take(body, 9u, quanta.y), 0);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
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
        if (EXTRA == 1u) {
            f.fra = rows[o + PO].xyz;
            f.frb = rows[o + PO + 1u].xyz;
        }

        if (inert) {
        } else if (mode == apply_warm_start) {
            apply(ta, tb, s, f, row, response_normal, lambda.x);
            apply(ta, tb, s, f, row, response_tangent1, lambda.y);
            apply(ta, tb, s, f, row, response_tangent2, lambda.z);
            float3 fra = ra, frb = rb;
            if (EXTRA == 1u) {
                fra = rows[o + PO].xyz;
                frb = rows[o + PO + 1u].xyz;
            }
            const float3 fn = n * lambda.x, ft = t1 * lambda.y + t2 * lambda.z;
            add_link_impulse(link_a, share_a, -fn - ft, -cross(ra, fn) - cross(fra, ft));
            add_link_impulse(link_b, share_b, fn + ft, cross(rb, fn) + cross(frb, ft));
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
            float3 fra = ra, frb = rb;
            float limit = r2.w * (normal + pull);
            float2 bias = float2(0);
            float role = 1.0f;
            bool multi_patch = false;
            float pooled = normal + pull;
            if (EXTRA == 1u) {
                const float4 po0 = rows[o + PO];
                const float4 po1 = rows[o + PO + 1u];
                role = po0.w;
                multi_patch = PATCH == 1u && (as_type<uint>(po1.w) & patch_multi) != 0u;
                if (PATCH == 1u && role != 1.0f && !slot.in_batch) {
                    if (multi_patch) add_patch_load(unit, row, dn);
                    else add_unit_load(unit, dn);
                }
                fra = po0.xyz;
                frb = po1.xyz;
                if (PATCH == 1u && role == 2.0f) {
                    pooled = multi_patch ? patch_load(unit, row) : unit_load(unit);
                    limit = r2.w * pooled;
                    const float3 e = rows[o + PO + 2u].xyz;
                    bias = velocity_pass ? float2(0) : F_ANCHOR_BETA * float2(dot(t1, e), dot(t2, e)) / params.dt;
                }
            }
            // Friction starts at iteration FSTART.
            const bool friction_on = iteration >= FSTART;
            if (!friction_on) {
                lambda.y = 0;
                lambda.z = 0;
            }
            const bool elliptic = ANG_ART == 1u && ANG == 1u && is_articulated(a, b)
                                  && (rows[o + row_angular].x > 0 || rows[o + row_angular].y > 0);
            if (FMODE > 0u && friction_on) {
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
            } else if (role != 0.0f && friction_on) {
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
            if (elliptic && friction_on) {
                // Articulated torsional and rolling friction: after the sliding pair, Steel's
                // block over sliding, spin and rolling together.
                // The block's response: the upper triangle, row by row, in four records.
                const float4 h0 = rows[o + EO], h1 = rows[o + EO + 1u], h2 = rows[o + EO + 2u], h3 = rows[o + EO + 3u];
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
                const float4 angular = rows[o + row_angular + 2u];
                const Vector5 g = {{dot(t1, vt), dot(t2, vt), dot(n, wr), dot(t1, wr), dot(t2, wr)}};
                const Vector5 mu5 = {
                    {r2.w, r2.w, rows[o + row_angular].x, rows[o + row_angular].y, rows[o + row_angular].y}};
                const Vector5 old = {{lambda.y, lambda.z, angular.x, angular.y, angular.z}};
                float multiplier = angular.w;
                Spectrum5 spectrum;
                if (spectral_block && pooled > 0) {
                    // Five eigenvalues, then the eigenvectors, in eight records after the response.
                    float packed[32];
                    for (uint q = 0; q < 8u; q++) {
                        const float4 record = rows[o + EO + 4u + q];
                        packed[q * 4u] = record.x;
                        packed[q * 4u + 1u] = record.y;
                        packed[q * 4u + 2u] = record.z;
                        packed[q * 4u + 3u] = record.w;
                    }
                    for (uint k = 0; k < 5u; k++) {
                        spectrum.values[k] = packed[k];
                    }
                    for (uint k = 0; k < 25u; k++) {
                        spectrum.vectors[k] = packed[5u + k];
                    }
                }
                const Vector5 solved = solve_angular_block(H, spectrum, g, mu5, old, pooled, params.relaxation, multiplier);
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
            }
            rows[o + 6u] = lambda;
            if (ANG == 1u) {
                // Spin within mu_t N and rolling within a disk of mu_r N. Under friction patches
                // only the region's first anchor carries them, with the pooled load.
                const float4 g = rows[o + row_angular];
                // Delayed friction holds spin and rolling back with the tangents, as the serial
                // and CPU solves do; articulated torsion is not delayed.
                const bool angular_on = friction_on &&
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
        for (uint d = 0; d < info.w; d++)
            joint_rate[info.z + d] += dq[d];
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
                if (mode == apply_warm_start || iteration < FSTART) {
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
                joint_rate[info.z + k] += art[yo + k] * dn;
                p1 += art[jo + NDA + k] * joint_rate[info.z + k];
                p2 += art[jo + 2u * NDA + k] * joint_rate[info.z + k];
            }
            const float v1 = simd_sum(p1), v2 = simd_sum(p2);
            float solved_normal = normal;
            float2 lt;
#if DENSE_CONE
            if (iteration >= FSTART) {
                // Dense articulated contacts use ordinary bisection for both bisection modes.
                const float4 g0 = float4(links.load3(o + DCONE), 0.0f);
                const float4 g1 = float4(links.load3(o + DCONE + 3u), 0.0f);
                const float3 solved = contact_block(
                    contact_cone_dense_bisection, jv + g0.x * dn, float2(v1, v2), g0, g1,
                    -art[o + 4u], art[o + 3u],
                    float3(normal + pull, lambda.yz));
                solved_normal = solved.x - pull;
                lt = solved.yz;
            } else {
                lt = float2(0.0f);
            }
#else
            const float limit = iteration < FSTART ? 0.0f : art[o + 3u] * (normal + pull);
            const float kd = art[o + 6u] * art[o + 8u] - art[o + 7u] * art[o + 7u];
            lt = friction_pair_solve(art[o + 8u] / kd, -art[o + 7u] / kd, art[o + 6u] / kd, v1, v2,
                                     lambda.y, lambda.z, limit, params.relaxation);
#endif
            const float d1 = lt.x - lambda.y, d2 = lt.y - lambda.z;
            for (uint k = lane; k < info.w; k += 32u) {
#if DENSE_CONE
                joint_rate[info.z + k] += art[yo + k] * (solved_normal - normal);
#endif
                joint_rate[info.z + k] += art[yo + NDA + k] * d1 + art[yo + 2u * NDA + k] * d2;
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
            joint_rate[info.z + k] += joint_response[d * NDA + k] * impulse;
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
    float bounded_drive_impulse(uint d, float q, float rate, float old, float4 drive, float inverse) const {
        const float dt = params.dt;
        const float ca = dt * (dt * drive.y + drive.z);
        const float x = 1.f / (1.f + ca * inverse);
        const float bias = x * dt * drive.z * links.art[A_TGTV + d]
                         + drive.y * x * dt * (links.art[A_TGT + d] - q);
        const float bound = drive.w > 0.f ? dt * drive.w : 1.e20f;
        return clamp(old * (1.f - x) - x * ca * rate + bias, -bound, bound);
    }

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
            && links.dof_drives_as_row(d) && (drive.y > 0 || drive.z > 0);
        // Drives as rows: Steel's drive row, cold-started each step, with no relaxation.
        if (driven && !(velocity_pass && params.active_velocity_drives == 0u)) {
            const float q = art[A_Q + links.link_coordinate(link) + r];
            const float advanced = velocity_pass ? dt * art[A_SNAP + NB * 8u + d] : 0.0f;
            const float old = art[A_DRV + d];
            const float impulse = bounded_drive_impulse(d, q + advanced, joint_rate[d], old, drive, inverse_inertia);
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
            const float q = art[A_Q + links.link_coordinate(link) + r];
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
                const float k = (total < 0 || iteration == FSTART) ? 0.0f : momentum[0].x + 1.0f;
                momentum[0] = float2(k, k > 1.0f ? (k - 1.0f) / (k + 2.0f) : 0.0f);
            }
        } else if (worker == 0u) {
            momentum[0] = float2(0);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = momentum[0].y;
        const uint first_batch = exact_colors;
        for (uint color = 0; color < NCOL && color < colors; color++) {
            for (uint slot = color_start[color] + worker; slot < color_start[color + 1u]; slot += solve_threads) {
                const uint row = row_in_order(slot);
                extrapolate_row(unit_of_row(row), row, beta, iteration == 0u);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (color >= first_batch) {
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
        const bool solve_joints = phase != phase_contacts && (!NEWTON_INTEGRATION || mode == solve_rows);
        for (uint a = worker; solve_joints && a < NA; a += solve_threads) {
            solve_joint_rows(a, false, true);
        }
        // The loads a sweep's contact rows read. A solve the host sequences sums them in a
        // dispatch of their own (solve_wide).
        if (PATCH == 1u && mode == solve_rows && phase != phase_joints && WIDE == 0u) {
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum_unit_loads(worker, solve_threads, shared_pair.x);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!NEWTON_INTEGRATION || mode == solve_rows) dense_phase(worker, solve_rows, iteration, phase);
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
            body_twist[uint(a) * 2u] += float4(linear_a, 0);
            body_twist[uint(a) * 2u + 1u] += float4(angular_a, 0);
        }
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
    // The colors from `first` on, one after another with a barrier between them.
    void sweep_colors(uint worker, uint mode, uint first, uint color_count, uint iteration, uint phase) {
        const uint colors = phase == phase_joints ? 0u : color_count;
        const uint first_batch = exact_colors;
        const uint limit = colors;
        for (uint color = first; color < NCOL && color < limit; color++) {
            const uint begin = color_start[color], end = color_start[color + 1u];
            if (BIG == 0u && WIDE == 0u && TORS == 0u
                && color > first && color < first_batch && begin == end) continue;
            for (uint slot = begin + worker; slot < end; slot += solve_threads) {
                solve_row(slot_at(slot), mode, iteration);
            }
            // Exact colors exchange twists/link impulses and cached unit loads through
            // TG memory. Torsion can read/rewrite another row's device impulses: fence
            // both sides of every color containing any torsion-enabled unit. Batches
            // retain the device fence for their atomic accumulators and fold_shared.
            bool needs_device = true;
            if (unit_cache_active && color < first_batch) {
                needs_device = device_colors[color] != 0u
                    || (color + 1u < min(colors, uint(NCOL)) && device_colors[color + 1u] != 0u);
            }
            if (needs_device) threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (color >= first_batch) {
                fold_shared(worker);
            }
        }
    }
#if HAS_MESH_SDF
    // Refine the normal impulses of a free body against its fixed supports
    // after the sweep has applied the other bodies' loads. Each active row is
    // a real unilateral contact; its lever arm enters the full spatial response.
    // The small diagonal regularizer resolves nearly dependent contact normals.
    // The normal load sets the radii of the sliding, spin and rolling disks.
    // Project onto their intersection. A contact couple divided by the lever
    // arm has force units, so the squared displacement has consistent units.
    void project_contact_friction(thread float3& force, thread float3& couple,
                                  float3 friction, float radius) const {
        const float3 magnitude(length(force.yz), abs(couple.x) / radius, length(couple.yz) / radius);
        const float3 slope(friction.x, friction.y / radius, friction.z / radius);
        float load = max(0.f, force.x);
        bool3 constrained = magnitude > slope * load;
        // The derivative is affine between disk breakpoints. Each disk can
        // become inactive once as the common load grows.
        for (uint i = 0; i < 4u; ++i) {
            const float3 active = select(float3(0.f), slope, constrained);
            load = max(0.f, (force.x + dot(magnitude, active)) / (1.f + dot(active, active)));
            const bool3 next = magnitude > slope * load;
            if (all(next == constrained)) break;
            constrained = next;
        }
        force.x = load;
        if (magnitude.x > 0.f) force.yz *= min(1.f, friction.x * load / magnitude.x);
        couple.x = clamp(couple.x, -friction.y * load, friction.y * load);
        if (magnitude.z > 0.f) couple.yz *= min(1.f, slope.z * load / magnitude.z);
    }

    // Map a change in the row's normal, tangent and angular impulses to the
    // moving body's velocity. Normal and friction anchors may be distinct.
    Twist fitted_wrench_response(Side body, float sign, uint o, float3 arm, float3 frictionArm,
                                 float3 force, float3 couple) const {
        const float3 n = sign * rows[o].xyz, t1 = sign * rows[o + 1u].xyz, t2 = sign * rows[o + 2u].xyz;
        const float3 normal = force.x * n, tangent = force.y * t1 + force.z * t2;
        return answer(body, 0, normal + tangent,
                      cross(arm, normal) + cross(frictionArm, tangent) + couple.x * n + couple.y * t1 + couple.z * t2);
    }

    // The twelve twist columns are positive and negative translation and rotation.
    // Column 12 scales geometric recovery, column 13 is the right hand side.
    // Slack variables start as the basis. Bland's tie break handles coincident faces.
    float compatible_repair_fraction(thread float (&tableau)[34][14],
                                     thread uint* basis,
                                     thread uint* variables,
                                     uint count) const {
        const uint limit = count, objective = count + 1u;
        tableau[limit][12] = 1.f;
        tableau[limit][13] = 1.f;
        basis[limit] = 13u + limit;
        tableau[objective][12] = -1.f;

        for (uint iteration = 0; iteration < 96u; ++iteration) {
            uint entering = 13u;
            for (uint k = 0; k < 13u; ++k)
                if (tableau[objective][k] < -1.e-6f && (entering == 13u || variables[k] < variables[entering]))
                    entering = k;
            if (entering == 13u)
                return clamp(tableau[objective][13], 0.f, 1.f);
            uint leaving = objective;
            float bound = FLT_MAX;
            for (uint i = 0; i <= limit; ++i) {
                if (tableau[i][entering] <= 2.e-6f)
                    continue;
                const float candidate = max(0.f, tableau[i][13]) / tableau[i][entering];
                if (candidate < bound - 1.e-7f
                    || (abs(candidate - bound) <= 1.e-7f && (leaving == objective || basis[i] < basis[leaving]))) {
                    leaving = i;
                    bound = candidate;
                }
            }
            if (leaving == objective)
                return 0.f;
            const float pivot = tableau[leaving][entering];
            for (uint k = 0; k < 14u; ++k)
                tableau[leaving][k] /= pivot;
            tableau[leaving][entering] = 1.f / pivot;
            for (uint i = 0; i <= objective; ++i) {
                if (i == leaving)
                    continue;
                const float factor = tableau[i][entering];
                for (uint k = 0; k < 14u; ++k)
                    if (k != entering)
                        tableau[i][k] -= factor * tableau[leaving][k];
                tableau[i][entering] = -factor * tableau[leaving][entering];
            }
            uint old = variables[entering];
            variables[entering] = basis[leaving];
            basis[leaving] = old;
        }
        return 0.f;
    }

    // Compute the largest fraction of the requested position repair that one
    // relative rigid twist can provide. A positive gap keeps its ordinary
    // approach allowance, and an overlapping witness can never close faster.
    // Force, friction, impacts and geometric separations are left intact.
    void compatible_position_repair(uint worker) {
        if (COMPL || ADHESION)
            return;
        for (uint unit = worker; unit < shared_pair.x; unit += solve_threads) {
            const uint start = load(&schedule[S_USTART + unit]), rowCount = load(&schedule[S_USIZE + unit]);
            if (rowCount < 3u || rowCount > 32u)
                continue;
            const uint ids = load(&schedule[S_UKEY + unit]);
            const int a = int(ids & 65535u) - 1, b = int(ids >> 16) - 1;
            const Bodies table = bodies();
            const bool onA = !table.is_fixed(a);
            if (!table.is_fixed(onA ? b : a) || table.kind(onA ? a : b) != body_free)
                continue;
            uint rowOffsets[32], count = 0;
            float maxRecovery = 0.f, radius = 0.f;
            bool sampled = false;
            float3 average = 0.f, centroid = 0.f;
            for (uint j = 0; j < rowCount; ++j) {
                const uint o = (start + j) * ROWS;
                if (rows[o].w <= 0.f || rows[o + 1].w == inert_bias || rows[o + 6].w >= 1.e29f)
                    continue;
                sampled |= (load(&schedule[S_ENCLOSED + start + j]) & mesh_contact_sampled) != 0u;
                const float3 n = rows[o].xyz;
                average += n;
                centroid += rows[o + (onA ? 3u : 4u)].xyz;
                maxRecovery = max(maxRecovery, -rows[o + 1].w);
                rowOffsets[count++] = o;
            }
            if (!sampled || count < 3u || maxRecovery < 1.e-7f)
                continue;
            centroid /= float(count);
            bool opposed = false;
            for (uint i = 0; i < count; ++i) {
                const uint o = rowOffsets[i];
                opposed |= dot(rows[o].xyz, average) <= 0.f;
                radius = max(radius, length(rows[o + (onA ? 3u : 4u)].xyz - centroid));
            }
            if (!opposed)
                continue;
            float tableau[34][14] = {};
            uint basis[33], variables[13];
            for (uint k = 0; k < 13; ++k)
                variables[k] = k;
            for (uint i = 0; i < count; ++i) {
                const uint o = rowOffsets[i];
                const float3 n = rows[o].xyz;
                const float3 moment = cross(rows[o + (onA ? 3u : 4u)].xyz - centroid, n) / max(radius, 1.e-6f);
                const float bias = rows[o + 1].w / maxRecovery;
                for (uint k = 0; k < 3u; ++k) {
                    tableau[i][k] = -n[k];
                    tableau[i][3u + k] = -moment[k];
                    tableau[i][6u + k] = n[k];
                    tableau[i][9u + k] = moment[k];
                }
                tableau[i][12] = max(0.f, -bias);
                tableau[i][13] = max(0.f, bias);
                basis[i] = 13u + i;
            }
            float fraction = compatible_repair_fraction(tableau, basis, variables, count);
            // Nearly parallel constraints can lose rank during pivoting. Check
            // the actual twist against the original rows before using the
            // objective value as a feasible separation rate.
            float primal[13] = {};
            for (uint i = 0; i <= count; ++i)
                if (basis[i] < 13u) primal[basis[i]] = tableau[i][13];
            const float3 translation(primal[0] - primal[6], primal[1] - primal[7], primal[2] - primal[8]);
            const float3 rotation(primal[3] - primal[9], primal[4] - primal[10], primal[5] - primal[11]);
            for (uint i = 0; i < count && fraction > 0.f; ++i) {
                const uint o = rowOffsets[i];
                const float3 lever = (rows[o + (onA ? 3u : 4u)].xyz - centroid) / max(radius, 1.e-6f);
                const float achieved = dot(rows[o].xyz, translation + cross(rotation, lever));
                const float bias = rows[o + 1u].w / maxRecovery;
                if (!isfinite(achieved) || achieved + max(0.f, bias) < -1.e-5f)
                    fraction = 0.f;
                else if (bias < 0.f)
                    fraction = min(fraction, max(0.f, achieved / -bias));
            }
            for (uint i = 0; i < count; ++i) {
                const uint o = rowOffsets[i];
                if (rows[o + 1u].w < 0.f)
                    rows[o + 1u].w *= fraction;
            }
        }
    }

    // Row drives start cold. Their impulses are absent from the free velocity
    // used to assess contact history. Predict their work on the contact wrench
    // using the same bounded drive law and coupled articulation response.
    float fitted_drive_work(uint4 info, thread const float* generalized) const {
        float rate[NDA + 1u];
        for (uint i = 0; i < info.w; ++i) rate[i] = joint_rate[info.z + i];
        float work = 0.f;
        for (uint i = 0; i < info.w; ++i) {
            const uint d = info.z + i;
            const float4 drive = links.dof_drive(d);
            if (!links.dof_drives_as_row(d) || (drive.y <= 0.f && drive.z <= 0.f)) continue;
            const uint link = uint(links.dof_limit(d).w);
            const uint coord = links.link_coordinate(link) + d - links.link_dof(link);
            const float inverse = max(links.art[A_HINV + d], 1.e-12f);
            const float impulse = bounded_drive_impulse(d, links.art[A_Q + coord], rate[i], 0.f, drive, inverse);
            for (uint j = 0; j < info.w; ++j) {
                const float change = joint_response[d * NDA + j] * impulse;
                rate[j] += change;
                work += generalized[j] * change;
            }
        }
        return work;
    }

    // A change of supporting features can leave only one side of a balanced
    // fitted contact in the history table. Test the surviving wrench against
    // the free body's kinetic energy before applying it. Other contacts can
    // still load the fit, and moving supports can supply work.
    void condition_fitted_history(uint worker) {
        if (params.warm_scale == 0.f || PATCH || TORS || FMODE || COMPL || ADHESION)
            return;
        const Bodies table = bodies();
        const uint units = shared_pair.x;
        for (uint body = worker; body < NB; body += solve_threads) {
            const uint start = load(&schedule[S_ENCLOSED_FIRST + body]);
            const uint end = min(units, load(&schedule[S_ENCLOSED_END + body]));
            const int tree = supported_tree(body, units);
            const bool cluster = tree >= 0 || tree == fixedSupports;
            if (!cluster && start >= end)
                continue;
            const uint4 info = tree >= 0 ? links.articulation(uint(tree)) : uint4(0);
            float generalized[3u * NDA + 1u] = {};
            float3 force = 0.f, torque = 0.f, externalForce = 0.f, externalTorque = 0.f;
            float targetWork = 0.f;
            for (uint unit = 0; unit < units; ++unit) {
                const uint pair = load(&schedule[S_UKEY + unit]);
                const int a = int(pair & 65535u) - 1, b = int(pair >> 16u) - 1;
                const bool onB = b == int(body);
                if (!onB && a != int(body))
                    continue;
                const int other = onB ? a : b;
                const Twist surface = twist(other);
                const uint first = load(&schedule[S_USTART + unit]);
                const uint last = first + load(&schedule[S_USIZE + unit]);
                for (uint i = first; i < last; ++i) {
                    const uint o = i * ROWS;
                    if (rows[o].w <= 0.f || rows[o + 1u].w == inert_bias)
                        continue;
                    const float3 lambda = rows[o + 6u].xyz;
                    const float sign = onB ? 1.f : -1.f;
                    const float3 n = sign * rows[o].xyz, t1 = sign * rows[o + 1u].xyz, t2 = sign * rows[o + 2u].xyz;
                    const float3 push = lambda.x * n, slide = lambda.y * t1 + lambda.z * t2;
                    const float3 arm = rows[o + (onB ? 4u : 3u)].xyz;
                    const float3 lever = EXTRA ? rows[o + PO + (onB ? 1u : 0u)].xyz : arm;
                    const float3 moment = cross(arm, push) + cross(lever, slide);
                    if ((cluster || (table.is_fixed(other) && (load(&schedule[S_ENCLOSED + i]) & mesh_contact_support)))
                        && rows[o + 6u].w < 1.e29f) {
                        const float3 armOther = rows[o + (onB ? 3u : 4u)].xyz;
                        const float3 leverOther = EXTRA ? rows[o + PO + (onB ? 0u : 1u)].xyz : armOther;
                        if (cluster && !table.is_fixed(other)) {
                            const uint link = uint(table.link(other));
                            const float3 com = poses[P_BODY + 2u * uint(other)].xyz;
                            links.add_point_jacobian(link, com + armOther, -1.f, push, float3(0), float3(0), info.z,
                                                     generalized);
                            links.add_point_jacobian(link, com + leverOther, -1.f, slide, float3(0), float3(0), info.z,
                                                     generalized);
                        }
                        force += push + slide;
                        torque += moment;
                        targetWork += dot(surface.linear, push + slide)
                                    + dot(surface.angular, cross(armOther, push) + cross(leverOther, slide))
                                    - lambda.x * rows[o + 1u].w;
                    } else {
                        externalForce += push + slide;
                        externalTorque += moment;
                    }
                }
            }
            const Side moving = side(int(body), -1, not_shared, 1.f);
            const Twist initial = twist(int(body));
            const Twist external = answer(moving, 0u, externalForce, externalTorque);
            const Twist delta = answer(moving, 0u, force, torque);
            float linear = dot(force, initial.linear + external.linear)
                               + dot(torque, initial.angular + external.angular) - targetWork;
            float quadratic = dot(force, delta.linear) + dot(torque, delta.angular);
            // The opposite impulse also changes the mobile tree's kinetic energy.
            for (uint i = 0; i < info.w; ++i)
                for (uint j = 0; j < info.w; ++j)
                    quadratic += generalized[i] * joint_response[(info.z + i) * NDA + j] * generalized[j];
            if (info.w > 0u) linear += fitted_drive_work(info, generalized);
            if (linear + .5f * quadratic <= 0.f) continue;
            const float scale = quadratic > 0.f ? clamp(-linear / quadratic, 0.f, 1.f) : 0.f;
            for (uint unit = cluster ? 0u : start; unit < (cluster ? units : end); ++unit) {
                const uint pair = load(&schedule[S_UKEY + unit]);
                const int a = int(pair & 65535u) - 1, b = int(pair >> 16u) - 1;
                if (a != int(body) && b != int(body)) continue;
                const int other = a == int(body) ? b : a;
                if (!cluster && !table.is_fixed(other)) continue;
                const uint first = load(&schedule[S_USTART + unit]);
                const uint last = first + load(&schedule[S_USIZE + unit]);
                for (uint i = first; i < last; ++i) {
                    const uint o = i * ROWS;
                    if ((cluster || (load(&schedule[S_ENCLOSED + i]) & mesh_contact_support)) && rows[o + 6u].w < 1.e29f)
                        rows[o + 6u].xyz *= scale;
                }
            }
        }
    }

    // Each eligible contact belongs to exactly one free body against a fixed
    // peer. Link those contacts in their existing order using one record in
    // each prepared row. The active factorization stays local to this worker.
    struct FixedSupportLink {
        uint previous, next;
        float sign, bias;
    };

    struct FixedSupportRows {
        device float4* rows;
        uint first, last;

        device FixedSupportLink& link(uint row) const {
            return *reinterpret_cast<device FixedSupportLink*>(rows + row * ROWS + ROWS - 1u);
        }
        float3 normal(uint row) const { return link(row).sign * rows[row * ROWS].xyz; }
        float3 moment(uint row) const {
            const uint arm = link(row).sign > 0.f ? 4u : 3u;
            return cross(rows[row * ROWS + arm].xyz, normal(row));
        }
        void append(uint row, float sign, float bias) {
            link(row) = {last, UINT_MAX, sign, bias};
            if (last == UINT_MAX) first = row;
            else link(last).next = row;
            last = row;
        }
    };

    void solve_enclosed_contacts(uint worker, uint units) {
        const Bodies table = bodies();
        for (uint body = worker; body < NB; body += solve_threads) {
            const uint firstUnit = load(&schedule[S_ENCLOSED_FIRST + body]);
            const uint endUnit = min(units, load(&schedule[S_ENCLOSED_END + body]));
            if (firstUnit >= endUnit) continue;
            FixedSupportRows patch = {rows, UINT_MAX, UINT_MAX};
            bool curved = false, planar = true, enclosed = false;
            float3 firstNormal = 0.f;
            const Twist initial = twist(int(body));
            const Side movingSide = side(int(body), -1, not_shared, 1.f);
            for (uint u = firstUnit; u < endUnit; ++u) {
                const uint ids = load(&schedule[S_UKEY + u]);
                int a = int(ids & 65535u) - 1, b = int(ids >> 16) - 1;
                bool A = a == int(body);
                if (!A && b != int(body))
                    continue;
                if (!table.is_fixed(A ? b : a))
                    continue;
                const Twist other = twist(A ? b : a);
                const uint first = load(&schedule[S_USTART + u]), nr = load(&schedule[S_USIZE + u]);
                for (uint i = first; i < first + nr; ++i) {
                    const uint o = i * ROWS;
                    const uint support = load(&schedule[S_ENCLOSED + i]) & mesh_contact_support;
                    if (rows[o].w <= 0 || rows[o + 1].w == inert_bias || !support)
                        continue;
                    // Leave compliant, adhesive and restituting rows to their own constitutive laws.
                    if ((COMPL && rows[o + CO].x > 0) || rows[o + 6u].w >= 1.e29f)
                        continue;
#if ADHESION
                    if (row_adhesive_pull(rows, o) > 0)
                        continue;
#endif
                    const float sign = A ? -1.f : 1.f;
                    const float3 normal = rows[o].xyz * sign;
                    if (patch.first == UINT_MAX) firstNormal = normal;
                    enclosed |= (support & mesh_contact_enclosed) != 0u;
                    planar &= (support & mesh_contact_planar) != 0u
                              && dot(normal, firstNormal) >= 1.f - 8.f * FLT_EPSILON;
                    curved |= dot(normal, firstNormal) < .55f;
                    const float3 arm = rows[o + (A ? 3u : 4u)].xyz, otherArm = rows[o + (A ? 4u : 3u)].xyz;
                    const float bias = dot(normal, initial.linear - other.linear - cross(other.angular, otherArm))
                                       + dot(cross(arm, normal), initial.angular) + rows[o + 1u].w;
                    patch.append(i, sign, bias);
                }
            }
            if (patch.first == patch.last || (!planar && !(enclosed && curved)))
                continue;
            Twist warmResponse = {float3(0), float3(0)};
            for (uint j = patch.first; j != UINT_MAX; j = patch.link(j).next) {
                float lambda = rows[j * ROWS + 6u].x;
                const Twist resp = answer(movingSide, 0, patch.normal(j), patch.moment(j));
                warmResponse.linear += lambda * resp.linear;
                warmResponse.angular += lambda * resp.angular;
            }
            for (uint j = patch.first; j != UINT_MAX; j = patch.link(j).next)
                patch.link(j).bias -= dot(patch.normal(j), warmResponse.linear) + dot(patch.moment(j), warmResponse.angular);
            constexpr uint maxActive = 12;
            uint active[maxActive];
            float impulse[maxActive];
            Twist responses[maxActive];
            uint activeCount = 0, factored = 0;
            float factor[maxActive * maxActive];
            Twist correction = {float3(0), float3(0)};
            bool converged = false;
            for (uint outer = 0; outer < 28; ++outer) {
                // For nearly parallel rows, angular support is determined by small
                // differences in point velocity. A coarse residual leaves a finite
                // torque on a resting body even when its COM has stopped falling.
                float violation = 0.f;
                uint entering = UINT_MAX;
                for (uint j = patch.first; j != UINT_MAX; j = patch.link(j).next) {
                    float residual = patch.link(j).bias + dot(patch.normal(j), correction.linear) + dot(patch.moment(j), correction.angular);
                    const bool flat = (load(&schedule[S_ENCLOSED + j]) & mesh_contact_planar) != 0u;
                    const float tolerance = flat ? 1.e-7f : 1.e-4f;
                    if (residual >= -tolerance || residual >= violation)
                        continue;
                    bool present = false;
                    for (uint i = 0; i < activeCount; ++i)
                        present |= (active[i] == j);
                    if (!present) {
                        violation = residual;
                        entering = j;
                    }
                }
                if (entering == UINT_MAX) {
                    converged = true;
                    break;
                }
                if (activeCount == maxActive) break;
                active[activeCount] = entering;
                impulse[activeCount] = 0;
                responses[activeCount++] = answer(movingSide, 0, patch.normal(entering), patch.moment(entering));
                for (uint inner = 0; inner < maxActive; ++inner) {
                    // Extending the active set leaves its leading Cholesky factor intact.
                    for (uint i = factored; i < activeCount; ++i) {
                        uint row = active[i];
                        for (uint j = 0; j <= i; ++j) {
                            float h = dot(patch.normal(row), responses[j].linear) + dot(patch.moment(row), responses[j].angular);
                            if (i == j) {
                                const bool flat = (load(&schedule[S_ENCLOSED + row]) & mesh_contact_planar) != 0u;
                                h *= flat ? 1.00001f : 1.005f;
                            }
                            for (uint l = 0; l < j; ++l)
                                h -= factor[i * maxActive + l] * factor[j * maxActive + l];
                            factor[i * maxActive + j] = i == j ? sqrt(max(h, 1.e-12f)) : h / factor[j * maxActive + j];
                        }
                    }
                    factored = activeCount;
                    float x[maxActive];
                    for (uint i = 0; i < activeCount; ++i) {
                        float h = -patch.link(active[i]).bias;
                        for (uint j = 0; j < i; ++j)
                            h -= factor[i * maxActive + j] * x[j];
                        x[i] = h / factor[i * maxActive + i];
                    }
                    uint leaving = activeCount;
                    float alpha = 1.f;
                    for (int i = int(activeCount) - 1; i >= 0; --i) {
                        float h = x[i];
                        for (uint j = i + 1; j < activeCount; ++j)
                            h -= factor[j * maxActive + i] * x[j];
                        x[i] = h / factor[i * maxActive + i];
                        if (x[i] < 0) {
                            float step = impulse[i] / (impulse[i] - x[i]);
                            if (step <= alpha) {
                                leaving = i;
                                alpha = step;
                            }
                        }
                    }
                    for (uint i = 0; i < activeCount; ++i)
                        impulse[i] = max(0.f, mix(impulse[i], x[i], alpha));
                    if (leaving == activeCount)
                        break;
                    --activeCount;
                    factored = leaving;
                    active[leaving] = active[activeCount];
                    impulse[leaving] = impulse[activeCount];
                    responses[leaving] = responses[activeCount];
                }
                correction = {float3(0), float3(0)};
                for (uint i = 0; i < activeCount; ++i) {
                    correction.linear += impulse[i] * responses[i].linear;
                    correction.angular += impulse[i] * responses[i].angular;
                }
            }
            if (!converged || !all(isfinite(correction.linear)) || !all(isfinite(correction.angular)))
                continue;
            float work = 0;
            for (uint i = 0; i < activeCount; ++i) {
                uint j = active[i];
                work += impulse[i]
                        * (patch.link(j).bias + .5f * (dot(patch.normal(j), correction.linear) + dot(patch.moment(j), correction.angular)));
            }
            if (work > 1e-8f)
                continue;
            Twist v = {initial.linear - warmResponse.linear + correction.linear,
                       initial.angular - warmResponse.angular + correction.angular};
            for (uint j = patch.first; j != UINT_MAX; j = patch.link(j).next)
                rows[j * ROWS + 6u].x = 0;
            for (uint i = 0; i < activeCount; ++i)
                rows[active[i] * ROWS + 6u].x += impulse[i];
            // The active normal set can move load onto another flank. Redistribute
            // friction over the supporting witnesses to match the target spatial
            // wrench in the body's kinetic metric. Publish the same increments
            // to the body velocities and the rows used for warm starts.
            Twist excess = {float3(0), float3(0)};
            for (uint pass = 0; pass <= 8u; ++pass) {
                float largestChange = 0;
                const bool reverse = (pass & 1u) != 0u;
                for (uint j = reverse ? patch.last : patch.first; j != UINT_MAX;
                     j = reverse ? patch.link(j).previous : patch.link(j).next) {
                    const uint o = j * ROWS;
                    const bool onB = patch.link(j).sign > 0.f;
                    const float sign = onB ? 1.f : -1.f;
                    const float3 n = patch.normal(j), t1 = sign * rows[o + 1u].xyz, t2 = sign * rows[o + 2u].xyz;
                    const float3 arm = rows[o + (onB ? 4u : 3u)].xyz;
                    const float3 frictionArm = EXTRA ? rows[o + PO + (onB ? 1u : 0u)].xyz : arm;
                    const float radius = max(1.e-4f, length(frictionArm));
                    const float3 previousForce = rows[o + 6u].xyz;
                    const float3 previousCouple = ANG ? rows[o + row_angular + 2u].xyz : float3(0);
                    float3 force = previousForce, couple = previousCouple;
                    float3 friction(rows[o + 2u].w, 0, 0);
                    if (ANG) friction.yz = rows[o + row_angular].xy;
                    const float residual = patch.link(j).bias + dot(n, correction.linear) + dot(patch.moment(j), correction.angular);
                    if (previousForce.x <= 0.f && residual > 1.e-4f) {
                        // An unloaded witness separating at the solved velocity cannot supply friction.
                        force = float3(0);
                        couple = float3(0);
                    } else {
                        if (pass > 0u) {
                            const float3 atNormal = excess.linear + cross(excess.angular, arm);
                            const float3 atTangent = excess.linear + cross(excess.angular, frictionArm);
                            // The trace bounds the largest eigenvalue of the local
                            // impulse-to-velocity response for a projected gradient step.
                            const float normalResponse = 1.f / max(rows[o].w, 1.e-10f);
                            const float4 inverseTangent = rows[o + 5u];
                            const float tangentTrace = (inverseTangent.x + inverseTangent.z)
                                / max(inverseTangent.x * inverseTangent.z - inverseTangent.y * inverseTangent.y, 1.e-15f);
                            float angularTrace = 0.f;
                            if (ANG) {
                                const float4 inverseRoll = rows[o + row_angular + 1u];
                                if (friction.y > 0.f) angularTrace += 1.f / max(rows[o + row_angular].z, 1.e-10f);
                                if (friction.z > 0.f) angularTrace += (inverseRoll.x + inverseRoll.z)
                                    / max(inverseRoll.x * inverseRoll.z - inverseRoll.y * inverseRoll.y, 1.e-15f);
                            }
                            const float step = 1.f / max(1.e-10f, normalResponse + tangentTrace + radius * radius * angularTrace);
                            force -= step * float3(dot(n, atNormal), dot(t1, atTangent), dot(t2, atTangent));
                            couple -= step * radius * radius
                                      * float3(dot(n, excess.angular), dot(t1, excess.angular), dot(t2, excess.angular));
                        }
                        project_contact_friction(force, couple, friction, radius);
                    }
                    const float3 deltaForce = force - previousForce, deltaCouple = couple - previousCouple;
                    if (all(deltaForce == 0.f) && all(deltaCouple == 0.f)) continue;
                    const Twist delta = fitted_wrench_response(movingSide, sign, o, arm, frictionArm, deltaForce, deltaCouple);
                    rows[o + 6u].xyz = force;
                    if (ANG) rows[o + row_angular + 2u].xyz = couple;
                    excess.linear += delta.linear;
                    excess.angular += delta.angular;
                    largestChange = max(largestChange, length(delta.linear) + radius * length(delta.angular));
                }
                if (largestChange < 1.e-6f) break;
            }
            v.linear += excess.linear;
            v.angular += excess.angular;
            body_twist[2u * body] = float4(v.linear, 0);
            body_twist[2u * body + 1u] = float4(v.angular, 0);
        }
    }

#endif

#if HAS_MESH_SDF
    // Identify the articulation whose generalized velocity this group updates.
    // Groups that span several trees run after the disjoint-tree pass.
    enum : int { noSupportTree = -1, multipleSupportTrees = -2, fixedSupports = -3 };
    int supported_tree(uint body, uint units) const {
        const Bodies table = bodies();
        if (table.kind(int(body)) != body_free || table.is_fixed(int(body))) return noSupportTree;
        int tree = noSupportTree;
        bool hasField = false;
        for (uint unit = 0; unit < units; ++unit) {
            const uint key = load(&schedule[S_UKEY + unit]);
            const int a = int(key & 65535u) - 1, b = int(key >> 16u) - 1;
            if (a != int(body) && b != int(body))
                continue;
            if (!hasField) {
                const uint first = load(&schedule[S_USTART + unit]);
                const uint end = first + load(&schedule[S_USIZE + unit]);
                for (uint row = first; row < end && !hasField; ++row)
                    hasField = (load(&schedule[S_ENCLOSED + row]) & mesh_contact_sampled) != 0u;
            }
            const int peer = a == int(body) ? b : a;
            if (table.is_fixed(peer))
                continue;
            if (table.kind(peer) != body_link)
                return noSupportTree;
            const int neighbor = table.articulation(peer);
            if (tree == noSupportTree)
                tree = neighbor;
            else if (tree != neighbor)
                tree = multipleSupportTrees;
        }
        return !hasField ? noSupportTree : (tree == noSupportTree ? fixedSupports : tree);
    }

    struct SupportRow {
        float3 normal, moment;
        Twist response;
        float jacobian[NDA + 1u], jointResponse[NDA + 1u];
        float biasVelocity, lower, compliance;
        uint offset, firstDof, dofs, unit;
    };

    float support_mobility(thread const SupportRow& a, thread const SupportRow& b) const {
        float value = dot(a.normal, b.response.linear) + dot(a.moment, b.response.angular);
        if (a.firstDof == b.firstDof) {
            for (uint k = 0; k < min(a.dofs, b.dofs); ++k)
                value += a.jacobian[k] * b.jointResponse[k];
        }
        return value;
    }

    // Minimum normal impulse compatible with the friction impulses retained by
    // the current sweep. The following sweep can release or redistribute friction.
    float supported_minimum_load(uint offset) const {
        const float mu = rows[offset + 2u].w;
        float minimum = mu > 0.f ? length(rows[offset + 6u].yz) / mu : 0.f;
        if (ANG) {
            const float2 angularMu = rows[offset + row_angular].xy;
            const float3 couple = rows[offset + row_angular + 2u].xyz;
            if (angularMu.x > 0.f) minimum = max(minimum, abs(couple.x) / angularMu.x);
            if (angularMu.y > 0.f) minimum = max(minimum, length(couple.yz) / angularMu.y);
        }
        return minimum;
    }

    enum : uint { supportRowLimit = 64u, supportRankLimit = 18u };

    // Active-set solve of the normal complementarity equations. Only the
    // active principal minor is factored. Products with the full Delassus
    // matrix go through the free twist and the generalized joint rates.
    bool solve_support_impulses(thread const SupportRow* contact, uint count, thread float* delta) const {
        float gradient[supportRowLimit], factor[supportRankLimit * supportRankLimit], step[supportRankLimit];
        uint active[supportRankLimit], rank = 0;
        bool live[supportRowLimit] = {}, refactor = false;
        for (uint i = 0; i < count; ++i) delta[i] = contact[i].lower;
        for (uint pass = 0; pass < 3u * count + 1u; ++pass) {
            Twist velocity = {float3(0), float3(0)};
            float jointVelocity[ND + 1u] = {};
            for (uint i = 0; i < count; ++i) {
                if (delta[i] == 0.f) continue;
                velocity.linear += delta[i] * contact[i].response.linear;
                velocity.angular += delta[i] * contact[i].response.angular;
                for (uint k = 0; k < contact[i].dofs; ++k) jointVelocity[contact[i].firstDof + k] += delta[i] * contact[i].jointResponse[k];
            }
            for (uint i = 0; i < count; ++i) {
                float value = contact[i].biasVelocity + dot(contact[i].normal, velocity.linear)
                            + dot(contact[i].moment, velocity.angular) + contact[i].compliance * delta[i];
                for (uint k = 0; k < contact[i].dofs; ++k) value += contact[i].jacobian[k] * jointVelocity[contact[i].firstDof + k];
                gradient[i] = value;
            }
            if (!refactor) {
                uint add = count;
                float worst = -1.e-5f;
                for (uint i = 0; i < count; ++i) {
                    if (!live[i] && gradient[i] < worst) { worst = gradient[i]; add = i; }
                }
                if (add == count) return true;
                if (rank == supportRankLimit) return false;
                active[rank++] = add;
                live[add] = true;
            }
            for (uint i = 0; i < rank; ++i) {
                for (uint j = 0; j <= i; ++j) {
                    float entry = support_mobility(contact[active[i]], contact[active[j]]);
                    if (i == j) entry += contact[active[i]].compliance;
                    for (uint k = 0; k < j; ++k)
                        entry -= factor[i * supportRankLimit + k] * factor[j * supportRankLimit + k];
                    if (i == j && !(entry > 0.f)) return false;
                    factor[i * supportRankLimit + j] = i == j ? sqrt(entry) : entry / factor[j * supportRankLimit + j];
                }
                float value = -gradient[active[i]];
                for (uint j = 0; j < i; ++j) value -= factor[i * supportRankLimit + j] * step[j];
                step[i] = value / factor[i * supportRankLimit + i];
            }
            for (uint k = rank; k > 0; --k) {
                const uint i = k - 1u;
                float value = step[i];
                for (uint j = i + 1; j < rank; ++j) value -= factor[j * supportRankLimit + i] * step[j];
                step[i] = value / factor[i * supportRankLimit + i];
            }
            float alpha = 1.f;
            uint drop = rank;
            for (uint i = 0; i < rank; ++i) {
                if (step[i] >= 0.f) continue;
                const uint j = active[i];
                const float fraction = (contact[j].lower - delta[j]) / step[i];
                if (fraction < alpha) { alpha = max(fraction, 0.f); drop = i; }
            }
            for (uint i = 0; i < rank; ++i) delta[active[i]] += alpha * step[i];
            refactor = drop != rank;
            if (refactor) {
                const uint j = active[drop];
                delta[j] = contact[j].lower;
                live[j] = false;
                active[drop] = active[--rank];
            }
        }
        return false;
    }

    // Each supported contact belongs to one free body. Walk its existing
    // solver rows directly, including rows beyond the on-chip working set.
    struct SupportScan {
        uint unit, row, end;
        bool onA;
        int peer;
    };

    bool next_support_row(uint body, uint units, Side moving, Twist initial, thread SupportScan& scan,
                          thread SupportRow& c, thread bool& valid) const {
        const Bodies table = bodies();
        while (true) {
            while (scan.row == scan.end) {
                if (scan.unit >= units) return false;
                const uint unit = scan.unit++;
                const uint key = load(&schedule[S_UKEY + unit]);
                const int a = int(key & 65535u) - 1, b = int(key >> 16u) - 1;
                if (a != int(body) && b != int(body)) continue;
                scan.onA = a == int(body);
                scan.peer = scan.onA ? b : a;
                scan.row = load(&schedule[S_USTART + unit]);
                scan.end = scan.row + load(&schedule[S_USIZE + unit]);
            }
            const uint o = scan.row++ * ROWS;
            if (rows[o].w <= 0.f || rows[o + 1u].w == inert_bias) continue;
            if (rows[o + 6u].w >= 1.e29f || rows[o + 5u].w <= 0.f ||
                (PATCH && rows[o + PO].w != 1.f && (any(rows[o + 6u].yz != 0.f)
                    || (ANG && any(rows[o + row_angular + 2u].xyz != 0.f))))) {
                valid = false;
                return false;
            }
            const bool onA = scan.onA;
            const int peer = scan.peer;
            const Twist neighbor = twist(peer);
            c.offset = o;
            c.unit = scan.unit - 1u;
            c.normal = rows[o].xyz * (onA ? -1.f : 1.f);
            const float3 arm = rows[o + (onA ? 3u : 4u)].xyz, peerArm = rows[o + (onA ? 4u : 3u)].xyz;
            c.moment = cross(arm, c.normal);
            c.response = answer(moving, 0, c.normal, c.moment);
            const float3 relative = initial.linear + cross(initial.angular, arm)
                                  - neighbor.linear - cross(neighbor.angular, peerArm);
            const float weight = rows[o + 5u].w;
            c.compliance = (1.f - weight) / (weight * rows[o].w);
            const float normalImpulse = rows[o + 6u].x;
            c.biasVelocity = dot(c.normal, relative) + rows[o + 1u].w + c.compliance * normalImpulse;

            c.lower = min(0.f, supported_minimum_load(o) - normalImpulse);
            const uint4 info = table.is_fixed(peer) ? uint4(0) : links.articulation(uint(table.articulation(peer)));
            c.firstDof = info.z;
            c.dofs = info.w;
            float jacobian[3u * NDA + 1u] = {};
            if (!table.is_fixed(peer)) {
                const float3 point = poses[P_BODY + 2u * uint(peer)].xyz + peerArm;
                links.add_point_jacobian(uint(table.link(peer)), point, -1.f, c.normal, float3(0), float3(0), info.z, jacobian);
            }
            for (uint j = 0; j < info.w; ++j) {
                c.jacobian[j] = jacobian[j];
                c.jointResponse[j] = 0.f;
                for (uint k = 0; k < info.w; ++k)
                    c.jointResponse[j] += joint_response[(info.z + k) * NDA + j] * jacobian[k];
            }
            c.compliance += max(F_CFM, 1.e-6f * support_mobility(c, c));

            return true;
        }
    }

    float supported_delta(thread const SupportRow& row, thread const SupportRow* working,
                          thread const float* impulse, uint active) const {
        for (uint i = 0; i < active; ++i)
            if (working[i].offset == row.offset) return row.lower + impulse[i];
        return row.lower;
    }

    // In a large manifold the lower bounds act on every row. Only rows
    // carrying additional pressure need to occupy the active set.
    void solve_streamed_support(uint body, int tree, uint units, uint count, Side moving, Twist initial,
                                bool passive, thread SupportRow* working, thread float* impulse) {
        Twist lower = {float3(0), float3(0)};
        float lowerRate[ND + 1u] = {};
        SupportScan scan = {};
        SupportRow row = {};
        bool valid = true;
        while (next_support_row(body, units, moving, initial, scan, row, valid)) {
            lower.linear += row.lower * row.response.linear;
            lower.angular += row.lower * row.response.angular;
            for (uint k = 0; k < row.dofs; ++k) lowerRate[row.firstDof + k] += row.lower * row.jointResponse[k];
        }

        uint active = 0;
        Twist change;
        for (uint pass = 0;; ++pass) {
            change = lower;
            float rate[ND + 1u];
            for (uint k = 0; k < ND; ++k) rate[k] = lowerRate[k];
            for (uint i = 0; i < active; ++i) {
                const thread SupportRow& r = working[i];
                change.linear += impulse[i] * r.response.linear;
                change.angular += impulse[i] * r.response.angular;
                for (uint k = 0; k < r.dofs; ++k) rate[r.firstDof + k] += impulse[i] * r.jointResponse[k];
            }
            scan = {};
            float worst = -1.e-5f;
            SupportRow entering;
            while (next_support_row(body, units, moving, initial, scan, row, valid)) {
                float gradient = row.biasVelocity + row.compliance * row.lower +
                    dot(row.normal, change.linear) + dot(row.moment, change.angular);
                for (uint k = 0; k < row.dofs; ++k) gradient += row.jacobian[k] * rate[row.firstDof + k];
                if (gradient >= worst) continue;
                bool present = false;
                for (uint i = 0; i < active; ++i) present |= working[i].offset == row.offset;
                if (!present) { worst = gradient; entering = row; }
            }
            if (worst == -1.e-5f) break;
            if (pass >= 3u * count || active >= supportRowLimit) return;
            entering.biasVelocity += entering.compliance * entering.lower +
                dot(entering.normal, lower.linear) + dot(entering.moment, lower.angular);
            for (uint k = 0; k < entering.dofs; ++k)
                entering.biasVelocity += entering.jacobian[k] * lowerRate[entering.firstDof + k];
            entering.lower = 0.f;
            working[active++] = entering;
            if (!solve_support_impulses(working, active, impulse)) return;
            uint kept = 0;
            for (uint i = 0; i < active; ++i) {
                if (impulse[i] <= 0.f) continue;
                working[kept] = working[i];
                impulse[kept++] = impulse[i];
            }
            active = kept;
        }
        // Use the same dissipative line search as the on-chip solve.
        float fraction = 1.f;
        if (tree == fixedSupports && !passive) {
            scan = {};
            float linear = 0.f, quadratic = 0.f;
            while (next_support_row(body, units, moving, initial, scan, row, valid)) {
                const float delta = supported_delta(row, working, impulse, active);
                const uint o = row.offset;
                const float compliance = (1.f - rows[o + 5u].w) / (rows[o + 5u].w * rows[o].w);
                linear += delta * (row.biasVelocity - rows[o + 1u].w - compliance * rows[o + 6u].x);
                quadratic += delta * (dot(row.normal, change.linear) + dot(row.moment, change.angular));
            }
            if (linear + .5f * quadratic > 0.f) fraction = quadratic > 0.f ? clamp(-linear / quadratic, 0.f, 1.f) : 0.f;
        }
        scan = {};
        while (next_support_row(body, units, moving, initial, scan, row, valid)) {
            const float delta = fraction * supported_delta(row, working, impulse, active);
            rows[row.offset + 6u].x += delta;
            if (PATCH && rows[row.offset + PO].w != 1.f) add_patch_load(row.unit, row.offset / ROWS, delta);
            for (uint k = 0; k < row.dofs; ++k) joint_rate[row.firstDof + k] += delta * row.jointResponse[k];
        }
        if (tree >= 0) update_link_twists(uint(tree));
        if (tree == multipleSupportTrees) {
            const Bodies table = bodies();
            for (uint t = 0; t < NA; ++t) {
                for (uint unit = 0; unit < units; ++unit) {
                    const uint key = load(&schedule[S_UKEY + unit]);
                    const int a = int(key & 65535u) - 1, b = int(key >> 16u) - 1;
                    const int peer = a == int(body) ? b : (b == int(body) ? a : -1);
                    if (!table.is_fixed(peer) && table.articulation(peer) == int(t)) {
                        update_link_twists(t);
                        break;
                    }
                }
            }
        }
        body_twist[2u * body] = float4(initial.linear + fraction * change.linear, 0);
        body_twist[2u * body + 1u] = float4(initial.angular + fraction * change.angular, 0);
    }

    void solve_supported_body(uint body, int tree, uint units) {
        const Side moving = side(int(body), -1, not_shared, 1.f);
        const Twist initial = twist(int(body));
        SupportRow contact[supportRowLimit], row = {};
        uint count = 0;
        float worst = 0.f, loadedSeparationSpeed = 0.f;
        bool passiveNormals = tree == fixedSupports, valid = true;
        SupportScan scan = {};
        while (next_support_row(body, units, moving, initial, scan, row, valid)) {
            const uint o = row.offset;
            worst = min(worst, row.biasVelocity);
            passiveNormals &= rows[o + 1u].w >= 0.f && rows[o + 2u].w == 0.f
                             && (!ANG || all(rows[o + row_angular].xy == 0.f));
            if (row.lower < 0.f) loadedSeparationSpeed = max(loadedSeparationSpeed, row.biasVelocity);
            if (count < supportRowLimit) contact[count] = row;
            ++count;
        }
        if (!valid) return;
        // An impulse on a separating contact violates complementarity even
        // when none of the other contacts is closing.
        if (passiveNormals) worst = min(worst, -loadedSeparationSpeed);
        if (count < 2u || worst >= -1.e-5f)
            return;
        float delta[supportRowLimit];
        if (count > supportRowLimit) {
            solve_streamed_support(body, tree, units, count, moving, initial, passiveNormals, contact, delta);
            return;
        }
        if (!solve_support_impulses(contact, count, delta))
            return;
        // Stationary supports can redistribute load without adding kinetic
        // energy. Evaluate the work of the whole impulse increment before
        // applying it, including moments about the free body's center.
        // A frictionless unilateral solution with nonnegative velocity bias b
        // has total work -lambda dot b - 1/2 lambda dot W lambda <= 0.
        // Releasing an excessive impulse from the preceding row sweep may
        // increase energy relative to that intermediate iterate.
        if (tree == fixedSupports && !passiveNormals) {
            Twist change = {float3(0), float3(0)};
            float linear = 0.f;
            for (uint i = 0; i < count; ++i) {
                const float impulse = delta[i];
                const thread SupportRow& c = contact[i];
                const uint o = c.offset;
                const float compliance = (1.f - rows[o + 5u].w) / (rows[o + 5u].w * rows[o].w);
                linear += impulse * (c.biasVelocity - rows[o + 1u].w - compliance * rows[o + 6u].x);
                change.linear += impulse * c.response.linear;
                change.angular += impulse * c.response.angular;
            }
            float quadratic = 0.f;
            for (uint i = 0; i < count; ++i)
                quadratic +=
                    delta[i] * (dot(contact[i].normal, change.linear) + dot(contact[i].moment, change.angular));
            if (linear + 0.5f * quadratic > 0.f) {
                const float fraction = quadratic > 0.f ? clamp(-linear / quadratic, 0.f, 1.f) : 0.f;
                for (uint i = 0; i < count; ++i)
                    delta[i] *= fraction;
            }
        }
        Twist velocity = initial;
        for (uint i = 0; i < count; ++i) {
            const float impulse = delta[i];
            rows[contact[i].offset + 6u].x += impulse;
            if (PATCH && rows[contact[i].offset + PO].w != 1.f)
                add_patch_load(contact[i].unit, contact[i].offset / ROWS, impulse);
            velocity.linear += impulse * contact[i].response.linear;
            velocity.angular += impulse * contact[i].response.angular;
            for (uint k = 0; k < contact[i].dofs; ++k)
                joint_rate[contact[i].firstDof + k] += impulse * contact[i].jointResponse[k];
        }
        if (tree >= 0) {
            update_link_twists(uint(tree));
        } else if (tree == multipleSupportTrees) {
            for (uint t = 0; t < NA; ++t) {
                const uint firstDof = links.articulation(t).z;
                for (uint i = 0; i < count; ++i) {
                    if (contact[i].dofs && contact[i].firstDof == firstDof) {
                        update_link_twists(t);
                        break;
                    }
                }
            }
        }
        body_twist[2u * body] = float4(velocity.linear, 0);
        body_twist[2u * body + 1u] = float4(velocity.angular, 0);
    }
#endif
    void finish_sweep(uint worker, uint mode, uint phase) {
        const bool solve_limits = phase != phase_contacts && (!NEWTON_INTEGRATION || mode == solve_rows);
        for (uint a = worker; a < NA; a += solve_threads) {
            propagate_contact_impulses(a);
            if (solve_limits) {
                solve_joint_rows(a, true, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HAS_MESH_SDF
        if (!PATCH && !TORS && !FMODE && mode == solve_rows && phase != phase_joints && !velocity_pass)
            solve_enclosed_contacts(worker, shared_pair.x);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool rigidSupportPass = phase != phase_joints && !velocity_pass && !TORS && !FMODE && !COMPL && !ADHESION;
        if (rigidSupportPass) {
            // Distribute the normal load after applying contact history, before
            // point friction uses it. An off-centre first row on a rigid support
            // can otherwise take the whole load and generate a spurious torque.
            for (uint body = worker; body < NB; body += solve_threads)
                if (supported_tree(body, shared_pair.x) == fixedSupports)
                    solve_supported_body(body, fixedSupports, shared_pair.x);
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        }
        if (rigidSupportPass && mode == solve_rows) {
            // Separate articulations have independent generalized velocities.
            // Bodies supported by the same articulation update it in sequence.
            for (uint tree = worker; tree < NA; tree += solve_threads) {
                for (uint body = 0; body < NB; ++body) {
                    if (supported_tree(body, shared_pair.x) == int(tree))
                        solve_supported_body(body, tree, shared_pair.x);
                }
            }
            if (NA > 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                if (worker == 0u) {
                    for (uint body = 0; body < NB; ++body) {
                        if (supported_tree(body, shared_pair.x) == multipleSupportTrees)
                            solve_supported_body(body, multipleSupportTrees, shared_pair.x);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
#endif
        if (!NEWTON_INTEGRATION || solve_limits)
            limit_free_body_velocities(worker);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    void sweep(uint worker, uint mode, uint color_count, uint iteration, uint phase) {
        start_sweep(worker, mode, iteration, phase);
        sweep_colors(worker, mode, 0u, color_count, iteration, phase);
        finish_sweep(worker, mode, phase);
    }

    // Free-body velocity limits: a per-axis box on the linear and angular velocity, pushed back
    // through the body's response, with no state.
    void limit_free_body_velocities(uint worker) {
        if (!(VLIM_FREE || NEWTON_INTEGRATION) || !params.free_speed_limits) {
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
                float3 v = body_twist[b * 2u].xyz;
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
                body_twist[b * 2u] = float4(v, 0);
            }
            if (limit.z > 0) {
                float3 w = body_twist[b * 2u + 1u].xyz;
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
            const Twist velocity = free_body_velocity(b, twists, poses, table, params, links.art);
            body_twist[b * 2u] = float4(velocity.linear, 0);
            body_twist[b * 2u + 1u] = float4(velocity.angular, 0);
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
            rows[o] = float4(float(slot.row), float(flags), float(slot.a), float(slot.b));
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
        for (uint i = worker; i < ND; i += solve_threads) {
            joint_rate[i] = art[A_QDH + i];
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
            for (uint k = 0; k < 12u; k++) {
                atomic_store_explicit(&schedule[S_SHACC + body * 12u + k], 0u, memory_order_relaxed);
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
#if HAS_MESH_SDF
        compatible_position_repair(worker);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        condition_fitted_history(worker);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#endif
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
    void claim_warm_slots(uint first, uint stride, uint contact_rows) {
#if RUN_TO_RUN
        // Open-addressed tables reserve from the canonical row stream, including
        // collisions between different keys and duplicate anchor identities.
        if (first != 0u) return;
        stride = 1u;
#endif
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
        const uint base = (1u - params.parity) * WH;
        for (uint i = first; i < contact_rows + dense; i += stride) {
            if (!writes_history(i, contact_rows)) {
                continue;
            }
            const uint h = atomic_load_explicit(&schedule[S_WSLOT + i], memory_order_relaxed);
            if (h >= WH || atomic_load_explicit(&schedule[S_WWIN + h], memory_order_relaxed) != i + 1u) {
                continue;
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
        const float dt = params.dt;
        for (uint b = first; b < NB; b += stride) {
            if (table.kind(int(b)) != body_free) {
                continue;
            }
            float3 v = body_twist[b * 2u].xyz, w = body_twist[b * 2u + 1u].xyz;
            const uint flags = table.flags(int(b));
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
        const float dt = params.dt;
        for (uint i = worker; i < ND; i += solve_threads) {
#if PRESCRIBED_JOINTS
            if ((table.flags(links.link_body(uint(links.dof_limit(i).w))) & 1u) != 0u) continue;
#endif
            art[A_QD + i] = joint_rate[i];
            if (VELITERS > 0u) {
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
                if (type == JT_BALL) {
                    const float4 q =
                        advance_rotation(float4(art[qs], art[qs + 1u], art[qs + 2u], art[qs + 3u]),
                                         float3(joint_rate[d], joint_rate[d + 1u], joint_rate[d + 2u]), dt);
                    art[qs] = q.x;
                    art[qs + 1u] = q.y;
                    art[qs + 2u] = q.z;
                    art[qs + 3u] = q.w;
                }
                if (type == JT_FREE || type == JT_DISTANCE) {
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
            const float half_gap = SHARED == 1u ? 0.5f * lambda.w : 0.0f;
            const float3 surface_a = rotate_inverse(qa, rows[o + 3u].xyz - half_gap * n);
            const float3 surface_b = rotate_inverse(qb, rows[o + 4u].xyz + half_gap * n);
            float3 stored_impulse = rotate_inverse(qa, friction);
            if ((carry_only || skipped) && origin.z != MAXC) {
                const uint previous = patch_record(params.parity, origin.z);
                stored_impulse = as_type<float3>(uint3(
                    values_buffer[previous + 8u],
                    values_buffer[previous + 9u],
                    values_buffer[previous + 10u]));
            }
            const float3 values[6] = {local, rotate_inverse(qa, carried.xyz), stored_impulse, rotate_inverse(qa, n),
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
        const bool detect = params.detection_slack < 0 || params.substep + 1u == params.substeps
                            || load(&counters[3]) != 0u;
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
        sweep(worker, apply_warm_start, colors, 0u, phase_all);
        if (CTI == 1u) {
            // Every contact iteration first, then the joint rows.
            for (uint it = 0; it < params.iterations; it++) {
                if (NEST == 1u) {
                    momentum_step(worker, colors, it);
                }
                sweep(worker, solve_rows, colors, it, phase_contacts);
            }
            for (uint it = 0; it < params.iterations; it++) {
                sweep(worker, solve_rows, colors, it, phase_joints);
            }
        } else {
            for (uint it = 0; it < params.iterations; it++) {
                if (NEST == 1u) {
                    momentum_step(worker, colors, it);
                }
                sweep(worker, solve_rows, colors, it, phase_all);
            }
        }
        if (VELITERS > 0u) {
            enter_velocity_pass(worker, units);
            velocity_pass = true;
            for (uint it = 0; it < VELITERS; it++) {
                sweep(worker, solve_rows, colors, params.iterations + it, phase_all);
            }
            velocity_pass = false;
        }
        finish(worker, units);
    }


    // After the last sweep: the warm-start tables, integration, and what the next substep and
    // the host read.
    void finish(uint worker, uint units) {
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
    for (uint slot = atomic_load_explicit(&schedule[S_CSTART + step.color], memory_order_relaxed) + first; slot < end;
         slot += stride) {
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
#endif
    stage.run(worker);
}

#endif
