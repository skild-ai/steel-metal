// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Steel's update of a friction pair on its 2 x 2 block [a c; c d], with residuals r and the disk
// radius mu N: the sticking step, else the minimizer constrained to the disk (a trust region in
// the scaled eigenbasis, not a radial clip, so an anisotropic pair keeps maximum dissipation),
// relaxed by omega and projected back onto the disk.
static inline float2 friction_pair_solve(
    float a0, float c0, float d0, float r0, float r1, float old0, float old1, float radius, float omega) {
    if (radius <= 0) {
        return float2(0);
    }
    const float scale = max(max(a0, d0), 1e-20f);
    const float a = a0 / scale, c = c0 / scale, d = d0 / scale;
    const float largest = 0.5f * (a + d + sqrt((a - d) * (a - d) + 4.0f * c * c));
    const float smallest = largest > 0 ? max((a * d - c * c) / largest, 0.0f) : 0.0f;
    float vx = c, vy = largest - a;
    if (a >= d) {
        vx = largest - d;
        vy = c;
    }
    const float vn = sqrt(vx * vx + vy * vy);
    if (vn > 0) {
        vx /= vn;
        vy /= vn;
    } else {
        vx = 1.0f;
        vy = 0;
    }
    const float r0r = (vx * r0 + vy * r1) / scale;
    const float r1r = (-vy * r0 + vx * r1) / scale;
    float2 result = float2(old0, old1);
    bool sticking = false;
    if (largest > 0 && (smallest > 0 || r1r == 0)) {
        const float dx = r0r / largest;
        const float dy = smallest > 0 ? r1r / smallest : 0.0f;
        result = float2(old0 - (vx * dx - vy * dy), old1 - (vy * dx + vx * dy));
        sticking = length(result) <= radius;
    }
    if (!sticking) {
        const float old_norm = length(float2(old0, old1)), residual_norm = length(float2(r0, r1));
        if (old_norm > 0 && old_norm <= radius && radius - old_norm <= 2e-7f * radius && r0 * old0 + r1 * old1 <= 0
            && abs(r0 * old1 - r1 * old0) <= 2e-7f * old_norm * residual_norm) {
            return float2(old0, old1);
        }
        const float ox = vx * old0 + vy * old1, oy = -vy * old0 + vx * old1;
        const float b0 = largest * ox - r0r, b1 = smallest * oy - r1r;
        float x = 0, y = 0;
        float hi = sqrt(b0 * b0 + b1 * b1) / radius;
        if (hi > 0) {
            float lo = max(max(hi - largest, abs(b1) / radius - smallest), 0.0f);
            float alpha = lo;
            bool done = false;
            for (uint it = 0; it < 8u; it++) {
                const float i0 = 1.0f / (largest + alpha);
                const float i1 = smallest + alpha > 0 ? 1.0f / (smallest + alpha) : 0.0f;
                const float tx = ox - (r0r + alpha * ox) * i0, ty = oy - (r1r + alpha * oy) * i1;
                const float norm = sqrt(tx * tx + ty * ty);
                if (abs(norm - radius) <= 2e-7f * radius || (alpha == 0 && norm <= radius)) {
                    x = tx;
                    y = ty;
                    done = true;
                    break;
                }
                if (norm > radius) {
                    lo = alpha;
                } else {
                    hi = alpha;
                }
                const float slope = tx * tx * i0 + ty * ty * i1;
                float candidate = alpha;
                if (slope > 0) {
                    candidate = alpha + (norm / radius - 1.0f) * norm * norm / slope;
                }
                alpha = (candidate > lo && candidate < hi) ? candidate : 0.5f * (lo + hi);
            }
            if (!done) {
                for (uint it = 0; it < 24u; it++) {
                    alpha = 0.5f * (lo + hi);
                    if (length(float2(b0 / (largest + alpha), b1 / (smallest + alpha))) > radius) {
                        lo = alpha;
                    } else {
                        hi = alpha;
                    }
                }
                x = b0 / (largest + hi);
                y = b1 / (smallest + hi);
            }
        }
        result = float2(old0 + vx * (x - ox) - vy * (y - oy), old1 + vy * (x - ox) + vx * (y - oy));
    }
    const float2 relaxed = float2(old0, old1) + omega * (result - float2(old0, old1));
    const float m = length(relaxed);
    return m > radius ? relaxed * (radius / m) : relaxed;
}

// The coupled contact solves of Steel's other friction modes. u holds the live (normal, t1, t2)
// velocities and G the 3 x 3 Delassus block, as g0 = (nn, nt1, nt2) and g1 = (t1t1, t1t2, t2t2).
static inline float2 tangent_step(float2 ut, float4 g1) {
    const float det = g1.x * g1.z - g1.y * g1.y;
    if (abs(det) <= 1e-20f) {
        return float2(0);
    }
    return float2(-ut.x * g1.z + ut.y * g1.y, ut.x * g1.y - ut.y * g1.x) / det;
}
static inline float2 clip_to_cone(float2 t, float limit) {
    const float m = length(t);
    if (m > limit && m > 1e-20f) {
        return t * (limit / m);
    }
    return t;
}
static inline float2 bisection_tangent(float normal, float2 ut, float2 gnt, float4 g1, float mu, float3 lambda) {
    return clip_to_cone(lambda.yz + tangent_step(ut + gnt * (normal - lambda.x), g1), mu * normal);
}

// A singular block (a link with fewer than two tangential mobilities) keeps the normal impulse and
// solves the tangent pair on its disk. Rounding leaves a locked tangent a tiny response, so the
// singularity test is relative to the tangent trace.
static inline float3 fixed_normal_pair(float2 ut0, float4 g1, float mu, float3 lambda) {
    return float3(lambda.x, friction_pair_solve(g1.x, g1.y, g1.z, ut0.x, ut0.y, lambda.y, lambda.z,
                                                max(mu * lambda.x, 0.0f), 1.0f));
}
// Internal mode for articulated dense rows. Their bisection retains the old
// tangent impulse when the tangential inverse is singular, then clips it.
static constant uint contact_cone_dense_bisection = 4u;
static inline float3
contact_block(uint mode, float un, float2 ut0, float4 g0, float4 g1, float target0, float mu, float3 lambda) {
    const float gnn = g0.x;
    const float2 gnt = g0.yz;
    const float trace = g1.x + g1.z;
    if (mode != contact_cone_dense_bisection && g1.x * g1.z - g1.y * g1.y <= 1e-6f * trace * trace) {
        return fixed_normal_pair(ut0, g1, mu, lambda);
    }
    if (gnn < 1e-20f) {
        return lambda;
    }
    const float2 lt = lambda.yz;
    float target = target0;
    if (mode == 2u) {
        target += mu * length(ut0);
    }
    if (mode == 3u) {
        // Coulomb by Newton's method on the cone multiplier.
        const float un_free = un - (gnn * lambda.x + dot(gnt, lt));
        const float2 ut_free =
            ut0 - float2(gnt.x * lambda.x + g1.x * lt.x + g1.y * lt.y, gnt.y * lambda.x + g1.y * lt.x + g1.z * lt.y);
        if (un_free >= target) {
            return float3(0);
        }
        const float bN = un_free - target;
        const float A00 = g1.x - gnt.x * gnt.x / gnn, A01 = g1.y - gnt.x * gnt.y / gnn,
                    A11 = g1.z - gnt.y * gnt.y / gnn;
        if (A00 * A11 - A01 * A01 <= 1e-6f * trace * trace) {
            return fixed_normal_pair(ut0, g1, mu, lambda);
        }
        const float2 c = ut_free - (bN / gnn) * gnt;
        const float id0 = 1.0f / (A00 * A11 - A01 * A01);
        float2 s = float2(A11 * c.x - A01 * c.y, A00 * c.y - A01 * c.x) * id0;
        const float phi0 = length(s) - mu * (dot(gnt, s) - bN) / gnn;
        if (phi0 > 0) {
            float hi = 1.0f;
            for (uint e = 0; e < 30u; e++) {
                const float a = A00 + hi, d = A11 + hi, idt = 1.0f / (a * d - A01 * A01);
                const float2 sh = float2(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
                if (length(sh) - mu * (dot(gnt, sh) - bN) / gnn < 0) {
                    break;
                }
                hi *= 2.0f;
            }
            float lo = 0, x = 0.5f * hi;
            const float tolerance = 1e-6f + 1e-6f * phi0;
            for (uint k = 0; k < 50u; k++) {
                const float a = A00 + x, d = A11 + x, idt = 1.0f / (a * d - A01 * A01);
                const float2 sx = float2(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
                const float2 tx = float2(d * sx.x - A01 * sx.y, a * sx.y - A01 * sx.x) * idt;
                const float ns = length(sx);
                const float fx = ns - mu * (dot(gnt, sx) - bN) / gnn;
                const float dfx = -dot(sx, tx) / ns + mu * dot(gnt, tx) / gnn;
                s = sx;
                if (abs(fx) < tolerance || abs(hi - lo) < 1e-6f * (1.0f + hi)) {
                    break;
                }
                if (fx > 0) {
                    lo = x;
                } else {
                    hi = x;
                }
                float next = 0.5f * (lo + hi);
                if (dfx != 0) {
                    const float newton = x - fx / dfx;
                    if (newton > lo && newton < hi) {
                        next = newton;
                    }
                }
                x = next;
            }
        }
        const float2 rt = -s;
        // The finite search can end just below zero load; the exact root is non-negative.
        const float ln = max(-(dot(gnt, rt) + bN) / gnn, 0.0f);
        // The search stops within a tolerance and leaves a residual tangent at mu = 0.
        const float limit = max(mu * ln, 0.0f);
        const float m = length(rt);
        return float3(ln, m > limit ? rt * (limit / m) : rt);
    }
    // Bisection on the normal impulse, with the tangent pair re-solved and clipped at each trial.
    const float u0 = un - gnn * lambda.x - dot(gnt, lt);
    if (u0 >= target) {
        return float3(0);
    }
    float lo = 0;
    float hi = max(max(2.0f * lambda.x, (target - un) / gnn + lambda.x), 1.0f);
    float flo = u0 - target, fhi = 0;
    // The normal-only estimate can fall short once the tangent changes. Find
    // the sign change before bisecting so the coupled residual reaches its target.
    for (uint k = 0; k < 24u; k++) {
        const float2 tr = bisection_tangent(hi, ut0, gnt, g1, mu, lambda);
        fhi = u0 + gnn * hi + dot(gnt, tr) - target;
        if (fhi >= 0)
            break;
        lo = hi;
        flo = fhi;
        hi *= 2;
    }
    if (fhi < 0)
        return fixed_normal_pair(ut0, g1, mu, lambda);
    for (uint k = 0; k < 20u; k++) {
        const float mid = 0.5f * (lo + hi);
        const float2 tr = bisection_tangent(mid, ut0, gnt, g1, mu, lambda);
        const float fmid = u0 + gnn * mid + dot(gnt, tr) - target;
        if (fmid < 0) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
            fhi = fmid;
        }
    }
    const float ln = lo - flo * (hi - lo) / (fhi - flo);
    return float3(ln, bisection_tangent(ln, ut0, gnt, g1, mu, lambda));
}
