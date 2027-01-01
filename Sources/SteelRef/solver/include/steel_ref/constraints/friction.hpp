// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/algebra.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace steel_ref {

// ── Decoupled 2x2 Anisotropic Friction Disk & Stop Event (SteelFriction.swift) ──

/// Checks whether a straight kinetic-velocity ray reaches rest during this step.
/// Exact mirror of `steelFrictionStopFraction`.
inline std::optional<float> friction_stop_fraction(const Vec3f& start, const Vec3f& change) noexcept {
    const float square = length_sq(change);
    if (!(square > 0.0f)) {
        return std::nullopt;
    }
    const float fraction = -dot(start, change) / square;
    if (!(fraction >= 0.0f && fraction <= 1.0f)) {
        return std::nullopt;
    }
    const float tolerance = std::max(
        1.0e-6f,
        32.0f * std::numeric_limits<float>::epsilon() * (length(start) + length(change)));
    if (length(start + fraction * change) <= tolerance) {
        return fraction;
    }
    return std::nullopt;
}

/// Conditional maximum-dissipation solve: minimize p^T K p / 2 + b^T p on |p| <= radius,
/// where K = [[k00, k01], [k01, k11]] is symmetric PSD.
/// Exact mirror of `steelFrictionDisk`.
inline Vec2f friction_disk(
    float k00, float k11, float k01, const Vec2f& b, float radius
) noexcept {
    if (!(radius > 0.0f)) {
        return Vec2f::zero();
    }
    const float determinant = std::max(0.0f, k00 * k11 - k01 * k01);
    auto solve = [&](float eta) noexcept -> Vec2f {
        const float det = determinant + eta * (k00 + k11 + eta);
        return Vec2f(
            -(k11 + eta) * b.x + k01 * b.y,
            k01 * b.x - (k00 + eta) * b.y) / det;
    };
    if (determinant > 0.0f) {
        const Vec2f free = solve(0.0f);
        if (length_sq(free) <= radius * radius) {
            return free;
        }
    }
    const float speed = length(b);
    if (!(speed > 0.0f)) {
        return Vec2f::zero();
    }
    const float half_trace = 0.5f * (k00 + k11);
    const float split = std::hypot(0.5f * (k00 - k11), k01);
    const float lower_eigen = std::max(0.0f, half_trace - split);
    const float upper_eigen = half_trace + split;
    const float speed_per_impulse = speed / radius;
    float lo = std::max(0.0f, speed_per_impulse - upper_eigen);
    float hi = std::max(lo, speed_per_impulse - lower_eigen);
    float eta = (determinant > 0.0f || lo > 0.0f) ? lo : hi;
    Vec2f result = Vec2f::zero();
    // Solve 1/|p(eta)| - 1/radius = 0 using safeguarded Newton iterations.
    for (int iter = 0; iter < 16; ++iter) {
        result = solve(eta);
        const float magnitude = length(result);
        if (std::fabs(magnitude - radius) <= radius * 1.0e-5f) {
            break;
        }
        if (magnitude > radius) {
            lo = eta;
        } else {
            hi = eta;
        }
        const float det = determinant + eta * (k00 + k11 + eta);
        const Vec2f response = Vec2f(
            (k11 + eta) * result.x - k01 * result.y,
            (k00 + eta) * result.y - k01 * result.x) / det;
        const float derivative = -dot(result, response) / std::max(magnitude, 1.0e-30f);
        const float next = eta - (magnitude - radius) / derivative * (magnitude / radius);
        eta = (next > lo && next < hi) ? next : 0.5f * (lo + hi);
    }
    const float magnitude = length(result);
    return magnitude > radius ? result * (radius / magnitude) : result;
}

struct FrictionDiskEventResult {
    Vec2f impulse;
    bool sticking;
};

/// Exact mirror of `steelFrictionDiskEvent`.
inline std::optional<FrictionDiskEventResult> friction_disk_event(
    float k00, float k11, float k01,
    const Vec2f& free_v, const Vec2f& start_v,
    float normal_load, float dynamic_mu, float static_mu
) noexcept {
    if (!(normal_load > 0.0f) || !(length_sq(start_v) > 0.0f)) {
        return std::nullopt;
    }
    auto response = [&](const Vec2f& p) noexcept -> Vec2f {
        return Vec2f(k00 * p.x + k01 * p.y, k01 * p.x + k11 * p.y);
    };
    const Vec2f start_dir = start_v / length(start_v);
    const Vec2f ray = (-dynamic_mu * normal_load) * start_dir;
    const Vec2f increment = free_v - start_v;
    const Vec2f change = increment + response(ray);
    const auto fraction_opt = friction_stop_fraction(
        Vec3f(start_v.x, start_v.y, 0.0f),
        Vec3f(change.x, change.y, 0.0f));
    if (!fraction_opt.has_value()) {
        return std::nullopt;
    }
    const float fraction = *fraction_opt;
    const Vec2f holding = friction_disk(k00, k11, k01, increment, static_mu * normal_load);
    const Vec2f held = response(holding);
    const bool sticks = length(held + increment) <= 2.0e-5f * (length(held) + length(increment));
    const float remaining = 1.0f - fraction;
    const Vec2f rest = sticks
        ? remaining * holding
        : friction_disk(k00, k11, k01, remaining * increment, remaining * dynamic_mu * normal_load);
    return FrictionDiskEventResult{fraction * ray + rest, sticks};
}

// ── Coupled 3x3 Contact Cone & 2x2 Eigenbasis Trust-Region Pair Solver (ContactCone.metal) ──

/// Exact mirror of `friction_pair_solve` in `ContactCone.metal`.
/// Updates a friction pair on its 2x2 block [[a0, c0], [c0, d0]] with residuals (r0, r1)
/// and disk radius `radius`, relaxed by `omega` and projected back onto the disk.
inline Vec2f friction_pair_solve(
    float a0, float c0, float d0,
    float r0, float r1,
    float old0, float old1,
    float radius, float omega
) noexcept {
    if (radius <= 0.0f) {
        return Vec2f::zero();
    }
    const float scale = std::max(std::max(a0, d0), 1.0e-20f);
    const float a = a0 / scale;
    const float c = c0 / scale;
    const float d = d0 / scale;
    const float largest = 0.5f * (a + d + std::sqrt((a - d) * (a - d) + 4.0f * c * c));
    const float smallest = largest > 0.0f ? std::max((a * d - c * c) / largest, 0.0f) : 0.0f;
    float vx = c;
    float vy = largest - a;
    if (a >= d) {
        vx = largest - d;
        vy = c;
    }
    const float vn = std::sqrt(vx * vx + vy * vy);
    if (vn > 0.0f) {
        vx /= vn;
        vy /= vn;
    } else {
        vx = 1.0f;
        vy = 0.0f;
    }
    const float r0r = (vx * r0 + vy * r1) / scale;
    const float r1r = (-vy * r0 + vx * r1) / scale;
    Vec2f result(old0, old1);
    bool sticking = false;
    if (largest > 0.0f && (smallest > 0.0f || r1r == 0.0f)) {
        const float dx = r0r / largest;
        const float dy = smallest > 0.0f ? r1r / smallest : 0.0f;
        result = Vec2f(old0 - (vx * dx - vy * dy), old1 - (vy * dx + vx * dy));
        sticking = length(result) <= radius;
    }
    if (!sticking) {
        const float old_norm = length(Vec2f(old0, old1));
        const float residual_norm = length(Vec2f(r0, r1));
        if (old_norm > 0.0f && old_norm <= radius && radius - old_norm <= 2.0e-7f * radius &&
            r0 * old0 + r1 * old1 <= 0.0f &&
            std::fabs(r0 * old1 - r1 * old0) <= 2.0e-7f * old_norm * residual_norm) {
            return Vec2f(old0, old1);
        }
        const float ox = vx * old0 + vy * old1;
        const float oy = -vy * old0 + vx * old1;
        const float b0 = largest * ox - r0r;
        const float b1 = smallest * oy - r1r;
        float x = 0.0f;
        float y = 0.0f;
        float hi = std::sqrt(b0 * b0 + b1 * b1) / radius;
        if (hi > 0.0f) {
            float lo = std::max(std::max(hi - largest, std::fabs(b1) / radius - smallest), 0.0f);
            float alpha = lo;
            bool done = false;
            for (int it = 0; it < 8; ++it) {
                const float i0 = 1.0f / (largest + alpha);
                const float i1 = (smallest + alpha > 0.0f) ? (1.0f / (smallest + alpha)) : 0.0f;
                const float tx = ox - (r0r + alpha * ox) * i0;
                const float ty = oy - (r1r + alpha * oy) * i1;
                const float norm = std::sqrt(tx * tx + ty * ty);
                if (std::fabs(norm - radius) <= 2.0e-7f * radius || (alpha == 0.0f && norm <= radius)) {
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
                if (slope > 0.0f) {
                    candidate = alpha + (norm / radius - 1.0f) * norm * norm / slope;
                }
                alpha = (candidate > lo && candidate < hi) ? candidate : 0.5f * (lo + hi);
            }
            if (!done) {
                for (int it = 0; it < 24; ++it) {
                    alpha = 0.5f * (lo + hi);
                    if (length(Vec2f(b0 / (largest + alpha), b1 / (smallest + alpha))) > radius) {
                        lo = alpha;
                    } else {
                        hi = alpha;
                    }
                }
                x = b0 / (largest + hi);
                y = b1 / (smallest + hi);
            }
        }
        result = Vec2f(
            old0 + vx * (x - ox) - vy * (y - oy),
            old1 + vy * (x - ox) + vx * (y - oy));
    }
    const Vec2f relaxed = Vec2f(old0, old1) + omega * (result - Vec2f(old0, old1));
    const float m = length(relaxed);
    return m > radius ? relaxed * (radius / m) : relaxed;
}

namespace detail {

inline constexpr int kContactConeDenseBisection = 4;

inline Vec2f cone_tangent_step(const Vec2f& ut, const Vec3f& g1) noexcept {
    const float det = g1.x * g1.z - g1.y * g1.y;
    if (std::fabs(det) <= 1.0e-20f) {
        return Vec2f::zero();
    }
    return Vec2f(-ut.x * g1.z + ut.y * g1.y, ut.x * g1.y - ut.y * g1.x) / det;
}

inline Vec2f cone_clip(const Vec2f& t, float limit) noexcept {
    const float m = length(t);
    if (m > limit && m > 1.0e-20f) {
        return t * (limit / m);
    }
    return t;
}

inline Vec2f cone_bisection_tangent(
    float normal, const Vec2f& ut, const Vec2f& gnt,
    const Vec3f& g1, float mu, const Vec3f& lambda
) noexcept {
    return cone_clip(
        Vec2f(lambda.y, lambda.z) + cone_tangent_step(ut + gnt * (normal - lambda.x), g1),
        mu * normal);
}

inline Vec3f cone_fixed_normal_pair(
    const Vec2f& ut0, const Vec3f& g1, float mu, const Vec3f& lambda
) noexcept {
    const Vec2f lt = friction_pair_solve(
        g1.x, g1.y, g1.z, ut0.x, ut0.y, lambda.y, lambda.z,
        std::max(mu * lambda.x, 0.0f), 1.0f);
    return Vec3f(lambda.x, lt.x, lt.y);
}

/// Exact mirror of `contact_block` in `ContactCone.metal`.
/// `g0 = (gnn, gnt0, gnt1)`, `g1 = (gt0t0, gt0t1, gt1t1)`.
/// `mode`: 1 = bisection, 2 = bisectionDeSaxce, 3 = coulombNewton, 4 = dense bisection.
inline Vec3f contact_block(
    int mode, float un, const Vec2f& ut0,
    const Vec3f& g0, const Vec3f& g1,
    float target0, float mu, const Vec3f& lambda
) noexcept {
    const float gnn = g0.x;
    const Vec2f gnt(g0.y, g0.z);
    const float trace = g1.x + g1.z;
    if (mode != kContactConeDenseBisection &&
        g1.x * g1.z - g1.y * g1.y <= 1.0e-6f * trace * trace) {
        return cone_fixed_normal_pair(ut0, g1, mu, lambda);
    }
    if (gnn < 1.0e-20f) {
        return lambda;
    }
    const Vec2f lt(lambda.y, lambda.z);
    float target = target0;
    if (mode == 2) {
        target += mu * length(ut0);
    }
    if (mode == 3) {
        // Coulomb by Newton's method on the cone multiplier.
        const float un_free = un - (gnn * lambda.x + dot(gnt, lt));
        const Vec2f ut_free = ut0 - Vec2f(
            gnt.x * lambda.x + g1.x * lt.x + g1.y * lt.y,
            gnt.y * lambda.x + g1.y * lt.x + g1.z * lt.y);
        if (un_free >= target) {
            return Vec3f::zero();
        }
        const float bN = un_free - target;
        const float A00 = g1.x - gnt.x * gnt.x / gnn;
        const float A01 = g1.y - gnt.x * gnt.y / gnn;
        const float A11 = g1.z - gnt.y * gnt.y / gnn;
        if (A00 * A11 - A01 * A01 <= 1.0e-6f * trace * trace) {
            return cone_fixed_normal_pair(ut0, g1, mu, lambda);
        }
        const Vec2f c = ut_free - (bN / gnn) * gnt;
        const float id0 = 1.0f / (A00 * A11 - A01 * A01);
        Vec2f s = Vec2f(A11 * c.x - A01 * c.y, A00 * c.y - A01 * c.x) * id0;
        const float phi0 = length(s) - mu * (dot(gnt, s) - bN) / gnn;
        if (phi0 > 0.0f) {
            float hi = 1.0f;
            for (int e = 0; e < 30; ++e) {
                const float a = A00 + hi;
                const float d = A11 + hi;
                const float idt = 1.0f / (a * d - A01 * A01);
                const Vec2f sh = Vec2f(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
                if (length(sh) - mu * (dot(gnt, sh) - bN) / gnn < 0.0f) {
                    break;
                }
                hi *= 2.0f;
            }
            float lo = 0.0f;
            float x = 0.5f * hi;
            const float tolerance = 1.0e-6f + 1.0e-6f * phi0;
            for (int k = 0; k < 50; ++k) {
                const float a = A00 + x;
                const float d = A11 + x;
                const float idt = 1.0f / (a * d - A01 * A01);
                const Vec2f sx = Vec2f(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
                const Vec2f tx = Vec2f(d * sx.x - A01 * sx.y, a * sx.y - A01 * sx.x) * idt;
                const float ns = length(sx);
                const float fx = ns - mu * (dot(gnt, sx) - bN) / gnn;
                const float dfx = (ns > 0.0f ? -dot(sx, tx) / ns : 0.0f) + mu * dot(gnt, tx) / gnn;
                s = sx;
                if (std::fabs(fx) < tolerance || std::fabs(hi - lo) < 1.0e-6f * (1.0f + hi)) {
                    break;
                }
                if (fx > 0.0f) {
                    lo = x;
                } else {
                    hi = x;
                }
                float next = 0.5f * (lo + hi);
                if (dfx != 0.0f) {
                    const float newton = x - fx / dfx;
                    if (newton > lo && newton < hi) {
                        next = newton;
                    }
                }
                x = next;
            }
        }
        const Vec2f rt = -s;
        const float ln = std::max(-(dot(gnt, rt) + bN) / gnn, 0.0f);
        const float limit = std::max(mu * ln, 0.0f);
        const float m = length(rt);
        const Vec2f clipped = (m > limit && m > 0.0f) ? (rt * (limit / m)) : rt;
        return Vec3f(ln, clipped.x, clipped.y);
    }

    // Bisection on the normal impulse (mode 1, 2, or 4), with tangent pair re-solved and clipped.
    const float u0 = un - gnn * lambda.x - dot(gnt, lt);
    if (u0 >= target) {
        return Vec3f::zero();
    }
    float lo = 0.0f;
    float hi = std::max(std::max(2.0f * lambda.x, (target - un) / gnn + lambda.x), 1.0f);
    float flo = u0 - target;
    float fhi = 0.0f;
    for (int k = 0; k < 24; ++k) {
        const Vec2f tr = cone_bisection_tangent(hi, ut0, gnt, g1, mu, lambda);
        fhi = u0 + gnn * hi + dot(gnt, tr) - target;
        if (fhi >= 0.0f) {
            break;
        }
        lo = hi;
        flo = fhi;
        hi *= 2.0f;
    }
    if (fhi < 0.0f) {
        return cone_fixed_normal_pair(ut0, g1, mu, lambda);
    }
    for (int k = 0; k < 20; ++k) {
        const float mid = 0.5f * (lo + hi);
        const Vec2f tr = cone_bisection_tangent(mid, ut0, gnt, g1, mu, lambda);
        const float fmid = u0 + gnn * mid + dot(gnt, tr) - target;
        if (fmid < 0.0f) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
            fhi = fmid;
        }
    }
    const float denom = fhi - flo;
    const float ln = (denom > 0.0f) ? (lo - flo * (hi - lo) / denom) : 0.5f * (lo + hi);
    const Vec2f rt = cone_bisection_tangent(ln, ut0, gnt, g1, mu, lambda);
    return Vec3f(ln, rt.x, rt.y);
}

}  // namespace detail

struct CoupledConeResult {
    float ln;
    float lt0;
    float lt1;
};

/// Coupled 3x3 contact cone solver matching `ContactCone.metal` and `steel_solve_contact_cone`.
/// - `mode`: 1 = bisection, 2 = bisectionDeSaxce, 3 = coulombNewton (0 = decoupled fallback).
/// - `g0 = (g_nn, g_nt0, g_nt1)`, `g1 = (g_t0t0, g_t0t1, g_t1t1)` (unregularized Delassus block).
/// - `u_free`: contact-frame relative velocity BEFORE `old_lambda` is applied (`u_live - G * old_lambda`).
/// - `target_n`: desired minimum normal velocity (`u_n(lambda) >= target_n`).
/// - `pull`: adhesion tension budget (`adhesion * dt >= 0`), shifting normal load to `ln + pull >= 0`.
/// - `articulated_dense`: selects dense bisection mode (4) for modes 1/2 and decoupled fallback for mode 3.
inline CoupledConeResult solve_contact_cone(
    int mode,
    const Vec3f& g0, const Vec3f& g1,
    const Vec3f& u_free, float target_n,
    float mu, float pull, float cfm, float omega,
    const Vec3f& old_lambda,
    bool articulated_dense
) noexcept {
    // Reconstruct live velocity at old_lambda, then compute the scalar normal fallback.
    const float u_curr_n = u_free.x + g0.x * old_lambda.x + g0.y * old_lambda.y + g0.z * old_lambda.z;
    const float u_curr_t0 = u_free.y + g0.y * old_lambda.x + g1.x * old_lambda.y + g1.y * old_lambda.z;
    const float u_curr_t1 = u_free.z + g0.z * old_lambda.x + g1.y * old_lambda.y + g1.z * old_lambda.z;

    const float diag_n = g0.x + cfm;
    const float normal = (diag_n > 0.0f)
        ? std::max(old_lambda.x - omega * (u_curr_n - target_n) / diag_n, -pull)
        : std::max(old_lambda.x, -pull);
    const float dn = normal - old_lambda.x;
    const float un = u_curr_n + g0.x * dn;
    const Vec2f ut0(u_curr_t0 + g0.y * dn, u_curr_t1 + g0.z * dn);

    int eff_mode = mode;
    if (articulated_dense) {
        eff_mode = (mode == 3) ? 0 : detail::kContactConeDenseBisection;
    }
    if (eff_mode == 0) {
        const float radius = std::max(mu * (normal + pull), 0.0f);
        const Vec2f lt = friction_pair_solve(
            g1.x, g1.y, g1.z, ut0.x, ut0.y, old_lambda.y, old_lambda.z, radius, omega);
        return CoupledConeResult{normal, lt.x, lt.y};
    }

    const Vec3f solved = detail::contact_block(
        eff_mode, un, ut0, g0, g1, target_n, mu,
        Vec3f(normal + pull, old_lambda.y, old_lambda.z));
    return CoupledConeResult{solved.x - pull, solved.y, solved.z};
}

}  // namespace steel_ref
