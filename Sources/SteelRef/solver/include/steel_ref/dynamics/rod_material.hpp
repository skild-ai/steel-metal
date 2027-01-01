// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Port of `newton/_src/solvers/steel/rod.py` from Newton commit 0d6555b17
// (see Documentation/THIRD_PARTY_NOTICES.md).

#pragma once

#include "steel_ref/math/algebra.hpp"

#include <array>

namespace steel_ref {

/// Exact discrete elastic rod material math (Newton `newton/_src/solvers/steel/rod.py`
/// and `SteelRodMaterial.swift`). Templated on scalar `S` (`float`, `double`, or `TraceScalar`).

/// Material curvature `2 (z x t) / (1 + t_z)` (capped at 20 near 180 deg fold),
/// parallel-transported twist, and their 3x3 left-rotation Jacobian `Jw` (rows: bendX, bendY, twist).
template <typename S>
inline void rod_angular_measure(const Quat<S>& q, Vec3<S>& alpha, Mat3<S>& Jw) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S two = ops::constant<S>(2.0);
    const S twenty = ops::constant<S>(20.0);
    const S eps = ops::constant<S>(1.0e-12);

    const Vec3<S> z = Vec3<S>::unit(2);
    const Vec3<S> t = q.act(z);
    // 1 + t.z = 2 (w^2 + z^2): retains precision near a 180 deg fold.
    const S denom = two * (q.w * q.w + q.z * q.z);
    const Vec3<S> cross_zt(-t.y, t.x, zero);  // z x t
    const S c = length(cross_zt);

    // d(z x t) / d(phi) for left rotation q -> exp(phi) * q: t_z * I - t * z^T
    //   row 0 = (t.z, 0, -t.x)
    //   row 1 = (0, t.z, -t.y)
    //   row 2 = (0, 0, 0)
    const Vec3<S> d_cross0(t.z, zero, -t.x);
    const Vec3<S> d_cross1(zero, t.z, -t.y);

    const auto denom_ok = ops::gt(denom, eps);
    const auto bend_regular = denom_ok && ops::le(two * c, twenty * denom);
    const S safe_denom = ops::select(denom_ok, denom, one);
    const S inv_denom = one / safe_denom;

    // Regular curvature branch
    const Vec3<S> bend_reg = (two * inv_denom) * cross_zt;
    const Vec3<S> d_bend0_reg = (two * inv_denom) * d_cross0 + (bend_reg.x * inv_denom) * cross_zt;
    const Vec3<S> d_bend1_reg = (two * inv_denom) * d_cross1 + (bend_reg.y * inv_denom) * cross_zt;

    // Capped curvature branch near 180 deg fold
    const auto c_ok = ops::gt(c, eps);
    const S safe_c = ops::select(c_ok, c, one);
    const Vec3<S> unit = select(c_ok, cross_zt / safe_c, Vec3<S>::unit(0));
    const Vec3<S> bend_cap = twenty * unit;
    const S gain = twenty / ops::max(c, ops::constant<S>(1.0e-3));
    const S p00 = one - unit.x * unit.x;
    const S p01 = -(unit.x * unit.y);
    const S p11 = one - unit.y * unit.y;
    const Vec3<S> d_bend0_cap = gain * (p00 * d_cross0 + p01 * d_cross1);
    const Vec3<S> d_bend1_cap = gain * (p01 * d_cross0 + p11 * d_cross1);

    const Vec3<S> bend = select(bend_regular, bend_reg, bend_cap);
    const Vec3<S> d_bend0 = select(bend_regular, d_bend0_reg, d_bend0_cap);
    const Vec3<S> d_bend1 = select(bend_regular, d_bend1_reg, d_bend1_cap);

    // Parallel-transported twist and its Jacobian row
    const S twist_reg = ops::atan2(two * q.z * q.w, q.w * q.w - q.z * q.z);
    const Vec3<S> twist_row_reg(t.x / safe_denom, t.y / safe_denom, one);

    const Vec3<S> normal = q.act(Vec3<S>::unit(0));
    const S twist_fold = ops::atan2(-normal.y, normal.x);
    const Vec3<S> twist_row_fold = t;

    const S twist = ops::select(denom_ok, twist_reg, twist_fold);
    const Vec3<S> twist_row = select(denom_ok, twist_row_reg, twist_row_fold);

    alpha = Vec3<S>(bend.x, bend.y, twist);
    Jw = Mat3<S>::from_rows(d_bend0, d_bend1, twist_row);
}

template <typename S>
inline Vec3<S> rod_angle_delta(const Vec3<S>& a, const Vec3<S>& b) {
    Vec3<S> delta = a - b;
    delta.z = ops::atan2(ops::sin(delta.z), ops::cos(delta.z));
    return delta;
}

template <typename S>
inline void rod_strain(const Quat<S>& q, const Quat<S>& rest, Vec3<S>& strain_out, Mat3<S>& Jw_out) {
    Vec3<S> angular;
    Vec3<S> intrinsic;
    Mat3<S> jw_rest;
    rod_angular_measure(q, angular, Jw_out);
    rod_angular_measure(rest, intrinsic, jw_rest);
    strain_out = rod_angle_delta(angular, intrinsic);
}

/// Exact integral of d(sigma)/d(kappa) along one monotonic loading segment.
template <typename S>
inline S rod_advance_dahl_stress(const S& prev, const S& increment, const S& envelope, const S& decay) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S neg_one = ops::constant<S>(-1.0);
    const S direction = ops::select(ops::gt(increment, zero), one,
                        ops::select(ops::lt(increment, zero), neg_one, zero));
    const S safe_decay = ops::select(ops::gt(decay, zero), decay, one);
    const S x = ops::abs(increment) / safe_decay;
    const S frac_small = x * (one - ops::constant<S>(0.5) * x);
    const S frac_large = one - ops::exp(-x);
    const S fraction = ops::select(ops::lt(x, ops::constant<S>(1.0e-3)), frac_small, frac_large);
    return prev + (direction * envelope - prev) * fraction;
}

/// Dahl stress after `delta` and its implicit tangent `d(sigma)/d(kappa)` at starting `rate`.
template <typename S>
inline void rod_dahl_terms(
    const S& prev_stress, const S& delta, const S& limit, const S& decay, const S& k, const S& rate,
    S& stress_out, S& tangent_out
) {
    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S neg_one = ops::constant<S>(-1.0);
    const S bound = limit * k;
    const auto active = ops::gt(bound, zero) && ops::gt(decay, zero);
    const S safe_decay = ops::select(ops::gt(decay, zero), decay, one);
    const S stress = rod_advance_dahl_stress(prev_stress, delta, bound, safe_decay);
    const S sign_rate = ops::select(ops::gt(rate, zero), one, neg_one);
    const S loaded = ops::select(ops::ne(rate, zero), sign_rate * stress, ops::abs(stress));
    const S tangent = ops::max(zero, (bound - loaded) / safe_decay);
    stress_out = ops::select(active, stress, zero);
    tangent_out = ops::select(active, tangent, zero);
}

/// Rodrigues rotation increment `exp(w * dt)` without small-angle cancellation.
template <typename S>
inline Quat<S> rod_rotation_increment(const Vec3<S>& w, const S& dt) {
    const S half = ops::constant<S>(0.5) * dt;
    const S mag = length(w);
    const auto small = ops::lt(mag * dt, ops::constant<S>(1.0e-4));
    const Quat<S> q_small = Quat<S>(w.x * half, w.y * half, w.z * half, ops::one<S>()).normalized();
    const auto mag_ok = ops::gt(mag, ops::constant<S>(1.0e-24));
    const S safe_mag = ops::select(mag_ok, mag, ops::one<S>());
    const Quat<S> q_large = Quat<S>::from_axis_angle(w / safe_mag, mag * dt);
    return select(small, q_small, q_large);
}

/// `(R(q) - I) * arm` without cancellation for small rotations.
template <typename S>
inline Vec3<S> rod_rotation_displacement(const Quat<S>& q, const Vec3<S>& arm) {
    const Vec3<S> u = q.imag();
    return ops::constant<S>(2.0) * cross(u, q.w * arm + cross(u, arm));
}

template <typename S>
struct RodLinearize3Result {
    Vec3<S> tau;
    Mat3<S> block;
    Vec3<S> strain;
};

/// Linearize a 3-DOF inextensible rod joint: returns generalized torque (3),
/// symmetric 3x3 material mass block `M_mat = Jw^T diag(h * d) Jw`, and current strain.
template <typename S>
inline RodLinearize3Result<S> rod_linearize3(
    const Quat<S>& q, const Quat<S>& rest, const Vec3<S>& w,
    const Vec3<S>& ke, const Vec3<S>& kd, const S& dt,
    const S& dahl_limit, const S& dahl_decay,
    bool dahl_initialized, const Vec3<S>& dahl_prev_strain, const Vec3<S>& dahl_prev_stress
) {
    Vec3<S> a;
    Mat3<S> Jw;
    rod_strain(q, rest, a, Jw);
    const Vec3<S> delta = dahl_initialized ? rod_angle_delta(a, dahl_prev_strain) : Vec3<S>::zero();
    const Vec3<S> rate = Jw * w;
    Vec3<S> force = Vec3<S>::zero();
    Vec3<S> hd = Vec3<S>::zero();
    for (int i = 0; i < 3; ++i) {
        const S k = ke[i];
        S sigma = ops::zero<S>();
        S k_dahl = ops::zero<S>();
        if (dahl_initialized) {
            rod_dahl_terms(dahl_prev_stress[i], delta[i], dahl_limit, dahl_decay, k, rate[i], sigma, k_dahl);
        }
        const S d = kd[i] + dt * (k + k_dahl);
        force[i] = -(k * a[i] + sigma + d * rate[i]);
        hd[i] = dt * d;
    }
    const Vec3<S> tau = Jw.transpose() * force;
    // M_mat = sum_i hd_i * row_i^T * row_i (symmetric; Mat3 is row-major)
    const Vec3<S> r0 = Jw.row(0);
    const Vec3<S> r1 = Jw.row(1);
    const Vec3<S> r2 = Jw.row(2);
    Mat3<S> block;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            block.m[row][col] = hd.x * r0[row] * r0[col]
                              + hd.y * r1[row] * r1[col]
                              + hd.z * r2[row] * r2[col];
        }
    }
    return {tau, block, a};
}

template <typename S>
struct RodLinearize6Result {
    Vec3<S> tau_lin;
    Vec3<S> tau_ang;
    std::array<S, 36> block;
    Vec3<S> strain;
};

/// Linearize a 6-DOF extensible rod joint: returns generalized wrench (6),
/// symmetric 6x6 material mass block `M_mat = J^T diag(h * d) J` (row-major 36 scalars), and strain.
template <typename S>
inline RodLinearize6Result<S> rod_linearize6(
    const Vec3<S>& p, const Quat<S>& q, const Quat<S>& rest,
    const Vec3<S>& v_com, const Vec3<S>& w, const Vec3<S>& lever,
    const Vec3<S>& ke_lin, const Vec3<S>& kd_lin,
    const Vec3<S>& ke_ang, const Vec3<S>& kd_ang, const S& dt,
    const S& dahl_limit, const S& dahl_decay,
    bool dahl_initialized, const Vec3<S>& dahl_prev_strain, const Vec3<S>& dahl_prev_stress
) {
    Vec3<S> a;
    Mat3<S> Jw;
    rod_strain(q, rest, a, Jw);
    const Vec3<S> delta = dahl_initialized ? rod_angle_delta(a, dahl_prev_strain) : Vec3<S>::zero();
    // J = [ I_3,  [lever]_x ]
    //     [  0 ,     Jw     ]
    const Vec3<S> rate_lin = v_com + cross(lever, w);
    const Vec3<S> rate_ang = Jw * w;

    Vec3<S> force_lin = Vec3<S>::zero();
    Vec3<S> force_ang = Vec3<S>::zero();
    Vec3<S> hd_lin = Vec3<S>::zero();
    Vec3<S> hd_ang = Vec3<S>::zero();
    for (int i = 0; i < 3; ++i) {
        const S k = ke_lin[i];
        const S d = kd_lin[i] + dt * k;
        force_lin[i] = -(k * p[i] + d * rate_lin[i]);
        hd_lin[i] = dt * d;
    }
    for (int i = 0; i < 3; ++i) {
        const S k = ke_ang[i];
        S sigma = ops::zero<S>();
        S k_dahl = ops::zero<S>();
        if (dahl_initialized) {
            rod_dahl_terms(dahl_prev_stress[i], delta[i], dahl_limit, dahl_decay, k, rate_ang[i], sigma, k_dahl);
        }
        const S d = kd_ang[i] + dt * (k + k_dahl);
        force_ang[i] = -(k * a[i] + sigma + d * rate_ang[i]);
        hd_ang[i] = dt * d;
    }

    const Vec3<S> tau_lin = force_lin;
    const Vec3<S> tau_ang = cross(force_lin, lever) + Jw.transpose() * force_ang;

    std::array<S, 36> M;
    const S zero = ops::zero<S>();
    for (int i = 0; i < 36; ++i) M[static_cast<size_t>(i)] = zero;

    const Vec3<S> s_rows[3] = {
        Vec3<S>(zero, -lever.z, lever.y),
        Vec3<S>(lever.z, zero, -lever.x),
        Vec3<S>(-lever.y, lever.x, zero),
    };
    for (int i = 0; i < 3; ++i) {
        const S wgt = hd_lin[i];
        M[static_cast<size_t>(i * 6 + i)] += wgt;
        const Vec3<S>& sr = s_rows[i];
        for (int c = 0; c < 3; ++c) {
            const S v = wgt * sr[c];
            M[static_cast<size_t>(i * 6 + (3 + c))] += v;
            M[static_cast<size_t>((3 + c) * 6 + i)] += v;
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                M[static_cast<size_t>((3 + r) * 6 + (3 + c))] += wgt * sr[r] * sr[c];
            }
        }
    }

    const Vec3<S> jw_rows[3] = {Jw.row(0), Jw.row(1), Jw.row(2)};
    for (int i = 0; i < 3; ++i) {
        const S wgt = hd_ang[i];
        const Vec3<S>& jr = jw_rows[i];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                M[static_cast<size_t>((3 + r) * 6 + (3 + c))] += wgt * jr[r] * jr[c];
            }
        }
    }

    return {tau_lin, tau_ang, M, a};
}

}  // namespace steel_ref
