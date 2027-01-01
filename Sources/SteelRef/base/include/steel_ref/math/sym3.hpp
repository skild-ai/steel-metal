// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/algebra.hpp"

#include <algorithm>
#include <cmath>

namespace steel_ref {

/// 3x3 symmetric eigendecomposition via 6 cyclic Jacobi sweeps.
/// Outputs eigenvalues descending and orthonormal eigenvectors with canonical sign
/// (largest-magnitude component >= 0), matching Steel's `sym3Eig`.
inline void sym3_eig_desc(
    double a00, double a01, double a02, double a11, double a12, double a22,
    double vals[3], Vec3<double> vecs[3]
) noexcept {
    double a[3][3] = {
        {a00, a01, a02},
        {a01, a11, a12},
        {a02, a12, a22},
    };
    double v[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };

    constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int p = 0; p < 3; ++p) {
            const int i = pairs[p][0];
            const int j = pairs[p][1];
            const double aij = a[i][j];
            if (std::fabs(aij) <= 1e-30) continue;
            const double diff = a[j][j] - a[i][i];
            double t = 0.0;
            if (std::fabs(diff) <= 1e-30 * std::fabs(aij)) {
                t = aij >= 0.0 ? 1.0 : -1.0;
            } else {
                const double tau = diff / (2.0 * aij);
                t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
            }
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            const double aii = a[i][i], ajj = a[j][j];
            a[i][i] = c * c * aii - 2.0 * s * c * aij + s * s * ajj;
            a[j][j] = s * s * aii + 2.0 * s * c * aij + c * c * ajj;
            a[i][j] = 0.0;
            a[j][i] = 0.0;
            for (int k = 0; k < 3; ++k) {
                if (k != i && k != j) {
                    const double aki = a[k][i], akj = a[k][j];
                    a[k][i] = c * aki - s * akj;
                    a[i][k] = a[k][i];
                    a[k][j] = s * aki + c * akj;
                    a[j][k] = a[k][j];
                }
                const double vki = v[k][i], vkj = v[k][j];
                v[k][i] = c * vki - s * vkj;
                v[k][j] = s * vki + c * vkj;
            }
        }
    }

    int order[3] = {0, 1, 2};
    if (a[order[1]][order[1]] > a[order[0]][order[0]]) std::swap(order[0], order[1]);
    if (a[order[2]][order[2]] > a[order[1]][order[1]]) std::swap(order[1], order[2]);
    if (a[order[1]][order[1]] > a[order[0]][order[0]]) std::swap(order[0], order[1]);

    for (int r = 0; r < 3; ++r) {
        const int idx = order[r];
        vals[r] = a[idx][idx];
        Vec3<double> e(v[0][idx], v[1][idx], v[2][idx]);
        const double ax = std::fabs(e.x), ay = std::fabs(e.y), az = std::fabs(e.z);
        double dominant = e.x;
        if (ay > ax && ay >= az) dominant = e.y;
        else if (az > ax && az > ay) dominant = e.z;
        if (dominant < 0.0) e = -e;
        vecs[r] = e;
    }
}

/// Convert a 3x3 right-handed rotation matrix into a unit quaternion (x, y, z, w).
inline Quatf mat3_to_quat(const Mat3<double>& R) noexcept {
    const double tr = R.m[0][0] + R.m[1][1] + R.m[2][2];
    double x = 0, y = 0, z = 0, w = 1;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        w = 0.25 * s;
        x = (R.m[2][1] - R.m[1][2]) / s;
        y = (R.m[0][2] - R.m[2][0]) / s;
        z = (R.m[1][0] - R.m[0][1]) / s;
    } else if (R.m[0][0] > R.m[1][1] && R.m[0][0] > R.m[2][2]) {
        const double s = std::sqrt(1.0 + R.m[0][0] - R.m[1][1] - R.m[2][2]) * 2.0;
        w = (R.m[2][1] - R.m[1][2]) / s;
        x = 0.25 * s;
        y = (R.m[0][1] + R.m[1][0]) / s;
        z = (R.m[0][2] + R.m[2][0]) / s;
    } else if (R.m[1][1] > R.m[2][2]) {
        const double s = std::sqrt(1.0 + R.m[1][1] - R.m[0][0] - R.m[2][2]) * 2.0;
        w = (R.m[0][2] - R.m[2][0]) / s;
        x = (R.m[0][1] + R.m[1][0]) / s;
        y = 0.25 * s;
        z = (R.m[1][2] + R.m[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + R.m[2][2] - R.m[0][0] - R.m[1][1]) * 2.0;
        w = (R.m[1][0] - R.m[0][1]) / s;
        x = (R.m[0][2] + R.m[2][0]) / s;
        y = (R.m[1][2] + R.m[2][1]) / s;
        z = 0.25 * s;
    }
    return Quatf(static_cast<float>(x), static_cast<float>(y),
                 static_cast<float>(z), static_cast<float>(w)).normalized();
}

/// Diagonalize a symmetric positive-definite 3x3 inertia tensor into principal moments
/// and a right-handed principal-axes rotation (link frame -> principal frame).
inline bool principal_axes_of_inertia(
    const Mat3f& I, Vec3f& principal_out, Quatf& rot_out
) noexcept {
    double max_abs = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(I.m[r][c])) return false;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(I.m[r][c])));
        }
    }
    const double sym_tol = 1e-5 * std::max(max_abs, 1.0);
    if (std::fabs(I.m[0][1] - I.m[1][0]) > sym_tol ||
        std::fabs(I.m[0][2] - I.m[2][0]) > sym_tol ||
        std::fabs(I.m[1][2] - I.m[2][1]) > sym_tol) {
        return false;
    }
    double vals[3];
    Vec3<double> vecs[3];
    sym3_eig_desc(
        I.m[0][0], 0.5 * (I.m[0][1] + I.m[1][0]), 0.5 * (I.m[0][2] + I.m[2][0]),
        I.m[1][1], 0.5 * (I.m[1][2] + I.m[2][1]), I.m[2][2],
        vals, vecs);
    if (vals[0] <= 0.0 || vals[1] <= 0.0 || vals[2] <= 0.0) return false;
    if (dot(cross(vecs[0], vecs[1]), vecs[2]) < 0.0) {
        vecs[2] = -vecs[2];
    }
    const Mat3<double> R = Mat3<double>::from_cols(vecs[0], vecs[1], vecs[2]);
    principal_out = Vec3f(static_cast<float>(vals[0]),
                          static_cast<float>(vals[1]),
                          static_cast<float>(vals[2]));
    rot_out = mat3_to_quat(R);
    return true;
}

/// Exact Steel `SteelD6AngularPair` 2-angular-DOF basis conversion for D6 joints.
/// Converts columns [a0, a1, a0 x a1] through a quaternion to match Newton/Steel.
inline void d6_convert_two_angular_axes(
    const Vec3f& a0, const Vec3f& a1, Vec3f& out0, Vec3f& out1
) noexcept {
    const Vec3f c2 = cross(a0, a1);
    const float m[3][3] = {
        {a0.x, a0.y, a0.z},
        {a1.x, a1.y, a1.z},
        {c2.x, c2.y, c2.z},
    };
    const float trace = m[0][0] + m[1][1] + m[2][2];
    float q[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (trace >= 0.0f) {
        q[0] = m[1][2] - m[2][1];
        q[1] = m[2][0] - m[0][2];
        q[2] = m[0][1] - m[1][0];
        q[3] = 1.0f + trace;
    } else {
        int i = m[1][1] > m[0][0] ? 1 : 0;
        if (m[2][2] > m[i][i]) i = 2;
        const int j = (i + 1) % 3;
        const int k = (i + 2) % 3;
        q[i] = 1.0f + m[i][i] - m[j][j] - m[k][k];
        q[j] = m[i][j] + m[j][i];
        q[k] = m[i][k] + m[k][i];
        q[3] = m[j][k] - m[k][j];
    }
    const Quatf rot = Quatf(q[0], q[1], q[2], q[3]).normalized();
    out0 = rot.act(Vec3f::unit(0));
    out1 = rot.act(Vec3f::unit(1));
}

}  // namespace steel_ref
