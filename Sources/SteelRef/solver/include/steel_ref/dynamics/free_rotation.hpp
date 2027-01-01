// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Port of `_gyroscopic_velocity` in Newton's `newton/_src/solvers/steel/kernels.py`
// (see Documentation/THIRD_PARTY_NOTICES.md).

#pragma once

#include "steel_ref/math/algebra.hpp"

#include <limits>

namespace steel_ref {

/// Gyroscopic predictor for an isolated free body (matches `SteelFreeRotation.swift`).
/// Preserves the effective rotational energy of the torque kick; only the physical inertia
/// contributes a gyroscopic torque.
template <typename S>
inline Vec3<S> gyroscopic_velocity(
    const Vec3<S>& principal,
    const Mat3<S>& effective,
    const Vec3<S>& omega,
    const Vec3<S>& predicted,
    const S& dt
) {
    const S max_diag = ops::max(effective.m[0][0], ops::max(effective.m[1][1], effective.m[2][2]));
    const S scale = ops::one<S>() / max_diag;
    const Mat3<S> a = effective * scale;
    const Vec3<S> physical = principal * scale;
    const Mat3<S> inv = a.inverse();

    Vec3<S> velocity = predicted + dt * (inv * cross(omega, hadamard(physical, omega)));

    if constexpr (!is_traced_v<S>) {
        const S trace_inv = inv.m[0][0] + inv.m[1][1] + inv.m[2][2];
        const S speed = ops::sqrt(ops::max(ops::zero<S>(), dot(velocity, a * velocity) * trace_inv));
        if (!ops::is_finite(speed)) {
            const S nan_val = std::numeric_limits<S>::quiet_NaN();
            return Vec3<S>(nan_val, nan_val, nan_val);
        }
        const S raw_count = ops::ceil(ops::constant<S>(2.0) * ops::abs(dt) * speed);
        const S clamped = ops::min(ops::constant<S>(32.0), ops::max(ops::one<S>(), raw_count));
        const int count = static_cast<int>(clamped);
        const S h = dt / static_cast<S>(count);
        for (int step = 0; step < count; ++step) {
            const Vec3<S> start = velocity;
            const S energy = dot(start, a * start);
            for (int iter = 0; iter < 8; ++iter) {
                const Vec3<S> r = (h * ops::constant<S>(0.25)) * hadamard(physical, start + velocity);
                const Mat3<S> skew = Mat3<S>::skew(r);
                const Vec3<S> next = (a - skew).inverse() * ((a + skew) * start);
                const Vec3<S> change = next - velocity;
                velocity = next;
                if (dot(change, a * change) <= ops::constant<S>(1.0e-12) * energy) {
                    break;
                }
            }
        }
        return velocity;
    } else {
        // Branch-free fixed 4 substeps x 4 fixed-point iterations for tracing.
        const S h = dt * ops::constant<S>(0.25);
        for (int step = 0; step < 4; ++step) {
            const Vec3<S> start = velocity;
            for (int iter = 0; iter < 4; ++iter) {
                const Vec3<S> r = (h * ops::constant<S>(0.25)) * hadamard(physical, start + velocity);
                const Mat3<S> skew = Mat3<S>::skew(r);
                velocity = (a - skew).inverse() * ((a + skew) * start);
            }
        }
        return velocity;
    }
}

}  // namespace steel_ref
