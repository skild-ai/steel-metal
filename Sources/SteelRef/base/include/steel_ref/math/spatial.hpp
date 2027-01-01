// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/algebra.hpp"

namespace steel_ref {

/// 6D spatial vector in Newton Steel convention: (linear, angular).
/// World-aligned and referenced about the articulation's root COM origin.
template <typename S>
struct SpatialVec {
    Vec3<S> lin;
    Vec3<S> ang;

    SpatialVec() : lin(Vec3<S>::zero()), ang(Vec3<S>::zero()) {}
    SpatialVec(const Vec3<S>& l, const Vec3<S>& a) : lin(l), ang(a) {}

    static SpatialVec zero() { return SpatialVec(); }

    S& operator[](int i) noexcept { return i < 3 ? lin[i] : ang[i - 3]; }
    const S& operator[](int i) const noexcept { return i < 3 ? lin[i] : ang[i - 3]; }

    SpatialVec operator-() const { return SpatialVec(-lin, -ang); }
    SpatialVec operator+(const SpatialVec& o) const { return SpatialVec(lin + o.lin, ang + o.ang); }
    SpatialVec operator-(const SpatialVec& o) const { return SpatialVec(lin - o.lin, ang - o.ang); }
    SpatialVec operator*(const S& s) const { return SpatialVec(lin * s, ang * s); }
    SpatialVec& operator+=(const SpatialVec& o) { lin += o.lin; ang += o.ang; return *this; }
    SpatialVec& operator-=(const SpatialVec& o) { lin -= o.lin; ang -= o.ang; return *this; }

    S dot(const SpatialVec& o) const {
        return steel_ref::dot(lin, o.lin) + steel_ref::dot(ang, o.ang);
    }

    /// Motion cross product a x_m b.
    SpatialVec cross_motion(const SpatialVec& b) const {
        return SpatialVec(
            cross(ang, b.lin) + cross(lin, b.ang),
            cross(ang, b.ang));
    }

    /// Dual (force) cross product a x* b.
    SpatialVec cross_force(const SpatialVec& b) const {
        return SpatialVec(
            cross(ang, b.lin),
            cross(ang, b.ang) + cross(lin, b.lin));
    }

    /// Translate a world-aligned twist by d = p_dest - p_src.
    SpatialVec twist_translated(const Vec3<S>& d) const {
        return SpatialVec(lin + cross(ang, d), ang);
    }
};

template <typename S>
inline SpatialVec<S> operator*(const S& s, const SpatialVec<S>& v) {
    return SpatialVec<S>(s * v.lin, s * v.ang);
}

/// Composite rigid inertia stored about its own center of mass.
/// Parallel-axis merges add strictly PSD terms and avoid m*r^2 cancellation.
template <typename S>
struct CompositeInertia {
    S mass{};
    Vec3<S> center;
    Mat3<S> rotational;

    CompositeInertia() : mass(ops::zero<S>()), center(Vec3<S>::zero()), rotational(Mat3<S>::zero()) {}
    CompositeInertia(const S& m, const Vec3<S>& c, const Mat3<S>& rot)
        : mass(m), center(c), rotational(rot) {}

    static CompositeInertia zero() { return CompositeInertia(); }

    CompositeInertia operator+(const CompositeInertia& b) const {
        const S total = mass + b.mass;
        const auto pos = ops::gt(total, ops::zero<S>());
        const S safe_total = ops::select(pos, total, ops::one<S>());
        const S frac = ops::select(pos, b.mass / safe_total, ops::zero<S>());
        const Vec3<S> d = b.center - center;
        Mat3<S> shift;
        shift.m[0][0] = d.y * d.y + d.z * d.z;
        shift.m[0][1] = -d.x * d.y;
        shift.m[0][2] = -d.x * d.z;
        shift.m[1][0] = -d.x * d.y;
        shift.m[1][1] = d.x * d.x + d.z * d.z;
        shift.m[1][2] = -d.y * d.z;
        shift.m[2][0] = -d.x * d.z;
        shift.m[2][1] = -d.y * d.z;
        shift.m[2][2] = d.x * d.x + d.y * d.y;
        return CompositeInertia(
            total,
            center + frac * d,
            rotational + b.rotational + (mass * frac) * shift);
    }

    CompositeInertia& operator+=(const CompositeInertia& b) {
        *this = *this + b;
        return *this;
    }
};

/// Symmetric 6x6 spatial inertia [[A, B], [B^T, C]].
template <typename S>
struct SpatialMatrix {
    Mat3<S> a, b, bt, c;

    SpatialMatrix() = default;
    SpatialMatrix(const Mat3<S>& a_, const Mat3<S>& b_, const Mat3<S>& bt_, const Mat3<S>& c_)
        : a(a_), b(b_), bt(bt_), c(c_) {}

    static SpatialMatrix from_body(const S& mass, const Vec3<S>& principal) {
        return SpatialMatrix(
            Mat3<S>::diagonal(Vec3<S>::splat(mass)),
            Mat3<S>::zero(),
            Mat3<S>::zero(),
            Mat3<S>::diagonal(principal));
    }

    SpatialVec<S> operator*(const SpatialVec<S>& v) const {
        return SpatialVec<S>(a * v.lin + b * v.ang, bt * v.lin + c * v.ang);
    }

    SpatialMatrix transformed(const Transform<S>& t) const {
        const Transform<S> ti = t.inverse();
        const Mat3<S> R = ti.rot.to_mat3();
        const Mat3<S> Sk = Mat3<S>::skew(ti.pos) * R;
        const Mat3<S> AR = a * R;
        const Mat3<S> AS_BR = a * Sk + b * R;
        const Mat3<S> BtR = bt * R;
        const Mat3<S> BtS_CR = bt * Sk + c * R;
        const Mat3<S> Rt = R.transpose();
        const Mat3<S> St = Sk.transpose();
        return SpatialMatrix(
            Rt * AR,
            Rt * AS_BR,
            St * AR + Rt * BtR,
            St * AS_BR + Rt * BtS_CR);
    }
};

using SpatialVecf = SpatialVec<float>;
using SpatialVecd = SpatialVec<double>;
using CompositeInertiaf = CompositeInertia<float>;
using CompositeInertiad = CompositeInertia<double>;

}  // namespace steel_ref
