// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/scalar.hpp"

namespace steel_ref {

// ── Vec2 ───────────────────────────────────────────────────────────────────

template <typename S>
struct Vec2 {
    S x{}, y{};

    Vec2() : x(ops::zero<S>()), y(ops::zero<S>()) {}
    Vec2(const S& x_, const S& y_) : x(x_), y(y_) {}

    static Vec2 zero() { return Vec2(ops::zero<S>(), ops::zero<S>()); }

    S& operator[](int i) noexcept { return i == 0 ? x : y; }
    const S& operator[](int i) const noexcept { return i == 0 ? x : y; }

    Vec2 operator-() const { return Vec2(-x, -y); }
    Vec2 operator+(const Vec2& o) const { return Vec2(x + o.x, y + o.y); }
    Vec2 operator-(const Vec2& o) const { return Vec2(x - o.x, y - o.y); }
    Vec2 operator*(const S& s) const { return Vec2(x * s, y * s); }
    Vec2 operator/(const S& s) const { return Vec2(x / s, y / s); }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(const S& s) { x *= s; y *= s; return *this; }
};

template <typename S>
inline Vec2<S> operator*(const S& s, const Vec2<S>& v) { return Vec2<S>(s * v.x, s * v.y); }

template <typename S>
inline S dot(const Vec2<S>& a, const Vec2<S>& b) { return a.x * b.x + a.y * b.y; }

template <typename S>
inline S cross2(const Vec2<S>& a, const Vec2<S>& b) { return a.x * b.y - a.y * b.x; }

template <typename S>
inline S length_sq(const Vec2<S>& v) { return dot(v, v); }

template <typename S>
inline S length(const Vec2<S>& v) { return ops::sqrt(length_sq(v)); }

// ── Vec3 ───────────────────────────────────────────────────────────────────

template <typename S>
struct Vec3 {
    S x{}, y{}, z{};

    Vec3() : x(ops::zero<S>()), y(ops::zero<S>()), z(ops::zero<S>()) {}
    Vec3(const S& x_, const S& y_, const S& z_) : x(x_), y(y_), z(z_) {}

    static Vec3 zero() { return Vec3(ops::zero<S>(), ops::zero<S>(), ops::zero<S>()); }
    static Vec3 splat(const S& v) { return Vec3(v, v, v); }
    static Vec3 unit(int axis) {
        return Vec3(
            axis == 0 ? ops::one<S>() : ops::zero<S>(),
            axis == 1 ? ops::one<S>() : ops::zero<S>(),
            axis == 2 ? ops::one<S>() : ops::zero<S>());
    }

    template <typename T>
    static Vec3 from_concrete(const Vec3<T>& v) {
        return Vec3(ops::constant<S>(static_cast<double>(v.x)),
                    ops::constant<S>(static_cast<double>(v.y)),
                    ops::constant<S>(static_cast<double>(v.z)));
    }

    S& operator[](int i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    const S& operator[](int i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    Vec3 operator-() const { return Vec3(-x, -y, -z); }
    Vec3 operator+(const Vec3& o) const { return Vec3(x + o.x, y + o.y, z + o.z); }
    Vec3 operator-(const Vec3& o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    Vec3 operator*(const S& s) const { return Vec3(x * s, y * s, z * s); }
    Vec3 operator/(const S& s) const { return Vec3(x / s, y / s, z / s); }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(const S& s) { x *= s; y *= s; z *= s; return *this; }
    Vec3& operator/=(const S& s) { x /= s; y /= s; z /= s; return *this; }
};

template <typename S>
inline Vec3<S> operator*(const S& s, const Vec3<S>& v) { return Vec3<S>(s * v.x, s * v.y, s * v.z); }

template <typename S>
inline Vec3<S> hadamard(const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(a.x * b.x, a.y * b.y, a.z * b.z);
}

template <typename S>
inline Vec3<S> cwise_div(const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(a.x / b.x, a.y / b.y, a.z / b.z);
}

template <typename S>
inline Vec3<S> cwise_min(const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(ops::min(a.x, b.x), ops::min(a.y, b.y), ops::min(a.z, b.z));
}

template <typename S>
inline Vec3<S> cwise_max(const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(ops::max(a.x, b.x), ops::max(a.y, b.y), ops::max(a.z, b.z));
}

template <typename S>
inline Vec3<S> cwise_abs(const Vec3<S>& v) {
    return Vec3<S>(ops::abs(v.x), ops::abs(v.y), ops::abs(v.z));
}

template <typename S>
inline Vec3<S> cwise_clamp(const Vec3<S>& v, const Vec3<S>& lo, const Vec3<S>& hi) {
    return cwise_min(cwise_max(v, lo), hi);
}

template <typename S>
inline S max_comp(const Vec3<S>& v) {
    return ops::max(ops::max(v.x, v.y), v.z);
}

template <typename S>
inline S min_comp(const Vec3<S>& v) {
    return ops::min(ops::min(v.x, v.y), v.z);
}

template <typename S>
inline S dot(const Vec3<S>& a, const Vec3<S>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename S>
inline Vec3<S> cross(const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

template <typename S>
inline S length_sq(const Vec3<S>& v) { return dot(v, v); }

template <typename S>
inline S length(const Vec3<S>& v) { return ops::sqrt(length_sq(v)); }

template <typename S>
inline Vec3<S> select(const BoolOf<S>& cond, const Vec3<S>& a, const Vec3<S>& b) {
    return Vec3<S>(ops::select(cond, a.x, b.x),
                   ops::select(cond, a.y, b.y),
                   ops::select(cond, a.z, b.z));
}

template <typename S>
inline Vec3<S> normalized_or(const Vec3<S>& v, const Vec3<S>& fallback, double eps_sq = 1e-24) {
    const S len2 = length_sq(v);
    if constexpr (!is_traced_v<S>) {
        if (ops::is_finite(len2) && len2 > ops::constant<S>(eps_sq)) {
            return v * (ops::one<S>() / ops::sqrt(len2));
        }
        return fallback;
    } else {
        const auto valid = ops::gt(len2, ops::constant<S>(eps_sq));
        const S inv = ops::one<S>() / ops::sqrt(ops::select(valid, len2, ops::one<S>()));
        return select(valid, v * inv, fallback);
    }
}

template <typename S>
inline Vec3<S> normalized(const Vec3<S>& v) {
    return v * (ops::one<S>() / length(v));
}

template <typename S>
inline bool is_finite_vec(const Vec3<S>& v) noexcept {
    return ops::is_finite(v.x) && ops::is_finite(v.y) && ops::is_finite(v.z);
}

// ── Mat3 (row-major: m[row][col]) ──────────────────────────────────────────

template <typename S>
struct Mat3 {
    S m[3][3];

    Mat3() {
        const S z = ops::zero<S>();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) m[r][c] = z;
    }

    static Mat3 zero() { return Mat3(); }

    static Mat3 identity() {
        Mat3 r;
        const S one = ops::one<S>();
        r.m[0][0] = one; r.m[1][1] = one; r.m[2][2] = one;
        return r;
    }

    static Mat3 diagonal(const Vec3<S>& d) {
        Mat3 r;
        r.m[0][0] = d.x; r.m[1][1] = d.y; r.m[2][2] = d.z;
        return r;
    }

    static Mat3 from_rows(const Vec3<S>& r0, const Vec3<S>& r1, const Vec3<S>& r2) {
        Mat3 r;
        r.m[0][0] = r0.x; r.m[0][1] = r0.y; r.m[0][2] = r0.z;
        r.m[1][0] = r1.x; r.m[1][1] = r1.y; r.m[1][2] = r1.z;
        r.m[2][0] = r2.x; r.m[2][1] = r2.y; r.m[2][2] = r2.z;
        return r;
    }

    static Mat3 from_cols(const Vec3<S>& c0, const Vec3<S>& c1, const Vec3<S>& c2) {
        Mat3 r;
        r.m[0][0] = c0.x; r.m[0][1] = c1.x; r.m[0][2] = c2.x;
        r.m[1][0] = c0.y; r.m[1][1] = c1.y; r.m[1][2] = c2.y;
        r.m[2][0] = c0.z; r.m[2][1] = c1.z; r.m[2][2] = c2.z;
        return r;
    }

    /// Skew matrix satisfying skew(v) * u == cross(v, u).
    static Mat3 skew(const Vec3<S>& v) {
        Mat3 r;
        const S z = ops::zero<S>();
        r.m[0][0] = z;    r.m[0][1] = -v.z; r.m[0][2] = v.y;
        r.m[1][0] = v.z;  r.m[1][1] = z;    r.m[1][2] = -v.x;
        r.m[2][0] = -v.y; r.m[2][1] = v.x;  r.m[2][2] = z;
        return r;
    }

    Vec3<S> row(int r) const { return Vec3<S>(m[r][0], m[r][1], m[r][2]); }
    Vec3<S> col(int c) const { return Vec3<S>(m[0][c], m[1][c], m[2][c]); }

    Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[j][i];
        return r;
    }

    Mat3 operator+(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }

    Mat3 operator-(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }

    Mat3 operator*(const S& s) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] * s;
        return r;
    }

    Vec3<S> operator*(const Vec3<S>& v) const {
        return Vec3<S>(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z);
    }

    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][0] * o.m[0][j] + m[i][1] * o.m[1][j] + m[i][2] * o.m[2][j];
        return r;
    }

    S determinant() const {
        const S c0 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        const S c1 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
        const S c2 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        return m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2;
    }

    Mat3 inverse() const {
        const S c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        const S c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
        const S c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        const S det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
        const S inv = ops::one<S>() / det;
        Mat3 r;
        r.m[0][0] = c00 * inv;
        r.m[1][0] = c01 * inv;
        r.m[2][0] = c02 * inv;
        r.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv;
        r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv;
        r.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv;
        r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv;
        r.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv;
        r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv;
        return r;
    }
};

template <typename S>
inline Mat3<S> operator*(const S& s, const Mat3<S>& m) { return m * s; }

// ── Quat (x, y, z, w) — exact Steel & Newton storage order ─────────────────

template <typename S>
struct Quat {
    S x{}, y{}, z{}, w{};

    Quat() : x(ops::zero<S>()), y(ops::zero<S>()), z(ops::zero<S>()), w(ops::one<S>()) {}
    Quat(const S& x_, const S& y_, const S& z_, const S& w_) : x(x_), y(y_), z(z_), w(w_) {}

    static Quat identity() { return Quat(); }

    template <typename T>
    static Quat from_concrete(const Quat<T>& q) {
        return Quat(ops::constant<S>(static_cast<double>(q.x)),
                    ops::constant<S>(static_cast<double>(q.y)),
                    ops::constant<S>(static_cast<double>(q.z)),
                    ops::constant<S>(static_cast<double>(q.w)));
    }

    static Quat from_axis_angle(const Vec3<S>& axis, const S& angle) {
        const S half = ops::constant<S>(0.5) * angle;
        const S s = ops::sin(half);
        const S c = ops::cos(half);
        return Quat(axis.x * s, axis.y * s, axis.z * s, c);
    }

    Vec3<S> imag() const { return Vec3<S>(x, y, z); }
    const S& real() const noexcept { return w; }

    S norm_sq() const { return x * x + y * y + z * z + w * w; }

    Quat conjugate() const { return Quat(-x, -y, -z, w); }
    Quat inverse() const {
        const S n2 = norm_sq();
        const S inv = ops::one<S>() / n2;
        return Quat(-x * inv, -y * inv, -z * inv, w * inv);
    }

    Quat normalized() const {
        const S n2 = norm_sq();
        if constexpr (!is_traced_v<S>) {
            if (ops::is_finite(n2) && n2 > ops::constant<S>(1e-24)) {
                const S inv = ops::one<S>() / ops::sqrt(n2);
                return Quat(x * inv, y * inv, z * inv, w * inv);
            }
            return identity();
        } else {
            const auto valid = ops::gt(n2, ops::constant<S>(1e-24));
            const S inv = ops::one<S>() / ops::sqrt(ops::select(valid, n2, ops::one<S>()));
            return Quat(
                ops::select(valid, x * inv, ops::zero<S>()),
                ops::select(valid, y * inv, ops::zero<S>()),
                ops::select(valid, z * inv, ops::zero<S>()),
                ops::select(valid, w * inv, ops::one<S>()));
        }
    }

    Quat operator+(const Quat& o) const { return Quat(x + o.x, y + o.y, z + o.z, w + o.w); }
    Quat operator*(const S& s) const { return Quat(x * s, y * s, z * s, w * s); }

    Quat operator*(const Quat& o) const {
        return Quat(
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
            w * o.w - x * o.x - y * o.y - z * o.z);
    }

    /// Rotate vector v by unit quaternion q.
    Vec3<S> act(const Vec3<S>& v) const {
        const Vec3<S> qv(x, y, z);
        const Vec3<S> t = ops::constant<S>(2.0) * cross(qv, v);
        return v + w * t + cross(qv, t);
    }

    /// Rotate vector v by inverse (conjugate) of unit quaternion q.
    Vec3<S> act_inv(const Vec3<S>& v) const {
        const Vec3<S> qv(-x, -y, -z);
        const Vec3<S> t = ops::constant<S>(2.0) * cross(qv, v);
        return v + w * t + cross(qv, t);
    }

    Mat3<S> to_mat3() const {
        const S two = ops::constant<S>(2.0);
        const S one = ops::one<S>();
        const S xx = x * x, yy = y * y, zz = z * z;
        const S xy = x * y, xz = x * z, yz = y * z;
        const S wx = w * x, wy = w * y, wz = w * z;
        Mat3<S> R;
        R.m[0][0] = one - two * (yy + zz);
        R.m[0][1] = two * (xy - wz);
        R.m[0][2] = two * (xz + wy);
        R.m[1][0] = two * (xy + wz);
        R.m[1][1] = one - two * (xx + zz);
        R.m[1][2] = two * (yz - wx);
        R.m[2][0] = two * (xz - wy);
        R.m[2][1] = two * (yz + wx);
        R.m[2][2] = one - two * (xx + yy);
        return R;
    }
};

template <typename S>
inline Quat<S> select(const BoolOf<S>& cond, const Quat<S>& a, const Quat<S>& b) {
    return Quat<S>(ops::select(cond, a.x, b.x),
                   ops::select(cond, a.y, b.y),
                   ops::select(cond, a.z, b.z),
                   ops::select(cond, a.w, b.w));
}

/// First-order Newton/Steel quaternion integration: normalize(r + 0.5 * (w, 0) * r * dt).
template <typename S>
inline Quat<S> rotation_step(const Quat<S>& r, const Vec3<S>& w, const S& dt) {
    const Quat<S> dq = Quat<S>(w.x, w.y, w.z, ops::zero<S>()) * r * (ops::constant<S>(0.5) * dt);
    return (r + dq).normalized();
}

// ── Transform (position, rotation) ─────────────────────────────────────────

template <typename S>
struct Transform {
    Vec3<S> pos;
    Quat<S> rot;

    Transform() : pos(Vec3<S>::zero()), rot(Quat<S>::identity()) {}
    Transform(const Vec3<S>& p, const Quat<S>& r) : pos(p), rot(r) {}

    static Transform identity() { return Transform(); }

    template <typename T>
    static Transform from_concrete(const Transform<T>& t) {
        return Transform(Vec3<S>::from_concrete(t.pos), Quat<S>::from_concrete(t.rot));
    }

    Transform operator*(const Transform& o) const {
        if constexpr (std::is_same_v<S, float>) {
            const double qx = rot.x, qy = rot.y, qz = rot.z, qw = rot.w;
            const double vx = o.pos.x, vy = o.pos.y, vz = o.pos.z;
            const double tx = 2.0 * (qy * vz - qz * vy);
            const double ty = 2.0 * (qz * vx - qx * vz);
            const double tz = 2.0 * (qx * vy - qy * vx);
            const Vec3<float> p(
                static_cast<float>(vx + qw * tx + (qy * tz - qz * ty) + static_cast<double>(pos.x)),
                static_cast<float>(vy + qw * ty + (qz * tx - qx * tz) + static_cast<double>(pos.y)),
                static_cast<float>(vz + qw * tz + (qx * ty - qy * tx) + static_cast<double>(pos.z)));
            return Transform(p, (rot * o.rot).normalized());
        } else {
            return Transform(rot.act(o.pos) + pos, (rot * o.rot).normalized());
        }
    }

    Transform inverse() const {
        const Quat<S> inv_r = rot.conjugate();
        return Transform(inv_r.act(-pos), inv_r);
    }

    Vec3<S> point(const Vec3<S>& p) const {
        if constexpr (std::is_same_v<S, float>) {
            const double qx = rot.x, qy = rot.y, qz = rot.z, qw = rot.w;
            const double vx = p.x, vy = p.y, vz = p.z;
            const double tx = 2.0 * (qy * vz - qz * vy);
            const double ty = 2.0 * (qz * vx - qx * vz);
            const double tz = 2.0 * (qx * vy - qy * vx);
            return Vec3<float>(
                static_cast<float>(vx + qw * tx + (qy * tz - qz * ty) + static_cast<double>(pos.x)),
                static_cast<float>(vy + qw * ty + (qz * tx - qx * tz) + static_cast<double>(pos.y)),
                static_cast<float>(vz + qw * tz + (qx * ty - qy * tx) + static_cast<double>(pos.z)));
        } else {
            return rot.act(p) + pos;
        }
    }
    Vec3<S> vector(const Vec3<S>& v) const { return rot.act(v); }
    Vec3<S> inv_point(const Vec3<S>& p) const { return rot.act_inv(p - pos); }
};

/// Exact Steel solver tangent basis:
///   ref = |n.z| < 0.9 ? (0,0,1) : (1,0,0); t0 = normalize(ref x n); t1 = n x t0.
template <typename S>
inline void tangent_basis(const Vec3<S>& n, Vec3<S>& t0, Vec3<S>& t1) {
    const auto use_z = ops::lt(ops::abs(n.z), ops::constant<S>(0.9));
    const Vec3<S> ref = select(use_z, Vec3<S>::unit(2), Vec3<S>::unit(0));
    t0 = normalized_or(cross(ref, n), Vec3<S>::unit(0));
    t1 = cross(n, t0);
}

/// Exact `Math.swift::orthonormalBasis(n)` used by collision narrowphase:
///   t1 = normalize(|n.x| > |n.z| ? (-n.y, n.x, 0) : (0, -n.z, n.y)); t2 = cross(n, t1).
template <typename S>
inline void orthonormal_basis(const Vec3<S>& n, Vec3<S>& t1, Vec3<S>& t2) {
    const auto use_x = ops::gt(ops::abs(n.x), ops::abs(n.z));
    const Vec3<S> raw = select(use_x,
                               Vec3<S>(-n.y, n.x, ops::zero<S>()),
                               Vec3<S>(ops::zero<S>(), -n.z, n.y));
    t1 = normalized_or(raw, Vec3<S>::unit(0), 1e-30);
    t2 = cross(n, t1);
}

using Vec2f = Vec2<float>;
using Vec3f = Vec3<float>;
using Vec3d = Vec3<double>;
using Mat3f = Mat3<float>;
using Mat3d = Mat3<double>;
using Quatf = Quat<float>;
using Quatd = Quat<double>;
using Transformf = Transform<float>;
using Transformd = Transform<double>;

}  // namespace steel_ref
