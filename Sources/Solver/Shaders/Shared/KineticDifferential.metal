// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

namespace kinetic_differential {
// The tangent scalar is a first-order jet (value, derivative).
struct Scalar {
    float value, tangent;
    Scalar() thread = default;
    Scalar(float x) thread : value(x), tangent(0) {}
    Scalar(float x, float dx) thread : value(x), tangent(dx) {}
};
inline Scalar operator+(Scalar a, Scalar b) {
    return {a.value + b.value, a.tangent + b.tangent};
}
inline Scalar operator-(Scalar a, Scalar b) {
    return {a.value - b.value, a.tangent - b.tangent};
}
inline Scalar operator-(Scalar a) {
    return {-a.value, -a.tangent};
}
inline Scalar operator*(Scalar a, Scalar b) {
    return {a.value * b.value, a.value * b.tangent + a.tangent * b.value};
}
inline Scalar operator/(Scalar a, Scalar b) {
    float v = a.value / b.value;
    return {v, (a.tangent - v * b.tangent) / b.value};
}
inline void operator+=(thread Scalar& a, Scalar b) {
    a = a + b;
}
inline void operator-=(thread Scalar& a, Scalar b) {
    a = a - b;
}
inline void operator*=(thread Scalar& a, Scalar b) {
    a = a * b;
}
inline void operator/=(thread Scalar& a, Scalar b) {
    a = a / b;
}
inline bool operator<(Scalar a, Scalar b) {
    return a.value < b.value;
}
inline bool operator>(Scalar a, Scalar b) {
    return a.value > b.value;
}
inline bool operator<=(Scalar a, Scalar b) {
    return a.value <= b.value;
}
inline bool operator>=(Scalar a, Scalar b) {
    return a.value >= b.value;
}
inline bool operator==(Scalar a, Scalar b) {
    return a.value == b.value;
}
inline bool operator!=(Scalar a, Scalar b) {
    return a.value != b.value;
}
inline Scalar sqrt(Scalar a) {
    float r = metal::sqrt(a.value);
    return {r, r > 0 ? a.tangent / (2 * r) : 0};
}
inline Scalar sin(Scalar a) {
    return {metal::sin(a.value), metal::cos(a.value) * a.tangent};
}
inline Scalar cos(Scalar a) {
    return {metal::cos(a.value), -metal::sin(a.value) * a.tangent};
}
inline Scalar abs(Scalar a) {
    return {metal::abs(a.value), metal::sign(a.value) * a.tangent};
}
inline Scalar max(Scalar a, Scalar b) {
    return a.value >= b.value ? a : b;
}
inline Scalar min(Scalar a, Scalar b) {
    return a.value <= b.value ? a : b;
}
inline Scalar clamp(Scalar a, Scalar l, Scalar h) {
    return min(h, max(a, l));
}
inline Scalar pow(Scalar a, float b) {
    return {metal::pow(a.value, b), b * metal::pow(a.value, b - 1.f) * a.tangent};
}
inline bool isfinite(Scalar a) {
    return metal::isfinite(a.value);
}
inline Scalar atan2(Scalar a, Scalar b) {
    return {metal::atan2(a.value, b.value),
            (b.value * a.tangent - a.value * b.tangent) / (a.value * a.value + b.value * b.value)};
}
inline Scalar operator*(float a, Scalar b) {
    return Scalar(a) * b;
}
inline Scalar operator*(Scalar a, float b) {
    return a * Scalar(b);
}
inline Scalar operator/(float a, Scalar b) {
    return Scalar(a) / b;
}
inline Scalar operator/(Scalar a, float b) {
    return a / Scalar(b);
}
inline void operator+=(device Scalar& a, Scalar b) {
    Scalar old = a;
    a = old + b;
}
struct Vector {
    Scalar x, y, z;
    Vector() thread = default;
    explicit Vector(float s) thread : x(s), y(s), z(s) {}
    Vector(float3 v) thread : x(v.x), y(v.y), z(v.z) {}
    Vector(Scalar a, Scalar b, Scalar c) thread : x(a), y(b), z(c) {}
    Scalar operator[](int i) const thread { return i == 0 ? x : i == 1 ? y : z; }
    thread Scalar& operator[](int i) thread { return i == 0 ? x : i == 1 ? y : z; }
};
inline Vector operator+(Vector a, Vector b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vector operator-(Vector a, Vector b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vector operator-(Vector a) {
    return {-a.x, -a.y, -a.z};
}
inline Vector operator*(Scalar a, Vector b) {
    return {a * b.x, a * b.y, a * b.z};
}
inline Vector operator*(Vector a, Scalar b) {
    return b * a;
}
inline Vector operator*(Vector a, Vector b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline Vector operator/(Vector a, Scalar b) {
    return {a.x / b, a.y / b, a.z / b};
}
inline void operator+=(thread Vector& a, Vector b) {
    a = a + b;
}
inline void operator-=(thread Vector& a, Vector b) {
    a = a - b;
}
inline Vector operator*(float a, Vector b) {
    return Scalar(a) * b;
}
inline Vector operator*(Vector a, float b) {
    return Scalar(b) * a;
}
inline Vector operator*(float3 a, Scalar b) {
    return Vector(a) * b;
}
inline Vector operator/(Vector a, float b) {
    return a / Scalar(b);
}
inline Scalar dot(Vector a, Vector b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vector cross(Vector a, Vector b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Scalar length(Vector a) {
    return sqrt(dot(a, a));
}
struct Vector4 {
    Vector xyz;
    Scalar w;
    Vector4() thread = default;
    explicit Vector4(float v) thread : xyz(v), w(v) {}
    Vector4(float4 v) thread : xyz(v.xyz), w(v.w) {}
    Vector4(Scalar a, Scalar b, Scalar c, Scalar d) thread : xyz(a, b, c), w(d) {}
    Vector4(Vector v, Scalar s) thread : xyz(v), w(s) {}
    Scalar operator[](int i) const thread { return i == 3 ? w : xyz[i]; }
};
inline Vector4 operator+(Vector4 a, Vector4 b) {
    return {a.xyz + b.xyz, a.w + b.w};
}
inline Vector4 operator-(Vector4 a) {
    return {-a.xyz, -a.w};
}
inline Vector4 operator*(Scalar a, Vector4 b) {
    return {a * b.xyz, a * b.w};
}
inline Vector4 operator*(float a, Vector4 b) {
    return Scalar(a) * b;
}
inline Vector4 operator/(Vector4 a, Scalar b) {
    return {a.xyz / b, a.w / b};
}
inline void operator+=(thread Vector4& a, Vector4 b) {
    a = a + b;
}
inline Scalar dot(Vector4 a, Vector4 b) {
    return dot(a.xyz, b.xyz) + a.w * b.w;
}
inline Vector4 normalize(Vector4 a) {
    return a / sqrt(dot(a.xyz, a.xyz) + a.w * a.w);
}
inline Vector qrot(Vector4 q, Vector v) {
    return 2 * dot(q.xyz, v) * q.xyz + (q.w * q.w - dot(q.xyz, q.xyz)) * v + 2 * q.w * cross(q.xyz, v);
}
inline Vector4 qmul(Vector4 a, Vector4 b) {
    return {a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)};
}
inline Vector4 qconj(Vector4 a) {
    return {-a.xyz, a.w};
}
struct Frame {
    Vector4 p, q;
    Frame() thread = default;
    Frame(Vector4 p, Vector4 q) thread : p(p), q(q) {}
    Frame(XForm x) thread : p(x.p), q(x.q) {}
};
inline Frame xmul(Frame a, Frame b) {
    return {Vector4(qrot(a.q, b.p.xyz) + a.p.xyz, 0), qmul(a.q, b.q)};
}
inline Frame xinv(Frame t) {
    Vector4 r = qconj(t.q);
    return {Vector4(qrot(r, -t.p.xyz), 0), r};
}
inline Vector xpoint(Frame t, Vector p) {
    return t.p.xyz + qrot(t.q, p);
}
struct Matrix {
    Vector col[3];
    Matrix() thread = default;
    explicit Matrix(float diag) thread : col{Vector(diag, 0, 0), Vector(0, diag, 0), Vector(0, 0, diag)} {}
    Matrix(Vector a, Vector b, Vector c) thread : col{a, b, c} {}
    Vector operator[](int i) const thread { return col[i]; }
    thread Vector& operator[](int i) thread { return col[i]; }
};
inline Matrix operator+(Matrix a, Matrix b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Matrix operator*(Matrix a, Scalar s) {
    return {s * a[0], s * a[1], s * a[2]};
}
inline Matrix operator*(Matrix a, float s) {
    return a * Scalar(s);
}
inline Vector operator*(Matrix a, Vector b) {
    return b.x * a[0] + b.y * a[1] + b.z * a[2];
}
inline Matrix operator*(Matrix a, Matrix b) {
    return {a * b[0], a * b[1], a * b[2]};
}
inline Matrix transpose(Matrix a) {
    return {Vector(a[0].x, a[1].x, a[2].x), Vector(a[0].y, a[1].y, a[2].y), Vector(a[0].z, a[1].z, a[2].z)};
}
} // namespace kinetic_differential
