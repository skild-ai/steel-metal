// Row-major MLX arrays at the boundary, column-major Metal matrices in registers.
struct LinkMotion {
    float3 p;
    float3x3 R;
    float3 v;
    float3 w;
};

template<typename P> inline float3 load3(P a) {
    return float3(a[0], a[1], a[2]);
}
template<typename P> inline float3x3 loadR(P a) {
    return transpose(float3x3(load3(a), load3(a + 3), load3(a + 6)));
}
template<typename P> inline LinkMotion loadMotion(P a) {
    return {load3(a), loadR(a + 3), load3(a + 12), load3(a + 15)};
}
inline void store3(device float* out, float3 x) {
    out[0] = x.x; out[1] = x.y; out[2] = x.z;
}
inline void storeMotion(device float* out, LinkMotion x) {
    store3(out, x.p);
    float3x3 rows = transpose(x.R);
    for (int i = 0; i < 3; ++i) store3(out + 3 + 3 * i, rows[i]);
    store3(out + 12, x.v); store3(out + 15, x.w);
}
inline float3x3 outer3(float3 x, float3 y) {
    return float3x3(x * y.x, x * y.y, x * y.z);
}
inline float3x3 skew3(float3 a) {
    return float3x3(float3(0, a.z, -a.y), float3(-a.z, 0, a.x), float3(a.y, -a.x, 0));
}
inline float3x3 rotation(float3 a, float c, float s) {
    return float3x3(c) + outer3(a, a) * (1 - c) + skew3(a) * s;
}
inline float3x3 rotationDerivative(float3 a, float c, float s) {
    return (outer3(a, a) - float3x3(1.0f)) * s + skew3(a) * c;
}
inline float inner3(float3x3 a, float3x3 b) {
    return dot(a[0], b[0]) + dot(a[1], b[1]) + dot(a[2], b[2]);
}
