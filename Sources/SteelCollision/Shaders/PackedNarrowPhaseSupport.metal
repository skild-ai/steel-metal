#include <metal_stdlib>
using namespace metal;

// ============================================================================
// The helpers PackedNarrowPhase.metal takes from its consumer, for consumers
// without them: the colored step's quaternion arithmetic and hash
// (SteelMetal/Shaders/Colored/Common.metal), expression for expression, so
// the shared narrow phase computes the same contacts for every solver.
// ============================================================================

static inline float3 rotate(float4 q, float3 v) {
    const float3 u = q.xyz;
    const float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}
static inline float4 conjugate(float4 q) {
    return float4(-q.xyz, q.w);
}
static inline float3 rotate_inverse(float4 q, float3 v) {
    return rotate(conjugate(q), v);
}
static inline float4 multiply(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
static inline float3x3 rotation_matrix(float4 q) {
    return float3x3(rotate(q, float3(1, 0, 0)), rotate(q, float3(0, 1, 0)), rotate(q, float3(0, 0, 1)));
}
static inline uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
