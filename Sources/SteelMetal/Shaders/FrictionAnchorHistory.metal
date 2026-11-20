#include <metal_stdlib>
using namespace metal;

// Newton friction_patches.py: _build, _pose_motion, _carried_displacement and
// finish_patch_impulses. Inputs are in a consistent pair orientation and world frame.
namespace friction_anchor {
constant constexpr float normal_cosine = 0.995f;
constant constexpr float plane_offset = 0.02f;
constant constexpr float radius_squared = 4.0f;
constant constexpr float minimum_radius = 1.0e-4f;
constant constexpr float two_anchor_span_squared = 1.0e-8f;
constant constexpr float isotropic_spread = 1.0e-6f;
constant constexpr float support_edge_fraction = 0.05f;
constant constexpr float support_edge_minimum = 1.0e-5f;
constant constexpr float touch_tolerance = 0.01f;
constant constexpr float support_gap_slack = 1.0e-5f;

inline float3 motion(float3 old_position, float4 old_q, float3 position, float4 q, float3 point) {
    if (all(old_position == position) && all(old_q == q)) return 0;
    float3 v = old_q.w * q.xyz - q.w * old_q.xyz - cross(q.xyz, old_q.xyz);
    float w = dot(q, old_q);
    if (w < 0) { v = -v; w = -w; }
    const float sine = length(v);
    float3 angular = 2.0f * v;
    const float3 translation = position - old_position;
    float3 linear = translation;
    if (sine > 1.0e-6f) {
        const float half_angle = atan2(sine, w);
        const float3 axis = v / sine;
        angular = (2.0f * half_angle) * axis;
        const float scale = half_angle * w / sine;
        linear = scale * translation + (1.0f - scale) * dot(axis, translation) * axis;
    }
    return linear + cross(angular, point - 0.5f * (old_position + position));
}

inline float3 transport(float3 error, float3 old_normal, float3 normal) {
    const float cosine = dot(old_normal, normal);
    if (cosine > 0) {
        const float3 axis = cross(old_normal, normal), turn = cross(axis, error);
        error += turn + cross(axis, turn) / (1.0f + cosine);
    }
    return error;
}

inline float3 tangent(float3 v, float3 n) { return v - n * dot(n, v); }

inline bool within_support(float gap, float current_gap, float support_limit, float r, bool carry_only) {
    const float slack = support_gap_slack * r;
    return gap <= max(current_gap, support_limit) + slack
        && !(carry_only && current_gap > touch_tolerance * r && gap < current_gap - slack);
}

inline bool nearby(float3 separation, float3 offset, float3 normal, float distance, float best, float r) {
    return distance < best && distance <= radius_squared * r * r
        && abs(dot(separation, normal)) <= 0.1f * r && abs(dot(offset, normal)) <= 0.05f * r;
}

inline bool carries(float3 error, float3 motion, float3 n, float r) {
    return length_squared(tangent(error + motion, n)) <= 0.01f * r * r;
}

// Two samples define the translation and twist of a planar rigid spring field.
// Evaluate it at the new contact location when the footprint changes.
inline float3 resample(float3 error, float3 other_error, float3 center, float3 other_center,
                       float3 location, float3 normal, float r) {
    const float3 span = tangent(other_center - center, normal);
    const float span_sq = length_squared(span);
    if (span_sq <= two_anchor_span_squared * r * r) return error;
    const float spin = dot(other_error - error, cross(normal, span)) / span_sq;
    return 0.5f * (error + other_error) + spin * cross(normal, location - 0.5f * (center + other_center));
}

// Newton's five-percent band accounts for the final normal load changing after
// the tangent row was solved. Impending slip at rest keeps the anchor.
template<typename T>
inline bool slips(T impulse, T velocity, float coulomb_radius, float r, float dt) {
    if (coulomb_radius <= 0 || length(impulse) < 0.95f * coulomb_radius) return false;
    // Preserve the rounded Newton speed boundary under fast math. Equality sticks.
    const float speed = precise::divide(1.0e-5f * r, dt);
    return dot(velocity, impulse) < precise::fma(-coulomb_radius, speed, 0.0f);
}
}
