#include <metal_stdlib>
using namespace metal;

struct MatchSample {
    uint4 id; // one-based world, authored shape A, shape B, producer feature
    float4 midpoint, normal, localA, localB, normalA, normalB, impulse;
    int4 link; // next in shape-pair bucket, proposed, resolved, stable feature token
};
static_assert(sizeof(MatchSample) == 144, "geometric contact matching layout");
inline float3 match_rotate(float4 q, float3 v) { return v + 2*cross(q.xyz, cross(q.xyz,v)+q.w*v); }
inline float3 match_unrotate(float4 q, float3 v) { return match_rotate(float4(-q.xyz,q.w),v); }
struct MatchPose { float3 position; float4 rotation; };
inline void pack_match(device MatchSample& s, uint4 id, float3 a, float3 b, float3 n, MatchPose qa, MatchPose qb) {
    s.id = id;
    s.midpoint = float4(0.5f*(a+b),0);
    s.normal = float4(n,0);
    s.localA = float4(match_unrotate(qa.rotation,a-qa.position),0);
    s.localB = float4(match_unrotate(qb.rotation,b-qb.position),0);
    s.normalA = float4(match_unrotate(qa.rotation,n),0);
    s.normalB = float4(match_unrotate(qb.rotation,n),0);
    s.impulse = 0;
}
inline bool match_replay(device MatchSample& s, const device MatchSample& saved, MatchPose qa, MatchPose qb, float distance2, float normalDot,
                         thread float3& a, thread float3& b, thread float3& n) {
    if (dot(n,b-a) > 0 || dot(n,saved.normal.xyz) < normalDot) return false;
    float3 p = qa.position + match_rotate(qa.rotation,saved.localA.xyz);
    float3 q = qb.position + match_rotate(qb.rotation,saved.localB.xyz);
    if (length_squared(p-a) > distance2 || length_squared(q-b) > distance2) return false;
    a=p; b=q; n=saved.normal.xyz;
    s.localA=saved.localA; s.localB=saved.localB; s.normal=saved.normal;
    s.normalA=float4(match_unrotate(qa.rotation,n),0); s.normalB=float4(match_unrotate(qb.rotation,n),0);
    s.midpoint.xyz=0.5f*(a+b);
    return true;
}
