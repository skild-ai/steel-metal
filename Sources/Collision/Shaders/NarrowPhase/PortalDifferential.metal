// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Keep the ordinary vector instructions in the primal lane. Metal's support ties and
// refinement stop tests depend on their floating-point evaluation order.
namespace portal_differential {
struct Scalar {
    float value, tangent;
    Scalar(float v, float d = 0) thread : value(v), tangent(d) {}
};
struct Vector {
    float3 value, tangent;
    Vector() thread = default;
    Vector(float3 v, float3 d = 0) thread : value(v), tangent(d) {}
    explicit Vector(float v) thread : value(v), tangent(0) {}
    Vector(float x, float y, float z) thread : value(x, y, z), tangent(0) {}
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
inline Scalar operator/(Scalar a, Scalar b) {
    float v = a.value / b.value;
    return {v, (a.tangent - v * b.tangent) / b.value};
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
inline Scalar max(Scalar a, Scalar b) {
    return a.value >= b.value ? a : b;
}
inline Scalar clamp(Scalar x, Scalar lo, Scalar hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
inline Vector operator+(Vector a, Vector b) {
    return {a.value + b.value, a.tangent + b.tangent};
}
inline Vector operator-(Vector a, Vector b) {
    return {a.value - b.value, a.tangent - b.tangent};
}
inline Vector operator-(Vector a) {
    return {-a.value, -a.tangent};
}
inline Vector operator*(Scalar a, Vector b) {
    return {a.value * b.value, a.value * b.tangent + a.tangent * b.value};
}
inline Vector operator*(Vector a, Scalar b) {
    return b * a;
}
inline Vector operator/(Vector a, Scalar b) {
    float3 v = a.value / b.value;
    return {v, (a.tangent - v * b.tangent) / b.value};
}
inline Scalar dot(Vector a, Vector b) {
    return {metal::dot(a.value, b.value), metal::dot(a.value, b.tangent) + metal::dot(a.tangent, b.value)};
}
inline Vector cross(Vector a, Vector b) {
    return {metal::cross(a.value, b.value), metal::cross(a.value, b.tangent) + metal::cross(a.tangent, b.value)};
}
inline Scalar length(Vector a) {
    float l = metal::length(a.value);
    return {l, l > 0 ? metal::dot(a.value, a.tangent) / l : 0};
}
inline Vector normalize(Vector a) {
    float3 n = metal::normalize(a.value);
    return {n, (a.tangent - n * metal::dot(n, a.tangent)) / metal::length(a.value)};
}

struct Support {
    const device uint4* headers;
    const device float4* vertices;
    uint a, b, lane;
    float4 rotation;
    float3 translation, linear, angular;
    Scalar inflation;

    uint vertex_count(uint h) const { return headers[h].y; }
    float3 hull_vertex(uint h, uint v) const { return vertices[headers[h].x + v].xyz; }
    Vector point_b(float3 local) const {
        float3 arm = rotate(rotation, local);
        return {arm + translation, linear + metal::cross(angular, arm)};
    }
    steel_portal::Vertex<Vector> operator()(Vector d) const {
        Vector sa(steel_portal::support_vertex<false>(*this, a, -d.value, lane));
        Vector sb = point_b(steel_portal::support_vertex<false>(*this, b, rotate_inverse(rotation, d.value), lane));
        return {sb - sa + inflation * normalize(d), {sa, sb}};
    }
};
} // namespace portal_differential

// Reconstruct the map from the solver's external stream index to the narrow-phase manifold.
// The producer's prefix scan already assigned each emitted pair a unique stream slot.
kernel void index_portal_manifolds(const device uint* manifoldOfPair [[buffer(0)]],
                                      const device uint* pairPlace [[buffer(1)]],
                                      const device atomic_uint* counters [[buffer(2)]],
                                      constant uint& capacity [[buffer(3)]],
                                      device uint* indices [[buffer(4)]],
                                      uint i [[thread_position_in_grid]]) {
    if (i >= atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed))
        return;
    uint m = manifoldOfPair[i];
    if (m < capacity && pairPlace[i] < capacity)
        indices[pairPlace[i]] = m;
}

// Each requested normal row has one slot. Only a retained material-witness contact
// evaluates the portal. The seven independent SIMD groups differentiate translation,
// rotation about B's collider origin, and the total inflation distance respectively.
kernel void record_portal_differentials(const device int2* requests [[buffer(0)]],
                             const device uint* indices [[buffer(1)]],
                             const device ContactManifold* manifolds [[buffer(2)]],
                             const device uint* streamHeader [[buffer(3)]],
                             const device float4* posLin [[buffer(4)]],
                             const device float4* posAng [[buffer(5)]],
                             const device float4* velLin [[buffer(6)]],
                             const device float4* velAng [[buffer(7)]],
                             const device uint* owners [[buffer(8)]],
                             const device uint* shapeType [[buffer(9)]],
                             const device float4* shape [[buffer(10)]],
                             const device float4* localPos [[buffer(11)]],
                             const device float4* localRot [[buffer(12)]],
                             const device float4* friction [[buffer(13)]],
                             const device float4* records [[buffer(14)]],
                             const device uint* colliderHulls [[buffer(15)]],
                             const device uint4* hulls [[buffer(16)]],
                             const device float4* bounds [[buffer(17)]],
                             const device float4* vertices [[buffer(18)]],
                             constant CollisionParams& P [[buffer(19)]],
                             device PortalGeometryRecord* output [[buffer(20)]],
                             const device float4* origins [[buffer(21)]],
                             const device int* worlds [[buffer(22)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    using namespace portal_differential;
    uint row = group.x, column = group.y;
    device PortalGeometryRecord& record = output[row];
    int2 request = requests[row];
    if (column == 0 && lane == 0)
        record.center[0] = 0;
    if (uint(request.x) >= streamHeader[0])
        return;
    const device ContactManifold& manifold = manifolds[indices[request.x]];
    uint slot = manifold.colliders.w;
    if (!slot)
        return;
    uint2 pair = manifold.colliders.xy;
    bool swap = records[2 * pair.x].x > records[2 * pair.y].x;
    uint base = hash(swap ? 7919u : 104729u);
    if (uint(request.y) != hash(base ^ ((slot - 1) * 0x9e3779b1u + 0x51u)))
        return;
    NPPair p = npLoadPair(pair, shapeType[pair.x] & SHAPE_KIND_MASK, shapeType[pair.y] & SHAPE_KIND_MASK, posLin,
                          posAng, velLin, velAng, owners, shape, localPos, localRot);
    NPPairMargins margins = npPairMargins(p, P, localPos, friction, velAng);
    const float speculative = npSpeculativeReach(p, margins);
    const float reach = metal::length(p.relVel) * P.dt;
    float cutoff = margins.params.collisionMargin + metal::min(reach, speculative);
    float4 qa = swap ? p.qB : p.qA, qb = swap ? p.qA : p.qB;
    float3 ca = swap ? p.centerB : p.centerA, cb = swap ? p.centerA : p.centerB;
    uint ha = colliderHulls[swap ? pair.y : pair.x], hb = colliderHulls[swap ? pair.x : pair.y];
    float3 unit = float3(column % 3 == 0, column % 3 == 1, column % 3 == 2);
    float3 local = rotate_inverse(qa, unit);
    const Support support{hulls,
                          vertices,
                          ha,
                          hb,
                          lane,
                          multiply(conjugate(qa), qb),
                          rotate_inverse(qa, cb - ca),
                          column < 3 ? local : float3(0),
                          column >= 3 && column < 6 ? local : float3(0),
                          Scalar(cutoff, column == 6 ? 1.f : 0.f)};
    const auto portal =
        steel_portal::refine<Scalar>(support.point_b(bounds[2 * hb].xyz) - Vector(bounds[2 * ha].xyz), support);
    if (portal.depth < 0 || lane != 0)
        return;
    Vector n = portal.normal;
    Vector mid = Scalar(.5f) * (portal.material.a + portal.material.b);
    Scalar gap = dot(n, portal.material.a - portal.material.b);
    Vector offset = Scalar(.5f) * (gap * n);
    Vector a = mid + offset, b = mid - offset;
    record.column[column].normal = float4(rotate(qa, swap ? -n.tangent : n.tangent), 0);
    record.column[column].witnessA = float4(rotate(qa, swap ? b.tangent : a.tangent), 0);
    record.column[column].witnessB = float4(rotate(qa, swap ? a.tangent : b.tangent), 0);
    if (column == 0) {
        float3 origin = origins[worlds[request.x]].xyz;
        record.center[0] = float4(p.centerA - origin, swap ? -1.f : 1.f);
        record.center[1] = float4(p.centerB - origin, cutoff);
        // The predictive and capped speculative branches have different velocity derivatives.
        float3 v = 0, wa = 0, wb = 0;
#if NPC_PREDICT
        float bound =
            metal::length(p.relVel) + metal::length(p.omegaA) * p.shapeA.w + metal::length(p.omegaB) * p.shapeB.w;
        bool active = P.dt * bound > margins.baseGap && P.dt * bound < P.predictiveMax;
        if (active && metal::length(p.omegaA) > 0)
            wa = P.dt * p.shapeA.w * metal::normalize(p.omegaA);
        if (active && metal::length(p.omegaB) > 0)
            wb = P.dt * p.shapeB.w * metal::normalize(p.omegaB);
#else
        bool active = reach < speculative;
#endif
        if (active && metal::length(p.relVel) > 0)
            v = P.dt * metal::normalize(p.relVel);
        record.linearReach = float4(v, 0);
        record.angularReach[0] = float4(wa, 0);
        record.angularReach[1] = float4(wb, 0);
    }
}
