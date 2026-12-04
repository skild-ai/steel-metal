// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

kernel void steel_clear_anchor_matches(device SteelAnchorInput* anchors [[buffer(0)]],
                                       uint index [[thread_position_in_grid]]) {
    anchors[index].selection.x = 0;
}

inline kinetic_differential::Vector steel_anchor_vector(float3 v, float3 d) {
    using kinetic_differential::Scalar;
    return {Scalar(v.x, d.x), Scalar(v.y, d.y), Scalar(v.z, d.z)};
}

// Differentiate the actual matched material anchors. Old poses and old material
// samples here are the entering history; the body's current transform is live.
inline float steel_anchor_bias_tangent(const device SteelAnchorInput& a,
                                       const device XForm* poses,
                                       int axis,
                                       float3 normal,
                                       float3 dn,
                                       float3 locationRate,
                                       thread const float3* omega,
                                       thread const float3* originRate) {
    using namespace kinetic_differential;
    bool flip = a.selection.y != 0;
    Vector n = steel_anchor_vector(normal, dn);
    Vector direction;
    Vector ref(abs(normal.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0));
    Vector t = cross(ref, n);
    t = t / length(t);
    direction = axis == 1 ? t : cross(n, t);
    if (flip)
        n = -n;
    Vector location = steel_anchor_vector(a.location.xyz, locationRate), motion(0);
    Frame frames[2];
    for (int c = 0; c < 2; ++c) {
        int body = a.selection[2 + c], side = flip ? 1 - c : c;
        if (body < 0) {
            frames[c] = Frame(XForm{float4(0), float4(0, 0, 0, 1)});
            continue;
        }
        XForm f = poses[body], old = a.previous[c];
        float4 dq = .5f * ::qmul(float4(omega[side], 0), f.q);
        Vector4 q(steel_anchor_vector(f.q.xyz, dq.xyz), Scalar(f.q.w, dq.w));
        Vector p = steel_anchor_vector(f.p.xyz, originRate[side]);
        frames[c] = Frame(Vector4(p, 0), q);
        Vector increment = friction_anchor::pose_increment(Vector(old.p.xyz), Vector4(old.q), p, q, location);
        motion += c == 0 ? increment : -increment;
    }
    Vector errors[2], centers[2];
    for (int i = 0; i < a.selection.x; ++i) {
        const device SteelAnchorSample& s = a.sample[i];
        errors[i] = friction_anchor::transport(qrot(frames[0].q, Vector(s.displacement.xyz)),
                                               qrot(frames[0].q, Vector(s.normal.xyz)), n);
        centers[i] = .5f * (xpoint(frames[0], Vector(s.localA.xyz)) + xpoint(frames[1], Vector(s.localB.xyz)));
    }
    Vector error = errors[0];
    if (a.selection.x == 2)
        error = friction_anchor::resample(error, errors[1], centers[0], centers[1], location, n, a.location.w);
    error = friction_anchor::tangent(error + motion, n);
    return dot(flip ? -error : error, direction).tangent;
}
