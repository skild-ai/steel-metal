// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

kernel void steel_clear_anchor_matches(device SteelAnchorInput* anchors [[buffer(0)]],
                                       uint index [[thread_position_in_grid]]) {
    anchors[index].selection = 0;
    anchors[index].material = -1;
    anchors[index].footprint.anchors = -1;
    anchors[index].footprint.tangentRow = -1;
}

inline kinetic_differential::Vector steel_anchor_vector(float3 v, float3 d) {
    using kinetic_differential::Scalar;
    return {Scalar(v.x, d.x), Scalar(v.y, d.y), Scalar(v.z, d.z)};
}

// Anchor history is represented in world space at its creation step. The
// physical store uses the local coordinates of the two creating body frames.
enum SteelAnchorField {
    anchorLocation,
    anchorNormal,
    anchorError,
    anchorPositionA,
    anchorRotationA,
    anchorPositionB,
    anchorRotationB,
    anchorFields
};
struct SteelAnchorAdjoint {
    float4 field[anchorFields];
};

inline float3 steel_anchor_old_seed(int sample, int selected, int field, int perturb, float3 direction) {
    return sample == selected && field == perturb ? direction : float3(0);
}

template <bool pullOld>
inline kinetic_differential::Vector steel_anchor_error_jet(const device SteelAnchorInput& a,
                                                           const device XForm* poses,
                                                           float3 normal,
                                                           float3 dn,
                                                           float3 locationRate,
                                                           thread const float3* omega,
                                                           thread const float3* originRate,
                                                           int selected = -1,
                                                           int perturb = -1,
                                                           float3 direction = float3(0)) {
    using namespace kinetic_differential;
    bool flip = a.selection.y != 0;
    Vector n = steel_anchor_vector(normal, dn);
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
        float3 oldV = 0, oldW = 0;
        if (pullOld) {
            oldV = steel_anchor_old_seed(0, selected, anchorPositionA + 2 * c, perturb, direction);
            oldW = steel_anchor_old_seed(0, selected, anchorRotationA + 2 * c, perturb, direction);
        }
        float4 oldDQ = .5f * ::qmul(float4(oldW, 0), old.q);
        Vector4 oldQ(steel_anchor_vector(old.q.xyz, oldDQ.xyz), Scalar(old.q.w, oldDQ.w));
        Vector increment = friction_anchor::pose_increment(steel_anchor_vector(old.p.xyz, oldV), oldQ, p, q, location);
        motion += c == 0 ? increment : -increment;
    }
    Vector errors[2], centers[2];
    for (int i = 0; i < a.selection.x; ++i) {
        const device SteelAnchorSample& s = a.sample[i];
        float3 localN = 0, localE = 0;
        float3 localP[2] = {};
        if (pullOld) {
            XForm fa = a.previous[0];
            float4 inverse = ::qconj(fa.q);
            float3 omegaA = steel_anchor_old_seed(0, selected, anchorRotationA, perturb, direction);
            float3 nRate = steel_anchor_old_seed(i, selected, anchorNormal, perturb, direction);
            float3 eRate = steel_anchor_old_seed(i, selected, anchorError, perturb, direction);
            localN = ::qrot(inverse, nRate - ::cross(omegaA, ::qrot(fa.q, s.normal.xyz)));
            localE = ::qrot(inverse, eRate - ::cross(omegaA, ::qrot(fa.q, s.displacement.xyz)));
            float3 dLoc = steel_anchor_old_seed(i, selected, anchorLocation, perturb, direction);
            for (int c = 0; c < 2; ++c) {
                XForm f = a.previous[c];
                float3 v = steel_anchor_old_seed(0, selected, anchorPositionA + 2 * c, perturb, direction);
                float3 w = steel_anchor_old_seed(0, selected, anchorRotationA + 2 * c, perturb, direction);
                float3 arm = ::qrot(f.q, c == 0 ? s.localA.xyz : s.localB.xyz);
                localP[c] = ::qrot(::qconj(f.q), dLoc - v - ::cross(w, arm));
            }
        }
        errors[i] = friction_anchor::transport(qrot(frames[0].q, steel_anchor_vector(s.displacement.xyz, localE)),
                                               qrot(frames[0].q, steel_anchor_vector(s.normal.xyz, localN)), n);
        centers[i] = .5f
                     * (xpoint(frames[0], steel_anchor_vector(s.localA.xyz, localP[0]))
                        + xpoint(frames[1], steel_anchor_vector(s.localB.xyz, localP[1])));
    }
    Vector error = errors[0];
    if (a.selection.x == 2)
        error = friction_anchor::resample(error, errors[1], centers[0], centers[1], location, n, a.location.w);
    return friction_anchor::tangent(error + motion, n);
}

inline float steel_anchor_bias_tangent(const device SteelAnchorInput& a,
                                       const device XForm* poses,
                                       int axis,
                                       float3 normal,
                                       float3 dn,
                                       float3 locationRate,
                                       thread const float3* omega,
                                       thread const float3* originRate,
                                       float3 storedError = float3(0),
                                       float gain = 1) {
    using namespace kinetic_differential;
    Vector error = steel_anchor_error_jet<false>(a, poses, normal, dn, locationRate, omega, originRate);
    Vector n = steel_anchor_vector(normal, dn);
    Vector t = cross(Vector(abs(normal.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0)), n);
    t = t / length(t);
    Vector basis = axis == 1 ? t : cross(n, t);
    return (dot(error, Vector(storedError)) + gain * dot(a.selection.y ? -error : error, basis)).tangent;
}
