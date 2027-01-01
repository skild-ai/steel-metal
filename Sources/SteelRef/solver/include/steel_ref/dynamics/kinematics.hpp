// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

namespace steel_ref {

/// Compute local joint transform `X_j(q)` matching `SteelKinematics.swift`.
template <typename S>
inline Transform<S> joint_transform(
    const ModelData& m, int32_t j, const S* q, int32_t q_offset = 0
) {
    const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
    const int32_t qs = m.joint_q_start[static_cast<size_t>(j)] - q_offset;
    switch (type) {
        case JointType::Prismatic:
            return Transform<S>(
                Vec3<S>::from_concrete(m.joint_axis[static_cast<size_t>(j)]) * q[qs],
                Quat<S>::identity());
        case JointType::Revolute:
            return Transform<S>(
                Vec3<S>::zero(),
                Quat<S>::from_axis_angle(
                    Vec3<S>::from_concrete(m.joint_axis[static_cast<size_t>(j)]),
                    q[qs]));
        case JointType::Fixed:
            return Transform<S>::identity();
        case JointType::Ball:
            return Transform<S>(
                Vec3<S>::zero(),
                Quat<S>(q[qs], q[qs + 1], q[qs + 2], q[qs + 3]));
        case JointType::D6: {
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
            const int32_t lin_end = ds + m.joint_d6_linear_count[static_cast<size_t>(j)];
            Transform<S> pose = Transform<S>::identity();
            for (int32_t d = ds; d < lin_end; ++d) {
                pose.pos += Vec3<S>::from_concrete(m.solve_axis(d)) * q[qs + d - ds];
            }
            for (int32_t d = lin_end; d < de; ++d) {
                pose.rot = pose.rot * Quat<S>::from_axis_angle(
                    Vec3<S>::from_concrete(m.solve_axis(d)),
                    q[qs + d - ds]);
            }
            return pose;
        }
        case JointType::Free:
            return Transform<S>(
                Vec3<S>(q[qs], q[qs + 1], q[qs + 2]),
                Quat<S>(q[qs + 3], q[qs + 4], q[qs + 5], q[qs + 6]));
        case JointType::Cable:
            if (m.joint_is_inextensible_cable(j)) {
                return Transform<S>(
                    Vec3<S>::zero(),
                    Quat<S>(q[qs], q[qs + 1], q[qs + 2], q[qs + 3]));
            }
            return Transform<S>(
                Vec3<S>(q[qs], q[qs + 1], q[qs + 2]),
                Quat<S>(q[qs + 3], q[qs + 4], q[qs + 5], q[qs + 6]));
    }
    return Transform<S>::identity();
}

/// Populate world poses and COMs for one articulation tree and return its solve-frame origin (root COM).
template <typename S>
inline Vec3<S> forward_kinematics_art(
    const ModelData& m, int32_t art, const S* q,
    Transform<S>* body_q, Vec3<S>* body_com_world,
    int32_t q_offset = 0, int32_t body_offset = 0
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        Transform<S> xwpj = Transform<S>::from_concrete(m.joint_xp[static_cast<size_t>(j)]);
        if (parent >= 0) {
            xwpj = body_q[parent - body_offset] * xwpj;
        }
        const Transform<S> xj = joint_transform<S>(m, j, q, q_offset);
        const Transform<S> xwc = xwpj * xj * Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse();
        body_q[child - body_offset] = xwc;
        body_com_world[child - body_offset] = xwc.point(
            Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]));
    }
    const int32_t root_child = m.joint_child[static_cast<size_t>(j_start)];
    return body_com_world[root_child - body_offset];
}

/// Joint twist, slide velocity, and angular bias expressed about the articulation origin.
template <typename S>
inline SpatialVec<S> joint_motion(
    const ModelData& m, int32_t j, const S* q, const S* rates,
    const Transform<S>& frame, const Vec3<S>& origin,
    SpatialVec<S>* subspace, Vec3<S>& slide_vel, Vec3<S>& ang_bias,
    int32_t q_offset = 0, int32_t dof_offset = 0
) {
    const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
    const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
    const Vec3<S> anchor_local = frame.pos - origin;
    const Quat<S>& rot = frame.rot;
    SpatialVec<S> vj = SpatialVec<S>::zero();
    slide_vel = Vec3<S>::zero();
    ang_bias = Vec3<S>::zero();

    switch (type) {
        case JointType::Prismatic: {
            const Vec3<S> axis = rot.act(Vec3<S>::from_concrete(m.joint_axis[static_cast<size_t>(j)]));
            subspace[ds - dof_offset] = SpatialVec<S>(axis, Vec3<S>::zero());
            vj = rates[ds - dof_offset] * subspace[ds - dof_offset];
            break;
        }
        case JointType::Revolute: {
            const Vec3<S> axis = rot.act(Vec3<S>::from_concrete(m.joint_axis[static_cast<size_t>(j)]));
            subspace[ds - dof_offset] = SpatialVec<S>(Vec3<S>::zero(), axis).twist_translated(-anchor_local);
            vj = rates[ds - dof_offset] * subspace[ds - dof_offset];
            break;
        }
        case JointType::Fixed:
            break;
        case JointType::Ball:
            for (int a = 0; a < 3; ++a) {
                const Vec3<S> axis = rot.act(Vec3<S>::unit(a));
                subspace[ds + a - dof_offset] = SpatialVec<S>(Vec3<S>::zero(), axis).twist_translated(-anchor_local);
                vj += rates[ds + a - dof_offset] * subspace[ds + a - dof_offset];
            }
            break;
        case JointType::D6: {
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
            const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
            const int32_t lin_end = ds + m.joint_d6_linear_count[static_cast<size_t>(j)];
            const Vec3<S> pivot = anchor_local + rot.act(joint_transform<S>(m, j, q, q_offset).pos);
            Quat<S> chain = rot;
            for (int32_t d = ds; d < de; ++d) {
                const Vec3<S> local_axis = Vec3<S>::from_concrete(m.solve_axis(d));
                if (d < lin_end) {
                    const Vec3<S> axis = rot.act(local_axis);
                    subspace[d - dof_offset] = SpatialVec<S>(axis, Vec3<S>::zero());
                    slide_vel += axis * rates[d - dof_offset];
                } else {
                    const Vec3<S> axis = chain.act(local_axis);
                    subspace[d - dof_offset] = SpatialVec<S>(cross(axis, -pivot), axis);
                    ang_bias += cross(vj.ang, axis * rates[d - dof_offset]);
                    chain = chain * Quat<S>::from_axis_angle(local_axis, q[cs + d - ds - q_offset]);
                }
                vj += rates[d - dof_offset] * subspace[d - dof_offset];
            }
            break;
        }
        case JointType::Free: {
            for (int a = 0; a < 3; ++a) {
                const Vec3<S> axis = rot.act(Vec3<S>::unit(a));
                subspace[ds + a - dof_offset] = SpatialVec<S>(axis, Vec3<S>::zero());
                subspace[ds + 3 + a - dof_offset] = SpatialVec<S>(Vec3<S>::zero(), axis);
            }
            const Vec3<S> v_local(rates[ds - dof_offset], rates[ds + 1 - dof_offset], rates[ds + 2 - dof_offset]);
            const Vec3<S> w_local(rates[ds + 3 - dof_offset], rates[ds + 4 - dof_offset], rates[ds + 5 - dof_offset]);
            vj = SpatialVec<S>(rot.act(v_local), rot.act(w_local));
            break;
        }
        case JointType::Cable:
            if (m.joint_is_inextensible_cable(j)) {
                for (int a = 0; a < 3; ++a) {
                    const Vec3<S> axis = rot.act(Vec3<S>::unit(a));
                    subspace[ds + a - dof_offset] = SpatialVec<S>(Vec3<S>::zero(), axis).twist_translated(-anchor_local);
                    vj += rates[ds + a - dof_offset] * subspace[ds + a - dof_offset];
                }
            } else {
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                const Transform<S> xwc = frame * joint_transform<S>(m, j, q, q_offset) *
                                         Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse();
                const Vec3<S> pivot = xwc.point(Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)])) - origin;
                for (int a = 0; a < 3; ++a) {
                    const Vec3<S> axis = rot.act(Vec3<S>::unit(a));
                    subspace[ds + a - dof_offset] = SpatialVec<S>(axis, Vec3<S>::zero());
                    subspace[ds + 3 + a - dof_offset] = SpatialVec<S>(Vec3<S>::zero(), axis).twist_translated(-pivot);
                }
                for (int32_t d = ds; d < ds + 6; ++d) {
                    vj += rates[d - dof_offset] * subspace[d - dof_offset];
                }
                slide_vel = rot.act(Vec3<S>(rates[ds - dof_offset], rates[ds + 1 - dof_offset], rates[ds + 2 - dof_offset]));
            }
            break;
    }

    return vj;
}

/// Parent COM -> child COM, assembled from local joint geometry (world-aligned, translation-independent).
template <typename S>
inline Vec3<S> child_com_offset(
    const ModelData& m, int32_t j, const S* q,
    const Transform<S>* body_q, const Vec3<S>* body_com_world,
    int32_t q_offset = 0, int32_t body_offset = 0
) {
    const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
    const int32_t child = m.joint_child[static_cast<size_t>(j)];
    const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
    if ((type == JointType::Free || (type == JointType::Cable && !m.joint_is_inextensible_cable(j))) && parent >= 0) {
        return body_com_world[child - body_offset] - body_com_world[parent - body_offset];
    }
    Transform<S> joint = Transform<S>::from_concrete(m.joint_xp[static_cast<size_t>(j)]);
    Vec3<S> parent_arm;
    if (parent >= 0) {
        const Transform<S>& bp = body_q[parent - body_offset];
        parent_arm = bp.rot.act(joint.pos - Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(parent)]));
        joint = bp * joint;
    } else {
        parent_arm = joint.pos;
    }
    const Vec3<S> child_arm = body_q[child - body_offset].rot.act(
        Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]) -
        Vec3<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)].pos));
    Vec3<S> slide = Vec3<S>::zero();
    if (type == JointType::Prismatic) {
        slide = joint.rot.act(Vec3<S>::from_concrete(m.joint_axis[static_cast<size_t>(j)])) *
                q[m.joint_q_start[static_cast<size_t>(j)] - q_offset];
    } else if (type == JointType::D6) {
        slide = joint.rot.act(joint_transform<S>(m, j, q, q_offset).pos);
    }
    return parent_arm + slide + child_arm;
}

}  // namespace steel_ref
