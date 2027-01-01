// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/dynamics/rod_material.hpp"

#include <vector>

namespace steel_ref {

/// Templated single-articulation symplectic Euler / Rodrigues cable integration.
/// Handles all 7 joint types (Fixed, Prismatic, Revolute, D6, Ball, Free with root COM
/// reconstruction & root damping, 3-DOF inextensible Cable, and 6-DOF extensible Cable
/// with exact Rodrigues relative-twist integration).
template <typename S>
inline void integrate_art(
    const ModelData& m, const Options& opt, int32_t art,
    const S* pos_vel, const S* final_vel, const S& dt,
    const Transform<S>* body_q, const Vec3<S>* body_com_world,
    const Vec3<S>& art_origin, const SpatialVec<S>* joint_s,
    S* q, S* qd,
    SpatialVec<S>* out_final_com_twists = nullptr,
    int32_t q_offset = 0, int32_t dof_offset = 0, int32_t body_offset = 0
) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nj = j1 - j0;
    const bool is_spatial_cable = static_cast<size_t>(art) < m.art_is_spatial_cable.size() &&
                                  m.art_is_spatial_cable[static_cast<size_t>(art)] != 0;
    const bool is_inext_cable = static_cast<size_t>(art) < m.art_is_inextensible_cable.size() &&
                                m.art_is_inextensible_cable[static_cast<size_t>(art)] != 0;

    std::vector<SpatialVec<S>> pos_com_twists;
    std::vector<SpatialVec<S>> final_com_twists;
    if (is_spatial_cable || (out_final_com_twists != nullptr && is_inext_cable)) {
        std::vector<SpatialVec<S>> v_pos_spatial(static_cast<size_t>(nj), SpatialVec<S>::zero());
        std::vector<SpatialVec<S>> v_fin_spatial(static_cast<size_t>(nj), SpatialVec<S>::zero());
        pos_com_twists.resize(static_cast<size_t>(nj), SpatialVec<S>::zero());
        final_com_twists.resize(static_cast<size_t>(nj), SpatialVec<S>::zero());
        for (int32_t j = j0; j < j1; ++j) {
            const int32_t lj = j - j0;
            const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
            SpatialVec<S> vp = anc >= 0 ? v_pos_spatial[static_cast<size_t>(anc - j0)] : SpatialVec<S>::zero();
            SpatialVec<S> vf = anc >= 0 ? v_fin_spatial[static_cast<size_t>(anc - j0)] : SpatialVec<S>::zero();
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                vp += pos_vel[d - dof_offset] * joint_s[d - dof_offset];
                vf += final_vel[d - dof_offset] * joint_s[d - dof_offset];
            }
            v_pos_spatial[static_cast<size_t>(lj)] = vp;
            v_fin_spatial[static_cast<size_t>(lj)] = vf;
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            const Vec3<S> com_local = body_com_world[child - body_offset] - art_origin;
            pos_com_twists[static_cast<size_t>(lj)] = SpatialVec<S>(vp.lin + cross(vp.ang, com_local), vp.ang);
            final_com_twists[static_cast<size_t>(lj)] = SpatialVec<S>(vf.lin + cross(vf.ang, com_local), vf.ang);
            if (out_final_com_twists != nullptr) {
                out_final_com_twists[child - body_offset] = final_com_twists[static_cast<size_t>(lj)];
            }
        }
    }

    for (int32_t j = j0; j < j1; ++j) {
        if (m.joint_is_prescribed(j)) continue;
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];

        switch (type) {
            case JointType::Fixed:
                break;

            case JointType::Prismatic:
            case JointType::Revolute:
            case JointType::D6:
                for (int32_t d = ds; d < de; ++d) {
                    qd[d - dof_offset] = final_vel[d - dof_offset];
                    q[cs + d - ds - q_offset] += pos_vel[d - dof_offset] * dt;
                }
                break;

            case JointType::Ball: {
                const Vec3<S> w(pos_vel[ds - dof_offset], pos_vel[ds + 1 - dof_offset], pos_vel[ds + 2 - dof_offset]);
                Quat<S> r(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset], q[cs + 3 - q_offset]);
                r = rotation_step(r, w, dt);
                q[cs + 0 - q_offset] = r.x;
                q[cs + 1 - q_offset] = r.y;
                q[cs + 2 - q_offset] = r.z;
                q[cs + 3 - q_offset] = r.w;
                qd[ds + 0 - dof_offset] = final_vel[ds + 0 - dof_offset];
                qd[ds + 1 - dof_offset] = final_vel[ds + 1 - dof_offset];
                qd[ds + 2 - dof_offset] = final_vel[ds + 2 - dof_offset];
                break;
            }

            case JointType::Cable:
                if (m.joint_is_inextensible_cable(j)) {
                    const Vec3<S> w(pos_vel[ds - dof_offset], pos_vel[ds + 1 - dof_offset], pos_vel[ds + 2 - dof_offset]);
                    Quat<S> r(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset], q[cs + 3 - q_offset]);
                    r = rotation_step(r, w, dt);
                    q[cs + 0 - q_offset] = r.x;
                    q[cs + 1 - q_offset] = r.y;
                    q[cs + 2 - q_offset] = r.z;
                    q[cs + 3 - q_offset] = r.w;
                    qd[ds + 0 - dof_offset] = final_vel[ds + 0 - dof_offset];
                    qd[ds + 1 - dof_offset] = final_vel[ds + 1 - dof_offset];
                    qd[ds + 2 - dof_offset] = final_vel[ds + 2 - dof_offset];
                } else {
                    const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
                    const int32_t child = m.joint_child[static_cast<size_t>(j)];
                    if (is_spatial_cable) {
                        const int32_t lj = j - j0;
                        const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
                        Quat<S> frame = Quat<S>::from_concrete(m.joint_xp[static_cast<size_t>(j)].rot);
                        Vec3<S> vp = Vec3<S>::zero();
                        Vec3<S> wp = Vec3<S>::zero();
                        Vec3<S> parent_arm = Vec3<S>::zero();
                        Quat<S> dp = Quat<S>::identity();
                        Vec3<S> parent_shift = Vec3<S>::zero();
                        if (parent >= 0 && anc >= 0) {
                            const int32_t lp = anc - j0;
                            frame = (body_q[parent - body_offset].rot * frame).normalized();
                            vp = frame.act_inv(pos_com_twists[static_cast<size_t>(lp)].lin);
                            wp = frame.act_inv(pos_com_twists[static_cast<size_t>(lp)].ang);
                            parent_arm = Transform<S>::from_concrete(m.joint_xp[static_cast<size_t>(j)]).inverse().point(
                                Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(parent)]));
                            if (m.body_kinematic[static_cast<size_t>(parent)] == 0) {
                                dp = rod_rotation_increment(wp, dt);
                                parent_shift = dt * vp - rod_rotation_displacement(dp, parent_arm);
                            }
                        }
                        const Vec3<S> vc = frame.act_inv(pos_com_twists[static_cast<size_t>(lj)].lin);
                        const Vec3<S> wc = frame.act_inv(pos_com_twists[static_cast<size_t>(lj)].ang);
                        const Quat<S> dc = rod_rotation_increment(wc, dt);
                        const Vec3<S> x(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                        const Quat<S> r(q[cs + 3 - q_offset], q[cs + 4 - q_offset], q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                        const Vec3<S> child_arm = Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                            Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]));
                        const Vec3<S> child_shift = dt * vc - rod_rotation_displacement(dc, r.act(child_arm));
                        const Vec3<S> x1 = dp.act_inv(x + (child_shift - parent_shift));
                        const Quat<S> r1 = (dp.conjugate() * dc * r).normalized();

                        const Vec3<S> vp_f = (parent >= 0 && anc >= 0)
                            ? frame.act_inv(final_com_twists[static_cast<size_t>(anc - j0)].lin)
                            : Vec3<S>::zero();
                        const Vec3<S> wp_f = (parent >= 0 && anc >= 0)
                            ? frame.act_inv(final_com_twists[static_cast<size_t>(anc - j0)].ang)
                            : Vec3<S>::zero();
                        const Vec3<S> vc_f = frame.act_inv(final_com_twists[static_cast<size_t>(lj)].lin);
                        const Vec3<S> wc_f = frame.act_inv(final_com_twists[static_cast<size_t>(lj)].ang);
                        const Vec3<S> separation = x1 + r1.act(child_arm) - parent_arm;
                        const Vec3<S> linear = dp.act_inv(vc_f - vp_f) - cross(dp.act_inv(wp_f), separation);
                        const Vec3<S> angular = dp.act_inv(wc_f - wp_f);

                        q[cs + 0 - q_offset] = x1.x;
                        q[cs + 1 - q_offset] = x1.y;
                        q[cs + 2 - q_offset] = x1.z;
                        q[cs + 3 - q_offset] = r1.x;
                        q[cs + 4 - q_offset] = r1.y;
                        q[cs + 5 - q_offset] = r1.z;
                        q[cs + 6 - q_offset] = r1.w;
                        qd[ds + 0 - dof_offset] = linear.x;
                        qd[ds + 1 - dof_offset] = linear.y;
                        qd[ds + 2 - dof_offset] = linear.z;
                        qd[ds + 3 - dof_offset] = angular.x;
                        qd[ds + 4 - dof_offset] = angular.y;
                        qd[ds + 5 - dof_offset] = angular.z;
                    } else {
                        const Vec3<S> v(pos_vel[ds - dof_offset], pos_vel[ds + 1 - dof_offset], pos_vel[ds + 2 - dof_offset]);
                        const Vec3<S> w(pos_vel[ds + 3 - dof_offset], pos_vel[ds + 4 - dof_offset], pos_vel[ds + 5 - dof_offset]);
                        Vec3<S> p(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                        const Quat<S> r(q[cs + 3 - q_offset], q[cs + 4 - q_offset], q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                        const Vec3<S> r_ac = Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                            Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]));
                        const Quat<S> r_new = rotation_step(r, w, dt);
                        p += (v - cross(w, r.act(r_ac))) * dt;
                        q[cs + 0 - q_offset] = p.x;
                        q[cs + 1 - q_offset] = p.y;
                        q[cs + 2 - q_offset] = p.z;
                        q[cs + 3 - q_offset] = r_new.x;
                        q[cs + 4 - q_offset] = r_new.y;
                        q[cs + 5 - q_offset] = r_new.z;
                        q[cs + 6 - q_offset] = r_new.w;
                        for (int k = 0; k < 6; ++k) {
                            qd[ds + k - dof_offset] = final_vel[ds + k - dof_offset];
                        }
                    }
                }
                break;

            case JointType::Free: {
                const bool is_root = m.joint_parent[static_cast<size_t>(j)] < 0;
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                const bool kinematic = m.body_kinematic[static_cast<size_t>(child)] != 0;
                const Vec3<S> v(pos_vel[ds - dof_offset], pos_vel[ds + 1 - dof_offset], pos_vel[ds + 2 - dof_offset]);
                const Vec3<S> w(pos_vel[ds + 3 - dof_offset], pos_vel[ds + 4 - dof_offset], pos_vel[ds + 5 - dof_offset]);
                Vec3<S> p(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                const Quat<S> r(q[cs + 3 - q_offset], q[cs + 4 - q_offset], q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                const Vec3<S> r_ac = Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                    Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]));
                const Quat<S> r_new = rotation_step(r, w, dt);
                if (is_root) {
                    const Vec3<S> x_com_new = p + r.act(r_ac) + v * dt;
                    p = x_com_new - r_new.act(r_ac);
                } else {
                    p += (v - cross(w, r.act(r_ac))) * dt;
                }
                q[cs + 0 - q_offset] = p.x;
                q[cs + 1 - q_offset] = p.y;
                q[cs + 2 - q_offset] = p.z;
                q[cs + 3 - q_offset] = r_new.x;
                q[cs + 4 - q_offset] = r_new.y;
                q[cs + 5 - q_offset] = r_new.z;
                q[cs + 6 - q_offset] = r_new.w;

                Vec3<S> v_final(final_vel[ds - dof_offset], final_vel[ds + 1 - dof_offset], final_vel[ds + 2 - dof_offset]);
                Vec3<S> w_final(final_vel[ds + 3 - dof_offset], final_vel[ds + 4 - dof_offset], final_vel[ds + 5 - dof_offset]);
                if (is_root && !kinematic) {
                    const S lin_rate = ops::constant<S>(m.body_linear_damping[static_cast<size_t>(child)]);
                    const float ang_authored = m.body_angular_damping[static_cast<size_t>(child)];
                    const S ang_rate = ops::constant<S>(ang_authored >= 0.0f ? ang_authored : opt.angular_damping);
                    v_final *= ops::max(ops::one<S>() - lin_rate * dt, ops::zero<S>());
                    w_final *= ops::max(ops::one<S>() - ang_rate * dt, ops::zero<S>());
                }
                qd[ds + 0 - dof_offset] = v_final.x;
                qd[ds + 1 - dof_offset] = v_final.y;
                qd[ds + 2 - dof_offset] = v_final.z;
                qd[ds + 3 - dof_offset] = w_final.x;
                qd[ds + 4 - dof_offset] = w_final.y;
                qd[ds + 5 - dof_offset] = w_final.z;
                break;
            }
        }
    }
}

/// Concrete full-model state integration with split position/final velocity,
/// Dahl hysteresis commit (tree joints + cable closures), and inextensible-cable
/// carried twist snapshots.
void integrate_state(
    const ModelData& m, const Options& opt, StateView& state,
    const float* pos_vel, const float* final_vel, float dt, Workspace& ws);

namespace stages {

Status integrate(StepContext& ctx, void* user_ctx = nullptr);

}  // namespace stages

}  // namespace steel_ref
