// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/dynamics/free_rotation.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/dynamics/rod_material.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace steel_ref {

// ════════════════════════════════════════════════════════════════════════════
// Templated Per-Articulation Dynamics Kernels (float, double, TraceScalar)
// ════════════════════════════════════════════════════════════════════════════

/// Motion-subspace and velocity/bias-acceleration recursion for one articulation.
template <typename S>
inline void motion_sweep_art(
    const ModelData& m, int32_t art,
    const S* q, const S* qd_work,
    const Transform<S>* body_q, const Vec3<S>* body_com_world, const Vec3<S>& origin,
    SpatialVec<S>* joint_s, SpatialVec<S>* body_v, SpatialVec<S>* body_a,
    int32_t q_offset = 0, int32_t dof_offset = 0, int32_t body_offset = 0
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        Transform<S> joint_frame = Transform<S>::from_concrete(m.joint_xp[static_cast<size_t>(j)]);
        if (parent >= 0) {
            joint_frame = body_q[parent - body_offset] * joint_frame;
        }
        Vec3<S> slide_vel, ang_bias;
        const SpatialVec<S> vj = joint_motion<S>(
            m, j, q, qd_work, joint_frame, origin, joint_s, slide_vel, ang_bias, q_offset, dof_offset);
        const SpatialVec<S> v_parent = parent >= 0 ? body_v[parent - body_offset] : SpatialVec<S>::zero();
        const SpatialVec<S> a_parent = parent >= 0 ? body_a[parent - body_offset] : SpatialVec<S>::zero();
        const SpatialVec<S> v = v_parent + vj;
        body_v[child - body_offset] = v;

        const bool is_ext_cable = (type == JointType::Cable) && !m.joint_is_inextensible_cable(j);
        if (type == JointType::Free || is_ext_cable) {
            if (parent < 0 && type == JointType::Free) {
                body_a[child - body_offset] = SpatialVec<S>::zero();
            } else {
                const Vec3<S> pc = parent >= 0 ? (body_com_world[parent - body_offset] - origin) : Vec3<S>::zero();
                const Vec3<S> cc = body_com_world[child - body_offset] - origin;
                const Vec3<S> vp = parent >= 0 ? (v_parent.lin + cross(v_parent.ang, pc)) : Vec3<S>::zero();
                const SpatialVec<S> parent_spatial = parent >= 0
                    ? SpatialVec<S>(a_parent.lin - cross(a_parent.ang, pc) - cross(v_parent.ang, vp), a_parent.ang)
                    : SpatialVec<S>::zero();
                const SpatialVec<S> c_app = is_ext_cable
                    ? SpatialVec<S>(cross(slide_vel, vj.ang), Vec3<S>::zero())
                    : SpatialVec<S>::zero();
                const SpatialVec<S> spatial = parent_spatial + v.cross_motion(vj) + c_app;
                const Vec3<S> vc = v.lin + cross(v.ang, cc);
                body_a[child - body_offset] = SpatialVec<S>(
                    spatial.lin + cross(spatial.ang, cc) + cross(v.ang, vc), spatial.ang);
            }
        } else {
            const Vec3<S> r = child_com_offset<S>(m, j, q, body_q, body_com_world, q_offset, body_offset);
            const Vec3<S> child_arm = body_q[child - body_offset].rot.act(
                Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]) -
                Vec3<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)].pos));
            const Vec3<S> rel_lin = (type == JointType::Prismatic)
                ? vj.lin
                : (slide_vel + cross(vj.ang, child_arm));
            const Vec3<S> linear =
                a_parent.lin + cross(a_parent.ang, r)
                + cross(v_parent.ang, cross(v_parent.ang, r))
                + ops::constant<S>(2.0) * cross(v_parent.ang, rel_lin)
                + cross(vj.ang, cross(vj.ang, child_arm))
                + cross(ang_bias, child_arm);
            body_a[child - body_offset] = SpatialVec<S>(
                linear, a_parent.ang + cross(v_parent.ang, vj.ang) + ang_bias);
        }
    }
}

/// Stage 1b — Single-articulation inverse dynamics sweep (`body_v`, `body_a`, `body_bias`, `body_is`).
template <typename S>
inline void inverse_dynamics_art(
    const ModelData& m, int32_t art,
    const S* q, const S* qd_work, const S* body_wrenches,
    const Vec3<S>& gravity, const S& dt,
    const Transform<S>* body_q, const Vec3<S>* body_com_world, const Vec3<S>& origin,
    SpatialVec<S>* joint_s, SpatialVec<S>* body_v, SpatialVec<S>* body_a,
    SpatialVec<S>* body_bias, CompositeInertia<S>* body_is,
    bool use_carried = false, const SpatialVec<S>* carried_body_twist = nullptr,
    int32_t q_offset = 0, int32_t dof_offset = 0, int32_t body_offset = 0
) {
    motion_sweep_art<S>(
        m, art, q, qd_work, body_q, body_com_world, origin,
        joint_s, body_v, body_a, q_offset, dof_offset, body_offset);

    const S zero = ops::zero<S>();
    const S one = ops::one<S>();
    const S step = ops::max(dt, zero);
    const float lin_rate_f = std::max(m.authored_linear_damping, 0.0f);
    const float ang_rate_f = std::max(m.authored_angular_damping, 0.0f);
    const S linear_rate = ops::constant<S>(lin_rate_f);
    const S angular_rate = ops::constant<S>(ang_rate_f);
    const S max_rate = ops::constant<S>(std::max(lin_rate_f, m.authored_angular_damping));
    const S damping_time = ops::drag_integration_time<S>(max_rate, step);
    const S linear_scale = one + damping_time * linear_rate;
    const S angular_scale = one + damping_time * angular_rate;
    const auto step_pos = ops::gt(step, zero);

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const bool is_spatial_cable = static_cast<size_t>(art) < m.art_is_spatial_cable.size() &&
                                  m.art_is_spatial_cable[static_cast<size_t>(art)] != 0;

    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const SpatialVec<S>& v = body_v[ci];
        const SpatialVec<S>& a = body_a[ci];

        const Vec3<S> com_local = body_com_world[ci] - origin;
        const Quat<S>& rotation = body_q[ci].rot;
        const S mass = ops::constant<S>(m.body_mass[static_cast<size_t>(child)]);
        const Vec3<S> principal = Vec3<S>::from_concrete(m.body_inertia[static_cast<size_t>(child)]);

        const Vec3<S> v_com = v.lin + cross(v.ang, com_local);
        const Vec3<S> a_com = is_spatial_cable ? Vec3<S>::zero() : a.lin;
        const Vec3<S> ang_mom = rotation.act(hadamard(principal, rotation.act_inv(v.ang)));
        const Vec3<S> ang_acc_term = is_spatial_cable
            ? Vec3<S>::zero()
            : rotation.act(hadamard(principal, rotation.act_inv(a.ang)));
        const Vec3<S> ang_force = ang_acc_term + cross(v.ang, ang_mom);

        const S drag = ops::select(step_pos, mass * linear_rate, zero);
        const S g_scale = ops::constant<S>(m.body_gravity_scale[static_cast<size_t>(child)]);
        Vec3<S> force = mass * (a_com - gravity * g_scale) + drag * v_com;
        const S ang_drag = ops::select(step_pos, angular_rate, zero);
        Vec3<S> torque = ang_force + ang_drag * ang_mom;

        if constexpr (!is_traced_v<S>) {
            if (use_carried && carried_body_twist != nullptr && step > S(0)) {
                const SpatialVec<S>& carried = carried_body_twist[ci];
                const S inv_dt = one / step;
                force -= (mass * inv_dt) * (carried.lin - v_com);
                const Vec3<S> dw = carried.ang - v.ang;
                torque -= inv_dt * rotation.act(hadamard(principal, rotation.act_inv(dw)));
            }
        } else {
            (void)use_carried;
            (void)carried_body_twist;
        }

        if (body_wrenches != nullptr) {
            const int32_t off = ci * 6;
            force -= Vec3<S>(body_wrenches[off + 0], body_wrenches[off + 1], body_wrenches[off + 2]);
            torque -= Vec3<S>(body_wrenches[off + 3], body_wrenches[off + 4], body_wrenches[off + 5]);
        }

        body_bias[ci] = SpatialVec<S>(force, torque);
        const Mat3<S> R = rotation.to_mat3();
        body_is[ci] = CompositeInertia<S>(
            mass * linear_scale,
            com_local,
            R * Mat3<S>::diagonal(principal * angular_scale) * R.transpose());
    }
}

/// Stage 1c — Single-articulation backward RNEA, scalar passive springs/damping, cable material, and implicit PD drives.
template <typename S>
inline void compute_tau_art(
    const ModelData& m, const Options& opt, int32_t art,
    const S* q, const S* qd_work, const S* target_pos, const S* target_vel, const S* applied_tau, const S& dt,
    const Transform<S>* body_q, const Vec3<S>* body_com_world, const Vec3<S>& origin,
    const SpatialVec<S>* joint_s, const SpatialVec<S>* body_bias,
    SpatialVec<S>* body_ft, S* tau, S* drive_k,
    S* cable_material_blocks = nullptr,
    Vec3<S>* dahl_joint_strain = nullptr,
    Vec3<S>* dahl_joint_stress = nullptr,
    uint8_t* dahl_joint_init = nullptr,
    int32_t q_offset = 0, int32_t dof_offset = 0, int32_t body_offset = 0, int32_t joint_offset = 0
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        body_ft[m.joint_child[static_cast<size_t>(j)] - body_offset] = SpatialVec<S>::zero();
    }

    for (int32_t j = j_end - 1; j >= j_start; --j) {
        const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const SpatialVec<S> f = body_bias[ci] + body_ft[ci];
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const Vec3<S> child_arm = body_q[ci].rot.act(
            Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)]) -
            Vec3<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)].pos));
        const Vec3<S> com_local = body_com_world[ci] - origin;
        const bool is_inext_cable = m.joint_is_inextensible_cable(j);
        const bool is_ext_cable = (type == JointType::Cable) && !is_inext_cable;

        for (int32_t d = ds; d < de; ++d) {
            const SpatialVec<S>& s = joint_s[d - dof_offset];
            Vec3<S> linear;
            if (type == JointType::Revolute || type == JointType::Ball || is_inext_cable) {
                linear = cross(s.ang, child_arm);
            } else if (type == JointType::Free || type == JointType::D6 || is_ext_cable) {
                linear = s.lin + cross(s.ang, com_local);
            } else {
                linear = s.lin;
            }
            tau[d - dof_offset] = -(dot(linear, f.lin) + dot(s.ang, f.ang)) + applied_tau[d - dof_offset];
        }

        if (parent >= 0) {
            const SpatialVec<S> shifted(
                f.lin,
                f.ang + cross(child_com_offset<S>(m, j, q, body_q, body_com_world, q_offset, body_offset), f.lin));
            body_ft[parent - body_offset] += shifted;
        }
    }

    const int32_t dof_base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t dof_end = dof_base + m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t d = dof_base; d < dof_end; ++d) {
        const S c = ops::constant<S>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
        drive_k[d - dof_offset] = dt * c;
        tau[d - dof_offset] -= c * qd_work[d - dof_offset];
    }

    for (int32_t j = j_start; j < j_end; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];

        if (type == JointType::Cable) {
            for (int32_t d = ds; d < de; ++d) {
                const S c = ops::constant<S>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
                drive_k[d - dof_offset] = ops::zero<S>();
                tau[d - dof_offset] += c * qd_work[d - dof_offset];
            }
            const Quat<S> q_rest = Quat<S>::from_concrete(m.joint_rest_q[static_cast<size_t>(j)]);
            const int32_t jj = j - joint_offset;
            const bool has_dahl = (dahl_joint_init != nullptr) &&
                                  (m.joint_dahl_tau[static_cast<size_t>(j)] > 0.0f) &&
                                  (m.joint_dahl_eps_max[static_cast<size_t>(j)] > 0.0f);
            const S dahl_lim = ops::constant<S>(has_dahl ? m.joint_dahl_eps_max[static_cast<size_t>(j)] : 0.0f);
            const S dahl_dec = ops::constant<S>(has_dahl ? m.joint_dahl_tau[static_cast<size_t>(j)] : 0.0f);
            const int32_t block_base = jj * 36;

            if (de - ds == 3) {
                const Quat<S> qj(
                    q[cs - q_offset], q[cs + 1 - q_offset],
                    q[cs + 2 - q_offset], q[cs + 3 - q_offset]);
                if constexpr (!is_traced_v<S>) {
                    if (has_dahl && dahl_joint_init[jj] == 0) {
                        Vec3<S> a0;
                        Mat3<S> jw0;
                        rod_strain(qj, q_rest, a0, jw0);
                        dahl_joint_strain[jj] = a0;
                        dahl_joint_stress[jj] = Vec3<S>::zero();
                        dahl_joint_init[jj] = 1;
                    }
                }
                const bool dahl_active = has_dahl && dahl_joint_init[jj] != 0;
                const Vec3<S> prev_strain = dahl_active ? dahl_joint_strain[jj] : Vec3<S>::zero();
                const Vec3<S> prev_stress = dahl_active ? dahl_joint_stress[jj] : Vec3<S>::zero();
                const Vec3<S> w(qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<S> ke(
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<S> kd(
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 1)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 2)]));
                const auto res = rod_linearize3<S>(
                    qj, q_rest, w, ke, kd, dt,
                    dahl_lim, dahl_dec, dahl_active, prev_strain, prev_stress);
                tau[ds + 0 - dof_offset] += res.tau.x;
                tau[ds + 1 - dof_offset] += res.tau.y;
                tau[ds + 2 - dof_offset] += res.tau.z;
                if (cable_material_blocks != nullptr) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            cable_material_blocks[block_base + r * 6 + c] = res.block.m[r][c];
                        }
                    }
                }
            } else {
                const Vec3<S> pj(q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                const Quat<S> qj(
                    q[cs + 3 - q_offset], q[cs + 4 - q_offset],
                    q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                if constexpr (!is_traced_v<S>) {
                    if (has_dahl && dahl_joint_init[jj] == 0) {
                        Vec3<S> a0;
                        Mat3<S> jw0;
                        rod_strain(qj, q_rest, a0, jw0);
                        dahl_joint_strain[jj] = a0;
                        dahl_joint_stress[jj] = Vec3<S>::zero();
                        dahl_joint_init[jj] = 1;
                    }
                }
                const bool dahl_active = has_dahl && dahl_joint_init[jj] != 0;
                const Vec3<S> prev_strain = dahl_active ? dahl_joint_strain[jj] : Vec3<S>::zero();
                const Vec3<S> prev_stress = dahl_active ? dahl_joint_stress[jj] : Vec3<S>::zero();
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                const Vec3<S> lever = qj.act(
                    Transform<S>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                        Vec3<S>::from_concrete(m.body_com[static_cast<size_t>(child)])));
                const Vec3<S> v_com(qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<S> w(qd_work[ds + 3 - dof_offset], qd_work[ds + 4 - dof_offset], qd_work[ds + 5 - dof_offset]);
                const Vec3<S> ke_lin(
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<S> kd_lin(
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 1)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 2)]));
                const Vec3<S> ke_ang(
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 3)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 4)]),
                    ops::constant<S>(m.passive_stiffness[static_cast<size_t>(ds + 5)]));
                const Vec3<S> kd_ang(
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 3)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 4)]),
                    ops::constant<S>(m.passive_damping[static_cast<size_t>(ds + 5)]));
                const auto res = rod_linearize6<S>(
                    pj, qj, q_rest, v_com, w, lever,
                    ke_lin, kd_lin, ke_ang, kd_ang, dt,
                    dahl_lim, dahl_dec, dahl_active, prev_strain, prev_stress);
                tau[ds + 0 - dof_offset] += res.tau_lin.x;
                tau[ds + 1 - dof_offset] += res.tau_lin.y;
                tau[ds + 2 - dof_offset] += res.tau_lin.z;
                tau[ds + 3 - dof_offset] += res.tau_ang.x;
                tau[ds + 4 - dof_offset] += res.tau_ang.y;
                tau[ds + 5 - dof_offset] += res.tau_ang.z;
                if (cable_material_blocks != nullptr) {
                    for (int k = 0; k < 36; ++k) {
                        cable_material_blocks[block_base + k] = res.block[static_cast<size_t>(k)];
                    }
                }
            }
            continue;
        }

        if (!joint_has_scalar_coords(type)) continue;

        for (int32_t d = ds; d < de; ++d) {
            const S coord = q[cs + d - ds - q_offset];
            tau[d - dof_offset] -= ops::constant<S>(m.passive_stiffness[static_cast<size_t>(d)]) *
                                   (coord - ops::constant<S>(m.spring_reference[static_cast<size_t>(d)]));
            const float ke_f = m.target_ke[static_cast<size_t>(d)];
            const float kd_f = m.target_kd[static_cast<size_t>(d)];
            const float cap_f = m.effort_limit[static_cast<size_t>(d)];
            const bool augmented = m.clamps_explicit_drive_effort[static_cast<size_t>(d)] != 0;
            if (!(augmented || !std::isfinite(cap_f))) continue;

            const S ke = ops::constant<S>(ke_f);
            const S kd = ops::constant<S>(kd_f);
            S K = ke * dt * dt + kd * dt;
            if constexpr (!is_traced_v<S>) {
                if (!(K > S(0))) continue;
            } else {
                if (ke_f <= 0.0f && kd_f <= 0.0f) continue;
            }

            S error = coord - target_pos[d - dof_offset];
            if (type == JointType::Revolute && !augmented) {
                const S pi = ops::constant<S>(3.14159265358979323846);
                const S two_pi = ops::constant<S>(6.28318530717958647692);
                error -= two_pi * ops::floor((error + pi) / two_pi);
            }
            S effort = -(ke * (error + dt * qd_work[d - dof_offset]) +
                         kd * (qd_work[d - dof_offset] - target_vel[d - dof_offset]));
            if (augmented && std::isfinite(cap_f)) {
                const S cap = ops::constant<S>(cap_f);
                if (opt.scale_saturated_drives) {
                    const S abs_eff = ops::abs(effort);
                    const auto sat = ops::gt(abs_eff, cap);
                    const S safe_abs = ops::select(sat, abs_eff, ops::one<S>());
                    K = ops::select(sat, K * (cap / safe_abs), K);
                }
                effort = ops::clamp(effort, -cap, cap);
            }
            if constexpr (is_traced_v<S>) {
                const auto k_pos = ops::gt(K, ops::zero<S>());
                drive_k[d - dof_offset] += ops::select(k_pos, K, ops::zero<S>());
                tau[d - dof_offset] += ops::select(k_pos, effort, ops::zero<S>());
            } else {
                drive_k[d - dof_offset] += K;
                tau[d - dof_offset] += effort;
            }
        }
    }
}

/// Stage 1d — CRBA mass matrix (`body_ic`, dense `H`, armature + `drive_k`, cable 3x3/6x6 blocks).
template <typename S>
inline void mass_matrix_art(
    const ModelData& m, int32_t art,
    const SpatialVec<S>* joint_s, const CompositeInertia<S>* body_is, const S* drive_k,
    CompositeInertia<S>* body_ic, S* H_art,
    const S* cable_material_blocks = nullptr,
    int32_t dof_offset = 0, int32_t body_offset = 0, int32_t joint_offset = 0
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j)] - body_offset;
        body_ic[ci] = body_is[ci];
    }
    for (int32_t j = j_end - 1; j >= j_start; --j) {
        const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
        if (anc >= 0) {
            const int32_t pi = m.joint_child[static_cast<size_t>(anc)] - body_offset;
            const int32_t ci = m.joint_child[static_cast<size_t>(j)] - body_offset;
            body_ic[pi] += body_ic[ci];
        }
    }

    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    const int32_t dof_base = m.art_dof_start[static_cast<size_t>(art)];
    const S zero = ops::zero<S>();
    for (int32_t i = 0; i < n * n; ++i) {
        H_art[i] = zero;
    }

    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j)] - body_offset;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const CompositeInertia<S>& inertia = body_ic[ci];
        for (int32_t di = ds; di < de; ++di) {
            const SpatialVec<S> si = joint_s[di - dof_offset].twist_translated(inertia.center);
            const Vec3<S> force = inertia.mass * si.lin;
            const Vec3<S> torque = inertia.rotational * si.ang;
            const int32_t li = di - dof_base;
            int32_t a = j;
            while (a >= 0) {
                const int32_t as_ = m.joint_qd_start[static_cast<size_t>(a)];
                const int32_t ae = m.joint_qd_start[static_cast<size_t>(a + 1)];
                for (int32_t dj = as_; dj < ae; ++dj) {
                    const int32_t lj = dj - dof_base;
                    const SpatialVec<S> sj = joint_s[dj - dof_offset].twist_translated(inertia.center);
                    const S v = dot(sj.lin, force) + dot(sj.ang, torque);
                    H_art[li * n + lj] = v;
                    H_art[lj * n + li] = v;
                }
                a = m.joint_ancestor[static_cast<size_t>(a)];
            }
        }
    }

    for (int32_t li = 0; li < n; ++li) {
        const int32_t gd = dof_base + li;
        H_art[li * n + li] += ops::constant<S>(m.armature[static_cast<size_t>(gd)]) + drive_k[gd - dof_offset];
    }

    if (cable_material_blocks != nullptr && m.has_cable_joints) {
        for (int32_t j = j_start; j < j_end; ++j) {
            if (m.joint_type[static_cast<size_t>(j)] != static_cast<int32_t>(JointType::Cable)) continue;
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)] - dof_base;
            const int32_t dc = m.joint_qd_start[static_cast<size_t>(j + 1)] - m.joint_qd_start[static_cast<size_t>(j)];
            const int32_t block_base = (j - joint_offset) * 36;
            for (int32_t r = 0; r < dc; ++r) {
                for (int32_t c = 0; c < dc; ++c) {
                    H_art[(ds + r) * n + (ds + c)] += cable_material_blocks[block_base + r * 6 + c];
                }
            }
        }
    }
}

/// Diagonally equilibrated Cholesky factorization matching `SteelCPUSolver.choleskyInPlace`.
/// Uses double accumulation when `S == float` to match Steel bit-accurately, and pure `S`
/// accumulation for `double` and `TraceScalar`.
template <typename S>
inline void equilibrated_cholesky(const S* A, S* L, S* scale, int32_t n, S relative_load) {
    if constexpr (std::is_same_v<S, float>) {
        for (int32_t j = 0; j < n; ++j) {
            scale[j] = std::sqrt(std::max(A[j * n + j], 1.0e-30f));
        }
        constexpr float kNormalizedFloor = 1.0e-5f;
        const double load = static_cast<double>(std::max(relative_load, 0.0f));
        for (int32_t j = 0; j < n; ++j) {
            const float inv_scale_j = 1.0f / scale[j];
            double pivot = 1.0 + load;
            for (int32_t k = 0; k < j; ++k) {
                const double r = static_cast<double>(L[j * n + k] * inv_scale_j);
                pivot -= r * r;
            }
            const float root = std::sqrt(static_cast<float>(std::max(pivot, static_cast<double>(kNormalizedFloor))));
            L[j * n + j] = scale[j] * root;
            const float inv_root = 1.0f / root;
            for (int32_t i = j + 1; i < n; ++i) {
                const float inv_scale_i = 1.0f / scale[i];
                double v = static_cast<double>(A[i * n + j] * inv_scale_i * inv_scale_j);
                for (int32_t k = 0; k < j; ++k) {
                    v -= static_cast<double>(L[i * n + k] * inv_scale_i)
                       * static_cast<double>(L[j * n + k] * inv_scale_j);
                }
                L[i * n + j] = scale[i] * static_cast<float>(v) * inv_root;
                L[j * n + i] = 0.0f;
            }
        }
    } else {
        const S zero = ops::zero<S>();
        const S one = ops::one<S>();
        const S scale_floor = ops::constant<S>(1.0e-30);
        const S norm_floor = ops::constant<S>(1.0e-5);
        const S load = ops::max(relative_load, zero);
        for (int32_t j = 0; j < n; ++j) {
            scale[j] = ops::sqrt(ops::max(A[j * n + j], scale_floor));
        }
        for (int32_t j = 0; j < n; ++j) {
            const S inv_scale_j = one / scale[j];
            S pivot = one + load;
            for (int32_t k = 0; k < j; ++k) {
                const S r = L[j * n + k] * inv_scale_j;
                pivot -= r * r;
            }
            const S root = ops::sqrt(ops::max(pivot, norm_floor));
            L[j * n + j] = scale[j] * root;
            const S inv_root = one / root;
            for (int32_t i = j + 1; i < n; ++i) {
                const S inv_scale_i = one / scale[i];
                S v = A[i * n + j] * inv_scale_i * inv_scale_j;
                for (int32_t k = 0; k < j; ++k) {
                    v -= (L[i * n + k] * inv_scale_i) * (L[j * n + k] * inv_scale_j);
                }
                L[i * n + j] = scale[i] * v * inv_root;
                L[j * n + i] = zero;
            }
        }
    }
}

/// Solve `(L L^T) x = b` in place for an `n x n` lower-triangular Cholesky factor `L`.
template <typename S>
inline void cholesky_solve_in_place(const S* L, S* x, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        S s = x[i];
        for (int32_t k = 0; k < i; ++k) {
            s -= L[i * n + k] * x[k];
        }
        x[i] = s / L[i * n + i];
    }
    for (int32_t i = n - 1; i >= 0; --i) {
        S s = x[i];
        for (int32_t k = i + 1; k < n; ++k) {
            s -= L[k * n + i] * x[k];
        }
        x[i] = s / L[i * n + i];
    }
}

/// Stage 3 — Unconstrained predictor for one articulation: solves `H qdd = tau` in place,
/// sets `v_hat = qd_work + tau * dt`, restores prescribed DOFs, and applies exact gyroscopic
/// predictor for isolated anisotropic free bodies.
template <typename S>
inline void predictor_art(
    const ModelData& m, int32_t art,
    const S* L_art, const Transform<S>* body_q,
    const S* qd_work, S* tau, S* v_hat, const S& dt,
    int32_t dof_offset = 0, int32_t body_offset = 0
) {
    const int32_t base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    const bool is_kinematic = static_cast<size_t>(art) < m.art_is_kinematic.size() &&
                              m.art_is_kinematic[static_cast<size_t>(art)] != 0;
    if (is_kinematic) {
        const S zero = ops::zero<S>();
        for (int32_t d = 0; d < n; ++d) {
            tau[base + d - dof_offset] = zero;
        }
    } else if (n > 0) {
        cholesky_solve_in_place<S>(L_art, tau + (base - dof_offset), n);
    }

    for (int32_t d = 0; d < n; ++d) {
        const int32_t idx = base + d - dof_offset;
        v_hat[idx] = qd_work[idx] + tau[idx] * dt;
    }

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        if (!m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            v_hat[d - dof_offset] = qd_work[d - dof_offset];
        }
    }

    if (!is_kinematic && m.art_root_is_free[static_cast<size_t>(art)] != 0 && j_end == j_start + 1) {
        const int32_t body = m.joint_child[static_cast<size_t>(j_start)];
        const Vec3f& principal_f = m.body_inertia[static_cast<size_t>(body)];
        if (principal_f.x != principal_f.y || principal_f.y != principal_f.z) {
            const int32_t d = m.joint_qd_start[static_cast<size_t>(j_start)] + 3 - dof_offset;
            const Vec3<S> omega(qd_work[d], qd_work[d + 1], qd_work[d + 2]);
            const Vec3<S> predicted(v_hat[d], v_hat[d + 1], v_hat[d + 2]);
            bool run_gyro = true;
            if constexpr (!is_traced_v<S>) {
                run_gyro = (omega.x != S(0) || omega.y != S(0) || omega.z != S(0) ||
                            predicted.x != S(0) || predicted.y != S(0) || predicted.z != S(0));
            }
            if (run_gyro) {
                Mat3<S> angular;
                angular.m[0][0] = L_art[21];
                angular.m[1][0] = L_art[27];
                angular.m[1][1] = L_art[28];
                angular.m[2][0] = L_art[33];
                angular.m[2][1] = L_art[34];
                angular.m[2][2] = L_art[35];
                const Quat<S> frame =
                    Quat<S>::from_concrete(m.joint_xp[static_cast<size_t>(j_start)].rot).inverse() *
                    body_q[body - body_offset].rot;
                const Mat3<S> basis = frame.to_mat3();
                const Mat3<S> mass = basis.transpose() * (angular * angular.transpose()) * basis;
                const Vec3<S> result = frame.act(gyroscopic_velocity<S>(
                    Vec3<S>::from_concrete(principal_f), mass,
                    frame.act_inv(omega), frame.act_inv(predicted), dt));
                v_hat[d + 0] = result.x;
                v_hat[d + 1] = result.y;
                v_hat[d + 2] = result.z;
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Concrete Pipeline Stages & Per-Articulation Specialization Dispatchers
// ════════════════════════════════════════════════════════════════════════════

namespace stages {

Status prescale_velocities(StepContext& ctx, void* user_ctx = nullptr);
Status forward_kinematics(StepContext& ctx, void* user_ctx = nullptr);
Status inverse_dynamics(StepContext& ctx, void* user_ctx = nullptr);
Status compute_tau(StepContext& ctx, void* user_ctx = nullptr);
Status mass_matrix(StepContext& ctx, void* user_ctx = nullptr);
Status factorize(StepContext& ctx, void* user_ctx = nullptr);
Status predictor(StepContext& ctx, void* user_ctx = nullptr);

void evaluate_joint_friction_loads(const ModelData& m, Workspace& ws);
void evaluate_joint_friction_loads(const ModelData& m, const float* q, Workspace& ws);
void cholesky_solve_art(const ModelData& m, int32_t art, float* x_at_base, const Workspace& ws);

// Per-articulation dispatch helpers honoring SpecializationRegistry*
void dispatch_fk_art(
    const ModelData& m, const float* q, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg = nullptr);
void dispatch_inverse_dynamics_art(
    const ModelData& m, const StateView& s, float dt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg = nullptr);
void dispatch_compute_tau_art(
    const ModelData& m, const Options& opt, const StateView& s, float dt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg = nullptr);
void dispatch_mass_matrix_art(
    const ModelData& m, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg = nullptr);
void dispatch_factorize_art(
    const ModelData& m, const Options& opt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg = nullptr);
void dispatch_cholesky_solve_art(
    const ModelData& m, int32_t art, float* x_at_base, const Workspace& ws,
    const SpecializationRegistry* reg = nullptr);

}  // namespace stages

}  // namespace steel_ref
