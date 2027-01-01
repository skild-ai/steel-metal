// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/metal_codegen.hpp"
#include "tools_internal.hpp"

#include "steel_ref/abi/hash.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/free_rotation.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/dynamics/rod_material.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace steel_ref {

const char* compiler_version_tag() noexcept {
    return tools_detail::kCompilerVersionTagStr;
}

namespace tools_detail {

void compute_art_body_span(
    const ModelData& m,
    int32_t art,
    int32_t& out_body_offset,
    int32_t& out_body_span
) {
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    if (j_start >= j_end) {
        out_body_offset = 0;
        out_body_span = 0;
        return;
    }
    int32_t min_b = m.joint_child[static_cast<size_t>(j_start)];
    int32_t max_b = min_b;
    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t c = m.joint_child[static_cast<size_t>(j)];
        if (c < min_b) min_b = c;
        if (c > max_b) max_b = c;
        const int32_t p = m.joint_parent[static_cast<size_t>(j)];
        if (p >= 0) {
            if (p < min_b) min_b = p;
            if (p > max_b) max_b = p;
        }
    }
    out_body_offset = min_b;
    out_body_span = max_b - min_b + 1;
}

std::vector<int32_t> build_art_dof_parent(const ModelData& m, int32_t art) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t dof0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    std::vector<int32_t> dof_parent(static_cast<size_t>(std::max(nd, 0)), -1);
    if (nd <= 0 || j1 <= j0) return dof_parent;
    std::vector<int32_t> last_dof_of_joint(static_cast<size_t>(j1 - j0), -1);
    for (int32_t j = j0; j < j1; ++j) {
        const int32_t lj = j - j0;
        const int32_t anc = m.joint_ancestor[static_cast<size_t>(j)];
        int32_t p_dof = (anc >= j0 && anc < j1) ? last_dof_of_joint[static_cast<size_t>(anc - j0)] : -1;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        for (int32_t d = ds; d < de; ++d) {
            const int32_t ld = d - dof0;
            if (ld >= 0 && ld < nd) {
                dof_parent[static_cast<size_t>(ld)] = p_dof;
                p_dof = ld;
            }
        }
        last_dof_of_joint[static_cast<size_t>(lj)] = p_dof;
    }
    return dof_parent;
}

std::vector<uint32_t> build_art_hl_indices(const std::vector<int32_t>& dof_parent) {
    const int32_t nd = static_cast<int32_t>(dof_parent.size());
    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(nd) * 4u);
    for (int32_t r = 0; r < nd; ++r) {
        std::vector<int32_t> cols;
        for (int32_t p = dof_parent[static_cast<size_t>(r)]; p >= 0;
             p = dof_parent[static_cast<size_t>(p)]) {
            cols.push_back(p);
        }
        std::reverse(cols.begin(), cols.end());
        for (int32_t c : cols) {
            indices.push_back(static_cast<uint32_t>(r * nd + c));
        }
        indices.push_back(static_cast<uint32_t>(r * nd + r));
    }
    return indices;
}

void prescale_art_velocities_traced(
    const ModelData& m,
    const Options& opt,
    int32_t art,
    const DynamicParamInputs& dyn,
    const TraceScalar& dt,
    TraceScalar* qd_work_art
) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];

    // Matches `solver_core.cpp:866-876` and `Solver.metal:797` exactly.
    const bool fused = opt.fuse_joint_velocity_limits &&
                       std::isfinite(opt.velocity_limit_activation_fraction) &&
                       (!opt.closure_direct_solve || m.closure_body_a.empty());
    const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr || dyn.effort_limit != nullptr);

    enum class StaticElig : uint8_t { AlwaysEligible, AlwaysIneligible, Dynamic };
    auto classify_elig = [&](int32_t d) noexcept -> StaticElig {
        if (!fused) return StaticElig::AlwaysEligible;
        const size_t du = static_cast<size_t>(d);
        if (m.clamps_explicit_drive_effort[du] != 0 || !std::isfinite(m.effort_limit[du])) {
            return StaticElig::AlwaysEligible;
        }
        if (dyn_drv) return StaticElig::Dynamic;
        if (!(m.effort_limit[du] > 0.0f)) return StaticElig::AlwaysEligible;
        const float ke = m.target_ke[du];
        const float kd = m.target_kd[du];
        if (ke >= 0.0f && kd > 0.0f) return StaticElig::AlwaysIneligible;
        if (ke <= 0.0f && kd <= 0.0f) return StaticElig::AlwaysEligible;
        // Sign of (ke * dt + kd) depends on runtime dt (e.g., ke > 0 && kd <= 0 at dt == 0).
        return StaticElig::Dynamic;
    };

    auto has_speed_limit = [&](int32_t d) noexcept -> bool {
        const size_t du = static_cast<size_t>(d);
        return m.velocity_limit[du] > 0.0f && std::isfinite(m.velocity_limit[du]);
    };

    bool any_speed_limited = false;
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!has_speed_limit(d)) continue;
            if (classify_elig(d) == StaticElig::AlwaysIneligible) continue;
            any_speed_limited = true;
        }
    }
    if (!any_speed_limited) return;

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar eps = ops::constant<TraceScalar>(1.0e-30);

    auto is_eligible_traced = [&](int32_t d) -> TraceBool {
        const StaticElig cls = classify_elig(d);
        if (cls == StaticElig::AlwaysEligible) return TraceBool(true);
        if (cls == StaticElig::AlwaysIneligible) return TraceBool(false);
        const size_t du = static_cast<size_t>(d);
        const int32_t ddi = d - dyn.dof_base;
        const TraceScalar ke = (dyn.target_ke != nullptr)
            ? ops::max(dyn.target_ke[ddi], zero)
            : ops::constant<TraceScalar>(m.target_ke[du]);
        const TraceScalar kd = (dyn.target_kd != nullptr)
            ? ops::max(dyn.target_kd[ddi], zero)
            : ops::constant<TraceScalar>(m.target_kd[du]);
        if (dyn.effort_limit != nullptr) {
            const TraceScalar cap_s = ops::max(dyn.effort_limit[ddi], zero);
            return !(ops::gt(ke * dt + kd, zero) && ops::gt(cap_s, zero));
        }
        return !ops::gt(ke * dt + kd, zero);
    };

    // Pass 1: find minimum ratio over eligible scalar DOFs with finite positive velocity_limit.
    TraceScalar scale = one;
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (!has_speed_limit(d)) continue;
            const StaticElig cls = classify_elig(d);
            if (cls == StaticElig::AlwaysIneligible) continue;
            const TraceScalar lim_raw = (dyn.velocity_limit != nullptr)
                ? dyn.velocity_limit[d - dyn.dof_base]
                : ops::constant<TraceScalar>(m.velocity_limit[static_cast<size_t>(d)]);
            const TraceScalar spd = ops::abs(qd_work_art[d - d0]);
            TraceBool trig = ops::gt(lim_raw, zero) && ops::gt(spd, lim_raw);
            if (cls == StaticElig::Dynamic) {
                trig = is_eligible_traced(d) && trig;
            }
            scale = ops::select(trig, ops::min(scale, lim_raw / ops::max(spd, eps)), scale);
        }
    }

    // Pass 2: uniformly scale all eligible scalar DOFs in the articulation.
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            const StaticElig cls = classify_elig(d);
            if (cls == StaticElig::AlwaysIneligible) continue;
            const int32_t ld = d - d0;
            if (cls == StaticElig::AlwaysEligible) {
                qd_work_art[ld] = qd_work_art[ld] * scale;
            } else {
                const TraceBool elig = is_eligible_traced(d);
                qd_work_art[ld] = ops::select(elig, qd_work_art[ld] * scale, qd_work_art[ld]);
            }
        }
    }
}

void apply_free_gyro_traced(
    const ModelData& m,
    int32_t art,
    const TraceScalar* L_art,
    bool is_reverse_cholesky,
    const Transform<TraceScalar>* body_q,
    const TraceScalar* qd_work,
    TraceScalar* v_hat,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t dof_offset,
    int32_t body_offset
) {
    const size_t a = static_cast<size_t>(art);
    const int32_t j_start = m.art_joint_start[a];
    const int32_t j_end = m.art_joint_start[a + 1u];
    const int32_t n = m.art_dof_count[a];
    const bool is_kin = a < m.art_is_kinematic.size() && m.art_is_kinematic[a] != 0;
    if (is_kin || n != 6 || m.art_root_is_free[a] == 0 || j_end != j_start + 1) {
        return;
    }
    const int32_t body = m.joint_child[static_cast<size_t>(j_start)];
    const Vec3f& principal_f = m.body_inertia[static_cast<size_t>(body)];
    const bool anisotropic = (dyn.body_inertia != nullptr) ||
                             (principal_f.x != principal_f.y || principal_f.y != principal_f.z);
    if (!anisotropic) return;

    const int32_t d = m.joint_qd_start[static_cast<size_t>(j_start)] + 3 - dof_offset;
    const Vec3<TraceScalar> omega(qd_work[d], qd_work[d + 1], qd_work[d + 2]);
    const Vec3<TraceScalar> predicted(v_hat[d], v_hat[d + 1], v_hat[d + 2]);

    Mat3<TraceScalar> angular_l;
    angular_l.m[0][0] = L_art[21];
    angular_l.m[1][0] = L_art[27];
    angular_l.m[1][1] = L_art[28];
    angular_l.m[2][0] = L_art[33];
    angular_l.m[2][1] = L_art[34];
    angular_l.m[2][2] = L_art[35];
    const Mat3<TraceScalar> H_ang = is_reverse_cholesky
        ? (angular_l.transpose() * angular_l)
        : (angular_l * angular_l.transpose());

    const Quat<TraceScalar> frame =
        Quat<TraceScalar>::from_concrete(m.joint_xp[static_cast<size_t>(j_start)].rot).inverse() *
        body_q[body - body_offset].rot;
    const Mat3<TraceScalar> basis = frame.to_mat3();
    const Mat3<TraceScalar> mass = basis.transpose() * H_ang * basis;
    const int32_t dbi = body - dyn.body_base;
    const Vec3<TraceScalar> principal = (dyn.body_inertia != nullptr)
        ? Vec3<TraceScalar>(
              dyn.body_inertia[3 * dbi + 0],
              dyn.body_inertia[3 * dbi + 1],
              dyn.body_inertia[3 * dbi + 2])
        : Vec3<TraceScalar>::from_concrete(principal_f);
    const Vec3<TraceScalar> result = frame.act(gyroscopic_velocity<TraceScalar>(
        principal, mass, frame.act_inv(omega), frame.act_inv(predicted), dt));
    v_hat[d + 0] = result.x;
    v_hat[d + 1] = result.y;
    v_hat[d + 2] = result.z;
}

void predictor_art_traced(
    const ModelData& m,
    int32_t art,
    const TraceScalar* L_art,
    const std::vector<int32_t>& dof_parent,
    bool use_reverse_cholesky,
    const Transform<TraceScalar>* body_q,
    const TraceScalar* qd_work,
    TraceScalar* tau,
    TraceScalar* v_hat,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t dof_offset,
    int32_t body_offset
) {
    const size_t a = static_cast<size_t>(art);
    const int32_t base = m.art_dof_start[a];
    const int32_t n = m.art_dof_count[a];
    const bool is_kinematic = a < m.art_is_kinematic.size() && m.art_is_kinematic[a] != 0;

    if (is_kinematic) {
        const TraceScalar zero = ops::zero<TraceScalar>();
        for (int32_t d = 0; d < n; ++d) {
            tau[base + d - dof_offset] = zero;
        }
    } else if (n > 0) {
        if (use_reverse_cholesky) {
            reverse_cholesky_solve_in_place<TraceScalar>(
                L_art, dof_parent, tau + (base - dof_offset), n);
        } else {
            cholesky_solve_in_place<TraceScalar>(
                L_art, tau + (base - dof_offset), n);
        }
    }

    for (int32_t d = 0; d < n; ++d) {
        const int32_t idx = base + d - dof_offset;
        v_hat[idx] = qd_work[idx] + tau[idx] * dt;
    }

    const int32_t j_start = m.art_joint_start[a];
    const int32_t j_end = m.art_joint_start[a + 1u];
    for (int32_t j = j_start; j < j_end; ++j) {
        if (!m.joint_is_prescribed(j)) continue;
        for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
             d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            v_hat[d - dof_offset] = qd_work[d - dof_offset];
        }
    }

    apply_free_gyro_traced(
        m, art, L_art, use_reverse_cholesky,
        body_q, qd_work, v_hat, dt, dyn, dof_offset, body_offset);
}

namespace {

void inverse_dynamics_art_traced(
    const ModelData& m, int32_t art,
    const TraceScalar* q, const TraceScalar* qd_work,
    const Vec3<TraceScalar>& gravity, const TraceScalar& dt,
    const Transform<TraceScalar>* body_q, const Vec3<TraceScalar>* body_com_world,
    const Vec3<TraceScalar>& origin,
    SpatialVec<TraceScalar>* joint_s, SpatialVec<TraceScalar>* body_v,
    SpatialVec<TraceScalar>* body_a, SpatialVec<TraceScalar>* body_bias,
    CompositeInertia<TraceScalar>* body_is,
    const DynamicParamInputs& dyn,
    int32_t q_offset, int32_t dof_offset, int32_t body_offset
) {
    if (dyn.body_mass == nullptr && dyn.body_inertia == nullptr) {
        inverse_dynamics_art<TraceScalar>(
            m, art, q, qd_work, nullptr, gravity, dt,
            body_q, body_com_world, origin,
            joint_s, body_v, body_a, body_bias, body_is,
            false, nullptr, q_offset, dof_offset, body_offset);
        return;
    }

    motion_sweep_art<TraceScalar>(
        m, art, q, qd_work, body_q, body_com_world, origin,
        joint_s, body_v, body_a, q_offset, dof_offset, body_offset);

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar step = ops::max(dt, zero);
    const float lin_rate_f = std::max(m.authored_linear_damping, 0.0f);
    const float ang_rate_f = std::max(m.authored_angular_damping, 0.0f);
    const TraceScalar linear_rate = ops::constant<TraceScalar>(lin_rate_f);
    const TraceScalar angular_rate = ops::constant<TraceScalar>(ang_rate_f);
    const TraceScalar max_rate = ops::constant<TraceScalar>(std::max(lin_rate_f, m.authored_angular_damping));
    const TraceScalar damping_time = ops::drag_integration_time<TraceScalar>(max_rate, step);
    const TraceScalar linear_scale = one + damping_time * linear_rate;
    const TraceScalar angular_scale = one + damping_time * angular_rate;
    const auto step_pos = ops::gt(step, zero);

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const bool is_spatial_cable = static_cast<size_t>(art) < m.art_is_spatial_cable.size() &&
                                  m.art_is_spatial_cable[static_cast<size_t>(art)] != 0;

    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const int32_t dbi = child - dyn.body_base;
        const SpatialVec<TraceScalar>& v = body_v[ci];
        const SpatialVec<TraceScalar>& a = body_a[ci];

        const Vec3<TraceScalar> com_local = body_com_world[ci] - origin;
        const Quat<TraceScalar>& rotation = body_q[ci].rot;
        const TraceScalar mass = (dyn.body_mass != nullptr)
            ? dyn.body_mass[dbi]
            : ops::constant<TraceScalar>(m.body_mass[static_cast<size_t>(child)]);
        const Vec3<TraceScalar> principal = (dyn.body_inertia != nullptr)
            ? Vec3<TraceScalar>(
                  dyn.body_inertia[3 * dbi + 0],
                  dyn.body_inertia[3 * dbi + 1],
                  dyn.body_inertia[3 * dbi + 2])
            : Vec3<TraceScalar>::from_concrete(m.body_inertia[static_cast<size_t>(child)]);

        const Vec3<TraceScalar> v_com = v.lin + cross(v.ang, com_local);
        const Vec3<TraceScalar> a_com = is_spatial_cable ? Vec3<TraceScalar>::zero() : a.lin;
        const Vec3<TraceScalar> ang_mom = rotation.act(hadamard(principal, rotation.act_inv(v.ang)));
        const Vec3<TraceScalar> ang_acc_term = is_spatial_cable
            ? Vec3<TraceScalar>::zero()
            : rotation.act(hadamard(principal, rotation.act_inv(a.ang)));
        const Vec3<TraceScalar> ang_force = ang_acc_term + cross(v.ang, ang_mom);

        const TraceScalar drag = ops::select(step_pos, mass * linear_rate, zero);
        const TraceScalar g_scale = ops::constant<TraceScalar>(m.body_gravity_scale[static_cast<size_t>(child)]);
        const Vec3<TraceScalar> force = mass * (a_com - gravity * g_scale) + drag * v_com;
        const TraceScalar ang_drag = ops::select(step_pos, angular_rate, zero);
        const Vec3<TraceScalar> torque = ang_force + ang_drag * ang_mom;

        body_bias[ci] = SpatialVec<TraceScalar>(force, torque);
        const Mat3<TraceScalar> R = rotation.to_mat3();
        body_is[ci] = CompositeInertia<TraceScalar>(
            mass * linear_scale,
            com_local,
            R * Mat3<TraceScalar>::diagonal(principal * angular_scale) * R.transpose());
    }
}

void compute_tau_art_traced(
    const ModelData& m, const Options& opt, int32_t art,
    const TraceScalar* q, const TraceScalar* qd_work,
    const TraceScalar* target_pos, const TraceScalar* target_vel,
    const TraceScalar* applied_tau, const TraceScalar& dt,
    const Transform<TraceScalar>* body_q, const Vec3<TraceScalar>* body_com_world,
    const Vec3<TraceScalar>& origin,
    const SpatialVec<TraceScalar>* joint_s, const SpatialVec<TraceScalar>* body_bias,
    SpatialVec<TraceScalar>* body_ft, TraceScalar* tau, TraceScalar* drive_k,
    TraceScalar* cable_blocks,
    const DynamicParamInputs& dyn,
    int32_t q_offset, int32_t dof_offset, int32_t body_offset, int32_t joint_offset
) {
    if (dyn.target_ke == nullptr && dyn.target_kd == nullptr &&
        dyn.effort_limit == nullptr && dyn.passive_damping == nullptr) {
        compute_tau_art<TraceScalar>(
            m, opt, art, q, qd_work, target_pos, target_vel, applied_tau, dt,
            body_q, body_com_world, origin,
            joint_s, body_bias, body_ft, tau, drive_k,
            cable_blocks, nullptr, nullptr, nullptr,
            q_offset, dof_offset, body_offset, joint_offset);
        return;
    }

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j_start; j < j_end; ++j) {
        body_ft[m.joint_child[static_cast<size_t>(j)] - body_offset] = SpatialVec<TraceScalar>::zero();
    }

    for (int32_t j = j_end - 1; j >= j_start; --j) {
        const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const SpatialVec<TraceScalar> f = body_bias[ci] + body_ft[ci];
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        const Vec3<TraceScalar> child_arm = body_q[ci].rot.act(
            Vec3<TraceScalar>::from_concrete(m.body_com[static_cast<size_t>(child)]) -
            Vec3<TraceScalar>::from_concrete(m.joint_xc[static_cast<size_t>(j)].pos));
        const Vec3<TraceScalar> com_local = body_com_world[ci] - origin;
        const bool is_inext_cable = m.joint_is_inextensible_cable(j);
        const bool is_ext_cable = (type == JointType::Cable) && !is_inext_cable;

        for (int32_t d = ds; d < de; ++d) {
            const SpatialVec<TraceScalar>& s = joint_s[d - dof_offset];
            Vec3<TraceScalar> linear;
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
            const SpatialVec<TraceScalar> shifted(
                f.lin,
                f.ang + cross(child_com_offset<TraceScalar>(m, j, q, body_q, body_com_world, q_offset, body_offset), f.lin));
            body_ft[parent - body_offset] += shifted;
        }
    }

    const TraceScalar zero = ops::zero<TraceScalar>();
    const int32_t dof_base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t dof_end = dof_base + m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t d = dof_base; d < dof_end; ++d) {
        const TraceScalar c = (dyn.passive_damping != nullptr)
            ? ops::max(dyn.passive_damping[d - dyn.dof_base], zero)
            : ops::constant<TraceScalar>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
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
                const TraceScalar c = (dyn.passive_damping != nullptr)
                    ? ops::max(dyn.passive_damping[d - dyn.dof_base], zero)
                    : ops::constant<TraceScalar>(std::max(m.passive_damping[static_cast<size_t>(d)], 0.0f));
                drive_k[d - dof_offset] = zero;
                tau[d - dof_offset] += c * qd_work[d - dof_offset];
            }
            const Quat<TraceScalar> q_rest = Quat<TraceScalar>::from_concrete(m.joint_rest_q[static_cast<size_t>(j)]);
            const int32_t jj = j - joint_offset;
            const int32_t block_base = jj * 36;
            const Vec3<TraceScalar> zero_v = Vec3<TraceScalar>::zero();

            auto damp_at = [&](int32_t d_idx) -> TraceScalar {
                return (dyn.passive_damping != nullptr)
                    ? ops::max(dyn.passive_damping[d_idx - dyn.dof_base], zero)
                    : ops::constant<TraceScalar>(m.passive_damping[static_cast<size_t>(d_idx)]);
            };

            if (de - ds == 3) {
                const Quat<TraceScalar> qj(
                    q[cs - q_offset], q[cs + 1 - q_offset],
                    q[cs + 2 - q_offset], q[cs + 3 - q_offset]);
                const Vec3<TraceScalar> w(
                    qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<TraceScalar> ke(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<TraceScalar> kd(damp_at(ds), damp_at(ds + 1), damp_at(ds + 2));
                const auto res = rod_linearize3<TraceScalar>(
                    qj, q_rest, w, ke, kd, dt, zero, zero, false, zero_v, zero_v);
                tau[ds + 0 - dof_offset] += res.tau.x;
                tau[ds + 1 - dof_offset] += res.tau.y;
                tau[ds + 2 - dof_offset] += res.tau.z;
                if (cable_blocks != nullptr) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            cable_blocks[block_base + r * 6 + c] = res.block.m[r][c];
                        }
                    }
                }
            } else {
                const Vec3<TraceScalar> pj(
                    q[cs - q_offset], q[cs + 1 - q_offset], q[cs + 2 - q_offset]);
                const Quat<TraceScalar> qj(
                    q[cs + 3 - q_offset], q[cs + 4 - q_offset],
                    q[cs + 5 - q_offset], q[cs + 6 - q_offset]);
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                const Vec3<TraceScalar> lever = qj.act(
                    Transform<TraceScalar>::from_concrete(m.joint_xc[static_cast<size_t>(j)]).inverse().point(
                        Vec3<TraceScalar>::from_concrete(m.body_com[static_cast<size_t>(child)])));
                const Vec3<TraceScalar> v_com(
                    qd_work[ds - dof_offset], qd_work[ds + 1 - dof_offset], qd_work[ds + 2 - dof_offset]);
                const Vec3<TraceScalar> w(
                    qd_work[ds + 3 - dof_offset], qd_work[ds + 4 - dof_offset], qd_work[ds + 5 - dof_offset]);
                const Vec3<TraceScalar> ke_lin(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 1)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 2)]));
                const Vec3<TraceScalar> kd_lin(damp_at(ds), damp_at(ds + 1), damp_at(ds + 2));
                const Vec3<TraceScalar> ke_ang(
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 3)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 4)]),
                    ops::constant<TraceScalar>(m.passive_stiffness[static_cast<size_t>(ds + 5)]));
                const Vec3<TraceScalar> kd_ang(damp_at(ds + 3), damp_at(ds + 4), damp_at(ds + 5));
                const auto res = rod_linearize6<TraceScalar>(
                    pj, qj, q_rest, v_com, w, lever,
                    ke_lin, kd_lin, ke_ang, kd_ang, dt,
                    zero, zero, false, zero_v, zero_v);
                tau[ds + 0 - dof_offset] += res.tau_lin.x;
                tau[ds + 1 - dof_offset] += res.tau_lin.y;
                tau[ds + 2 - dof_offset] += res.tau_lin.z;
                tau[ds + 3 - dof_offset] += res.tau_ang.x;
                tau[ds + 4 - dof_offset] += res.tau_ang.y;
                tau[ds + 5 - dof_offset] += res.tau_ang.z;
                if (cable_blocks != nullptr) {
                    for (int k = 0; k < 36; ++k) {
                        cable_blocks[block_base + k] = res.block[static_cast<size_t>(k)];
                    }
                }
            }
            continue;
        }

        if (!joint_has_scalar_coords(type)) continue;

        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const int32_t ld = d - dof_offset;
            const int32_t ddi = d - dyn.dof_base;
            const TraceScalar coord = q[cs + (d - ds) - q_offset];
            tau[ld] -= ops::constant<TraceScalar>(m.passive_stiffness[du]) *
                       (coord - ops::constant<TraceScalar>(m.spring_reference[du]));

            const float ke_f = m.target_ke[du];
            const float kd_f = m.target_kd[du];
            const float cap_f = m.effort_limit[du];
            const bool augmented = m.clamps_explicit_drive_effort[du] != 0;
            if (!(augmented || !std::isfinite(cap_f))) continue;

            const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr);
            if (!dyn_drv && ke_f <= 0.0f && kd_f <= 0.0f) continue;

            const TraceScalar ke = (dyn.target_ke != nullptr)
                ? ops::max(dyn.target_ke[ddi], zero)
                : ops::constant<TraceScalar>(ke_f);
            const TraceScalar kd = (dyn.target_kd != nullptr)
                ? ops::max(dyn.target_kd[ddi], zero)
                : ops::constant<TraceScalar>(kd_f);
            TraceScalar K = ke * dt * dt + kd * dt;

            TraceScalar error = coord - target_pos[ld];
            if (type == JointType::Revolute && !augmented) {
                const TraceScalar pi = ops::constant<TraceScalar>(3.14159265358979323846);
                const TraceScalar two_pi = ops::constant<TraceScalar>(6.28318530717958647692);
                error -= two_pi * ops::floor((error + pi) / two_pi);
            }
            TraceScalar effort = -(ke * (error + dt * qd_work[ld]) +
                                   kd * (qd_work[ld] - target_vel[ld]));
            if (augmented && std::isfinite(cap_f)) {
                const TraceScalar cap = (dyn.effort_limit != nullptr)
                    ? ops::max(dyn.effort_limit[ddi], zero)
                    : ops::constant<TraceScalar>(cap_f);
                if (opt.scale_saturated_drives) {
                    const TraceScalar abs_eff = ops::abs(effort);
                    const auto sat = ops::gt(abs_eff, cap);
                    const TraceScalar safe_abs = ops::select(sat, abs_eff, ops::one<TraceScalar>());
                    K = ops::select(sat, K * (cap / safe_abs), K);
                }
                effort = ops::clamp(effort, -cap, cap);
            }
            const auto k_pos = ops::gt(K, zero);
            drive_k[ld] += ops::select(k_pos, K, zero);
            tau[ld] += ops::select(k_pos, effort, zero);
        }
    }
}

}  // namespace

TracedArtKinDyn trace_art_kin_id_tau_crba(
    const ModelData& m,
    const Options& opt,
    int32_t art,
    const TraceScalar* q_art,
    const TraceScalar* qd_art,
    const TraceScalar* tpos_art,
    const TraceScalar* tvel_art,
    const TraceScalar* atau_art,
    const Vec3<TraceScalar>& gravity,
    const TraceScalar& dt,
    const DynamicParamInputs& dyn,
    int32_t q_offset,
    int32_t dof_offset,
    int32_t body_offset,
    int32_t body_span,
    int32_t joint_offset,
    bool prescale_velocities,
    const TraceScalar* body_radius_art
) {
    TracedArtKinDyn out;
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    const TraceScalar zero = ops::zero<TraceScalar>();

    out.qd_work.assign(qd_art, qd_art + nd);
    if (prescale_velocities) {
        prescale_art_velocities_traced(m, opt, art, dyn, dt, out.qd_work.data());
    }

    out.body_q.resize(static_cast<size_t>(body_span));
    out.body_com.resize(static_cast<size_t>(body_span));
    out.joint_s.resize(static_cast<size_t>(nd));
    out.body_v.resize(static_cast<size_t>(body_span));
    out.tau.assign(static_cast<size_t>(nd), zero);
    out.H.assign(static_cast<size_t>(nd * nd), zero);
    if (body_radius_art != nullptr) {
        out.body_speed.assign(static_cast<size_t>(body_span), zero);
        out.body_v_com.assign(static_cast<size_t>(body_span), Vec3<TraceScalar>::zero());
        out.body_va.assign(static_cast<size_t>(body_span), Vec3<TraceScalar>::zero());
    }

    if (nb <= 0) {
        out.origin = Vec3<TraceScalar>::zero();
        return out;
    }

    std::vector<SpatialVec<TraceScalar>> body_a(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_bias(static_cast<size_t>(body_span));
    std::vector<SpatialVec<TraceScalar>> body_ft(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_is(static_cast<size_t>(body_span));
    std::vector<CompositeInertia<TraceScalar>> body_ic(static_cast<size_t>(body_span));
    std::vector<TraceScalar> drive_k(static_cast<size_t>(nd), zero);
    std::vector<TraceScalar> cable_blocks(m.has_cable_joints ? static_cast<size_t>(nb * 36) : 0u);

    out.origin = forward_kinematics_art<TraceScalar>(
        m, art, q_art, out.body_q.data(), out.body_com.data(), q_offset, body_offset);

    inverse_dynamics_art_traced(
        m, art, q_art, out.qd_work.data(), gravity, dt,
        out.body_q.data(), out.body_com.data(), out.origin,
        out.joint_s.data(), out.body_v.data(), body_a.data(), body_bias.data(), body_is.data(),
        dyn, q_offset, dof_offset, body_offset);

    if (body_radius_art != nullptr) {
        for (int32_t j = j_start; j < j_end; ++j) {
            const int32_t ci = m.joint_child[static_cast<size_t>(j)] - body_offset;
            const Vec3<TraceScalar> com_local = out.body_com[static_cast<size_t>(ci)] - out.origin;
            const Vec3<TraceScalar> vl = out.body_v[static_cast<size_t>(ci)].lin;
            const Vec3<TraceScalar> va = out.body_v[static_cast<size_t>(ci)].ang;
            const Vec3<TraceScalar> v_com = vl + cross(va, com_local);
            out.body_speed[static_cast<size_t>(ci)] =
                length(v_com) + length(va) * body_radius_art[static_cast<size_t>(ci)];
            out.body_v_com[static_cast<size_t>(ci)] = v_com;
            out.body_va[static_cast<size_t>(ci)] = va;
        }
    }

    compute_tau_art_traced(
        m, opt, art, q_art, out.qd_work.data(), tpos_art, tvel_art, atau_art, dt,
        out.body_q.data(), out.body_com.data(), out.origin,
        out.joint_s.data(), body_bias.data(), body_ft.data(), out.tau.data(), drive_k.data(),
        m.has_cable_joints ? cable_blocks.data() : nullptr,
        dyn, q_offset, dof_offset, body_offset, joint_offset);

    if (nd > 0) {
        mass_matrix_art<TraceScalar>(
            m, art, out.joint_s.data(), body_is.data(), drive_k.data(),
            body_ic.data(), out.H.data(),
            m.has_cable_joints ? cable_blocks.data() : nullptr,
            dof_offset, body_offset, joint_offset);
    }
    return out;
}

}  // namespace tools_detail

// ════════════════════════════════════════════════════════════════════════════
// Joint-Constraint PGS Tracer, Dynamic Slots & Tape-Backed Kernel Adapters
// ════════════════════════════════════════════════════════════════════════════

namespace {

using namespace tools_detail;

inline bool dof_emits_drive_row_static(const ModelData& m, int32_t d) noexcept {
    const size_t du = static_cast<size_t>(d);
    const float cap_eff = m.effort_limit[du];
    const float ke_f = m.target_ke[du];
    const float kd_f = m.target_kd[du];
    return m.clamps_explicit_drive_effort[du] == 0 &&
           std::isfinite(cap_eff) && cap_eff > 0.0f &&
           (ke_f > 0.0f || kd_f > 0.0f);
}

struct TracedJointRow {
    enum class Kind : uint8_t { JointLimit = 0, Drive = 1, VelocityLimit = 2, Mimic = 3 };
    Kind kind = Kind::JointLimit;
    int32_t local_dof = 0;
    int32_t leader_dof = -1;
    int32_t drive_warm_slot = -1;
    int32_t world_row_ordinal = -1;
    TraceScalar sign;
    TraceScalar scale;
    TraceScalar diag;
    TraceScalar rhs;
    TraceScalar mu;
    TraceScalar cap;
    TraceScalar vlim;
    bool has_fused_vlim = false;
    TraceBool active;
    std::vector<TraceScalar> y;
};

struct TracedWorldPosLamIO {
    const std::vector<TraceScalar>* seeded_drive_lam = nullptr;
    const std::vector<int32_t>* mimic_ord_by_global = nullptr;
    const std::vector<int32_t>* limit_lo_ord_of_world_dof = nullptr;
    const std::vector<int32_t>* limit_hi_ord_of_world_dof = nullptr;
    const std::vector<int32_t>* drive_ord_of_world_dof = nullptr;
    const std::vector<int32_t>* vlim_ord_of_world_dof = nullptr;
    int32_t world_dof_base = 0;

    std::vector<TraceScalar> mimic_lam_out;
    std::vector<TraceScalar> limit_lam_out;
    std::vector<TraceScalar> drive_lam_out;
    std::vector<TraceScalar> vlim_lam_out;
    std::vector<TraceBool> vlim_active_out;
};

void solve_art_joint_constraints_traced(
    const ModelData& m, const Options& opt, int32_t art,
    const TraceScalar* q_art, const TraceScalar* tpos_art, const TraceScalar* tvel_art,
    const TraceScalar* L_art, const std::vector<int32_t>& dof_parent, bool use_reverse,
    bool loop_rolled_pgs,
    const DynamicParamInputs& dyn,
    const TraceScalar* v_hat, const TraceScalar& dt,
    TraceScalar* v_out,
    TracedWorldPosLamIO* pos_lam_io
) {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t q0 = m.joint_q_start[static_cast<size_t>(j0)];
    const int32_t nq_art = m.joint_q_start[static_cast<size_t>(j1)] - q0;
    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t i = 0; i < nd; ++i) v_out[i] = v_hat[i];
    if (nd <= 0 || opt.iterations <= 0) return;

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();
    const TraceScalar cfm = ops::constant<TraceScalar>(opt.cfm);
    const TraceScalar beta = ops::constant<TraceScalar>(opt.beta);
    const TraceScalar omega = ops::constant<TraceScalar>(opt.omega);
    const TraceScalar singular_diag = ops::constant<TraceScalar>(opt.cfm * 4.0f);

    auto solve_unit = [&](int32_t ld, const TraceScalar& sgn) -> std::vector<TraceScalar> {
        std::vector<TraceScalar> y(static_cast<size_t>(nd), zero);
        y[static_cast<size_t>(ld)] = sgn;
        if (use_reverse) {
            reverse_cholesky_solve_in_place<TraceScalar>(L_art, dof_parent, y.data(), nd);
        } else {
            cholesky_solve_in_place<TraceScalar>(L_art, y.data(), nd);
        }
        return y;
    };

    std::vector<std::vector<TraceScalar>> inv_h_col(static_cast<size_t>(nd));
    auto get_inv_h_col = [&](int32_t ld) -> const std::vector<TraceScalar>& {
        if (inv_h_col[static_cast<size_t>(ld)].empty()) {
            inv_h_col[static_cast<size_t>(ld)] = solve_unit(ld, one);
        }
        return inv_h_col[static_cast<size_t>(ld)];
    };

    std::vector<TracedJointRow> rows;

    // 1. Mimics (same-articulation bilateral rows; bounds-checked for safety).
    for (size_t mi = 0; mi < m.mimics.size(); ++mi) {
        const auto& mimic = m.mimics[mi];
        if (!mimic.enabled) continue;
        const int32_t follower = mimic.follower_dof;
        const int32_t leader = mimic.leader_dof;
        if (follower < 0 || follower >= m.dof_count || leader < 0 || leader >= m.dof_count) continue;
        if (static_cast<size_t>(follower) >= m.art_of_dof.size() ||
            static_cast<size_t>(leader) >= m.art_of_dof.size()) {
            continue;
        }
        if (m.art_of_dof[static_cast<size_t>(follower)] != art ||
            m.art_of_dof[static_cast<size_t>(leader)] != art) {
            continue;
        }
        if (follower == leader) continue;
        const int32_t lf = follower - d0;
        const int32_t ll = leader - d0;
        const int32_t cf = mimic.follower_coord - q0;
        const int32_t cl = mimic.leader_coord - q0;
        if (lf < 0 || lf >= nd || ll < 0 || ll >= nd ||
            cf < 0 || cf >= nq_art || cl < 0 || cl >= nq_art) {
            continue;
        }
        const TraceScalar sc = ops::constant<TraceScalar>(mimic.scale);
        const TraceScalar off = ops::constant<TraceScalar>(mimic.offset);
        const auto& col_f = get_inv_h_col(lf);
        const auto& col_l = get_inv_h_col(ll);

        TracedJointRow row;
        row.kind = TracedJointRow::Kind::Mimic;
        row.local_dof = lf;
        row.leader_dof = ll;
        if (pos_lam_io != nullptr && pos_lam_io->mimic_ord_by_global != nullptr &&
            mi < pos_lam_io->mimic_ord_by_global->size()) {
            row.world_row_ordinal = (*pos_lam_io->mimic_ord_by_global)[mi];
        }
        row.sign = one;
        row.scale = sc;
        row.y.resize(static_cast<size_t>(nd));
        for (int32_t k = 0; k < nd; ++k) {
            row.y[static_cast<size_t>(k)] = col_f[static_cast<size_t>(k)] - sc * col_l[static_cast<size_t>(k)];
        }
        row.diag = row.y[static_cast<size_t>(lf)] - sc * row.y[static_cast<size_t>(ll)] + cfm;
        const TraceScalar phi = q_art[cf] - off - sc * q_art[cl];
        row.rhs = beta * phi / dt;
        row.active = TraceBool(true);
        rows.push_back(std::move(row));
    }

    // 1a. Joint position limits
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type)) continue;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const int32_t ld = d - d0;
            const int32_t ddi = d - dyn.dof_base;
            const int32_t lc = cs + (d - ds) - q0;
            const float lower = m.limit_lower[du];
            const float upper = m.limit_upper[du];
            if (!std::isfinite(lower) && !std::isfinite(upper)) continue;

            const TraceScalar qv = q_art[lc];
            const TraceScalar gap = ops::constant<TraceScalar>(opt.joint_limit_activation_gap);
            const TraceScalar spd_scale = ops::constant<TraceScalar>(
                opt.joint_limit_activation_speed_scale > 0.0f ? opt.joint_limit_activation_speed_scale : 0.0f);
            const TraceScalar reach = gap + spd_scale * dt * ops::abs(v_hat[ld]);
            const bool finite_reach = std::isfinite(opt.joint_limit_activation_gap);

            auto add_lim = [&](float sgn_f, const TraceScalar& phi, int32_t lim_ord) {
                TracedJointRow row;
                row.kind = TracedJointRow::Kind::JointLimit;
                row.local_dof = ld;
                row.world_row_ordinal = lim_ord;
                row.sign = ops::constant<TraceScalar>(sgn_f);
                const auto& col = get_inv_h_col(ld);
                row.y.resize(static_cast<size_t>(nd));
                for (int32_t k = 0; k < nd; ++k) row.y[static_cast<size_t>(k)] = row.sign * col[static_cast<size_t>(k)];
                row.diag = col[static_cast<size_t>(ld)] + cfm;
                const TraceBool pen = ops::lt(phi, zero);
                row.rhs = ops::select(pen, beta * phi / dt, phi / dt);
                row.active = finite_reach ? ops::le(phi, reach) : TraceBool(true);
                rows.push_back(std::move(row));
            };
            const int32_t wd = (pos_lam_io != nullptr) ? (d - pos_lam_io->world_dof_base) : -1;
            if (std::isfinite(lower)) {
                const TraceScalar lo_s = (dyn.limit_lower != nullptr)
                    ? dyn.limit_lower[ddi] : ops::constant<TraceScalar>(lower);
                const int32_t ord = (pos_lam_io != nullptr && pos_lam_io->limit_lo_ord_of_world_dof != nullptr &&
                                     wd >= 0 && static_cast<size_t>(wd) < pos_lam_io->limit_lo_ord_of_world_dof->size())
                    ? (*pos_lam_io->limit_lo_ord_of_world_dof)[static_cast<size_t>(wd)] : -1;
                add_lim(1.0f, qv - lo_s, ord);
            }
            if (std::isfinite(upper)) {
                const TraceScalar hi_s = (dyn.limit_upper != nullptr)
                    ? dyn.limit_upper[ddi] : ops::constant<TraceScalar>(upper);
                const int32_t ord = (pos_lam_io != nullptr && pos_lam_io->limit_hi_ord_of_world_dof != nullptr &&
                                     wd >= 0 && static_cast<size_t>(wd) < pos_lam_io->limit_hi_ord_of_world_dof->size())
                    ? (*pos_lam_io->limit_hi_ord_of_world_dof)[static_cast<size_t>(wd)] : -1;
                add_lim(-1.0f, hi_s - qv, ord);
            }
        }
    }

    // 1b. Finite-effort implicit PD drives
    const bool fused_vlim_opt = opt.fuse_joint_velocity_limits &&
                                std::isfinite(opt.velocity_limit_activation_fraction) &&
                                (!opt.closure_direct_solve || m.closure_body_a.empty());
    const bool dyn_drv = (dyn.target_ke != nullptr || dyn.target_kd != nullptr || dyn.effort_limit != nullptr);
    for (int32_t j = j0; j < j1; ++j) {
        const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
        if (!joint_has_scalar_coords(type)) continue;
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
        const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const float cap_eff = m.effort_limit[du];
            const float ke_f = m.target_ke[du];
            const float kd_f = m.target_kd[du];
            if (m.clamps_explicit_drive_effort[du] != 0 ||
                !std::isfinite(cap_eff) ||
                (dyn.effort_limit == nullptr && !(cap_eff > 0.0f)) ||
                (!dyn_drv && !(ke_f > 0.0f || kd_f > 0.0f))) {
                continue;
            }
            const int32_t ld = d - d0;
            const int32_t ddi = d - dyn.dof_base;
            const int32_t lc = cs + (d - ds) - q0;
            const TraceScalar ke = (dyn.target_ke != nullptr)
                ? ops::max(dyn.target_ke[ddi], zero) : ops::constant<TraceScalar>(ke_f);
            const TraceScalar kd = (dyn.target_kd != nullptr)
                ? ops::max(dyn.target_kd[ddi], zero) : ops::constant<TraceScalar>(kd_f);
            const TraceScalar cap_s = (dyn.effort_limit != nullptr)
                ? ops::max(dyn.effort_limit[ddi], zero) : ops::constant<TraceScalar>(cap_eff);
            const TraceScalar gain = ke * dt + kd;
            const TraceScalar safe_gain = ops::max(gain, ops::constant<TraceScalar>(1.0e-30));
            const TraceScalar error = tpos_art[ld] - q_art[lc];
            const TraceScalar tv = (ke * error + kd * tvel_art[ld]) / safe_gain;
            const TraceScalar mu = one / (dt * safe_gain);
            const auto& col = get_inv_h_col(ld);

            TracedJointRow row;
            row.kind = TracedJointRow::Kind::Drive;
            row.local_dof = ld;
            if (pos_lam_io != nullptr && pos_lam_io->drive_ord_of_world_dof != nullptr) {
                const int32_t wd = d - pos_lam_io->world_dof_base;
                if (wd >= 0 && static_cast<size_t>(wd) < pos_lam_io->drive_ord_of_world_dof->size()) {
                    const int32_t ord = (*pos_lam_io->drive_ord_of_world_dof)[static_cast<size_t>(wd)];
                    row.drive_warm_slot = ord;
                    row.world_row_ordinal = ord;
                }
            }
            row.sign = one;
            row.y = col;
            row.mu = mu;
            row.diag = col[static_cast<size_t>(ld)] + mu;
            row.rhs = -tv;
            row.cap = dt * cap_s;
            const float vl = m.velocity_limit[du];
            if (fused_vlim_opt && std::isfinite(vl) && vl > 0.0f) {
                row.has_fused_vlim = true;
                row.vlim = (dyn.velocity_limit != nullptr)
                    ? ops::max(dyn.velocity_limit[ddi], zero) : ops::constant<TraceScalar>(vl);
            }
            row.active = ops::gt(gain, zero) && ops::gt(cap_s, zero);
            rows.push_back(std::move(row));
        }
    }

    // 4. Joint velocity limits
    const float vlim_frac = opt.velocity_limit_activation_fraction;
    if (std::isfinite(vlim_frac)) {
        for (int32_t j = j0; j < j1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type) && type != JointType::Free) continue;
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
            for (int32_t d = ds; d < de; ++d) {
                const size_t du = static_cast<size_t>(d);
                const float limit = m.velocity_limit[du];
                if (!(limit > 0.0f) || !std::isfinite(limit)) continue;
                const int32_t ld = d - d0;
                const int32_t ddi = d - dyn.dof_base;
                const bool can_be_row_drive =
                    joint_has_scalar_coords(type) &&
                    m.clamps_explicit_drive_effort[du] == 0 &&
                    std::isfinite(m.effort_limit[du]) &&
                    (dyn.effort_limit != nullptr || m.effort_limit[du] > 0.0f);
                const bool always_bounded_drive =
                    !dyn_drv && can_be_row_drive &&
                    m.target_ke[du] >= 0.0f && m.target_kd[du] > 0.0f;
                if (always_bounded_drive && fused_vlim_opt) continue;

                const TraceScalar lim_s = (dyn.velocity_limit != nullptr)
                    ? ops::max(dyn.velocity_limit[ddi], zero) : ops::constant<TraceScalar>(limit);
                TraceBool bounded_drv_traced(always_bounded_drive);
                if (can_be_row_drive && !always_bounded_drive &&
                    (dyn_drv || m.target_ke[du] > 0.0f || m.target_kd[du] > 0.0f)) {
                    const TraceScalar ke = (dyn.target_ke != nullptr)
                        ? ops::max(dyn.target_ke[ddi], zero) : ops::constant<TraceScalar>(m.target_ke[du]);
                    const TraceScalar kd = (dyn.target_kd != nullptr)
                        ? ops::max(dyn.target_kd[ddi], zero) : ops::constant<TraceScalar>(m.target_kd[du]);
                    const TraceScalar cap_s = (dyn.effort_limit != nullptr)
                        ? ops::max(dyn.effort_limit[ddi], zero) : ops::constant<TraceScalar>(m.effort_limit[du]);
                    bounded_drv_traced = ops::gt(ke * dt + kd, zero) && ops::gt(cap_s, zero);
                }
                TraceBool act = ops::gt(lim_s, zero);
                if (fused_vlim_opt && can_be_row_drive) {
                    act = act && !bounded_drv_traced;
                }
                if (vlim_frac > 0.0f) {
                    const TraceBool speed_trig =
                        ops::ge(ops::abs(v_hat[ld]), ops::constant<TraceScalar>(vlim_frac) * lim_s);
                    act = act && (bounded_drv_traced || speed_trig);
                }
                const auto& col = get_inv_h_col(ld);
                int32_t vlim_base_ord = -1;
                if (pos_lam_io != nullptr && pos_lam_io->vlim_ord_of_world_dof != nullptr) {
                    const int32_t wd = d - pos_lam_io->world_dof_base;
                    if (wd >= 0 && static_cast<size_t>(wd) < pos_lam_io->vlim_ord_of_world_dof->size()) {
                        vlim_base_ord = (*pos_lam_io->vlim_ord_of_world_dof)[static_cast<size_t>(wd)];
                    }
                }
                int32_t vlim_side = 0;
                for (float sgn_f : {1.0f, -1.0f}) {
                    TracedJointRow row;
                    row.kind = TracedJointRow::Kind::VelocityLimit;
                    row.local_dof = ld;
                    row.world_row_ordinal = (vlim_base_ord >= 0) ? (vlim_base_ord + vlim_side) : -1;
                    ++vlim_side;
                    row.sign = ops::constant<TraceScalar>(sgn_f);
                    row.y.resize(static_cast<size_t>(nd));
                    for (int32_t k = 0; k < nd; ++k) row.y[static_cast<size_t>(k)] = row.sign * col[static_cast<size_t>(k)];
                    row.diag = col[static_cast<size_t>(ld)] + cfm;
                    row.rhs = lim_s;
                    row.active = act;
                    rows.push_back(std::move(row));
                }
            }
        }
    }

    if (rows.empty()) return;

    // Seed & realize warm-started finite-effort drive impulses before PGS sweep 0,
    // matching `constraints_and_pgs.cpp:1281-1286,2642-2650` and `Solver.metal:9990-9991`.
    const size_t n_rows = rows.size();
    std::vector<TraceScalar> v_init(v_hat, v_hat + nd);
    std::vector<TraceScalar> lam_init(n_rows, zero);
    if (pos_lam_io != nullptr && pos_lam_io->seeded_drive_lam != nullptr) {
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& row = rows[r];
            if (row.kind != TracedJointRow::Kind::Drive || row.drive_warm_slot < 0) continue;
            const TraceBool run = row.active && ops::gt(row.diag, singular_diag);
            const TraceScalar prev = (*pos_lam_io->seeded_drive_lam)[static_cast<size_t>(row.drive_warm_slot)];
            const TraceScalar clamped = ops::min(ops::max(prev, -row.cap), row.cap);
            const TraceScalar l0 = ops::select(run, clamped, zero);
            lam_init[r] = l0;
            for (int32_t k = 0; k < nd; ++k) {
                v_init[static_cast<size_t>(k)] = v_init[static_cast<size_t>(k)] + row.y[static_cast<size_t>(k)] * l0;
            }
        }
    }

    auto export_row_lambdas = [&](auto&& get_final_lam) {
        if (pos_lam_io == nullptr) return;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& row = rows[r];
            if (row.world_row_ordinal < 0) continue;
            const size_t ord = static_cast<size_t>(row.world_row_ordinal);
            const TraceScalar fl = get_final_lam(r);
            switch (row.kind) {
                case TracedJointRow::Kind::Mimic:
                    if (ord < pos_lam_io->mimic_lam_out.size()) pos_lam_io->mimic_lam_out[ord] = fl;
                    break;
                case TracedJointRow::Kind::JointLimit:
                    if (ord < pos_lam_io->limit_lam_out.size()) pos_lam_io->limit_lam_out[ord] = fl;
                    break;
                case TracedJointRow::Kind::Drive:
                    if (ord < pos_lam_io->drive_lam_out.size()) pos_lam_io->drive_lam_out[ord] = fl;
                    break;
                case TracedJointRow::Kind::VelocityLimit:
                    if (ord < pos_lam_io->vlim_lam_out.size()) {
                        pos_lam_io->vlim_lam_out[ord] = fl;
                        pos_lam_io->vlim_active_out[ord] = row.active;
                    }
                    break;
            }
        }
    };

    // Roll iterative PGS sweeps into a structured `TraceLoop` region while preserving
    // compile-time constants & zero-sparsity inside the loop body.
    if (loop_rolled_pgs && opt.iterations > 1) {
        TraceTape& parent_tape = TraceTape::active();
        const auto& parent_nodes = parent_tape.nodes();
        const size_t state_size = static_cast<size_t>(nd) + n_rows;

        std::vector<uint32_t> init_state(state_size, parent_tape.zero_id());
        for (int32_t k = 0; k < nd; ++k) init_state[static_cast<size_t>(k)] = v_init[static_cast<size_t>(k)].id;
        for (size_t r = 0; r < n_rows; ++r) init_state[static_cast<size_t>(nd) + r] = lam_init[r].id;

        std::vector<uint32_t> invariant_inputs;
        std::unordered_map<uint32_t, uint32_t> inv_map;
        struct CapturedVal {
            bool is_const = false;
            double const_val = 0.0;
            uint32_t inv_index = 0;
        };
        auto capture = [&](uint32_t parent_id) -> CapturedVal {
            const TraceNode& pn = parent_nodes[parent_id];
            if (pn.op == TraceOp::Const) return CapturedVal{true, pn.imm, 0u};
            if (auto it = inv_map.find(parent_id); it != inv_map.end()) {
                return CapturedVal{false, 0.0, it->second};
            }
            const uint32_t idx = static_cast<uint32_t>(invariant_inputs.size());
            invariant_inputs.push_back(parent_id);
            inv_map.emplace(parent_id, idx);
            return CapturedVal{false, 0.0, idx};
        };

        struct CapturedRow {
            TracedJointRow::Kind kind;
            int32_t local_dof;
            int32_t leader_dof;
            bool has_fused_vlim;
            CapturedVal sign, scale, diag, rhs, mu, cap, vlim, run;
            std::vector<CapturedVal> y;
        };
        std::vector<CapturedRow> crows(n_rows);
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& row = rows[r];
            const TraceBool run = row.active && ops::gt(row.diag, singular_diag);
            const TraceScalar run_f = ops::select(run, one, zero);
            crows[r].kind = row.kind;
            crows[r].local_dof = row.local_dof;
            crows[r].leader_dof = row.leader_dof;
            crows[r].has_fused_vlim = row.has_fused_vlim;
            crows[r].sign = capture(row.sign.id);
            crows[r].scale = capture(row.scale.id);
            crows[r].diag = capture(row.diag.id);
            crows[r].rhs  = capture(row.rhs.id);
            crows[r].mu   = capture(row.mu.id);
            crows[r].cap  = capture(row.cap.id);
            crows[r].vlim = capture(row.vlim.id);
            crows[r].run  = capture(run_f.id);
            crows[r].y.resize(static_cast<size_t>(nd));
            for (int32_t k = 0; k < nd; ++k) {
                crows[r].y[static_cast<size_t>(k)] = capture(row.y[static_cast<size_t>(k)].id);
            }
        }

        TraceTape body;
        {
            TraceTape::Scope body_scope(body);
            const uint32_t b_st_in  = body.add_input_slot("state", static_cast<uint32_t>(state_size));
            const uint32_t b_inv_in = body.add_input_slot("invariant", static_cast<uint32_t>(invariant_inputs.size()));
            const uint32_t b_st_out = body.add_output_slot("state_next", static_cast<uint32_t>(state_size));

            auto load_c = [&](const CapturedVal& cv) -> TraceScalar {
                if (cv.is_const) return ops::constant<TraceScalar>(cv.const_val);
                return TraceScalar::input(b_inv_in, cv.inv_index);
            };

            const TraceScalar b_zero = ops::zero<TraceScalar>();
            const TraceScalar b_one = ops::one<TraceScalar>();
            const TraceScalar b_cfm = ops::constant<TraceScalar>(opt.cfm);
            const TraceScalar b_omega = ops::constant<TraceScalar>(opt.omega);

            std::vector<TraceScalar> bv(static_cast<size_t>(nd));
            std::vector<TraceScalar> blam(n_rows);
            for (int32_t k = 0; k < nd; ++k) bv[static_cast<size_t>(k)] = TraceScalar::input(b_st_in, static_cast<uint32_t>(k));
            for (size_t r = 0; r < n_rows; ++r) blam[r] = TraceScalar::input(b_st_in, static_cast<uint32_t>(nd) + static_cast<uint32_t>(r));

            for (size_t r = 0; r < n_rows; ++r) {
                const auto& cr = crows[r];
                const TraceScalar r_sign = load_c(cr.sign);
                const TraceScalar r_diag = load_c(cr.diag);
                const TraceScalar r_rhs  = load_c(cr.rhs);
                const TraceBool r_run = ops::ne(load_c(cr.run), b_zero);
                const TraceScalar old = blam[r];
                TraceScalar res = r_sign * bv[static_cast<size_t>(cr.local_dof)] + r_rhs;
                if (cr.kind == TracedJointRow::Kind::Mimic) {
                    res = res - load_c(cr.scale) * bv[static_cast<size_t>(cr.leader_dof)];
                } else if (cr.kind == TracedJointRow::Kind::Drive) {
                    res = res + load_c(cr.mu) * old;
                }
                const TraceScalar delta_raw = -res / r_diag;
                const TraceScalar relax = (cr.kind == TracedJointRow::Kind::Drive) ? b_one : b_omega;
                TraceScalar neu = old + relax * delta_raw;
                if (cr.kind == TracedJointRow::Kind::Drive) {
                    const TraceScalar r_cap = load_c(cr.cap);
                    neu = ops::min(ops::max(neu, -r_cap), r_cap);
                } else if (cr.kind != TracedJointRow::Kind::Mimic) {
                    neu = ops::max(neu, b_zero);
                }
                neu = ops::select(r_run, neu, old);
                const TraceScalar dimp = neu - old;
                blam[r] = neu;
                for (int32_t k = 0; k < nd; ++k) {
                    bv[static_cast<size_t>(k)] = bv[static_cast<size_t>(k)] + load_c(cr.y[static_cast<size_t>(k)]) * dimp;
                }
            }
            if (fused_vlim_opt) {
                for (size_t r = 0; r < n_rows; ++r) {
                    const auto& cr = crows[r];
                    if (cr.kind != TracedJointRow::Kind::Drive || !cr.has_fused_vlim) continue;
                    const TraceBool r_run = ops::ne(load_c(cr.run), b_zero);
                    const TraceScalar r_vlim = load_c(cr.vlim);
                    const TraceBool clamp_ok = r_run && ops::gt(r_vlim, b_zero);
                    const TraceScalar speed = bv[static_cast<size_t>(cr.local_dof)];
                    const TraceScalar clamped = ops::min(ops::max(speed, -r_vlim), r_vlim);
                    const TraceScalar diag = load_c(cr.y[static_cast<size_t>(cr.local_dof)]) + b_cfm;
                    const TraceScalar dimp = ops::select(
                        clamp_ok && ops::gt(diag, b_zero), (clamped - speed) / diag, b_zero);
                    for (int32_t k = 0; k < nd; ++k) {
                        bv[static_cast<size_t>(k)] = bv[static_cast<size_t>(k)] + load_c(cr.y[static_cast<size_t>(k)]) * dimp;
                    }
                }
            }

            for (int32_t k = 0; k < nd; ++k) {
                body.record_output(b_st_out, static_cast<uint32_t>(k), bv[static_cast<size_t>(k)].id);
            }
            for (size_t r = 0; r < n_rows; ++r) {
                body.record_output(b_st_out, static_cast<uint32_t>(nd) + static_cast<uint32_t>(r), blam[r].id);
            }
        }

        const std::vector<uint32_t> final_state = parent_tape.make_loop(
            "pgs_art" + std::to_string(art),
            static_cast<uint32_t>(opt.iterations),
            init_state,
            invariant_inputs,
            std::move(body));
        for (int32_t k = 0; k < nd; ++k) {
            v_out[k] = TraceScalar::from_node(final_state[static_cast<size_t>(k)]);
        }
        export_row_lambdas([&](size_t r) {
            return TraceScalar::from_node(final_state[static_cast<size_t>(nd) + r]);
        });
        return;
    }

    // Unrolled PGS fallback (when `loop_rolled_pgs == false` or `iterations == 1`).
    for (int32_t k = 0; k < nd; ++k) v_out[k] = v_init[static_cast<size_t>(k)];
    std::vector<TraceScalar> lam = std::move(lam_init);
    for (int32_t iter = 0; iter < opt.iterations; ++iter) {
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& row = rows[r];
            const TraceBool run = row.active && ops::gt(row.diag, singular_diag);
            const TraceScalar old = lam[r];
            TraceScalar res = row.sign * v_out[row.local_dof] + row.rhs;
            if (row.kind == TracedJointRow::Kind::Mimic) {
                res = res - row.scale * v_out[row.leader_dof];
            } else if (row.kind == TracedJointRow::Kind::Drive) {
                res = res + row.mu * old;
            }
            const TraceScalar delta_raw = -res / row.diag;
            const TraceScalar relax = (row.kind == TracedJointRow::Kind::Drive) ? one : omega;
            TraceScalar neu = old + relax * delta_raw;
            if (row.kind == TracedJointRow::Kind::Drive) {
                neu = ops::min(ops::max(neu, -row.cap), row.cap);
            } else if (row.kind != TracedJointRow::Kind::Mimic) {
                neu = ops::max(neu, zero);
            }
            neu = ops::select(run, neu, old);
            const TraceScalar dimp = neu - old;
            lam[r] = neu;
            for (int32_t k = 0; k < nd; ++k) {
                v_out[k] = v_out[k] + row.y[static_cast<size_t>(k)] * dimp;
            }
        }
        if (fused_vlim_opt) {
            for (size_t r = 0; r < n_rows; ++r) {
                const auto& row = rows[r];
                if (row.kind != TracedJointRow::Kind::Drive || !row.has_fused_vlim) continue;
                const TraceBool r_run = row.active && ops::gt(row.diag, singular_diag);
                const TraceBool clamp_ok = r_run && ops::gt(row.vlim, zero);
                const TraceScalar speed = v_out[row.local_dof];
                const TraceScalar clamped = ops::min(ops::max(speed, -row.vlim), row.vlim);
                const TraceScalar diag = row.y[static_cast<size_t>(row.local_dof)] + cfm;
                const TraceScalar dimp = ops::select(
                    clamp_ok && ops::gt(diag, zero), (clamped - speed) / diag, zero);
                for (int32_t k = 0; k < nd; ++k) {
                    v_out[k] = v_out[k] + row.y[static_cast<size_t>(k)] * dimp;
                }
            }
        }
    }
    export_row_lambdas([&](size_t r) { return lam[r]; });
}

struct DynamicSlotStorage {
    std::vector<TraceScalar> body_mass;
    std::vector<TraceScalar> body_inertia;
    std::vector<TraceScalar> target_ke;
    std::vector<TraceScalar> target_kd;
    std::vector<TraceScalar> effort_limit;
    std::vector<TraceScalar> limit_lower;
    std::vector<TraceScalar> limit_upper;
    std::vector<TraceScalar> velocity_limit;
    std::vector<TraceScalar> passive_damping;

    DynamicParamInputs bind(
        TraceTape& tape, uint32_t dynamic_mask,
        int32_t nb, int32_t nd, int32_t body_base, int32_t dof_base
    ) {
        DynamicParamInputs out;
        out.body_base = body_base;
        out.dof_base = dof_base;
        if ((dynamic_mask & BAKE_DYNAMIC_MASS_INERTIA) != 0u) {
            const uint32_t sm = tape.add_input_slot("dyn_body_mass", static_cast<uint32_t>(nb));
            const uint32_t si = tape.add_input_slot("dyn_body_inertia", static_cast<uint32_t>(3 * nb));
            body_mass.resize(static_cast<size_t>(nb));
            body_inertia.resize(static_cast<size_t>(3 * nb));
            for (int32_t i = 0; i < nb; ++i) {
                body_mass[static_cast<size_t>(i)] = TraceScalar::input(sm, static_cast<uint32_t>(i));
                for (int k = 0; k < 3; ++k) {
                    body_inertia[static_cast<size_t>(3 * i + k)] =
                        TraceScalar::input(si, static_cast<uint32_t>(3 * i + k));
                }
            }
            out.body_mass = body_mass.data();
            out.body_inertia = body_inertia.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_DRIVES) != 0u) {
            const uint32_t ske = tape.add_input_slot("dyn_target_ke", static_cast<uint32_t>(nd));
            const uint32_t skd = tape.add_input_slot("dyn_target_kd", static_cast<uint32_t>(nd));
            const uint32_t sef = tape.add_input_slot("dyn_effort_limit", static_cast<uint32_t>(nd));
            target_ke.resize(static_cast<size_t>(nd));
            target_kd.resize(static_cast<size_t>(nd));
            effort_limit.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                target_ke[static_cast<size_t>(i)] = TraceScalar::input(ske, static_cast<uint32_t>(i));
                target_kd[static_cast<size_t>(i)] = TraceScalar::input(skd, static_cast<uint32_t>(i));
                effort_limit[static_cast<size_t>(i)] = TraceScalar::input(sef, static_cast<uint32_t>(i));
            }
            out.target_ke = target_ke.data();
            out.target_kd = target_kd.data();
            out.effort_limit = effort_limit.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_LIMITS) != 0u) {
            const uint32_t slo = tape.add_input_slot("dyn_limit_lower", static_cast<uint32_t>(nd));
            const uint32_t shi = tape.add_input_slot("dyn_limit_upper", static_cast<uint32_t>(nd));
            const uint32_t svl = tape.add_input_slot("dyn_velocity_limit", static_cast<uint32_t>(nd));
            limit_lower.resize(static_cast<size_t>(nd));
            limit_upper.resize(static_cast<size_t>(nd));
            velocity_limit.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                limit_lower[static_cast<size_t>(i)] = TraceScalar::input(slo, static_cast<uint32_t>(i));
                limit_upper[static_cast<size_t>(i)] = TraceScalar::input(shi, static_cast<uint32_t>(i));
                velocity_limit[static_cast<size_t>(i)] = TraceScalar::input(svl, static_cast<uint32_t>(i));
            }
            out.limit_lower = limit_lower.data();
            out.limit_upper = limit_upper.data();
            out.velocity_limit = velocity_limit.data();
        }
        if ((dynamic_mask & BAKE_DYNAMIC_DAMPING) != 0u) {
            const uint32_t sdp = tape.add_input_slot("dyn_passive_damping", static_cast<uint32_t>(nd));
            passive_damping.resize(static_cast<size_t>(nd));
            for (int32_t i = 0; i < nd; ++i) {
                passive_damping[static_cast<size_t>(i)] = TraceScalar::input(sdp, static_cast<uint32_t>(i));
            }
            out.passive_damping = passive_damping.data();
        }
        return out;
    }
};

void tape_backed_fk_fn(const ModelData& m, const float* q, int32_t art, Workspace& ws, void* ctx) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    const float dummy_in = 0.0f;
    std::vector<float> zero_coords;
    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (q != nullptr) {
            q_ptr = q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }
    const float* ins[1] = {q_ptr};

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float* outs[4] = {body_pos.data(), body_rot.data(), body_com.data(), origin};

    baked->fk_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    ws.art_origin[static_cast<size_t>(art)] = Vec3f(origin[0], origin[1], origin[2]);
}

void tape_backed_fused_prepare_fn(
    const ModelData& m, const Options& opt, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* ctx
) {
    const auto* baked = static_cast<const BakedArticulationTape*>(ctx);
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    if (nb <= 0) return;

    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    const float dummy_in = 0.0f;
    float dummy_out = 0.0f;
    std::vector<float> zero_coords;
    std::vector<float> zero_dofs;

    const float* q_ptr = &dummy_in;
    if (nq > 0) {
        if (s.q != nullptr) {
            q_ptr = s.q + q_start;
        } else {
            zero_coords.assign(static_cast<size_t>(nq), 0.0f);
            q_ptr = zero_coords.data();
        }
    }

    auto safe_dof_ptr = [&](const float* ptr) -> const float* {
        if (nd <= 0) return &dummy_in;
        if (ptr != nullptr) return ptr + dof_start;
        if (zero_dofs.empty()) zero_dofs.assign(static_cast<size_t>(nd), 0.0f);
        return zero_dofs.data();
    };

    const float* qd_src = (nd > 0 && ws.qd_work.size() >= static_cast<size_t>(dof_start + nd))
        ? (ws.qd_work.data() + dof_start)
        : safe_dof_ptr(s.qd);
    const Vec3f g = ws.gravity_for_art(art);
    float grav[3] = {g.x, g.y, g.z};
    float dt_in[1] = {dt};

    const float* ins[7] = {
        q_ptr, qd_src,
        safe_dof_ptr(s.target_pos), safe_dof_ptr(s.target_vel),
        safe_dof_ptr(s.applied_tau), grav, dt_in,
    };

    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);

    float* outs[7] = {
        body_pos.data(), body_rot.data(), body_com.data(),
        nd > 0 ? ws.H_ptr(art) : &dummy_out,
        nd > 0 ? ws.L_ptr(art) : &dummy_out,
        nd > 0 ? (ws.tau.data() + dof_start) : &dummy_out,
        nd > 0 ? (ws.v_hat.data() + dof_start) : &dummy_out,
    };

    baked->dynamics_tape.evaluate(ins, outs);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    const int32_t root_child = m.joint_child[static_cast<size_t>(j_start)];
    ws.art_origin[static_cast<size_t>(art)] = ws.body_com_world[static_cast<size_t>(root_child)];

    if (nd > 0 && ws.factor_scale.size() >= static_cast<size_t>(nd)) {
        const float* H_art = ws.H_ptr(art);
        for (int32_t j = 0; j < nd; ++j) {
            ws.factor_scale[static_cast<size_t>(j)] =
                std::sqrt(std::max(H_art[j * nd + j], 1.0e-30f));
        }
    }

    // Populate downstream motion fields (`joint_s`, `body_v`, `body_a`) via the lightweight
    // kinematic sweep; only run full `inverse_dynamics_art` when `body_bias`/`body_is` are
    // actually needed (parent-force observables or load-dependent joint friction).
    const float* qd_full = !ws.qd_work.empty() ? ws.qd_work.data() : s.qd;
    if ((m.coord_count == 0 || s.q != nullptr) && (m.dof_count == 0 || qd_full != nullptr)) {
        const bool need_bias_and_inertia =
            ((opt.observables & kObserveBodyParentForce) != 0u) ||
            !m.friction_load_arts.empty();
        if (need_bias_and_inertia) {
            inverse_dynamics_art<float>(
                m, art, s.q, qd_full, s.body_wrenches, g, dt,
                ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
                ws.joint_s.data(), ws.body_v.data(), ws.body_a.data(),
                ws.body_bias.data(), ws.body_is.data(),
                false, nullptr);
        } else {
            motion_sweep_art<float>(
                m, art, s.q, qd_full,
                ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
                ws.joint_s.data(), ws.body_v.data(), ws.body_a.data());
        }
    }

    for (int32_t d = 0; d < nd; ++d) {
        ws.v_out[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
        ws.v_snap[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Compilation Hash & Deterministic Profitability Cost Model
// ════════════════════════════════════════════════════════════════════════════

uint64_t compute_world_compilation_hash(
    const ModelData& m,
    const Options& opt,
    int32_t world,
    const BakeConfig& cfg
) {
    if (world < 0 || world >= m.world_count ||
        static_cast<size_t>(world + 1) >= m.world_art_start.size()) {
        return 0ULL;
    }

    uint64_t h = kFnv1aOffsetBasis;
    fnv1a_mix_u64(h, kCompilerVersionTagHash);
    fnv1a_mix_u64(h, cfg.use_reverse_cholesky ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, cfg.loop_rolled_pgs ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, cfg.schedule_live_range ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, static_cast<uint64_t>(cfg.dynamic_mask));
    fnv1a_mix_i32(h, cfg.fission_dof_threshold);
    fnv1a_mix_i32(h, cfg.fission_live_threshold);

    fnv1a_mix_u64(h, opt.compute_dynamics_options_hash());
    fnv1a_mix_i32(h, opt.iterations);
    fnv1a_mix_i32(h, opt.velocity_iterations);
    fnv1a_mix_u64(h, opt.nesterov_momentum ? 1ULL : 0ULL);
    fnv1a_mix_i32(h, static_cast<int32_t>(opt.impact_model));
    fnv1a_mix_i32(h, opt.mass_matrix_interval);
    fnv1a_mix_u64(h, opt.sleep_enabled ? 1ULL : 0ULL);
    fnv1a_mix_f32(h, opt.cfm);
    fnv1a_mix_f32(h, opt.beta);
    fnv1a_mix_f32(h, opt.omega);
    fnv1a_mix_f32(h, opt.convergence_epsilon);
    fnv1a_mix_f32(h, opt.joint_limit_activation_gap);
    fnv1a_mix_f32(h, opt.joint_limit_activation_speed_scale);
    fnv1a_mix_f32(h, opt.velocity_limit_activation_fraction);
    fnv1a_mix_u64(h, opt.fuse_joint_velocity_limits ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, opt.closure_direct_solve ? 1ULL : 0ULL);

    fnv1a_mix_f32(h, m.authored_linear_damping);
    fnv1a_mix_f32(h, m.authored_angular_damping);
    fnv1a_mix_u64(h, m.has_cable_joints ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, m.has_dahl_hysteresis ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, m.closure_body_a.empty() ? 0ULL : 1ULL);

    const bool bake_mass_inertia = (cfg.dynamic_mask & BAKE_DYNAMIC_MASS_INERTIA) == 0u;
    const bool bake_drives       = (cfg.dynamic_mask & BAKE_DYNAMIC_DRIVES) == 0u;
    const bool bake_limits       = (cfg.dynamic_mask & BAKE_DYNAMIC_LIMITS) == 0u;
    const bool bake_damping      = (cfg.dynamic_mask & BAKE_DYNAMIC_DAMPING) == 0u;

    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    fnv1a_mix_i32(h, a1 - a0);
    for (int32_t art = a0; art < a1; ++art) {
        const size_t a = static_cast<size_t>(art);
        if (a + 1u >= m.art_joint_start.size() || a >= m.art_dof_count.size() ||
            a >= m.art_root_is_free.size()) {
            return 0ULL;
        }
        const int32_t j_start = m.art_joint_start[a];
        const int32_t j_end = m.art_joint_start[a + 1u];
        const int32_t nb = j_end - j_start;
        const int32_t nd = m.art_dof_count[a];
        const int32_t body_base = (nb > 0) ? m.joint_child[static_cast<size_t>(j_start)] : 0;

        fnv1a_mix_i32(h, nb);
        fnv1a_mix_i32(h, nd);
        fnv1a_mix_i32(h, m.art_root_is_free[a]);

        for (int32_t j = j_start; j < j_end; ++j) {
            const size_t jj = static_cast<size_t>(j);
            const int32_t parent = m.joint_parent[jj];
            const int32_t child = m.joint_child[jj];
            const int32_t anc = m.joint_ancestor[jj];
            const int32_t nq_j = m.joint_q_start[jj + 1u] - m.joint_q_start[jj];
            const int32_t nd_j = m.joint_qd_start[jj + 1u] - m.joint_qd_start[jj];

            fnv1a_mix_i32(h, m.joint_type[jj]);
            fnv1a_mix_i32(h, parent < 0 ? -1 : (parent - body_base));
            fnv1a_mix_i32(h, child - body_base);
            fnv1a_mix_i32(h, anc < 0 ? -1 : (anc - j_start));
            fnv1a_mix_i32(h, nq_j);
            fnv1a_mix_i32(h, nd_j);
            if (jj < m.joint_d6_linear_count.size()) fnv1a_mix_i32(h, m.joint_d6_linear_count[jj]);
            fnv1a_mix_transform(h, m.joint_xp[jj]);
            fnv1a_mix_transform(h, m.joint_xc[jj]);
            fnv1a_mix_vec3(h, m.joint_axis[jj]);
            if (jj < m.joint_rest_q.size()) fnv1a_mix_quat(h, m.joint_rest_q[jj]);
            if (jj < m.joint_dahl_eps_max.size()) fnv1a_mix_f32(h, m.joint_dahl_eps_max[jj]);
            if (jj < m.joint_dahl_tau.size()) fnv1a_mix_f32(h, m.joint_dahl_tau[jj]);

            const size_t cb = static_cast<size_t>(child);
            if (cb < m.body_gravity_scale.size()) fnv1a_mix_f32(h, m.body_gravity_scale[cb]);
            if (cb < m.body_kinematic.size()) fnv1a_mix_i32(h, static_cast<int32_t>(m.body_kinematic[cb]));
            if (cb < m.body_linear_damping.size()) fnv1a_mix_f32(h, m.body_linear_damping[cb]);
            if (cb < m.body_angular_damping.size()) fnv1a_mix_f32(h, m.body_angular_damping[cb]);
            fnv1a_mix_f32(h, cb < m.body_shape.size() ? m.body_shape[cb].patch_radius() : 0.0f);
            // body_com is always baked (BAKE_DYNAMIC_MASS_INERTIA only parameterizes mass & inertia).
            fnv1a_mix_vec3(h, m.body_com[cb]);
            if (bake_mass_inertia) {
                fnv1a_mix_f32(h, m.body_mass[cb]);
                fnv1a_mix_vec3(h, m.body_inertia[cb]);
            }

            for (int32_t d = m.joint_qd_start[jj]; d < m.joint_qd_start[jj + 1u]; ++d) {
                const size_t dd = static_cast<size_t>(d);
                fnv1a_mix_vec3(h, m.solve_axis(d));
                fnv1a_mix_f32(h, m.armature[dd]);
                fnv1a_mix_f32(h, m.passive_stiffness[dd]);
                fnv1a_mix_f32(h, m.spring_reference[dd]);
                fnv1a_mix_f32(h, dd < m.joint_friction.size() ? m.joint_friction[dd] : 0.0f);
                fnv1a_mix_f32(h, dd < m.joint_friction_load_coeff.size() ? m.joint_friction_load_coeff[dd] : 0.0f);
                fnv1a_mix_u64(h, static_cast<uint64_t>(m.clamps_explicit_drive_effort[dd]));

                const uint64_t struct_bits =
                    (std::isfinite(m.limit_lower[dd]) ? 1ULL : 0ULL) |
                    (std::isfinite(m.limit_upper[dd]) ? 2ULL : 0ULL) |
                    ((std::isfinite(m.velocity_limit[dd]) && m.velocity_limit[dd] > 0.0f) ? 4ULL : 0ULL) |
                    (std::isfinite(m.effort_limit[dd]) ? 8ULL : 0ULL) |
                    ((std::isfinite(m.effort_limit[dd]) && m.effort_limit[dd] > 0.0f) ? 16ULL : 0ULL);
                fnv1a_mix_u64(h, struct_bits);

                if (bake_drives) {
                    fnv1a_mix_f32(h, m.target_ke[dd]);
                    fnv1a_mix_f32(h, m.target_kd[dd]);
                    fnv1a_mix_f32(h, m.effort_limit[dd]);
                }
                if (bake_limits) {
                    fnv1a_mix_f32(h, m.limit_lower[dd]);
                    fnv1a_mix_f32(h, m.limit_upper[dd]);
                    fnv1a_mix_f32(h, m.velocity_limit[dd]);
                }
                if (bake_damping) {
                    fnv1a_mix_f32(h, m.passive_damping[dd]);
                }
            }
        }
    }

    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    for (const auto& mimic : m.mimics) {
        if (mimic.follower_dof >= d0_w && mimic.follower_dof < d1_w) {
            fnv1a_mix_i32(h, mimic.follower_dof - d0_w);
            fnv1a_mix_i32(h, mimic.leader_dof - d0_w);
            fnv1a_mix_i32(h, mimic.follower_coord - q0_w);
            fnv1a_mix_i32(h, mimic.leader_coord - q0_w);
            fnv1a_mix_f32(h, mimic.offset);
            fnv1a_mix_f32(h, mimic.scale);
            fnv1a_mix_u64(h, mimic.enabled ? 1ULL : 0ULL);
        }
    }
    return h == 0ULL ? 1ULL : h;
}

CompilationDecision choose_compilation_plan(
    const ModelData& m,
    const Options& opt,
    int32_t world_count,
    bool has_dynamic_contacts,
    const BakeConfig& cfg
) {
    CompilationDecision dec;
    dec.world_count = std::max(world_count, 1);
    if (m.world_count <= 0 || m.articulation_count <= 0 ||
        m.world_dof_start.size() < 2u || m.world_art_start.size() < 2u) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "empty or malformed model";
        return dec;
    }
    if (!m.is_uniform_world_layout && m.world_count > 1) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "heterogeneous per-world topologies require general CSR solver";
        return dec;
    }
    if (m.has_cable_joints || m.has_dahl_hysteresis) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "cables or Dahl hysteresis use general solver pipeline";
        return dec;
    }
    if (opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "sleep or deferred mass-matrix cadence uses general solver pipeline";
        return dec;
    }
    for (uint8_t kin : m.body_kinematic) {
        if (kin != 0) {
            dec.strategy = CompilationStrategy::FallbackGeneral;
            dec.rationale = "kinematic/prescribed bodies use general solver pipeline";
            return dec;
        }
    }
    for (float coeff : m.joint_friction_load_coeff) {
        if (coeff > 0.0f) {
            dec.strategy = CompilationStrategy::FallbackGeneral;
            dec.rationale = "load-dependent joint friction uses general solver pipeline";
            return dec;
        }
    }

    const int32_t nd = m.world_dof_start[1] - m.world_dof_start[0];
    dec.dofs_per_world = nd;
    if (nd <= 0) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "zero DOFs per world";
        return dec;
    }
    if (nd > 96) {
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "dofs_per_world > 96 exceeds 1T/W register/compile budget";
        return dec;
    }

    bool has_joint_friction = false;
    for (float fric : m.joint_friction) {
        if (fric > 0.0f) {
            has_joint_friction = true;
            break;
        }
    }
    bool mimics_same_articulation = true;
    for (const auto& mimic : m.mimics) {
        if (!mimic.enabled) continue;
        if (mimic.follower_dof < 0 || mimic.follower_dof >= m.dof_count ||
            mimic.leader_dof < 0 || mimic.leader_dof >= m.dof_count ||
            static_cast<size_t>(mimic.follower_dof) >= m.art_of_dof.size() ||
            static_cast<size_t>(mimic.leader_dof) >= m.art_of_dof.size() ||
            mimic.follower_dof == mimic.leader_dof ||
            m.art_of_dof[static_cast<size_t>(mimic.follower_dof)] !=
                m.art_of_dof[static_cast<size_t>(mimic.leader_dof)]) {
            mimics_same_articulation = false;
            break;
        }
    }

    const bool full_step_eligible =
        !has_dynamic_contacts &&
        m.closure_body_a.empty() &&
        mimics_same_articulation &&
        !has_joint_friction &&
        opt.velocity_iterations == 0 &&
        !opt.nesterov_momentum &&
        opt.impact_model == ImpactModel::SteelBias &&
        opt.convergence_epsilon <= 0.0f;

    if (full_step_eligible && nd <= cfg.fission_dof_threshold) {
        const TraceTape probe = trace_world_full_step(m, opt, 0, cfg);
        const TraceTapeStats st = compute_tape_stats(probe);
        dec.estimated_nodes = st.total_nodes + st.loop_body_nodes;
        dec.estimated_peak_live = st.scheduled_peak_live_values;
        const int32_t full_step_live_limit = cfg.loop_rolled_pgs
            ? std::max(cfg.fission_live_threshold, 768)
            : cfg.fission_live_threshold;
        if (!probe.outputs().empty() &&
            dec.estimated_nodes <= 12000u &&
            static_cast<int32_t>(dec.estimated_peak_live) <= full_step_live_limit) {
            dec.strategy = CompilationStrategy::FullStep1TPerWorld;
            dec.rationale = "contact-free uniform batch fits in 1T/W register full-step kernel";
            return dec;
        }
    }

    // Above the per-world DOF fission threshold, select StagedDynamics in O(nd) without
    // running a wasteful speculative full-world staged trace.
    if (nd > cfg.fission_dof_threshold) {
        int32_t max_art_nd = 0;
        const int32_t a0 = m.world_art_start[0];
        const int32_t a1 = m.world_art_start[1];
        for (int32_t art = a0; art < a1 && static_cast<size_t>(art) < m.art_dof_count.size(); ++art) {
            max_art_nd = std::max(max_art_nd, m.art_dof_count[static_cast<size_t>(art)]);
        }
        if (cfg.dynamic_mask == BAKE_DYNAMIC_NONE && dec.world_count >= 16 &&
            max_art_nd > 0 && max_art_nd <= 48) {
            dec.strategy = CompilationStrategy::StagedDynamics;
            dec.rationale = "dofs > fission threshold: per-articulation / 2-stage dynamics reduces peak registers";
            return dec;
        }
        dec.strategy = CompilationStrategy::FallbackGeneral;
        dec.rationale = "staged dynamics unavailable, articulation exceeds 48 DOFs, or world count too small";
        return dec;
    }

    if (cfg.dynamic_mask == BAKE_DYNAMIC_NONE) {
        const TraceTape dyn_probe = trace_world_metal_dynamics(m, opt, 0);
        const TraceTapeStats st = compute_tape_stats(dyn_probe);
        dec.estimated_nodes = st.total_nodes;
        dec.estimated_peak_live = st.scheduled_peak_live_values;

        if (static_cast<int32_t>(st.scheduled_peak_live_values) > cfg.fission_live_threshold &&
            dec.world_count >= 16) {
            dec.strategy = CompilationStrategy::StagedDynamics;
            dec.rationale = "scheduled peak live values exceed single-kernel budget; using 2-stage fission";
            return dec;
        }
        if (!dyn_probe.outputs().empty() && st.total_nodes <= 20000u && dec.world_count >= 8) {
            dec.strategy = CompilationStrategy::DynamicsStage1TPerWorld;
            dec.rationale = "drop-in 1T/W compiled dynamics stage fits register budget";
            return dec;
        }
    }

    dec.strategy = CompilationStrategy::FallbackGeneral;
    dec.rationale = "world count too small, dynamic mask active, or tape too large to amortize compilation";
    return dec;
}

// ════════════════════════════════════════════════════════════════════════════
// Public Articulation & World Tracers
// ════════════════════════════════════════════════════════════════════════════

TraceTape trace_articulation_fk(const ModelData& m, int32_t art) {
    if (art < 0 || art >= m.articulation_count) return TraceTape{};
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;

    int32_t body_offset = 0, body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t out_pos = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_origin = tape.add_output_slot("origin", 3u);

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));

    std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(body_span));
    std::vector<Vec3<TraceScalar>> body_com(static_cast<size_t>(body_span));

    const Vec3<TraceScalar> origin = (nb > 0)
        ? forward_kinematics_art<TraceScalar>(
              m, art, q.data(), body_q.data(), body_com.data(), q_start, body_offset)
        : Vec3<TraceScalar>::zero();

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = body_q[static_cast<size_t>(ci)];
        const auto& bc = body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    tape.record_output(out_origin, 0u, origin.x.id);
    tape.record_output(out_origin, 1u, origin.y.id);
    tape.record_output(out_origin, 2u, origin.z.id);

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, const BakeConfig& cfg
) {
    if (art < 0 || art >= m.articulation_count) return TraceTape{};
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t q_end = m.joint_q_start[static_cast<size_t>(j_end)];
    const int32_t nq = q_end - q_start;
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    int32_t body_offset = 0, body_span = 0;
    compute_art_body_span(m, art, body_offset, body_span);

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    DynamicSlotStorage dyn_storage;
    const DynamicParamInputs dyn = dyn_storage.bind(
        tape, cfg.dynamic_mask, body_span, nd, body_offset, dof_start);

    const uint32_t out_pos  = tape.add_output_slot("body_pos", static_cast<uint32_t>(3 * nb));
    const uint32_t out_rot  = tape.add_output_slot("body_rot", static_cast<uint32_t>(4 * nb));
    const uint32_t out_com  = tape.add_output_slot("body_com", static_cast<uint32_t>(3 * nb));
    const uint32_t out_H    = tape.add_output_slot("H", static_cast<uint32_t>(nd * nd));
    const uint32_t out_L    = tape.add_output_slot("L", static_cast<uint32_t>(nd * nd));
    const uint32_t out_tau  = tape.add_output_slot("tau", static_cast<uint32_t>(nd));
    const uint32_t out_vhat = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    TracedArtKinDyn kd = trace_art_kin_id_tau_crba(
        m, opt, art, q.data(), qd.data(), tpos.data(), tvel.data(), atau.data(),
        gravity, dt_s, dyn, q_start, dof_start, body_offset, body_span, j_start,
        /*prescale_velocities=*/false);

    std::vector<TraceScalar> L(static_cast<size_t>(nd * nd), ops::zero<TraceScalar>());
    std::vector<TraceScalar> v_hat(static_cast<size_t>(nd), ops::zero<TraceScalar>());
    if (nb > 0 && nd > 0) {
        std::vector<TraceScalar> scale(static_cast<size_t>(nd), ops::zero<TraceScalar>());
        const bool use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        const std::vector<int32_t> dof_parent = build_art_dof_parent(m, art);
        const TraceScalar rel_load =
            ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
        if (use_rev) {
            equilibrated_reverse_cholesky_sparse<TraceScalar>(
                kd.H.data(), L.data(), scale.data(), dof_parent, nd, rel_load);
        } else {
            equilibrated_cholesky<TraceScalar>(kd.H.data(), L.data(), scale.data(), nd, rel_load);
        }
        predictor_art_traced(
            m, art, L.data(), dof_parent, use_rev,
            kd.body_q.data(), kd.qd_work.data(), kd.tau.data(), v_hat.data(), dt_s,
            dyn, dof_start, body_offset);
    }

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t ci = m.joint_child[static_cast<size_t>(j_start + lj)] - body_offset;
        const auto& bq = kd.body_q[static_cast<size_t>(ci)];
        const auto& bc = kd.body_com[static_cast<size_t>(ci)];
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 0), bq.pos.x.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 1), bq.pos.y.id);
        tape.record_output(out_pos, static_cast<uint32_t>(3 * lj + 2), bq.pos.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 0), bq.rot.x.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 1), bq.rot.y.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 2), bq.rot.z.id);
        tape.record_output(out_rot, static_cast<uint32_t>(4 * lj + 3), bq.rot.w.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 0), bc.x.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 1), bc.y.id);
        tape.record_output(out_com, static_cast<uint32_t>(3 * lj + 2), bc.z.id);
    }
    for (int32_t i = 0; i < nd * nd; ++i) {
        tape.record_output(out_H, static_cast<uint32_t>(i), kd.H[static_cast<size_t>(i)].id);
        tape.record_output(out_L, static_cast<uint32_t>(i), L[static_cast<size_t>(i)].id);
    }
    for (int32_t i = 0; i < nd; ++i) {
        tape.record_output(out_tau, static_cast<uint32_t>(i), kd.tau[static_cast<size_t>(i)].id);
        tape.record_output(out_vhat, static_cast<uint32_t>(i), v_hat[static_cast<size_t>(i)].id);
    }

    tape.compact_dce();
    return tape;
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art
) {
    BakeConfig cfg;
    cfg.use_reverse_cholesky = false;
    return trace_articulation_free_dynamics(m, opt, art, cfg);
}

TraceTape trace_articulation_free_dynamics(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return trace_articulation_free_dynamics(m, opt, art);
}

TraceTape trace_world_full_step(
    const ModelData& m, const Options& opt, int32_t world, const BakeConfig& cfg
) {
    TraceTape tape;
    if (world < 0 || world >= m.world_count) return tape;
    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    const int32_t b0_w = m.world_body_start[static_cast<size_t>(world)];
    const int32_t b1_w = m.world_body_start[static_cast<size_t>(world + 1)];
    const int32_t q0_w = m.world_coord_start[static_cast<size_t>(world)];
    const int32_t q1_w = m.world_coord_start[static_cast<size_t>(world + 1)];
    const int32_t d0_w = m.world_dof_start[static_cast<size_t>(world)];
    const int32_t d1_w = m.world_dof_start[static_cast<size_t>(world + 1)];
    const int32_t nb_w = b1_w - b0_w;
    const int32_t nq = q1_w - q0_w;
    const int32_t nd = d1_w - d0_w;

    // Track exact Solver.metal / SteelRef `bPositionLambda` row layout
    // (`[world_mimics..., active_joint_limits..., drives..., (velocity_limits...)]` in
    // `world_joint_start` order) so drive warm-starting matches general Metal both under
    // finite `joint_limit_activation_gap` (dynamic limit rows) and when switching between
    // compiled full-step and general Metal mid-simulation.
    int32_t n_mimics_w = 0;
    int32_t n_limits_w = 0;
    int32_t n_drive_warm = 0;
    int32_t n_vlim_w = 0;
    std::vector<int32_t> mimic_ord_by_global(m.mimics.size(), -1);
    std::vector<int32_t> limit_lo_ord_of_world_dof(static_cast<size_t>(std::max(nd, 0)), -1);
    std::vector<int32_t> limit_hi_ord_of_world_dof(static_cast<size_t>(std::max(nd, 0)), -1);
    std::vector<int32_t> drive_ord_of_world_dof(static_cast<size_t>(std::max(nd, 0)), -1);
    std::vector<int32_t> vlim_ord_of_world_dof(static_cast<size_t>(std::max(nd, 0)), -1);
    struct WorldLimitSpec {
        int32_t local_coord = 0;
        int32_t local_dof = 0;
        bool is_lower = true;
        float bound = 0.0f;
    };
    std::vector<WorldLimitSpec> world_limits;

    if (cfg.dynamic_mask == BAKE_DYNAMIC_NONE && opt.iterations > 0 &&
        static_cast<size_t>(world + 1) < m.world_joint_start.size()) {
        for (size_t mi = 0; mi < m.mimics.size(); ++mi) {
            const auto& mimic = m.mimics[mi];
            if (mimic.follower_dof >= d0_w && mimic.follower_dof < d1_w) {
                mimic_ord_by_global[mi] = n_mimics_w++;
            }
        }
        const int32_t wj0 = m.world_joint_start[static_cast<size_t>(world)];
        const int32_t wj1 = m.world_joint_start[static_cast<size_t>(world + 1)];
        for (int32_t j = wj0; j < wj1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type)) continue;
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)];
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)];
            const int32_t cs = m.joint_q_start[static_cast<size_t>(j)];
            for (int32_t d = ds; d < de; ++d) {
                const size_t du = static_cast<size_t>(d);
                const int32_t wd = d - d0_w;
                const int32_t wc = cs + (d - ds) - q0_w;
                if (std::isfinite(m.limit_lower[du])) {
                    limit_lo_ord_of_world_dof[static_cast<size_t>(wd)] = n_limits_w++;
                    world_limits.push_back(WorldLimitSpec{wc, wd, true, m.limit_lower[du]});
                }
                if (std::isfinite(m.limit_upper[du])) {
                    limit_hi_ord_of_world_dof[static_cast<size_t>(wd)] = n_limits_w++;
                    world_limits.push_back(WorldLimitSpec{wc, wd, false, m.limit_upper[du]});
                }
            }
        }
        for (int32_t j = wj0; j < wj1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type)) continue;
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                if (dof_emits_drive_row_static(m, d)) {
                    drive_ord_of_world_dof[static_cast<size_t>(d - d0_w)] = n_drive_warm++;
                }
            }
        }
        const bool fused_vlim_opt = opt.fuse_joint_velocity_limits &&
                                    std::isfinite(opt.velocity_limit_activation_fraction) &&
                                    (!opt.closure_direct_solve || m.closure_body_a.empty());
        if (std::isfinite(opt.velocity_limit_activation_fraction)) {
            for (int32_t j = wj0; j < wj1; ++j) {
                const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
                if (!joint_has_scalar_coords(type) && type != JointType::Free) continue;
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    const size_t du = static_cast<size_t>(d);
                    const float limit = m.velocity_limit[du];
                    if (!(limit > 0.0f) || !std::isfinite(limit)) continue;
                    const bool always_bounded =
                        joint_has_scalar_coords(type) && dof_emits_drive_row_static(m, d) &&
                        m.target_ke[du] >= 0.0f && m.target_kd[du] > 0.0f;
                    if (always_bounded && fused_vlim_opt) continue;
                    vlim_ord_of_world_dof[static_cast<size_t>(d - d0_w)] = n_vlim_w;
                    n_vlim_w += 2;
                }
            }
        }
    }
    const int32_t pos_lam_slots = (n_drive_warm > 0) ? (n_mimics_w + n_limits_w + n_drive_warm) : 0;

    TraceTape::Scope scope(tape);
    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tpos = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tvel = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_atau = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    uint32_t slot_dlam_in = UINT32_MAX;
    if (pos_lam_slots > 0) {
        slot_dlam_in = tape.add_input_slot("drive_lam", static_cast<uint32_t>(pos_lam_slots));
    }

    DynamicSlotStorage dyn_storage;
    const DynamicParamInputs dyn = dyn_storage.bind(tape, cfg.dynamic_mask, nb_w, nd, b0_w, d0_w);

    const uint32_t out_q  = tape.add_output_slot("q_next", static_cast<uint32_t>(nq));
    const uint32_t out_qd = tape.add_output_slot("qd_next", static_cast<uint32_t>(nd));
    uint32_t out_dlam = UINT32_MAX;
    if (pos_lam_slots > 0) {
        out_dlam = tape.add_output_slot("drive_lam_next", static_cast<uint32_t>(pos_lam_slots));
    }

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tpos(static_cast<size_t>(nd));
    std::vector<TraceScalar> tvel(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tpos[static_cast<size_t>(i)] = TraceScalar::input(slot_tpos, static_cast<uint32_t>(i));
        tvel[static_cast<size_t>(i)] = TraceScalar::input(slot_tvel, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_atau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar one = ops::one<TraceScalar>();

    std::vector<TraceScalar> pos_lam_in(static_cast<size_t>(pos_lam_slots), zero);
    for (int32_t s = 0; s < pos_lam_slots; ++s) {
        pos_lam_in[static_cast<size_t>(s)] = TraceScalar::input(slot_dlam_in, static_cast<uint32_t>(s));
    }

    // Phase 1: Per-articulation FK/ID/Tau/CRBA/Cholesky/Predictor across world `world`.
    struct ArtPrepared {
        int32_t art = 0;
        int32_t q_start = 0;
        int32_t dof_start = 0;
        int32_t art_nd = 0;
        int32_t body_offset = 0;
        bool use_rev = false;
        std::vector<int32_t> dof_parent;
        TracedArtKinDyn kd;
        std::vector<TraceScalar> L;
    };
    std::vector<ArtPrepared> prepared;
    prepared.reserve(static_cast<size_t>(std::max(a1 - a0, 0)));
    std::vector<TraceScalar> world_v_hat(static_cast<size_t>(std::max(nd, 0)), zero);

    for (int32_t art = a0; art < a1; ++art) {
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t nb = j_end - j_start;
        if (nb <= 0) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];

        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);

        TraceScalar* q_art = q.data() + (q_start - q0_w);
        TraceScalar* qd_art = qd.data() + (dof_start - d0_w);
        const TraceScalar* tpos_art = tpos.data() + (dof_start - d0_w);
        const TraceScalar* tvel_art = tvel.data() + (dof_start - d0_w);
        const TraceScalar* atau_art = atau.data() + (dof_start - d0_w);

        ArtPrepared ap;
        ap.art = art;
        ap.q_start = q_start;
        ap.dof_start = dof_start;
        ap.art_nd = art_nd;
        ap.body_offset = body_offset;
        ap.use_rev = cfg.use_reverse_cholesky && (j_end > j_start + 1);
        ap.dof_parent = build_art_dof_parent(m, art);
        ap.kd = trace_art_kin_id_tau_crba(
            m, opt, art, q_art, qd_art, tpos_art, tvel_art, atau_art,
            gravity, dt_s, dyn, q_start, dof_start, body_offset, body_span, j_start,
            /*prescale_velocities=*/true);
        ap.L.assign(static_cast<size_t>(art_nd * art_nd), zero);

        if (art_nd > 0) {
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd), zero);
            const TraceScalar rel_load =
                ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
            if (ap.use_rev) {
                equilibrated_reverse_cholesky_sparse<TraceScalar>(
                    ap.kd.H.data(), ap.L.data(), scale.data(), ap.dof_parent, art_nd, rel_load);
            } else {
                equilibrated_cholesky<TraceScalar>(ap.kd.H.data(), ap.L.data(), scale.data(), art_nd, rel_load);
            }
            predictor_art_traced(
                m, art, ap.L.data(), ap.dof_parent, ap.use_rev,
                ap.kd.body_q.data(), ap.kd.qd_work.data(), ap.kd.tau.data(),
                world_v_hat.data() + (dof_start - d0_w), dt_s,
                dyn, dof_start, body_offset);
        }
        prepared.push_back(std::move(ap));
    }

    // Phase 2: Compute active joint-limit count & row-indexed drive warm-start seeds from `pos_lam_in`.
    const bool finite_limit_gap = std::isfinite(opt.joint_limit_activation_gap);
    std::vector<TraceBool> world_lim_active(static_cast<size_t>(n_limits_w), TraceBool(true));
    TraceScalar act_lim_count = ops::constant<TraceScalar>(static_cast<double>(n_limits_w));
    std::vector<TraceScalar> seeded_drive_lam(static_cast<size_t>(n_drive_warm), zero);
    TracedWorldPosLamIO pos_lam_io;

    if (pos_lam_slots > 0) {
        if (finite_limit_gap && n_limits_w > 0) {
            const TraceScalar gap = ops::constant<TraceScalar>(opt.joint_limit_activation_gap);
            const TraceScalar spd_scale = ops::constant<TraceScalar>(
                opt.joint_limit_activation_speed_scale > 0.0f ? opt.joint_limit_activation_speed_scale : 0.0f);
            act_lim_count = zero;
            for (int32_t l = 0; l < n_limits_w; ++l) {
                const auto& sp = world_limits[static_cast<size_t>(l)];
                const TraceScalar qv = q[static_cast<size_t>(sp.local_coord)];
                const TraceScalar phi = sp.is_lower
                    ? (qv - ops::constant<TraceScalar>(sp.bound))
                    : (ops::constant<TraceScalar>(sp.bound) - qv);
                const TraceScalar reach = gap + spd_scale * dt_s * ops::abs(world_v_hat[static_cast<size_t>(sp.local_dof)]);
                const TraceBool act = ops::le(phi, reach);
                world_lim_active[static_cast<size_t>(l)] = act;
                act_lim_count = act_lim_count + ops::select(act, one, zero);
            }
            for (int32_t k = 0; k < n_drive_warm; ++k) {
                TraceScalar seed = pos_lam_in[static_cast<size_t>(n_mimics_w + k)];
                for (int32_t c = 1; c <= n_limits_w; ++c) {
                    seed = ops::select(
                        ops::eq(act_lim_count, ops::constant<TraceScalar>(static_cast<double>(c))),
                        pos_lam_in[static_cast<size_t>(n_mimics_w + c + k)],
                        seed);
                }
                seeded_drive_lam[static_cast<size_t>(k)] = seed;
            }
        } else {
            for (int32_t k = 0; k < n_drive_warm; ++k) {
                seeded_drive_lam[static_cast<size_t>(k)] =
                    pos_lam_in[static_cast<size_t>(n_mimics_w + n_limits_w + k)];
            }
        }

        pos_lam_io.seeded_drive_lam = &seeded_drive_lam;
        pos_lam_io.mimic_ord_by_global = &mimic_ord_by_global;
        pos_lam_io.limit_lo_ord_of_world_dof = &limit_lo_ord_of_world_dof;
        pos_lam_io.limit_hi_ord_of_world_dof = &limit_hi_ord_of_world_dof;
        pos_lam_io.drive_ord_of_world_dof = &drive_ord_of_world_dof;
        pos_lam_io.vlim_ord_of_world_dof = &vlim_ord_of_world_dof;
        pos_lam_io.world_dof_base = d0_w;
        pos_lam_io.mimic_lam_out.assign(static_cast<size_t>(n_mimics_w), zero);
        pos_lam_io.limit_lam_out.assign(static_cast<size_t>(n_limits_w), zero);
        pos_lam_io.drive_lam_out.assign(static_cast<size_t>(n_drive_warm), zero);
        pos_lam_io.vlim_lam_out.assign(static_cast<size_t>(n_vlim_w), zero);
        pos_lam_io.vlim_active_out.assign(static_cast<size_t>(n_vlim_w), TraceBool(false));
    }

    // Phase 3: Per-articulation joint PGS & symplectic integration.
    for (auto& ap : prepared) {
        TraceScalar* q_art = q.data() + (ap.q_start - q0_w);
        TraceScalar* qd_art = qd.data() + (ap.dof_start - d0_w);
        const TraceScalar* tpos_art = tpos.data() + (ap.dof_start - d0_w);
        const TraceScalar* tvel_art = tvel.data() + (ap.dof_start - d0_w);
        const TraceScalar* v_hat_art = world_v_hat.data() + (ap.dof_start - d0_w);
        std::vector<TraceScalar> v_out(static_cast<size_t>(ap.art_nd), zero);

        solve_art_joint_constraints_traced(
            m, opt, ap.art, q_art, tpos_art, tvel_art, ap.L.data(), ap.dof_parent, ap.use_rev,
            cfg.loop_rolled_pgs, dyn, v_hat_art, dt_s, v_out.data(),
            pos_lam_slots > 0 ? &pos_lam_io : nullptr);

        integrate_art<TraceScalar>(
            m, opt, ap.art, v_out.data(), v_out.data(), dt_s,
            ap.kd.body_q.data(), ap.kd.body_com.data(), ap.kd.origin, ap.kd.joint_s.data(),
            q_art, qd_art, nullptr, ap.q_start, ap.dof_start, ap.body_offset);
    }

    // Phase 4: Store compacted row-indexed impulses into `pos_lam_out` matching `steel_warm_store`.
    for (int32_t i = 0; i < nq; ++i) tape.record_output(out_q, static_cast<uint32_t>(i), q[static_cast<size_t>(i)].id);
    for (int32_t i = 0; i < nd; ++i) tape.record_output(out_qd, static_cast<uint32_t>(i), qd[static_cast<size_t>(i)].id);
    if (pos_lam_slots > 0) {
        std::vector<TraceScalar> pos_lam_out = pos_lam_in;
        for (int32_t i = 0; i < n_mimics_w; ++i) {
            pos_lam_out[static_cast<size_t>(i)] = pos_lam_io.mimic_lam_out[static_cast<size_t>(i)];
        }
        if (finite_limit_gap && n_limits_w > 0) {
            TraceScalar cur = ops::constant<TraceScalar>(static_cast<double>(n_mimics_w));
            for (int32_t l = 0; l < n_limits_w; ++l) {
                const TraceBool act = world_lim_active[static_cast<size_t>(l)];
                for (int32_t s = n_mimics_w; s <= n_mimics_w + l; ++s) {
                    const TraceBool hit = act && ops::eq(cur, ops::constant<TraceScalar>(static_cast<double>(s)));
                    pos_lam_out[static_cast<size_t>(s)] = ops::select(
                        hit, pos_lam_io.limit_lam_out[static_cast<size_t>(l)], pos_lam_out[static_cast<size_t>(s)]);
                }
                cur = cur + ops::select(act, one, zero);
            }
            for (int32_t k = 0; k < n_drive_warm; ++k) {
                for (int32_t c = 0; c <= n_limits_w; ++c) {
                    const int32_t s = n_mimics_w + c + k;
                    pos_lam_out[static_cast<size_t>(s)] = ops::select(
                        ops::eq(act_lim_count, ops::constant<TraceScalar>(static_cast<double>(c))),
                        pos_lam_io.drive_lam_out[static_cast<size_t>(k)],
                        pos_lam_out[static_cast<size_t>(s)]);
                }
            }
            if (n_vlim_w > 0) {
                TraceScalar cur_v = ops::constant<TraceScalar>(static_cast<double>(n_mimics_w + n_drive_warm)) + act_lim_count;
                for (int32_t v = 0; v < n_vlim_w; ++v) {
                    const TraceBool act = pos_lam_io.vlim_active_out[static_cast<size_t>(v)];
                    for (int32_t s = n_mimics_w + n_drive_warm; s < pos_lam_slots; ++s) {
                        const TraceBool hit = act && ops::eq(cur_v, ops::constant<TraceScalar>(static_cast<double>(s)));
                        pos_lam_out[static_cast<size_t>(s)] = ops::select(
                            hit, pos_lam_io.vlim_lam_out[static_cast<size_t>(v)], pos_lam_out[static_cast<size_t>(s)]);
                    }
                    cur_v = cur_v + ops::select(act, one, zero);
                }
            }
        } else {
            for (int32_t l = 0; l < n_limits_w; ++l) {
                pos_lam_out[static_cast<size_t>(n_mimics_w + l)] = pos_lam_io.limit_lam_out[static_cast<size_t>(l)];
            }
            for (int32_t k = 0; k < n_drive_warm; ++k) {
                pos_lam_out[static_cast<size_t>(n_mimics_w + n_limits_w + k)] =
                    pos_lam_io.drive_lam_out[static_cast<size_t>(k)];
            }
        }
        for (int32_t s = 0; s < pos_lam_slots; ++s) {
            tape.record_output(out_dlam, static_cast<uint32_t>(s), pos_lam_out[static_cast<size_t>(s)].id);
        }
    }
    tape.compact_dce();
    return tape;
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art
) {
    BakedArticulationTape baked;
    if (art < 0 || art >= m.articulation_count) return baked;
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    baked.morphology_hash = m.compute_morphology_hash(art);
    baked.options_hash = opt.compute_dynamics_options_hash();
    baked.art_dof_count = m.art_dof_count[static_cast<size_t>(art)];
    baked.art_coord_count = m.joint_q_start[static_cast<size_t>(j_end)] -
                            m.joint_q_start[static_cast<size_t>(j_start)];
    baked.art_joint_count = j_end - j_start;
    baked.fk_tape = trace_articulation_fk(m, art);
    baked.dynamics_tape = trace_articulation_free_dynamics(m, opt, art);
    return baked;
}

BakedArticulationTape bake_articulation(
    const ModelData& m, const Options& opt, int32_t art, float /*dt_hint*/
) {
    return bake_articulation(m, opt, art);
}

ArticulationKernelSet make_tape_backed_kernels(const BakedArticulationTape* baked) {
    ArticulationKernelSet ks;
    if (baked == nullptr) return ks;
    ks.user_ctx = const_cast<BakedArticulationTape*>(baked);
    ks.expected_morphology_hash = baked->morphology_hash;
    ks.expected_options_hash = baked->options_hash;
    if (!baked->fk_tape.outputs().empty()) {
        ks.fk = &tape_backed_fk_fn;
    }
    if (!baked->dynamics_tape.outputs().empty()) {
        ks.fused_prepare = &tape_backed_fused_prepare_fn;
    }
    return ks;
}

}  // namespace steel_ref
