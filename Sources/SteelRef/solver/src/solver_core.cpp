// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/abi/hash.hpp"
#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/math/sym3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace steel_ref {

namespace {

inline uint64_t lookup_art_hash(const ModelData& m, int32_t art) noexcept {
    const size_t idx = static_cast<size_t>(art);
    return idx < m.art_morphology_hash.size() ? m.art_morphology_hash[idx] : m.compute_morphology_hash(art);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// ModelData Derived Metadata & Structural Morphology Hash
// ════════════════════════════════════════════════════════════════════════════

uint64_t Options::compute_dynamics_options_hash() const noexcept {
    uint64_t h = kFnv1aOffsetBasis;
    fnv1a_mix_i32(h, scale_saturated_drives ? 1 : 0);
    fnv1a_mix_f32(h, mass_matrix_relative_load);
    fnv1a_mix_f32(h, angular_damping);
    fnv1a_mix_i32(h, fuse_joint_velocity_limits ? 1 : 0);
    fnv1a_mix_i32(h, std::isfinite(velocity_limit_activation_fraction) ? 1 : 0);
    fnv1a_mix_i32(h, closure_direct_solve ? 1 : 0);
    return h == 0 ? 1ULL : h;
}

uint64_t ModelData::compute_morphology_hash(int32_t art) const noexcept {
    uint64_t h = kFnv1aOffsetBasis;
    const size_t a = static_cast<size_t>(art);
    const int32_t j_start = art_joint_start[a];
    const int32_t j_end = art_joint_start[a + 1];
    const int32_t nb = j_end - j_start;
    const int32_t nd = art_dof_count[a];
    const int32_t body_base = (nb > 0) ? joint_child[static_cast<size_t>(j_start)] : 0;

    fnv1a_mix_i32(h, nb);
    fnv1a_mix_i32(h, nd);
    fnv1a_mix_i32(h, art_root_is_free[a]);
    fnv1a_mix_f32(h, authored_linear_damping);
    fnv1a_mix_f32(h, authored_angular_damping);

    for (int32_t j = j_start; j < j_end; ++j) {
        const size_t jj = static_cast<size_t>(j);
        const int32_t parent = joint_parent[jj];
        const int32_t child = joint_child[jj];
        const int32_t anc = joint_ancestor[jj];
        const int32_t nq_j = joint_q_start[jj + 1] - joint_q_start[jj];
        const int32_t nd_j = joint_qd_start[jj + 1] - joint_qd_start[jj];

        fnv1a_mix_i32(h, joint_type[jj]);
        fnv1a_mix_i32(h, parent < 0 ? -1 : (parent - body_base));
        fnv1a_mix_i32(h, child - body_base);
        fnv1a_mix_i32(h, anc < 0 ? -1 : (anc - j_start));
        fnv1a_mix_i32(h, nq_j);
        fnv1a_mix_i32(h, nd_j);
        if (jj < joint_d6_linear_count.size()) fnv1a_mix_i32(h, joint_d6_linear_count[jj]);
        fnv1a_mix_transform(h, joint_xp[jj]);
        fnv1a_mix_transform(h, joint_xc[jj]);
        fnv1a_mix_vec3(h, joint_axis[jj]);
        if (jj < joint_rest_q.size()) fnv1a_mix_quat(h, joint_rest_q[jj]);
        if (jj < joint_dahl_eps_max.size()) fnv1a_mix_f32(h, joint_dahl_eps_max[jj]);
        if (jj < joint_dahl_tau.size()) fnv1a_mix_f32(h, joint_dahl_tau[jj]);

        const size_t cb = static_cast<size_t>(child);
        fnv1a_mix_f32(h, body_mass[cb]);
        fnv1a_mix_vec3(h, body_inertia[cb]);
        fnv1a_mix_vec3(h, body_com[cb]);
        fnv1a_mix_f32(h, body_gravity_scale[cb]);
        fnv1a_mix_i32(h, static_cast<int32_t>(body_kinematic[cb]));
        fnv1a_mix_f32(h, body_linear_damping[cb]);
        fnv1a_mix_f32(h, body_angular_damping[cb]);

        for (int32_t d = joint_qd_start[jj]; d < joint_qd_start[jj + 1]; ++d) {
            const size_t dd = static_cast<size_t>(d);
            fnv1a_mix_vec3(h, solve_axis(d));
            fnv1a_mix_f32(h, armature[dd]);
            fnv1a_mix_f32(h, target_ke[dd]);
            fnv1a_mix_f32(h, target_kd[dd]);
            fnv1a_mix_f32(h, passive_stiffness[dd]);
            fnv1a_mix_f32(h, passive_damping[dd]);
            fnv1a_mix_f32(h, spring_reference[dd]);
            fnv1a_mix_f32(h, effort_limit[dd]);
            fnv1a_mix_i32(h, static_cast<int32_t>(clamps_explicit_drive_effort[dd]));
        }
    }
    return h == 0 ? 1ULL : h;
}

void ModelData::finalize_integrated() {
    const size_t nj = static_cast<size_t>(joint_count);
    const size_t nd = static_cast<size_t>(dof_count);
    const size_t nb = static_cast<size_t>(body_count);
    const size_t na = static_cast<size_t>(articulation_count);
    const float kInf = std::numeric_limits<float>::infinity();

    // Ensure optional per-joint, per-DOF, and per-body arrays are sized cleanly.
    if (joint_d6_linear_count.size() < nj) joint_d6_linear_count.resize(nj, 0);
    if (joint_rest_q.size() < nj) joint_rest_q.resize(nj, Quatf::identity());
    if (joint_dahl_eps_max.size() < nj) joint_dahl_eps_max.resize(nj, 0.0f);
    if (joint_dahl_tau.size() < nj) joint_dahl_tau.resize(nj, 0.0f);

    if (joint_dof_axis.size() < nd) joint_dof_axis.resize(nd, Vec3f::zero());
    if (armature.size() < nd) armature.resize(nd, 0.0f);
    if (target_ke.size() < nd) target_ke.resize(nd, 0.0f);
    if (target_kd.size() < nd) target_kd.resize(nd, 0.0f);
    if (passive_stiffness.size() < nd) passive_stiffness.resize(nd, 0.0f);
    if (passive_damping.size() < nd) passive_damping.resize(nd, 0.0f);
    if (spring_reference.size() < nd) spring_reference.resize(nd, 0.0f);
    if (joint_friction.size() < nd) joint_friction.resize(nd, 0.0f);
    if (joint_friction_load_coeff.size() < nd) joint_friction_load_coeff.resize(nd, 0.0f);
    if (effort_limit.size() < nd) effort_limit.resize(nd, kInf);
    if (clamps_explicit_drive_effort.size() < nd) clamps_explicit_drive_effort.resize(nd, 0);
    if (limit_lower.size() < nd) limit_lower.resize(nd, -kInf);
    if (limit_upper.size() < nd) limit_upper.resize(nd, kInf);
    if (velocity_limit.size() < nd) velocity_limit.resize(nd, kInf);

    if (body_gravity_scale.size() < nb) body_gravity_scale.resize(nb, 1.0f);
    if (body_angular_damping.size() < nb) body_angular_damping.resize(nb, -1.0f);
    if (body_linear_damping.size() < nb) body_linear_damping.resize(nb, 0.0f);
    if (body_max_depenetration_speed.size() < nb) body_max_depenetration_speed.resize(nb, 0.0f);
    if (body_kinematic.size() < nb) body_kinematic.resize(nb, 0);
    if (body_max_linear_speed.size() < nb) body_max_linear_speed.resize(nb, 0.0f);
    if (body_max_angular_speed.size() < nb) body_max_angular_speed.resize(nb, 0.0f);
    if (body_com.size() < nb) body_com.resize(nb, Vec3f::zero());
    if (body_shape.size() < nb) body_shape.resize(nb, ShapeDesc{});
    if (body_friction.size() < nb) body_friction.resize(nb, 0.8f);
    if (body_restitution.size() < nb) body_restitution.resize(nb, 0.0f);
    if (body_world.size() < nb) body_world.resize(nb, 0);

    // 1. D6 2-angular-axis conversion (matches SteelModel.refreshD6Axes).
    solve_dof_axis = joint_dof_axis;
    for (int32_t j = 0; j < joint_count; ++j) {
        if (joint_type[static_cast<size_t>(j)] != static_cast<int32_t>(JointType::D6)) continue;
        const int32_t first = joint_qd_start[static_cast<size_t>(j)] + joint_d6_linear_count[static_cast<size_t>(j)];
        if (joint_qd_start[static_cast<size_t>(j + 1)] - first == 2) {
            Vec3f out0, out1;
            d6_convert_two_angular_axes(
                joint_dof_axis[static_cast<size_t>(first)],
                joint_dof_axis[static_cast<size_t>(first + 1)],
                out0, out1);
            solve_dof_axis[static_cast<size_t>(first)] = out0;
            solve_dof_axis[static_cast<size_t>(first + 1)] = out1;
        }
    }

    // 2. Drive effort_limit normalization (matches SteelModel.driveEffortBound).
    for (size_t d = 0; d < nd; ++d) {
        if (effort_limit[d] <= 0.0f) {
            const bool augmented = clamps_explicit_drive_effort[d] != 0;
            effort_limit[d] = augmented ? kInf : std::numeric_limits<float>::max();
        }
    }

    // 3. Prescribed joints: armature = 1e10, zero dry joint friction & friction load coeff.
    for (int32_t j = 0; j < joint_count; ++j) {
        if (!joint_is_prescribed(j)) continue;
        for (int32_t d = joint_qd_start[static_cast<size_t>(j)];
             d < joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            armature[static_cast<size_t>(d)] = Options::kPrescribedArmature;
            joint_friction[static_cast<size_t>(d)] = 0.0f;
            joint_friction_load_coeff[static_cast<size_t>(d)] = 0.0f;
        }
    }

    // 4. Standalone free body speed limits copied into velocity_limit.
    for (int32_t art = 0; art < articulation_count; ++art) {
        const int32_t j = art_joint_start[static_cast<size_t>(art)];
        if (art_joint_start[static_cast<size_t>(art + 1)] != j + 1) continue;
        if (joint_type[static_cast<size_t>(j)] != static_cast<int32_t>(JointType::Free)) continue;
        const int32_t body = joint_child[static_cast<size_t>(j)];
        if (body_kinematic[static_cast<size_t>(body)] != 0) continue;
        const float lin_lim = body_max_linear_speed[static_cast<size_t>(body)];
        const float ang_lim = body_max_angular_speed[static_cast<size_t>(body)];
        const int32_t ds = joint_qd_start[static_cast<size_t>(j)];
        for (int32_t k = 0; k < 6; ++k) {
            const float authored = (k < 3) ? lin_lim : ang_lim;
            if (authored > 0.0f) {
                velocity_limit[static_cast<size_t>(ds + k)] = authored;
            }
        }
    }

    // 5. art_of_dof
    art_of_dof.assign(nd, 0);
    for (int32_t a = 0; a < articulation_count; ++a) {
        const int32_t s0 = art_dof_start[static_cast<size_t>(a)];
        const int32_t s1 = s0 + art_dof_count[static_cast<size_t>(a)];
        for (int32_t d = s0; d < s1; ++d) {
            art_of_dof[static_cast<size_t>(d)] = a;
        }
    }

    // 6. dof_joint
    dof_joint.assign(nd, -1);
    for (int32_t j = 0; j < joint_count; ++j) {
        for (int32_t d = joint_qd_start[static_cast<size_t>(j)];
             d < joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            dof_joint[static_cast<size_t>(d)] = j;
        }
    }

    // 7. dof_parent_local
    dof_parent_local.assign(nd, -1);
    for (int32_t art = 0; art < articulation_count; ++art) {
        const int32_t base = art_dof_start[static_cast<size_t>(art)];
        for (int32_t j = art_joint_start[static_cast<size_t>(art)];
             j < art_joint_start[static_cast<size_t>(art + 1)]; ++j) {
            const int32_t start = joint_qd_start[static_cast<size_t>(j)];
            const int32_t end = joint_qd_start[static_cast<size_t>(j + 1)];
            if (start >= end) continue;
            int32_t anc = joint_ancestor[static_cast<size_t>(j)];
            int32_t parent_dof = -1;
            while (anc >= 0) {
                const int32_t a_end = joint_qd_start[static_cast<size_t>(anc + 1)];
                if (a_end > joint_qd_start[static_cast<size_t>(anc)]) {
                    parent_dof = a_end - 1 - base;
                    break;
                }
                anc = joint_ancestor[static_cast<size_t>(anc)];
            }
            dof_parent_local[static_cast<size_t>(start)] = parent_dof;
            for (int32_t d = start + 1; d < end; ++d) {
                dof_parent_local[static_cast<size_t>(d)] = d - 1 - base;
            }
        }
    }

    // 8. body_joint & body_has_response_dof
    body_joint.assign(nb, -1);
    for (int32_t j = 0; j < joint_count; ++j) {
        const int32_t child = joint_child[static_cast<size_t>(j)];
        if (child >= 0 && static_cast<size_t>(child) < nb) {
            body_joint[static_cast<size_t>(child)] = j;
        }
    }
    body_has_response_dof.assign(nb, 0);
    for (int32_t body = 0; body < body_count; ++body) {
        int32_t j = body_joint[static_cast<size_t>(body)];
        while (j >= 0) {
            if (!joint_is_prescribed(j) &&
                joint_qd_start[static_cast<size_t>(j + 1)] > joint_qd_start[static_cast<size_t>(j)]) {
                body_has_response_dof[static_cast<size_t>(body)] = 1;
                break;
            }
            j = joint_ancestor[static_cast<size_t>(j)];
        }
    }

    // 9. Per-articulation topology flags
    art_is_kinematic.assign(na, 0);
    art_is_spatial_cable.assign(na, 0);
    art_is_inextensible_cable.assign(na, 0);
    for (int32_t a = 0; a < articulation_count; ++a) {
        const int32_t j0 = art_joint_start[static_cast<size_t>(a)];
        const int32_t j1 = art_joint_start[static_cast<size_t>(a + 1)];
        if (j1 == j0 + 1 &&
            joint_type[static_cast<size_t>(j0)] == static_cast<int32_t>(JointType::Free) &&
            joint_is_prescribed(j0)) {
            art_is_kinematic[static_cast<size_t>(a)] = 1;
        }
        bool spatial_ok = true;
        bool has_cable = false;
        bool has_inext = false;
        for (int32_t j = j0; j < j1; ++j) {
            const int32_t t = joint_type[static_cast<size_t>(j)];
            if (t == static_cast<int32_t>(JointType::Cable)) {
                const int32_t dc = joint_qd_start[static_cast<size_t>(j + 1)] - joint_qd_start[static_cast<size_t>(j)];
                if (dc == 3) {
                    has_inext = true;
                    spatial_ok = false;
                } else if (dc == 6) {
                    has_cable = true;
                } else {
                    spatial_ok = false;
                }
            } else if (t != static_cast<int32_t>(JointType::Free)) {
                spatial_ok = false;
            }
        }
        if (spatial_ok && has_cable) art_is_spatial_cable[static_cast<size_t>(a)] = 1;
        if (has_inext) art_is_inextensible_cable[static_cast<size_t>(a)] = 1;
    }

    // 10. prescribed_dofs, speed_limited_arts, friction_load_arts
    prescribed_dofs.clear();
    for (int32_t j = 0; j < joint_count; ++j) {
        if (!joint_is_prescribed(j)) continue;
        for (int32_t d = joint_qd_start[static_cast<size_t>(j)];
             d < joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            prescribed_dofs.push_back(d);
        }
    }

    speed_limited_arts.clear();
    friction_load_arts.clear();
    for (int32_t a = 0; a < articulation_count; ++a) {
        const int32_t ds = art_dof_start[static_cast<size_t>(a)];
        const int32_t de = ds + art_dof_count[static_cast<size_t>(a)];
        bool has_speed = false;
        bool has_fload = false;
        for (int32_t d = ds; d < de; ++d) {
            const float vl = velocity_limit[static_cast<size_t>(d)];
            if (vl > 0.0f && std::isfinite(vl)) has_speed = true;
            if (joint_friction_load_coeff[static_cast<size_t>(d)] > 0.0f) has_fload = true;
        }
        if (has_speed) speed_limited_arts.push_back(a);
        if (has_fload) friction_load_arts.push_back(a);
    }

    // 11. Model-wide capability flags
    has_cable_joints = false;
    for (int32_t t : joint_type) {
        if (t == static_cast<int32_t>(JointType::Cable)) { has_cable_joints = true; break; }
    }
    if (!has_cable_joints) {
        for (int32_t flag : closure_is_cable) {
            if (flag != 0) { has_cable_joints = true; break; }
        }
    }

    has_dahl_hysteresis = false;
    for (float tau_val : joint_dahl_tau) {
        if (tau_val > 0.0f) { has_dahl_hysteresis = true; break; }
    }
    if (!has_dahl_hysteresis) {
        for (float tau_val : closure_cable_dahl_tau) {
            if (tau_val > 0.0f) { has_dahl_hysteresis = true; break; }
        }
    }

    has_contact_adhesion = (ground_adhesion > 0.0f);
    if (!has_contact_adhesion) {
        for (float v : body_adhesion) { if (v > 0.0f) { has_contact_adhesion = true; break; } }
    }
    if (!has_contact_adhesion) {
        for (float v : static_adhesion) { if (v > 0.0f) { has_contact_adhesion = true; break; } }
    }
    if (!has_contact_adhesion) {
        for (const auto& v : contact_shape_adhesion) { if (v.x > 0.0f) { has_contact_adhesion = true; break; } }
    }

    has_contact_torsion = (ground_torsion_radius != 0.0f);
    if (!has_contact_torsion) {
        for (float v : body_torsion_radius) { if (v != 0.0f) { has_contact_torsion = true; break; } }
    }
    if (!has_contact_torsion) {
        for (float v : static_torsion_radius) { if (v != 0.0f) { has_contact_torsion = true; break; } }
    }
    if (!has_contact_torsion) {
        for (float v : contact_shape_torsion_radius) { if (v != 0.0f) { has_contact_torsion = true; break; } }
    }

    // 12. Structural morphology hashes (computed after all solve parameters are normalized).
    art_morphology_hash.resize(na);
    for (int32_t a = 0; a < articulation_count; ++a) {
        art_morphology_hash[static_cast<size_t>(a)] = compute_morphology_hash(a);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Workspace Allocation
// ════════════════════════════════════════════════════════════════════════════

void Workspace::allocate(
    const ModelData& m, const Options& opt, const Capacity& cap,
    ContactStorageMode storage, ContactResponse response
) {
    const size_t nb = static_cast<size_t>(m.body_count);
    const size_t na = static_cast<size_t>(m.articulation_count);
    const size_t nj = static_cast<size_t>(m.joint_count);
    const size_t nd = static_cast<size_t>(m.dof_count);
    const size_t nq = static_cast<size_t>(m.coord_count);
    const size_t nw = static_cast<size_t>(std::max(m.world_count, 1));
    const size_t nc = m.closure_body_a.size();

    body_q.assign(nb, Transformf::identity());
    body_com_world.assign(nb, Vec3f::zero());
    art_origin.assign(na, Vec3f::zero());
    joint_s.assign(nd, SpatialVecf::zero());

    body_is.assign(nb, CompositeInertiaf::zero());
    body_ic.assign(nb, CompositeInertiaf::zero());
    body_v.assign(nb, SpatialVecf::zero());
    body_a.assign(nb, SpatialVecf::zero());
    body_bias.assign(nb, SpatialVecf::zero());
    body_ft.assign(nb, SpatialVecf::zero());

    const bool reserve_loads = !m.friction_load_arts.empty();
    friction_accel.assign(reserve_loads ? nb : 0u, SpatialVecf::zero());
    joint_friction_load.assign(reserve_loads ? nj : 0u, 0.0f);

    qd_work.assign(nd, 0.0f);
    tau.assign(nd, 0.0f);
    v_hat.assign(nd, 0.0f);
    v_out.assign(nd, 0.0f);
    v_snap.assign(nd, 0.0f);
    drive_k.assign(nd, 0.0f);

    art_mat_offset.assign(na + 1, 0);
    int32_t widest = 6;
    int32_t total_mat = 0;
    for (size_t a = 0; a < na; ++a) {
        art_mat_offset[a] = total_mat;
        const int32_t n = m.art_dof_count[a];
        widest = std::max(widest, n);
        total_mat += n * n;
    }
    art_mat_offset[na] = total_mat;
    H.assign(static_cast<size_t>(total_mat), 0.0f);
    L.assign(static_cast<size_t>(total_mat), 0.0f);
    factor_scale.assign(static_cast<size_t>(widest), 1.0f);

    cable_material_blocks.assign(m.has_cable_joints ? nj * 36u : 0u, 0.0f);
    if (m.has_dahl_hysteresis) {
        dahl_joint_strain.assign(nj, Vec3f::zero());
        dahl_joint_stress.assign(nj, Vec3f::zero());
        dahl_joint_init.assign(nj, 0);
        dahl_closure_strain.assign(nc, Vec3f::zero());
        dahl_closure_stress.assign(nc, Vec3f::zero());
        dahl_closure_init.assign(nc, 0);
    } else {
        dahl_joint_strain.clear();
        dahl_joint_stress.clear();
        dahl_joint_init.clear();
        dahl_closure_strain.clear();
        dahl_closure_stress.clear();
        dahl_closure_init.clear();
    }

    bool any_inext_cable = false;
    for (uint8_t flag : m.art_is_inextensible_cable) {
        if (flag != 0) { any_inext_cable = true; break; }
    }
    if (any_inext_cable) {
        carried_body_twist.assign(nb, SpatialVecf::zero());
        carried_valid.assign(na, 0);
        carried_expected_q.assign(nq, 0.0f);
        carried_expected_qd.assign(nd, 0.0f);
    } else {
        carried_body_twist.clear();
        carried_valid.clear();
        carried_expected_q.clear();
        carried_expected_qd.clear();
    }

    step_counter = 0;
    mass_factor_dt = -1.0f;
    pending_mass_world.assign(nw, 0);
    uniform_gravity = m.gravity;
    if (!m.art_gravities.empty()) {
        art_gravities = m.art_gravities;
    } else if (!m.world_gravities.empty()) {
        art_gravities.resize(na);
        for (size_t a = 0; a < na; ++a) {
            art_gravities[a] = m.world_gravities[static_cast<size_t>(m.art_world[a])];
        }
    } else {
        art_gravities.clear();
    }
    uses_authored_gravity = !art_gravities.empty();

    art_active.assign(na, 1);
    body_active.assign(nb, 1);
    sleep_state.assign(na, SleepArticulationState{});

    // Built-in deterministic pair enumeration matching steelInternalPairs
    build_internal_pairs(m, storage, pair_body_a, pair_body_b, pair_world_start);
    native_feature_slots.assign(pair_body_a.size(), FeatureSlots{});

    body_speed_bound.assign(nb, 0.0f);
    body_radius.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        body_radius[b] = m.body_shape[b].patch_radius();
    }

    if (m.contact_body_of_shape.empty()) {
        external_patch_radii.clear();
    } else {
        external_patch_radii.assign(nb, 0.0f);
        const size_t n_shapes = m.contact_body_of_shape.size();
        const int32_t per_world = std::max(m.body_count / std::max(m.world_count, 1), 1);
        for (size_t w = 0; w < nw; ++w) {
            std::unordered_map<int32_t, float> max_rad;
            const size_t base = (m.contact_body_of_shape_is_global || m.contact_patch_leaves.size() == n_shapes)
                ? 0u : (w * n_shapes);
            for (size_t s = 0; s < n_shapes; ++s) {
                const int32_t owner = m.contact_body_of_shape[s];
                if (owner < 0) continue;
                if (m.contact_body_of_shape_is_global &&
                    static_cast<size_t>(owner) < nb &&
                    m.body_world[static_cast<size_t>(owner)] != static_cast<int32_t>(w)) {
                    continue;
                }
                if (base + s < m.contact_patch_leaves.size()) {
                    const auto& leaf = m.contact_patch_leaves[base + s];
                    if (leaf.radius > 0.0f) {
                        const float r = length(leaf.center) + leaf.radius;
                        auto it = max_rad.find(owner);
                        if (it == max_rad.end() || r > it->second) max_rad[owner] = r;
                    }
                }
            }
            if (m.contact_body_of_shape_is_global) {
                const int32_t b0 = (w < m.world_body_start.size() - 1) ? m.world_body_start[w] : static_cast<int32_t>(w) * per_world;
                const int32_t b1 = (w + 1 < m.world_body_start.size()) ? m.world_body_start[w + 1] : b0 + per_world;
                for (int32_t b = b0; b < b1 && b < m.body_count; ++b) {
                    auto it = max_rad.find(b);
                    const float active = (it != max_rad.end()) ? it->second : 0.0f;
                    float rad = active > 0.0f ? active : body_radius[static_cast<size_t>(b)];
                    if (static_cast<size_t>(b) < m.non_colliding_patch_radii.size()) {
                        rad = std::max(rad, m.non_colliding_patch_radii[static_cast<size_t>(b)]);
                    }
                    external_patch_radii[static_cast<size_t>(b)] = rad;
                }
            } else {
                for (int32_t local = 0; local < per_world; ++local) {
                    const int32_t b = static_cast<int32_t>(w) * per_world + local;
                    if (b >= m.body_count) break;
                    auto it = max_rad.find(local);
                    const float active = (it != max_rad.end()) ? it->second : 0.0f;
                    float rad = active > 0.0f ? active : body_radius[static_cast<size_t>(b)];
                    if (static_cast<size_t>(b) < m.non_colliding_patch_radii.size()) {
                        rad = std::max(rad, m.non_colliding_patch_radii[static_cast<size_t>(b)]);
                    }
                    external_patch_radii[static_cast<size_t>(b)] = rad;
                }
            }
        }
    }

    const int32_t external_capacity = m.contact_body_of_shape.empty()
        ? 0
        : (cap.max_contact_pairs_per_world * std::max(m.world_count, 1));
    contact_pair_warm_capacity = std::max(
        std::max<int32_t>(static_cast<int32_t>(pair_body_a.size()), 1),
        external_capacity);
    external_pair_identity_limit = external_capacity;
    external_pair_identity.clear();
    external_pair_key_by_id.assign(static_cast<size_t>(external_pair_identity_limit), std::nullopt);
    external_feature_slots.assign(static_cast<size_t>(external_pair_identity_limit), FeatureSlots{});
    external_next_evict = 0;

    warm_lambda.assign(
        static_cast<size_t>(contact_pair_warm_capacity) * static_cast<size_t>(WarmLayout::kRowsPerPair) + nc * 6u,
        0.0f);
    warm_contact_normals.assign(
        opt.contact_warmstart
            ? static_cast<size_t>(contact_pair_warm_capacity) * static_cast<size_t>(WarmLayout::kContactsPerPair)
            : 0u,
        Vec3f::zero());
    previous_warm_dt = -1.0f;
    position_lambda_snapshot.assign(nw, std::vector<float>(static_cast<size_t>(std::max(cap.max_rows_per_world, 1)), 0.0f));

    closure_factors.assign(nc * 36u, 0.0f);
    closure_broken.assign(nc, 0);
    closure_row_scale.assign(nc * 6u, 1.0f);
    closure_basis.assign(nc * 6u, Vec3f::zero());
    closure_direct_plan.reset();

    if (response == ContactResponse::Propagation) {
        propagation_velocity.assign(nb * static_cast<size_t>(widest), 0.0f);
        propagation_bodies.assign(nw, {});
    } else {
        propagation_velocity.clear();
        propagation_bodies.clear();
    }

    friction_patch_history.clear();
    step_contacts.clear();
    row_capacity_usage.assign(nw, RowCapacityUsage{cap.max_rows_per_world, 0, 0});
    constraint_overflow.assign(nw + 1, 0);
    external_pair_overflow.assign(nw, 0);
    last_timings = StageTimings{};
    last_contact_forces.clear();
    last_body_parent_forces.clear();
    last_obs_dt = 0.0f;
    last_step_non_finite = false;
}

// ════════════════════════════════════════════════════════════════════════════
// Per-Articulation Dispatchers (honoring SpecializationRegistry*)
// ════════════════════════════════════════════════════════════════════════════

namespace stages {

void dispatch_fk_art(
    const ModelData& m, const float* q, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(art, lookup_art_hash(m, art));
            ks != nullptr && ks->fk != nullptr) {
            ks->fk(m, q, art, ws, ks->user_ctx);
            return;
        }
    }
    ws.art_origin[static_cast<size_t>(art)] = forward_kinematics_art<float>(
        m, art, q, ws.body_q.data(), ws.body_com_world.data());
}

void dispatch_inverse_dynamics_art(
    const ModelData& m, const StateView& s, float dt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(art, lookup_art_hash(m, art));
            ks != nullptr && ks->inverse_dynamics != nullptr) {
            ks->inverse_dynamics(m, s, dt, art, ws, ks->user_ctx);
            return;
        }
    }
    const bool use_carried = !ws.carried_valid.empty() &&
                             ws.carried_valid[static_cast<size_t>(art)] != 0 &&
                             dt > 0.0f;
    inverse_dynamics_art<float>(
        m, art, s.q, ws.qd_work.data(), s.body_wrenches,
        ws.gravity_for_art(art), dt,
        ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
        ws.joint_s.data(), ws.body_v.data(), ws.body_a.data(),
        ws.body_bias.data(), ws.body_is.data(),
        use_carried, use_carried ? ws.carried_body_twist.data() : nullptr);
}

void dispatch_compute_tau_art(
    const ModelData& m, const Options& opt, const StateView& s, float dt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(
                art, lookup_art_hash(m, art), opt.compute_dynamics_options_hash());
            ks != nullptr && ks->compute_tau != nullptr) {
            ks->compute_tau(m, opt, s, dt, art, ws, ks->user_ctx);
            return;
        }
    }
    const bool has_dahl = !ws.dahl_joint_init.empty();
    compute_tau_art<float>(
        m, opt, art,
        s.q, ws.qd_work.data(), s.target_pos, s.target_vel, s.applied_tau, dt,
        ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
        ws.joint_s.data(), ws.body_bias.data(),
        ws.body_ft.data(), ws.tau.data(), ws.drive_k.data(),
        ws.cable_material_blocks.empty() ? nullptr : ws.cable_material_blocks.data(),
        has_dahl ? ws.dahl_joint_strain.data() : nullptr,
        has_dahl ? ws.dahl_joint_stress.data() : nullptr,
        has_dahl ? ws.dahl_joint_init.data() : nullptr);
}

void dispatch_mass_matrix_art(
    const ModelData& m, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(art, lookup_art_hash(m, art));
            ks != nullptr && ks->mass_matrix != nullptr) {
            ks->mass_matrix(m, art, ws, ks->user_ctx);
            return;
        }
    }
    mass_matrix_art<float>(
        m, art, ws.joint_s.data(), ws.body_is.data(), ws.drive_k.data(),
        ws.body_ic.data(), ws.H_ptr(art),
        ws.cable_material_blocks.empty() ? nullptr : ws.cable_material_blocks.data());
}

void dispatch_factorize_art(
    const ModelData& m, const Options& opt, int32_t art, Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(
                art, lookup_art_hash(m, art), opt.compute_dynamics_options_hash());
            ks != nullptr && ks->factorize != nullptr) {
            ks->factorize(m, opt, art, ws, ks->user_ctx);
            return;
        }
    }
    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    if (n <= 0) return;
    equilibrated_cholesky<float>(
        ws.H_ptr(art), ws.L_ptr(art), ws.factor_scale.data(), n, opt.mass_matrix_relative_load);
}

void cholesky_solve_art(const ModelData& m, int32_t art, float* x_at_base, const Workspace& ws) {
    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    if (n <= 0) return;
    if (static_cast<size_t>(art) < m.art_is_kinematic.size() &&
        m.art_is_kinematic[static_cast<size_t>(art)] != 0) {
        for (int32_t d = 0; d < n; ++d) x_at_base[d] = 0.0f;
        return;
    }
    cholesky_solve_in_place<float>(ws.L_ptr(art), x_at_base, n);
}

void dispatch_cholesky_solve_art(
    const ModelData& m, int32_t art, float* x_at_base, const Workspace& ws,
    const SpecializationRegistry* reg
) {
    if (reg != nullptr) {
        if (const auto* ks = reg->find_articulation_kernels(art, lookup_art_hash(m, art));
            ks != nullptr && ks->cholesky_solve != nullptr) {
            ks->cholesky_solve(m, art, x_at_base, ws, ks->user_ctx);
            return;
        }
    }
    cholesky_solve_art(m, art, x_at_base, ws);
}

// ════════════════════════════════════════════════════════════════════════════
// Concrete Pipeline Stage Implementations
// ════════════════════════════════════════════════════════════════════════════

Status prescale_velocities(StepContext& ctx, void* /*user_ctx*/) {
    const ModelData& m = ctx.model;
    const Options& opt = ctx.options;
    const StateView& s = ctx.state;
    Workspace& ws = ctx.ws;
    const float dt = ctx.dt;

    for (int32_t d = 0; d < m.dof_count; ++d) {
        ws.qd_work[static_cast<size_t>(d)] = s.qd[d];
    }

    // Validate carried body momenta for inextensible cable articulations.
    if (!ws.carried_valid.empty()) {
        for (int32_t art = 0; art < m.articulation_count; ++art) {
            if (ws.carried_valid[static_cast<size_t>(art)] == 0) continue;
            const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
            const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
            bool valid = true;
            for (int32_t j = j0; j < j1 && valid; ++j) {
                for (int32_t c = m.joint_q_start[static_cast<size_t>(j)];
                     c < m.joint_q_start[static_cast<size_t>(j + 1)]; ++c) {
                    if (s.q[c] != ws.carried_expected_q[static_cast<size_t>(c)]) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) break;
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    if (s.qd[d] != ws.carried_expected_qd[static_cast<size_t>(d)]) {
                        valid = false;
                        break;
                    }
                }
            }
            ws.carried_valid[static_cast<size_t>(art)] = valid ? 1 : 0;
        }
    }

    if (m.speed_limited_arts.empty()) return Status::Ok;

    const bool fused = opt.fuse_joint_velocity_limits &&
                       std::isfinite(opt.velocity_limit_activation_fraction) &&
                       (ws.closure_direct_plan == nullptr);
    auto eligible = [&](int32_t d) noexcept -> bool {
        const size_t dd = static_cast<size_t>(d);
        return !(fused &&
                 m.clamps_explicit_drive_effort[dd] == 0 &&
                 std::isfinite(m.effort_limit[dd]) &&
                 m.effort_limit[dd] > 0.0f &&
                 (m.target_ke[dd] * dt + m.target_kd[dd]) > 0.0f);
    };

    for (int32_t art : m.speed_limited_arts) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
        float scale = 1.0f;
        for (int32_t j = j0; j < j1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                if (!eligible(d)) continue;
                const float limit = m.velocity_limit[static_cast<size_t>(d)];
                const float speed = std::fabs(ws.qd_work[static_cast<size_t>(d)]);
                if (limit > 0.0f && speed > limit) {
                    scale = std::min(scale, limit / speed);
                }
            }
        }
        if (scale == 1.0f) continue;
        for (int32_t j = j0; j < j1; ++j) {
            const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
            if (!joint_has_scalar_coords(type) || m.joint_is_prescribed(j)) continue;
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                if (!eligible(d)) continue;
                ws.qd_work[static_cast<size_t>(d)] *= scale;
            }
        }
    }
    return Status::Ok;
}

Status forward_kinematics(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        dispatch_fk_art(m, ctx.state.q, art, ws, reg);
    }
    return Status::Ok;
}

Status inverse_dynamics(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        dispatch_inverse_dynamics_art(m, ctx.state, ctx.dt, art, ws, reg);
    }
    return Status::Ok;
}

Status compute_tau(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        dispatch_compute_tau_art(m, ctx.options, ctx.state, ctx.dt, art, ws, reg);
    }
    return Status::Ok;
}

Status mass_matrix(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        if (ctx.world_filter_active) {
            const size_t w = static_cast<size_t>(m.art_world[static_cast<size_t>(art)]);
            if (w >= ws.pending_mass_world.size() || ws.pending_mass_world[w] == 0) continue;
        }
        dispatch_mass_matrix_art(m, art, ws, reg);
    }
    return Status::Ok;
}

Status factorize(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        if (ctx.world_filter_active) {
            const size_t w = static_cast<size_t>(m.art_world[static_cast<size_t>(art)]);
            if (w >= ws.pending_mass_world.size() || ws.pending_mass_world[w] == 0) continue;
        }
        dispatch_factorize_art(m, ctx.options, art, ws, reg);
    }
    return Status::Ok;
}

Status predictor(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    Workspace& ws = ctx.ws;
    const float dt = ctx.dt;

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const int32_t base = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
        if (ws.art_active[static_cast<size_t>(art)] == 0) {
            for (int32_t d = 0; d < n; ++d) {
                const size_t idx = static_cast<size_t>(base + d);
                ws.tau[idx] = 0.0f;
                ws.qd_work[idx] = 0.0f;
                ws.v_hat[idx] = 0.0f;
                ws.v_out[idx] = 0.0f;
                ws.v_snap[idx] = 0.0f;
            }
            continue;
        }

        if (n > 0) {
            dispatch_cholesky_solve_art(m, art, ws.tau.data() + base, ws, reg);
        }
        for (int32_t d = 0; d < n; ++d) {
            const size_t idx = static_cast<size_t>(base + d);
            ws.v_hat[idx] = ws.qd_work[idx] + ws.tau[idx] * dt;
        }
    }

    for (int32_t d : m.prescribed_dofs) {
        const int32_t art = m.art_of_dof[static_cast<size_t>(d)];
        if (ws.art_active[static_cast<size_t>(art)] != 0) {
            ws.v_hat[static_cast<size_t>(d)] = ws.qd_work[static_cast<size_t>(d)];
        }
    }

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const size_t a = static_cast<size_t>(art);
        if (ws.art_active[a] == 0) continue;
        if (a < m.art_is_kinematic.size() && m.art_is_kinematic[a] != 0) continue;
        const int32_t j = m.art_joint_start[a];
        if (m.art_root_is_free[a] == 0 || m.art_joint_start[a + 1] != j + 1) continue;
        const int32_t body = m.joint_child[static_cast<size_t>(j)];
        const Vec3f& principal = m.body_inertia[static_cast<size_t>(body)];
        if (principal.x == principal.y && principal.y == principal.z) continue;
        const int32_t d = m.joint_qd_start[static_cast<size_t>(j)] + 3;
        const Vec3f omega(ws.qd_work[static_cast<size_t>(d)],
                          ws.qd_work[static_cast<size_t>(d + 1)],
                          ws.qd_work[static_cast<size_t>(d + 2)]);
        const Vec3f predicted(ws.v_hat[static_cast<size_t>(d)],
                              ws.v_hat[static_cast<size_t>(d + 1)],
                              ws.v_hat[static_cast<size_t>(d + 2)]);
        if (omega.x == 0.0f && omega.y == 0.0f && omega.z == 0.0f &&
            predicted.x == 0.0f && predicted.y == 0.0f && predicted.z == 0.0f) {
            continue;
        }
        const float* factor = ws.L_ptr(art);
        Mat3f angular;
        angular.m[0][0] = factor[21];
        angular.m[1][0] = factor[27];
        angular.m[1][1] = factor[28];
        angular.m[2][0] = factor[33];
        angular.m[2][1] = factor[34];
        angular.m[2][2] = factor[35];
        const Quatf frame = m.joint_xp[static_cast<size_t>(j)].rot.inverse() *
                            ws.body_q[static_cast<size_t>(body)].rot;
        const Mat3f basis = frame.to_mat3();
        const Mat3f mass = basis.transpose() * (angular * angular.transpose()) * basis;
        const Vec3f result = frame.act(gyroscopic_velocity<float>(
            principal, mass, frame.act_inv(omega), frame.act_inv(predicted), dt));
        ws.v_hat[static_cast<size_t>(d + 0)] = result.x;
        ws.v_hat[static_cast<size_t>(d + 1)] = result.y;
        ws.v_hat[static_cast<size_t>(d + 2)] = result.z;
    }

    // Seed v_out and v_snap from v_hat so unconstrained predictor -> integrate works seamlessly.
    for (int32_t d = 0; d < m.dof_count; ++d) {
        const size_t idx = static_cast<size_t>(d);
        ws.v_out[idx] = ws.v_hat[idx];
        ws.v_snap[idx] = ws.v_hat[idx];
    }

    if (!m.friction_load_arts.empty()) {
        evaluate_joint_friction_loads(m, ctx.state.q, ws);
    }

    return Status::Ok;
}

void evaluate_joint_friction_loads(const ModelData& m, const float* q, Workspace& ws) {
    if (m.friction_load_arts.empty()) return;
    if (ws.friction_accel.size() < static_cast<size_t>(m.body_count)) {
        ws.friction_accel.assign(static_cast<size_t>(m.body_count), SpatialVecf::zero());
    }
    if (ws.joint_friction_load.size() < static_cast<size_t>(m.joint_count)) {
        ws.joint_friction_load.assign(static_cast<size_t>(m.joint_count), 0.0f);
    }
    for (int32_t art : m.friction_load_arts) {
        if (ws.art_active[static_cast<size_t>(art)] == 0) continue;
        const Vec3f origin = ws.art_origin[static_cast<size_t>(art)];
        const int32_t start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t end = m.art_joint_start[static_cast<size_t>(art + 1)];
        for (int32_t j = start; j < end; ++j) {
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
            SpatialVecf acceleration = parent >= 0
                ? ws.friction_accel[static_cast<size_t>(parent)]
                : SpatialVecf::zero();
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                acceleration += ws.tau[static_cast<size_t>(d)] * ws.joint_s[static_cast<size_t>(d)];
            }
            ws.friction_accel[static_cast<size_t>(child)] = acceleration;
            ws.body_ft[static_cast<size_t>(child)] = SpatialVecf::zero();
        }
        for (int32_t j = end - 1; j >= start; --j) {
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
            const SpatialVecf& acceleration = ws.friction_accel[static_cast<size_t>(child)];
            const Vec3f com = ws.body_com_world[static_cast<size_t>(child)] - origin;
            const Quatf& rotation = ws.body_q[static_cast<size_t>(child)].rot;
            const Vec3f force = m.body_mass[static_cast<size_t>(child)] *
                                (acceleration.lin + cross(acceleration.ang, com));
            const Vec3f torque = rotation.act(
                hadamard(m.body_inertia[static_cast<size_t>(child)], rotation.act_inv(acceleration.ang)));
            const SpatialVecf wrench = ws.body_bias[static_cast<size_t>(child)] +
                                       ws.body_ft[static_cast<size_t>(child)] +
                                       SpatialVecf(force, torque);
            ws.joint_friction_load[static_cast<size_t>(j)] = length(wrench.lin) + length(wrench.ang);
            if (parent >= 0) {
                const auto type = static_cast<JointType>(m.joint_type[static_cast<size_t>(j)]);
                const Vec3f r = (q != nullptr || (type != JointType::Prismatic && type != JointType::D6))
                    ? child_com_offset<float>(m, j, q, ws.body_q.data(), ws.body_com_world.data())
                    : (ws.body_com_world[static_cast<size_t>(child)] - ws.body_com_world[static_cast<size_t>(parent)]);
                const Vec3f shifted_torque = wrench.ang + cross(r, wrench.lin);
                ws.body_ft[static_cast<size_t>(parent)] += SpatialVecf(wrench.lin, shifted_torque);
            }
        }
    }
}

void evaluate_joint_friction_loads(const ModelData& m, Workspace& ws) {
    evaluate_joint_friction_loads(m, nullptr, ws);
}

Status integrate(StepContext& ctx, void* /*user_ctx*/) {
    const float* pos_vel = (ctx.ws.v_snap.size() == static_cast<size_t>(ctx.model.dof_count))
        ? ctx.ws.v_snap.data()
        : ctx.ws.v_out.data();
    const float* final_vel = ctx.ws.v_out.data();
    integrate_state(ctx.model, ctx.options, ctx.state, pos_vel, final_vel, ctx.dt, ctx.ws);
    return Status::Ok;
}

}  // namespace stages

// ════════════════════════════════════════════════════════════════════════════
// Concrete Full-Model Integration (with Dahl Hysteresis & Carried Twists)
// ════════════════════════════════════════════════════════════════════════════

void integrate_state(
    const ModelData& m, const Options& opt, StateView& state,
    const float* pos_vel, const float* final_vel, float dt, Workspace& ws
) {
    if (state.time != nullptr) {
        *state.time += static_cast<double>(dt);
    }

    const bool need_carried = !ws.carried_valid.empty();
    std::vector<SpatialVecf> final_com_twists;
    if (need_carried) {
        final_com_twists.assign(static_cast<size_t>(m.body_count), SpatialVecf::zero());
    }

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const size_t a = static_cast<size_t>(art);
        const int32_t j0 = m.art_joint_start[a];
        const int32_t j1 = m.art_joint_start[a + 1];
        if (ws.art_active[a] == 0) {
            for (int32_t j = j0; j < j1; ++j) {
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    state.qd[d] = 0.0f;
                }
            }
            continue;
        }
        integrate_art<float>(
            m, opt, art, pos_vel, final_vel, dt,
            ws.body_q.data(), ws.body_com_world.data(),
            ws.art_origin[a], ws.joint_s.data(),
            state.q, state.qd,
            need_carried ? final_com_twists.data() : nullptr);
    }

    // Commit Dahl hysteresis history at the newly integrated pose.
    if (!ws.dahl_joint_init.empty()) {
        for (int32_t j = 0; j < m.joint_count; ++j) {
            const size_t jj = static_cast<size_t>(j);
            if (m.joint_type[jj] != static_cast<int32_t>(JointType::Cable)) continue;
            const int32_t art = m.joint_art[jj];
            const size_t ai = static_cast<size_t>(art);
            if ((ai < ws.art_active.size() && ws.art_active[ai] == 0) || ws.art_is_asleep(art)) {
                continue;
            }
            const float decay = m.joint_dahl_tau[jj];
            const float limit = m.joint_dahl_eps_max[jj];
            if (!(decay > 0.0f && limit > 0.0f)) continue;
            const int32_t cs = m.joint_q_start[jj];
            const int32_t ds = m.joint_qd_start[jj];
            const bool is_inext = m.joint_is_inextensible_cable(j);
            const int32_t qi = is_inext ? cs : (cs + 3);
            const Quatf qj(state.q[qi], state.q[qi + 1], state.q[qi + 2], state.q[qi + 3]);
            Vec3f strain;
            Mat3f jw_unused;
            rod_strain<float>(qj, m.joint_rest_q[jj], strain, jw_unused);
            const Vec3f delta = rod_angle_delta<float>(strain, ws.dahl_joint_strain[jj]);
            Vec3f stress = Vec3f::zero();
            if (ws.dahl_joint_init[jj] != 0) {
                const int32_t ang_base = is_inext ? ds : (ds + 3);
                for (int i = 0; i < 3; ++i) {
                    const float bound = limit * m.passive_stiffness[static_cast<size_t>(ang_base + i)];
                    if (bound > 0.0f) {
                        const float s = rod_advance_dahl_stress<float>(
                            ws.dahl_joint_stress[jj][i], delta[i], bound, decay);
                        stress[i] = std::max(-bound, std::min(bound, s));
                    }
                }
            }
            ws.dahl_joint_strain[jj] = strain;
            ws.dahl_joint_stress[jj] = stress;
            ws.dahl_joint_init[jj] = 1;
        }

        bool has_cable_closure = false;
        for (int32_t flag : m.closure_is_cable) {
            if (flag != 0) { has_cable_closure = true; break; }
        }
        if (has_cable_closure) {
            // Use local temporaries so Stage 12 never overwrites ws.body_q / body_com_world / art_origin
            // needed by Stage 13 observables (e.g., compute_body_parent_forces).
            std::vector<Transformf> post_body_q = ws.body_q;
            std::vector<Vec3f> post_body_com = ws.body_com_world;
            for (int32_t art = 0; art < m.articulation_count; ++art) {
                const size_t ai = static_cast<size_t>(art);
                if ((ai < ws.art_active.size() && ws.art_active[ai] == 0) || ws.art_is_asleep(art)) {
                    continue;
                }
                (void)forward_kinematics_art<float>(
                    m, art, state.q, post_body_q.data(), post_body_com.data());
            }
            const size_t nc = m.closure_body_a.size();
            for (size_t c = 0; c < nc; ++c) {
                if (c >= m.closure_is_cable.size() || m.closure_is_cable[c] == 0) continue;
                const float decay = m.closure_cable_dahl_tau[c];
                const float limit = m.closure_cable_dahl_eps_max[c];
                if (!(decay > 0.0f && limit > 0.0f)) continue;
                const int32_t body_a = m.closure_body_a[c];
                const int32_t body_b = m.closure_body_b[c];
                const int32_t art_a = (body_a >= 0) ? m.art_of_body(body_a) : -1;
                const int32_t art_b = m.art_of_body(body_b);
                const bool a_inactive =
                    (art_a >= 0 && static_cast<size_t>(art_a) < ws.art_active.size() &&
                     ws.art_active[static_cast<size_t>(art_a)] == 0);
                const bool b_inactive =
                    (art_b >= 0 && static_cast<size_t>(art_b) < ws.art_active.size() &&
                     ws.art_active[static_cast<size_t>(art_b)] == 0);
                if (a_inactive || b_inactive) continue;
                const bool a_asleep = (art_a < 0) || ws.art_is_asleep(art_a);
                const bool b_asleep = (art_b < 0) || ws.art_is_asleep(art_b);
                if (a_asleep && b_asleep) continue;

                const bool active = (ws.closure_broken[c] == 0) &&
                                    m.closure_is_initially_enabled(static_cast<int32_t>(c));
                const Quatf q_a = body_a >= 0 ? post_body_q[static_cast<size_t>(body_a)].rot : Quatf::identity();
                const Quatf rp = (q_a * m.closure_cable_parent_rot[c]).normalized();
                const Quatf rc = (post_body_q[static_cast<size_t>(body_b)].rot * m.closure_cable_child_rot[c]).normalized();
                const Quatf q_rel = (rp.conjugate() * rc).normalized();
                Vec3f strain;
                Mat3f jw_unused;
                rod_strain<float>(q_rel, m.closure_cable_rest_q[c], strain, jw_unused);
                const Vec3f delta = rod_angle_delta<float>(strain, ws.dahl_closure_strain[c]);
                Vec3f stress = Vec3f::zero();
                if (active && ws.dahl_closure_init[c] != 0) {
                    const size_t base6 = c * 6u;
                    for (int i = 0; i < 3; ++i) {
                        const float bound = limit * m.closure_cable_ke[base6 + 3u + static_cast<size_t>(i)];
                        if (bound > 0.0f) {
                            const float s = rod_advance_dahl_stress<float>(
                                ws.dahl_closure_stress[c][i], delta[i], bound, decay);
                            stress[i] = std::max(-bound, std::min(bound, s));
                        }
                    }
                }
                ws.dahl_closure_strain[c] = strain;
                ws.dahl_closure_stress[c] = stress;
                ws.dahl_closure_init[c] = active ? 1 : 0;
            }
        }
    }

    // Record carried world-COM twists for active, awake inextensible cable articulations.
    if (need_carried) {
        for (int32_t art = 0; art < m.articulation_count; ++art) {
            const size_t a = static_cast<size_t>(art);
            if (a >= m.art_is_inextensible_cable.size() || m.art_is_inextensible_cable[a] == 0) continue;
            if ((a < ws.art_active.size() && ws.art_active[a] == 0) || ws.art_is_asleep(art)) {
                continue;
            }
            const int32_t j0 = m.art_joint_start[a];
            const int32_t j1 = m.art_joint_start[a + 1];
            for (int32_t j = j0; j < j1; ++j) {
                const int32_t child = m.joint_child[static_cast<size_t>(j)];
                ws.carried_body_twist[static_cast<size_t>(child)] = final_com_twists[static_cast<size_t>(child)];
                for (int32_t c = m.joint_q_start[static_cast<size_t>(j)];
                     c < m.joint_q_start[static_cast<size_t>(j + 1)]; ++c) {
                    ws.carried_expected_q[static_cast<size_t>(c)] = state.q[c];
                }
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    ws.carried_expected_qd[static_cast<size_t>(d)] = state.qd[d];
                }
            }
            ws.carried_valid[a] = 1;
        }
    }
}

}  // namespace steel_ref
