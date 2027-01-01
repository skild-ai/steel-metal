// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref.h"
#include "steel_ref/constraints/reduction.hpp"
#include "steel_ref/runtime/c_handles.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

using namespace steel_ref;

// ── ABI Layout Static Assertions ───────────────────────────────────────────

static_assert(std::is_trivially_copyable_v<steel_ref_body_state> &&
              std::is_trivially_copyable_v<BodyState>,
              "BodyState types must be trivially copyable");
static_assert(sizeof(steel_ref_vec2) == sizeof(Vec2f), "Vec2f ABI mismatch");
static_assert(sizeof(steel_ref_vec3) == sizeof(Vec3f), "Vec3f ABI mismatch");
static_assert(sizeof(steel_ref_quat) == sizeof(Quatf), "Quatf ABI mismatch");
static_assert(sizeof(steel_ref_transform) == sizeof(Transformf), "Transformf ABI mismatch");
static_assert(offsetof(steel_ref_transform, pos) == offsetof(Transformf, pos) &&
              offsetof(steel_ref_transform, rot) == offsetof(Transformf, rot),
              "Transformf offset mismatch");
static_assert(sizeof(steel_ref_spatial_force) == sizeof(SpatialForce), "SpatialForce ABI mismatch");
static_assert(offsetof(steel_ref_spatial_force, force) == offsetof(SpatialForce, force) &&
              offsetof(steel_ref_spatial_force, torque) == offsetof(SpatialForce, torque),
              "SpatialForce offset mismatch");
static_assert(sizeof(steel_ref_body_state) == sizeof(BodyState), "BodyState ABI mismatch");
static_assert(offsetof(steel_ref_body_state, pose) == offsetof(BodyState, pose) &&
              offsetof(steel_ref_body_state, linear_velocity) == offsetof(BodyState, linear_velocity) &&
              offsetof(steel_ref_body_state, angular_velocity) == offsetof(BodyState, angular_velocity),
              "BodyState offset mismatch");
static_assert(sizeof(steel_ref_contact_force) == sizeof(ContactForce), "ContactForce ABI mismatch");
static_assert(offsetof(steel_ref_contact_force, wrench) == offsetof(ContactForce, wrench),
              "ContactForce::wrench offset mismatch");
static_assert(sizeof(steel_ref_contact_record) == sizeof(ContactRecord),
              "ContactRecord size mismatch");
static_assert(alignof(steel_ref_contact_record) == alignof(ContactRecord),
              "ContactRecord alignment mismatch");
static_assert(sizeof(steel_ref_contact_material) == sizeof(ContactMaterial),
              "ContactMaterial size mismatch");
static_assert(alignof(steel_ref_contact_material) == alignof(ContactMaterial),
              "ContactMaterial alignment mismatch");

namespace steel_ref {

namespace {
thread_local steel_ref_solver* g_active_c_solver = nullptr;
}  // namespace

steel_ref_solver* current_active_c_solver() noexcept {
    return g_active_c_solver;
}

void set_current_active_c_solver(steel_ref_solver* solver) noexcept {
    g_active_c_solver = solver;
}

}  // namespace steel_ref

namespace {

void ensure_closure_vector_alignment(ModelData& m, size_t n_before) {
    if (m.closure_target_linear.size() < n_before) m.closure_target_linear.resize(n_before, Vec3f::zero());
    if (m.closure_target_angular.size() < n_before) m.closure_target_angular.resize(n_before, Vec3f::zero());
    if (m.closure_starts_released.size() < n_before) m.closure_starts_released.resize(n_before, 0);
    if (m.closure_enabled.size() < n_before) m.closure_enabled.resize(n_before, 1);
    if (m.closure_is_cable.size() < n_before) m.closure_is_cable.resize(n_before, 0);
    if (m.closure_cable_parent_rot.size() < n_before) m.closure_cable_parent_rot.resize(n_before, Quatf::identity());
    if (m.closure_cable_child_rot.size() < n_before) m.closure_cable_child_rot.resize(n_before, Quatf::identity());
    if (m.closure_cable_rest_q.size() < n_before) m.closure_cable_rest_q.resize(n_before, Quatf::identity());
    if (m.closure_cable_ke.size() < n_before * 6u) m.closure_cable_ke.resize(n_before * 6u, 0.0f);
    if (m.closure_cable_kd.size() < n_before * 6u) m.closure_cable_kd.resize(n_before * 6u, 0.0f);
    if (m.closure_cable_dahl_eps_max.size() < n_before) m.closure_cable_dahl_eps_max.resize(n_before, 0.0f);
    if (m.closure_cable_dahl_tau.size() < n_before) m.closure_cable_dahl_tau.resize(n_before, 0.0f);
}

inline steel_ref_spatial_force to_c_spatial_force(const SpatialForce& sf) noexcept {
    return steel_ref_spatial_force{to_c_vec3(sf.force), to_c_vec3(sf.torque)};
}

inline steel_ref_contact_force to_c_contact_force(const ContactForce& cf) noexcept {
    return steel_ref_contact_force{
        cf.world, cf.body_a, cf.body_b, cf.shape_a, cf.shape_b, cf.feature,
        to_c_vec3(cf.point), to_c_vec3(cf.normal), to_c_spatial_force(cf.wrench)};
}

inline steel_ref_body_state to_c_body_state(const BodyState& bs) noexcept {
    return steel_ref_body_state{
        to_c_transform(bs.pose),
        to_c_vec3(bs.linear_velocity),
        to_c_vec3(bs.angular_velocity)};
}

}  // namespace

extern "C" {

// ── Options, Capacity & Config Defaults ────────────────────────────────────

void steel_ref_options_init(steel_ref_options* opt) {
    if (opt == nullptr) return;
    const Options d{};
    opt->iterations = d.iterations;
    opt->velocity_iterations = d.velocity_iterations;
    opt->nesterov_momentum = d.nesterov_momentum;
    opt->pinch_blocks = d.pinch_blocks;
    opt->impact_completion_iterations = d.impact_completion_iterations;

    opt->sleep_enabled = d.sleep_enabled;
    opt->sleep_requires_physical_support = d.sleep_requires_physical_support;
    opt->sleep_linear_speed = d.sleep_linear_speed;
    opt->sleep_angular_speed = d.sleep_angular_speed;
    opt->sleep_motion_threshold = d.sleep_motion_threshold;
    opt->sleep_steps = d.sleep_steps;
    opt->sleep_quiet_time = d.sleep_quiet_time;

    opt->beta = d.beta;
    opt->cfm = d.cfm;
    opt->omega = d.omega;
    opt->angular_damping = d.angular_damping;
    opt->restitution_velocity_threshold = d.restitution_velocity_threshold;
    opt->max_depenetration_velocity = d.max_depenetration_velocity;
    opt->fuse_joint_velocity_limits = d.fuse_joint_velocity_limits;

    opt->closure_compliance = d.closure_compliance;
    opt->closure_compliance_soft = d.closure_compliance_soft;
    opt->closure_singular_diag = d.closure_singular_diag;
    opt->closure_extra_iterations = d.closure_extra_iterations;
    opt->closure_warmstart = d.closure_warmstart;
    opt->closure_max_recovery_velocity = d.closure_max_recovery_velocity;
    opt->closure_eigenbasis = d.closure_eigenbasis;
    opt->closure_direct_solve = d.closure_direct_solve;
    opt->closure_direct_eps = d.closure_direct_eps;
    opt->closure_direct_refinements = d.closure_direct_refinements;
    opt->closure_direct_response_refinements = d.closure_direct_response_refinements;
    opt->closure_direct_pivot_shift = d.closure_direct_pivot_shift;
    opt->closure_direct_pivot_floor = d.closure_direct_pivot_floor;

    opt->propagation_interval = d.propagation_interval;
    opt->mass_matrix_interval = d.mass_matrix_interval;
    opt->prepare_interval = d.prepare_interval;

    opt->contact_margin = d.contact_margin;
    opt->contact_gap_gate = d.contact_gap_gate;
    opt->contact_speculative_scale = d.contact_speculative_scale;
    opt->contact_hertz = d.contact_hertz;
    opt->contact_damping_ratio = d.contact_damping_ratio;
    opt->contact_surface_normal_velocity = d.contact_surface_normal_velocity;
    opt->scale_saturated_drives = d.scale_saturated_drives;
    opt->convergence_epsilon = d.convergence_epsilon;
    opt->contact_compliance = d.contact_compliance;
    opt->velocity_limit_activation_fraction = d.velocity_limit_activation_fraction;
    opt->mass_matrix_relative_load = d.mass_matrix_relative_load;
    opt->impact_model = static_cast<int32_t>(d.impact_model);
    opt->joint_limit_activation_gap = d.joint_limit_activation_gap;
    opt->joint_limit_activation_speed_scale = d.joint_limit_activation_speed_scale;
    opt->contact_warmstart = d.contact_warmstart;
    opt->contact_warmstart_decay = d.contact_warmstart_decay;
    opt->contact_reduction_policy = static_cast<int32_t>(d.contact_reduction_policy);
    opt->contact_reduction_cell_size = d.contact_reduction_cell_size;
    opt->speculative_contact_gap_max = d.speculative_contact_gap_max;
    opt->friction_model = static_cast<int32_t>(d.friction_model);
    opt->observables = d.observables;
    opt->friction_combine = static_cast<int32_t>(d.friction_combine);
    opt->restitution_combine = static_cast<int32_t>(d.restitution_combine);

    opt->has_constraint_families = d.has_constraint_families;
    opt->constraint_families.articulation = d.constraint_families.articulation;
    opt->constraint_families.free_body = d.constraint_families.free_body;
    opt->constraint_families.propagation = d.constraint_families.propagation;
}

void steel_ref_capacity_init(steel_ref_capacity* cap) {
    if (cap == nullptr) return;
    const Capacity d{};
    cap->max_rows_per_world = d.max_rows_per_world;
    cap->max_contact_pairs_per_world = d.max_contact_pairs_per_world;
    cap->has_constraint_families = d.has_constraint_families;
    cap->families.articulation = d.families.articulation;
    cap->families.free_body = d.families.free_body;
    cap->families.propagation = d.families.propagation;
}

void steel_ref_solver_config_init(steel_ref_solver_config* cfg) {
    if (cfg == nullptr) return;
    steel_ref_options_init(&cfg->options);
    steel_ref_capacity_init(&cfg->capacity);
    cfg->contact_storage = STEEL_REF_STORAGE_COMPATIBLE;
    cfg->contact_response = STEEL_REF_RESPONSE_IMMEDIATE;
    cfg->registry = nullptr;
    cfg->strict_validation = true;
}

// ── Model Construction & Population ────────────────────────────────────────

steel_ref_model* steel_ref_model_create(void) {
    try {
        return new steel_ref_model();
    } catch (...) {
        return nullptr;
    }
}

void steel_ref_model_destroy(steel_ref_model* model) {
    delete model;
}

int32_t steel_ref_model_set_counts_and_csr(
    steel_ref_model* model,
    int32_t world_count,
    int32_t articulation_count,
    int32_t body_count,
    int32_t joint_count,
    int32_t coord_count,
    int32_t dof_count,
    bool is_uniform_world_layout,
    const int32_t* world_art_start,
    const int32_t* world_body_start,
    const int32_t* world_joint_start,
    const int32_t* world_coord_start,
    const int32_t* world_dof_start,
    const int32_t* art_joint_start,
    const int32_t* art_dof_start,
    const int32_t* art_world,
    const int32_t* art_dof_count,
    const int32_t* art_root_is_free,
    const int32_t* joint_q_start,
    const int32_t* joint_qd_start
) {
    if (model == nullptr || world_count < 1 || articulation_count < 0 ||
        body_count < 0 || joint_count < 0 || coord_count < 0 || dof_count < 0) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
    ModelData& m = model->data;
    const size_t nw = static_cast<size_t>(world_count);
    const size_t na = static_cast<size_t>(articulation_count);
    const size_t nb = static_cast<size_t>(body_count);
    const size_t nj = static_cast<size_t>(joint_count);
    const size_t nq = static_cast<size_t>(coord_count);
    const size_t nd = static_cast<size_t>(dof_count);
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNaN = std::numeric_limits<float>::quiet_NaN();

    m.world_count = world_count;
    m.articulation_count = articulation_count;
    m.body_count = body_count;
    m.joint_count = joint_count;
    m.coord_count = coord_count;
    m.dof_count = dof_count;
    m.is_uniform_world_layout = is_uniform_world_layout;

    if (world_art_start != nullptr) m.world_art_start.assign(world_art_start, world_art_start + nw + 1);
    else if (world_count == 1) m.world_art_start = {0, articulation_count};
    else m.world_art_start.assign(nw + 1, 0);

    if (world_body_start != nullptr) m.world_body_start.assign(world_body_start, world_body_start + nw + 1);
    else if (world_count == 1) m.world_body_start = {0, body_count};
    else m.world_body_start.assign(nw + 1, 0);

    if (world_joint_start != nullptr) m.world_joint_start.assign(world_joint_start, world_joint_start + nw + 1);
    else if (world_count == 1) m.world_joint_start = {0, joint_count};
    else m.world_joint_start.assign(nw + 1, 0);

    if (world_coord_start != nullptr) m.world_coord_start.assign(world_coord_start, world_coord_start + nw + 1);
    else if (world_count == 1) m.world_coord_start = {0, coord_count};
    else m.world_coord_start.assign(nw + 1, 0);

    if (world_dof_start != nullptr) m.world_dof_start.assign(world_dof_start, world_dof_start + nw + 1);
    else if (world_count == 1) m.world_dof_start = {0, dof_count};
    else m.world_dof_start.assign(nw + 1, 0);

    if (art_joint_start != nullptr) m.art_joint_start.assign(art_joint_start, art_joint_start + na + 1);
    else m.art_joint_start.assign(na + 1, 0);

    if (art_dof_start != nullptr) m.art_dof_start.assign(art_dof_start, art_dof_start + na + 1);
    else m.art_dof_start.assign(na + 1, 0);

    if (art_world != nullptr && na > 0) m.art_world.assign(art_world, art_world + na);
    else m.art_world.assign(na, 0);

    if (art_dof_count != nullptr && na > 0) m.art_dof_count.assign(art_dof_count, art_dof_count + na);
    else m.art_dof_count.assign(na, 0);

    if (art_root_is_free != nullptr && na > 0) m.art_root_is_free.assign(art_root_is_free, art_root_is_free + na);
    else m.art_root_is_free.assign(na, 0);

    if (joint_q_start != nullptr) m.joint_q_start.assign(joint_q_start, joint_q_start + nj + 1);
    else m.joint_q_start.assign(nj + 1, 0);

    if (joint_qd_start != nullptr) m.joint_qd_start.assign(joint_qd_start, joint_qd_start + nj + 1);
    else m.joint_qd_start.assign(nj + 1, 0);

    // Pre-size per-joint arrays
    m.joint_type.assign(nj, static_cast<int32_t>(JointType::Fixed));
    m.joint_parent.assign(nj, -1);
    m.joint_child.assign(nj, 0);
    m.joint_ancestor.assign(nj, -1);
    m.joint_art.assign(nj, 0);
    m.joint_xp.assign(nj, Transformf::identity());
    m.joint_xc.assign(nj, Transformf::identity());
    m.joint_axis.assign(nj, Vec3f::unit(0));
    m.joint_d6_linear_count.assign(nj, 0);
    m.joint_rest_q.assign(nj, Quatf::identity());
    m.joint_dahl_eps_max.assign(nj, 0.0f);
    m.joint_dahl_tau.assign(nj, 0.0f);

    // Pre-size per-DOF arrays
    m.joint_dof_axis.assign(nd, Vec3f::unit(0));
    m.armature.assign(nd, 0.0f);
    m.target_ke.assign(nd, 0.0f);
    m.target_kd.assign(nd, 0.0f);
    m.passive_stiffness.assign(nd, 0.0f);
    m.passive_damping.assign(nd, 0.0f);
    m.spring_reference.assign(nd, 0.0f);
    m.joint_friction.assign(nd, 0.0f);
    m.joint_friction_load_coeff.assign(nd, 0.0f);
    m.effort_limit.assign(nd, kInf);
    m.clamps_explicit_drive_effort.assign(nd, 0);
    m.limit_lower.assign(nd, -kInf);
    m.limit_upper.assign(nd, kInf);
    m.velocity_limit.assign(nd, kInf);

    // Pre-size per-body arrays
    m.body_mass.assign(nb, 1.0f);
    m.body_gravity_scale.assign(nb, 1.0f);
    m.body_angular_damping.assign(nb, -1.0f);
    m.body_linear_damping.assign(nb, 0.0f);
    m.body_max_depenetration_speed.assign(nb, 0.0f);
    m.body_kinematic.assign(nb, 0);
    m.body_max_linear_speed.assign(nb, 0.0f);
    m.body_max_angular_speed.assign(nb, 0.0f);
    m.body_inertia.assign(nb, Vec3f(1.0f, 1.0f, 1.0f));
    m.body_com.assign(nb, Vec3f::zero());
    m.body_shape.assign(nb, ShapeDesc{});
    m.body_friction.assign(nb, 0.8f);
    m.body_restitution.assign(nb, 0.0f);
    m.body_angular_friction.assign(nb, Vec2f::zero());
    m.body_adhesion.assign(nb, 0.0f);
    m.body_torsion_radius.assign(nb, 0.0f);
    m.body_contact_gap.assign(nb, kNaN);
    m.body_world.assign(nb, 0);
    m.body_compliance_ke.assign(nb, 0.0f);
    m.body_compliance_kd.assign(nb, 0.0f);
    m.authored_body_rotation.assign(nb, Quatf::identity());

    m.closure_world_start.assign(nw + 1, 0);
    m.initial_q.assign(nq, 0.0f);
    m.initial_qd.assign(nd, 0.0f);
    m.initial_target_pos.assign(nd, 0.0f);
    m.initial_target_vel.assign(nd, 0.0f);
    return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_joint(
    steel_ref_model* model,
    int32_t joint_idx,
    int32_t joint_type,
    int32_t parent_body,
    int32_t child_body,
    int32_t ancestor_joint,
    int32_t articulation,
    steel_ref_transform xp,
    steel_ref_transform xc,
    steel_ref_vec3 axis,
    int32_t d6_linear_count,
    steel_ref_quat rest_q,
    float dahl_eps_max,
    float dahl_tau
) {
    if (model == nullptr || joint_idx < 0 || joint_idx >= model->data.joint_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    const size_t j = static_cast<size_t>(joint_idx);
    ModelData& m = model->data;
    m.joint_type[j] = joint_type;
    m.joint_parent[j] = parent_body;
    m.joint_child[j] = child_body;
    m.joint_ancestor[j] = ancestor_joint;
    m.joint_art[j] = articulation;
    m.joint_xp[j] = from_c_transform(xp);
    m.joint_xc[j] = from_c_transform(xc);
    m.joint_axis[j] = from_c_vec3(axis);
    m.joint_d6_linear_count[j] = d6_linear_count;
    m.joint_rest_q[j] = from_c_quat(rest_q);
    m.joint_dahl_eps_max[j] = dahl_eps_max;
    m.joint_dahl_tau[j] = dahl_tau;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_set_dof(
    steel_ref_model* model,
    int32_t dof_idx,
    steel_ref_vec3 axis,
    float armature,
    float target_ke,
    float target_kd,
    float passive_stiffness,
    float passive_damping,
    float spring_reference,
    float joint_friction,
    float joint_friction_load_coeff,
    float effort_limit,
    bool clamps_explicit_drive_effort,
    float limit_lower,
    float limit_upper,
    float velocity_limit
) {
    if (model == nullptr || dof_idx < 0 || dof_idx >= model->data.dof_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    const size_t d = static_cast<size_t>(dof_idx);
    ModelData& m = model->data;
    m.joint_dof_axis[d] = from_c_vec3(axis);
    m.armature[d] = armature;
    m.target_ke[d] = target_ke;
    m.target_kd[d] = target_kd;
    m.passive_stiffness[d] = passive_stiffness;
    m.passive_damping[d] = passive_damping;
    m.spring_reference[d] = spring_reference;
    m.joint_friction[d] = joint_friction;
    m.joint_friction_load_coeff[d] = joint_friction_load_coeff;
    m.effort_limit[d] = effort_limit;
    m.clamps_explicit_drive_effort[d] = clamps_explicit_drive_effort ? 1u : 0u;
    m.limit_lower[d] = limit_lower;
    m.limit_upper[d] = limit_upper;
    m.velocity_limit[d] = velocity_limit;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_set_body(
    steel_ref_model* model,
    int32_t body_idx,
    int32_t world,
    float mass,
    steel_ref_vec3 inertia,
    steel_ref_vec3 com,
    int32_t shape_type,
    steel_ref_vec3 shape_size,
    float friction,
    float restitution
) {
    if (model == nullptr || body_idx < 0 || body_idx >= model->data.body_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    const size_t b = static_cast<size_t>(body_idx);
    ModelData& m = model->data;
    m.body_world[b] = world;
    m.body_mass[b] = mass;
    m.body_inertia[b] = from_c_vec3(inertia);
    m.body_com[b] = from_c_vec3(com);
    m.body_shape[b] = ShapeDesc{static_cast<ShapeType>(shape_type), from_c_vec3(shape_size)};
    m.body_friction[b] = friction;
    m.body_restitution[b] = restitution;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_set_body_extras(
    steel_ref_model* model,
    int32_t body_idx,
    float gravity_scale,
    float angular_damping,
    float linear_damping,
    float max_depenetration_speed,
    bool kinematic,
    float max_linear_speed,
    float max_angular_speed,
    steel_ref_vec2 angular_friction,
    float adhesion,
    float torsion_radius,
    float contact_gap,
    float compliance_ke,
    float compliance_kd
) {
    if (model == nullptr || body_idx < 0 || body_idx >= model->data.body_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    const size_t b = static_cast<size_t>(body_idx);
    ModelData& m = model->data;
    m.body_gravity_scale[b] = gravity_scale;
    m.body_angular_damping[b] = angular_damping;
    m.body_linear_damping[b] = linear_damping;
    m.body_max_depenetration_speed[b] = max_depenetration_speed;
    m.body_kinematic[b] = kinematic ? 1u : 0u;
    m.body_max_linear_speed[b] = max_linear_speed;
    m.body_max_angular_speed[b] = max_angular_speed;
    m.body_angular_friction[b] = from_c_vec2(angular_friction);
    m.body_adhesion[b] = adhesion;
    m.body_torsion_radius[b] = torsion_radius;
    m.body_contact_gap[b] = contact_gap;
    m.body_compliance_ke[b] = compliance_ke;
    m.body_compliance_kd[b] = compliance_kd;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_set_ground(
    steel_ref_model* model,
    bool enabled,
    float friction,
    float restitution,
    steel_ref_vec2 angular_friction,
    float adhesion,
    float torsion_radius,
    float contact_gap
) {
    if (model == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    ModelData& m = model->data;
    m.ground_enabled = enabled;
    m.ground_friction = friction;
    m.ground_restitution = restitution;
    m.ground_angular_friction = from_c_vec2(angular_friction);
    m.ground_adhesion = adhesion;
    m.ground_torsion_radius = torsion_radius;
    m.ground_contact_gap = contact_gap;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_add_static_shape(
    steel_ref_model* model,
    int32_t shape_type,
    steel_ref_vec3 shape_size,
    steel_ref_transform pose,
    float friction,
    float restitution,
    steel_ref_vec2 angular_friction,
    float adhesion,
    float torsion_radius,
    float contact_gap
) {
    if (model == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        ModelData& m = model->data;
        m.static_shapes.push_back(ShapeDesc{static_cast<ShapeType>(shape_type), from_c_vec3(shape_size)});
        m.static_poses.push_back(from_c_transform(pose));
        m.static_friction.push_back(friction);
        m.static_restitution.push_back(restitution);
        m.static_angular_friction.push_back(from_c_vec2(angular_friction));
        m.static_adhesion.push_back(adhesion);
        m.static_torsion_radius.push_back(torsion_radius);
        m.static_contact_gap.push_back(contact_gap);
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_add_closure(
    steel_ref_model* model,
    int32_t world,
    int32_t body_a,
    int32_t body_b,
    steel_ref_vec3 r_a,
    steel_ref_vec3 r_b,
    steel_ref_quat rest_rot,
    int32_t lock_rot,
    bool enabled,
    steel_ref_vec3 hinge_axis_a,
    steel_ref_vec3 hinge_axis_b,
    float armature,
    float damping,
    float fracture,
    int32_t fracture_linear,
    int32_t starts_released
) {
    if (model == nullptr || world < 0 || world >= model->data.world_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        const size_t n_before = m.closure_body_a.size();
        ensure_closure_vector_alignment(m, n_before);

        if (m.closure_world_start.size() < static_cast<size_t>(m.world_count + 1)) {
            m.closure_world_start.assign(static_cast<size_t>(m.world_count + 1), 0);
        }
        const int32_t pos = m.closure_world_start[static_cast<size_t>(world + 1)];
        if (pos < 0 || static_cast<size_t>(pos) > n_before) {
            return STEEL_REF_INVALID_ARGUMENT;
        }
        const ptrdiff_t off = static_cast<ptrdiff_t>(pos);
        const ptrdiff_t off6 = off * 6;

        m.closure_body_a.insert(m.closure_body_a.begin() + off, body_a);
        m.closure_body_b.insert(m.closure_body_b.begin() + off, body_b);
        m.closure_r_a.insert(m.closure_r_a.begin() + off, from_c_vec3(r_a));
        m.closure_r_b.insert(m.closure_r_b.begin() + off, from_c_vec3(r_b));
        m.closure_rest_rot.insert(m.closure_rest_rot.begin() + off, from_c_quat(rest_rot));
        m.closure_lock_rot.insert(m.closure_lock_rot.begin() + off, lock_rot);
        m.closure_enabled.insert(m.closure_enabled.begin() + off, enabled ? 1u : 0u);
        m.closure_hinge_axis_a.insert(m.closure_hinge_axis_a.begin() + off, from_c_vec3(hinge_axis_a));
        m.closure_hinge_axis_b.insert(m.closure_hinge_axis_b.begin() + off, from_c_vec3(hinge_axis_b));
        m.closure_armature.insert(m.closure_armature.begin() + off, armature);
        m.closure_damping.insert(m.closure_damping.begin() + off, damping);
        m.closure_fracture.insert(m.closure_fracture.begin() + off, fracture);
        m.closure_fracture_linear.insert(m.closure_fracture_linear.begin() + off, fracture_linear);
        m.closure_starts_released.insert(m.closure_starts_released.begin() + off, starts_released);
        m.closure_target_linear.insert(m.closure_target_linear.begin() + off, Vec3f::zero());
        m.closure_target_angular.insert(m.closure_target_angular.begin() + off, Vec3f::zero());

        m.closure_is_cable.insert(m.closure_is_cable.begin() + off, 0);
        m.closure_cable_parent_rot.insert(m.closure_cable_parent_rot.begin() + off, Quatf::identity());
        m.closure_cable_child_rot.insert(m.closure_cable_child_rot.begin() + off, Quatf::identity());
        m.closure_cable_rest_q.insert(m.closure_cable_rest_q.begin() + off, Quatf::identity());
        const float zeros6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        m.closure_cable_ke.insert(m.closure_cable_ke.begin() + off6, zeros6, zeros6 + 6);
        m.closure_cable_kd.insert(m.closure_cable_kd.begin() + off6, zeros6, zeros6 + 6);
        m.closure_cable_dahl_eps_max.insert(m.closure_cable_dahl_eps_max.begin() + off, 0.0f);
        m.closure_cable_dahl_tau.insert(m.closure_cable_dahl_tau.begin() + off, 0.0f);

        for (int32_t w = world + 1; w <= m.world_count; ++w) {
            m.closure_world_start[static_cast<size_t>(w)] += 1;
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_add_cable_closure(
    steel_ref_model* model,
    int32_t world,
    int32_t body_a,
    int32_t body_b,
    steel_ref_vec3 r_a,
    steel_ref_vec3 r_b,
    steel_ref_quat parent_rot,
    steel_ref_quat child_rot,
    steel_ref_quat rest_q,
    const float ke_6[6],
    const float kd_6[6],
    float dahl_eps_max,
    float dahl_tau,
    float fracture,
    int32_t fracture_linear,
    bool enabled
) {
    if (model == nullptr || world < 0 || world >= model->data.world_count ||
        ke_6 == nullptr || kd_6 == nullptr) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        const size_t n_before = m.closure_body_a.size();
        ensure_closure_vector_alignment(m, n_before);

        if (m.closure_world_start.size() < static_cast<size_t>(m.world_count + 1)) {
            m.closure_world_start.assign(static_cast<size_t>(m.world_count + 1), 0);
        }
        const int32_t pos = m.closure_world_start[static_cast<size_t>(world + 1)];
        if (pos < 0 || static_cast<size_t>(pos) > n_before) {
            return STEEL_REF_INVALID_ARGUMENT;
        }
        const ptrdiff_t off = static_cast<ptrdiff_t>(pos);
        const ptrdiff_t off6 = off * 6;

        m.closure_body_a.insert(m.closure_body_a.begin() + off, body_a);
        m.closure_body_b.insert(m.closure_body_b.begin() + off, body_b);
        m.closure_r_a.insert(m.closure_r_a.begin() + off, from_c_vec3(r_a));
        m.closure_r_b.insert(m.closure_r_b.begin() + off, from_c_vec3(r_b));
        m.closure_rest_rot.insert(m.closure_rest_rot.begin() + off, from_c_quat(rest_q));
        m.closure_lock_rot.insert(m.closure_lock_rot.begin() + off, 1);
        m.closure_enabled.insert(m.closure_enabled.begin() + off, enabled ? 1u : 0u);
        m.closure_hinge_axis_a.insert(m.closure_hinge_axis_a.begin() + off, Vec3f::zero());
        m.closure_hinge_axis_b.insert(m.closure_hinge_axis_b.begin() + off, Vec3f::zero());
        m.closure_armature.insert(m.closure_armature.begin() + off, 0.0f);
        m.closure_damping.insert(m.closure_damping.begin() + off, 0.0f);
        m.closure_fracture.insert(m.closure_fracture.begin() + off, fracture);
        m.closure_fracture_linear.insert(m.closure_fracture_linear.begin() + off, fracture_linear);
        m.closure_starts_released.insert(m.closure_starts_released.begin() + off, 0);
        m.closure_target_linear.insert(m.closure_target_linear.begin() + off, Vec3f::zero());
        m.closure_target_angular.insert(m.closure_target_angular.begin() + off, Vec3f::zero());

        m.closure_is_cable.insert(m.closure_is_cable.begin() + off, 1);
        m.closure_cable_parent_rot.insert(m.closure_cable_parent_rot.begin() + off, from_c_quat(parent_rot));
        m.closure_cable_child_rot.insert(m.closure_cable_child_rot.begin() + off, from_c_quat(child_rot));
        m.closure_cable_rest_q.insert(m.closure_cable_rest_q.begin() + off, from_c_quat(rest_q));
        m.closure_cable_ke.insert(m.closure_cable_ke.begin() + off6, ke_6, ke_6 + 6);
        m.closure_cable_kd.insert(m.closure_cable_kd.begin() + off6, kd_6, kd_6 + 6);
        m.closure_cable_dahl_eps_max.insert(m.closure_cable_dahl_eps_max.begin() + off, dahl_eps_max);
        m.closure_cable_dahl_tau.insert(m.closure_cable_dahl_tau.begin() + off, dahl_tau);

        for (int32_t w = world + 1; w <= m.world_count; ++w) {
            m.closure_world_start[static_cast<size_t>(w)] += 1;
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_add_mimic(
    steel_ref_model* model,
    int32_t follower_dof,
    int32_t leader_dof,
    int32_t follower_coord,
    int32_t leader_coord,
    float offset,
    float scale,
    bool enabled
) {
    if (model == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        model->data.mimics.push_back(MimicConstraint{
            follower_dof, leader_dof, follower_coord, leader_coord, offset, scale, enabled});
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_exclusions(
    steel_ref_model* model,
    const uint64_t* body_pairs,
    int32_t body_pair_count,
    const uint64_t* static_pairs,
    int32_t static_pair_count,
    bool is_global
) {
    if (model == nullptr || body_pair_count < 0 || static_pair_count < 0 ||
        (body_pair_count > 0 && body_pairs == nullptr) ||
        (static_pair_count > 0 && static_pairs == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        m.collision_excluded.clear();
        m.collision_excluded_static.clear();
        m.collision_excluded_is_global = is_global;
        for (int32_t i = 0; i < body_pair_count; ++i) m.collision_excluded.insert(body_pairs[i]);
        for (int32_t i = 0; i < static_pair_count; ++i) m.collision_excluded_static.insert(static_pairs[i]);
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_contact_shape_map(
    steel_ref_model* model,
    const int32_t* body_of_shape,
    int32_t shape_count,
    bool is_global,
    const int32_t* shape_sources,
    int32_t shape_source_count,
    const int32_t* shape_of_body,
    int32_t body_shape_count,
    const int32_t* shape_of_static,
    int32_t static_shape_count,
    int32_t ground_contact_shape
) {
    if (model == nullptr ||
        shape_count < 0 || (shape_count > 0 && body_of_shape == nullptr) ||
        shape_source_count < 0 || (shape_source_count > 0 && shape_sources == nullptr) ||
        body_shape_count < 0 || (body_shape_count > 0 && shape_of_body == nullptr) ||
        static_shape_count < 0 || (static_shape_count > 0 && shape_of_static == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        if (shape_count > 0) {
            m.contact_body_of_shape.assign(body_of_shape, body_of_shape + shape_count);
        } else {
            m.contact_body_of_shape.clear();
        }
        m.contact_body_of_shape_is_global = is_global;
        if (shape_source_count > 0) {
            m.contact_shape_sources.assign(shape_sources, shape_sources + shape_source_count);
        } else {
            m.contact_shape_sources.clear();
        }
        if (body_shape_count > 0) {
            m.contact_shape_of_body.assign(shape_of_body, shape_of_body + body_shape_count);
        } else {
            m.contact_shape_of_body.clear();
        }
        if (static_shape_count > 0) {
            m.contact_shape_of_static.assign(shape_of_static, shape_of_static + static_shape_count);
        } else {
            m.contact_shape_of_static.clear();
        }
        m.ground_contact_shape = ground_contact_shape;
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_contact_shape_materials(
    steel_ref_model* model,
    const float* shape_gaps,
    int32_t gap_count,
    const steel_ref_vec2* shape_adhesion,
    int32_t adhesion_count,
    const float* shape_torsion_radius,
    int32_t torsion_count,
    const steel_ref_vec2* shape_angular_friction,
    int32_t angular_friction_count
) {
    if (model == nullptr ||
        gap_count < 0 || (gap_count > 0 && shape_gaps == nullptr) ||
        adhesion_count < 0 || (adhesion_count > 0 && shape_adhesion == nullptr) ||
        torsion_count < 0 || (torsion_count > 0 && shape_torsion_radius == nullptr) ||
        angular_friction_count < 0 || (angular_friction_count > 0 && shape_angular_friction == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        if (gap_count > 0) {
            m.contact_shape_gaps.assign(shape_gaps, shape_gaps + gap_count);
        } else {
            m.contact_shape_gaps.clear();
        }
        if (adhesion_count > 0) {
            m.contact_shape_adhesion.resize(static_cast<size_t>(adhesion_count));
            for (int32_t i = 0; i < adhesion_count; ++i) {
                m.contact_shape_adhesion[static_cast<size_t>(i)] = from_c_vec2(shape_adhesion[i]);
            }
        } else {
            m.contact_shape_adhesion.clear();
        }
        if (torsion_count > 0) {
            m.contact_shape_torsion_radius.assign(shape_torsion_radius, shape_torsion_radius + torsion_count);
        } else {
            m.contact_shape_torsion_radius.clear();
        }
        if (angular_friction_count > 0) {
            m.contact_shape_angular_friction.resize(static_cast<size_t>(angular_friction_count));
            for (int32_t i = 0; i < angular_friction_count; ++i) {
                m.contact_shape_angular_friction[static_cast<size_t>(i)] = from_c_vec2(shape_angular_friction[i]);
            }
        } else {
            m.contact_shape_angular_friction.clear();
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_gravity(steel_ref_model* model, steel_ref_vec3 g) {
    if (model == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    model->data.gravity = from_c_vec3(g);
    return STEEL_REF_OK;
}

int32_t steel_ref_model_set_world_gravities(
    steel_ref_model* model,
    const steel_ref_vec3* gravities,
    int32_t count
) {
    if (model == nullptr || count < 0 || (count > 0 && gravities == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        model->data.world_gravities.resize(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            model->data.world_gravities[static_cast<size_t>(i)] = from_c_vec3(gravities[i]);
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_art_gravities(
    steel_ref_model* model,
    const steel_ref_vec3* gravities,
    int32_t count
) {
    if (model == nullptr || count < 0 || (count > 0 && gravities == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        model->data.art_gravities.resize(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            model->data.art_gravities[static_cast<size_t>(i)] = from_c_vec3(gravities[i]);
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_non_colliding_patch_radii(
    steel_ref_model* model,
    const float* radii,
    int32_t count
) {
    if (model == nullptr || count < 0 || (count > 0 && radii == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        if (count > 0) {
            model->data.non_colliding_patch_radii.assign(radii, radii + count);
        } else {
            model->data.non_colliding_patch_radii.clear();
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_initial_state(
    steel_ref_model* model,
    const float* q,
    int32_t coord_count,
    const float* qd,
    const float* target_pos,
    const float* target_vel,
    int32_t dof_count
) {
    if (model == nullptr || coord_count < 0 || dof_count < 0 ||
        (coord_count > 0 && q == nullptr) ||
        (dof_count > 0 && (qd == nullptr || target_pos == nullptr || target_vel == nullptr))) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        if (coord_count > 0) m.initial_q.assign(q, q + coord_count);
        else m.initial_q.clear();
        if (dof_count > 0) {
            m.initial_qd.assign(qd, qd + dof_count);
            m.initial_target_pos.assign(target_pos, target_pos + dof_count);
            m.initial_target_vel.assign(target_vel, target_vel + dof_count);
        } else {
            m.initial_qd.clear();
            m.initial_target_pos.clear();
            m.initial_target_vel.clear();
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_authored_body_rotations(
    steel_ref_model* model,
    const float* rotations_xyzw,
    int32_t body_count
) {
    if (model == nullptr || body_count < 0 || body_count != model->data.body_count ||
        (body_count > 0 && rotations_xyzw == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        std::vector<Quatf> normalized(static_cast<size_t>(body_count));
        for (int32_t b = 0; b < body_count; ++b) {
            const float x = rotations_xyzw[b * 4 + 0];
            const float y = rotations_xyzw[b * 4 + 1];
            const float z = rotations_xyzw[b * 4 + 2];
            const float w = rotations_xyzw[b * 4 + 3];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(w)) {
                return STEEL_REF_INVALID_ARGUMENT;
            }
            const float n2 = x * x + y * y + z * z + w * w;
            if (!(n2 > 1.0e-12f)) {
                return STEEL_REF_INVALID_ARGUMENT;
            }
            normalized[static_cast<size_t>(b)] = Quatf(x, y, z, w).normalized();
        }
        model->data.authored_body_rotation = std::move(normalized);
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_authored_damping(
    steel_ref_model* model,
    float linear_damping,
    float angular_damping
) {
    if (model == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    model->data.authored_linear_damping = linear_damping;
    model->data.authored_angular_damping = angular_damping;
    return STEEL_REF_OK;
}

int32_t steel_ref_model_add_kinematic_rotation(
    steel_ref_model* model,
    int32_t scene_body,
    steel_ref_transform initial_pose,
    steel_ref_vec3 angular_velocity,
    const int32_t* shape_indices,
    int32_t shape_index_count
) {
    if (model == nullptr || shape_index_count < 0 ||
        (shape_index_count > 0 && shape_indices == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        constexpr int32_t kMaxShapeIndex = 1000000;
        int32_t max_shape = static_cast<int32_t>(m.kinematic_rotation_of_shape.size()) - 1;
        for (int32_t i = 0; i < shape_index_count; ++i) {
            const int32_t s = shape_indices[i];
            if (s < 0 || s > kMaxShapeIndex) {
                return STEEL_REF_INVALID_ARGUMENT;
            }
            if (!m.contact_body_of_shape.empty() &&
                static_cast<size_t>(s) >= m.contact_body_of_shape.size()) {
                return STEEL_REF_INVALID_ARGUMENT;
            }
            if (s > max_shape) max_shape = s;
        }
        const int32_t kr_idx = static_cast<int32_t>(m.kinematic_rotations.size());
        m.kinematic_rotations.push_back(KinematicRotation{
            scene_body, from_c_transform(initial_pose), from_c_vec3(angular_velocity)});
        if (shape_index_count > 0 && max_shape >= 0 &&
            static_cast<size_t>(max_shape + 1) > m.kinematic_rotation_of_shape.size()) {
            m.kinematic_rotation_of_shape.resize(static_cast<size_t>(max_shape + 1), -1);
        }
        for (int32_t i = 0; i < shape_index_count; ++i) {
            m.kinematic_rotation_of_shape[static_cast<size_t>(shape_indices[i])] = kr_idx;
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_contact_patch_leaves(
    steel_ref_model* model,
    const steel_ref_contact_patch_leaf* leaves,
    int32_t count
) {
    if (model == nullptr || count < 0 || (count > 0 && leaves == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData& m = model->data;
        m.contact_patch_leaves.resize(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            ContactPatchLeaf& dst = m.contact_patch_leaves[static_cast<size_t>(i)];
            dst.center = from_c_vec3(leaves[i].center);
            dst.radius = leaves[i].radius;
            dst.dynamic_friction = leaves[i].dynamic_friction;
            dst.is_sphere = leaves[i].is_sphere;
            dst.is_infinite_plane = leaves[i].is_infinite_plane;
            dst.surface_margin = leaves[i].surface_margin;
            dst.box_half_extents = from_c_vec3(leaves[i].box_half_extents);
            dst.box_rotation = from_c_quat(leaves[i].box_rotation);
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_model_set_reduction_groups(
    steel_ref_model* model,
    const uint32_t* groups,
    int32_t count
) {
    if (model == nullptr || count < 0 || (count > 0 && groups == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        if (count > 0) model->data.contact_reduction_groups.assign(groups, groups + count);
        else model->data.contact_reduction_groups.clear();
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

// ── Solver Lifecycle ───────────────────────────────────────────────────────

steel_ref_solver* steel_ref_solver_create(
    const steel_ref_model* model,
    const steel_ref_solver_config* config,
    steel_ref_error* err
) {
    clear_c_error(err);
    if (model == nullptr) {
        write_c_error(err, Status::InvalidArgument, "model pointer is null");
        return nullptr;
    }
    try {
        steel_ref_solver_config defaults{};
        steel_ref_solver_config_init(&defaults);
        const steel_ref_solver_config& cfg = (config != nullptr) ? *config : defaults;
        Registry* base_reg = cfg.registry != nullptr ? &cfg.registry->reg : nullptr;
        auto impl = std::make_unique<RefSolver>(
            model->data,
            from_c_options(&cfg.options),
            from_c_capacity(&cfg.capacity),
            static_cast<ContactStorageMode>(cfg.contact_storage),
            static_cast<ContactResponse>(cfg.contact_response),
            base_reg,
            cfg.strict_validation);
        if (!impl->is_valid()) {
            write_c_error(err, impl->init_status(), impl->init_error());
            return nullptr;
        }
        auto handle = std::make_unique<steel_ref_solver>();
        handle->impl = std::move(impl);
        return handle.release();
    } catch (const std::bad_alloc&) {
        write_c_error(err, Status::CapacityExceeded, "out of memory creating solver");
        return nullptr;
    } catch (...) {
        write_c_error(err, Status::InternalError, "internal error creating solver");
        return nullptr;
    }
}

void steel_ref_solver_destroy(steel_ref_solver* solver) {
    delete solver;
}

int32_t steel_ref_solver_set_options(steel_ref_solver* solver, const steel_ref_options* opt) {
    if (solver == nullptr || opt == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_options(from_c_options(opt)));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

void steel_ref_solver_set_registry(steel_ref_solver* solver, steel_ref_registry* registry) {
    if (solver == nullptr) return;
    Registry* base_reg = registry != nullptr ? &registry->reg : nullptr;
    solver->impl->set_registry(base_reg);
}

// ── Stepping ───────────────────────────────────────────────────────────────

int32_t steel_ref_step(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt,
    bool checked,
    steel_ref_error* err
) {
    clear_c_error(err);
    if (solver == nullptr || state == nullptr) {
        write_c_error(err, Status::InvalidArgument, "solver or state is null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ActiveCSolverScope scope(solver);
        StateView sv = from_c_state(state);
        std::string msg;
        const Status st = solver->impl->step(sv, dt, checked, &msg);
        if (st != Status::Ok) write_c_error(err, st, msg);
        return static_cast<int32_t>(st);
    } catch (const std::bad_alloc&) {
        write_c_error(err, Status::CapacityExceeded, "out of memory during step");
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        write_c_error(err, Status::InternalError, "internal error during step");
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_step_with_contacts_checked(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const steel_ref_contact_stream* contacts,
    float dt,
    bool checked,
    steel_ref_error* err
) {
    clear_c_error(err);
    if (solver == nullptr || state == nullptr || contacts == nullptr) {
        write_c_error(err, Status::InvalidArgument, "solver, state, or contacts is null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ActiveCSolverScope scope(solver);
        StateView sv = from_c_state(state);
        const ContactStreamView csv = from_c_stream(contacts);
        std::string msg;
        const Status st = solver->impl->step_with_contacts(sv, csv, dt, &msg, checked);
        if (st != Status::Ok) write_c_error(err, st, msg);
        return static_cast<int32_t>(st);
    } catch (const std::bad_alloc&) {
        write_c_error(err, Status::CapacityExceeded, "out of memory during step_with_contacts");
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        write_c_error(err, Status::InternalError, "internal error during step_with_contacts");
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_step_with_contacts(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const steel_ref_contact_stream* contacts,
    float dt,
    steel_ref_error* err
) {
    return steel_ref_step_with_contacts_checked(solver, state, contacts, dt, true, err);
}

// ── Queries ────────────────────────────────────────────────────────────────

int32_t steel_ref_get_world_body_states(
    steel_ref_solver* solver,
    const steel_ref_state_view* state,
    steel_ref_body_state* out_states,
    int32_t max_bodies
) {
    if (solver == nullptr || state == nullptr) return 0;
    try {
        const std::vector<BodyState> states = solver->impl->world_body_states(from_c_state(state));
        const int32_t n = static_cast<int32_t>(states.size());
        if (out_states != nullptr && max_bodies > 0) {
            const int32_t copy_n = std::min(n, max_bodies);
            for (int32_t i = 0; i < copy_n; ++i) {
                out_states[i] = to_c_body_state(states[static_cast<size_t>(i)]);
            }
        }
        return n;
    } catch (...) {
        return 0;
    }
}

const steel_ref_contact_force* steel_ref_get_contact_forces(
    const steel_ref_solver* solver,
    int32_t* out_count
) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->contact_forces();
        solver->c_contact_forces.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_contact_forces[i] = to_c_contact_force(v[i]);
        }
        if (out_count != nullptr) *out_count = static_cast<int32_t>(solver->c_contact_forces.size());
        return solver->c_contact_forces.empty() ? nullptr : solver->c_contact_forces.data();
    } catch (...) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
}

const steel_ref_spatial_force* steel_ref_get_body_parent_forces(
    const steel_ref_solver* solver,
    int32_t* out_count
) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->body_parent_forces();
        solver->c_body_parent_forces.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_body_parent_forces[i] = to_c_spatial_force(v[i]);
        }
        if (out_count != nullptr) *out_count = static_cast<int32_t>(solver->c_body_parent_forces.size());
        return solver->c_body_parent_forces.empty() ? nullptr : solver->c_body_parent_forces.data();
    } catch (...) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
}

int32_t steel_ref_get_body_awake(
    const steel_ref_solver* solver,
    uint8_t* out_awake,
    int32_t max_bodies
) {
    if (solver == nullptr) return 0;
    const std::vector<uint8_t> awake = solver->impl->body_awake();
    const int32_t n = static_cast<int32_t>(awake.size());
    if (out_awake != nullptr && max_bodies > 0) {
        const int32_t copy_n = std::min(n, max_bodies);
        if (copy_n > 0) std::memcpy(out_awake, awake.data(), static_cast<size_t>(copy_n));
    }
    return n;
}

void steel_ref_get_timings(
    const steel_ref_solver* solver,
    steel_ref_stage_timings* out_timings
) {
    if (solver == nullptr || out_timings == nullptr) return;
    const StageTimings& t = solver->impl->workspace().last_timings;
    out_timings->forward_inverse_dynamics = t.forward_inverse_dynamics;
    out_timings->mass_matrix = t.mass_matrix;
    out_timings->factorization = t.factorization;
    out_timings->contact_production = t.contact_production;
    out_timings->contact_row_assembly = t.contact_row_assembly;
    out_timings->response_solve = t.response_solve;
    out_timings->warm_start = t.warm_start;
    out_timings->position_pgs = t.position_pgs;
    out_timings->warm_persistence = t.warm_persistence;
    out_timings->velocity_pgs = t.velocity_pgs;
    out_timings->integration = t.integration;
    out_timings->total = t.total;
}

int32_t steel_ref_get_row_capacity_usage(
    const steel_ref_solver* solver,
    steel_ref_row_capacity_usage* out_usage,
    int32_t max_worlds
) {
    if (solver == nullptr) return 0;
    const auto& usage = solver->impl->workspace().row_capacity_usage;
    const int32_t n = static_cast<int32_t>(usage.size());
    if (out_usage != nullptr && max_worlds > 0) {
        const int32_t copy_n = std::min(n, max_worlds);
        for (int32_t i = 0; i < copy_n; ++i) {
            out_usage[i].capacity = usage[static_cast<size_t>(i)].capacity;
            out_usage[i].demanded = usage[static_cast<size_t>(i)].demanded;
            out_usage[i].emitted = usage[static_cast<size_t>(i)].emitted;
        }
    }
    return n;
}

const uint8_t* steel_ref_get_constraint_overflow(
    const steel_ref_solver* solver,
    int32_t* out_count
) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().constraint_overflow;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const uint8_t* steel_ref_get_external_pair_overflow(
    const steel_ref_solver* solver,
    int32_t* out_count
) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().external_pair_overflow;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

int32_t steel_ref_broken_closure_count(const steel_ref_solver* solver) {
    return solver != nullptr ? solver->impl->broken_closure_count() : 0;
}

int32_t steel_ref_check_constraint_capacity(const steel_ref_solver* solver) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    return static_cast<int32_t>(solver->impl->check_constraint_capacity());
}

int32_t steel_ref_get_step_counter(const steel_ref_solver* solver) {
    return solver != nullptr ? solver->impl->workspace().step_counter : 0;
}

bool steel_ref_grasp_is_active(const steel_ref_solver* solver, int32_t closure_idx) {
    if (solver == nullptr || closure_idx < 0) return false;
    const auto& broken = solver->impl->workspace().closure_broken;
    const auto& m = solver->impl->model();
    const size_t ci = static_cast<size_t>(closure_idx);
    if (ci >= broken.size()) return false;
    return broken[ci] == 0 && m.closure_is_initially_enabled(closure_idx);
}

int32_t steel_ref_get_body_mass_properties(
    const steel_ref_solver* solver,
    int32_t body,
    float* out_mass,
    steel_ref_vec3* out_com,
    steel_ref_vec3* out_inertia,
    steel_ref_quat* out_authored_rotation
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    const ModelData& m = solver->impl->model();
    if (body < 0 || body >= m.body_count) return STEEL_REF_INVALID_ARGUMENT;
    const size_t bi = static_cast<size_t>(body);
    if (out_mass != nullptr) *out_mass = m.body_mass[bi];
    if (out_com != nullptr) *out_com = to_c_vec3(m.body_com[bi]);
    if (out_inertia != nullptr) *out_inertia = to_c_vec3(m.body_inertia[bi]);
    if (out_authored_rotation != nullptr) {
        *out_authored_rotation = bi < m.authored_body_rotation.size()
            ? to_c_quat(m.authored_body_rotation[bi])
            : steel_ref_quat{0.0f, 0.0f, 0.0f, 1.0f};
    }
    return STEEL_REF_OK;
}

int32_t steel_ref_get_joint_frames(
    const steel_ref_solver* solver,
    steel_ref_transform* joint_xp_out,
    steel_ref_transform* joint_xc_out,
    int32_t joint_count
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    const ModelData& m = solver->impl->model();
    if (joint_count != m.joint_count) return STEEL_REF_INVALID_ARGUMENT;
    if (joint_count > 0 && joint_xp_out == nullptr && joint_xc_out == nullptr) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    for (int32_t j = 0; j < joint_count; ++j) {
        const size_t ji = static_cast<size_t>(j);
        if (joint_xp_out != nullptr) joint_xp_out[j] = to_c_transform(m.joint_xp[ji]);
        if (joint_xc_out != nullptr) joint_xc_out[j] = to_c_transform(m.joint_xc[ji]);
    }
    return STEEL_REF_OK;
}

void steel_ref_get_active_masks(
    const steel_ref_solver* solver,
    uint8_t* out_art_active,
    int32_t max_arts,
    uint8_t* out_body_active,
    int32_t max_bodies
) {
    if (solver == nullptr) return;
    const auto& ws = solver->impl->workspace();
    if (out_art_active != nullptr && max_arts > 0) {
        const int32_t na = std::min(static_cast<int32_t>(ws.art_active.size()), max_arts);
        if (na > 0) std::memcpy(out_art_active, ws.art_active.data(), static_cast<size_t>(na));
    }
    if (out_body_active != nullptr && max_bodies > 0) {
        const int32_t nb = std::min(static_cast<int32_t>(ws.body_active.size()), max_bodies);
        if (nb > 0) std::memcpy(out_body_active, ws.body_active.data(), static_cast<size_t>(nb));
    }
}

// ── Runtime Mutations & Interaction ────────────────────────────────────────

void steel_ref_reset_history(steel_ref_solver* solver) {
    if (solver == nullptr) return;
    solver->impl->reset_history();
}

int32_t steel_ref_reset_history_masked(
    steel_ref_solver* solver,
    const uint8_t* mask,
    int32_t count
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->reset_history_masked(mask, count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

void steel_ref_invalidate_mass_matrix(steel_ref_solver* solver) {
    if (solver == nullptr) return;
    solver->impl->invalidate_mass_matrix();
}

void steel_ref_invalidate_mass_matrix_worlds(
    steel_ref_solver* solver,
    const int32_t* worlds,
    int32_t count
) {
    if (solver == nullptr || worlds == nullptr || count <= 0) return;
    try {
        std::vector<int32_t> vec(worlds, worlds + count);
        solver->impl->invalidate_mass_matrix_worlds(vec);
    } catch (...) {
    }
}

void steel_ref_set_gravity(steel_ref_solver* solver, steel_ref_vec3 g) {
    if (solver == nullptr) return;
    try {
        solver->impl->set_uniform_gravity(from_c_vec3(g));
    } catch (...) {
    }
}

int32_t steel_ref_set_world_gravity(
    steel_ref_solver* solver,
    const steel_ref_vec3* vectors,
    int32_t count
) {
    if (solver == nullptr || vectors == nullptr || count <= 0) return STEEL_REF_INVALID_ARGUMENT;
    try {
        std::vector<Vec3f> v(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) v[static_cast<size_t>(i)] = from_c_vec3(vectors[i]);
        return static_cast<int32_t>(solver->impl->set_world_gravity(v.data(), count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_art_activity(
    steel_ref_solver* solver,
    const uint8_t* active,
    int32_t count
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_articulation_activity(active, count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_art_active(steel_ref_solver* solver, int32_t art, bool active) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_articulation_active(art, active));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_body_active(steel_ref_solver* solver, int32_t body, bool active) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_body_active(body, active));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_world_active(
    steel_ref_solver* solver,
    const uint8_t* active,
    int32_t world_count
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_world_active(active, world_count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_update_link_frames(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    const steel_ref_transform* parent,
    const steel_ref_transform* child
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        Transformf p_val, c_val;
        if (parent != nullptr) p_val = from_c_transform(*parent);
        if (child != nullptr) c_val = from_c_transform(*child);
        return static_cast<int32_t>(solver->impl->update_link_frames(
            bodies, count, parent != nullptr ? &p_val : nullptr, child != nullptr ? &c_val : nullptr));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_update_shape_material(
    steel_ref_solver* solver,
    int32_t body,
    int32_t slot,
    int32_t world,
    const float* friction,
    const float* restitution
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->update_shape_material(body, slot, world, friction, restitution));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_update_joint_dofs(
    steel_ref_solver* solver,
    const int32_t* dofs,
    int32_t count,
    const float* armature,
    const float* ke,
    const float* kd,
    const float* effort,
    const float* friction
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(
            solver->impl->update_joint_dofs(dofs, count, armature, ke, kd, effort, friction));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_body_inertia(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    float mass,
    steel_ref_vec3 principal_inertia
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(
            solver->impl->set_body_inertia(bodies, count, mass, from_c_vec3(principal_inertia)));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_body_mass_properties(
    steel_ref_solver* solver,
    int32_t world,
    int32_t body,
    const float* mass,
    const steel_ref_vec3* com,
    const float* inertia_3x3_row_major
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        Vec3f com_val;
        Mat3f inertia_val;
        if (com != nullptr) com_val = from_c_vec3(*com);
        if (inertia_3x3_row_major != nullptr) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inertia_val.m[r][c] = inertia_3x3_row_major[r * 3 + c];
                }
            }
        }
        return static_cast<int32_t>(solver->impl->set_body_mass_properties(
            world, body, mass,
            com != nullptr ? &com_val : nullptr,
            inertia_3x3_row_major != nullptr ? &inertia_val : nullptr));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_body_mass_properties_batch(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    const float* mass,
    const steel_ref_vec3* com,
    const float* inertia_3x3_row_major
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        const Vec3f com_val = com != nullptr ? from_c_vec3(*com) : Vec3f::zero();
        Mat3f inertia_val = Mat3f::zero();
        if (inertia_3x3_row_major != nullptr) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inertia_val.m[r][c] = inertia_3x3_row_major[r * 3 + c];
                }
            }
        }
        return static_cast<int32_t>(solver->impl->set_body_mass_properties_batch(
            bodies, count, mass,
            com != nullptr ? &com_val : nullptr,
            inertia_3x3_row_major != nullptr ? &inertia_val : nullptr));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_set_grasp(
    steel_ref_solver* solver,
    int32_t closure_idx,
    int32_t parent_body,
    int32_t child_body,
    steel_ref_vec3 r_a,
    steel_ref_vec3 r_b,
    steel_ref_quat rest_rot
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        return static_cast<int32_t>(solver->impl->set_grasp(
            closure_idx, parent_body, child_body,
            from_c_vec3(r_a), from_c_vec3(r_b), from_c_quat(rest_rot)));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_update_grasp(
    steel_ref_solver* solver,
    int32_t closure_idx,
    steel_ref_vec3 r_a,
    steel_ref_quat rest_rot
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    return static_cast<int32_t>(
        solver->impl->update_grasp(closure_idx, from_c_vec3(r_a), from_c_quat(rest_rot)));
}

int32_t steel_ref_set_grasp_target_velocity(
    steel_ref_solver* solver,
    int32_t closure_idx,
    steel_ref_vec3 lin,
    steel_ref_vec3 ang
) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    return static_cast<int32_t>(
        solver->impl->set_grasp_target_velocity(closure_idx, from_c_vec3(lin), from_c_vec3(ang)));
}

int32_t steel_ref_release_grasp(steel_ref_solver* solver, int32_t closure_idx) {
    if (solver == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    return static_cast<int32_t>(solver->impl->release_grasp(closure_idx));
}

void steel_ref_wake_bodies(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    uint32_t hold_steps
) {
    if (solver == nullptr) return;
    solver->impl->wake_bodies(bodies, count, hold_steps);
}

void steel_ref_wake_worlds(
    steel_ref_solver* solver,
    const uint8_t* world_mask,
    uint32_t hold_steps
) {
    if (solver == nullptr) return;
    solver->impl->wake_worlds(world_mask, hold_steps);
}

void steel_ref_apply_point_spring(
    steel_ref_solver* solver,
    int32_t body,
    steel_ref_vec3 local_anchor,
    steel_ref_vec3 world_target,
    float stiffness,
    float damping,
    const steel_ref_state_view* state,
    float* applied_tau
) {
    if (solver == nullptr || state == nullptr || applied_tau == nullptr) return;
    solver->impl->apply_point_spring(
        body, from_c_vec3(local_anchor), from_c_vec3(world_target),
        stiffness, damping, from_c_state(state), applied_tau);
}

// ── Snapshot / Restore / Branch ────────────────────────────────────────────

steel_ref_snapshot* steel_ref_snapshot_capture(
    const steel_ref_solver* solver,
    const steel_ref_state_view* state,
    const int32_t* worlds,
    int32_t count
) {
    if (solver == nullptr || state == nullptr) return nullptr;
    try {
        auto snap = std::make_unique<steel_ref_snapshot>();
        snap->data = solver->impl->snapshot(from_c_state(state), worlds, count);
        if (snap->data.world_ids.empty()) return nullptr;
        return snap.release();
    } catch (...) {
        return nullptr;
    }
}

void steel_ref_snapshot_destroy(steel_ref_snapshot* snap) {
    delete snap;
}

int32_t steel_ref_snapshot_restore(
    steel_ref_solver* solver,
    const steel_ref_snapshot* snap,
    steel_ref_state_view* state,
    const int32_t* target_worlds,
    int32_t count
) {
    if (solver == nullptr || snap == nullptr || state == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        StateView sv = from_c_state(state);
        return static_cast<int32_t>(solver->impl->restore(snap->data, sv, target_worlds, count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_branch(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    int32_t source_world,
    const int32_t* targets,
    int32_t count
) {
    if (solver == nullptr || state == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    try {
        StateView sv = from_c_state(state);
        return static_cast<int32_t>(solver->impl->branch(sv, source_world, targets, count));
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

// ── Contact Reduction ──────────────────────────────────────────────────────

int32_t steel_ref_reduce_contact_indices(
    int32_t policy,
    const steel_ref_reducible_contact* contacts,
    int32_t count,
    float cell_size,
    const steel_ref_vec3* body_positions,
    int32_t body_count,
    float activation_gap,
    int32_t* out_indices,
    int32_t max_indices
) {
    if (contacts == nullptr || count <= 0) return 0;
    try {
    std::vector<ReducibleContact> native_contacts(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const steel_ref_reducible_contact& src = contacts[i];
        ReducibleContact& dst = native_contacts[static_cast<size_t>(i)];
        dst.index = src.index;
        dst.world = src.world;
        dst.body_a = src.body_a;
        dst.body_b = src.body_b;
        dst.shape_a = src.shape_a;
        dst.shape_b = src.shape_b;
        dst.reduction_group_a = src.reduction_group_a;
        dst.reduction_group_b = src.reduction_group_b;
        dst.point_a = from_c_vec3(src.point_a);
        dst.point_b = from_c_vec3(src.point_b);
        dst.normal = from_c_vec3(src.normal);
        dst.gap = src.gap;
    }

    std::vector<Vec3f> native_positions;
    if (body_positions != nullptr && body_count > 0) {
        native_positions.resize(static_cast<size_t>(body_count));
        for (int32_t i = 0; i < body_count; ++i) {
            native_positions[static_cast<size_t>(i)] = from_c_vec3(body_positions[i]);
        }
    }

    const Vec3f* pos_ptr = native_positions.empty() ? nullptr : native_positions.data();
    const auto pol = static_cast<ContactReductionPolicy>(policy);
    const std::vector<int32_t> kept = std::isnan(activation_gap)
        ? reduce_contact_indices(pol, native_contacts.data(), count, cell_size, pos_ptr, body_count)
        : reduce_contact_indices(pol, native_contacts.data(), count, cell_size, pos_ptr, body_count, activation_gap);

    const int32_t total = static_cast<int32_t>(kept.size());
    if (out_indices != nullptr && max_indices > 0) {
        const int32_t n = std::min(total, max_indices);
        for (int32_t i = 0; i < n; ++i) {
            out_indices[i] = kept[static_cast<size_t>(i)];
        }
    }
    return total;
    } catch (...) {
        return 0;
    }
}

}  // extern "C"
