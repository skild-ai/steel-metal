/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#ifndef STEEL_REF_H
#define STEEL_REF_H

#include "steel_ref_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Opaque Handles ─────────────────────────────────────────────────────── */

typedef struct steel_ref_model steel_ref_model;
typedef struct steel_ref_solver steel_ref_solver;
typedef struct steel_ref_snapshot steel_ref_snapshot;

/* ── Enums (ABI-aligned with steel_ref C++ & Swift SteelModel) ──────────── */

typedef enum steel_ref_joint_type {
    STEEL_REF_JOINT_PRISMATIC = 0,
    STEEL_REF_JOINT_REVOLUTE = 1,
    STEEL_REF_JOINT_FIXED = 2,
    STEEL_REF_JOINT_FREE = 3,
    STEEL_REF_JOINT_BALL = 4,
    STEEL_REF_JOINT_D6 = 5,
    STEEL_REF_JOINT_CABLE = 6
} steel_ref_joint_type;

typedef enum steel_ref_shape_type {
    STEEL_REF_SHAPE_NONE = 0,
    STEEL_REF_SHAPE_SPHERE = 1,
    STEEL_REF_SHAPE_BOX = 2,
    STEEL_REF_SHAPE_CAPSULE = 3,
    STEEL_REF_SHAPE_CONVEX_HULL = 5,
    STEEL_REF_SHAPE_CYLINDER = 6,
    STEEL_REF_SHAPE_CONE = 7,
    STEEL_REF_SHAPE_ELLIPSOID = 8,
    STEEL_REF_SHAPE_PLANE = 9
} steel_ref_shape_type;

typedef enum steel_ref_friction_model {
    STEEL_REF_FRICTION_PATCH = 1,
    STEEL_REF_FRICTION_POINT = 2,
    STEEL_REF_FRICTION_BISECTION = 3,
    STEEL_REF_FRICTION_BISECTION_DESAXCE = 4,
    STEEL_REF_FRICTION_COULOMB_NEWTON = 5
} steel_ref_friction_model;

typedef enum steel_ref_impact_model {
    STEEL_REF_IMPACT_ANALYTIC_TARGETS = 0,
    STEEL_REF_IMPACT_STEEL_BIAS = 1
} steel_ref_impact_model;

typedef enum steel_ref_contact_reduction_policy {
    STEEL_REF_REDUCTION_ALL_WITNESSES = 0,
    STEEL_REF_REDUCTION_SUPPORT_POLYGON = 1,
    STEEL_REF_REDUCTION_SPATIAL_EXTREMES = 2
} steel_ref_contact_reduction_policy;

typedef enum steel_ref_contact_response {
    STEEL_REF_RESPONSE_IMMEDIATE = 0,
    STEEL_REF_RESPONSE_PROPAGATION = 1
} steel_ref_contact_response;

typedef enum steel_ref_contact_storage {
    STEEL_REF_STORAGE_COMPATIBLE = 0,
    STEEL_REF_STORAGE_EXTERNAL_ONLY = 1
} steel_ref_contact_storage;

typedef enum steel_ref_observable_mask {
    STEEL_REF_OBSERVE_NONE = 0,
    STEEL_REF_OBSERVE_CONTACT_FORCE = 1,
    STEEL_REF_OBSERVE_BODY_PARENT_FORCE = 2
} steel_ref_observable_mask;

/* ── POD Data Types ─────────────────────────────────────────────────────── */

typedef struct steel_ref_spatial_force {
    steel_ref_vec3 force;
    steel_ref_vec3 torque;
} steel_ref_spatial_force;

typedef struct steel_ref_body_state {
    steel_ref_transform pose;
    steel_ref_vec3 linear_velocity;
    steel_ref_vec3 angular_velocity;
} steel_ref_body_state;

typedef struct steel_ref_contact_force {
    int32_t world;
    int32_t body_a;
    int32_t body_b;
    int32_t shape_a;
    int32_t shape_b;
    uint32_t feature;
    steel_ref_vec3 point;
    steel_ref_vec3 normal;
    steel_ref_spatial_force wrench;
} steel_ref_contact_force;

typedef struct steel_ref_contact_patch_leaf {
    steel_ref_vec3 center;
    float radius;
    float dynamic_friction;
    bool is_sphere;
    bool is_infinite_plane;
    float surface_margin;
    steel_ref_vec3 box_half_extents;
    steel_ref_quat box_rotation;
} steel_ref_contact_patch_leaf;

typedef struct steel_ref_state_view {
    double* time;
    float* q;
    float* qd;
    const float* target_pos;
    const float* target_vel;
    const float* applied_tau;
    const float* body_wrenches;
    int32_t coord_count;
    int32_t dof_count;
    int32_t body_count;
} steel_ref_state_view;

typedef struct steel_ref_constraint_family_limits {
    int32_t articulation;
    int32_t free_body;
    int32_t propagation;
} steel_ref_constraint_family_limits;

typedef struct steel_ref_capacity {
    int32_t max_rows_per_world;
    int32_t max_contact_pairs_per_world;
    bool has_constraint_families;
    steel_ref_constraint_family_limits families;
} steel_ref_capacity;

typedef struct steel_ref_options {
    int32_t iterations;
    int32_t velocity_iterations;
    bool nesterov_momentum;
    bool pinch_blocks;
    int32_t impact_completion_iterations;

    bool sleep_enabled;
    bool sleep_requires_physical_support;
    float sleep_linear_speed;
    float sleep_angular_speed;
    float sleep_motion_threshold;
    int32_t sleep_steps;
    float sleep_quiet_time;

    float beta;
    float cfm;
    float omega;
    float angular_damping;
    float restitution_velocity_threshold;
    float max_depenetration_velocity;
    bool fuse_joint_velocity_limits;

    float closure_compliance;
    float closure_compliance_soft;
    float closure_singular_diag;
    int32_t closure_extra_iterations;
    bool closure_warmstart;
    float closure_max_recovery_velocity;
    bool closure_eigenbasis;
    bool closure_direct_solve;
    float closure_direct_eps;
    int32_t closure_direct_refinements;
    int32_t closure_direct_response_refinements;
    float closure_direct_pivot_shift;
    float closure_direct_pivot_floor;

    int32_t propagation_interval;
    int32_t mass_matrix_interval;
    int32_t prepare_interval;

    float contact_margin;
    float contact_gap_gate;
    float contact_speculative_scale;
    float contact_hertz;
    float contact_damping_ratio;
    bool contact_surface_normal_velocity;
    bool scale_saturated_drives;
    float convergence_epsilon;
    bool contact_compliance;
    float velocity_limit_activation_fraction;
    float mass_matrix_relative_load;
    int32_t impact_model;
    float joint_limit_activation_gap;
    float joint_limit_activation_speed_scale;
    bool contact_warmstart;
    float contact_warmstart_decay;
    int32_t contact_reduction_policy;
    float contact_reduction_cell_size;
    float speculative_contact_gap_max;
    int32_t friction_model;
    uint32_t observables;
    int32_t friction_combine;
    int32_t restitution_combine;

    bool has_constraint_families;
    steel_ref_constraint_family_limits constraint_families;
} steel_ref_options;

typedef struct steel_ref_solver_config {
    steel_ref_options options;
    steel_ref_capacity capacity;
    int32_t contact_storage;      /* steel_ref_contact_storage */
    int32_t contact_response;     /* steel_ref_contact_response */
    steel_ref_registry* registry; /* optional, non-owning */
    bool strict_validation;       /* true => validate options at create; false => defer to step() */
} steel_ref_solver_config;

typedef struct steel_ref_row_capacity_usage {
    int32_t capacity;
    int32_t demanded;
    int32_t emitted;
} steel_ref_row_capacity_usage;

typedef struct steel_ref_stage_timings {
    double forward_inverse_dynamics;
    double mass_matrix;
    double factorization;
    double contact_production;
    double contact_row_assembly;
    double response_solve;
    double warm_start;
    double position_pgs;
    double warm_persistence;
    double velocity_pgs;
    double integration;
    double total;
} steel_ref_stage_timings;

typedef struct steel_ref_reducible_contact {
    int32_t index;
    int32_t world;
    int32_t body_a;
    int32_t body_b;
    int32_t shape_a;
    int32_t shape_b;
    uint32_t reduction_group_a;
    uint32_t reduction_group_b;
    steel_ref_vec3 point_a;
    steel_ref_vec3 point_b;
    steel_ref_vec3 normal;
    float gap;
} steel_ref_reducible_contact;

/* ── Options, Capacity & Config Defaults ────────────────────────────────── */

void steel_ref_options_init(steel_ref_options* opt);
void steel_ref_capacity_init(steel_ref_capacity* cap);
void steel_ref_solver_config_init(steel_ref_solver_config* cfg);

/* ── Model Construction & Population ────────────────────────────────────── */

steel_ref_model* steel_ref_model_create(void);
void steel_ref_model_destroy(steel_ref_model* model);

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
);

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
);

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
);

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
);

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
);

int32_t steel_ref_model_set_ground(
    steel_ref_model* model,
    bool enabled,
    float friction,
    float restitution,
    steel_ref_vec2 angular_friction,
    float adhesion,
    float torsion_radius,
    float contact_gap
);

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
);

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
);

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
);

int32_t steel_ref_model_add_mimic(
    steel_ref_model* model,
    int32_t follower_dof,
    int32_t leader_dof,
    int32_t follower_coord,
    int32_t leader_coord,
    float offset,
    float scale,
    bool enabled
);

int32_t steel_ref_model_set_exclusions(
    steel_ref_model* model,
    const uint64_t* body_pairs,
    int32_t body_pair_count,
    const uint64_t* static_pairs,
    int32_t static_pair_count,
    bool is_global
);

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
);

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
);

int32_t steel_ref_model_set_gravity(steel_ref_model* model, steel_ref_vec3 g);

int32_t steel_ref_model_set_world_gravities(
    steel_ref_model* model,
    const steel_ref_vec3* gravities,
    int32_t count
);

int32_t steel_ref_model_set_art_gravities(
    steel_ref_model* model,
    const steel_ref_vec3* gravities,
    int32_t count
);

int32_t steel_ref_model_set_non_colliding_patch_radii(
    steel_ref_model* model,
    const float* radii,
    int32_t count
);

int32_t steel_ref_model_set_initial_state(
    steel_ref_model* model,
    const float* q,
    int32_t coord_count,
    const float* qd,
    const float* target_pos,
    const float* target_vel,
    int32_t dof_count
);

int32_t steel_ref_model_set_authored_damping(
    steel_ref_model* model,
    float linear_damping,
    float angular_damping
);

int32_t steel_ref_model_add_kinematic_rotation(
    steel_ref_model* model,
    int32_t scene_body,
    steel_ref_transform initial_pose,
    steel_ref_vec3 angular_velocity,
    const int32_t* shape_indices,
    int32_t shape_index_count
);

int32_t steel_ref_model_set_contact_patch_leaves(
    steel_ref_model* model,
    const steel_ref_contact_patch_leaf* leaves,
    int32_t count
);

int32_t steel_ref_model_set_reduction_groups(
    steel_ref_model* model,
    const uint32_t* groups,
    int32_t count
);

/* Set per-body authored principal-frame rotations from flat xyzw quaternions (4 * body_count floats). */
int32_t steel_ref_model_set_authored_body_rotations(
    steel_ref_model* model,
    const float* rotations_xyzw,
    int32_t body_count
);

/* ── Solver Lifecycle ───────────────────────────────────────────────────── */

steel_ref_solver* steel_ref_solver_create(
    const steel_ref_model* model,
    const steel_ref_solver_config* config,
    steel_ref_error* err
);

void steel_ref_solver_destroy(steel_ref_solver* solver);

int32_t steel_ref_solver_set_options(
    steel_ref_solver* solver,
    const steel_ref_options* opt
);

void steel_ref_solver_set_registry(
    steel_ref_solver* solver,
    steel_ref_registry* registry
);

/* ── Stepping ───────────────────────────────────────────────────────────── */

int32_t steel_ref_step(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt,
    bool checked,
    steel_ref_error* err
);

int32_t steel_ref_step_with_contacts(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const steel_ref_contact_stream* contacts,
    float dt,
    steel_ref_error* err
);

int32_t steel_ref_step_with_contacts_checked(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const steel_ref_contact_stream* contacts,
    float dt,
    bool checked,
    steel_ref_error* err
);

/* ── Queries ────────────────────────────────────────────────────────────── */

int32_t steel_ref_get_world_body_states(
    steel_ref_solver* solver,
    const steel_ref_state_view* state,
    steel_ref_body_state* out_states,
    int32_t max_bodies
);
const steel_ref_contact_force* steel_ref_get_contact_forces(
    const steel_ref_solver* solver,
    int32_t* out_count
);
const steel_ref_spatial_force* steel_ref_get_body_parent_forces(
    const steel_ref_solver* solver,
    int32_t* out_count
);
int32_t steel_ref_get_body_awake(
    const steel_ref_solver* solver,
    uint8_t* out_awake,
    int32_t max_bodies
);
void steel_ref_get_timings(
    const steel_ref_solver* solver,
    steel_ref_stage_timings* out_timings
);
int32_t steel_ref_get_row_capacity_usage(
    const steel_ref_solver* solver,
    steel_ref_row_capacity_usage* out_usage,
    int32_t max_worlds
);
const uint8_t* steel_ref_get_constraint_overflow(
    const steel_ref_solver* solver,
    int32_t* out_count
);
const uint8_t* steel_ref_get_external_pair_overflow(
    const steel_ref_solver* solver,
    int32_t* out_count
);
int32_t steel_ref_broken_closure_count(const steel_ref_solver* solver);
int32_t steel_ref_check_constraint_capacity(const steel_ref_solver* solver);
int32_t steel_ref_get_step_counter(const steel_ref_solver* solver);
bool steel_ref_grasp_is_active(const steel_ref_solver* solver, int32_t closure_idx);
int32_t steel_ref_get_body_mass_properties(
    const steel_ref_solver* solver,
    int32_t body,
    float* out_mass,
    steel_ref_vec3* out_com,
    steel_ref_vec3* out_inertia,
    steel_ref_quat* out_authored_rotation
);
/* Copy compiled joint parent/child frames (joint_xp / joint_xc) out of solver (either pointer may be NULL). */
int32_t steel_ref_get_joint_frames(
    const steel_ref_solver* solver,
    steel_ref_transform* joint_xp_out,
    steel_ref_transform* joint_xc_out,
    int32_t joint_count
);
void steel_ref_get_active_masks(
    const steel_ref_solver* solver,
    uint8_t* out_art_active,
    int32_t max_arts,
    uint8_t* out_body_active,
    int32_t max_bodies
);

/* ── Runtime Mutations & Interaction ────────────────────────────────────── */

void steel_ref_reset_history(steel_ref_solver* solver);
int32_t steel_ref_reset_history_masked(
    steel_ref_solver* solver,
    const uint8_t* mask,
    int32_t count
);
void steel_ref_invalidate_mass_matrix(steel_ref_solver* solver);
void steel_ref_invalidate_mass_matrix_worlds(
    steel_ref_solver* solver,
    const int32_t* worlds,
    int32_t count
);
void steel_ref_set_gravity(steel_ref_solver* solver, steel_ref_vec3 g);
int32_t steel_ref_set_world_gravity(
    steel_ref_solver* solver,
    const steel_ref_vec3* vectors,
    int32_t count
);

int32_t steel_ref_set_art_activity(
    steel_ref_solver* solver,
    const uint8_t* active,
    int32_t count
);
int32_t steel_ref_set_art_active(steel_ref_solver* solver, int32_t art, bool active);
int32_t steel_ref_set_body_active(steel_ref_solver* solver, int32_t body, bool active);
/* Whole-world activation mask (one byte per world: nonzero = active, 0 = suspended).
 * Applies uniformly to all articulations and bodies in each world, including models
 * with mimic constraints or loop closures. */
int32_t steel_ref_set_world_active(
    steel_ref_solver* solver,
    const uint8_t* active,
    int32_t world_count
);

int32_t steel_ref_update_link_frames(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    const steel_ref_transform* parent,
    const steel_ref_transform* child
);
int32_t steel_ref_update_shape_material(
    steel_ref_solver* solver,
    int32_t body,
    int32_t slot,
    int32_t world,
    const float* friction,
    const float* restitution
);
int32_t steel_ref_update_joint_dofs(
    steel_ref_solver* solver,
    const int32_t* dofs,
    int32_t count,
    const float* armature,
    const float* ke,
    const float* kd,
    const float* effort,
    const float* friction
);
int32_t steel_ref_set_body_inertia(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    float mass,
    steel_ref_vec3 principal_inertia
);
/* Update mass, COM, and/or full 3x3 inertia tensor for world-local `body` in `world`
 * (`world < 0` edits that local body across all worlds). For global body indices, use
 * `steel_ref_set_body_mass_properties_batch`. */
int32_t steel_ref_set_body_mass_properties(
    steel_ref_solver* solver,
    int32_t world,
    int32_t body,
    const float* mass,
    const steel_ref_vec3* com,
    const float* inertia_3x3_row_major
);
int32_t steel_ref_set_body_mass_properties_batch(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    const float* mass,
    const steel_ref_vec3* com,
    const float* inertia_3x3_row_major
);

int32_t steel_ref_set_grasp(
    steel_ref_solver* solver,
    int32_t closure_idx,
    int32_t parent_body,
    int32_t child_body,
    steel_ref_vec3 r_a,
    steel_ref_vec3 r_b,
    steel_ref_quat rest_rot
);
int32_t steel_ref_update_grasp(
    steel_ref_solver* solver,
    int32_t closure_idx,
    steel_ref_vec3 r_a,
    steel_ref_quat rest_rot
);
int32_t steel_ref_set_grasp_target_velocity(
    steel_ref_solver* solver,
    int32_t closure_idx,
    steel_ref_vec3 lin,
    steel_ref_vec3 ang
);
int32_t steel_ref_release_grasp(steel_ref_solver* solver, int32_t closure_idx);

void steel_ref_wake_bodies(
    steel_ref_solver* solver,
    const int32_t* bodies,
    int32_t count,
    uint32_t hold_steps
);
void steel_ref_wake_worlds(
    steel_ref_solver* solver,
    const uint8_t* world_mask,
    uint32_t hold_steps
);

void steel_ref_apply_point_spring(
    steel_ref_solver* solver,
    int32_t body,
    steel_ref_vec3 local_anchor,
    steel_ref_vec3 world_target,
    float stiffness,
    float damping,
    const steel_ref_state_view* state,
    float* applied_tau
);

/* ── Snapshot / Restore / Branch ────────────────────────────────────────── */

steel_ref_snapshot* steel_ref_snapshot_capture(
    const steel_ref_solver* solver,
    const steel_ref_state_view* state,
    const int32_t* worlds,
    int32_t count
);
void steel_ref_snapshot_destroy(steel_ref_snapshot* snap);
int32_t steel_ref_snapshot_restore(
    steel_ref_solver* solver,
    const steel_ref_snapshot* snap,
    steel_ref_state_view* state,
    const int32_t* target_worlds,
    int32_t count
);
int32_t steel_ref_branch(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    int32_t source_world,
    const int32_t* targets,
    int32_t count
);

/* ── Contact Reduction ──────────────────────────────────────────────────── */

/* Pass NaN for activation_gap to use the default SpatialExtremes behavior.
 * Returns total retained contact count; writes up to max_indices if out_indices != NULL. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_REF_H */
