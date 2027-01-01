/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#ifndef STEEL_REF_INTERNAL_H
#define STEEL_REF_INTERNAL_H

#include "steel_ref.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Internal Opaque Handles & Enums ────────────────────────────────────── */

typedef struct steel_ref_debug_snapshot steel_ref_debug_snapshot;

typedef enum steel_ref_row_type {
    STEEL_REF_ROW_CONTACT = 0,
    STEEL_REF_ROW_FRICTION = 2,
    STEEL_REF_ROW_JOINT_LIMIT = 3,
    STEEL_REF_ROW_VELOCITY_LIMIT = 4,
    STEEL_REF_ROW_BILATERAL = 5,
    STEEL_REF_ROW_DRIVE = 8,
    STEEL_REF_ROW_ROTOR = 9,
    STEEL_REF_ROW_JOINT_FRICTION = 10,
    STEEL_REF_ROW_ROLLING = 11,
    STEEL_REF_ROW_SPIN = 12,
    STEEL_REF_ROW_MIMIC = 13,
    STEEL_REF_ROW_TORSION = 14
} steel_ref_row_type;

/* ── Internal Inspection PODs ───────────────────────────────────────────── */

/* Direct zero-copy mutable view of one world's sparse two-block constraint rows. */
typedef struct steel_ref_row_view_mut {
    int32_t max_rows;
    int32_t block_dofs;
    int32_t stride;
    int32_t* count_ptr;
    int32_t* limit_end_ptr;
    int32_t* closure_end_ptr;
    int32_t* contact_end_ptr;

    int32_t* block_start;
    int32_t* block_width;
    int32_t* slot_body;
    float* J;
    float* Y;
    float* Y_split;
    float* diag;
    float* diag_split;
    float* rhs;
    float* rhs_unbiased;
    float* lambda;
    int32_t* type;
    int32_t* parent;
    float* mu;
    float* phi;
    float* restitution;
    float* depenetration;
    float* target_velocity;
    uint8_t* contact_flags;
    uint8_t* is_propagation;
    int32_t* friction_load;
    int32_t* row_identity;
} steel_ref_row_view_mut;

/* C99 mirror of normalized ContactPoint for stage-level inspection and injection. */
typedef struct steel_ref_contact_point {
    int32_t world;
    int32_t body_a;
    int32_t body_b;
    int32_t shape_a;
    int32_t shape_b;
    uint32_t feature;
    steel_ref_vec3 point_a;
    steel_ref_vec3 point_b;
    steel_ref_vec3 normal;
    double grouping_gap;
    bool has_grouping_gap;
    float mu;
    float static_mu;
    float restitution;
    float adhesion;
    float adhesive_gap;
    float torsion_radius;
    steel_ref_vec2 angular_friction;
    float compliance_ke;
    float compliance_kd;
    int32_t identity;
    uint32_t reduction_group_a;
    uint32_t reduction_group_b;
    steel_ref_vec3 motion_a_origin;
    steel_ref_vec3 motion_a_angular;
    steel_ref_vec3 motion_b_origin;
    steel_ref_vec3 motion_b_angular;
    bool external;
} steel_ref_contact_point;

/* Compact inspection record for persistent friction patch anchor rows. */
typedef struct steel_ref_friction_patch_row {
    int32_t world;
    int32_t body_a;
    int32_t body_b;
    int32_t static_shape;
    int32_t row;
    bool matched;
    bool valid;
    int32_t step;
} steel_ref_friction_patch_row;

typedef struct steel_ref_debug_snapshot_view {
    int32_t row_count;
    int32_t dof_count;
    const int32_t* row_types;
    const int32_t* row_block_starts;
    const int32_t* row_block_widths;
    const float* jacobian;
    const float* response;
    const float* diagonal;
    const float* position_rhs;
    const float* velocity_rhs;
    const float* position_impulses;
    const float* constraint_velocities;
    const float* final_velocities;
} steel_ref_debug_snapshot_view;

/* ── Stage-by-Stage Entry Points ────────────────────────────────────────── */

int32_t steel_ref_prepare_step(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt
);

void steel_ref_forward_kinematics(steel_ref_solver* solver, const float* q);
void steel_ref_update_body_motion(steel_ref_solver* solver, const steel_ref_state_view* state);
void steel_ref_inverse_dynamics(steel_ref_solver* solver, const steel_ref_state_view* state, float dt);
void steel_ref_compute_tau(steel_ref_solver* solver, const steel_ref_state_view* state, float dt);
void steel_ref_mass_matrix(steel_ref_solver* solver, const uint8_t* world_mask, int32_t world_count);
void steel_ref_factorize(steel_ref_solver* solver, const uint8_t* world_mask, int32_t world_count);
void steel_ref_solve_in_place(const steel_ref_solver* solver, int32_t art, float* x_at_base);
void steel_ref_predictor(steel_ref_solver* solver, const steel_ref_state_view* state, float dt);
void steel_ref_collide(steel_ref_solver* solver, float dt);
int32_t steel_ref_import_contacts(
    steel_ref_solver* solver,
    const steel_ref_contact_stream* contacts,
    steel_ref_error* err
);
void steel_ref_build_rows(steel_ref_solver* solver, const steel_ref_state_view* state, float dt);
void steel_ref_compute_responses(steel_ref_solver* solver, float dt);
void steel_ref_compute_rhs(steel_ref_solver* solver, float dt);
void steel_ref_gs_solve(
    steel_ref_solver* solver,
    int32_t world,
    int32_t iterations,
    int32_t closure_iters_per_iter,
    bool unbiased,
    bool reset_lambda,
    float dt
);
void steel_ref_integrate(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const float* pos_vel,
    const float* final_vel,
    float dt
);

/* ── Direct Zero-Copy Inspection & Diagnostics ──────────────────────────── */

const steel_ref_transform* steel_ref_get_body_q(const steel_ref_solver* solver, int32_t* out_count);
const steel_ref_vec3* steel_ref_get_body_com_world(const steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_body_v(const steel_ref_solver* solver, int32_t* out_body_count);
const float* steel_ref_get_body_a(const steel_ref_solver* solver, int32_t* out_body_count);
const steel_ref_vec3* steel_ref_get_art_origin(const steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_qd_work(const steel_ref_solver* solver, int32_t* out_count);
float* steel_ref_get_qd_work_mut(steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_tau(const steel_ref_solver* solver, int32_t* out_count);
float* steel_ref_get_tau_mut(steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_v_hat(const steel_ref_solver* solver, int32_t* out_count);
float* steel_ref_get_v_hat_mut(steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_v_out(const steel_ref_solver* solver, int32_t* out_count);
float* steel_ref_get_v_out_mut(steel_ref_solver* solver, int32_t* out_count);
const float* steel_ref_get_H_ptr(const steel_ref_solver* solver, int32_t art, int32_t* out_dim);
const float* steel_ref_get_L_ptr(const steel_ref_solver* solver, int32_t art, int32_t* out_dim);
const float* steel_ref_get_warm_lambda(const steel_ref_solver* solver, int32_t* out_count);
float* steel_ref_get_warm_lambda_mut(steel_ref_solver* solver, int32_t* out_count);
const uint8_t* steel_ref_get_closure_broken(const steel_ref_solver* solver, int32_t* out_count);
int32_t steel_ref_get_row_view_mut(steel_ref_solver* solver, int32_t world, steel_ref_row_view_mut* out_view);
void steel_ref_get_pair_bodies(
    const steel_ref_solver* solver,
    const int32_t** out_a,
    const int32_t** out_b,
    int32_t* out_count
);
void steel_ref_get_warm_capacities(
    const steel_ref_solver* solver,
    int32_t* out_contact_pair_cap,
    int32_t* out_external_pair_limit
);
int32_t steel_ref_get_external_pair_entries(
    const steel_ref_solver* solver,
    int32_t* out_keys_4i32,
    int32_t* out_ids,
    int32_t max_entries
);
int32_t steel_ref_get_step_contacts(
    const steel_ref_solver* solver,
    steel_ref_contact_point* out_pts,
    int32_t max_pts
);
int32_t steel_ref_set_step_contacts(
    steel_ref_solver* solver,
    const steel_ref_contact_point* pts,
    int32_t count
);
int32_t steel_ref_validate_external_runs(
    const steel_ref_solver* solver,
    const steel_ref_contact_stream* stream,
    int32_t* out_runs_start_end_page_3i32,
    int32_t max_runs,
    steel_ref_error* err
);
void steel_ref_cholesky_in_place(const float* A, float* L, int32_t n, float relative_load);
int32_t steel_ref_get_friction_patch_rows(
    const steel_ref_solver* solver,
    steel_ref_friction_patch_row* out_rows,
    int32_t max_rows
);

steel_ref_debug_snapshot* steel_ref_debug_snapshot_capture(
    const steel_ref_solver* solver,
    const steel_ref_state_view* state,
    int32_t world,
    steel_ref_debug_snapshot_view* out_view
);
void steel_ref_debug_snapshot_destroy(steel_ref_debug_snapshot* snap);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_REF_INTERNAL_H */
