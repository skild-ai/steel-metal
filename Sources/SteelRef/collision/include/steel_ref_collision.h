/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#ifndef STEEL_REF_COLLISION_H
#define STEEL_REF_COLLISION_H

#include "steel_ref_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Collision-Layer Opaque Handles ─────────────────────────────────────── */

typedef struct steel_ref_col_scene steel_ref_col_scene;
typedef struct steel_ref_col_producer steel_ref_col_producer;
typedef struct steel_ref_col_convex_shape steel_ref_col_convex_shape;
typedef struct steel_ref_col_mesh_sdf steel_ref_col_mesh_sdf;

/* ── Collision-Specific Enums ───────────────────────────────────────────── */

typedef enum steel_ref_col_shape_kind {
    STEEL_REF_COL_SHAPE_BOX = 0,
    STEEL_REF_COL_SHAPE_SPHERE = 1,
    STEEL_REF_COL_SHAPE_CAPSULE = 2,
    STEEL_REF_COL_SHAPE_CYLINDER = 3,
    STEEL_REF_COL_SHAPE_CONE = 4,
    STEEL_REF_COL_SHAPE_ELLIPSOID = 5,
    STEEL_REF_COL_SHAPE_CONVEX_HULL = 6,
    STEEL_REF_COL_SHAPE_INFINITE_PLANE = 7,
    STEEL_REF_COL_SHAPE_MESH_SDF = 8
} steel_ref_col_shape_kind;

typedef enum steel_ref_col_group_rule {
    STEEL_REF_COL_GROUP_RULE_SCENE = 0,
    STEEL_REF_COL_GROUP_RULE_NEWTON = 1
} steel_ref_col_group_rule;

typedef enum steel_ref_col_convex_shape_kind {
    STEEL_REF_COL_CONVEX_BOX = 0,
    STEEL_REF_COL_CONVEX_RECTANGULAR_PLANE = 1,
    STEEL_REF_COL_CONVEX_SPHERE = 2,
    STEEL_REF_COL_CONVEX_CAPSULE = 3,
    STEEL_REF_COL_CONVEX_CYLINDER = 4,
    STEEL_REF_COL_CONVEX_CONE = 5,
    STEEL_REF_COL_CONVEX_ELLIPSOID = 6,
    STEEL_REF_COL_CONVEX_HULL = 7
} steel_ref_col_convex_shape_kind;

typedef enum steel_ref_col_convex_algorithm {
    STEEL_REF_COL_CONVEX_ALG_GJK = 0,
    STEEL_REF_COL_CONVEX_ALG_MPR = 1,
    STEEL_REF_COL_CONVEX_ALG_BOX_FEATURE = 2
} steel_ref_col_convex_algorithm;

typedef enum steel_ref_col_convex_failure_kind {
    STEEL_REF_COL_CONVEX_FAIL_NONE = 0,
    STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_PARAMETER = 1,
    STEEL_REF_COL_CONVEX_FAIL_NEGATIVE_PARAMETER = 2,
    STEEL_REF_COL_CONVEX_FAIL_INVALID_ORIENTATION = 3,
    STEEL_REF_COL_CONVEX_FAIL_DEGENERATE_HULL = 4,
    STEEL_REF_COL_CONVEX_FAIL_INVALID_ITERATION_LIMIT = 5,
    STEEL_REF_COL_CONVEX_FAIL_DID_NOT_CONVERGE_GJK = 6,
    STEEL_REF_COL_CONVEX_FAIL_DID_NOT_CONVERGE_MPR = 7,
    STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_RESULT = 8
} steel_ref_col_convex_failure_kind;

/* ── Collision-Specific ABI POD Structs ─────────────────────────────────── */

typedef struct steel_ref_col_shape_identity {
    int32_t shape;
    int32_t world; /* >= 0 replica world, or -1 shared static geometry */
} steel_ref_col_shape_identity;

typedef struct steel_ref_col_pair_index {
    int32_t a;
    int32_t b;
} steel_ref_col_pair_index;

typedef struct steel_ref_col_settings {
    float collision_margin;
    float dt;
    float speculative_contact_gap_max; /* < 0 => disabled */
    uint32_t friction_combine;         /* steel_ref_friction_combine */
    uint32_t restitution_combine;      /* steel_ref_restitution_combine */
} steel_ref_col_settings;

typedef struct steel_ref_col_collider_desc {
    int32_t body;
    int32_t shape; /* steel_ref_col_shape_kind */
    steel_ref_vec3 size;
    steel_ref_vec3 local_position;
    steel_ref_quat local_rotation;
    float friction;         /* static friction */
    float dynamic_friction; /* sliding friction */
    float restitution;
    uint32_t collision_group;
    bool collides_with_shared_geometry;
    bool collision_enabled;
    bool is_infinite_plane;
    bool uses_world_space_round_anchor;
    float surface_margin;
    float contact_gap; /* NaN => unset (use collision_margin / 2) */
    int32_t convex_asset_id; /* < 0 => none */
    const steel_ref_vec3* convex_hull_vertices;
    size_t convex_hull_vertex_count;
    const steel_ref_col_mesh_sdf* mesh_sdf; /* NULL => none */
} steel_ref_col_collider_desc;

typedef struct steel_ref_col_mesh_feature_edge {
    steel_ref_vec3 v0;
    steel_ref_vec3 v1;
    uint32_t owned; /* bit 0: owns v0, bit 1: owns v1 */
} steel_ref_col_mesh_feature_edge;

typedef struct steel_ref_col_convex_shape_desc {
    int32_t kind; /* steel_ref_col_convex_shape_kind */
    steel_ref_vec3 size;
    const steel_ref_vec3* hull_vertices;
    size_t hull_vertex_count;
} steel_ref_col_convex_shape_desc;

typedef struct steel_ref_col_convex_options {
    float margin_a;
    float margin_b;
    float contact_threshold;
    int32_t max_iterations;
} steel_ref_col_convex_options;

typedef struct steel_ref_col_convex_contact {
    steel_ref_vec3 point_a;
    steel_ref_vec3 point_b;
    steel_ref_vec3 normal_a_to_b;
    float signed_distance;
    uint8_t sort_key;
} steel_ref_col_convex_contact;

#define STEEL_REF_COL_MAX_CONVEX_CONTACTS 8

typedef struct steel_ref_col_convex_manifold {
    int32_t algorithm; /* steel_ref_col_convex_algorithm */
    steel_ref_vec3 normal_a_to_b;
    float signed_distance;
    int32_t contact_count;
    steel_ref_col_convex_contact contacts[STEEL_REF_COL_MAX_CONVEX_CONTACTS];
} steel_ref_col_convex_manifold;

/* ── Specialization Hook Types ──────────────────────────────────────────── */

typedef struct steel_ref_col_world_aabb {
    steel_ref_vec3 min;
    steel_ref_vec3 max;
} steel_ref_col_world_aabb;

typedef struct steel_ref_col_candidate_pair {
    int32_t proxy_a;
    int32_t proxy_b;
} steel_ref_col_candidate_pair;

typedef struct steel_ref_col_broadphase_view {
    const int32_t* active_collider_indices;
    const int32_t* active_collider_bodies;
    const uint8_t* active_collider_dynamic;
    const steel_ref_col_world_aabb* aabbs;
    int32_t active_count;
    float broad_margin;
} steel_ref_col_broadphase_view;

/* Returns total candidate pairs produced; writes up to max_pairs into out_pairs. */
typedef int32_t (*steel_ref_col_broadphase_fn)(
    const steel_ref_col_broadphase_view* view,
    steel_ref_col_candidate_pair* out_pairs,
    int32_t max_pairs,
    void* user_ctx
);

typedef struct steel_ref_col_proxy {
    steel_ref_vec3 position;
    steel_ref_quat rotation;
    steel_ref_vec3 size;
    int32_t shape;
    steel_ref_vec3 velocity_lin;
    steel_ref_vec3 velocity_ang;
} steel_ref_col_proxy;

typedef struct steel_ref_col_raw_contact {
    int32_t feature_key;
    steel_ref_vec3 r_a;
    steel_ref_vec3 r_b;
    bool has_normal_ab;
    steel_ref_vec3 normal_ab;
} steel_ref_col_raw_contact;

typedef struct steel_ref_col_narrowphase_view {
    int32_t collider_a;
    int32_t collider_b;
    steel_ref_col_proxy body_a;
    steel_ref_col_proxy body_b;
    steel_ref_col_collider_desc desc_a;
    steel_ref_col_collider_desc desc_b;
    float margin;
    float surface_margins;
} steel_ref_col_narrowphase_view;

typedef struct steel_ref_col_narrowphase_output {
    steel_ref_col_raw_contact* contacts;
    int32_t max_contacts;
    int32_t contact_count;
    steel_ref_vec3 basis_n; /* B -> A when contacts have !has_normal_ab */
    steel_ref_vec3 basis_t1;
    steel_ref_vec3 basis_t2;
} steel_ref_col_narrowphase_output;

/* Returns steel_ref_status (STEEL_REF_OK on success). */
typedef int32_t (*steel_ref_col_narrowphase_pair_fn)(
    const steel_ref_col_narrowphase_view* view,
    steel_ref_col_narrowphase_output* out,
    void* user_ctx
);

/* ── Defaults Initializers ──────────────────────────────────────────────── */

void steel_ref_col_settings_init(steel_ref_col_settings* settings);
void steel_ref_col_collider_desc_init(steel_ref_col_collider_desc* desc);
void steel_ref_col_convex_options_init(steel_ref_col_convex_options* opt);

/* ── Scene & MeshSDF Construction ───────────────────────────────────────── */

steel_ref_col_scene* steel_ref_col_scene_create(void);
void steel_ref_col_scene_destroy(steel_ref_col_scene* scene);

int32_t steel_ref_col_scene_set_settings(
    steel_ref_col_scene* scene,
    const steel_ref_col_settings* settings
);

/* Returns body index >= 0, or -1 on error. */
int32_t steel_ref_col_scene_add_body(
    steel_ref_col_scene* scene,
    bool is_dynamic,
    steel_ref_vec3 initial_position,
    steel_ref_quat initial_rotation
);

/* Returns convex asset index >= 0, or -1 on error. */
int32_t steel_ref_col_scene_add_convex_asset(
    steel_ref_col_scene* scene,
    const steel_ref_vec3* vertices,
    size_t vertex_count
);

int32_t steel_ref_col_scene_add_excluded_body_pair(
    steel_ref_col_scene* scene,
    int32_t body_a,
    int32_t body_b
);

steel_ref_col_mesh_sdf* steel_ref_col_mesh_sdf_create(
    steel_ref_vec3 center,
    steel_ref_vec3 size,
    steel_ref_vec3 origin,
    float voxel_size,
    steel_ref_vec3 cell_size,
    const int32_t dims[3],
    const int32_t brick_dims[3],
    const int32_t coarse_dims[3],
    const float* coarse_distances,
    size_t coarse_distance_count,
    const uint32_t* brick_table,
    size_t brick_table_count,
    const float* brick_distances,
    size_t brick_distance_count,
    const steel_ref_vec3* vertices,
    size_t vertex_count,
    const uint32_t* triangles,
    size_t triangle_index_count,
    const int32_t* support_vertex_indices,
    size_t support_vertex_count,
    const steel_ref_col_mesh_feature_edge* contact_edges,
    size_t contact_edge_count
);

void steel_ref_col_mesh_sdf_destroy(steel_ref_col_mesh_sdf* sdf);

/* Returns collider index >= 0, or -1 on error. */
int32_t steel_ref_col_scene_add_collider(
    steel_ref_col_scene* scene,
    const steel_ref_col_collider_desc* desc
);

/* ── Producer Lifecycle & Detection ─────────────────────────────────────── */

steel_ref_col_producer* steel_ref_col_producer_create(
    const steel_ref_col_scene* scene,
    int32_t group_rule,
    const int32_t* newton_groups,
    size_t newton_group_count,
    const steel_ref_col_pair_index* excluded_shape_pairs,
    size_t excluded_shape_pair_count,
    steel_ref_registry* registry,
    steel_ref_error* err
);

void steel_ref_col_producer_destroy(steel_ref_col_producer* producer);

int32_t steel_ref_col_producer_configure_export(
    steel_ref_col_producer* producer,
    const steel_ref_col_shape_identity* shapes,
    size_t shape_count,
    const steel_ref_vec3* world_origins,
    size_t world_count,
    steel_ref_error* err
);

/* Pass NaN for margin_override or prediction_horizon_override to use scene defaults. */
int32_t steel_ref_col_producer_detect(
    steel_ref_col_producer* producer,
    const steel_ref_body_pose* poses,
    int32_t pose_count,
    int32_t capacity,
    float margin_override,
    float prediction_horizon_override,
    steel_ref_contact_record* out_records,
    steel_ref_contact_material* out_materials,
    int32_t* out_count,
    int32_t* out_candidate_count,
    steel_ref_error* err
);

int32_t steel_ref_col_producer_detect_adaptive(
    steel_ref_col_producer* producer,
    const steel_ref_body_pose* poses,
    int32_t pose_count,
    int32_t capacity,
    float max_time_step,
    float margin_override,
    steel_ref_contact_record* out_records,
    steel_ref_contact_material* out_materials,
    int32_t* out_count,
    int32_t* out_candidate_count,
    float* out_time_step,
    steel_ref_error* err
);

/* Returns world count; writes min(world_count, max_worlds) demand entries if out_demand != NULL. */
int32_t steel_ref_col_producer_last_world_demand(
    const steel_ref_col_producer* producer,
    int32_t* out_demand,
    int32_t max_worlds
);

int32_t steel_ref_col_producer_initial_manifold_point_estimate(
    const steel_ref_col_producer* producer
);

void steel_ref_col_producer_set_registry(
    steel_ref_col_producer* producer,
    steel_ref_registry* registry
);

/* ── Standalone ConvexNarrowPhase ───────────────────────────────────────── */

steel_ref_col_convex_shape* steel_ref_col_convex_validate(
    const steel_ref_col_convex_shape_desc* desc,
    int32_t operand,
    int32_t* out_failure_kind,
    steel_ref_error* err
);

void steel_ref_col_convex_shape_destroy(steel_ref_col_convex_shape* shape);

bool steel_ref_col_convex_query(
    const steel_ref_col_convex_shape_desc* a,
    steel_ref_transform pose_a,
    const steel_ref_col_convex_shape_desc* b,
    steel_ref_transform pose_b,
    const steel_ref_col_convex_options* opt,
    steel_ref_col_convex_manifold* out_manifold,
    int32_t* out_failure_kind,
    steel_ref_error* err
);

bool steel_ref_col_convex_query_validated(
    const steel_ref_col_convex_shape* a,
    steel_ref_transform pose_a,
    const steel_ref_col_convex_shape* b,
    steel_ref_transform pose_b,
    const steel_ref_col_convex_options* opt,
    steel_ref_col_convex_manifold* out_manifold,
    int32_t* out_failure_kind,
    steel_ref_error* err
);

bool steel_ref_col_convex_point_distance(
    const steel_ref_col_convex_shape* shape,
    steel_ref_vec3 local_point,
    float* out_distance,
    steel_ref_vec3* out_gradient
);

steel_ref_vec3 steel_ref_col_stable_convex_support_center(
    const steel_ref_vec3* vertices,
    size_t vertex_count
);

/* ── Collision Registry Hooks & Verifier (on shared steel_ref_registry) ─── */

/* Pass fn == NULL to unregister an existing shape-pair narrowphase hook. */
int32_t steel_ref_col_registry_register_shape_pair(
    steel_ref_registry* reg,
    int32_t kind_a,
    int32_t kind_b,
    steel_ref_col_narrowphase_pair_fn fn,
    void* user_ctx,
    const char* name
);

void steel_ref_col_registry_enable_verifier(
    steel_ref_registry* reg,
    bool enabled,
    double point_tol,
    double normal_tol,
    bool abort_on_failure
);

size_t steel_ref_col_registry_verifier_report_count(const steel_ref_registry* reg);
size_t steel_ref_col_registry_verifier_failure_count(const steel_ref_registry* reg);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_REF_COLLISION_H */
