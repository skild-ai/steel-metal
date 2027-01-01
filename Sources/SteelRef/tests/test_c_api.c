/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#include "steel_ref_base.h"
#include "steel_ref_collision.h"
#include "steel_ref.h"
#include "steel_ref_internal.h"
#ifdef STEEL_REF_HAVE_TOOLS
#include "steel_ref_tools.h"
#endif

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

static void check_cond(int cond, const char* expr, const char* file, int line) {
    if (cond) {
        g_passed += 1;
    } else {
        g_failed += 1;
        fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, expr);
    }
}

static void check_near(double a, double b, double tol, const char* expr, const char* file, int line) {
    double diff = fabs(a - b);
    if (isfinite(a) && isfinite(b) && diff <= tol) {
        g_passed += 1;
    } else {
        g_failed += 1;
        fprintf(stderr, "FAIL [%s:%d]: %s (got=%.8g expected=%.8g diff=%.8g tol=%.8g)\n",
                file, line, expr, a, b, diff, tol);
    }
}

#define CHECK(c) check_cond((c) ? 1 : 0, #c, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) check_near((double)(a), (double)(b), (double)(tol), #a " ~= " #b, __FILE__, __LINE__)

static steel_ref_vec2 v2(float x, float y) {
    steel_ref_vec2 r;
    r.x = x;
    r.y = y;
    return r;
}

static steel_ref_vec3 v3(float x, float y, float z) {
    steel_ref_vec3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

static steel_ref_quat q_id(void) {
    steel_ref_quat q;
    q.x = 0.0f;
    q.y = 0.0f;
    q.z = 0.0f;
    q.w = 1.0f;
    return q;
}

static steel_ref_transform xf(steel_ref_vec3 p, steel_ref_quat q) {
    steel_ref_transform t;
    t.pos = p;
    t.rot = q;
    return t;
}

static steel_ref_transform xf_id(void) {
    return xf(v3(0.0f, 0.0f, 0.0f), q_id());
}

/* ── Collision C99 Hooks & Tests ────────────────────────────────────────── */

typedef struct custom_sphere_ctx {
    int call_count;
    float perturb;
} custom_sphere_ctx;

static int32_t c_sphere_sphere_hook(
    const steel_ref_col_narrowphase_view* view,
    steel_ref_col_narrowphase_output* out,
    void* user_ctx
) {
    custom_sphere_ctx* ctx = (custom_sphere_ctx*)user_ctx;
    ctx->call_count += 1;

    float ra = view->desc_a.size.x * 0.5f;
    float rb = view->desc_b.size.x * 0.5f;
    float dx = view->body_a.position.x - view->body_b.position.x;
    float dy = view->body_a.position.y - view->body_b.position.y;
    float dz = view->body_a.position.z - view->body_b.position.z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist > ra + rb + view->margin) {
        out->contact_count = 0;
        return STEEL_REF_OK;
    }

    float nx = 0.0f, ny = 0.0f, nz = 1.0f;
    if (dist > 1e-9f) {
        nx = dx / dist;
        ny = dy / dist;
        nz = dz / dist;
    }
    /* B -> A */
    out->basis_n.x = nx;
    out->basis_n.y = ny;
    out->basis_n.z = nz;

    out->contacts[0].feature_key = 0;
    out->contacts[0].r_a.x = -nx * ra;
    out->contacts[0].r_a.y = -ny * ra + ctx->perturb;
    out->contacts[0].r_a.z = -nz * ra;
    out->contacts[0].r_b.x = nx * rb;
    out->contacts[0].r_b.y = ny * rb;
    out->contacts[0].r_b.z = nz * rb;
    out->contacts[0].has_normal_ab = false;
    out->contacts[0].normal_ab.x = 0.0f;
    out->contacts[0].normal_ab.y = 0.0f;
    out->contacts[0].normal_ab.z = 0.0f;
    out->contact_count = 1;
    return STEEL_REF_OK;
}

static void test_c_collision_producer_convex_and_reduction(void) {
    printf("Running test_c_collision_producer_convex_and_reduction...\n");

    steel_ref_col_scene* scene = steel_ref_col_scene_create();
    CHECK(scene != NULL);

    steel_ref_col_settings settings;
    steel_ref_col_settings_init(&settings);
    settings.collision_margin = 0.02f;
    CHECK(steel_ref_col_scene_set_settings(scene, &settings) == STEEL_REF_OK);

    steel_ref_quat id_q = q_id();
    steel_ref_vec3 p0 = v3(0.0f, 0.0f, 0.0f);
    steel_ref_vec3 p1 = v3(0.95f, 0.0f, 0.0f);
    int32_t b0 = steel_ref_col_scene_add_body(scene, true, p0, id_q);
    int32_t b1 = steel_ref_col_scene_add_body(scene, true, p1, id_q);
    CHECK(b0 == 0 && b1 == 1);

    steel_ref_col_collider_desc c0;
    steel_ref_col_collider_desc_init(&c0);
    c0.body = b0;
    c0.shape = STEEL_REF_COL_SHAPE_SPHERE;
    c0.size.x = 1.0f;
    CHECK(steel_ref_col_scene_add_collider(scene, &c0) == 0);

    steel_ref_col_collider_desc c1 = c0;
    c1.body = b1;
    CHECK(steel_ref_col_scene_add_collider(scene, &c1) == 1);

    steel_ref_registry* reg = steel_ref_registry_create();
    CHECK(reg != NULL);
    custom_sphere_ctx hook_ctx;
    hook_ctx.call_count = 0;
    hook_ctx.perturb = 0.0f;
    CHECK(steel_ref_col_registry_register_shape_pair(
              reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
              c_sphere_sphere_hook, &hook_ctx, "c99_sphere_sphere") == STEEL_REF_OK);
    steel_ref_col_registry_enable_verifier(reg, true, 1e-4, 1e-4, false);

    steel_ref_error err;
    steel_ref_error_clear(&err);
    steel_ref_col_producer* prod = steel_ref_col_producer_create(
        scene, STEEL_REF_COL_GROUP_RULE_SCENE, NULL, 0, NULL, 0, reg, &err);
    CHECK(prod != NULL);
    CHECK(err.code == STEEL_REF_OK);
    CHECK(steel_ref_col_producer_initial_manifold_point_estimate(prod) == 1);

    steel_ref_body_pose poses[2];
    memset(poses, 0, sizeof(poses));
    poses[0].body = 0;
    poses[0].position = p0;
    poses[0].rotation = id_q;
    poses[0].linear_velocity.x = 2.0f;

    poses[1].body = 1;
    poses[1].position = p1;
    poses[1].rotation = id_q;
    poses[1].linear_velocity.x = -2.0f;

    steel_ref_contact_record recs[8];
    steel_ref_contact_material mats[8];
    int32_t count = 0;
    int32_t cand_count = 0;
    float nan_f = (float)NAN;

    CHECK(steel_ref_col_producer_detect(
              prod, poses, 2, 8, nan_f, nan_f, recs, mats, &count, &cand_count, &err)
          == STEEL_REF_OK);
    CHECK(count == 1 && cand_count == 1);
    CHECK(hook_ctx.call_count == 1);
    CHECK(steel_ref_col_registry_verifier_report_count(reg) == 1u);
    CHECK(steel_ref_col_registry_verifier_failure_count(reg) == 0u);
    CHECK_NEAR(recs[0].normal[0], 1.0f, 1e-5);
    CHECK_NEAR(recs[0].thickness_a, 0.5f, 1e-5);

    int32_t demand[4] = {0, 0, 0, 0};
    CHECK(steel_ref_col_producer_last_world_demand(prod, demand, 4) == 1);
    CHECK(demand[0] == 1);

    /* Adaptive detect */
    float out_dt = 0.0f;
    CHECK(steel_ref_col_producer_detect_adaptive(
              prod, poses, 2, 8, 0.05f, nan_f, recs, mats, &count, &cand_count, &out_dt, &err)
          == STEEL_REF_OK);
    CHECK(count == 1);
    CHECK(out_dt > 0.0f && out_dt < 0.05f);

    /* Perturb custom hook and verify C99 collision verifier catches failure */
    hook_ctx.perturb = 0.02f;
    steel_ref_col_registry_enable_verifier(reg, true, 1e-4, 1e-4, false);
    CHECK(steel_ref_col_producer_detect(
              prod, poses, 2, 8, nan_f, nan_f, recs, mats, &count, &cand_count, &err)
          == STEEL_REF_OK);
    CHECK(steel_ref_col_registry_verifier_report_count(reg) == 1u);
    CHECK(steel_ref_col_registry_verifier_failure_count(reg) == 1u);

    steel_ref_col_producer_destroy(prod);
    steel_ref_registry_destroy(reg);
    steel_ref_col_scene_destroy(scene);

    /* Standalone convex narrowphase C99 API */
    {
        steel_ref_vec3 cube[8] = {
            {-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
            {-0.5f,  0.5f, -0.5f}, {0.5f,  0.5f, -0.5f},
            {-0.5f, -0.5f,  0.5f}, {0.5f, -0.5f,  0.5f},
            {-0.5f,  0.5f,  0.5f}, {0.5f,  0.5f,  0.5f}
        };
        steel_ref_vec3 sc = steel_ref_col_stable_convex_support_center(cube, 8);
        CHECK_NEAR(sc.x, 0.0f, 1e-6);
        CHECK_NEAR(sc.y, 0.0f, 1e-6);
        CHECK_NEAR(sc.z, 0.0f, 1e-6);

        steel_ref_col_convex_shape_desc hull_desc;
        hull_desc.kind = STEEL_REF_COL_CONVEX_HULL;
        hull_desc.size = v3(0.0f, 0.0f, 0.0f);
        hull_desc.hull_vertices = cube;
        hull_desc.hull_vertex_count = 8;

        steel_ref_col_convex_shape_desc box_desc;
        box_desc.kind = STEEL_REF_COL_CONVEX_BOX;
        box_desc.size = v3(0.5f, 0.5f, 0.5f);
        box_desc.hull_vertices = NULL;
        box_desc.hull_vertex_count = 0;

        int32_t fail_kind = 0;
        steel_ref_col_convex_shape* v_hull = steel_ref_col_convex_validate(&hull_desc, 0, &fail_kind, &err);
        CHECK(v_hull != NULL && fail_kind == STEEL_REF_COL_CONVEX_FAIL_NONE);

        float pdist = 0.0f;
        steel_ref_vec3 pgrad = v3(0.0f, 0.0f, 0.0f);
        steel_ref_vec3 query_pt = v3(0.0f, 0.0f, 0.9f);
        CHECK(steel_ref_col_convex_point_distance(v_hull, query_pt, &pdist, &pgrad));
        CHECK_NEAR(pdist, 0.4f, 1e-3);
        CHECK_NEAR(pgrad.z, 1.0f, 1e-3);

        steel_ref_transform pa = xf(v3(0.0f, 0.0f, 0.0f), q_id());
        steel_ref_transform pb = xf(v3(0.0f, 0.0f, 0.95f), q_id());
        steel_ref_col_convex_options copt;
        steel_ref_col_convex_options_init(&copt);
        steel_ref_col_convex_manifold manifold;

        CHECK(steel_ref_col_convex_query(&box_desc, pa, &hull_desc, pb, &copt, &manifold, &fail_kind, &err));
        CHECK(fail_kind == STEEL_REF_COL_CONVEX_FAIL_NONE);
        CHECK(manifold.signed_distance < 0.0f);
        CHECK(manifold.contact_count >= 4);

        steel_ref_col_convex_shape_destroy(v_hull);
    }

    /* Contact reduction C99 API (now in steel_ref.h) */
    {
        steel_ref_reducible_contact rc[6];
        for (int i = 0; i < 6; ++i) {
            rc[i].index = i;
            rc[i].world = 0;
            rc[i].body_a = 0;
            rc[i].body_b = 1;
            rc[i].shape_a = 0;
            rc[i].shape_b = 1 + (i % 3);
            rc[i].reduction_group_a = 0;
            rc[i].reduction_group_b = 0;
            rc[i].point_a = v3((float)(i % 3) * 0.1f, (float)(i / 3) * 0.1f, 0.0f);
            rc[i].point_b = rc[i].point_a;
            rc[i].normal = v3(0.0f, 0.0f, 1.0f);
            rc[i].gap = -0.01f;
        }
        steel_ref_vec3 bpos[2] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.5f}};
        int32_t out_idx[6];
        int32_t kept = steel_ref_reduce_contact_indices(
            STEEL_REF_REDUCTION_SUPPORT_POLYGON, rc, 6, 0.1f, bpos, 2, (float)NAN, out_idx, 6);
        CHECK(kept <= 4 && kept >= 3);
    }
}

/* ── Solver Model Builders ──────────────────────────────────────────────── */

/*
 * Build a 2-world uniform model:
 * Each world w in {0, 1}:
 *   - Articulation (w*2 + 0): 2-link revolute chain (bodies w*3 + 0, w*3 + 1; 2 coords, 2 DOFs)
 *   - Articulation (w*2 + 1): 1 free box on ground (body w*3 + 2; 7 coords, 6 DOFs)
 *   - Ground enabled
 *   - Optional mimic (link 1 follows link 0 with scale 0.5)
 *   - Optional closure (pinning free box to world)
 */
static steel_ref_model* build_two_world_model(bool with_closure, bool with_mimic) {
    steel_ref_model* m = steel_ref_model_create();
    CHECK(m != NULL);

    const int32_t world_art_start[3]   = {0, 2, 4};
    const int32_t world_body_start[3]  = {0, 3, 6};
    const int32_t world_joint_start[3] = {0, 3, 6};
    const int32_t world_coord_start[3] = {0, 9, 18};
    const int32_t world_dof_start[3]   = {0, 8, 16};

    const int32_t art_joint_start[5]   = {0, 2, 3, 5, 6};
    const int32_t art_dof_start[5]     = {0, 2, 8, 10, 16};
    const int32_t art_world[4]         = {0, 0, 1, 1};
    const int32_t art_dof_count[4]     = {2, 6, 2, 6};
    const int32_t art_root_is_free[4]  = {0, 1, 0, 1};

    const int32_t joint_q_start[7]     = {0, 1, 2, 9, 10, 11, 18};
    const int32_t joint_qd_start[7]    = {0, 1, 2, 8, 9, 10, 16};

    CHECK(steel_ref_model_set_counts_and_csr(
        m, 2, 4, 6, 6, 18, 16, true,
        world_art_start, world_body_start, world_joint_start,
        world_coord_start, world_dof_start,
        art_joint_start, art_dof_start, art_world, art_dof_count, art_root_is_free,
        joint_q_start, joint_qd_start) == STEEL_REF_OK);

    CHECK(steel_ref_model_set_gravity(m, v3(0.0f, 0.0f, -9.81f)) == STEEL_REF_OK);
    CHECK(steel_ref_model_set_ground(m, true, 0.8f, 0.0f, v2(0.0f, 0.0f), 0.0f, 0.0f, (float)NAN) == STEEL_REF_OK);

    float init_q[18];
    float init_qd[16];
    float init_tpos[16];
    float init_tvel[16];
    memset(init_q, 0, sizeof(init_q));
    memset(init_qd, 0, sizeof(init_qd));
    memset(init_tpos, 0, sizeof(init_tpos));
    memset(init_tvel, 0, sizeof(init_tvel));

    for (int32_t w = 0; w < 2; ++w) {
        const int32_t a_chain = w * 2;
        const int32_t a_box   = w * 2 + 1;
        const int32_t b0      = w * 3 + 0;
        const int32_t b1      = w * 3 + 1;
        const int32_t b2      = w * 3 + 2;
        const int32_t d_base  = w * 8;
        const int32_t q_base  = w * 9;

        CHECK(steel_ref_model_set_joint(
            m, b0, STEEL_REF_JOINT_REVOLUTE, -1, b0, -1, a_chain,
            xf(v3(-2.0f, 0.0f, 4.0f), q_id()), xf_id(), v3(0.0f, 1.0f, 0.0f),
            0, q_id(), 0.0f, 0.0f) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_joint(
            m, b1, STEEL_REF_JOINT_REVOLUTE, b0, b1, b0, a_chain,
            xf(v3(0.0f, 0.0f, -1.0f), q_id()), xf_id(), v3(0.0f, 1.0f, 0.0f),
            0, q_id(), 0.0f, 0.0f) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_joint(
            m, b2, STEEL_REF_JOINT_FREE, -1, b2, -1, a_box,
            xf_id(), xf_id(), v3(1.0f, 0.0f, 0.0f),
            0, q_id(), 0.0f, 0.0f) == STEEL_REF_OK);

        CHECK(steel_ref_model_set_dof(
            m, d_base + 0, v3(0.0f, 1.0f, 0.0f), 0.02f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f,
            0.0f, 0.0f, HUGE_VALF, false, -HUGE_VALF, HUGE_VALF, HUGE_VALF) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_dof(
            m, d_base + 1, v3(0.0f, 1.0f, 0.0f), 0.02f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f,
            0.0f, 0.0f, HUGE_VALF, false, -HUGE_VALF, HUGE_VALF, HUGE_VALF) == STEEL_REF_OK);

        CHECK(steel_ref_model_set_body(
            m, b0, w, 1.5f, v3(0.1f, 0.1f, 0.1f), v3(0.0f, 0.0f, -0.5f),
            STEEL_REF_SHAPE_SPHERE, v3(0.12f, 0.0f, 0.0f), 0.6f, 0.0f) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_body(
            m, b1, w, 2.0f, v3(0.1f, 0.1f, 0.1f), v3(0.0f, 0.0f, -0.5f),
            STEEL_REF_SHAPE_SPHERE, v3(0.12f, 0.0f, 0.0f), 0.6f, 0.0f) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_body(
            m, b2, w, 3.0f, v3(0.15f, 0.15f, 0.15f), v3(0.0f, 0.0f, 0.0f),
            STEEL_REF_SHAPE_BOX, v3(0.25f, 0.25f, 0.25f), 0.8f, 0.0f) == STEEL_REF_OK);

        init_q[q_base + 0] = with_mimic ? (0.25f + 0.1f * (float)w) : 0.0f;
        init_q[q_base + 1] = with_mimic ? (0.5f * init_q[q_base + 0]) : 0.0f;
        init_q[q_base + 2 + 0] = 1.5f;
        init_q[q_base + 2 + 1] = 0.0f;
        init_q[q_base + 2 + 2] = 0.25f;
        init_q[q_base + 2 + 3] = 0.0f;
        init_q[q_base + 2 + 4] = 0.0f;
        init_q[q_base + 2 + 5] = 0.0f;
        init_q[q_base + 2 + 6] = 1.0f;

        if (with_mimic) {
            CHECK(steel_ref_model_add_mimic(
                m, d_base + 1, d_base + 0, q_base + 1, q_base + 0, 0.0f, 0.5f, true) == STEEL_REF_OK);
        }
        if (with_closure) {
            CHECK(steel_ref_model_add_closure(
                m, w, -1, b2, v3(1.5f, 0.0f, 0.25f), v3(0.0f, 0.0f, 0.0f),
                q_id(), 0, true, v3(0.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 0.0f),
                0.0f, 0.0f, HUGE_VALF, 0, 0) == STEEL_REF_OK);
        }
    }

    CHECK(steel_ref_model_set_initial_state(m, init_q, 18, init_qd, init_tpos, init_tvel, 16) == STEEL_REF_OK);
    return m;
}

static steel_ref_model* build_single_free_sphere_model(float init_z, float radius, bool ground_enabled) {
    steel_ref_model* m = steel_ref_model_create();
    CHECK(m != NULL);

    const int32_t world_art_start[2]   = {0, 1};
    const int32_t world_body_start[2]  = {0, 1};
    const int32_t world_joint_start[2] = {0, 1};
    const int32_t world_coord_start[2] = {0, 7};
    const int32_t world_dof_start[2]   = {0, 6};

    const int32_t art_joint_start[2]   = {0, 1};
    const int32_t art_dof_start[2]     = {0, 6};
    const int32_t art_world[1]         = {0};
    const int32_t art_dof_count[1]     = {6};
    const int32_t art_root_is_free[1]  = {1};

    const int32_t joint_q_start[2]     = {0, 7};
    const int32_t joint_qd_start[2]    = {0, 6};

    CHECK(steel_ref_model_set_counts_and_csr(
        m, 1, 1, 1, 1, 7, 6, true,
        world_art_start, world_body_start, world_joint_start,
        world_coord_start, world_dof_start,
        art_joint_start, art_dof_start, art_world, art_dof_count, art_root_is_free,
        joint_q_start, joint_qd_start) == STEEL_REF_OK);

    CHECK(steel_ref_model_set_gravity(m, v3(0.0f, 0.0f, -9.81f)) == STEEL_REF_OK);
    CHECK(steel_ref_model_set_ground(m, ground_enabled, 0.8f, 0.0f, v2(0.0f, 0.0f), 0.0f, 0.0f, (float)NAN) == STEEL_REF_OK);
    CHECK(steel_ref_model_set_joint(
        m, 0, STEEL_REF_JOINT_FREE, -1, 0, -1, 0,
        xf_id(), xf_id(), v3(1.0f, 0.0f, 0.0f), 0, q_id(), 0.0f, 0.0f) == STEEL_REF_OK);
    CHECK(steel_ref_model_set_body(
        m, 0, 0, 1.5f, v3(0.06f, 0.06f, 0.06f), v3(0.0f, 0.0f, 0.0f),
        STEEL_REF_SHAPE_SPHERE, v3(radius, 0.0f, 0.0f), 0.8f, 0.0f) == STEEL_REF_OK);

    float init_q[7] = {0.0f, 0.0f, init_z, 0.0f, 0.0f, 0.0f, 1.0f};
    float zeros[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(steel_ref_model_set_initial_state(m, init_q, 7, zeros, zeros, zeros, 6) == STEEL_REF_OK);
    return m;
}

#ifdef STEEL_REF_HAVE_TOOLS
typedef struct c_hook_counter {
    int calls;
} c_hook_counter;

static int32_t fk_stage_hook_cb(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt,
    void* user_ctx
) {
    c_hook_counter* counter = (c_hook_counter*)user_ctx;
    (void)dt;
    if (counter != NULL) {
        counter->calls += 1;
    }
    steel_ref_forward_kinematics(solver, state->q);
    return STEEL_REF_OK;
}
#endif

/* ── Solver C99 Full API Test ───────────────────────────────────────────── */

static void test_full_c_api_with_closure_and_mimic(void) {
    printf("Running test_full_c_api_with_closure_and_mimic...\n");
    steel_ref_model* m = build_two_world_model(true, true);

    steel_ref_solver_config cfg;
    steel_ref_solver_config_init(&cfg);
    cfg.capacity.max_rows_per_world = 128;
    cfg.options.iterations = 20;
    cfg.options.contact_warmstart = true;
    cfg.options.closure_warmstart = true;

    steel_ref_error err;
    steel_ref_error_clear(&err);

    /* strict_validation = true rejects body_parent_f on a model with closures at create() */
    cfg.options.observables = STEEL_REF_OBSERVE_BODY_PARENT_FORCE;
    cfg.strict_validation = true;
    steel_ref_solver* rejected = steel_ref_solver_create(m, &cfg, &err);
    CHECK(rejected == NULL);
    CHECK(err.code == STEEL_REF_UNSUPPORTED);
    CHECK(err.message[0] != '\0');

    /* strict_validation = false accepts create() and defers validation to step() */
    {
        cfg.strict_validation = false;
        steel_ref_error_clear(&err);
        steel_ref_solver* deferred = steel_ref_solver_create(m, &cfg, &err);
        CHECK(deferred != NULL);
        CHECK(err.code == STEEL_REF_OK);

        double t_def = 0.0;
        float q_def[18], qd_def[16], tp_def[16], tv_def[16], at_def[16];
        memset(q_def, 0, sizeof(q_def));
        memset(qd_def, 0, sizeof(qd_def));
        memset(tp_def, 0, sizeof(tp_def));
        memset(tv_def, 0, sizeof(tv_def));
        memset(at_def, 0, sizeof(at_def));
        q_def[8] = 1.0f;
        q_def[17] = 1.0f;

        steel_ref_state_view sv_def;
        sv_def.time = &t_def;
        sv_def.q = q_def;
        sv_def.qd = qd_def;
        sv_def.target_pos = tp_def;
        sv_def.target_vel = tv_def;
        sv_def.applied_tau = at_def;
        sv_def.body_wrenches = NULL;
        sv_def.coord_count = 18;
        sv_def.dof_count = 16;
        sv_def.body_count = 0;

        CHECK(steel_ref_step(deferred, &sv_def, 1.0f / 120.0f, true, &err) == STEEL_REF_UNSUPPORTED);
        CHECK(err.code == STEEL_REF_UNSUPPORTED);
        CHECK(err.message[0] != '\0');
        steel_ref_solver_destroy(deferred);
    }

    /* Create valid solver with contact force observable */
    cfg.strict_validation = true;
    cfg.options.observables = STEEL_REF_OBSERVE_CONTACT_FORCE;
    steel_ref_error_clear(&err);
    steel_ref_solver* solver = steel_ref_solver_create(m, &cfg, &err);
    CHECK(solver != NULL);
    CHECK(err.code == STEEL_REF_OK);

    double sim_time = 0.0;
    float q[18];
    float qd[16];
    float tpos[16];
    float tvel[16];
    float atau[16];
    memset(q, 0, sizeof(q));
    memset(qd, 0, sizeof(qd));
    memset(tpos, 0, sizeof(tpos));
    memset(tvel, 0, sizeof(tvel));
    memset(atau, 0, sizeof(atau));

    q[0] = 0.25f; q[1] = 0.125f;
    q[2] = 1.5f;  q[4] = 0.25f; q[8] = 1.0f;
    q[9] = 0.35f; q[10] = 0.175f;
    q[11] = 1.5f; q[13] = 0.25f; q[17] = 1.0f;

    steel_ref_state_view sv;
    sv.time = &sim_time;
    sv.q = q;
    sv.qd = qd;
    sv.target_pos = tpos;
    sv.target_vel = tvel;
    sv.applied_tau = atau;
    sv.body_wrenches = NULL;
    sv.coord_count = 18;
    sv.dof_count = 16;
    sv.body_count = 0;

    const float dt = 1.0f / 120.0f;
    for (int step = 0; step < 30; ++step) {
        CHECK(steel_ref_step(solver, &sv, dt, true, &err) == STEEL_REF_OK);
    }

    CHECK(steel_ref_get_step_counter(solver) == 30);
    CHECK(steel_ref_check_constraint_capacity(solver) == STEEL_REF_OK);
    CHECK(steel_ref_broken_closure_count(solver) == 0);

    /* Mimic constraint should keep q[1] ~= 0.5 * q[0] and q[10] ~= 0.5 * q[9] */
    CHECK_NEAR(q[1], 0.5f * q[0], 0.02f);
    CHECK_NEAR(q[10], 0.5f * q[9], 0.02f);

    /* Inspect zero-copy buffers (steel_ref_internal.h) */
    int32_t body_n = 0;
    const steel_ref_transform* bq = steel_ref_get_body_q(solver, &body_n);
    CHECK(bq != NULL && body_n == 6);
    CHECK_NEAR(bq[2].pos.x, 1.5f, 0.05f);
    CHECK_NEAR(bq[5].pos.x, 1.5f, 0.05f);

    int32_t com_n = 0;
    const steel_ref_vec3* coms = steel_ref_get_body_com_world(solver, &com_n);
    CHECK(coms != NULL && com_n == 6);

    int32_t dim0 = 0, dim1 = 0;
    const float* H0 = steel_ref_get_H_ptr(solver, 0, &dim0);
    const float* L0 = steel_ref_get_L_ptr(solver, 0, &dim1);
    CHECK(H0 != NULL && L0 != NULL && dim0 == 2 && dim1 == 2);
    CHECK(H0[0] > 0.0f && H0[3] > 0.0f);
    CHECK(L0[0] > 0.0f && L0[3] > 0.0f);
    CHECK_NEAR(L0[0] * L0[0], H0[0], 1e-4f);
    CHECK_NEAR(L0[2] * L0[0], H0[2], 1e-4f);
    CHECK_NEAR(L0[2] * L0[2] + L0[3] * L0[3], H0[3], 1e-4f);

    /* Mutable row view */
    steel_ref_row_view_mut rv0;
    CHECK(steel_ref_get_row_view_mut(solver, 0, &rv0) == STEEL_REF_OK);
    CHECK(rv0.count_ptr != NULL && *rv0.count_ptr > 0);
    CHECK(rv0.J != NULL && rv0.Y != NULL && rv0.diag != NULL && rv0.lambda != NULL && rv0.type != NULL);

    /* Contact forces, body awake, timings, world body states, debug snapshot */
    int32_t cf_count = 0;
    const steel_ref_contact_force* cfs = steel_ref_get_contact_forces(solver, &cf_count);
    CHECK(cfs != NULL && cf_count > 0);
    int w0_hits = 0, w1_hits = 0;
    for (int32_t i = 0; i < cf_count; ++i) {
        if (cfs[i].world == 0) w0_hits += 1;
        if (cfs[i].world == 1) w1_hits += 1;
    }
    CHECK(w0_hits > 0 && w1_hits > 0);

    uint8_t awake[6];
    CHECK(steel_ref_get_body_awake(solver, awake, 6) == 6);
    for (int i = 0; i < 6; ++i) CHECK(awake[i] == 1);

    steel_ref_stage_timings timings;
    memset(&timings, 0, sizeof(timings));
    steel_ref_get_timings(solver, &timings);
    CHECK(timings.total > 0.0);

    steel_ref_body_state bstates[6];
    CHECK(steel_ref_get_world_body_states(solver, &sv, bstates, 6) == 6);
    CHECK_NEAR(bstates[2].pose.pos.x, bq[2].pos.x, 1e-5f);

    steel_ref_debug_snapshot_view dview;
    steel_ref_debug_snapshot* dsnap = steel_ref_debug_snapshot_capture(solver, &sv, 0, &dview);
    CHECK(dsnap != NULL);
    CHECK(dview.row_count == *rv0.count_ptr && dview.dof_count == 8);
    CHECK(dview.jacobian != NULL && dview.response != NULL && dview.diagonal != NULL);
    steel_ref_debug_snapshot_destroy(dsnap);

    /* Individual stage entry points */
    steel_ref_forward_kinematics(solver, q);
    steel_ref_update_body_motion(solver, &sv);
    steel_ref_inverse_dynamics(solver, &sv, dt);
    steel_ref_compute_tau(solver, &sv, dt);
    steel_ref_mass_matrix(solver, NULL, 0);
    steel_ref_factorize(solver, NULL, 0);
    {
        float rhs[2] = {1.0f, -0.5f};
        float x[2] = {1.0f, -0.5f};
        steel_ref_solve_in_place(solver, 0, x);
        CHECK_NEAR(H0[0] * x[0] + H0[1] * x[1], rhs[0], 1e-4f);
        CHECK_NEAR(H0[2] * x[0] + H0[3] * x[1], rhs[1], 1e-4f);
    }
    steel_ref_predictor(solver, &sv, dt);
    steel_ref_collide(solver, dt);
    steel_ref_build_rows(solver, &sv, dt);
    steel_ref_compute_responses(solver, dt);
    steel_ref_compute_rhs(solver, dt);
    steel_ref_gs_solve(solver, 0, 12, 4, false, false, dt);
    steel_ref_gs_solve(solver, 1, 12, 4, false, false, dt);
    {
        int32_t v_n = 0;
        const float* v_out = steel_ref_get_v_out(solver, &v_n);
        CHECK(v_out != NULL && v_n == 16);
        steel_ref_integrate(solver, &sv, v_out, v_out, dt);
    }

    /* Snapshot / restore bitwise replay */
    steel_ref_snapshot* snap = steel_ref_snapshot_capture(solver, &sv, NULL, 0);
    CHECK(snap != NULL);

    for (int step = 0; step < 15; ++step) {
        CHECK(steel_ref_step(solver, &sv, dt, true, &err) == STEEL_REF_OK);
    }
    float ref_q[18];
    float ref_qd[16];
    double ref_time = sim_time;
    memcpy(ref_q, q, sizeof(q));
    memcpy(ref_qd, qd, sizeof(qd));

    /* Scramble state & step */
    q[0] += 0.4f;
    qd[0] -= 1.0f;
    for (int step = 0; step < 5; ++step) {
        CHECK(steel_ref_step(solver, &sv, dt, true, &err) == STEEL_REF_OK);
    }

    /* Restore and replay 15 steps -> exact bitwise match */
    CHECK(steel_ref_snapshot_restore(solver, snap, &sv, NULL, 0) == STEEL_REF_OK);
    for (int step = 0; step < 15; ++step) {
        CHECK(steel_ref_step(solver, &sv, dt, true, &err) == STEEL_REF_OK);
    }
    CHECK(sim_time == ref_time);
    CHECK(memcmp(q, ref_q, sizeof(q)) == 0);
    CHECK(memcmp(qd, ref_qd, sizeof(qd)) == 0);
    steel_ref_snapshot_destroy(snap);

    /* Branch world 0 -> world 1 and verify bitwise parity after stepping */
    {
        const int32_t target_w = 1;
        CHECK(steel_ref_branch(solver, &sv, 0, &target_w, 1) == STEEL_REF_OK);
        for (int step = 0; step < 10; ++step) {
            CHECK(steel_ref_step(solver, &sv, dt, true, &err) == STEEL_REF_OK);
        }
        CHECK(memcmp(&q[0], &q[9], 9 * sizeof(float)) == 0);
        CHECK(memcmp(&qd[0], &qd[8], 8 * sizeof(float)) == 0);
    }

    steel_ref_solver_destroy(solver);
    steel_ref_model_destroy(m);
}

/* ── P1 #3 UBSan Alignment & Shared-Registry Collision -> Solver Pipeline ─ */

typedef struct misaligned_contact_holder {
    uint32_t pad; /* forces offset 4 (4 mod 16) — valid for 4-byte-aligned C struct, would UB on alignas(16)! */
    steel_ref_contact_record rec;
    steel_ref_contact_material mat;
} misaligned_contact_holder;

static void test_shared_registry_and_p1_3_alignment_ubsan(void) {
    printf("Running test_shared_registry_and_p1_3_alignment_ubsan...\n");

    CHECK(sizeof(steel_ref_contact_record) == 64u);
    CHECK(sizeof(steel_ref_contact_material) == 8u);
    CHECK(offsetof(misaligned_contact_holder, rec) == 4u);

    /* Heap allocation is >= 8-byte (16-byte on macOS) aligned, so &holder->rec is guaranteed
     * 4-byte aligned and NOT 16-byte aligned (4 mod 16 or 12 mod 16). */
    misaligned_contact_holder* holder = (misaligned_contact_holder*)malloc(sizeof(misaligned_contact_holder));
    CHECK(holder != NULL);
    memset(holder, 0, sizeof(*holder));
    CHECK(((uintptr_t)&holder->rec) % 4u == 0u);
    CHECK(((uintptr_t)&holder->rec) % 16u != 0u);

    /* Build collision scene: body 0 = dynamic sphere (r = 0.25) at z = 0.25, body 1 = static plane at z = 0 */
    steel_ref_col_scene* cscene = steel_ref_col_scene_create();
    CHECK(cscene != NULL);
    steel_ref_col_settings cset;
    steel_ref_col_settings_init(&cset);
    cset.collision_margin = 0.02f;
    CHECK(steel_ref_col_scene_set_settings(cscene, &cset) == STEEL_REF_OK);

    CHECK(steel_ref_col_scene_add_body(cscene, true, v3(0.0f, 0.0f, 0.25f), q_id()) == 0);
    CHECK(steel_ref_col_scene_add_body(cscene, false, v3(0.0f, 0.0f, 0.0f), q_id()) == 1);

    steel_ref_col_collider_desc c_sph;
    steel_ref_col_collider_desc_init(&c_sph);
    c_sph.body = 0;
    c_sph.shape = STEEL_REF_COL_SHAPE_SPHERE;
    c_sph.size = v3(0.5f, 0.0f, 0.0f); /* diameter 0.5 => radius 0.25 */
    CHECK(steel_ref_col_scene_add_collider(cscene, &c_sph) == 0);

    steel_ref_col_collider_desc c_plane;
    steel_ref_col_collider_desc_init(&c_plane);
    c_plane.body = 1;
    c_plane.shape = STEEL_REF_COL_SHAPE_INFINITE_PLANE;
    c_plane.is_infinite_plane = true;
    CHECK(steel_ref_col_scene_add_collider(cscene, &c_plane) == 1);

    /* One unified steel_ref_registry shared across BOTH producer AND solver! */
    steel_ref_registry* shared_reg = steel_ref_registry_create();
    CHECK(shared_reg != NULL);

    custom_sphere_ctx col_ctx;
    col_ctx.call_count = 0;
    col_ctx.perturb = 0.0f;
    CHECK(steel_ref_col_registry_register_shape_pair(
              shared_reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
              c_sphere_sphere_hook, &col_ctx, "shared_reg_sphere") == STEEL_REF_OK);
    steel_ref_col_registry_enable_verifier(shared_reg, true, 1e-4, 1e-4, true);

#ifdef STEEL_REF_HAVE_TOOLS
    c_hook_counter solver_fk_ctr;
    solver_fk_ctr.calls = 0;
    CHECK(steel_ref_registry_register_stage_hook(
              shared_reg, STEEL_REF_STAGE_FORWARD_KINEMATICS, fk_stage_hook_cb, &solver_fk_ctr) == STEEL_REF_OK);
    steel_ref_registry_enable_verifier(shared_reg, true, 1e-5, 1e-4, true);
#endif

    steel_ref_error err;
    steel_ref_error_clear(&err);
    steel_ref_col_producer* prod = steel_ref_col_producer_create(
        cscene, STEEL_REF_COL_GROUP_RULE_SCENE, NULL, 0, NULL, 0, shared_reg, &err);
    CHECK(prod != NULL);

    /* Build matching external-only solver sharing the SAME steel_ref_registry */
    steel_ref_model* smodel = build_single_free_sphere_model(0.25f, 0.25f, false);
    const int32_t body_of_shape[2] = {0, -1};
    CHECK(steel_ref_model_set_contact_shape_map(
              smodel, body_of_shape, 2, false, NULL, 0, NULL, 0, NULL, 0, -1) == STEEL_REF_OK);

    steel_ref_solver_config cfg;
    steel_ref_solver_config_init(&cfg);
    cfg.contact_storage = STEEL_REF_STORAGE_EXTERNAL_ONLY;
    cfg.options.iterations = 20;
    cfg.options.friction_model = STEEL_REF_FRICTION_POINT;
    cfg.options.observables = STEEL_REF_OBSERVE_CONTACT_FORCE;
    cfg.registry = shared_reg;

    steel_ref_solver* solver = steel_ref_solver_create(smodel, &cfg, &err);
    CHECK(solver != NULL);

    double sim_time = 0.0;
    float q[7] = {0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f};
    float qd[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float zeros[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    steel_ref_state_view sv;
    sv.time = &sim_time;
    sv.q = q;
    sv.qd = qd;
    sv.target_pos = zeros;
    sv.target_vel = zeros;
    sv.applied_tau = zeros;
    sv.body_wrenches = NULL;
    sv.coord_count = 7;
    sv.dof_count = 6;
    sv.body_count = 0;

    const float dt = 1.0f / 120.0f;
    for (int step = 0; step < 10; ++step) {
        steel_ref_body_pose pose;
        memset(&pose, 0, sizeof(pose));
        pose.body = 0;
        pose.position = v3(q[0], q[1], q[2]);
        pose.rotation.x = q[3];
        pose.rotation.y = q[4];
        pose.rotation.z = q[5];
        pose.rotation.w = q[6];
        pose.linear_velocity = v3(qd[0], qd[1], qd[2]);
        pose.angular_velocity = v3(qd[3], qd[4], qd[5]);

        int32_t count = 0;
        int32_t cand_count = 0;
        /* Writes directly into 4-byte-aligned (non-16-byte-aligned) holder->rec & holder->mat! */
        CHECK(steel_ref_col_producer_detect(
                  prod, &pose, 1, 1, (float)NAN, (float)NAN,
                  &holder->rec, &holder->mat, &count, &cand_count, &err) == STEEL_REF_OK);
        CHECK(count == 1 && cand_count == 1);

        /* Feeds the 4-byte-aligned record/material straight into solver via steel_ref_contact_stream! */
        steel_ref_contact_stream stream;
        stream.records = &holder->rec;
        stream.materials = &holder->mat;
        stream.count = count;
        stream.candidate_count = cand_count;
        CHECK(steel_ref_step_with_contacts(solver, &sv, &stream, dt, &err) == STEEL_REF_OK);
    }

    /* Sphere remains supported on plane z = 0 at z ~= 0.25 */
    CHECK_NEAR(q[2], 0.25f, 5e-3f);
    CHECK_NEAR(qd[2], 0.0f, 5e-2f);
    CHECK(steel_ref_col_registry_verifier_failure_count(shared_reg) == 0u);
#ifdef STEEL_REF_HAVE_TOOLS
    CHECK(solver_fk_ctr.calls == 10);
    CHECK(steel_ref_registry_verifier_report_count(shared_reg) == 10u);
    CHECK(steel_ref_registry_verifier_failure_count(shared_reg) == 0u);
#endif

    steel_ref_solver_destroy(solver);
    steel_ref_model_destroy(smodel);
    steel_ref_col_producer_destroy(prod);
    steel_ref_registry_destroy(shared_reg);
    steel_ref_col_scene_destroy(cscene);
    free(holder);
}

/* ── Body Parent Forces & Optional Tools C99 API Tests ──────────────────── */

static void test_c_api_body_parent_forces_and_tools(void) {
    printf("Running test_c_api_body_parent_forces_and_tools...\n");
    steel_ref_model* m = build_two_world_model(false, false);

    steel_ref_solver_config cfg;
    steel_ref_solver_config_init(&cfg);
    cfg.options.iterations = 24;
    cfg.options.observables = STEEL_REF_OBSERVE_CONTACT_FORCE | STEEL_REF_OBSERVE_BODY_PARENT_FORCE;

    const float dt = 1.0f / 120.0f;
    steel_ref_error err;
    steel_ref_error_clear(&err);

#ifdef STEEL_REF_HAVE_TOOLS
    /* 1. C99 Tracing & Codegen API (runtime-dt) */
    steel_ref_tape* fk_tape = steel_ref_trace_articulation_fk(m, 0);
    CHECK(fk_tape != NULL);
    CHECK(steel_ref_tape_node_count(fk_tape) > 0u);
    /* 2 links: 3*2 pos + 4*2 rot + 3*2 com + 3 origin = 23 outputs */
    CHECK(steel_ref_tape_output_count(fk_tape) == 23u);

    steel_ref_tape* dyn_tape = steel_ref_trace_articulation_dynamics(m, &cfg.options, 0);
    CHECK(dyn_tape != NULL);
    CHECK(steel_ref_tape_node_count(dyn_tape) > 0u);
    /* 2 links, 2 DOFs: 6 pos + 8 rot + 6 com + 4 H + 4 L + 2 tau + 2 v_hat = 32 outputs */
    CHECK(steel_ref_tape_output_count(dyn_tape) == 32u);

    /* Emit Cpp20, MetalSL, and Cuda code via two-pass size query */
    {
        const int32_t targets[3] = {
            STEEL_REF_CODEGEN_CPP20,
            STEEL_REF_CODEGEN_METAL_SL,
            STEEL_REF_CODEGEN_CUDA
        };
        const char* fn_names[3] = {"chain2_cpp", "chain2_msl", "chain2_cuda"};
        const char* expected_tokens[3] = {"extern \"C\"", "device", "__device__"};

        for (int t = 0; t < 3; ++t) {
            size_t len = steel_ref_tape_emit_code(dyn_tape, fn_names[t], targets[t], true, NULL, 0);
            CHECK(len > 100u);
            char* buf = (char*)malloc(len + 1u);
            CHECK(buf != NULL);
            if (buf != NULL) {
                size_t written = steel_ref_tape_emit_code(dyn_tape, fn_names[t], targets[t], true, buf, len + 1u);
                CHECK(written == len);
                CHECK(buf[len] == '\0');
                CHECK(strstr(buf, fn_names[t]) != NULL);
                CHECK(strstr(buf, expected_tokens[t]) != NULL);
                CHECK(strstr(buf, "in_dt") != NULL);
                free(buf);
            }
        }
    }

    steel_ref_tape_destroy(fk_tape);
    steel_ref_tape_destroy(dyn_tape);

    /* 2. C99 Registry: register baked articulation by morphology hash + enable verifier */
    {
        steel_ref_registry* reg = steel_ref_registry_create();
        CHECK(reg != NULL);
        CHECK(steel_ref_registry_register_baked_articulation(reg, m, &cfg.options, 0, true) == STEEL_REF_OK);
        steel_ref_registry_enable_verifier(reg, true, 1e-4, 1e-3, false);

        steel_ref_solver_config baked_cfg = cfg;
        baked_cfg.options.observables = STEEL_REF_OBSERVE_CONTACT_FORCE;
        baked_cfg.registry = reg;

        steel_ref_solver* baked_solver = steel_ref_solver_create(m, &baked_cfg, &err);
        CHECK(baked_solver != NULL);

        double sim_time = 0.0;
        float q[18], qd[16], tpos[16], tvel[16], atau[16];
        memset(q, 0, sizeof(q));
        memset(qd, 0, sizeof(qd));
        memset(tpos, 0, sizeof(tpos));
        memset(tvel, 0, sizeof(tvel));
        memset(atau, 0, sizeof(atau));
        q[0] = 0.3f;  q[1] = -0.2f;
        q[2] = 1.5f;  q[4] = 0.25f; q[8] = 1.0f;
        q[9] = -0.2f; q[10] = 0.4f;
        q[11] = 1.5f; q[13] = 0.25f; q[17] = 1.0f;

        steel_ref_state_view sv;
        sv.time = &sim_time;
        sv.q = q;
        sv.qd = qd;
        sv.target_pos = tpos;
        sv.target_vel = tvel;
        sv.applied_tau = atau;
        sv.body_wrenches = NULL;
        sv.coord_count = 18;
        sv.dof_count = 16;
        sv.body_count = 0;

        for (int step = 0; step < 10; ++step) {
            CHECK(steel_ref_step(baked_solver, &sv, dt, true, &err) == STEEL_REF_OK);
        }
        /* Both world 0 art 0 and world 1 art 2 share the morphology hash -> 2 * 10 = 20 verified reports */
        CHECK(steel_ref_registry_verifier_report_count(reg) >= 20u);
        CHECK(steel_ref_registry_verifier_failure_count(reg) == 0u);

        /* Test C99 stage hook registration */
        c_hook_counter hook_ctr;
        hook_ctr.calls = 0;
        CHECK(steel_ref_registry_register_stage_hook(
                  reg, STEEL_REF_STAGE_FORWARD_KINEMATICS, fk_stage_hook_cb, &hook_ctr) == STEEL_REF_OK);
        CHECK(steel_ref_step(baked_solver, &sv, dt, true, &err) == STEEL_REF_OK);
        CHECK(hook_ctr.calls == 1);
        CHECK(steel_ref_registry_verifier_failure_count(reg) == 0u);

        steel_ref_solver_destroy(baked_solver);
        steel_ref_registry_destroy(reg);
    }

    /* 3. P1 #1 C API regression: baked free falling body stepped at dt=0.01 and dt=0.02 */
    {
        steel_ref_model* free_m = build_single_free_sphere_model(2.0f, 0.2f, false);
        steel_ref_solver_config free_cfg;
        steel_ref_solver_config_init(&free_cfg);
        free_cfg.options.angular_damping = 0.0f;

        for (int by_hash = 0; by_hash < 2; ++by_hash) {
            steel_ref_registry* reg = steel_ref_registry_create();
            CHECK(reg != NULL);
            CHECK(steel_ref_registry_register_baked_articulation(
                      reg, free_m, &free_cfg.options, 0, by_hash != 0) == STEEL_REF_OK);
            steel_ref_registry_enable_verifier(reg, true, 1e-5, 1e-4, true);

            free_cfg.registry = reg;
            steel_ref_solver* free_solver = steel_ref_solver_create(free_m, &free_cfg, &err);
            CHECK(free_solver != NULL);

            double t_free = 0.0;
            float q_free[7] = {0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f};
            float qd_free[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float z_free[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            steel_ref_state_view sv_free;
            sv_free.time = &t_free;
            sv_free.q = q_free;
            sv_free.qd = qd_free;
            sv_free.target_pos = z_free;
            sv_free.target_vel = z_free;
            sv_free.applied_tau = z_free;
            sv_free.body_wrenches = NULL;
            sv_free.coord_count = 7;
            sv_free.dof_count = 6;
            sv_free.body_count = 0;

            /* Step at dt = 0.01f -> qd[2] == -0.0981 */
            CHECK(steel_ref_step(free_solver, &sv_free, 0.01f, true, &err) == STEEL_REF_OK);
            CHECK_NEAR(qd_free[2], -0.0981f, 1e-5);

            /* Reset velocity to rest and step SAME baked solver at dt = 0.02f -> qd[2] == -0.1962 */
            memset(qd_free, 0, sizeof(qd_free));
            CHECK(steel_ref_step(free_solver, &sv_free, 0.02f, true, &err) == STEEL_REF_OK);
            CHECK_NEAR(qd_free[2], -0.1962f, 1e-5);

            CHECK(steel_ref_registry_verifier_report_count(reg) == 2u);
            CHECK(steel_ref_registry_verifier_failure_count(reg) == 0u);

            /* P1 live-edit invalidation via C API: double mass, step under zero gravity + 10 N force. */
            {
                steel_ref_vec3 zero_g = {0.0f, 0.0f, 0.0f};
                steel_ref_set_gravity(free_solver, zero_g);
                int32_t body0 = 0;
                steel_ref_vec3 I2 = {0.2f, 0.2f, 0.2f};
                CHECK(steel_ref_set_body_inertia(free_solver, &body0, 1, 2.0f, I2) == STEEL_REF_OK);

                float force_x[6] = {10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                memset(qd_free, 0, sizeof(qd_free));
                sv_free.applied_tau = force_x;
                CHECK(steel_ref_step(free_solver, &sv_free, 0.01f, true, &err) == STEEL_REF_OK);
                /* Stale baked kernel must be bypassed: 10 N / 2 kg * 0.01 s == 0.05 m/s (NOT 0.10). */
                CHECK_NEAR(qd_free[0], 0.05f, 1e-5);
                CHECK(steel_ref_registry_verifier_report_count(reg) == 2u);

                /* Re-bake directly from the solver's live authoritative model and verify. */
                CHECK(steel_ref_registry_register_baked_solver_articulation(
                    reg, free_solver, 0, by_hash != 0) == STEEL_REF_OK);
                memset(qd_free, 0, sizeof(qd_free));
                CHECK(steel_ref_step(free_solver, &sv_free, 0.01f, true, &err) == STEEL_REF_OK);
                CHECK_NEAR(qd_free[0], 0.05f, 1e-5);
                CHECK(steel_ref_registry_verifier_report_count(reg) == 3u);
                CHECK(steel_ref_registry_verifier_failure_count(reg) == 0u);
            }

            steel_ref_solver_destroy(free_solver);
            steel_ref_registry_destroy(reg);
        }

        steel_ref_model_destroy(free_m);
    }

    /* 3b. Tier 1-3 compiler C99 ABI: compilation hash, cost model, rolled step, solver dynamics, staged fission */
    {
        steel_ref_solver* c_solver = steel_ref_solver_create(m, &cfg, &err);
        CHECK(c_solver != NULL);

        steel_ref_bake_config bcfg = steel_ref_bake_config_default();
        CHECK(bcfg.use_reverse_cholesky);
        CHECK(bcfg.loop_rolled_pgs);
        CHECK(bcfg.schedule_live_range);
        CHECK(bcfg.dynamic_mask == STEEL_REF_BAKE_DYNAMIC_NONE);

        uint64_t h1 = steel_ref_solver_world_compilation_hash(c_solver, 0, &bcfg);
        bcfg.dynamic_mask = STEEL_REF_BAKE_DYNAMIC_MASS_INERTIA;
        uint64_t h2 = steel_ref_solver_world_compilation_hash(c_solver, 0, &bcfg);
        CHECK(h1 != 0ULL && h2 != 0ULL && h1 != h2);

        bcfg.dynamic_mask = STEEL_REF_BAKE_DYNAMIC_NONE;
        steel_ref_compilation_decision dec = steel_ref_solver_choose_compilation_plan(c_solver, 64, true, &bcfg);
        CHECK(dec.dofs_per_world == 8);
        CHECK(dec.strategy == STEEL_REF_COMPILE_DYNAMICS_STAGE_1T_PER_WORLD);

        steel_ref_tape* wstep = steel_ref_trace_solver_world_full_step(c_solver, 0, &bcfg);
        CHECK(wstep != NULL);
        steel_ref_tape_stats st;
        steel_ref_tape_get_stats(wstep, &st);
        CHECK(st.total_nodes > 0u);
        CHECK(st.scheduled_peak_live_values <= st.peak_live_values);
        size_t msl_len = steel_ref_tape_emit_metal_world_step(wstep, "c_wstep", 9, 8, true, NULL, 0);
        CHECK(msl_len > 200u);

        /* Negative dimension guards on metal world step emitter */
        CHECK(steel_ref_tape_emit_metal_world_step(wstep, "neg", -1, 8, true, NULL, 0) == 0u);
        CHECK(steel_ref_tape_emit_metal_world_step(wstep, "neg", 9, -1, true, NULL, 0) == 0u);
        CHECK(steel_ref_tape_emit_metal_world_step(NULL, "neg", 9, 8, true, NULL, 0) == 0u);
        steel_ref_tape_destroy(wstep);

        /* Null / OOB guards across C ABI */
        CHECK(steel_ref_solver_world_compilation_hash(NULL, 0, &bcfg) == 0ULL);
        CHECK(steel_ref_solver_world_compilation_hash(c_solver, -1, &bcfg) == 0ULL);
        CHECK(steel_ref_solver_world_compilation_hash(c_solver, 999, &bcfg) == 0ULL);
        CHECK(steel_ref_trace_solver_world_full_step(c_solver, -1, &bcfg) == NULL);
        CHECK(steel_ref_trace_solver_world_full_step(c_solver, 999, &bcfg) == NULL);

        steel_ref_solver_destroy(c_solver);
    }
#endif

    /* 4. Verify steel_ref_get_body_parent_forces on hanging chains in both worlds */
    {
        steel_ref_solver* obs_solver = steel_ref_solver_create(m, &cfg, &err);
        CHECK(obs_solver != NULL);

        double sim_time = 0.0;
        float q[18], qd[16], tpos[16], tvel[16], atau[16];
        memset(q, 0, sizeof(q));
        memset(qd, 0, sizeof(qd));
        memset(tpos, 0, sizeof(tpos));
        memset(tvel, 0, sizeof(tvel));
        memset(atau, 0, sizeof(atau));
        q[2] = 1.5f;  q[4] = 0.25f; q[8] = 1.0f;
        q[11] = 1.5f; q[13] = 0.25f; q[17] = 1.0f;

        steel_ref_state_view sv;
        sv.time = &sim_time;
        sv.q = q;
        sv.qd = qd;
        sv.target_pos = tpos;
        sv.target_vel = tvel;
        sv.applied_tau = atau;
        sv.body_wrenches = NULL;
        sv.coord_count = 18;
        sv.dof_count = 16;
        sv.body_count = 0;

        for (int step = 0; step < 20; ++step) {
            CHECK(steel_ref_step(obs_solver, &sv, dt, true, &err) == STEEL_REF_OK);
        }
        int32_t pf_count = 0;
        const steel_ref_spatial_force* pf = steel_ref_get_body_parent_forces(obs_solver, &pf_count);
        CHECK(pf != NULL && pf_count == 6);
        CHECK_NEAR(pf[0].force.z, (1.5f + 2.0f) * 9.81f, 0.05f);
        CHECK_NEAR(pf[1].force.z, 2.0f * 9.81f, 0.05f);
        CHECK_NEAR(pf[3].force.z, (1.5f + 2.0f) * 9.81f, 0.05f);
        CHECK_NEAR(pf[4].force.z, 2.0f * 9.81f, 0.05f);

        steel_ref_solver_destroy(obs_solver);
    }

    steel_ref_model_destroy(m);
}

/* ── C99 Review Regression Tests (P0.1-P0.5, P1.2, P2) ─────────────────── */

static void test_c_api_review_regressions(void) {
    printf("Running test_c_api_review_regressions...\n");

    /* P0.1: MeshSDF C API validation */
    {
        float coarse_8[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        steel_ref_vec3 verts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        uint32_t tris_ok[3] = {0u, 1u, 2u};
        uint32_t tris_oob[3] = {0u, 1u, 9u};
        uint32_t bad_brick_table[1] = {0u}; /* brick_distances is empty -> OOB */
        int32_t dims[3] = {2, 2, 2};
        int32_t zero_brick_dims[3] = {0, 0, 0};
        int32_t one_brick_dims[3] = {1, 1, 1};
        int32_t coarse_dims[3] = {2, 2, 2};

        /* Valid minimal MeshSDF */
        steel_ref_col_mesh_sdf* valid_sdf = steel_ref_col_mesh_sdf_create(
            v3(0.5f, 0.5f, 0.5f), v3(1.0f, 1.0f, 1.0f), v3(0.0f, 0.0f, 0.0f),
            1.0f, v3(1.0f, 1.0f, 1.0f), dims, zero_brick_dims, coarse_dims,
            coarse_8, 8u, NULL, 0u, NULL, 0u, verts, 3u, tris_ok, 3u, NULL, 0u, NULL, 0u);
        CHECK(valid_sdf != NULL);
        steel_ref_col_mesh_sdf_destroy(valid_sdf);

        /* Non-positive cell size rejected */
        CHECK(steel_ref_col_mesh_sdf_create(
                  v3(0.5f, 0.5f, 0.5f), v3(1.0f, 1.0f, 1.0f), v3(0.0f, 0.0f, 0.0f),
                  1.0f, v3(0.0f, 1.0f, 1.0f), dims, zero_brick_dims, coarse_dims,
                  coarse_8, 8u, NULL, 0u, NULL, 0u, verts, 3u, tris_ok, 3u, NULL, 0u, NULL, 0u) == NULL);

        /* Truncated coarse distances rejected */
        CHECK(steel_ref_col_mesh_sdf_create(
                  v3(0.5f, 0.5f, 0.5f), v3(1.0f, 1.0f, 1.0f), v3(0.0f, 0.0f, 0.0f),
                  1.0f, v3(1.0f, 1.0f, 1.0f), dims, zero_brick_dims, coarse_dims,
                  coarse_8, 4u, NULL, 0u, NULL, 0u, verts, 3u, tris_ok, 3u, NULL, 0u, NULL, 0u) == NULL);

        /* OOB triangle vertex index rejected */
        CHECK(steel_ref_col_mesh_sdf_create(
                  v3(0.5f, 0.5f, 0.5f), v3(1.0f, 1.0f, 1.0f), v3(0.0f, 0.0f, 0.0f),
                  1.0f, v3(1.0f, 1.0f, 1.0f), dims, zero_brick_dims, coarse_dims,
                  coarse_8, 8u, NULL, 0u, NULL, 0u, verts, 3u, tris_oob, 3u, NULL, 0u, NULL, 0u) == NULL);

        /* OOB brick_id rejected */
        CHECK(steel_ref_col_mesh_sdf_create(
                  v3(0.5f, 0.5f, 0.5f), v3(1.0f, 1.0f, 1.0f), v3(0.0f, 0.0f, 0.0f),
                  1.0f, v3(1.0f, 1.0f, 1.0f), dims, one_brick_dims, coarse_dims,
                  coarse_8, 8u, bad_brick_table, 1u, NULL, 0u, verts, 3u, tris_ok, 3u, NULL, 0u, NULL, 0u) == NULL);
    }

    /* P1.2: Collision shape-pair hook re-registration and NULL unregister */
    {
        steel_ref_registry* reg = steel_ref_registry_create();
        CHECK(reg != NULL);
        custom_sphere_ctx ctx1 = {0, 0.0f};
        custom_sphere_ctx ctx2 = {0, 0.0f};
        CHECK(steel_ref_col_registry_register_shape_pair(
                  reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
                  c_sphere_sphere_hook, &ctx1, "h1") == STEEL_REF_OK);
        CHECK(steel_ref_col_registry_register_shape_pair(
                  reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
                  c_sphere_sphere_hook, &ctx2, "h2") == STEEL_REF_OK);
        /* Unregister via NULL fn */
        CHECK(steel_ref_col_registry_register_shape_pair(
                  reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
                  NULL, NULL, NULL) == STEEL_REF_OK);
        steel_ref_registry_destroy(reg);
    }

    /* P0.2, P0.3, P0.4, P2: Authored rotations, joint frames, out-of-order closures, input validation */
    {
        steel_ref_model* m = build_two_world_model(false, false);
        CHECK(m != NULL);

        /* P2: (NULL, count > 0) rejected across model setters */
        CHECK(steel_ref_model_set_exclusions(m, NULL, 1, NULL, 0, false) == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_set_contact_shape_map(m, NULL, 1, false, NULL, 0, NULL, 0, NULL, 0, -1)
              == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_set_contact_shape_materials(m, NULL, 1, NULL, 0, NULL, 0, NULL, 0)
              == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_set_initial_state(m, NULL, 18, NULL, NULL, NULL, 16)
              == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_add_kinematic_rotation(m, -1, xf_id(), v3(0.0f, 0.0f, 1.0f), NULL, 1)
              == STEEL_REF_INVALID_ARGUMENT);

        /* P2: shape_indices bounds check in add_kinematic_rotation */
        int32_t bad_neg = -1;
        int32_t bad_huge = 2000000;
        CHECK(steel_ref_model_add_kinematic_rotation(m, -1, xf_id(), v3(0.0f, 0.0f, 1.0f), &bad_neg, 1)
              == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_add_kinematic_rotation(m, -1, xf_id(), v3(0.0f, 0.0f, 1.0f), &bad_huge, 1)
              == STEEL_REF_INVALID_ARGUMENT);

        /* P2: set_contact_shape_materials(..., NULL, 0, ...) clears previous vectors */
        float gaps[2] = {0.01f, 0.02f};
        CHECK(steel_ref_model_set_contact_shape_materials(m, gaps, 2, NULL, 0, NULL, 0, NULL, 0) == STEEL_REF_OK);
        CHECK(steel_ref_model_set_contact_shape_materials(m, NULL, 0, NULL, 0, NULL, 0, NULL, 0) == STEEL_REF_OK);

        /* P0.2: steel_ref_model_set_authored_body_rotations validation + normalization */
        float bad_zero_rot[24];
        memset(bad_zero_rot, 0, sizeof(bad_zero_rot));
        CHECK(steel_ref_model_set_authored_body_rotations(m, bad_zero_rot, 6) == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_model_set_authored_body_rotations(m, bad_zero_rot, 5) == STEEL_REF_INVALID_ARGUMENT);
        float good_rot[24];
        for (int b = 0; b < 6; ++b) {
            good_rot[b * 4 + 0] = 0.0f;
            good_rot[b * 4 + 1] = 0.0f;
            good_rot[b * 4 + 2] = 0.0f;
            good_rot[b * 4 + 3] = 2.0f; /* non-unit; must be normalized */
        }
        CHECK(steel_ref_model_set_authored_body_rotations(m, good_rot, 6) == STEEL_REF_OK);

        /* P0.3: Out-of-order closures (world 1 first, then world 0) keep valid CSR */
        CHECK(steel_ref_model_add_closure(
                  m, 1, -1, 5, v3(1.5f, 0.0f, 0.25f), v3(0.0f, 0.0f, 0.0f),
                  q_id(), 0, true, v3(0.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 0.0f),
                  0.0f, 0.0f, HUGE_VALF, 0, 0) == STEEL_REF_OK);
        CHECK(steel_ref_model_add_closure(
                  m, 0, -1, 2, v3(1.5f, 0.0f, 0.25f), v3(0.0f, 0.0f, 0.0f),
                  q_id(), 0, true, v3(0.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 0.0f),
                  0.0f, 0.0f, HUGE_VALF, 0, 0) == STEEL_REF_OK);

        /* P0.4: Invalid capacity & options rejected at solver_create */
        steel_ref_solver_config cfg;
        steel_ref_solver_config_init(&cfg);
        steel_ref_error err;
        steel_ref_error_clear(&err);

        cfg.capacity.max_rows_per_world = -5;
        CHECK(steel_ref_solver_create(m, &cfg, &err) == NULL);
        CHECK(err.code == STEEL_REF_INVALID_ARGUMENT);
        steel_ref_solver_config_init(&cfg);

        cfg.options.omega = 0.0f;
        CHECK(steel_ref_solver_create(m, &cfg, &err) == NULL);
        CHECK(err.code == STEEL_REF_INVALID_ARGUMENT);
        steel_ref_solver_config_init(&cfg);

        steel_ref_solver* solver = steel_ref_solver_create(m, &cfg, &err);
        CHECK(solver != NULL);

        /* P0.4: steel_ref_solver_set_options rejects invalid options without mutating */
        steel_ref_options bad_opt;
        steel_ref_options_init(&bad_opt);
        bad_opt.cfm = -1.0f;
        CHECK(steel_ref_solver_set_options(solver, &bad_opt) == STEEL_REF_INVALID_ARGUMENT);

        /* Verify normalized authored rotation readback */
        steel_ref_quat ar;
        CHECK(steel_ref_get_body_mass_properties(solver, 0, NULL, NULL, NULL, &ar) == STEEL_REF_OK);
        CHECK_NEAR(ar.w, 1.0f, 1e-6);

        /* P0.2: steel_ref_get_joint_frames reflects rotated principal axes after set_body_mass_properties */
        steel_ref_transform xp_before[6], xc_before[6];
        steel_ref_transform xp_after[6], xc_after[6];
        CHECK(steel_ref_get_joint_frames(solver, xp_before, xc_before, 5) == STEEL_REF_INVALID_ARGUMENT);
        CHECK(steel_ref_get_joint_frames(solver, xp_before, xc_before, 6) == STEEL_REF_OK);
        const float off_diag_inertia[9] = {
            0.20f, 0.05f, 0.00f,
            0.05f, 0.12f, 0.00f,
            0.00f, 0.00f, 0.08f
        };
        /* Body 0 in world 0 (sphere) has an off-diagonal inertia -> principal frame turns, updating xc[0] and xp[1] */
        CHECK(steel_ref_set_body_mass_properties(solver, 0, 0, NULL, NULL, off_diag_inertia) == STEEL_REF_OK);
        CHECK(steel_ref_get_joint_frames(solver, xp_after, xc_after, 6) == STEEL_REF_OK);
        float rot_diff = fabsf(xc_after[0].rot.z - xc_before[0].rot.z) + fabsf(xp_after[1].rot.z - xp_before[1].rot.z);
        CHECK(rot_diff > 0.05f);

        /* Step solver with out-of-order closures cleanly */
        double t = 0.0;
        float q[18], qd[16], tp[16], tv[16], at[16];
        memset(q, 0, sizeof(q));
        memset(qd, 0, sizeof(qd));
        memset(tp, 0, sizeof(tp));
        memset(tv, 0, sizeof(tv));
        memset(at, 0, sizeof(at));
        q[2] = 1.5f;  q[4] = 0.25f; q[8] = 1.0f;
        q[11] = 1.5f; q[13] = 0.25f; q[17] = 1.0f;
        steel_ref_state_view sv = {&t, q, qd, tp, tv, at, NULL, 18, 16, 0};
        CHECK(steel_ref_step(solver, &sv, 1.0f / 120.0f, true, &err) == STEEL_REF_OK);

        steel_ref_solver_destroy(solver);
        steel_ref_model_destroy(m);
    }
}

int main(void) {
    test_c_collision_producer_convex_and_reduction();
    test_full_c_api_with_closure_and_mimic();
    test_shared_registry_and_p1_3_alignment_ubsan();
    test_c_api_body_parent_forces_and_tools();
    test_c_api_review_regressions();
    printf("test_c_api: %d checks passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
