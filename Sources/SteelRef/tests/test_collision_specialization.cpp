// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/collision/analytic.hpp"
#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/hooks.hpp"
#include "steel_ref/collision/producer.hpp"
#include "steel_ref_base.h"
#include "steel_ref_collision.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace steel_ref;
using namespace steel_ref::collision;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                        \
        const double _a = static_cast<double>(a);                                               \
        const double _b = static_cast<double>(b);                                               \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {           \
            std::fprintf(stderr, "CHECK_NEAR FAILED at %s:%d: %s=%.9g vs %s=%.9g (tol=%.3g)\n", \
                         __FILE__, __LINE__, #a, _a, #b, _b, static_cast<double>(tol));         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

struct HookStats {
    int broadphase_calls = 0;
    int narrowphase_calls = 0;
    int reduction_calls = 0;
    float perturbation = 0.0f;
    bool drop_one_broadphase_pair = false;
};

void brute_force_broadphase(
    const BroadphaseContext& ctx, std::vector<CandidatePair>& out_pairs, void* user_ctx
) {
    auto* stats = static_cast<HookStats*>(user_ctx);
    stats->broadphase_calls += 1;
    out_pairs.clear();

    const int32_t n = ctx.active_count;
    const float m = ctx.broad_margin;
    for (int32_t i = 0; i < n; ++i) {
        const WorldAABB& a = ctx.aabbs[i];
        const int32_t col_a = ctx.active_collider_indices[i];
        const int32_t body_a = ctx.scene.colliders[static_cast<size_t>(col_a)].body;
        const bool dyn_a = ctx.scene.bodies[static_cast<size_t>(body_a)].is_dynamic;
        for (int32_t j = i + 1; j < n; ++j) {
            const WorldAABB& b = ctx.aabbs[j];
            if (a.min.x > b.max.x + m || b.min.x > a.max.x + m ||
                a.min.y > b.max.y + m || b.min.y > a.max.y + m ||
                a.min.z > b.max.z + m || b.min.z > a.max.z + m) {
                continue;
            }
            const int32_t col_b = ctx.active_collider_indices[j];
            const int32_t body_b = ctx.scene.colliders[static_cast<size_t>(col_b)].body;
            if (body_a == body_b) continue;
            if (!dyn_a && !ctx.scene.bodies[static_cast<size_t>(body_b)].is_dynamic) continue;
            if (!ctx.policy.pair_allowed(col_a, col_b, body_a, body_b)) continue;

            if (col_a < col_b) {
                out_pairs.push_back(CandidatePair{i, j});
            } else {
                out_pairs.push_back(CandidatePair{j, i});
            }
        }
    }
    if (stats->drop_one_broadphase_pair && !out_pairs.empty()) {
        out_pairs.pop_back();
    }
}

Status custom_sphere_sphere_narrowphase(
    const NarrowphasePairContext& ctx, NarrowphasePairOutput& out, void* user_ctx
) {
    auto* stats = static_cast<HookStats*>(user_ctx);
    stats->narrowphase_calls += 1;
    out.contacts.clear();

    const ColliderDesc& col_a = ctx.scene.colliders[static_cast<size_t>(ctx.collider_a)];
    const ColliderDesc& col_b = ctx.scene.colliders[static_cast<size_t>(ctx.collider_b)];
    const Transformf pose_a = collider_world_pose(col_a, Transformf(ctx.body_a.position, ctx.body_a.rotation));
    const Transformf pose_b = collider_world_pose(col_b, Transformf(ctx.body_b.position, ctx.body_b.rotation));

    const float ra = col_a.size.x * 0.5f;
    const float rb = col_b.size.x * 0.5f;
    const Vec3f d = pose_a.pos - pose_b.pos;
    const float dist = length(d);
    if (dist > ra + rb + ctx.margin) {
        return Status::Ok;
    }
    const Vec3f n_ba = dist > 1e-9f ? (d / dist) : Vec3f(0.0f, 0.0f, 1.0f);  // B -> A
    out.basis_n = n_ba;
    orthonormal_basis(n_ba, out.basis_t1, out.basis_t2);

    const Vec3f pt_a = pose_a.pos - n_ba * ra + Vec3f(0.0f, stats->perturbation, 0.0f);
    const Vec3f pt_b = pose_b.pos + n_ba * rb;

    RawContactPoint cp{};
    cp.feature_key = 0;
    cp.r_a = owner_anchor(pt_a, ctx.body_a, col_a);
    cp.r_b = owner_anchor(pt_b, ctx.body_b, col_b);
    cp.has_normal_ab = false;
    out.contacts.push_back(cp);
    return Status::Ok;
}

void custom_reduction_hook(ContactStream& stream, void* user_ctx) {
    auto* stats = static_cast<HookStats*>(user_ctx);
    stats->reduction_calls += 1;
    (void)stream;
}

void test_cpp_unified_registry_and_hooks() {
    CollisionScene scene{};
    scene.settings.collision_margin = 0.02f;
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.0f), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.95f, 0.0f, 0.0f), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.45f, 0.85f, 0.0f), Quatf::identity()});

    for (int i = 0; i < 3; ++i) {
        ColliderDesc c{};
        c.body = i;
        c.shape = ShapeKind::Sphere;
        c.size = Vec3f(1.0f, 0.0f, 0.0f);
        scene.colliders.push_back(c);
    }

    HookStats stats{};
    std::vector<CollisionVerificationReport> reports;

    // Attach CollisionHooks on the unified steel_ref::Registry.
    Registry reg{};
    CollisionHooks& hooks = collision_hooks(reg);
    hooks.register_broadphase(brute_force_broadphase, &stats);
    hooks.register_shape_pair(
        ShapeKind::Sphere, ShapeKind::Sphere, custom_sphere_sphere_narrowphase, &stats, "fast_sphere_sphere");
    hooks.register_reduction(custom_reduction_hook, &stats);
    hooks.verifier.enabled = true;
    hooks.verifier.point_tol = 1e-4;
    hooks.verifier.normal_tol = 1e-4;
    hooks.verifier.abort_on_failure = true;
    hooks.verifier.reports = &reports;

    std::unique_ptr<CollisionProducer> prod;
    std::string err;
    CHECK(CollisionProducer::create(scene, CollisionFilter{}, prod, &reg, &err) == Status::Ok);

    BodyPoseRecord poses[3]{};
    poses[0].body = 0;
    poses[0].position = Vec3f(0.0f, 0.0f, 0.0f);
    poses[1].body = 1;
    poses[1].position = Vec3f(0.95f, 0.0f, 0.0f);
    poses[2].body = 2;
    poses[2].position = Vec3f(0.45f, 0.85f, 0.0f);

    ContactStream stream{};
    const float nan_f = std::numeric_limits<float>::quiet_NaN();

    // 1. Accurate custom broadphase + accurate custom (Sphere, Sphere) narrowphase => 0 failures!
    CHECK(prod->detect(poses, 3, 64, nan_f, nan_f, stream, &err) == Status::Ok);
    CHECK(stats.broadphase_calls == 1);
    CHECK(stats.narrowphase_calls == 3);
    CHECK(stats.reduction_calls == 1);
    CHECK(stream.count == 3);
    CHECK(reports.size() == 4);  // 1 broadphase + 3 narrowphase
    for (const auto& r : reports) {
        CHECK(r.passed);
        CHECK(r.max_point_err <= 1e-4);
        CHECK(r.max_normal_err <= 1e-4);
    }

    // 2. Deliberate 1e-2 perturbation in narrowphase => verifier catches it!
    reports.clear();
    stats.perturbation = 1e-2f;
    hooks.verifier.abort_on_failure = false;
    CHECK(prod->detect(poses, 3, 64, nan_f, nan_f, stream, &err) == Status::Ok);
    int failures = 0;
    for (const auto& r : reports) {
        if (!r.passed) {
            ++failures;
            CHECK(r.max_point_err >= 9e-3);
        }
    }
    CHECK(failures == 3);

    // 3. With abort_on_failure = true, detect fails immediately with Status::InvalidGeometry!
    reports.clear();
    hooks.verifier.abort_on_failure = true;
    CHECK(prod->detect(poses, 3, 64, nan_f, nan_f, stream, &err) == Status::InvalidGeometry);
    CHECK(!err.empty());

    // 4. Broadphase pair drop caught by verifier!
    reports.clear();
    stats.perturbation = 0.0f;
    stats.drop_one_broadphase_pair = true;
    CHECK(prod->detect(poses, 3, 64, nan_f, nan_f, stream, &err) == Status::InvalidGeometry);
    CHECK(reports.size() == 1);
    CHECK(!reports[0].passed);
    CHECK(reports[0].hook_name == "broadphase");

    // 5. Direct CollisionHooks pointer attachment also works without a Registry wrapper.
    HookStats direct_stats{};
    CollisionHooks direct_hooks{};
    direct_hooks.register_collider_pair(0, 1, custom_sphere_sphere_narrowphase, &direct_stats, "pair_0_1");
    prod->set_hooks(&direct_hooks);
    CHECK(prod->detect(poses, 3, 64, nan_f, nan_f, stream, &err) == Status::Ok);
    CHECK(direct_stats.narrowphase_calls == 1);
    CHECK(stream.count == 3);
}

struct CSphereHookCtx {
    int calls = 0;
    float perturb = 0.0f;
};

int32_t c_sphere_hook_fn(
    const steel_ref_col_narrowphase_view* view,
    steel_ref_col_narrowphase_output* out,
    void* user_ctx
) {
    auto* ctx = static_cast<CSphereHookCtx*>(user_ctx);
    ctx->calls += 1;

    const float ra = view->desc_a.size.x * 0.5f;
    const float rb = view->desc_b.size.x * 0.5f;
    const float dx = view->body_a.position.x - view->body_b.position.x;
    const float dy = view->body_a.position.y - view->body_b.position.y;
    const float dz = view->body_a.position.z - view->body_b.position.z;
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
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
    out->basis_n = {nx, ny, nz};
    out->contacts[0].feature_key = 0;
    out->contacts[0].r_a = {-nx * ra, -ny * ra + ctx->perturb, -nz * ra};
    out->contacts[0].r_b = {nx * rb, ny * rb, nz * rb};
    out->contacts[0].has_normal_ab = false;
    out->contacts[0].normal_ab = {0.0f, 0.0f, 0.0f};
    out->contact_count = 1;
    return STEEL_REF_OK;
}

void test_c_api_collision_registry_and_producer() {
    steel_ref_col_scene* scene = steel_ref_col_scene_create();
    CHECK(scene != nullptr);

    steel_ref_col_settings settings{};
    steel_ref_col_settings_init(&settings);
    settings.collision_margin = 0.02f;
    CHECK(steel_ref_col_scene_set_settings(scene, &settings) == STEEL_REF_OK);

    const steel_ref_quat id_q{0.0f, 0.0f, 0.0f, 1.0f};
    const steel_ref_vec3 p0{0.0f, 0.0f, 0.0f};
    const steel_ref_vec3 p1{0.95f, 0.0f, 0.0f};
    CHECK(steel_ref_col_scene_add_body(scene, true, p0, id_q) == 0);
    CHECK(steel_ref_col_scene_add_body(scene, true, p1, id_q) == 1);

    steel_ref_col_collider_desc c0{};
    steel_ref_col_collider_desc_init(&c0);
    c0.body = 0;
    c0.shape = STEEL_REF_COL_SHAPE_SPHERE;
    c0.size = {1.0f, 0.0f, 0.0f};
    CHECK(steel_ref_col_scene_add_collider(scene, &c0) == 0);
    steel_ref_col_collider_desc c1 = c0;
    c1.body = 1;
    CHECK(steel_ref_col_scene_add_collider(scene, &c1) == 1);

    steel_ref_registry* reg = steel_ref_registry_create();
    CHECK(reg != nullptr);
    CSphereHookCtx hook_ctx{};
    CHECK(steel_ref_col_registry_register_shape_pair(
              reg, STEEL_REF_COL_SHAPE_SPHERE, STEEL_REF_COL_SHAPE_SPHERE,
              c_sphere_hook_fn, &hook_ctx, "c_api_sphere_sphere") == STEEL_REF_OK);
    steel_ref_col_registry_enable_verifier(reg, true, 1e-4, 1e-4, false);

    steel_ref_error err{};
    steel_ref_col_producer* prod = steel_ref_col_producer_create(
        scene, STEEL_REF_COL_GROUP_RULE_SCENE, nullptr, 0, nullptr, 0, reg, &err);
    CHECK(prod != nullptr);
    CHECK(err.code == STEEL_REF_OK);

    steel_ref_body_pose poses[2]{};
    poses[0].body = 0;
    poses[0].position = p0;
    poses[0].rotation = id_q;
    poses[1].body = 1;
    poses[1].position = p1;
    poses[1].rotation = id_q;

    steel_ref_contact_record recs[4]{};
    steel_ref_contact_material mats[4]{};
    int32_t count = 0;
    int32_t cand_count = 0;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();

    CHECK(steel_ref_col_producer_detect(
              prod, poses, 2, 4, nan_f, nan_f, recs, mats, &count, &cand_count, &err) == STEEL_REF_OK);
    CHECK(count == 1 && cand_count == 1);
    CHECK(hook_ctx.calls == 1);
    CHECK(steel_ref_col_registry_verifier_report_count(reg) == 1);
    CHECK(steel_ref_col_registry_verifier_failure_count(reg) == 0);
    CHECK_NEAR(recs[0].normal[0], 1.0f, 1e-5);

    // Perturb hook -> verifier catches failure and abort_on_failure returns STEEL_REF_INVALID_GEOMETRY.
    hook_ctx.perturb = 0.02f;
    steel_ref_col_registry_enable_verifier(reg, true, 1e-4, 1e-4, true);
    CHECK(steel_ref_col_producer_detect(
              prod, poses, 2, 4, nan_f, nan_f, recs, mats, &count, &cand_count, &err) == STEEL_REF_INVALID_GEOMETRY);
    CHECK(err.code == STEEL_REF_INVALID_GEOMETRY);
    CHECK(err.message[0] != '\0');
    CHECK(steel_ref_col_registry_verifier_report_count(reg) == 1);
    CHECK(steel_ref_col_registry_verifier_failure_count(reg) == 1);

    steel_ref_col_producer_destroy(prod);
    steel_ref_registry_destroy(reg);
    steel_ref_col_scene_destroy(scene);
}

// P1.2: Custom broadphase pair filtering, custom narrowphase normal normalization,
// and concurrent verifier mutex safety.
void unfiltered_broadphase_hook(
    const BroadphaseContext& /*ctx*/,
    std::vector<CandidatePair>& out_pairs,
    void* /*user_ctx*/
) {
    out_pairs.clear();
    // 0 & 1 are same dynamic body (must be rejected)
    out_pairs.push_back(CandidatePair{0, 1});
    // 2 & 3 are both static bodies (must be rejected)
    out_pairs.push_back(CandidatePair{2, 3});
    // 0 & 4 are excluded via excluded_body_pairs (must be rejected)
    out_pairs.push_back(CandidatePair{0, 4});
    // 0 & 2 is the ONLY allowed dynamic-static pair
    out_pairs.push_back(CandidatePair{0, 2});
}

Status unnormalized_sphere_sphere_hook(
    const NarrowphasePairContext& ctx,
    NarrowphasePairOutput& out,
    void* /*user_ctx*/
) {
    const float ra = ctx.scene.colliders[static_cast<size_t>(ctx.collider_a)].size.x * 0.5f;
    const float rb = ctx.scene.colliders[static_cast<size_t>(ctx.collider_b)].size.x * 0.5f;
    const Vec3f delta = ctx.body_a.position - ctx.body_b.position;
    const float dist = length(delta);
    if (dist > ra + rb + ctx.margin) {
        out.contacts.clear();
        return Status::Ok;
    }
    const Vec3f n_unit = dist > 1e-9f ? (delta / dist) : Vec3f(1.0f, 0.0f, 0.0f);
    // Deliberately return non-unit normal (length = 5.0)
    out.basis_n = n_unit * 5.0f;
    out.contacts.clear();
    out.contacts.push_back(RawContactPoint{0, -n_unit * ra, n_unit * rb, false, Vec3f::zero()});
    return Status::Ok;
}

void test_broadphase_filtering_normal_norm_and_thread_safety() {
    // 1. Broadphase hook filtering (same-body, static-static, policy-excluded dropped)
    {
        CollisionScene s{};
        s.settings.collision_margin = 0.05f;
        // Body 0 (dynamic), Body 1 (static), Body 2 (static), Body 3 (dynamic, excluded from body 0)
        s.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.0f), Quatf::identity()});
        s.bodies.push_back(BodyDesc{false, Vec3f(0.8f, 0.0f, 0.0f), Quatf::identity()});
        s.bodies.push_back(BodyDesc{false, Vec3f(0.85f, 0.0f, 0.0f), Quatf::identity()});
        s.bodies.push_back(BodyDesc{true, Vec3f(0.5f, 0.0f, 0.0f), Quatf::identity()});

        auto add_sph = [&](int32_t body) {
            ColliderDesc c{};
            c.body = body;
            c.shape = ShapeKind::Sphere;
            c.size = Vec3f(1.0f, 0.0f, 0.0f);
            s.colliders.push_back(c);
        };
        add_sph(0);  // col 0 (body 0)
        add_sph(0);  // col 1 (body 0 - same body!)
        add_sph(1);  // col 2 (body 1 - static)
        add_sph(2);  // col 3 (body 2 - static)
        add_sph(3);  // col 4 (body 3 - excluded from body 0)
        s.excluded_body_pairs.push_back(PairIndex{0, 3});

        CollisionFilter filter{};
        Registry reg{};
        collision_hooks(reg).register_broadphase(unfiltered_broadphase_hook, nullptr);

        std::unique_ptr<CollisionProducer> prod;
        std::string err;
        CHECK(CollisionProducer::create(s, filter, prod, &reg, &err) == Status::Ok);

        BodyPoseRecord poses[2]{};
        poses[0].body = 0; poses[0].position = Vec3f(0.0f, 0.0f, 0.0f); poses[0].rotation = Quatf::identity();
        poses[1].body = 3; poses[1].position = Vec3f(0.5f, 0.0f, 0.0f); poses[1].rotation = Quatf::identity();

        ContactStream stream{};
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        CHECK(prod->detect(poses, 2, 16, nan_f, nan_f, stream, &err) == Status::Ok);
        // Only pair (0, 2) must survive!
        CHECK(stream.count == 1);
        CHECK(stream.records[0].shape_a == 0 && stream.records[0].shape_b == 2);
    }

    // 2. Unnormalized custom narrowphase normal gets normalized before margin/retraction
    {
        CollisionScene s{};
        s.settings.collision_margin = 0.02f;
        s.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.0f), Quatf::identity()});
        s.bodies.push_back(BodyDesc{true, Vec3f(0.95f, 0.0f, 0.0f), Quatf::identity()});
        ColliderDesc c0{};
        c0.body = 0; c0.shape = ShapeKind::Sphere; c0.size = Vec3f(1.0f, 0.0f, 0.0f);
        ColliderDesc c1 = c0; c1.body = 1;
        s.colliders.push_back(c0);
        s.colliders.push_back(c1);

        Registry reg{};
        collision_hooks(reg).register_shape_pair(
            ShapeKind::Sphere, ShapeKind::Sphere,
            unnormalized_sphere_sphere_hook, nullptr, "unnorm_sph");

        std::unique_ptr<CollisionProducer> prod;
        std::string err;
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, &reg, &err) == Status::Ok);

        BodyPoseRecord poses[2]{};
        poses[0].body = 0; poses[0].position = Vec3f(0.0f, 0.0f, 0.0f); poses[0].rotation = Quatf::identity();
        poses[1].body = 1; poses[1].position = Vec3f(0.95f, 0.0f, 0.0f); poses[1].rotation = Quatf::identity();

        ContactStream stream{};
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        CHECK(prod->detect(poses, 2, 8, nan_f, nan_f, stream, &err) == Status::Ok);
        CHECK(stream.count == 1);
        const float nlen = std::sqrt(
            stream.records[0].normal[0] * stream.records[0].normal[0] +
            stream.records[0].normal[1] * stream.records[0].normal[1] +
            stream.records[0].normal[2] * stream.records[0].normal[2]);
        CHECK_NEAR(nlen, 1.0f, 1e-5);
        CHECK_NEAR(stream.records[0].thickness_a, 0.5f, 1e-5);
        CHECK_NEAR(stream.records[0].thickness_b, 0.5f, 1e-5);
    }

    // 3. Concurrent verifier report appends across two producers sharing one Registry
    {
        CollisionScene s{};
        s.settings.collision_margin = 0.02f;
        s.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.0f), Quatf::identity()});
        s.bodies.push_back(BodyDesc{true, Vec3f(0.95f, 0.0f, 0.0f), Quatf::identity()});
        ColliderDesc c0{};
        c0.body = 0; c0.shape = ShapeKind::Sphere; c0.size = Vec3f(1.0f, 0.0f, 0.0f);
        ColliderDesc c1 = c0; c1.body = 1;
        s.colliders.push_back(c0);
        s.colliders.push_back(c1);

        Registry reg{};
        std::vector<CollisionVerificationReport> reports;
        auto& hooks = collision_hooks(reg);
        hooks.register_shape_pair(
            ShapeKind::Sphere, ShapeKind::Sphere,
            unnormalized_sphere_sphere_hook, nullptr, "concurrent_sph");
        hooks.verifier.enabled = true;
        hooks.verifier.reports = &reports;

        std::unique_ptr<CollisionProducer> p1, p2;
        std::string err1, err2;
        CHECK(CollisionProducer::create(s, CollisionFilter{}, p1, &reg, &err1) == Status::Ok);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, p2, &reg, &err2) == Status::Ok);

        auto worker = [](CollisionProducer* prod) {
            BodyPoseRecord poses[2]{};
            poses[0].body = 0; poses[0].position = Vec3f(0.0f, 0.0f, 0.0f); poses[0].rotation = Quatf::identity();
            poses[1].body = 1; poses[1].position = Vec3f(0.95f, 0.0f, 0.0f); poses[1].rotation = Quatf::identity();
            ContactStream stream{};
            std::string e;
            const float nan_f = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < 25; ++k) {
                (void)prod->detect(poses, 2, 8, nan_f, nan_f, stream, &e);
            }
        };

        std::thread t1(worker, p1.get());
        std::thread t2(worker, p2.get());
        t1.join();
        t2.join();
        CHECK(reports.size() == 50u);
    }
}

}  // namespace

int main() {
    test_cpp_unified_registry_and_hooks();
    test_c_api_collision_registry_and_producer();
    test_broadphase_filtering_normal_norm_and_thread_safety();
    std::printf("test_collision_specialization: PASS\n");
    return 0;
}
