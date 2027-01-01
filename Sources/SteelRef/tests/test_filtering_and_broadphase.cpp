// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/producer.hpp"
#include "steel_ref/collision/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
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

ColliderDesc make_box(int32_t body, Vec3f size, uint32_t group = 0, bool shared = true) {
    ColliderDesc c{};
    c.body = body;
    c.shape = ShapeKind::Box;
    c.size = size;
    c.collision_group = group;
    c.collides_with_shared_geometry = shared;
    return c;
}

ColliderDesc make_sphere(int32_t body, float diameter, uint32_t group = 0) {
    ColliderDesc c{};
    c.body = body;
    c.shape = ShapeKind::Sphere;
    c.size = Vec3f(diameter, 0.0f, 0.0f);
    c.collision_group = group;
    return c;
}

void test_scene_and_newton_group_rules() {
    CollisionScene scene{};
    for (int i = 0; i < 6; ++i) {
        scene.bodies.push_back(BodyDesc{true, Vec3f(static_cast<float>(i), 0.0f, 0.0f), Quatf::identity()});
    }
    // 0: shared (group 0)
    // 1: group 1, collides with shared = true
    // 2: group 1, collides with shared = false
    // 3: group 2, collides with shared = true
    // 4: shared (group 0)
    // 5: group 2, collides with shared = false
    scene.colliders.push_back(make_box(0, Vec3f::splat(1.0f), 0, true));
    scene.colliders.push_back(make_box(1, Vec3f::splat(1.0f), 1, true));
    scene.colliders.push_back(make_box(2, Vec3f::splat(1.0f), 1, false));
    scene.colliders.push_back(make_box(3, Vec3f::splat(1.0f), 2, true));
    scene.colliders.push_back(make_box(4, Vec3f::splat(1.0f), 0, false));
    scene.colliders.push_back(make_box(5, Vec3f::splat(1.0f), 2, false));
    scene.excluded_body_pairs.push_back(PairIndex{1, 2});

    std::string err;
    CHECK(validate_and_prepare_scene(scene, &err) == Status::Ok);

    // Scene rule + exclusions
    {
        CollisionFilter f{};
        f.group_rule = GroupRuleKind::Scene;
        f.excluded_shape_pairs.push_back(PairIndex{0, 4});
        PairPolicy pol{};
        CHECK(pol.build(scene, f, &err) == Status::Ok);

        for (int32_t i = 0; i < 6; ++i) CHECK(pol.participates(i));
        CHECK(pol.groups_collide(0, 1));   // shared vs group 1 (shared=true)
        CHECK(!pol.groups_collide(0, 2));  // shared vs group 1 (shared=false)
        CHECK(pol.groups_collide(1, 2));   // same nonzero group
        CHECK(!pol.groups_collide(1, 3));  // different nonzero groups
        CHECK(pol.groups_collide(0, 4));   // both shared (group 0)
        CHECK(!pol.groups_collide(4, 5));  // shared vs group 2 (shared=false)

        CHECK(pol.bodies_excluded(1, 2));
        CHECK(pol.bodies_excluded(2, 1));
        CHECK(!pol.bodies_excluded(1, 3));
        CHECK(pol.shapes_excluded(0, 4));
        CHECK(pol.shapes_excluded(4, 0));
        CHECK(!pol.pair_allowed(1, 2, 1, 2));  // body pair excluded
        CHECK(!pol.pair_allowed(0, 4, 0, 4));  // shape pair excluded
        CHECK(pol.pair_allowed(0, 1, 0, 1));

        // Out-of-range shape pair rejected
        CollisionFilter bad = f;
        bad.excluded_shape_pairs.push_back(PairIndex{0, 99});
        CHECK(pol.build(scene, bad, &err) == Status::InvalidLayout);
        CollisionFilter self_pair = f;
        self_pair.excluded_shape_pairs.push_back(PairIndex{2, 2});
        CHECK(pol.build(scene, self_pair, &err) == Status::InvalidLayout);
    }

    // Newton group rule: 0 excluded, >0 meets self & <0, <0 meets all except self & 0
    {
        CollisionFilter bad{};
        bad.group_rule = GroupRuleKind::Newton;
        bad.newton_groups = {0, 1};  // wrong length
        PairPolicy pol{};
        CHECK(pol.build(scene, bad, &err) == Status::InvalidLayout);

        CollisionFilter nf{};
        nf.group_rule = GroupRuleKind::Newton;
        nf.newton_groups = {0, 1, 1, 2, -1, -2};
        CHECK(pol.build(scene, nf, &err) == Status::Ok);

        CHECK(!pol.participates(0));
        CHECK(pol.participates(1));
        CHECK(pol.participates(4));

        CHECK(!pol.groups_collide(0, 1));  // 0 meets nothing
        CHECK(!pol.groups_collide(0, 4));  // 0 meets nothing
        CHECK(pol.groups_collide(1, 2));   // +1 vs +1
        CHECK(!pol.groups_collide(1, 3));  // +1 vs +2
        CHECK(pol.groups_collide(1, 4));   // +1 vs -1
        CHECK(pol.groups_collide(3, 4));   // +2 vs -1
        CHECK(!pol.groups_collide(4, 4));  // -1 vs -1 (same negative excluded)
        CHECK(pol.groups_collide(4, 5));   // -1 vs -2 (different negatives collide)
    }
}

void test_export_layout_and_cross_world() {
    CollisionScene scene{};
    scene.bodies.push_back(BodyDesc{false, Vec3f::zero(), Quatf::identity()});            // 0: static plane
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.5f), Quatf::identity()});   // 1: dyn world 0
    scene.bodies.push_back(BodyDesc{true, Vec3f(10.0f, 0.0f, 0.5f), Quatf::identity()});  // 2: dyn world 1

    ColliderDesc plane{};
    plane.body = 0;
    plane.shape = ShapeKind::InfinitePlane;
    plane.is_infinite_plane = true;
    scene.colliders.push_back(plane);
    scene.colliders.push_back(make_sphere(1, 1.0f));
    scene.colliders.push_back(make_sphere(2, 1.0f));

    std::string err;
    CHECK(validate_and_prepare_scene(scene, &err) == Status::Ok);

    ExportLayout layout{};
    const std::vector<ShapeIdentity> valid_ids = {
        ShapeIdentity{100, -1},  // shared static plane
        ShapeIdentity{0, 0},     // world 0 sphere
        ShapeIdentity{0, 1},     // world 1 sphere (same local shape ID, different world)
    };
    const std::vector<Vec3f> origins = {Vec3f(0.0f, 0.0f, 0.0f), Vec3f(10.0f, 0.0f, 0.0f)};
    CHECK(layout.configure(scene, valid_ids, origins, &err) == Status::Ok);

    MappedPairIdentity mapped{};
    CHECK(layout.map_pair(0, 1, 0, mapped, &err) == Status::Ok);
    CHECK(mapped.shape_a == 100 && mapped.shape_b == 0 && mapped.world == 0);
    CHECK_NEAR(mapped.origin.x, 0.0f, 1e-6);

    CHECK(layout.map_pair(0, 2, 1, mapped, &err) == Status::Ok);
    CHECK(mapped.shape_a == 100 && mapped.shape_b == 0 && mapped.world == 1);
    CHECK_NEAR(mapped.origin.x, 10.0f, 1e-6);

    // Cross-world pair must fail with CrossWorldPair
    CHECK(layout.map_pair(1, 2, 2, mapped, &err) == Status::CrossWorldPair);

    // Invalid layouts:
    // 1. Dynamic collider marked shared (world = -1)
    ExportLayout bad{};
    CHECK(bad.configure(scene, {ShapeIdentity{100, -1}, ShapeIdentity{0, -1}, ShapeIdentity{1, 1}}, origins, &err)
          == Status::InvalidLayout);
    // 2. Shared and local shape ID overlap
    CHECK(bad.configure(scene, {ShapeIdentity{0, -1}, ShapeIdentity{0, 0}, ShapeIdentity{0, 1}}, origins, &err)
          == Status::InvalidLayout);
    // 3. Duplicate identity in same world
    CHECK(bad.configure(scene, {ShapeIdentity{100, -1}, ShapeIdentity{0, 0}, ShapeIdentity{0, 0}}, origins, &err)
          == Status::InvalidLayout);
    // 4. Non-finite origin
    const std::vector<Vec3f> nan_origins = {Vec3f(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f)};
    CHECK(bad.configure(scene, valid_ids, nan_origins, &err) == Status::InvalidLayout);
}

void test_broadphase_adaptive_and_estimate() {
    CollisionScene scene{};
    scene.settings.collision_margin = 0.02f;
    // 0: static ground plane
    // 1: dynamic box at (0, 0, 0.49)
    // 2: dynamic box at (0.8, 0, 0.49) -> overlaps box 1 (size 1)
    // 3: dynamic sphere at (5.0, 0, 0.5) -> only touches ground plane
    // 4: static box at (5.0, 0, 0.5) -> overlaps sphere 3, does NOT collide with static ground 0
    scene.bodies.push_back(BodyDesc{false, Vec3f::zero(), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.49f), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{true, Vec3f(0.8f, 0.0f, 0.49f), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{true, Vec3f(5.0f, 0.0f, 0.5f), Quatf::identity()});
    scene.bodies.push_back(BodyDesc{false, Vec3f(5.0f, 0.0f, 0.5f), Quatf::identity()});

    ColliderDesc plane{};
    plane.body = 0;
    plane.shape = ShapeKind::InfinitePlane;
    plane.is_infinite_plane = true;
    scene.colliders.push_back(plane);                            // 0
    scene.colliders.push_back(make_box(1, Vec3f::splat(1.0f)));  // 1
    scene.colliders.push_back(make_box(2, Vec3f::splat(1.0f)));  // 2
    scene.colliders.push_back(make_sphere(3, 1.0f));             // 3
    scene.colliders.push_back(make_box(4, Vec3f::splat(1.0f)));  // 4

    std::string err;
    CHECK(validate_and_prepare_scene(scene, &err) == Status::Ok);

    PairPolicy pol{};
    CHECK(pol.build(scene, CollisionFilter{}, &err) == Status::Ok);

    const std::vector<int32_t> active = {0, 1, 2, 3, 4};
    std::vector<WorldAABB> aabbs(5);
    for (int32_t i = 0; i < 5; ++i) {
        const auto& b = scene.bodies[static_cast<size_t>(scene.colliders[static_cast<size_t>(i)].body)];
        aabbs[static_cast<size_t>(i)] = collider_world_bounds(
            scene.colliders[static_cast<size_t>(i)], Transformf(b.initial_position, b.initial_rotation));
    }

    BroadphaseContext ctx{scene, pol, active.data(), 5, aabbs.data(), 0.02f};
    std::vector<CandidatePair> pairs;
    broadphase_sap_1d(ctx, pairs);
    // Expected pairs: (0,1), (0,2), (0,3), (1,2), (3,4) = 5 pairs (static-static (0,4) skipped!)
    CHECK(pairs.size() == 5);
    for (const CandidatePair& p : pairs) {
        CHECK(active[static_cast<size_t>(p.proxy_a)] < active[static_cast<size_t>(p.proxy_b)]);
    }

    // Initial manifold point estimate:
    // (0,1): box+plane => 4
    // (0,2): box+plane => 4
    // (0,3): sphere+plane => 1
    // (1,2): box+box => 4
    // (3,4): sphere+box => 1
    // Total = 14
    std::unique_ptr<CollisionProducer> prod;
    CHECK(CollisionProducer::create(scene, CollisionFilter{}, prod, nullptr, &err) == Status::Ok);
    CHECK(prod->initial_manifold_point_estimate() == 14);

    // Adaptive timestep bound:
    // Move two dynamic spheres towards each other along X at speed 10 m/s with gap = 0.2 m, margin = 0.02 m.
    CollisionScene s2{};
    s2.settings.collision_margin = 0.02f;
    s2.bodies.push_back(BodyDesc{true, Vec3f(0.0f, 0.0f, 0.0f), Quatf::identity()});
    s2.bodies.push_back(BodyDesc{true, Vec3f(1.2f, 0.0f, 0.0f), Quatf::identity()});
    s2.colliders.push_back(make_sphere(0, 1.0f));
    s2.colliders.push_back(make_sphere(1, 1.0f));

    std::unique_ptr<CollisionProducer> prod2;
    CHECK(CollisionProducer::create(s2, CollisionFilter{}, prod2, nullptr, &err) == Status::Ok);

    BodyPoseRecord poses[2]{};
    poses[0].body = 0;
    poses[0].position = Vec3f(0.0f, 0.0f, 0.0f);
    poses[0].rotation = Quatf::identity();
    poses[0].linear_velocity = Vec3f(5.0f, 0.0f, 0.0f);

    poses[1].body = 1;
    poses[1].position = Vec3f(1.2f, 0.0f, 0.0f);
    poses[1].rotation = Quatf::identity();
    poses[1].linear_velocity = Vec3f(-5.0f, 0.0f, 0.0f);

    ContactStream stream{};
    float out_dt = 0.0f;
    CHECK(prod2->detect_adaptive(poses, 2, 64, 0.1f, std::numeric_limits<float>::quiet_NaN(), stream, out_dt, &err)
          == Status::Ok);
    // AABB gap = (1.2 - 0.5) - (0.0 + 0.5) = 0.2; closing_bound = 10.0
    // step = 0.5 * max(0.2, 0.02) / 10.0 = 0.01
    CHECK_NEAR(out_dt, 0.01f, 1e-5);

    // Static/zero velocity preserves max_time_step
    poses[0].linear_velocity = Vec3f::zero();
    poses[1].linear_velocity = Vec3f::zero();
    CHECK(prod2->detect_adaptive(poses, 2, 64, 0.1f, std::numeric_limits<float>::quiet_NaN(), stream, out_dt, &err)
          == Status::Ok);
    CHECK_NEAR(out_dt, 0.1f, 1e-6);
}

void test_scene_validation_regressions() {
    auto make_base_scene = []() {
        CollisionScene s{};
        s.bodies.push_back(BodyDesc{true, Vec3f::zero(), Quatf::identity()});
        ColliderDesc c{};
        c.body = 0;
        c.shape = ShapeKind::Box;
        c.size = Vec3f(1.0f, 1.0f, 1.0f);
        s.colliders.push_back(c);
        return s;
    };

    std::string err;
    std::unique_ptr<CollisionProducer> prod;

    // dt == 0 is allowed, negative or NaN dt is rejected
    {
        CollisionScene s = make_base_scene();
        s.settings.dt = 0.0f;
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::Ok);
        s.settings.dt = -0.01f;
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidArgument);
        s.settings.dt = std::numeric_limits<float>::quiet_NaN();
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidArgument);
    }

    // Negative or non-finite box / sphere / capsule dimensions rejected
    {
        CollisionScene s = make_base_scene();
        s.colliders[0].size = Vec3f(-0.5f, 1.0f, 1.0f);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);

        s.colliders[0].shape = ShapeKind::Sphere;
        s.colliders[0].size = Vec3f(-0.2f, 0.0f, 0.0f);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);

        s.colliders[0].shape = ShapeKind::Capsule;
        s.colliders[0].size = Vec3f(0.2f, -0.1f, 0.0f);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);

        s.colliders[0].size = Vec3f(std::numeric_limits<float>::infinity(), 0.5f, 0.0f);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);
    }

    // Non-finite or zero-norm local_rotation rejected
    {
        CollisionScene s = make_base_scene();
        s.colliders[0].local_rotation = Quatf(0.0f, 0.0f, 0.0f, 0.0f);
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);

        s.colliders[0].local_rotation = Quatf(0.0f, 0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN());
        CHECK(CollisionProducer::create(s, CollisionFilter{}, prod, nullptr, &err) == Status::InvalidGeometry);
    }
}

}  // namespace

int main() {
    test_scene_and_newton_group_rules();
    test_export_layout_and_cross_world();
    test_broadphase_adaptive_and_estimate();
    test_scene_validation_regressions();
    std::printf("test_filtering_and_broadphase: PASS\n");
    return 0;
}
