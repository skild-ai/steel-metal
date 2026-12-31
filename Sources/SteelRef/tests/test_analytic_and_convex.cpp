// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/collision/analytic.hpp"
#include "steel_ref/collision/convex.hpp"
#include "steel_ref/collision/types.hpp"
#include "steel_ref/math/algebra.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

Quatf quat_axis_angle(Vec3f axis, float angle) {
    const float h = 0.5f * angle;
    const Vec3f n = normalized_or(axis, Vec3f::unit(2));
    return Quatf(n.x * std::sin(h), n.y * std::sin(h), n.z * std::sin(h), std::cos(h)).normalized();
}

std::vector<Vec3f> make_unit_cube_vertices(Vec3f half = Vec3f::splat(0.5f)) {
    std::vector<Vec3f> v;
    for (int k = 0; k < 8; ++k) {
        v.emplace_back(
            (k & 1) ? half.x : -half.x,
            (k & 2) ? half.y : -half.y,
            (k & 4) ? half.z : -half.z);
    }
    return v;
}

void test_infinite_plane_all_shapes() {
    CollisionScene scene{};
    ColliderDesc plane{};
    plane.body = 0;
    plane.shape = ShapeKind::InfinitePlane;
    plane.is_infinite_plane = true;

    CollisionProxy plane_body{};
    plane_body.position = Vec3f::zero();
    plane_body.rotation = Quatf::identity();

    std::vector<RawContactPoint> contacts;
    Vec3f bn, bt1, bt2;

    // 1. Sphere vs InfinitePlane
    {
        ColliderDesc sph{};
        sph.body = 1;
        sph.shape = ShapeKind::Sphere;
        sph.size = Vec3f(1.0f, 0.0f, 0.0f);  // radius 0.5
        CollisionProxy body{};
        body.position = Vec3f(0.0f, 0.0f, 0.45f);
        const int32_t n = collide_infinite_plane(scene, plane, plane_body, sph, body, 0.02f, contacts, bn, bt1, bt2);
        CHECK(n == 1);
        // plane is A, normal A->B is +Z, so basis_n (B->A) is -Z
        CHECK_NEAR(bn.z, -1.0f, 1e-5);
        CHECK_NEAR(contacts[0].r_b.z, -0.5f, 1e-5);
    }

    // 2. Capsule vs InfinitePlane (horizontal -> 2 endpoints)
    {
        ColliderDesc cap{};
        cap.body = 1;
        cap.shape = ShapeKind::Capsule;
        cap.size = Vec3f(1.0f, 0.25f, 0.0f);  // cyl_len=1, radius=0.25
        CollisionProxy body{};
        body.position = Vec3f(0.0f, 0.0f, 0.24f);
        body.rotation = quat_axis_angle(Vec3f(0.0f, 1.0f, 0.0f), 1.5707963f);  // horizontal along X
        const int32_t n = collide_infinite_plane(scene, plane, plane_body, cap, body, 0.02f, contacts, bn, bt1, bt2);
        CHECK(n == 2);
    }

    // 3. Cylinder (upright -> 4 cap points, side-lying -> 2 points), Cone (base -> 4), Ellipsoid (1)
    {
        ColliderDesc cyl{};
        cyl.body = 1;
        cyl.shape = ShapeKind::Cylinder;
        cyl.size = Vec3f(0.3f, 0.5f, 0.0f);
        CollisionProxy upright{};
        upright.position = Vec3f(0.0f, 0.0f, 0.49f);
        CHECK(collide_infinite_plane(scene, plane, plane_body, cyl, upright, 0.02f, contacts, bn, bt1, bt2) == 4);

        CollisionProxy side{};
        side.position = Vec3f(0.0f, 0.0f, 0.29f);
        side.rotation = quat_axis_angle(Vec3f(0.0f, 1.0f, 0.0f), 1.5707963f);
        CHECK(collide_infinite_plane(scene, plane, plane_body, cyl, side, 0.02f, contacts, bn, bt1, bt2) == 2);

        ColliderDesc cone{};
        cone.body = 1;
        cone.shape = ShapeKind::Cone;
        cone.size = Vec3f(0.4f, 0.5f, 0.0f);
        CollisionProxy cone_body{};
        cone_body.position = Vec3f(0.0f, 0.0f, 0.49f);
        CHECK(collide_infinite_plane(scene, plane, plane_body, cone, cone_body, 0.02f, contacts, bn, bt1, bt2) == 4);

        ColliderDesc ell{};
        ell.body = 1;
        ell.shape = ShapeKind::Ellipsoid;
        ell.size = Vec3f(0.5f, 0.3f, 0.4f);
        CollisionProxy ell_body{};
        ell_body.position = Vec3f(0.0f, 0.0f, 0.39f);
        CHECK(collide_infinite_plane(scene, plane, plane_body, ell, ell_body, 0.02f, contacts, bn, bt1, bt2) == 1);
    }

    // 4. Box vs InfinitePlane (flat face -> 4 corners)
    {
        ColliderDesc box{};
        box.body = 1;
        box.shape = ShapeKind::Box;
        box.size = Vec3f(1.0f, 1.0f, 1.0f);
        CollisionProxy body{};
        body.position = Vec3f(0.0f, 0.0f, 0.49f);
        CHECK(collide_infinite_plane(scene, plane, plane_body, box, body, 0.02f, contacts, bn, bt1, bt2) == 4);
    }

    // 5. Convex hull vs InfinitePlane (4-point greedy spread on 12-vertex prism)
    {
        ColliderDesc hull{};
        hull.body = 1;
        hull.shape = ShapeKind::ConvexHull;
        // Hexagonal prism: 6 bottom vertices at z=-0.5, 6 top at z=+0.5
        for (int k = 0; k < 6; ++k) {
            const float a = static_cast<float>(k) * 1.04719755f;
            hull.convex_hull_vertices.emplace_back(0.5f * std::cos(a), 0.5f * std::sin(a), -0.5f);
            hull.convex_hull_vertices.emplace_back(0.5f * std::cos(a), 0.5f * std::sin(a), +0.5f);
        }
        CollisionProxy body{};
        body.position = Vec3f(0.0f, 0.0f, 0.49f);
        const int32_t n = collide_infinite_plane(scene, plane, plane_body, hull, body, 0.02f, contacts, bn, bt1, bt2);
        CHECK(n == 4);
    }
}

void test_analytic_pairs_sat_and_capsule_coherence() {
    std::vector<RawContactPoint> contacts;
    Vec3f bn, bt1, bt2;

    // Sphere-Sphere
    {
        CollisionProxy a{Vec3f(0, 0, 0), Quatf::identity(), Vec3f(1, 0, 0), ShapeKind::Sphere, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy b{Vec3f(0.95f, 0, 0), Quatf::identity(), Vec3f(1, 0, 0), ShapeKind::Sphere, Vec3f::zero(), Vec3f::zero()};
        CHECK(collide_analytic_proxies(a, b, 0.01f, contacts, bn, bt1, bt2) == 1);
        CHECK_NEAR(bn.x, -1.0f, 1e-5);  // B -> A
    }

    // Sphere-Box
    {
        CollisionProxy sph{Vec3f(0, 0, 0.98f), Quatf::identity(), Vec3f(1, 0, 0), ShapeKind::Sphere, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy box{Vec3f(0, 0, 0), Quatf::identity(), Vec3f(1, 1, 1), ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        CHECK(collide_analytic_proxies(sph, box, 0.01f, contacts, bn, bt1, bt2) == 1);
        CHECK_NEAR(bn.z, 1.0f, 1e-5);  // B -> A (box to sphere)
    }

    // Capsule-Sphere and Capsule-Capsule
    {
        CollisionProxy cap{Vec3f(0, 0, 0), Quatf::identity(), Vec3f(1.0f, 0.2f, 0), ShapeKind::Capsule, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy sph{Vec3f(0.38f, 0, 0.2f), Quatf::identity(), Vec3f(0.4f, 0, 0), ShapeKind::Sphere, Vec3f::zero(), Vec3f::zero()};
        CHECK(collide_analytic_proxies(cap, sph, 0.01f, contacts, bn, bt1, bt2) == 1);

        CollisionProxy cap2{Vec3f(0.38f, 0, 0), quat_axis_angle(Vec3f(1, 0, 0), 1.5707963f), Vec3f(1.0f, 0.2f, 0),
                            ShapeKind::Capsule, Vec3f::zero(), Vec3f::zero()};
        CHECK(collide_analytic_proxies(cap, cap2, 0.01f, contacts, bn, bt1, bt2) == 1);
    }

    // Box-Box SAT face manifold + velocity-aware edge tolerance
    {
        CollisionProxy a{Vec3f(0, 0, 0), Quatf::identity(), Vec3f(1, 1, 1), ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy b{Vec3f(0, 0, 0.98f), Quatf::identity(), Vec3f(1, 1, 1), ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        CHECK(collide_analytic_proxies(a, b, 0.01f, contacts, bn, bt1, bt2) == 4);
        CHECK_NEAR(bn.z, -1.0f, 1e-5);

        // Edge-edge crossing configuration: rotate both boxes 45 deg around X/Y so edge separation is slightly shallower
        // than deep face separation when slow vs fast.
        CollisionProxy ea{Vec3f(0, 0, 0), quat_axis_angle(Vec3f(1, 0, 0), 0.785398f), Vec3f(1, 1, 1),
                          ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy eb{Vec3f(0, 0, 1.38f), quat_axis_angle(Vec3f(0, 1, 0), 0.785398f), Vec3f(1, 1, 1),
                          ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        const int32_t slow_n = collide_analytic_proxies(ea, eb, 0.02f, contacts, bn, bt1, bt2);
        CHECK(slow_n >= 1);
        eb.velocity_lin = Vec3f(0, 0, -5.0f);  // fast relative speed > 1
        const int32_t fast_n = collide_analytic_proxies(ea, eb, 0.02f, contacts, bn, bt1, bt2);
        CHECK(fast_n >= 1);
    }

    // Capsule-Box 3-seed coherence (horizontal capsule resting on top face of box)
    {
        CollisionProxy cap{Vec3f(0, 0, 0.69f), quat_axis_angle(Vec3f(0, 1, 0), 1.5707963f),
                           Vec3f(0.8f, 0.2f, 0), ShapeKind::Capsule, Vec3f::zero(), Vec3f::zero()};
        CollisionProxy box{Vec3f(0, 0, 0), Quatf::identity(), Vec3f(2.0f, 2.0f, 1.0f),
                           ShapeKind::Box, Vec3f::zero(), Vec3f::zero()};
        const int32_t n = collide_analytic_proxies(cap, box, 0.02f, contacts, bn, bt1, bt2);
        CHECK(n >= 2);
        CHECK_NEAR(bn.z, 1.0f, 1e-4);
    }
}

void test_convex_narrowphase_and_barrel_support() {
    // Barrel cylinder support: bulge radius > end radius at z = 0
    const Vec3f barrel_size(0.3f, 0.5f, 1.0f);  // r=0.3, h=0.5, barrel_R=1.0
    CHECK(valid_curved_size(ShapeKind::Cylinder, barrel_size));
    const Vec3f sup_x = curved_support(ShapeKind::Cylinder, Vec3f(1.0f, 0.0f, 0.0f), barrel_size);
    CHECK(sup_x.x > barrel_size.x + 0.05f);
    CHECK_NEAR(sup_x.x, curved_bounds_half(ShapeKind::Cylinder, barrel_size).x, 1e-6);

    // Translation-stable convex support center under large offset
    std::vector<Vec3f> shifted = make_unit_cube_vertices();
    const Vec3f big_offset(100000.0f, -50000.0f, 25000.0f);
    for (Vec3f& v : shifted) v += big_offset;
    const Vec3f center = stable_convex_support_center(shifted.data(), shifted.size());
    CHECK_NEAR(center.x, big_offset.x, 1e-3);
    CHECK_NEAR(center.y, big_offset.y, 1e-3);
    CHECK_NEAR(center.z, big_offset.z, 1e-3);

    // 1. GJK separated query
    {
        ConvexShapeDesc a{ConvexShapeKind::Sphere, Vec3f(0.5f, 0, 0), nullptr, 0};
        ConvexShapeDesc b{ConvexShapeKind::Cylinder, Vec3f(0.3f, 0.5f, 1.0f), nullptr, 0};
        ConvexQueryOptions opt{};
        opt.contact_threshold = 0.5f;
        ConvexManifold m{};
        ConvexFailure fail{};
        CHECK(convex_query(a, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
                           b, Transformf(Vec3f(0, 0, 1.2f), Quatf::identity()), opt, m, &fail));
        CHECK(m.algorithm == ConvexAlgorithm::Gjk);
        CHECK_NEAR(m.signed_distance, 0.2f, 1e-3);
        CHECK_NEAR(m.normal_a_to_b.z, 1.0f, 1e-3);
        CHECK(!m.contacts.empty());
    }

    // 2. MPR overlapping curved shapes (ellipsoid vs cone)
    {
        ConvexShapeDesc a{ConvexShapeKind::Ellipsoid, Vec3f(0.5f, 0.4f, 0.5f), nullptr, 0};
        ConvexShapeDesc b{ConvexShapeKind::Cone, Vec3f(0.4f, 0.5f, 0.0f), nullptr, 0};
        ConvexQueryOptions opt{};
        ConvexManifold m{};
        ConvexFailure fail{};
        CHECK(convex_query(a, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
                           b, Transformf(Vec3f(0, 0, 0.9f), Quatf::identity()), opt, m, &fail));
        CHECK(m.intersects());
        CHECK_NEAR(m.signed_distance, -0.1f, 1e-2);
        CHECK(!m.contacts.empty());
    }

    // 3. BoxFeature + multi-point manifold (wide Box vs smaller ConvexHull cube resting strictly inside face)
    {
        const std::vector<Vec3f> hull_verts = make_unit_cube_vertices(Vec3f(0.3f, 0.3f, 0.5f));
        ConvexShapeDesc a{ConvexShapeKind::Box, Vec3f(1.0f, 1.0f, 0.5f), nullptr, 0};
        ConvexShapeDesc b{ConvexShapeKind::ConvexHull, Vec3f::zero(), hull_verts.data(), hull_verts.size()};
        ConvexQueryOptions opt{};
        opt.contact_threshold = 0.02f;
        ConvexManifold m{};
        ConvexFailure fail{};
        CHECK(convex_query(a, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
                           b, Transformf(Vec3f(0, 0, 0.96f), Quatf::identity()), opt, m, &fail));
        CHECK(m.algorithm == ConvexAlgorithm::BoxFeature);
        CHECK(m.intersects());
        CHECK_NEAR(m.signed_distance, -0.04f, 1e-3);
        CHECK(m.contacts.size() >= 4);
    }

    // 3b. MPR + multi-point manifold (ConvexHull cube vs ConvexHull cube)
    {
        const std::vector<Vec3f> hull_verts = make_unit_cube_vertices(Vec3f::splat(0.5f));
        ConvexShapeDesc a{ConvexShapeKind::ConvexHull, Vec3f::zero(), hull_verts.data(), hull_verts.size()};
        ConvexShapeDesc b{ConvexShapeKind::ConvexHull, Vec3f::zero(), hull_verts.data(), hull_verts.size()};
        ConvexQueryOptions opt{};
        opt.contact_threshold = 0.02f;
        ConvexManifold m{};
        ConvexFailure fail{};
        CHECK(convex_query(a, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
                           b, Transformf(Vec3f(0, 0, 0.96f), Quatf::identity()), opt, m, &fail));
        CHECK(m.algorithm == ConvexAlgorithm::Mpr);
        CHECK(m.intersects());
        CHECK_NEAR(m.signed_distance, -0.04f, 1e-3);
        CHECK(m.contacts.size() >= 4);
    }

    // 4. convex_point_distance (outside & inside)
    {
        const std::vector<Vec3f> hull_verts = make_unit_cube_vertices(Vec3f::splat(0.5f));
        ConvexShapeDesc desc{ConvexShapeKind::ConvexHull, Vec3f::zero(), hull_verts.data(), hull_verts.size()};
        ValidatedConvexShape validated{};
        CHECK(convex_validate(desc, 0, validated));

        float dist = 0.0f;
        Vec3f grad = Vec3f::zero();
        CHECK(convex_point_distance(validated, Vec3f(0.8f, 0.0f, 0.0f), dist, grad));
        CHECK_NEAR(dist, 0.3f, 1e-3);
        CHECK_NEAR(grad.x, 1.0f, 1e-3);

        CHECK(convex_point_distance(validated, Vec3f(0.35f, 0.0f, 0.0f), dist, grad));
        CHECK(dist < 0.0f);
        CHECK_NEAR(dist, -0.15f, 1e-2);
    }
    // 5. Flat-cylinder certified cap & round witnesses (PR #135 fixture: thin pancake cylinder vs horizontal capsule)
    {
        CollisionScene dummy{};
        ColliderDesc cyl_col{};
        cyl_col.shape = ShapeKind::Cylinder;
        cyl_col.size = Vec3f(0.073f, 0.006f, 0.0f);

        ColliderDesc cap_col{};
        cap_col.shape = ShapeKind::Capsule;
        cap_col.size = Vec3f(0.01584f, 0.00336f, 0.0f);  // cyl_len=0.01584, radius=0.00336

        const ConvexShapeDesc cyl_desc = collider_to_convex_shape(dummy, cyl_col);
        const ConvexShapeDesc cap_desc = collider_to_convex_shape(dummy, cap_col);
        const Transformf cyl_pose(Vec3f(0.0f, 0.0f, 0.006f), Quatf::identity());
        const Quatf cap_rot = quat_axis_angle(Vec3f(0.0f, 1.0f, 0.0f), 1.57079632679f);

        ConvexQueryOptions opt{};
        opt.contact_threshold = 0.0004f;

        // 5a. Deep cap overlap at z = 0.010 (capsule centerline inside cylinder) -> certified cap witness:
        //     top cap at z=0.012, capsule bottom at 0.010 - 0.00336 = 0.00664 -> depth = 0.00536 m, normal = +Z.
        {
            const Transformf cap_pose(Vec3f(0.045f, 0.0f, 0.010f), cap_rot);
            ConvexManifold m{};
            ConvexFailure fail{};
            CHECK(convex_query(cyl_desc, cyl_pose, cap_desc, cap_pose, opt, m, &fail));
            CHECK(m.intersects());
            CHECK(std::fabs(m.normal_a_to_b.z) > 0.99f);
            CHECK(m.normal_a_to_b.z > 0.99f);
            CHECK_NEAR(-m.signed_distance, 0.00536f, 1e-4);

            // Reversed operand order (capsule A, cylinder B) gives opposite normal and identical depth.
            ConvexManifold m_rev{};
            CHECK(convex_query(cap_desc, cap_pose, cyl_desc, cyl_pose, opt, m_rev, &fail));
            CHECK(m_rev.intersects());
            CHECK(m_rev.normal_a_to_b.z < -0.99f);
            CHECK_NEAR(-m_rev.signed_distance, 0.00536f, 1e-4);
        }

        // 5b. Shallow cap overlap at z = 0.014 (capsule centerline above cap) -> analytic round-cylinder witness:
        //     top cap at z=0.012, capsule bottom at 0.014 - 0.00336 = 0.01064 -> depth = 0.00136 m, normal = +Z.
        {
            const Transformf cap_pose(Vec3f(0.045f, 0.0f, 0.014f), cap_rot);
            ConvexManifold m{};
            ConvexFailure fail{};
            CHECK(convex_query(cyl_desc, cyl_pose, cap_desc, cap_pose, opt, m, &fail));
            CHECK(m.intersects());
            CHECK(m.normal_a_to_b.z > 0.99f);
            CHECK_NEAR(-m.signed_distance, 0.00136f, 1e-4);

            ConvexManifold m_rev{};
            CHECK(convex_query(cap_desc, cap_pose, cyl_desc, cyl_pose, opt, m_rev, &fail));
            CHECK(m_rev.intersects());
            CHECK(m_rev.normal_a_to_b.z < -0.99f);
            CHECK_NEAR(-m_rev.signed_distance, 0.00136f, 1e-4);
        }

        // 5c. Non-round shape (small box) deeply overlapping flat cylinder cap -> certified cap witness.
        {
            ConvexShapeDesc box_desc{ConvexShapeKind::Box, Vec3f(0.005f, 0.005f, 0.004f), nullptr, 0};
            const Transformf box_pose(Vec3f(0.04f, 0.0f, 0.011f), Quatf::identity());
            ConvexManifold m{};
            ConvexFailure fail{};
            CHECK(convex_query(cyl_desc, cyl_pose, box_desc, box_pose, opt, m, &fail));
            CHECK(m.intersects());
            CHECK(m.normal_a_to_b.z > 0.99f);
            CHECK_NEAR(-m.signed_distance, 0.005f, 1e-4);  // 0.012 - (0.011 - 0.004) = 0.005
        }
    }
}

void test_steel_primitive_and_feature_slots() {
    // Ground plane vs box (4 bottom corners)
    primitive::PrimitiveShape box{2, Vec3f::splat(0.5f)};
    std::vector<primitive::PrimitiveContact> contacts;
    primitive::collide_primitive_ground(box, Transformf(Vec3f(0, 0, 0.48f), Quatf::identity()), 0.02f, contacts);
    CHECK(contacts.size() == 4);
    for (const auto& c : contacts) {
        CHECK_NEAR(c.normal_ab.z, -1.0f, 1e-5);  // box -> ground
    }

    // Box-box with persistent FeatureSlots
    FeatureSlots cache{};
    uint8_t reset_mask = 0;
    contacts.clear();
    primitive::collide_primitive_pair(
        box, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
        box, Transformf(Vec3f(0, 0, 0.98f), Quatf::identity()),
        0.02f, &cache, &reset_mask, contacts);
    CHECK(contacts.size() == 4);
    CHECK(reset_mask != 0);

    // Repeating same pose should keep identical slots with reset_mask == 0
    uint8_t reset_mask2 = 0xFF;
    std::vector<primitive::PrimitiveContact> contacts2;
    primitive::collide_primitive_pair(
        box, Transformf(Vec3f(0, 0, 0), Quatf::identity()),
        box, Transformf(Vec3f(0, 0, 0.98f), Quatf::identity()),
        0.02f, &cache, &reset_mask2, contacts2);
    CHECK(contacts2.size() == 4);
    CHECK(reset_mask2 == 0);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(contacts2[i].slot == contacts[i].slot);
    }

    // Explicit FeatureSlots eviction test
    FeatureSlots fc{};
    const int32_t f1[4] = {10, 20, 30, 40};
    int32_t s1[4] = {};
    const uint8_t m1 = fc.assign(f1, 4, s1);
    CHECK(m1 == 0x0F);
    const int32_t f2[4] = {20, 40, 50, 60};
    int32_t s2[4] = {};
    const uint8_t m2 = fc.assign(f2, 4, s2);
    CHECK(s2[0] == s1[1]);  // 20 preserved
    CHECK(s2[1] == s1[3]);  // 40 preserved
    CHECK((m2 & (1u << s2[0])) == 0);
    CHECK((m2 & (1u << s2[1])) == 0);
    CHECK((m2 & (1u << s2[2])) != 0);
    CHECK((m2 & (1u << s2[3])) != 0);
}

void test_traceable_signed_gap_double() {
    const double g1 = sphere_sphere_signed_gap<double>(
        Vec3d(0.0, 0.0, 0.0), 0.5, Vec3d(0.9, 0.0, 0.0), 0.5);
    CHECK_NEAR(g1, -0.1, 1e-12);

    const double g2 = sphere_plane_signed_gap<double>(
        Vec3d(1.0, 2.0, 0.75), 0.5, Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0));
    CHECK_NEAR(g2, 0.25, 1e-12);
}

}  // namespace

int main() {
    test_infinite_plane_all_shapes();
    test_analytic_pairs_sat_and_capsule_coherence();
    test_convex_narrowphase_and_barrel_support();
    test_steel_primitive_and_feature_slots();
    test_traceable_signed_gap_double();
    std::printf("test_analytic_and_convex: PASS\n");
    return 0;
}
