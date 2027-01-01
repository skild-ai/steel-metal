// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "test_framework.hpp"

#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/constraints/friction.hpp"
#include "steel_ref/constraints/friction_patches.hpp"
#include "steel_ref/constraints/impact.hpp"
#include "steel_ref/constraints/reduction.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

using namespace steel_ref;
using namespace steel_test;

// ════════════════════════════════════════════════════════════════════════════
// 1. Built-In Narrowphase, Box-Box Stack & SAT, Speculative Margin, Materials
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(builtin_narrowphase_sphere_box_capsule_ground) {
    const float dt = 0.005f;
    Options opt;
    opt.iterations = 20;

    // Sphere on ground
    {
        const float r = 0.25f;
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, 0.5f), Quatf::identity()));
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 300));
        EXPECT_NEAR(st.q[2], r, 3e-3);
        EXPECT_NEAR(st.qd[2], 0.0f, 2e-2);
    }

    // Box on ground
    {
        const Vec3f half(0.3f, 0.25f, 0.2f);
        ModelData m = make_single_free_body(
            2.0f, box_inertia(2.0f, half),
            ShapeDesc{ShapeType::Box, half},
            Transformf(Vec3f(0.0f, 0.0f, 0.45f), Quatf::identity()));
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 300));
        EXPECT_NEAR(st.q[2], half.z, 3e-3);
        EXPECT_NEAR(st.qd[2], 0.0f, 2e-2);
    }

    // Horizontal capsule on ground (axis rotated 90 deg about Y -> lies along X)
    {
        const float r = 0.15f;
        const float hl = 0.35f;
        const Quatf horiz = Quatf::from_axis_angle(Vec3f::unit(1), static_cast<float>(0.5 * kPi));
        ModelData m = make_single_free_body(
            1.5f, capsule_inertia(1.5f, r, hl),
            ShapeDesc{ShapeType::Capsule, Vec3f(r, hl, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, 0.4f), horiz));
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 300));
        EXPECT_NEAR(st.q[2], r, 3e-3);
        EXPECT_NEAR(st.qd[2], 0.0f, 2e-2);
    }
}

STEEL_TEST(box_box_stack_stability_and_sat_clipping) {
    // 3-box vertical stack with middle box rotated 45 deg about Z to exercise SAT face clipping
    const Vec3f half(0.25f, 0.25f, 0.25f);
    ModelBuilder mb;
    mb.m.ground_enabled = true;
    mb.m.ground_friction = 0.8f;
    for (int i = 0; i < 3; ++i) {
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = box_inertia(1.0f, half);
        bs.shape = ShapeDesc{ShapeType::Box, half};
        bs.friction = 0.8f;
        const Quatf rot = (i == 1)
            ? Quatf::from_axis_angle(Vec3f::unit(2), static_cast<float>(0.25 * kPi))
            : Quatf::identity();
        const float z = half.z + static_cast<float>(i) * (2.0f * half.z);
        mb.begin_articulation(0);
        mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, z), rot));
        mb.end_articulation();
    }
    ModelData m = mb.build();

    Options opt;
    opt.iterations = 24;
    Capacity cap;
    cap.max_rows_per_world = 256;
    RefSolver solver(m, opt, cap);
    OwnedState st(m);

    // Check SAT clipped manifold count between rotated box 1 and box 0 on first prepare + collide
    auto view = st.view();
    EXPECT_EQ(solver.prepare_step(view, 0.01f), Status::Ok);
    solver.collide(0.01f);
    int box01_contacts = 0;
    for (const auto& c : solver.workspace().step_contacts) {
        if ((c.body_a == 0 && c.body_b == 1) || (c.body_a == 1 && c.body_b == 0)) {
            ++box01_contacts;
        }
    }
    // 45-degree rotated overlapping squares clip to an octagon (capped at 8 contacts)
    EXPECT_GE(box01_contacts, 4);
    EXPECT_LE(box01_contacts, 8);

    // Run 300 steps and verify stack remains upright and stable
    EXPECT_TRUE(run_steps(solver, st, 0.005f, 300));
    for (int i = 0; i < 3; ++i) {
        const float expected_z = half.z + static_cast<float>(i) * (2.0f * half.z);
        EXPECT_NEAR(st.q[static_cast<size_t>(i * 7 + 0)], 0.0f, 2e-2);
        EXPECT_NEAR(st.q[static_cast<size_t>(i * 7 + 1)], 0.0f, 2e-2);
        EXPECT_NEAR(st.q[static_cast<size_t>(i * 7 + 2)], expected_z, 1.5e-2);
    }
}

STEEL_TEST(speculative_contact_margin_and_material_combine_rules) {
    // 1. Speculative contact margin catches fast approaching sphere without tunneling
    {
        const float r = 0.2f;
        // Start 0.03 m above ground moving down at -6 m/s with dt = 0.01 -> would penetrate by 0.03 m without speculative contact!
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r + 0.03f), Quatf::identity()),
            Vec3f(0.0f, 0.0f, -6.0f));
        Options opt;
        opt.contact_margin = 0.004f;
        opt.contact_speculative_scale = 1.0f;
        RefSolver solver(m, opt);
        OwnedState st(m);
        auto view = st.view();
        EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
        EXPECT_GE(solver.workspace().step_contacts.size(), 1u);
        // Should stop right at ground surface, never tunneling below z = r - 1e-3
        EXPECT_GE(st.q[2], r - 2e-3f);
    }

    // 2. Material combine rules: Average, Min, Multiply, Max
    const float fa = 0.4f, fb = 0.9f;
    const float ra = 0.2f, rb = 0.8f;
    struct Case { MaterialCombine mode; float exp_f; float exp_r; };
    const Case cases[4] = {
        {MaterialCombine::Average, 0.5f * (fa + fb), 0.5f * (ra + rb)},
        {MaterialCombine::Min, fa, ra},
        {MaterialCombine::Multiply, fa * fb, ra * rb},
        {MaterialCombine::Max, fb, rb},
    };
    for (const auto& cs : cases) {
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, 0.2f),
            ShapeDesc{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, 0.2f), Quatf::identity()));
        m.body_friction[0] = fa;
        m.body_restitution[0] = ra;
        m.ground_friction = fb;
        m.ground_restitution = rb;
        Options opt;
        opt.friction_combine = cs.mode;
        opt.restitution_combine = cs.mode;
        RefSolver solver(m, opt);
        OwnedState st(m);
        auto view = st.view();
        EXPECT_EQ(solver.prepare_step(view, 0.01f), Status::Ok);
        solver.collide(0.01f);
        EXPECT_EQ(solver.workspace().step_contacts.size(), 1u);
        EXPECT_NEAR(solver.workspace().step_contacts[0].mu, cs.exp_f, 1e-6);
        EXPECT_NEAR(solver.workspace().step_contacts[0].restitution, cs.exp_r, 1e-6);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. External Contact Stream: Validation, Paging, Recycling, KinematicRotation
// ════════════════════════════════════════════════════════════════════════════

namespace {

ExternalContactRecord make_ext_rec(
    int32_t sa, int32_t sb, int32_t world, int32_t feat,
    const Vec3f& pa, const Vec3f& pb, const Vec3f& n, float mu = 0.6f,
    float ta = 0.0f, float tb = 0.0f
) {
    ExternalContactRecord r{};
    r.shape_a = sa;
    r.shape_b = sb;
    r.world_index = world;
    r.feature = feat;
    r.point_a[0] = pa.x; r.point_a[1] = pa.y; r.point_a[2] = pa.z;
    r.thickness_a = ta;
    r.point_b[0] = pb.x; r.point_b[1] = pb.y; r.point_b[2] = pb.z;
    r.thickness_b = tb;
    r.normal[0] = n.x; r.normal[1] = n.y; r.normal[2] = n.z;
    r.friction = mu;
    return r;
}

}  // namespace

STEEL_TEST(external_contacts_transactional_validation_paging_and_recycling) {
    // 3 free bodies in world 0; shapes 0,1,2 -> bodies 0,1,2; shape 3 -> static ground (-1)
    ModelBuilder mb;
    mb.m.ground_enabled = false;
    for (int i = 0; i < 3; ++i) {
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = sphere_inertia(1.0f, 0.2f);
        bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)};
        mb.begin_articulation(0);
        mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(static_cast<float>(i) * 2.0f, 0.0f, 0.2f), Quatf::identity()));
        mb.end_articulation();
    }
    mb.m.contact_body_of_shape = {0, 1, 2, -1};
    ModelData m = mb.build();

    Options opt;
    opt.friction_model = FrictionModel::Point;
    Capacity cap;
    cap.max_rows_per_world = 128;
    cap.max_contact_pairs_per_world = 2;  // Tight pair limit to test overflow + O(1) cold-slot recycling!
    RefSolver solver(m, opt, cap, ContactStorageMode::ExternalOnly);
    OwnedState st(m);

    const std::vector<float> q_orig = st.q;
    const std::vector<float> qd_orig = st.qd;
    const Vec3f down(0.0f, 0.0f, -1.0f);

    auto expect_rejected_transactionally = [&](const std::vector<ExternalContactRecord>& recs,
                                               const std::vector<ExternalContactMaterial>& mats,
                                               Status expected_status) {
        ExternalContactStreamView stream{recs.data(), mats.data(),
                                         static_cast<int32_t>(recs.size()),
                                         static_cast<int32_t>(recs.size())};
        auto view = st.view();
        const int32_t step_before = solver.workspace().step_counter;
        const size_t cache_before = solver.workspace().external_pair_identity.size();
        const Status st_res = solver.step_with_contacts(view, stream, 0.01f);
        EXPECT_EQ(st_res, expected_status);
        EXPECT_EQ(solver.workspace().step_counter, step_before);
        EXPECT_EQ(solver.workspace().external_pair_identity.size(), cache_before);
        for (size_t i = 0; i < q_orig.size(); ++i) EXPECT_EQ(st.q[i], q_orig[i]);
        for (size_t i = 0; i < qd_orig.size(); ++i) EXPECT_EQ(st.qd[i], qd_orig[i]);
    };

    // (1) Bad world index
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 5, 1, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down)},
        {{0.0f, -1.0f}}, Status::InvalidArgument);

    // (2) Non-contiguous pair: (0,3), (1,3), (0,3)
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down),
         make_ext_rec(1, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(2, 0, 0), down),
         make_ext_rec(0, 3, 0, 2, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down)},
        {{0.0f, -1.0f}, {0.0f, -1.0f}, {0.0f, -1.0f}}, Status::InvalidArgument);

    // (3) Duplicate feature code within one pair
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 0, 7, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down),
         make_ext_rec(0, 3, 0, 7, Vec3f(0.1f, 0, -0.2f), Vec3f(0.1f, 0, 0), down)},
        {{0.0f, -1.0f}, {0.0f, -1.0f}}, Status::InvalidArgument);

    // (4) Non-finite payload (NaN point) and degenerate zero normal
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 0, 1, Vec3f(std::numeric_limits<float>::quiet_NaN(), 0, 0), Vec3f::zero(), down)},
        {{0.0f, -1.0f}}, Status::InvalidArgument);
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f::zero(), Vec3f::zero())},
        {{0.0f, -1.0f}}, Status::InvalidArgument);

    // (5) Pair capacity overflow: 3 distinct pairs when max_contact_pairs_per_world == 2
    expect_rejected_transactionally(
        {make_ext_rec(0, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down),
         make_ext_rec(1, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(2, 0, 0), down),
         make_ext_rec(2, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(4, 0, 0), down)},
        {{0.0f, -1.0f}, {0.0f, -1.0f}, {0.0f, -1.0f}}, Status::CapacityExceeded);

    // (6) Wide-manifold >8 paging: 12 unique features on pair (0,3) -> 2 pages (8 + 4), fits in cap == 2!
    {
        std::vector<ExternalContactRecord> recs;
        std::vector<ExternalContactMaterial> mats;
        for (int f = 0; f < 12; ++f) {
            const float x = 0.01f * static_cast<float>(f);
            recs.push_back(make_ext_rec(0, 3, 0, 100 + f, Vec3f(x, 0, -0.2f), Vec3f(x, 0, 0), down));
            mats.push_back({0.0f, -1.0f});
        }
        ExternalContactStreamView stream{recs.data(), mats.data(), 12, 12};
        auto view = st.view();
        EXPECT_EQ(solver.step_with_contacts(view, stream, 0.01f), Status::Ok);
        EXPECT_EQ(solver.workspace().step_contacts.size(), 12u);
        EXPECT_EQ(solver.workspace().external_pair_identity.size(), 2u);  // page 0 and page 1!
    }

    // (7) O(1) cold-slot recycling: fill slots with (0,3) & (1,3), then replace cold (0,3) with (2,3)
    solver.reset_history();
    st = OwnedState(m);
    {
        std::vector<ExternalContactRecord> r1 = {
            make_ext_rec(0, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(0, 0, 0), down),
            make_ext_rec(1, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(2, 0, 0), down),
        };
        std::vector<ExternalContactMaterial> m1(2, {0.0f, -1.0f});
        ExternalContactStreamView s1{r1.data(), m1.data(), 2, 2};
        auto view = st.view();
        EXPECT_EQ(solver.step_with_contacts(view, s1, 0.01f), Status::Ok);
        const int32_t id_pair1_before = solver.workspace().external_pair_identity.at(ExternalPairKey{0, 1, 3, 0});
        const int32_t id_pair0_before = solver.workspace().external_pair_identity.at(ExternalPairKey{0, 0, 3, 0});

        // Next step: keep (1,3) hot, replace cold (0,3) with (2,3)
        std::vector<ExternalContactRecord> r2 = {
            make_ext_rec(1, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(2, 0, 0), down),
            make_ext_rec(2, 3, 0, 1, Vec3f(0, 0, -0.2f), Vec3f(4, 0, 0), down),
        };
        ExternalContactStreamView s2{r2.data(), m1.data(), 2, 2};
        EXPECT_EQ(solver.step_with_contacts(view, s2, 0.01f), Status::Ok);
        EXPECT_EQ(solver.workspace().external_pair_identity.at(ExternalPairKey{0, 1, 3, 0}), id_pair1_before);
        EXPECT_EQ(solver.workspace().external_pair_identity.at(ExternalPairKey{0, 2, 3, 0}), id_pair0_before);
        EXPECT_TRUE(solver.workspace().external_pair_identity.find(ExternalPairKey{0, 0, 3, 0}) ==
                    solver.workspace().external_pair_identity.end());
    }
}

STEEL_TEST(external_contacts_kinematic_rotation_stick_slip_rebound) {
    // Rotating turntable about Z at origin with omega = (0, 0, 2.0) rad/s.
    // Free sphere at (1.0, 0.0, r) -> turntable surface velocity at contact is (0, +2.0, 0).
    const float r = 0.2f;
    struct TurntableResult {
        Vec3f v_com;
        Vec3f v_contact;
    };
    auto run_turntable = [&](float mu, float restitution, float init_z, float init_vz, int steps) -> TurntableResult {
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(1.0f, 0.0f, init_z), Quatf::identity()),
            Vec3f(0.0f, 0.0f, init_vz), Vec3f::zero(), /*ground_enabled=*/false);
        m.contact_body_of_shape = {0, -1};
        m.kinematic_rotations.push_back(KinematicRotation{-1, Transformf::identity(), Vec3f(0.0f, 0.0f, 2.0f)});
        m.kinematic_rotation_of_shape = {-1, 0};

        Options opt;
        opt.friction_model = FrictionModel::Point;
        opt.angular_damping = 0.0f;
        opt.restitution_velocity_threshold = 0.1f;
        RefSolver solver(m, opt, Capacity{}, ContactStorageMode::ExternalOnly);
        OwnedState st(m);

        // Built-in step() must refuse when kinematic_rotations is non-empty
        auto view = st.view();
        EXPECT_EQ(solver.step(view, 0.01f), Status::Unsupported);

        const float dt = 0.01f;
        for (int k = 0; k < steps; ++k) {
            const Vec3f pos(st.q[0], st.q[1], st.q[2]);
            const Quatf rot(st.q[3], st.q[4], st.q[5], st.q[6]);
            const Vec3f local_a = rot.act_inv(Vec3f(0.0f, 0.0f, -r));
            const Vec3f world_b(pos.x, pos.y, 0.0f);
            ExternalContactRecord rec = make_ext_rec(0, 1, 0, 1, local_a, world_b, Vec3f(0.0f, 0.0f, -1.0f), mu);
            ExternalContactMaterial mat{restitution, -1.0f};
            ExternalContactStreamView stream{&rec, &mat, 1, 1};
            EXPECT_EQ(solver.step_with_contacts(view, stream, dt), Status::Ok);
        }
        const Vec3f v_com(st.qd[0], st.qd[1], st.qd[2]);
        const Vec3f w_com(st.qd[3], st.qd[4], st.qd[5]);
        return {v_com, v_com + cross(w_com, Vec3f(0.0f, 0.0f, -r))};
    };

    // High friction: sphere rolls without slipping on the turntable moving at v_s = (0, 2, 0).
    // Exact rigid-sphere impulse physics: v_com.y = (2/7) * v_s = 0.5714 m/s, v_contact.y = v_s = 2.0 m/s!
    const auto res_stick = run_turntable(/*mu=*/0.8f, 0.0f, r, 0.0f, 20);
    // Low friction: slips with strictly smaller +Y velocity (bounded by mu*g*t = 0.05*9.81*0.2 ~ 0.098 m/s)
    const auto res_slip = run_turntable(/*mu=*/0.05f, 0.0f, r, 0.0f, 20);
    EXPECT_NEAR(res_stick.v_com.y, 2.0f / 3.5f, 0.03);
    EXPECT_NEAR(res_stick.v_contact.y, 2.0f, 0.1);
    EXPECT_GT(res_slip.v_com.y, 0.05f);
    EXPECT_LT(res_slip.v_com.y, 0.15f);
    EXPECT_GT(res_stick.v_com.y, res_slip.v_com.y * 4.0f);

    // Rebound on rotating surface: sphere hitting turntable with vz = -4.0, e = 0.75 rebounds upward (+Z)
    const auto res_rebound = run_turntable(/*mu=*/0.3f, 0.75f, r, -4.0f, 1);
    EXPECT_GT(res_rebound.v_com.z, 2.5f);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Contact Reduction: SupportPolygon & SpatialExtremes
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(contact_reduction_support_polygon_and_spatial_extremes) {
    ModelData m = make_single_free_body(
        1.0f, box_inertia(1.0f, Vec3f(0.5f, 0.5f, 0.5f)),
        ShapeDesc{ShapeType::Box, Vec3f(0.5f, 0.5f, 0.5f)},
        Transformf(Vec3f(0.0f, 0.0f, 0.5f), Quatf::identity()));

    // 1. SupportPolygon: 25 contacts on a 5x5 grid from 2 distinct compound shape pairs -> reduced to 4 corners!
    {
        std::vector<ContactPoint> contacts;
        int idx = 0;
        for (int ix = -2; ix <= 2; ++ix) {
            for (int iy = -2; iy <= 2; ++iy) {
                ContactPoint c;
                c.world = 0;
                c.body_a = 0;
                c.body_b = -1;
                c.shape_a = (idx % 2 == 0) ? 0 : 1;  // 2 distinct shape sources (compound pair)
                c.shape_b = 10;
                c.feature = static_cast<uint32_t>(idx);
                const float x = 0.25f * static_cast<float>(ix);
                const float y = 0.25f * static_cast<float>(iy);
                const float pen = (ix == -2 && iy == -2) ? -0.005f : -0.001f;
                c.point_a = Vec3f(x, y, pen);
                c.point_b = Vec3f(x, y, 0.0f);
                c.normal = Vec3f(0.0f, 0.0f, -1.0f);
                c.identity = (idx % 2) * WarmLayout::kContactsPerPair + (idx % 8);
                contacts.push_back(c);
                ++idx;
            }
        }
        Options opt;
        opt.contact_reduction_policy = ContactReductionPolicy::SupportPolygon;
        reduce_contacts(m, opt, contacts);
        EXPECT_EQ(contacts.size(), 4u);
        // Deepest corner (-0.5, -0.5) must be retained
        bool found_deepest = false;
        for (const auto& c : contacts) {
            if (std::fabs(c.point_a.x + 0.5f) < 1e-4f && std::fabs(c.point_a.y + 0.5f) < 1e-4f) {
                found_deepest = true;
            }
        }
        EXPECT_TRUE(found_deepest);
    }

    // 2. SpatialExtremes: 49 coplanar contacts in 1 cell + 1 normal bin -> reduced to <= 13, deepest retained;
    //    contacts in a second distinct normal bin are kept independently.
    {
        std::vector<ContactPoint> contacts;
        int idx = 0;
        // 49 contacts inside one 0.06m cell around (0, 0), normal = (0, 0, -1)
        for (int ix = -3; ix <= 3; ++ix) {
            for (int iy = -3; iy <= 3; ++iy) {
                ContactPoint c;
                c.world = 0;
                c.body_a = 0;
                c.body_b = -1;
                c.reduction_group_a = 0;
                c.reduction_group_b = 1;
                const float x = 0.004f * static_cast<float>(ix);
                const float y = 0.004f * static_cast<float>(iy);
                const float gap = (ix == 0 && iy == 0) ? -0.009f : ((idx % 3 == 0) ? 0.002f : -0.001f);
                c.point_a = Vec3f(x, y, gap);
                c.point_b = Vec3f(x, y, 0.0f);
                c.normal = Vec3f(0.0f, 0.0f, -1.0f);
                contacts.push_back(c);
                ++idx;
            }
        }
        // Add 1 contact with orthogonal normal (1, 0, 0) in a different icosahedral bin
        ContactPoint side;
        side.world = 0;
        side.body_a = 0;
        side.body_b = -1;
        side.reduction_group_a = 0;
        side.reduction_group_b = 1;
        side.point_a = Vec3f(0.0f, 0.0f, 0.0f);
        side.point_b = Vec3f(-0.002f, 0.0f, 0.0f);
        side.normal = Vec3f(1.0f, 0.0f, 0.0f);
        contacts.push_back(side);

        Options opt;
        opt.contact_reduction_policy = ContactReductionPolicy::SpatialExtremes;
        opt.contact_reduction_cell_size = 0.06f;
        reduce_contacts(m, opt, contacts);

        EXPECT_LE(contacts.size(), 14u);  // <= 13 from bottom bin + 1 from side bin
        EXPECT_GE(contacts.size(), 2u);
        bool found_deepest = false;
        bool found_side = false;
        for (const auto& c : contacts) {
            if (std::fabs(c.normal.z + 1.0f) < 1e-4f && std::fabs(c.point_a.z + 0.009f) < 1e-5f) {
                found_deepest = true;
            }
            if (std::fabs(c.normal.x - 1.0f) < 1e-4f) {
                found_side = true;
            }
        }
        EXPECT_TRUE(found_deepest);
        EXPECT_TRUE(found_side);
    }
}

STEEL_TEST(reduce_contact_indices_direct_api) {
    // Dense 3x3 grid of 9 planar contacts between compound shapes (multiple shape_b IDs)
    std::vector<ReducibleContact> contacts;
    for (int iy = -1; iy <= 1; ++iy) {
        for (int ix = -1; ix <= 1; ++ix) {
            ReducibleContact rc{};
            rc.index = static_cast<int32_t>(contacts.size());
            rc.world = 0;
            rc.body_a = 0;
            rc.body_b = 1;
            rc.shape_a = 0;
            rc.shape_b = 10 + (ix + 1);  // >= 2 distinct shape pairs so SupportPolygon reduces
            rc.point_a = Vec3f(static_cast<float>(ix) * 0.02f, static_cast<float>(iy) * 0.02f, 0.0f);
            rc.point_b = rc.point_a;
            rc.normal = Vec3f(0.0f, 0.0f, 1.0f);
            rc.gap = -0.005f - 0.0001f * static_cast<float>(std::abs(ix) + std::abs(iy));
            contacts.push_back(rc);
        }
    }

    const Vec3f body_pos[2] = {Vec3f::zero(), Vec3f(0.0f, 0.0f, 0.5f)};

    const auto all = reduce_contact_indices(
        ContactReductionPolicy::AllWitnesses, contacts.data(),
        static_cast<int32_t>(contacts.size()), 0.1f, body_pos, 2);
    EXPECT_EQ(all.size(), 9u);

    const auto poly = reduce_contact_indices(
        ContactReductionPolicy::SupportPolygon, contacts.data(),
        static_cast<int32_t>(contacts.size()), 0.1f, body_pos, 2);
    EXPECT_LE(poly.size(), 4u);
    EXPECT_GE(poly.size(), 3u);
    EXPECT_TRUE(std::is_sorted(poly.begin(), poly.end()));

    const auto spatial = reduce_contact_indices(
        ContactReductionPolicy::SpatialExtremes, contacts.data(),
        static_cast<int32_t>(contacts.size()), 0.5f, body_pos, 2, 0.01f);
    EXPECT_FALSE(spatial.empty());
    EXPECT_LT(spatial.size(), contacts.size());
    EXPECT_TRUE(std::is_sorted(spatial.begin(), spatial.end()));
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Impact Models (SteelBias vs AnalyticTargets) & Contact Impedance/Compliance
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(impact_models_steel_bias_and_analytic_targets) {
    // 1. Direct AnalyticTargets multi-bounce geometric accumulation unit test:
    //    Ball at gap = 0, start = -0.1 m/s, gravity a = -10 m/s^2, e = 0.5, dt = 0.2 s:
    //    bounce0 = 0.05, flight0 = 2*0.05/10 = 0.01 s, total infinite series time = 0.01 / (1 - 0.5) = 0.02 s < 0.2 s!
    //    AnalyticTargets must sum the geometric series and report exact settling (end_vel == 0)!
    {
        const float dt = 0.2f;
        const float start = -0.1f;
        const float predicted = start - 10.0f * dt;
        const auto res = impact_targets(0.0f, start, predicted, 0.5f, dt, 0.01f);
        EXPECT_TRUE(res.has_value());
        EXPECT_TRUE(res->has_rebound);
        EXPECT_NEAR(res->end_vel, 0.0f, 1e-6);
        EXPECT_NEAR(res->pos_vel, 0.0f, 1e-6);
    }

    //    Partial multi-bounce: dt = 0.012 s (exceeds first flight 0.01 s, lands in 2nd bounce of length 0.005 s)
    {
        const float dt = 0.012f;
        const float start = -0.1f;
        const float predicted = start - 10.0f * dt;
        const auto res = impact_targets(0.0f, start, predicted, 0.5f, dt, 0.01f);
        EXPECT_TRUE(res.has_value());
        // Remaining into 2nd bounce: t2 = 0.012 - 0.01 = 0.002 s, v2 = 0.025 m/s -> end_vel = 0.025 - 10*0.002 = 0.005
        EXPECT_NEAR(res->end_vel, 0.005f, 1e-5);
    }

    // 2. Full-solver bounce height & threshold test: SteelBias vs AnalyticTargets
    auto measure_bounce_apex = [](ImpactModel model_kind, float h0, float e, float threshold) -> float {
        const float r = 0.1f;
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r + h0), Quatf::identity()),
            Vec3f::zero(), Vec3f::zero(), true, 0.0f, e);
        m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        Options opt;
        opt.impact_model = model_kind;
        opt.restitution_velocity_threshold = threshold;
        opt.angular_damping = 0.0f;
        RefSolver solver(m, opt);
        OwnedState st(m);

        const float dt = 0.002f;
        bool bounced = false;
        float apex = 0.0f;
        for (int k = 0; k < 500; ++k) {
            auto view = st.view();
            EXPECT_EQ(solver.step(view, dt), Status::Ok);
            if (!bounced && st.qd[2] > 0.05f) {
                bounced = true;
            }
            if (bounced) {
                apex = std::max(apex, st.q[2] - r);
                if (st.qd[2] < 0.0f) break;
            }
        }
        return apex;
    };

    const float h0 = 1.0f;
    const float e = 0.8f;
    const float expected_apex = e * e * h0;  // 0.64 m
    const float apex_steel = measure_bounce_apex(ImpactModel::SteelBias, h0, e, 0.5f);
    const float apex_analytic = measure_bounce_apex(ImpactModel::AnalyticTargets, h0, e, 0.5f);
    EXPECT_NEAR(apex_steel, expected_apex, 0.04);
    EXPECT_NEAR(apex_analytic, expected_apex, 0.03);

    // Threshold suppression: drop from h = 0.01 m -> impact speed ~ 0.44 m/s < threshold 1.0 -> NO bounce!
    const float apex_suppressed = measure_bounce_apex(ImpactModel::SteelBias, 0.01f, 0.9f, 1.0f);
    EXPECT_LT(apex_suppressed, 1e-4f);
}

STEEL_TEST(contact_hertz_impedance_and_contact_compliance) {
    // 1. Frequency-based impedance (`contact_hertz` + `contact_damping_ratio`)
    {
        Options soft, stiff;
        soft.contact_hertz = 5.0f;
        soft.contact_damping_ratio = 1.0f;
        stiff.contact_hertz = 60.0f;
        stiff.contact_damping_ratio = 1.0f;

        float b_soft = 0.0f, imp_soft = 0.0f;
        float b_stiff = 0.0f, imp_stiff = 0.0f;
        soft.resolved_contact_impedance(0.01f, 12, 0, 1, b_soft, imp_soft);
        stiff.resolved_contact_impedance(0.01f, 12, 0, 1, b_stiff, imp_stiff);
        EXPECT_GT(imp_soft, imp_stiff);
        EXPECT_GT(b_stiff, b_soft);

        const float r = 0.2f;
        ModelData m = make_single_free_body(
            2.0f, sphere_inertia(2.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r + 0.1f), Quatf::identity()));
        RefSolver s_soft(m, soft), s_stiff(m, stiff);
        OwnedState st_soft(m), st_stiff(m);
        float min_z_soft = 10.0f, min_z_stiff = 10.0f;
        for (int k = 0; k < 100; ++k) {
            auto vs = st_soft.view();
            auto vt = st_stiff.view();
            EXPECT_EQ(s_soft.step(vs, 0.01f), Status::Ok);
            EXPECT_EQ(s_stiff.step(vt, 0.01f), Status::Ok);
            min_z_soft = std::min(min_z_soft, st_soft.q[2]);
            min_z_stiff = std::min(min_z_stiff, st_stiff.q[2]);
        }
        // Soft Hertz impedance dips noticeably deeper on impact than stiff impedance
        EXPECT_LT(min_z_soft, min_z_stiff - 5e-3f);
    }

    // 2. `contact_compliance = true`: Hooke's law equilibrium z_eq = r - m*g/ke
    {
        const float r = 0.25f;
        const float mass = 2.0f;
        const float ke = 500.0f;
        const float kd = 40.0f;
        ModelData m = make_single_free_body(
            mass, sphere_inertia(mass, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r), Quatf::identity()));
        m.body_compliance_ke[0] = ke;
        m.body_compliance_kd[0] = kd;

        Options opt;
        opt.contact_compliance = true;
        opt.iterations = 20;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 400));

        const float expected_deflection = mass * 9.81f / ke;  // 0.03924 m
        EXPECT_NEAR(st.q[2], r - expected_deflection, 2e-3);
        EXPECT_NEAR(st.qd[2], 0.0f, 1e-2);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. ALL 5 Friction Laws: Point, Patch, Bisection, BisectionDeSaxce, CoulombNewton
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(friction_disk_and_stop_event_unit_checks) {
    // 1. Anisotropic 2x2 friction_disk optimality & interior/boundary checks
    const float k00 = 3.0f, k11 = 1.5f, k01 = 0.4f;
    const Vec2f b_small(0.3f, -0.2f);
    const float rad = 2.0f;
    const Vec2f p_in = friction_disk(k00, k11, k01, b_small, rad);
    EXPECT_LT(length(p_in), rad);
    // Interior minimum satisfies K * p + b == 0
    EXPECT_NEAR(k00 * p_in.x + k01 * p_in.y + b_small.x, 0.0f, 1e-5);
    EXPECT_NEAR(k01 * p_in.x + k11 * p_in.y + b_small.y, 0.0f, 1e-5);

    // Boundary case: |p| == radius and K * p + b is anti-parallel to p (KKT: K p + b + eta p = 0, eta > 0)
    const Vec2f b_big(12.0f, -7.0f);
    const Vec2f p_bd = friction_disk(k00, k11, k01, b_big, rad);
    EXPECT_NEAR(length(p_bd), rad, 1e-4);
    const Vec2f grad(k00 * p_bd.x + k01 * p_bd.y + b_big.x,
                     k01 * p_bd.x + k11 * p_bd.y + b_big.y);
    const float cross_2d = grad.x * p_bd.y - grad.y * p_bd.x;
    EXPECT_NEAR(cross_2d, 0.0f, 1e-3);
    EXPECT_LT(dot(grad, p_bd), 0.0f);

    // 2. friction_disk_event stop fraction: body sliding at +0.2 m/s with small free acceleration
    //    reaches zero velocity mid-step and sticks under static_mu > dynamic_mu
    const auto ev = friction_disk_event(
        1.0f, 1.0f, 0.0f,
        /*free_v=*/Vec2f(0.25f, 0.0f),
        /*start_v=*/Vec2f(0.20f, 0.0f),
        /*normal_load=*/1.0f,
        /*dynamic_mu=*/0.4f,
        /*static_mu=*/0.6f);
    EXPECT_TRUE(ev.has_value());
    EXPECT_TRUE(ev->sticking);
    // Final velocity free_v + K * impulse should be ~ 0
    EXPECT_NEAR(0.25f + ev->impulse.x, 0.0f, 1e-4);
    EXPECT_NEAR(ev->impulse.y, 0.0f, 1e-5);
}

STEEL_TEST(all_five_friction_laws_incline_stick_vs_slip) {
    // Tilted gravity simulates an exact incline of angle theta:
    //   g = (g*sin(theta), 0, -g*cos(theta)) on horizontal ground z = 0!
    // Stick when tan(theta) < mu (e.g. theta = 20 deg, tan = 0.364 < mu = 0.6)
    // Slip  when tan(theta) > mu (e.g. theta = 40 deg, tan = 0.839 > mu = 0.6)
    const FrictionModel laws[5] = {
        FrictionModel::Point,
        FrictionModel::Patch,
        FrictionModel::Bisection,
        FrictionModel::BisectionDeSaxce,
        FrictionModel::CoulombNewton,
    };

    const Vec3f half(0.2f, 0.2f, 0.1f);
    const float mu = 0.6f;
    const float dt = 0.005f;
    const int steps = 200;  // T = 1.0 s

    for (FrictionModel law : laws) {
        auto run_incline = [&](float deg) -> std::pair<float, float> {
            const float rad = deg * static_cast<float>(kPi / 180.0);
            ModelData m = make_single_free_body(
                1.0f, box_inertia(1.0f, half),
                ShapeDesc{ShapeType::Box, half},
                Transformf(Vec3f(0.0f, 0.0f, half.z), Quatf::identity()),
                Vec3f::zero(), Vec3f::zero(), true, mu, 0.0f);
            m.gravity = Vec3f(9.81f * std::sin(rad), 0.0f, -9.81f * std::cos(rad));

            Options opt;
            opt.friction_model = law;
            opt.iterations = 30;
            RefSolver solver(m, opt);
            OwnedState st(m);
            EXPECT_TRUE(run_steps(solver, st, dt, steps));
            return {st.q[0], st.qd[0]};
        };

        // Stick at 20 deg (tan 20 = 0.364 < 0.6)
        const auto [x_stick, v_stick] = run_incline(20.0f);
        EXPECT_LT(std::fabs(v_stick), 0.02f);
        if (law == FrictionModel::Patch) {
            // Patch holds with virtually zero creep!
            EXPECT_LT(std::fabs(x_stick), 2e-3f);
        } else {
            EXPECT_LT(std::fabs(x_stick), 2e-2f);
        }

        // Slip at 40 deg (tan 40 = 0.839 > 0.6)
        // Analytic acceleration: a = g * (sin 40 - 0.6 * cos 40) = 1.797 m/s^2 (vs frictionless 6.306 m/s^2).
        // Point, Patch, and CoulombNewton solve exact maximum dissipation on anisotropic corners -> exact 1.797 m/s!
        // Bisection / BisectionDeSaxce use radial cone-clipping of -G_tt^-1 u_t on anisotropic corners (giving ~2.24 m/s).
        const auto [x_slip, v_slip] = run_incline(40.0f);
        EXPECT_GT(x_slip, 0.5f);
        if (law == FrictionModel::Point || law == FrictionModel::Patch || law == FrictionModel::CoulombNewton) {
            EXPECT_NEAR(v_slip, 1.797f, 0.02);
        } else {
            EXPECT_GT(v_slip, 1.5f);
            EXPECT_LT(v_slip, 3.0f);  // Strongly braked compared to frictionless 6.306 m/s
        }
    }

    // Verify Bisection ALSO hits exact analytic 1.797 m/s when tangent mobility G_tt is isotropic
    // (1-contact non-rotating D6 translational block on incline -> isotropic diagonal G_tt = I/m)
    {
        const float rad = 40.0f * static_cast<float>(kPi / 180.0);
        ModelBuilder mb;
        mb.m.ground_enabled = true;
        mb.m.ground_friction = mu;
        mb.m.gravity = Vec3f(9.81f * std::sin(rad), 0.0f, -9.81f * std::cos(rad));
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = sphere_inertia(1.0f, 0.2f);
        bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)};
        bs.friction = mu;
        std::vector<DofSpec> dofs(3);
        dofs[0].axis = Vec3f::unit(0);
        dofs[1].axis = Vec3f::unit(1);
        dofs[2].axis = Vec3f::unit(2); dofs[2].q0 = 0.2f;
        mb.begin_articulation(0);
        mb.add_joint(JointType::D6, -1, Transformf::identity(), Transformf::identity(), bs, dofs, /*d6_linear_count=*/3);
        mb.end_articulation();
        ModelData m_iso = mb.build();
        Options opt_bi;
        opt_bi.friction_model = FrictionModel::Bisection;
        opt_bi.iterations = 30;
        RefSolver s_bi(m_iso, opt_bi);
        OwnedState st_bi(m_iso);
        EXPECT_TRUE(run_steps(s_bi, st_bi, dt, steps));
        EXPECT_NEAR(st_bi.qd[0], 1.797f, 0.02);
    }

    // Direct coupled 3x3 cone complementarity check across modes 1, 2, 3
    const Vec3f g0(2.0f, 0.2f, -0.1f);
    const Vec3f g1(2.5f, 0.1f, 2.2f);
    const Vec3f u_free(-1.0f, 2.0f, -0.5f);
    for (int mode : {1, 2, 3}) {
        const auto res = solve_contact_cone(mode, g0, g1, u_free, 0.0f, 0.5f, 0.0f, 1e-6f, 1.0f, Vec3f::zero(), false);
        EXPECT_GT(res.ln, 0.0f);
        EXPECT_LE(std::hypot(res.lt0, res.lt1), 0.5f * res.ln + 1e-4f);
    }
}

STEEL_TEST(friction_patch_two_anchor_rotation_and_parallel_transport) {
    // 1. Parallel transport (`carried_displacement`) preserves magnitude and orthogonality to new normal
    const Vec3f n_old = normalized(Vec3f(0.0f, 0.0f, 1.0f));
    const Vec3f n_new = normalized(Vec3f(0.2f, -0.15f, 0.97f));
    const Vec3f tangent(0.05f, -0.03f, 0.0f);
    const Vec3f transported = carried_displacement(tangent, n_old, n_new);
    EXPECT_NEAR(length(transported), length(tangent), 1e-5);
    EXPECT_NEAR(dot(transported, n_new), 0.0f, 1e-5);

    // 2. SE(3) midpoint pose_motion matches pure rotation displacement
    const float ang = 0.1f;
    const Transformf prev(Vec3f::zero(), Quatf::identity());
    const Transformf curr(Vec3f::zero(), Quatf::from_axis_angle(Vec3f::unit(2), ang));
    const Vec3f pt(1.0f, 0.0f, 0.0f);
    const Vec3f mot = pose_motion(curr, prev, pt);
    EXPECT_NEAR(mot.x, 0.0f, 1e-5);
    EXPECT_NEAR(mot.y, ang, 1e-5);
    EXPECT_NEAR(mot.z, 0.0f, 1e-5);

    // 3. Wide box on ground uses 2 patch anchors, resisting yaw spin even without spin friction!
    const Vec3f half(0.4f, 0.4f, 0.1f);
    ModelData m = make_single_free_body(
        2.0f, box_inertia(2.0f, half),
        ShapeDesc{ShapeType::Box, half},
        Transformf(Vec3f(0.0f, 0.0f, half.z), Quatf::identity()),
        Vec3f::zero(), Vec3f(0.0f, 0.0f, 2.0f), true, 0.8f, 0.0f);
    Options opt;
    opt.friction_model = FrictionModel::Patch;
    opt.angular_damping = 0.0f;
    RefSolver solver(m, opt);
    OwnedState st(m);
    auto view = st.view();
    EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);

    // Check 2 anchors (4 friction rows for 4 contact corners) were built
    int friction_rows = 0;
    for (int32_t i = 0; i < solver.rows().worlds[0].count; ++i) {
        if (solver.rows().worlds[0].type[static_cast<size_t>(i)] == RowType::Friction) {
            ++friction_rows;
        }
    }
    EXPECT_EQ(friction_rows, 4);  // 2 anchors x 2 tangent axes!

    EXPECT_TRUE(run_steps(solver, st, 0.01f, 80));
    EXPECT_LT(std::fabs(st.qd[5]), 0.05f);  // 2-anchor couple stops yaw spin!
}

// ════════════════════════════════════════════════════════════════════════════
// 6. Adhesion, Free-Rigid Rolling/Spin Friction, Articulated Patch Torsion
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(contact_adhesion_ceiling_hold_and_release) {
    // Sphere suspended directly beneath a static ceiling box at z = 2.0 (bottom face at z = 1.8)
    auto run_ceiling = [](float gravity_z, float adhesion) -> float {
        const float r = 0.2f;
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, gravity_z);
        mb.add_static_shape(
            ShapeDesc{ShapeType::Box, Vec3f(1.0f, 1.0f, 0.2f)},
            Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()),
            0.8f, 0.0f, adhesion);
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = sphere_inertia(1.0f, r);
        bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)};
        bs.adhesion = 0.0f;
        mb.begin_articulation(0);
        mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.0f, 0.0f, 1.8f - r), Quatf::identity()));
        mb.end_articulation();
        ModelData m = mb.build();
        EXPECT_TRUE(m.has_contact_adhesion);

        Options opt;
        opt.iterations = 20;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 80));
        return st.q[2];
    };

    // Weight = 9.81 N < adhesion 20 N -> stays stuck under ceiling (z ~ 1.6)
    const float z_held = run_ceiling(-9.81f, 20.0f);
    EXPECT_NEAR(z_held, 1.6f, 2e-2);

    // Weight = 30 N > adhesion 20 N -> breaks free and falls well below 1.6
    const float z_fell = run_ceiling(-30.0f, 20.0f);
    EXPECT_LT(z_fell, 1.2f);
}

STEEL_TEST(free_rigid_rolling_and_spin_friction) {
    const float r = 0.25f;
    // 1. Rolling friction slows down a rolling sphere while zero rolling friction lets it roll freely
    auto roll_speed_after = [&](float rolling_coeff) -> float {
        const float v0 = 2.0f;
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r), Quatf::identity()),
            Vec3f(v0, 0.0f, 0.0f), Vec3f(0.0f, v0 / r, 0.0f), true, 0.8f, 0.0f);
        m.body_angular_friction[0] = Vec2f(0.0f, rolling_coeff);
        m.body_angular_damping[0] = 0.0f;
        Options opt;
        opt.angular_damping = 0.0f;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 80));
        return st.qd[0];
    };
    const float v_free = roll_speed_after(0.0f);
    const float v_roll = roll_speed_after(0.25f);
    EXPECT_NEAR(v_free, 2.0f, 0.05);
    EXPECT_LT(v_roll, 0.3f);

    // 2. Spin friction slows down a sphere spinning in place about +Z
    auto spin_rate_after = [&](float spin_coeff) -> float {
        ModelData m = make_single_free_body(
            1.0f, sphere_inertia(1.0f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r), Quatf::identity()),
            Vec3f::zero(), Vec3f(0.0f, 0.0f, 5.0f), true, 0.8f, 0.0f);
        m.body_angular_friction[0] = Vec2f(spin_coeff, 0.0f);
        m.body_angular_damping[0] = 0.0f;
        Options opt;
        opt.angular_damping = 0.0f;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 50));
        return st.qd[5];
    };
    const float w_free = spin_rate_after(0.0f);
    const float w_spin = spin_rate_after(0.3f);
    EXPECT_NEAR(w_free, 5.0f, 0.05);
    EXPECT_LT(w_spin, 0.5f);
}

STEEL_TEST(articulated_patch_torsion_shared_coulomb_budget) {
    // Articulated D6 body (linear X, linear Z, angular Z) with sphere touching ground & torsion_radius = 0.25.
    // Because it's a D6 articulation (not a standalone free rigid), Steel emits RowType::Torsion!
    auto run_torsion_case = [](float init_vx, float init_wz, bool& saw_torsion) -> float {
        const float r = 0.2f;
        ModelBuilder mb;
        mb.m.ground_enabled = true;
        mb.m.ground_friction = 0.5f;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);

        BodySpec bs;
        bs.mass = 2.0f;
        bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)};
        bs.friction = 0.5f;
        bs.torsion_radius = 0.25f;

        std::vector<DofSpec> dofs(3);
        dofs[0].axis = Vec3f::unit(0); dofs[0].q0 = 0.0f; dofs[0].qd0 = init_vx;
        dofs[1].axis = Vec3f::unit(2); dofs[1].q0 = r;    dofs[1].qd0 = 0.0f;
        dofs[2].axis = Vec3f::unit(2); dofs[2].q0 = 0.0f; dofs[2].qd0 = init_wz;

        mb.begin_articulation(0);
        mb.add_joint(
            JointType::D6, -1, Transformf::identity(), Transformf::identity(),
            bs, dofs, /*d6_linear_count=*/2);
        mb.end_articulation();
        ModelData m = mb.build();
        EXPECT_TRUE(m.has_contact_torsion);

        Options opt;
        opt.friction_model = FrictionModel::Patch;
        opt.iterations = 24;
        RefSolver solver(m, opt);
        OwnedState st(m);

        saw_torsion = false;
        for (int k = 0; k < 20; ++k) {
            auto view = st.view();
            EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
            const auto& wr = solver.rows().worlds[0];
            for (int32_t i = 0; i < wr.count; ++i) {
                if (wr.type[static_cast<size_t>(i)] == RowType::Torsion) {
                    saw_torsion = true;
                }
            }
        }
        return st.qd[2];
    };

    bool saw_static = false, saw_sliding = false;
    // Pure spin (no linear sliding): full torsion budget (mu * r * m * g = 0.5 * 0.25 * 19.62 = 2.45 Nm) brakes wz strongly!
    const float wz_no_slide = run_torsion_case(0.0f, 3.0f, saw_static);
    // Simultaneous fast linear sliding (vx = 8 m/s): linear friction consumes the Coulomb budget, so torsion braking drops!
    const float wz_sliding = run_torsion_case(8.0f, 3.0f, saw_sliding);

    EXPECT_TRUE(saw_static);
    EXPECT_TRUE(saw_sliding);
    EXPECT_LT(wz_no_slide, 0.2f);
    EXPECT_GT(wz_sliding, wz_no_slide + 1.0f);  // Shared Coulomb budget clearly reduces torsion torque!
}

// ════════════════════════════════════════════════════════════════════════════
// 7. Pinch Blocks (Heavy Articulated Jaw Pinching Light Block)
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(pinch_blocks_heavy_jaw_light_block_stability) {
    // Articulation 0: 2-jaw prismatic gripper (heavy 20 kg jaws driven inward from +-0.255 toward +-0.245)
    // Articulation 1: Light 0.1 kg free cube (half = 0.1) pinched between the jaws!
    ModelBuilder mb;
    mb.m.ground_enabled = true;
    mb.m.ground_friction = 0.8f;

    const Vec3f jaw_half(0.15f, 0.2f, 0.2f);
    const Vec3f block_half(0.1f, 0.1f, 0.1f);
    const float z_center = 0.3f;

    // Articulation 0: fixed base + left jaw (prismatic +X) + right jaw (prismatic -X)
    mb.begin_articulation(0);
    BodySpec base_bs;
    base_bs.mass = 50.0f;
    base_bs.inertia = Vec3f(1.0f, 1.0f, 1.0f);
    const int32_t base = mb.add_joint(
        JointType::Fixed, -1, Transformf(Vec3f(0.0f, 0.0f, z_center), Quatf::identity()),
        Transformf::identity(), base_bs);

    BodySpec jaw_bs;
    jaw_bs.mass = 20.0f;
    jaw_bs.inertia = box_inertia(20.0f, jaw_half);
    jaw_bs.shape = ShapeDesc{ShapeType::Box, jaw_half};
    jaw_bs.friction = 0.9f;

    DofSpec left_d;
    left_d.axis = Vec3f::unit(0);
    left_d.q0 = 0.0f;
    left_d.target_pos = 0.01f;  // Press gently inward onto block
    left_d.target_ke = 4000.0f;
    left_d.target_kd = 400.0f;
    left_d.effort_limit = 50.0f;
    const int32_t left_jaw = mb.add_joint(
        JointType::Prismatic, base,
        Transformf(Vec3f(-(block_half.x + jaw_half.x), 0.0f, 0.0f), Quatf::identity()),
        Transformf::identity(), jaw_bs, {left_d});

    DofSpec right_d;
    right_d.axis = Vec3f(-1.0f, 0.0f, 0.0f);
    right_d.q0 = 0.0f;
    right_d.target_pos = 0.01f;
    right_d.target_ke = 4000.0f;
    right_d.target_kd = 400.0f;
    right_d.effort_limit = 50.0f;
    const int32_t right_jaw = mb.add_joint(
        JointType::Prismatic, base,
        Transformf(Vec3f(+(block_half.x + jaw_half.x), 0.0f, 0.0f), Quatf::identity()),
        Transformf::identity(), jaw_bs, {right_d});
    mb.end_articulation();

    mb.add_collision_exclusion(left_jaw, right_jaw);

    // Articulation 1: light 0.1 kg pinched free block
    BodySpec block_bs;
    block_bs.mass = 0.1f;
    block_bs.inertia = box_inertia(0.1f, block_half);
    block_bs.shape = ShapeDesc{ShapeType::Box, block_half};
    block_bs.friction = 0.9f;
    mb.begin_articulation(0);
    mb.add_joint(
        JointType::Free, -1, Transformf::identity(), Transformf::identity(),
        block_bs, std::vector<DofSpec>(6), 0,
        Transformf(Vec3f(0.0f, 0.0f, z_center), Quatf::identity()));
    mb.end_articulation();

    ModelData m = mb.build();

    Options opt;
    opt.pinch_blocks = true;
    opt.friction_model = FrictionModel::Patch;
    opt.iterations = 20;
    Capacity cap;
    cap.max_rows_per_world = 256;
    RefSolver solver(m, opt, cap);
    OwnedState st(m);

    EXPECT_TRUE(run_steps(solver, st, 0.005f, 120));
    // Light block (coords start at index 2) stays stably held against gravity between the jaws!
    const int32_t q_blk = m.joint_q_start[3];
    const int32_t qd_blk = m.joint_qd_start[3];
    EXPECT_NEAR(st.q[static_cast<size_t>(q_blk + 0)], 0.0f, 0.03);
    EXPECT_GT(st.q[static_cast<size_t>(q_blk + 2)], z_center - 0.06f);  // Held against gravity!
    EXPECT_LT(std::fabs(st.qd[static_cast<size_t>(qd_blk + 0)]), 0.5f);
    EXPECT_LT(std::fabs(st.qd[static_cast<size_t>(qd_blk + 2)]), 0.5f);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. Velocity Limits (Releasable vs Fused), Mimics, Speed-Aware Limits, Capacity
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(velocity_limits_releasable_vs_fused_mimics_and_speed_aware_limits) {
    // 1. Velocity limits: releasable vs fused driven-DOF clamp
    for (bool fuse : {false, true}) {
        DofSpec ds;
        ds.target_ke = 500.0f;
        ds.target_kd = 10.0f;
        ds.target_pos = 10.0f;
        ds.effort_limit = 500.0f;
        ds.velocity_limit = 1.5f;
        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());

        Options opt;
        opt.fuse_joint_velocity_limits = fuse;
        opt.iterations = 20;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 30));

        int vel_limit_rows = 0;
        const auto& wr = solver.rows().worlds[0];
        for (int32_t i = 0; i < wr.count; ++i) {
            if (wr.type[static_cast<size_t>(i)] == RowType::VelocityLimit) {
                ++vel_limit_rows;
            }
        }
        if (fuse) {
            EXPECT_EQ(vel_limit_rows, 0);
        } else {
            EXPECT_EQ(vel_limit_rows, 2);
        }
        EXPECT_LE(std::fabs(st.qd[0]), 1.5f + 1e-3f);
        EXPECT_GT(st.qd[0], 1.4f);
    }

    // 2. Mimic constraint: follower = offset + scale * leader
    {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f::zero();
        mb.begin_articulation(0);
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        DofSpec leader;
        leader.axis = Vec3f::unit(0);
        leader.target_ke = 200.0f;
        leader.target_kd = 25.0f;
        leader.target_pos = 0.5f;
        const int32_t b0 = mb.add_joint(
            JointType::Prismatic, -1, Transformf::identity(), Transformf::identity(), bs, {leader});
        DofSpec follower;
        follower.axis = Vec3f::unit(1);
        follower.q0 = 0.1f;  // matches offset + scale * 0
        mb.add_joint(
            JointType::Prismatic, b0, Transformf::identity(), Transformf::identity(), bs, {follower});
        mb.end_articulation();
        mb.m.mimics.push_back(MimicConstraint{1, 0, 1, 0, /*offset=*/0.1f, /*scale=*/2.0f, true});
        ModelData m = mb.build();

        Options opt;
        opt.iterations = 24;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 150));
        EXPECT_NEAR(st.q[0], 0.5f, 1e-2);
        EXPECT_NEAR(st.q[1], 0.1f + 2.0f * st.q[0], 1e-2);
    }

    // 3. Speed-aware joint limit activation
    {
        DofSpec ds;
        ds.limit_lower = 0.0f;
        ds.q0 = 0.08f;  // > joint_limit_activation_gap (0.05)
        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());

        Options opt;
        opt.joint_limit_activation_gap = 0.05f;
        opt.joint_limit_activation_speed_scale = 2.0f;
        RefSolver solver(m, opt);

        // Stationary -> NOT activated
        {
            OwnedState st(m);
            st.qd[0] = 0.0f;
            auto view = st.view();
            EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
            EXPECT_EQ(solver.rows().worlds[0].count, 0);
        }
        // Moving fast toward limit (-10 m/s): reach = 0.05 + 2*0.01*10 = 0.25 >= 0.08 -> activated & stops at 0!
        {
            OwnedState st(m);
            st.qd[0] = -10.0f;
            auto view = st.view();
            EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
            EXPECT_EQ(solver.rows().worlds[0].count, 1);
            EXPECT_EQ(solver.rows().worlds[0].type[0], RowType::JointLimit);
            EXPECT_GE(st.q[0], -1e-4f);
        }
    }
}

STEEL_TEST(constraint_family_capacity_and_overflow_reporting) {
    // 2 boxes resting on ground => needs >= 12 rows in free_body family
    ModelData m = make_box_stack(2, Vec3f(0.25f, 0.25f, 0.25f), 1.0f, 0.8f);

    Options opt;
    opt.friction_model = FrictionModel::Point;

    // 1. Constraint-family cap drops whole contacts and latches sticky constraint_overflow
    //    without triggering world max_rows_per_world failure on checked step (matching Steel).
    {
        Capacity cap;
        cap.max_rows_per_world = 64;
        cap.has_constraint_families = true;
        cap.families.articulation = 32;
        cap.families.free_body = 4;  // Fits at most 1 complete 3-row contact

        RefSolver solver(m, opt, cap);
        OwnedState st(m);
        auto view = st.view();

        EXPECT_EQ(solver.step(view, 0.01f, /*checked=*/true), Status::Ok);
        EXPECT_EQ(solver.rows().worlds[0].count, 3);
        EXPECT_EQ(solver.workspace().constraint_overflow.size(), size_t{2});
        EXPECT_EQ(solver.workspace().constraint_overflow[0], uint8_t{1});
        EXPECT_EQ(solver.workspace().constraint_overflow[1], uint8_t{0});
        EXPECT_EQ(solver.check_constraint_capacity(), Status::CapacityExceeded);
        solver.reset_history();
        EXPECT_EQ(solver.check_constraint_capacity(), Status::Ok);
    }

    // 2. World max_rows_per_world overflow records demanded > emitted and rejects checked step.
    {
        Capacity cap;
        cap.max_rows_per_world = 4;  // Fits 1 complete 3-row contact

        RefSolver solver(m, opt, cap);
        OwnedState st(m);
        auto view = st.view();

        EXPECT_EQ(solver.step(view, 0.01f, /*checked=*/false), Status::Ok);
        EXPECT_EQ(solver.check_constraint_capacity(), Status::CapacityExceeded);
        EXPECT_TRUE(solver.workspace().row_capacity_usage[0].overflowed());
        EXPECT_EQ(solver.workspace().row_capacity_usage[0].emitted, 3);
        EXPECT_GT(solver.workspace().row_capacity_usage[0].demanded,
                  solver.workspace().row_capacity_usage[0].emitted);

        OwnedState st2(m);
        auto view2 = st2.view();
        EXPECT_EQ(solver.step(view2, 0.01f, /*checked=*/true), Status::CapacityExceeded);
    }
}

STEEL_TEST(unchecked_external_contact_overflow_drops_all_world_runs) {
    // 2 worlds, each with 2 separated free boxes (half-extent 0.1m) above z=0 ground.
    // World 0 has 1 touching pair (box 0 at z=0.095, box 1 at z=5.0) -> fits max_contact_pairs_per_world=1.
    // World 1 has 2 touching pairs (both boxes at z=0.095) -> overflows max_contact_pairs_per_world=1,
    // so ALL runs of world 1 must be dropped (0 contact rows, order-independent free fall).
    const Vec3f half(0.1f, 0.1f, 0.1f);
    auto make_model = [&](bool swap_w1_boxes) {
        ModelBuilder mb(2);
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = box_inertia(1.0f, half);
        bs.friction = 0.8f;

        const Vec3f w0_pos[2] = {Vec3f(-1.0f, 0.0f, 0.095f), Vec3f(1.0f, 0.0f, 5.0f)};
        const Vec3f w1_pos[2] = {
            swap_w1_boxes ? Vec3f(1.0f, 0.0f, 0.095f) : Vec3f(-1.0f, 0.0f, 0.095f),
            swap_w1_boxes ? Vec3f(-1.0f, 0.0f, 0.095f) : Vec3f(1.0f, 0.0f, 0.095f),
        };
        for (int32_t w = 0; w < 2; ++w) {
            for (int32_t b = 0; b < 2; ++b) {
                mb.begin_articulation(w);
                mb.add_joint(
                    JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                    bs, std::vector<DofSpec>(6), 0,
                    Transformf(w == 0 ? w0_pos[b] : w1_pos[b], Quatf::identity()));
                mb.end_articulation();
            }
        }
        ModelData m = mb.build();
        m.contact_body_of_shape = {0, 1, -1};  // per-world local bodies 0, 1 and static ground shape 2
        m.contact_body_of_shape_is_global = false;
        return m;
    };

    auto append_box_ground_contacts = [&](
        std::vector<ContactRecord>& recs, std::vector<ContactMaterial>& mats,
        int32_t world, int32_t shape_a, float box_x, int32_t corners
    ) {
        const float cx[4] = {-half.x, half.x, half.x, -half.x};
        const float cy[4] = {-half.y, -half.y, half.y, half.y};
        for (int32_t c = 0; c < corners; ++c) {
            ContactRecord r{};
            r.shape_a = shape_a;
            r.shape_b = 2;
            r.world_index = world;
            r.feature = c;
            r.point_a[0] = cx[c % 4];
            r.point_a[1] = cy[c % 4];
            r.point_a[2] = -half.z;
            r.point_b[0] = box_x + cx[c % 4];
            r.point_b[1] = cy[c % 4];
            r.point_b[2] = 0.0f;
            r.normal[2] = -1.0f;  // box -> ground
            r.friction = 0.8f;
            recs.push_back(r);
            mats.push_back(ContactMaterial{0.0f, 0.8f});
        }
    };

    const float dt = 1.0f / 240.0f;
    Options opt;
    opt.observables = kObserveContactForce;
    Capacity cap;
    cap.max_rows_per_world = 64;
    cap.max_contact_pairs_per_world = 1;

    // 1. Original order vs swapped box order in overflowing world 1.
    auto run_case = [&](bool swap_order, int32_t& out_w0_rows, int32_t& out_w1_rows) {
        ModelData m = make_model(swap_order);
        RefSolver solver(m, opt, cap, ContactStorageMode::ExternalOnly, ContactResponse::Immediate);
        EXPECT_TRUE(solver.is_valid());
        OwnedState st(solver.model());
        auto sv = st.view();

        std::vector<ContactRecord> recs;
        std::vector<ContactMaterial> mats;
        // World 0: 1 pair (box 0 touching ground)
        append_box_ground_contacts(recs, mats, 0, 0, -1.0f, 4);
        // World 1: 2 pairs (both boxes touching ground, order flipped when swap_order is true)
        if (!swap_order) {
            append_box_ground_contacts(recs, mats, 1, 0, -1.0f, 4);
            append_box_ground_contacts(recs, mats, 1, 1, 1.0f, 4);
        } else {
            append_box_ground_contacts(recs, mats, 1, 1, -1.0f, 4);
            append_box_ground_contacts(recs, mats, 1, 0, 1.0f, 4);
        }
        ContactStreamView stream{
            recs.data(), mats.data(),
            static_cast<int32_t>(recs.size()), static_cast<int32_t>(recs.size())};

        std::string err;
        EXPECT_EQ(solver.step_with_contacts(sv, stream, dt, &err, /*checked=*/false), Status::Ok);
        EXPECT_EQ(solver.workspace().external_pair_overflow[0], uint8_t{0});
        EXPECT_EQ(solver.workspace().external_pair_overflow[1], uint8_t{1});

        out_w0_rows = solver.rows().worlds[0].count;
        out_w1_rows = solver.rows().worlds[1].count;
        // No contact forces for overflowed world 1; world 0 still has active ground contact.
        int32_t w0_cf = 0, w1_cf = 0;
        for (const auto& cf : solver.contact_forces()) {
            if (cf.world == 0) ++w0_cf;
            if (cf.world == 1) ++w1_cf;
        }
        EXPECT_GT(w0_cf, 0);
        EXPECT_EQ(w1_cf, 0);
        return st;
    };

    int32_t w0_rows_a = -1, w1_rows_a = -1;
    int32_t w0_rows_b = -1, w1_rows_b = -1;
    const OwnedState st_a = run_case(false, w0_rows_a, w1_rows_a);
    const OwnedState st_b = run_case(true, w0_rows_b, w1_rows_b);

    EXPECT_GT(w0_rows_a, 0);
    EXPECT_EQ(w1_rows_a, 0);
    EXPECT_EQ(w1_rows_b, 0);

    // World 0 box 0 was pushed upward by ground contact; world 1 boxes fell freely under gravity.
    const float free_fall_z = 0.095f - 9.81f * dt * dt;
    EXPECT_GT(st_a.q[0 * 7 + 2], 0.095f);
    EXPECT_NEAR(st_a.q[2 * 7 + 2], free_fall_z, 1e-5);
    EXPECT_NEAR(st_a.q[3 * 7 + 2], free_fall_z, 1e-5);
    // Reordering the two boxes gives identical z and vz for both boxes in world 1.
    EXPECT_EQ(st_a.q[2 * 7 + 2], st_b.q[3 * 7 + 2]);
    EXPECT_EQ(st_a.q[3 * 7 + 2], st_b.q[2 * 7 + 2]);
    EXPECT_EQ(st_a.qd[2 * 6 + 2], st_b.qd[3 * 6 + 2]);
    EXPECT_EQ(st_a.qd[3 * 6 + 2], st_b.qd[2 * 6 + 2]);

    // 2. Single pair spanning >1 page (10 contacts -> 2 pages > limit 1) also drops all runs for that world.
    {
        ModelData m = make_model(false);
        RefSolver solver(m, opt, cap, ContactStorageMode::ExternalOnly, ContactResponse::Immediate);
        OwnedState st(solver.model());
        auto sv = st.view();
        std::vector<ContactRecord> recs;
        std::vector<ContactMaterial> mats;
        append_box_ground_contacts(recs, mats, 0, 0, -1.0f, 4);
        append_box_ground_contacts(recs, mats, 1, 0, -1.0f, 10);  // 2 pages > max_contact_pairs_per_world=1
        ContactStreamView stream{
            recs.data(), mats.data(),
            static_cast<int32_t>(recs.size()), static_cast<int32_t>(recs.size())};
        std::string err;
        EXPECT_EQ(solver.step_with_contacts(sv, stream, dt, &err, /*checked=*/false), Status::Ok);
        EXPECT_EQ(solver.workspace().external_pair_overflow[0], uint8_t{0});
        EXPECT_EQ(solver.workspace().external_pair_overflow[1], uint8_t{1});
        EXPECT_GT(solver.rows().worlds[0].count, 0);
        EXPECT_EQ(solver.rows().worlds[1].count, 0);
    }
}

int main() {
    return RUN_ALL_TESTS("test_constraints_and_friction");
}
