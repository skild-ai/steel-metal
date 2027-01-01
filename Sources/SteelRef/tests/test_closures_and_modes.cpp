// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "test_framework.hpp"

#include "steel_ref/constraints/closure_direct.hpp"
#include "steel_ref/constraints/closures.hpp"
#include "steel_ref/constraints/propagation.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/dynamics/rod_material.hpp"
#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace steel_ref;
using namespace steel_test;

namespace {

float measure_closure_gap(const RefSolver& solver, const OwnedState& st, int32_t c) {
    const auto& m = solver.model();
    const auto& ws = solver.workspace();
    const int32_t ba = m.closure_body_a[static_cast<size_t>(c)];
    const int32_t bb = m.closure_body_b[static_cast<size_t>(c)];
    const Vec3f pa = (ba >= 0) ? ws.body_q[static_cast<size_t>(ba)].point(m.closure_r_a[static_cast<size_t>(c)])
                               : m.closure_r_a[static_cast<size_t>(c)];
    const Vec3f pb = ws.body_q[static_cast<size_t>(bb)].point(m.closure_r_b[static_cast<size_t>(c)]);
    (void)st;
    return length(pb - pa);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. Loop Closures: Point, Hinge, Weld, Rotor (Analytic Decay), 6-DOF Cable Ring
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(loop_closures_point_hinge_and_weld) {
    const float dt = 0.005f;
    Options opt;
    opt.iterations = 32;
    opt.closure_extra_iterations = 4;
    opt.closure_compliance = 1e-4f;

    // 1. 4-bar point closure swinging under gravity
    {
        ModelData m = make_four_bar_loop(1.0f, 1.0f, 0.35f, /*lock_rot=*/false, /*use_hinge=*/false);
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 200));
        solver.forward_kinematics(st.q.data());
        EXPECT_LT(measure_closure_gap(solver, st, 0), 2e-3f);
        // Verify crank actually swung under gravity
        EXPECT_GT(std::fabs(st.q[0] - 0.35f), 0.1f);
    }

    // 2. Hinge closure between two free boxes: allows rotation about +Y, locks position & tilt
    {
        const Vec3f half(0.25f, 0.25f, 0.25f);
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);

        // Box 0 anchored to world via fixed joint; Box 1 is free and attached to Box 0 via a hinge closure!
        BodySpec bs0;
        bs0.mass = 2.0f;
        bs0.inertia = box_inertia(2.0f, half);
        mb.begin_articulation(0);
        const int32_t b0 = mb.add_joint(
            JointType::Fixed, -1, Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()),
            Transformf::identity(), bs0);
        mb.end_articulation();

        BodySpec bs1;
        bs1.mass = 1.0f;
        bs1.inertia = box_inertia(1.0f, half);
        mb.begin_articulation(0);
        const int32_t b1 = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs1, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.5f, 0.0f, 2.0f), Quatf::identity()));
        mb.end_articulation();

        mb.add_closure(
            b0, b1,
            Vec3f(0.25f, 0.0f, 0.0f),
            Vec3f(-0.25f, 0.0f, 0.0f),
            /*lock_rot=*/false, Quatf::identity(),
            /*hinge_axis_a=*/Vec3f::unit(1),
            /*hinge_axis_b=*/Vec3f::unit(1));

        ModelData m = mb.build();
        RefSolver solver(m, opt);
        OwnedState st(m);
        // Step 75 (t = 0.375 s) is near the bottom of the pendulum swing (z ~ 1.75 m)
        EXPECT_TRUE(run_steps(solver, st, dt, 75));
        solver.forward_kinematics(st.q.data());
        EXPECT_LT(measure_closure_gap(solver, st, 0), 3e-3f);
        EXPECT_LT(solver.workspace().body_q[1].pos.z, 1.80f);
        // Step 150 (t = 0.75 s) completes a ~180 deg swing to the opposite horizontal side (x ~ 0.0)
        EXPECT_TRUE(run_steps(solver, st, dt, 75));
        solver.forward_kinematics(st.q.data());
        EXPECT_LT(measure_closure_gap(solver, st, 0), 3e-3f);
        EXPECT_LT(solver.workspace().body_q[1].pos.x, 0.05f);
        // Hinge axis (+Y) on body 1 must stay aligned with world +Y throughout the full swing
        const Vec3f axis_b = solver.workspace().body_q[1].rot.act(Vec3f::unit(1));
        EXPECT_LT(length(cross(Vec3f::unit(1), axis_b)), 5e-3f);
    }

    // 3. Weld closure: two free bodies welded rigidly under asymmetric impulse
    {
        const Vec3f half(0.2f, 0.2f, 0.2f);
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f::zero();

        BodySpec bs;
        bs.mass = 1.5f;
        bs.inertia = box_inertia(1.5f, half);
        mb.begin_articulation(0);
        const int32_t b0 = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()));
        mb.end_articulation();

        const Quatf rest_q = Quatf::from_axis_angle(Vec3f::unit(2), 0.4f);
        mb.begin_articulation(0);
        const int32_t b1 = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.6f, 0.0f, 2.0f), rest_q));
        mb.end_articulation();

        mb.add_closure(
            b0, b1,
            Vec3f(0.3f, 0.0f, 0.0f),
            rest_q.act_inv(Vec3f(-0.3f, 0.0f, 0.0f)),
            /*lock_rot=*/true, rest_q);

        ModelData m = mb.build();
        RefSolver solver(m, opt);
        OwnedState st(m);
        // Kick body 0 linearly and angularly
        st.qd[1] = 1.5f;
        st.qd[5] = 2.0f;
        EXPECT_TRUE(run_steps(solver, st, dt, 100));
        solver.forward_kinematics(st.q.data());
        EXPECT_LT(measure_closure_gap(solver, st, 0), 3e-3f);
        const Quatf expected_q1 = (solver.workspace().body_q[0].rot * rest_q).normalized();
        EXPECT_LT(quat_angle_err(solver.workspace().body_q[1].rot, expected_q1), 5e-3);
    }
}

STEEL_TEST(loop_closure_rotor_damped_analytic_exponential_decay) {
    // Free sphere anchored at COM to world via a damped rotor closure (armature = 0, damping = c).
    // Analytic ODE: I * dw/dt = -c * w => w(t) = w0 * exp(-c * t / I).
    // Discrete implicit step: w_{k+1} = w_k / (1 + c * dt / I).
    const float I0 = 0.4f;
    const float c_damp = 1.2f;
    const float w0 = 4.0f;
    const float dt = 0.002f;
    const int steps = 250;  // T = 0.5 s

    ModelBuilder mb;
    mb.m.ground_enabled = false;
    mb.m.gravity = Vec3f::zero();
    BodySpec bs;
    bs.mass = 2.0f;
    bs.inertia = Vec3f(I0, I0, I0);
    bs.angular_damping = 0.0f;
    std::vector<DofSpec> dofs(6);
    dofs[5].qd0 = w0;
    mb.begin_articulation(0);
    const int32_t b0 = mb.add_joint(
        JointType::Free, -1, Transformf::identity(), Transformf::identity(),
        bs, dofs, 0, Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    mb.add_closure(
        -1, b0,
        Vec3f(0.0f, 0.0f, 1.0f), Vec3f::zero(),
        /*lock_rot=*/false, Quatf::identity(),
        Vec3f::zero(), Vec3f::zero(),
        /*armature=*/0.0f, /*damping=*/c_damp);

    ModelData m = mb.build();
    Options opt;
    opt.angular_damping = 0.0f;
    opt.iterations = 24;
    opt.cfm = 1e-8f;
    RefSolver solver(m, opt);
    OwnedState st(m);

    // Check 1-step exact implicit formula first
    auto view = st.view();
    EXPECT_EQ(solver.step(view, dt), Status::Ok);
    const float expected_step1 = w0 / (1.0f + c_damp * dt / I0);
    EXPECT_NEAR(st.qd[5], expected_step1, 1e-4);

    // Run remaining steps and compare against analytic exponential decay
    EXPECT_TRUE(run_steps(solver, st, dt, steps - 1));
    const double T = static_cast<double>(dt) * static_cast<double>(steps);
    const double w_analytic = static_cast<double>(w0) * std::exp(-static_cast<double>(c_damp) * T / static_cast<double>(I0));
    const double w_discrete = static_cast<double>(w0) / std::pow(1.0 + static_cast<double>(c_damp) * dt / I0, steps);
    EXPECT_NEAR(st.qd[5], w_discrete, 1e-3);
    EXPECT_NEAR(st.qd[5], w_analytic, 1e-2);
}

STEEL_TEST(cable_6dof_closed_ring_with_dahl_hysteresis) {
    // 6-segment hexagonal closed ring of 6-DOF extensible cable segments in XY plane,
    // closed by a 6-DOF cable closure between segment 5 and segment 0 with Dahl hysteresis!
    const int N = 6;
    const float side = 0.3f;
    const float R = side;  // Regular hexagon circumradius == side length
    const float turn = static_cast<float>(2.0 * kPi / N);  // 60 deg per vertex
    const Quatf rest_turn = Quatf::from_axis_angle(Vec3f::unit(1), turn);  // bend about +Y in XZ? Wait:
    // Let's orient the hexagon cleanly in the XZ plane so local +Z runs along each edge and +Y is out-of-plane!
    // Edge i goes from vertex i to vertex i+1 in XZ plane, rotated by i * turn about +Y.
    ModelBuilder mb;
    mb.m.ground_enabled = false;
    mb.m.gravity = Vec3f::zero();

    const float ke_lin = 1500.0f, kd_lin = 15.0f;
    const float ke_ang = 8.0f, kd_ang = 0.4f;
    const float dahl_eps = 0.2f, dahl_tau = 0.05f;

    mb.begin_articulation(0);
    // Body 0: free root at midpoint of edge 0, tangent along +Z
    BodySpec bs;
    bs.mass = 0.1f;
    bs.inertia = capsule_inertia(0.1f, 0.02f, 0.5f * side);
    bs.angular_damping = 0.0f;

    // Place hexagon vertices: v_i = R * (cos(a_i), 0, sin(a_i)) or build step-by-step from body 0!
    int32_t parent = mb.add_joint(
        JointType::Free, -1, Transformf::identity(), Transformf::identity(),
        bs, std::vector<DofSpec>(6), 0,
        Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()));

    for (int i = 1; i < N; ++i) {
        std::vector<DofSpec> dofs(6);
        for (int k = 0; k < 3; ++k) {
            dofs[static_cast<size_t>(k)].passive_stiffness = ke_lin;
            dofs[static_cast<size_t>(k)].passive_damping = kd_lin;
            dofs[static_cast<size_t>(k + 3)].passive_stiffness = ke_ang;
            dofs[static_cast<size_t>(k + 3)].passive_damping = kd_ang;
        }
        // Joint frame at end of parent (+0.5*side along Z), child starts at (-0.5*side along Z), rotated by rest_turn
        parent = mb.add_joint(
            JointType::Cable, parent,
            Transformf(Vec3f(0.0f, 0.0f, 0.5f * side), Quatf::identity()),
            Transformf(Vec3f(0.0f, 0.0f, -0.5f * side), Quatf::identity()),
            bs, dofs, 0,
            Transformf(Vec3f::zero(), rest_turn),
            rest_turn, dahl_eps, dahl_tau);
    }
    mb.end_articulation();

    // Closing cable from last body (N-1) back to body 0
    const float c_ke[6] = {ke_lin, ke_lin, ke_lin, ke_ang, ke_ang, ke_ang};
    const float c_kd[6] = {kd_lin, kd_lin, kd_lin, kd_ang, kd_ang, kd_ang};
    mb.add_cable_closure(
        N - 1, 0,
        Vec3f(0.0f, 0.0f, 0.5f * side),
        Vec3f(0.0f, 0.0f, -0.5f * side),
        Quatf::identity(), Quatf::identity(), rest_turn,
        c_ke, c_kd, dahl_eps, dahl_tau);

    (void)R;
    ModelData m = mb.build();
    EXPECT_TRUE(m.has_cable_joints);
    EXPECT_TRUE(m.has_dahl_hysteresis);

    Options opt;
    opt.iterations = 24;
    opt.angular_damping = 0.0f;
    RefSolver solver(m, opt);
    OwnedState st(m);

    // Verify ring starts closed
    solver.forward_kinematics(st.q.data());
    EXPECT_LT(measure_closure_gap(solver, st, 0), 1e-4f);

    // Apply opposite radial forces on bodies 0 and 3 to ovalize the ring, then release
    st.body_wrenches.assign(static_cast<size_t>(N * 6), 0.0f);
    st.body_wrenches[0 * 6 + 0] = -12.0f;
    st.body_wrenches[3 * 6 + 0] = +12.0f;
    EXPECT_TRUE(run_steps(solver, st, 0.005f, 80));

    // Dahl stress on the cable closure must now be nonzero
    const float closure_stress_mag = length(solver.workspace().dahl_closure_stress[0]);
    EXPECT_GT(closure_stress_mag, 0.05f);

    // Release forces and let ring settle: ring remains closed & finite with residual Dahl stress
    std::fill(st.body_wrenches.begin(), st.body_wrenches.end(), 0.0f);
    EXPECT_TRUE(run_steps(solver, st, 0.005f, 120));
    solver.forward_kinematics(st.q.data());
    EXPECT_LT(measure_closure_gap(solver, st, 0), 2e-2f);
    EXPECT_EQ(solver.workspace().dahl_closure_init[0], 1u);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. Eigenbasis, Direct Sparse Closure Solve, Refinements, Shifted Factor, Mixed
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(closure_eigenbasis_on_tilted_3d_planar_loop) {
    // Tilt the planar 4-bar loop by an arbitrary 3D rotation so its 2D constraint plane
    // is oblique to world X, Y, Z axes -> out-of-plane direction is null!
    const Quatf tilt = Quatf::from_axis_angle(normalized(Vec3f(1.0f, -0.7f, 0.5f)), 0.85f);
    ModelData m = make_four_bar_loop(1.0f, 1.0f, 0.4f, /*lock_rot=*/false, /*use_hinge=*/false, tilt);

    Options opt;
    opt.closure_eigenbasis = true;
    opt.iterations = 30;
    opt.closure_extra_iterations = 4;
    opt.closure_compliance = 1e-4f;
    RefSolver solver(m, opt);
    OwnedState st(m);

    EXPECT_TRUE(run_steps(solver, st, 0.005f, 200));

    // Eigenbasis must identify 2 live in-plane rows (scale > 0) and 1 null out-of-plane row (scale == 0)!
    int live_rows = 0;
    int null_rows = 0;
    for (int a = 0; a < 3; ++a) {
        if (solver.workspace().closure_row_scale[static_cast<size_t>(a)] > 0.0f) ++live_rows;
        else ++null_rows;
    }
    EXPECT_EQ(live_rows, 2);
    EXPECT_EQ(null_rows, 1);

    solver.forward_kinematics(st.q.data());
    EXPECT_LT(measure_closure_gap(solver, st, 0), 2e-3f);
    EXPECT_GT(std::fabs(st.q[0] - 0.4f), 0.1f);
}

STEEL_TEST(closure_direct_solve_agreement_refinements_shift_and_mixed_velocity_pass) {
    const float dt = 0.005f;
    const Quatf tilt = Quatf::from_axis_angle(normalized(Vec3f(0.4f, 0.3f, 0.8f)), 0.6f);
    ModelData m = make_four_bar_loop(1.0f, 1.0f, 0.45f, false, false, tilt);

    // 1. Direct sparse closure solve vs high-iteration iterative closure solve
    Options opt_direct;
    opt_direct.closure_direct_solve = true;
    opt_direct.closure_direct_eps = 1e-4f;
    opt_direct.closure_direct_refinements = 3;
    opt_direct.closure_direct_response_refinements = 2;
    opt_direct.iterations = 20;

    Options opt_iter;
    opt_iter.closure_direct_solve = false;
    opt_iter.closure_eigenbasis = true;
    opt_iter.closure_compliance = 1e-6f;
    opt_iter.closure_compliance_soft = 1e-8f;
    opt_iter.iterations = 200;
    opt_iter.closure_extra_iterations = 8;

    RefSolver s_direct(m, opt_direct);
    RefSolver s_iter(m, opt_iter);
    EXPECT_TRUE(s_direct.workspace().closure_direct_plan != nullptr);
    EXPECT_EQ(s_direct.workspace().closure_direct_plan->is_factored_closure[0], 1u);

    OwnedState st_direct(m), st_iter(m);
    EXPECT_TRUE(run_steps(s_direct, st_direct, dt, 100));
    EXPECT_TRUE(run_steps(s_iter, st_iter, dt, 100));

    for (int32_t d = 0; d < m.dof_count; ++d) {
        EXPECT_NEAR(st_direct.q[static_cast<size_t>(d)], st_iter.q[static_cast<size_t>(d)], 2e-2);
        EXPECT_NEAR(st_direct.qd[static_cast<size_t>(d)], st_iter.qd[static_cast<size_t>(d)], 5e-2);
    }
    s_direct.forward_kinematics(st_direct.q.data());
    EXPECT_LT(measure_closure_gap(s_direct, st_direct, 0), 1e-3f);

    // 2. Primal & response refinements with ground contact coupling (4-bar dropping onto ground)
    {
        ModelData m_c = make_four_bar_loop(1.0f, 1.0f, 0.4f, false, false, Quatf::identity(), 1.15f);
        m_c.ground_enabled = true;
        m_c.body_shape[1] = ShapeDesc{ShapeType::Sphere, Vec3f(0.15f, 0.0f, 0.0f)};

        Options o_ref0 = opt_direct;
        o_ref0.closure_direct_refinements = 0;
        o_ref0.closure_direct_response_refinements = 0;
        Options o_ref2 = opt_direct;
        o_ref2.closure_direct_refinements = 3;
        o_ref2.closure_direct_response_refinements = 2;

        RefSolver sr0(m_c, o_ref0), sr2(m_c, o_ref2);
        OwnedState st0(m_c), st2(m_c);
        EXPECT_TRUE(run_steps(sr0, st0, dt, 80));
        EXPECT_TRUE(run_steps(sr2, st2, dt, 80));
        sr2.forward_kinematics(st2.q.data());
        EXPECT_LT(measure_closure_gap(sr2, st2, 0), 2e-3f);
    }

    // 3. Shifted refactorization on near-singular pose:
    //    Unit test on ClosureDirectPlan::factor triggering fac.shifted == true, plus full solver at dead-center pose
    {
        // Construct a 2-DOF plan whose assembled K has an intentional near-zero Schur pivot
        const std::vector<int32_t> parent = {-1, 0};
        const std::vector<std::vector<int32_t>> supports = {{0, 1}};
        const auto plan = ClosureDirectPlan::build(parent, supports);
        // Singular H = [[1, 1], [1, 1]] (rank 1) + zero scaled_j -> second pivot drops below pivot_floor!
        const float dense_h[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const auto ha = plan.extract_ancestor_h(dense_h);
        const std::vector<std::vector<float>> scaled_j = {{0.0f, 0.0f}};
        const std::vector<int32_t> row_counts = {1};
        const auto K = plan.assemble(ha, scaled_j, row_counts);
        const auto fac = plan.factor(K, /*pivot_floor=*/1e-4f, /*pivot_shift=*/1e-2f);
        EXPECT_TRUE(fac.shifted);
        std::vector<float> rhs = {1.0f, -0.5f};
        plan.trisolve(fac.L, rhs);
        EXPECT_TRUE(std::isfinite(rhs[0]) && std::isfinite(rhs[1]));

        // Full solver at near-singular collinear dead-center pose (theta0 = 0) with tight pivot_floor
        ModelData m_sing = make_four_bar_loop(1.0f, 1.0f, 0.0f, /*lock_rot=*/false, /*use_hinge=*/false);
        Options o_sing;
        o_sing.closure_direct_solve = true;
        o_sing.closure_direct_eps = 1e-4f;
        o_sing.closure_direct_pivot_floor = 1e-4f;
        o_sing.closure_direct_pivot_shift = 1e-2f;
        RefSolver s_sing(m_sing, o_sing);
        OwnedState st_sing(m_sing);
        st_sing.applied_tau[0] = 2.0f;
        EXPECT_TRUE(run_steps(s_sing, st_sing, dt, 60));
        s_sing.forward_kinematics(st_sing.q.data());
        EXPECT_LT(measure_closure_gap(s_sing, st_sing, 0), 5e-3f);
    }

    // 4. Mixed direct rigid loop + iterative rotor closure + velocity pass!
    {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        // Same 4-bar geometry in articulation 0
        const float L = 1.0f, span = 1.0f, theta0 = 0.4f, z0 = 2.0f;
        auto link_bs = []() {
            BodySpec bs;
            bs.mass = 1.0f;
            bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
            return bs;
        };
        mb.begin_articulation(0);
        DofSpec d0; d0.axis = Vec3f::unit(1); d0.q0 = theta0;
        const int32_t b0 = mb.add_joint(
            JointType::Revolute, -1,
            Transformf(Vec3f(0.0f, 0.0f, z0), Quatf::identity()),
            Transformf(Vec3f(0.0f, 0.0f, 0.5f * L), Quatf::identity()), link_bs(), {d0});
        DofSpec d1; d1.axis = Vec3f::unit(1); d1.q0 = -theta0;
        const int32_t b1 = mb.add_joint(
            JointType::Revolute, b0,
            Transformf(Vec3f(0.0f, 0.0f, -0.5f * L), Quatf::identity()),
            Transformf(Vec3f(-0.5f * span, 0.0f, 0.0f), Quatf::identity()), link_bs(), {d1});
        DofSpec d2; d2.axis = Vec3f::unit(1); d2.q0 = theta0;
        const int32_t b2 = mb.add_joint(
            JointType::Revolute, b1,
            Transformf(Vec3f(0.5f * span, 0.0f, 0.0f), Quatf::identity()),
            Transformf(Vec3f(0.0f, 0.0f, -0.5f * L), Quatf::identity()), link_bs(), {d2});
        mb.end_articulation();

        // Closure 0: rigid point loop (DIRECT-FACTORED)
        mb.add_closure(-1, b2, Vec3f(span, 0.0f, z0), Vec3f(0.0f, 0.0f, 0.5f * L));
        // Closure 1: damped rotor closure on b0 (ITERATIVE, NOT factored!)
        mb.add_closure(-1, b0, Vec3f(0.0f, 0.0f, z0), Vec3f(0.0f, 0.0f, 0.5f * L),
                       false, Quatf::identity(), Vec3f::zero(), Vec3f::zero(), 0.0f, 2.0f);
        // Closure 2: compliant 6-DOF cable closure between world and b1 (ITERATIVE, NOT factored!)
        const float c_ke[6] = {100.0f, 100.0f, 100.0f, 2.0f, 2.0f, 2.0f};
        const float c_kd[6] = {5.0f, 5.0f, 5.0f, 0.2f, 0.2f, 0.2f};
        mb.add_cable_closure(
            -1, b1, Vec3f(0.5f * span, 0.0f, z0 - L), Vec3f::zero(),
            Quatf::identity(), Quatf::identity(), Quatf::identity(), c_ke, c_kd);

        ModelData m_mix = mb.build();
        Options o_mix;
        o_mix.closure_direct_solve = true;
        o_mix.iterations = 24;
        o_mix.velocity_iterations = 8;  // Exercise velocity pass with mixed direct + iterative closures!
        RefSolver s_mix(m_mix, o_mix);
        EXPECT_TRUE(s_mix.workspace().closure_direct_plan != nullptr);
        EXPECT_EQ(s_mix.workspace().closure_direct_plan->is_factored_closure[0], 1u);
        EXPECT_EQ(s_mix.workspace().closure_direct_plan->is_factored_closure[1], 0u);
        EXPECT_EQ(s_mix.workspace().closure_direct_plan->is_factored_closure[2], 0u);

        OwnedState st_mix(m_mix);
        EXPECT_TRUE(run_steps(s_mix, st_mix, dt, 100));
        s_mix.forward_kinematics(st_mix.q.data());
        EXPECT_LT(measure_closure_gap(s_mix, st_mix, 0), 2e-3f);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Closure Fracture & Canonical Load Warm-Start Transport
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(closure_fracture_and_canonical_warmstart_transport) {
    // 1. Closure fracture: heavy sphere hanging from world anchor with threshold = 15 N
    {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = sphere_inertia(1.0f, 0.2f);
        mb.begin_articulation(0);
        const int32_t b0 = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()));
        mb.end_articulation();
        mb.add_closure(
            -1, b0, Vec3f(0.0f, 0.0f, 2.0f), Vec3f::zero(),
            false, Quatf::identity(), Vec3f::zero(), Vec3f::zero(),
            0.0f, 0.0f, /*fracture=*/15.0f, /*fracture_linear=*/true);
        ModelData m = mb.build();

        Options opt;
        opt.iterations = 24;
        opt.closure_compliance = 1e-4f;
        RefSolver solver(m, opt);
        OwnedState st(m);

        // Weight = 9.81 N < 15 N -> stays intact!
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 30));
        EXPECT_EQ(solver.broken_closure_count(), 0);
        EXPECT_NEAR(st.q[2], 2.0f, 2e-2);

        // Increase gravity so weight = 30 N > 15 N -> fractures and falls!
        solver.set_uniform_gravity(Vec3f(0.0f, 0.0f, -30.0f));
        EXPECT_TRUE(run_steps(solver, st, 0.01f, 30));
        EXPECT_EQ(solver.broken_closure_count(), 1);
        EXPECT_LT(st.q[2], 1.3f);
    }

    // 2. Canonical load warm-start transport across dt change & rotated frames
    {
        const Quatf tilt = Quatf::from_axis_angle(normalized(Vec3f(1.0f, 0.5f, 0.2f)), 0.7f);
        ModelData m = make_four_bar_loop(1.0f, 1.0f, 0.4f, false, false, tilt);

        Options opt_warm;
        opt_warm.closure_eigenbasis = true;
        opt_warm.closure_warmstart = true;
        opt_warm.closure_compliance = 1e-4f;
        opt_warm.iterations = 24;

        Options opt_cold = opt_warm;
        opt_cold.closure_warmstart = false;

        RefSolver s_warm(m, opt_warm);
        OwnedState st_warm(m);
        // Settle/swing for 40 steps at dt = 0.01 so canonical load F is established
        EXPECT_TRUE(run_steps(s_warm, st_warm, 0.01f, 40));

        const int32_t base = s_warm.workspace().contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
        const Vec3f stored_force(
            s_warm.workspace().warm_lambda[static_cast<size_t>(base + 0)],
            s_warm.workspace().warm_lambda[static_cast<size_t>(base + 1)],
            s_warm.workspace().warm_lambda[static_cast<size_t>(base + 2)]);
        EXPECT_GT(length(stored_force), 0.1f);  // Nonzero canonical load stored in world coordinates!

        // Now jump dt from 0.01 -> 0.004 with only 2 iterations: warm-started load transports accurately across dt!
        OwnedState st_from_warm = st_warm;
        OwnedState st_from_cold = st_warm;
        Options o_2iter_warm = opt_warm; o_2iter_warm.iterations = 2;
        Options o_2iter_cold = opt_cold; o_2iter_cold.iterations = 2;
        s_warm.set_options(o_2iter_warm);

        RefSolver s_cold(m, o_2iter_cold);
        auto vw = st_from_warm.view();
        auto vc = st_from_cold.view();
        EXPECT_EQ(s_warm.step(vw, 0.004f), Status::Ok);
        EXPECT_EQ(s_cold.step(vc, 0.004f), Status::Ok);

        // Both stay valid, and canonical force stays finite and tightly closes the loop across dt jump
        s_warm.forward_kinematics(st_from_warm.q.data());
        s_cold.forward_kinematics(st_from_cold.q.data());
        EXPECT_LT(measure_closure_gap(s_warm, st_from_warm, 0), 5e-3f);
        EXPECT_LE(measure_closure_gap(s_warm, st_from_warm, 0),
                  measure_closure_gap(s_cold, st_from_cold, 0) + 1e-3f);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Immediate vs Propagation PGS, Branched treeFactor, Deferred Cable Prop
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(immediate_vs_propagation_pgs_tree_factor_and_deferred_cable) {
    const float dt = 0.005f;

    // 1. Exact single-contact-per-tree agreement between Immediate and Propagation
    {
        const float r = 0.2f;
        ModelData m = make_single_free_body(
            1.5f, sphere_inertia(1.5f, r),
            ShapeDesc{ShapeType::Sphere, Vec3f(r, 0.0f, 0.0f)},
            Transformf(Vec3f(0.0f, 0.0f, r + 0.05f), Quatf::identity()),
            Vec3f(1.2f, -0.5f, -0.3f));
        Options opt;
        opt.friction_model = FrictionModel::Point;
        opt.iterations = 20;
        RefSolver s_imm(m, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate);
        RefSolver s_prop(m, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Propagation);
        OwnedState st_imm(m), st_prop(m);
        EXPECT_TRUE(run_steps(s_imm, st_imm, dt, 100));
        EXPECT_TRUE(run_steps(s_prop, st_prop, dt, 100));
        for (size_t i = 0; i < st_imm.q.size(); ++i) {
            EXPECT_NEAR(st_imm.q[i], st_prop.q[i], 1e-4);
        }
        for (size_t i = 0; i < st_imm.qd.size(); ++i) {
            EXPECT_NEAR(st_imm.qd[i], st_prop.qd[i], 1e-4);
        }
    }

    // 2. Multi-contact branched tree: verify compute_tree_factor L^T D L == H AND diag_split > diag!
    {
        ModelBuilder mb;
        mb.m.ground_enabled = true;
        mb.m.ground_friction = 0.8f;

        mb.begin_articulation(0);
        // Free torso at z = 0.5
        BodySpec torso_bs;
        torso_bs.mass = 4.0f;
        torso_bs.inertia = box_inertia(4.0f, Vec3f(0.3f, 0.2f, 0.15f));
        const int32_t torso = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            torso_bs, std::vector<DofSpec>(6), 0,
            Transformf(Vec3f(0.0f, 0.0f, 0.5f), Quatf::identity()));

        // Left & right legs with revolute hips and spherical feet touching ground at z = 0.1
        auto add_leg = [&](float x_off) {
            BodySpec leg_bs;
            leg_bs.mass = 1.0f;
            leg_bs.inertia = sphere_inertia(1.0f, 0.1f);
            leg_bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)};
            leg_bs.friction = 0.8f;
            DofSpec hip;
            hip.axis = Vec3f::unit(1);
            hip.target_ke = 80.0f;
            hip.target_kd = 10.0f;
            hip.target_pos = 0.0f;
            mb.add_joint(
                JointType::Revolute, torso,
                Transformf(Vec3f(x_off, 0.0f, 0.0f), Quatf::identity()),
                Transformf(Vec3f(0.0f, 0.0f, 0.4f), Quatf::identity()),
                leg_bs, {hip});
        };
        add_leg(-0.25f);
        add_leg(+0.25f);
        mb.end_articulation();

        ModelData m = mb.build();
        Options opt;
        opt.friction_model = FrictionModel::Point;
        opt.iterations = 24;
        RefSolver solver(m, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Propagation);
        OwnedState st(m);

        // Step once to build rows and inspect treeFactor & diag_split
        auto view = st.view();
        EXPECT_EQ(solver.step(view, dt), Status::Ok);

        // Verify compute_tree_factor reconstructs H = L^T D L accurately
        const int32_t n = m.art_dof_count[0];
        const auto tf = compute_tree_factor(m, solver.workspace(), 0);
        const float* chol = solver.workspace().L_ptr(0);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < n; ++j) {
                // H_chol = L_chol * L_chol^T
                double h_chol = 0.0;
                for (int32_t k = 0; k <= std::min(i, j); ++k) {
                    h_chol += static_cast<double>(chol[i * n + k]) * static_cast<double>(chol[j * n + k]);
                }
                // H_tree = sum_k L_tree(k, i) * D(k) * L_tree(k, j), where L_tree(k, k) = 1 and L_tree(k, a) = tf[k*n+a] for ancestors a < k
                double h_tree = 0.0;
                for (int32_t k = 0; k < n; ++k) {
                    const double dkk = tf[static_cast<size_t>(k * n + k)];
                    const double lki = (i == k) ? 1.0 : ((i < k) ? tf[static_cast<size_t>(k * n + i)] : 0.0);
                    const double lkj = (j == k) ? 1.0 : ((j < k) ? tf[static_cast<size_t>(k * n + j)] : 0.0);
                    h_tree += lki * dkk * lkj;
                }
                EXPECT_NEAR(h_tree, h_chol, 1e-4);
            }
        }

        // Because both legs share the root torso (sharing == 2), diag_split MUST strictly exceed diag!
        const auto& wr = solver.rows().worlds[0];
        int split_contacts = 0;
        for (int32_t i = 0; i < wr.count; ++i) {
            if (wr.type[static_cast<size_t>(i)] == RowType::Contact && wr.is_propagation[static_cast<size_t>(i)] != 0) {
                EXPECT_GT(wr.diag_split[static_cast<size_t>(i)], wr.diag[static_cast<size_t>(i)]);
                ++split_contacts;
            }
        }
        EXPECT_EQ(split_contacts, 2);

        // Stand stably for 150 steps
        EXPECT_TRUE(run_steps(solver, st, dt, 150));
        EXPECT_NEAR(st.q[2], 0.5f, 3e-2);
    }

    // 3. Deferred propagation_interval > 1 on an eligible cable chain touching ground
    {
        ModelData m = make_cable_chain(
            5, 0.2f, /*extensible=*/true, 0.1f, 8.0f, 0.4f, 1500.0f, 15.0f,
            /*fixed_base=*/false, Vec3f(0.0f, 0.0f, 0.06f));
        m.ground_enabled = true;
        m.ground_friction = 0.6f;
        m.ground_restitution = 0.0f;
        for (auto& r : m.body_restitution) r = 0.0f;
        for (auto& f : m.body_friction) f = 0.6f;

        Options opt1;
        opt1.iterations = 16;
        opt1.propagation_interval = 1;
        Options opt4 = opt1;
        opt4.propagation_interval = 4;

        RefSolver s1(m, opt1, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Propagation);
        RefSolver s4(m, opt4, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Propagation);
        EXPECT_TRUE(s1.is_valid());
        EXPECT_TRUE(s4.is_valid());

        OwnedState st1(m), st4(m);
        EXPECT_TRUE(run_steps(s1, st1, dt, 120));
        EXPECT_TRUE(run_steps(s4, st4, dt, 120));

        // Cable settles cleanly on the ground at z ~ radius (0.02 m) without penetrating or blowing up
        auto bs4 = s4.world_body_states(st4.view());
        for (const auto& b : bs4) {
            EXPECT_GE(b.pose.pos.z, 0.01f);
            EXPECT_LT(b.pose.pos.z, 0.10f);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. Nesterov Momentum with Gradient Restart
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(nesterov_momentum_stack_and_articulated_chain) {
    // 1. Unsupported when paired with Propagation response
    {
        ModelData m = make_box_stack(2);
        Options opt;
        opt.nesterov_momentum = true;
        RefSolver s_bad(m, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Propagation);
        EXPECT_EQ(s_bad.init_status(), Status::Unsupported);
    }

    // 2. Enabling nesterov after construction without supports_nesterov returns Unsupported on step
    {
        ModelData m = make_box_stack(1);
        Options opt;
        opt.nesterov_momentum = false;
        RefSolver solver(m, opt);
        OwnedState st(m);
        opt.nesterov_momentum = true;
        solver.set_options(opt);
        auto view = st.view();
        EXPECT_EQ(solver.step(view, 0.01f), Status::Unsupported);
    }

    // 3. 4-box stack stability with Nesterov momentum
    {
        const Vec3f half(0.25f, 0.25f, 0.25f);
        ModelData m = make_box_stack(4, half, 1.0f, 0.8f);
        Options opt;
        opt.nesterov_momentum = true;
        opt.iterations = 16;
        Capacity cap;
        cap.max_rows_per_world = 256;
        RefSolver solver(m, opt, cap);
        EXPECT_TRUE(solver.is_valid());
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 250));
        for (int i = 0; i < 4; ++i) {
            const float exp_z = half.z + static_cast<float>(i) * (2.0f * half.z);
            EXPECT_NEAR(st.q[static_cast<size_t>(i * 7 + 2)], exp_z, 2e-2);
            EXPECT_LT(std::fabs(st.qd[static_cast<size_t>(i * 6 + 2)]), 0.05f);
        }
    }

    // 4. Articulated 3-link chain falling onto ground with Nesterov momentum
    {
        ModelData m = make_pendulum_chain(3, 0.4f, 1.0f, 0.8f, Vec3f::unit(1), 0.7f, 0.1f);
        m.ground_enabled = true;
        m.ground_friction = 0.6f;
        for (int i = 0; i < 3; ++i) {
            m.body_shape[static_cast<size_t>(i)] = ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)};
        }
        Options opt;
        opt.nesterov_momentum = true;
        opt.iterations = 16;
        RefSolver solver(m, opt);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 250));
        auto states = solver.world_body_states(st.view());
        for (const auto& b : states) {
            EXPECT_GE(b.pose.pos.z, 0.08f);  // Never penetrates ground
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. Island Sleeping: Speed Threshold, RMS Motion Threshold, Bit-Exact Freeze, Wakes
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(island_sleeping_speed_and_motion_threshold_freeze_and_wakes) {
    const Vec3f half(0.25f, 0.25f, 0.25f);
    const float dt = 0.01f;

    // 1. Speed-threshold sleeping on a 2-box stack: sleeps, skips rows, freezes q bit-exact, wakes on impulse & torque
    {
        ModelData m = make_box_stack(2, half, 1.0f, 0.8f);
        Options opt;
        opt.sleep_enabled = true;
        opt.sleep_quiet_time = 0.2f;  // 20 steps at dt = 0.01
        opt.sleep_linear_speed = 0.05f;
        opt.sleep_angular_speed = 0.15f;
        opt.iterations = 24;
        Capacity cap;
        cap.max_rows_per_world = 128;

        RefSolver solver(m, opt, cap);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 60));

        auto awake = solver.body_awake();
        EXPECT_EQ(awake.size(), 2u);
        EXPECT_EQ(awake[0], 0u);
        EXPECT_EQ(awake[1], 0u);

        // While asleep: capture bit-exact q, step 10 more times -> 0 constraint rows AND q bit-exact!
        const std::vector<float> q_frozen = st.q;
        for (int k = 0; k < 10; ++k) {
            auto view = st.view();
            EXPECT_EQ(solver.step(view, dt), Status::Ok);
            EXPECT_EQ(solver.rows().worlds[0].count, 0);
            EXPECT_EQ(std::memcmp(st.q.data(), q_frozen.data(), q_frozen.size() * sizeof(float)), 0);
        }

        // Wake trigger A: external force/impulse on bottom box via body_wrenches wakes ENTIRE island!
        st.body_wrenches.assign(static_cast<size_t>(m.body_count * 6), 0.0f);
        st.body_wrenches[0] = 50.0f;  // +X push on box 0
        auto view = st.view();
        EXPECT_EQ(solver.step(view, dt), Status::Ok);
        awake = solver.body_awake();
        EXPECT_EQ(awake[0], 1u);
        EXPECT_EQ(awake[1], 1u);  // Top box shares contact island -> wakes too!

        // Let it go back to sleep
        std::fill(st.body_wrenches.begin(), st.body_wrenches.end(), 0.0f);
        EXPECT_TRUE(run_steps(solver, st, dt, 80));
        awake = solver.body_awake();
        EXPECT_EQ(awake[0], 0u);
        EXPECT_EQ(awake[1], 0u);

        // Wake trigger B: external torque via applied_tau wakes the island!
        st.applied_tau[5] = 5.0f;  // Yaw torque on box 0
        view = st.view();
        EXPECT_EQ(solver.step(view, dt), Status::Ok);
        awake = solver.body_awake();
        EXPECT_EQ(awake[0], 1u);
        EXPECT_EQ(awake[1], 1u);
    }

    // 2. RMS displacement `sleep_motion_threshold` sleeping
    {
        ModelData m = make_box_stack(2, half, 1.0f, 0.8f);
        Options opt;
        opt.sleep_enabled = true;
        opt.sleep_quiet_time = 0.2f;
        opt.sleep_motion_threshold = 2.0e-3f;  // RMS material displacement threshold!
        opt.iterations = 24;
        Capacity cap;
        cap.max_rows_per_world = 128;

        RefSolver solver(m, opt, cap);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, dt, 80));
        auto awake = solver.body_awake();
        EXPECT_EQ(awake[0], 0u);
        EXPECT_EQ(awake[1], 0u);

        const std::vector<float> q_frozen = st.q;
        auto view = st.view();
        EXPECT_EQ(solver.step(view, dt), Status::Ok);
        EXPECT_EQ(solver.rows().worlds[0].count, 0);
        EXPECT_EQ(std::memcmp(st.q.data(), q_frozen.data(), q_frozen.size() * sizeof(float)), 0);
    }

    // 3. Wake trigger C: moving contact (a 3rd falling box hits the sleeping 2-box stack and wakes the island!)
    {
        ModelBuilder mb;
        mb.m.ground_enabled = true;
        mb.m.ground_friction = 0.8f;
        for (int i = 0; i < 3; ++i) {
            BodySpec bs;
            bs.mass = 1.0f;
            bs.inertia = box_inertia(1.0f, half);
            bs.shape = ShapeDesc{ShapeType::Box, half};
            bs.friction = 0.8f;
            // Boxes 0 & 1 stacked on ground; Box 2 starts high at z = 3.0 falling onto them!
            const float z = (i < 2) ? (half.z + static_cast<float>(i) * (2.0f * half.z)) : 3.2f;
            mb.begin_articulation(0);
            mb.add_joint(
                JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                bs, std::vector<DofSpec>(6), 0,
                Transformf(Vec3f(0.0f, 0.0f, z), Quatf::identity()));
            mb.end_articulation();
        }
        ModelData m = mb.build();

        Options opt;
        opt.sleep_enabled = true;
        opt.sleep_quiet_time = 0.15f;  // Boxes 0 & 1 fall asleep well before Box 2 arrives (~0.62 s)!
        opt.sleep_linear_speed = 0.05f;
        opt.sleep_angular_speed = 0.15f;
        opt.iterations = 24;
        Capacity cap;
        cap.max_rows_per_world = 192;

        RefSolver solver(m, opt, cap);
        OwnedState st(m);

        // At t = 0.30 s (30 steps): boxes 0 & 1 are asleep, box 2 is still falling awake!
        EXPECT_TRUE(run_steps(solver, st, dt, 30));
        auto awake_mid = solver.body_awake();
        EXPECT_EQ(awake_mid[0], 0u);
        EXPECT_EQ(awake_mid[1], 0u);
        EXPECT_EQ(awake_mid[2], 1u);

        // Step until impact (~0.70 s): moving box 2 collides and wakes the entire sleeping stack!
        bool woke_stack = false;
        for (int k = 0; k < 60; ++k) {
            auto view = st.view();
            EXPECT_EQ(solver.step(view, dt), Status::Ok);
            auto aw = solver.body_awake();
            if (aw[0] == 1u && aw[1] == 1u) {
                woke_stack = true;
                break;
            }
        }
        EXPECT_TRUE(woke_stack);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. Review Regressions: P0.5 (set_grasp), P1.4 (variable-dt closure warm),
//    P1.6 (integrate_state inactive/sleeping Dahl & body_q preservation)
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(p0_5_set_grasp_validation_and_direct_plan_rebuild) {
    // 2 worlds: world 0 has bodies 0, 1; world 1 has body 2.
    // Closures: c=0 (normal grasp slot in world 0), c=1 (cable closure in world 0), c=2 (grasp in world 1).
    ModelBuilder mb(2);
    mb.m.ground_enabled = false;
    BodySpec bs;
    bs.mass = 1.0f;
    bs.inertia = Vec3f(0.05f, 0.05f, 0.05f);
    bs.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)};

    mb.begin_articulation(0);
    const int32_t b0 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    mb.begin_articulation(0);
    const int32_t b1 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(1.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    mb.begin_articulation(1);
    const int32_t b2 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    // Closure 0 (world 0): initially grasping b0
    mb.add_closure(-1, b0, Vec3f(0.0f, 0.0f, 1.0f), Vec3f::zero(), true);
    // Closure 1 (world 0): cable closure
    const float ke[6] = {10.0f, 10.0f, 10.0f, 1.0f, 1.0f, 1.0f};
    const float kd[6] = {1.0f, 1.0f, 1.0f, 0.1f, 0.1f, 0.1f};
    mb.add_cable_closure(b0, b1, Vec3f::zero(), Vec3f::zero(),
                         Quatf::identity(), Quatf::identity(), Quatf::identity(), ke, kd);
    // Closure 2 (world 1): initially grasping b2
    mb.add_closure(-1, b2, Vec3f(0.0f, 0.0f, 1.0f), Vec3f::zero(), true);
    mb.m.closure_world_start = {0, 2, 3};

    ModelData m = mb.build();
    Options opt;
    opt.iterations = 16;
    opt.closure_direct_solve = true;

    RefSolver solver(m, opt);
    EXPECT_TRUE(solver.is_valid());

    // Reject cable closure slot
    EXPECT_EQ(solver.set_grasp(1, -1, b0, Vec3f::zero(), Vec3f::zero(), Quatf::identity()), Status::InvalidArgument);
    // Reject self-body grasp
    EXPECT_EQ(solver.set_grasp(0, b0, b0, Vec3f::zero(), Vec3f::zero(), Quatf::identity()), Status::InvalidArgument);
    // Reject cross-world child or parent
    EXPECT_EQ(solver.set_grasp(0, -1, b2, Vec3f::zero(), Vec3f::zero(), Quatf::identity()), Status::InvalidArgument);
    EXPECT_EQ(solver.set_grasp(0, b2, b0, Vec3f::zero(), Vec3f::zero(), Quatf::identity()), Status::InvalidArgument);
    EXPECT_EQ(solver.set_grasp(2, -1, b0, Vec3f::zero(), Vec3f::zero(), Quatf::identity()), Status::InvalidArgument);

    // Retarget closure 0 from b0 to b1 under closure_direct_solve -> rebuilds closure_direct_plan
    EXPECT_EQ(solver.set_grasp(0, -1, b1, Vec3f(1.0f, 0.0f, 1.0f), Vec3f::zero(), Quatf::identity()), Status::Ok);
    EXPECT_TRUE(solver.workspace().closure_direct_plan != nullptr);
    EXPECT_LT(solver.workspace().mass_factor_dt, 0.0f);  // Invalidated world 0 mass cache

    OwnedState st(solver.model());
    EXPECT_TRUE(run_steps(solver, st, 0.01f, 20));
    // b1 should remain held near z = 1.0 by retargeted grasp!
    EXPECT_NEAR(st.q[7 + 2], 1.0f, 0.05f);
}

STEEL_TEST(p1_4_prepare_closure_factors_variable_dt) {
    ModelBuilder mb(1);
    mb.m.ground_enabled = false;
    BodySpec bs;
    bs.mass = 1.0f;
    bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
    mb.begin_articulation(0);
    const int32_t b0 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();
    mb.add_closure(-1, b0, Vec3f(0.0f, 0.0f, 1.0f), Vec3f::zero(), false);
    ModelData m = mb.build();

    Options opt;
    opt.closure_warmstart = true;
    opt.closure_eigenbasis = false;
    opt.iterations = 12;

    RefSolver solver(m, opt);
    EXPECT_TRUE(solver.is_valid());
    OwnedState st(solver.model());
    auto sv = st.view();

    // Prepare rows at dt = 0.02f while previous_warm_dt is 0.01f
    EXPECT_EQ(solver.prepare_step(sv, 0.02f), Status::Ok);
    solver.build_rows(sv, 0.02f);
    solver.compute_responses(0.02f);
    solver.compute_rhs(0.02f);

    Workspace& ws = solver.workspace();
    RowStorage& rows = solver.rows();
    const size_t cbase = static_cast<size_t>(ws.contact_pair_warm_capacity) *
                         static_cast<size_t>(WarmLayout::kRowsPerPair);
    ws.previous_warm_dt = 0.01f;
    // Seed a stored force-unit warm value along axis 0 (force = 10 N)
    ws.warm_lambda[cbase + 0u] = 10.0f;
    ws.closure_row_scale[0u] = 1.0f;
    ws.closure_basis[0u] = Vec3f(1.0f, 0.0f, 0.0f);
    rows.worlds[0].lambda[0u] = 0.0f;

    prepare_closure_factors(solver.model(), opt, 0.02f, ws, rows, 0, true);
    // Warm-seeded impulse must use current dt (10 * 0.02 = 0.20), NOT previous_warm_dt (10 * 0.01 = 0.10)!
    EXPECT_NEAR(rows.worlds[0].lambda[0u], 0.20f, 1e-4f);
}

STEEL_TEST(p1_6_integrate_skips_inactive_and_preserves_cable_body_q) {
    // Model with 1 cable closure having Dahl hysteresis + 1 3-DOF inextensible cable articulation
    // (so both dahl_closure_init and carried_valid are allocated and exercised!).
    ModelBuilder mb(1);
    mb.m.ground_enabled = false;
    BodySpec bs;
    bs.mass = 1.0f;
    bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);

    mb.begin_articulation(0);
    const int32_t b0 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    mb.begin_articulation(0);
    const int32_t b1 = mb.add_joint(JointType::Free, -1, Transformf::identity(), Transformf::identity(),
                                    bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.5f, 0.0f, 1.0f), Quatf::identity()));
    mb.end_articulation();

    // Art 2: 3-DOF inextensible cable joint so carried_valid is allocated
    mb.begin_articulation(0);
    std::vector<DofSpec> cable3(3);
    for (int k = 0; k < 3; ++k) {
        cable3[static_cast<size_t>(k)].passive_stiffness = 5.0f;
        cable3[static_cast<size_t>(k)].passive_damping = 0.2f;
    }
    mb.add_joint(JointType::Cable, -1, Transformf(Vec3f(2.0f, 0.0f, 1.0f), Quatf::identity()),
                 Transformf::identity(), bs, cable3, 0, Transformf::identity());
    mb.end_articulation();

    const float ke[6] = {10.0f, 10.0f, 10.0f, 5.0f, 5.0f, 5.0f};
    const float kd[6] = {0.5f, 0.5f, 0.5f, 0.2f, 0.2f, 0.2f};
    mb.add_cable_closure(b0, b1, Vec3f::zero(), Vec3f::zero(),
                         Quatf::identity(), Quatf::identity(), Quatf::identity(),
                         ke, kd, /*dahl_eps_max=*/0.1f, /*dahl_tau=*/0.05f);
    ModelData m = mb.build();

    Options opt;
    RefSolver solver(m, opt);
    EXPECT_TRUE(solver.is_valid());
    EXPECT_EQ(solver.workspace().carried_valid.size(), 3u);
    OwnedState st(solver.model());
    st.qd[0] = 2.0f;   // non-zero linear vel on b0
    st.qd[3] = 1.5f;   // non-zero angular vel on b0
    st.qd[9] = -1.5f;  // non-zero angular vel on b1
    auto sv = st.view();

    EXPECT_EQ(solver.prepare_step(sv, 0.01f), Status::Ok);

    // Record pre-integration body_q & body_com_world: cable closure Dahl must NOT mutate them in-place!
    const std::vector<Transformf> bq_before = solver.workspace().body_q;
    const std::vector<Vec3f> com_before = solver.workspace().body_com_world;

    // Mark art 1 & art 2 inactive before integrate_state
    solver.workspace().art_active[1] = 0u;
    solver.workspace().art_active[2] = 0u;
    solver.workspace().carried_valid[2] = 0u;
    solver.integrate(sv, solver.workspace().v_hat.data(), solver.workspace().v_hat.data(), 0.01f);

    EXPECT_EQ(solver.workspace().carried_valid[2], 0u);  // Inactive cable art must NOT get carried_valid = 1
    EXPECT_EQ(solver.workspace().dahl_closure_init[0], 0u);  // Closure touching inactive art must skip Dahl!
    EXPECT_NEAR(solver.workspace().body_q[0].pos.x, bq_before[0].pos.x, 1e-7f);
    EXPECT_NEAR(solver.workspace().body_com_world[0].x, com_before[0].x, 1e-7f);

    // Now reactivate art 1 & art 2 and integrate: Dahl initializes, carried_valid sets,
    // AND ws.body_q/body_com_world stay unmutated!
    solver.workspace().art_active[1] = 1u;
    solver.workspace().art_active[2] = 1u;
    const std::vector<Transformf> bq_before2 = solver.workspace().body_q;
    const std::vector<Vec3f> com_before2 = solver.workspace().body_com_world;
    solver.integrate(sv, solver.workspace().v_hat.data(), solver.workspace().v_hat.data(), 0.01f);
    EXPECT_EQ(solver.workspace().dahl_closure_init[0], 1u);
    EXPECT_EQ(solver.workspace().carried_valid[2], 1u);
    EXPECT_NEAR(solver.workspace().body_q[0].pos.x, bq_before2[0].pos.x, 1e-7f);
    EXPECT_NEAR(solver.workspace().body_q[1].pos.x, bq_before2[1].pos.x, 1e-7f);
    EXPECT_NEAR(solver.workspace().body_com_world[0].x, com_before2[0].x, 1e-7f);
}

int main() {
    return RUN_ALL_TESTS("test_closures_and_modes");
}
