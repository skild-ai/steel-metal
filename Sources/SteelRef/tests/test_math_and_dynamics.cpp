// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "test_framework.hpp"

#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/free_rotation.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/dynamics/rod_material.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"
#include "steel_ref/math/sym3.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace steel_ref;
using namespace steel_test;

// ════════════════════════════════════════════════════════════════════════════
// 1. Spatial Algebra, Quaternions, Transforms, Sym3 & Inertia Utilities
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(spatial_algebra_identities) {
    const SpatialVecd a(Vec3d(1.2, -0.7, 2.3), Vec3d(-0.4, 1.5, 0.8));
    const SpatialVecd b(Vec3d(-2.1, 0.3, 1.1), Vec3d(0.9, -1.2, 0.5));
    const SpatialVecd c(Vec3d(0.6, 1.8, -0.9), Vec3d(1.3, 0.2, -1.7));
    const SpatialVecd f(Vec3d(3.0, -1.5, 2.2), Vec3d(-0.8, 2.4, 1.1));

    // Anti-symmetry: a x_m b == -(b x_m a)
    const SpatialVecd ab = a.cross_motion(b);
    const SpatialVecd ba = b.cross_motion(a);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(ab[i] + ba[i], 0.0, 1e-13);
    }

    // Jacobi identity: a x_m (b x_m c) + b x_m (c x_m a) + c x_m (a x_m b) == 0
    const SpatialVecd jac =
        a.cross_motion(b.cross_motion(c)) +
        b.cross_motion(c.cross_motion(a)) +
        c.cross_motion(a.cross_motion(b));
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(jac[i], 0.0, 1e-12);
    }

    // Dual cross product identity: dot(a x_m b, f) == -dot(b, a x* f)
    // Wait: let's verify sign: <a x_m b, f> = <(w_a x v_b + v_a x w_b), f_lin> + <w_a x w_b, f_ang>
    //   = <v_b, -(w_a x f_lin)> + <w_b, -(v_a x f_lin) - (w_a x f_ang)> = -<b, a x* f>
    const double lhs = a.cross_motion(b).dot(f);
    const double rhs = -b.dot(a.cross_force(f));
    EXPECT_NEAR(lhs, rhs, 1e-12);

    // CompositeInertia parallel-axis merge vs SpatialMatrix::transformed
    const double m1 = 2.5;
    const Vec3d I1_p(0.4, 0.7, 1.1);
    const Transformd X1(Vec3d(1.3, -0.8, 0.5), Quatd::from_axis_angle(normalized(Vec3d(1.0, 2.0, -1.0)), 0.7));

    const double m2 = 4.2;
    const Vec3d I2_p(0.9, 0.3, 1.4);
    const Transformd X2(Vec3d(-0.6, 1.7, -1.2), Quatd::from_axis_angle(normalized(Vec3d(-2.0, 0.5, 1.5)), 1.3));

    const Mat3d R1 = X1.rot.to_mat3();
    const Mat3d R2 = X2.rot.to_mat3();
    const CompositeInertiad ci1(m1, X1.pos, R1 * Mat3d::diagonal(I1_p) * R1.transpose());
    const CompositeInertiad ci2(m2, X2.pos, R2 * Mat3d::diagonal(I2_p) * R2.transpose());
    const CompositeInertiad ci_sum = ci1 + ci2;

    const SpatialMatrix<double> sm1 = SpatialMatrix<double>::from_body(m1, I1_p).transformed(X1);
    const SpatialMatrix<double> sm2 = SpatialMatrix<double>::from_body(m2, I2_p).transformed(X2);

    // Compare momentum & kinetic energy for arbitrary world-origin twist `v`
    const SpatialVecd v(Vec3d(0.7, -1.4, 2.1), Vec3d(-0.9, 0.6, 1.2));
    const SpatialVecd sm_mom = (sm1 * v) + (sm2 * v);
    const SpatialVecd v_com = v.twist_translated(ci_sum.center);
    const Vec3d f_com = ci_sum.mass * v_com.lin;
    const Vec3d t_com = ci_sum.rotational * v_com.ang;
    // Shift wrench from COM back to origin: (f, t + c x f)
    const SpatialVecd ci_mom(f_com, t_com + cross(ci_sum.center, f_com));

    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(ci_mom[i], sm_mom[i], 1e-12);
    }
    const double ke_sm = 0.5 * v.dot(sm_mom);
    const double ke_ci = 0.5 * (ci_sum.mass * dot(v_com.lin, v_com.lin) + dot(v_com.ang, t_com));
    EXPECT_NEAR(ke_ci, ke_sm, 1e-12);
}

STEEL_TEST(quaternion_and_transform_algebra) {
    const Quatd q1 = Quatd::from_axis_angle(normalized(Vec3d(1.0, -2.0, 3.0)), 1.1);
    const Quatd q2 = Quatd::from_axis_angle(normalized(Vec3d(-0.5, 1.5, 0.2)), -0.85);
    const Quatd q3 = Quatd::from_axis_angle(normalized(Vec3d(0.2, 0.3, -1.0)), 2.2);

    const Transformd t1(Vec3d(1.5, -2.0, 0.7), q1);
    const Transformd t2(Vec3d(-0.8, 3.1, -1.4), q2);
    const Transformd t3(Vec3d(0.4, 0.2, 2.5), q3);

    // q.act(v) == q.to_mat3() * v and q.act_inv(q.act(v)) == v
    const Vec3d v(2.3, -1.7, 0.9);
    const Vec3d qv = q1.act(v);
    const Vec3d mv = q1.to_mat3() * v;
    EXPECT_NEAR(vec3_dist(qv, mv), 0.0, 1e-13);
    EXPECT_NEAR(vec3_dist(q1.act_inv(qv), v), 0.0, 1e-13);

    // Transform inverse & composition associativity
    const Transformd id = t1 * t1.inverse();
    EXPECT_NEAR(vec3_dist(id.pos, Vec3d::zero()), 0.0, 1e-13);
    EXPECT_NEAR(quat_angle_err(id.rot, Quatd::identity()), 0.0, 1e-13);

    const Transformd lhs = (t1 * t2) * t3;
    const Transformd rhs = t1 * (t2 * t3);
    EXPECT_NEAR(vec3_dist(lhs.pos, rhs.pos), 0.0, 1e-13);
    EXPECT_NEAR(quat_angle_err(lhs.rot, rhs.rot), 0.0, 1e-13);

    // point & inv_point round-trip
    EXPECT_NEAR(vec3_dist(t1.inv_point(t1.point(v)), v), 0.0, 1e-13);
}

STEEL_TEST(sym3_principal_axes_and_d6_conversion) {
    // Build a known SPD symmetric matrix A = R * diag(5.0, 2.2, 0.7) * R^T
    const Quatd q_true = Quatd::from_axis_angle(normalized(Vec3d(1.0, 2.0, 3.0)), 0.95);
    const Mat3d R_true = q_true.to_mat3();
    const Vec3d d_true(5.0, 2.2, 0.7);
    const Mat3d A = R_true * Mat3d::diagonal(d_true) * R_true.transpose();

    double vals[3] = {};
    Vec3d vecs[3] = {};
    sym3_eig_desc(A.m[0][0], A.m[0][1], A.m[0][2], A.m[1][1], A.m[1][2], A.m[2][2], vals, vecs);

    EXPECT_NEAR(vals[0], 5.0, 1e-12);
    EXPECT_NEAR(vals[1], 2.2, 1e-12);
    EXPECT_NEAR(vals[2], 0.7, 1e-12);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(length(vecs[i]), 1.0, 1e-12);
        // Canonical sign: largest magnitude component >= 0
        const double ax = std::fabs(vecs[i].x), ay = std::fabs(vecs[i].y), az = std::fabs(vecs[i].z);
        double dom = vecs[i].x;
        if (ay > ax && ay >= az) dom = vecs[i].y;
        else if (az > ax && az > ay) dom = vecs[i].z;
        EXPECT_GE(dom, 0.0);
        for (int j = i + 1; j < 3; ++j) {
            EXPECT_NEAR(dot(vecs[i], vecs[j]), 0.0, 1e-12);
        }
    }
    const Mat3d V = Mat3d::from_cols(vecs[0], vecs[1], vecs[2]);
    const Mat3d A_rec = V * Mat3d::diagonal(Vec3d(vals[0], vals[1], vals[2])) * V.transpose();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(A_rec.m[r][c], A.m[r][c], 1e-12);
        }
    }

    // principal_axes_of_inertia
    Mat3f Af;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            Af.m[r][c] = static_cast<float>(A.m[r][c]);
    Vec3f p_out;
    Quatf rot_out;
    EXPECT_TRUE(principal_axes_of_inertia(Af, p_out, rot_out));
    EXPECT_NEAR(p_out.x, 5.0f, 1e-5);
    EXPECT_NEAR(p_out.y, 2.2f, 1e-5);
    EXPECT_NEAR(p_out.z, 0.7f, 1e-5);
    const Mat3f Rf = rot_out.to_mat3();
    EXPECT_NEAR(Rf.determinant(), 1.0f, 1e-5);
    const Mat3f Af_rec = Rf * Mat3f::diagonal(p_out) * Rf.transpose();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(Af_rec.m[r][c], Af.m[r][c], 1e-4);
        }
    }

    // Invalid inertia rejection (asymmetric, non-PD, NaN)
    Mat3f bad_asym = Af;
    bad_asym.m[0][1] += 0.5f;
    EXPECT_FALSE(principal_axes_of_inertia(bad_asym, p_out, rot_out));
    Mat3f bad_npd = Mat3f::diagonal(Vec3f(1.0f, -0.1f, 2.0f));
    EXPECT_FALSE(principal_axes_of_inertia(bad_npd, p_out, rot_out));
    Mat3f bad_nan = Af;
    bad_nan.m[2][2] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(principal_axes_of_inertia(bad_nan, p_out, rot_out));

    // d6_convert_two_angular_axes
    const Quatf q_basis = Quatf::from_axis_angle(normalized(Vec3f(1.0f, -1.0f, 2.0f)), 0.8f);
    const Vec3f a0 = q_basis.act(Vec3f::unit(0));
    const Vec3f a1 = q_basis.act(Vec3f::unit(1));
    Vec3f o0, o1;
    d6_convert_two_angular_axes(a0, a1, o0, o1);
    EXPECT_NEAR(length(o0), 1.0f, 1e-5);
    EXPECT_NEAR(length(o1), 1.0f, 1e-5);
    EXPECT_NEAR(dot(o0, o1), 0.0f, 1e-5);
    EXPECT_NEAR(vec3_dist(o0, a0), 0.0, 1e-5);
    EXPECT_NEAR(vec3_dist(o1, a1), 0.0, 1e-5);

    // Non-trivial axis pair: (-Y, +Z) -> trace < 0 branch exercised too
    Vec3f m0, m1;
    d6_convert_two_angular_axes(Vec3f(0.0f, -1.0f, 0.0f), Vec3f(0.0f, 0.0f, 1.0f), m0, m1);
    EXPECT_NEAR(vec3_dist(m0, Vec3f(0.0f, -1.0f, 0.0f)), 0.0, 1e-5);
    EXPECT_NEAR(vec3_dist(m1, Vec3f(0.0f, 0.0f, 1.0f)), 0.0, 1e-5);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. Float64 vs Float32 Reference Cross-Check on Multi-Link Branching Chain
// ════════════════════════════════════════════════════════════════════════════

namespace {

template <typename S>
struct DynamicsSnapshot {
    std::vector<Transform<S>> body_q;
    std::vector<Vec3<S>> body_com;
    Vec3<S> origin;
    std::vector<SpatialVec<S>> joint_s;
    std::vector<SpatialVec<S>> body_v;
    std::vector<SpatialVec<S>> body_a;
    std::vector<SpatialVec<S>> body_bias;
    std::vector<CompositeInertia<S>> body_is;
    std::vector<CompositeInertia<S>> body_ic;
    std::vector<SpatialVec<S>> body_ft;
    std::vector<S> tau_before_solve;
    std::vector<S> tau_solved;
    std::vector<S> drive_k;
    std::vector<S> H;
    std::vector<S> L;
    std::vector<S> v_hat;
};

template <typename S>
DynamicsSnapshot<S> run_templated_dynamics(
    const ModelData& m, const Options& opt,
    const std::vector<float>& q_f, const std::vector<float>& qd_f,
    const std::vector<float>& target_pos_f, const std::vector<float>& target_vel_f,
    const std::vector<float>& applied_tau_f, const std::vector<float>& wrenches_f,
    float dt_f
) {
    const int32_t nb = m.body_count;
    const int32_t nd = m.dof_count;
    const int32_t nq = m.coord_count;

    std::vector<S> q(static_cast<size_t>(nq));
    std::vector<S> qd(static_cast<size_t>(nd));
    std::vector<S> tpos(static_cast<size_t>(nd));
    std::vector<S> tvel(static_cast<size_t>(nd));
    std::vector<S> atau(static_cast<size_t>(nd));
    std::vector<S> wren(wrenches_f.size());
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = static_cast<S>(q_f[static_cast<size_t>(i)]);
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)] = static_cast<S>(qd_f[static_cast<size_t>(i)]);
        tpos[static_cast<size_t>(i)] = static_cast<S>(target_pos_f[static_cast<size_t>(i)]);
        tvel[static_cast<size_t>(i)] = static_cast<S>(target_vel_f[static_cast<size_t>(i)]);
        atau[static_cast<size_t>(i)] = static_cast<S>(applied_tau_f[static_cast<size_t>(i)]);
    }
    for (size_t i = 0; i < wrenches_f.size(); ++i) wren[i] = static_cast<S>(wrenches_f[i]);

    DynamicsSnapshot<S> out;
    out.body_q.resize(static_cast<size_t>(nb));
    out.body_com.resize(static_cast<size_t>(nb));
    out.joint_s.resize(static_cast<size_t>(nd));
    out.body_v.resize(static_cast<size_t>(nb));
    out.body_a.resize(static_cast<size_t>(nb));
    out.body_bias.resize(static_cast<size_t>(nb));
    out.body_is.resize(static_cast<size_t>(nb));
    out.body_ic.resize(static_cast<size_t>(nb));
    out.body_ft.resize(static_cast<size_t>(nb));
    out.tau_solved.assign(static_cast<size_t>(nd), S(0));
    out.drive_k.assign(static_cast<size_t>(nd), S(0));
    out.H.assign(static_cast<size_t>(nd * nd), S(0));
    out.L.assign(static_cast<size_t>(nd * nd), S(0));
    out.v_hat.assign(static_cast<size_t>(nd), S(0));
    std::vector<S> scale(static_cast<size_t>(nd), S(1));

    const S dt = static_cast<S>(dt_f);
    const Vec3<S> grav = Vec3<S>::from_concrete(m.gravity);

    out.origin = forward_kinematics_art<S>(m, 0, q.data(), out.body_q.data(), out.body_com.data());
    inverse_dynamics_art<S>(
        m, 0, q.data(), qd.data(), wren.data(), grav, dt,
        out.body_q.data(), out.body_com.data(), out.origin,
        out.joint_s.data(), out.body_v.data(), out.body_a.data(),
        out.body_bias.data(), out.body_is.data());
    compute_tau_art<S>(
        m, opt, 0, q.data(), qd.data(), tpos.data(), tvel.data(), atau.data(), dt,
        out.body_q.data(), out.body_com.data(), out.origin,
        out.joint_s.data(), out.body_bias.data(), out.body_ft.data(),
        out.tau_solved.data(), out.drive_k.data());
    out.tau_before_solve = out.tau_solved;
    mass_matrix_art<S>(
        m, 0, out.joint_s.data(), out.body_is.data(), out.drive_k.data(),
        out.body_ic.data(), out.H.data());
    equilibrated_cholesky<S>(
        out.H.data(), out.L.data(), scale.data(), nd, static_cast<S>(opt.mass_matrix_relative_load));
    predictor_art<S>(
        m, 0, out.L.data(), out.body_q.data(),
        qd.data(), out.tau_solved.data(), out.v_hat.data(), dt);
    return out;
}

}  // namespace

STEEL_TEST(float64_vs_float32_branching_chain_crosscheck) {
    // Build a branching articulation with:
    //   body 0: Free root
    //   body 1 (child of 0): Revolute
    //   body 2 (child of 1): Prismatic
    //   body 3 (child of 0, second branch): Ball
    //   body 4 (child of 3): D6 (1 linear + 2 angular DOFs)
    ModelBuilder mb;
    mb.m.ground_enabled = false;
    mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
    mb.m.authored_linear_damping = 0.05f;
    mb.m.authored_angular_damping = 0.02f;

    mb.begin_articulation(0);

    // 0: Free root
    BodySpec b0;
    b0.mass = 3.2f;
    b0.inertia = Vec3f(0.45f, 0.55f, 0.35f);
    b0.com = Vec3f(0.02f, -0.01f, 0.03f);
    std::vector<DofSpec> free_dofs(6);
    free_dofs[0].qd0 = 0.4f; free_dofs[1].qd0 = -0.3f; free_dofs[2].qd0 = 0.2f;
    free_dofs[3].qd0 = 0.7f; free_dofs[4].qd0 = -0.5f; free_dofs[5].qd0 = 0.9f;
    const Transformf root_pose(
        Vec3f(0.3f, -0.4f, 1.8f),
        Quatf::from_axis_angle(normalized(Vec3f(1.0f, 0.5f, -0.3f)), 0.45f));
    const int32_t j0 = mb.add_joint(
        JointType::Free, -1, Transformf::identity(), Transformf::identity(),
        b0, free_dofs, 0, root_pose);

    // 1: Revolute child of root
    BodySpec b1;
    b1.mass = 1.4f;
    b1.inertia = Vec3f(0.12f, 0.15f, 0.08f);
    b1.com = Vec3f(0.0f, 0.0f, -0.15f);
    DofSpec d1;
    d1.axis = normalized(Vec3f(0.2f, 1.0f, 0.1f));
    d1.armature = 0.02f;
    d1.passive_stiffness = 8.0f;
    d1.passive_damping = 0.5f;
    d1.spring_reference = -0.1f;
    d1.target_ke = 15.0f;
    d1.target_kd = 1.2f;
    d1.q0 = 0.55f;
    d1.qd0 = -1.1f;
    d1.target_pos = 0.2f;
    const int32_t j1 = mb.add_joint(
        JointType::Revolute, j0,
        Transformf(Vec3f(0.25f, 0.0f, -0.1f), Quatf::from_axis_angle(Vec3f::unit(2), 0.3f)),
        Transformf(Vec3f(0.0f, 0.0f, 0.2f), Quatf::identity()),
        b1, {d1});

    // 2: Prismatic child of body 1
    BodySpec b2;
    b2.mass = 0.9f;
    b2.inertia = Vec3f(0.05f, 0.06f, 0.07f);
    DofSpec d2;
    d2.axis = normalized(Vec3f(0.0f, 0.2f, -1.0f));
    d2.armature = 0.01f;
    d2.passive_stiffness = 12.0f;
    d2.passive_damping = 0.8f;
    d2.q0 = 0.18f;
    d2.qd0 = 0.6f;
    mb.add_joint(
        JointType::Prismatic, j1,
        Transformf(Vec3f(0.0f, 0.05f, -0.3f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, 0.1f), Quatf::identity()),
        b2, {d2});

    // 3: Ball child of root (branch 2)
    BodySpec b3;
    b3.mass = 1.6f;
    b3.inertia = Vec3f(0.14f, 0.11f, 0.18f);
    b3.com = Vec3f(-0.05f, 0.02f, -0.12f);
    std::vector<DofSpec> ball_dofs(3);
    ball_dofs[0].qd0 = 0.8f; ball_dofs[1].qd0 = -0.6f; ball_dofs[2].qd0 = 0.4f;
    ball_dofs[0].passive_damping = 0.3f;
    ball_dofs[1].passive_damping = 0.3f;
    ball_dofs[2].passive_damping = 0.3f;
    const Transformf ball_init(
        Vec3f::zero(), Quatf::from_axis_angle(normalized(Vec3f(-0.4f, 1.0f, 0.6f)), 0.65f));
    const int32_t j3 = mb.add_joint(
        JointType::Ball, j0,
        Transformf(Vec3f(-0.25f, 0.1f, -0.05f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, 0.18f), Quatf::identity()),
        b3, ball_dofs, 0, ball_init);

    // 4: D6 child of ball (1 linear + 2 angular DOFs)
    BodySpec b4;
    b4.mass = 0.8f;
    b4.inertia = Vec3f(0.04f, 0.07f, 0.05f);
    std::vector<DofSpec> d6_dofs(3);
    d6_dofs[0].axis = Vec3f::unit(0);
    d6_dofs[0].q0 = 0.12f; d6_dofs[0].qd0 = -0.35f; d6_dofs[0].passive_damping = 0.2f;
    d6_dofs[1].axis = Vec3f::unit(1);
    d6_dofs[1].q0 = -0.4f; d6_dofs[1].qd0 = 0.9f; d6_dofs[1].armature = 0.015f;
    d6_dofs[2].axis = Vec3f::unit(2);
    d6_dofs[2].q0 = 0.3f; d6_dofs[2].qd0 = -0.7f; d6_dofs[2].armature = 0.015f;
    mb.add_joint(
        JointType::D6, j3,
        Transformf(Vec3f(0.0f, -0.04f, -0.25f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, 0.1f), Quatf::identity()),
        b4, d6_dofs, /*d6_linear_count=*/1);

    mb.end_articulation();
    const ModelData model = mb.build();
    EXPECT_EQ(model.dof_count, 14);  // 6 + 1 + 1 + 3 + 3

    std::vector<float> applied_tau(static_cast<size_t>(model.dof_count), 0.0f);
    applied_tau[6] = 1.5f;
    applied_tau[7] = -0.8f;
    applied_tau[12] = 0.4f;

    std::vector<float> wrenches(static_cast<size_t>(model.body_count * 6), 0.0f);
    wrenches[2 * 6 + 0] = 2.0f;
    wrenches[2 * 6 + 4] = -0.5f;
    wrenches[4 * 6 + 2] = -1.2f;

    for (float rel_load : {0.0f, 2.0e-3f}) {
        Options opt;
        opt.mass_matrix_relative_load = rel_load;
        const float dt = 0.01f;

        const auto ref64 = run_templated_dynamics<double>(
            model, opt, model.initial_q, model.initial_qd,
            model.initial_target_pos, model.initial_target_vel, applied_tau, wrenches, dt);
        const auto run32 = run_templated_dynamics<float>(
            model, opt, model.initial_q, model.initial_qd,
            model.initial_target_pos, model.initial_target_vel, applied_tau, wrenches, dt);

        // 1. FK cross-check
        for (int32_t b = 0; b < model.body_count; ++b) {
            const size_t bu = static_cast<size_t>(b);
            const Vec3d pf(run32.body_q[bu].pos.x, run32.body_q[bu].pos.y, run32.body_q[bu].pos.z);
            const Quatd qf(run32.body_q[bu].rot.x, run32.body_q[bu].rot.y,
                           run32.body_q[bu].rot.z, run32.body_q[bu].rot.w);
            const Vec3d cf(run32.body_com[bu].x, run32.body_com[bu].y, run32.body_com[bu].z);
            EXPECT_NEAR(vec3_dist(ref64.body_q[bu].pos, pf), 0.0, 1e-5);
            EXPECT_NEAR(quat_angle_err(ref64.body_q[bu].rot, qf), 0.0, 1e-5);
            EXPECT_NEAR(vec3_dist(ref64.body_com[bu], cf), 0.0, 1e-5);
        }

        // 2. CRBA H symmetry, SPD, and f64 vs f32 agreement
        const int32_t n = model.dof_count;
        for (int32_t i = 0; i < n; ++i) {
            EXPECT_GT(ref64.H[static_cast<size_t>(i * n + i)], 0.0);
            for (int32_t j = 0; j < n; ++j) {
                const double hij = ref64.H[static_cast<size_t>(i * n + j)];
                const double hji = ref64.H[static_cast<size_t>(j * n + i)];
                EXPECT_NEAR(hij, hji, 1e-13);
                EXPECT_NEAR(static_cast<double>(run32.H[static_cast<size_t>(i * n + j)]), hij, 1e-4);
            }
        }

        // 3. Equilibrated Cholesky: L * L^T == H + load * diag(H) (in f64 & f32) + f64 vs f32 L agreement
        for (int32_t i = 0; i < n; ++i) {
            EXPECT_GT(ref64.L[static_cast<size_t>(i * n + i)], 0.0);
            for (int32_t j = 0; j < n; ++j) {
                double llt64 = 0.0;
                double llt32 = 0.0;
                for (int32_t k = 0; k <= std::min(i, j); ++k) {
                    llt64 += ref64.L[static_cast<size_t>(i * n + k)] * ref64.L[static_cast<size_t>(j * n + k)];
                    llt32 += static_cast<double>(run32.L[static_cast<size_t>(i * n + k)]) *
                             static_cast<double>(run32.L[static_cast<size_t>(j * n + k)]);
                }
                const double target64 = ref64.H[static_cast<size_t>(i * n + j)] +
                    (i == j ? static_cast<double>(rel_load) * ref64.H[static_cast<size_t>(i * n + i)] : 0.0);
                EXPECT_NEAR(llt64, target64, 1e-12);
                EXPECT_NEAR(llt32, target64, 1e-4);
                EXPECT_NEAR(static_cast<double>(run32.L[static_cast<size_t>(i * n + j)]),
                            ref64.L[static_cast<size_t>(i * n + j)], 1e-4);
            }
        }

        // 4. RNEA tau & predictor v_hat cross-check
        for (int32_t i = 0; i < n; ++i) {
            const size_t iu = static_cast<size_t>(i);
            EXPECT_NEAR(static_cast<double>(run32.tau_before_solve[iu]), ref64.tau_before_solve[iu], 2e-4);
            EXPECT_NEAR(static_cast<double>(run32.v_hat[iu]), ref64.v_hat[iu], 2e-4);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Ballistic Flight, Pendulum Energy, Angular Momentum & Gyroscopic Energy
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(free_body_ballistic_flight) {
    const Vec3f p0(1.0f, -2.0f, 5.0f);
    const Vec3f v0(3.5f, -1.2f, 6.0f);
    ModelData m = make_single_free_body(
        2.0f, sphere_inertia(2.0f, 0.2f),
        ShapeDesc{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)},
        Transformf(p0, Quatf::identity()), v0, Vec3f::zero(),
        /*ground_enabled=*/false);
    m.gravity = Vec3f(0.0f, 0.0f, -9.81f);

    Options opt;
    opt.angular_damping = 0.0f;
    RefSolver solver(m, opt);
    OwnedState state(m);

    const float dt = 0.002f;
    const int steps = 500;  // T = 1.0 s
    EXPECT_TRUE(run_steps(solver, state, dt, steps));

    const double T = static_cast<double>(dt) * static_cast<double>(steps);
    // Symplectic Euler exact sum: z_N = z0 + sum_{k=1}^N (vz0 - g*k*dt)*dt = z0 + vz0*T - 0.5*g*T*(T + dt)
    const double g = 9.81;
    const double z_exact_symplectic = p0.z + v0.z * T - 0.5 * g * T * (T + dt);
    EXPECT_NEAR(state.q[0], p0.x + v0.x * T, 1e-4);
    EXPECT_NEAR(state.q[1], p0.y + v0.y * T, 1e-4);
    EXPECT_NEAR(state.q[2], z_exact_symplectic, 1e-4);
    EXPECT_NEAR(state.qd[0], v0.x, 1e-5);
    EXPECT_NEAR(state.qd[1], v0.y, 1e-5);
    EXPECT_NEAR(state.qd[2], v0.z - g * T, 1e-4);
}

STEEL_TEST(pendulum_energy_conservation) {
    const float L = 1.0f;
    const float mass = 1.5f;
    ModelData m = make_pendulum_chain(2, L, mass, /*init_q0=*/0.6f, Vec3f::unit(1), 3.0f, 0.0f);
    m.gravity = Vec3f(0.0f, 0.0f, -9.81f);

    Options opt;
    opt.angular_damping = 0.0f;
    RefSolver solver(m, opt);
    OwnedState state(m);

    auto total_energy = [&]() -> double {
        auto view = state.view();
        solver.update_body_motion(view);
        const auto& ws = solver.workspace();
        double E = 0.0;
        for (int32_t b = 0; b < m.body_count; ++b) {
            const size_t bu = static_cast<size_t>(b);
            const Vec3f& com = ws.body_com_world[bu];
            const SpatialVecf& v = ws.body_v[bu];
            const Vec3f v_com = v.lin + cross(v.ang, com - ws.art_origin[0]);
            const Vec3f w_loc = ws.body_q[bu].rot.act_inv(v.ang);
            const Vec3f& Ip = m.body_inertia[bu];
            const double T_lin = 0.5 * static_cast<double>(m.body_mass[bu]) * static_cast<double>(length_sq(v_com));
            const double T_rot = 0.5 * (static_cast<double>(Ip.x) * w_loc.x * w_loc.x +
                                        static_cast<double>(Ip.y) * w_loc.y * w_loc.y +
                                        static_cast<double>(Ip.z) * w_loc.z * w_loc.z);
            const double V = static_cast<double>(m.body_mass[bu]) * 9.81 * static_cast<double>(com.z);
            E += T_lin + T_rot + V;
        }
        return E;
    };

    const double E0 = total_energy();
    const float dt = 0.001f;
    double max_drift = 0.0;
    for (int k = 0; k < 2000; ++k) {
        auto view = state.view();
        EXPECT_EQ(solver.step(view, dt), Status::Ok);
        if ((k + 1) % 100 == 0) {
            max_drift = std::max(max_drift, std::fabs(total_energy() - E0));
        }
    }
    EXPECT_LT(max_drift, 1.5e-2);
    // Verify it actually swung vigorously
    EXPECT_GT(std::fabs(state.qd[0]) + std::fabs(state.qd[1]), 0.1f);
}

STEEL_TEST(angular_momentum_and_gyroscopic_energy_preservation) {
    // 1. Direct unit test of anisotropic gyroscopic_velocity<double> & <float>
    const Vec3d Ip(0.15, 0.45, 0.90);
    const Mat3d A = Mat3d::diagonal(Vec3d(0.18, 0.48, 0.93));  // physical + armature
    const Vec3d w0(0.4, 5.0, 0.3);  // near unstable intermediate axis!
    const double dt_g = 0.02;
    // Zero external torque => predicted = w0 - dt * A^-1 * (w0 x (Ip * w0))
    const Vec3d predicted = w0 - dt_g * (A.inverse() * cross(w0, hadamard(Ip, w0)));
    const Vec3d w_next = gyroscopic_velocity<double>(Ip, A, w0, predicted, dt_g);

    const double E_before = dot(w0, A * w0);
    const double E_after = dot(w_next, A * w_next);
    EXPECT_NEAR(E_after, E_before, 1e-11);
    // Verify precession actually occurred (w_next != w0)
    EXPECT_GT(vec3_dist(w_next, w0), 1e-4);

    // Float32 version also preserves energy closely
    const Vec3f Ipf(0.15f, 0.45f, 0.90f);
    const Mat3f Af = Mat3f::diagonal(Vec3f(0.18f, 0.48f, 0.93f));
    const Vec3f w0f(0.4f, 5.0f, 0.3f);
    const Vec3f predf = w0f - 0.02f * (Af.inverse() * cross(w0f, hadamard(Ipf, w0f)));
    const Vec3f w_nextf = gyroscopic_velocity<float>(Ipf, Af, w0f, predf, 0.02f);
    EXPECT_NEAR(dot(w_nextf, Af * w_nextf), dot(w0f, Af * w0f), 1e-4);

    // 2. Full RefSolver torque-free asymmetric spinning body: angular momentum & rotational KE conservation
    const Vec3f body_I(0.15f, 0.50f, 1.00f);
    const Vec3f init_w(0.8f, 4.0f, 0.6f);
    ModelData m = make_single_free_body(
        2.0f, body_I, ShapeDesc{ShapeType::Box, Vec3f(0.3f, 0.2f, 0.1f)},
        Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()),
        Vec3f::zero(), init_w, /*ground_enabled=*/false);
    m.gravity = Vec3f::zero();
    m.body_angular_damping[0] = 0.0f;

    Options opt;
    opt.angular_damping = 0.0f;
    RefSolver solver(m, opt);
    OwnedState state(m);

    auto measure_L_and_E = [&](Vec3d& L_world, double& T_rot) {
        const Quatd q(state.q[3], state.q[4], state.q[5], state.q[6]);
        const Vec3d w_world(state.qd[3], state.qd[4], state.qd[5]);
        const Vec3d w_body = q.act_inv(w_world);
        const Vec3d Ip_d(body_I.x, body_I.y, body_I.z);
        const Vec3d L_body = hadamard(Ip_d, w_body);
        L_world = q.act(L_body);
        T_rot = 0.5 * dot(w_body, L_body);
    };

    Vec3d L0;
    double T0 = 0.0;
    measure_L_and_E(L0, T0);

    EXPECT_TRUE(run_steps(solver, state, 0.002f, 500));

    Vec3d L1;
    double T1 = 0.0;
    measure_L_and_E(L1, T1);

    EXPECT_NEAR(T1, T0, 5e-3);
    EXPECT_NEAR(length(L1), length(L0), 5e-3);
    EXPECT_NEAR(vec3_dist(L1, L0), 0.0, 2e-2);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Newton Damping Benchmark, Springs, Drives, Prescaling & Joint Friction
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(newton_damping_reference_benchmark) {
    // 1 kg slider moving at 1 m/s with passive_damping = 100, dt = 0.01 -> exact 0.5 m/s!
    DofSpec ds;
    ds.passive_damping = 100.0f;
    ds.qd0 = 1.0f;
    ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());

    Options opt;
    RefSolver solver(m, opt);
    OwnedState state(m);
    auto view = state.view();
    EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
    EXPECT_NEAR(state.qd[0], 0.5f, 1e-6);
    EXPECT_NEAR(state.q[0], 0.005f, 1e-6);
}

STEEL_TEST(passive_spring_and_drives_unbounded_bounded_clamped_scaled) {
    // (a) Explicit passive spring
    {
        DofSpec ds;
        ds.passive_stiffness = 20.0f;
        ds.spring_reference = 0.1f;
        ds.q0 = 0.5f;
        ds.qd0 = 0.0f;
        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());
        RefSolver solver(m);
        OwnedState state(m);
        auto view = state.view();
        EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
        // tau = -20 * (0.5 - 0.1) = -8.0 -> qd = -0.08
        EXPECT_NEAR(state.qd[0], -0.08f, 1e-6);
    }

    // (b) Unbounded implicit PD drive
    {
        DofSpec ds;
        ds.target_ke = 200.0f;
        ds.target_kd = 25.0f;
        ds.target_pos = 1.0f;
        ds.effort_limit = std::numeric_limits<float>::infinity();
        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());
        RefSolver solver(m);
        OwnedState state(m);
        EXPECT_TRUE(run_steps(solver, state, 0.01f, 120));
        EXPECT_EQ(solver.rows().worlds[0].count, 0);  // Implicitly folded into H, no Drive row
        EXPECT_NEAR(state.q[0], 1.0f, 1e-3);
        EXPECT_NEAR(state.qd[0], 0.0f, 1e-2);
    }

    // (c) Bounded drive via RowType::Drive (`effort_limit` finite, clamps_explicit_drive_effort = false)
    {
        DofSpec ds;
        ds.target_ke = 40.0f;
        ds.target_kd = 15.0f;
        ds.target_pos = 0.5f;
        ds.effort_limit = 5.0f;
        ds.clamps_explicit_drive_effort = false;
        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());
        RefSolver solver(m);
        OwnedState state(m);
        auto view = state.view();
        EXPECT_EQ(solver.step(view, 0.01f), Status::Ok);
        EXPECT_EQ(solver.rows().worlds[0].count, 1);
        EXPECT_EQ(solver.rows().worlds[0].type[0], RowType::Drive);
        // Step 1 raw effort = 40 * 0.5 = 20 N > cap 5 N -> clamped to max accel 5.0 m/s^2 -> dv = 0.05 m/s
        EXPECT_NEAR(state.qd[0], 0.05f, 1e-5);
        EXPECT_TRUE(run_steps(solver, state, 0.01f, 300));
        EXPECT_NEAR(state.q[0], 0.5f, 1e-2);
    }

    // (d) `clamps_explicit_drive_effort = true` with vs without `scale_saturated_drives`
    {
        DofSpec ds;
        ds.target_ke = 1000.0f;
        ds.target_kd = 50.0f;
        ds.target_pos = 1.0f;
        ds.effort_limit = 10.0f;
        ds.clamps_explicit_drive_effort = true;

        ModelData m = make_slider_model(1.0f, Vec3f::unit(0), ds, Vec3f::zero());
        const float dt = 0.01f;

        // Without scale_saturated_drives: K = 1000*1e-4 + 50*1e-2 = 0.6, H = 1.6, effort = 10 -> qd = 10/1.6 * 0.01 = 0.0625
        Options opt_unscaled;
        opt_unscaled.scale_saturated_drives = false;
        RefSolver solver_unscaled(m, opt_unscaled);
        OwnedState st_unscaled(m);
        auto v_unscaled = st_unscaled.view();
        EXPECT_EQ(solver_unscaled.step(v_unscaled, dt), Status::Ok);
        EXPECT_EQ(solver_unscaled.rows().worlds[0].count, 0);
        EXPECT_NEAR(solver_unscaled.workspace().H[0], 1.6f, 1e-5);
        EXPECT_NEAR(st_unscaled.qd[0], 10.0f / 1.6f * dt, 1e-5);

        // With scale_saturated_drives: |raw_effort| = 1000, cap = 10 => K_scaled = 0.6 * (10 / 1000) = 0.006, H = 1.006
        Options opt_scaled;
        opt_scaled.scale_saturated_drives = true;
        RefSolver solver_scaled(m, opt_scaled);
        OwnedState st_scaled(m);
        auto v_scaled = st_scaled.view();
        EXPECT_EQ(solver_scaled.step(v_scaled, dt), Status::Ok);
        EXPECT_EQ(solver_scaled.rows().worlds[0].count, 0);
        EXPECT_NEAR(solver_scaled.workspace().H[0], 1.006f, 1e-5);
        EXPECT_NEAR(st_scaled.qd[0], 10.0f / 1.006f * dt, 1e-5);
        EXPECT_GT(st_scaled.qd[0], st_unscaled.qd[0]);
    }
}

STEEL_TEST(scalar_velocity_prescaling_and_load_dependent_joint_friction) {
    // 1. Scalar velocity prescaling across multi-DOF scalar articulation
    {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f::zero();
        mb.begin_articulation(0);
        BodySpec bs;
        bs.mass = 1.0f;
        bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        DofSpec d0;
        d0.axis = Vec3f::unit(0);
        d0.velocity_limit = 2.0f;
        d0.qd0 = 10.0f;  // 5x over limit -> scale = 0.2
        const int32_t b0 = mb.add_joint(
            JointType::Prismatic, -1, Transformf::identity(), Transformf::identity(), bs, {d0});
        DofSpec d1;
        d1.axis = Vec3f::unit(1);
        d1.qd0 = 5.0f;  // scaled uniformly to 1.0
        mb.add_joint(
            JointType::Revolute, b0, Transformf::identity(), Transformf::identity(), bs, {d1});
        mb.end_articulation();

        ModelData m = mb.build();
        RefSolver solver(m);
        OwnedState st(m);
        auto view = st.view();
        EXPECT_EQ(solver.prepare_step(view, 0.01f), Status::Ok);
        EXPECT_NEAR(solver.workspace().qd_work[0], 2.0f, 1e-5);
        EXPECT_NEAR(solver.workspace().qd_work[1], 1.0f, 1e-5);
    }

    // 2. Load-dependent dry joint friction: compare braking under gravity vs zero gravity
    auto run_loaded_hinge = [](const Vec3f& gravity) -> std::pair<float, float> {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = gravity;
        mb.begin_articulation(0);
        BodySpec bs;
        bs.mass = 5.0f;
        bs.inertia = Vec3f(0.2f, 0.2f, 0.2f);
        // Revolute about Z (vertical axis): gravity along -Z adds pure bearing axial load (5*9.81 = 49.05 N)
        // with ZERO gravitational torque about the Z axis!
        DofSpec ds;
        ds.axis = Vec3f::unit(2);
        ds.joint_friction = 0.05f;
        ds.joint_friction_load_coeff = 0.2f;
        ds.qd0 = 2.0f;
        mb.add_joint(
            JointType::Revolute, -1,
            Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()),
            Transformf::identity(), bs, {ds});
        mb.end_articulation();
        ModelData m = mb.build();
        RefSolver solver(m);
        OwnedState st(m);
        auto view = st.view();
        EXPECT_EQ(solver.step(view, 0.02f), Status::Ok);
        return {solver.workspace().joint_friction_load[0], st.qd[0]};
    };

    const auto [load_zero, qd_zero] = run_loaded_hinge(Vec3f::zero());
    const auto [load_grav, qd_grav] = run_loaded_hinge(Vec3f(0.0f, 0.0f, -9.81f));

    EXPECT_NEAR(load_zero, 0.0f, 1e-5);
    EXPECT_NEAR(load_grav, 5.0f * 9.81f, 1e-3);
    // Loaded joint experiences much stronger dry friction braking
    EXPECT_LT(qd_grav, qd_zero - 0.5f);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. Discrete Elastic Rods (SteelRodMaterial): 3-DOF, 6-DOF, rest_q, Dahl, Twist
// ════════════════════════════════════════════════════════════════════════════

STEEL_TEST(rod_angular_measure_jacobian_and_fold_cap) {
    // Verify Jw * delta_w == d(alpha) via central finite differences at a general 3D orientation
    const Quatd q = Quatd::from_axis_angle(normalized(Vec3d(1.0, -0.7, 0.5)), 1.2);
    Vec3d alpha;
    Mat3d Jw;
    rod_angular_measure<double>(q, alpha, Jw);

    const double eps = 1e-7;
    for (int col = 0; col < 3; ++col) {
        const Vec3d w = Vec3d::unit(col);
        const Quatd qp = (Quatd::from_axis_angle(w, eps) * q).normalized();
        const Quatd qm = (Quatd::from_axis_angle(w, -eps) * q).normalized();
        Vec3d ap, am;
        Mat3d j_unused;
        rod_angular_measure<double>(qp, ap, j_unused);
        rod_angular_measure<double>(qm, am, j_unused);
        const Vec3d fd = rod_angle_delta<double>(ap, am) / (2.0 * eps);
        const Vec3d an = Jw.col(col);
        EXPECT_NEAR(vec3_dist(fd, an), 0.0, 1e-6);
    }

    // Verify 180-deg fold curvature cap at 20
    const Quatd q_fold = Quatd::from_axis_angle(Vec3d::unit(0), kPi - 1e-3);
    Vec3d alpha_fold;
    Mat3d jw_fold;
    rod_angular_measure<double>(q_fold, alpha_fold, jw_fold);
    const double bend_mag = std::hypot(alpha_fold.x, alpha_fold.y);
    EXPECT_NEAR(bend_mag, 20.0, 1e-6);
}

STEEL_TEST(cable_3dof_and_6dof_cantilever_bend_and_twist) {
    // 1. 3-DOF inextensible cantilever under gravity: stiffer beam sags strictly less
    auto sag_3dof = [](float ke_bend) -> float {
        ModelData m = make_cable_chain(
            5, 0.2f, /*extensible=*/false, 0.1f, ke_bend, 0.4f, 0.0f, 0.0f, /*fixed_base=*/true);
        m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        RefSolver solver(m);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 300));
        auto states = solver.world_body_states(st.view());
        return 2.0f - states.back().pose.pos.z;
    };
    const float sag_soft = sag_3dof(2.0f);
    const float sag_stiff = sag_3dof(20.0f);
    EXPECT_GT(sag_soft, 0.02f);
    EXPECT_GT(sag_stiff, 0.001f);
    EXPECT_LT(sag_stiff, sag_soft * 0.35f);

    // 2. 6-DOF extensible cantilever (with kinematic Free root so art_is_spatial_cable == 1)
    {
        ModelBuilder mb;
        mb.m.ground_enabled = false;
        mb.m.gravity = Vec3f(0.0f, 0.0f, -9.81f);
        const Quatf root_rot = Quatf::from_axis_angle(Vec3f::unit(1), static_cast<float>(0.5 * kPi));
        mb.begin_articulation(0);
        BodySpec root_bs;
        root_bs.mass = 1.0f;
        root_bs.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        root_bs.kinematic = true;
        int32_t parent = mb.add_joint(
            JointType::Free, -1, Transformf::identity(), Transformf::identity(),
            root_bs, std::vector<DofSpec>(6), 0, Transformf(Vec3f(0.0f, 0.0f, 2.0f), root_rot));
        const float seg_len = 0.2f;
        for (int i = 0; i < 4; ++i) {
            BodySpec bs;
            bs.mass = 0.1f;
            bs.inertia = capsule_inertia(0.1f, 0.02f, 0.5f * seg_len);
            std::vector<DofSpec> dofs(6);
            for (int k = 0; k < 3; ++k) {
                dofs[static_cast<size_t>(k)].passive_stiffness = 2000.0f;
                dofs[static_cast<size_t>(k)].passive_damping = 20.0f;
                dofs[static_cast<size_t>(k + 3)].passive_stiffness = 8.0f;
                dofs[static_cast<size_t>(k + 3)].passive_damping = 0.4f;
            }
            parent = mb.add_joint(
                JointType::Cable, parent,
                Transformf(Vec3f(0.0f, 0.0f, i == 0 ? 0.0f : 0.5f * seg_len), Quatf::identity()),
                Transformf(Vec3f(0.0f, 0.0f, -0.5f * seg_len), Quatf::identity()),
                bs, dofs);
        }
        mb.end_articulation();
        ModelData m = mb.build();
        EXPECT_EQ(m.art_is_spatial_cable[0], 1u);

        RefSolver solver(m);
        OwnedState st(m);
        // Apply initial twist to last segment and verify twist relaxes while tip settles in equilibrium
        const int32_t last_qs = m.joint_q_start[4];
        const Quatf q_twist = Quatf::from_axis_angle(Vec3f::unit(2), 0.7f);
        st.q[static_cast<size_t>(last_qs + 3)] = q_twist.x;
        st.q[static_cast<size_t>(last_qs + 4)] = q_twist.y;
        st.q[static_cast<size_t>(last_qs + 5)] = q_twist.z;
        st.q[static_cast<size_t>(last_qs + 6)] = q_twist.w;

        EXPECT_TRUE(run_steps(solver, st, 0.005f, 300));
        auto states = solver.world_body_states(st.view());
        const float tip_sag = 2.0f - states.back().pose.pos.z;
        EXPECT_GT(tip_sag, 0.002f);
        EXPECT_LT(tip_sag, 0.25f);
        // Check twist relaxed back near 0
        const Quatf q_end(st.q[static_cast<size_t>(last_qs + 3)], st.q[static_cast<size_t>(last_qs + 4)],
                          st.q[static_cast<size_t>(last_qs + 5)], st.q[static_cast<size_t>(last_qs + 6)]);
        Vec3f end_strain;
        Mat3f j_unused;
        rod_strain<float>(q_end, Quatf::identity(), end_strain, j_unused);
        EXPECT_LT(std::fabs(end_strain.z), 0.05f);
    }
}

STEEL_TEST(cable_nonzero_rest_q_equilibrium) {
    const Quatf rest_q = Quatf::from_axis_angle(Vec3f::unit(1), 0.25f);
    ModelData m = make_cable_chain(
        4, 0.2f, /*extensible=*/false, 0.1f, 12.0f, 0.6f, 0.0f, 0.0f,
        /*fixed_base=*/true, Vec3f(0.0f, 0.0f, 2.0f), rest_q);
    m.gravity = Vec3f::zero();

    // Case 1: Start ALREADY at rest_q -> must remain stationary!
    {
        RefSolver solver(m);
        OwnedState st(m);
        for (int32_t j = 0; j < m.joint_count; ++j) {
            const int32_t qs = m.joint_q_start[static_cast<size_t>(j)];
            st.q[static_cast<size_t>(qs + 0)] = rest_q.x;
            st.q[static_cast<size_t>(qs + 1)] = rest_q.y;
            st.q[static_cast<size_t>(qs + 2)] = rest_q.z;
            st.q[static_cast<size_t>(qs + 3)] = rest_q.w;
        }
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 100));
        for (float v : st.qd) {
            EXPECT_NEAR(v, 0.0f, 1e-5);
        }
    }

    // Case 2: Start straight (identity) -> relaxes into curved rest_q shape!
    {
        RefSolver solver(m);
        OwnedState st(m);
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 300));
        for (int32_t j = 0; j < m.joint_count; ++j) {
            const int32_t qs = m.joint_q_start[static_cast<size_t>(j)];
            const Quatf qj(st.q[static_cast<size_t>(qs + 0)], st.q[static_cast<size_t>(qs + 1)],
                           st.q[static_cast<size_t>(qs + 2)], st.q[static_cast<size_t>(qs + 3)]);
            EXPECT_NEAR(quat_angle_err(qj, rest_q), 0.0, 2e-2);
        }
    }
}

STEEL_TEST(cable_dahl_hysteresis_residual_and_rate_independence) {
    // 1. Direct rate-independence of Dahl integration over a loading/unloading cycle
    auto run_dahl_cycle = [](int steps_per_leg) -> double {
        const double bound = 5.0;
        const double decay = 0.15;
        double sigma = 0.0;
        // Load from 0 -> +0.6
        const double dk_load = 0.6 / static_cast<double>(steps_per_leg);
        for (int i = 0; i < steps_per_leg; ++i) {
            sigma = rod_advance_dahl_stress<double>(sigma, dk_load, bound, decay);
        }
        // Unload from +0.6 -> +0.2
        const double dk_unload = -0.4 / static_cast<double>(steps_per_leg);
        for (int i = 0; i < steps_per_leg; ++i) {
            sigma = rod_advance_dahl_stress<double>(sigma, dk_unload, bound, decay);
        }
        return sigma;
    };
    const double s_coarse = run_dahl_cycle(20);
    const double s_fine = run_dahl_cycle(200);
    EXPECT_NEAR(s_coarse, s_fine, 1e-6);  // Exact monotonic exponential integral => rate-independent!
    EXPECT_LT(s_fine, -1.0);              // Reversed stress after unloading!

    // 2. Full solver test: bend a 3-DOF cable with Dahl hysteresis under external torque, then release.
    //    Compare residual angle with Dahl vs elastic-only (dahl = 0).
    auto bend_and_release = [](float dahl_eps, float dahl_tau, float load_dt, int load_steps) -> std::pair<float, float> {
        ModelData m = make_cable_chain(
            2, 0.25f, /*extensible=*/false, 0.1f, 5.0f, 0.3f, 0.0f, 0.0f,
            /*fixed_base=*/true, Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity(), dahl_eps, dahl_tau);
        m.gravity = Vec3f::zero();
        RefSolver solver(m);
        OwnedState st(m);

        // Apply constant bend torque about Y on joint 0
        st.applied_tau[1] = 2.5f;
        EXPECT_TRUE(run_steps(solver, st, load_dt, load_steps));
        const float peak_stress = m.has_dahl_hysteresis ? solver.workspace().dahl_joint_stress[0].y : 0.0f;

        // Release torque and let settle
        st.applied_tau[1] = 0.0f;
        EXPECT_TRUE(run_steps(solver, st, 0.005f, 400));
        const Quatf q0(st.q[0], st.q[1], st.q[2], st.q[3]);
        Vec3f strain;
        Mat3f j_unused;
        rod_strain<float>(q0, Quatf::identity(), strain, j_unused);
        return {std::fabs(strain.y), std::fabs(peak_stress)};
    };

    const auto [res_elastic, stress_elastic] = bend_and_release(0.0f, 0.0f, 0.005f, 120);
    const auto [res_dahl_fast, stress_fast] = bend_and_release(0.25f, 0.05f, 0.005f, 120);
    const auto [res_dahl_slow, stress_slow] = bend_and_release(0.25f, 0.05f, 0.0025f, 240);

    EXPECT_NEAR(stress_elastic, 0.0f, 1e-6);
    EXPECT_LT(res_elastic, 0.01f);           // Pure elastic returns to straight
    EXPECT_GT(stress_fast, 0.5f);            // Dahl built real hysteretic stress
    EXPECT_GT(res_dahl_fast, 0.08f);         // Dahl retains permanent residual bend!
    EXPECT_NEAR(res_dahl_fast, res_dahl_slow, 0.03f);  // Rate-independent residual!
    EXPECT_NEAR(stress_fast, stress_slow, 0.05f);
}

STEEL_TEST(cable_3dof_carried_body_twist_preservation) {
    // 3-DOF inextensible cable chain spinning freely around root in zero gravity
    // (ke_twist = 0 on root so rod spins freely about its axis without a wall restoring torque!)
    ModelData m = make_cable_chain(
        3, 0.25f, /*extensible=*/false, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f, /*fixed_base=*/true);
    m.gravity = Vec3f::zero();
    EXPECT_EQ(m.art_is_inextensible_cable[0], 1u);

    RefSolver solver(m);
    OwnedState st(m);
    st.qd[2] = 3.0f;  // Twist angular velocity along local +Z rod axis (world +X)

    EXPECT_EQ(solver.workspace().carried_valid[0], 0u);
    auto view = st.view();
    EXPECT_EQ(solver.step(view, 0.005f), Status::Ok);
    EXPECT_EQ(solver.workspace().carried_valid[0], 1u);

    // Note: make_cable_chain rotates local +Z rod axis to world +X, so twist lives in ang.x!
    const float init_ang_x = solver.workspace().carried_body_twist[0].ang.x;
    EXPECT_NEAR(init_ang_x, 3.0f, 1e-3f);

    // Run 50 more steps: carried_valid stays 1 and carried twist along rod axis is preserved
    EXPECT_TRUE(run_steps(solver, st, 0.005f, 50));
    EXPECT_EQ(solver.workspace().carried_valid[0], 1u);
    EXPECT_NEAR(solver.workspace().carried_body_twist[0].ang.x, init_ang_x, 1e-3f);

    // External state mutation invalidates carried_valid on the next prescale_velocities
    st.qd[2] += 0.5f;
    view = st.view();
    EXPECT_EQ(solver.prepare_step(view, 0.005f), Status::Ok);
    EXPECT_EQ(solver.workspace().carried_valid[0], 0u);
}

int main() {
    return RUN_ALL_TESTS("test_math_and_dynamics");
}
