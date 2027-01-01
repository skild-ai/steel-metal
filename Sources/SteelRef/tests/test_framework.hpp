// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace steel_test {

// ════════════════════════════════════════════════════════════════════════════
// Minimal Zero-Dependency C++20 Test Harness
// ════════════════════════════════════════════════════════════════════════════

struct TestEntry {
    const char* name;
    void (*fn)();
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> tests;
    return tests;
}

struct TestRegistrar {
    TestRegistrar(const char* name, void (*fn)()) {
        registry().push_back(TestEntry{name, fn});
    }
};

struct TestContext {
    int failures = 0;
    const char* current_test = "";

    static TestContext& instance() {
        static TestContext ctx;
        return ctx;
    }

    void fail(const char* file, int line, const std::string& msg) {
        ++failures;
        std::cerr << "  [FAIL] " << current_test << " (" << file << ":" << line << "): " << msg << "\n";
    }
};

template <typename A, typename B>
inline bool check_eq(const A& a, const B& b) {
    return a == b;
}

template <typename T>
inline void fmt_val(std::ostringstream& oss, const T& v) {
    if constexpr (std::is_enum_v<T>) {
        oss << static_cast<std::underlying_type_t<T>>(v);
    } else if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
        oss << static_cast<int>(v);
    } else {
        oss << v;
    }
}

template <typename A, typename B>
inline std::string fmt_pair(const char* expr_a, const A& a, const char* expr_b, const B& b) {
    std::ostringstream oss;
    oss << std::setprecision(9) << expr_a << " (";
    fmt_val(oss, a);
    oss << ") vs " << expr_b << " (";
    fmt_val(oss, b);
    oss << ")";
    return oss.str();
}

inline int run_all_tests(const char* suite_name) {
    int passed = 0;
    int failed = 0;
    const auto& tests = registry();
    std::cout << "=== " << suite_name << " (" << tests.size() << " tests) ===\n";
    for (const auto& t : tests) {
        auto& ctx = TestContext::instance();
        ctx.current_test = t.name;
        const int before = ctx.failures;
        t.fn();
        if (ctx.failures == before) {
            ++passed;
            std::cout << "  [PASS] " << t.name << "\n";
        } else {
            ++failed;
            std::cout << "  [FAIL] " << t.name << " (" << (ctx.failures - before) << " assertion(s))\n";
        }
    }
    std::cout << "=== " << suite_name << ": " << passed << "/" << tests.size()
              << " passed, " << failed << " failed ===\n";
    return failed == 0 ? 0 : 1;
}

#define STEEL_TEST(name)                                                         \
    static void steel_test_fn_##name();                                          \
    static ::steel_test::TestRegistrar steel_test_reg_##name(#name, &steel_test_fn_##name); \
    static void steel_test_fn_##name()

#define EXPECT_TRUE(cond)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__, std::string("expected true: ") + #cond);     \
        }                                                                        \
    } while (false)

#define EXPECT_FALSE(cond)                                                       \
    do {                                                                         \
        if ((cond)) {                                                            \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__, std::string("expected false: ") + #cond);    \
        }                                                                        \
    } while (false)

#define EXPECT_EQ(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a == _st_b)) {                                                 \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected == : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define EXPECT_NE(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a != _st_b)) {                                                 \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected != : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define EXPECT_NEAR(a, b, tol)                                                   \
    do {                                                                         \
        const double _st_a = static_cast<double>(a);                             \
        const double _st_b = static_cast<double>(b);                             \
        const double _st_t = static_cast<double>(tol);                           \
        const double _st_d = std::fabs(_st_a - _st_b);                           \
        if (!(std::isfinite(_st_a) && std::isfinite(_st_b) && _st_d <= _st_t)) { \
            std::ostringstream _st_oss;                                          \
            _st_oss << std::setprecision(9)                                      \
                    << "expected |" << #a << " (" << _st_a << ") - "             \
                    << #b << " (" << _st_b << ")| = " << _st_d                   \
                    << " <= " << _st_t;                                          \
            ::steel_test::TestContext::instance().fail(__FILE__, __LINE__, _st_oss.str()); \
        }                                                                        \
    } while (false)

#define EXPECT_LE(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a <= _st_b)) {                                                 \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected <= : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define EXPECT_GE(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a >= _st_b)) {                                                 \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected >= : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define EXPECT_LT(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a < _st_b)) {                                                  \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected < : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define EXPECT_GT(a, b)                                                          \
    do {                                                                         \
        const auto _st_a = (a);                                                  \
        const auto _st_b = (b);                                                  \
        if (!(_st_a > _st_b)) {                                                  \
            ::steel_test::TestContext::instance().fail(                          \
                __FILE__, __LINE__,                                              \
                "expected > : " + ::steel_test::fmt_pair(#a, _st_a, #b, _st_b)); \
        }                                                                        \
    } while (false)

#define RUN_ALL_TESTS(suite_name) ::steel_test::run_all_tests(suite_name)

// ════════════════════════════════════════════════════════════════════════════
// Math & Simulation Assertion Helpers
// ════════════════════════════════════════════════════════════════════════════

constexpr double kPi = 3.14159265358979323846;

template <typename S>
inline double vec3_dist(const steel_ref::Vec3<S>& a, const steel_ref::Vec3<S>& b) {
    const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
    const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
    const double dz = static_cast<double>(a.z) - static_cast<double>(b.z);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

template <typename S>
inline double quat_angle_err(const steel_ref::Quat<S>& a, const steel_ref::Quat<S>& b) {
    const steel_ref::Quat<double> qa(
        static_cast<double>(a.x), static_cast<double>(a.y),
        static_cast<double>(a.z), static_cast<double>(a.w));
    const steel_ref::Quat<double> qb(
        static_cast<double>(b.x), static_cast<double>(b.y),
        static_cast<double>(b.z), static_cast<double>(b.w));
    const steel_ref::Quat<double> rel = qa.normalized() * qb.normalized().conjugate();
    return 2.0 * std::atan2(steel_ref::length(rel.imag()), std::fabs(rel.w));
}

inline steel_ref::Vec3f box_inertia(float mass, const steel_ref::Vec3f& half_extents) {
    const float wx = 2.0f * half_extents.x;
    const float wy = 2.0f * half_extents.y;
    const float wz = 2.0f * half_extents.z;
    return steel_ref::Vec3f(
        mass * (wy * wy + wz * wz) / 12.0f,
        mass * (wx * wx + wz * wz) / 12.0f,
        mass * (wx * wx + wy * wy) / 12.0f);
}

inline steel_ref::Vec3f sphere_inertia(float mass, float radius) {
    const float I = 0.4f * mass * radius * radius;
    return steel_ref::Vec3f(I, I, I);
}

inline steel_ref::Vec3f capsule_inertia(float mass, float radius, float half_len) {
    // Approximate cylinder + hemispheres inertia (axis along Z)
    const float h = 2.0f * half_len;
    const float iz = 0.5f * mass * radius * radius;
    const float ixy = mass * (0.25f * radius * radius + (h + radius) * (h + radius) / 12.0f);
    return steel_ref::Vec3f(ixy, ixy, iz);
}

inline bool run_steps(
    steel_ref::RefSolver& solver,
    steel_ref::OwnedState& state,
    float dt,
    int steps,
    std::string* err = nullptr
) {
    auto view = state.view();
    for (int i = 0; i < steps; ++i) {
        const auto st = solver.step(view, dt, true, err);
        if (st != steel_ref::Status::Ok) {
            return false;
        }
    }
    return true;
}

// ════════════════════════════════════════════════════════════════════════════
// Ergonomic ModelBuilder for Single- and Multi-World SteelRef Models
// ════════════════════════════════════════════════════════════════════════════

struct BodySpec {
    float mass = 1.0f;
    steel_ref::Vec3f inertia{0.1f, 0.1f, 0.1f};
    steel_ref::Vec3f com = steel_ref::Vec3f::zero();
    steel_ref::ShapeDesc shape{};
    float friction = 0.8f;
    float restitution = 0.0f;
    steel_ref::Vec2f angular_friction = steel_ref::Vec2f::zero();
    float adhesion = 0.0f;
    float torsion_radius = 0.0f;
    float contact_gap = std::numeric_limits<float>::quiet_NaN();
    float gravity_scale = 1.0f;
    float angular_damping = -1.0f;
    float linear_damping = 0.0f;
    float max_depenetration_speed = 0.0f;
    bool kinematic = false;
    float max_linear_speed = 0.0f;
    float max_angular_speed = 0.0f;
    float compliance_ke = 0.0f;
    float compliance_kd = 0.0f;
};

struct DofSpec {
    steel_ref::Vec3f axis = steel_ref::Vec3f::unit(2);
    float armature = 0.0f;
    float target_ke = 0.0f;
    float target_kd = 0.0f;
    float passive_stiffness = 0.0f;
    float passive_damping = 0.0f;
    float spring_reference = 0.0f;
    float joint_friction = 0.0f;
    float joint_friction_load_coeff = 0.0f;
    float effort_limit = std::numeric_limits<float>::infinity();
    bool clamps_explicit_drive_effort = false;
    float limit_lower = -std::numeric_limits<float>::infinity();
    float limit_upper = std::numeric_limits<float>::infinity();
    float velocity_limit = std::numeric_limits<float>::infinity();
    float q0 = 0.0f;
    float qd0 = 0.0f;
    float target_pos = 0.0f;
    float target_vel = 0.0f;
};

class ModelBuilder {
public:
    steel_ref::ModelData m;

    explicit ModelBuilder(int32_t worlds = 1) {
        m.world_count = worlds;
        m.world_art_start.clear();
        m.world_body_start.clear();
        m.world_joint_start.clear();
        m.world_coord_start.clear();
        m.world_dof_start.clear();
        m.art_joint_start = {0};
        m.art_dof_start = {0};
        m.joint_q_start = {0};
        m.joint_qd_start = {0};
        m.closure_world_start.clear();
    }

    int32_t begin_articulation(int32_t world = 0) {
        const int32_t art = m.articulation_count++;
        m.art_world.push_back(world);
        m.art_dof_count.push_back(0);
        m.art_root_is_free.push_back(0);
        active_art_ = art;
        return art;
    }

    void end_articulation() {
        m.art_joint_start.push_back(m.joint_count);
        m.art_dof_start.push_back(m.dof_count);
        active_art_ = -1;
    }

    int32_t add_joint(
        steel_ref::JointType type,
        int32_t parent_body,
        const steel_ref::Transformf& xp,
        const steel_ref::Transformf& xc,
        const BodySpec& body,
        const std::vector<DofSpec>& dofs = {},
        int32_t d6_linear_count = 0,
        const steel_ref::Transformf& free_init_pose = steel_ref::Transformf::identity(),
        const steel_ref::Quatf& rest_q = steel_ref::Quatf::identity(),
        float dahl_eps_max = 0.0f,
        float dahl_tau = 0.0f
    ) {
        const int32_t art = active_art_;
        const int32_t j = m.joint_count++;
        const int32_t b = m.body_count++;
        const int32_t world = m.art_world[static_cast<size_t>(art)];

        if (m.art_joint_start[static_cast<size_t>(art)] == j && type == steel_ref::JointType::Free) {
            m.art_root_is_free[static_cast<size_t>(art)] = 1;
        }

        m.joint_type.push_back(static_cast<int32_t>(type));
        m.joint_parent.push_back(parent_body);
        m.joint_child.push_back(b);
        m.joint_ancestor.push_back(parent_body);
        m.joint_art.push_back(art);
        m.joint_xp.push_back(xp);
        m.joint_xc.push_back(xc);
        m.joint_axis.push_back(dofs.empty() ? steel_ref::Vec3f::unit(2) : dofs[0].axis);
        m.joint_d6_linear_count.push_back(d6_linear_count);
        m.joint_rest_q.push_back(rest_q);
        m.joint_dahl_eps_max.push_back(dahl_eps_max);
        m.joint_dahl_tau.push_back(dahl_tau);

        // Determine coordinate & DOF counts
        int32_t nq = 0;
        int32_t nd = 0;
        switch (type) {
            case steel_ref::JointType::Fixed:
                nq = 0; nd = 0;
                break;
            case steel_ref::JointType::Prismatic:
            case steel_ref::JointType::Revolute:
                nq = 1; nd = 1;
                break;
            case steel_ref::JointType::Ball:
                nq = 4; nd = 3;
                break;
            case steel_ref::JointType::Free:
                nq = 7; nd = 6;
                break;
            case steel_ref::JointType::D6:
                nq = static_cast<int32_t>(dofs.size());
                nd = static_cast<int32_t>(dofs.size());
                break;
            case steel_ref::JointType::Cable:
                if (dofs.size() == 3) {
                    nq = 4; nd = 3;
                } else {
                    nq = 7; nd = 6;
                }
                break;
        }

        m.coord_count += nq;
        m.dof_count += nd;
        m.joint_q_start.push_back(m.coord_count);
        m.joint_qd_start.push_back(m.dof_count);
        m.art_dof_count[static_cast<size_t>(art)] += nd;

        // Initial coordinates
        if (type == steel_ref::JointType::Free || (type == steel_ref::JointType::Cable && nd == 6)) {
            m.initial_q.push_back(free_init_pose.pos.x);
            m.initial_q.push_back(free_init_pose.pos.y);
            m.initial_q.push_back(free_init_pose.pos.z);
            const auto qn = free_init_pose.rot.normalized();
            m.initial_q.push_back(qn.x);
            m.initial_q.push_back(qn.y);
            m.initial_q.push_back(qn.z);
            m.initial_q.push_back(qn.w);
        } else if (type == steel_ref::JointType::Ball || (type == steel_ref::JointType::Cable && nd == 3)) {
            const auto qn = free_init_pose.rot.normalized();
            m.initial_q.push_back(qn.x);
            m.initial_q.push_back(qn.y);
            m.initial_q.push_back(qn.z);
            m.initial_q.push_back(qn.w);
        } else {
            for (int32_t k = 0; k < nq; ++k) {
                m.initial_q.push_back(k < static_cast<int32_t>(dofs.size()) ? dofs[static_cast<size_t>(k)].q0 : 0.0f);
            }
        }

        // Per-DOF arrays
        for (int32_t k = 0; k < nd; ++k) {
            const DofSpec ds = (k < static_cast<int32_t>(dofs.size())) ? dofs[static_cast<size_t>(k)] : DofSpec{};
            m.joint_dof_axis.push_back(ds.axis);
            m.armature.push_back(ds.armature);
            m.target_ke.push_back(ds.target_ke);
            m.target_kd.push_back(ds.target_kd);
            m.passive_stiffness.push_back(ds.passive_stiffness);
            m.passive_damping.push_back(ds.passive_damping);
            m.spring_reference.push_back(ds.spring_reference);
            m.joint_friction.push_back(ds.joint_friction);
            m.joint_friction_load_coeff.push_back(ds.joint_friction_load_coeff);
            m.effort_limit.push_back(ds.effort_limit);
            m.clamps_explicit_drive_effort.push_back(ds.clamps_explicit_drive_effort ? 1u : 0u);
            m.limit_lower.push_back(ds.limit_lower);
            m.limit_upper.push_back(ds.limit_upper);
            m.velocity_limit.push_back(ds.velocity_limit);
            m.initial_qd.push_back(ds.qd0);
            m.initial_target_pos.push_back(ds.target_pos);
            m.initial_target_vel.push_back(ds.target_vel);
        }

        // Per-body arrays
        m.body_mass.push_back(body.mass);
        m.body_gravity_scale.push_back(body.gravity_scale);
        m.body_angular_damping.push_back(body.angular_damping);
        m.body_linear_damping.push_back(body.linear_damping);
        m.body_max_depenetration_speed.push_back(body.max_depenetration_speed);
        m.body_kinematic.push_back(body.kinematic ? 1u : 0u);
        m.body_max_linear_speed.push_back(body.max_linear_speed);
        m.body_max_angular_speed.push_back(body.max_angular_speed);
        m.body_inertia.push_back(body.inertia);
        m.body_com.push_back(body.com);
        m.body_shape.push_back(body.shape);
        m.body_friction.push_back(body.friction);
        m.body_restitution.push_back(body.restitution);
        m.body_angular_friction.push_back(body.angular_friction);
        m.body_adhesion.push_back(body.adhesion);
        m.body_torsion_radius.push_back(body.torsion_radius);
        m.body_contact_gap.push_back(body.contact_gap);
        m.body_world.push_back(world);
        m.body_compliance_ke.push_back(body.compliance_ke);
        m.body_compliance_kd.push_back(body.compliance_kd);
        m.authored_body_rotation.push_back(steel_ref::Quatf::identity());

        return b;
    }

    int32_t add_static_shape(
        const steel_ref::ShapeDesc& shape,
        const steel_ref::Transformf& pose,
        float friction = 0.8f,
        float restitution = 0.0f,
        float adhesion = 0.0f,
        float torsion_radius = 0.0f,
        steel_ref::Vec2f angular_friction = steel_ref::Vec2f::zero()
    ) {
        const int32_t idx = static_cast<int32_t>(m.static_shapes.size());
        m.static_shapes.push_back(shape);
        m.static_poses.push_back(pose);
        m.static_friction.push_back(friction);
        m.static_restitution.push_back(restitution);
        m.static_angular_friction.push_back(angular_friction);
        m.static_adhesion.push_back(adhesion);
        m.static_torsion_radius.push_back(torsion_radius);
        m.static_contact_gap.push_back(std::numeric_limits<float>::quiet_NaN());
        return idx;
    }

    int32_t add_closure(
        int32_t body_a,
        int32_t body_b,
        const steel_ref::Vec3f& r_a,
        const steel_ref::Vec3f& r_b,
        bool lock_rot = false,
        const steel_ref::Quatf& rest_rot = steel_ref::Quatf::identity(),
        const steel_ref::Vec3f& hinge_axis_a = steel_ref::Vec3f::zero(),
        const steel_ref::Vec3f& hinge_axis_b = steel_ref::Vec3f::zero(),
        float armature = 0.0f,
        float damping = 0.0f,
        float fracture = std::numeric_limits<float>::infinity(),
        bool fracture_linear = true,
        bool starts_released = false
    ) {
        const int32_t idx = static_cast<int32_t>(m.closure_body_a.size());
        m.closure_body_a.push_back(body_a);
        m.closure_body_b.push_back(body_b);
        m.closure_r_a.push_back(r_a);
        m.closure_r_b.push_back(r_b);
        m.closure_rest_rot.push_back(rest_rot);
        m.closure_lock_rot.push_back(lock_rot ? 1 : 0);
        m.closure_enabled.push_back(1u);
        m.closure_hinge_axis_a.push_back(hinge_axis_a);
        m.closure_hinge_axis_b.push_back(hinge_axis_b);
        m.closure_armature.push_back(armature);
        m.closure_damping.push_back(damping);
        m.closure_fracture.push_back(fracture);
        m.closure_fracture_linear.push_back(fracture_linear ? 1 : 0);
        m.closure_starts_released.push_back(starts_released ? 1 : 0);
        m.closure_target_linear.push_back(steel_ref::Vec3f::zero());
        m.closure_target_angular.push_back(steel_ref::Vec3f::zero());
        m.closure_is_cable.push_back(0);
        m.closure_cable_parent_rot.push_back(steel_ref::Quatf::identity());
        m.closure_cable_child_rot.push_back(steel_ref::Quatf::identity());
        m.closure_cable_rest_q.push_back(steel_ref::Quatf::identity());
        for (int k = 0; k < 6; ++k) {
            m.closure_cable_ke.push_back(0.0f);
            m.closure_cable_kd.push_back(0.0f);
        }
        m.closure_cable_dahl_eps_max.push_back(0.0f);
        m.closure_cable_dahl_tau.push_back(0.0f);
        return idx;
    }

    int32_t add_cable_closure(
        int32_t body_a,
        int32_t body_b,
        const steel_ref::Vec3f& r_a,
        const steel_ref::Vec3f& r_b,
        const steel_ref::Quatf& parent_rot,
        const steel_ref::Quatf& child_rot,
        const steel_ref::Quatf& rest_q,
        const float ke[6],
        const float kd[6],
        float dahl_eps_max = 0.0f,
        float dahl_tau = 0.0f
    ) {
        const int32_t idx = add_closure(body_a, body_b, r_a, r_b);
        const size_t cu = static_cast<size_t>(idx);
        m.closure_is_cable[cu] = 1;
        m.closure_cable_parent_rot[cu] = parent_rot;
        m.closure_cable_child_rot[cu] = child_rot;
        m.closure_cable_rest_q[cu] = rest_q;
        for (int k = 0; k < 6; ++k) {
            m.closure_cable_ke[cu * 6u + static_cast<size_t>(k)] = ke[k];
            m.closure_cable_kd[cu * 6u + static_cast<size_t>(k)] = kd[k];
        }
        m.closure_cable_dahl_eps_max[cu] = dahl_eps_max;
        m.closure_cable_dahl_tau[cu] = dahl_tau;
        return idx;
    }

    void add_collision_exclusion(int32_t body_a, int32_t body_b) {
        const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(std::min(body_a, body_b)));
        const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(std::max(body_a, body_b)));
        m.collision_excluded.insert((lo << 32) | hi);
    }

    steel_ref::ModelData build() {
        const int32_t nw = std::max<int32_t>(m.world_count, 1);
        m.world_art_start.assign(static_cast<size_t>(nw + 1), 0);
        m.world_body_start.assign(static_cast<size_t>(nw + 1), 0);
        m.world_joint_start.assign(static_cast<size_t>(nw + 1), 0);
        m.world_coord_start.assign(static_cast<size_t>(nw + 1), 0);
        m.world_dof_start.assign(static_cast<size_t>(nw + 1), 0);
        if (m.closure_world_start.size() != static_cast<size_t>(nw + 1)) {
            m.closure_world_start.assign(static_cast<size_t>(nw + 1), 0);
            if (nw == 1) {
                m.closure_world_start[1] = static_cast<int32_t>(m.closure_body_a.size());
            }
        }
        if (nw == 1) {
            m.world_art_start[1] = m.articulation_count;
            m.world_body_start[1] = m.body_count;
            m.world_joint_start[1] = m.joint_count;
            m.world_coord_start[1] = m.coord_count;
            m.world_dof_start[1] = m.dof_count;
        } else {
            // Compute world boundaries assuming articulations are added in world order
            for (int32_t a = 0; a < m.articulation_count; ++a) {
                const int32_t w = m.art_world[static_cast<size_t>(a)];
                m.world_art_start[static_cast<size_t>(w + 1)] += 1;
                const int32_t j0 = m.art_joint_start[static_cast<size_t>(a)];
                const int32_t j1 = m.art_joint_start[static_cast<size_t>(a + 1)];
                m.world_joint_start[static_cast<size_t>(w + 1)] += (j1 - j0);
                m.world_body_start[static_cast<size_t>(w + 1)] += (j1 - j0);
                m.world_coord_start[static_cast<size_t>(w + 1)] +=
                    (m.joint_q_start[static_cast<size_t>(j1)] - m.joint_q_start[static_cast<size_t>(j0)]);
                m.world_dof_start[static_cast<size_t>(w + 1)] += m.art_dof_count[static_cast<size_t>(a)];
            }
            for (int32_t w = 0; w < nw; ++w) {
                m.world_art_start[static_cast<size_t>(w + 1)] += m.world_art_start[static_cast<size_t>(w)];
                m.world_body_start[static_cast<size_t>(w + 1)] += m.world_body_start[static_cast<size_t>(w)];
                m.world_joint_start[static_cast<size_t>(w + 1)] += m.world_joint_start[static_cast<size_t>(w)];
                m.world_coord_start[static_cast<size_t>(w + 1)] += m.world_coord_start[static_cast<size_t>(w)];
                m.world_dof_start[static_cast<size_t>(w + 1)] += m.world_dof_start[static_cast<size_t>(w)];
            }
        }
        m.finalize_integrated();
        return m;
    }

private:
    int32_t active_art_ = -1;
};

// ════════════════════════════════════════════════════════════════════════════
// Standard Model Factory Helpers
// ════════════════════════════════════════════════════════════════════════════

inline steel_ref::ModelData make_single_free_body(
    float mass,
    const steel_ref::Vec3f& inertia,
    const steel_ref::ShapeDesc& shape,
    const steel_ref::Transformf& init_pose = steel_ref::Transformf::identity(),
    const steel_ref::Vec3f& init_vel = steel_ref::Vec3f::zero(),
    const steel_ref::Vec3f& init_omega = steel_ref::Vec3f::zero(),
    bool ground_enabled = true,
    float friction = 0.8f,
    float restitution = 0.0f
) {
    ModelBuilder mb;
    mb.m.ground_enabled = ground_enabled;
    mb.m.ground_friction = friction;
    mb.m.ground_restitution = restitution;

    BodySpec bs;
    bs.mass = mass;
    bs.inertia = inertia;
    bs.shape = shape;
    bs.friction = friction;
    bs.restitution = restitution;

    std::vector<DofSpec> dofs(6);
    dofs[0].qd0 = init_vel.x; dofs[1].qd0 = init_vel.y; dofs[2].qd0 = init_vel.z;
    dofs[3].qd0 = init_omega.x; dofs[4].qd0 = init_omega.y; dofs[5].qd0 = init_omega.z;

    mb.begin_articulation(0);
    mb.add_joint(
        steel_ref::JointType::Free, -1,
        steel_ref::Transformf::identity(), steel_ref::Transformf::identity(),
        bs, dofs, 0, init_pose);
    mb.end_articulation();
    return mb.build();
}

inline steel_ref::ModelData make_slider_model(
    float mass = 1.0f,
    const steel_ref::Vec3f& axis = steel_ref::Vec3f::unit(0),
    const DofSpec& dof = DofSpec{},
    const steel_ref::Vec3f& gravity = steel_ref::Vec3f::zero()
) {
    ModelBuilder mb;
    mb.m.ground_enabled = false;
    mb.m.gravity = gravity;

    BodySpec bs;
    bs.mass = mass;
    bs.inertia = steel_ref::Vec3f(0.1f, 0.1f, 0.1f);

    DofSpec d = dof;
    d.axis = axis;

    mb.begin_articulation(0);
    mb.add_joint(
        steel_ref::JointType::Prismatic, -1,
        steel_ref::Transformf::identity(), steel_ref::Transformf::identity(),
        bs, {d});
    mb.end_articulation();
    return mb.build();
}

inline steel_ref::ModelData make_pendulum_chain(
    int32_t n_links,
    float link_len = 1.0f,
    float link_mass = 1.0f,
    float init_q0 = 0.4f,
    const steel_ref::Vec3f& axis = steel_ref::Vec3f::unit(1),
    float pivot_z = 3.0f,
    float passive_damping = 0.0f
) {
    ModelBuilder mb;
    mb.m.ground_enabled = false;

    mb.begin_articulation(0);
    int32_t parent = -1;
    for (int32_t i = 0; i < n_links; ++i) {
        BodySpec bs;
        bs.mass = link_mass;
        const float I = link_mass * link_len * link_len / 12.0f;
        bs.inertia = steel_ref::Vec3f(I, I, I * 0.25f);
        DofSpec ds;
        ds.axis = axis;
        ds.passive_damping = passive_damping;
        ds.q0 = (i == 0) ? init_q0 : 0.0f;

        const steel_ref::Transformf xp = (i == 0)
            ? steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, pivot_z), steel_ref::Quatf::identity())
            : steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, -0.5f * link_len), steel_ref::Quatf::identity());
        const steel_ref::Transformf xc(steel_ref::Vec3f(0.0f, 0.0f, 0.5f * link_len), steel_ref::Quatf::identity());
        parent = mb.add_joint(steel_ref::JointType::Revolute, parent, xp, xc, bs, {ds});
    }
    mb.end_articulation();
    return mb.build();
}

/// Planar 4-bar linkage in XZ plane (crank, coupler, rocker) with loop closure at rocker ground pivot.
/// Ground pivots at (0, 0, z0) and (ground_span, 0, z0).
/// Link 0 (crank, length L) attached to world at (0, 0, z0), initial angle `theta0` about +Y.
/// Link 1 (coupler, length ground_span) attached to crank tip, horizontal at theta0 = 0.
/// Link 2 (rocker, length L) attached to coupler tip, closes back to world at (ground_span, 0, z0).
inline steel_ref::ModelData make_four_bar_loop(
    float link_len = 1.0f,
    float ground_span = 1.0f,
    float theta0 = 0.3f,
    bool lock_rot = false,
    bool use_hinge = false,
    const steel_ref::Quatf& plane_tilt = steel_ref::Quatf::identity(),
    float z0 = 2.0f
) {
    ModelBuilder mb;
    mb.m.ground_enabled = false;

    // Frame rotation `plane_tilt` maps standard XZ plane (hinge axis +Y) to an arbitrary 3D tilted plane.
    const steel_ref::Vec3f p0(0.0f, 0.0f, z0);
    const steel_ref::Vec3f p_close = p0 + plane_tilt.act(steel_ref::Vec3f(ground_span, 0.0f, 0.0f));

    auto make_link_body = [&](float len) {
        BodySpec bs;
        bs.mass = 1.0f;
        const float I = len * len / 12.0f;
        bs.inertia = steel_ref::Vec3f(I, I, I);
        return bs;
    };

    // Closed parallelogram geometry at crank angle theta0 (rotation about +Y):
    // In local plane:
    //   crank points along R_y(theta0) * (0, 0, -L) = (-L sin(theta0), 0, -L cos(theta0))
    //   coupler stays horizontal: angle = -theta0 relative to crank -> world angle = 0 -> tip += (ground_span, 0, 0)
    //   rocker points up along +Z from coupler tip back to p_close: relative angle = theta0 -> world angle = theta0
    //   Wait: at world angle theta0, local (0, 0, +L) maps to (+L sin(theta0), 0, +L cos(theta0)), closing to (ground_span, 0, 0)!
    mb.begin_articulation(0);

    DofSpec d0;
    d0.axis = steel_ref::Vec3f::unit(1);
    d0.q0 = theta0;
    const int32_t b0 = mb.add_joint(
        steel_ref::JointType::Revolute, -1,
        steel_ref::Transformf(p0, plane_tilt),
        steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, 0.5f * link_len), steel_ref::Quatf::identity()),
        make_link_body(link_len), {d0});

    DofSpec d1;
    d1.axis = steel_ref::Vec3f::unit(1);
    d1.q0 = -theta0;
    const int32_t b1 = mb.add_joint(
        steel_ref::JointType::Revolute, b0,
        steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, -0.5f * link_len), steel_ref::Quatf::identity()),
        steel_ref::Transformf(steel_ref::Vec3f(-0.5f * ground_span, 0.0f, 0.0f), steel_ref::Quatf::identity()),
        make_link_body(ground_span), {d1});

    DofSpec d2;
    d2.axis = steel_ref::Vec3f::unit(1);
    d2.q0 = theta0;
    const int32_t b2 = mb.add_joint(
        steel_ref::JointType::Revolute, b1,
        steel_ref::Transformf(steel_ref::Vec3f(0.5f * ground_span, 0.0f, 0.0f), steel_ref::Quatf::identity()),
        steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, -0.5f * link_len), steel_ref::Quatf::identity()),
        make_link_body(link_len), {d2});

    mb.end_articulation();

    // Closure anchor on link 2 top end (0, 0, +0.5*L) to world p_close
    const steel_ref::Vec3f hinge_a = use_hinge ? plane_tilt.act(steel_ref::Vec3f::unit(1)) : steel_ref::Vec3f::zero();
    const steel_ref::Vec3f hinge_b = use_hinge ? steel_ref::Vec3f::unit(1) : steel_ref::Vec3f::zero();
    const steel_ref::Quatf rest_rot = (plane_tilt * steel_ref::Quatf::from_axis_angle(steel_ref::Vec3f::unit(1), theta0)).normalized();

    mb.add_closure(
        -1, b2,
        p_close,
        steel_ref::Vec3f(0.0f, 0.0f, 0.5f * link_len),
        lock_rot, rest_rot, hinge_a, hinge_b);

    return mb.build();
}

/// Cantilever or free discrete elastic rod chain (3-DOF inextensible or 6-DOF extensible).
/// Segments extend along world +X (root frame rotated +90 deg about Y so local +Z = world +X).
inline steel_ref::ModelData make_cable_chain(
    int32_t n_segments,
    float seg_len = 0.25f,
    bool extensible = false,
    float seg_mass = 0.1f,
    float ke_bend = 10.0f,
    float kd_bend = 0.5f,
    float ke_lin = 2000.0f,
    float kd_lin = 20.0f,
    bool fixed_base = true,
    const steel_ref::Vec3f& root_pos = steel_ref::Vec3f(0.0f, 0.0f, 2.0f),
    const steel_ref::Quatf& rest_q = steel_ref::Quatf::identity(),
    float dahl_eps_max = 0.0f,
    float dahl_tau = 0.0f
) {
    ModelBuilder mb;
    mb.m.ground_enabled = false;

    const steel_ref::Quatf root_rot = steel_ref::Quatf::from_axis_angle(
        steel_ref::Vec3f::unit(1), static_cast<float>(0.5 * kPi));

    mb.begin_articulation(0);
    int32_t parent = -1;
    for (int32_t i = 0; i < n_segments; ++i) {
        BodySpec bs;
        bs.mass = seg_mass;
        const float r = 0.02f;
        bs.inertia = capsule_inertia(seg_mass, r, 0.5f * seg_len);
        bs.shape = steel_ref::ShapeDesc{steel_ref::ShapeType::Capsule, steel_ref::Vec3f(r, 0.5f * seg_len, 0.0f)};
        bs.angular_damping = 0.0f;

        if (i == 0 && !fixed_base) {
            std::vector<DofSpec> dofs(6);
            parent = mb.add_joint(
                steel_ref::JointType::Free, -1,
                steel_ref::Transformf::identity(), steel_ref::Transformf::identity(),
                bs, dofs, 0, steel_ref::Transformf(root_pos, root_rot));
            continue;
        }

        const steel_ref::Transformf xp = (i == 0)
            ? steel_ref::Transformf(root_pos, root_rot)
            : steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, 0.5f * seg_len), steel_ref::Quatf::identity());
        const steel_ref::Transformf xc(steel_ref::Vec3f(0.0f, 0.0f, -0.5f * seg_len), steel_ref::Quatf::identity());

        if (!extensible) {
            std::vector<DofSpec> dofs(3);
            for (int k = 0; k < 3; ++k) {
                dofs[static_cast<size_t>(k)].passive_stiffness = ke_bend;
                dofs[static_cast<size_t>(k)].passive_damping = kd_bend;
            }
            parent = mb.add_joint(
                steel_ref::JointType::Cable, parent, xp, xc, bs, dofs, 0,
                steel_ref::Transformf::identity(), rest_q, dahl_eps_max, dahl_tau);
        } else {
            std::vector<DofSpec> dofs(6);
            for (int k = 0; k < 3; ++k) {
                dofs[static_cast<size_t>(k)].passive_stiffness = ke_lin;
                dofs[static_cast<size_t>(k)].passive_damping = kd_lin;
                dofs[static_cast<size_t>(k + 3)].passive_stiffness = ke_bend;
                dofs[static_cast<size_t>(k + 3)].passive_damping = kd_bend;
            }
            parent = mb.add_joint(
                steel_ref::JointType::Cable, parent, xp, xc, bs, dofs, 0,
                steel_ref::Transformf::identity(), rest_q, dahl_eps_max, dahl_tau);
        }
    }
    mb.end_articulation();
    return mb.build();
}

inline steel_ref::ModelData make_box_stack(
    int32_t n_boxes,
    const steel_ref::Vec3f& half_extents = steel_ref::Vec3f(0.25f, 0.25f, 0.25f),
    float mass = 1.0f,
    float friction = 0.8f,
    float gap = 0.0f
) {
    ModelBuilder mb;
    mb.m.ground_enabled = true;
    mb.m.ground_friction = friction;
    mb.m.ground_restitution = 0.0f;

    for (int32_t i = 0; i < n_boxes; ++i) {
        BodySpec bs;
        bs.mass = mass;
        bs.inertia = box_inertia(mass, half_extents);
        bs.shape = steel_ref::ShapeDesc{steel_ref::ShapeType::Box, half_extents};
        bs.friction = friction;
        bs.restitution = 0.0f;

        const float z = half_extents.z + static_cast<float>(i) * (2.0f * half_extents.z + gap);
        mb.begin_articulation(0);
        mb.add_joint(
            steel_ref::JointType::Free, -1,
            steel_ref::Transformf::identity(), steel_ref::Transformf::identity(),
            bs, std::vector<DofSpec>(6), 0,
            steel_ref::Transformf(steel_ref::Vec3f(0.0f, 0.0f, z), steel_ref::Quatf::identity()));
        mb.end_articulation();
    }
    return mb.build();
}

}  // namespace steel_test
