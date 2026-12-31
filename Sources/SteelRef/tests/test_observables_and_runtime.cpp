// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/core/types.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"
#include "steel_ref/runtime/observables.hpp"
#include "steel_ref/runtime/snapshot.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace steel_ref;

int g_passed = 0;
int g_failed = 0;

void record_failure(const char* expr, const char* file, int line, const std::string& detail = {}) {
    ++g_failed;
    if (detail.empty()) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, expr);
    } else {
        std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", file, line, expr, detail.c_str());
    }
}

#define CHECK(cond) \
    do { \
        if (cond) { \
            ++g_passed; \
        } else { \
            record_failure(#cond, __FILE__, __LINE__); \
        } \
    } while (0)

#define CHECK_NEAR(a, b, tol) \
    do { \
        const double _va = static_cast<double>(a); \
        const double _vb = static_cast<double>(b); \
        const double _diff = std::fabs(_va - _vb); \
        if (std::isfinite(_va) && std::isfinite(_vb) && _diff <= static_cast<double>(tol)) { \
            ++g_passed; \
        } else { \
            char _buf[160]; \
            std::snprintf(_buf, sizeof(_buf), "got=%.8g expected=%.8g diff=%.8g tol=%.8g", _va, _vb, _diff, static_cast<double>(tol)); \
            record_failure(#a " ~= " #b, __FILE__, __LINE__, _buf); \
        } \
    } while (0)

bool quats_same_orientation(const Quatf& a, const Quatf& b, float tol = 1e-4f) {
    const Quatf an = a.normalized();
    const Quatf bn = b.normalized();
    const float d = std::fabs(an.x * bn.x + an.y * bn.y + an.z * bn.z + an.w * bn.w);
    return (1.0f - d) <= tol;
}

uint32_t float_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// ── Helper Builders ────────────────────────────────────────────────────────

struct FreeBodySpec {
    int32_t world = 0;
    float mass = 1.0f;
    Vec3f inertia{0.1f, 0.1f, 0.1f};
    Vec3f com{0.0f, 0.0f, 0.0f};
    ShapeDesc shape{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)};
    float friction = 0.8f;
    float restitution = 0.0f;
    Vec3f init_pos{0.0f, 0.0f, 0.5f};
    Quatf init_rot = Quatf::identity();
    Vec3f init_vel{0.0f, 0.0f, 0.0f};
    Vec3f init_angvel{0.0f, 0.0f, 0.0f};
    bool kinematic = false;
};

ModelData build_free_bodies_model(
    const std::vector<FreeBodySpec>& specs,
    int32_t world_count = 1,
    bool ground_enabled = true,
    float ground_friction = 0.8f
) {
    ModelData m;
    const int32_t nb = static_cast<int32_t>(specs.size());
    m.world_count = world_count;
    m.articulation_count = nb;
    m.body_count = nb;
    m.joint_count = nb;
    m.coord_count = nb * 7;
    m.dof_count = nb * 6;
    m.ground_enabled = ground_enabled;
    m.ground_friction = ground_friction;
    m.ground_restitution = 0.0f;

    // Count per-world spans (assumes specs sorted by world)
    m.world_art_start.assign(static_cast<size_t>(world_count + 1), 0);
    m.world_body_start.assign(static_cast<size_t>(world_count + 1), 0);
    m.world_joint_start.assign(static_cast<size_t>(world_count + 1), 0);
    m.world_coord_start.assign(static_cast<size_t>(world_count + 1), 0);
    m.world_dof_start.assign(static_cast<size_t>(world_count + 1), 0);
    for (const auto& sp : specs) {
        for (int32_t w = sp.world + 1; w <= world_count; ++w) {
            m.world_art_start[static_cast<size_t>(w)] += 1;
            m.world_body_start[static_cast<size_t>(w)] += 1;
            m.world_joint_start[static_cast<size_t>(w)] += 1;
            m.world_coord_start[static_cast<size_t>(w)] += 7;
            m.world_dof_start[static_cast<size_t>(w)] += 6;
        }
    }
    m.is_uniform_world_layout = true;
    for (int32_t w = 1; w < world_count; ++w) {
        if ((m.world_body_start[static_cast<size_t>(w + 1)] - m.world_body_start[static_cast<size_t>(w)]) !=
            (m.world_body_start[1] - m.world_body_start[0])) {
            m.is_uniform_world_layout = false;
        }
    }

    m.art_joint_start.resize(static_cast<size_t>(nb + 1));
    m.art_dof_start.resize(static_cast<size_t>(nb + 1));
    m.joint_q_start.resize(static_cast<size_t>(nb + 1));
    m.joint_qd_start.resize(static_cast<size_t>(nb + 1));
    for (int32_t i = 0; i <= nb; ++i) {
        m.art_joint_start[static_cast<size_t>(i)] = i;
        m.art_dof_start[static_cast<size_t>(i)] = i * 6;
        m.joint_q_start[static_cast<size_t>(i)] = i * 7;
        m.joint_qd_start[static_cast<size_t>(i)] = i * 6;
    }

    m.art_world.resize(static_cast<size_t>(nb));
    m.art_dof_count.assign(static_cast<size_t>(nb), 6);
    m.art_root_is_free.assign(static_cast<size_t>(nb), 1);

    m.joint_type.assign(static_cast<size_t>(nb), static_cast<int32_t>(JointType::Free));
    m.joint_parent.assign(static_cast<size_t>(nb), -1);
    m.joint_child.resize(static_cast<size_t>(nb));
    m.joint_ancestor.assign(static_cast<size_t>(nb), -1);
    m.joint_art.resize(static_cast<size_t>(nb));
    m.joint_xp.assign(static_cast<size_t>(nb), Transformf::identity());
    m.joint_xc.assign(static_cast<size_t>(nb), Transformf::identity());
    m.joint_axis.assign(static_cast<size_t>(nb), Vec3f::unit(0));

    m.body_mass.resize(static_cast<size_t>(nb));
    m.body_inertia.resize(static_cast<size_t>(nb));
    m.body_com.resize(static_cast<size_t>(nb));
    m.body_shape.resize(static_cast<size_t>(nb));
    m.body_friction.resize(static_cast<size_t>(nb));
    m.body_restitution.resize(static_cast<size_t>(nb));
    m.body_world.resize(static_cast<size_t>(nb));
    m.body_kinematic.resize(static_cast<size_t>(nb), 0);

    m.initial_q.assign(static_cast<size_t>(m.coord_count), 0.0f);
    m.initial_qd.assign(static_cast<size_t>(m.dof_count), 0.0f);
    m.initial_target_pos.assign(static_cast<size_t>(m.dof_count), 0.0f);
    m.initial_target_vel.assign(static_cast<size_t>(m.dof_count), 0.0f);

    for (int32_t i = 0; i < nb; ++i) {
        const auto& sp = specs[static_cast<size_t>(i)];
        m.art_world[static_cast<size_t>(i)] = sp.world;
        m.joint_child[static_cast<size_t>(i)] = i;
        m.joint_art[static_cast<size_t>(i)] = i;
        m.body_mass[static_cast<size_t>(i)] = sp.mass;
        m.body_inertia[static_cast<size_t>(i)] = sp.inertia;
        m.body_com[static_cast<size_t>(i)] = sp.com;
        m.body_shape[static_cast<size_t>(i)] = sp.shape;
        m.body_friction[static_cast<size_t>(i)] = sp.friction;
        m.body_restitution[static_cast<size_t>(i)] = sp.restitution;
        m.body_world[static_cast<size_t>(i)] = sp.world;
        m.body_kinematic[static_cast<size_t>(i)] = sp.kinematic ? 1u : 0u;

        m.initial_q[static_cast<size_t>(i * 7 + 0)] = sp.init_pos.x;
        m.initial_q[static_cast<size_t>(i * 7 + 1)] = sp.init_pos.y;
        m.initial_q[static_cast<size_t>(i * 7 + 2)] = sp.init_pos.z;
        m.initial_q[static_cast<size_t>(i * 7 + 3)] = sp.init_rot.x;
        m.initial_q[static_cast<size_t>(i * 7 + 4)] = sp.init_rot.y;
        m.initial_q[static_cast<size_t>(i * 7 + 5)] = sp.init_rot.z;
        m.initial_q[static_cast<size_t>(i * 7 + 6)] = sp.init_rot.w;

        m.initial_qd[static_cast<size_t>(i * 6 + 0)] = sp.init_vel.x;
        m.initial_qd[static_cast<size_t>(i * 6 + 1)] = sp.init_vel.y;
        m.initial_qd[static_cast<size_t>(i * 6 + 2)] = sp.init_vel.z;
        m.initial_qd[static_cast<size_t>(i * 6 + 3)] = sp.init_angvel.x;
        m.initial_qd[static_cast<size_t>(i * 6 + 4)] = sp.init_angvel.y;
        m.initial_qd[static_cast<size_t>(i * 6 + 5)] = sp.init_angvel.z;
    }
    return m;
}

ModelData build_hanging_3link_chain(
    const float masses[3],
    bool root_fixed = false,
    bool ground_enabled = false
) {
    ModelData m;
    m.world_count = 1;
    m.articulation_count = 1;
    m.body_count = 3;
    m.joint_count = 3;
    const int32_t root_dofs = root_fixed ? 0 : 1;
    const int32_t nd = root_dofs + 2;
    m.coord_count = nd;
    m.dof_count = nd;
    m.ground_enabled = ground_enabled;

    m.world_art_start = {0, 1};
    m.world_body_start = {0, 3};
    m.world_joint_start = {0, 3};
    m.world_coord_start = {0, nd};
    m.world_dof_start = {0, nd};

    m.art_joint_start = {0, 3};
    m.art_dof_start = {0, nd};
    m.art_world = {0};
    m.art_dof_count = {nd};
    m.art_root_is_free = {0};

    m.joint_type = {
        static_cast<int32_t>(root_fixed ? JointType::Fixed : JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
    };
    m.joint_parent = {-1, 0, 1};
    m.joint_child = {0, 1, 2};
    m.joint_ancestor = {-1, 0, 1};
    m.joint_art = {0, 0, 0};
    m.joint_q_start = {0, root_dofs, root_dofs + 1, root_dofs + 2};
    m.joint_qd_start = {0, root_dofs, root_dofs + 1, root_dofs + 2};

    m.joint_xp = {
        Transformf(Vec3f(0.0f, 0.0f, 5.0f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -1.0f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -1.0f), Quatf::identity()),
    };
    m.joint_xc = {
        Transformf::identity(),
        Transformf::identity(),
        Transformf::identity(),
    };
    m.joint_axis = {Vec3f::unit(1), Vec3f::unit(1), Vec3f::unit(1)};
    m.joint_dof_axis.assign(static_cast<size_t>(nd), Vec3f::unit(1));

    m.body_mass = {masses[0], masses[1], masses[2]};
    m.body_inertia = {
        Vec3f(0.1f, 0.1f, 0.1f),
        Vec3f(0.1f, 0.1f, 0.1f),
        Vec3f(0.1f, 0.1f, 0.1f),
    };
    m.body_com = {
        Vec3f(0.0f, 0.0f, -0.5f),
        Vec3f(0.0f, 0.0f, -0.5f),
        Vec3f(0.0f, 0.0f, -0.5f),
    };
    m.body_shape = {
        ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)},
        ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)},
        ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)},
    };
    m.body_friction = {0.8f, 0.8f, 0.8f};
    m.body_restitution = {0.0f, 0.0f, 0.0f};
    m.body_world = {0, 0, 0};

    m.initial_q.assign(static_cast<size_t>(nd), 0.0f);
    m.initial_qd.assign(static_cast<size_t>(nd), 0.0f);
    m.initial_target_pos.assign(static_cast<size_t>(nd), 0.0f);
    m.initial_target_vel.assign(static_cast<size_t>(nd), 0.0f);
    return m;
}

// ── Test 1: contact_forces & indexed_contact_forces ────────────────────────

void test_contact_forces_and_indexing() {
    std::printf("Running test_contact_forces_and_indexing...\n");
    const float g = 9.81f;
    const float m_sphere = 2.5f;
    const float m_box = 4.0f;

    FreeBodySpec sp;
    sp.mass = m_sphere;
    sp.inertia = Vec3f(0.1f, 0.1f, 0.1f);
    sp.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)};
    sp.init_pos = Vec3f(-2.0f, 0.0f, 0.25f);

    FreeBodySpec bx;
    bx.mass = m_box;
    bx.inertia = Vec3f(0.3f, 0.3f, 0.3f);
    bx.shape = ShapeDesc{ShapeType::Box, Vec3f(0.25f, 0.25f, 0.25f)};
    bx.init_pos = Vec3f(2.0f, 0.0f, 0.25f);

    ModelData model = build_free_bodies_model({sp, bx}, 1, true, 0.8f);
    Options opt;
    opt.iterations = 24;
    opt.observables = kObserveContactForce;
    Capacity cap;
    cap.max_rows_per_world = 128;

    RefSolver solver(model, opt, cap);
    CHECK(solver.is_valid());
    OwnedState st(solver.model());
    StateView sv = st.view();
    const float dt = 1.0f / 120.0f;

    for (int step = 0; step < 120; ++step) {
        CHECK(solver.step(sv, dt) == Status::Ok);
    }

    const auto& forces = solver.contact_forces();
    CHECK(!forces.empty());

    Vec3f f_sphere = Vec3f::zero();
    Vec3f f_box = Vec3f::zero();
    int sphere_contacts = 0;
    int box_contacts = 0;
    const ContactForce* sample_sphere = nullptr;
    const ContactForce* sample_box = nullptr;

    for (const auto& cf : forces) {
        if (cf.body_a == 0) {
            f_sphere += cf.wrench.force;
            ++sphere_contacts;
            sample_sphere = &cf;
        } else if (cf.body_a == 1) {
            f_box += cf.wrench.force;
            ++box_contacts;
            sample_box = &cf;
        }
    }

    CHECK(sphere_contacts >= 1);
    CHECK(box_contacts >= 4);
    CHECK_NEAR(f_sphere.x, 0.0f, 1e-2f);
    CHECK_NEAR(f_sphere.y, 0.0f, 1e-2f);
    CHECK_NEAR(f_sphere.z, m_sphere * g, 0.15f);
    CHECK_NEAR(f_box.x, 0.0f, 1e-2f);
    CHECK_NEAR(f_box.y, 0.0f, 1e-2f);
    CHECK_NEAR(f_box.z, m_box * g, 0.25f);

    // Verify indexed_contact_forces preserves slot order, returns zero for missing keys,
    // and flips sign when (shape_a, shape_b) are swapped.
    CHECK(sample_sphere != nullptr && sample_box != nullptr);
    if (sample_sphere != nullptr && sample_box != nullptr) {
        const int32_t keys[5 * 4] = {
            // slot 0: missing key
            0, 999, 888, 0,
            // slot 1: swapped box contact
            sample_box->world, sample_box->shape_b, sample_box->shape_a, static_cast<int32_t>(sample_box->feature),
            // slot 2: forward sphere contact
            sample_sphere->world, sample_sphere->shape_a, sample_sphere->shape_b, static_cast<int32_t>(sample_sphere->feature),
            // slot 3: swapped sphere contact
            sample_sphere->world, sample_sphere->shape_b, sample_sphere->shape_a, static_cast<int32_t>(sample_sphere->feature),
            // slot 4: forward box contact
            sample_box->world, sample_box->shape_a, sample_box->shape_b, static_cast<int32_t>(sample_box->feature),
        };
        const auto indexed = indexed_contact_forces(forces, keys, 5);
        CHECK(indexed.size() == 5u);
        // Slot 0: missing -> zero
        CHECK_NEAR(indexed[0].force.x, 0.0f, 1e-6f);
        CHECK_NEAR(indexed[0].force.y, 0.0f, 1e-6f);
        CHECK_NEAR(indexed[0].force.z, 0.0f, 1e-6f);
        // Slot 2 & 3: forward vs swapped sphere
        CHECK_NEAR(indexed[2].force.z, m_sphere * g, 0.15f);
        CHECK_NEAR(indexed[3].force.x, -indexed[2].force.x, 1e-5f);
        CHECK_NEAR(indexed[3].force.y, -indexed[2].force.y, 1e-5f);
        CHECK_NEAR(indexed[3].force.z, -indexed[2].force.z, 1e-5f);
        // Slot 1 & 4: swapped vs forward box corner
        CHECK(indexed[4].force.z > 0.5f);
        CHECK_NEAR(indexed[1].force.x, -indexed[4].force.x, 1e-5f);
        CHECK_NEAR(indexed[1].force.y, -indexed[4].force.y, 1e-5f);
        CHECK_NEAR(indexed[1].force.z, -indexed[4].force.z, 1e-5f);
    }

    // Inclined block: static box ramp tilted by theta = 20 deg around Y.
    // Rotation by +theta around Y maps local +Z (normal) -> (sin(theta), 0, cos(theta))
    // and local +X (downhill tangent) -> (cos(theta), 0, -sin(theta)).
    const float theta = 20.0f * 3.14159265358979323846f / 180.0f;
    const Quatf ramp_rot = Quatf::from_axis_angle(Vec3f::unit(1), theta);
    const Vec3f ramp_normal = ramp_rot.act(Vec3f::unit(2));   // (sin(theta), 0, cos(theta))
    const Vec3f ramp_uphill = -ramp_rot.act(Vec3f::unit(0));  // (-cos(theta), 0, sin(theta))
    const float ramp_hz = 0.2f;
    const float blk_h = 0.15f;
    const float m_blk = 3.0f;
    const Vec3f ramp_center(0.0f, 0.0f, 2.0f);

    FreeBodySpec blk;
    blk.mass = m_blk;
    blk.inertia = Vec3f(0.08f, 0.08f, 0.08f);
    blk.shape = ShapeDesc{ShapeType::Box, Vec3f(blk_h, blk_h, blk_h)};
    blk.friction = 1.0f;
    blk.restitution = 0.0f;
    blk.init_pos = ramp_center + ramp_normal * (ramp_hz + blk_h);
    blk.init_rot = ramp_rot;

    ModelData ramp_model = build_free_bodies_model({blk}, 1, false, 1.0f);
    ramp_model.static_shapes.push_back(ShapeDesc{ShapeType::Box, Vec3f(4.0f, 4.0f, ramp_hz)});
    ramp_model.static_poses.push_back(Transformf(ramp_center, ramp_rot));
    ramp_model.static_friction.push_back(1.0f);
    ramp_model.static_restitution.push_back(0.0f);
    ramp_model.static_angular_friction.push_back(Vec2f::zero());
    ramp_model.static_adhesion.push_back(0.0f);
    ramp_model.static_torsion_radius.push_back(0.0f);
    ramp_model.static_contact_gap.push_back(std::numeric_limits<float>::quiet_NaN());

    Options ramp_opt;
    ramp_opt.iterations = 32;
    ramp_opt.observables = kObserveContactForce;
    RefSolver ramp_solver(ramp_model, ramp_opt, cap);
    CHECK(ramp_solver.is_valid());
    OwnedState rst(ramp_solver.model());
    StateView rsv = rst.view();

    for (int step = 0; step < 180; ++step) {
        CHECK(ramp_solver.step(rsv, dt) == Status::Ok);
    }

    // Block should remain static on the incline (tan(20 deg) = 0.364 < mu = 1.0)
    const float blk_speed = std::sqrt(rst.qd[0] * rst.qd[0] + rst.qd[1] * rst.qd[1] + rst.qd[2] * rst.qd[2]);
    CHECK(blk_speed < 0.05f);

    Vec3f f_incline = Vec3f::zero();
    for (const auto& cf : ramp_solver.contact_forces()) {
        if (cf.body_a == 0) f_incline += cf.wrench.force;
    }
    const float f_normal = dot(f_incline, ramp_normal);
    const float f_friction = dot(f_incline, ramp_uphill);
    CHECK_NEAR(f_incline.x, 0.0f, 0.3f);
    CHECK_NEAR(f_incline.y, 0.0f, 0.1f);
    CHECK_NEAR(f_incline.z, m_blk * g, 0.3f);
    CHECK_NEAR(f_normal, m_blk * g * std::cos(theta), 0.3f);
    CHECK_NEAR(f_friction, m_blk * g * std::sin(theta), 0.3f);
}

// ── Test 2: body_parent_forces ─────────────────────────────────────────────

void test_body_parent_forces() {
    std::printf("Running test_body_parent_forces...\n");
    const float g = 9.81f;
    const float dt = 1.0f / 120.0f;

    // 2a. Hanging 3-link chain static equilibrium
    {
        const float masses[3] = {1.5f, 2.0f, 3.0f};
        ModelData model = build_hanging_3link_chain(masses, false, false);
        Options opt;
        opt.iterations = 24;
        opt.observables = kObserveBodyParentForce;

        RefSolver solver(model, opt);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();

        for (int step = 0; step < 20; ++step) {
            CHECK(solver.step(sv, dt) == Status::Ok);
        }

        const auto& pf = solver.body_parent_forces();
        CHECK(pf.size() == 3u);
        CHECK_NEAR(pf[0].force.x, 0.0f, 1e-3f);
        CHECK_NEAR(pf[0].force.y, 0.0f, 1e-3f);
        CHECK_NEAR(pf[0].force.z, (masses[0] + masses[1] + masses[2]) * g, 1e-2f);
        CHECK_NEAR(pf[1].force.z, (masses[1] + masses[2]) * g, 1e-2f);
        CHECK_NEAR(pf[2].force.z, masses[2] * g, 1e-2f);
    }

    // 2b. Supported body on ground (body_parent_f subtracts contact force)
    {
        // Case 1: Single free sphere resting on ground -> ground supports full weight -> body_parent_f == 0
        FreeBodySpec sp;
        sp.mass = 2.0f;
        sp.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)};
        sp.init_pos = Vec3f(0.0f, 0.0f, 0.25f);
        ModelData m_free = build_free_bodies_model({sp}, 1, true, 0.8f);

        Options opt;
        opt.iterations = 24;
        opt.observables = kObserveContactForce | kObserveBodyParentForce;
        RefSolver solver(m_free, opt);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();
        for (int step = 0; step < 120; ++step) {
            CHECK(solver.step(sv, dt) == Status::Ok);
        }
        CHECK(solver.contact_forces().size() >= 1u);
        CHECK_NEAR(solver.contact_forces()[0].wrench.force.z, 2.0f * g, 0.15f);
        CHECK_NEAR(solver.body_parent_forces()[0].force.z, 0.0f, 0.15f);

        // Case 2: 2-link vertical chain (Prismatic Z root -> Fixed link 1 resting on ground)
        // Ground contact supports (m0 + m1)*g on body 1, so:
        //   body_parent_f[1].z = m1*g - (m0+m1)*g = -m0*g
        //   body_parent_f[0].z = m0*g + body_parent_f[1].z = 0
        ModelData m_chain;
        m_chain.world_count = 1;
        m_chain.articulation_count = 1;
        m_chain.body_count = 2;
        m_chain.joint_count = 2;
        m_chain.coord_count = 1;
        m_chain.dof_count = 1;
        m_chain.ground_enabled = true;
        m_chain.world_art_start = {0, 1};
        m_chain.world_body_start = {0, 2};
        m_chain.world_joint_start = {0, 2};
        m_chain.world_coord_start = {0, 1};
        m_chain.world_dof_start = {0, 1};
        m_chain.art_joint_start = {0, 2};
        m_chain.art_dof_start = {0, 1};
        m_chain.art_world = {0};
        m_chain.art_dof_count = {1};
        m_chain.art_root_is_free = {0};
        m_chain.joint_type = {static_cast<int32_t>(JointType::Prismatic), static_cast<int32_t>(JointType::Fixed)};
        m_chain.joint_parent = {-1, 0};
        m_chain.joint_child = {0, 1};
        m_chain.joint_ancestor = {-1, 0};
        m_chain.joint_art = {0, 0};
        m_chain.joint_q_start = {0, 1, 1};
        m_chain.joint_qd_start = {0, 1, 1};
        m_chain.joint_xp = {
            Transformf(Vec3f(0.0f, 0.0f, 1.25f), Quatf::identity()),
            Transformf(Vec3f(0.0f, 0.0f, -1.0f), Quatf::identity()),
        };
        m_chain.joint_xc = {Transformf::identity(), Transformf::identity()};
        m_chain.joint_axis = {Vec3f::unit(2), Vec3f::unit(2)};
        m_chain.joint_dof_axis = {Vec3f::unit(2)};
        const float m0 = 1.8f, m1 = 2.2f;
        m_chain.body_mass = {m0, m1};
        m_chain.body_inertia = {Vec3f(0.1f, 0.1f, 0.1f), Vec3f(0.1f, 0.1f, 0.1f)};
        m_chain.body_com = {Vec3f::zero(), Vec3f::zero()};
        m_chain.body_shape = {
            ShapeDesc{ShapeType::None, Vec3f::zero()},
            ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)},
        };
        m_chain.body_friction = {0.8f, 0.8f};
        m_chain.body_restitution = {0.0f, 0.0f};
        m_chain.body_world = {0, 0};
        m_chain.initial_q = {0.0f};
        m_chain.initial_qd = {0.0f};
        m_chain.initial_target_pos = {0.0f};
        m_chain.initial_target_vel = {0.0f};

        RefSolver chain_solver(m_chain, opt);
        CHECK(chain_solver.is_valid());
        OwnedState cst(chain_solver.model());
        StateView csv = cst.view();
        for (int step = 0; step < 120; ++step) {
            CHECK(chain_solver.step(csv, dt) == Status::Ok);
        }
        CHECK_NEAR(chain_solver.body_parent_forces()[1].force.z, -m0 * g, 0.2f);
        CHECK_NEAR(chain_solver.body_parent_forces()[0].force.z, 0.0f, 0.2f);
    }

    // 2c. Kinematic body external wrench exclusion
    {
        // Articulation 0: kinematic free body (mass = 2.0)
        // Articulation 1: dynamic fixed-root body (mass = 2.0)
        ModelData m;
        m.world_count = 1;
        m.articulation_count = 2;
        m.body_count = 2;
        m.joint_count = 2;
        m.coord_count = 7;
        m.dof_count = 6;
        m.ground_enabled = false;
        m.world_art_start = {0, 2};
        m.world_body_start = {0, 2};
        m.world_joint_start = {0, 2};
        m.world_coord_start = {0, 7};
        m.world_dof_start = {0, 6};
        m.art_joint_start = {0, 1, 2};
        m.art_dof_start = {0, 6, 6};
        m.art_world = {0, 0};
        m.art_dof_count = {6, 0};
        m.art_root_is_free = {1, 0};
        m.joint_type = {static_cast<int32_t>(JointType::Free), static_cast<int32_t>(JointType::Fixed)};
        m.joint_parent = {-1, -1};
        m.joint_child = {0, 1};
        m.joint_ancestor = {-1, -1};
        m.joint_art = {0, 1};
        m.joint_q_start = {0, 7, 7};
        m.joint_qd_start = {0, 6, 6};
        m.joint_xp = {Transformf::identity(), Transformf(Vec3f(2.0f, 0.0f, 2.0f), Quatf::identity())};
        m.joint_xc = {Transformf::identity(), Transformf::identity()};
        m.joint_axis = {Vec3f::unit(0), Vec3f::unit(0)};
        m.body_mass = {2.0f, 2.0f};
        m.body_inertia = {Vec3f(0.1f, 0.1f, 0.1f), Vec3f(0.1f, 0.1f, 0.1f)};
        m.body_com = {Vec3f::zero(), Vec3f::zero()};
        m.body_shape = {ShapeDesc{}, ShapeDesc{}};
        m.body_world = {0, 0};
        m.body_kinematic = {1, 0};
        m.initial_q = {0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        m.initial_qd.assign(6, 0.0f);
        m.initial_target_pos.assign(6, 0.0f);
        m.initial_target_vel.assign(6, 0.0f);

        Options opt;
        opt.observables = kObserveBodyParentForce;
        RefSolver solver(m, opt);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        st.body_wrenches.assign(12, 0.0f);
        // Apply identical large external wrench to both kinematic body 0 and dynamic body 1.
        st.body_wrenches[0] = 50.0f;  st.body_wrenches[1] = -25.0f; st.body_wrenches[2] = 10.0f;
        st.body_wrenches[3] = 3.0f;   st.body_wrenches[4] = -4.0f;  st.body_wrenches[5] = 5.0f;
        st.body_wrenches[6] = 50.0f;  st.body_wrenches[7] = -25.0f; st.body_wrenches[8] = 10.0f;
        st.body_wrenches[9] = 3.0f;   st.body_wrenches[10] = -4.0f; st.body_wrenches[11] = 5.0f;

        StateView sv = st.view();
        CHECK(solver.step(sv, dt) == Status::Ok);
        const auto& pf = solver.body_parent_forces();
        // Kinematic body 0 excludes external wrench -> only gravity load (0, 0, m*g) and zero torque.
        CHECK_NEAR(pf[0].force.x, 0.0f, 1e-4f);
        CHECK_NEAR(pf[0].force.y, 0.0f, 1e-4f);
        CHECK_NEAR(pf[0].force.z, 2.0f * g, 1e-3f);
        CHECK_NEAR(pf[0].torque.x, 0.0f, 1e-4f);
        CHECK_NEAR(pf[0].torque.y, 0.0f, 1e-4f);
        CHECK_NEAR(pf[0].torque.z, 0.0f, 1e-4f);
        // Dynamic body 1 includes external wrench -> (0, 0, m*g) - F_ext and -T_ext.
        CHECK_NEAR(pf[1].force.x, -50.0f, 1e-3f);
        CHECK_NEAR(pf[1].force.y, 25.0f, 1e-3f);
        CHECK_NEAR(pf[1].force.z, 2.0f * g - 10.0f, 1e-3f);
        CHECK_NEAR(pf[1].torque.x, -3.0f, 1e-3f);
        CHECK_NEAR(pf[1].torque.y, 4.0f, 1e-3f);
        CHECK_NEAR(pf[1].torque.z, -5.0f, 1e-3f);
    }

    // 2d. Sleeping retention of body_parent_forces
    {
        const float masses[3] = {1.0f, 2.0f, 3.0f};
        ModelData model = build_hanging_3link_chain(masses, true /*root_fixed -> physically supported*/, false);
        Options opt;
        opt.observables = kObserveBodyParentForce;
        opt.sleep_enabled = true;
        opt.sleep_requires_physical_support = true;
        opt.sleep_quiet_time = -1.0f;
        opt.sleep_steps = 5;

        RefSolver solver(model, opt);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();

        bool went_to_sleep = false;
        std::vector<SpatialForce> awake_forces;
        for (int step = 0; step < 30; ++step) {
            CHECK(solver.step(sv, dt) == Status::Ok);
            const auto awake = solver.body_awake();
            if (step == 2) {
                CHECK(awake[0] == 1 && awake[1] == 1 && awake[2] == 1);
                awake_forces = solver.body_parent_forces();
                CHECK_NEAR(awake_forces[0].force.z, 6.0f * g, 1e-2f);
                CHECK_NEAR(awake_forces[1].force.z, 5.0f * g, 1e-2f);
                CHECK_NEAR(awake_forces[2].force.z, 3.0f * g, 1e-2f);
            }
            if (awake[0] == 0 && awake[1] == 0 && awake[2] == 0) {
                went_to_sleep = true;
                break;
            }
        }
        CHECK(went_to_sleep);

        // Step 15 more times while sleeping and verify wrenches are retained exactly.
        for (int step = 0; step < 15; ++step) {
            CHECK(solver.step(sv, dt) == Status::Ok);
            const auto awake = solver.body_awake();
            CHECK(awake[0] == 0 && awake[1] == 0 && awake[2] == 0);
        }
        const auto& sleeping_forces = solver.body_parent_forces();
        for (size_t i = 0; i < 3; ++i) {
            CHECK_NEAR(sleeping_forces[i].force.x, awake_forces[i].force.x, 1e-5f);
            CHECK_NEAR(sleeping_forces[i].force.y, awake_forces[i].force.y, 1e-5f);
            CHECK_NEAR(sleeping_forces[i].force.z, awake_forces[i].force.z, 1e-5f);
        }
    }
}

// ── Test 3: Runtime activation ─────────────────────────────────────────────

void test_runtime_activation() {
    std::printf("Running test_runtime_activation...\n");
    const float dt = 1.0f / 120.0f;

    // 3a. Toggle activity on 2 free spheres with contact warmstart & cached mass matrix
    {
        FreeBodySpec s0;
        s0.init_pos = Vec3f(-2.0f, 0.0f, 0.25f);
        s0.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)};
        FreeBodySpec s1;
        s1.init_pos = Vec3f(2.0f, 0.0f, 1.5f);
        s1.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)};

        ModelData model = build_free_bodies_model({s0, s1}, 1, true, 0.8f);
        Options opt;
        opt.contact_warmstart = true;
        opt.mass_matrix_interval = 10;

        RefSolver solver(model, opt);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();

        // Step 5 times: body 0 rests on ground (builds warm_lambda), mass_factor_dt cached.
        for (int i = 0; i < 5; ++i) CHECK(solver.step(sv, dt) == Status::Ok);
        CHECK(solver.workspace().mass_factor_dt > 0.0f);

        // Verify body 0's ground pair has non-zero warm start before deactivation.
        bool had_warm_b0 = false;
        for (size_t p = 0; p < solver.workspace().pair_body_a.size(); ++p) {
            if (solver.workspace().pair_body_a[p] == 0 && solver.workspace().pair_body_b[p] == -1) {
                const size_t base = p * static_cast<size_t>(WarmLayout::kRowsPerPair);
                for (int k = 0; k < WarmLayout::kRowsPerPair; ++k) {
                    if (solver.workspace().warm_lambda[base + static_cast<size_t>(k)] != 0.0f) {
                        had_warm_b0 = true;
                    }
                }
            }
        }
        CHECK(had_warm_b0);

        // Deactivate body 0 via set_body_active
        CHECK(solver.set_body_active(0, false) == Status::Ok);
        CHECK(solver.workspace().body_active[0] == 0);
        CHECK(solver.workspace().art_active[0] == 0);
        // Mass matrix invalidated for single-world solver -> mass_factor_dt < 0
        CHECK(solver.workspace().mass_factor_dt < 0.0f);
        // Contact history touching body 0 cleared
        bool warm_b0_cleared = true;
        for (size_t p = 0; p < solver.workspace().pair_body_a.size(); ++p) {
            if (solver.workspace().pair_body_a[p] == 0) {
                const size_t base = p * static_cast<size_t>(WarmLayout::kRowsPerPair);
                for (int k = 0; k < WarmLayout::kRowsPerPair; ++k) {
                    if (solver.workspace().warm_lambda[base + static_cast<size_t>(k)] != 0.0f) {
                        warm_b0_cleared = false;
                    }
                }
            }
        }
        CHECK(warm_b0_cleared);

        // Move body 0 up in the air while inactive; it must stay frozen while body 1 falls.
        st.q[2] = 3.0f;
        const float b1_z_before = st.q[7 + 2];
        for (int i = 0; i < 15; ++i) CHECK(solver.step(sv, dt) == Status::Ok);
        CHECK_NEAR(st.q[2], 3.0f, 1e-6f);
        CHECK_NEAR(st.qd[2], 0.0f, 1e-6f);
        CHECK(st.q[7 + 2] < b1_z_before - 0.05f);

        // Reactivate body 0 via set_articulation_active and deactivate body 1 via set_articulation_activity
        CHECK(solver.set_articulation_active(0, true) == Status::Ok);
        const uint8_t mask[2] = {1u, 0u};
        CHECK(solver.set_articulation_activity(mask, 2) == Status::Ok);
        CHECK(solver.workspace().art_active[0] == 1 && solver.workspace().art_active[1] == 0);
        const float b1_z_frozen = st.q[7 + 2];
        for (int i = 0; i < 15; ++i) CHECK(solver.step(sv, dt) == Status::Ok);
        CHECK(st.q[2] < 2.95f);  // Body 0 is now falling
        CHECK_NEAR(st.q[7 + 2], b1_z_frozen, 1e-6f);  // Body 1 is frozen
    }

    // 3b. set_body_active rejected on non-free body; activation rejected on closures & mimics
    {
        const float masses[3] = {1.0f, 1.0f, 1.0f};
        ModelData chain = build_hanging_3link_chain(masses, false, false);
        RefSolver chain_solver(chain);
        CHECK(chain_solver.set_body_active(0, false) == Status::Unsupported);
        CHECK(chain_solver.set_articulation_active(0, false) == Status::Ok);

        // Model with closure
        FreeBodySpec s0;
        ModelData with_closure = build_free_bodies_model({s0}, 1, true, 0.8f);
        with_closure.closure_body_a = {-1};
        with_closure.closure_body_b = {0};
        with_closure.closure_r_a = {Vec3f(0.0f, 0.0f, 0.5f)};
        with_closure.closure_r_b = {Vec3f::zero()};
        with_closure.closure_rest_rot = {Quatf::identity()};
        with_closure.closure_lock_rot = {1};
        with_closure.closure_enabled = {1};
        with_closure.closure_hinge_axis_a = {Vec3f::zero()};
        with_closure.closure_hinge_axis_b = {Vec3f::zero()};
        with_closure.closure_armature = {0.0f};
        with_closure.closure_damping = {0.0f};
        with_closure.closure_fracture = {std::numeric_limits<float>::infinity()};
        with_closure.closure_fracture_linear = {0};
        with_closure.closure_starts_released = {0};
        with_closure.closure_world_start = {0, 1};
        RefSolver cl_solver(with_closure);
        CHECK(cl_solver.is_valid());
        const uint8_t act1[1] = {0u};
        CHECK(cl_solver.set_articulation_activity(act1, 1) == Status::Unsupported);
        CHECK(cl_solver.set_articulation_active(0, false) == Status::Unsupported);
        CHECK(cl_solver.set_body_active(0, false) == Status::Unsupported);

        // Model with mimic
        ModelData with_mimic = build_hanging_3link_chain(masses, false, false);
        with_mimic.mimics.push_back(MimicConstraint{1, 0, 1, 0, 0.0f, 1.0f, true});
        RefSolver mm_solver(with_mimic);
        CHECK(mm_solver.is_valid());
        CHECK(mm_solver.set_articulation_activity(act1, 1) == Status::Unsupported);
        CHECK(mm_solver.set_articulation_active(0, false) == Status::Unsupported);
        CHECK(mm_solver.set_body_active(0, false) == Status::Unsupported);
    }
}

// ── Test 4: Live model edits ───────────────────────────────────────────────

void test_live_model_edits() {
    std::printf("Running test_live_model_edits...\n");
    const float dt = 1.0f / 120.0f;

    // 4a. update_link_frames, update_joint_dofs, set_body_inertia
    {
        const float masses[3] = {1.0f, 1.0f, 1.0f};
        ModelData m = build_hanging_3link_chain(masses, false, false);
        RefSolver solver(m);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();

        const auto states_before = solver.world_body_states(sv);
        CHECK_NEAR(states_before[0].pose.pos.z, 5.0f, 1e-5f);
        CHECK_NEAR(states_before[1].pose.pos.z, 4.0f, 1e-5f);

        // Move joint 1 parent anchor from (0,0,-1) to (0.5, 0, -1.5)
        const int32_t b1 = 1;
        const Transformf new_xp(Vec3f(0.5f, 0.0f, -1.5f), Quatf::identity());
        const uint64_t hash_before = solver.model().art_morphology_hash[0];
        CHECK(solver.update_link_frames(&b1, 1, &new_xp, nullptr) == Status::Ok);
        CHECK(solver.model().art_morphology_hash[0] != hash_before);
        const auto states_after = solver.world_body_states(sv);
        CHECK_NEAR(states_after[1].pose.pos.x, 0.5f, 1e-5f);
        CHECK_NEAR(states_after[1].pose.pos.z, 3.5f, 1e-5f);

        // Update joint DOF 0 armature, ke, kd, effort, friction
        CHECK(solver.prepare_step(sv, dt) == Status::Ok);
        const float h00_before = solver.workspace().H_ptr(0)[0];
        const int32_t d0 = 0;
        const float new_arm = 2.5f;
        const float new_ke = 80.0f;
        const float new_kd = 4.0f;
        const float new_eff = 25.0f;
        const float new_fric = 0.2f;
        CHECK(solver.update_joint_dofs(&d0, 1, &new_arm, &new_ke, &new_kd, &new_eff, &new_fric) == Status::Ok);
        CHECK_NEAR(solver.model().armature[0], new_arm, 1e-6f);
        CHECK_NEAR(solver.model().target_ke[0], new_ke, 1e-6f);
        CHECK_NEAR(solver.model().target_kd[0], new_kd, 1e-6f);
        CHECK_NEAR(solver.model().effort_limit[0], new_eff, 1e-6f);
        CHECK_NEAR(solver.model().joint_friction[0], new_fric, 1e-6f);
        CHECK(solver.prepare_step(sv, dt) == Status::Ok);
        const float h00_after = solver.workspace().H_ptr(0)[0];
        CHECK(h00_after > h00_before + new_arm - 0.05f);

        // set_body_inertia on body 2
        const int32_t b2 = 2;
        CHECK(solver.set_body_inertia(&b2, 1, 5.0f, Vec3f(0.4f, 0.5f, 0.6f)) == Status::Ok);
        CHECK_NEAR(solver.model().body_mass[2], 5.0f, 1e-6f);
        CHECK_NEAR(solver.model().body_inertia[2].y, 0.5f, 1e-6f);
        CHECK(solver.prepare_step(sv, dt) == Status::Ok);
        const float h22 = solver.workspace().H_ptr(0)[2 * 3 + 2];
        // Link 2 has COM at (0,0,-0.5), mass=5, Iy=0.5 -> H22 = 0.5 + 5*0.25 = 1.75
        CHECK_NEAR(h22, 1.75f, 1e-3f);
    }

    // 4b. update_shape_material changes sliding friction behavior
    {
        FreeBodySpec bx;
        bx.mass = 1.0f;
        bx.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        bx.shape = ShapeDesc{ShapeType::Box, Vec3f(0.2f, 0.2f, 0.2f)};
        bx.friction = 0.02f;
        bx.init_pos = Vec3f(0.0f, 0.0f, 0.2f);
        bx.init_vel = Vec3f(3.0f, 0.0f, 0.0f);

        ModelData m = build_free_bodies_model({bx}, 1, true, 0.02f);
        Options opt;
        opt.iterations = 24;
        opt.contact_warmstart = true;

        // Low-friction run
        RefSolver low_solver(m, opt);
        OwnedState st_low(low_solver.model());
        StateView sv_low = st_low.view();
        for (int i = 0; i < 40; ++i) CHECK(low_solver.step(sv_low, dt) == Status::Ok);

        // High-friction run via live update_shape_material on both body & ground
        RefSolver high_solver(m, opt);
        OwnedState st_high(high_solver.model());
        StateView sv_high = st_high.view();
        const float hi_mu = 1.2f;
        const float rest = 0.0f;
        CHECK(high_solver.update_shape_material(0, 0, 0, &hi_mu, &rest) == Status::Ok);
        CHECK(high_solver.update_shape_material(-1, 0, -1, &hi_mu, &rest) == Status::Ok);
        for (int i = 0; i < 40; ++i) CHECK(high_solver.step(sv_high, dt) == Status::Ok);

        CHECK(st_low.qd[0] > 2.0f);
        CHECK(st_high.qd[0] < 0.2f);
    }

    // 4c. set_body_mass_properties with rotated non-diagonal symmetric SPD 3x3 inertia tensor
    {
        const float masses[3] = {1.5f, 1.0f, 0.8f};
        ModelData m = build_hanging_3link_chain(masses, false, false);
        m.initial_q = {0.45f, -0.3f, 0.2f};
        m.body_com[0] = Vec3f(0.15f, -0.05f, -0.4f);

        RefSolver solver(m);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();

        const auto states_before = solver.world_body_states(sv);
        const Quatf ws_rot_before = solver.workspace().body_q[0].rot;

        // Construct a nontrivial rotated symmetric SPD 3x3 inertia tensor I = R * diag(5.0, 2.5, 1.0) * R^T
        const Vec3f axis = normalized(Vec3f(1.0f, 2.0f, -1.5f));
        const Quatf q_rot = Quatf::from_axis_angle(axis, 0.85f);
        const Mat3f R = q_rot.to_mat3();
        const Vec3f expected_principal(5.0f, 2.5f, 1.0f);
        const Mat3f I_rot = R * Mat3f::diagonal(expected_principal) * R.transpose();
        // Verify off-diagonal terms are genuinely non-zero
        CHECK(std::fabs(I_rot.m[0][1]) > 0.1f || std::fabs(I_rot.m[0][2]) > 0.1f);

        const float new_mass = 3.25f;
        const Vec3f new_com(0.2f, 0.1f, -0.35f);
        CHECK(solver.set_body_mass_properties(0, 0, &new_mass, &new_com, &I_rot) == Status::Ok);

        // Verify principal moments updated (descending order from sym3_eig_desc)
        CHECK_NEAR(solver.model().body_mass[0], new_mass, 1e-6f);
        CHECK_NEAR(solver.model().body_inertia[0].x, 5.0f, 1e-3f);
        CHECK_NEAR(solver.model().body_inertia[0].y, 2.5f, 1e-3f);
        CHECK_NEAR(solver.model().body_inertia[0].z, 1.0f, 1e-3f);

        // Reconstruct inertia from compiled principal frame & moments -> matches I_rot
        const Quatf q_bp = solver.model().authored_body_rotation[0];
        CHECK(!quats_same_orientation(q_bp, Quatf::identity(), 1e-2f));
        const Mat3f R_bp = q_bp.to_mat3();
        const Mat3f I_reconstructed = R_bp * Mat3f::diagonal(solver.model().body_inertia[0]) * R_bp.transpose();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                CHECK_NEAR(I_reconstructed.m[r][c], I_rot.m[r][c], 1e-3f);
            }
        }

        // Verify world_body_states preserves authored link orientation while internal body_q rotated!
        const auto states_after = solver.world_body_states(sv);
        const Quatf ws_rot_after = solver.workspace().body_q[0].rot;
        CHECK(!quats_same_orientation(ws_rot_after, ws_rot_before, 1e-2f));

        // Authored link 0, 1, 2 poses are preserved
        for (size_t b = 0; b < 3; ++b) {
            CHECK_NEAR(states_after[b].pose.pos.x, states_before[b].pose.pos.x, 1e-4f);
            CHECK_NEAR(states_after[b].pose.pos.y, states_before[b].pose.pos.y, 1e-4f);
            CHECK_NEAR(states_after[b].pose.pos.z, states_before[b].pose.pos.z, 1e-4f);
            CHECK(quats_same_orientation(states_after[b].pose.rot, states_before[b].pose.rot, 1e-4f));
        }

        // World COM matches authored pose * new_com
        const Vec3f expected_com_w = states_after[0].pose.point(new_com);
        const Vec3f actual_com_w = solver.workspace().body_com_world[0];
        CHECK_NEAR(actual_com_w.x, expected_com_w.x, 1e-4f);
        CHECK_NEAR(actual_com_w.y, expected_com_w.y, 1e-4f);
        CHECK_NEAR(actual_com_w.z, expected_com_w.z, 1e-4f);

        // Reject asymmetric / non-SPD tensor
        Mat3f bad_I = I_rot;
        bad_I.m[0][1] += 1.0f;
        CHECK(solver.set_body_mass_properties(0, 0, nullptr, nullptr, &bad_I) == Status::InvalidArgument);

        // Step forward cleanly with rotated principal axes
        for (int i = 0; i < 10; ++i) {
            CHECK(solver.step(sv, dt) == Status::Ok);
        }
    }
}

// ── Test 5: Runtime grasp slots ────────────────────────────────────────────

void test_runtime_grasp_slots() {
    std::printf("Running test_runtime_grasp_slots...\n");
    const float dt = 1.0f / 120.0f;

    FreeBodySpec bx;
    bx.mass = 1.0f;
    bx.inertia = Vec3f(0.05f, 0.05f, 0.05f);
    bx.shape = ShapeDesc{ShapeType::Box, Vec3f(0.1f, 0.1f, 0.1f)};
    bx.init_pos = Vec3f(0.0f, 0.0f, 1.5f);

    ModelData m = build_free_bodies_model({bx}, 1, true, 0.8f);
    // Reserve 1 initially-released grasp closure slot
    m.closure_body_a = {-1};
    m.closure_body_b = {0};
    m.closure_r_a = {Vec3f(0.0f, 0.0f, 1.5f)};
    m.closure_r_b = {Vec3f::zero()};
    m.closure_rest_rot = {Quatf::identity()};
    m.closure_lock_rot = {1};
    m.closure_enabled = {1};
    m.closure_hinge_axis_a = {Vec3f::zero()};
    m.closure_hinge_axis_b = {Vec3f::zero()};
    m.closure_armature = {0.0f};
    m.closure_damping = {0.0f};
    m.closure_fracture = {std::numeric_limits<float>::infinity()};
    m.closure_fracture_linear = {0};
    m.closure_starts_released = {1};
    m.closure_world_start = {0, 1};

    Options opt;
    opt.iterations = 24;
    opt.closure_extra_iterations = 8;
    opt.closure_compliance = 0.0f;

    RefSolver solver(m, opt);
    CHECK(solver.is_valid());
    CHECK(solver.broken_closure_count() == 1);

    OwnedState st(solver.model());
    StateView sv = st.view();

    // 5a. set_grasp holds floating box against gravity
    CHECK(solver.set_grasp(0, -1, 0, Vec3f(0.0f, 0.0f, 1.5f), Vec3f::zero(), Quatf::identity()) == Status::Ok);
    CHECK(solver.broken_closure_count() == 0);
    for (int i = 0; i < 60; ++i) {
        CHECK(solver.step(sv, dt) == Status::Ok);
    }
    CHECK_NEAR(st.q[0], 0.0f, 0.02f);
    CHECK_NEAR(st.q[1], 0.0f, 0.02f);
    CHECK_NEAR(st.q[2], 1.5f, 0.03f);

    // 5b. update_grasp moves target anchor smoothly
    const Vec3f p_start(0.0f, 0.0f, 1.5f);
    const Vec3f p_end(0.35f, -0.25f, 1.85f);
    const Quatf target_rot = Quatf::from_axis_angle(Vec3f::unit(2), 0.5f);
    const int move_steps = 60;
    for (int i = 1; i <= move_steps; ++i) {
        const float alpha = static_cast<float>(i) / static_cast<float>(move_steps);
        const Vec3f anchor = p_start + (p_end - p_start) * alpha;
        CHECK(solver.update_grasp(0, anchor, target_rot) == Status::Ok);
        CHECK(solver.step(sv, dt) == Status::Ok);
    }
    for (int i = 0; i < 20; ++i) {
        CHECK(solver.step(sv, dt) == Status::Ok);
    }
    CHECK_NEAR(st.q[0], p_end.x, 0.03f);
    CHECK_NEAR(st.q[1], p_end.y, 0.03f);
    CHECK_NEAR(st.q[2], p_end.z, 0.04f);
    CHECK(quats_same_orientation(Quatf(st.q[3], st.q[4], st.q[5], st.q[6]), target_rot, 0.02f));

    // 5c. set_grasp_target_velocity drags box at prescribed velocity
    const Vec3f drag_v(0.6f, -0.3f, 0.2f);
    CHECK(solver.set_grasp_target_velocity(0, drag_v, Vec3f::zero()) == Status::Ok);
    Vec3f anchor = Vec3f(st.q[0], st.q[1], st.q[2]);
    for (int i = 0; i < 30; ++i) {
        anchor += drag_v * dt;
        CHECK(solver.update_grasp(0, anchor, target_rot) == Status::Ok);
        CHECK(solver.step(sv, dt) == Status::Ok);
    }
    CHECK_NEAR(st.qd[0], drag_v.x, 0.08f);
    CHECK_NEAR(st.qd[1], drag_v.y, 0.08f);
    CHECK_NEAR(st.qd[2], drag_v.z, 0.08f);

    // 5d. release_grasp lets box fall freely under gravity
    CHECK(solver.release_grasp(0) == Status::Ok);
    CHECK(solver.broken_closure_count() == 1);
    st.qd[0] = 0.0f; st.qd[1] = 0.0f; st.qd[2] = 0.0f;
    const float z_release = st.q[2];
    const int fall_steps = 40;
    for (int i = 0; i < fall_steps; ++i) {
        CHECK(solver.step(sv, dt) == Status::Ok);
    }
    const float T = static_cast<float>(fall_steps) * dt;
    const float expected_vz = -9.81f * T;
    const float expected_z = z_release - 0.5f * 9.81f * T * T;
    CHECK_NEAR(st.qd[2], expected_vz, 0.15f);
    CHECK_NEAR(st.q[2], expected_z, 0.08f);

    // 5e. Principal-axis turns respect live grasp endpoints vs unbound placeholders & authored closures (#128 parity)
    {
        FreeBodySpec s0, s1, s2;
        s0.shape = ShapeDesc{ShapeType::None, Vec3f::zero()};
        s0.init_pos = Vec3f(0.0f, 0.0f, 1.0f);
        s1.shape = ShapeDesc{ShapeType::None, Vec3f::zero()};
        s1.init_pos = Vec3f(0.5f, 0.0f, 1.0f);
        s2.shape = ShapeDesc{ShapeType::None, Vec3f::zero()};
        s2.init_pos = Vec3f(1.0f, 0.0f, 1.0f);

        ModelData gm = build_free_bodies_model({s0, s1, s2}, 1, false, 0.0f);
        gm.closure_body_a = {-1};
        gm.closure_body_b = {0};  // placeholder = body 0
        gm.closure_r_a = {Vec3f::zero()};
        gm.closure_r_b = {Vec3f::zero()};
        gm.closure_rest_rot = {Quatf::identity()};
        gm.closure_lock_rot = {1};
        gm.closure_enabled = {1};
        gm.closure_hinge_axis_a = {Vec3f::zero()};
        gm.closure_hinge_axis_b = {Vec3f::zero()};
        gm.closure_armature = {0.0f};
        gm.closure_damping = {0.0f};
        gm.closure_fracture = {1.0e30f};
        gm.closure_fracture_linear = {0};
        gm.closure_starts_released = {1};
        gm.closure_world_start = {0, 1};

        const Quatf q_tilt = Quatf::from_axis_angle(normalized(Vec3f(1.0f, 2.0f, -1.0f)), 0.75f);
        const Mat3f R_tilt = q_tilt.to_mat3();
        const Mat3f I_tilt = R_tilt * Mat3f::diagonal(Vec3f(0.4f, 0.25f, 0.1f)) * R_tilt.transpose();
        const Quatf q_skew = Quatf::from_axis_angle(normalized(Vec3f(-1.0f, 1.0f, 2.0f)), 1.1f);
        const Mat3f R_skew = q_skew.to_mat3();
        const Mat3f I_skew = R_skew * Mat3f::diagonal(Vec3f(0.5f, 0.2f, 0.1f)) * R_skew.transpose();

        RefSolver gsolver(gm);
        CHECK(gsolver.is_valid());

        // Never-bound placeholder 0 CAN turn.
        CHECK(gsolver.set_body_mass_properties(0, 0, nullptr, nullptr, &I_tilt) == Status::Ok);
        CHECK(!quats_same_orientation(gsolver.model().authored_body_rotation[0], Quatf::identity(), 1e-2f));

        // Active coupling between parent 1 and child 2 rejects turns on both endpoints while allowing placeholder 0.
        CHECK(gsolver.set_grasp(0, 1, 2, Vec3f(0.1f, 0.0f, 0.0f), Vec3f(-0.05f, 0.0f, 0.0f), Quatf::identity())
              == Status::Ok);
        CHECK(gsolver.set_body_mass_properties(0, 1, nullptr, nullptr, &I_tilt) == Status::Unsupported);
        CHECK(gsolver.set_body_mass_properties(0, 2, nullptr, nullptr, &I_tilt) == Status::Unsupported);
        CHECK(gsolver.set_body_mass_properties(0, 0, nullptr, nullptr, &I_skew) == Status::Ok);

        // Non-turning edits (mass, COM) on held endpoint remain allowed.
        const float new_mass = 2.5f;
        const Vec3f new_com(0.05f, 0.0f, 0.0f);
        CHECK(gsolver.set_body_mass_properties(0, 2, &new_mass, &new_com, nullptr) == Status::Ok);
        CHECK_NEAR(gsolver.model().body_mass[2], 2.5f, 1e-6f);

        // Atomic multi-body batch [0, 2] where body 0 is free and body 2 is held fails without mutating body 0.
        const float m0_before = gsolver.model().body_mass[0];
        const Quatf rot0_before = gsolver.model().authored_body_rotation[0];
        const int32_t batch[2] = {0, 2};
        const float batch_mass = 4.0f;
        CHECK(gsolver.set_body_mass_properties_batch(batch, 2, &batch_mass, nullptr, &I_tilt)
              == Status::Unsupported);
        CHECK_NEAR(gsolver.model().body_mass[0], m0_before, 1e-6f);
        CHECK(quats_same_orientation(gsolver.model().authored_body_rotation[0], rot0_before, 1e-6f));

        // Releasing the slot allows turning body 2 again; rebinding blocks it; reset_history releases & allows turning.
        CHECK(gsolver.release_grasp(0) == Status::Ok);
        CHECK(gsolver.set_body_mass_properties(0, 2, nullptr, nullptr, &I_tilt) == Status::Ok);
        CHECK(gsolver.set_grasp(0, -1, 1, Vec3f(0.5f, 0.0f, 1.0f), Vec3f::zero(), Quatf::identity()) == Status::Ok);
        CHECK(gsolver.set_body_mass_properties(0, 1, nullptr, nullptr, &I_tilt) == Status::Unsupported);
        gsolver.reset_history();
        CHECK(gsolver.set_body_mass_properties(0, 1, nullptr, nullptr, &I_tilt) == Status::Ok);

        // Authored closure (enabled OR disabled) sharing placeholder body 0 still rejects turns on body 0.
        for (uint8_t enabled : {uint8_t{1}, uint8_t{0}}) {
            ModelData am = build_free_bodies_model({s0, s1}, 1, false, 0.0f);
            am.closure_body_a = {-1, -1};
            am.closure_body_b = {0, 0};
            am.closure_r_a = {Vec3f(0.0f, 0.0f, 1.0f), Vec3f::zero()};
            am.closure_r_b = {Vec3f::zero(), Vec3f::zero()};
            am.closure_rest_rot = {Quatf::identity(), Quatf::identity()};
            am.closure_lock_rot = {1, 1};
            am.closure_enabled = {enabled, 1};
            am.closure_hinge_axis_a = {Vec3f::zero(), Vec3f::zero()};
            am.closure_hinge_axis_b = {Vec3f::zero(), Vec3f::zero()};
            am.closure_armature = {0.0f, 0.0f};
            am.closure_damping = {0.0f, 0.0f};
            am.closure_fracture = {std::numeric_limits<float>::infinity(), 1.0e30f};
            am.closure_fracture_linear = {0, 0};
            am.closure_starts_released = {0, 1};
            am.closure_world_start = {0, 2};

            RefSolver asolver(am);
            CHECK(asolver.is_valid());
            CHECK(asolver.set_body_mass_properties(0, 0, nullptr, nullptr, &I_tilt) == Status::Unsupported);
            CHECK(asolver.set_grasp(1, -1, 1, Vec3f(0.5f, 0.0f, 1.0f), Vec3f::zero(), Quatf::identity())
                  == Status::Ok);
            CHECK(asolver.set_body_mass_properties(0, 0, nullptr, nullptr, &I_tilt) == Status::Unsupported);
            CHECK(asolver.set_body_mass_properties(0, 1, nullptr, nullptr, &I_tilt) == Status::Unsupported);
        }
    }
}

// ── Test 6: Heterogeneous multi-world CSR, per-world gravity, masked reset ─

void test_heterogeneous_multiworld_csr() {
    std::printf("Running test_heterogeneous_multiworld_csr...\n");
    const float dt = 1.0f / 120.0f;

    // World 0: 3-link revolute chain (art 0, bodies 0..2, joints 0..2, coords 0..2, dofs 0..2)
    //          Link 2 is a sphere touching ground z=0 so world 0 builds contact warm-start too!
    // World 1: 2 free spheres on ground (arts 1..2, bodies 3..4, joints 3..4, coords 3..16, dofs 3..14)
    ModelData m;
    m.world_count = 2;
    m.articulation_count = 3;
    m.body_count = 5;
    m.joint_count = 5;
    m.coord_count = 3 + 14;
    m.dof_count = 3 + 12;
    m.is_uniform_world_layout = false;
    m.ground_enabled = true;
    m.ground_friction = 0.8f;

    m.world_art_start = {0, 1, 3};
    m.world_body_start = {0, 3, 5};
    m.world_joint_start = {0, 3, 5};
    m.world_coord_start = {0, 3, 17};
    m.world_dof_start = {0, 3, 15};

    m.art_joint_start = {0, 3, 4, 5};
    m.art_dof_start = {0, 3, 9, 15};
    m.art_world = {0, 1, 1};
    m.art_dof_count = {3, 6, 6};
    m.art_root_is_free = {0, 1, 1};

    m.joint_type = {
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Free),
        static_cast<int32_t>(JointType::Free),
    };
    m.joint_parent = {-1, 0, 1, -1, -1};
    m.joint_child = {0, 1, 2, 3, 4};
    m.joint_ancestor = {-1, 0, 1, -1, -1};
    m.joint_art = {0, 0, 0, 1, 2};
    m.joint_q_start = {0, 1, 2, 3, 10, 17};
    m.joint_qd_start = {0, 1, 2, 3, 9, 15};

    // Place 3-link chain so body 2 sphere (r=0.25) rests firmly on ground z=0 under gravity:
    // j0 at z=1.85, j1 at -1.0, j2 at -1.0 -> 2.0m chain + 0.25m radius must rest on z=0.
    m.joint_xp = {
        Transformf(Vec3f(0.0f, 0.0f, 1.85f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -1.0f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -1.0f), Quatf::identity()),
        Transformf::identity(),
        Transformf::identity(),
    };
    m.joint_xc.assign(5, Transformf::identity());
    m.joint_axis = {Vec3f::unit(1), Vec3f::unit(1), Vec3f::unit(1), Vec3f::unit(0), Vec3f::unit(0)};
    m.joint_dof_axis.assign(15, Vec3f::unit(1));
    m.passive_damping.assign(15, 0.0f);
    m.passive_damping[0] = 2.0f;
    m.passive_damping[1] = 2.0f;
    m.passive_damping[2] = 2.0f;

    m.body_mass = {1.0f, 1.0f, 2.0f, 1.5f, 3.0f};
    m.body_inertia.assign(5, Vec3f(0.1f, 0.1f, 0.1f));
    m.body_com = {Vec3f::zero(), Vec3f::zero(), Vec3f::zero(), Vec3f::zero(), Vec3f::zero()};
    m.body_shape = {
        ShapeDesc{ShapeType::None, Vec3f::zero()},
        ShapeDesc{ShapeType::None, Vec3f::zero()},
        ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)},
        ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)},
        ShapeDesc{ShapeType::Sphere, Vec3f(0.25f, 0.0f, 0.0f)},
    };
    m.body_friction.assign(5, 0.8f);
    m.body_restitution.assign(5, 0.0f);
    m.body_world = {0, 0, 0, 1, 1};

    m.initial_q.assign(17, 0.0f);
    // World 0 chain tilted slightly so it pushes into ground
    m.initial_q[0] = 0.2f;
    m.initial_q[1] = -0.2f;
    m.initial_q[2] = 0.0f;
    // World 1 sphere 3 at (-1, 0, 0.25)
    m.initial_q[3 + 0] = -1.0f; m.initial_q[3 + 2] = 0.25f; m.initial_q[3 + 6] = 1.0f;
    // World 1 sphere 4 at (+1, 0, 0.25)
    m.initial_q[10 + 0] = 1.0f; m.initial_q[10 + 2] = 0.25f; m.initial_q[10 + 6] = 1.0f;

    m.initial_qd.assign(15, 0.0f);
    m.initial_target_pos.assign(15, 0.0f);
    m.initial_target_vel.assign(15, 0.0f);

    Options opt;
    opt.iterations = 24;
    opt.contact_warmstart = true;
    opt.observables = kObserveContactForce;

    RefSolver solver(m, opt);
    CHECK(solver.is_valid());

    // Set distinct per-world gravities: Earth in world 0, Moon (-2.0 m/s^2) in world 1
    const Vec3f gravs[2] = {Vec3f(0.0f, 0.0f, -9.81f), Vec3f(0.0f, 0.0f, -2.0f)};
    CHECK(solver.set_world_gravity(gravs, 2) == Status::Ok);

    OwnedState st(solver.model());
    StateView sv = st.view();
    for (int step = 0; step < 80; ++step) {
        CHECK(solver.step(sv, dt) == Status::Ok);
    }

    // Check world 1 resting sphere contact forces reflect per-world gravity (-2.0 m/s^2)
    float f_b3 = 0.0f, f_b4 = 0.0f;
    for (const auto& cf : solver.contact_forces()) {
        if (cf.world == 1 && cf.body_a == 3) f_b3 += cf.wrench.force.z;
        if (cf.world == 1 && cf.body_a == 4) f_b4 += cf.wrench.force.z;
    }
    CHECK_NEAR(f_b3, 1.5f * 2.0f, 0.15f);
    CHECK_NEAR(f_b4, 3.0f * 2.0f, 0.25f);

    // Verify both worlds have non-zero warm_lambda before masked reset
    auto world_warm_sum = [&](int32_t w) -> float {
        const int32_t p0 = solver.workspace().pair_world_start[static_cast<size_t>(w)];
        const int32_t p1 = solver.workspace().pair_world_start[static_cast<size_t>(w + 1)];
        float sum = 0.0f;
        for (int32_t p = p0; p < p1; ++p) {
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(WarmLayout::kRowsPerPair);
            for (int k = 0; k < WarmLayout::kRowsPerPair; ++k) {
                sum += std::fabs(solver.workspace().warm_lambda[base + static_cast<size_t>(k)]);
            }
        }
        return sum;
    };

    const float w0_warm_before = world_warm_sum(0);
    const float w1_warm_before = world_warm_sum(1);
    CHECK(w0_warm_before > 1e-4f);
    CHECK(w1_warm_before > 1e-4f);

    // Reset history ONLY for world 0 -> world 0 warm starts cleared, world 1 intact!
    const uint8_t mask[2] = {1u, 0u};
    CHECK(solver.reset_history_masked(mask, 2) == Status::Ok);
    CHECK_NEAR(world_warm_sum(0), 0.0f, 1e-7f);
    CHECK_NEAR(world_warm_sum(1), w1_warm_before, 1e-7f);
}

// ── Test 7: Bitwise replay via snapshot / restore and branch ───────────────

void test_snapshot_restore_and_branch() {
    std::printf("Running test_snapshot_restore_and_branch...\n");
    const float dt = 1.0f / 120.0f;

    // 2 uniform worlds, each with 2 free boxes resting on ground + a closure connecting them
    std::vector<FreeBodySpec> specs;
    for (int32_t w = 0; w < 2; ++w) {
        FreeBodySpec b0;
        b0.world = w;
        b0.mass = 1.5f;
        b0.inertia = Vec3f(0.1f, 0.1f, 0.1f);
        b0.shape = ShapeDesc{ShapeType::Box, Vec3f(0.2f, 0.2f, 0.2f)};
        b0.init_pos = Vec3f(-0.4f, 0.0f, 0.28f + 0.03f * static_cast<float>(w));
        b0.init_vel = Vec3f(0.5f, 0.1f, 0.0f);
        specs.push_back(b0);

        FreeBodySpec b1;
        b1.world = w;
        b1.mass = 2.0f;
        b1.inertia = Vec3f(0.15f, 0.15f, 0.15f);
        b1.shape = ShapeDesc{ShapeType::Box, Vec3f(0.2f, 0.2f, 0.2f)};
        b1.init_pos = Vec3f(0.4f, 0.0f, 0.30f);
        b1.init_vel = Vec3f(-0.2f, 0.0f, 0.0f);
        specs.push_back(b1);
    }

    ModelData m = build_free_bodies_model(specs, 2, true, 0.7f);
    // Add one closure per world connecting the two boxes (world 0: 0-1, world 1: 2-3)
    m.closure_body_a = {0, 2};
    m.closure_body_b = {1, 3};
    m.closure_r_a = {Vec3f(0.4f, 0.0f, 0.0f), Vec3f(0.4f, 0.0f, 0.0f)};
    m.closure_r_b = {Vec3f(-0.4f, 0.0f, 0.0f), Vec3f(-0.4f, 0.0f, 0.0f)};
    m.closure_rest_rot = {Quatf::identity(), Quatf::identity()};
    m.closure_lock_rot = {0, 0};
    m.closure_enabled = {1, 1};
    m.closure_hinge_axis_a = {Vec3f::zero(), Vec3f::zero()};
    m.closure_hinge_axis_b = {Vec3f::zero(), Vec3f::zero()};
    m.closure_armature = {0.0f, 0.0f};
    m.closure_damping = {0.0f, 0.0f};
    m.closure_fracture = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    m.closure_fracture_linear = {0, 0};
    m.closure_starts_released = {0, 0};
    m.closure_world_start = {0, 1, 2};

    Options opt;
    opt.iterations = 18;
    opt.contact_warmstart = true;
    opt.closure_warmstart = true;
    opt.mass_matrix_interval = 3;

    RefSolver solver(m, opt);
    CHECK(solver.is_valid());
    OwnedState st(solver.model());
    StateView sv = st.view();

    // Advance 15 steps to populate contacts, friction patches, and closure/contact warm starts
    for (int i = 0; i < 15; ++i) CHECK(solver.step(sv, dt) == Status::Ok);

    // Snapshot all worlds
    const WorldSnapshot snap = solver.snapshot(sv, nullptr, 0);

    // Run 25 reference steps
    for (int i = 0; i < 25; ++i) CHECK(solver.step(sv, dt) == Status::Ok);
    const std::vector<float> ref_q = st.q;
    const std::vector<float> ref_qd = st.qd;
    const std::vector<float> ref_warm = solver.workspace().warm_lambda;
    const double ref_time = st.time;

    // Scramble state and advance 7 extra steps
    st.q[0] += 0.5f;
    st.qd[0] -= 2.0f;
    for (int i = 0; i < 7; ++i) CHECK(solver.step(sv, dt) == Status::Ok);

    // Restore snapshot and replay 25 steps -> BITWISE identical!
    CHECK(solver.restore(snap, sv, nullptr, 0) == Status::Ok);
    for (int i = 0; i < 25; ++i) CHECK(solver.step(sv, dt) == Status::Ok);

    CHECK(st.time == ref_time);
    bool q_exact = (st.q.size() == ref_q.size());
    for (size_t i = 0; q_exact && i < st.q.size(); ++i) {
        if (float_bits(st.q[i]) != float_bits(ref_q[i])) q_exact = false;
    }
    bool qd_exact = (st.qd.size() == ref_qd.size());
    for (size_t i = 0; qd_exact && i < st.qd.size(); ++i) {
        if (float_bits(st.qd[i]) != float_bits(ref_qd[i])) qd_exact = false;
    }
    bool warm_exact = (solver.workspace().warm_lambda.size() == ref_warm.size());
    for (size_t i = 0; warm_exact && i < ref_warm.size(); ++i) {
        if (float_bits(solver.workspace().warm_lambda[i]) != float_bits(ref_warm[i])) warm_exact = false;
    }
    CHECK(q_exact);
    CHECK(qd_exact);
    CHECK(warm_exact);

    // Branch world 0 into world 1 -> after stepping 20 more steps, world 0 and world 1 match BITWISE!
    const int32_t target_w = 1;
    CHECK(solver.branch(sv, 0, &target_w, 1) == Status::Ok);
    for (int i = 0; i < 20; ++i) CHECK(solver.step(sv, dt) == Status::Ok);

    bool branch_q_exact = true;
    for (int32_t i = 0; i < 14; ++i) {
        if (float_bits(st.q[static_cast<size_t>(i)]) != float_bits(st.q[static_cast<size_t>(14 + i)])) {
            branch_q_exact = false;
        }
    }
    bool branch_qd_exact = true;
    for (int32_t i = 0; i < 12; ++i) {
        if (float_bits(st.qd[static_cast<size_t>(i)]) != float_bits(st.qd[static_cast<size_t>(12 + i)])) {
            branch_qd_exact = false;
        }
    }
    CHECK(branch_q_exact);
    CHECK(branch_qd_exact);

    // Regression: restore / branch after masked reset with mass_matrix_interval > 1 must REPLACE
    // each restored world's pending mass refresh flag from the snapshot & compatibility checks
    // while preserving flags for unrelated worlds.
    {
        auto build_multiworld_pendulum = [](int32_t worlds) {
            constexpr int32_t links = 3;
            ModelData pm;
            pm.world_count = worlds;
            pm.articulation_count = worlds;
            pm.body_count = worlds * links;
            pm.joint_count = worlds * links;
            pm.coord_count = worlds * links;
            pm.dof_count = worlds * links;
            pm.ground_enabled = false;
            pm.world_art_start.resize(static_cast<size_t>(worlds + 1));
            pm.world_body_start.resize(static_cast<size_t>(worlds + 1));
            pm.world_joint_start.resize(static_cast<size_t>(worlds + 1));
            pm.world_coord_start.resize(static_cast<size_t>(worlds + 1));
            pm.world_dof_start.resize(static_cast<size_t>(worlds + 1));
            pm.closure_world_start.assign(static_cast<size_t>(worlds + 1), 0);
            pm.art_joint_start.resize(static_cast<size_t>(worlds + 1));
            pm.art_dof_start.resize(static_cast<size_t>(worlds + 1));
            pm.joint_q_start.resize(static_cast<size_t>(worlds * links + 1));
            pm.joint_qd_start.resize(static_cast<size_t>(worlds * links + 1));
            for (int32_t w = 0; w <= worlds; ++w) {
                pm.world_art_start[static_cast<size_t>(w)] = w;
                pm.world_body_start[static_cast<size_t>(w)] = w * links;
                pm.world_joint_start[static_cast<size_t>(w)] = w * links;
                pm.world_coord_start[static_cast<size_t>(w)] = w * links;
                pm.world_dof_start[static_cast<size_t>(w)] = w * links;
                pm.art_joint_start[static_cast<size_t>(w)] = w * links;
                pm.art_dof_start[static_cast<size_t>(w)] = w * links;
            }
            for (int32_t j = 0; j <= worlds * links; ++j) {
                pm.joint_q_start[static_cast<size_t>(j)] = j;
                pm.joint_qd_start[static_cast<size_t>(j)] = j;
            }
            for (int32_t w = 0; w < worlds; ++w) {
                pm.art_world.push_back(w);
                pm.art_dof_count.push_back(links);
                pm.art_root_is_free.push_back(0);
                for (int32_t l = 0; l < links; ++l) {
                    const int32_t g = w * links + l;
                    pm.joint_type.push_back(static_cast<int32_t>(JointType::Revolute));
                    pm.joint_parent.push_back(l == 0 ? -1 : g - 1);
                    pm.joint_child.push_back(g);
                    pm.joint_ancestor.push_back(l == 0 ? -1 : g - 1);
                    pm.joint_art.push_back(w);
                    pm.joint_xp.push_back(Transformf(Vec3f(l == 0 ? 0.0f : 0.5f, 0.0f, l == 0 ? 2.0f : 0.0f), Quatf::identity()));
                    pm.joint_xc.push_back(Transformf::identity());
                    pm.joint_axis.push_back(Vec3f::unit(1));
                    pm.joint_dof_axis.push_back(Vec3f::unit(1));
                    pm.body_mass.push_back(1.0f);
                    pm.body_inertia.push_back(Vec3f(0.02f, 0.02f, 0.02f));
                    pm.body_com.push_back(Vec3f(0.25f, 0.0f, 0.0f));
                    pm.body_shape.push_back(ShapeDesc{ShapeType::None, Vec3f::zero()});
                    pm.body_friction.push_back(0.5f);
                    pm.body_restitution.push_back(0.0f);
                    pm.body_world.push_back(w);
                    pm.initial_q.push_back(0.0f);
                    pm.initial_qd.push_back(0.0f);
                    pm.initial_target_pos.push_back(0.0f);
                    pm.initial_target_vel.push_back(0.0f);
                }
            }
            return pm;
        };

        const float pdt = 1.0f / 60.0f;
        Options popt;
        popt.mass_matrix_interval = 8;

        // Sequence 1: step(5) -> masked reset world 1 -> branch(0, [1]) -> step(1)
        {
            ModelData pm = build_multiworld_pendulum(2);
            RefSolver psolver(pm, popt);
            CHECK(psolver.is_valid());
            OwnedState pst(psolver.model());
            StateView psv = pst.view();
            for (int i = 0; i < 5; ++i) CHECK(psolver.step(psv, pdt) == Status::Ok);
            const uint8_t mask1[2] = {0u, 1u};
            CHECK(psolver.reset_history_masked(mask1, 2) == Status::Ok);
            CHECK(psolver.workspace().pending_mass_world[0] == 0u);
            CHECK(psolver.workspace().pending_mass_world[1] == 1u);
            const int32_t t1 = 1;
            CHECK(psolver.branch(psv, 0, &t1, 1) == Status::Ok);
            CHECK(psolver.workspace().pending_mass_world[0] == 0u);
            CHECK(psolver.workspace().pending_mass_world[1] == 0u);
            CHECK(psolver.step(psv, pdt) == Status::Ok);
            for (int32_t d = 0; d < 3; ++d) {
                CHECK(float_bits(pst.q[static_cast<size_t>(d)]) == float_bits(pst.q[static_cast<size_t>(3 + d)]));
                CHECK(float_bits(pst.qd[static_cast<size_t>(d)]) == float_bits(pst.qd[static_cast<size_t>(3 + d)]));
            }
        }

        // Sequence 2: step(5) -> full snapshot -> masked reset world 1 -> restore full snapshot -> step(1)
        {
            ModelData pm = build_multiworld_pendulum(2);
            RefSolver ref_solver(pm, popt);
            RefSolver test_solver(pm, popt);
            OwnedState ref_st(ref_solver.model());
            OwnedState test_st(test_solver.model());
            StateView ref_sv = ref_st.view();
            StateView test_sv = test_st.view();
            for (int i = 0; i < 5; ++i) {
                CHECK(ref_solver.step(ref_sv, pdt) == Status::Ok);
                CHECK(test_solver.step(test_sv, pdt) == Status::Ok);
            }
            const WorldSnapshot full_snap = test_solver.snapshot(test_sv, nullptr, 0);
            const uint8_t mask1[2] = {0u, 1u};
            CHECK(test_solver.reset_history_masked(mask1, 2) == Status::Ok);
            CHECK(test_solver.workspace().pending_mass_world[1] == 1u);
            CHECK(test_solver.restore(full_snap, test_sv, nullptr, 0) == Status::Ok);
            CHECK(test_solver.workspace().pending_mass_world[0] == 0u);
            CHECK(test_solver.workspace().pending_mass_world[1] == 0u);
            CHECK(ref_solver.step(ref_sv, pdt) == Status::Ok);
            CHECK(test_solver.step(test_sv, pdt) == Status::Ok);
            for (size_t i = 0; i < ref_st.q.size(); ++i) {
                CHECK(float_bits(test_st.q[i]) == float_bits(ref_st.q[i]));
                CHECK(float_bits(test_st.qd[i]) == float_bits(ref_st.qd[i]));
            }
        }

        // Sequence 3: 3 worlds: step(5) -> reset worlds 1 & 2 -> branch(0, [1]) preserves world 2's pending flag
        {
            ModelData pm = build_multiworld_pendulum(3);
            RefSolver psolver(pm, popt);
            OwnedState pst(psolver.model());
            StateView psv = pst.view();
            for (int i = 0; i < 5; ++i) CHECK(psolver.step(psv, pdt) == Status::Ok);
            const uint8_t mask12[3] = {0u, 1u, 1u};
            CHECK(psolver.reset_history_masked(mask12, 3) == Status::Ok);
            CHECK(psolver.workspace().pending_mass_world[0] == 0u);
            CHECK(psolver.workspace().pending_mass_world[1] == 1u);
            CHECK(psolver.workspace().pending_mass_world[2] == 1u);
            const int32_t t1 = 1;
            CHECK(psolver.branch(psv, 0, &t1, 1) == Status::Ok);
            CHECK(psolver.workspace().pending_mass_world[0] == 0u);
            CHECK(psolver.workspace().pending_mass_world[1] == 0u);
            CHECK(psolver.workspace().pending_mass_world[2] == 1u);
            CHECK(psolver.step(psv, pdt) == Status::Ok);
            bool w2_differs = false;
            for (int32_t d = 0; d < 3; ++d) {
                CHECK(float_bits(pst.q[static_cast<size_t>(d)]) == float_bits(pst.q[static_cast<size_t>(3 + d)]));
                CHECK(float_bits(pst.qd[static_cast<size_t>(d)]) == float_bits(pst.qd[static_cast<size_t>(3 + d)]));
                if (std::fabs(pst.qd[static_cast<size_t>(6 + d)] - pst.qd[static_cast<size_t>(d)]) > 1e-4f) {
                    w2_differs = true;
                }
            }
            CHECK(w2_differs);
        }
    }
}

// ── Test 8: debug_snapshot and apply_point_spring ──────────────────────────

void test_debug_snapshot_and_point_spring() {
    std::printf("Running test_debug_snapshot_and_point_spring...\n");
    const float dt = 1.0f / 120.0f;

    // 8a. debug_snapshot dense Jacobian, response, diagonal, RHS, impulses
    {
        FreeBodySpec bx;
        bx.mass = 2.0f;
        bx.inertia = Vec3f(0.15f, 0.15f, 0.15f);
        bx.shape = ShapeDesc{ShapeType::Box, Vec3f(0.2f, 0.2f, 0.2f)};
        bx.init_pos = Vec3f(0.0f, 0.0f, 0.2f);
        bx.init_vel = Vec3f(0.3f, 0.0f, 0.0f);

        ModelData m = build_free_bodies_model({bx}, 1, true, 0.8f);
        Options opt;
        opt.iterations = 24;
        opt.cfm = 1e-6f;
        RefSolver solver(m, opt);
        OwnedState st(solver.model());
        StateView sv = st.view();

        for (int i = 0; i < 20; ++i) CHECK(solver.step(sv, dt) == Status::Ok);

        const DebugSnapshot ds = solver.debug_snapshot(sv, 0);
        CHECK(ds.row_count > 0);
        CHECK(ds.dof_count == 6);
        CHECK(ds.jacobian.size() == static_cast<size_t>(ds.row_count * ds.dof_count));
        CHECK(ds.response.size() == static_cast<size_t>(ds.row_count * ds.dof_count));
        CHECK(ds.diagonal.size() == static_cast<size_t>(ds.row_count));
        CHECK(ds.position_rhs.size() == static_cast<size_t>(ds.row_count));
        CHECK(ds.velocity_rhs.size() == static_cast<size_t>(ds.row_count));
        CHECK(ds.position_impulses.size() == static_cast<size_t>(ds.row_count));
        CHECK(ds.constraint_velocities.size() == 6u);
        CHECK(ds.final_velocities.size() == 6u);

        int contact_rows = 0;
        float total_normal_impulse = 0.0f;
        for (int32_t r = 0; r < ds.row_count; ++r) {
            const size_t ri = static_cast<size_t>(r);
            // Verify diagonal[r] ~= dot(J_r, Y_r) + cfm
            float jy = 0.0f;
            for (int32_t d = 0; d < ds.dof_count; ++d) {
                jy += ds.jacobian[static_cast<size_t>(r * ds.dof_count + d)] *
                      ds.response[static_cast<size_t>(r * ds.dof_count + d)];
            }
            CHECK(ds.diagonal[ri] > 0.0f);
            CHECK_NEAR(ds.diagonal[ri], jy + opt.cfm, 1e-3f);
            if (ds.row_types[ri] == static_cast<int32_t>(RowType::Contact)) {
                ++contact_rows;
                CHECK(ds.position_impulses[ri] >= 0.0f);
                total_normal_impulse += ds.position_impulses[ri];
            }
        }
        CHECK(contact_rows >= 4);
        CHECK_NEAR(total_normal_impulse / dt, 2.0f * 9.81f, 0.5f);
        for (int d = 0; d < 6; ++d) {
            CHECK_NEAR(ds.final_velocities[static_cast<size_t>(d)], st.qd[static_cast<size_t>(d)], 1e-6f);
        }
    }

    // 8b. apply_point_spring matches analytical J^T * F and pulls end-effector toward target
    {
        const float masses[3] = {1.0f, 1.0f, 1.0f};
        ModelData m = build_hanging_3link_chain(masses, false, false);
        m.gravity = Vec3f::zero();  // Zero gravity for clean analytical check & convergence
        for (int i = 0; i < 3; ++i) m.passive_damping.push_back(0.5f);

        RefSolver solver(m);
        OwnedState st(solver.model());
        st.q = {0.0f, 0.0f, 0.0f};
        st.qd = {0.0f, 0.0f, 0.0f};
        StateView sv = st.view();

        // At q = (0,0,0), joints are at z = 5, 4, 3; body 2 origin is at (0,0,3).
        // Anchor local (0,0,-1) on body 2 is at world (0,0,2).
        // Pull horizontally along +X to target (1, 0, 2) with stiffness = 10 -> F = (10, 0, 0).
        // Lever arms from joints 0,1,2 to anchor (0,0,2) are (0,0,-3), (0,0,-2), (0,0,-1).
        // Revolute axes are +Y = (0,1,0).
        // cross(axis, r) = cross((0,1,0), (0,0,-L)) = (-L, 0, 0).
        // tau_i = dot((-L_i, 0, 0), (10, 0, 0)) = -10 * L_i -> (-30, -20, -10).
        const Vec3f local_anchor(0.0f, 0.0f, -1.0f);
        const Vec3f world_target(1.0f, 0.0f, 2.0f);
        std::fill(st.applied_tau.begin(), st.applied_tau.end(), 0.0f);
        solver.apply_point_spring(2, local_anchor, world_target, 10.0f, 2.0f, sv, st.applied_tau.data());
        CHECK_NEAR(st.applied_tau[0], -30.0f, 1e-3f);
        CHECK_NEAR(st.applied_tau[1], -20.0f, 1e-3f);
        CHECK_NEAR(st.applied_tau[2], -10.0f, 1e-3f);

        // Step with spring active -> anchor moves substantially closer to target!
        const Vec3f start_pt = solver.workspace().body_q[2].point(local_anchor);
        const float dist_before = length(world_target - start_pt);
        for (int i = 0; i < 120; ++i) {
            std::fill(st.applied_tau.begin(), st.applied_tau.end(), 0.0f);
            solver.apply_point_spring(2, local_anchor, world_target, 30.0f, 6.0f, sv, st.applied_tau.data());
            CHECK(solver.step(sv, dt) == Status::Ok);
        }
        const auto states = solver.world_body_states(sv);
        const Vec3f end_pt = states[2].pose.point(local_anchor);
        const float dist_after = length(world_target - end_pt);
        CHECK(dist_after < 0.25f * dist_before);
    }
}

// ── Test 9: strict_validation = true vs false (deferred to step()) ─────────

void test_strict_vs_deferred_validation() {
    std::printf("Running test_strict_vs_deferred_validation...\n");
    const float dt = 1.0f / 120.0f;

    FreeBodySpec sp;
    sp.mass = 1.5f;
    sp.shape = ShapeDesc{ShapeType::Sphere, Vec3f(0.2f, 0.0f, 0.0f)};
    sp.init_pos = Vec3f(0.0f, 0.0f, 0.5f);
    ModelData m = build_free_bodies_model({sp}, 1, true, 0.8f);

    // Invalid option: mass_matrix_interval = 0 (must be >= 1)
    Options bad_opt;
    bad_opt.mass_matrix_interval = 0;

    // 1. strict_validation = true (default) rejects immediately at constructor
    {
        RefSolver strict_solver(m, bad_opt, Capacity{},
                                ContactStorageMode::Compatible,
                                ContactResponse::Immediate,
                                static_cast<SpecializationRegistry*>(nullptr),
                                /*strict_validation=*/true);
        CHECK(!strict_solver.is_valid());
        CHECK(strict_solver.init_status() == Status::InvalidArgument);
        CHECK(!strict_solver.init_error().empty());
    }

    // 2. strict_validation = false accepts construction, defers option validation to step()
    {
        Registry shared_reg{};
        RefSolver deferred_solver(m, bad_opt, Capacity{},
                                  ContactStorageMode::Compatible,
                                  ContactResponse::Immediate,
                                  &shared_reg,
                                  /*strict_validation=*/false);
        CHECK(deferred_solver.is_valid());
        CHECK(deferred_solver.init_status() == Status::Ok);
        CHECK(deferred_solver.init_error().empty());

        OwnedState st(deferred_solver.model());
        StateView sv = st.view();
        std::string err;
        CHECK(deferred_solver.step(sv, dt, true, &err) == Status::InvalidArgument);
        CHECK(!err.empty());

        // Fixing options allows subsequent step() to succeed cleanly!
        Options good_opt;
        good_opt.mass_matrix_interval = 1;
        deferred_solver.set_options(good_opt);
        err.clear();
        CHECK(deferred_solver.step(sv, dt, true, &err) == Status::Ok);
    }

    // 3. Unsupported option combination (nesterov + propagation) also respects strict_validation
    {
        Options unsup_opt;
        unsup_opt.nesterov_momentum = true;

        RefSolver strict_unsup(m, unsup_opt, Capacity{},
                               ContactStorageMode::Compatible,
                               ContactResponse::Propagation,
                               nullptr,
                               /*strict_validation=*/true);
        CHECK(!strict_unsup.is_valid());
        CHECK(strict_unsup.init_status() == Status::Unsupported);

        RefSolver deferred_unsup(m, unsup_opt, Capacity{},
                                 ContactStorageMode::Compatible,
                                 ContactResponse::Propagation,
                                 nullptr,
                                 /*strict_validation=*/false);
        CHECK(deferred_unsup.is_valid());
        OwnedState st(deferred_unsup.model());
        StateView sv = st.view();
        std::string err;
        CHECK(deferred_unsup.step(sv, dt, true, &err) == Status::Unsupported);
        CHECK(!err.empty());
    }
}

// ── Test 10: PR Review Regressions (P0.2, P0.4, P1.1, P1.5, P1.6, P1.7) ────

void fused_writes_only_v_hat(
    const ModelData& m, const Options& opt, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* /*user_ctx*/
) {
    stages::dispatch_fk_art(m, s.q, art, ws, nullptr);
    stages::dispatch_inverse_dynamics_art(m, s, dt, art, ws, nullptr);
    stages::dispatch_compute_tau_art(m, opt, s, dt, art, ws, nullptr);
    stages::dispatch_mass_matrix_art(m, art, ws, nullptr);
    stages::dispatch_factorize_art(m, opt, art, ws, nullptr);
    predictor_art<float>(m, art, ws.L_ptr(art), ws.body_q.data(),
                         ws.qd_work.data(), ws.tau.data(), ws.v_hat.data(), dt);
    // Intentionally does NOT write ws.v_out or ws.v_snap!
}

void fused_writes_all_outputs(
    const ModelData& m, const Options& opt, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* /*user_ctx*/
) {
    fused_writes_only_v_hat(m, opt, s, dt, art, ws, nullptr);
    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];
    for (int32_t d = 0; d < nd; ++d) {
        const size_t idx = static_cast<size_t>(d0 + d);
        ws.v_out[idx] = ws.v_hat[idx];
        ws.v_snap[idx] = ws.v_hat[idx];
    }
}

void buggy_fk_art_kernel(
    const ModelData& m, const float* q, int32_t art, Workspace& ws, void* /*user_ctx*/
) {
    stages::dispatch_fk_art(m, q, art, ws, nullptr);
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t b = m.joint_child[static_cast<size_t>(j0)];
    ws.body_q[static_cast<size_t>(b)].pos.x += 0.25f;  // Deliberate mismatch!
}

void test_review_regressions_p0_and_p1() {
    std::printf("Running test_review_regressions_p0_and_p1...\n");
    const float dt = 1.0f / 120.0f;

    // 1. P0.2: Heterogeneous world set_body_mass_properties local indexing & dynamics options hash
    {
        FreeBodySpec s0{}; s0.world = 0; s0.mass = 1.0f; s0.init_pos = Vec3f(0.0f, 0.0f, 1.0f);
        FreeBodySpec s1{}; s1.world = 1; s1.mass = 2.0f; s1.init_pos = Vec3f(0.0f, 0.0f, 1.0f);
        FreeBodySpec s2{}; s2.world = 1; s2.mass = 3.0f; s2.init_pos = Vec3f(1.0f, 0.0f, 1.0f);
        FreeBodySpec s3{}; s3.world = 1; s3.mass = 4.0f; s3.init_pos = Vec3f(2.0f, 0.0f, 1.0f);
        ModelData m = build_free_bodies_model({s0, s1, s2, s3}, 2, false, 0.8f);
        RefSolver solver(m, Options{});
        CHECK(solver.is_valid());

        // World 1 spans global bodies [1, 4): local body 1 MUST target global body 2 (NOT global body 1!)
        const float m_new = 9.0f;
        CHECK(solver.set_body_mass_properties(1, 1, &m_new, nullptr, nullptr) == Status::Ok);
        CHECK_NEAR(solver.model().body_mass[1], 2.0f, 1e-6);
        CHECK_NEAR(solver.model().body_mass[2], 9.0f, 1e-6);
        CHECK_NEAR(solver.model().body_mass[3], 4.0f, 1e-6);
        // Local body 3 is OOB for world 1 (only 3 bodies in world 1)
        CHECK(solver.set_body_mass_properties(1, 3, &m_new, nullptr, nullptr) == Status::InvalidArgument);
        CHECK(solver.set_body_mass_properties(1, -1, &m_new, nullptr, nullptr) == Status::InvalidArgument);

        // Dynamics options hash sensitivity
        Options o0;
        const uint64_t h0 = o0.compute_dynamics_options_hash();
        Options o1 = o0; o1.fuse_joint_velocity_limits = !o0.fuse_joint_velocity_limits;
        CHECK(o1.compute_dynamics_options_hash() != h0);
        Options o2 = o0; o2.velocity_limit_activation_fraction = std::numeric_limits<float>::infinity();
        CHECK(o2.compute_dynamics_options_hash() != h0);
        Options o3 = o0; o3.closure_direct_solve = !o0.closure_direct_solve;
        CHECK(o3.compute_dynamics_options_hash() != h0);
    }

    // 2. P0.4: Up-front CSR / capacity / options validation, set_options invalidation, non-identity joint_child
    {
        FreeBodySpec s0{}; s0.mass = 1.0f; s0.init_pos = Vec3f(0.0f, 0.0f, 1.0f);
        ModelData base = build_free_bodies_model({s0}, 1, true, 0.8f);

        // Negative capacities rejected before allocation
        Capacity bad_cap;
        bad_cap.max_rows_per_world = -1;
        RefSolver s_cap(base, Options{}, bad_cap);
        CHECK(!s_cap.is_valid());
        CHECK(s_cap.init_status() == Status::InvalidArgument);

        // Corrupt CSR (non-monotonic joint_qd_start) rejected before allocation
        ModelData bad_csr = base;
        bad_csr.joint_qd_start = {0, -1};
        RefSolver s_csr(bad_csr, Options{});
        CHECK(!s_csr.is_valid());
        CHECK(s_csr.init_status() == Status::InvalidArgument);

        // OOB joint_child rejected before allocation
        ModelData bad_jc = base;
        bad_jc.joint_child[0] = 5;
        RefSolver s_jc(bad_jc, Options{});
        CHECK(!s_jc.is_valid());
        CHECK(s_jc.init_status() == Status::InvalidArgument);

        // Invalid options (omega <= 0, cfm < 0, beta = NaN, iterations < 0) rejected
        Options bad_opt;
        bad_opt.omega = 0.0f;
        RefSolver s_opt(base, bad_opt);
        CHECK(!s_opt.is_valid());
        CHECK(s_opt.init_status() == Status::InvalidArgument);

        // set_options rejects invalid without mutating & invalidates mass matrix on mass_matrix_relative_load change
        RefSolver good_solver(base, Options{});
        CHECK(good_solver.is_valid());
        OwnedState st(good_solver.model());
        auto sv = st.view();
        CHECK(good_solver.step(sv, dt) == Status::Ok);
        CHECK(good_solver.workspace().mass_factor_dt > 0.0f);

        Options invalid_opt = good_solver.options();
        invalid_opt.cfm = -0.1f;
        CHECK(good_solver.set_options(invalid_opt) == Status::InvalidArgument);
        CHECK(good_solver.options().cfm >= 0.0f);  // Unchanged!

        Options load_opt = good_solver.options();
        load_opt.mass_matrix_relative_load = 1.0e-4f;
        CHECK(good_solver.set_options(load_opt) == Status::Ok);
        CHECK(good_solver.workspace().mass_factor_dt < 0.0f);  // Mass matrix invalidated!

        // Non-identity joint_child permutation: joint 0 -> body 1, joint 1 -> body 0
        FreeBodySpec pa{}; pa.mass = 1.0f; pa.init_pos = Vec3f(-1.0f, 0.0f, 0.5f);
        FreeBodySpec pb{}; pb.mass = 2.0f; pb.init_pos = Vec3f(1.0f, 0.0f, 0.5f);
        ModelData perm = build_free_bodies_model({pa, pb}, 1, true, 0.8f);
        perm.joint_child = {1, 0};
        RefSolver perm_solver(perm, Options{});
        CHECK(perm_solver.is_valid());
        CHECK(perm_solver.model().joint_of_body(0) == 1);
        CHECK(perm_solver.model().joint_of_body(1) == 0);
        CHECK(perm_solver.model().art_of_body(0) == 1);
        CHECK(perm_solver.model().art_of_body(1) == 0);
        OwnedState pst(perm_solver.model());
        auto psv = pst.view();
        CHECK(perm_solver.step(psv, dt) == Status::Ok);
    }

    // 3. P1.1 & P1.5: Snapshot preserves H, validates StateView, drops global external pairs across worlds,
    //    and external contact stream rejects cross-world global shapes!
    {
        FreeBodySpec w0{}; w0.world = 0; w0.mass = 1.5f; w0.init_pos = Vec3f(0.0f, 0.0f, 0.25f);
        FreeBodySpec w1{}; w1.world = 1; w1.mass = 1.5f; w1.init_pos = Vec3f(0.0f, 0.0f, 0.25f);
        ModelData m = build_free_bodies_model({w0, w1}, 2, false, 0.8f);
        m.contact_body_of_shape = {0, 1, -1};  // shape 0 -> body 0 (w0), shape 1 -> body 1 (w1), shape 2 -> static
        m.contact_body_of_shape_is_global = true;

        Options opt;
        opt.contact_warmstart = true;
        RefSolver solver(m, opt, Capacity{}, ContactStorageMode::ExternalOnly, ContactResponse::Immediate);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        auto sv = st.view();

        // P1.5: Cross-world shape (world=1 referencing shape 0 owned by body 0 in world 0) rejected!
        ContactRecord bad_rec{};
        bad_rec.shape_a = 0;
        bad_rec.shape_b = 2;
        bad_rec.world_index = 1;
        bad_rec.normal[2] = 1.0f;
        bad_rec.friction = 0.5f;
        ContactMaterial bad_mat{0.0f, 0.5f};
        ContactStreamView bad_stream{&bad_rec, &bad_mat, 1, 1};
        CHECK(solver.step_with_contacts(sv, bad_stream, dt) == Status::InvalidArgument);

        // Valid external contact in world 0 populates external_pair_identity & H
        ContactRecord ok_rec{};
        ok_rec.shape_a = 0;
        ok_rec.shape_b = 2;
        ok_rec.world_index = 0;
        ok_rec.point_a[2] = 0.0f;
        ok_rec.point_b[2] = 0.05f;
        ok_rec.normal[2] = 1.0f;
        ok_rec.friction = 0.8f;
        ContactMaterial ok_mat{0.0f, 0.8f};
        ContactStreamView ok_stream{&ok_rec, &ok_mat, 1, 1};
        CHECK(solver.step_with_contacts(sv, ok_stream, dt) == Status::Ok);
        CHECK(!solver.workspace().external_pair_identity.empty());

        // Invalid StateView rejected by snapshot, restore, branch, world_body_states
        StateView bad_sv = sv;
        bad_sv.coord_count = 1;
        CHECK(solver.snapshot(bad_sv, nullptr, 0).world_ids.empty());
        CHECK(solver.world_body_states(bad_sv).empty());
        const WorldSnapshot good_snap = solver.snapshot(sv, nullptr, 0);
        CHECK(!good_snap.world_ids.empty());
        CHECK(good_snap.H.size() == 2u && !good_snap.H[0].empty());
        CHECK(solver.restore(good_snap, bad_sv, nullptr, 0) == Status::InvalidArgument);
        const int32_t t1 = 1;
        CHECK(solver.branch(bad_sv, 0, &t1, 1) == Status::InvalidArgument);

        // Corrupt H, restore -> H restored verbatim!
        const std::vector<float> H_saved = solver.workspace().H;
        std::fill(solver.workspace().H.begin(), solver.workspace().H.end(), -999.0f);
        CHECK(solver.restore(good_snap, sv, nullptr, 0) == Status::Ok);
        CHECK(solver.workspace().H == H_saved);

        // Branch world 0 -> world 1 with global shape map: world 1 must NOT receive world 0's global shape pair!
        CHECK(solver.branch(sv, 0, &t1, 1) == Status::Ok);
        for (const auto& kv : solver.workspace().external_pair_identity) {
            CHECK(kv.first.world != 1);
        }

        // P1.6: clear_contact_history_touching_bodies (triggered via set_body_active) clears external warm_contact_normals
        const int32_t ext_id = solver.workspace().external_pair_identity.begin()->second;
        const size_t nbase = static_cast<size_t>(ext_id) * static_cast<size_t>(WarmLayout::kContactsPerPair);
        solver.workspace().warm_contact_normals[nbase] = Vec3f(0.0f, 0.0f, 1.0f);
        CHECK(solver.set_body_active(0, false) == Status::Ok);
        CHECK_NEAR(length(solver.workspace().warm_contact_normals[nbase]), 0.0f, 1e-7);

        // P1.6: update_body_motion skips inactive articulations
        solver.workspace().body_v[0] = SpatialVecf(Vec3f(7.0f, 0.0f, 0.0f), Vec3f::zero());
        st.qd[0] = 1.0f;
        solver.update_body_motion(sv);
        CHECK_NEAR(solver.workspace().body_v[0].lin.x, 7.0f, 1e-6);  // Untouched while inactive!

        // P1.6: update_link_frames clears carried_valid and contact history on touched articulation
        CHECK(solver.set_body_active(0, true) == Status::Ok);
        solver.workspace().carried_valid.assign(2u, 1u);
        solver.workspace().warm_contact_normals[nbase] = Vec3f(0.0f, 1.0f, 0.0f);
        const int32_t b0 = 0;
        const Transformf new_xp(Vec3f(0.0f, 0.0f, 0.1f), Quatf::identity());
        CHECK(solver.update_link_frames(&b0, 1, &new_xp, nullptr) == Status::Ok);
        CHECK(solver.workspace().carried_valid[0] == 0u);
        CHECK(solver.workspace().carried_valid[1] == 1u);
        CHECK_NEAR(length(solver.workspace().warm_contact_normals[nbase]), 0.0f, 1e-7);
    }

    // 4. P1.7: all_active_fused v_out/v_snap copy, run_fused_articulations verifier check,
    //    and hybrid any_fused unhandled articulation verifier check!
    {
        FreeBodySpec s0{}; s0.mass = 1.0f; s0.init_pos = Vec3f(0.0f, 0.0f, 2.0f);
        FreeBodySpec s1{}; s1.mass = 2.0f; s1.init_pos = Vec3f(1.0f, 0.0f, 2.0f);
        ModelData m = build_free_bodies_model({s0, s1}, 1, false, 0.8f);
        m.finalize_integrated();

        // 4a. all_active_fused with verifier OFF copies v_hat -> v_out/v_snap even if kernel only wrote v_hat
        {
            SpecializationRegistry reg;
            ArticulationKernelSet ks{};
            ks.fused_prepare = &fused_writes_only_v_hat;
            ks.expected_morphology_hash = m.art_morphology_hash[0];
            ks.expected_options_hash = Options{}.compute_dynamics_options_hash();
            reg.register_articulation(0, ks);
            ks.expected_morphology_hash = m.art_morphology_hash[1];
            reg.register_articulation(1, ks);

            RefSolver solver(m, Options{}, Capacity{}, ContactStorageMode::Compatible,
                             ContactResponse::Immediate, &reg);
            OwnedState st(solver.model());
            auto sv = st.view();
            CHECK(solver.step(sv, dt) == Status::Ok);
            CHECK_NEAR(st.qd[2], -9.81f * dt, 1e-4);
            CHECK_NEAR(st.qd[8], -9.81f * dt, 1e-4);
        }

        // 4b. run_fused_articulations with verifier ON catches kernel that fails to update v_out/v_snap!
        {
            SpecializationRegistry reg;
            std::vector<VerificationReport> reports;
            reg.verifier.enabled = true;
            reg.verifier.abort_on_failure = true;
            reg.verifier.reports = &reports;

            ArticulationKernelSet ks{};
            ks.fused_prepare = &fused_writes_only_v_hat;
            ks.expected_morphology_hash = m.art_morphology_hash[0];
            ks.expected_options_hash = Options{}.compute_dynamics_options_hash();
            reg.register_articulation(0, ks);

            RefSolver solver(m, Options{}, Capacity{}, ContactStorageMode::Compatible,
                             ContactResponse::Immediate, &reg);
            OwnedState st(solver.model());
            auto sv = st.view();
            CHECK(solver.step(sv, dt) == Status::InternalError);
            CHECK(!reports.empty() && !reports.back().passed);
        }

        // 4c. Hybrid any_fused: art 0 uses valid fused_prepare, art 1 uses buggy fk -> verifier catches art 1!
        {
            SpecializationRegistry reg;
            std::vector<VerificationReport> reports;
            reg.verifier.enabled = true;
            reg.verifier.abort_on_failure = true;
            reg.verifier.reports = &reports;

            ArticulationKernelSet ks0{};
            ks0.fused_prepare = &fused_writes_all_outputs;
            ks0.expected_morphology_hash = m.art_morphology_hash[0];
            ks0.expected_options_hash = Options{}.compute_dynamics_options_hash();
            reg.register_articulation(0, ks0);

            ArticulationKernelSet ks1{};
            ks1.fk = &buggy_fk_art_kernel;
            ks1.expected_morphology_hash = m.art_morphology_hash[1];
            ks1.expected_options_hash = Options{}.compute_dynamics_options_hash();
            reg.register_articulation(1, ks1);

            RefSolver solver(m, Options{}, Capacity{}, ContactStorageMode::Compatible,
                             ContactResponse::Immediate, &reg);
            OwnedState st(solver.model());
            auto sv = st.view();
            CHECK(solver.step(sv, dt) == Status::InternalError);
            bool found_art1_fail = false;
            for (const auto& r : reports) {
                if (r.articulation == 1 && r.stage == StageId::ForwardKinematics && !r.passed) {
                    found_art1_fail = true;
                }
            }
            CHECK(found_art1_fail);
        }
    }
}

}  // namespace

int main() {
    test_contact_forces_and_indexing();
    test_body_parent_forces();
    test_runtime_activation();
    test_live_model_edits();
    test_runtime_grasp_slots();
    test_heterogeneous_multiworld_csr();
    test_snapshot_restore_and_branch();
    test_debug_snapshot_and_point_spring();
    test_strict_vs_deferred_validation();
    test_review_regressions_p0_and_p1();

    std::printf("test_observables_and_runtime: %d checks passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
