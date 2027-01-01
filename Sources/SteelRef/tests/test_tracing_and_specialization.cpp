// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/kinematics.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/runtime/c_handles.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/metal_codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"
#include "steel_ref_tools.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace steel_ref;

#ifndef STEEL_REF_TEST_CXX
#define STEEL_REF_TEST_CXX "c++"
#endif

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

std::string make_temp_test_path(const std::string& stem, const std::string& ext) {
    const std::string pid_suffix = std::to_string(static_cast<long long>(getpid()));
    return (std::filesystem::temp_directory_path() / (stem + "_" + pid_suffix + ext)).string();
}

int compile_shared_test_lib(const std::string& cpp_path, const std::string& lib_path) {
    std::string cmd = shell_quote(STEEL_REF_TEST_CXX) + " -std=c++20 ";
#if defined(STEEL_REF_TEST_SYSROOT)
    const std::string sysroot(STEEL_REF_TEST_SYSROOT);
    if (!sysroot.empty()) {
        cmd += "-isysroot " + shell_quote(sysroot) + " ";
    }
#endif
    cmd += "-O2 -shared -fPIC -Wall -Wextra -Wpedantic ";
    cmd += shell_quote(cpp_path) + " -o " + shell_quote(lib_path);
    return std::system(cmd.c_str());
}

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

// ── Scene Builders ─────────────────────────────────────────────────────────

/// Heterogeneous 3-world scene:
/// - World 0 (art 0): 4-link mixed robot (Revolute + Prismatic + Ball + D6[1 lin, 2 ang]), 9 coords, 8 DOFs
/// - World 1 (art 1): identical 4-link mixed robot (same morphology hash!), different initial pose/velocity
/// - World 2 (art 2): 3-link 6-DOF extensible cable (3 Cable joints), 21 coords, 18 DOFs
ModelData build_heterogeneous_3world_scene() {
    ModelData m;
    m.world_count = 3;
    m.articulation_count = 3;
    m.body_count = 4 + 4 + 3;     // 11 bodies
    m.joint_count = 4 + 4 + 3;    // 11 joints
    m.coord_count = 9 + 9 + 21;   // 39 coords
    m.dof_count = 8 + 8 + 18;     // 34 DOFs
    m.is_uniform_world_layout = false;
    m.ground_enabled = true;
    m.ground_friction = 0.7f;
    m.ground_restitution = 0.0f;

    m.world_art_start   = {0, 1, 2, 3};
    m.world_body_start  = {0, 4, 8, 11};
    m.world_joint_start = {0, 4, 8, 11};
    m.world_coord_start = {0, 9, 18, 39};
    m.world_dof_start   = {0, 8, 16, 34};

    m.art_joint_start  = {0, 4, 8, 11};
    m.art_dof_start    = {0, 8, 16, 34};
    m.art_world        = {0, 1, 2};
    m.art_dof_count    = {8, 8, 18};
    m.art_root_is_free = {0, 0, 0};

    m.joint_q_start  = {0, 1, 2, 6, 9,  10, 11, 15, 18,  25, 32, 39};
    m.joint_qd_start = {0, 1, 2, 5, 8,   9, 10, 13, 16,  22, 28, 34};

    const size_t nj = 11;
    const size_t nd = 34;
    const size_t nb = 11;

    m.joint_type.resize(nj);
    m.joint_parent.resize(nj);
    m.joint_child.resize(nj);
    m.joint_ancestor.resize(nj);
    m.joint_art.resize(nj);
    m.joint_xp.assign(nj, Transformf::identity());
    m.joint_xc.assign(nj, Transformf::identity());
    m.joint_axis.assign(nj, Vec3f::unit(1));
    m.joint_d6_linear_count.assign(nj, 0);
    m.joint_rest_q.assign(nj, Quatf::identity());
    m.joint_dahl_eps_max.assign(nj, 0.0f);
    m.joint_dahl_tau.assign(nj, 0.0f);

    m.joint_dof_axis.assign(nd, Vec3f::unit(0));
    m.armature.assign(nd, 0.08f);
    m.target_ke.assign(nd, 0.0f);
    m.target_kd.assign(nd, 0.0f);
    m.passive_stiffness.assign(nd, 0.0f);
    m.passive_damping.assign(nd, 0.05f);
    m.spring_reference.assign(nd, 0.0f);
    m.joint_friction.assign(nd, 0.0f);
    m.joint_friction_load_coeff.assign(nd, 0.0f);
    m.effort_limit.assign(nd, std::numeric_limits<float>::infinity());
    m.clamps_explicit_drive_effort.assign(nd, 0);
    m.limit_lower.assign(nd, -std::numeric_limits<float>::infinity());
    m.limit_upper.assign(nd, std::numeric_limits<float>::infinity());
    m.velocity_limit.assign(nd, std::numeric_limits<float>::infinity());

    m.body_mass.assign(nb, 1.0f);
    m.body_inertia.assign(nb, Vec3f(0.06f, 0.08f, 0.05f));
    m.body_com.assign(nb, Vec3f::zero());
    m.body_shape.assign(nb, ShapeDesc{ShapeType::Sphere, Vec3f(0.15f, 0.0f, 0.0f)});
    m.body_friction.assign(nb, 0.7f);
    m.body_restitution.assign(nb, 0.0f);
    m.body_world.assign(nb, 0);

    // Populate identical 4-link mixed robots in worlds 0 & 1
    for (int32_t w = 0; w < 2; ++w) {
        const int32_t j0 = w * 4;
        const int32_t d0 = w * 8;

        // Joint 0: Revolute (Y axis), base mounted at z = 1.34 so bottom link touches ground z=0 cleanly!
        m.joint_type[static_cast<size_t>(j0 + 0)] = static_cast<int32_t>(JointType::Revolute);
        m.joint_parent[static_cast<size_t>(j0 + 0)] = -1;
        m.joint_child[static_cast<size_t>(j0 + 0)] = j0 + 0;
        m.joint_ancestor[static_cast<size_t>(j0 + 0)] = -1;
        m.joint_art[static_cast<size_t>(j0 + 0)] = w;
        m.joint_xp[static_cast<size_t>(j0 + 0)] = Transformf(Vec3f(0.0f, 0.0f, 1.34f), Quatf::identity());
        m.joint_xc[static_cast<size_t>(j0 + 0)] = Transformf(Vec3f(0.0f, 0.0f, 0.1f), Quatf::identity());
        m.joint_axis[static_cast<size_t>(j0 + 0)] = Vec3f::unit(1);
        m.joint_dof_axis[static_cast<size_t>(d0 + 0)] = Vec3f::unit(1);
        m.target_ke[static_cast<size_t>(d0 + 0)] = 20.0f;
        m.target_kd[static_cast<size_t>(d0 + 0)] = 2.0f;

        // Joint 1: Prismatic (X axis)
        m.joint_type[static_cast<size_t>(j0 + 1)] = static_cast<int32_t>(JointType::Prismatic);
        m.joint_parent[static_cast<size_t>(j0 + 1)] = j0 + 0;
        m.joint_child[static_cast<size_t>(j0 + 1)] = j0 + 1;
        m.joint_ancestor[static_cast<size_t>(j0 + 1)] = j0 + 0;
        m.joint_art[static_cast<size_t>(j0 + 1)] = w;
        m.joint_xp[static_cast<size_t>(j0 + 1)] = Transformf(Vec3f(0.15f, 0.0f, -0.35f), Quatf::identity());
        m.joint_xc[static_cast<size_t>(j0 + 1)] = Transformf::identity();
        m.joint_axis[static_cast<size_t>(j0 + 1)] = Vec3f::unit(0);
        m.joint_dof_axis[static_cast<size_t>(d0 + 1)] = Vec3f::unit(0);
        m.passive_stiffness[static_cast<size_t>(d0 + 1)] = 15.0f;
        m.passive_damping[static_cast<size_t>(d0 + 1)] = 1.5f;

        // Joint 2: Ball (3 angular DOFs, 4 quaternion coords)
        m.joint_type[static_cast<size_t>(j0 + 2)] = static_cast<int32_t>(JointType::Ball);
        m.joint_parent[static_cast<size_t>(j0 + 2)] = j0 + 1;
        m.joint_child[static_cast<size_t>(j0 + 2)] = j0 + 2;
        m.joint_ancestor[static_cast<size_t>(j0 + 2)] = j0 + 1;
        m.joint_art[static_cast<size_t>(j0 + 2)] = w;
        m.joint_xp[static_cast<size_t>(j0 + 2)] = Transformf(Vec3f(0.0f, 0.0f, -0.40f), Quatf::identity());
        m.joint_xc[static_cast<size_t>(j0 + 2)] = Transformf::identity();
        m.joint_dof_axis[static_cast<size_t>(d0 + 2)] = Vec3f::unit(0);
        m.joint_dof_axis[static_cast<size_t>(d0 + 3)] = Vec3f::unit(1);
        m.joint_dof_axis[static_cast<size_t>(d0 + 4)] = Vec3f::unit(2);
        // Ball joints take passive damping, zero passive stiffness
        for (int k = 2; k <= 4; ++k) {
            m.passive_stiffness[static_cast<size_t>(d0 + k)] = 0.0f;
            m.passive_damping[static_cast<size_t>(d0 + k)] = 0.2f;
        }

        // Joint 3: D6 (1 linear along Z + 2 angular along X, Y)
        m.joint_type[static_cast<size_t>(j0 + 3)] = static_cast<int32_t>(JointType::D6);
        m.joint_parent[static_cast<size_t>(j0 + 3)] = j0 + 2;
        m.joint_child[static_cast<size_t>(j0 + 3)] = j0 + 3;
        m.joint_ancestor[static_cast<size_t>(j0 + 3)] = j0 + 2;
        m.joint_art[static_cast<size_t>(j0 + 3)] = w;
        m.joint_xp[static_cast<size_t>(j0 + 3)] = Transformf(Vec3f(0.0f, 0.0f, -0.35f), Quatf::identity());
        m.joint_xc[static_cast<size_t>(j0 + 3)] = Transformf::identity();
        m.joint_d6_linear_count[static_cast<size_t>(j0 + 3)] = 1;
        m.joint_dof_axis[static_cast<size_t>(d0 + 5)] = Vec3f::unit(2);
        m.joint_dof_axis[static_cast<size_t>(d0 + 6)] = Vec3f::unit(0);
        m.joint_dof_axis[static_cast<size_t>(d0 + 7)] = Vec3f::unit(1);
        m.passive_stiffness[static_cast<size_t>(d0 + 5)] = 25.0f;
        m.passive_stiffness[static_cast<size_t>(d0 + 6)] = 5.0f;
        m.passive_stiffness[static_cast<size_t>(d0 + 7)] = 5.0f;
        m.passive_damping[static_cast<size_t>(d0 + 5)] = 1.0f;
        m.passive_damping[static_cast<size_t>(d0 + 6)] = 0.3f;
        m.passive_damping[static_cast<size_t>(d0 + 7)] = 0.3f;

        // Bodies for this robot
        const float bmasses[4] = {1.8f, 1.2f, 1.4f, 1.6f};
        const Vec3f bcoms[4] = {
            Vec3f(0.05f, 0.0f, -0.15f),
            Vec3f(0.0f, 0.02f, -0.15f),
            Vec3f(0.0f, 0.0f, -0.18f),
            Vec3f(0.0f, 0.0f, -0.12f),
        };
        const Vec3f binertia[4] = {
            Vec3f(0.14f, 0.16f, 0.12f),
            Vec3f(0.10f, 0.12f, 0.09f),
            Vec3f(0.11f, 0.13f, 0.10f),
            Vec3f(0.12f, 0.12f, 0.12f),
        };
        for (int k = 0; k < 4; ++k) {
            const size_t bi = static_cast<size_t>(j0 + k);
            m.body_world[bi] = w;
            m.body_mass[bi] = bmasses[k];
            m.body_com[bi] = bcoms[k];
            m.body_inertia[bi] = binertia[k];
            m.body_shape[bi] = (k >= 2)
                ? ShapeDesc{ShapeType::Sphere, Vec3f(0.18f, 0.0f, 0.0f)}
                : ShapeDesc{ShapeType::None, Vec3f::zero()};
        }
    }

    // World 2 (art 2): 3-link 6-DOF extensible cable (joints 8, 9, 10; bodies 8, 9, 10)
    for (int32_t k = 0; k < 3; ++k) {
        const size_t j = static_cast<size_t>(8 + k);
        const size_t d = static_cast<size_t>(16 + k * 6);
        m.joint_type[j] = static_cast<int32_t>(JointType::Cable);
        m.joint_parent[j] = (k == 0) ? -1 : (8 + k - 1);
        m.joint_child[j] = 8 + k;
        m.joint_ancestor[j] = (k == 0) ? -1 : (8 + k - 1);
        m.joint_art[j] = 2;
        m.joint_xp[j] = (k == 0)
            ? Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity())
            : Transformf(Vec3f(0.0f, 0.0f, -0.3f), Quatf::identity());
        m.joint_xc[j] = Transformf(Vec3f(0.0f, 0.0f, 0.15f), Quatf::identity());
        m.joint_rest_q[j] = Quatf::identity();
        m.joint_dahl_eps_max[j] = 0.0f;
        m.joint_dahl_tau[j] = 0.0f;

        for (int a = 0; a < 3; ++a) {
            m.joint_dof_axis[d + static_cast<size_t>(a)] = Vec3f::unit(a);
            m.joint_dof_axis[d + 3 + static_cast<size_t>(a)] = Vec3f::unit(a);
            m.passive_stiffness[d + static_cast<size_t>(a)] = 400.0f;
            m.passive_damping[d + static_cast<size_t>(a)] = 8.0f;
            m.passive_stiffness[d + 3 + static_cast<size_t>(a)] = 25.0f;
            m.passive_damping[d + 3 + static_cast<size_t>(a)] = 1.0f;
            m.armature[d + static_cast<size_t>(a)] = 0.005f;
            m.armature[d + 3 + static_cast<size_t>(a)] = 0.005f;
        }
        m.body_world[j] = 2;
        m.body_mass[j] = 0.5f;
        m.body_com[j] = Vec3f::zero();
        m.body_inertia[j] = Vec3f(0.02f, 0.02f, 0.02f);
        m.body_shape[j] = ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)};
    }

    // Initial coordinates & velocities (distinct between worlds 0 and 1!)
    m.initial_q.assign(39, 0.0f);
    m.initial_qd.assign(34, 0.0f);
    m.initial_target_pos.assign(34, 0.0f);
    m.initial_target_vel.assign(34, 0.0f);

    // World 0 robot initial pose (Ball quat at [2..5])
    const Quatf q_ball0 = Quatf::from_axis_angle(normalized(Vec3f(1.0f, 0.5f, 0.2f)), 0.35f);
    m.initial_q[0] = 0.25f;
    m.initial_q[1] = 0.05f;
    m.initial_q[2] = q_ball0.x; m.initial_q[3] = q_ball0.y; m.initial_q[4] = q_ball0.z; m.initial_q[5] = q_ball0.w;
    m.initial_q[6] = -0.04f; m.initial_q[7] = 0.15f; m.initial_q[8] = -0.1f;
    m.initial_qd[0] = -0.6f; m.initial_qd[1] = 0.2f; m.initial_qd[3] = 0.4f;
    m.initial_target_pos[0] = -0.15f;

    // World 1 robot initial pose (different trajectory, same morphology!)
    const Quatf q_ball1 = Quatf::from_axis_angle(normalized(Vec3f(-0.3f, 1.0f, 0.4f)), -0.4f);
    m.initial_q[9 + 0] = -0.35f;
    m.initial_q[9 + 1] = -0.06f;
    m.initial_q[9 + 2] = q_ball1.x; m.initial_q[9 + 3] = q_ball1.y; m.initial_q[9 + 4] = q_ball1.z; m.initial_q[9 + 5] = q_ball1.w;
    m.initial_q[9 + 6] = -0.08f; m.initial_q[9 + 7] = -0.2f; m.initial_q[9 + 8] = 0.22f;
    m.initial_qd[8 + 0] = 0.8f; m.initial_qd[8 + 2] = -0.5f; m.initial_qd[8 + 6] = 0.3f;
    m.initial_target_pos[8 + 0] = 0.25f;

    // World 2 cable initial poses (each segment has unit quat at offset +3..+6)
    const Quatf q_cab = Quatf::from_axis_angle(Vec3f::unit(1), 0.15f);
    for (int k = 0; k < 3; ++k) {
        const size_t qs = static_cast<size_t>(18 + k * 7);
        m.initial_q[qs + 0] = 0.02f * static_cast<float>(k + 1);
        m.initial_q[qs + 1] = 0.0f;
        m.initial_q[qs + 2] = 0.0f;
        m.initial_q[qs + 3] = q_cab.x;
        m.initial_q[qs + 4] = q_cab.y;
        m.initial_q[qs + 5] = q_cab.z;
        m.initial_q[qs + 6] = q_cab.w;
    }

    return m;
}

/// Small 3-DOF planar revolute chain (max_art_dofs == 3 <= 6) for scene-size specialization tests.
ModelData build_small_3dof_chain() {
    ModelData m;
    m.world_count = 1;
    m.articulation_count = 1;
    m.body_count = 3;
    m.joint_count = 3;
    m.coord_count = 3;
    m.dof_count = 3;
    m.ground_enabled = false;

    m.world_art_start = {0, 1};
    m.world_body_start = {0, 3};
    m.world_joint_start = {0, 3};
    m.world_coord_start = {0, 3};
    m.world_dof_start = {0, 3};
    m.art_joint_start = {0, 3};
    m.art_dof_start = {0, 3};
    m.art_world = {0};
    m.art_dof_count = {3};
    m.art_root_is_free = {0};
    m.joint_q_start = {0, 1, 2, 3};
    m.joint_qd_start = {0, 1, 2, 3};

    m.joint_type = {
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
    };
    m.joint_parent = {-1, 0, 1};
    m.joint_child = {0, 1, 2};
    m.joint_ancestor = {-1, 0, 1};
    m.joint_art = {0, 0, 0};
    m.joint_xp = {
        Transformf(Vec3f(0.0f, 0.0f, 3.0f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -0.8f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -0.7f), Quatf::identity()),
    };
    m.joint_xc.assign(3, Transformf::identity());
    m.joint_axis.assign(3, Vec3f::unit(1));
    m.joint_dof_axis.assign(3, Vec3f::unit(1));
    m.armature = {0.03f, 0.02f, 0.01f};
    m.body_mass = {1.5f, 1.2f, 0.9f};
    m.body_inertia = {Vec3f(0.08f, 0.09f, 0.08f), Vec3f(0.06f, 0.07f, 0.06f), Vec3f(0.04f, 0.05f, 0.04f)};
    m.body_com = {Vec3f(0.0f, 0.0f, -0.4f), Vec3f(0.0f, 0.0f, -0.35f), Vec3f(0.0f, 0.0f, -0.3f)};
    m.body_shape.assign(3, ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)});
    m.body_world = {0, 0, 0};
    m.initial_q = {0.4f, -0.3f, 0.25f};
    m.initial_qd = {0.1f, -0.2f, 0.3f};
    m.initial_target_pos = {0.0f, 0.0f, 0.0f};
    m.initial_target_vel = {0.0f, 0.0f, 0.0f};
    return m;
}

// ── JIT Wrapper for Dynamically Loaded C++20 Kernel ────────────────────────

using JitDynamicsFn = void (*)(
    const float* in_q,
    const float* in_qd,
    const float* in_target_pos,
    const float* in_target_vel,
    const float* in_applied_tau,
    const float* in_gravity,
    const float* in_dt,
    float* out_body_pos,
    float* out_body_rot,
    float* out_body_com,
    float* out_H,
    float* out_L,
    float* out_tau,
    float* out_v_hat
);

struct JitArtContext {
    JitDynamicsFn fn = nullptr;
    int calls_per_art[3] = {0, 0, 0};
};

void jit_fused_prepare_adapter(
    const ModelData& m, const Options& /*opt*/, const StateView& s, float dt,
    int32_t art, Workspace& ws, void* ctx
) {
    auto* jctx = static_cast<JitArtContext*>(ctx);
    if (art >= 0 && art < 3) jctx->calls_per_art[art] += 1;

    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t nb = j_end - j_start;
    const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t nd = m.art_dof_count[static_cast<size_t>(art)];

    const Vec3f g = ws.gravity_for_art(art);
    float grav[3] = {g.x, g.y, g.z};
    float dt_in[1] = {dt};
    std::vector<float> body_pos(static_cast<size_t>(3 * nb), 0.0f);
    std::vector<float> body_rot(static_cast<size_t>(4 * nb), 0.0f);
    std::vector<float> body_com(static_cast<size_t>(3 * nb), 0.0f);

    jctx->fn(
        s.q + q_start,
        ws.qd_work.data() + dof_start,
        s.target_pos + dof_start,
        s.target_vel + dof_start,
        s.applied_tau + dof_start,
        grav,
        dt_in,
        body_pos.data(),
        body_rot.data(),
        body_com.data(),
        ws.H_ptr(art),
        ws.L_ptr(art),
        ws.tau.data() + dof_start,
        ws.v_hat.data() + dof_start);

    for (int32_t lj = 0; lj < nb; ++lj) {
        const int32_t child = m.joint_child[static_cast<size_t>(j_start + lj)];
        ws.body_q[static_cast<size_t>(child)] = Transformf(
            Vec3f(body_pos[static_cast<size_t>(3 * lj + 0)],
                  body_pos[static_cast<size_t>(3 * lj + 1)],
                  body_pos[static_cast<size_t>(3 * lj + 2)]),
            Quatf(body_rot[static_cast<size_t>(4 * lj + 0)],
                  body_rot[static_cast<size_t>(4 * lj + 1)],
                  body_rot[static_cast<size_t>(4 * lj + 2)],
                  body_rot[static_cast<size_t>(4 * lj + 3)]));
        ws.body_com_world[static_cast<size_t>(child)] = Vec3f(
            body_com[static_cast<size_t>(3 * lj + 0)],
            body_com[static_cast<size_t>(3 * lj + 1)],
            body_com[static_cast<size_t>(3 * lj + 2)]);
    }
    const int32_t root_child = m.joint_child[static_cast<size_t>(j_start)];
    ws.art_origin[static_cast<size_t>(art)] = ws.body_com_world[static_cast<size_t>(root_child)];

    motion_sweep_art<float>(
        m, art, s.q, ws.qd_work.data(),
        ws.body_q.data(), ws.body_com_world.data(), ws.art_origin[static_cast<size_t>(art)],
        ws.joint_s.data(), ws.body_v.data(), ws.body_a.data());

    for (int32_t d = 0; d < nd; ++d) {
        ws.v_out[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
        ws.v_snap[static_cast<size_t>(dof_start + d)] = ws.v_hat[static_cast<size_t>(dof_start + d)];
    }
}

// ── Test 1: End-to-End Auto-Compilation, Tape Eval, Live JIT, MSL/CUDA ────

void test_end_to_end_auto_compilation_and_jit() {
    std::printf("Running test_end_to_end_auto_compilation_and_jit...\n");
    const float dt = 1.0f / 120.0f;

    ModelData model = build_heterogeneous_3world_scene();
    model.finalize_integrated();

    // Verify worlds 0 & 1 have identical morphology hash and world 2 is distinct
    CHECK(model.art_morphology_hash[0] == model.art_morphology_hash[1]);
    CHECK(model.art_morphology_hash[2] != model.art_morphology_hash[0]);
    CHECK(model.art_is_spatial_cable[2] == 1);
    CHECK(!model.has_dahl_hysteresis);

    Options opt;
    opt.iterations = 20;
    opt.observables = kObserveContactForce;

    // 1. Constant folding & DCE verification on a traced tape
    {
        TraceTape dce_tape;
        TraceTape::Scope scope(dce_tape);
        const uint32_t in_x = dce_tape.add_input_slot("x", 2u);
        const uint32_t out_y = dce_tape.add_output_slot("y", 1u);
        const TraceScalar x0 = TraceScalar::input(in_x, 0u);
        const TraceScalar x1 = TraceScalar::input(in_x, 1u);

        // Constant folding & algebraic identity checks
        const TraceScalar folded = TraceScalar(2.0) + TraceScalar(3.0);
        CHECK(dce_tape.nodes()[folded.id].op == TraceOp::Const);
        CHECK_NEAR(dce_tape.nodes()[folded.id].imm, 5.0, 1e-12);
        const TraceScalar zero_mul = x0 * TraceScalar(0.0);
        CHECK(zero_mul.id == dce_tape.zero_id());
        const TraceScalar one_mul = x0 * TraceScalar(1.0);
        CHECK(one_mul.id == x0.id);
        const TraceScalar zero_add = x0 + TraceScalar(0.0);
        CHECK(zero_add.id == x0.id);

        // Build dead intermediate subgraph (never recorded to outputs)
        TraceScalar dead = ops::sin(x1) * ops::cos(x1) + ops::exp(x0 * x1) - ops::sqrt(ops::abs(x1) + TraceScalar(1.0));
        (void)dead;
        const TraceScalar live_out = x0 * folded + TraceScalar(1.5);
        dce_tape.record_output(out_y, 0u, live_out.id);

        const size_t nodes_before_dce = dce_tape.nodes().size();
        dce_tape.compact_dce();
        const size_t nodes_after_dce = dce_tape.nodes().size();
        CHECK(nodes_after_dce < nodes_before_dce);
    }

    // 2. Trace FK and full runtime-dt free-dynamics for the 4-link mixed robot (art 0)
    BakedArticulationTape baked = bake_articulation(model, opt, 0);
    CHECK(baked.morphology_hash == model.art_morphology_hash[0]);
    CHECK(baked.art_dof_count == 8);
    CHECK(baked.art_coord_count == 9);
    CHECK(baked.art_joint_count == 4);
    CHECK(!baked.fk_tape.nodes().empty());
    CHECK(!baked.dynamics_tape.nodes().empty());

    // Confirm DCE on a real dynamics trace strictly reduces node count when only H is kept
    {
        TraceTape partial;
        TraceTape::Scope scope(partial);
        const uint32_t s_q = partial.add_input_slot("q", 9u);
        const uint32_t s_out = partial.add_output_slot("tip_pos", 3u);
        std::vector<TraceScalar> q_sym(9);
        for (int i = 0; i < 9; ++i) q_sym[static_cast<size_t>(i)] = TraceScalar::input(s_q, static_cast<uint32_t>(i));
        std::vector<Transform<TraceScalar>> bq(4);
        std::vector<Vec3<TraceScalar>> bc(4);
        (void)forward_kinematics_art<TraceScalar>(model, 0, q_sym.data(), bq.data(), bc.data(), 0, 0);
        // Only output link 3 position -> all body_com and link 0..2 unused intermediates are dead
        partial.record_output(s_out, 0u, bq[3].pos.x.id);
        partial.record_output(s_out, 1u, bq[3].pos.y.id);
        partial.record_output(s_out, 2u, bq[3].pos.z.id);
        const size_t before = partial.nodes().size();
        partial.compact_dce();
        const size_t after = partial.nodes().size();
        CHECK(after < before);
    }

    // 3. Verify TraceTape::evaluate in BOTH float and double matches concrete RefSolver stages (< 1e-5)
    {
        RefSolver ref_solver(model, opt);
        CHECK(ref_solver.is_valid());
        OwnedState st(ref_solver.model());
        st.applied_tau[0] = 1.5f;
        st.applied_tau[1] = -0.8f;
        st.applied_tau[5] = 0.7f;
        StateView sv = st.view();
        CHECK(ref_solver.prepare_step(sv, dt) == Status::Ok);

        const float grav_f[3] = {model.gravity.x, model.gravity.y, model.gravity.z};
        const float dt_f_in[1] = {dt};
        const float* ins_f[7] = {
            st.q.data(), st.qd.data(), st.target_pos.data(),
            st.target_vel.data(), st.applied_tau.data(), grav_f, dt_f_in
        };
        std::vector<float> pos_f(12), rot_f(16), com_f(12), H_f(64), L_f(64), tau_f(8), vhat_f(8);
        float* outs_f[7] = {pos_f.data(), rot_f.data(), com_f.data(), H_f.data(), L_f.data(), tau_f.data(), vhat_f.data()};
        baked.dynamics_tape.evaluate(ins_f, outs_f);

        // Also evaluate FK tape in float
        const float* fk_in_f[1] = {st.q.data()};
        std::vector<float> fk_pos_f(12), fk_rot_f(16), fk_com_f(12), fk_org_f(3);
        float* fk_out_f[4] = {fk_pos_f.data(), fk_rot_f.data(), fk_com_f.data(), fk_org_f.data()};
        baked.fk_tape.evaluate(fk_in_f, fk_out_f);

        // Double evaluation
        std::vector<double> q_d(9), qd_d(8), tp_d(8), tv_d(8), at_d(8);
        for (size_t i = 0; i < 9; ++i) q_d[i] = static_cast<double>(st.q[i]);
        for (size_t i = 0; i < 8; ++i) {
            qd_d[i] = static_cast<double>(st.qd[i]);
            tp_d[i] = static_cast<double>(st.target_pos[i]);
            tv_d[i] = static_cast<double>(st.target_vel[i]);
            at_d[i] = static_cast<double>(st.applied_tau[i]);
        }
        const double grav_d[3] = {
            static_cast<double>(model.gravity.x),
            static_cast<double>(model.gravity.y),
            static_cast<double>(model.gravity.z)
        };
        const double dt_d_in[1] = {static_cast<double>(dt)};
        const double* ins_d[7] = {q_d.data(), qd_d.data(), tp_d.data(), tv_d.data(), at_d.data(), grav_d, dt_d_in};
        std::vector<double> pos_d(12), rot_d(16), com_d(12), H_d(64), L_d(64), tau_d(8), vhat_d(8);
        double* outs_d[7] = {pos_d.data(), rot_d.data(), com_d.data(), H_d.data(), L_d.data(), tau_d.data(), vhat_d.data()};
        baked.dynamics_tape.evaluate(ins_d, outs_d);

        const Workspace& ws = ref_solver.workspace();
        for (int b = 0; b < 4; ++b) {
            const size_t bi = static_cast<size_t>(b);
            CHECK_NEAR(pos_f[bi * 3 + 0], ws.body_q[bi].pos.x, 1e-5);
            CHECK_NEAR(pos_f[bi * 3 + 1], ws.body_q[bi].pos.y, 1e-5);
            CHECK_NEAR(pos_f[bi * 3 + 2], ws.body_q[bi].pos.z, 1e-5);
            CHECK_NEAR(pos_d[bi * 3 + 0], ws.body_q[bi].pos.x, 1e-5);
            CHECK_NEAR(pos_d[bi * 3 + 1], ws.body_q[bi].pos.y, 1e-5);
            CHECK_NEAR(pos_d[bi * 3 + 2], ws.body_q[bi].pos.z, 1e-5);
            CHECK_NEAR(fk_pos_f[bi * 3 + 2], ws.body_q[bi].pos.z, 1e-5);

            CHECK_NEAR(com_f[bi * 3 + 0], ws.body_com_world[bi].x, 1e-5);
            CHECK_NEAR(com_f[bi * 3 + 1], ws.body_com_world[bi].y, 1e-5);
            CHECK_NEAR(com_f[bi * 3 + 2], ws.body_com_world[bi].z, 1e-5);
            CHECK_NEAR(com_d[bi * 3 + 0], ws.body_com_world[bi].x, 1e-5);
            CHECK_NEAR(com_d[bi * 3 + 1], ws.body_com_world[bi].y, 1e-5);
            CHECK_NEAR(com_d[bi * 3 + 2], ws.body_com_world[bi].z, 1e-5);

            const float qdot_f =
                rot_f[bi * 4 + 0] * ws.body_q[bi].rot.x + rot_f[bi * 4 + 1] * ws.body_q[bi].rot.y +
                rot_f[bi * 4 + 2] * ws.body_q[bi].rot.z + rot_f[bi * 4 + 3] * ws.body_q[bi].rot.w;
            CHECK_NEAR(std::fabs(qdot_f), 1.0f, 1e-5);
            const double qdot_d =
                rot_d[bi * 4 + 0] * static_cast<double>(ws.body_q[bi].rot.x) +
                rot_d[bi * 4 + 1] * static_cast<double>(ws.body_q[bi].rot.y) +
                rot_d[bi * 4 + 2] * static_cast<double>(ws.body_q[bi].rot.z) +
                rot_d[bi * 4 + 3] * static_cast<double>(ws.body_q[bi].rot.w);
            CHECK_NEAR(std::fabs(qdot_d), 1.0, 1e-5);
        }
        CHECK_NEAR(fk_org_f[0], ws.art_origin[0].x, 1e-5);
        CHECK_NEAR(fk_org_f[1], ws.art_origin[0].y, 1e-5);
        CHECK_NEAR(fk_org_f[2], ws.art_origin[0].z, 1e-5);

        const float* H_ref = ws.H_ptr(0);
        const float* L_ref = ws.L_ptr(0);
        for (size_t i = 0; i < 64; ++i) {
            CHECK_NEAR(H_f[i], H_ref[i], 1e-5);
            CHECK_NEAR(H_d[i], H_ref[i], 1e-5);
            CHECK_NEAR(L_f[i], L_ref[i], 1e-5);
            CHECK_NEAR(L_d[i], L_ref[i], 1e-5);
        }
        for (size_t i = 0; i < 8; ++i) {
            CHECK_NEAR(tau_f[i], ws.tau[i], 1e-5);
            CHECK_NEAR(tau_d[i], ws.tau[i], 1e-5);
            CHECK_NEAR(vhat_f[i], ws.v_hat[i], 1e-5);
            CHECK_NEAR(vhat_d[i], ws.v_hat[i], 1e-5);
        }
    }

    // 4. Live JIT compile C++20 kernel, dlopen + dlsym, inject by morphology_hash, run 20 steps w/ StageVerifier
    {
#if defined(__APPLE__)
        const std::string lib_ext = ".dylib";
#else
        const std::string lib_ext = ".so";
#endif
        const std::string cpp_path = make_temp_test_path("steel_ref_jit_kernel", ".cpp");
        const std::string dylib_path = make_temp_test_path("steel_ref_jit_kernel", lib_ext);

        CodegenOptions cg_cpp;
        cg_cpp.function_name = "jit_mixed_robot_prepare";
        cg_cpp.target = CodegenTarget::Cpp20;
        cg_cpp.single_precision = true;
        cg_cpp.emit_extern_c = true;
        cg_cpp.include_header = true;

        const std::string cpp_src = emit_kernel(baked.dynamics_tape, cg_cpp);
        CHECK(!cpp_src.empty());
        CHECK(cpp_src.find("extern \"C\" void jit_mixed_robot_prepare(") != std::string::npos);
        CHECK(cpp_src.find("in_dt") != std::string::npos);

        {
            std::ofstream ofs(cpp_path, std::ios::binary | std::ios::trunc);
            CHECK(ofs.good());
            ofs << cpp_src;
        }

        const int rc = compile_shared_test_lib(cpp_path, dylib_path);
        CHECK(rc == 0);

        void* dl = dlopen(dylib_path.c_str(), RTLD_NOW);
        CHECK(dl != nullptr);
        if (dl != nullptr) {
            void* sym = dlsym(dl, "jit_mixed_robot_prepare");
            CHECK(sym != nullptr);

            JitArtContext jctx;
            std::memcpy(&jctx.fn, &sym, sizeof(jctx.fn));
            CHECK(jctx.fn != nullptr);

            ArticulationKernelSet jit_ks;
            jit_ks.fused_prepare = &jit_fused_prepare_adapter;
            jit_ks.user_ctx = &jctx;

            std::vector<VerificationReport> reports;
            SpecializationRegistry reg;
            reg.register_morphology(baked.morphology_hash, jit_ks);
            reg.verifier.enabled = true;
            reg.verifier.abs_tol = 1e-5;
            reg.verifier.rel_tol = 1e-4;
            reg.verifier.abort_on_failure = false;
            reg.verifier.reports = &reports;

            RefSolver jit_solver(model, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate, &reg);
            RefSolver ref_solver(model, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate, nullptr);
            CHECK(jit_solver.is_valid() && ref_solver.is_valid());

            OwnedState st_jit(jit_solver.model());
            OwnedState st_ref(ref_solver.model());
            StateView sv_jit = st_jit.view();
            StateView sv_ref = st_ref.view();

            int steps_with_contacts = 0;
            for (int step = 0; step < 20; ++step) {
                CHECK(jit_solver.step(sv_jit, dt) == Status::Ok);
                CHECK(ref_solver.step(sv_ref, dt) == Status::Ok);
                if (!jit_solver.contact_forces().empty()) {
                    ++steps_with_contacts;
                }
            }
            CHECK(steps_with_contacts > 0);

            // Both world 0 (art 0) and world 1 (art 1) executed JIT kernel; world 2 cable (art 2) used reference!
            CHECK(jctx.calls_per_art[0] == 20);
            CHECK(jctx.calls_per_art[1] == 20);
            CHECK(jctx.calls_per_art[2] == 0);

            // StageVerifier reported 20 * 2 = 40 reports with ZERO failures!
            CHECK(reports.size() == 40u);
            size_t failures = 0;
            for (const auto& r : reports) {
                if (!r.passed) ++failures;
            }
            CHECK(failures == 0u);

            // Final q and qd across ALL 3 worlds match unspecialized RefSolver to < 1e-5!
            for (size_t i = 0; i < st_ref.q.size(); ++i) {
                CHECK_NEAR(st_jit.q[i], st_ref.q[i], 1e-5);
            }
            for (size_t i = 0; i < st_ref.qd.size(); ++i) {
                CHECK_NEAR(st_jit.qd[i], st_ref.qd[i], 1e-5);
            }

            dlclose(dl);
        }

        std::remove(cpp_path.c_str());
        std::remove(dylib_path.c_str());
    }

    // 5. Verify MetalSL and CUDA codegen emit well-formed kernels with expected qualifiers
    {
        CodegenOptions cg_msl;
        cg_msl.function_name = "robot_prepare_msl";
        cg_msl.target = CodegenTarget::MetalSL;
        cg_msl.single_precision = true;
        const std::string msl = emit_kernel(baked.dynamics_tape, cg_msl);
        CHECK(msl.size() > 200u);
        CHECK(msl.find("#include <metal_stdlib>") != std::string::npos);
        CHECK(msl.find("using namespace metal;") != std::string::npos);
        CHECK(msl.find("device float*") != std::string::npos);
        CHECK(msl.find("robot_prepare_msl(") != std::string::npos);
        CHECK(std::count(msl.begin(), msl.end(), '{') == std::count(msl.begin(), msl.end(), '}'));

        CodegenOptions cg_cuda;
        cg_cuda.function_name = "robot_prepare_cuda";
        cg_cuda.target = CodegenTarget::Cuda;
        cg_cuda.single_precision = true;
        const std::string cuda = emit_kernel(baked.dynamics_tape, cg_cuda);
        CHECK(cuda.size() > 200u);
        CHECK(cuda.find("__device__") != std::string::npos);
        CHECK(cuda.find("robot_prepare_cuda(") != std::string::npos);
        CHECK(cuda.find("__restrict__") != std::string::npos);
        CHECK(std::count(cuda.begin(), cuda.end(), '{') == std::count(cuda.begin(), cuda.end(), '}'));
    }
}

// ── Test 2: Agentic Compilation, Scene-Size Rules, Verifier Failure Catch ──

struct CustomFkCtx {
    int calls = 0;
    float perturb_b1_z = 0.0f;
};

Status custom_small_scene_fk_hook(StepContext& ctx, void* user_ctx) {
    auto* c = static_cast<CustomFkCtx*>(user_ctx);
    c->calls += 1;
    for (int32_t art = 0; art < ctx.model.articulation_count; ++art) {
        if (ctx.ws.art_active[static_cast<size_t>(art)] == 0) continue;
        ctx.ws.art_origin[static_cast<size_t>(art)] = forward_kinematics_art<float>(
            ctx.model, art, ctx.state.q, ctx.ws.body_q.data(), ctx.ws.body_com_world.data());
    }
    if (c->perturb_b1_z != 0.0f && ctx.ws.body_q.size() > 1u) {
        ctx.ws.body_q[1].pos.z += c->perturb_b1_z;
    }
    return Status::Ok;
}

struct CustomMassCtx {
    int calls = 0;
    float perturb_h11 = 0.0f;
};

void custom_art_mass_matrix_fn(const ModelData& m, int32_t art, Workspace& ws, void* user_ctx) {
    auto* c = static_cast<CustomMassCtx*>(user_ctx);
    c->calls += 1;
    mass_matrix_art<float>(
        m, art, ws.joint_s.data(), ws.body_is.data(), ws.drive_k.data(),
        ws.body_ic.data(), ws.H_ptr(art),
        ws.cable_material_blocks.empty() ? nullptr : ws.cable_material_blocks.data());
    if (c->perturb_h11 != 0.0f && m.art_dof_count[static_cast<size_t>(art)] >= 2) {
        const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
        ws.H_ptr(art)[1 * n + 1] += c->perturb_h11;
    }
}

void test_agentic_scene_specialization_and_verifier() {
    std::printf("Running test_agentic_scene_specialization_and_verifier...\n");
    const float dt = 1.0f / 120.0f;

    ModelData small_model = build_small_3dof_chain();
    Options opt;
    opt.iterations = 16;

    CustomFkCtx fk_ctx;
    CustomMassCtx mass_ctx;
    std::vector<VerificationReport> reports;
    std::vector<StageCheckpoint> checkpoints;

    SpecializationRegistry reg;
    SceneSpecializationRule small_rule;
    small_rule.name = "small_scene_fast_fk";
    small_rule.matcher = [](const SceneDescriptor& desc) {
        return desc.max_art_dofs <= 6;
    };
    small_rule.ops.set(StageId::ForwardKinematics, &custom_small_scene_fk_hook, &fk_ctx);
    reg.register_scene_rule(std::move(small_rule));

    ArticulationKernelSet custom_ks;
    custom_ks.mass_matrix = &custom_art_mass_matrix_fn;
    custom_ks.user_ctx = &mass_ctx;
    reg.register_articulation(0, custom_ks);

    reg.verifier.enabled = true;
    reg.verifier.abs_tol = 1e-5;
    reg.verifier.rel_tol = 1e-4;
    reg.verifier.abort_on_failure = false;
    reg.verifier.reports = &reports;
    reg.checkpoint_sink = &checkpoints;

    // 1. Accurate custom kernels pass StageVerifier & StageCheckpoint captures all stages!
    {
        RefSolver solver(small_model, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate, &reg);
        CHECK(solver.is_valid());
        CHECK(solver.scene_descriptor().max_art_dofs == 3);

        OwnedState st(solver.model());
        StateView sv = st.view();
        CHECK(solver.step(sv, dt) == Status::Ok);

        CHECK(fk_ctx.calls == 1);
        CHECK(mass_ctx.calls == 1);
        CHECK(reports.size() == 2u);
        for (const auto& r : reports) {
            CHECK(r.passed);
        }

        // Verify StageCheckpoint captured every stage across the substep!
        CHECK(checkpoints.size() == static_cast<size_t>(StageId::Count));
        for (size_t s = 0; s < static_cast<size_t>(StageId::Count); ++s) {
            CHECK(checkpoints[s].stage == static_cast<StageId>(s));
            CHECK(checkpoints[s].body_q.size() == 3u);
            CHECK(checkpoints[s].H.size() == 9u);
            CHECK(checkpoints[s].L.size() == 9u);
            CHECK(checkpoints[s].q.size() == 3u);
            CHECK(checkpoints[s].qd.size() == 3u);
        }
        // Final checkpoint matches post-step state
        const StageCheckpoint& last_cp = checkpoints.back();
        for (size_t i = 0; i < 3; ++i) {
            CHECK_NEAR(last_cp.q[i], st.q[i], 1e-6);
            CHECK_NEAR(last_cp.qd[i], st.qd[i], 1e-6);
            CHECK_NEAR(last_cp.v_out[i], solver.workspace().v_out[i], 1e-6);
        }
    }

    // 2. Inject a deliberate 1e-2 perturbation in BOTH the custom FK hook AND custom mass_matrix kernel!
    //    Verify StageVerifier actively catches both with accurate worst_index and max_abs_err!
    {
        reports.clear();
        checkpoints.clear();
        fk_ctx.calls = 0;
        fk_ctx.perturb_b1_z = 1.0e-2f;
        mass_ctx.calls = 0;
        mass_ctx.perturb_h11 = 1.0e-2f;

        RefSolver solver(small_model, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate, &reg);
        OwnedState st(solver.model());
        StateView sv = st.view();
        CHECK(solver.step(sv, dt) == Status::Ok);

        CHECK(reports.size() == 2u);
        const VerificationReport* fk_rep = nullptr;
        const VerificationReport* mass_rep = nullptr;
        for (const auto& r : reports) {
            if (r.stage == StageId::ForwardKinematics) fk_rep = &r;
            if (r.stage == StageId::MassMatrix) mass_rep = &r;
        }
        CHECK(fk_rep != nullptr && !fk_rep->passed);
        if (fk_rep != nullptr) {
            CHECK(!fk_rep->diffs.empty());
            const BufferDiff& bq_diff = fk_rep->diffs[0];
            CHECK(bq_diff.buffer_name == "body_q");
            CHECK(!bq_diff.passed);
            // body_q packs 7 floats per body (pos.x, pos.y, pos.z, rot.x, rot.y, rot.z, rot.w) -> body 1 pos.z is index 9
            CHECK(bq_diff.worst_index == 9);
            CHECK_NEAR(bq_diff.max_abs_err, 1.0e-2, 1e-5);
        }

        CHECK(mass_rep != nullptr && !mass_rep->passed);
        if (mass_rep != nullptr) {
            CHECK(!mass_rep->diffs.empty());
            const BufferDiff& h_diff = mass_rep->diffs[0];
            CHECK(h_diff.buffer_name == "H");
            CHECK(!h_diff.passed);
            // 3x3 H entry (1,1) is flat index 4
            CHECK(h_diff.worst_index == 4);
            CHECK_NEAR(h_diff.max_abs_err, 1.0e-2, 1e-5);
        }

        // Verify abort_on_failure=true returns Status::InternalError immediately on mismatch
        reg.verifier.abort_on_failure = true;
        CHECK(solver.step(sv, dt) == Status::InternalError);
        reg.verifier.abort_on_failure = false;
    }

    // 3. Verify the small-scene rule does NOT match a large scene (max_art_dofs > 6)
    {
        ModelData large_model = build_heterogeneous_3world_scene();
        fk_ctx.calls = 0;
        fk_ctx.perturb_b1_z = 0.0f;
        SpecializationRegistry rule_only;
        SceneSpecializationRule small_only;
        small_only.name = "small_only";
        small_only.matcher = [](const SceneDescriptor& desc) { return desc.max_art_dofs <= 6; };
        small_only.ops.set(StageId::ForwardKinematics, &custom_small_scene_fk_hook, &fk_ctx);
        rule_only.register_scene_rule(std::move(small_only));

        RefSolver large_solver(large_model, opt, Capacity{}, ContactStorageMode::Compatible, ContactResponse::Immediate, &rule_only);
        CHECK(large_solver.scene_descriptor().max_art_dofs > 6);
        OwnedState lst(large_solver.model());
        StateView lsv = lst.view();
        CHECK(large_solver.step(lsv, dt) == Status::Ok);
        CHECK(fk_ctx.calls == 0);
    }
}

// ── Test 3: P1 #1 Regression — Runtime-dt Symbolic Baking ──────────────────

ModelData build_single_free_box_model(bool ground_enabled, float init_z) {
    ModelData m;
    m.world_count = 1;
    m.articulation_count = 1;
    m.body_count = 1;
    m.joint_count = 1;
    m.coord_count = 7;
    m.dof_count = 6;
    m.ground_enabled = ground_enabled;
    m.ground_friction = 0.8f;
    m.ground_restitution = 0.0f;
    m.gravity = Vec3f(0.0f, 0.0f, -9.81f);

    m.world_art_start = {0, 1};
    m.world_body_start = {0, 1};
    m.world_joint_start = {0, 1};
    m.world_coord_start = {0, 7};
    m.world_dof_start = {0, 6};

    m.art_joint_start = {0, 1};
    m.art_dof_start = {0, 6};
    m.art_world = {0};
    m.art_dof_count = {6};
    m.art_root_is_free = {1};

    m.joint_q_start = {0, 7};
    m.joint_qd_start = {0, 6};
    m.joint_type = {static_cast<int32_t>(JointType::Free)};
    m.joint_parent = {-1};
    m.joint_child = {0};
    m.joint_ancestor = {-1};
    m.joint_art = {0};
    m.joint_xp = {Transformf::identity()};
    m.joint_xc = {Transformf::identity()};
    m.joint_axis = {Vec3f::unit(0)};

    m.body_mass = {2.0f};
    m.body_inertia = {Vec3f(0.15f, 0.15f, 0.15f)};
    m.body_com = {Vec3f::zero()};
    m.body_shape = {ShapeDesc{ShapeType::Box, Vec3f(0.25f, 0.25f, 0.25f)}};
    m.body_friction = {0.8f};
    m.body_restitution = {0.0f};
    m.body_world = {0};

    m.initial_q = {0.0f, 0.0f, init_z, 0.0f, 0.0f, 0.0f, 1.0f};
    m.initial_qd.assign(6, 0.0f);
    m.initial_target_pos.assign(6, 0.0f);
    m.initial_target_vel.assign(6, 0.0f);
    m.finalize_integrated();
    return m;
}

void test_p1_1_baked_articulation_runtime_dt() {
    std::printf("Running test_p1_1_baked_articulation_runtime_dt...\n");
    ModelData model = build_single_free_box_model(/*ground_enabled=*/false, /*init_z=*/2.0f);

    Options opt;
    opt.angular_damping = 0.0f;

    // Exercise all 3 baking/registration combinations:
    //  0: runtime-dt overload + by_articulation_index
    //  1: runtime-dt overload + by_morphology_hash
    //  2: legacy bake_articulation(..., 0.01f) overload + by_morphology_hash (dt_hint must NOT be baked!)
    for (int mode = 0; mode < 3; ++mode) {
        BakedArticulationTape baked = (mode == 2)
            ? bake_articulation(model, opt, 0, 0.01f)
            : bake_articulation(model, opt, 0);

        std::vector<VerificationReport> reports;
        SpecializationRegistry reg;
        const ArticulationKernelSet ks = make_tape_backed_kernels(&baked);
        if (mode == 0) {
            reg.register_articulation(0, ks);
        } else {
            reg.register_morphology(baked.morphology_hash, ks);
        }
        reg.verifier.enabled = true;
        reg.verifier.abs_tol = 1e-5;
        reg.verifier.rel_tol = 1e-4;
        reg.verifier.abort_on_failure = true;
        reg.verifier.reports = &reports;

        RefSolver solver(model, opt, Capacity{},
                         ContactStorageMode::Compatible,
                         ContactResponse::Immediate, &reg);
        CHECK(solver.is_valid());

        // Step 1 from rest at dt = 0.01f -> qd[2] == -0.0981
        {
            OwnedState st(solver.model());
            StateView sv = st.view();
            CHECK(solver.step(sv, 0.01f) == Status::Ok);
            CHECK_NEAR(st.qd[2], -0.0981f, 1e-5);
        }

        // Step 2 from rest at dt = 0.02f using the SAME baked tape -> qd[2] == -0.1962
        {
            OwnedState st(solver.model());
            StateView sv = st.view();
            CHECK(solver.step(sv, 0.02f) == Status::Ok);
            CHECK_NEAR(st.qd[2], -0.1962f, 1e-5);
        }

        // Continuous multi-dt step (0.01f followed by 0.02f) -> qd[2] == -0.2943
        {
            OwnedState st(solver.model());
            StateView sv = st.view();
            CHECK(solver.step(sv, 0.01f) == Status::Ok);
            CHECK(solver.step(sv, 0.02f) == Status::Ok);
            CHECK_NEAR(st.qd[2], -0.2943f, 2e-5);
        }

        CHECK(reports.size() == 4u);
        size_t failures = 0;
        for (const auto& r : reports) {
            if (!r.passed) ++failures;
        }
        CHECK(failures == 0u);
    }
}

// ── Test 4: P1 #2 Regression — Full StageVerifier Coverage of Stages 7..13 ─

Status noop_stage_hook(StepContext& /*ctx*/, void* /*user_ctx*/) {
    return Status::Ok;
}

void test_p1_2_all_downstream_stages_verified_against_noop() {
    std::printf("Running test_p1_2_all_downstream_stages_verified_against_noop...\n");
    const float dt = 1.0f / 120.0f;
    // Box resting on ground with slight penetration (half.z = 0.25, init_z = 0.245 -> phi = -0.005)
    // so CollideAndReduce, BuildRows, ComputeResponses, ComputeRhs (non-zero Baumgarte bias),
    // and SleepAndObservables (contact forces) all produce strictly non-zero outputs.
    ModelData model = build_single_free_box_model(/*ground_enabled=*/true, /*init_z=*/0.245f);

    Options opt;
    opt.iterations = 20;
    opt.observables = kObserveContactForce;

    const StageId stages_to_check[5] = {
        StageId::CollideAndReduce,
        StageId::BuildRows,
        StageId::ComputeResponses,
        StageId::ComputeRhs,
        StageId::SleepAndObservables,
    };

    for (StageId stage : stages_to_check) {
        // 1. Non-aborting verification: report.passed == false and !report.diffs.empty()
        {
            std::vector<VerificationReport> reports;
            SpecializationRegistry reg;
            reg.register_stage(stage, &noop_stage_hook, nullptr);
            reg.verifier.enabled = true;
            reg.verifier.abs_tol = 1e-5;
            reg.verifier.rel_tol = 1e-4;
            reg.verifier.abort_on_failure = false;
            reg.verifier.reports = &reports;

            RefSolver solver(model, opt, Capacity{},
                             ContactStorageMode::Compatible,
                             ContactResponse::Immediate, &reg);
            CHECK(solver.is_valid());
            OwnedState st(solver.model());
            StateView sv = st.view();
            CHECK(solver.step(sv, dt) == Status::Ok);
            CHECK(reports.size() == 1u);
            if (!reports.empty()) {
                CHECK(reports[0].stage == stage);
                CHECK(!reports[0].passed);
                CHECK(!reports[0].diffs.empty());
            }
        }

        // 2. Aborting verification: step() returns Status::InternalError immediately!
        {
            std::vector<VerificationReport> reports;
            SpecializationRegistry reg;
            reg.register_stage(stage, &noop_stage_hook, nullptr);
            reg.verifier.enabled = true;
            reg.verifier.abs_tol = 1e-5;
            reg.verifier.rel_tol = 1e-4;
            reg.verifier.abort_on_failure = true;
            reg.verifier.reports = &reports;

            RefSolver solver(model, opt, Capacity{},
                             ContactStorageMode::Compatible,
                             ContactResponse::Immediate, &reg);
            CHECK(solver.is_valid());
            OwnedState st(solver.model());
            StateView sv = st.view();
            CHECK(solver.step(sv, dt) == Status::InternalError);
            CHECK(reports.size() == 1u);
            if (!reports.empty()) {
                CHECK(reports[0].stage == stage);
                CHECK(!reports[0].passed);
                CHECK(!reports[0].diffs.empty());
            }
        }
    }
}

// ── Test 5: P1 Regression — Baked Kernels Invalidated on Live Edits ────────

void test_p1_baked_kernels_invalidated_on_live_edits() {
    std::printf("Running test_p1_baked_kernels_invalidated_on_live_edits...\n");
    const float dt = 0.01f;

    // 1. Exact mass-doubling scenario under applied force (both index & morphology modes).
    for (int mode = 0; mode < 2; ++mode) {
        ModelData model = build_single_free_box_model(/*ground_enabled=*/false, /*init_z=*/2.0f);
        model.gravity = Vec3f::zero();
        model.body_mass[0] = 1.0f;
        model.body_inertia[0] = Vec3f(0.1f, 0.1f, 0.1f);
        model.finalize_integrated();

        Options opt;
        opt.iterations = 4;
        opt.angular_damping = 0.0f;

        BakedArticulationTape baked = bake_articulation(model, opt, 0);
        ArticulationKernelSet ks = make_tape_backed_kernels(&baked);
        CHECK(ks.expected_morphology_hash == baked.morphology_hash);
        CHECK(ks.expected_options_hash == baked.options_hash);

        std::vector<VerificationReport> reports;
        SpecializationRegistry reg;
        if (mode == 0) {
            reg.register_articulation(0, ks);
        } else {
            reg.register_morphology(baked.morphology_hash, ks);
        }
        reg.verifier.enabled = true;
        reg.verifier.abs_tol = 1e-5;
        reg.verifier.rel_tol = 1e-4;
        reg.verifier.abort_on_failure = true;
        reg.verifier.reports = &reports;

        RefSolver solver(model, opt, Capacity{},
                         ContactStorageMode::Compatible,
                         ContactResponse::Immediate, &reg);
        CHECK(solver.is_valid());

        // Before live edit: F = 10 N on m = 1 kg for dt = 0.01 s -> v = 0.10 m/s via baked kernel.
        {
            OwnedState st(solver.model());
            st.applied_tau[0] = 10.0f;
            StateView sv = st.view();
            CHECK(solver.step(sv, dt) == Status::Ok);
            CHECK_NEAR(st.qd[0], 0.10f, 1e-5);
            CHECK(reports.size() == 1u);
            CHECK(reports[0].passed);
        }

        // Live edit: double mass to 2.0 kg. Stale baked kernel must be invalidated automatically.
        const int32_t body0 = 0;
        CHECK(solver.set_body_inertia(&body0, 1, 2.0f, Vec3f(0.2f, 0.2f, 0.2f)) == Status::Ok);
        {
            OwnedState st(solver.model());
            st.applied_tau[0] = 10.0f;
            StateView sv = st.view();
            CHECK(solver.step(sv, dt) == Status::Ok);
            // Reference velocity with m = 2 kg: 10 / 2 * 0.01 = 0.05 m/s (NOT stale 0.10 m/s!).
            CHECK_NEAR(st.qd[0], 0.05f, 1e-5);
            // Stale baked kernel was skipped (no new fused_prepare report).
            CHECK(reports.size() == 1u);
        }

        // Re-bake from the solver's live mutated model -> new baked kernel activates and passes verifier!
        BakedArticulationTape rebaked = bake_articulation(solver.model(), solver.options(), 0);
        ArticulationKernelSet ks2 = make_tape_backed_kernels(&rebaked);
        if (mode == 0) {
            reg.register_articulation(0, ks2);
        } else {
            reg.register_morphology(rebaked.morphology_hash, ks2);
        }
        {
            OwnedState st(solver.model());
            st.applied_tau[0] = 10.0f;
            StateView sv = st.view();
            CHECK(solver.step(sv, dt) == Status::Ok);
            CHECK_NEAR(st.qd[0], 0.05f, 1e-5);
            CHECK(reports.size() == 2u);
            CHECK(reports[1].passed);
        }
    }

    // 2. Live set_body_mass_properties, update_link_frames, update_joint_dofs, and set_options
    //    must all invalidate index-registered baked kernels too.
    {
        ModelData pend = build_small_3dof_chain();
        pend.finalize_integrated();
        Options opt;
        opt.iterations = 8;
        opt.angular_damping = 0.0f;

        BakedArticulationTape baked = bake_articulation(pend, opt, 0);
        SpecializationRegistry reg;
        reg.register_articulation(0, make_tape_backed_kernels(&baked));

        RefSolver baked_solver(pend, opt, Capacity{},
                               ContactStorageMode::Compatible,
                               ContactResponse::Immediate, &reg);
        RefSolver ref_solver(pend, opt, Capacity{},
                             ContactStorageMode::Compatible,
                             ContactResponse::Immediate, nullptr);

        // Live edit DOF armature & drive stiffness on joint 0.
        const int32_t dof0 = 0;
        const float new_arm = 0.5f;
        const float new_ke = 80.0f;
        CHECK(baked_solver.update_joint_dofs(&dof0, 1, &new_arm, &new_ke, nullptr, nullptr, nullptr) == Status::Ok);
        CHECK(ref_solver.update_joint_dofs(&dof0, 1, &new_arm, &new_ke, nullptr, nullptr, nullptr) == Status::Ok);

        // Live edit link frame on body 1.
        const int32_t body1 = 1;
        const Transformf shifted_xp(Vec3f(0.0f, 0.0f, -0.75f), Quatf::identity());
        CHECK(baked_solver.update_link_frames(&body1, 1, &shifted_xp, nullptr) == Status::Ok);
        CHECK(ref_solver.update_link_frames(&body1, 1, &shifted_xp, nullptr) == Status::Ok);

        // Live edit options (mass_matrix_relative_load).
        opt.mass_matrix_relative_load = 0.05f;
        baked_solver.set_options(opt);
        ref_solver.set_options(opt);

        OwnedState sb(baked_solver.model());
        sb.q[0] = 0.4f;
        sb.target_pos[0] = -0.2f;
        OwnedState sr = sb;
        StateView svb = sb.view();
        StateView svr = sr.view();
        for (int s = 0; s < 5; ++s) {
            CHECK(baked_solver.step(svb, dt) == Status::Ok);
            CHECK(ref_solver.step(svr, dt) == Status::Ok);
        }
        for (size_t i = 0; i < sb.q.size(); ++i) CHECK_NEAR(sb.q[i], sr.q[i], 1e-6);
        for (size_t i = 0; i < sb.qd.size(); ++i) CHECK_NEAR(sb.qd[i], sr.qd[i], 1e-6);
    }
}

// ── Test 6: P2 Regression — Verifier Checks All Solver-Relevant Contact Physics ─

enum class ContactCorruptionKind {
    DiscardCompliance,
    DiscardAdhesion,
    DiscardTorsion,
    DiscardStaticMu,
    DiscardAngularFriction,
};

Status corrupt_contact_physics_hook(StepContext& ctx, void* user_ctx) {
    const Status st = stages::collide_and_reduce(ctx, nullptr);
    if (st != Status::Ok) return st;
    const auto kind = *static_cast<const ContactCorruptionKind*>(user_ctx);
    for (ContactPoint& cp : ctx.ws.step_contacts) {
        switch (kind) {
            case ContactCorruptionKind::DiscardCompliance:
                cp.compliance_ke = 0.0f;
                cp.compliance_kd = 0.0f;
                break;
            case ContactCorruptionKind::DiscardAdhesion:
                cp.adhesion = 0.0f;
                break;
            case ContactCorruptionKind::DiscardTorsion:
                cp.torsion_radius = 0.0f;
                break;
            case ContactCorruptionKind::DiscardStaticMu:
                cp.static_mu = 0.0f;
                break;
            case ContactCorruptionKind::DiscardAngularFriction:
                cp.angular_friction = Vec2f::zero();
                break;
        }
    }
    return Status::Ok;
}

void test_p2_verifier_catches_discarded_contact_compliance_and_material_props() {
    std::printf("Running test_p2_verifier_catches_discarded_contact_compliance_and_material_props...\n");
    const float dt = 1.0f / 120.0f;

    const ContactCorruptionKind kinds[5] = {
        ContactCorruptionKind::DiscardCompliance,
        ContactCorruptionKind::DiscardAdhesion,
        ContactCorruptionKind::DiscardTorsion,
        ContactCorruptionKind::DiscardStaticMu,
        ContactCorruptionKind::DiscardAngularFriction,
    };

    for (ContactCorruptionKind kind : kinds) {
        ModelData model = build_single_free_box_model(/*ground_enabled=*/true, /*init_z=*/0.245f);
        Options opt;
        opt.iterations = 16;

        switch (kind) {
            case ContactCorruptionKind::DiscardCompliance:
                model.body_compliance_ke = {250.0f};
                model.body_compliance_kd = {10.0f};
                opt.contact_compliance = true;
                opt.friction_model = FrictionModel::Point;
                break;
            case ContactCorruptionKind::DiscardAdhesion:
                model.ground_adhesion = 15.0f;
                break;
            case ContactCorruptionKind::DiscardTorsion:
                model.ground_torsion_radius = 0.2f;
                break;
            case ContactCorruptionKind::DiscardStaticMu:
                break;
            case ContactCorruptionKind::DiscardAngularFriction:
                model.body_angular_friction = {Vec2f(0.15f, 0.05f)};
                model.ground_angular_friction = Vec2f(0.15f, 0.05f);
                break;
        }
        model.finalize_integrated();

        std::vector<VerificationReport> reports;
        SpecializationRegistry reg;
        ContactCorruptionKind local_kind = kind;
        reg.register_stage(StageId::CollideAndReduce, &corrupt_contact_physics_hook, &local_kind);
        reg.verifier.enabled = true;
        reg.verifier.abs_tol = 1e-5;
        reg.verifier.rel_tol = 1e-4;
        reg.verifier.abort_on_failure = true;
        reg.verifier.reports = &reports;

        RefSolver solver(model, opt, Capacity{},
                         ContactStorageMode::Compatible,
                         ContactResponse::Immediate, &reg);
        CHECK(solver.is_valid());
        OwnedState st(solver.model());
        StateView sv = st.view();
        CHECK(solver.step(sv, dt) == Status::InternalError);
        CHECK(reports.size() == 1u);
        if (!reports.empty()) {
            CHECK(reports[0].stage == StageId::CollideAndReduce);
            CHECK(!reports[0].passed);
            bool found_failed_diff = false;
            for (const auto& d : reports[0].diffs) {
                if (!d.passed) {
                    found_failed_diff = true;
                    break;
                }
            }
            CHECK(found_failed_diff);
        }
    }
}

void test_metal_world_codegen_and_c_abi() {
    std::printf("Running test_metal_world_codegen_and_c_abi...\n");
    const float dt = 1.0f / 120.0f;

    // Unconstrained single-world model: 2-link revolute chain + anisotropic free body.
    ModelData m;
    m.world_count = 1;
    m.articulation_count = 2;
    m.body_count = 3;
    m.joint_count = 3;
    m.coord_count = 9;
    m.dof_count = 8;
    m.is_uniform_world_layout = true;
    m.ground_enabled = false;

    m.world_art_start   = {0, 2};
    m.world_body_start  = {0, 3};
    m.world_joint_start = {0, 3};
    m.world_coord_start = {0, 9};
    m.world_dof_start   = {0, 8};

    m.art_joint_start  = {0, 2, 3};
    m.art_dof_start    = {0, 2, 8};
    m.art_world        = {0, 0};
    m.art_dof_count    = {2, 6};
    m.art_root_is_free = {0, 1};

    m.joint_type     = {static_cast<int32_t>(JointType::Revolute),
                        static_cast<int32_t>(JointType::Revolute),
                        static_cast<int32_t>(JointType::Free)};
    m.joint_parent   = {-1, 0, -1};
    m.joint_child    = {0, 1, 2};
    m.joint_ancestor = {-1, 0, -1};
    m.joint_q_start  = {0, 1, 2, 9};
    m.joint_qd_start = {0, 1, 2, 8};
    m.joint_art      = {0, 0, 1};
    m.joint_xp       = {Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity()),
                        Transformf(Vec3f(0.0f, 0.0f, -0.25f), Quatf::identity()),
                        Transformf(Vec3f(1.5f, 0.0f, 2.0f), Quatf::identity())};
    m.joint_xc       = {Transformf(Vec3f(0.0f, 0.0f, 0.15f), Quatf::identity()),
                        Transformf(Vec3f(0.0f, 0.0f, 0.12f), Quatf::identity()),
                        Transformf::identity()};
    m.joint_axis     = {Vec3f::unit(1), Vec3f::unit(1), Vec3f::zero()};
    m.joint_d6_linear_count = {0, 0, 0};
    m.joint_rest_q   = {Quatf::identity(), Quatf::identity(), Quatf::identity()};
    m.joint_dahl_eps_max = {0.0f, 0.0f, 0.0f};
    m.joint_dahl_tau = {0.0f, 0.0f, 0.0f};

    m.joint_dof_axis.assign(8, Vec3f::unit(1));
    m.armature = {0.04f, 0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    m.target_ke = {25.0f, 15.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    m.target_kd = {2.0f, 1.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    m.passive_stiffness.assign(8, 0.0f);
    m.passive_damping.assign(8, 0.0f);
    m.spring_reference.assign(8, 0.0f);
    m.joint_friction.assign(8, 0.0f);
    m.joint_friction_load_coeff.assign(8, 0.0f);
    m.effort_limit.assign(8, std::numeric_limits<float>::infinity());
    m.clamps_explicit_drive_effort.assign(8, 0);
    m.limit_lower.assign(8, -std::numeric_limits<float>::infinity());
    m.limit_upper.assign(8, std::numeric_limits<float>::infinity());
    m.velocity_limit.assign(8, std::numeric_limits<float>::infinity());

    m.body_mass = {1.4f, 0.9f, 1.8f};
    m.body_gravity_scale = {1.0f, 1.0f, 1.0f};
    m.body_angular_damping = {-1.0f, -1.0f, -1.0f};
    m.body_linear_damping = {0.0f, 0.0f, 0.0f};
    m.body_max_depenetration_speed.assign(3, 1.0e6f);
    m.body_kinematic = {0, 0, 0};
    m.body_max_linear_speed.assign(3, 0.0f);
    m.body_max_angular_speed.assign(3, 0.0f);
    m.body_inertia = {Vec3f(0.05f, 0.06f, 0.04f),
                      Vec3f(0.03f, 0.04f, 0.02f),
                      Vec3f(0.02f, 0.05f, 0.09f)};
    m.body_com = {Vec3f::zero(), Vec3f::zero(), Vec3f::zero()};
    m.body_shape.assign(3, ShapeDesc{});
    m.body_friction.assign(3, 0.5f);
    m.body_restitution.assign(3, 0.0f);
    m.body_world = {0, 0, 0};

    m.initial_q = {0.3f, -0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    m.initial_qd = {0.5f, -0.3f, 0.4f, 0.1f, -0.2f, 2.0f, -1.5f, 1.2f};
    m.initial_target_pos = {-0.2f, 0.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    m.initial_target_vel.assign(8, 0.0f);
    m.finalize_integrated();

    Options opt;
    RefSolver solver(m, opt);
    CHECK(solver.is_valid());

    // 1. Trace & evaluate world Metal dynamics tape (reverse L^T L Cholesky + v_hat).
    TraceTape dyn_tape = trace_world_metal_dynamics(solver.model(), opt, 0);
    CHECK(!dyn_tape.nodes().empty());
    CHECK(dyn_tape.input_slots().size() == 8u);
    CHECK(dyn_tape.output_slots().size() == 9u);

    OwnedState st(solver.model());
    st.applied_tau[0] = 0.6f;
    float grav[3] = {m.gravity.x, m.gravity.y, m.gravity.z};
    float dt_arr[1] = {dt};
    float rad[3] = {0.1f, 0.1f, 0.1f};
    const float* dyn_in[8] = {
        st.q.data(), st.qd.data(), st.target_pos.data(), st.target_vel.data(),
        st.applied_tau.data(), grav, dt_arr, rad};
    std::vector<float> body_q(24), body_com(12), art_origin(8), joint_s(48),
                       qd_work(8), v_hat(8), L_ltl(4 + 36), body_speed(3), body_motion(18);
    float* dyn_out[9] = {
        body_q.data(), body_com.data(), art_origin.data(), joint_s.data(),
        qd_work.data(), v_hat.data(), L_ltl.data(), body_speed.data(), body_motion.data()};
    dyn_tape.evaluate(dyn_in, dyn_out);

    // Compare against RefSolver step on the exact same unconstrained initial state.
    OwnedState ref_st = st;
    StateView sv = ref_st.view();
    CHECK(solver.step(sv, dt) == Status::Ok);

    // Check reverse Cholesky L^T L == H for articulation 0 (2x2) and articulation 1 (6x6).
    const auto& ws = solver.workspace();
    const float* H0 = ws.H.data();
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            float ltl = 0.0f;
            for (int k = std::max(r, c); k < 2; ++k) {
                ltl += L_ltl[static_cast<size_t>(k * 2 + r)] * L_ltl[static_cast<size_t>(k * 2 + c)];
            }
            CHECK_NEAR(ltl, H0[r * 2 + c], 1e-4);
        }
    }
    for (int d = 0; d < 8; ++d) {
        CHECK_NEAR(v_hat[static_cast<size_t>(d)], ws.v_hat[static_cast<size_t>(d)], 1e-4);
    }

    const std::string dyn_msl = emit_metal_dynamics_kernel(dyn_tape, "test_dyn_kernel");
    CHECK(dyn_msl.find("kernel void test_dyn_kernel") != std::string::npos);
    CHECK(dyn_msl.find("SteelBakedDynamicsParams") != std::string::npos);

    // 2. Trace & evaluate world Metal full-step tape (dynamics + integration).
    TraceTape full_tape = trace_world_metal_full_step(solver.model(), opt, 0);
    CHECK(!full_tape.nodes().empty());
    const float* full_in[7] = {
        st.q.data(), st.qd.data(), st.target_pos.data(), st.target_vel.data(),
        st.applied_tau.data(), grav, dt_arr};
    std::vector<float> q_next(9), qd_next(8);
    float* full_out[2] = {q_next.data(), qd_next.data()};
    full_tape.evaluate(full_in, full_out);
    for (size_t i = 0; i < 9; ++i) CHECK_NEAR(q_next[i], ref_st.q[i], 1e-4);
    for (size_t i = 0; i < 8; ++i) CHECK_NEAR(qd_next[i], ref_st.qd[i], 1e-4);

    const std::string full_msl = emit_metal_full_step_kernel(full_tape, "test_full_kernel");
    CHECK(full_msl.find("kernel void test_full_kernel") != std::string::npos);
    CHECK(full_msl.find("SteelBakedFullStepParams") != std::string::npos);

    // 3. Exercise C ABI wrappers directly.
    steel_ref_solver c_solver_handle;
    c_solver_handle.impl = std::make_unique<RefSolver>(m, opt);
    steel_ref_tape* c_dyn = steel_ref_trace_solver_world_metal_dynamics(&c_solver_handle, 0);
    CHECK(c_dyn != nullptr);
    if (c_dyn != nullptr) {
        const size_t n = steel_ref_tape_emit_metal_dynamics_kernel(c_dyn, "c_dyn_kernel", nullptr, 0);
        CHECK(n > 0u);
        std::string buf(n + 1, '\0');
        CHECK(steel_ref_tape_emit_metal_dynamics_kernel(c_dyn, "c_dyn_kernel", buf.data(), buf.size()) == n);
        CHECK(buf.find("kernel void c_dyn_kernel") != std::string::npos);
        steel_ref_tape_destroy(c_dyn);
    }
    steel_ref_tape* c_full = steel_ref_trace_solver_world_metal_full_step(&c_solver_handle, 0);
    CHECK(c_full != nullptr);
    if (c_full != nullptr) {
        const size_t n = steel_ref_tape_emit_metal_full_step_kernel(c_full, "c_full_kernel", nullptr, 0);
        CHECK(n > 0u);
        std::string buf(n + 1, '\0');
        CHECK(steel_ref_tape_emit_metal_full_step_kernel(c_full, "c_full_kernel", buf.data(), buf.size()) == n);
        CHECK(buf.find("kernel void c_full_kernel") != std::string::npos);
        steel_ref_tape_destroy(c_full);
    }

    // 4. Ineligible models (e.g. kinematic bodies or sleep enabled) return empty tapes cleanly.
    Options sleep_opt = opt;
    sleep_opt.sleep_enabled = true;
    CHECK(trace_world_metal_dynamics(solver.model(), sleep_opt, 0).outputs().empty());
    ModelData kin_m = m;
    kin_m.body_kinematic[2] = 1;
    CHECK(trace_world_metal_full_step(kin_m, opt, 0).outputs().empty());
}

// ── Tier 1–3 Compiler Tests ────────────────────────────────────────────────

ModelData build_constrained_4dof_chain() {
    ModelData m;
    m.world_count = 1;
    m.articulation_count = 1;
    m.body_count = 4;
    m.joint_count = 4;
    m.coord_count = 4;
    m.dof_count = 4;
    m.ground_enabled = false;

    m.world_art_start = {0, 1};
    m.world_body_start = {0, 4};
    m.world_joint_start = {0, 4};
    m.world_coord_start = {0, 4};
    m.world_dof_start = {0, 4};
    m.art_joint_start = {0, 4};
    m.art_dof_start = {0, 4};
    m.art_world = {0};
    m.art_dof_count = {4};
    m.art_root_is_free = {0};
    m.joint_q_start = {0, 1, 2, 3, 4};
    m.joint_qd_start = {0, 1, 2, 3, 4};
    m.joint_type = {
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
        static_cast<int32_t>(JointType::Revolute),
    };
    m.joint_parent = {-1, 0, 1, 2};
    m.joint_child = {0, 1, 2, 3};
    m.joint_ancestor = {-1, 0, 1, 2};
    m.joint_art = {0, 0, 0, 0};
    m.joint_xp = {
        Transformf(Vec3f(0.0f, 0.0f, 2.0f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -0.35f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -0.32f), Quatf::identity()),
        Transformf(Vec3f(0.0f, 0.0f, -0.30f), Quatf::identity()),
    };
    m.joint_xc.assign(4, Transformf::identity());
    // Include an arbitrary unit-length non-cardinal axis (0.6, 0.8, 0) on joint 1!
    m.joint_axis = {Vec3f(0.0f, 1.0f, 0.0f), Vec3f(0.6f, 0.8f, 0.0f), Vec3f(1.0f, 0.0f, 0.0f), Vec3f(0.0f, -1.0f, 0.0f)};
    m.joint_dof_axis = m.joint_axis;
    m.armature = {0.03f, 0.02f, 0.02f, 0.01f};
    m.target_ke = {120.0f, 100.0f, 80.0f, 60.0f};
    m.target_kd = {10.0f, 8.0f, 6.0f, 5.0f};
    m.effort_limit = {8.0f, 6.0f, 5.0f, 4.0f};
    m.velocity_limit = {3.0f, 3.0f, 4.0f, 4.0f};
    m.limit_lower = {-1.1f, -1.0f, -1.2f, -1.2f};
    m.limit_upper = {1.1f, 1.0f, 1.2f, 1.2f};
    m.passive_damping = {0.15f, 0.12f, 0.1f, 0.08f};
    m.body_mass = {1.4f, 1.1f, 0.9f, 0.7f};
    m.body_inertia = {
        Vec3f(0.06f, 0.07f, 0.05f), Vec3f(0.05f, 0.05f, 0.04f),
        Vec3f(0.04f, 0.04f, 0.03f), Vec3f(0.03f, 0.03f, 0.02f),
    };
    m.body_com = {
        Vec3f(0.0f, 0.0f, -0.15f), Vec3f(0.0f, 0.0f, -0.14f),
        Vec3f(0.0f, 0.0f, -0.12f), Vec3f(0.0f, 0.0f, -0.10f),
    };
    m.body_shape.assign(4, ShapeDesc{ShapeType::None, Vec3f::zero()});
    m.body_world.assign(4, 0);
    m.initial_q = {0.35f, -0.4f, 0.25f, -0.2f};
    m.initial_qd = {0.8f, -1.2f, 0.6f, -0.5f};
    m.initial_target_pos = {-0.2f, 0.3f, -0.15f, 0.25f};
    m.initial_target_vel = {0.0f, 0.0f, 0.0f, 0.0f};
    m.finalize_integrated();
    return m;
}

ModelData build_30dof_branched_tree() {
    // 6-DOF free base + 4 limbs x 6 revolute joints = 30 DOFs, 25 bodies/joints, 31 coords.
    ModelData m;
    const int32_t nb = 1 + 4 * 6;
    const int32_t nq = 7 + 4 * 6;
    const int32_t nd = 6 + 4 * 6;
    m.world_count = 1;
    m.articulation_count = 1;
    m.body_count = nb;
    m.joint_count = nb;
    m.coord_count = nq;
    m.dof_count = nd;
    m.ground_enabled = false;
    m.world_art_start = {0, 1};
    m.world_body_start = {0, nb};
    m.world_joint_start = {0, nb};
    m.world_coord_start = {0, nq};
    m.world_dof_start = {0, nd};
    m.art_joint_start = {0, nb};
    m.art_dof_start = {0, nd};
    m.art_world = {0};
    m.art_dof_count = {nd};
    m.art_root_is_free = {1};

    m.joint_type.resize(static_cast<size_t>(nb));
    m.joint_parent.resize(static_cast<size_t>(nb));
    m.joint_child.resize(static_cast<size_t>(nb));
    m.joint_ancestor.resize(static_cast<size_t>(nb));
    m.joint_art.assign(static_cast<size_t>(nb), 0);
    m.joint_xp.assign(static_cast<size_t>(nb), Transformf::identity());
    m.joint_xc.assign(static_cast<size_t>(nb), Transformf::identity());
    m.joint_axis.assign(static_cast<size_t>(nb), Vec3f::unit(1));
    m.joint_q_start.resize(static_cast<size_t>(nb + 1));
    m.joint_qd_start.resize(static_cast<size_t>(nb + 1));
    m.joint_dof_axis.assign(static_cast<size_t>(nd), Vec3f::unit(1));
    m.armature.assign(static_cast<size_t>(nd), 0.01f);
    m.passive_damping.assign(static_cast<size_t>(nd), 0.1f);
    m.body_mass.assign(static_cast<size_t>(nb), 0.7f);
    m.body_inertia.assign(static_cast<size_t>(nb), Vec3f(0.015f, 0.015f, 0.01f));
    m.body_com.assign(static_cast<size_t>(nb), Vec3f(0.0f, 0.0f, -0.1f));
    m.body_shape.assign(static_cast<size_t>(nb), ShapeDesc{ShapeType::None, Vec3f::zero()});
    m.body_world.assign(static_cast<size_t>(nb), 0);

    m.joint_type[0] = static_cast<int32_t>(JointType::Free);
    m.joint_parent[0] = -1;
    m.joint_child[0] = 0;
    m.joint_ancestor[0] = -1;
    m.joint_q_start[0] = 0;
    m.joint_qd_start[0] = 0;
    m.body_mass[0] = 5.0f;
    m.body_inertia[0] = Vec3f(0.12f, 0.10f, 0.08f);
    m.body_com[0] = Vec3f::zero();

    const Vec3f anchors[4] = {
        Vec3f(0.15f, 0.15f, 0.0f), Vec3f(0.15f, -0.15f, 0.0f),
        Vec3f(-0.15f, 0.15f, 0.0f), Vec3f(-0.15f, -0.15f, 0.0f),
    };
    int32_t jcur = 1, qcur = 7, dcur = 6;
    for (int limb = 0; limb < 4; ++limb) {
        int32_t parent = 0;
        for (int seg = 0; seg < 6; ++seg) {
            const size_t ju = static_cast<size_t>(jcur);
            m.joint_type[ju] = static_cast<int32_t>(JointType::Revolute);
            m.joint_parent[ju] = parent;
            m.joint_child[ju] = jcur;
            m.joint_ancestor[ju] = parent;
            m.joint_xp[ju] = Transformf(seg == 0 ? anchors[limb] : Vec3f(0.0f, 0.0f, -0.2f), Quatf::identity());
            m.joint_axis[ju] = (seg % 2 == 0) ? Vec3f::unit(1) : Vec3f::unit(0);
            m.joint_dof_axis[static_cast<size_t>(dcur)] = m.joint_axis[ju];
            m.joint_q_start[ju] = qcur;
            m.joint_qd_start[ju] = dcur;
            parent = jcur;
            ++jcur;
            ++qcur;
            ++dcur;
        }
    }
    m.joint_q_start[static_cast<size_t>(nb)] = qcur;
    m.joint_qd_start[static_cast<size_t>(nb)] = dcur;

    m.initial_q.assign(static_cast<size_t>(nq), 0.0f);
    m.initial_q[2] = 1.5f;
    m.initial_q[6] = 1.0f;
    for (int32_t i = 7; i < nq; ++i) {
        m.initial_q[static_cast<size_t>(i)] = 0.2f * std::sin(static_cast<float>(i));
    }
    m.initial_qd.assign(static_cast<size_t>(nd), 0.0f);
    for (int32_t i = 0; i < nd; ++i) {
        m.initial_qd[static_cast<size_t>(i)] = 0.15f * std::cos(static_cast<float>(i));
    }
    m.initial_target_pos.assign(static_cast<size_t>(nd), 0.0f);
    m.initial_target_vel.assign(static_cast<size_t>(nd), 0.0f);
    m.finalize_integrated();
    return m;
}

void test_tier1_algebraic_rewrites_and_intrinsics() {
    std::printf("Running test_tier1_algebraic_rewrites_and_intrinsics...\n");

    // 1. Direct rewrite unit tests: rsqrt, sin^2+cos^2=1, constant reassociation, div-by-const, sincos
    TraceTape tape;
    {
        TraceTape::Scope scope(tape);
        const uint32_t s_in = tape.add_input_slot("x", 2u);
        const uint32_t s_out = tape.add_output_slot("y", 4u);
        const TraceScalar x = TraceScalar::input(s_in, 0u);
        const TraceScalar angle = TraceScalar::input(s_in, 1u);

        // y0 = 1 / sqrt(x) -> Rsqrt(x)
        const TraceScalar y0 = TraceScalar(1.0) / ops::sqrt(x);
        // y1 = (0.6*sin(angle))^2 + (0.8*sin(angle))^2 + cos(angle)^2 -> constant 1.0!
        const TraceScalar sa = ops::sin(angle);
        const TraceScalar ca = ops::cos(angle);
        const TraceScalar y1 = (TraceScalar(0.6) * sa) * (TraceScalar(0.6) * sa) +
                               (TraceScalar(0.8) * sa) * (TraceScalar(0.8) * sa) +
                               ca * ca;
        // y2 = ((x * 2.0) * 3.0) / 4.0 + (3.0 * x + 5.0 * x) -> 9.5 * x
        const TraceScalar y2 = ((x * TraceScalar(2.0)) * TraceScalar(3.0)) / TraceScalar(4.0) +
                               (TraceScalar(3.0) * x + TraceScalar(5.0) * x);
        // y3 = sin(angle) + 2*cos(angle) -> fused sincos in MetalSL
        const TraceScalar y3 = sa + TraceScalar(2.0) * ca;

        tape.record_output(s_out, 0u, y0.id);
        tape.record_output(s_out, 1u, y1.id);
        tape.record_output(s_out, 2u, y2.id);
        tape.record_output(s_out, 3u, y3.id);
        tape.compact_dce();
    }

    // Verify y1 folded completely to Const(1.0)!
    CHECK(tape.nodes()[tape.outputs()[1].node_id].op == TraceOp::Const);
    CHECK_NEAR(tape.nodes()[tape.outputs()[1].node_id].imm, 1.0, 1e-12);

    // Verify Rsqrt node exists and MetalSL emits both rsqrt() and sincos()
    bool has_rsqrt = false;
    for (const auto& n : tape.nodes()) {
        if (n.op == TraceOp::Rsqrt) has_rsqrt = true;
    }
    CHECK(has_rsqrt);

    CodegenOptions msl_opts;
    msl_opts.function_name = "rewrite_test";
    msl_opts.target = CodegenTarget::MetalSL;
    const std::string msl = emit_kernel(tape, msl_opts);
    CHECK(msl.find("rsqrt(") != std::string::npos);
    CHECK(msl.find("sincos(") != std::string::npos);

    // Evaluate concrete values and verify exact parity
    float xin[2] = {4.0f, 0.73f};
    float yout[4] = {};
    const float* ins[1] = {xin};
    float* outs[1] = {yout};
    tape.evaluate(ins, outs);
    CHECK_NEAR(yout[0], 0.5f, 1e-6);
    CHECK_NEAR(yout[1], 1.0f, 1e-6);
    CHECK_NEAR(yout[2], 9.5f * 4.0f, 1e-5);
    CHECK_NEAR(yout[3], std::sin(0.73f) + 2.0f * std::cos(0.73f), 1e-6);

    // 2. Verify cardinal unit-axis single-joint revolute FK has ZERO sqrt AND ZERO rsqrt
    //    (sin^2+cos^2=1 folds exactly within 1e-12), and 4-DOF chain FK has ZERO sqrt and
    //    eliminates all redundant identity/idempotent normalizations (joint 1 uses float32 (0.6f,0.8f,0)
    //    whose double-precision squared norm differs from 1.0 by 4.77e-8 > 1e-12, so it is NOT snapped).
    {
        ModelData single;
        single.world_count = 1; single.articulation_count = 1; single.body_count = 1;
        single.joint_count = 1; single.coord_count = 1; single.dof_count = 1;
        single.world_art_start = {0, 1}; single.world_body_start = {0, 1};
        single.world_joint_start = {0, 1}; single.world_coord_start = {0, 1}; single.world_dof_start = {0, 1};
        single.art_joint_start = {0, 1}; single.art_dof_start = {0, 1};
        single.art_world = {0}; single.art_dof_count = {1}; single.art_root_is_free = {0};
        single.joint_q_start = {0, 1}; single.joint_qd_start = {0, 1};
        single.joint_type = {static_cast<int32_t>(JointType::Revolute)};
        single.joint_parent = {-1}; single.joint_child = {0}; single.joint_ancestor = {-1}; single.joint_art = {0};
        single.joint_xp = {Transformf(Vec3f(0.0f, 0.0f, 1.0f), Quatf::identity())};
        single.joint_xc = {Transformf::identity()};
        single.joint_axis = {Vec3f(0.0f, 1.0f, 0.0f)};
        single.joint_dof_axis = single.joint_axis;
        single.body_mass = {1.0f}; single.body_inertia = {Vec3f(0.05f, 0.05f, 0.05f)};
        single.body_com = {Vec3f(0.0f, 0.0f, -0.1f)};
        single.body_shape = {ShapeDesc{ShapeType::None, Vec3f::zero()}};
        single.body_world = {0};
        single.initial_q = {0.3f}; single.initial_qd = {0.0f};
        single.initial_target_pos = {0.0f}; single.initial_target_vel = {0.0f};
        single.finalize_integrated();
        const TraceTape fk1 = trace_articulation_fk(single, 0);
        size_t s1 = 0, r1 = 0;
        for (const auto& n : fk1.nodes()) {
            if (n.op == TraceOp::Sqrt) ++s1;
            if (n.op == TraceOp::Rsqrt) ++r1;
        }
        CHECK(s1 == 0u);
        CHECK(r1 == 0u);
    }
    const ModelData chain = build_constrained_4dof_chain();
    const TraceTape fk = trace_articulation_fk(chain, 0);
    size_t sqrt_count = 0, rsqrt_count = 0;
    for (const auto& n : fk.nodes()) {
        if (n.op == TraceOp::Sqrt) ++sqrt_count;
        if (n.op == TraceOp::Rsqrt) ++rsqrt_count;
    }
    CHECK(sqrt_count == 0u);
    CHECK(rsqrt_count <= 4u);
}

void test_tier1_dynamic_parameter_masks() {
    std::printf("Running test_tier1_dynamic_parameter_masks...\n");
    const ModelData base_m = build_constrained_4dof_chain();
    Options opt;
    opt.iterations = 8;

    BakeConfig cfg;
    cfg.use_reverse_cholesky = true;
    cfg.loop_rolled_pgs = true;
    cfg.dynamic_mask = BAKE_DYNAMIC_MASS_INERTIA | BAKE_DYNAMIC_DRIVES | BAKE_DYNAMIC_DAMPING;

    const TraceTape dyn_tape = trace_world_full_step(base_m, opt, 0, cfg);
    CHECK(dyn_tape.input_slots().size() == 13u);  // 7 standard + mass, inertia, ke, kd, effort, damping

    // Test two distinct domain-randomized parameter sets against concrete RefSolver instances!
    const float mass_scales[2] = {0.6f, 2.3f};
    const float gain_scales[2] = {0.5f, 1.8f};
    const float damp_scales[2] = {0.4f, 2.5f};
    const float dt = 0.004f;
    const float grav[3] = {0.0f, 0.0f, -9.81f};

    for (int trial = 0; trial < 2; ++trial) {
        ModelData mod = base_m;
        for (int i = 0; i < 4; ++i) {
            mod.body_mass[static_cast<size_t>(i)] *= mass_scales[trial];
            mod.body_inertia[static_cast<size_t>(i)] = mod.body_inertia[static_cast<size_t>(i)] * mass_scales[trial];
            mod.target_ke[static_cast<size_t>(i)] *= gain_scales[trial];
            mod.target_kd[static_cast<size_t>(i)] *= gain_scales[trial];
            mod.effort_limit[static_cast<size_t>(i)] *= gain_scales[trial];
            mod.passive_damping[static_cast<size_t>(i)] *= damp_scales[trial];
        }
        mod.finalize_integrated();

        RefSolver ref(mod, opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        std::vector<float> flat_inertia(12);
        for (int i = 0; i < 4; ++i) {
            flat_inertia[static_cast<size_t>(3 * i + 0)] = mod.body_inertia[static_cast<size_t>(i)].x;
            flat_inertia[static_cast<size_t>(3 * i + 1)] = mod.body_inertia[static_cast<size_t>(i)].y;
            flat_inertia[static_cast<size_t>(3 * i + 2)] = mod.body_inertia[static_cast<size_t>(i)].z;
        }
        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(4, 0.0f);
        const float* ins[13] = {
            mod.initial_q.data(),
            mod.initial_qd.data(),
            mod.initial_target_pos.data(),
            mod.initial_target_vel.data(),
            zero_tau.data(),
            grav,
            dt_arr,
            mod.body_mass.data(),
            flat_inertia.data(),
            mod.target_ke.data(),
            mod.target_kd.data(),
            mod.effort_limit.data(),
            mod.passive_damping.data(),
        };
        float q_out[4] = {};
        float qd_out[4] = {};
        float* outs[2] = {q_out, qd_out};
        dyn_tape.evaluate(ins, outs);

        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 2e-5);
            CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 1e-4);
        }
    }

    // 2. BAKE_DYNAMIC_DRIVES | BAKE_DYNAMIC_LIMITS: hit joint & velocity limits, plus zeroed
    //    runtime gains (target_ke=target_kd=0) and zeroed runtime velocity_limit (must NOT freeze!).
    {
        BakeConfig lim_cfg;
        lim_cfg.use_reverse_cholesky = true;
        lim_cfg.loop_rolled_pgs = true;
        lim_cfg.dynamic_mask = BAKE_DYNAMIC_DRIVES | BAKE_DYNAMIC_LIMITS;

        const TraceTape lim_tape = trace_world_full_step(base_m, opt, 0, lim_cfg);
        CHECK(lim_tape.input_slots().size() == 13u);  // 7 standard + ke, kd, effort, lo, hi, vlim

        for (int case_id = 0; case_id < 3; ++case_id) {
            ModelData mod = base_m;
            if (case_id == 0) {
                // Tighten limits so q[0] hits upper limit and qd[1] hits velocity limit.
                mod.limit_lower = {-0.25f, -0.35f, -0.5f, -0.5f};
                mod.limit_upper = {0.25f, 0.35f, 0.5f, 0.5f};
                mod.velocity_limit = {1.2f, 0.8f, 2.0f, 2.0f};
                mod.initial_q = {0.32f, -0.38f, 0.25f, -0.2f};
                mod.initial_qd = {2.5f, -2.5f, 1.5f, -1.0f};
            } else if (case_id == 1) {
                // Zero runtime drive gains on DOF 0 -> drive row inactive, VelocityLimit + prescale active.
                mod.target_ke[0] = 0.0f;
                mod.target_kd[0] = 0.0f;
                mod.velocity_limit = {1.5f, 3.0f, 4.0f, 4.0f};
                mod.initial_qd = {4.5f, -1.2f, 0.6f, -0.5f};
            } else {
                // Zero runtime velocity_limit on DOF 0 -> disables velocity clamp (must NOT freeze to 0!).
                mod.velocity_limit[0] = 0.0f;
                mod.initial_qd = {4.5f, -1.2f, 0.6f, -0.5f};
            }
            mod.finalize_integrated();

            RefSolver ref(mod, opt);
            OwnedState st(ref.model());
            StateView sv = st.view();
            CHECK(ref.step(sv, dt) == Status::Ok);

            float dt_arr[1] = {dt};
            std::vector<float> zero_tau(4, 0.0f);
            const float* ins[13] = {
                mod.initial_q.data(),
                mod.initial_qd.data(),
                mod.initial_target_pos.data(),
                mod.initial_target_vel.data(),
                zero_tau.data(),
                grav,
                dt_arr,
                mod.target_ke.data(),
                mod.target_kd.data(),
                mod.effort_limit.data(),
                mod.limit_lower.data(),
                mod.limit_upper.data(),
                mod.velocity_limit.data(),
            };
            float q_out[4] = {};
            float qd_out[4] = {};
            float* outs[2] = {q_out, qd_out};
            lim_tape.evaluate(ins, outs);

            for (int i = 0; i < 4; ++i) {
                CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 2e-5);
                CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 1e-4);
            }
            if (case_id == 2) {
                // Ensure DOF 0 was not frozen to 0 when runtime velocity_limit == 0!
                CHECK(std::fabs(qd_out[0]) > 1.0f);
            }
        }
    }

    // 3. Explicit passive stiffness > 0 with BAKE_DYNAMIC_DAMPING (P0-2 bug 1 regression).
    {
        ModelData spring_m = base_m;
        spring_m.passive_stiffness = {35.0f, 25.0f, 18.0f, 12.0f};
        spring_m.spring_reference = {0.1f, -0.15f, 0.2f, -0.05f};
        spring_m.finalize_integrated();

        BakeConfig damp_cfg;
        damp_cfg.dynamic_mask = BAKE_DYNAMIC_DAMPING;
        const TraceTape damp_tape = trace_world_full_step(spring_m, opt, 0, damp_cfg);

        ModelData mod = spring_m;
        mod.passive_damping = {0.4f, 0.25f, 0.3f, 0.15f};
        mod.finalize_integrated();

        RefSolver ref(mod, opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(4, 0.0f);
        const float* ins[8] = {
            mod.initial_q.data(), mod.initial_qd.data(),
            mod.initial_target_pos.data(), mod.initial_target_vel.data(),
            zero_tau.data(), grav, dt_arr, mod.passive_damping.data(),
        };
        float q_out[4] = {}, qd_out[4] = {};
        float* outs[2] = {q_out, qd_out};
        damp_tape.evaluate(ins, outs);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 2e-5);
            CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 1e-4);
        }
    }

    // 4. Clamped explicit drives (`clamps_explicit_drive_effort = 1`) with and without
    //    `scale_saturated_drives` + dynamic `effort_limit` (P0-2 bug 3 regression).
    for (bool scale_sat : {false, true}) {
        ModelData clamp_m = base_m;
        clamp_m.clamps_explicit_drive_effort = {1, 1, 1, 1};
        clamp_m.target_ke = {400.0f, 350.0f, 300.0f, 250.0f};
        clamp_m.target_kd = {20.0f, 15.0f, 12.0f, 10.0f};
        clamp_m.effort_limit = {4.0f, 3.0f, 2.5f, 2.0f};
        clamp_m.initial_target_pos = {-0.8f, 0.9f, -0.7f, 0.8f};
        clamp_m.finalize_integrated();

        Options clamp_opt = opt;
        clamp_opt.scale_saturated_drives = scale_sat;

        BakeConfig drv_cfg;
        drv_cfg.dynamic_mask = BAKE_DYNAMIC_DRIVES;
        const TraceTape drv_tape = trace_world_full_step(clamp_m, clamp_opt, 0, drv_cfg);

        ModelData mod = clamp_m;
        mod.target_ke = {500.0f, 420.0f, 340.0f, 280.0f};
        mod.effort_limit = {2.5f, 2.0f, 1.8f, 1.5f};  // Strongly saturating!
        mod.finalize_integrated();

        RefSolver ref(mod, clamp_opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(4, 0.0f);
        const float* ins[10] = {
            mod.initial_q.data(), mod.initial_qd.data(),
            mod.initial_target_pos.data(), mod.initial_target_vel.data(),
            zero_tau.data(), grav, dt_arr,
            mod.target_ke.data(), mod.target_kd.data(), mod.effort_limit.data(),
        };
        float q_out[4] = {}, qd_out[4] = {};
        float* outs[2] = {q_out, qd_out};
        drv_tape.evaluate(ins, outs);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 2e-5);
            CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 1e-4);
        }
    }

    // 5. Unbounded revolute drive 2*pi angle wrapping (`|target_pos - q| > pi`) with
    //    BAKE_DYNAMIC_DRIVES (P0-2 bug 2 regression).
    {
        ModelData wrap_m = base_m;
        wrap_m.effort_limit.assign(4, std::numeric_limits<float>::infinity());
        wrap_m.clamps_explicit_drive_effort.assign(4, 0);
        wrap_m.limit_lower.assign(4, -std::numeric_limits<float>::infinity());
        wrap_m.limit_upper.assign(4, std::numeric_limits<float>::infinity());
        wrap_m.velocity_limit.assign(4, std::numeric_limits<float>::infinity());
        wrap_m.initial_q = {2.8f, -2.9f, 3.0f, -2.7f};
        wrap_m.initial_target_pos = {-2.9f, 2.8f, -2.8f, 2.9f};
        wrap_m.finalize_integrated();

        BakeConfig wrap_cfg;
        wrap_cfg.dynamic_mask = BAKE_DYNAMIC_DRIVES;
        const TraceTape wrap_tape = trace_world_full_step(wrap_m, opt, 0, wrap_cfg);

        ModelData mod = wrap_m;
        mod.target_ke = {90.0f, 70.0f, 50.0f, 40.0f};
        mod.target_kd = {6.0f, 5.0f, 4.0f, 3.0f};
        mod.finalize_integrated();

        RefSolver ref(mod, opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(4, 0.0f);
        const float* ins[10] = {
            mod.initial_q.data(), mod.initial_qd.data(),
            mod.initial_target_pos.data(), mod.initial_target_vel.data(),
            zero_tau.data(), grav, dt_arr,
            mod.target_ke.data(), mod.target_kd.data(), mod.effort_limit.data(),
        };
        float q_out[4] = {}, qd_out[4] = {};
        float* outs[2] = {q_out, qd_out};
        wrap_tape.evaluate(ins, outs);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 2e-5);
            CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 1e-4);
        }
    }

    // 6. Dynamic mass/inertia on an anisotropic free body with mass_matrix_relative_load > 0
    //    (verifies trace_world_full_step gyroscopic parity!).
    {
        ModelData free_m = build_single_free_box_model(/*ground_enabled=*/false, /*init_z=*/2.0f);
        const Quatf q0 = Quatf::from_axis_angle(normalized(Vec3f(1.0f, -0.5f, 0.7f)), 0.85f);
        free_m.initial_q = {0.2f, -0.1f, 2.0f, q0.x, q0.y, q0.z, q0.w};
        free_m.initial_qd = {0.4f, -0.3f, 0.2f, 3.2f, -2.4f, 2.8f};
        free_m.body_mass = {2.0f};
        free_m.body_inertia = {Vec3f(0.10f, 0.25f, 0.45f)};
        free_m.finalize_integrated();

        Options gyro_opt = opt;
        gyro_opt.mass_matrix_relative_load = 0.04f;

        BakeConfig mi_cfg;
        mi_cfg.use_reverse_cholesky = true;
        mi_cfg.dynamic_mask = BAKE_DYNAMIC_MASS_INERTIA;
        const TraceTape full_tape = trace_world_full_step(free_m, gyro_opt, 0, mi_cfg);

        ModelData mod = free_m;
        mod.body_mass = {3.5f};
        mod.body_inertia = {Vec3f(0.06f, 0.22f, 0.52f)};  // Strong anisotropy!
        mod.finalize_integrated();

        RefSolver ref(mod, gyro_opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(6, 0.0f);
        const float flat_I[3] = {mod.body_inertia[0].x, mod.body_inertia[0].y, mod.body_inertia[0].z};
        const float* ins[9] = {
            mod.initial_q.data(), mod.initial_qd.data(),
            mod.initial_target_pos.data(), mod.initial_target_vel.data(),
            zero_tau.data(), grav, dt_arr,
            mod.body_mass.data(), flat_I,
        };
        float q_out[7] = {}, qd_out[6] = {};
        float* full_outs[2] = {q_out, qd_out};
        full_tape.evaluate(ins, full_outs);
        for (int i = 0; i < 7; ++i) CHECK_NEAR(q_out[i], st.q[static_cast<size_t>(i)], 5e-5);
        for (int i = 0; i < 6; ++i) CHECK_NEAR(qd_out[i], st.qd[static_cast<size_t>(i)], 2e-4);
    }

    // 7. Cable joint (`JointType::Cable`) material linearization with BAKE_DYNAMIC_DAMPING
    //    (P0-2 bug 4 regression).
    {
        ModelData cable_scene = build_heterogeneous_3world_scene();
        cable_scene.finalize_integrated();
        BakeConfig cab_cfg;
        cab_cfg.use_reverse_cholesky = false;
        cab_cfg.dynamic_mask = BAKE_DYNAMIC_DAMPING;

        const TraceTape cab_tape = trace_articulation_free_dynamics(cable_scene, opt, 2, cab_cfg);
        ModelData mod = cable_scene;
        const int32_t d0 = mod.art_dof_start[2];
        const int32_t nd_cab = mod.art_dof_count[2];
        for (int32_t i = 0; i < nd_cab; ++i) {
            mod.passive_damping[static_cast<size_t>(d0 + i)] *= 1.7f;
        }
        mod.finalize_integrated();

        RefSolver ref(mod, opt);
        OwnedState st(ref.model());
        StateView sv = st.view();
        CHECK(ref.prepare_step(sv, dt) == Status::Ok);

        const int32_t j0 = mod.art_joint_start[2];
        const int32_t q0 = mod.joint_q_start[static_cast<size_t>(j0)];
        float dt_arr[1] = {dt};
        std::vector<float> zero_tau(static_cast<size_t>(nd_cab), 0.0f);
        const float* ins[8] = {
            mod.initial_q.data() + q0,
            mod.initial_qd.data() + d0,
            mod.initial_target_pos.data() + d0,
            mod.initial_target_vel.data() + d0,
            zero_tau.data(),
            grav,
            dt_arr,
            mod.passive_damping.data() + d0,
        };
        std::vector<float> pos(9), rot(12), com(9), H(static_cast<size_t>(nd_cab * nd_cab)),
            L(static_cast<size_t>(nd_cab * nd_cab)), tau(static_cast<size_t>(nd_cab)),
            vhat(static_cast<size_t>(nd_cab));
        float* outs[7] = {pos.data(), rot.data(), com.data(), H.data(), L.data(), tau.data(), vhat.data()};
        cab_tape.evaluate(ins, outs);

        const auto& ws = ref.workspace();
        for (int32_t i = 0; i < nd_cab; ++i) {
            CHECK_NEAR(vhat[static_cast<size_t>(i)], ws.v_hat[static_cast<size_t>(d0 + i)], 2e-4);
        }
    }
}

void test_tier2_structured_loop_rolled_pgs_and_opaque_calls() {
    std::printf("Running test_tier2_structured_loop_rolled_pgs_and_opaque_calls...\n");

    // 1. Rolled PGS vs Unrolled PGS vs Concrete RefSolver
    const ModelData m = build_constrained_4dof_chain();
    Options opt;
    opt.iterations = 16;

    BakeConfig cfg_unrolled;
    cfg_unrolled.loop_rolled_pgs = false;
    BakeConfig cfg_rolled;
    cfg_rolled.loop_rolled_pgs = true;

    const TraceTape unrolled = trace_world_full_step(m, opt, 0, cfg_unrolled);
    const TraceTape rolled = trace_world_full_step(m, opt, 0, cfg_rolled);
    const TraceTapeStats su = compute_tape_stats(unrolled);
    const TraceTapeStats sr = compute_tape_stats(rolled);

    CHECK(su.loop_count == 0u);
    CHECK(sr.loop_count == 1u);
    CHECK(sr.total_nodes + sr.loop_body_nodes < su.total_nodes / 2u);

    // Verify rolled emits a real `for (` loop in MetalSL and C++20
    const std::string msl = emit_metal_batched_world_step(rolled, "chain4_rolled", 4, 4, true);
    CHECK(msl.find("for (uint lp0_it = 0u; lp0_it < 16u; ++lp0_it)") != std::string::npos);
    CHECK(std::count(msl.begin(), msl.end(), '{') == std::count(msl.begin(), msl.end(), '}'));

    // Multi-step rollout parity (20 steps, threading row-indexed positionLambda across steps)
    CHECK(rolled.input_slots().size() == 8u);
    CHECK(rolled.output_slots().size() == 3u);
    CHECK(unrolled.input_slots().size() == 8u);
    CHECK(unrolled.output_slots().size() == 3u);
    const size_t n_warm = rolled.input_slots()[7].size;
    CHECK(n_warm == 12u);  // 8 finite limit rows + 4 drive rows

    RefSolver ref(m, opt);
    OwnedState st_ref(ref.model());
    std::vector<float> q_roll = m.initial_q, qd_roll = m.initial_qd, lam_roll(n_warm, 0.0f);
    std::vector<float> q_unr = m.initial_q, qd_unr = m.initial_qd, lam_unr(n_warm, 0.0f);
    std::vector<float> q_tmp(4), qd_tmp(4), lam_tmp(n_warm, 0.0f), atau(4, 0.0f);
    const float grav[3] = {0.0f, 0.0f, -9.81f};
    const float dt = 0.004f;
    float dt_arr[1] = {dt};

    for (int step = 0; step < 20; ++step) {
        StateView sv = st_ref.view();
        CHECK(ref.step(sv, dt) == Status::Ok);

        const float* in_r[8] = {q_roll.data(), qd_roll.data(), m.initial_target_pos.data(),
                                m.initial_target_vel.data(), atau.data(), grav, dt_arr, lam_roll.data()};
        float* out_r[3] = {q_tmp.data(), qd_tmp.data(), lam_tmp.data()};
        rolled.evaluate(in_r, out_r);
        q_roll = q_tmp;
        qd_roll = qd_tmp;
        lam_roll = lam_tmp;

        const float* in_u[8] = {q_unr.data(), qd_unr.data(), m.initial_target_pos.data(),
                                m.initial_target_vel.data(), atau.data(), grav, dt_arr, lam_unr.data()};
        float* out_u[3] = {q_tmp.data(), qd_tmp.data(), lam_tmp.data()};
        unrolled.evaluate(in_u, out_u);
        q_unr = q_tmp;
        qd_unr = qd_tmp;
        lam_unr = lam_tmp;
    }
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(q_roll[static_cast<size_t>(i)], q_unr[static_cast<size_t>(i)], 1e-6);
        CHECK_NEAR(qd_roll[static_cast<size_t>(i)], qd_unr[static_cast<size_t>(i)], 1e-6);
        CHECK_NEAR(q_roll[static_cast<size_t>(i)], st_ref.q[static_cast<size_t>(i)], 5e-5);
        CHECK_NEAR(qd_roll[static_cast<size_t>(i)], st_ref.qd[static_cast<size_t>(i)], 2e-4);
    }

    // 1b. State that actively hits BOTH joint position limits AND mixed finite/infinite velocity
    //     limits (verifies P1-1 uniform prescaling across infinite-vlim DOFs + rolled/unrolled PGS!).
    {
        ModelData lim_m = build_constrained_4dof_chain();
        // DOF 0: non-row-driven (effort_limit = +inf) with finite velocity_limit = 1.5 -> triggers prescale!
        // DOF 1: non-row-driven with INFINITE velocity_limit -> must STILL be scaled uniformly by scale!
        // DOF 2: violates upper position limit (q=0.35 > upper=0.25) -> hits JointLimit row!
        // DOF 3: finite-effort drive with velocity_limit = 1.8 and qd=5.0 -> hits fused drive speed clamp!
        lim_m.effort_limit[0] = std::numeric_limits<float>::infinity();
        lim_m.effort_limit[1] = std::numeric_limits<float>::infinity();
        lim_m.target_ke[0] = 0.0f;
        lim_m.target_kd[0] = 0.0f;
        lim_m.target_ke[1] = 0.0f;
        lim_m.target_kd[1] = 0.0f;
        lim_m.velocity_limit = {1.5f, std::numeric_limits<float>::infinity(), 4.0f, 1.8f};
        lim_m.limit_lower = {-1.1f, -1.0f, -0.25f, -1.2f};
        lim_m.limit_upper = {1.1f, 1.0f, 0.25f, 1.2f};
        lim_m.initial_q = {0.2f, -0.2f, 0.26f, 0.1f};
        lim_m.initial_qd = {6.0f, 4.0f, 2.0f, 5.0f};
        lim_m.finalize_integrated();

        const TraceTape lim_rolled = trace_world_full_step(lim_m, opt, 0, cfg_rolled);
        const TraceTape lim_unrolled = trace_world_full_step(lim_m, opt, 0, cfg_unrolled);

        RefSolver ref_lim(lim_m, opt);
        OwnedState st_lim(ref_lim.model());
        StateView sv_lim = st_lim.view();
        CHECK(ref_lim.step(sv_lim, dt) == Status::Ok);

        // Control model without DOF 0 prescaling: DOF 1 should stay ~4.0 instead of ~1.0.
        ModelData no_pre_m = lim_m;
        no_pre_m.velocity_limit[0] = std::numeric_limits<float>::infinity();
        no_pre_m.finalize_integrated();
        RefSolver ref_no_pre(no_pre_m, opt);
        OwnedState st_no_pre(ref_no_pre.model());
        StateView sv_no_pre = st_no_pre.view();
        CHECK(ref_no_pre.step(sv_no_pre, dt) == Status::Ok);

        float q_rl[4] = {}, qd_rl[4] = {}, q_un[4] = {}, qd_un[4] = {};
        std::vector<float> zero_lam(lim_rolled.input_slots().size() == 8u ? lim_rolled.input_slots()[7].size : 1u, 0.0f);
        std::vector<float> lam_rl(zero_lam.size(), 0.0f), lam_un(zero_lam.size(), 0.0f);
        const float* in_lim[8] = {
            lim_m.initial_q.data(), lim_m.initial_qd.data(),
            lim_m.initial_target_pos.data(), lim_m.initial_target_vel.data(),
            atau.data(), grav, dt_arr, zero_lam.data(),
        };
        float* out_rl[3] = {q_rl, qd_rl, lam_rl.data()};
        float* out_un[3] = {q_un, qd_un, lam_un.data()};
        lim_rolled.evaluate(in_lim, out_rl);
        lim_unrolled.evaluate(in_lim, out_un);

        // Confirm DOF 1 (with infinite velocity_limit) was uniformly prescaled relative to the
        // un-prescaled control, while matching RefSolver on all 4 DOFs!
        CHECK(std::fabs(st_no_pre.qd[1] - qd_rl[1]) > 1.5f);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_rl[i], q_un[i], 1e-6);
            CHECK_NEAR(qd_rl[i], qd_un[i], 1e-6);
            CHECK_NEAR(q_rl[i], st_lim.q[static_cast<size_t>(i)], 5e-5);
            CHECK_NEAR(qd_rl[i], st_lim.qd[static_cast<size_t>(i)], 2e-4);
        }
    }

    // 2. Opaque multi-output primitive call (`TraceOp::Call`) + DCE + evaluation + codegen
    TraceTape ctape;
    {
        TraceTape::Scope scope(ctape);
        const uint32_t s_in = ctape.add_input_slot("a", 2u);
        const uint32_t s_out = ctape.add_output_slot("r", 2u);
        const TraceScalar a0 = TraceScalar::input(s_in, 0u);
        const TraceScalar a1 = TraceScalar::input(s_in, 1u);

        // Dead call should be stripped by compact_dce()
        (void)ctape.make_call("dead_op", {a0.id}, 1u);
        // Live call: 2 inputs -> 3 outputs
        const auto live_res = ctape.make_call("mock_svd_proj", {a0.id, a1.id}, 3u);
        const TraceScalar r0 = TraceScalar::from_node(live_res[0]) + TraceScalar::from_node(live_res[1]);
        const TraceScalar r1 = TraceScalar::from_node(live_res[2]) * a1;
        ctape.record_output(s_out, 0u, r0.id);
        ctape.record_output(s_out, 1u, r1.id);
        ctape.compact_dce();
    }
    CHECK(ctape.calls().size() == 1u);
    CHECK(ctape.calls()[0].callee == "mock_svd_proj");

    float cin[2] = {3.0f, 5.0f};
    float cout[2] = {};
    const float* cins[1] = {cin};
    float* couts[1] = {cout};
    ctape.evaluate(cins, couts, [](const std::string& callee, const double* args, size_t na, double* outs, size_t no) {
        if (callee == "mock_svd_proj" && na == 2 && no == 3) {
            outs[0] = args[0] + args[1];  // 8
            outs[1] = args[0] * args[1];  // 15
            outs[2] = args[1] - args[0];  // 2
        }
    });
    CHECK_NEAR(cout[0], 23.0f, 1e-6);
    CHECK_NEAR(cout[1], 10.0f, 1e-6);

    CodegenOptions cg;
    cg.function_name = "call_test";
    cg.target = CodegenTarget::MetalSL;
    const std::string call_msl = emit_kernel(ctape, cg);
    CHECK(call_msl.find("mock_svd_proj(") != std::string::npos);
    CHECK(call_msl.find("dead_op(") == std::string::npos);
}

void test_tier3_live_range_scheduler_fission_and_cost_model() {
    std::printf("Running test_tier3_live_range_scheduler_fission_and_cost_model...\n");
    const ModelData tree30 = build_30dof_branched_tree();
    Options opt;
    BakeConfig cfg;
    cfg.use_reverse_cholesky = true;
    cfg.schedule_live_range = true;
    cfg.fission_dof_threshold = 28;

    // 1. Live-range scheduler never increases peak live values on monolithic tape,
    //    and slashes peak live values on 2-stage fissioned Stage 0 (limb clustering).
    const TraceTape mono = trace_articulation_metal_dynamics(tree30, opt, 0);
    const TraceTapeStats mono_st = compute_tape_stats(mono);
    CHECK(mono_st.scheduled_peak_live_values <= mono_st.peak_live_values);

    // 2. 2-stage articulation DAG fission exact parity vs single-stage metal dynamics
    const StagedArticulationMetalDynamics staged = trace_articulation_metal_staged_dynamics(tree30, opt, 0);
    const TraceTapeStats s0 = compute_tape_stats(staged.stage0_fk_id_crba);
    const TraceTapeStats s1 = compute_tape_stats(staged.stage1_cholesky_predict);
    CHECK(s0.total_nodes > 0u);
    CHECK(s1.total_nodes > 0u);
    CHECK(!staged.h_l_indices.empty());
    CHECK(s0.scheduled_peak_live_values < s0.peak_live_values);
    CHECK(std::max(s0.scheduled_peak_live_values, s1.scheduled_peak_live_values) < mono_st.peak_live_values);

    const float grav[3] = {0.0f, 0.0f, -9.81f};
    const float dt = 0.004f;
    float dt_arr[1] = {dt};
    std::vector<float> zero_tau(30, 0.0f);
    std::vector<float> rad_nb(25, 0.1f);
    std::vector<float> bq_m(25 * 8), bc_m(25 * 4), ao_m(4), js_m(30 * 6), qdw_m(30),
        vhat_m(30), l_m(30 * 30, 0.0f), sp_m(25), mo_m(25 * 6);
    std::vector<float> bq_s(25 * 8), bc_s(25 * 4), ao_s(4), js_s(30 * 6), qdw_s(30),
        tau_s(30), hnz_s(staged.h_l_indices.size()), sp_s(25), mo_s(25 * 6);
    std::vector<float> lnz_s(staged.h_l_indices.size()), vhat_s(30);

    const float* ins[8] = {
        tree30.initial_q.data(), tree30.initial_qd.data(),
        tree30.initial_target_pos.data(), tree30.initial_target_vel.data(),
        zero_tau.data(), grav, dt_arr, rad_nb.data(),
    };
    float* outs_m[9] = {bq_m.data(), bc_m.data(), ao_m.data(), js_m.data(), qdw_m.data(),
                        vhat_m.data(), l_m.data(), sp_m.data(), mo_m.data()};
    mono.evaluate(ins, outs_m);

    float* outs_s0[9] = {bq_s.data(), bc_s.data(), ao_s.data(), js_s.data(), qdw_s.data(),
                         tau_s.data(), hnz_s.data(), sp_s.data(), mo_s.data()};
    staged.stage0_fk_id_crba.evaluate(ins, outs_s0);
    const float* ins_s1[5] = {hnz_s.data(), tau_s.data(), qdw_s.data(), bq_s.data(), dt_arr};
    float* outs_s1[2] = {lnz_s.data(), vhat_s.data()};
    staged.stage1_cholesky_predict.evaluate(ins_s1, outs_s1);

    for (size_t i = 0; i < bq_m.size(); ++i) CHECK_NEAR(bq_s[i], bq_m[i], 1e-6);
    for (size_t i = 0; i < staged.h_l_indices.size(); ++i) CHECK_NEAR(lnz_s[i], l_m[staged.h_l_indices[i]], 1e-5);
    for (size_t i = 0; i < vhat_m.size(); ++i) CHECK_NEAR(vhat_s[i], vhat_m[i], 1e-5);

    const std::string staged_msl = emit_metal_articulation_staged_dynamics_kernels(
        staged, "tree30", 31u, 30u, 25u, 1u, 900u);
    CHECK(staged_msl.find("kernel void tree30_stage0(") != std::string::npos);
    CHECK(staged_msl.find("kernel void tree30_stage1(") != std::string::npos);

    // 3. Profitability cost model checks
    const ModelData small4 = build_constrained_4dof_chain();
    const CompilationDecision d_full = choose_compilation_plan(small4, opt, 256, false, cfg);
    CHECK(d_full.strategy == CompilationStrategy::FullStep1TPerWorld);

    const CompilationDecision d_dyn = choose_compilation_plan(small4, opt, 256, true, cfg);
    CHECK(d_dyn.strategy == CompilationStrategy::DynamicsStage1TPerWorld);

    const CompilationDecision d_staged = choose_compilation_plan(tree30, opt, 256, true, cfg);
    CHECK(d_staged.strategy == CompilationStrategy::StagedDynamics);

    const ModelData hetero = build_heterogeneous_3world_scene();
    const CompilationDecision d_fallback = choose_compilation_plan(hetero, opt, 3, true, cfg);
    CHECK(d_fallback.strategy == CompilationStrategy::FallbackGeneral);

    // 4. StagedArticulationMetalDynamics parity against RefSolver & single-stage on an isolated
    //    anisotropic free body (verifies single-joint L_nz layout AND gyroscopic v_hat!).
    {
        ModelData free_m = build_single_free_box_model(/*ground_enabled=*/false, /*init_z=*/2.0f);
        const Quatf q0 = Quatf::from_axis_angle(normalized(Vec3f(0.4f, 0.8f, -0.5f)), 1.05f);
        free_m.initial_q = {0.1f, -0.2f, 2.0f, q0.x, q0.y, q0.z, q0.w};
        free_m.initial_qd = {0.3f, -0.4f, 0.5f, 3.5f, -2.5f, 4.0f};
        free_m.body_mass = {2.2f};
        free_m.body_inertia = {Vec3f(0.05f, 0.18f, 0.42f)};
        free_m.authored_angular_damping = 0.08f;
        free_m.armature = {0.0f, 0.0f, 0.0f, 0.01f, 0.015f, 0.02f};
        free_m.finalize_integrated();

        Options gyro_opt = opt;
        gyro_opt.mass_matrix_relative_load = 0.03f;

        const TraceTape mono_free = trace_articulation_metal_dynamics(free_m, gyro_opt, 0);
        const StagedArticulationMetalDynamics staged_free = trace_articulation_metal_staged_dynamics(free_m, gyro_opt, 0);
        CHECK(staged_free.h_l_indices.size() == 21u);

        RefSolver ref_free(free_m, gyro_opt);
        OwnedState st_free(ref_free.model());
        StateView sv_free = st_free.view();
        CHECK(ref_free.prepare_step(sv_free, dt) == Status::Ok);

        std::vector<float> ztau(6, 0.0f);
        float rad1[1] = {0.1f};
        std::vector<float> bq_fm(8), bc_fm(4), ao_fm(4), js_fm(36), qdw_fm(6), vm(6), lm(36, 0.0f), sp_fm(1), mo_fm(6);
        std::vector<float> bq_fs(8), bc_fs(4), ao_fs(4), js_fs(36), qdw_fs(6), tau_fs(6), hnz_fs(21), sp_fs(1), mo_fs(6);
        std::vector<float> ls(21), vs(6);
        const float* fins[8] = {
            free_m.initial_q.data(), free_m.initial_qd.data(),
            free_m.initial_target_pos.data(), free_m.initial_target_vel.data(),
            ztau.data(), grav, dt_arr, rad1,
        };
        float* fouts_m[9] = {bq_fm.data(), bc_fm.data(), ao_fm.data(), js_fm.data(), qdw_fm.data(),
                             vm.data(), lm.data(), sp_fm.data(), mo_fm.data()};
        mono_free.evaluate(fins, fouts_m);

        float* fouts_s0[9] = {bq_fs.data(), bc_fs.data(), ao_fs.data(), js_fs.data(), qdw_fs.data(),
                              tau_fs.data(), hnz_fs.data(), sp_fs.data(), mo_fs.data()};
        staged_free.stage0_fk_id_crba.evaluate(fins, fouts_s0);
        const float* fins_s1[5] = {hnz_fs.data(), tau_fs.data(), qdw_fs.data(), bq_fs.data(), dt_arr};
        float* fouts_s1[2] = {ls.data(), vs.data()};
        staged_free.stage1_cholesky_predict.evaluate(fins_s1, fouts_s1);

        for (size_t i = 0; i < 21u; ++i) CHECK_NEAR(ls[i], lm[staged_free.h_l_indices[i]], 1e-5);
        for (size_t i = 0; i < 6u; ++i) {
            CHECK_NEAR(vs[i], vm[i], 1e-4);
            CHECK_NEAR(vs[i], ref_free.workspace().v_hat[i], 2e-4);
        }
    }

    // 5. Eligibility guards in choose_compilation_plan (P0-3 / P1-5 regressions).
    {
        ModelData fric_m = small4;
        fric_m.joint_friction[0] = 0.5f;
        fric_m.finalize_integrated();
        const CompilationDecision d_fric = choose_compilation_plan(fric_m, opt, 256, false, cfg);
        CHECK(d_fric.strategy != CompilationStrategy::FullStep1TPerWorld);
        CHECK(d_fric.strategy == CompilationStrategy::DynamicsStage1TPerWorld);

        Options vel_opt = opt;
        vel_opt.velocity_iterations = 4;
        CHECK(choose_compilation_plan(small4, vel_opt, 256, false, cfg).strategy !=
              CompilationStrategy::FullStep1TPerWorld);

        Options nest_opt = opt;
        nest_opt.nesterov_momentum = true;
        CHECK(choose_compilation_plan(small4, nest_opt, 256, false, cfg).strategy !=
              CompilationStrategy::FullStep1TPerWorld);

        Options imp_opt = opt;
        imp_opt.impact_model = ImpactModel::AnalyticTargets;
        CHECK(choose_compilation_plan(small4, imp_opt, 256, false, cfg).strategy !=
              CompilationStrategy::FullStep1TPerWorld);

        Options conv_opt = opt;
        conv_opt.convergence_epsilon = 1.0e-4f;
        CHECK(choose_compilation_plan(small4, conv_opt, 256, false, cfg).strategy !=
              CompilationStrategy::FullStep1TPerWorld);

        Options sleep_opt = opt;
        sleep_opt.sleep_enabled = true;
        CHECK(choose_compilation_plan(small4, sleep_opt, 256, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);

        ModelData kin_m = small4;
        kin_m.body_kinematic[0] = 1;
        kin_m.finalize_integrated();
        CHECK(choose_compilation_plan(kin_m, opt, 256, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);

        Options mm_opt = opt;
        mm_opt.mass_matrix_interval = 2;
        CHECK(choose_compilation_plan(small4, mm_opt, 256, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);

        ModelData fload_m = small4;
        fload_m.joint_friction_load_coeff[0] = 0.1f;
        fload_m.finalize_integrated();
        CHECK(choose_compilation_plan(fload_m, opt, 256, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);

        ModelData dahl_m = small4;
        dahl_m.has_dahl_hysteresis = true;
        CHECK(choose_compilation_plan(dahl_m, opt, 256, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);

        // Guard against malformed world_dof_start (size < 2).
        ModelData bad_m;
        bad_m.world_count = 1;
        bad_m.articulation_count = 1;
        bad_m.world_dof_start = {0};
        CHECK(choose_compilation_plan(bad_m, opt, 64, false, cfg).strategy ==
              CompilationStrategy::FallbackGeneral);
    }
}

void test_compiler_hardening_regressions() {
    std::printf("Running test_compiler_hardening_regressions...\n");

    // 1. compute_world_compilation_hash: sharing under dynamic_mask + structural finiteness bits + OOB guard.
    {
        ModelData m = build_constrained_4dof_chain();
        Options opt;
        BakeConfig cfg_mi;
        cfg_mi.dynamic_mask = BAKE_DYNAMIC_MASS_INERTIA;

        const uint64_t h_base = compute_world_compilation_hash(m, opt, 0, cfg_mi);
        CHECK(h_base != 0ULL);
        CHECK(compute_world_compilation_hash(m, opt, -1, cfg_mi) == 0ULL);
        CHECK(compute_world_compilation_hash(m, opt, 99, cfg_mi) == 0ULL);

        // Mutating masked mass/inertia must preserve the exact same hash!
        ModelData m_mass = m;
        m_mass.body_mass[0] *= 2.5f;
        m_mass.body_inertia[1] = m_mass.body_inertia[1] * 1.7f;
        m_mass.finalize_integrated();
        CHECK(compute_world_compilation_hash(m_mass, opt, 0, cfg_mi) == h_base);

        // Mutating an unmasked field (target_ke) must change the hash!
        ModelData m_ke = m;
        m_ke.target_ke[0] += 15.0f;
        m_ke.finalize_integrated();
        CHECK(compute_world_compilation_hash(m_ke, opt, 0, cfg_mi) != h_base);

        // Under BAKE_DYNAMIC_LIMITS: finite->finite shares hash, finite->infinite changes hash!
        BakeConfig cfg_lim;
        cfg_lim.dynamic_mask = BAKE_DYNAMIC_LIMITS;
        const uint64_t h_lim_base = compute_world_compilation_hash(m, opt, 0, cfg_lim);
        ModelData m_lim_fin = m;
        m_lim_fin.limit_lower[0] = -0.45f;
        m_lim_fin.finalize_integrated();
        CHECK(compute_world_compilation_hash(m_lim_fin, opt, 0, cfg_lim) == h_lim_base);

        ModelData m_lim_inf = m;
        m_lim_inf.limit_lower[0] = -std::numeric_limits<float>::infinity();
        m_lim_inf.finalize_integrated();
        CHECK(compute_world_compilation_hash(m_lim_inf, opt, 0, cfg_lim) != h_lim_base);
    }

    // 2. compact_dce() preserves valid zero_id() and one_id() even when 0.0 and 1.0 are dead.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 1u);
            const uint32_t sy = t.add_output_slot("y", 1u);
            const TraceScalar x = TraceScalar::input(sx, 0u);
            const TraceScalar y = x + x;
            t.record_output(sy, 0u, y.id);
            t.compact_dce();
            CHECK(t.zero_id() < t.nodes().size());
            CHECK(t.one_id() < t.nodes().size());
            CHECK(t.nodes()[t.zero_id()].op == TraceOp::Const);
            CHECK_NEAR(t.nodes()[t.zero_id()].imm, 0.0, 1e-12);
            CHECK(t.nodes()[t.one_id()].op == TraceOp::Const);
            CHECK_NEAR(t.nodes()[t.one_id()].imm, 1.0, 1e-12);
        }
    }

    // 3. Pythagorean rewrite must NOT collapse small distinct inertias or opposite signs.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sa = t.add_input_slot("a", 1u);
            const uint32_t sy = t.add_output_slot("y", 2u);
            const TraceScalar a = TraceScalar::input(sa, 0u);
            const TraceScalar s = ops::sin(a);
            const TraceScalar c = ops::cos(a);
            const TraceScalar y0 = TraceScalar(1.0e-7) * (c * c) + TraceScalar(5.0e-7) * (s * s);
            const TraceScalar y1 = TraceScalar(2.0e-7) * (s * s) + TraceScalar(-2.0e-7) * (c * c);
            t.record_output(sy, 0u, y0.id);
            t.record_output(sy, 1u, y1.id);
            t.compact_dce();
        }
        const double half_pi = 1.5707963267948966;
        double a0[1] = {0.0}, a1[1] = {half_pi};
        double y0_out[2] = {}, y1_out[2] = {};
        const double* in0[1] = {a0};
        const double* in1[1] = {a1};
        double* out0[1] = {y0_out};
        double* out1[1] = {y1_out};
        t.evaluate(in0, out0);
        t.evaluate(in1, out1);
        CHECK_NEAR(y0_out[0], 1.0e-7, 1e-12);
        CHECK_NEAR(y1_out[0], 5.0e-7, 1e-12);
        CHECK_NEAR(y0_out[1], -2.0e-7, 1e-12);
        CHECK_NEAR(y1_out[1], 2.0e-7, 1e-12);
    }

    // 4. format_literal on 1e40 float32 overflow must NOT emit malformed `inf.0f` / `inff`.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sy = t.add_output_slot("y", 2u);
            const TraceScalar big = TraceScalar(1.0e40);
            const TraceScalar nbig = TraceScalar(-1.0e40);
            t.record_output(sy, 0u, big.id);
            t.record_output(sy, 1u, nbig.id);
            t.compact_dce();
        }
        for (CodegenTarget tgt : {CodegenTarget::Cpp20, CodegenTarget::MetalSL}) {
            CodegenOptions cg;
            cg.function_name = "big_lit_test";
            cg.target = tgt;
            cg.single_precision = true;
            const std::string code = emit_kernel(t, cg);
            CHECK(code.find("inf.0f") == std::string::npos);
            CHECK(code.find("inff") == std::string::npos);
            CHECK(code.find("INFINITY") != std::string::npos);
        }
    }

    // 5. CmpEq(x,x) / CmpNe(x,x) NaN preservation, Min/Max NaN order, and Rsqrt on negative s.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 3u);
            const uint32_t sy = t.add_output_slot("y", 8u);
            const TraceScalar x0 = TraceScalar::input(sx, 0u);
            const TraceScalar x1 = TraceScalar::input(sx, 1u);
            const TraceScalar x2 = TraceScalar::input(sx, 2u);

            const TraceScalar eq_self = ops::select(ops::eq(x0, x0), TraceScalar(1.0), TraceScalar(0.0));
            const TraceScalar ne_self = ops::select(ops::ne(x0, x0), TraceScalar(1.0), TraceScalar(0.0));
            const TraceScalar min_ab = ops::min(x0, x1);
            const TraceScalar min_ba = ops::min(x1, x0);
            const TraceScalar max_ab = ops::max(x0, x1);
            const TraceScalar max_ba = ops::max(x1, x0);
            const TraceScalar rs = TraceScalar(1.0) / ops::sqrt(x2);
            const TraceScalar rs_sq = (x1 * rs) * (x1 * rs);

            t.record_output(sy, 0u, eq_self.id);
            t.record_output(sy, 1u, ne_self.id);
            t.record_output(sy, 2u, min_ab.id);
            t.record_output(sy, 3u, min_ba.id);
            t.record_output(sy, 4u, max_ab.id);
            t.record_output(sy, 5u, max_ba.id);
            t.record_output(sy, 6u, rs.id);
            t.record_output(sy, 7u, rs_sq.id);
            t.compact_dce();
        }
        float xin[3] = {std::numeric_limits<float>::quiet_NaN(), 2.0f, -4.0f};
        float yout[8] = {};
        const float* ins[1] = {xin};
        float* outs[1] = {yout};
        t.evaluate(ins, outs);

        CHECK_NEAR(yout[0], 0.0f, 1e-6);  // NaN == NaN is false
        CHECK_NEAR(yout[1], 1.0f, 1e-6);  // NaN != NaN is true
        CHECK_NEAR(yout[2], 2.0f, 1e-6);  // min(NaN, 2) -> 2
        CHECK(std::isnan(yout[3]));       // min(2, NaN) -> NaN
        CHECK_NEAR(yout[4], 2.0f, 1e-6);  // max(NaN, 2) -> 2
        CHECK(std::isnan(yout[5]));       // max(2, NaN) -> NaN
        CHECK(std::isnan(yout[6]));       // rsqrt(-4) -> NaN
        CHECK(std::isnan(yout[7]));       // (2 * rsqrt(-4))^2 -> NaN (NOT -1.0!)

        // Sanity check with normal finite values too.
        xin[0] = 3.0f;
        xin[2] = 4.0f;
        t.evaluate(ins, outs);
        CHECK_NEAR(yout[0], 1.0f, 1e-6);
        CHECK_NEAR(yout[1], 0.0f, 1e-6);
        CHECK_NEAR(yout[6], 0.5f, 1e-6);
        CHECK_NEAR(yout[7], 1.0f, 1e-6);
    }

    // 6. emit_metal_batched_world_step must return "" cleanly on dynamic_mask != 0 (no OOB crash!).
    {
        const ModelData m = build_constrained_4dof_chain();
        Options opt;
        BakeConfig dyn_cfg;
        dyn_cfg.dynamic_mask = BAKE_DYNAMIC_MASS_INERTIA;
        const TraceTape dyn_step = trace_world_full_step(m, opt, 0, dyn_cfg);
        CHECK(emit_metal_batched_world_step(dyn_step, "dyn_step", 4, 4, true).empty());
    }

    // 7. CodegenTarget::Cuda must NOT emit unguarded bare rsqrtf()/sincosf() outside #ifdef __CUDA_ARCH__.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 2u);
            const uint32_t sy = t.add_output_slot("y", 2u);
            const TraceScalar x = TraceScalar::input(sx, 0u);
            const TraceScalar a = TraceScalar::input(sx, 1u);
            const TraceScalar y0 = TraceScalar(1.0) / ops::sqrt(x);
            const TraceScalar y1 = ops::sin(a) + ops::cos(a);
            t.record_output(sy, 0u, y0.id);
            t.record_output(sy, 1u, y1.id);
            t.compact_dce();
        }
        CodegenOptions cg_cuda;
        cg_cuda.function_name = "cuda_guard_test";
        cg_cuda.target = CodegenTarget::Cuda;
        cg_cuda.single_precision = true;
        const std::string cuda = emit_kernel(t, cg_cuda);
        CHECK(!cuda.empty());
        CHECK(std::count(cuda.begin(), cuda.end(), '{') == std::count(cuda.begin(), cuda.end(), '}'));

        // Scan lines tracking `#ifdef __CUDA_ARCH__` / `#else` / `#endif` state.
        std::vector<bool> arch_stack;
        size_t pos = 0;
        bool unguarded_device_intrinsic = false;
        while (pos < cuda.size()) {
            const size_t eol = cuda.find('\n', pos);
            const std::string line = (eol == std::string::npos) ? cuda.substr(pos) : cuda.substr(pos, eol - pos);
            pos = (eol == std::string::npos) ? cuda.size() : (eol + 1u);
            if (line.find("#ifdef __CUDA_ARCH__") != std::string::npos ||
                line.find("#if defined(__CUDA_ARCH__)") != std::string::npos) {
                arch_stack.push_back(true);
            } else if (line.find("#else") != std::string::npos && !arch_stack.empty()) {
                arch_stack.back() = !arch_stack.back();
            } else if (line.find("#endif") != std::string::npos && !arch_stack.empty()) {
                arch_stack.pop_back();
            } else {
                const bool in_cuda_arch = !arch_stack.empty() && arch_stack.back();
                const size_t first_nb = line.find_first_not_of(" \t");
                const bool is_comment =
                    (first_nb != std::string::npos) && (line.compare(first_nb, 2u, "//") == 0);
                if (!in_cuda_arch && !is_comment) {
                    if (line.find("rsqrtf(") != std::string::npos ||
                        line.find("sincosf(") != std::string::npos) {
                        unguarded_device_intrinsic = true;
                    }
                }
            }
        }
        CHECK(!unguarded_device_intrinsic);
    }

    // 8. CodegenTarget::Cpp20Simd emits valid self-contained C++20 code that compiles & executes!
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 2u);
            const uint32_t sy = t.add_output_slot("y", 3u);
            const TraceScalar x = TraceScalar::input(sx, 0u);
            const TraceScalar a = TraceScalar::input(sx, 1u);
            const TraceScalar y0 = TraceScalar(1.0) / ops::sqrt(x);
            const TraceScalar y1 = ops::sin(a) + TraceScalar(2.0) * ops::cos(a);
            const TraceScalar y2 = ops::select(ops::gt(x, TraceScalar(2.0)), ops::max(x, a), ops::min(x, a));
            t.record_output(sy, 0u, y0.id);
            t.record_output(sy, 1u, y1.id);
            t.record_output(sy, 2u, y2.id);
            t.compact_dce();
        }
        CodegenOptions cg_simd;
        cg_simd.function_name = "simd_eval_kernel";
        cg_simd.target = CodegenTarget::Cpp20Simd;
        cg_simd.single_precision = true;
        cg_simd.include_header = true;
        const std::string simd_src = emit_kernel(t, cg_simd);
        CHECK(!simd_src.empty());
        CHECK(simd_src.find("simd_eval_kernel(") != std::string::npos);
        CHECK(std::count(simd_src.begin(), simd_src.end(), '{') == std::count(simd_src.begin(), simd_src.end(), '}'));

#if defined(__APPLE__)
        const std::string lib_ext = ".dylib";
#else
        const std::string lib_ext = ".so";
#endif
        const std::string cpp_path = make_temp_test_path("steel_ref_simd_kernel", ".cpp");
        const std::string dylib_path = make_temp_test_path("steel_ref_simd_kernel", lib_ext);
        {
            std::ofstream ofs(cpp_path, std::ios::binary | std::ios::trunc);
            CHECK(ofs.good());
            ofs << simd_src << "\n"
                << "extern \"C\" void run_simd_scalar(const float* in_x, float* out_y) {\n"
                << "    simd_eval_kernel<float>(in_x, out_y);\n"
                << "}\n";
        }
        CHECK(compile_shared_test_lib(cpp_path, dylib_path) == 0);
        void* dl = dlopen(dylib_path.c_str(), RTLD_NOW);
        CHECK(dl != nullptr);
        if (dl != nullptr) {
            using SimdFn = void (*)(const float*, float*);
            void* sym = dlsym(dl, "run_simd_scalar");
            CHECK(sym != nullptr);
            SimdFn fn = nullptr;
            std::memcpy(&fn, &sym, sizeof(fn));
            float xin[2] = {4.0f, 0.7f};
            float y_jit[3] = {}, y_ref[3] = {};
            const float* ins[1] = {xin};
            float* outs[1] = {y_ref};
            t.evaluate(ins, outs);
            if (fn != nullptr) fn(xin, y_jit);
            for (int i = 0; i < 3; ++i) CHECK_NEAR(y_jit[i], y_ref[i], 1e-6);
            dlclose(dl);
        }
        std::remove(cpp_path.c_str());
        std::remove(dylib_path.c_str());
    }
}

void test_mimic_and_closure_compilation() {
    std::printf("Running test_mimic_and_closure_compilation...\n");
    ModelData m = build_constrained_4dof_chain();
    Options opt;
    opt.iterations = 12;

    const uint64_t hash_no_mimic = compute_world_compilation_hash(m, opt, 0);

    MimicConstraint mc;
    mc.follower_dof = 3;
    mc.leader_dof = 2;
    mc.follower_coord = 3;
    mc.leader_coord = 2;
    mc.offset = 0.1f;
    mc.scale = -0.75f;
    mc.enabled = true;
    m.mimics.push_back(mc);

    const uint64_t hash_with_mimic = compute_world_compilation_hash(m, opt, 0);
    CHECK(hash_with_mimic != hash_no_mimic);

    // 1. Auto cost model picks FullStep1TPerWorld for contact-free same-articulation mimic.
    const CompilationDecision dec = choose_compilation_plan(m, opt, 64, /*has_dynamic_contacts=*/false);
    CHECK(dec.strategy == CompilationStrategy::FullStep1TPerWorld);

    // 2. Differential parity: rolled and unrolled full-step tapes match RefSolver::step().
    const float dt = 1.0f / 240.0f;
    RefSolver solver(m, opt);
    OwnedState s(solver.model());
    s.q = {0.35f, -0.4f, 0.25f, -0.2f};
    s.qd = {0.8f, -1.2f, 0.6f, -0.5f};
    s.target_pos = {-0.2f, 0.3f, -0.15f, 0.25f};
    s.target_vel = {0.0f, 0.0f, 0.0f, 0.0f};
    s.applied_tau = {0.1f, -0.2f, 0.3f, -0.15f};
    OwnedState ref_s = s;
    StateView ref_v = ref_s.view();
    CHECK(solver.step(ref_v, dt) == Status::Ok);

    for (bool rolled : {false, true}) {
        BakeConfig cfg;
        cfg.loop_rolled_pgs = rolled;
        const TraceTape tape = trace_world_full_step(m, opt, 0, cfg);
        CHECK(!tape.outputs().empty());
        if (rolled) CHECK(!tape.loops().empty());

        const float grav[3] = {m.gravity.x, m.gravity.y, m.gravity.z};
        const float dt_arr[1] = {dt};
        std::vector<float> zero_lam(tape.input_slots().size() == 8u ? tape.input_slots()[7].size : 1u, 0.0f);
        std::vector<float> lam_out(zero_lam.size(), 0.0f);
        const float* ins[8] = {
            s.q.data(), s.qd.data(), s.target_pos.data(),
            s.target_vel.data(), s.applied_tau.data(), grav, dt_arr, zero_lam.data(),
        };
        std::vector<float> q_out(4, 0.0f), qd_out(4, 0.0f);
        float* outs[3] = {q_out.data(), qd_out.data(), lam_out.data()};
        tape.evaluate(ins, outs);

        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q_out[static_cast<size_t>(i)], ref_s.q[static_cast<size_t>(i)], 1e-4);
            CHECK_NEAR(qd_out[static_cast<size_t>(i)], ref_s.qd[static_cast<size_t>(i)], 2e-4);
        }
    }

    // 3. Loop closures disable full-step but allow DynamicsStage1TPerWorld and trace_world_metal_dynamics.
    ModelData m_cl = build_constrained_4dof_chain();
    m_cl.closure_body_a = {0};
    m_cl.closure_body_b = {3};
    const CompilationDecision dec_cl = choose_compilation_plan(m_cl, opt, 64, /*has_dynamic_contacts=*/false);
    CHECK(dec_cl.strategy == CompilationStrategy::DynamicsStage1TPerWorld);
    const TraceTape dyn_tape = trace_world_metal_dynamics(m_cl, opt, 0);
    CHECK(!dyn_tape.outputs().empty());
}

void test_articulation_class_staged_and_sparse_response_codegen() {
    std::printf("Running test_articulation_class_staged_and_sparse_response_codegen...\n");
    const ModelData tree = build_30dof_branched_tree();
    Options opt;
    const float dt = 1.0f / 240.0f;

    // 1. Per-articulation Metal hash determinism and sensitivity to mass change.
    const uint64_t h0 = compute_articulation_metal_hash(tree, opt, 0);
    CHECK(h0 != 0ULL);
    ModelData tree_heavy = tree;
    tree_heavy.body_mass[0] *= 2.0f;
    CHECK(compute_articulation_metal_hash(tree_heavy, opt, 0) != h0);

    // 2. Per-articulation single-stage and 2-stage in-place fission parity on 30-DOF branched tree.
    const TraceTape art_tape = trace_articulation_metal_dynamics(tree, opt, 0);
    CHECK(!art_tape.outputs().empty());
    const std::string art_msl = emit_metal_articulation_dynamics_kernel(
        art_tape, "test_art30",
        static_cast<uint32_t>(tree.coord_count), static_cast<uint32_t>(tree.dof_count),
        static_cast<uint32_t>(tree.body_count), static_cast<uint32_t>(tree.articulation_count),
        static_cast<uint32_t>(tree.dof_count * tree.dof_count));
    CHECK(art_msl.find("SteelArtInstanceOffsets") != std::string::npos);

    const StagedArticulationMetalDynamics staged = trace_articulation_metal_staged_dynamics(tree, opt, 0);
    CHECK(!staged.stage0_fk_id_crba.outputs().empty());
    CHECK(!staged.stage1_cholesky_predict.outputs().empty());
    // Branched 4-limb 30-DOF tree has far fewer structural nonzeros than dense 30*31/2 = 465!
    CHECK(staged.h_l_indices.size() < 300u);
    const std::string staged_msl = emit_metal_articulation_staged_dynamics_kernels(
        staged, "test_staged30",
        static_cast<uint32_t>(tree.coord_count), static_cast<uint32_t>(tree.dof_count),
        static_cast<uint32_t>(tree.body_count), static_cast<uint32_t>(tree.articulation_count),
        static_cast<uint32_t>(tree.dof_count * tree.dof_count));
    CHECK(staged_msl.find("test_staged30_stage0") != std::string::npos);
    CHECK(staged_msl.find("test_staged30_stage1") != std::string::npos);

    // Evaluate both single-stage and 2-stage tapes on the same input and check exact parity!
    const int32_t nd = tree.dof_count;
    const int32_t nb = tree.body_count;
    const float grav[3] = {tree.gravity.x, tree.gravity.y, tree.gravity.z};
    const float dt_arr[1] = {dt};
    std::vector<float> zero_nd(static_cast<size_t>(nd), 0.0f);
    std::vector<float> rad_nb(static_cast<size_t>(nb), 0.1f);
    const float* ins8[8] = {
        tree.initial_q.data(), tree.initial_qd.data(), tree.initial_target_pos.data(),
        tree.initial_target_vel.data(), zero_nd.data(), grav, dt_arr, rad_nb.data()
    };

    std::vector<float> bq_a(static_cast<size_t>(8 * nb)), bc_a(static_cast<size_t>(4 * nb));
    std::vector<float> ao_a(4), js_a(static_cast<size_t>(6 * nd)), qdw_a(static_cast<size_t>(nd));
    std::vector<float> vh_a(static_cast<size_t>(nd)), l_a(static_cast<size_t>(nd * nd));
    std::vector<float> sp_a(static_cast<size_t>(nb)), mo_a(static_cast<size_t>(6 * nb));
    float* outs_a[9] = {bq_a.data(), bc_a.data(), ao_a.data(), js_a.data(), qdw_a.data(),
                        vh_a.data(), l_a.data(), sp_a.data(), mo_a.data()};
    art_tape.evaluate(ins8, outs_a);

    std::vector<float> bq_s(static_cast<size_t>(8 * nb)), bc_s(static_cast<size_t>(4 * nb));
    std::vector<float> ao_s(4), js_s(static_cast<size_t>(6 * nd)), qdw_s(static_cast<size_t>(nd));
    std::vector<float> tau_s(static_cast<size_t>(nd)), hnz_s(staged.h_l_indices.size());
    std::vector<float> sp_s(static_cast<size_t>(nb)), mo_s(static_cast<size_t>(6 * nb));
    float* outs_s0[9] = {bq_s.data(), bc_s.data(), ao_s.data(), js_s.data(), qdw_s.data(),
                         tau_s.data(), hnz_s.data(), sp_s.data(), mo_s.data()};
    staged.stage0_fk_id_crba.evaluate(ins8, outs_s0);

    const float* ins_s1[5] = {hnz_s.data(), tau_s.data(), qdw_s.data(), bq_s.data(), dt_arr};
    std::vector<float> lnz_s(staged.h_l_indices.size()), vh_s(static_cast<size_t>(nd));
    float* outs_s1[2] = {lnz_s.data(), vh_s.data()};
    staged.stage1_cholesky_predict.evaluate(ins_s1, outs_s1);

    for (int32_t d = 0; d < nd; ++d) {
        CHECK_NEAR(vh_s[static_cast<size_t>(d)], vh_a[static_cast<size_t>(d)], 1e-5);
    }
    for (size_t k = 0; k < staged.h_l_indices.size(); ++k) {
        CHECK_NEAR(lnz_s[k], l_a[staged.h_l_indices[k]], 1e-5);
    }

    // 3. Static ancestor-tree sparse steel_response helper generation.
    const std::string resp_hdr = emit_metal_sparse_response_helpers(tree, 0);
    CHECK(resp_hdr.find("STEEL_COMPILED_SPARSE_RESPONSE 1") != std::string::npos);
    CHECK(resp_hdr.find("steel_compiled_sparse_backsolve") != std::string::npos);
    CHECK(resp_hdr.find("steel_compiled_sparse_fwsolve") != std::string::npos);
    CHECK(resp_hdr.find("steel_compiled_sparse_backsolve_pair") != std::string::npos);
}

void test_pr_review_regressions() {
    std::printf("Running test_pr_review_regressions...\n");

    // P0-1: Compiler version tag + hash completeness (world & articulation Metal hashes).
    {
        const char* tag_c = steel_ref_tools_compiler_version_tag();
        const char* tag_cpp = compiler_version_tag();
        CHECK(tag_c != nullptr && tag_cpp != nullptr);
        CHECK(std::strcmp(tag_c, tag_cpp) == 0);
        CHECK(std::strlen(tag_c) > 0u);

        const ModelData chain = build_constrained_4dof_chain();
        Options opt;

        // Articulation Metal hash must change when velocity-limit fusion or closure_direct_solve flips.
        const uint64_t ha_base = compute_articulation_metal_hash(chain, opt, 0);
        Options opt_no_fuse = opt;
        opt_no_fuse.fuse_joint_velocity_limits = !opt.fuse_joint_velocity_limits;
        CHECK(compute_articulation_metal_hash(chain, opt_no_fuse, 0) != ha_base);

        Options opt_inf_frac = opt;
        opt_inf_frac.velocity_limit_activation_fraction = std::numeric_limits<float>::infinity();
        CHECK(compute_articulation_metal_hash(chain, opt_inf_frac, 0) != ha_base);

        Options opt_cl_direct = opt;
        opt_cl_direct.closure_direct_solve = !opt.closure_direct_solve;
        CHECK(compute_articulation_metal_hash(chain, opt_cl_direct, 0) != ha_base);

        // World compilation hash must still mix body_com under BAKE_DYNAMIC_MASS_INERTIA,
        // and must reflect closure presence + closure_direct_solve.
        BakeConfig cfg_mi;
        cfg_mi.dynamic_mask = BAKE_DYNAMIC_MASS_INERTIA;
        const uint64_t hw_base = compute_world_compilation_hash(chain, opt, 0, cfg_mi);
        ModelData chain_com = chain;
        chain_com.body_com[0].z -= 0.05f;
        chain_com.finalize_integrated();
        CHECK(compute_world_compilation_hash(chain_com, opt, 0, cfg_mi) != hw_base);

        ModelData chain_cl = chain;
        chain_cl.closure_body_a = {0};
        chain_cl.closure_body_b = {3};
        const uint64_t hw_cl = compute_world_compilation_hash(chain_cl, opt, 0, cfg_mi);
        CHECK(hw_cl != hw_base);
        CHECK(compute_world_compilation_hash(chain_cl, opt_cl_direct, 0, cfg_mi) != hw_cl);
    }

    // P0-2 & P0-3: Sparse-L ancestor-chain zero-store safety + no refreshMass==0 corruption in staged kernels.
    {
        // Build a 2-joint chain with orthogonal axes (X then Y) and zero COM offset on child so H[1,0] == 0
        // symbolically, YET (r=1, c=0) is on the ancestor chain and MUST still emit an explicit oL store!
        ModelData ortho;
        ortho.world_count = 1; ortho.articulation_count = 1; ortho.body_count = 2;
        ortho.joint_count = 2; ortho.coord_count = 2; ortho.dof_count = 2;
        ortho.is_uniform_world_layout = true;
        ortho.ground_enabled = false;
        ortho.world_art_start = {0, 1}; ortho.world_body_start = {0, 2};
        ortho.world_joint_start = {0, 2}; ortho.world_coord_start = {0, 2}; ortho.world_dof_start = {0, 2};
        ortho.art_joint_start = {0, 2}; ortho.art_dof_start = {0, 2};
        ortho.art_world = {0}; ortho.art_dof_count = {2}; ortho.art_root_is_free = {0};
        ortho.joint_q_start = {0, 1, 2}; ortho.joint_qd_start = {0, 1, 2};
        ortho.joint_type = {static_cast<int32_t>(JointType::Revolute), static_cast<int32_t>(JointType::Revolute)};
        ortho.joint_parent = {-1, 0}; ortho.joint_child = {0, 1}; ortho.joint_ancestor = {-1, 0};
        ortho.joint_art = {0, 0};
        ortho.joint_xp = {Transformf::identity(), Transformf::identity()};
        ortho.joint_xc = {Transformf::identity(), Transformf::identity()};
        ortho.joint_axis = {Vec3f(1.0f, 0.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f)};
        ortho.joint_dof_axis = ortho.joint_axis;
        ortho.body_mass = {1.0f, 1.0f};
        ortho.body_inertia = {Vec3f(0.1f, 0.1f, 0.1f), Vec3f(0.1f, 0.1f, 0.1f)};
        ortho.body_com = {Vec3f::zero(), Vec3f::zero()};
        ortho.body_shape = {ShapeDesc{}, ShapeDesc{}};
        ortho.body_world = {0, 0};
        ortho.initial_q = {0.0f, 0.0f}; ortho.initial_qd = {0.0f, 0.0f};
        ortho.initial_target_pos = {0.0f, 0.0f}; ortho.initial_target_vel = {0.0f, 0.0f};
        ortho.finalize_integrated();

        Options opt;
        const TraceTape wd = trace_world_metal_dynamics(ortho, opt, 0);
        const std::string wd_msl = emit_metal_dynamics_kernel(wd, "ortho_wd");
        // Lower-triangular ancestor entry (r=1, c=0) -> flat index 1*2 + 0 = 2 MUST be written!
        CHECK(wd_msl.find("oL[2] =") != std::string::npos);
        // Strict upper-triangular non-ancestor entry (r=0, c=1) -> index 1 must NOT be written.
        CHECK(wd_msl.find("oL[1] =") == std::string::npos);

        const TraceTape ad = trace_articulation_metal_dynamics(ortho, opt, 0);
        const std::string ad_msl = emit_metal_articulation_dynamics_kernel(ad, "ortho_ad", 2u, 2u, 2u, 1u, 4u);
        CHECK(ad_msl.find("oL[2] =") != std::string::npos);
        CHECK(ad_msl.find("oL[1] =") == std::string::npos);

        const StagedArticulationMetalDynamics st = trace_articulation_metal_staged_dynamics(ortho, opt, 0);
        const std::string st_msl = emit_metal_articulation_staged_dynamics_kernels(st, "ortho_st", 2u, 2u, 2u, 1u, 4u);
        CHECK(st_msl.find("oL[2] =") != std::string::npos);
        // P0-3: staged kernels must NOT have partial `P.refreshMass` guards around oL stores!
        CHECK(st_msl.find("P.refreshMass") == std::string::npos);
    }

    // P0-4: emit_metal_sparse_response_helpers uniformity, cross-world check, class cap, sentinel default.
    {
        // Multi-class model (2 distinct classes in 1 world) exercises switch + sentinel default.
        ModelData two_cls;
        two_cls.world_count = 1; two_cls.articulation_count = 2;
        two_cls.body_count = 3; two_cls.joint_count = 3;
        two_cls.coord_count = 3; two_cls.dof_count = 3;
        two_cls.is_uniform_world_layout = true;
        two_cls.world_art_start = {0, 2}; two_cls.world_body_start = {0, 3};
        two_cls.world_joint_start = {0, 3}; two_cls.world_coord_start = {0, 3}; two_cls.world_dof_start = {0, 3};
        two_cls.art_joint_start = {0, 1, 3}; two_cls.art_dof_start = {0, 1, 3};
        two_cls.art_world = {0, 0}; two_cls.art_dof_count = {1, 2}; two_cls.art_root_is_free = {0, 0};
        two_cls.joint_q_start = {0, 1, 2, 3}; two_cls.joint_qd_start = {0, 1, 2, 3};
        two_cls.joint_type = {
            static_cast<int32_t>(JointType::Revolute),
            static_cast<int32_t>(JointType::Revolute),
            static_cast<int32_t>(JointType::Revolute),
        };
        two_cls.joint_parent = {-1, -1, 1}; two_cls.joint_child = {0, 1, 2};
        two_cls.joint_ancestor = {-1, -1, 1}; two_cls.joint_art = {0, 1, 1};
        const std::string hdr = emit_metal_sparse_response_helpers(two_cls, 0);
        CHECK(!hdr.empty());
        CHECK(hdr.find("default: return STEEL_COMPILED_MAX_ART_DOF;") != std::string::npos);
        CHECK(hdr.find("if (art < 0) return STEEL_COMPILED_MAX_ART_DOF;") != std::string::npos);

        // Negative art_dof_count must be rejected safely.
        ModelData neg_nd = two_cls;
        neg_nd.art_dof_count[0] = -1;
        CHECK(emit_metal_sparse_response_helpers(neg_nd, 0).empty());

        // Non-uniform multi-world layout must return "".
        ModelData non_unif = build_heterogeneous_3world_scene();
        non_unif.is_uniform_world_layout = false;
        CHECK(emit_metal_sparse_response_helpers(non_unif, 0).empty());

        // Even if is_uniform_world_layout is erroneously true, differing world topologies must return ""!
        non_unif.is_uniform_world_layout = true;
        CHECK(emit_metal_sparse_response_helpers(non_unif, 0).empty());

        // Exceeding 12 distinct classes must return "".
        ModelData many_classes;
        many_classes.world_count = 1;
        many_classes.articulation_count = 13;
        many_classes.is_uniform_world_layout = true;
        many_classes.world_art_start = {0, 13};
        int32_t j_cursor = 0;
        for (int32_t a = 0; a < 13; ++a) {
            const int32_t nd_a = a + 1;  // 13 distinct DOF counts (1..13)
            many_classes.art_joint_start.push_back(j_cursor);
            many_classes.art_dof_start.push_back(j_cursor);
            many_classes.art_dof_count.push_back(nd_a);
            many_classes.art_world.push_back(0);
            many_classes.art_root_is_free.push_back(0);
            for (int32_t k = 0; k < nd_a; ++k) {
                many_classes.joint_q_start.push_back(j_cursor + k);
                many_classes.joint_qd_start.push_back(j_cursor + k);
                many_classes.joint_type.push_back(static_cast<int32_t>(JointType::Revolute));
                many_classes.joint_parent.push_back(k == 0 ? -1 : (j_cursor + k - 1));
                many_classes.joint_child.push_back(j_cursor + k);
                many_classes.joint_ancestor.push_back(k == 0 ? -1 : (j_cursor + k - 1));
                many_classes.joint_art.push_back(a);
            }
            j_cursor += nd_a;
        }
        many_classes.art_joint_start.push_back(j_cursor);
        many_classes.art_dof_start.push_back(j_cursor);
        many_classes.joint_q_start.push_back(j_cursor);
        many_classes.joint_qd_start.push_back(j_cursor);
        many_classes.body_count = j_cursor;
        many_classes.joint_count = j_cursor;
        many_classes.coord_count = j_cursor;
        many_classes.dof_count = j_cursor;
        many_classes.world_body_start = {0, j_cursor};
        many_classes.world_joint_start = {0, j_cursor};
        many_classes.world_coord_start = {0, j_cursor};
        many_classes.world_dof_start = {0, j_cursor};
        CHECK(emit_metal_sparse_response_helpers(many_classes, 0).empty());
    }

    // P1-1: Unified velocity prescaling parity (ke > 0, kd == 0 at dt == 0 vs dt > 0, and closures).
    {
        ModelData pm = build_constrained_4dof_chain();
        pm.target_ke = {100.0f, 0.0f, 0.0f, 0.0f};
        pm.target_kd = {0.0f, 0.0f, 0.0f, 0.0f};
        pm.effort_limit = {10.0f, std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
        pm.velocity_limit = {1.0f, std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
        pm.initial_qd = {4.0f, 2.0f, 0.0f, 0.0f};
        pm.finalize_integrated();

        Options opt;
        opt.fuse_joint_velocity_limits = true;

        // At dt == 0, ke*dt + kd == 0 -> bounded_drive is FALSE -> DOF 0 is NOT fused -> prescales whole art!
        // At dt > 0, ke*dt + kd > 0 -> bounded_drive is TRUE -> DOF 0 IS fused -> does NOT prescale DOF 1!
        const TraceTape t = trace_articulation_metal_dynamics(pm, opt, 0);
        const float grav[3] = {0.0f, 0.0f, -9.81f};
        std::vector<float> z4(4, 0.0f), rad4(4, 0.1f);
        for (float dt_val : {0.0f, 0.004f}) {
            RefSolver ref(pm, opt);
            OwnedState st(ref.model());
            StateView sv = st.view();
            if (dt_val > 0.0f) {
                CHECK(ref.prepare_step(sv, dt_val) == Status::Ok);
            }
            float dt_arr[1] = {dt_val};
            const float* ins8[8] = {
                pm.initial_q.data(), pm.initial_qd.data(), pm.initial_target_pos.data(),
                pm.initial_target_vel.data(), z4.data(), grav, dt_arr, rad4.data(),
            };
            std::vector<float> bq(32), bc(16), ao(4), js(24), qdw(4), vh(4), l(16), sp(4), mo(24);
            float* outs9[9] = {bq.data(), bc.data(), ao.data(), js.data(), qdw.data(),
                               vh.data(), l.data(), sp.data(), mo.data()};
            t.evaluate(ins8, outs9);
            if (dt_val == 0.0f) {
                // Prescaled by 1.0 / 4.0 = 0.25 -> qdw[0] == 1.0, qdw[1] == 0.5!
                CHECK_NEAR(qdw[0], 1.0f, 1e-5);
                CHECK_NEAR(qdw[1], 0.5f, 1e-5);
            } else {
                // Fused -> no articulation prescale -> qdw matches RefSolver's qd_work!
                CHECK_NEAR(qdw[0], ref.workspace().qd_work[0], 1e-5);
                CHECK_NEAR(qdw[1], ref.workspace().qd_work[1], 1e-5);
                CHECK_NEAR(qdw[1], 2.0f, 1e-5);
            }
        }

        // With closures + closure_direct_solve == true, fused is disabled -> prescales even at dt > 0!
        ModelData pm_cl = pm;
        pm_cl.closure_body_a = {0};
        pm_cl.closure_body_b = {3};
        Options opt_cd = opt;
        opt_cd.closure_direct_solve = true;
        const TraceTape t_cl = trace_world_metal_dynamics(pm_cl, opt_cd, 0);
        float dt_pos[1] = {0.004f};
        const float* ins_cl[8] = {
            pm_cl.initial_q.data(), pm_cl.initial_qd.data(), pm_cl.initial_target_pos.data(),
            pm_cl.initial_target_vel.data(), z4.data(), grav, dt_pos, rad4.data(),
        };
        std::vector<float> bq(32), bc(16), ao(4), js(24), qdw(4), vh(4), l(16), sp(4), mo(24);
        float* outs_cl[9] = {bq.data(), bc.data(), ao.data(), js.data(), qdw.data(),
                             vh.data(), l.data(), sp.data(), mo.data()};
        t_cl.evaluate(ins_cl, outs_cl);
        CHECK_NEAR(qdw[0], 1.0f, 1e-5);
        CHECK_NEAR(qdw[1], 0.5f, 1e-5);
    }

    // P1-2: Multi-step finite-effort drive warm-start parity at low iteration count (iterations=2).
    {
        const ModelData m = build_constrained_4dof_chain();
        Options low_opt;
        low_opt.iterations = 2;
        BakeConfig cfg;
        cfg.loop_rolled_pgs = true;
        const TraceTape tape = trace_world_full_step(m, low_opt, 0, cfg);
        CHECK(tape.input_slots().size() == 8u);
        CHECK(tape.output_slots().size() == 3u);

        const std::string msl = emit_metal_batched_world_step(tape, "warm_test", 4, 4, true);
        const size_t n_warm = tape.input_slots()[7].size;
        CHECK(n_warm == 12u);  // 8 finite limit rows + 4 drive rows
        CHECK(msl.find("float rlam[12]") != std::string::npos);

        RefSolver ref(m, low_opt);
        OwnedState st(ref.model());
        std::vector<float> q = m.initial_q, qd = m.initial_qd, lam(n_warm, 0.0f);
        std::vector<float> q_n(4), qd_n(4), lam_n(n_warm, 0.0f), z4(4, 0.0f);
        const float grav[3] = {0.0f, 0.0f, -9.81f};
        float dt_arr[1] = {0.004f};
        for (int step = 0; step < 10; ++step) {
            StateView sv = st.view();
            CHECK(ref.step(sv, 0.004f) == Status::Ok);
            const float* ins[8] = {q.data(), qd.data(), m.initial_target_pos.data(),
                                   m.initial_target_vel.data(), z4.data(), grav, dt_arr, lam.data()};
            float* outs[3] = {q_n.data(), qd_n.data(), lam_n.data()};
            tape.evaluate(ins, outs);
            q = q_n; qd = qd_n; lam = lam_n;
        }
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q[static_cast<size_t>(i)], st.q[static_cast<size_t>(i)], 5e-5);
            CHECK_NEAR(qd[static_cast<size_t>(i)], st.qd[static_cast<size_t>(i)], 2e-4);
        }

        // Dynamic limit-row shift with joint_limit_activation_gap = 0.0 must match RefSolver!
        ModelData lim_m = build_constrained_4dof_chain();
        for (int i = 0; i < 4; ++i) {
            lim_m.limit_lower[static_cast<size_t>(i)] = -0.25f;
            lim_m.limit_upper[static_cast<size_t>(i)] = 0.25f;
            lim_m.initial_target_pos[static_cast<size_t>(i)] = 0.48f;
            lim_m.effort_limit[static_cast<size_t>(i)] = 40.0f;
            lim_m.target_ke[static_cast<size_t>(i)] = 80.0f;
            lim_m.target_kd[static_cast<size_t>(i)] = 8.0f;
        }
        Options gap0_opt;
        gap0_opt.iterations = 12;
        gap0_opt.joint_limit_activation_gap = 0.0f;
        const TraceTape gap0_tape = trace_world_full_step(lim_m, gap0_opt, 0, cfg);
        const size_t n_warm0 = gap0_tape.input_slots()[7].size;
        CHECK(n_warm0 == 12u);
        RefSolver ref0(lim_m, gap0_opt);
        OwnedState st0(ref0.model());
        std::vector<float> q0 = lim_m.initial_q, qd0 = lim_m.initial_qd, lam0(n_warm0, 0.0f);
        std::vector<float> q0_n(4), qd0_n(4), lam0_n(n_warm0, 0.0f);
        float dt240[1] = {1.0f / 240.0f};
        for (int step = 0; step < 20; ++step) {
            StateView sv = st0.view();
            CHECK(ref0.step(sv, dt240[0]) == Status::Ok);
            const float* ins[8] = {q0.data(), qd0.data(), lim_m.initial_target_pos.data(),
                                   lim_m.initial_target_vel.data(), z4.data(), grav, dt240, lam0.data()};
            float* outs[3] = {q0_n.data(), qd0_n.data(), lam0_n.data()};
            gap0_tape.evaluate(ins, outs);
            q0 = q0_n; qd0 = qd0_n; lam0 = lam0_n;
        }
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(q0[static_cast<size_t>(i)], st0.q[static_cast<size_t>(i)], 5e-5);
            CHECK_NEAR(qd0[static_cast<size_t>(i)], st0.qd[static_cast<size_t>(i)], 5e-4);
        }
    }

    // P1-3: trace_world_metal_full_step rejects every constraint feature in C++!
    {
        ModelData base;
        base.world_count = 1; base.articulation_count = 1; base.body_count = 1;
        base.joint_count = 1; base.coord_count = 1; base.dof_count = 1;
        base.is_uniform_world_layout = true; base.ground_enabled = false;
        base.world_art_start = {0, 1}; base.world_body_start = {0, 1};
        base.world_joint_start = {0, 1}; base.world_coord_start = {0, 1}; base.world_dof_start = {0, 1};
        base.art_joint_start = {0, 1}; base.art_dof_start = {0, 1};
        base.art_world = {0}; base.art_dof_count = {1}; base.art_root_is_free = {0};
        base.joint_q_start = {0, 1}; base.joint_qd_start = {0, 1};
        base.joint_type = {static_cast<int32_t>(JointType::Revolute)};
        base.joint_parent = {-1}; base.joint_child = {0}; base.joint_ancestor = {-1}; base.joint_art = {0};
        base.joint_xp = {Transformf::identity()}; base.joint_xc = {Transformf::identity()};
        base.joint_axis = {Vec3f(0.0f, 1.0f, 0.0f)}; base.joint_dof_axis = base.joint_axis;
        base.body_mass = {1.0f}; base.body_inertia = {Vec3f(0.05f, 0.05f, 0.05f)};
        base.body_com = {Vec3f::zero()}; base.body_shape = {ShapeDesc{}}; base.body_world = {0};
        base.initial_q = {0.1f}; base.initial_qd = {0.0f};
        base.initial_target_pos = {0.0f}; base.initial_target_vel = {0.0f};
        base.finalize_integrated();
        Options opt;
        CHECK(!trace_world_metal_full_step(base, opt, 0).outputs().empty());

        auto check_rejected = [&](auto mutator) {
            ModelData m = base;
            mutator(m);
            m.finalize_integrated();
            CHECK(trace_world_metal_full_step(m, opt, 0).outputs().empty());
        };
        check_rejected([](ModelData& m) { m.limit_lower[0] = -0.5f; });
        check_rejected([](ModelData& m) { m.velocity_limit[0] = 2.0f; });
        check_rejected([](ModelData& m) { m.joint_friction[0] = 0.2f; });
        check_rejected([](ModelData& m) { m.target_ke[0] = 10.0f; m.effort_limit[0] = 5.0f; });
        check_rejected([](ModelData& m) { m.ground_enabled = true; m.body_shape[0] = ShapeDesc{ShapeType::Sphere, Vec3f(0.1f, 0.0f, 0.0f)}; });
        check_rejected([](ModelData& m) { m.body_max_linear_speed[0] = 10.0f; });
        check_rejected([](ModelData& m) { m.closure_body_a = {0}; m.closure_body_b = {0}; });
        check_rejected([](ModelData& m) {
            MimicConstraint mc; mc.follower_dof = 0; mc.leader_dof = 0; mc.follower_coord = 0; mc.leader_coord = 0;
            m.mimics.push_back(mc);
        });
    }

    // P1-5 & P2: Dimension/slot validation in Metal emitters + solver_full_step_only default & SOA zero-init.
    {
        const ModelData m = build_constrained_4dof_chain();
        Options opt;
        const TraceTape step_tape = trace_world_full_step(m, opt, 0);
        // Mismatched nq/nd must return "".
        CHECK(emit_metal_batched_world_step(step_tape, "bad_dim", 5, 4, true).empty());
        CHECK(emit_metal_batched_world_step(step_tape, "bad_dim", 4, 5, true).empty());
        // Default solver_full_step_only == true omits the 4 dead AoS/SoA variants.
        const std::string slim = emit_metal_batched_world_step(step_tape, "slim", 4, 4, true);
        CHECK(slim.find("slim_solver_full_step") != std::string::npos);
        CHECK(slim.find("slim_substep_aos") == std::string::npos);
        // Opt-in solver_full_step_only == false emits zero-initialized SOA scratch arrays.
        const std::string full = emit_metal_batched_world_step(step_tape, "full", 4, 4, true, true, false);
        CHECK(full.find("full_substep_soa") != std::string::npos);
        CHECK(full.find("= {0.0f};") != std::string::npos);

        // Articulation & staged Metal emitters reject world dimensions smaller than the articulation cleanly.
        const TraceTape ad = trace_articulation_metal_dynamics(m, opt, 0);
        CHECK(emit_metal_articulation_dynamics_kernel(ad, "bad_ad", 2u, 4u, 4u, 1u, 16u).empty());
        CHECK(emit_metal_articulation_dynamics_kernel(ad, "bad_ad", 4u, 4u, 4u, 1u, 4u).empty());
        const StagedArticulationMetalDynamics st = trace_articulation_metal_staged_dynamics(m, opt, 0);
        CHECK(emit_metal_articulation_staged_dynamics_kernels(st, "bad_st", 4u, 2u, 4u, 1u, 16u).empty());
        CHECK(emit_metal_articulation_staged_dynamics_kernels(st, "bad_st", 4u, 4u, 4u, 1u, 4u).empty());
    }

    // P1-6: Tight Pythagorean tolerance (1e-12) + is_provably_nonneg soundness on Sqrt/Rsqrt.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 2u);
            const uint32_t sy = t.add_output_slot("y", 3u);
            const TraceScalar a = TraceScalar::input(sx, 0u);
            const TraceScalar x = TraceScalar::input(sx, 1u);
            const TraceScalar s = ops::sin(a);
            const TraceScalar c = ops::cos(a);
            // Must NOT snap 2e-7 perturbation to constant 1.0!
            const TraceScalar y0 = TraceScalar(1.0 + 2e-7) * (s * s) + (c * c);
            // abs(sqrt(x)) must NOT fold away abs() when x may be negative (or misclassify NaN)!
            const TraceScalar sq = ops::sqrt(x);
            const TraceScalar y1 = ops::select(ops::ge(sq, TraceScalar(0.0)), TraceScalar(1.0), TraceScalar(0.0));
            const TraceScalar rsq = TraceScalar(1.0) / ops::sqrt(x);
            const TraceScalar y2 = ops::select(ops::ge(rsq, TraceScalar(0.0)), TraceScalar(1.0), TraceScalar(0.0));
            t.record_output(sy, 0u, y0.id);
            t.record_output(sy, 1u, y1.id);
            t.record_output(sy, 2u, y2.id);
            t.compact_dce();
        }
        CHECK(t.nodes()[t.outputs()[0].node_id].op != TraceOp::Const);
        double xin[2] = {1.5707963267948966, -1.0};
        double yout[3] = {};
        const double* ins[1] = {xin};
        double* outs[1] = {yout};
        t.evaluate(ins, outs);
        CHECK_NEAR(yout[0], 1.0 + 2e-7, 1e-12);
        // For x = -1: sqrt(-1) is NaN, NaN >= 0 is false -> y1 == 0.0, y2 == 0.0!
        CHECK_NEAR(yout[1], 0.0, 1e-12);
        CHECK_NEAR(yout[2], 0.0, 1e-12);
    }

    // P1-7: compact_dce drops invalid & shadowed duplicate outputs and cleans dead producers.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 1u);
            const uint32_t sy = t.add_output_slot("y", 1u);
            const TraceScalar x = TraceScalar::input(sx, 0u);
            const TraceScalar dead_val = ops::sin(x) + ops::cos(x);
            const TraceScalar live_val = x * TraceScalar(3.0);
            t.record_output(sy, 0u, dead_val.id);
            t.record_output(sy, 0u, live_val.id);  // Shadows previous write to (sy, 0)!
            t.record_output(sy, 0u, 999999u);      // Out-of-range invalid node_id!
            t.compact_dce();
        }
        CHECK(t.outputs().size() == 1u);
        for (const auto& n : t.nodes()) {
            CHECK(n.op != TraceOp::Sin && n.op != TraceOp::Cos);
        }
        float xin[1] = {2.5f}, yout[1] = {};
        const float* ins[1] = {xin};
        float* outs[1] = {yout};
        t.evaluate(ins, outs);
        CHECK_NEAR(yout[0], 7.5f, 1e-6);
    }

    // P2: Unified STEEL_COMPILED_MATH_HELPERS guard for expm1/log1p in MetalSL.
    {
        TraceTape t;
        {
            TraceTape::Scope sc(t);
            const uint32_t sx = t.add_input_slot("x", 1u);
            const uint32_t sy = t.add_output_slot("y", 2u);
            const TraceScalar x = TraceScalar::input(sx, 0u);
            t.record_output(sy, 0u, ops::expm1(x).id);
            t.record_output(sy, 1u, ops::log1p(x).id);
            t.compact_dce();
        }
        CodegenOptions cg;
        cg.function_name = "math_helper_test";
        cg.target = CodegenTarget::MetalSL;
        const std::string msl = emit_kernel(t, cg);
        CHECK(msl.find("#ifndef STEEL_COMPILED_MATH_HELPERS") != std::string::npos);
        CHECK(msl.find("!isfinite(x)") != std::string::npos);
    }
}

}  // namespace

int main() {
    test_end_to_end_auto_compilation_and_jit();
    test_agentic_scene_specialization_and_verifier();
    test_p1_1_baked_articulation_runtime_dt();
    test_p1_2_all_downstream_stages_verified_against_noop();
    test_p1_baked_kernels_invalidated_on_live_edits();
    test_p2_verifier_catches_discarded_contact_compliance_and_material_props();
    test_metal_world_codegen_and_c_abi();
    test_tier1_algebraic_rewrites_and_intrinsics();
    test_tier1_dynamic_parameter_masks();
    test_tier2_structured_loop_rolled_pgs_and_opaque_calls();
    test_tier3_live_range_scheduler_fission_and_cost_model();
    test_compiler_hardening_regressions();
    test_mimic_and_closure_compilation();
    test_articulation_class_staged_and_sparse_response_codegen();
    test_pr_review_regressions();

    std::printf("test_tracing_and_specialization: %d checks passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
