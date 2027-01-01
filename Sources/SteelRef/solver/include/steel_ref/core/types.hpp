// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace steel_ref {

// ── Enums (ABI-aligned with steel.h and SteelModel.swift) ──────────────────

enum class JointType : int32_t {
    Prismatic = 0,
    Revolute = 1,
    Fixed = 2,
    Free = 3,
    Ball = 4,
    D6 = 5,
    Cable = 6,
};

inline bool joint_has_scalar_coords(JointType t) noexcept {
    return t == JointType::Prismatic || t == JointType::Revolute || t == JointType::D6;
}

enum class ShapeType : int32_t {
    None = 0,
    Sphere = 1,
    Box = 2,
    Capsule = 3,
    ConvexHull = 5,
    Cylinder = 6,
    Cone = 7,
    Ellipsoid = 8,
    Plane = 9,
};

struct ShapeDesc {
    ShapeType type = ShapeType::None;
    Vec3f size = Vec3f::zero();  // sphere:(r,0,0), box:(hx,hy,hz), capsule:(r,half_len,0)

    float patch_radius() const noexcept {
        switch (type) {
            case ShapeType::Sphere: return size.x;
            case ShapeType::Box: return std::sqrt(size.x * size.x + size.y * size.y + size.z * size.z);
            case ShapeType::Capsule: return size.x + size.y;
            default: return 0.0f;
        }
    }
};

enum class RowType : int32_t {
    Contact = 0,
    Friction = 2,
    JointLimit = 3,
    VelocityLimit = 4,
    Bilateral = 5,
    Drive = 8,
    Rotor = 9,
    JointFriction = 10,
    Rolling = 11,
    Spin = 12,
    Mimic = 13,
    Torsion = 14,
};

enum ContactFlag : uint8_t {
    kContactHardTarget = 1u << 0,
    kContactInvalidHistory = 1u << 1,
    kContactImpact = 1u << 2,
    kContactStartedSliding = 1u << 3,
    kContactRebound = 1u << 5,
};

enum class FrictionModel : int32_t {
    Patch = 1,
    Point = 2,
    Bisection = 3,
    BisectionDeSaxce = 4,
    CoulombNewton = 5,
};

inline int friction_coupled_mode(FrictionModel m) noexcept {
    switch (m) {
        case FrictionModel::Bisection: return 1;
        case FrictionModel::BisectionDeSaxce: return 2;
        case FrictionModel::CoulombNewton: return 3;
        default: return 0;
    }
}

enum class ImpactModel : int32_t {
    AnalyticTargets = 0,
    SteelBias = 1,
};

enum class ContactReductionPolicy : int32_t {
    AllWitnesses = 0,
    SupportPolygon = 1,
    SpatialExtremes = 2,
};

enum class ContactResponse : int32_t {
    Immediate = 0,
    Propagation = 1,
};

enum class ContactStorageMode : int32_t {
    Compatible = 0,
    ExternalOnly = 1,
};

enum ObservableMask : uint32_t {
    kObserveNone = 0u,
    kObserveContactForce = 1u << 0,
    kObserveBodyParentForce = 1u << 1,
};

// ── Options & Capacity (exact Newton SolverSteel defaults) ─────────────────

struct ConstraintFamilyLimits {
    int32_t articulation = 32;
    int32_t free_body = 512;
    int32_t propagation = 0;  // 0 => articulation + free_body

    int32_t effective_propagation() const noexcept {
        return propagation > 0 ? propagation : (articulation + free_body);
    }
};

struct Capacity {
    int32_t max_rows_per_world = 64;
    int32_t max_contact_pairs_per_world = 64;
    bool has_constraint_families = false;
    ConstraintFamilyLimits families{};
};

struct IterationBudget {
    int32_t position_iterations = 12;
    int32_t velocity_iterations = 0;
    int32_t closure_extra_iterations = 0;
};

struct Options {
    static constexpr float kContactEndGapSlop = 1.0e-6f;
    static constexpr float kPatchAnchorBeta = 0.2f;
    static constexpr float kPrescribedArmature = 1.0e10f;

    int32_t iterations = 12;
    int32_t velocity_iterations = 0;
    bool nesterov_momentum = false;
    bool pinch_blocks = false;
    int32_t impact_completion_iterations = -1;  // <0 => unset

    // Sleeping
    bool sleep_enabled = false;
    bool sleep_requires_physical_support = true;
    float sleep_linear_speed = 0.05f;
    float sleep_angular_speed = 0.15f;
    float sleep_motion_threshold = 0.0f;
    int32_t sleep_steps = 60;
    float sleep_quiet_time = 0.5f;  // <0 => use sleep_steps

    // PGS & integration
    float beta = 0.2f;
    float cfm = 1.0e-6f;
    float omega = 1.0f;
    float angular_damping = 0.05f;
    float restitution_velocity_threshold = 0.5f;
    float max_depenetration_velocity = 1.0e6f;
    bool fuse_joint_velocity_limits = true;

    // Loop closures
    float closure_compliance = 0.02f;
    float closure_compliance_soft = 2.0e-5f;
    float closure_singular_diag = 3.0e-5f;
    int32_t closure_extra_iterations = 0;
    bool closure_warmstart = false;
    float closure_max_recovery_velocity = 1.0f;
    bool closure_eigenbasis = false;
    bool closure_direct_solve = false;
    float closure_direct_eps = 1.0e-3f;
    int32_t closure_direct_refinements = 2;
    int32_t closure_direct_response_refinements = 1;
    float closure_direct_pivot_shift = 1.0e-3f;
    float closure_direct_pivot_floor = -1.0f;  // <0 => automatic

    // Cadence & propagation
    int32_t propagation_interval = 1;
    int32_t mass_matrix_interval = 1;
    int32_t prepare_interval = 1;

    // Contacts & friction
    float contact_margin = 0.004f;
    float contact_gap_gate = std::numeric_limits<float>::infinity();
    float contact_speculative_scale = 1.0f;
    float contact_hertz = -1.0f;  // <= 0 => disabled
    float contact_damping_ratio = 1.0f;
    bool contact_surface_normal_velocity = false;
    bool scale_saturated_drives = false;
    float convergence_epsilon = 0.0f;
    bool contact_compliance = false;
    float velocity_limit_activation_fraction = 0.0f;
    float mass_matrix_relative_load = 0.0f;
    ImpactModel impact_model = ImpactModel::SteelBias;
    float joint_limit_activation_gap = 0.05f;
    float joint_limit_activation_speed_scale = 2.0f;
    bool contact_warmstart = false;
    float contact_warmstart_decay = 1.0f;
    ContactReductionPolicy contact_reduction_policy = ContactReductionPolicy::AllWitnesses;
    float contact_reduction_cell_size = 0.06f;
    float speculative_contact_gap_max = -1.0f;  // <0 => unset
    FrictionModel friction_model = FrictionModel::Patch;
    uint32_t observables = kObserveNone;
    MaterialCombine friction_combine = MaterialCombine::Average;
    MaterialCombine restitution_combine = MaterialCombine::Average;

    // Optional constraint families override
    bool has_constraint_families = false;
    ConstraintFamilyLimits constraint_families{};

    float effective_closure_direct_pivot_floor() const noexcept {
        if (closure_direct_pivot_floor >= 0.0f) return closure_direct_pivot_floor;
        const float ratio = std::min(1.0f, closure_direct_eps / 1.0e-3f);
        return 1.0e-4f * ratio;
    }

    IterationBudget iteration_budget() const noexcept {
        return {std::max(iterations, 0),
                std::max(velocity_iterations, 0),
                std::max(closure_extra_iterations, 0)};
    }

    /// Deterministic non-zero hash of options baked into traced articulation dynamics kernels.
    uint64_t compute_dynamics_options_hash() const noexcept;

    /// Exact Newton PR #6127 55-step bisection for frequency-based contact impedance.
    void resolved_contact_impedance(
        float dt, int32_t pos_iters, int32_t vel_iters, int32_t substeps,
        float& out_beta, float& out_impedance
    ) const noexcept {
        out_beta = beta;
        out_impedance = 0.0f;
        if (!std::isfinite(contact_hertz) || contact_hertz <= 0.0f || dt <= 0.0f || pos_iters <= 0) {
            return;
        }
        constexpr double kPi = 3.14159265358979323846;
        const double d = 2.0 * static_cast<double>(std::max(contact_damping_ratio, 0.0f));
        const double sub = static_cast<double>(std::max(substeps, 1));
        const double x_cap = std::min(kPi, std::min(4.0 * kPi / sub,
                                                    2.0 * kPi * static_cast<double>(contact_hertz) * static_cast<double>(dt)));
        auto stable = [&](double x) -> bool {
            const double a = x * (d + x);
            const double ratio = a / (1.0 + a);
            const double r = std::pow(ratio, static_cast<double>(pos_iters));
            return (x * x) * r <= a * (1.0 - r) + static_cast<double>(std::max(vel_iters, 0));
        };
        double x = x_cap;
        if (!stable(x)) {
            double lo = 0.0, hi = x_cap;
            for (int k = 0; k < 55; ++k) {
                const double mid = 0.5 * (lo + hi);
                if (stable(mid)) lo = mid; else hi = mid;
            }
            x = lo;
        }
        const double a = x * (d + x);
        if (a <= 0.0) return;
        out_beta = static_cast<float>(x / (d + x));
        out_impedance = static_cast<float>(1.0 / a);
    }
};

// ── Kinematic Rotations, Contact Leaves & Auxiliary Structs ────────────────

struct SurfaceRotation {
    Vec3f origin = Vec3f::zero();
    Vec3f angular = Vec3f::zero();

    Vec3f velocity_at(const Vec3f& p) const noexcept {
        return cross(angular, p - origin);
    }
};

struct KinematicRotation {
    int32_t scene_body = -1;
    Transformf initial_pose = Transformf::identity();
    Vec3f angular_velocity = Vec3f::zero();
};

struct ContactPatchLeaf {
    Vec3f center = Vec3f::zero();
    float radius = 0.0f;
    float dynamic_friction = 0.0f;
    bool is_sphere = false;
    bool is_infinite_plane = false;
    float surface_margin = 0.0f;
    Vec3f box_half_extents = Vec3f::zero();
    Quatf box_rotation = Quatf::identity();
};

struct MimicConstraint {
    int32_t follower_dof = 0;
    int32_t leader_dof = 0;
    int32_t follower_coord = 0;
    int32_t leader_coord = 0;
    float offset = 0.0f;
    float scale = 1.0f;
    bool enabled = true;
};

struct SpatialForce {
    Vec3f force = Vec3f::zero();
    Vec3f torque = Vec3f::zero();
};

struct ContactForce {
    int32_t world = 0;
    int32_t body_a = -1;
    int32_t body_b = -1;
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    uint32_t feature = 0;
    Vec3f point = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    SpatialForce wrench{};
};

struct BodyState {
    Transformf pose = Transformf::identity();
    Vec3f linear_velocity = Vec3f::zero();
    Vec3f angular_velocity = Vec3f::zero();
};

struct RowCapacityUsage {
    int32_t capacity = 0;
    int32_t demanded = 0;
    int32_t emitted = 0;
    bool overflowed() const noexcept { return demanded > emitted; }
};

struct StageTimings {
    double forward_inverse_dynamics = 0.0;
    double mass_matrix = 0.0;
    double factorization = 0.0;
    double contact_production = 0.0;
    double contact_row_assembly = 0.0;
    double response_solve = 0.0;
    double warm_start = 0.0;
    double position_pgs = 0.0;
    double warm_persistence = 0.0;
    double velocity_pgs = 0.0;
    double integration = 0.0;
    double total = 0.0;
};

// ── ModelData (Flat CSR Multi-World Model) ─────────────────────────────────

struct ModelData {
    // Global counts & CSR world layout
    int32_t world_count = 1;
    int32_t articulation_count = 0;
    int32_t body_count = 0;
    int32_t joint_count = 0;
    int32_t coord_count = 0;
    int32_t dof_count = 0;
    bool is_uniform_world_layout = true;

    std::vector<int32_t> world_art_start{0};
    std::vector<int32_t> world_body_start{0};
    std::vector<int32_t> world_joint_start{0};
    std::vector<int32_t> world_coord_start{0};
    std::vector<int32_t> world_dof_start{0};

    // Per-articulation arrays
    std::vector<int32_t> art_joint_start{0};
    std::vector<int32_t> art_dof_start{0};
    std::vector<int32_t> art_world;
    std::vector<int32_t> art_dof_count;
    std::vector<int32_t> art_root_is_free;

    // Per-joint arrays
    std::vector<int32_t> joint_type;  // JointType
    std::vector<int32_t> joint_parent;
    std::vector<int32_t> joint_child;
    std::vector<int32_t> joint_ancestor;
    std::vector<int32_t> joint_q_start{0};
    std::vector<int32_t> joint_qd_start{0};
    std::vector<int32_t> joint_art;
    std::vector<Transformf> joint_xp;
    std::vector<Transformf> joint_xc;
    std::vector<Vec3f> joint_axis;
    std::vector<int32_t> joint_d6_linear_count;
    std::vector<Quatf> joint_rest_q;
    std::vector<float> joint_dahl_eps_max;
    std::vector<float> joint_dahl_tau;

    // Per-DOF arrays
    std::vector<Vec3f> joint_dof_axis;
    std::vector<Vec3f> solve_dof_axis;
    std::vector<float> armature;
    std::vector<float> target_ke;
    std::vector<float> target_kd;
    std::vector<float> passive_stiffness;
    std::vector<float> passive_damping;
    std::vector<float> spring_reference;
    std::vector<float> joint_friction;
    std::vector<float> joint_friction_load_coeff;
    std::vector<float> effort_limit;
    std::vector<uint8_t> clamps_explicit_drive_effort;
    std::vector<float> limit_lower;
    std::vector<float> limit_upper;
    std::vector<float> velocity_limit;

    // Per-body arrays
    std::vector<float> body_mass;
    std::vector<float> body_gravity_scale;
    // (angular_damping, linear_damping, max_depenetration_speed, kinematic_flag)
    std::vector<float> body_angular_damping;
    std::vector<float> body_linear_damping;
    std::vector<float> body_max_depenetration_speed;
    std::vector<uint8_t> body_kinematic;
    std::vector<float> body_max_linear_speed;
    std::vector<float> body_max_angular_speed;
    std::vector<Vec3f> body_inertia;
    std::vector<Vec3f> body_com;
    std::vector<ShapeDesc> body_shape;
    std::vector<float> body_friction;
    std::vector<float> body_restitution;
    std::vector<Vec2f> body_angular_friction;  // (torsional, rolling)
    std::vector<float> body_adhesion;
    std::vector<float> body_torsion_radius;
    std::vector<float> body_contact_gap;       // NaN => unset
    std::vector<int32_t> body_world;
    std::vector<float> body_compliance_ke;     // optional per-body contact stiffness
    std::vector<float> body_compliance_kd;     // optional per-body contact damping

    // Gravity & authored body drag
    Vec3f gravity{0.0f, 0.0f, -9.81f};
    std::vector<Vec3f> world_gravities;
    std::vector<Vec3f> art_gravities;
    float authored_linear_damping = 0.0f;
    float authored_angular_damping = 0.0f;

    // Analytic ground z=0 & shared static shapes
    bool ground_enabled = true;
    float ground_friction = 0.8f;
    float ground_restitution = 0.0f;
    Vec2f ground_angular_friction = Vec2f::zero();
    float ground_adhesion = 0.0f;
    float ground_torsion_radius = 0.0f;
    float ground_contact_gap = std::numeric_limits<float>::quiet_NaN();

    std::vector<ShapeDesc> static_shapes;
    std::vector<Transformf> static_poses;
    std::vector<float> static_friction;
    std::vector<float> static_restitution;
    std::vector<Vec2f> static_angular_friction;
    std::vector<float> static_adhesion;
    std::vector<float> static_torsion_radius;
    std::vector<float> static_contact_gap;

    // Collision exclusions: (min<<32)|max for dynamic pairs, (body<<32)|static_idx for static
    std::unordered_set<uint64_t> collision_excluded;
    std::unordered_set<uint64_t> collision_excluded_static;
    bool collision_excluded_is_global = false;

    // External contact shape mappings
    std::vector<int32_t> contact_body_of_shape;
    bool contact_body_of_shape_is_global = false;
    std::vector<int32_t> contact_shape_sources;
    std::vector<ContactPatchLeaf> contact_patch_leaves;
    std::vector<float> non_colliding_patch_radii;
    std::vector<float> contact_shape_gaps;
    std::vector<Vec2f> contact_shape_adhesion;  // (adhesion_N, adhesive_gap_m)
    std::vector<float> contact_shape_torsion_radius;
    std::vector<Vec2f> contact_shape_angular_friction;
    std::vector<uint32_t> contact_reduction_groups;
    std::vector<KinematicRotation> kinematic_rotations;
    std::vector<int32_t> kinematic_rotation_of_shape;
    std::vector<int32_t> contact_shape_of_body;
    std::vector<int32_t> contact_shape_of_static;
    int32_t ground_contact_shape = -1;

    // Loop closures (rigid + rotor + cable + grasp slots)
    std::vector<int32_t> closure_body_a;
    std::vector<int32_t> closure_body_b;
    std::vector<Vec3f> closure_r_a;
    std::vector<Vec3f> closure_r_b;
    std::vector<Quatf> closure_rest_rot;
    std::vector<int32_t> closure_lock_rot;
    std::vector<uint8_t> closure_enabled;
    std::vector<Vec3f> closure_hinge_axis_a;
    std::vector<Vec3f> closure_hinge_axis_b;
    std::vector<float> closure_armature;
    std::vector<float> closure_damping;
    std::vector<float> closure_fracture;
    std::vector<int32_t> closure_fracture_linear;
    std::vector<int32_t> closure_starts_released;
    std::vector<int32_t> closure_world_start{0};
    std::vector<Vec3f> closure_target_linear;
    std::vector<Vec3f> closure_target_angular;

    // Cable closure parameters
    std::vector<int32_t> closure_is_cable;
    std::vector<Quatf> closure_cable_parent_rot;
    std::vector<Quatf> closure_cable_child_rot;
    std::vector<Quatf> closure_cable_rest_q;
    std::vector<float> closure_cable_ke;  // 6 floats per closure
    std::vector<float> closure_cable_kd;  // 6 floats per closure
    std::vector<float> closure_cable_dahl_eps_max;
    std::vector<float> closure_cable_dahl_tau;

    // Mimic constraints
    std::vector<MimicConstraint> mimics;

    // Authored frame tracking (for setBodyMassProperties principal-axis edits)
    std::vector<Quatf> authored_body_rotation;  // principal frame -> authored link frame

    // Initial state
    std::vector<float> initial_q;
    std::vector<float> initial_qd;
    std::vector<float> initial_target_pos;
    std::vector<float> initial_target_vel;

    // ── Derived topological metadata (computed in finalize_integrated) ─────
    std::vector<int32_t> body_joint;
    std::vector<int32_t> art_of_dof;
    std::vector<int32_t> dof_joint;
    std::vector<int32_t> dof_parent_local;
    std::vector<uint8_t> body_has_response_dof;
    std::vector<uint8_t> art_is_kinematic;
    std::vector<uint8_t> art_is_spatial_cable;
    std::vector<uint8_t> art_is_inextensible_cable;
    std::vector<int32_t> prescribed_dofs;
    std::vector<int32_t> speed_limited_arts;
    std::vector<int32_t> friction_load_arts;
    std::vector<uint64_t> art_morphology_hash;
    bool has_cable_joints = false;
    bool has_dahl_hysteresis = false;
    bool has_contact_adhesion = false;
    bool has_contact_torsion = false;

    // ── Inline helpers ─────────────────────────────────────────────────────

    bool joint_is_prescribed(int32_t j) const noexcept {
        return body_kinematic[static_cast<size_t>(joint_child[static_cast<size_t>(j)])] != 0;
    }

    bool joint_is_inextensible_cable(int32_t j) const noexcept {
        return joint_type[static_cast<size_t>(j)] == static_cast<int32_t>(JointType::Cable) &&
               (joint_qd_start[static_cast<size_t>(j + 1)] - joint_qd_start[static_cast<size_t>(j)]) == 3;
    }

    bool joint_is_extensible_cable(int32_t j) const noexcept {
        return joint_type[static_cast<size_t>(j)] == static_cast<int32_t>(JointType::Cable) &&
               (joint_qd_start[static_cast<size_t>(j + 1)] - joint_qd_start[static_cast<size_t>(j)]) == 6;
    }

    Vec3f solve_axis(int32_t d) const noexcept {
        if (static_cast<size_t>(d) < solve_dof_axis.size()) return solve_dof_axis[static_cast<size_t>(d)];
        return joint_dof_axis[static_cast<size_t>(d)];
    }

    int32_t joint_of_body(int32_t body) const noexcept {
        if (body < 0 || body >= body_count) return -1;
        if (static_cast<size_t>(body) < body_joint.size()) {
            return body_joint[static_cast<size_t>(body)];
        }
        if (body < joint_count &&
            static_cast<size_t>(body) < joint_child.size() &&
            joint_child[static_cast<size_t>(body)] == body) {
            return body;
        }
        for (int32_t j = 0; j < joint_count; ++j) {
            if (static_cast<size_t>(j) < joint_child.size() &&
                joint_child[static_cast<size_t>(j)] == body) {
                return j;
            }
        }
        return -1;
    }

    int32_t art_of_body(int32_t body) const noexcept {
        const int32_t j = joint_of_body(body);
        if (j < 0 || static_cast<size_t>(j) >= joint_art.size()) return -1;
        return joint_art[static_cast<size_t>(j)];
    }

    bool uses_free_rigid_route(int32_t body) const noexcept {
        const int32_t art = art_of_body(body);
        if (art < 0 || static_cast<size_t>(art) >= art_root_is_free.size() ||
            static_cast<size_t>(art + 1) >= art_joint_start.size()) {
            return false;
        }
        return art_root_is_free[static_cast<size_t>(art)] != 0 &&
               (art_joint_start[static_cast<size_t>(art + 1)] - art_joint_start[static_cast<size_t>(art)]) == 1;
    }

    bool closure_is_initially_enabled(int32_t c) const noexcept {
        if (static_cast<size_t>(c) >= closure_enabled.size()) return true;
        return closure_enabled[static_cast<size_t>(c)] != 0;
    }

    float shape_contact_gap(int32_t body) const noexcept {
        if (body == -1) return ground_contact_gap;
        if (body < -1) {
            const size_t idx = static_cast<size_t>(-2 - body);
            return idx < static_contact_gap.size() ? static_contact_gap[idx]
                                                   : std::numeric_limits<float>::quiet_NaN();
        }
        const size_t idx = static_cast<size_t>(body);
        return idx < body_contact_gap.size() ? body_contact_gap[idx]
                                             : std::numeric_limits<float>::quiet_NaN();
    }

    int32_t built_in_shape_id(int32_t body) const noexcept {
        const int32_t per_world = std::max(body_count / std::max(world_count, 1), 1);
        if (body >= 0) {
            const bool global_table = (!is_uniform_world_layout || contact_body_of_shape_is_global) &&
                                      static_cast<int32_t>(contact_shape_of_body.size()) == body_count;
            const int32_t local = global_table ? body : (body % per_world);
            if (static_cast<size_t>(local) < contact_shape_of_body.size())
                return contact_shape_of_body[static_cast<size_t>(local)];
            return local;
        }
        if (body == -1) return ground_contact_shape >= 0 ? ground_contact_shape : per_world;
        const int32_t idx = -2 - body;
        if (static_cast<size_t>(idx) < contact_shape_of_static.size())
            return contact_shape_of_static[static_cast<size_t>(idx)];
        return per_world + 1 + idx;
    }

    SurfaceRotation surface_rotation_for_shape(int32_t shape) const noexcept {
        if (shape < 0 || static_cast<size_t>(shape) >= kinematic_rotation_of_shape.size()) return {};
        const int32_t idx = kinematic_rotation_of_shape[static_cast<size_t>(shape)];
        if (idx < 0 || static_cast<size_t>(idx) >= kinematic_rotations.size()) return {};
        const auto& kr = kinematic_rotations[static_cast<size_t>(idx)];
        return {kr.initial_pose.pos, kr.angular_velocity};
    }

    /// Populate solve-ready derived arrays (integrated copy semantics matching `SteelModel.integrated()`).
    void finalize_integrated();

    /// Deterministic structural morphology hash of articulation `art` (for sharing baked kernels).
    uint64_t compute_morphology_hash(int32_t art) const noexcept;
};

// ── StateView (non-owning cross-module interface) ──────────────────────────

struct StateView {
    double* time = nullptr;
    float* q = nullptr;
    float* qd = nullptr;
    const float* target_pos = nullptr;
    const float* target_vel = nullptr;
    const float* applied_tau = nullptr;
    const float* body_wrenches = nullptr;  // nullptr or [body_count * 6]
    int32_t coord_count = 0;
    int32_t dof_count = 0;
    int32_t body_count = 0;
};

struct OwnedState {
    double time = 0.0;
    std::vector<float> q;
    std::vector<float> qd;
    std::vector<float> target_pos;
    std::vector<float> target_vel;
    std::vector<float> applied_tau;
    std::vector<float> body_wrenches;

    explicit OwnedState(const ModelData& m)
        : time(0.0),
          q(m.initial_q),
          qd(m.initial_qd),
          target_pos(m.initial_target_pos),
          target_vel(m.initial_target_vel),
          applied_tau(static_cast<size_t>(m.dof_count), 0.0f) {}

    OwnedState() = default;

    StateView view() noexcept {
        return {
            &time,
            q.data(),
            qd.data(),
            target_pos.data(),
            target_vel.data(),
            applied_tau.data(),
            body_wrenches.empty() ? nullptr : body_wrenches.data(),
            static_cast<int32_t>(q.size()),
            static_cast<int32_t>(qd.size()),
            body_wrenches.empty() ? 0 : static_cast<int32_t>(body_wrenches.size() / 6),
        };
    }
};

}  // namespace steel_ref
