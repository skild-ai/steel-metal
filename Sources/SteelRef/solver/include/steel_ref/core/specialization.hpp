// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/types.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

struct ClosureDirectModelPlan;

// ── Complete Stage-to-Stage Workspace (Inspectable & Checkpointable) ───────

struct SleepArticulationState {
    uint32_t quiet_steps = 0;
    uint32_t hold_steps = 0;
    uint8_t asleep = 0;
    uint8_t has_quiet_pose = 0;
    int32_t island_root = -1;
    std::vector<Transformf> quiet_poses;
};

struct Workspace {
    // Stage 1: Kinematics & Spatial Subspace
    std::vector<Transformf> body_q;
    std::vector<Vec3f> body_com_world;
    std::vector<Vec3f> art_origin;
    std::vector<SpatialVecf> joint_s;

    // Stage 1b/1c: Dynamics & RNEA
    std::vector<CompositeInertiaf> body_is;
    std::vector<CompositeInertiaf> body_ic;
    std::vector<SpatialVecf> body_v;
    std::vector<SpatialVecf> body_a;
    std::vector<SpatialVecf> body_bias;
    std::vector<SpatialVecf> body_ft;
    std::vector<SpatialVecf> friction_accel;
    std::vector<float> joint_friction_load;

    // Generalized velocities, torques & drive augmentation
    std::vector<float> qd_work;
    std::vector<float> tau;
    std::vector<float> v_hat;
    std::vector<float> v_out;
    std::vector<float> v_snap;
    std::vector<float> drive_k;

    // Stage 2: Per-articulation dense H and L stored flat via CSR offsets
    std::vector<int32_t> art_mat_offset;  // length art_count + 1
    std::vector<float> H;
    std::vector<float> L;
    std::vector<float> factor_scale;

    // Cable / rod material blocks (36 floats per joint when model.has_cable_joints)
    std::vector<float> cable_material_blocks;
    std::vector<Vec3f> dahl_joint_strain;
    std::vector<Vec3f> dahl_joint_stress;
    std::vector<uint8_t> dahl_joint_init;
    std::vector<Vec3f> dahl_closure_strain;
    std::vector<Vec3f> dahl_closure_stress;
    std::vector<uint8_t> dahl_closure_init;

    // Carried body twists for 3-DOF inextensible cables
    std::vector<SpatialVecf> carried_body_twist;
    std::vector<uint8_t> carried_valid;
    std::vector<float> carried_expected_q;
    std::vector<float> carried_expected_qd;

    // Mass matrix cache & runtime gravity
    int32_t step_counter = 0;
    float mass_factor_dt = -1.0f;  // <0 => invalid
    std::vector<uint8_t> pending_mass_world;
    Vec3f uniform_gravity{0.0f, 0.0f, -9.81f};
    std::vector<Vec3f> art_gravities;  // empty => uniform_gravity
    bool uses_authored_gravity = false;

    // Activity & sleeping
    std::vector<uint8_t> art_active;
    std::vector<uint8_t> body_active;
    std::vector<SleepArticulationState> sleep_state;

    // Built-in pairs & feature slots
    std::vector<int32_t> pair_body_a;
    std::vector<int32_t> pair_body_b;
    std::vector<int32_t> pair_world_start;
    std::vector<FeatureSlots> native_feature_slots;
    std::vector<float> body_speed_bound;
    std::vector<float> body_radius;
    std::vector<float> external_patch_radii;

    // External pair cache
    int32_t contact_pair_warm_capacity = 1;
    int32_t external_pair_identity_limit = 0;
    std::unordered_map<ExternalPairKey, int32_t, ExternalPairKeyHash> external_pair_identity;
    std::vector<std::optional<ExternalPairKey>> external_pair_key_by_id;
    std::vector<FeatureSlots> external_feature_slots;
    int32_t external_next_evict = 0;

    // Warm starts & position lambda snapshot
    std::vector<float> warm_lambda;
    std::vector<Vec3f> warm_contact_normals;
    float previous_warm_dt = -1.0f;
    std::vector<std::vector<float>> position_lambda_snapshot;

    // Closures
    std::vector<float> closure_factors;     // 36 floats per closure
    std::vector<uint8_t> closure_broken;
    std::vector<float> closure_row_scale;   // 6 floats per closure
    std::vector<Vec3f> closure_basis;       // 6 Vec3f per closure
    std::shared_ptr<ClosureDirectModelPlan> closure_direct_plan;

    // Propagation scratch
    std::vector<float> propagation_velocity;  // body_count * block_dofs
    std::vector<std::vector<int32_t>> propagation_bodies;

    // Persistent friction patches & active contacts for the current step
    std::unordered_map<FrictionPairKey, FrictionPatchHistory, FrictionPairKeyHash> friction_patch_history;
    std::vector<ContactPoint> step_contacts;

    // Capacity tracking, overflow & timings
    std::vector<RowCapacityUsage> row_capacity_usage;
    std::vector<uint8_t> constraint_overflow;  // size world_count + 1
    std::vector<uint8_t> external_pair_overflow;  // size world_count (per-step unchecked pair cap)
    StageTimings last_timings{};

    // Observables
    std::vector<ContactForce> last_contact_forces;
    std::vector<SpatialForce> last_body_parent_forces;
    float last_obs_dt = 0.0f;
    bool last_step_non_finite = false;

    void allocate(const ModelData& m, const Options& opt, const Capacity& cap,
                  ContactStorageMode storage, ContactResponse response);

    float* H_ptr(int32_t art) noexcept { return H.data() + art_mat_offset[static_cast<size_t>(art)]; }
    const float* H_ptr(int32_t art) const noexcept { return H.data() + art_mat_offset[static_cast<size_t>(art)]; }
    float* L_ptr(int32_t art) noexcept { return L.data() + art_mat_offset[static_cast<size_t>(art)]; }
    const float* L_ptr(int32_t art) const noexcept { return L.data() + art_mat_offset[static_cast<size_t>(art)]; }

    Vec3f gravity_for_art(int32_t art) const noexcept {
        if (!art_gravities.empty()) return art_gravities[static_cast<size_t>(art)];
        return uniform_gravity;
    }

    bool art_is_asleep(int32_t art) const noexcept {
        return static_cast<size_t>(art) < sleep_state.size() && sleep_state[static_cast<size_t>(art)].asleep != 0;
    }

    bool body_is_asleep(const ModelData& m, int32_t body) const noexcept {
        const int32_t art = m.art_of_body(body);
        if (art < 0) return false;
        return art_is_asleep(art);
    }
};

// ── Cross-Module Stage Context & Specialization Injection Seams ────────────

enum class StageId : uint8_t {
    PrescaleVelocities = 0,
    ForwardKinematics = 1,
    InverseDynamics = 2,
    ComputeTau = 3,
    MassMatrix = 4,
    Factorize = 5,
    Predictor = 6,
    CollideAndReduce = 7,
    BuildRows = 8,
    ComputeResponses = 9,
    ComputeRhs = 10,
    SolveConstraints = 11,
    Integrate = 12,
    SleepAndObservables = 13,
    Count = 14,
};

inline const char* stage_name(StageId id) noexcept {
    switch (id) {
        case StageId::PrescaleVelocities: return "prescale_velocities";
        case StageId::ForwardKinematics: return "forward_kinematics";
        case StageId::InverseDynamics: return "inverse_dynamics";
        case StageId::ComputeTau: return "compute_tau";
        case StageId::MassMatrix: return "mass_matrix";
        case StageId::Factorize: return "factorize";
        case StageId::Predictor: return "predictor";
        case StageId::CollideAndReduce: return "collide_and_reduce";
        case StageId::BuildRows: return "build_rows";
        case StageId::ComputeResponses: return "compute_responses";
        case StageId::ComputeRhs: return "compute_rhs";
        case StageId::SolveConstraints: return "solve_constraints";
        case StageId::Integrate: return "integrate";
        case StageId::SleepAndObservables: return "sleep_and_observables";
        default: return "unknown";
    }
}

struct StepContext {
    ModelData& model;
    const Options& options;
    const Capacity& capacity;
    ContactStorageMode storage;
    ContactResponse response;
    StateView& state;
    Workspace& ws;
    RowStorage& rows;
    float dt = 0.0f;
    const ContactStreamView* external_contacts = nullptr;
    const std::vector<ExternalContactRun>* external_runs = nullptr;
    bool world_filter_active = false;  // when true, mass_matrix/factorize only refresh ws.pending_mass_world
};

/// Uniform stage callback signature. Return Status::Ok on success.
using StageFn = Status (*)(StepContext& ctx, void* user_ctx);

/// Stage-level override dispatch table. Any null entry falls back to the general reference stage.
struct StageOps {
    StageFn fn[static_cast<size_t>(StageId::Count)] = {};
    void* ctx[static_cast<size_t>(StageId::Count)] = {};

    void set(StageId id, StageFn f, void* c = nullptr) noexcept {
        fn[static_cast<size_t>(id)] = f;
        ctx[static_cast<size_t>(id)] = c;
    }
    StageFn get(StageId id) const noexcept { return fn[static_cast<size_t>(id)]; }
    void* get_ctx(StageId id) const noexcept { return ctx[static_cast<size_t>(id)]; }
};

/// Per-articulation specialization kernel signatures (can be populated by auto-compiled
/// `TraceTape` kernels, agent-written specialized C++ functions, or fixed-size templates).
using ArtFkFn = void (*)(const ModelData& m, const float* q, int32_t art, Workspace& ws, void* ctx);
using ArtIdFn = void (*)(const ModelData& m, const StateView& s, float dt, int32_t art, Workspace& ws, void* ctx);
using ArtTauFn = void (*)(const ModelData& m, const Options& opt, const StateView& s, float dt, int32_t art, Workspace& ws, void* ctx);
using ArtMassFn = void (*)(const ModelData& m, int32_t art, Workspace& ws, void* ctx);
using ArtFactorFn = void (*)(const ModelData& m, const Options& opt, int32_t art, Workspace& ws, void* ctx);
using ArtSolveFn = void (*)(const ModelData& m, int32_t art, float* x_world_base, const Workspace& ws, void* ctx);
using ArtFusedDynamicsFn = void (*)(const ModelData& m, const Options& opt, const StateView& s, float dt, int32_t art, Workspace& ws, void* ctx);

struct ArticulationKernelSet {
    ArtFkFn fk = nullptr;
    ArtIdFn inverse_dynamics = nullptr;
    ArtTauFn compute_tau = nullptr;
    ArtMassFn mass_matrix = nullptr;
    ArtFactorFn factorize = nullptr;
    ArtSolveFn cholesky_solve = nullptr;
    ArtFusedDynamicsFn fused_prepare = nullptr;
    void* user_ctx = nullptr;
    /// Non-zero when this kernel bakes articulation parameters (mass, inertia, COM, link frames,
    /// DOF gains/armature, damping). Live model edits update `art_morphology_hash`, automatically
    /// invalidating stale baked kernels regardless of index vs morphology registration.
    uint64_t expected_morphology_hash = 0;
    /// Non-zero when this kernel bakes dynamics options (`scale_saturated_drives`,
    /// `mass_matrix_relative_load`, `angular_damping`). `set_options` changes automatically
    /// invalidate stale baked kernels.
    uint64_t expected_options_hash = 0;
};

struct SceneDescriptor {
    int32_t world_count = 1;
    int32_t articulation_count = 0;
    int32_t max_art_dofs = 0;
    int32_t max_rows_per_world = 0;
    bool has_cables = false;
    bool has_closures = false;
    bool has_adhesion = false;
    bool has_torsion = false;
    ContactResponse response = ContactResponse::Immediate;
};

struct SceneSpecializationRule {
    std::string name;
    std::function<bool(const SceneDescriptor&)> matcher;
    StageOps ops;
};

// ── Differential Verification & Stage Checkpointing ────────────────────────

struct BufferDiff {
    std::string buffer_name;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    int64_t worst_index = -1;
    double expected_val = 0.0;
    double actual_val = 0.0;
    bool has_non_finite = false;
    bool passed = true;
};

struct VerificationReport {
    StageId stage = StageId::ForwardKinematics;
    int32_t articulation = -1;  // -1 => whole stage
    std::string specialization_name;
    bool passed = true;
    std::vector<BufferDiff> diffs;
};

struct VerificationConfig {
    bool enabled = false;
    double abs_tol = 1e-5;
    double rel_tol = 1e-4;
    bool abort_on_failure = false;
    std::vector<VerificationReport>* reports = nullptr;
};

/// Complete snapshot of observable numeric buffers at a stage boundary (for agentic/compiler verification).
struct StageCheckpoint {
    StageId stage = StageId::ForwardKinematics;
    int32_t step = 0;
    std::vector<Transformf> body_q;
    std::vector<Vec3f> body_com_world;
    std::vector<SpatialVecf> body_v;
    std::vector<float> tau;
    std::vector<float> H;
    std::vector<float> L;
    std::vector<float> v_hat;
    std::vector<float> v_out;
    std::vector<float> q;
    std::vector<float> qd;
};

/// Cross-module specialization registry injected into `RefSolver` without changing any stage ABI.
class SpecializationRegistry {
public:
    StageOps global_stage_ops{};
    std::unordered_map<int32_t, ArticulationKernelSet> by_articulation_index;
    std::unordered_map<uint64_t, ArticulationKernelSet> by_morphology_hash;
    std::vector<SceneSpecializationRule> scene_rules;
    VerificationConfig verifier{};
    std::vector<StageCheckpoint>* checkpoint_sink = nullptr;
    mutable std::mutex verifier_mutex;

    void register_stage(StageId id, StageFn fn, void* ctx = nullptr) {
        global_stage_ops.set(id, fn, ctx);
    }

    void register_articulation(int32_t art_idx, const ArticulationKernelSet& kernels) {
        by_articulation_index[art_idx] = kernels;
    }

    void register_morphology(uint64_t hash, const ArticulationKernelSet& kernels) {
        by_morphology_hash[hash] = kernels;
    }

    void register_scene_rule(SceneSpecializationRule rule) {
        scene_rules.push_back(std::move(rule));
    }

    static bool kernel_matches(
        const ArticulationKernelSet& ks, uint64_t hash, uint64_t opt_hash
    ) noexcept {
        if (ks.expected_morphology_hash != 0 && ks.expected_morphology_hash != hash) {
            return false;
        }
        if (ks.expected_options_hash != 0 && opt_hash != 0 &&
            ks.expected_options_hash != opt_hash) {
            return false;
        }
        return true;
    }

    const ArticulationKernelSet* find_articulation_kernels(
        int32_t art, uint64_t hash, uint64_t opt_hash = 0
    ) const noexcept {
        if (auto it = by_articulation_index.find(art); it != by_articulation_index.end()) {
            if (kernel_matches(it->second, hash, opt_hash)) {
                return &it->second;
            }
        }
        if (auto it = by_morphology_hash.find(hash); it != by_morphology_hash.end()) {
            if (kernel_matches(it->second, hash, opt_hash)) {
                return &it->second;
            }
        }
        return nullptr;
    }

    /// Resolve the active `StageOps` for a concrete scene (global overrides take priority over rules).
    StageOps resolve_stage_ops(const SceneDescriptor& desc) const {
        StageOps resolved{};
        for (const auto& rule : scene_rules) {
            if (rule.matcher && rule.matcher(desc)) {
                for (size_t i = 0; i < static_cast<size_t>(StageId::Count); ++i) {
                    if (rule.ops.fn[i] != nullptr) {
                        resolved.fn[i] = rule.ops.fn[i];
                        resolved.ctx[i] = rule.ops.ctx[i];
                    }
                }
            }
        }
        for (size_t i = 0; i < static_cast<size_t>(StageId::Count); ++i) {
            if (global_stage_ops.fn[i] != nullptr) {
                resolved.fn[i] = global_stage_ops.fn[i];
                resolved.ctx[i] = global_stage_ops.ctx[i];
            }
        }
        return resolved;
    }
};

// ── Binding Helpers for Unified `SteelRefBase::Registry` ───────────────────

/// Lazily allocates and returns the `SpecializationRegistry` bound to `reg.solver_hooks`.
inline SpecializationRegistry& solver_registry(Registry& reg) {
    if (!reg.solver_hooks) {
        reg.solver_hooks = std::make_shared<SpecializationRegistry>();
    }
    return *static_cast<SpecializationRegistry*>(reg.solver_hooks.get());
}

/// Returns the bound `SpecializationRegistry`, or `nullptr` if none has been attached yet.
inline const SpecializationRegistry* find_solver_registry(const Registry* reg) noexcept {
    if (reg == nullptr || !reg->solver_hooks) return nullptr;
    return static_cast<const SpecializationRegistry*>(reg->solver_hooks.get());
}

/// Returns the mutable bound `SpecializationRegistry`, or `nullptr` if none has been attached yet.
inline SpecializationRegistry* find_solver_registry_mut(Registry* reg) noexcept {
    if (reg == nullptr || !reg->solver_hooks) return nullptr;
    return static_cast<SpecializationRegistry*>(reg->solver_hooks.get());
}

/// Utility to compare two flat float slices for differential verification.
inline BufferDiff diff_float_buffers(
    const std::string& name,
    const float* expected, const float* actual, size_t n,
    double abs_tol, double rel_tol
) {
    BufferDiff d;
    d.buffer_name = name;
    d.passed = true;
    for (size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(expected[i]);
        const double a = static_cast<double>(actual[i]);
        if (!std::isfinite(e) || !std::isfinite(a)) {
            d.has_non_finite = true;
            d.passed = false;
            d.worst_index = static_cast<int64_t>(i);
            d.expected_val = e;
            d.actual_val = a;
            break;
        }
        const double ae = std::fabs(a - e);
        const double re = ae / std::max(std::fabs(e), 1e-12);
        if (ae > d.max_abs_err) {
            d.max_abs_err = ae;
            d.max_rel_err = re;
            d.worst_index = static_cast<int64_t>(i);
            d.expected_val = e;
            d.actual_val = a;
        }
        if (ae > abs_tol && re > rel_tol) {
            d.passed = false;
        }
    }
    return d;
}

}  // namespace steel_ref
