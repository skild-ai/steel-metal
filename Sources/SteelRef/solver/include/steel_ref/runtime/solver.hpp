// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"
#include "steel_ref/runtime/observables.hpp"
#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/snapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

/// Double-precision authored body frame cache (matching `SteelAuthoredBodyFrames`) so
/// repeated `set_body_mass_properties` principal-axis rotations never accumulate rounding error.
struct AuthoredBodyFrames {
    Transformd child = Transformd::identity();
    Vec3d com = Vec3d::zero();
    std::unordered_map<int32_t, Transformd> parents;
    Quatf frame = Quatf::identity();  // compiled principal frame orientation in authored frame B
};

/// Clean, inspectable, specializable C++20 reference implementation of the Steel solver.
///
/// Supports:
/// - Full single-step and external-contact-stream execution (`step`, `step_with_contacts`)
/// - Individual stage invocation (`forward_kinematics`, `inverse_dynamics`, ..., `integrate`)
/// - Complete runtime mutations (gravity, activation, live model edits, grasp slots, reset)
/// - Bitwise-replayable multi-world `snapshot` / `restore` / `branch`
/// - Pluggable `SpecializationRegistry` (or unified `Registry`) with built-in differential
///   shadow verification across all 14 pipeline stages and `StageCheckpoint` capture.
class RefSolver {
public:
    RefSolver(
        ModelData model,
        Options options = Options{},
        Capacity capacity = Capacity{},
        ContactStorageMode storage = ContactStorageMode::Compatible,
        ContactResponse response = ContactResponse::Immediate,
        SpecializationRegistry* registry = nullptr,
        bool strict_validation = true
    );

    RefSolver(
        ModelData model,
        Options options,
        Capacity capacity,
        ContactStorageMode storage,
        ContactResponse response,
        Registry* registry,
        bool strict_validation = true
    );

    RefSolver(
        ModelData model,
        Options options,
        Capacity capacity,
        ContactStorageMode storage,
        ContactResponse response,
        std::nullptr_t,
        bool strict_validation = true
    ) : RefSolver(std::move(model), options, capacity, storage, response,
                  static_cast<SpecializationRegistry*>(nullptr), strict_validation) {}

    // ── Configuration & State Accessors ────────────────────────────────────

    Status init_status() const noexcept { return init_status_; }
    const std::string& init_error() const noexcept { return init_error_; }
    bool is_valid() const noexcept { return init_status_ == Status::Ok; }

    const ModelData& model() const noexcept { return model_; }
    const Options& options() const noexcept { return options_; }
    Status set_options(const Options& opt);
    const Capacity& capacity() const noexcept { return capacity_; }
    ContactStorageMode contact_storage() const noexcept { return storage_; }
    ContactResponse contact_response() const noexcept { return response_; }

    const Workspace& workspace() const noexcept { return ws_; }
    Workspace& workspace() noexcept { return ws_; }
    const RowStorage& rows() const noexcept { return rows_; }
    RowStorage& rows() noexcept { return rows_; }

    SceneDescriptor scene_descriptor() const noexcept;

    // ── Full Stepping API ──────────────────────────────────────────────────

    Status step(StateView& state, float dt, bool checked = true, std::string* err = nullptr);
    Status step_with_contacts(
        StateView& state, const ContactStreamView& contacts,
        float dt, std::string* err = nullptr, bool checked = true);
    Status prepare_step(StateView& state, float dt);

    // ── Stage-by-Stage Public Entry Points ─────────────────────────────────

    void forward_kinematics(const float* q);
    void update_body_motion(const StateView& state);
    void inverse_dynamics(const StateView& state, float dt);
    void compute_tau(const StateView& state, float dt);
    void mass_matrix(const std::vector<uint8_t>* world_mask = nullptr);
    void factorize(const std::vector<uint8_t>* world_mask = nullptr);
    void solve_in_place(int32_t art, float* x_at_base) const;
    void predictor(const StateView& state, float dt);
    void collide(float dt);
    Status import_contacts(const ContactStreamView& contacts, std::string* err = nullptr);
    void build_rows(const StateView& state, float dt);
    void compute_responses(float dt);
    void compute_rhs(float dt);
    void gs_solve(
        int32_t world, int32_t iterations, int32_t closure_iters_per_iter,
        bool unbiased, bool reset_lambda, float dt);
    void integrate(StateView& state, const float* pos_vel, const float* final_vel, float dt);

    // ── Queries & Interaction ──────────────────────────────────────────────

    std::vector<BodyState> world_body_states(const StateView& state);
    void apply_point_spring(
        int32_t body, const Vec3f& local_anchor, const Vec3f& world_target,
        float stiffness, float damping,
        const StateView& state, float* applied_tau);
    DebugSnapshot debug_snapshot(const StateView& state, int32_t world = 0) const;
    const std::vector<ContactForce>& contact_forces() const noexcept { return ws_.last_contact_forces; }
    const std::vector<SpatialForce>& body_parent_forces() const noexcept { return ws_.last_body_parent_forces; }
    std::vector<uint8_t> body_awake() const;
    int32_t broken_closure_count() const noexcept;
    Status check_constraint_capacity() const noexcept;

    // ── Runtime State & Model Mutations ────────────────────────────────────

    void invalidate_mass_matrix();
    void invalidate_mass_matrix_worlds(const std::vector<int32_t>& worlds);
    void reset_history();
    Status reset_history_masked(const uint8_t* mask, int32_t count);

    void set_uniform_gravity(const Vec3f& g);
    Status set_world_gravity(const Vec3f* vectors, int32_t count);

    Status set_articulation_activity(const uint8_t* active, int32_t count);
    Status set_articulation_active(int32_t art, bool active);
    Status set_body_active(int32_t body, bool active);
    Status set_world_active(const uint8_t* active, int32_t world_count);

    Status update_link_frames(
        const int32_t* bodies, int32_t count,
        const Transformf* parent, const Transformf* child);
    Status update_shape_material(
        int32_t body, int32_t slot, int32_t world,
        const float* friction, const float* restitution);
    Status update_joint_dofs(
        const int32_t* dofs, int32_t count,
        const float* armature, const float* ke, const float* kd,
        const float* effort, const float* friction);
    Status set_body_inertia(
        const int32_t* bodies, int32_t count,
        float mass, const Vec3f& principal_inertia);
    Status set_body_mass_properties(
        int32_t world, int32_t body,
        const float* mass, const Vec3f* com, const Mat3f* inertia_3x3);
    Status set_body_mass_properties_batch(
        const int32_t* bodies, int32_t count,
        const float* mass, const Vec3f* com, const Mat3f* inertia_3x3);

    // Grasp slots
    Status set_grasp(
        int32_t closure_idx, int32_t parent_body, int32_t child_body,
        const Vec3f& r_a, const Vec3f& r_b, const Quatf& rest_rot);
    Status update_grasp(int32_t closure_idx, const Vec3f& r_a, const Quatf& rest_rot);
    Status update_grasp(
        int32_t closure_idx, const Vec3f& r_a, const Vec3f& r_b, const Quatf& rest_rot);
    Status set_grasp_target_velocity(int32_t closure_idx, const Vec3f& lin, const Vec3f& ang);
    Status release_grasp(int32_t closure_idx);

    // Sleeping manual wake
    void wake_bodies(const int32_t* bodies, int32_t count, uint32_t hold_steps = 8);
    void wake_worlds(const uint8_t* world_mask, uint32_t hold_steps = 8);

    // Bitwise-replayable multi-world snapshot / restore / branch
    WorldSnapshot snapshot(const StateView& state, const int32_t* worlds, int32_t count) const;
    Status restore(
        const WorldSnapshot& snap, StateView& state,
        const int32_t* target_worlds, int32_t count);
    Status branch(StateView& state, int32_t source_world, const int32_t* targets, int32_t count);

    // ── Specialization & Differential Verification ─────────────────────────

    void set_specialization_registry(SpecializationRegistry* reg) noexcept { registry_ = reg; }
    void set_registry(SpecializationRegistry* reg) noexcept { registry_ = reg; }
    void set_registry(Registry* reg) { registry_ = reg != nullptr ? &solver_registry(*reg) : nullptr; }
    void set_registry(std::nullptr_t) noexcept { registry_ = nullptr; }
    SpecializationRegistry* specialization_registry() const noexcept { return registry_; }
    SpecializationRegistry* registry() const noexcept { return registry_; }

private:
    Status step_impl(
        StateView& state, const ContactStreamView* external_contacts,
        float dt, bool checked, std::string* err);
    Status validate_structure(std::string* err) const;
    static Status validate_options(const Options& opt, std::string* err);
    Status validate_configuration(std::string* err) const;
    Status validate_state_view(const StateView& state, bool checked, std::string* err) const;
    Status run_stage(StageId id, StepContext& ctx, StageFn default_fn);
    bool run_fused_articulations(
        StepContext& ctx, bool full_refresh, std::vector<uint8_t>& handled_arts, Status& out_status);
    void record_checkpoint(StageId id, const StateView& state) const;
    void finish_activity_change(
        const std::vector<int32_t>& changed_arts,
        const std::vector<int32_t>& changed_bodies,
        const std::vector<int32_t>& changed_worlds);
    void invalidate_contact_history_for_worlds(
        const std::vector<int32_t>& worlds, int32_t edited_source_shape);
    void clear_contact_history_touching_bodies(const std::vector<int32_t>& bodies);
    void clear_closure_warm(int32_t closure_idx);
    void wake_closure_endpoints(int32_t closure_idx, uint32_t hold_steps = 8);
    void compute_world_model_keys(
        int32_t world, std::vector<uint32_t>& mass_key, std::vector<uint32_t>& frame_key) const;
    void reset_world_contact_history(int32_t world);

    ModelData model_;
    Options options_;
    Capacity capacity_;
    ContactStorageMode storage_;
    ContactResponse response_;
    SpecializationRegistry* registry_ = nullptr;

    Workspace ws_;
    RowStorage rows_;
    bool supports_nesterov_ = false;
    Status init_status_ = Status::Ok;
    std::string init_error_;
    std::unordered_map<int32_t, AuthoredBodyFrames> authored_body_frames_;
    uint64_t step_start_ns_ = 0;
};

}  // namespace steel_ref
