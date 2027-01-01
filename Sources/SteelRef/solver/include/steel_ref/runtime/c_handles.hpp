// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref_internal.h"
#include "steel_ref/abi/registry.hpp"
#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/runtime/snapshot.hpp"
#include "steel_ref/runtime/solver.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// ── Shared C Handle Definitions (used by solver_c_api, solver_internal_c_api, and SteelRefTools)

struct steel_ref_model {
    steel_ref::ModelData data;
};

struct steel_ref_solver {
    std::unique_ptr<steel_ref::RefSolver> impl;
    // Mutable C-ABI mirror buffers populated on demand so C pointer getters
    // never reinterpret_cast across distinct C++ and C struct types.
    mutable std::vector<steel_ref_contact_force> c_contact_forces;
    mutable std::vector<steel_ref_spatial_force> c_body_parent_forces;
    mutable std::vector<steel_ref_transform> c_body_q;
    mutable std::vector<steel_ref_vec3> c_body_com_world;
    mutable std::vector<steel_ref_vec3> c_art_origin;
    mutable std::vector<float> c_body_v;
    mutable std::vector<float> c_body_a;
};

struct steel_ref_snapshot {
    steel_ref::WorldSnapshot data;
};

struct steel_ref_debug_snapshot {
    steel_ref::DebugSnapshot data;
};

namespace steel_ref {

/// Thread-local active C solver handle for stage hooks registered via optional `SteelRefTools`.
steel_ref_solver* current_active_c_solver() noexcept;
void set_current_active_c_solver(steel_ref_solver* solver) noexcept;

struct ActiveCSolverScope {
    steel_ref_solver* prev = nullptr;
    explicit ActiveCSolverScope(steel_ref_solver* s) noexcept : prev(current_active_c_solver()) {
        set_current_active_c_solver(s);
    }
    ~ActiveCSolverScope() noexcept {
        set_current_active_c_solver(prev);
    }
    ActiveCSolverScope(const ActiveCSolverScope&) = delete;
    ActiveCSolverScope& operator=(const ActiveCSolverScope&) = delete;
};

inline void write_c_error(steel_ref_error* err, Status code, const std::string& msg) noexcept {
    if (err == nullptr) return;
    err->code = static_cast<int32_t>(code);
    const size_t cap = STEEL_REF_ERROR_MESSAGE_CAPACITY;
    const size_t n = std::min(msg.size(), cap - 1u);
    if (n > 0) std::memcpy(err->message, msg.data(), n);
    err->message[n] = '\0';
}

inline void clear_c_error(steel_ref_error* err) noexcept {
    if (err == nullptr) return;
    err->code = STEEL_REF_OK;
    err->message[0] = '\0';
}

inline StateView from_c_state(const steel_ref_state_view* s) noexcept {
    StateView v;
    if (s == nullptr) return v;
    v.time = s->time;
    v.q = s->q;
    v.qd = s->qd;
    v.target_pos = s->target_pos;
    v.target_vel = s->target_vel;
    v.applied_tau = s->applied_tau;
    v.body_wrenches = s->body_wrenches;
    v.coord_count = s->coord_count;
    v.dof_count = s->dof_count;
    v.body_count = s->body_count;
    return v;
}

inline steel_ref_state_view to_c_state(const StateView& s) noexcept {
    steel_ref_state_view v{};
    v.time = s.time;
    v.q = s.q;
    v.qd = s.qd;
    v.target_pos = s.target_pos;
    v.target_vel = s.target_vel;
    v.applied_tau = s.applied_tau;
    v.body_wrenches = s.body_wrenches;
    v.coord_count = s.coord_count;
    v.dof_count = s.dof_count;
    v.body_count = s.body_count;
    return v;
}

inline Options from_c_options(const steel_ref_options* o) noexcept {
    Options out;
    if (o == nullptr) return out;
    out.iterations = o->iterations;
    out.velocity_iterations = o->velocity_iterations;
    out.nesterov_momentum = o->nesterov_momentum;
    out.pinch_blocks = o->pinch_blocks;
    out.impact_completion_iterations = o->impact_completion_iterations;

    out.sleep_enabled = o->sleep_enabled;
    out.sleep_requires_physical_support = o->sleep_requires_physical_support;
    out.sleep_linear_speed = o->sleep_linear_speed;
    out.sleep_angular_speed = o->sleep_angular_speed;
    out.sleep_motion_threshold = o->sleep_motion_threshold;
    out.sleep_steps = o->sleep_steps;
    out.sleep_quiet_time = o->sleep_quiet_time;

    out.beta = o->beta;
    out.cfm = o->cfm;
    out.omega = o->omega;
    out.angular_damping = o->angular_damping;
    out.restitution_velocity_threshold = o->restitution_velocity_threshold;
    out.max_depenetration_velocity = o->max_depenetration_velocity;
    out.fuse_joint_velocity_limits = o->fuse_joint_velocity_limits;

    out.closure_compliance = o->closure_compliance;
    out.closure_compliance_soft = o->closure_compliance_soft;
    out.closure_singular_diag = o->closure_singular_diag;
    out.closure_extra_iterations = o->closure_extra_iterations;
    out.closure_warmstart = o->closure_warmstart;
    out.closure_max_recovery_velocity = o->closure_max_recovery_velocity;
    out.closure_eigenbasis = o->closure_eigenbasis;
    out.closure_direct_solve = o->closure_direct_solve;
    out.closure_direct_eps = o->closure_direct_eps;
    out.closure_direct_refinements = o->closure_direct_refinements;
    out.closure_direct_response_refinements = o->closure_direct_response_refinements;
    out.closure_direct_pivot_shift = o->closure_direct_pivot_shift;
    out.closure_direct_pivot_floor = o->closure_direct_pivot_floor;

    out.propagation_interval = o->propagation_interval;
    out.mass_matrix_interval = o->mass_matrix_interval;
    out.prepare_interval = o->prepare_interval;

    out.contact_margin = o->contact_margin;
    out.contact_gap_gate = o->contact_gap_gate;
    out.contact_speculative_scale = o->contact_speculative_scale;
    out.contact_hertz = o->contact_hertz;
    out.contact_damping_ratio = o->contact_damping_ratio;
    out.contact_surface_normal_velocity = o->contact_surface_normal_velocity;
    out.scale_saturated_drives = o->scale_saturated_drives;
    out.convergence_epsilon = o->convergence_epsilon;
    out.contact_compliance = o->contact_compliance;
    out.velocity_limit_activation_fraction = o->velocity_limit_activation_fraction;
    out.mass_matrix_relative_load = o->mass_matrix_relative_load;
    out.impact_model = static_cast<ImpactModel>(o->impact_model);
    out.joint_limit_activation_gap = o->joint_limit_activation_gap;
    out.joint_limit_activation_speed_scale = o->joint_limit_activation_speed_scale;
    out.contact_warmstart = o->contact_warmstart;
    out.contact_warmstart_decay = o->contact_warmstart_decay;
    out.contact_reduction_policy = static_cast<ContactReductionPolicy>(o->contact_reduction_policy);
    out.contact_reduction_cell_size = o->contact_reduction_cell_size;
    out.speculative_contact_gap_max = o->speculative_contact_gap_max;
    out.friction_model = static_cast<FrictionModel>(o->friction_model);
    out.observables = o->observables;
    out.friction_combine = static_cast<MaterialCombine>(o->friction_combine);
    out.restitution_combine = static_cast<MaterialCombine>(o->restitution_combine);

    out.has_constraint_families = o->has_constraint_families;
    out.constraint_families.articulation = o->constraint_families.articulation;
    out.constraint_families.free_body = o->constraint_families.free_body;
    out.constraint_families.propagation = o->constraint_families.propagation;
    return out;
}

inline Capacity from_c_capacity(const steel_ref_capacity* c) noexcept {
    Capacity out;
    if (c == nullptr) return out;
    out.max_rows_per_world = c->max_rows_per_world;
    out.max_contact_pairs_per_world = c->max_contact_pairs_per_world;
    out.has_constraint_families = c->has_constraint_families;
    out.families.articulation = c->families.articulation;
    out.families.free_body = c->families.free_body;
    out.families.propagation = c->families.propagation;
    return out;
}

inline ContactStreamView from_c_stream(const steel_ref_contact_stream* s) noexcept {
    if (s == nullptr) return ContactStreamView{};
    return ContactStreamView{s->records, s->materials, s->count, s->candidate_count};
}

}  // namespace steel_ref
