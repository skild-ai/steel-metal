// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref_internal.h"
#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/constraints/friction_patches.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/runtime/c_handles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <vector>

using namespace steel_ref;

static_assert(sizeof(SpatialVecf) == 6 * sizeof(float), "SpatialVecf must be 6 tightly packed floats");
static_assert(sizeof(RowType) == sizeof(int32_t), "RowType must be 32-bit");

extern "C" {

// ── Stage-by-Stage Entry Points ────────────────────────────────────────────

int32_t steel_ref_prepare_step(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    float dt
) {
    if (solver == nullptr || state == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    ActiveCSolverScope scope(solver);
    StateView sv = from_c_state(state);
    return static_cast<int32_t>(solver->impl->prepare_step(sv, dt));
}

void steel_ref_forward_kinematics(steel_ref_solver* solver, const float* q) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->forward_kinematics(q);
}

void steel_ref_update_body_motion(steel_ref_solver* solver, const steel_ref_state_view* state) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->update_body_motion(from_c_state(state));
}

void steel_ref_inverse_dynamics(steel_ref_solver* solver, const steel_ref_state_view* state, float dt) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->inverse_dynamics(from_c_state(state), dt);
}

void steel_ref_compute_tau(steel_ref_solver* solver, const steel_ref_state_view* state, float dt) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->compute_tau(from_c_state(state), dt);
}

void steel_ref_mass_matrix(steel_ref_solver* solver, const uint8_t* world_mask, int32_t world_count) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    if (world_mask != nullptr && world_count > 0) {
        std::vector<uint8_t> mask(world_mask, world_mask + world_count);
        solver->impl->mass_matrix(&mask);
    } else {
        solver->impl->mass_matrix(nullptr);
    }
}

void steel_ref_factorize(steel_ref_solver* solver, const uint8_t* world_mask, int32_t world_count) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    if (world_mask != nullptr && world_count > 0) {
        std::vector<uint8_t> mask(world_mask, world_mask + world_count);
        solver->impl->factorize(&mask);
    } else {
        solver->impl->factorize(nullptr);
    }
}

void steel_ref_solve_in_place(const steel_ref_solver* solver, int32_t art, float* x_at_base) {
    if (solver == nullptr) return;
    solver->impl->solve_in_place(art, x_at_base);
}

void steel_ref_predictor(steel_ref_solver* solver, const steel_ref_state_view* state, float dt) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->predictor(from_c_state(state), dt);
}

void steel_ref_collide(steel_ref_solver* solver, float dt) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->collide(dt);
}

int32_t steel_ref_import_contacts(
    steel_ref_solver* solver,
    const steel_ref_contact_stream* contacts,
    steel_ref_error* err
) {
    clear_c_error(err);
    if (solver == nullptr || contacts == nullptr) {
        write_c_error(err, Status::InvalidArgument, "solver or contacts is null");
        return STEEL_REF_INVALID_ARGUMENT;
    }
    ActiveCSolverScope scope(solver);
    std::string msg;
    const Status st = solver->impl->import_contacts(from_c_stream(contacts), &msg);
    if (st != Status::Ok) write_c_error(err, st, msg);
    return static_cast<int32_t>(st);
}

void steel_ref_build_rows(steel_ref_solver* solver, const steel_ref_state_view* state, float dt) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->build_rows(from_c_state(state), dt);
}

void steel_ref_compute_responses(steel_ref_solver* solver, float dt) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->compute_responses(dt);
}

void steel_ref_compute_rhs(steel_ref_solver* solver, float dt) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->compute_rhs(dt);
}

void steel_ref_gs_solve(
    steel_ref_solver* solver,
    int32_t world,
    int32_t iterations,
    int32_t closure_iters_per_iter,
    bool unbiased,
    bool reset_lambda,
    float dt
) {
    if (solver == nullptr) return;
    ActiveCSolverScope scope(solver);
    solver->impl->gs_solve(world, iterations, closure_iters_per_iter, unbiased, reset_lambda, dt);
}

void steel_ref_integrate(
    steel_ref_solver* solver,
    steel_ref_state_view* state,
    const float* pos_vel,
    const float* final_vel,
    float dt
) {
    if (solver == nullptr || state == nullptr) return;
    ActiveCSolverScope scope(solver);
    StateView sv = from_c_state(state);
    solver->impl->integrate(sv, pos_vel, final_vel, dt);
}

// ── Direct Zero-Copy Inspection & Diagnostics ──────────────────────────────

const steel_ref_transform* steel_ref_get_body_q(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->workspace().body_q;
        solver->c_body_q.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_body_q[i] = to_c_transform(v[i]);
        }
        if (out_count != nullptr) *out_count = static_cast<int32_t>(solver->c_body_q.size());
        return solver->c_body_q.empty() ? nullptr : solver->c_body_q.data();
    } catch (...) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
}

const steel_ref_vec3* steel_ref_get_body_com_world(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->workspace().body_com_world;
        solver->c_body_com_world.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_body_com_world[i] = to_c_vec3(v[i]);
        }
        if (out_count != nullptr) *out_count = static_cast<int32_t>(solver->c_body_com_world.size());
        return solver->c_body_com_world.empty() ? nullptr : solver->c_body_com_world.data();
    } catch (...) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
}

const float* steel_ref_get_body_v(const steel_ref_solver* solver, int32_t* out_body_count) {
    if (solver == nullptr) {
        if (out_body_count != nullptr) *out_body_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->workspace().body_v;
        solver->c_body_v.resize(v.size() * 6u);
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_body_v[i * 6u + 0] = v[i].lin.x;
            solver->c_body_v[i * 6u + 1] = v[i].lin.y;
            solver->c_body_v[i * 6u + 2] = v[i].lin.z;
            solver->c_body_v[i * 6u + 3] = v[i].ang.x;
            solver->c_body_v[i * 6u + 4] = v[i].ang.y;
            solver->c_body_v[i * 6u + 5] = v[i].ang.z;
        }
        if (out_body_count != nullptr) *out_body_count = static_cast<int32_t>(v.size());
        return solver->c_body_v.empty() ? nullptr : solver->c_body_v.data();
    } catch (...) {
        if (out_body_count != nullptr) *out_body_count = 0;
        return nullptr;
    }
}

const float* steel_ref_get_body_a(const steel_ref_solver* solver, int32_t* out_body_count) {
    if (solver == nullptr) {
        if (out_body_count != nullptr) *out_body_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->workspace().body_a;
        solver->c_body_a.resize(v.size() * 6u);
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_body_a[i * 6u + 0] = v[i].lin.x;
            solver->c_body_a[i * 6u + 1] = v[i].lin.y;
            solver->c_body_a[i * 6u + 2] = v[i].lin.z;
            solver->c_body_a[i * 6u + 3] = v[i].ang.x;
            solver->c_body_a[i * 6u + 4] = v[i].ang.y;
            solver->c_body_a[i * 6u + 5] = v[i].ang.z;
        }
        if (out_body_count != nullptr) *out_body_count = static_cast<int32_t>(v.size());
        return solver->c_body_a.empty() ? nullptr : solver->c_body_a.data();
    } catch (...) {
        if (out_body_count != nullptr) *out_body_count = 0;
        return nullptr;
    }
}

const steel_ref_vec3* steel_ref_get_art_origin(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    try {
        const auto& v = solver->impl->workspace().art_origin;
        solver->c_art_origin.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            solver->c_art_origin[i] = to_c_vec3(v[i]);
        }
        if (out_count != nullptr) *out_count = static_cast<int32_t>(solver->c_art_origin.size());
        return solver->c_art_origin.empty() ? nullptr : solver->c_art_origin.data();
    } catch (...) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
}

const float* steel_ref_get_qd_work(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().qd_work;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

float* steel_ref_get_qd_work_mut(steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    auto& v = solver->impl->workspace().qd_work;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const float* steel_ref_get_tau(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().tau;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

float* steel_ref_get_tau_mut(steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    auto& v = solver->impl->workspace().tau;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const float* steel_ref_get_v_hat(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().v_hat;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

float* steel_ref_get_v_hat_mut(steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    auto& v = solver->impl->workspace().v_hat;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const float* steel_ref_get_v_out(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().v_out;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

float* steel_ref_get_v_out_mut(steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    auto& v = solver->impl->workspace().v_out;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const float* steel_ref_get_H_ptr(const steel_ref_solver* solver, int32_t art, int32_t* out_dim) {
    if (solver == nullptr || art < 0 || art >= solver->impl->model().articulation_count) {
        if (out_dim != nullptr) *out_dim = 0;
        return nullptr;
    }
    if (out_dim != nullptr) *out_dim = solver->impl->model().art_dof_count[static_cast<size_t>(art)];
    return solver->impl->workspace().H_ptr(art);
}

const float* steel_ref_get_L_ptr(const steel_ref_solver* solver, int32_t art, int32_t* out_dim) {
    if (solver == nullptr || art < 0 || art >= solver->impl->model().articulation_count) {
        if (out_dim != nullptr) *out_dim = 0;
        return nullptr;
    }
    if (out_dim != nullptr) *out_dim = solver->impl->model().art_dof_count[static_cast<size_t>(art)];
    return solver->impl->workspace().L_ptr(art);
}

const float* steel_ref_get_warm_lambda(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().warm_lambda;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

float* steel_ref_get_warm_lambda_mut(steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    auto& v = solver->impl->workspace().warm_lambda;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

const uint8_t* steel_ref_get_closure_broken(const steel_ref_solver* solver, int32_t* out_count) {
    if (solver == nullptr) {
        if (out_count != nullptr) *out_count = 0;
        return nullptr;
    }
    const auto& v = solver->impl->workspace().closure_broken;
    if (out_count != nullptr) *out_count = static_cast<int32_t>(v.size());
    return v.data();
}

int32_t steel_ref_get_row_view_mut(steel_ref_solver* solver, int32_t world, steel_ref_row_view_mut* out_view) {
    if (solver == nullptr || out_view == nullptr) return STEEL_REF_INVALID_ARGUMENT;
    auto& worlds = solver->impl->rows().worlds;
    if (world < 0 || static_cast<size_t>(world) >= worlds.size()) return STEEL_REF_INVALID_ARGUMENT;
    WorldRows& wr = worlds[static_cast<size_t>(world)];
    out_view->max_rows = wr.max_rows;
    out_view->block_dofs = wr.block_dofs;
    out_view->stride = wr.stride;
    out_view->count_ptr = &wr.count;
    out_view->limit_end_ptr = &wr.limit_end;
    out_view->closure_end_ptr = &wr.closure_end;
    out_view->contact_end_ptr = &wr.contact_end;
    out_view->block_start = wr.block_start.data();
    out_view->block_width = wr.block_width.data();
    out_view->slot_body = wr.slot_body.data();
    out_view->J = wr.J.data();
    out_view->Y = wr.Y.data();
    out_view->Y_split = wr.Y_split.data();
    out_view->diag = wr.diag.data();
    out_view->diag_split = wr.diag_split.data();
    out_view->rhs = wr.rhs.data();
    out_view->rhs_unbiased = wr.rhs_unbiased.data();
    out_view->lambda = wr.lambda.data();
    out_view->type = wr.type.data();
    out_view->parent = wr.parent.data();
    out_view->mu = wr.mu.data();
    out_view->phi = wr.phi.data();
    out_view->restitution = wr.restitution.data();
    out_view->depenetration = wr.depenetration.data();
    out_view->target_velocity = wr.target_velocity.data();
    out_view->contact_flags = wr.contact_flags.data();
    out_view->is_propagation = wr.is_propagation.data();
    out_view->friction_load = wr.friction_load.data();
    out_view->row_identity = wr.row_identity.data();
    return STEEL_REF_OK;
}

void steel_ref_get_pair_bodies(
    const steel_ref_solver* solver,
    const int32_t** out_a,
    const int32_t** out_b,
    int32_t* out_count
) {
    if (solver == nullptr) {
        if (out_a != nullptr) *out_a = nullptr;
        if (out_b != nullptr) *out_b = nullptr;
        if (out_count != nullptr) *out_count = 0;
        return;
    }
    const auto& ws = solver->impl->workspace();
    if (out_a != nullptr) *out_a = ws.pair_body_a.data();
    if (out_b != nullptr) *out_b = ws.pair_body_b.data();
    if (out_count != nullptr) *out_count = static_cast<int32_t>(ws.pair_body_a.size());
}

void steel_ref_get_warm_capacities(
    const steel_ref_solver* solver,
    int32_t* out_contact_pair_cap,
    int32_t* out_external_pair_limit
) {
    if (solver == nullptr) {
        if (out_contact_pair_cap != nullptr) *out_contact_pair_cap = 0;
        if (out_external_pair_limit != nullptr) *out_external_pair_limit = 0;
        return;
    }
    const auto& ws = solver->impl->workspace();
    if (out_contact_pair_cap != nullptr) *out_contact_pair_cap = ws.contact_pair_warm_capacity;
    if (out_external_pair_limit != nullptr) *out_external_pair_limit = ws.external_pair_identity_limit;
}

int32_t steel_ref_get_external_pair_entries(
    const steel_ref_solver* solver,
    int32_t* out_keys_4i32,
    int32_t* out_ids,
    int32_t max_entries
) {
    if (solver == nullptr) return 0;
    const auto& map = solver->impl->workspace().external_pair_identity;
    const int32_t total = static_cast<int32_t>(map.size());
    if (out_keys_4i32 != nullptr && out_ids != nullptr && max_entries > 0) {
        int32_t idx = 0;
        for (const auto& kv : map) {
            if (idx >= max_entries) break;
            out_keys_4i32[idx * 4 + 0] = kv.first.world;
            out_keys_4i32[idx * 4 + 1] = kv.first.shape_a;
            out_keys_4i32[idx * 4 + 2] = kv.first.shape_b;
            out_keys_4i32[idx * 4 + 3] = kv.first.page;
            out_ids[idx] = kv.second;
            ++idx;
        }
    }
    return total;
}

int32_t steel_ref_get_step_contacts(
    const steel_ref_solver* solver,
    steel_ref_contact_point* out_pts,
    int32_t max_pts
) {
    if (solver == nullptr) return 0;
    const auto& contacts = solver->impl->workspace().step_contacts;
    const int32_t total = static_cast<int32_t>(contacts.size());
    if (out_pts != nullptr && max_pts > 0) {
        const int32_t n = std::min(total, max_pts);
        for (int32_t i = 0; i < n; ++i) {
            const ContactPoint& src = contacts[static_cast<size_t>(i)];
            steel_ref_contact_point& dst = out_pts[i];
            dst.world = src.world;
            dst.body_a = src.body_a;
            dst.body_b = src.body_b;
            dst.shape_a = src.shape_a;
            dst.shape_b = src.shape_b;
            dst.feature = src.feature;
            dst.point_a = to_c_vec3(src.point_a);
            dst.point_b = to_c_vec3(src.point_b);
            dst.normal = to_c_vec3(src.normal);
            dst.grouping_gap = src.grouping_gap;
            dst.has_grouping_gap = true;
            dst.mu = src.mu;
            dst.static_mu = src.static_mu;
            dst.restitution = src.restitution;
            dst.adhesion = src.adhesion;
            dst.adhesive_gap = src.adhesive_gap;
            dst.torsion_radius = src.torsion_radius;
            dst.angular_friction = to_c_vec2(src.angular_friction);
            dst.compliance_ke = src.compliance_ke;
            dst.compliance_kd = src.compliance_kd;
            dst.identity = src.identity;
            dst.reduction_group_a = src.reduction_group_a;
            dst.reduction_group_b = src.reduction_group_b;
            dst.motion_a_origin = to_c_vec3(src.motion_a.origin);
            dst.motion_a_angular = to_c_vec3(src.motion_a.angular);
            dst.motion_b_origin = to_c_vec3(src.motion_b.origin);
            dst.motion_b_angular = to_c_vec3(src.motion_b.angular);
            dst.external = src.external;
        }
    }
    return total;
}

int32_t steel_ref_set_step_contacts(
    steel_ref_solver* solver,
    const steel_ref_contact_point* pts,
    int32_t count
) {
    if (solver == nullptr || count < 0 || (count > 0 && pts == nullptr)) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        auto& dst_vec = solver->impl->workspace().step_contacts;
        dst_vec.resize(static_cast<size_t>(count));
        const ModelData& m = solver->impl->model();
        for (int32_t i = 0; i < count; ++i) {
            const steel_ref_contact_point& src = pts[i];
            ContactPoint& dst = dst_vec[static_cast<size_t>(i)];
            dst.world = src.world;
            dst.body_a = src.body_a;
            dst.body_b = src.body_b;
            dst.shape_a = src.shape_a;
            dst.shape_b = src.shape_b;
            dst.feature = src.feature;
            dst.point_a = from_c_vec3(src.point_a);
            dst.point_b = from_c_vec3(src.point_b);
            dst.normal = from_c_vec3(src.normal);
            if (src.has_grouping_gap) {
                dst.grouping_gap = src.grouping_gap;
            } else {
                const Vec3f diff = dst.point_b - dst.point_a;
                dst.grouping_gap = static_cast<double>(dot(dst.normal, diff));
            }
            dst.mu = src.mu;
            dst.static_mu = (std::isfinite(src.static_mu) && src.static_mu >= 0.0f) ? src.static_mu : src.mu;
            dst.restitution = src.restitution;
            dst.adhesion = src.adhesion;
            dst.adhesive_gap = src.adhesive_gap;
            dst.torsion_radius = src.torsion_radius;
            dst.angular_friction = from_c_vec2(src.angular_friction);
            dst.compliance_ke = src.compliance_ke;
            dst.compliance_kd = src.compliance_kd;
            dst.identity = src.identity;
            dst.reduction_group_a = src.reduction_group_a;
            dst.reduction_group_b = src.reduction_group_b;
            dst.motion_a = SurfaceRotation{from_c_vec3(src.motion_a_origin), from_c_vec3(src.motion_a_angular)};
            dst.motion_b = SurfaceRotation{from_c_vec3(src.motion_b_origin), from_c_vec3(src.motion_b_angular)};
            dst.external = src.external;
            if (dst.angular_friction.x == 0.0f && dst.angular_friction.y == 0.0f) {
                dst.angular_friction = free_rigid_angular_friction(m, dst);
            }
        }
        return STEEL_REF_OK;
    } catch (const std::bad_alloc&) {
        return STEEL_REF_CAPACITY_EXCEEDED;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_validate_external_runs(
    const steel_ref_solver* solver,
    const steel_ref_contact_stream* stream,
    int32_t* out_runs_start_end_page_3i32,
    int32_t max_runs,
    steel_ref_error* err
) {
    clear_c_error(err);
    if (solver == nullptr || stream == nullptr) {
        write_c_error(err, Status::InvalidArgument, "invalidStorage:0|solver or stream is null");
        return -static_cast<int32_t>(STEEL_REF_INVALID_ARGUMENT);
    }
    try {
        std::vector<ExternalContactRun> runs;
        std::string msg;
        const Status st = validate_external_contact_runs(
            solver->impl->model(), solver->impl->capacity(), solver->impl->workspace(),
            from_c_stream(stream), runs, &msg);
        if (st != Status::Ok) {
            write_c_error(err, st, msg);
            return -static_cast<int32_t>(st);
        }
        const int32_t total = static_cast<int32_t>(runs.size());
        if (out_runs_start_end_page_3i32 != nullptr && max_runs > 0) {
            const int32_t n = std::min(total, max_runs);
            for (int32_t i = 0; i < n; ++i) {
                out_runs_start_end_page_3i32[i * 3 + 0] = runs[static_cast<size_t>(i)].start;
                out_runs_start_end_page_3i32[i * 3 + 1] = runs[static_cast<size_t>(i)].end;
                out_runs_start_end_page_3i32[i * 3 + 2] = runs[static_cast<size_t>(i)].key.page;
            }
        }
        return total;
    } catch (const std::bad_alloc&) {
        write_c_error(err, Status::CapacityExceeded, "out of memory validating external runs");
        return -static_cast<int32_t>(STEEL_REF_CAPACITY_EXCEEDED);
    } catch (...) {
        write_c_error(err, Status::InternalError, "internal error validating external runs");
        return -static_cast<int32_t>(STEEL_REF_INTERNAL_ERROR);
    }
}

void steel_ref_cholesky_in_place(const float* A, float* L, int32_t n, float relative_load) {
    if (A == nullptr || L == nullptr || n <= 0) return;
    try {
        std::vector<float> scale(static_cast<size_t>(n), 1.0f);
        equilibrated_cholesky<float>(A, L, scale.data(), n, relative_load);
    } catch (...) {
    }
}

int32_t steel_ref_get_friction_patch_rows(
    const steel_ref_solver* solver,
    steel_ref_friction_patch_row* out_rows,
    int32_t max_rows
) {
    if (solver == nullptr) return 0;
    const auto& hist = solver->impl->workspace().friction_patch_history;
    int32_t total = 0;
    for (const auto& kv : hist) {
        total += static_cast<int32_t>(kv.second.records.size());
    }
    if (out_rows != nullptr && max_rows > 0) {
        int32_t idx = 0;
        for (const auto& kv : hist) {
            for (const auto& rec : kv.second.records) {
                if (idx >= max_rows) break;
                steel_ref_friction_patch_row& dst = out_rows[idx++];
                dst.world = kv.first.world;
                dst.body_a = kv.first.body_a;
                dst.body_b = kv.first.body_b;
                dst.static_shape = kv.first.static_shape;
                dst.row = rec.row;
                dst.matched = rec.matched;
                dst.valid = rec.valid;
                dst.step = kv.second.step;
            }
            if (idx >= max_rows) break;
        }
    }
    return total;
}

steel_ref_debug_snapshot* steel_ref_debug_snapshot_capture(
    const steel_ref_solver* solver,
    const steel_ref_state_view* state,
    int32_t world,
    steel_ref_debug_snapshot_view* out_view
) {
    if (solver == nullptr || state == nullptr) return nullptr;
    try {
        auto handle = std::make_unique<steel_ref_debug_snapshot>();
        handle->data = solver->impl->debug_snapshot(from_c_state(state), world);
        if (out_view != nullptr) {
            const DebugSnapshot& d = handle->data;
            out_view->row_count = d.row_count;
            out_view->dof_count = d.dof_count;
            out_view->row_types = d.row_types.data();
            out_view->row_block_starts = d.row_block_starts.data();
            out_view->row_block_widths = d.row_block_widths.data();
            out_view->jacobian = d.jacobian.data();
            out_view->response = d.response.data();
            out_view->diagonal = d.diagonal.data();
            out_view->position_rhs = d.position_rhs.data();
            out_view->velocity_rhs = d.velocity_rhs.data();
            out_view->position_impulses = d.position_impulses.data();
            out_view->constraint_velocities = d.constraint_velocities.data();
            out_view->final_velocities = d.final_velocities.data();
        }
        return handle.release();
    } catch (...) {
        return nullptr;
    }
}

void steel_ref_debug_snapshot_destroy(steel_ref_debug_snapshot* snap) {
    delete snap;
}

}  // extern "C"
