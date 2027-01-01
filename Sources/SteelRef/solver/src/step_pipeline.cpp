// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/closure_direct.hpp"
#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/constraints/pgs_solver.hpp"
#include "steel_ref/constraints/row_assembly.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/runtime/observables.hpp"
#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using detail::steady_now_ns;

// ── Differential verification buffer-diff helpers ──────────────────────────

inline BufferDiff diff_int_scalar(const std::string& name, int64_t expected, int64_t actual) {
    BufferDiff d;
    d.buffer_name = name;
    d.expected_val = static_cast<double>(expected);
    d.actual_val = static_cast<double>(actual);
    d.max_abs_err = std::fabs(d.actual_val - d.expected_val);
    d.max_rel_err = d.max_abs_err / std::max(std::fabs(d.expected_val), 1.0);
    d.passed = (expected == actual);
    d.worst_index = d.passed ? -1 : 0;
    return d;
}

inline BufferDiff diff_double_scalar(
    const std::string& name, double expected, double actual, double abs_tol, double rel_tol
) {
    BufferDiff d;
    d.buffer_name = name;
    d.expected_val = expected;
    d.actual_val = actual;
    if (!std::isfinite(expected) || !std::isfinite(actual)) {
        d.has_non_finite = true;
        d.passed = false;
        d.worst_index = 0;
        return d;
    }
    const double ae = std::fabs(actual - expected);
    const double re = ae / std::max(std::fabs(expected), 1e-12);
    d.max_abs_err = ae;
    d.max_rel_err = re;
    d.passed = !(ae > abs_tol && re > rel_tol);
    d.worst_index = d.passed ? -1 : 0;
    return d;
}

template <typename IntT>
inline BufferDiff diff_int_buffers(
    const std::string& name, const IntT* expected, const IntT* actual, size_t n
) {
    BufferDiff d;
    d.buffer_name = name;
    d.passed = true;
    for (size_t i = 0; i < n; ++i) {
        const int64_t e = static_cast<int64_t>(expected[i]);
        const int64_t a = static_cast<int64_t>(actual[i]);
        if (e != a) {
            const double ae = std::fabs(static_cast<double>(a) - static_cast<double>(e));
            if (d.passed || ae > d.max_abs_err) {
                d.max_abs_err = ae;
                d.max_rel_err = ae / std::max(std::fabs(static_cast<double>(e)), 1.0);
                d.worst_index = static_cast<int64_t>(i);
                d.expected_val = static_cast<double>(e);
                d.actual_val = static_cast<double>(a);
            }
            d.passed = false;
        }
    }
    return d;
}

inline BufferDiff diff_transforms(
    const std::string& name,
    const Transformf* expected, const Transformf* actual, size_t count,
    double abs_tol, double rel_tol
) {
    std::vector<float> e(count * 7u), a(count * 7u);
    for (size_t i = 0; i < count; ++i) {
        e[i * 7 + 0] = expected[i].pos.x; e[i * 7 + 1] = expected[i].pos.y; e[i * 7 + 2] = expected[i].pos.z;
        e[i * 7 + 3] = expected[i].rot.x; e[i * 7 + 4] = expected[i].rot.y; e[i * 7 + 5] = expected[i].rot.z; e[i * 7 + 6] = expected[i].rot.w;
        // Canonicalize quaternion hemisphere against expected so q and -q compare equal.
        const float qdot = expected[i].rot.x * actual[i].rot.x + expected[i].rot.y * actual[i].rot.y +
                           expected[i].rot.z * actual[i].rot.z + expected[i].rot.w * actual[i].rot.w;
        const float s = qdot < 0.0f ? -1.0f : 1.0f;
        a[i * 7 + 0] = actual[i].pos.x; a[i * 7 + 1] = actual[i].pos.y; a[i * 7 + 2] = actual[i].pos.z;
        a[i * 7 + 3] = s * actual[i].rot.x; a[i * 7 + 4] = s * actual[i].rot.y; a[i * 7 + 5] = s * actual[i].rot.z; a[i * 7 + 6] = s * actual[i].rot.w;
    }
    return diff_float_buffers(name, e.data(), a.data(), e.size(), abs_tol, rel_tol);
}

inline BufferDiff diff_double_buffers(
    const std::string& name,
    const double* expected, const double* actual, size_t n,
    double abs_tol, double rel_tol
) {
    BufferDiff d;
    d.buffer_name = name;
    d.passed = true;
    for (size_t i = 0; i < n; ++i) {
        const double e = expected[i];
        const double a = actual[i];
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

inline BufferDiff diff_vec2s(
    const std::string& name,
    const Vec2f* expected, const Vec2f* actual, size_t count,
    double abs_tol, double rel_tol
) {
    std::vector<float> e(count * 2u), a(count * 2u);
    for (size_t i = 0; i < count; ++i) {
        e[i * 2 + 0] = expected[i].x; e[i * 2 + 1] = expected[i].y;
        a[i * 2 + 0] = actual[i].x;   a[i * 2 + 1] = actual[i].y;
    }
    return diff_float_buffers(name, e.data(), a.data(), e.size(), abs_tol, rel_tol);
}

inline BufferDiff diff_vec3s(
    const std::string& name,
    const Vec3f* expected, const Vec3f* actual, size_t count,
    double abs_tol, double rel_tol
) {
    std::vector<float> e(count * 3u), a(count * 3u);
    for (size_t i = 0; i < count; ++i) {
        e[i * 3 + 0] = expected[i].x; e[i * 3 + 1] = expected[i].y; e[i * 3 + 2] = expected[i].z;
        a[i * 3 + 0] = actual[i].x;   a[i * 3 + 1] = actual[i].y;   a[i * 3 + 2] = actual[i].z;
    }
    return diff_float_buffers(name, e.data(), a.data(), e.size(), abs_tol, rel_tol);
}

inline BufferDiff diff_spatials(
    const std::string& name,
    const SpatialVecf* expected, const SpatialVecf* actual, size_t count,
    double abs_tol, double rel_tol
) {
    std::vector<float> e(count * 6u), a(count * 6u);
    for (size_t i = 0; i < count; ++i) {
        e[i * 6 + 0] = expected[i].lin.x; e[i * 6 + 1] = expected[i].lin.y; e[i * 6 + 2] = expected[i].lin.z;
        e[i * 6 + 3] = expected[i].ang.x; e[i * 6 + 4] = expected[i].ang.y; e[i * 6 + 5] = expected[i].ang.z;
        a[i * 6 + 0] = actual[i].lin.x;   a[i * 6 + 1] = actual[i].lin.y;   a[i * 6 + 2] = actual[i].lin.z;
        a[i * 6 + 3] = actual[i].ang.x;   a[i * 6 + 4] = actual[i].ang.y;   a[i * 6 + 5] = actual[i].ang.z;
    }
    return diff_float_buffers(name, e.data(), a.data(), e.size(), abs_tol, rel_tol);
}

inline Status observables_stage_default(StepContext& c, void*) {
    if ((c.options.observables & kObserveContactForce) != 0u) {
        compute_contact_forces(c.model, c.dt, c.ws, c.rows);
    }
    if ((c.options.observables & kObserveBodyParentForce) != 0u) {
        compute_body_parent_forces(c.model, c.options, c.state, c.dt, c.ws, c.rows);
    }
    return Status::Ok;
}

}  // namespace

// ── Constructors & Scene Descriptor ────────────────────────────────────────

RefSolver::RefSolver(
    ModelData model,
    Options options,
    Capacity capacity,
    ContactStorageMode storage,
    ContactResponse response,
    SpecializationRegistry* registry,
    bool strict_validation
)
    : model_(std::move(model)),
      options_(options),
      capacity_(capacity),
      storage_(storage),
      response_(response),
      registry_(registry),
      supports_nesterov_(options.nesterov_momentum) {
    if (!capacity_.has_constraint_families && options_.has_constraint_families) {
        capacity_.has_constraint_families = true;
        capacity_.families = options_.constraint_families;
    }

    // Normalize single-world CSR offset vectors if callers left them at default `{0}`.
    if (model_.world_count == 1 && model_.articulation_count >= 0 && model_.body_count >= 0 &&
        model_.joint_count >= 0 && model_.coord_count >= 0 && model_.dof_count >= 0) {
        if (model_.world_art_start.size() <= 1) model_.world_art_start = {0, model_.articulation_count};
        if (model_.world_body_start.size() <= 1) model_.world_body_start = {0, model_.body_count};
        if (model_.world_joint_start.size() <= 1) model_.world_joint_start = {0, model_.joint_count};
        if (model_.world_coord_start.size() <= 1) model_.world_coord_start = {0, model_.coord_count};
        if (model_.world_dof_start.size() <= 1) model_.world_dof_start = {0, model_.dof_count};
        if (model_.closure_world_start.size() <= 1) {
            model_.closure_world_start = {0, static_cast<int32_t>(model_.closure_body_a.size())};
        }
    } else if (model_.world_count > 1 &&
               model_.closure_world_start.size() < static_cast<size_t>(model_.world_count + 1) &&
               model_.closure_body_a.empty()) {
        model_.closure_world_start.assign(static_cast<size_t>(model_.world_count + 1), 0);
    }

    // Always validate structural CSR, index bounds, and capacities BEFORE allocating workspace/rows.
    init_status_ = validate_structure(&init_error_);
    if (init_status_ != Status::Ok) {
        return;
    }

    if (model_.authored_body_rotation.size() < static_cast<size_t>(model_.body_count)) {
        model_.authored_body_rotation.resize(static_cast<size_t>(model_.body_count), Quatf::identity());
    }

    // Size optional closure vectors cleanly so runtime edits/grasps can access them directly.
    const size_t nc = model_.closure_body_a.size();
    if (model_.closure_target_linear.size() < nc) model_.closure_target_linear.resize(nc, Vec3f::zero());
    if (model_.closure_target_angular.size() < nc) model_.closure_target_angular.resize(nc, Vec3f::zero());
    if (model_.closure_starts_released.size() < nc) model_.closure_starts_released.resize(nc, 0);
    if (model_.closure_enabled.size() < nc) model_.closure_enabled.resize(nc, 1);

    model_.finalize_integrated();

    if (strict_validation) {
        init_status_ = validate_configuration(&init_error_);
        if (init_status_ != Status::Ok) {
            return;
        }
    } else {
        init_status_ = Status::Ok;
        init_error_.clear();
    }

    int32_t widest = 6;
    for (int32_t n : model_.art_dof_count) {
        widest = std::max(widest, n);
    }

    ws_.allocate(model_, options_, capacity_, storage_, response_);
    rows_.allocate(model_.world_count, capacity_.max_rows_per_world, widest);

    // Grasp slots compiled with starts_released begin marked broken/inactive.
    for (size_t c = 0; c < nc; ++c) {
        if (model_.closure_starts_released[c] != 0) {
            ws_.closure_broken[c] = 1;
        }
    }

    if (options_.closure_direct_solve && nc > 0 && init_status_ == Status::Ok) {
        ws_.closure_direct_plan = build_closure_direct_model_plan(model_);
    }

    if ((options_.observables & kObserveBodyParentForce) != 0u) {
        ws_.last_body_parent_forces.assign(static_cast<size_t>(std::max(model_.body_count, 0)), SpatialForce{});
    }
}

RefSolver::RefSolver(
    ModelData model,
    Options options,
    Capacity capacity,
    ContactStorageMode storage,
    ContactResponse response,
    Registry* registry,
    bool strict_validation
)
    : RefSolver(
          std::move(model),
          options,
          capacity,
          storage,
          response,
          registry != nullptr ? &solver_registry(*registry) : nullptr,
          strict_validation) {}

SceneDescriptor RefSolver::scene_descriptor() const noexcept {
    SceneDescriptor desc;
    desc.world_count = model_.world_count;
    desc.articulation_count = model_.articulation_count;
    int32_t max_dofs = 0;
    for (int32_t n : model_.art_dof_count) max_dofs = std::max(max_dofs, n);
    desc.max_art_dofs = max_dofs;
    desc.max_rows_per_world = capacity_.max_rows_per_world;
    desc.has_cables = model_.has_cable_joints;
    desc.has_closures = !model_.closure_body_a.empty();
    desc.has_adhesion = model_.has_contact_adhesion;
    desc.has_torsion = model_.has_contact_torsion;
    desc.response = response_;
    return desc;
}

// ── Configuration & State Validation ───────────────────────────────────────

Status RefSolver::validate_structure(std::string* err) const {
    auto fail = [&](const std::string& msg) -> Status {
        if (err != nullptr) *err = msg;
        return Status::InvalidArgument;
    };

    if (capacity_.max_rows_per_world < 0 || capacity_.max_contact_pairs_per_world < 0) {
        return fail("capacity max_rows_per_world and max_contact_pairs_per_world must be nonnegative");
    }
    if (capacity_.has_constraint_families &&
        (capacity_.families.articulation < 0 ||
         capacity_.families.free_body < 0 ||
         capacity_.families.propagation < 0)) {
        return fail("constraint family capacities must be nonnegative");
    }
    if (model_.world_count < 1 || model_.articulation_count < 0 || model_.body_count < 0 ||
        model_.joint_count < 0 || model_.coord_count < 0 || model_.dof_count < 0) {
        return fail("model counts must be valid (world_count >= 1, other counts >= 0)");
    }

    const size_t nw = static_cast<size_t>(model_.world_count);
    const size_t na = static_cast<size_t>(model_.articulation_count);
    const size_t nb = static_cast<size_t>(model_.body_count);
    const size_t nj = static_cast<size_t>(model_.joint_count);
    const size_t nc = model_.closure_body_a.size();

    auto check_csr = [&](const char* name, const std::vector<int32_t>& arr,
                         size_t expected_len, int32_t expected_end) -> Status {
        if (arr.size() < expected_len) {
            return fail(std::string(name) + " has insufficient length");
        }
        if (arr[0] != 0) {
            return fail(std::string(name) + "[0] must be 0");
        }
        for (size_t i = 0; i + 1 < expected_len; ++i) {
            if (arr[i] < 0 || arr[i + 1] < arr[i]) {
                return fail(std::string(name) + " must be nonnegative and monotonic");
            }
        }
        if (arr[expected_len - 1] != expected_end) {
            return fail(std::string(name) + " end does not match count");
        }
        return Status::Ok;
    };

    if (const Status st = check_csr("world_art_start", model_.world_art_start, nw + 1, model_.articulation_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("world_body_start", model_.world_body_start, nw + 1, model_.body_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("world_joint_start", model_.world_joint_start, nw + 1, model_.joint_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("world_coord_start", model_.world_coord_start, nw + 1, model_.coord_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("world_dof_start", model_.world_dof_start, nw + 1, model_.dof_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("art_joint_start", model_.art_joint_start, na + 1, model_.joint_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("art_dof_start", model_.art_dof_start, na + 1, model_.dof_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("joint_q_start", model_.joint_q_start, nj + 1, model_.coord_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("joint_qd_start", model_.joint_qd_start, nj + 1, model_.dof_count);
        st != Status::Ok) return st;
    if (const Status st = check_csr("closure_world_start", model_.closure_world_start, nw + 1, static_cast<int32_t>(nc));
        st != Status::Ok) return st;

    if (model_.art_world.size() < na || model_.art_dof_count.size() < na || model_.art_root_is_free.size() < na) {
        return fail("articulation metadata arrays have insufficient length");
    }
    for (size_t a = 0; a < na; ++a) {
        if (model_.art_world[a] < 0 || model_.art_world[a] >= model_.world_count) {
            return fail("art_world index out of bounds");
        }
        const int32_t ad = model_.art_dof_count[a];
        if (ad < 0 || ad != model_.art_dof_start[a + 1] - model_.art_dof_start[a]) {
            return fail("art_dof_count inconsistent with art_dof_start");
        }
    }

    if (model_.joint_type.size() < nj || model_.joint_parent.size() < nj ||
        model_.joint_child.size() < nj || model_.joint_ancestor.size() < nj ||
        model_.joint_art.size() < nj || model_.joint_xp.size() < nj ||
        model_.joint_xc.size() < nj || model_.joint_axis.size() < nj) {
        return fail("joint arrays have insufficient length");
    }
    std::vector<uint8_t> seen_child(nb, 0u);
    for (size_t j = 0; j < nj; ++j) {
        const int32_t child = model_.joint_child[j];
        const int32_t parent = model_.joint_parent[j];
        const int32_t anc = model_.joint_ancestor[j];
        const int32_t art = model_.joint_art[j];
        if (child < 0 || child >= model_.body_count) {
            return fail("joint_child index out of bounds");
        }
        if (seen_child[static_cast<size_t>(child)] != 0u) {
            return fail("multiple joints reference the same joint_child body");
        }
        seen_child[static_cast<size_t>(child)] = 1u;
        if (parent < -1 || parent >= model_.body_count || parent == child) {
            return fail("joint_parent index out of bounds");
        }
        if (anc < -1 || anc >= model_.joint_count || anc == static_cast<int32_t>(j)) {
            return fail("joint_ancestor index out of bounds");
        }
        if (art < 0 || art >= model_.articulation_count) {
            return fail("joint_art index out of bounds");
        }
    }

    if (model_.body_mass.size() < nb || model_.body_inertia.size() < nb) {
        return fail("body_mass or body_inertia has insufficient length");
    }
    if (!model_.body_world.empty()) {
        if (model_.body_world.size() < nb) {
            return fail("body_world has insufficient length");
        }
        for (size_t b = 0; b < nb; ++b) {
            if (model_.body_world[b] < 0 || model_.body_world[b] >= model_.world_count) {
                return fail("body_world index out of bounds");
            }
        }
    }

    if (model_.closure_body_b.size() != nc || model_.closure_r_a.size() < nc ||
        model_.closure_r_b.size() < nc || model_.closure_rest_rot.size() < nc ||
        model_.closure_lock_rot.size() < nc || model_.closure_hinge_axis_a.size() < nc ||
        model_.closure_hinge_axis_b.size() < nc || model_.closure_armature.size() < nc ||
        model_.closure_damping.size() < nc || model_.closure_fracture.size() < nc ||
        model_.closure_fracture_linear.size() < nc) {
        return fail("closure arrays have inconsistent lengths");
    }
    for (size_t c = 0; c < nc; ++c) {
        const int32_t ba = model_.closure_body_a[c];
        const int32_t bb = model_.closure_body_b[c];
        if (ba < -1 || ba >= model_.body_count || bb < -1 || bb >= model_.body_count) {
            return fail("closure body index out of bounds");
        }
        const bool starts_released =
            c < model_.closure_starts_released.size() && model_.closure_starts_released[c] != 0;
        if (!starts_released && bb < 0) {
            return fail("active closure_body_b index out of bounds");
        }
    }

    return Status::Ok;
}

Status RefSolver::validate_options(const Options& opt, std::string* err) {
    auto fail = [&](const std::string& msg) -> Status {
        if (err != nullptr) *err = msg;
        return Status::InvalidArgument;
    };
    if (!std::isfinite(opt.omega) || !(opt.omega > 0.0f)) {
        return fail("omega must be finite and positive");
    }
    if (!std::isfinite(opt.beta)) {
        return fail("beta must be finite");
    }
    if (!std::isfinite(opt.cfm) || opt.cfm < 0.0f) {
        return fail("cfm must be finite and nonnegative");
    }
    if (opt.iterations < 0) {
        return fail("iterations must be nonnegative");
    }
    if (opt.velocity_iterations < 0) {
        return fail("velocity_iterations must be nonnegative");
    }
    if (opt.mass_matrix_interval < 1) {
        return fail("mass_matrix_interval must be >= 1");
    }
    if (opt.propagation_interval < 1) {
        return fail("propagation_interval must be >= 1");
    }
    if (std::isnan(opt.speculative_contact_gap_max) || std::isinf(opt.speculative_contact_gap_max)) {
        return fail("speculative_contact_gap_max must be finite");
    }
    if (std::isnan(opt.contact_gap_gate) || opt.contact_gap_gate < 0.0f) {
        return fail("contact_gap_gate must be nonnegative");
    }
    if (!std::isfinite(opt.contact_warmstart_decay) || opt.contact_warmstart_decay < 0.0f) {
        return fail("contact_warmstart_decay must be finite and nonnegative");
    }
    if (!std::isfinite(opt.angular_damping)) {
        return fail("angular_damping must be finite");
    }
    if (!std::isfinite(opt.mass_matrix_relative_load) || opt.mass_matrix_relative_load < 0.0f) {
        return fail("mass_matrix_relative_load must be finite and nonnegative");
    }
    if (opt.closure_direct_solve) {
        if (!std::isfinite(opt.closure_direct_eps) || opt.closure_direct_eps <= 0.0f) {
            return fail("closure_direct_eps must be finite and positive");
        }
        if (opt.closure_direct_refinements < 0 || opt.closure_direct_refinements > 64 ||
            opt.closure_direct_response_refinements < 0 || opt.closure_direct_response_refinements > 64) {
            return fail("closure_direct refinements must be in [0, 64]");
        }
        const float floor = opt.effective_closure_direct_pivot_floor();
        if (!std::isfinite(opt.closure_direct_pivot_shift) || opt.closure_direct_pivot_shift <= floor) {
            return fail("closure_direct_pivot_shift must exceed pivot floor");
        }
    }
    return Status::Ok;
}

Status RefSolver::validate_configuration(std::string* err) const {
    auto fail = [&](Status st, const std::string& msg) -> Status {
        if (err != nullptr) *err = msg;
        return st;
    };

    if (const Status st = validate_options(options_, err); st != Status::Ok) {
        return st;
    }

    if (response_ == ContactResponse::Propagation && !model_.closure_body_a.empty()) {
        return fail(Status::Unsupported,
                    "loop-closing joints are not supported with articulated contact response 'propagation'");
    }
    // Ball joints take passive damping, not passive stiffness.
    for (int32_t j = 0; j < model_.joint_count; ++j) {
        if (model_.joint_type[static_cast<size_t>(j)] != static_cast<int32_t>(JointType::Ball)) continue;
        for (int32_t d = model_.joint_qd_start[static_cast<size_t>(j)];
             d < model_.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            if (model_.passive_stiffness[static_cast<size_t>(d)] != 0.0f) {
                return fail(Status::Unsupported, "a ball joint takes passive damping but no passive stiffness");
            }
        }
    }
    // Mimics validation.
    for (const auto& mimic : model_.mimics) {
        if (mimic.follower_dof < 0 || mimic.follower_dof >= model_.dof_count ||
            mimic.leader_dof < 0 || mimic.leader_dof >= model_.dof_count ||
            mimic.follower_dof == mimic.leader_dof ||
            !std::isfinite(mimic.offset) || !std::isfinite(mimic.scale)) {
            return fail(Status::InvalidArgument, "invalid mimic DOF indices or coefficients");
        }
        const int32_t fj = model_.dof_joint[static_cast<size_t>(mimic.follower_dof)];
        const int32_t lj = model_.dof_joint[static_cast<size_t>(mimic.leader_dof)];
        const auto ft = static_cast<JointType>(model_.joint_type[static_cast<size_t>(fj)]);
        const auto lt = static_cast<JointType>(model_.joint_type[static_cast<size_t>(lj)]);
        const int32_t exp_fc = model_.joint_q_start[static_cast<size_t>(fj)] -
                               model_.joint_qd_start[static_cast<size_t>(fj)] + mimic.follower_dof;
        const int32_t exp_lc = model_.joint_q_start[static_cast<size_t>(lj)] -
                               model_.joint_qd_start[static_cast<size_t>(lj)] + mimic.leader_dof;
        const int32_t fw = model_.art_world[static_cast<size_t>(model_.joint_art[static_cast<size_t>(fj)])];
        const int32_t lw = model_.art_world[static_cast<size_t>(model_.joint_art[static_cast<size_t>(lj)])];
        if (!joint_has_scalar_coords(ft) || !joint_has_scalar_coords(lt) ||
            mimic.follower_coord != exp_fc || mimic.leader_coord != exp_lc || fw != lw) {
            return fail(Status::Unsupported,
                        "mimic endpoints must be corresponding scalar coordinates and DOFs in one world");
        }
    }
    if (options_.closure_warmstart && !model_.closure_body_a.empty() &&
        response_ != ContactResponse::Immediate) {
        return fail(Status::Unsupported,
                    "closure_warmstart requires immediate response for models with closures");
    }
    if (std::isnan(options_.speculative_contact_gap_max) || std::isinf(options_.speculative_contact_gap_max)) {
        return fail(Status::InvalidArgument, "speculative_contact_gap_max must be finite");
    }
    if (options_.mass_matrix_interval < 1) {
        return fail(Status::InvalidArgument, "mass_matrix_interval must be >= 1");
    }
    if (options_.scale_saturated_drives && options_.mass_matrix_interval > 1) {
        return fail(Status::Unsupported, "scale_saturated_drives requires mass_matrix_interval == 1");
    }
    if (options_.contact_surface_normal_velocity) {
        return fail(Status::Unsupported, "contact_surface_normal_velocity is not supported");
    }
    if (options_.propagation_interval < 1) {
        return fail(Status::InvalidArgument, "propagation_interval must be >= 1");
    }
    if (options_.propagation_interval > 1 && response_ != ContactResponse::Propagation) {
        return fail(Status::Unsupported, "propagation_interval > 1 requires propagation contact response");
    }
    if (std::isnan(options_.contact_gap_gate) || options_.contact_gap_gate < 0.0f) {
        return fail(Status::InvalidArgument, "contact_gap_gate must be nonnegative");
    }
    if (!std::isfinite(options_.contact_warmstart_decay) || options_.contact_warmstart_decay < 0.0f) {
        return fail(Status::InvalidArgument, "contact_warmstart_decay must be finite and nonnegative");
    }
    if (options_.nesterov_momentum && response_ != ContactResponse::Immediate) {
        return fail(Status::Unsupported, "nesterov_momentum requires immediate contact response");
    }
    if (options_.sleep_enabled && response_ == ContactResponse::Propagation) {
        return fail(Status::Unsupported, "sleeping with propagation requires the colored solver");
    }
    if (model_.has_contact_torsion) {
        if (options_.iterations <= 0) {
            return fail(Status::Unsupported, "articulated contact torsion requires positive solver iterations");
        }
        if (friction_coupled_mode(options_.friction_model) != 0) {
            return fail(Status::Unsupported, "articulated contact torsion requires fixed-normal friction");
        }
        if (model_.has_contact_adhesion || options_.contact_compliance) {
            return fail(Status::Unsupported, "articulated contact torsion requires rigid contacts without adhesion");
        }
        if (response_ == ContactResponse::Propagation && options_.velocity_iterations != 0) {
            return fail(Status::Unsupported, "propagated articulated contact torsion requires velocity_iterations=0");
        }
    }
    if (model_.has_contact_adhesion) {
        if (options_.sleep_enabled) {
            return fail(Status::Unsupported, "adhesion requires sleeping to be disabled so contacts can apply tension");
        }
        if (std::isfinite(options_.contact_hertz) && options_.contact_hertz > 0.0f) {
            return fail(Status::Unsupported, "adhesion requires rigid contacts (contactHertz disabled)");
        }
    }
    if (friction_coupled_mode(options_.friction_model) != 0) {
        if (response_ != ContactResponse::Immediate) {
            return fail(Status::Unsupported, "coupled friction requires immediate contact response in the serial solver");
        }
        if (std::isfinite(options_.contact_hertz) && options_.contact_hertz > 0.0f) {
            return fail(Status::Unsupported, "coupled friction requires rigid contacts (contactHertz disabled)");
        }
        bool has_angular = (model_.ground_angular_friction.x != 0.0f || model_.ground_angular_friction.y != 0.0f);
        if (!has_angular) {
            for (const auto& v : model_.body_angular_friction) {
                if (v.x != 0.0f || v.y != 0.0f) { has_angular = true; break; }
            }
        }
        if (!has_angular) {
            for (const auto& v : model_.static_angular_friction) {
                if (v.x != 0.0f || v.y != 0.0f) { has_angular = true; break; }
            }
        }
        if (!has_angular) {
            for (const auto& v : model_.contact_shape_angular_friction) {
                if (v.x != 0.0f || v.y != 0.0f) { has_angular = true; break; }
            }
        }
        if (has_angular) {
            return fail(Status::Unsupported, "torsional and rolling friction require fixed-normal friction");
        }
    }
    if (options_.pinch_blocks) {
        if (options_.contact_compliance) {
            return fail(Status::Unsupported, "pinchBlocks is incompatible with contactCompliance");
        }
        if (friction_coupled_mode(options_.friction_model) != 0) {
            return fail(Status::Unsupported, "pinchBlocks requires a decoupled friction model");
        }
        if (model_.has_contact_adhesion) {
            return fail(Status::Unsupported, "pinchBlocks is incompatible with contact adhesion");
        }
        if (model_.has_contact_torsion) {
            return fail(Status::Unsupported, "pinchBlocks is incompatible with articulated contact torsion");
        }
    }
    if ((options_.observables & kObserveBodyParentForce) != 0u && !model_.closure_body_a.empty()) {
        return fail(Status::Unsupported, "body_parent_f does not account for loop-closure loads");
    }
    if (options_.closure_direct_solve) {
        if (!std::isfinite(options_.closure_direct_eps) || options_.closure_direct_eps <= 0.0f) {
            return fail(Status::InvalidArgument, "closure_direct_eps must be finite and positive");
        }
        if (options_.closure_direct_refinements < 0 || options_.closure_direct_refinements > 64 ||
            options_.closure_direct_response_refinements < 0 || options_.closure_direct_response_refinements > 64) {
            return fail(Status::InvalidArgument, "closure_direct refinements must be in [0, 64]");
        }
        const float floor = options_.effective_closure_direct_pivot_floor();
        if (!std::isfinite(options_.closure_direct_pivot_shift) || options_.closure_direct_pivot_shift <= floor) {
            return fail(Status::InvalidArgument, "closure_direct_pivot_shift must exceed pivot floor");
        }
    }
    return Status::Ok;
}

Status RefSolver::validate_state_view(const StateView& state, bool checked, std::string* err) const {
    auto fail = [&](Status st, const std::string& msg) -> Status {
        if (err != nullptr) *err = msg;
        return st;
    };
    if (state.coord_count != model_.coord_count || state.dof_count != model_.dof_count) {
        return fail(Status::InvalidArgument, "state layout does not match model coord/dof counts");
    }
    if (model_.coord_count > 0 && state.q == nullptr) {
        return fail(Status::InvalidArgument, "state.q is null");
    }
    if (model_.dof_count > 0 && (state.qd == nullptr || state.target_pos == nullptr ||
                                 state.target_vel == nullptr || state.applied_tau == nullptr)) {
        return fail(Status::InvalidArgument, "state DOF buffer pointer is null");
    }
    if (state.body_wrenches != nullptr && state.body_count != model_.body_count) {
        return fail(Status::InvalidArgument, "state.body_wrenches count does not match model body_count");
    }
    if (!checked) return Status::Ok;

    if (state.time != nullptr && !std::isfinite(*state.time)) {
        return fail(Status::NonFiniteState, "state.time is non-finite");
    }
    for (int32_t i = 0; i < model_.coord_count; ++i) {
        if (!std::isfinite(state.q[i])) return fail(Status::NonFiniteState, "non-finite value in state.q");
    }
    for (int32_t i = 0; i < model_.dof_count; ++i) {
        if (!std::isfinite(state.qd[i]) || !std::isfinite(state.target_pos[i]) ||
            !std::isfinite(state.target_vel[i]) || !std::isfinite(state.applied_tau[i])) {
            return fail(Status::NonFiniteState, "non-finite value in state DOF buffers");
        }
    }
    if (state.body_wrenches != nullptr) {
        for (int32_t i = 0; i < model_.body_count * 6; ++i) {
            if (!std::isfinite(state.body_wrenches[i])) {
                return fail(Status::NonFiniteState, "non-finite value in state.body_wrenches");
            }
        }
    }
    for (int32_t j = 0; j < model_.joint_count; ++j) {
        const auto type = static_cast<JointType>(model_.joint_type[static_cast<size_t>(j)]);
        int32_t q_off = -1;
        if (type == JointType::Ball) q_off = 0;
        else if (type == JointType::Free) q_off = 3;
        else if (type == JointType::Cable) q_off = model_.joint_is_inextensible_cable(j) ? 0 : 3;
        if (q_off < 0) continue;
        const int32_t qs = model_.joint_q_start[static_cast<size_t>(j)] + q_off;
        double n2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double v = static_cast<double>(state.q[qs + k]);
            n2 += v * v;
        }
        if (std::fabs(n2 - 1.0) > 1.0e-3) {
            return fail(Status::InvalidArgument, "non-unit quaternion in state.q");
        }
    }
    return Status::Ok;
}

// ── Stage Dispatch, Checkpointing & Full 14-Stage Differential Verification ─

void RefSolver::record_checkpoint(StageId id, const StateView& state) const {
    if (registry_ == nullptr || registry_->checkpoint_sink == nullptr) return;
    StageCheckpoint cp;
    cp.stage = id;
    cp.step = ws_.step_counter;
    cp.body_q = ws_.body_q;
    cp.body_com_world = ws_.body_com_world;
    cp.body_v = ws_.body_v;
    cp.tau = ws_.tau;
    cp.H = ws_.H;
    cp.L = ws_.L;
    cp.v_hat = ws_.v_hat;
    cp.v_out = ws_.v_out;
    if (state.q != nullptr && model_.coord_count > 0) {
        cp.q.assign(state.q, state.q + model_.coord_count);
    }
    if (state.qd != nullptr && model_.dof_count > 0) {
        cp.qd.assign(state.qd, state.qd + model_.dof_count);
    }
    std::lock_guard<std::mutex> lock(registry_->verifier_mutex);
    registry_->checkpoint_sink->push_back(std::move(cp));
}

Status RefSolver::run_stage(StageId id, StepContext& ctx, StageFn default_fn) {
    StageOps resolved{};
    if (registry_ != nullptr) {
        resolved = registry_->resolve_stage_ops(scene_descriptor());
    }
    StageFn override_fn = resolved.get(id);
    void* override_ctx = resolved.get_ctx(id);

    bool has_art_spec = false;
    if (override_fn == nullptr && registry_ != nullptr && registry_->verifier.enabled) {
        const uint64_t opt_hash = options_.compute_dynamics_options_hash();
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (ws_.art_active[ai] == 0) continue;
            const auto* ks = registry_->find_articulation_kernels(art, model_.art_morphology_hash[ai], opt_hash);
            if (ks == nullptr) continue;
            if ((id == StageId::ForwardKinematics && ks->fk != nullptr) ||
                (id == StageId::InverseDynamics && ks->inverse_dynamics != nullptr) ||
                (id == StageId::ComputeTau && ks->compute_tau != nullptr) ||
                (id == StageId::MassMatrix && ks->mass_matrix != nullptr) ||
                (id == StageId::Factorize && ks->factorize != nullptr) ||
                (id == StageId::Predictor && ks->cholesky_solve != nullptr)) {
                has_art_spec = true;
                break;
            }
        }
    }

    Status status = Status::Ok;
    if (registry_ != nullptr && registry_->verifier.enabled && (override_fn != nullptr || has_art_spec)) {
        // Differential shadow check: snapshot pre-stage workspace & rows, then run unspecialized reference.
        Workspace shadow_ws = ws_;
        RowStorage shadow_rows;
        const bool stage_touches_rows =
            (id == StageId::CollideAndReduce || id == StageId::BuildRows ||
             id == StageId::ComputeResponses || id == StageId::ComputeRhs ||
             id == StageId::SolveConstraints || id == StageId::SleepAndObservables);
        if (stage_touches_rows) shadow_rows = rows_;

        const bool stage_mutates_state =
            (id == StageId::Integrate || id == StageId::SleepAndObservables);
        double shadow_time = (ctx.state.time != nullptr) ? *ctx.state.time : 0.0;
        std::vector<float> shadow_q, shadow_qd;
        StateView shadow_state = ctx.state;
        if (stage_mutates_state) {
            if (ctx.state.q != nullptr && model_.coord_count > 0) {
                shadow_q.assign(ctx.state.q, ctx.state.q + model_.coord_count);
                shadow_state.q = shadow_q.data();
            }
            if (ctx.state.qd != nullptr && model_.dof_count > 0) {
                shadow_qd.assign(ctx.state.qd, ctx.state.qd + model_.dof_count);
                shadow_state.qd = shadow_qd.data();
            }
            shadow_state.time = &shadow_time;
        }

        StepContext shadow_ctx{
            model_, options_, capacity_, storage_, response_,
            shadow_state, shadow_ws, stage_touches_rows ? shadow_rows : rows_,
            ctx.dt, ctx.external_contacts, ctx.external_runs, ctx.world_filter_active
        };
        const Status ref_st = default_fn(shadow_ctx, nullptr);

        // Execute specialized path on the live workspace.
        status = (override_fn != nullptr)
            ? override_fn(ctx, override_ctx)
            : default_fn(ctx, static_cast<void*>(registry_));

        VerificationReport report;
        report.stage = id;
        report.articulation = -1;
        report.specialization_name = (override_fn != nullptr)
            ? std::string("stage_override:") + stage_name(id)
            : std::string("art_kernel:") + stage_name(id);
        report.passed = (ref_st == status);

        const double abs_tol = registry_->verifier.abs_tol;
        const double rel_tol = registry_->verifier.rel_tol;
        auto check_diff = [&](BufferDiff d) {
            if (!d.passed) report.passed = false;
            report.diffs.push_back(std::move(d));
        };

        switch (id) {
            case StageId::PrescaleVelocities:
                check_diff(diff_float_buffers("qd_work", shadow_ws.qd_work.data(), ws_.qd_work.data(),
                                              ws_.qd_work.size(), abs_tol, rel_tol));
                break;

            case StageId::ForwardKinematics:
                check_diff(diff_transforms("body_q", shadow_ws.body_q.data(), ws_.body_q.data(),
                                           ws_.body_q.size(), abs_tol, rel_tol));
                check_diff(diff_vec3s("body_com_world", shadow_ws.body_com_world.data(),
                                      ws_.body_com_world.data(), ws_.body_com_world.size(), abs_tol, rel_tol));
                check_diff(diff_vec3s("art_origin", shadow_ws.art_origin.data(),
                                      ws_.art_origin.data(), ws_.art_origin.size(), abs_tol, rel_tol));
                break;

            case StageId::InverseDynamics:
                check_diff(diff_spatials("body_v", shadow_ws.body_v.data(), ws_.body_v.data(),
                                         ws_.body_v.size(), abs_tol, rel_tol));
                check_diff(diff_spatials("body_bias", shadow_ws.body_bias.data(), ws_.body_bias.data(),
                                         ws_.body_bias.size(), abs_tol, rel_tol));
                check_diff(diff_spatials("body_a", shadow_ws.body_a.data(), ws_.body_a.data(),
                                         ws_.body_a.size(), abs_tol, rel_tol));
                break;

            case StageId::ComputeTau:
                check_diff(diff_float_buffers("tau", shadow_ws.tau.data(), ws_.tau.data(),
                                              ws_.tau.size(), abs_tol, rel_tol));
                check_diff(diff_float_buffers("drive_k", shadow_ws.drive_k.data(), ws_.drive_k.data(),
                                              ws_.drive_k.size(), abs_tol, rel_tol));
                break;

            case StageId::MassMatrix:
                check_diff(diff_float_buffers("H", shadow_ws.H.data(), ws_.H.data(),
                                              ws_.H.size(), abs_tol, rel_tol));
                break;

            case StageId::Factorize:
                check_diff(diff_float_buffers("L", shadow_ws.L.data(), ws_.L.data(),
                                              ws_.L.size(), abs_tol, rel_tol));
                check_diff(diff_float_buffers("factor_scale", shadow_ws.factor_scale.data(),
                                              ws_.factor_scale.data(), ws_.factor_scale.size(), abs_tol, rel_tol));
                break;

            case StageId::Predictor:
                check_diff(diff_float_buffers("v_hat", shadow_ws.v_hat.data(), ws_.v_hat.data(),
                                              ws_.v_hat.size(), abs_tol, rel_tol));
                break;

            case StageId::CollideAndReduce: {
                const size_t n_ref = shadow_ws.step_contacts.size();
                const size_t n_act = ws_.step_contacts.size();
                check_diff(diff_int_scalar("step_contacts.count",
                                           static_cast<int64_t>(n_ref), static_cast<int64_t>(n_act)));
                if (n_ref == n_act && n_ref > 0) {
                    std::vector<int32_t> e_world(n_ref), a_world(n_ref);
                    std::vector<int32_t> e_ba(n_ref), a_ba(n_ref), e_bb(n_ref), a_bb(n_ref);
                    std::vector<int32_t> e_sa(n_ref), a_sa(n_ref), e_sb(n_ref), a_sb(n_ref);
                    std::vector<uint32_t> e_feat(n_ref), a_feat(n_ref);
                    std::vector<int32_t> e_id(n_ref), a_id(n_ref);
                    std::vector<uint32_t> e_rga(n_ref), a_rga(n_ref), e_rgb(n_ref), a_rgb(n_ref);
                    std::vector<uint8_t> e_ext(n_ref), a_ext(n_ref);
                    std::vector<Vec3f> e_pa(n_ref), a_pa(n_ref), e_pb(n_ref), a_pb(n_ref), e_n(n_ref), a_n(n_ref);
                    std::vector<double> e_ggap(n_ref), a_ggap(n_ref);
                    std::vector<float> e_mu(n_ref), a_mu(n_ref), e_smu(n_ref), a_smu(n_ref);
                    std::vector<float> e_rest(n_ref), a_rest(n_ref);
                    std::vector<float> e_adh(n_ref), a_adh(n_ref), e_agap(n_ref), a_agap(n_ref);
                    std::vector<float> e_tor(n_ref), a_tor(n_ref);
                    std::vector<Vec2f> e_af(n_ref), a_af(n_ref);
                    std::vector<float> e_ke(n_ref), a_ke(n_ref), e_kd(n_ref), a_kd(n_ref);
                    std::vector<Vec3f> e_mao(n_ref), a_mao(n_ref), e_maa(n_ref), a_maa(n_ref);
                    std::vector<Vec3f> e_mbo(n_ref), a_mbo(n_ref), e_mba(n_ref), a_mba(n_ref);
                    for (size_t i = 0; i < n_ref; ++i) {
                        const ContactPoint& ec = shadow_ws.step_contacts[i];
                        const ContactPoint& ac = ws_.step_contacts[i];
                        e_world[i] = ec.world;                  a_world[i] = ac.world;
                        e_ba[i] = ec.body_a;                    a_ba[i] = ac.body_a;
                        e_bb[i] = ec.body_b;                    a_bb[i] = ac.body_b;
                        e_sa[i] = ec.shape_a;                   a_sa[i] = ac.shape_a;
                        e_sb[i] = ec.shape_b;                   a_sb[i] = ac.shape_b;
                        e_feat[i] = ec.feature;                 a_feat[i] = ac.feature;
                        e_id[i] = ec.identity;                  a_id[i] = ac.identity;
                        e_rga[i] = ec.reduction_group_a;        a_rga[i] = ac.reduction_group_a;
                        e_rgb[i] = ec.reduction_group_b;        a_rgb[i] = ac.reduction_group_b;
                        e_ext[i] = ec.external ? 1u : 0u;       a_ext[i] = ac.external ? 1u : 0u;
                        e_pa[i] = ec.point_a;                   a_pa[i] = ac.point_a;
                        e_pb[i] = ec.point_b;                   a_pb[i] = ac.point_b;
                        e_n[i] = ec.normal;                     a_n[i] = ac.normal;
                        e_ggap[i] = ec.grouping_gap;            a_ggap[i] = ac.grouping_gap;
                        e_mu[i] = ec.mu;                        a_mu[i] = ac.mu;
                        e_smu[i] = ec.static_mu;                a_smu[i] = ac.static_mu;
                        e_rest[i] = ec.restitution;             a_rest[i] = ac.restitution;
                        e_adh[i] = ec.adhesion;                 a_adh[i] = ac.adhesion;
                        e_agap[i] = ec.adhesive_gap;            a_agap[i] = ac.adhesive_gap;
                        e_tor[i] = ec.torsion_radius;           a_tor[i] = ac.torsion_radius;
                        e_af[i] = ec.angular_friction;          a_af[i] = ac.angular_friction;
                        e_ke[i] = ec.compliance_ke;             a_ke[i] = ac.compliance_ke;
                        e_kd[i] = ec.compliance_kd;             a_kd[i] = ac.compliance_kd;
                        e_mao[i] = ec.motion_a.origin;          a_mao[i] = ac.motion_a.origin;
                        e_maa[i] = ec.motion_a.angular;         a_maa[i] = ac.motion_a.angular;
                        e_mbo[i] = ec.motion_b.origin;          a_mbo[i] = ac.motion_b.origin;
                        e_mba[i] = ec.motion_b.angular;         a_mba[i] = ac.motion_b.angular;
                    }
                    check_diff(diff_int_buffers("step_contacts.world", e_world.data(), a_world.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.body_a", e_ba.data(), a_ba.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.body_b", e_bb.data(), a_bb.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.shape_a", e_sa.data(), a_sa.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.shape_b", e_sb.data(), a_sb.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.feature", e_feat.data(), a_feat.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.identity", e_id.data(), a_id.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.reduction_group_a", e_rga.data(), a_rga.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.reduction_group_b", e_rgb.data(), a_rgb.data(), n_ref));
                    check_diff(diff_int_buffers("step_contacts.external", e_ext.data(), a_ext.data(), n_ref));
                    check_diff(diff_vec3s("step_contacts.point_a", e_pa.data(), a_pa.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.point_b", e_pb.data(), a_pb.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.normal", e_n.data(), a_n.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_double_buffers("step_contacts.grouping_gap", e_ggap.data(), a_ggap.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.mu", e_mu.data(), a_mu.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.static_mu", e_smu.data(), a_smu.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.restitution", e_rest.data(), a_rest.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.adhesion", e_adh.data(), a_adh.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.adhesive_gap", e_agap.data(), a_agap.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.torsion_radius", e_tor.data(), a_tor.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec2s("step_contacts.angular_friction", e_af.data(), a_af.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.compliance_ke", e_ke.data(), a_ke.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_float_buffers("step_contacts.compliance_kd", e_kd.data(), a_kd.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.motion_a.origin", e_mao.data(), a_mao.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.motion_a.angular", e_maa.data(), a_maa.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.motion_b.origin", e_mbo.data(), a_mbo.data(), n_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("step_contacts.motion_b.angular", e_mba.data(), a_mba.data(), n_ref, abs_tol, rel_tol));
                }
                break;
            }

            case StageId::BuildRows: {
                const size_t nw_ref = shadow_rows.worlds.size();
                const size_t nw_act = rows_.worlds.size();
                check_diff(diff_int_scalar("rows.world_count",
                                           static_cast<int64_t>(nw_ref), static_cast<int64_t>(nw_act)));
                if (shadow_ws.constraint_overflow.size() == ws_.constraint_overflow.size() &&
                    !ws_.constraint_overflow.empty()) {
                    check_diff(diff_int_buffers("constraint_overflow",
                                                shadow_ws.constraint_overflow.data(),
                                                ws_.constraint_overflow.data(),
                                                ws_.constraint_overflow.size()));
                }
                const size_t nw = std::min(nw_ref, nw_act);
                for (size_t w = 0; w < nw; ++w) {
                    const std::string pfx = "rows[" + std::to_string(w) + "]";
                    const WorldRows& er = shadow_rows.worlds[w];
                    const WorldRows& ar = rows_.worlds[w];
                    check_diff(diff_int_scalar(pfx + ".count", er.count, ar.count));
                    check_diff(diff_int_scalar(pfx + ".limit_end", er.limit_end, ar.limit_end));
                    check_diff(diff_int_scalar(pfx + ".closure_end", er.closure_end, ar.closure_end));
                    check_diff(diff_int_scalar(pfx + ".contact_end", er.contact_end, ar.contact_end));
                    if (w < shadow_ws.row_capacity_usage.size() && w < ws_.row_capacity_usage.size()) {
                        const int32_t eu[3] = {
                            shadow_ws.row_capacity_usage[w].capacity,
                            shadow_ws.row_capacity_usage[w].demanded,
                            shadow_ws.row_capacity_usage[w].emitted
                        };
                        const int32_t au[3] = {
                            ws_.row_capacity_usage[w].capacity,
                            ws_.row_capacity_usage[w].demanded,
                            ws_.row_capacity_usage[w].emitted
                        };
                        check_diff(diff_int_buffers("row_capacity_usage[" + std::to_string(w) + "]", eu, au, 3u));
                    }
                    if (er.count == ar.count && er.count > 0) {
                        const size_t cnt = static_cast<size_t>(er.count);
                        const size_t j_len = cnt * static_cast<size_t>(std::min(er.stride, ar.stride));
                        check_diff(diff_int_buffers(pfx + ".type", er.type.data(), ar.type.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".parent", er.parent.data(), ar.parent.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".block_start", er.block_start.data(), ar.block_start.data(), cnt * 2u));
                        check_diff(diff_int_buffers(pfx + ".block_width", er.block_width.data(), ar.block_width.data(), cnt * 2u));
                        check_diff(diff_int_buffers(pfx + ".slot_body", er.slot_body.data(), ar.slot_body.data(), cnt * 2u));
                        check_diff(diff_int_buffers(pfx + ".row_identity", er.row_identity.data(), ar.row_identity.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".is_propagation", er.is_propagation.data(), ar.is_propagation.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".contact_flags", er.contact_flags.data(), ar.contact_flags.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".friction_load", er.friction_load.data(), ar.friction_load.data(), cnt * 2u));
                        check_diff(diff_int_buffers(pfx + ".torsion_start", er.torsion_start.data(), ar.torsion_start.data(), cnt));
                        check_diff(diff_int_buffers(pfx + ".torsion_end", er.torsion_end.data(), ar.torsion_end.data(), cnt));
                        check_diff(diff_float_buffers(pfx + ".J", er.J.data(), ar.J.data(), j_len, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".mu", er.mu.data(), ar.mu.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".phi", er.phi.data(), ar.phi.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".restitution", er.restitution.data(), ar.restitution.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".depenetration", er.depenetration.data(), ar.depenetration.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".target_velocity", er.target_velocity.data(), ar.target_velocity.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".adhesion_pull", er.adhesion_pull.data(), ar.adhesion_pull.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".compliance_gamma", er.compliance_gamma.data(), ar.compliance_gamma.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".compliance_bias", er.compliance_bias.data(), ar.compliance_bias.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".torsion_radius", er.torsion_radius.data(), ar.torsion_radius.data(), cnt, abs_tol, rel_tol));
                    }
                }
                break;
            }

            case StageId::ComputeResponses: {
                const size_t nw_ref = shadow_rows.worlds.size();
                const size_t nw_act = rows_.worlds.size();
                check_diff(diff_int_scalar("rows.world_count",
                                           static_cast<int64_t>(nw_ref), static_cast<int64_t>(nw_act)));
                const size_t nw = std::min(nw_ref, nw_act);
                for (size_t w = 0; w < nw; ++w) {
                    const std::string pfx = "rows[" + std::to_string(w) + "]";
                    const WorldRows& er = shadow_rows.worlds[w];
                    const WorldRows& ar = rows_.worlds[w];
                    check_diff(diff_int_scalar(pfx + ".count", er.count, ar.count));
                    if (er.count == ar.count) {
                        const size_t cnt = static_cast<size_t>(std::max(er.count, 0));
                        const size_t y_len = cnt * static_cast<size_t>(std::min(er.stride, ar.stride));
                        check_diff(diff_float_buffers(pfx + ".Y", er.Y.data(), ar.Y.data(), y_len, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".Y_split", er.Y_split.data(), ar.Y_split.data(), y_len, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".diag", er.diag.data(), ar.diag.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".diag_split", er.diag_split.data(), ar.diag_split.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_vec3s(pfx + ".cone_g0", er.cone_g0.data(), ar.cone_g0.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_vec3s(pfx + ".cone_g1", er.cone_g1.data(), ar.cone_g1.data(), cnt, abs_tol, rel_tol));
                    }
                }
                break;
            }

            case StageId::ComputeRhs: {
                const size_t nw_ref = shadow_rows.worlds.size();
                const size_t nw_act = rows_.worlds.size();
                check_diff(diff_int_scalar("rows.world_count",
                                           static_cast<int64_t>(nw_ref), static_cast<int64_t>(nw_act)));
                const size_t nw = std::min(nw_ref, nw_act);
                for (size_t w = 0; w < nw; ++w) {
                    const std::string pfx = "rows[" + std::to_string(w) + "]";
                    const WorldRows& er = shadow_rows.worlds[w];
                    const WorldRows& ar = rows_.worlds[w];
                    check_diff(diff_int_scalar(pfx + ".count", er.count, ar.count));
                    if (er.count == ar.count) {
                        const size_t cnt = static_cast<size_t>(std::max(er.count, 0));
                        check_diff(diff_float_buffers(pfx + ".rhs", er.rhs.data(), ar.rhs.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".rhs_unbiased", er.rhs_unbiased.data(), ar.rhs_unbiased.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".target_velocity", er.target_velocity.data(), ar.target_velocity.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".depenetration", er.depenetration.data(), ar.depenetration.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_float_buffers(pfx + ".compliance_bias", er.compliance_bias.data(), ar.compliance_bias.data(), cnt, abs_tol, rel_tol));
                        check_diff(diff_int_buffers(pfx + ".contact_flags", er.contact_flags.data(), ar.contact_flags.data(), cnt));
                    }
                }
                break;
            }

            case StageId::SolveConstraints: {
                check_diff(diff_float_buffers("v_out", shadow_ws.v_out.data(), ws_.v_out.data(),
                                              ws_.v_out.size(), abs_tol, rel_tol));
                check_diff(diff_float_buffers("v_snap", shadow_ws.v_snap.data(), ws_.v_snap.data(),
                                              ws_.v_snap.size(), abs_tol, rel_tol));
                if (shadow_ws.warm_lambda.size() == ws_.warm_lambda.size() && !ws_.warm_lambda.empty()) {
                    check_diff(diff_float_buffers("warm_lambda", shadow_ws.warm_lambda.data(), ws_.warm_lambda.data(),
                                                  ws_.warm_lambda.size(), abs_tol, rel_tol));
                }
                if (shadow_ws.closure_broken.size() == ws_.closure_broken.size() && !ws_.closure_broken.empty()) {
                    check_diff(diff_int_buffers("closure_broken", shadow_ws.closure_broken.data(), ws_.closure_broken.data(),
                                                ws_.closure_broken.size()));
                }
                const size_t nw_ref = shadow_rows.worlds.size();
                const size_t nw_act = rows_.worlds.size();
                check_diff(diff_int_scalar("rows.world_count",
                                           static_cast<int64_t>(nw_ref), static_cast<int64_t>(nw_act)));
                const size_t nw = std::min(nw_ref, nw_act);
                for (size_t w = 0; w < nw; ++w) {
                    const std::string pfx = "rows[" + std::to_string(w) + "]";
                    const WorldRows& er = shadow_rows.worlds[w];
                    const WorldRows& ar = rows_.worlds[w];
                    check_diff(diff_int_scalar(pfx + ".count", er.count, ar.count));
                    if (er.count == ar.count) {
                        const size_t cnt = static_cast<size_t>(std::max(er.count, 0));
                        check_diff(diff_float_buffers(pfx + ".lambda", er.lambda.data(), ar.lambda.data(), cnt, abs_tol, rel_tol));
                    }
                }
                break;
            }

            case StageId::Integrate:
                if (ctx.state.q != nullptr && !shadow_q.empty()) {
                    check_diff(diff_float_buffers("q", shadow_q.data(), ctx.state.q,
                                                  shadow_q.size(), abs_tol, rel_tol));
                }
                if (ctx.state.qd != nullptr && !shadow_qd.empty()) {
                    check_diff(diff_float_buffers("qd", shadow_qd.data(), ctx.state.qd,
                                                  shadow_qd.size(), abs_tol, rel_tol));
                }
                if (ctx.state.time != nullptr) {
                    check_diff(diff_double_scalar("time", shadow_time, *ctx.state.time, abs_tol, rel_tol));
                } else if (shadow_q.empty() && shadow_qd.empty()) {
                    check_diff(diff_float_buffers("q", nullptr, nullptr, 0u, abs_tol, rel_tol));
                }
                break;

            case StageId::SleepAndObservables: {
                const size_t ncf_ref = shadow_ws.last_contact_forces.size();
                const size_t ncf_act = ws_.last_contact_forces.size();
                check_diff(diff_int_scalar("last_contact_forces.count",
                                           static_cast<int64_t>(ncf_ref), static_cast<int64_t>(ncf_act)));
                if (ncf_ref == ncf_act && ncf_ref > 0) {
                    std::vector<int32_t> ew(ncf_ref), aw(ncf_ref), eba(ncf_ref), aba(ncf_ref), ebb(ncf_ref), abb(ncf_ref);
                    std::vector<Vec3f> ept(ncf_ref), apt(ncf_ref), en(ncf_ref), an(ncf_ref);
                    std::vector<Vec3f> ef(ncf_ref), af(ncf_ref), et(ncf_ref), at(ncf_ref);
                    for (size_t i = 0; i < ncf_ref; ++i) {
                        const ContactForce& ecf = shadow_ws.last_contact_forces[i];
                        const ContactForce& acf = ws_.last_contact_forces[i];
                        ew[i] = ecf.world;          aw[i] = acf.world;
                        eba[i] = ecf.body_a;        aba[i] = acf.body_a;
                        ebb[i] = ecf.body_b;        abb[i] = acf.body_b;
                        ept[i] = ecf.point;         apt[i] = acf.point;
                        en[i] = ecf.normal;         an[i] = acf.normal;
                        ef[i] = ecf.wrench.force;   af[i] = acf.wrench.force;
                        et[i] = ecf.wrench.torque;  at[i] = acf.wrench.torque;
                    }
                    check_diff(diff_int_buffers("last_contact_forces.world", ew.data(), aw.data(), ncf_ref));
                    check_diff(diff_int_buffers("last_contact_forces.body_a", eba.data(), aba.data(), ncf_ref));
                    check_diff(diff_int_buffers("last_contact_forces.body_b", ebb.data(), abb.data(), ncf_ref));
                    check_diff(diff_vec3s("last_contact_forces.point", ept.data(), apt.data(), ncf_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("last_contact_forces.normal", en.data(), an.data(), ncf_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("last_contact_forces.wrench.force", ef.data(), af.data(), ncf_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("last_contact_forces.wrench.torque", et.data(), at.data(), ncf_ref, abs_tol, rel_tol));
                }

                const size_t npf_ref = shadow_ws.last_body_parent_forces.size();
                const size_t npf_act = ws_.last_body_parent_forces.size();
                check_diff(diff_int_scalar("last_body_parent_forces.count",
                                           static_cast<int64_t>(npf_ref), static_cast<int64_t>(npf_act)));
                if (npf_ref == npf_act && npf_ref > 0) {
                    std::vector<Vec3f> ef(npf_ref), af(npf_ref), et(npf_ref), at(npf_ref);
                    for (size_t i = 0; i < npf_ref; ++i) {
                        ef[i] = shadow_ws.last_body_parent_forces[i].force;
                        af[i] = ws_.last_body_parent_forces[i].force;
                        et[i] = shadow_ws.last_body_parent_forces[i].torque;
                        at[i] = ws_.last_body_parent_forces[i].torque;
                    }
                    check_diff(diff_vec3s("last_body_parent_forces.force", ef.data(), af.data(), npf_ref, abs_tol, rel_tol));
                    check_diff(diff_vec3s("last_body_parent_forces.torque", et.data(), at.data(), npf_ref, abs_tol, rel_tol));
                }

                const size_t nsl_ref = shadow_ws.sleep_state.size();
                const size_t nsl_act = ws_.sleep_state.size();
                check_diff(diff_int_scalar("sleep_state.count",
                                           static_cast<int64_t>(nsl_ref), static_cast<int64_t>(nsl_act)));
                if (nsl_ref == nsl_act && nsl_ref > 0) {
                    std::vector<uint8_t> ea(nsl_ref), aa(nsl_ref);
                    for (size_t i = 0; i < nsl_ref; ++i) {
                        ea[i] = shadow_ws.sleep_state[i].asleep;
                        aa[i] = ws_.sleep_state[i].asleep;
                    }
                    check_diff(diff_int_buffers("sleep_state.asleep", ea.data(), aa.data(), nsl_ref));
                }
                break;
            }

            case StageId::Count:
                break;
        }

        // Defense-in-depth: a verification report with zero comparisons must never silently pass.
        if (report.diffs.empty()) {
            BufferDiff unverified;
            unverified.buffer_name = "unverified_stage";
            unverified.passed = false;
            report.diffs.push_back(std::move(unverified));
            report.passed = false;
        }

        const bool passed = report.passed;
        if (registry_->verifier.reports != nullptr) {
            std::lock_guard<std::mutex> lock(registry_->verifier_mutex);
            registry_->verifier.reports->push_back(std::move(report));
        }
        if (!passed && registry_->verifier.abort_on_failure) {
            return Status::InternalError;
        }
    } else if (override_fn != nullptr) {
        status = override_fn(ctx, override_ctx);
    } else {
        status = default_fn(ctx, static_cast<void*>(registry_));
    }

    if (status == Status::Ok) {
        record_checkpoint(id, ctx.state);
    }
    return status;
}

bool RefSolver::run_fused_articulations(
    StepContext& ctx, bool full_refresh, std::vector<uint8_t>& handled_arts, Status& out_status
) {
    out_status = Status::Ok;
    if (registry_ == nullptr || !full_refresh) return false;
    if (ctx.state.body_wrenches != nullptr || model_.has_dahl_hysteresis) return false;
    if ((options_.observables & kObserveBodyParentForce) != 0u) return false;

    const StageOps ops = registry_->resolve_stage_ops(scene_descriptor());
    if (ops.get(StageId::ForwardKinematics) != nullptr ||
        ops.get(StageId::InverseDynamics) != nullptr ||
        ops.get(StageId::ComputeTau) != nullptr ||
        ops.get(StageId::MassMatrix) != nullptr ||
        ops.get(StageId::Factorize) != nullptr ||
        ops.get(StageId::Predictor) != nullptr) {
        return false;
    }

    bool any_fused = false;
    handled_arts.assign(static_cast<size_t>(std::max(model_.articulation_count, 0)), 0u);
    const uint64_t opt_hash = options_.compute_dynamics_options_hash();
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        if (ws_.art_active[ai] == 0) continue;
        if (ai < ws_.carried_valid.size() && ws_.carried_valid[ai] != 0) continue;
        const auto* ks = registry_->find_articulation_kernels(art, model_.art_morphology_hash[ai], opt_hash);
        if (ks == nullptr || ks->fused_prepare == nullptr) continue;

        any_fused = true;
        handled_arts[ai] = 1u;

        if (registry_->verifier.enabled) {
            Workspace shadow_ws = ws_;
            stages::dispatch_fk_art(model_, ctx.state.q, art, shadow_ws, nullptr);
            stages::dispatch_inverse_dynamics_art(model_, ctx.state, ctx.dt, art, shadow_ws, nullptr);
            stages::dispatch_compute_tau_art(model_, options_, ctx.state, ctx.dt, art, shadow_ws, nullptr);
            stages::dispatch_mass_matrix_art(model_, art, shadow_ws, nullptr);
            stages::dispatch_factorize_art(model_, options_, art, shadow_ws, nullptr);
            predictor_art<float>(
                model_, art, shadow_ws.L_ptr(art), shadow_ws.body_q.data(),
                shadow_ws.qd_work.data(), shadow_ws.tau.data(), shadow_ws.v_hat.data(), ctx.dt);

            const int32_t nd = model_.art_dof_count[ai];
            const int32_t d0 = model_.art_dof_start[ai];
            for (int32_t d = 0; d < nd; ++d) {
                const size_t idx = static_cast<size_t>(d0 + d);
                shadow_ws.v_out[idx] = shadow_ws.v_hat[idx];
                shadow_ws.v_snap[idx] = shadow_ws.v_hat[idx];
            }

            ks->fused_prepare(model_, options_, ctx.state, ctx.dt, art, ws_, ks->user_ctx);

            VerificationReport report;
            report.stage = StageId::Predictor;
            report.articulation = art;
            report.specialization_name = "fused_prepare";
            report.passed = true;
            const double abs_tol = registry_->verifier.abs_tol;
            const double rel_tol = registry_->verifier.rel_tol;
            auto check = [&](BufferDiff d) {
                if (!d.passed) report.passed = false;
                report.diffs.push_back(std::move(d));
            };

            const int32_t j0 = model_.art_joint_start[ai];
            const int32_t j1 = model_.art_joint_start[ai + 1];
            const size_t nb = static_cast<size_t>(std::max(j1 - j0, 0));
            std::vector<Transformf> ref_q(nb), act_q(nb);
            std::vector<Vec3f> ref_com(nb), act_com(nb);
            for (int32_t j = j0; j < j1; ++j) {
                const size_t b = static_cast<size_t>(model_.joint_child[static_cast<size_t>(j)]);
                const size_t lj = static_cast<size_t>(j - j0);
                ref_q[lj] = shadow_ws.body_q[b];
                act_q[lj] = ws_.body_q[b];
                ref_com[lj] = shadow_ws.body_com_world[b];
                act_com[lj] = ws_.body_com_world[b];
            }
            check(diff_transforms("body_q", ref_q.data(), act_q.data(), nb, abs_tol, rel_tol));
            check(diff_vec3s("body_com_world", ref_com.data(), act_com.data(), nb, abs_tol, rel_tol));

            if (nd > 0) {
                const size_t nn = static_cast<size_t>(nd * nd);
                check(diff_float_buffers("H", shadow_ws.H_ptr(art), ws_.H_ptr(art), nn, abs_tol, rel_tol));
                check(diff_float_buffers("L", shadow_ws.L_ptr(art), ws_.L_ptr(art), nn, abs_tol, rel_tol));
                check(diff_float_buffers("tau", shadow_ws.tau.data() + d0, ws_.tau.data() + d0,
                                         static_cast<size_t>(nd), abs_tol, rel_tol));
                check(diff_float_buffers("v_hat", shadow_ws.v_hat.data() + d0, ws_.v_hat.data() + d0,
                                         static_cast<size_t>(nd), abs_tol, rel_tol));
                check(diff_float_buffers("v_out", shadow_ws.v_out.data() + d0, ws_.v_out.data() + d0,
                                         static_cast<size_t>(nd), abs_tol, rel_tol));
                check(diff_float_buffers("v_snap", shadow_ws.v_snap.data() + d0, ws_.v_snap.data() + d0,
                                         static_cast<size_t>(nd), abs_tol, rel_tol));
            }

            const bool passed = report.passed;
            if (registry_->verifier.reports != nullptr) {
                std::lock_guard<std::mutex> lock(registry_->verifier_mutex);
                registry_->verifier.reports->push_back(std::move(report));
            }
            if (!passed && registry_->verifier.abort_on_failure) {
                out_status = Status::InternalError;
                return true;
            }
        } else {
            ks->fused_prepare(model_, options_, ctx.state, ctx.dt, art, ws_, ks->user_ctx);
        }
    }
    return any_fused;
}

// ── Unified Step Pipeline ──────────────────────────────────────────────────

Status RefSolver::prepare_step(StateView& state, float dt) {
    if (init_status_ != Status::Ok) return init_status_;
    if (!std::isfinite(dt) || !(dt > 0.0f)) return Status::InvalidArgument;
    if (const Status st = validate_state_view(state, false, nullptr); st != Status::Ok) return st;

    ws_.last_timings = StageTimings{};
    step_start_ns_ = steady_now_ns();
    uint64_t stage_start = step_start_ns_;

    StepContext ctx{
        model_, options_, capacity_, storage_, response_,
        state, ws_, rows_, dt, nullptr, nullptr, false
    };

    if (const Status st = run_stage(StageId::PrescaleVelocities, ctx, &stages::prescale_velocities);
        st != Status::Ok) {
        return st;
    }

    const bool full_refresh = (ws_.mass_factor_dt != dt) ||
        (ws_.step_counter % std::max<int32_t>(options_.mass_matrix_interval, 1) == 0);
    bool any_pending = false;
    for (uint8_t p : ws_.pending_mass_world) {
        if (p != 0) { any_pending = true; break; }
    }

    std::vector<uint8_t> handled_arts;
    Status fused_status = Status::Ok;
    const bool any_fused = run_fused_articulations(ctx, full_refresh, handled_arts, fused_status);
    if (fused_status != Status::Ok) return fused_status;

    bool all_active_fused = any_fused;
    if (any_fused) {
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (ws_.art_active[ai] != 0 && handled_arts[ai] == 0) {
                all_active_fused = false;
                break;
            }
        }
    }

    if (all_active_fused) {
        // Zero inactive articulations & copy v_hat -> v_out/v_snap for active articulations.
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            const int32_t base = model_.art_dof_start[ai];
            const int32_t n = model_.art_dof_count[ai];
            if (ws_.art_active[ai] == 0) {
                for (int32_t d = 0; d < n; ++d) {
                    const size_t idx = static_cast<size_t>(base + d);
                    ws_.tau[idx] = 0.0f;
                    ws_.qd_work[idx] = 0.0f;
                    ws_.v_hat[idx] = 0.0f;
                    ws_.v_out[idx] = 0.0f;
                    ws_.v_snap[idx] = 0.0f;
                }
            } else {
                for (int32_t d = 0; d < n; ++d) {
                    const size_t idx = static_cast<size_t>(base + d);
                    ws_.v_out[idx] = ws_.v_hat[idx];
                    ws_.v_snap[idx] = ws_.v_hat[idx];
                }
            }
        }
        ws_.mass_factor_dt = dt;
        std::fill(ws_.pending_mass_world.begin(), ws_.pending_mass_world.end(), uint8_t{0});
        ws_.step_counter += 1;
        if (!model_.friction_load_arts.empty()) {
            stages::evaluate_joint_friction_loads(model_, state.q, ws_);
        }
        record_checkpoint(StageId::Predictor, state);
        const uint64_t now = steady_now_ns();
        ws_.last_timings.forward_inverse_dynamics = static_cast<double>(now - stage_start) * 1.0e-9;
        return Status::Ok;
    }

    if (any_fused) {
        // Hybrid case: some articulations used fused_prepare, remaining run standard per-art stages
        // (routed through differential verification when enabled on the registry).
        const uint64_t opt_hash = options_.compute_dynamics_options_hash();
        const bool verify = (registry_ != nullptr && registry_->verifier.enabled);
        const double abs_tol = verify ? registry_->verifier.abs_tol : 0.0;
        const double rel_tol = verify ? registry_->verifier.rel_tol : 0.0;

        auto finish_report = [&](VerificationReport&& report) -> Status {
            const bool passed = report.passed;
            if (registry_->verifier.reports != nullptr) {
                std::lock_guard<std::mutex> lock(registry_->verifier_mutex);
                registry_->verifier.reports->push_back(std::move(report));
            }
            if (!passed && registry_->verifier.abort_on_failure) {
                return Status::InternalError;
            }
            return Status::Ok;
        };

        auto run_predictor_for_art = [&](int32_t art, Workspace& target_ws,
                                         const SpecializationRegistry* reg,
                                         bool has_custom_chol) {
            const size_t ai = static_cast<size_t>(art);
            const int32_t base = model_.art_dof_start[ai];
            const int32_t n = model_.art_dof_count[ai];
            if (!has_custom_chol || reg == nullptr) {
                predictor_art<float>(
                    model_, art, target_ws.L_ptr(art), target_ws.body_q.data(),
                    target_ws.qd_work.data(), target_ws.tau.data(), target_ws.v_hat.data(), dt);
                return;
            }
            const bool is_kinematic = ai < model_.art_is_kinematic.size() &&
                                      model_.art_is_kinematic[ai] != 0;
            if (is_kinematic) {
                for (int32_t d = 0; d < n; ++d) {
                    target_ws.tau[static_cast<size_t>(base + d)] = 0.0f;
                }
            } else if (n > 0) {
                stages::dispatch_cholesky_solve_art(model_, art, target_ws.tau.data() + base, target_ws, reg);
            }
            for (int32_t d = 0; d < n; ++d) {
                const size_t idx = static_cast<size_t>(base + d);
                target_ws.v_hat[idx] = target_ws.qd_work[idx] + target_ws.tau[idx] * dt;
            }
            const int32_t j_start = model_.art_joint_start[ai];
            const int32_t j_end = model_.art_joint_start[ai + 1];
            for (int32_t j = j_start; j < j_end; ++j) {
                if (!model_.joint_is_prescribed(j)) continue;
                for (int32_t d = model_.joint_qd_start[static_cast<size_t>(j)];
                     d < model_.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    target_ws.v_hat[static_cast<size_t>(d)] = target_ws.qd_work[static_cast<size_t>(d)];
                }
            }
            if (!is_kinematic && model_.art_root_is_free[ai] != 0 && j_end == j_start + 1) {
                const int32_t body = model_.joint_child[static_cast<size_t>(j_start)];
                const Vec3f& principal = model_.body_inertia[static_cast<size_t>(body)];
                if (principal.x != principal.y || principal.y != principal.z) {
                    const int32_t d = model_.joint_qd_start[static_cast<size_t>(j_start)] + 3;
                    const Vec3f omega(target_ws.qd_work[static_cast<size_t>(d)],
                                      target_ws.qd_work[static_cast<size_t>(d + 1)],
                                      target_ws.qd_work[static_cast<size_t>(d + 2)]);
                    const Vec3f predicted(target_ws.v_hat[static_cast<size_t>(d)],
                                          target_ws.v_hat[static_cast<size_t>(d + 1)],
                                          target_ws.v_hat[static_cast<size_t>(d + 2)]);
                    if (omega.x != 0.0f || omega.y != 0.0f || omega.z != 0.0f ||
                        predicted.x != 0.0f || predicted.y != 0.0f || predicted.z != 0.0f) {
                        const float* factor = target_ws.L_ptr(art);
                        Mat3f angular;
                        angular.m[0][0] = factor[21];
                        angular.m[1][0] = factor[27];
                        angular.m[1][1] = factor[28];
                        angular.m[2][0] = factor[33];
                        angular.m[2][1] = factor[34];
                        angular.m[2][2] = factor[35];
                        const Quatf frame = model_.joint_xp[static_cast<size_t>(j_start)].rot.inverse() *
                                            target_ws.body_q[static_cast<size_t>(body)].rot;
                        const Mat3f basis = frame.to_mat3();
                        const Mat3f mass = basis.transpose() * (angular * angular.transpose()) * basis;
                        const Vec3f result = frame.act(gyroscopic_velocity<float>(
                            principal, mass, frame.act_inv(omega), frame.act_inv(predicted), dt));
                        target_ws.v_hat[static_cast<size_t>(d + 0)] = result.x;
                        target_ws.v_hat[static_cast<size_t>(d + 1)] = result.y;
                        target_ws.v_hat[static_cast<size_t>(d + 2)] = result.z;
                    }
                }
            }
        };

        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            const int32_t base = model_.art_dof_start[ai];
            const int32_t n = model_.art_dof_count[ai];
            if (handled_arts[ai] != 0) {
                for (int32_t d = 0; d < n; ++d) {
                    const size_t idx = static_cast<size_t>(base + d);
                    ws_.v_out[idx] = ws_.v_hat[idx];
                    ws_.v_snap[idx] = ws_.v_hat[idx];
                }
                continue;
            }
            if (ws_.art_active[ai] == 0) {
                for (int32_t d = 0; d < n; ++d) {
                    const size_t idx = static_cast<size_t>(base + d);
                    ws_.tau[idx] = 0.0f;
                    ws_.qd_work[idx] = 0.0f;
                    ws_.v_hat[idx] = 0.0f;
                    ws_.v_out[idx] = 0.0f;
                    ws_.v_snap[idx] = 0.0f;
                }
                continue;
            }

            const auto* ks = (registry_ != nullptr)
                ? registry_->find_articulation_kernels(art, model_.art_morphology_hash[ai], opt_hash)
                : nullptr;
            const int32_t j0 = model_.art_joint_start[ai];
            const int32_t j1 = model_.art_joint_start[ai + 1];
            const size_t nb = static_cast<size_t>(std::max(j1 - j0, 0));

            // ForwardKinematics
            if (verify && ks != nullptr && ks->fk != nullptr) {
                Workspace shadow_ws = ws_;
                stages::dispatch_fk_art(model_, state.q, art, shadow_ws, nullptr);
                stages::dispatch_fk_art(model_, state.q, art, ws_, registry_);
                VerificationReport report;
                report.stage = StageId::ForwardKinematics;
                report.articulation = art;
                report.specialization_name = "art_kernel:ForwardKinematics";
                report.passed = true;
                std::vector<Transformf> rq(nb), aq(nb);
                std::vector<Vec3f> rc(nb), ac(nb);
                for (int32_t j = j0; j < j1; ++j) {
                    const size_t b = static_cast<size_t>(model_.joint_child[static_cast<size_t>(j)]);
                    const size_t lj = static_cast<size_t>(j - j0);
                    rq[lj] = shadow_ws.body_q[b]; aq[lj] = ws_.body_q[b];
                    rc[lj] = shadow_ws.body_com_world[b]; ac[lj] = ws_.body_com_world[b];
                }
                auto check = [&](BufferDiff d) { if (!d.passed) report.passed = false; report.diffs.push_back(std::move(d)); };
                check(diff_transforms("body_q", rq.data(), aq.data(), nb, abs_tol, rel_tol));
                check(diff_vec3s("body_com_world", rc.data(), ac.data(), nb, abs_tol, rel_tol));
                check(diff_vec3s("art_origin", &shadow_ws.art_origin[ai], &ws_.art_origin[ai], 1u, abs_tol, rel_tol));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                stages::dispatch_fk_art(model_, state.q, art, ws_, registry_);
            }

            // InverseDynamics
            if (verify && ks != nullptr && ks->inverse_dynamics != nullptr) {
                Workspace shadow_ws = ws_;
                stages::dispatch_inverse_dynamics_art(model_, state, dt, art, shadow_ws, nullptr);
                stages::dispatch_inverse_dynamics_art(model_, state, dt, art, ws_, registry_);
                VerificationReport report;
                report.stage = StageId::InverseDynamics;
                report.articulation = art;
                report.specialization_name = "art_kernel:InverseDynamics";
                report.passed = true;
                std::vector<SpatialVecf> rv(nb), av(nb), rb(nb), ab(nb), ra(nb), aa(nb);
                for (int32_t j = j0; j < j1; ++j) {
                    const size_t b = static_cast<size_t>(model_.joint_child[static_cast<size_t>(j)]);
                    const size_t lj = static_cast<size_t>(j - j0);
                    rv[lj] = shadow_ws.body_v[b]; av[lj] = ws_.body_v[b];
                    rb[lj] = shadow_ws.body_bias[b]; ab[lj] = ws_.body_bias[b];
                    ra[lj] = shadow_ws.body_a[b]; aa[lj] = ws_.body_a[b];
                }
                auto check = [&](BufferDiff d) { if (!d.passed) report.passed = false; report.diffs.push_back(std::move(d)); };
                check(diff_spatials("body_v", rv.data(), av.data(), nb, abs_tol, rel_tol));
                check(diff_spatials("body_bias", rb.data(), ab.data(), nb, abs_tol, rel_tol));
                check(diff_spatials("body_a", ra.data(), aa.data(), nb, abs_tol, rel_tol));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                stages::dispatch_inverse_dynamics_art(model_, state, dt, art, ws_, registry_);
            }

            // ComputeTau
            if (verify && ks != nullptr && ks->compute_tau != nullptr) {
                Workspace shadow_ws = ws_;
                stages::dispatch_compute_tau_art(model_, options_, state, dt, art, shadow_ws, nullptr);
                stages::dispatch_compute_tau_art(model_, options_, state, dt, art, ws_, registry_);
                VerificationReport report;
                report.stage = StageId::ComputeTau;
                report.articulation = art;
                report.specialization_name = "art_kernel:ComputeTau";
                report.passed = true;
                auto check = [&](BufferDiff d) { if (!d.passed) report.passed = false; report.diffs.push_back(std::move(d)); };
                check(diff_float_buffers("tau", shadow_ws.tau.data() + base, ws_.tau.data() + base,
                                         static_cast<size_t>(n), abs_tol, rel_tol));
                check(diff_float_buffers("drive_k", shadow_ws.drive_k.data() + base, ws_.drive_k.data() + base,
                                         static_cast<size_t>(n), abs_tol, rel_tol));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                stages::dispatch_compute_tau_art(model_, options_, state, dt, art, ws_, registry_);
            }

            // MassMatrix
            if (verify && ks != nullptr && ks->mass_matrix != nullptr) {
                Workspace shadow_ws = ws_;
                stages::dispatch_mass_matrix_art(model_, art, shadow_ws, nullptr);
                stages::dispatch_mass_matrix_art(model_, art, ws_, registry_);
                VerificationReport report;
                report.stage = StageId::MassMatrix;
                report.articulation = art;
                report.specialization_name = "art_kernel:MassMatrix";
                report.passed = true;
                const size_t nn = static_cast<size_t>(n * n);
                auto d = diff_float_buffers("H", shadow_ws.H_ptr(art), ws_.H_ptr(art), nn, abs_tol, rel_tol);
                if (!d.passed) report.passed = false;
                report.diffs.push_back(std::move(d));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                stages::dispatch_mass_matrix_art(model_, art, ws_, registry_);
            }

            // Factorize
            if (verify && ks != nullptr && ks->factorize != nullptr) {
                Workspace shadow_ws = ws_;
                stages::dispatch_factorize_art(model_, options_, art, shadow_ws, nullptr);
                stages::dispatch_factorize_art(model_, options_, art, ws_, registry_);
                VerificationReport report;
                report.stage = StageId::Factorize;
                report.articulation = art;
                report.specialization_name = "art_kernel:Factorize";
                report.passed = true;
                const size_t nn = static_cast<size_t>(n * n);
                auto check = [&](BufferDiff d) { if (!d.passed) report.passed = false; report.diffs.push_back(std::move(d)); };
                check(diff_float_buffers("L", shadow_ws.L_ptr(art), ws_.L_ptr(art), nn, abs_tol, rel_tol));
                check(diff_float_buffers("factor_scale", shadow_ws.factor_scale.data() + base,
                                         ws_.factor_scale.data() + base, static_cast<size_t>(n), abs_tol, rel_tol));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                stages::dispatch_factorize_art(model_, options_, art, ws_, registry_);
            }

            // Predictor
            const bool has_custom_chol = (ks != nullptr && ks->cholesky_solve != nullptr);
            if (verify && has_custom_chol) {
                Workspace shadow_ws = ws_;
                run_predictor_for_art(art, shadow_ws, nullptr, false);
                run_predictor_for_art(art, ws_, registry_, true);
                VerificationReport report;
                report.stage = StageId::Predictor;
                report.articulation = art;
                report.specialization_name = "art_kernel:Predictor";
                report.passed = true;
                auto d = diff_float_buffers("v_hat", shadow_ws.v_hat.data() + base, ws_.v_hat.data() + base,
                                            static_cast<size_t>(n), abs_tol, rel_tol);
                if (!d.passed) report.passed = false;
                report.diffs.push_back(std::move(d));
                if (const Status st = finish_report(std::move(report)); st != Status::Ok) return st;
            } else {
                run_predictor_for_art(art, ws_, registry_, has_custom_chol);
            }

            for (int32_t d = 0; d < n; ++d) {
                const size_t idx = static_cast<size_t>(base + d);
                ws_.v_out[idx] = ws_.v_hat[idx];
                ws_.v_snap[idx] = ws_.v_hat[idx];
            }
        }
        ws_.mass_factor_dt = dt;
        std::fill(ws_.pending_mass_world.begin(), ws_.pending_mass_world.end(), uint8_t{0});
        ws_.step_counter += 1;
        if (!model_.friction_load_arts.empty()) {
            stages::evaluate_joint_friction_loads(model_, state.q, ws_);
        }
        record_checkpoint(StageId::Predictor, state);
        const uint64_t now = steady_now_ns();
        ws_.last_timings.forward_inverse_dynamics = static_cast<double>(now - stage_start) * 1.0e-9;
        return Status::Ok;
    }

    // Standard staged path (Stages 1..6).
    if (const Status st = run_stage(StageId::ForwardKinematics, ctx, &stages::forward_kinematics);
        st != Status::Ok) return st;
    if (const Status st = run_stage(StageId::InverseDynamics, ctx, &stages::inverse_dynamics);
        st != Status::Ok) return st;
    if (const Status st = run_stage(StageId::ComputeTau, ctx, &stages::compute_tau);
        st != Status::Ok) return st;

    uint64_t now = steady_now_ns();
    ws_.last_timings.forward_inverse_dynamics = static_cast<double>(now - stage_start) * 1.0e-9;

    if (full_refresh || any_pending) {
        ctx.world_filter_active = !full_refresh;
        stage_start = now;
        if (const Status st = run_stage(StageId::MassMatrix, ctx, &stages::mass_matrix);
            st != Status::Ok) return st;
        now = steady_now_ns();
        ws_.last_timings.mass_matrix = static_cast<double>(now - stage_start) * 1.0e-9;

        stage_start = now;
        if (const Status st = run_stage(StageId::Factorize, ctx, &stages::factorize);
            st != Status::Ok) return st;
        ctx.world_filter_active = false;
        ws_.mass_factor_dt = dt;
        std::fill(ws_.pending_mass_world.begin(), ws_.pending_mass_world.end(), uint8_t{0});
        now = steady_now_ns();
        ws_.last_timings.factorization = static_cast<double>(now - stage_start) * 1.0e-9;
    }

    ws_.step_counter += 1;
    stage_start = now;
    if (const Status st = run_stage(StageId::Predictor, ctx, &stages::predictor);
        st != Status::Ok) return st;
    now = steady_now_ns();
    ws_.last_timings.forward_inverse_dynamics += static_cast<double>(now - stage_start) * 1.0e-9;
    return Status::Ok;
}

Status RefSolver::step_impl(
    StateView& state, const ContactStreamView* external_contacts,
    float dt, bool checked, std::string* err
) {
    if (init_status_ != Status::Ok) {
        if (err != nullptr) *err = init_error_;
        return init_status_;
    }
    if (external_contacts == nullptr && !model_.kinematic_rotations.empty()) {
        if (err != nullptr) *err = "prescribed rotation requires an external contact stream";
        return Status::Unsupported;
    }
    if (options_.nesterov_momentum && !supports_nesterov_) {
        if (err != nullptr) *err = "nesterov_momentum must be enabled at solver construction";
        return Status::Unsupported;
    }
    if (const Status st = validate_configuration(err); st != Status::Ok) {
        return st;
    }
    if (!std::isfinite(dt) || !(dt > 0.0f)) {
        if (err != nullptr) *err = "timestep must be finite and positive";
        return Status::InvalidArgument;
    }
    if (const Status st = validate_state_view(state, checked, err); st != Status::Ok) {
        return st;
    }

    // Transactional external-contact validation BEFORE prepare_step or any state mutation.
    std::vector<ExternalContactRun> runs;
    uint64_t val_ns = 0;
    std::fill(ws_.external_pair_overflow.begin(), ws_.external_pair_overflow.end(), uint8_t{0});
    if (external_contacts != nullptr) {
        const uint64_t val_t0 = steady_now_ns();
        if (const Status st = validate_external_contact_runs(
                model_, capacity_, ws_, *external_contacts, runs, err, checked, &ws_.external_pair_overflow);
            st != Status::Ok) {
            return st;
        }
        val_ns = steady_now_ns() - val_t0;
    }

    if (const Status st = prepare_step(state, dt); st != Status::Ok) {
        return st;
    }

    StepContext ctx{
        model_, options_, capacity_, storage_, response_,
        state, ws_, rows_, dt, external_contacts,
        external_contacts != nullptr ? &runs : nullptr, false
    };

    uint64_t t0 = steady_now_ns();
    if (const Status st = run_stage(StageId::CollideAndReduce, ctx, &stages::collide_and_reduce);
        st != Status::Ok) return st;
    uint64_t t1 = steady_now_ns();
    ws_.last_timings.contact_production = static_cast<double>((t1 - t0) + val_ns) * 1.0e-9;

    // Update sleep islands after contact production and before row assembly so waking
    // collisions emit contact rows on the same step and sleeping islands skip rows cleanly
    // (exact mirror of Solver.metal::steel_update_sleep + steel_integrate).
    if (options_.sleep_enabled) {
        update_sleep_islands(model_, options_, state, dt, ws_, rows_);
    }

    t0 = t1;
    if (const Status st = run_stage(StageId::BuildRows, ctx, &stages::build_rows);
        st != Status::Ok) return st;
    t1 = steady_now_ns();
    ws_.last_timings.contact_row_assembly = static_cast<double>(t1 - t0) * 1.0e-9;

    if (checked) {
        for (const auto& u : ws_.row_capacity_usage) {
            if (u.overflowed()) {
                if (err != nullptr) *err = "row capacity exceeded";
                return Status::CapacityExceeded;
            }
        }
    }

    t0 = t1;
    if (const Status st = run_stage(StageId::ComputeResponses, ctx, &stages::compute_responses);
        st != Status::Ok) return st;
    if (const Status st = run_stage(StageId::ComputeRhs, ctx, &stages::compute_rhs);
        st != Status::Ok) return st;
    t1 = steady_now_ns();
    ws_.last_timings.response_solve = static_cast<double>(t1 - t0) * 1.0e-9;

    t0 = t1;
    if (const Status st = run_stage(StageId::SolveConstraints, ctx, &stages::solve_constraints);
        st != Status::Ok) return st;
    t1 = steady_now_ns();
    if (ws_.last_timings.position_pgs == 0.0 && ws_.last_timings.velocity_pgs == 0.0) {
        ws_.last_timings.position_pgs = static_cast<double>(t1 - t0) * 1.0e-9;
    }

    // Freeze sleeping non-kinematic articulations across integration (bit-exact q, zero qd).
    std::vector<float> asleep_saved_q;
    if (options_.sleep_enabled && state.q != nullptr && model_.coord_count > 0) {
        bool any_asleep = false;
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (!ws_.art_is_asleep(art)) continue;
            if (ai < model_.art_is_kinematic.size() && model_.art_is_kinematic[ai] != 0) continue;
            any_asleep = true;
            const int32_t d0 = model_.art_dof_start[ai];
            const int32_t d1 = d0 + model_.art_dof_count[ai];
            for (int32_t d = d0; d < d1; ++d) {
                ws_.v_snap[static_cast<size_t>(d)] = 0.0f;
                ws_.v_out[static_cast<size_t>(d)] = 0.0f;
            }
        }
        if (any_asleep) {
            asleep_saved_q.assign(state.q, state.q + model_.coord_count);
        }
    }

    t0 = t1;
    if (const Status st = run_stage(StageId::Integrate, ctx, &stages::integrate);
        st != Status::Ok) return st;
    t1 = steady_now_ns();
    ws_.last_timings.integration = static_cast<double>(t1 - t0) * 1.0e-9;

    if (!asleep_saved_q.empty()) {
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (!ws_.art_is_asleep(art)) continue;
            if (ai < model_.art_is_kinematic.size() && model_.art_is_kinematic[ai] != 0) continue;
            const int32_t j0 = model_.art_joint_start[ai];
            const int32_t j1 = model_.art_joint_start[ai + 1];
            const int32_t q0 = model_.joint_q_start[static_cast<size_t>(j0)];
            const int32_t q1 = model_.joint_q_start[static_cast<size_t>(j1)];
            for (int32_t c = q0; c < q1; ++c) {
                state.q[c] = asleep_saved_q[static_cast<size_t>(c)];
            }
            const int32_t d0 = model_.art_dof_start[ai];
            const int32_t d1 = d0 + model_.art_dof_count[ai];
            for (int32_t d = d0; d < d1; ++d) {
                state.qd[d] = 0.0f;
            }
        }
    }

    if (const Status st = run_stage(StageId::SleepAndObservables, ctx, &observables_stage_default);
        st != Status::Ok) return st;

    const uint64_t end_ns = steady_now_ns();
    ws_.last_timings.total = static_cast<double>(end_ns - step_start_ns_) * 1.0e-9;

    if (checked) {
        for (int32_t i = 0; i < model_.coord_count; ++i) {
            if (!std::isfinite(state.q[i])) {
                ws_.last_step_non_finite = true;
                if (err != nullptr) *err = "non-finite state.q after integration";
                return Status::NonFiniteState;
            }
        }
        for (int32_t i = 0; i < model_.dof_count; ++i) {
            if (!std::isfinite(state.qd[i])) {
                ws_.last_step_non_finite = true;
                if (err != nullptr) *err = "non-finite state.qd after integration";
                return Status::NonFiniteState;
            }
        }
    }
    ws_.last_step_non_finite = false;
    return Status::Ok;
}

Status RefSolver::step(StateView& state, float dt, bool checked, std::string* err) {
    return step_impl(state, nullptr, dt, checked, err);
}

Status RefSolver::step_with_contacts(
    StateView& state, const ContactStreamView& contacts,
    float dt, std::string* err, bool checked
) {
    return step_impl(state, &contacts, dt, checked, err);
}

// ── Stage-by-Stage Public Entry Points ─────────────────────────────────────

void RefSolver::forward_kinematics(const float* q) {
    if (q == nullptr && model_.coord_count > 0) return;
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        if (ws_.art_active[static_cast<size_t>(art)] == 0) continue;
        stages::dispatch_fk_art(model_, q, art, ws_, registry_);
    }
}

void RefSolver::update_body_motion(const StateView& state) {
    if (state.coord_count != model_.coord_count || state.dof_count != model_.dof_count ||
        (model_.coord_count > 0 && state.q == nullptr) ||
        (model_.dof_count > 0 && state.qd == nullptr)) {
        return;
    }
    if (state.qd != nullptr) {
        for (int32_t d = 0; d < model_.dof_count; ++d) {
            ws_.qd_work[static_cast<size_t>(d)] = state.qd[d];
        }
    }
    forward_kinematics(state.q);
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        if (ws_.art_active[static_cast<size_t>(art)] == 0) continue;
        motion_sweep_art<float>(
            model_, art, state.q, ws_.qd_work.data(),
            ws_.body_q.data(), ws_.body_com_world.data(), ws_.art_origin[static_cast<size_t>(art)],
            ws_.joint_s.data(), ws_.body_v.data(), ws_.body_a.data());
    }
}

void RefSolver::inverse_dynamics(const StateView& state, float dt) {
    StateView s = state;
    StepContext ctx{model_, options_, capacity_, storage_, response_, s, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::InverseDynamics, ctx, &stages::inverse_dynamics);
}

void RefSolver::compute_tau(const StateView& state, float dt) {
    StateView s = state;
    StepContext ctx{model_, options_, capacity_, storage_, response_, s, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::ComputeTau, ctx, &stages::compute_tau);
}

void RefSolver::mass_matrix(const std::vector<uint8_t>* world_mask) {
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        if (ws_.art_active[ai] == 0) continue;
        if (world_mask != nullptr) {
            const size_t w = static_cast<size_t>(model_.art_world[ai]);
            if (w >= world_mask->size() || (*world_mask)[w] == 0) continue;
        }
        stages::dispatch_mass_matrix_art(model_, art, ws_, registry_);
    }
}

void RefSolver::factorize(const std::vector<uint8_t>* world_mask) {
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        if (ws_.art_active[ai] == 0) continue;
        if (world_mask != nullptr) {
            const size_t w = static_cast<size_t>(model_.art_world[ai]);
            if (w >= world_mask->size() || (*world_mask)[w] == 0) continue;
        }
        stages::dispatch_factorize_art(model_, options_, art, ws_, registry_);
    }
}

void RefSolver::solve_in_place(int32_t art, float* x_at_base) const {
    if (art < 0 || art >= model_.articulation_count || x_at_base == nullptr) return;
    stages::dispatch_cholesky_solve_art(model_, art, x_at_base, ws_, registry_);
}

void RefSolver::predictor(const StateView& state, float dt) {
    StateView s = state;
    StepContext ctx{model_, options_, capacity_, storage_, response_, s, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::Predictor, ctx, &stages::predictor);
}

void RefSolver::collide(float dt) {
    ws_.step_contacts = collide_builtin(model_, options_, dt, ws_);
    reduce_contacts(model_, options_, ws_.step_contacts, &ws_);
}

Status RefSolver::import_contacts(const ContactStreamView& contacts, std::string* err) {
    std::vector<ExternalContactRun> runs;
    if (const Status st = validate_external_contact_runs(model_, capacity_, ws_, contacts, runs, err);
        st != Status::Ok) {
        return st;
    }
    ws_.step_contacts = import_external_contacts(model_, options_, contacts, runs, ws_);
    reduce_contacts(model_, options_, ws_.step_contacts, &ws_);
    return Status::Ok;
}

void RefSolver::build_rows(const StateView& state, float dt) {
    StateView s = state;
    StepContext ctx{model_, options_, capacity_, storage_, response_, s, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::BuildRows, ctx, &stages::build_rows);
}

void RefSolver::compute_responses(float dt) {
    StateView dummy{};
    StepContext ctx{model_, options_, capacity_, storage_, response_, dummy, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::ComputeResponses, ctx, &stages::compute_responses);
}

void RefSolver::compute_rhs(float dt) {
    StateView dummy{};
    StepContext ctx{model_, options_, capacity_, storage_, response_, dummy, ws_, rows_, dt, nullptr, nullptr, false};
    (void)run_stage(StageId::ComputeRhs, ctx, &stages::compute_rhs);
}

void RefSolver::gs_solve(
    int32_t world, int32_t iterations, int32_t closure_iters_per_iter,
    bool unbiased, bool reset_lambda, float dt
) {
    if (world < 0 || world >= model_.world_count) return;
    gs_solve_world(
        model_, options_, response_, world, iterations, closure_iters_per_iter,
        unbiased, reset_lambda, dt, ws_, rows_, supports_nesterov_);
}

void RefSolver::integrate(StateView& state, const float* pos_vel, const float* final_vel, float dt) {
    integrate_state(model_, options_, state, pos_vel, final_vel, dt, ws_);
}

}  // namespace steel_ref
