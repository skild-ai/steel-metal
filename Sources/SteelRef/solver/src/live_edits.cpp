// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/closure_direct.hpp"
#include "steel_ref/math/sym3.hpp"
#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

namespace steel_ref {

namespace {

using detail::art_of_body;
using detail::is_quat_unit;
using detail::is_vec3_nonzero;
using detail::joint_of_body;
using detail::pair_world;
using detail::world_body_range;
using detail::world_closure_range;

inline float drive_effort_bound(float value, bool augmented) noexcept {
    if (value > 0.0f && std::isfinite(value)) return value;
    return augmented ? std::numeric_limits<float>::infinity()
                     : std::numeric_limits<float>::max();
}

// ── Authored frame helpers (exact mirror of SteelAuthoredBodyFrames) ───────

inline Transformd to_transform_d(const Transformf& t) noexcept {
    return Transformd(
        Vec3d(static_cast<double>(t.pos.x), static_cast<double>(t.pos.y), static_cast<double>(t.pos.z)),
        Quatd(static_cast<double>(t.rot.x), static_cast<double>(t.rot.y),
              static_cast<double>(t.rot.z), static_cast<double>(t.rot.w)));
}

inline Transformf to_transform_f(const Transformd& t) noexcept {
    return Transformf(
        Vec3f(static_cast<float>(t.pos.x), static_cast<float>(t.pos.y), static_cast<float>(t.pos.z)),
        Quatf(static_cast<float>(t.rot.x), static_cast<float>(t.rot.y),
              static_cast<float>(t.rot.z), static_cast<float>(t.rot.w)).normalized());
}

inline Quatd to_quat_d(const Quatf& q) noexcept {
    return Quatd(static_cast<double>(q.x), static_cast<double>(q.y),
                 static_cast<double>(q.z), static_cast<double>(q.w)).normalized();
}

inline bool quat_exact_eq(const Quatf& a, const Quatf& b) noexcept {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

inline AuthoredBodyFrames rebase_authored_frames(const AuthoredBodyFrames& src, const Quatf& new_frame) {
    const Quatd q = to_quat_d(new_frame) * to_quat_d(src.frame).inverse();
    auto rotate_pose = [&](const Transformd& x) -> Transformd {
        return Transformd(q.act(x.pos), (q * x.rot).normalized());
    };
    AuthoredBodyFrames dst;
    dst.child = rotate_pose(src.child);
    dst.com = q.act(src.com);
    for (const auto& kv : src.parents) {
        dst.parents[kv.first] = rotate_pose(kv.second);
    }
    dst.frame = new_frame;
    return dst;
}

inline Transformd compiled_to_authored_pose(const Quatd& q_bp, bool is_ident, const Transformf& x) noexcept {
    const Transformd p = to_transform_d(x);
    return is_ident ? p : Transformd(q_bp.act(p.pos), (q_bp * p.rot).normalized());
}

inline Vec3d compiled_to_authored_point(const Quatd& q_bp, bool is_ident, const Vec3f& pt) noexcept {
    const Vec3d p(static_cast<double>(pt.x), static_cast<double>(pt.y), static_cast<double>(pt.z));
    return is_ident ? p : q_bp.act(p);
}

inline Vec3f authored_to_principal_point(const Quatd& q_bp, const Vec3d& pt) noexcept {
    const Vec3d v = q_bp.inverse().act(pt);
    return Vec3f(static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z));
}

inline Transformf authored_to_principal_pose(const Quatd& q_bp, const Transformd& x) noexcept {
    const Quatd inv = q_bp.inverse();
    return to_transform_f(Transformd(inv.act(x.pos), (inv * x.rot).normalized()));
}

inline bool edited_source_affects(
    int32_t source, int32_t shape_a, int32_t shape_b, const std::vector<int32_t>& sources
) noexcept {
    if (source < 0) return true;
    auto authored = [&](int32_t s) noexcept -> int32_t {
        if (s >= 0 && static_cast<size_t>(s) < sources.size()) return sources[static_cast<size_t>(s)];
        return s;
    };
    return authored(shape_a) == source || authored(shape_b) == source;
}

}  // namespace

Status RefSolver::set_options(const Options& opt) {
    if (const Status st = validate_options(opt, nullptr); st != Status::Ok) {
        return st;
    }
    const float prev_ang_damping = options_.angular_damping;
    const float prev_rel_load = options_.mass_matrix_relative_load;
    const bool prev_closure_warm = options_.closure_warmstart;
    const bool prev_contact_warm = options_.contact_warmstart;
    const bool prev_direct = options_.closure_direct_solve;
    const bool prev_sleep = options_.sleep_enabled;
    options_ = opt;

    if (prev_sleep && !options_.sleep_enabled) {
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            auto& st = ws_.sleep_state[static_cast<size_t>(art)];
            st.quiet_steps = 0;
            st.hold_steps = 0;
            st.asleep = 0;
            st.has_quiet_pose = 0;
            st.island_root = art;
            st.quiet_poses.clear();
        }
    }

    if (options_.angular_damping != prev_ang_damping ||
        options_.mass_matrix_relative_load != prev_rel_load) {
        invalidate_mass_matrix();
    }
    if (options_.closure_warmstart != prev_closure_warm) {
        const size_t base = static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                            static_cast<size_t>(WarmLayout::kRowsPerPair);
        for (size_t i = base; i < ws_.warm_lambda.size(); ++i) {
            ws_.warm_lambda[i] = 0.0f;
        }
    }
    if (options_.contact_warmstart != prev_contact_warm) {
        ws_.warm_contact_normals.assign(
            options_.contact_warmstart
                ? static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                      static_cast<size_t>(WarmLayout::kContactsPerPair)
                : 0u,
            Vec3f::zero());
    }
    if (options_.closure_direct_solve != prev_direct ||
        (options_.closure_direct_solve && !model_.closure_body_a.empty() && !ws_.closure_direct_plan)) {
        if (options_.closure_direct_solve && !model_.closure_body_a.empty()) {
            ws_.closure_direct_plan = build_closure_direct_model_plan(model_);
        } else {
            ws_.closure_direct_plan.reset();
        }
    }
    if ((options_.observables & kObserveBodyParentForce) != 0u &&
        ws_.last_body_parent_forces.size() != static_cast<size_t>(std::max(model_.body_count, 0))) {
        ws_.last_body_parent_forces.assign(static_cast<size_t>(std::max(model_.body_count, 0)), SpatialForce{});
    }
    return Status::Ok;
}

int32_t RefSolver::broken_closure_count() const noexcept {
    int32_t n = 0;
    for (uint8_t b : ws_.closure_broken) {
        if (b != 0) ++n;
    }
    return n;
}

Status RefSolver::check_constraint_capacity() const noexcept {
    for (uint8_t flag : ws_.constraint_overflow) {
        if (flag != 0) return Status::CapacityExceeded;
    }
    return Status::Ok;
}

void RefSolver::invalidate_mass_matrix() {
    ws_.mass_factor_dt = -1.0f;
    std::fill(ws_.pending_mass_world.begin(), ws_.pending_mass_world.end(), uint8_t{0});
}

void RefSolver::invalidate_mass_matrix_worlds(const std::vector<int32_t>& worlds) {
    if (ws_.mass_factor_dt < 0.0f || worlds.empty()) return;
    for (int32_t w : worlds) {
        if (w >= 0 && static_cast<size_t>(w) < ws_.pending_mass_world.size()) {
            ws_.pending_mass_world[static_cast<size_t>(w)] = 1u;
        }
    }
    bool all = !ws_.pending_mass_world.empty();
    for (uint8_t p : ws_.pending_mass_world) {
        if (p == 0) { all = false; break; }
    }
    if (all) invalidate_mass_matrix();
}

void RefSolver::reset_history() {
    std::fill(ws_.constraint_overflow.begin(), ws_.constraint_overflow.end(), uint8_t{0});
    invalidate_mass_matrix();
    for (auto& fs : ws_.native_feature_slots) fs.reset();
    std::fill(ws_.warm_lambda.begin(), ws_.warm_lambda.end(), 0.0f);
    std::fill(ws_.warm_contact_normals.begin(), ws_.warm_contact_normals.end(), Vec3f::zero());
    ws_.previous_warm_dt = -1.0f;
    for (size_t c = 0; c < ws_.closure_broken.size(); ++c) {
        ws_.closure_broken[c] = (c < model_.closure_starts_released.size() && model_.closure_starts_released[c] != 0)
            ? 1u : 0u;
    }
    std::fill(ws_.closure_row_scale.begin(), ws_.closure_row_scale.end(), 1.0f);
    std::fill(ws_.dahl_joint_init.begin(), ws_.dahl_joint_init.end(), uint8_t{0});
    std::fill(ws_.dahl_joint_strain.begin(), ws_.dahl_joint_strain.end(), Vec3f::zero());
    std::fill(ws_.dahl_joint_stress.begin(), ws_.dahl_joint_stress.end(), Vec3f::zero());
    std::fill(ws_.dahl_closure_init.begin(), ws_.dahl_closure_init.end(), uint8_t{0});
    std::fill(ws_.dahl_closure_strain.begin(), ws_.dahl_closure_strain.end(), Vec3f::zero());
    std::fill(ws_.dahl_closure_stress.begin(), ws_.dahl_closure_stress.end(), Vec3f::zero());
    std::fill(ws_.carried_valid.begin(), ws_.carried_valid.end(), uint8_t{0});
    for (size_t w = 0; w < rows_.worlds.size(); ++w) {
        std::fill(rows_.worlds[w].lambda.begin(), rows_.worlds[w].lambda.end(), 0.0f);
        if (w < ws_.position_lambda_snapshot.size()) {
            std::fill(ws_.position_lambda_snapshot[w].begin(), ws_.position_lambda_snapshot[w].end(), 0.0f);
        }
    }
    ws_.friction_patch_history.clear();
    ws_.external_pair_identity.clear();
    std::fill(ws_.external_pair_key_by_id.begin(), ws_.external_pair_key_by_id.end(), std::nullopt);
    for (auto& fs : ws_.external_feature_slots) fs.reset();
    ws_.external_next_evict = 0;
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        auto& st = ws_.sleep_state[static_cast<size_t>(art)];
        st.quiet_steps = 0;
        st.hold_steps = 0;
        st.asleep = 0;
        st.has_quiet_pose = 0;
        st.island_root = art;
        st.quiet_poses.clear();
    }
    ws_.last_contact_forces.clear();
    std::fill(ws_.last_body_parent_forces.begin(), ws_.last_body_parent_forces.end(), SpatialForce{});
    ws_.last_obs_dt = 0.0f;
    ws_.last_step_non_finite = false;
    ws_.step_counter = 0;
}

Status RefSolver::reset_history_masked(const uint8_t* mask, int32_t count) {
    if (mask == nullptr) {
        reset_history();
        return Status::Ok;
    }
    if (count != model_.world_count && count != model_.world_count + 1) {
        return Status::InvalidArgument;
    }
    std::unordered_set<int32_t> selected;
    std::vector<int32_t> selected_vec;
    for (int32_t w = 0; w < model_.world_count; ++w) {
        if (mask[w] != 0) {
            selected.insert(w);
            selected_vec.push_back(w);
        }
    }
    const bool includes_global = (count > model_.world_count) && (mask[model_.world_count] != 0);
    if (selected.empty() && !includes_global) return Status::Ok;

    if (!selected_vec.empty()) {
        invalidate_mass_matrix_worlds(selected_vec);
    }

    // Remove friction patch history for selected worlds.
    for (auto it = ws_.friction_patch_history.begin(); it != ws_.friction_patch_history.end();) {
        if (selected.count(it->first.world) != 0) {
            it = ws_.friction_patch_history.erase(it);
        } else {
            ++it;
        }
    }

    auto clear_pair = [&](int32_t identity) {
        const size_t base = static_cast<size_t>(identity) * static_cast<size_t>(WarmLayout::kRowsPerPair);
        for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
            ws_.warm_lambda[base + static_cast<size_t>(k)] = 0.0f;
        }
        if (!ws_.warm_contact_normals.empty()) {
            const size_t nbase = static_cast<size_t>(identity) * static_cast<size_t>(WarmLayout::kContactsPerPair);
            for (int32_t k = 0; k < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(k) < ws_.warm_contact_normals.size(); ++k) {
                ws_.warm_contact_normals[nbase + static_cast<size_t>(k)] = Vec3f::zero();
            }
        }
    };

    for (size_t p = 0; p < ws_.pair_body_a.size(); ++p) {
        if (selected.count(pair_world(model_, ws_.pair_body_a[p], ws_.pair_body_b[p])) != 0) {
            ws_.native_feature_slots[p].reset();
            clear_pair(static_cast<int32_t>(p));
        }
    }
    for (auto it = ws_.external_pair_identity.begin(); it != ws_.external_pair_identity.end();) {
        if (selected.count(it->first.world) != 0) {
            const int32_t id = it->second;
            clear_pair(id);
            if (id >= 0 && static_cast<size_t>(id) < ws_.external_pair_key_by_id.size()) {
                ws_.external_pair_key_by_id[static_cast<size_t>(id)] = std::nullopt;
            }
            if (id >= 0 && static_cast<size_t>(id) < ws_.external_feature_slots.size()) {
                ws_.external_feature_slots[static_cast<size_t>(id)].reset();
            }
            it = ws_.external_pair_identity.erase(it);
        } else {
            ++it;
        }
    }

    const size_t closure_base = static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                                static_cast<size_t>(WarmLayout::kRowsPerPair);
    for (int32_t w : selected_vec) {
        ws_.constraint_overflow[static_cast<size_t>(w)] = 0;
        int32_t c0 = 0, c1 = 0;
        world_closure_range(model_, w, c0, c1);
        for (int32_t c = c0; c < c1; ++c) {
            const size_t ci = static_cast<size_t>(c);
            ws_.closure_broken[ci] =
                (ci < model_.closure_starts_released.size() && model_.closure_starts_released[ci] != 0) ? 1u : 0u;
            for (int32_t k = 0; k < 6; ++k) {
                ws_.warm_lambda[closure_base + ci * 6u + static_cast<size_t>(k)] = 0.0f;
                ws_.closure_row_scale[ci * 6u + static_cast<size_t>(k)] = 1.0f;
            }
            if (ci < ws_.dahl_closure_init.size()) {
                ws_.dahl_closure_init[ci] = 0;
                ws_.dahl_closure_strain[ci] = Vec3f::zero();
                ws_.dahl_closure_stress[ci] = Vec3f::zero();
            }
        }
        if (static_cast<size_t>(w) < rows_.worlds.size()) {
            std::fill(rows_.worlds[static_cast<size_t>(w)].lambda.begin(),
                      rows_.worlds[static_cast<size_t>(w)].lambda.end(), 0.0f);
        }
        if (static_cast<size_t>(w) < ws_.position_lambda_snapshot.size()) {
            std::fill(ws_.position_lambda_snapshot[static_cast<size_t>(w)].begin(),
                      ws_.position_lambda_snapshot[static_cast<size_t>(w)].end(), 0.0f);
        }
        if (!ws_.last_body_parent_forces.empty()) {
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, w, b0, b1);
            for (int32_t b = b0; b < b1; ++b) {
                ws_.last_body_parent_forces[static_cast<size_t>(b)] = SpatialForce{};
            }
        }
    }

    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        if (selected.count(model_.art_world[ai]) == 0) continue;
        if (ai < ws_.carried_valid.size()) ws_.carried_valid[ai] = 0;
        if (!ws_.dahl_joint_init.empty()) {
            for (int32_t j = model_.art_joint_start[ai]; j < model_.art_joint_start[ai + 1]; ++j) {
                const size_t ji = static_cast<size_t>(j);
                if (ji < ws_.dahl_joint_init.size()) {
                    ws_.dahl_joint_init[ji] = 0;
                    ws_.dahl_joint_strain[ji] = Vec3f::zero();
                    ws_.dahl_joint_stress[ji] = Vec3f::zero();
                }
            }
        }
        if (ai < ws_.sleep_state.size()) {
            auto& st = ws_.sleep_state[ai];
            st.quiet_steps = 0;
            st.hold_steps = 0;
            st.asleep = 0;
            st.has_quiet_pose = 0;
            st.island_root = art;
            st.quiet_poses.clear();
        }
    }

    if (includes_global && static_cast<size_t>(model_.world_count) < ws_.constraint_overflow.size()) {
        ws_.constraint_overflow[static_cast<size_t>(model_.world_count)] = 0;
    }
    if (static_cast<int32_t>(selected.size()) == model_.world_count) {
        ws_.previous_warm_dt = -1.0f;
        ws_.last_contact_forces.clear();
        ws_.last_obs_dt = 0.0f;
    }
    return Status::Ok;
}

void RefSolver::set_uniform_gravity(const Vec3f& g) {
    if (!is_finite_vec(g)) return;
    std::vector<uint8_t> changed_mask(static_cast<size_t>(std::max(model_.world_count, 1)), 0u);
    bool any_changed = false;
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const Vec3f old_g = ws_.gravity_for_art(art);
        if (ws_.uses_authored_gravity || old_g.x != g.x || old_g.y != g.y || old_g.z != g.z) {
            changed_mask[static_cast<size_t>(model_.art_world[static_cast<size_t>(art)])] = 1u;
            any_changed = true;
        }
    }
    ws_.uniform_gravity = g;
    ws_.art_gravities.clear();
    ws_.uses_authored_gravity = false;
    if (options_.sleep_enabled && any_changed) {
        steel_ref::wake_worlds(model_, ws_, changed_mask.data(), 1u);
    }
}

Status RefSolver::set_world_gravity(const Vec3f* vectors, int32_t count) {
    if (vectors == nullptr || count != model_.world_count) return Status::InvalidArgument;
    for (int32_t w = 0; w < count; ++w) {
        if (!is_finite_vec(vectors[w])) return Status::InvalidArgument;
    }
    std::vector<uint8_t> changed_mask(static_cast<size_t>(count), 0u);
    bool any_changed = false;
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const int32_t w = model_.art_world[static_cast<size_t>(art)];
        const Vec3f old_g = ws_.gravity_for_art(art);
        const Vec3f& next_g = vectors[w];
        if (ws_.uses_authored_gravity || old_g.x != next_g.x || old_g.y != next_g.y || old_g.z != next_g.z) {
            changed_mask[static_cast<size_t>(w)] = 1u;
            any_changed = true;
        }
    }
    ws_.uniform_gravity = vectors[0];
    ws_.art_gravities.resize(static_cast<size_t>(model_.articulation_count));
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        ws_.art_gravities[static_cast<size_t>(art)] = vectors[model_.art_world[static_cast<size_t>(art)]];
    }
    ws_.uses_authored_gravity = false;
    if (options_.sleep_enabled && any_changed) {
        steel_ref::wake_worlds(model_, ws_, changed_mask.data(), 1u);
    }
    return Status::Ok;
}

Status RefSolver::set_articulation_activity(const uint8_t* active, int32_t count) {
    if (!model_.closure_body_a.empty() || !model_.mimics.empty()) return Status::Unsupported;
    if (active == nullptr || count != model_.articulation_count) return Status::InvalidArgument;

    std::vector<int32_t> changed_arts, changed_bodies, changed_worlds;
    std::unordered_set<int32_t> world_set;
    for (int32_t art = 0; art < model_.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        const uint8_t want = active[art] != 0 ? 1u : 0u;
        const uint8_t prev = ws_.art_active[ai];
        ws_.art_active[ai] = want;
        for (int32_t j = model_.art_joint_start[ai]; j < model_.art_joint_start[ai + 1]; ++j) {
            const int32_t child = model_.joint_child[static_cast<size_t>(j)];
            if (ws_.body_active[static_cast<size_t>(child)] != want) {
                ws_.body_active[static_cast<size_t>(child)] = want;
                changed_bodies.push_back(child);
            }
        }
        if (prev != want) {
            changed_arts.push_back(art);
            const int32_t w = model_.art_world[ai];
            if (world_set.insert(w).second) changed_worlds.push_back(w);
            if (ai < ws_.carried_valid.size()) ws_.carried_valid[ai] = 0;
        }
    }
    finish_activity_change(changed_arts, changed_bodies, changed_worlds);
    return Status::Ok;
}

Status RefSolver::set_articulation_active(int32_t art, bool active) {
    if (!model_.closure_body_a.empty() || !model_.mimics.empty()) return Status::Unsupported;
    if (art < 0 || art >= model_.articulation_count) return Status::InvalidArgument;

    const size_t ai = static_cast<size_t>(art);
    const uint8_t want = active ? 1u : 0u;
    const uint8_t prev = ws_.art_active[ai];
    ws_.art_active[ai] = want;

    std::vector<int32_t> changed_arts, changed_bodies, changed_worlds;
    for (int32_t j = model_.art_joint_start[ai]; j < model_.art_joint_start[ai + 1]; ++j) {
        const int32_t child = model_.joint_child[static_cast<size_t>(j)];
        if (ws_.body_active[static_cast<size_t>(child)] != want) {
            ws_.body_active[static_cast<size_t>(child)] = want;
            changed_bodies.push_back(child);
        }
    }
    if (prev != want) {
        changed_arts.push_back(art);
        changed_worlds.push_back(model_.art_world[ai]);
        if (ai < ws_.carried_valid.size()) ws_.carried_valid[ai] = 0;
    }
    finish_activity_change(changed_arts, changed_bodies, changed_worlds);
    return Status::Ok;
}

Status RefSolver::set_body_active(int32_t body, bool active) {
    if (!model_.closure_body_a.empty() || !model_.mimics.empty()) return Status::Unsupported;
    if (body < 0 || body >= model_.body_count) return Status::InvalidArgument;
    const int32_t j = joint_of_body(model_, body);
    if (j < 0) return Status::Unsupported;
    const int32_t art = model_.joint_art[static_cast<size_t>(j)];
    const int32_t j0 = model_.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = model_.art_joint_start[static_cast<size_t>(art + 1)];
    if (j1 - j0 != 1 || model_.joint_type[static_cast<size_t>(j0)] != static_cast<int32_t>(JointType::Free)) {
        return Status::Unsupported;
    }

    const uint8_t want = active ? 1u : 0u;
    const uint8_t prev_b = ws_.body_active[static_cast<size_t>(body)];
    const uint8_t prev_a = ws_.art_active[static_cast<size_t>(art)];
    ws_.body_active[static_cast<size_t>(body)] = want;
    ws_.art_active[static_cast<size_t>(art)] = want;

    std::vector<int32_t> changed_arts, changed_bodies, changed_worlds;
    if (prev_b != want) changed_bodies.push_back(body);
    if (prev_a != want) {
        changed_arts.push_back(art);
        changed_worlds.push_back(model_.art_world[static_cast<size_t>(art)]);
        if (static_cast<size_t>(art) < ws_.carried_valid.size()) {
            ws_.carried_valid[static_cast<size_t>(art)] = 0;
        }
    }
    finish_activity_change(changed_arts, changed_bodies, changed_worlds);
    return Status::Ok;
}

Status RefSolver::set_world_active(const uint8_t* active, int32_t world_count) {
    if (active == nullptr || world_count != model_.world_count) return Status::InvalidArgument;

    std::vector<int32_t> changed_arts, changed_bodies, changed_worlds;
    for (int32_t w = 0; w < model_.world_count; ++w) {
        const uint8_t want = active[w] != 0 ? 1u : 0u;
        bool world_changed = false;
        const int32_t a0 = model_.world_art_start[static_cast<size_t>(w)];
        const int32_t a1 = model_.world_art_start[static_cast<size_t>(w + 1)];
        for (int32_t art = a0; art < a1; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (ws_.art_active[ai] != want) {
                ws_.art_active[ai] = want;
                changed_arts.push_back(art);
                world_changed = true;
                if (ai < ws_.carried_valid.size()) ws_.carried_valid[ai] = 0;
            }
            for (int32_t j = model_.art_joint_start[ai]; j < model_.art_joint_start[ai + 1]; ++j) {
                const int32_t child = model_.joint_child[static_cast<size_t>(j)];
                if (ws_.body_active[static_cast<size_t>(child)] != want) {
                    ws_.body_active[static_cast<size_t>(child)] = want;
                    changed_bodies.push_back(child);
                    world_changed = true;
                }
            }
        }
        if (world_changed) changed_worlds.push_back(w);
    }
    if (!changed_worlds.empty()) {
        finish_activity_change(changed_arts, changed_bodies, changed_worlds);
    }
    return Status::Ok;
}

void RefSolver::finish_activity_change(
    const std::vector<int32_t>& changed_arts,
    const std::vector<int32_t>& changed_bodies,
    const std::vector<int32_t>& changed_worlds
) {
    if (changed_arts.empty() && changed_bodies.empty() && changed_worlds.empty()) return;
    if (!changed_worlds.empty()) {
        invalidate_mass_matrix_worlds(changed_worlds);
    }

    std::vector<uint8_t> deactivated_world_mask(static_cast<size_t>(std::max(model_.world_count, 1)), 0u);
    bool any_deactivated = false;
    for (int32_t art : changed_arts) {
        const size_t ai = static_cast<size_t>(art);
        const bool active = ws_.art_active[ai] != 0;
        if (ai < ws_.sleep_state.size()) {
            auto& st = ws_.sleep_state[ai];
            st.asleep = 0;
            st.quiet_steps = 0;
            st.has_quiet_pose = 0;
            st.quiet_poses.clear();
            if (active && options_.sleep_enabled) {
                st.hold_steps = std::max<uint32_t>(st.hold_steps, 8u);
            }
        }
        if (!active) {
            deactivated_world_mask[static_cast<size_t>(model_.art_world[ai])] = 1u;
            any_deactivated = true;
            const int32_t d0 = model_.art_dof_start[ai];
            const int32_t d1 = d0 + model_.art_dof_count[ai];
            for (int32_t d = d0; d < d1; ++d) {
                const size_t dd = static_cast<size_t>(d);
                ws_.qd_work[dd] = 0.0f;
                ws_.v_hat[dd] = 0.0f;
                ws_.v_out[dd] = 0.0f;
                ws_.v_snap[dd] = 0.0f;
            }
        }
    }
    if (any_deactivated && options_.sleep_enabled) {
        for (int32_t art = 0; art < model_.articulation_count; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (ws_.art_active[ai] == 0) continue;
            if (deactivated_world_mask[static_cast<size_t>(model_.art_world[ai])] == 0) continue;
            auto& st = ws_.sleep_state[ai];
            st.asleep = 0;
            st.quiet_steps = 0;
            st.hold_steps = std::max<uint32_t>(st.hold_steps, 8u);
            st.has_quiet_pose = 0;
            st.quiet_poses.clear();
        }
    }

    if (!changed_bodies.empty()) {
        clear_contact_history_touching_bodies(changed_bodies);
    }
}

Status RefSolver::update_link_frames(
    const int32_t* bodies, int32_t count,
    const Transformf* parent, const Transformf* child
) {
    if (bodies == nullptr || count <= 0) return Status::InvalidArgument;
    if (parent == nullptr && child == nullptr) return Status::InvalidArgument;
    if (parent != nullptr && (!is_finite_vec(parent->pos) || !is_quat_unit(parent->rot))) {
        return Status::InvalidArgument;
    }
    if (child != nullptr && (!is_finite_vec(child->pos) || !is_quat_unit(child->rot))) {
        return Status::InvalidArgument;
    }

    std::vector<int32_t> joints(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        const int32_t j = joint_of_body(model_, b);
        if (b < 0 || b >= model_.body_count || j < 0) return Status::InvalidArgument;
        joints[static_cast<size_t>(i)] = j;
    }

    std::unordered_set<int32_t> touched_worlds, touched_arts;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        const int32_t j = joints[static_cast<size_t>(i)];
        if (parent != nullptr) model_.joint_xp[static_cast<size_t>(j)] = *parent;
        if (child != nullptr) model_.joint_xc[static_cast<size_t>(j)] = *child;
        authored_body_frames_.erase(b);
        const int32_t p = model_.joint_parent[static_cast<size_t>(j)];
        if (p >= 0) authored_body_frames_.erase(p);
        touched_worlds.insert(model_.body_world[static_cast<size_t>(b)]);
        touched_arts.insert(model_.joint_art[static_cast<size_t>(j)]);
    }
    std::vector<int32_t> touched_art_bodies;
    for (int32_t art : touched_arts) {
        const size_t ai = static_cast<size_t>(art);
        model_.art_morphology_hash[ai] = model_.compute_morphology_hash(art);
        if (ai < ws_.carried_valid.size()) {
            ws_.carried_valid[ai] = 0u;
        }
        for (int32_t j = model_.art_joint_start[ai]; j < model_.art_joint_start[ai + 1]; ++j) {
            touched_art_bodies.push_back(model_.joint_child[static_cast<size_t>(j)]);
        }
    }
    std::vector<int32_t> worlds(touched_worlds.begin(), touched_worlds.end());
    invalidate_mass_matrix_worlds(worlds);
    if (!touched_art_bodies.empty()) {
        clear_contact_history_touching_bodies(touched_art_bodies);
    }
    if (options_.sleep_enabled) {
        steel_ref::wake_bodies(model_, ws_, bodies, count, 1u);
    }
    return Status::Ok;
}

Status RefSolver::update_shape_material(
    int32_t body, int32_t slot, int32_t world,
    const float* friction, const float* restitution
) {
    if (friction != nullptr && (!std::isfinite(*friction) || *friction < 0.0f)) {
        return Status::InvalidArgument;
    }
    if (restitution != nullptr && (!std::isfinite(*restitution) || *restitution < 0.0f || *restitution > 1.0f)) {
        return Status::InvalidArgument;
    }
    if (body < -1 || slot < 0) return Status::InvalidArgument;

    std::vector<int32_t> worlds;
    if (world < 0) {
        worlds.resize(static_cast<size_t>(model_.world_count));
        for (int32_t w = 0; w < model_.world_count; ++w) worlds[static_cast<size_t>(w)] = w;
    } else if (world < model_.world_count) {
        worlds.push_back(world);
    } else {
        return Status::InvalidArgument;
    }

    if (body < 0) {
        if (static_cast<int32_t>(worlds.size()) != model_.world_count) return Status::Unsupported;
        if (model_.ground_enabled && slot == 0) {
            if (friction != nullptr) model_.ground_friction = *friction;
            if (restitution != nullptr) model_.ground_restitution = *restitution;
        } else {
            const int32_t idx = slot - (model_.ground_enabled ? 1 : 0);
            if (idx < 0 || static_cast<size_t>(idx) >= model_.static_shapes.size()) {
                return Status::InvalidArgument;
            }
            if (friction != nullptr) model_.static_friction[static_cast<size_t>(idx)] = *friction;
            if (restitution != nullptr) model_.static_restitution[static_cast<size_t>(idx)] = *restitution;
        }
    } else {
        if (slot != 0) return Status::InvalidArgument;
        for (int32_t w : worlds) {
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, w, b0, b1);
            const int32_t g = b0 + body;
            if (g < b0 || g >= b1 || model_.body_shape[static_cast<size_t>(g)].type == ShapeType::None) {
                return Status::InvalidArgument;
            }
        }
        for (int32_t w : worlds) {
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, w, b0, b1);
            const int32_t g = b0 + body;
            if (friction != nullptr) model_.body_friction[static_cast<size_t>(g)] = *friction;
            if (restitution != nullptr) model_.body_restitution[static_cast<size_t>(g)] = *restitution;
        }
    }

    const int32_t shape_id = model_.built_in_shape_id(
        body >= 0 ? body : ((model_.ground_enabled ? -1 : -2) - slot));
    invalidate_contact_history_for_worlds(worlds, shape_id);

    if (options_.sleep_enabled) {
        std::vector<int32_t> targets;
        for (int32_t w : worlds) {
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, w, b0, b1);
            if (body < 0) {
                for (int32_t b = b0; b < b1; ++b) targets.push_back(b);
            } else if (b0 + body < b1) {
                targets.push_back(b0 + body);
            }
        }
        if (!targets.empty()) {
            steel_ref::wake_bodies(model_, ws_, targets.data(), static_cast<int32_t>(targets.size()), 1u);
        }
    }
    return Status::Ok;
}

Status RefSolver::update_joint_dofs(
    const int32_t* dofs, int32_t count,
    const float* armature, const float* ke, const float* kd,
    const float* effort, const float* friction
) {
    if (dofs == nullptr || count <= 0) return Status::InvalidArgument;
    if (effort != nullptr && std::isnan(*effort)) return Status::InvalidArgument;
    auto check_nonneg = [](const float* p) noexcept {
        return p == nullptr || (std::isfinite(*p) && *p >= 0.0f);
    };
    if (!check_nonneg(armature) || !check_nonneg(ke) || !check_nonneg(kd) || !check_nonneg(friction)) {
        return Status::InvalidArgument;
    }

    for (int32_t i = 0; i < count; ++i) {
        const int32_t d = dofs[i];
        if (d < 0 || d >= model_.dof_count) return Status::InvalidArgument;
        const int32_t j = model_.dof_joint[static_cast<size_t>(d)];
        const auto type = static_cast<JointType>(model_.joint_type[static_cast<size_t>(j)]);
        const bool scalar = joint_has_scalar_coords(type);
        const bool ball = (type == JointType::Ball);
        if ((effort != nullptr || ke != nullptr || kd != nullptr) && !scalar) {
            return Status::Unsupported;
        }
        if (friction != nullptr && !(scalar || ball)) {
            return Status::Unsupported;
        }
    }

    std::unordered_set<int32_t> touched_worlds, touched_arts;
    std::vector<int32_t> touched_bodies;
    touched_bodies.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const int32_t d = dofs[i];
        const size_t dd = static_cast<size_t>(d);
        const int32_t j = model_.dof_joint[dd];
        if (!model_.joint_is_prescribed(j)) {
            if (armature != nullptr) model_.armature[dd] = *armature;
            if (friction != nullptr) model_.joint_friction[dd] = *friction;
        }
        if (effort != nullptr) {
            model_.effort_limit[dd] = drive_effort_bound(*effort, model_.clamps_explicit_drive_effort[dd] != 0);
        }
        if (ke != nullptr) model_.target_ke[dd] = *ke;
        if (kd != nullptr) model_.target_kd[dd] = *kd;

        const int32_t child = model_.joint_child[static_cast<size_t>(j)];
        touched_bodies.push_back(child);
        touched_worlds.insert(model_.body_world[static_cast<size_t>(child)]);
        touched_arts.insert(model_.joint_art[static_cast<size_t>(j)]);
    }
    for (int32_t art : touched_arts) {
        model_.art_morphology_hash[static_cast<size_t>(art)] = model_.compute_morphology_hash(art);
    }

    std::vector<int32_t> worlds(touched_worlds.begin(), touched_worlds.end());
    invalidate_mass_matrix_worlds(worlds);
    if (armature != nullptr) {
        invalidate_contact_history_for_worlds(worlds, -1);
    }
    if (options_.sleep_enabled && !touched_bodies.empty()) {
        steel_ref::wake_bodies(model_, ws_, touched_bodies.data(),
                               static_cast<int32_t>(touched_bodies.size()), 1u);
    }
    return Status::Ok;
}

Status RefSolver::set_body_inertia(
    const int32_t* bodies, int32_t count,
    float mass, const Vec3f& principal_inertia
) {
    if (bodies == nullptr || count <= 0) return Status::InvalidArgument;
    if (!std::isfinite(mass) || !(mass > 0.0f) ||
        !is_finite_vec(principal_inertia) ||
        !(principal_inertia.x > 0.0f && principal_inertia.y > 0.0f && principal_inertia.z > 0.0f)) {
        return Status::InvalidArgument;
    }
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        if (b < 0 || b >= model_.body_count || !(model_.body_mass[static_cast<size_t>(b)] > 0.0f)) {
            return Status::InvalidArgument;
        }
    }

    std::unordered_set<int32_t> touched_worlds, touched_arts;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        const size_t bi = static_cast<size_t>(b);
        model_.body_mass[bi] = mass;
        model_.body_inertia[bi] = principal_inertia;
        touched_worlds.insert(model_.body_world[bi]);
        const int32_t art = art_of_body(model_, b);
        if (art >= 0) touched_arts.insert(art);
    }
    for (int32_t art : touched_arts) {
        model_.art_morphology_hash[static_cast<size_t>(art)] = model_.compute_morphology_hash(art);
    }
    std::vector<int32_t> worlds(touched_worlds.begin(), touched_worlds.end());
    invalidate_mass_matrix_worlds(worlds);
    invalidate_contact_history_for_worlds(worlds, -1);
    if (options_.sleep_enabled) {
        steel_ref::wake_bodies(model_, ws_, bodies, count, 1u);
    }
    return Status::Ok;
}

Status RefSolver::set_body_mass_properties(
    int32_t world, int32_t body,
    const float* mass, const Vec3f* com, const Mat3f* inertia_3x3
) {
    if (body < 0) return Status::InvalidArgument;
    std::vector<int32_t> target_bodies;
    if (world < 0) {
        for (int32_t w = 0; w < model_.world_count; ++w) {
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, w, b0, b1);
            if (body >= b1 - b0) return Status::InvalidArgument;
            target_bodies.push_back(b0 + body);
        }
    } else if (world < model_.world_count) {
        int32_t b0 = 0, b1 = 0;
        world_body_range(model_, world, b0, b1);
        if (body >= b1 - b0) return Status::InvalidArgument;
        target_bodies.push_back(b0 + body);
    } else {
        return Status::InvalidArgument;
    }

    return set_body_mass_properties_batch(
        target_bodies.data(), static_cast<int32_t>(target_bodies.size()),
        mass, com, inertia_3x3);
}

Status RefSolver::set_body_mass_properties_batch(
    const int32_t* bodies, int32_t count,
    const float* mass, const Vec3f* com, const Mat3f* inertia_3x3
) {
    if (mass == nullptr && com == nullptr && inertia_3x3 == nullptr) return Status::InvalidArgument;
    if (mass != nullptr && (!std::isfinite(*mass) || !(*mass > 0.0f))) return Status::InvalidArgument;
    if (com != nullptr && !is_finite_vec(*com)) return Status::InvalidArgument;
    if (count < 0 || (count > 0 && bodies == nullptr)) return Status::InvalidArgument;

    Vec3f principal = Vec3f::zero();
    Quatf new_rot = Quatf::identity();
    const bool has_inertia = (inertia_3x3 != nullptr);
    if (has_inertia) {
        if (!principal_axes_of_inertia(*inertia_3x3, principal, new_rot)) {
            return Status::InvalidArgument;
        }
    }
    if (count == 0) return Status::Ok;

    std::vector<int32_t> target_bodies;
    target_bodies.reserve(static_cast<size_t>(count));
    std::unordered_set<int32_t> seen_bodies;
    seen_bodies.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        if (b < 0 || b >= model_.body_count || !seen_bodies.insert(b).second) {
            return Status::InvalidArgument;
        }
        target_bodies.push_back(b);
    }

    // Transactional validation across all target bodies before mutating model_.
    for (int32_t b : target_bodies) {
        const size_t bi = static_cast<size_t>(b);
        if (!(model_.body_mass[bi] > 0.0f)) return Status::InvalidArgument;
        const int32_t j = joint_of_body(model_, b);
        if (j < 0 || model_.joint_is_prescribed(j)) return Status::Unsupported;

        if (has_inertia) {
            const Quatf old_rot = (bi < model_.authored_body_rotation.size())
                ? model_.authored_body_rotation[bi] : Quatf::identity();
            if (!quat_exact_eq(new_rot, old_rot)) {
                for (size_t c = 0; c < model_.closure_body_a.size(); ++c) {
                    if (model_.closure_body_a[c] == b || model_.closure_body_b[c] == b) {
                        const bool is_reserved =
                            c < model_.closure_starts_released.size() &&
                            model_.closure_starts_released[c] != 0;
                        const bool is_active =
                            c < ws_.closure_broken.size() &&
                            ws_.closure_broken[c] == 0 &&
                            model_.closure_is_initially_enabled(static_cast<int32_t>(c));
                        if (!is_reserved || is_active) {
                            return Status::Unsupported;
                        }
                    }
                }
                int32_t bw0 = 0, bw1 = 0;
                world_body_range(model_, model_.body_world[bi], bw0, bw1);
                const int32_t expected_b = model_.contact_body_of_shape_is_global ? b : (b - bw0);
                for (int32_t owner : model_.contact_body_of_shape) {
                    if (owner == expected_b) return Status::Unsupported;
                }
                const ShapeType st = model_.body_shape[bi].type;
                if (st == ShapeType::Capsule) {
                    const Quatd q_turn = to_quat_d(new_rot).inverse() * to_quat_d(old_rot);
                    const Vec3d z_rot = q_turn.act(Vec3d(0.0, 0.0, 1.0));
                    if (std::fabs(std::fabs(z_rot.z) - 1.0) > 1.0e-5) {
                        return Status::Unsupported;
                    }
                } else if (st != ShapeType::None && st != ShapeType::Sphere) {
                    return Status::Unsupported;
                }
            }
        }
    }

    std::vector<int32_t> rotated_bodies;
    std::unordered_set<int32_t> touched_worlds, touched_arts;

    for (int32_t b : target_bodies) {
        const size_t bi = static_cast<size_t>(b);
        const int32_t j = joint_of_body(model_, b);
        const Quatf old_rot = (bi < model_.authored_body_rotation.size())
            ? model_.authored_body_rotation[bi] : Quatf::identity();
        const Quatd q_old = to_quat_d(old_rot);
        const bool old_is_ident = quat_exact_eq(old_rot, Quatf::identity());

        auto it = authored_body_frames_.find(b);
        AuthoredBodyFrames saved;
        if (it != authored_body_frames_.end()) {
            saved = quat_exact_eq(it->second.frame, old_rot)
                ? it->second
                : rebase_authored_frames(it->second, old_rot);
        } else {
            saved.child = compiled_to_authored_pose(q_old, old_is_ident, model_.joint_xc[static_cast<size_t>(j)]);
            saved.com = compiled_to_authored_point(q_old, old_is_ident, model_.body_com[bi]);
            for (int32_t k = 0; k < model_.joint_count; ++k) {
                if (model_.joint_parent[static_cast<size_t>(k)] == b) {
                    saved.parents[k] = compiled_to_authored_pose(q_old, old_is_ident, model_.joint_xp[static_cast<size_t>(k)]);
                }
            }
            saved.frame = old_rot;
        }

        if (com != nullptr) {
            saved.com = Vec3d(static_cast<double>(com->x), static_cast<double>(com->y), static_cast<double>(com->z));
        }
        if (mass != nullptr) model_.body_mass[bi] = *mass;
        if (has_inertia) model_.body_inertia[bi] = principal;

        const bool frame_turns = has_inertia && !quat_exact_eq(new_rot, old_rot);
        const Quatf final_rot = frame_turns ? new_rot : old_rot;
        const Quatd q_final = to_quat_d(final_rot);
        saved.frame = final_rot;
        authored_body_frames_[b] = saved;
        if (bi < model_.authored_body_rotation.size()) {
            model_.authored_body_rotation[bi] = final_rot;
        }

        if (com != nullptr || frame_turns) {
            model_.body_com[bi] = authored_to_principal_point(q_final, saved.com);
        }
        if (frame_turns) {
            model_.joint_xc[static_cast<size_t>(j)] = authored_to_principal_pose(q_final, saved.child);
            for (const auto& kv : saved.parents) {
                model_.joint_xp[static_cast<size_t>(kv.first)] = authored_to_principal_pose(q_final, kv.second);
            }
            rotated_bodies.push_back(b);
        }

        touched_worlds.insert(model_.body_world[bi]);
        touched_arts.insert(model_.joint_art[static_cast<size_t>(j)]);
    }

    for (int32_t art : touched_arts) {
        model_.art_morphology_hash[static_cast<size_t>(art)] = model_.compute_morphology_hash(art);
    }

    std::vector<int32_t> worlds(touched_worlds.begin(), touched_worlds.end());
    invalidate_mass_matrix_worlds(worlds);
    invalidate_contact_history_for_worlds(worlds, -1);
    if (!rotated_bodies.empty()) {
        clear_contact_history_touching_bodies(rotated_bodies);
    }
    if (options_.sleep_enabled) {
        steel_ref::wake_bodies(model_, ws_, target_bodies.data(),
                               static_cast<int32_t>(target_bodies.size()), 1u);
    }
    return Status::Ok;
}

void RefSolver::invalidate_contact_history_for_worlds(
    const std::vector<int32_t>& worlds, int32_t edited_source_shape
) {
    std::unordered_set<int32_t> world_set(worlds.begin(), worlds.end());
    auto clear_impulses = [&](int32_t identity) {
        const size_t base = static_cast<size_t>(identity) * static_cast<size_t>(WarmLayout::kRowsPerPair);
        for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
            ws_.warm_lambda[base + static_cast<size_t>(k)] = 0.0f;
        }
    };

    for (size_t p = 0; p < ws_.pair_body_a.size(); ++p) {
        const int32_t a = ws_.pair_body_a[p];
        const int32_t b = ws_.pair_body_b[p];
        if (world_set.count(pair_world(model_, a, b)) == 0) continue;
        if (edited_source_affects(edited_source_shape,
                                  model_.built_in_shape_id(a),
                                  model_.built_in_shape_id(b),
                                  model_.contact_shape_sources)) {
            clear_impulses(static_cast<int32_t>(p));
        }
    }
    for (const auto& kv : ws_.external_pair_identity) {
        if (world_set.count(kv.first.world) == 0) continue;
        if (edited_source_affects(edited_source_shape, kv.first.shape_a, kv.first.shape_b,
                                  model_.contact_shape_sources)) {
            clear_impulses(kv.second);
        }
    }
    for (auto& kv : ws_.friction_patch_history) {
        if (world_set.count(kv.first.world) == 0) continue;
        for (auto& rec : kv.second.records) {
            const int32_t sa = (rec.shape_a >= 0) ? rec.shape_a : model_.built_in_shape_id(kv.first.body_a);
            const int32_t sb = (rec.shape_b >= 0) ? rec.shape_b : model_.built_in_shape_id(kv.first.body_b);
            if (edited_source_affects(edited_source_shape, sa, sb, model_.contact_shape_sources)) {
                rec.tangent_impulse = Vec3f::zero();
            }
        }
    }
}

void RefSolver::clear_contact_history_touching_bodies(const std::vector<int32_t>& bodies) {
    std::unordered_set<int32_t> touched(bodies.begin(), bodies.end());
    for (size_t p = 0; p < ws_.pair_body_a.size(); ++p) {
        const int32_t a = ws_.pair_body_a[p];
        const int32_t b = ws_.pair_body_b[p];
        if (touched.count(a) != 0 || (b >= 0 && touched.count(b) != 0)) {
            ws_.native_feature_slots[p].reset();
            const size_t base = p * static_cast<size_t>(WarmLayout::kRowsPerPair);
            for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
                ws_.warm_lambda[base + static_cast<size_t>(k)] = 0.0f;
            }
            if (!ws_.warm_contact_normals.empty()) {
                const size_t nbase = p * static_cast<size_t>(WarmLayout::kContactsPerPair);
                for (int32_t k = 0; k < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(k) < ws_.warm_contact_normals.size(); ++k) {
                    ws_.warm_contact_normals[nbase + static_cast<size_t>(k)] = Vec3f::zero();
                }
            }
        }
    }

    if (!ws_.external_pair_identity.empty() && !model_.contact_body_of_shape.empty()) {
        auto shape_touches = [&](int32_t shape, int32_t world) -> bool {
            if (shape < 0 || static_cast<size_t>(shape) >= model_.contact_body_of_shape.size()) return false;
            const int32_t local = model_.contact_body_of_shape[static_cast<size_t>(shape)];
            if (local < 0) return false;
            if (model_.contact_body_of_shape_is_global) {
                return touched.count(local) != 0;
            }
            int32_t b0 = 0, b1 = 0;
            world_body_range(model_, world, b0, b1);
            const int32_t global_body = b0 + local;
            return global_body >= b0 && global_body < b1 && touched.count(global_body) != 0;
        };
        for (const auto& kv : ws_.external_pair_identity) {
            if (shape_touches(kv.first.shape_a, kv.first.world) ||
                shape_touches(kv.first.shape_b, kv.first.world)) {
                const int32_t id = kv.second;
                const size_t base = static_cast<size_t>(id) * static_cast<size_t>(WarmLayout::kRowsPerPair);
                for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
                    ws_.warm_lambda[base + static_cast<size_t>(k)] = 0.0f;
                }
                if (!ws_.warm_contact_normals.empty()) {
                    const size_t nbase = static_cast<size_t>(id) * static_cast<size_t>(WarmLayout::kContactsPerPair);
                    for (int32_t k = 0; k < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(k) < ws_.warm_contact_normals.size(); ++k) {
                        ws_.warm_contact_normals[nbase + static_cast<size_t>(k)] = Vec3f::zero();
                    }
                }
                if (id >= 0 && static_cast<size_t>(id) < ws_.external_feature_slots.size()) {
                    ws_.external_feature_slots[static_cast<size_t>(id)].reset();
                }
            }
        }
    }

    for (auto it = ws_.friction_patch_history.begin(); it != ws_.friction_patch_history.end();) {
        if (touched.count(it->first.body_a) != 0 || touched.count(it->first.body_b) != 0) {
            it = ws_.friction_patch_history.erase(it);
        } else {
            ++it;
        }
    }
}

// ── Grasp Slots ────────────────────────────────────────────────────────────

void RefSolver::clear_closure_warm(int32_t closure_idx) {
    const size_t base = static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                            static_cast<size_t>(WarmLayout::kRowsPerPair) +
                        static_cast<size_t>(closure_idx) * 6u;
    for (size_t k = 0; k < 6 && base + k < ws_.warm_lambda.size(); ++k) {
        ws_.warm_lambda[base + k] = 0.0f;
    }
}

void RefSolver::wake_closure_endpoints(int32_t closure_idx, uint32_t hold_steps) {
    if (!options_.sleep_enabled) return;
    int32_t bodies[2];
    int32_t n = 0;
    const size_t ci = static_cast<size_t>(closure_idx);
    if (model_.closure_body_a[ci] >= 0) bodies[n++] = model_.closure_body_a[ci];
    if (model_.closure_body_b[ci] >= 0) bodies[n++] = model_.closure_body_b[ci];
    if (n > 0) steel_ref::wake_bodies(model_, ws_, bodies, n, hold_steps);
}

Status RefSolver::set_grasp(
    int32_t closure_idx, int32_t parent_body, int32_t child_body,
    const Vec3f& r_a, const Vec3f& r_b, const Quatf& rest_rot
) {
    if (closure_idx < 0 || static_cast<size_t>(closure_idx) >= model_.closure_body_a.size()) {
        return Status::InvalidArgument;
    }
    const size_t ci = static_cast<size_t>(closure_idx);
    if (ci < model_.closure_is_cable.size() && model_.closure_is_cable[ci] != 0) {
        return Status::InvalidArgument;
    }
    if (child_body < 0 || child_body >= model_.body_count || parent_body >= model_.body_count) {
        return Status::InvalidArgument;
    }
    const int32_t norm_parent = parent_body < 0 ? -1 : parent_body;
    if (norm_parent == child_body) {
        return Status::InvalidArgument;
    }
    int32_t closure_world = -1;
    for (int32_t w = 0; w < model_.world_count; ++w) {
        int32_t c0 = 0, c1 = 0;
        world_closure_range(model_, w, c0, c1);
        if (closure_idx >= c0 && closure_idx < c1) {
            closure_world = w;
            break;
        }
    }
    if (closure_world < 0 ||
        model_.body_world[static_cast<size_t>(child_body)] != closure_world ||
        (norm_parent >= 0 && model_.body_world[static_cast<size_t>(norm_parent)] != closure_world)) {
        return Status::InvalidArgument;
    }
    if (!is_finite_vec(r_a) || !is_finite_vec(r_b) || !is_quat_unit(rest_rot, 1.0e-2f)) {
        return Status::InvalidArgument;
    }
    const int32_t prev_a = model_.closure_body_a[ci];
    const int32_t prev_b = model_.closure_body_b[ci];
    const bool retarget = (prev_a != norm_parent) || (prev_b != child_body);

    model_.closure_body_a[ci] = norm_parent;
    model_.closure_body_b[ci] = child_body;
    model_.closure_lock_rot[ci] = 1;
    model_.closure_enabled[ci] = 1;
    model_.closure_r_a[ci] = r_a;
    model_.closure_r_b[ci] = r_b;
    model_.closure_rest_rot[ci] = rest_rot.normalized();
    if (retarget || ws_.closure_broken[ci] != 0) {
        clear_closure_warm(closure_idx);
        for (size_t k = 0; k < 6u; ++k) {
            if (ci * 6u + k < ws_.closure_row_scale.size()) {
                ws_.closure_row_scale[ci * 6u + k] = 1.0f;
            }
            if (ci * 6u + k < ws_.closure_basis.size()) {
                ws_.closure_basis[ci * 6u + k] = Vec3f::zero();
            }
        }
        if ((ci + 1u) * 36u <= ws_.closure_factors.size()) {
            std::fill(ws_.closure_factors.begin() + static_cast<ptrdiff_t>(ci * 36u),
                      ws_.closure_factors.begin() + static_cast<ptrdiff_t>((ci + 1u) * 36u),
                      0.0f);
        }
    }
    ws_.closure_broken[ci] = 0;
    model_.closure_target_linear[ci] = Vec3f::zero();
    model_.closure_target_angular[ci] = Vec3f::zero();

    if (retarget) {
        if (options_.closure_direct_solve && !model_.closure_body_a.empty()) {
            ws_.closure_direct_plan = build_closure_direct_model_plan(model_);
        }
        invalidate_mass_matrix_worlds({closure_world});
    }

    if (options_.sleep_enabled) {
        int32_t to_wake[4];
        int32_t n = 0;
        to_wake[n++] = child_body;
        if (norm_parent >= 0) to_wake[n++] = norm_parent;
        if (prev_b >= 0) to_wake[n++] = prev_b;
        if (prev_a >= 0) to_wake[n++] = prev_a;
        steel_ref::wake_bodies(model_, ws_, to_wake, n, 8u);
    }
    return Status::Ok;
}

Status RefSolver::update_grasp(int32_t closure_idx, const Vec3f& r_a, const Quatf& rest_rot) {
    if (closure_idx < 0 || static_cast<size_t>(closure_idx) >= model_.closure_body_a.size()) {
        return Status::InvalidArgument;
    }
    if (!is_finite_vec(r_a) || !is_quat_unit(rest_rot, 1.0e-2f)) {
        return Status::InvalidArgument;
    }
    const size_t ci = static_cast<size_t>(closure_idx);
    model_.closure_r_a[ci] = r_a;
    model_.closure_rest_rot[ci] = rest_rot.normalized();
    wake_closure_endpoints(closure_idx, 8u);
    return Status::Ok;
}

Status RefSolver::update_grasp(
    int32_t closure_idx, const Vec3f& r_a, const Vec3f& r_b, const Quatf& rest_rot
) {
    if (closure_idx < 0 || static_cast<size_t>(closure_idx) >= model_.closure_body_a.size()) {
        return Status::InvalidArgument;
    }
    if (!is_finite_vec(r_a) || !is_finite_vec(r_b) || !is_quat_unit(rest_rot, 1.0e-2f)) {
        return Status::InvalidArgument;
    }
    const size_t ci = static_cast<size_t>(closure_idx);
    model_.closure_r_a[ci] = r_a;
    model_.closure_r_b[ci] = r_b;
    model_.closure_rest_rot[ci] = rest_rot.normalized();
    wake_closure_endpoints(closure_idx, 8u);
    return Status::Ok;
}

Status RefSolver::set_grasp_target_velocity(int32_t closure_idx, const Vec3f& lin, const Vec3f& ang) {
    if (closure_idx < 0 || static_cast<size_t>(closure_idx) >= model_.closure_body_a.size()) {
        return Status::InvalidArgument;
    }
    if (!is_finite_vec(lin) || !is_finite_vec(ang)) return Status::InvalidArgument;
    const size_t ci = static_cast<size_t>(closure_idx);
    model_.closure_target_linear[ci] = lin;
    model_.closure_target_angular[ci] = ang;
    if (is_vec3_nonzero(lin) || is_vec3_nonzero(ang)) {
        wake_closure_endpoints(closure_idx, 8u);
    }
    return Status::Ok;
}

Status RefSolver::release_grasp(int32_t closure_idx) {
    if (closure_idx < 0 || static_cast<size_t>(closure_idx) >= model_.closure_body_a.size()) {
        return Status::InvalidArgument;
    }
    const size_t ci = static_cast<size_t>(closure_idx);
    if (ws_.closure_broken[ci] != 0) return Status::Ok;
    ws_.closure_broken[ci] = 1;
    clear_closure_warm(closure_idx);
    wake_closure_endpoints(closure_idx, 8u);
    return Status::Ok;
}

}  // namespace steel_ref
