// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/runtime/snapshot.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using detail::float_to_bits;
using detail::world_art_range;
using detail::world_body_range;
using detail::world_closure_range;
using detail::world_coord_range;
using detail::world_dof_range;
using detail::world_joint_range;

inline void push_f32_bits(std::vector<uint32_t>& out, float v) {
    out.push_back(float_to_bits(v));
}

inline void push_vec3_bits(std::vector<uint32_t>& out, const Vec3f& v) {
    push_f32_bits(out, v.x);
    push_f32_bits(out, v.y);
    push_f32_bits(out, v.z);
}

inline void push_xform_bits(std::vector<uint32_t>& out, const Transformf& t) {
    push_vec3_bits(out, t.pos);
    push_f32_bits(out, t.rot.x);
    push_f32_bits(out, t.rot.y);
    push_f32_bits(out, t.rot.z);
    push_f32_bits(out, t.rot.w);
}

inline bool is_valid_snapshot_state_view(const ModelData& m, const StateView& state) noexcept {
    if (state.coord_count != m.coord_count || state.dof_count != m.dof_count) return false;
    if (m.coord_count > 0 && state.q == nullptr) return false;
    if (m.dof_count > 0 && state.qd == nullptr) return false;
    return true;
}

}  // namespace

DebugSnapshot RefSolver::debug_snapshot(const StateView& state, int32_t world) const {
    DebugSnapshot snap;
    if (world < 0 || world >= model_.world_count ||
        static_cast<size_t>(world) >= rows_.worlds.size()) {
        return snap;
    }
    int32_t d0 = 0, d1 = 0;
    world_dof_range(model_, world, d0, d1);
    const int32_t dofs = std::max(d1 - d0, 0);
    const WorldRows& src = rows_.worlds[static_cast<size_t>(world)];
    const int32_t count = src.count;

    snap.row_count = count;
    snap.dof_count = dofs;
    snap.row_types.resize(static_cast<size_t>(count));
    snap.row_block_starts.resize(static_cast<size_t>(count) * 2u);
    snap.row_block_widths.resize(static_cast<size_t>(count) * 2u);
    snap.jacobian.assign(static_cast<size_t>(count) * static_cast<size_t>(dofs), 0.0f);
    snap.response.assign(static_cast<size_t>(count) * static_cast<size_t>(dofs), 0.0f);
    snap.diagonal.resize(static_cast<size_t>(count));
    snap.position_rhs.resize(static_cast<size_t>(count));
    snap.velocity_rhs.resize(static_cast<size_t>(count));
    snap.position_impulses.resize(static_cast<size_t>(count));

    for (int32_t r = 0; r < count; ++r) {
        const size_t ri = static_cast<size_t>(r);
        snap.row_types[ri] = static_cast<int32_t>(src.type[ri]);
        snap.row_block_starts[ri * 2 + 0] = src.block_start[ri * 2 + 0];
        snap.row_block_starts[ri * 2 + 1] = src.block_start[ri * 2 + 1];
        snap.row_block_widths[ri * 2 + 0] = src.block_width[ri * 2 + 0];
        snap.row_block_widths[ri * 2 + 1] = src.block_width[ri * 2 + 1];
        snap.diagonal[ri] = src.diag[ri];
        snap.position_rhs[ri] = src.rhs[ri];
        snap.velocity_rhs[ri] = src.rhs_unbiased[ri];
        snap.position_impulses[ri] =
            (static_cast<size_t>(world) < ws_.position_lambda_snapshot.size() &&
             ri < ws_.position_lambda_snapshot[static_cast<size_t>(world)].size())
                ? ws_.position_lambda_snapshot[static_cast<size_t>(world)][ri]
                : src.lambda[ri];
        for (int32_t slot = 0; slot < 2; ++slot) {
            const int32_t width = src.block_width[ri * 2 + static_cast<size_t>(slot)];
            const int32_t start = src.block_start[ri * 2 + static_cast<size_t>(slot)];
            if (width <= 0) continue;
            const float* j_ptr = src.j_slot(r, slot);
            const float* y_ptr = src.y_slot(r, slot);
            const int32_t target_base = r * dofs + (start - d0);
            for (int32_t k = 0; k < width; ++k) {
                const int32_t idx = target_base + k;
                if (idx >= r * dofs && idx < (r + 1) * dofs) {
                    snap.jacobian[static_cast<size_t>(idx)] = j_ptr[k];
                    snap.response[static_cast<size_t>(idx)] = y_ptr[k];
                }
            }
        }
    }

    snap.constraint_velocities.resize(static_cast<size_t>(dofs));
    snap.final_velocities.resize(static_cast<size_t>(dofs));
    const bool has_valid_qd = (state.qd != nullptr && state.dof_count == model_.dof_count);
    for (int32_t k = 0; k < dofs; ++k) {
        snap.constraint_velocities[static_cast<size_t>(k)] = ws_.v_out[static_cast<size_t>(d0 + k)];
        snap.final_velocities[static_cast<size_t>(k)] = has_valid_qd ? state.qd[d0 + k] : 0.0f;
    }
    return snap;
}

void RefSolver::compute_world_model_keys(
    int32_t world, std::vector<uint32_t>& mass_key, std::vector<uint32_t>& frame_key
) const {
    mass_key.clear();
    frame_key.clear();
    int32_t j0 = 0, j1 = 0, b0 = 0, b1 = 0;
    world_joint_range(model_, world, j0, j1);
    world_body_range(model_, world, b0, b1);

    for (int32_t j = j0; j < j1; ++j) {
        const size_t ji = static_cast<size_t>(j);
        push_xform_bits(frame_key, model_.joint_xp[ji]);
        push_xform_bits(frame_key, model_.joint_xc[ji]);
    }
    mass_key = frame_key;
    for (int32_t b = b0; b < b1; ++b) {
        const size_t bi = static_cast<size_t>(b);
        push_f32_bits(mass_key, model_.body_mass[bi]);
        push_vec3_bits(mass_key, model_.body_inertia[bi]);
        push_vec3_bits(mass_key, model_.body_com[bi]);
        push_f32_bits(mass_key, model_.body_angular_damping[bi]);
        push_f32_bits(mass_key, model_.body_linear_damping[bi]);
        push_f32_bits(mass_key, model_.body_max_depenetration_speed[bi]);
        mass_key.push_back(static_cast<uint32_t>(model_.body_kinematic[bi]));
    }
    for (int32_t j = j0; j < j1; ++j) {
        for (int32_t d = model_.joint_qd_start[static_cast<size_t>(j)];
             d < model_.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
            const size_t dd = static_cast<size_t>(d);
            push_vec3_bits(mass_key, model_.joint_dof_axis[dd]);
            push_f32_bits(mass_key, model_.armature[dd]);
            push_f32_bits(mass_key, model_.target_ke[dd]);
            push_f32_bits(mass_key, model_.target_kd[dd]);
            push_f32_bits(mass_key, model_.passive_stiffness[dd]);
            push_f32_bits(mass_key, model_.passive_damping[dd]);
        }
    }
}

void RefSolver::reset_world_contact_history(int32_t world) {
    const int32_t p0 = (static_cast<size_t>(world + 1) < ws_.pair_world_start.size())
        ? ws_.pair_world_start[static_cast<size_t>(world)] : 0;
    const int32_t p1 = (static_cast<size_t>(world + 1) < ws_.pair_world_start.size())
        ? ws_.pair_world_start[static_cast<size_t>(world + 1)] : 0;
    for (int32_t p = p0; p < p1; ++p) {
        ws_.native_feature_slots[static_cast<size_t>(p)].reset();
        const size_t base = static_cast<size_t>(p) * static_cast<size_t>(WarmLayout::kRowsPerPair);
        for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
            ws_.warm_lambda[base + static_cast<size_t>(k)] = 0.0f;
        }
        if (!ws_.warm_contact_normals.empty()) {
            const size_t nbase = static_cast<size_t>(p) * static_cast<size_t>(WarmLayout::kContactsPerPair);
            for (int32_t k = 0; k < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(k) < ws_.warm_contact_normals.size(); ++k) {
                ws_.warm_contact_normals[nbase + static_cast<size_t>(k)] = Vec3f::zero();
            }
        }
    }
    for (auto it = ws_.friction_patch_history.begin(); it != ws_.friction_patch_history.end();) {
        if (it->first.world == world) it = ws_.friction_patch_history.erase(it);
        else ++it;
    }
    for (auto it = ws_.external_pair_identity.begin(); it != ws_.external_pair_identity.end();) {
        if (it->first.world == world) {
            const int32_t id = it->second;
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
}

WorldSnapshot RefSolver::snapshot(const StateView& state, const int32_t* worlds, int32_t count) const {
    WorldSnapshot snap;
    if (!is_valid_snapshot_state_view(model_, state)) {
        return snap;
    }
    snap.step_counter = ws_.step_counter;
    snap.time = (state.time != nullptr) ? *state.time : 0.0;
    snap.previous_warm_dt = ws_.previous_warm_dt;
    snap.mass_factor_dt = ws_.mass_factor_dt;
    snap.external_pair_next_evict = ws_.external_next_evict;

    if (worlds == nullptr || count <= 0) {
        snap.world_ids.resize(static_cast<size_t>(model_.world_count));
        for (int32_t w = 0; w < model_.world_count; ++w) snap.world_ids[static_cast<size_t>(w)] = w;
    } else {
        for (int32_t i = 0; i < count; ++i) {
            if (worlds[i] >= 0 && worlds[i] < model_.world_count) {
                snap.world_ids.push_back(worlds[i]);
            }
        }
    }

    const size_t nw = snap.world_ids.size();
    snap.q.resize(nw);
    snap.qd.resize(nw);
    snap.warm_lambda.resize(nw);
    snap.warm_contact_normals.resize(nw);
    snap.position_lambda_snapshot.resize(nw);
    snap.row_lambda.resize(nw);
    snap.H.resize(nw);
    snap.L.resize(nw);
    snap.closure_broken.resize(nw);
    snap.closure_row_scale.resize(nw);
    snap.dahl_joint_strain.resize(nw);
    snap.dahl_joint_stress.resize(nw);
    snap.dahl_joint_init.resize(nw);
    snap.dahl_closure_strain.resize(nw);
    snap.dahl_closure_stress.resize(nw);
    snap.dahl_closure_init.resize(nw);
    snap.carried_body_twist.resize(nw);
    snap.carried_valid.resize(nw);
    snap.carried_expected_q.resize(nw);
    snap.carried_expected_qd.resize(nw);
    snap.friction_patch_history.resize(nw);
    snap.native_feature_slots.resize(nw);
    snap.external_pair_entries.resize(nw);
    snap.sleep_state.resize(nw);
    snap.body_parent_forces.resize(nw);
    snap.constraint_overflow.resize(nw, 0u);
    snap.pending_mass_world.resize(nw, 0u);
    snap.model_mass_keys.resize(nw);
    snap.model_frame_keys.resize(nw);

    const size_t closure_base = static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                                static_cast<size_t>(WarmLayout::kRowsPerPair);

    for (size_t row = 0; row < nw; ++row) {
        const int32_t w = snap.world_ids[row];
        int32_t q0 = 0, q1 = 0, d0 = 0, d1 = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0, j0 = 0, j1 = 0, c0 = 0, c1 = 0;
        world_coord_range(model_, w, q0, q1);
        world_dof_range(model_, w, d0, d1);
        world_art_range(model_, w, a0, a1);
        world_body_range(model_, w, b0, b1);
        world_joint_range(model_, w, j0, j1);
        world_closure_range(model_, w, c0, c1);

        if (state.q != nullptr && q1 > q0) snap.q[row].assign(state.q + q0, state.q + q1);
        if (state.qd != nullptr && d1 > d0) snap.qd[row].assign(state.qd + d0, state.qd + d1);

        const int32_t p0 = (static_cast<size_t>(w + 1) < ws_.pair_world_start.size())
            ? ws_.pair_world_start[static_cast<size_t>(w)] : 0;
        const int32_t p1 = (static_cast<size_t>(w + 1) < ws_.pair_world_start.size())
            ? ws_.pair_world_start[static_cast<size_t>(w + 1)] : 0;
        const int32_t np = std::max(p1 - p0, 0);
        const int32_t nc = std::max(c1 - c0, 0);

        snap.warm_lambda[row].resize(static_cast<size_t>(np) * WarmLayout::kRowsPerPair + static_cast<size_t>(nc) * 6u, 0.0f);
        for (int32_t p = 0; p < np; ++p) {
            const size_t src = static_cast<size_t>(p0 + p) * WarmLayout::kRowsPerPair;
            const size_t dst = static_cast<size_t>(p) * WarmLayout::kRowsPerPair;
            for (int32_t k = 0; k < WarmLayout::kRowsPerPair; ++k) {
                snap.warm_lambda[row][dst + static_cast<size_t>(k)] = ws_.warm_lambda[src + static_cast<size_t>(k)];
            }
        }
        const size_t dst_cbase = static_cast<size_t>(np) * WarmLayout::kRowsPerPair;
        for (int32_t c = 0; c < nc; ++c) {
            const size_t src = closure_base + static_cast<size_t>(c0 + c) * 6u;
            for (int32_t k = 0; k < 6; ++k) {
                snap.warm_lambda[row][dst_cbase + static_cast<size_t>(c) * 6u + static_cast<size_t>(k)] =
                    ws_.warm_lambda[src + static_cast<size_t>(k)];
            }
        }

        if (!ws_.warm_contact_normals.empty() && np > 0) {
            snap.warm_contact_normals[row].resize(static_cast<size_t>(np) * WarmLayout::kContactsPerPair);
            for (int32_t p = 0; p < np; ++p) {
                const size_t src = static_cast<size_t>(p0 + p) * WarmLayout::kContactsPerPair;
                const size_t dst = static_cast<size_t>(p) * WarmLayout::kContactsPerPair;
                for (int32_t k = 0; k < WarmLayout::kContactsPerPair; ++k) {
                    snap.warm_contact_normals[row][dst + static_cast<size_t>(k)] =
                        ws_.warm_contact_normals[src + static_cast<size_t>(k)];
                }
            }
        }

        if (static_cast<size_t>(w) < ws_.position_lambda_snapshot.size()) {
            snap.position_lambda_snapshot[row] = ws_.position_lambda_snapshot[static_cast<size_t>(w)];
        }
        if (static_cast<size_t>(w) < rows_.worlds.size()) {
            snap.row_lambda[row] = rows_.worlds[static_cast<size_t>(w)].lambda;
        }
        if (a1 > a0) {
            const int32_t l_begin = ws_.art_mat_offset[static_cast<size_t>(a0)];
            const int32_t l_end = ws_.art_mat_offset[static_cast<size_t>(a1)];
            if (l_end > l_begin) {
                snap.H[row].assign(ws_.H.begin() + l_begin, ws_.H.begin() + l_end);
                snap.L[row].assign(ws_.L.begin() + l_begin, ws_.L.begin() + l_end);
            }
        }

        if (nc > 0) {
            snap.closure_broken[row].assign(ws_.closure_broken.begin() + c0, ws_.closure_broken.begin() + c1);
            snap.closure_row_scale[row].assign(ws_.closure_row_scale.begin() + c0 * 6,
                                               ws_.closure_row_scale.begin() + c1 * 6);
        }
        if (!ws_.dahl_joint_init.empty() && j1 > j0) {
            snap.dahl_joint_strain[row].assign(ws_.dahl_joint_strain.begin() + j0, ws_.dahl_joint_strain.begin() + j1);
            snap.dahl_joint_stress[row].assign(ws_.dahl_joint_stress.begin() + j0, ws_.dahl_joint_stress.begin() + j1);
            snap.dahl_joint_init[row].assign(ws_.dahl_joint_init.begin() + j0, ws_.dahl_joint_init.begin() + j1);
        }
        if (!ws_.dahl_closure_init.empty() && nc > 0) {
            snap.dahl_closure_strain[row].assign(ws_.dahl_closure_strain.begin() + c0, ws_.dahl_closure_strain.begin() + c1);
            snap.dahl_closure_stress[row].assign(ws_.dahl_closure_stress.begin() + c0, ws_.dahl_closure_stress.begin() + c1);
            snap.dahl_closure_init[row].assign(ws_.dahl_closure_init.begin() + c0, ws_.dahl_closure_init.begin() + c1);
        }
        if (!ws_.carried_valid.empty()) {
            if (b1 > b0) {
                snap.carried_body_twist[row].assign(ws_.carried_body_twist.begin() + b0, ws_.carried_body_twist.begin() + b1);
            }
            if (a1 > a0) {
                snap.carried_valid[row].assign(ws_.carried_valid.begin() + a0, ws_.carried_valid.begin() + a1);
            }
            if (q1 > q0) {
                snap.carried_expected_q[row].assign(ws_.carried_expected_q.begin() + q0, ws_.carried_expected_q.begin() + q1);
            }
            if (d1 > d0) {
                snap.carried_expected_qd[row].assign(ws_.carried_expected_qd.begin() + d0, ws_.carried_expected_qd.begin() + d1);
            }
        }

        for (const auto& kv : ws_.friction_patch_history) {
            if (kv.first.world != w) continue;
            // Store body indices relative to world_body_start[w] so restoring into another world remaps cleanly.
            FrictionPairKey rel_key = kv.first;
            rel_key.world = 0;
            if (rel_key.body_a >= 0) rel_key.body_a -= b0;
            if (rel_key.body_b >= 0) rel_key.body_b -= b0;
            snap.friction_patch_history[row].emplace_back(rel_key, kv.second);
        }

        if (np > 0) {
            snap.native_feature_slots[row].assign(ws_.native_feature_slots.begin() + p0,
                                                  ws_.native_feature_slots.begin() + p1);
        }

        for (const auto& kv : ws_.external_pair_identity) {
            if (kv.first.world != w) continue;
            const int32_t id = kv.second;
            ExternalPairSnapshotEntry entry;
            entry.key = kv.first;
            entry.key.world = 0;
            if (id >= 0 && static_cast<size_t>(id) < ws_.external_feature_slots.size()) {
                entry.feature_slots = ws_.external_feature_slots[static_cast<size_t>(id)];
            }
            const size_t base = static_cast<size_t>(id) * WarmLayout::kRowsPerPair;
            for (int32_t k = 0; k < WarmLayout::kRowsPerPair && base + static_cast<size_t>(k) < ws_.warm_lambda.size(); ++k) {
                entry.warm_lambda[static_cast<size_t>(k)] = ws_.warm_lambda[base + static_cast<size_t>(k)];
            }
            if (!ws_.warm_contact_normals.empty()) {
                const size_t nbase = static_cast<size_t>(id) * WarmLayout::kContactsPerPair;
                for (int32_t k = 0; k < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(k) < ws_.warm_contact_normals.size(); ++k) {
                    entry.warm_normals[static_cast<size_t>(k)] = ws_.warm_contact_normals[nbase + static_cast<size_t>(k)];
                }
            }
            snap.external_pair_entries[row].push_back(entry);
        }

        if (a1 > a0) {
            snap.sleep_state[row].reserve(static_cast<size_t>(a1 - a0));
            for (int32_t art = a0; art < a1; ++art) {
                SleepArticulationState st = ws_.sleep_state[static_cast<size_t>(art)];
                if (st.island_root >= a0 && st.island_root < a1) {
                    st.island_root -= a0;
                } else {
                    st.island_root = -1;
                }
                snap.sleep_state[row].push_back(std::move(st));
            }
        }

        if (!ws_.last_body_parent_forces.empty() && b1 > b0) {
            snap.body_parent_forces[row].assign(
                ws_.last_body_parent_forces.begin() + b0,
                ws_.last_body_parent_forces.begin() + b1);
        }

        snap.constraint_overflow[row] = ws_.constraint_overflow[static_cast<size_t>(w)];
        snap.pending_mass_world[row] = (ws_.mass_factor_dt < 0.0f || ws_.pending_mass_world[static_cast<size_t>(w)] != 0)
            ? 1u : 0u;
        compute_world_model_keys(w, snap.model_mass_keys[row], snap.model_frame_keys[row]);
    }
    return snap;
}

Status RefSolver::restore(
    const WorldSnapshot& snap, StateView& state,
    const int32_t* target_worlds, int32_t count
) {
    if (!is_valid_snapshot_state_view(model_, state)) return Status::InvalidArgument;
    if (snap.world_ids.empty()) return Status::InvalidArgument;
    std::vector<int32_t> targets;
    if (target_worlds == nullptr || count <= 0) {
        targets = snap.world_ids;
    } else {
        targets.assign(target_worlds, target_worlds + count);
    }
    if (targets.empty()) return Status::Ok;
    if (targets.size() != snap.world_ids.size() && snap.world_ids.size() != 1u) {
        return Status::InvalidArgument;
    }

    std::unordered_set<int32_t> seen;
    for (int32_t tw : targets) {
        if (tw < 0 || tw >= model_.world_count || !seen.insert(tw).second) {
            return Status::InvalidArgument;
        }
    }

    // Validate topology sizes match before mutating anything.
    for (size_t i = 0; i < targets.size(); ++i) {
        const size_t src = (snap.world_ids.size() == 1u) ? 0u : i;
        const int32_t tw = targets[i];
        int32_t q0 = 0, q1 = 0, d0 = 0, d1 = 0, a0 = 0, a1 = 0, c0 = 0, c1 = 0;
        world_coord_range(model_, tw, q0, q1);
        world_dof_range(model_, tw, d0, d1);
        world_art_range(model_, tw, a0, a1);
        world_closure_range(model_, tw, c0, c1);
        if (static_cast<size_t>(q1 - q0) != snap.q[src].size() ||
            static_cast<size_t>(d1 - d0) != snap.qd[src].size() ||
            static_cast<size_t>(a1 - a0) != snap.sleep_state[src].size() ||
            static_cast<size_t>(c1 - c0) != snap.closure_broken[src].size()) {
            return Status::InvalidArgument;
        }
    }

    const bool full_restore =
        (static_cast<int32_t>(targets.size()) == model_.world_count) &&
        (static_cast<int32_t>(snap.world_ids.size()) == model_.world_count);
    if (full_restore) {
        ws_.step_counter = snap.step_counter;
        ws_.previous_warm_dt = snap.previous_warm_dt;
        ws_.mass_factor_dt = snap.mass_factor_dt;
        if (state.time != nullptr) *state.time = snap.time;
    } else if (ws_.mass_factor_dt < 0.0f) {
        // Expand global mass-matrix invalidation into per-world flags so valid restored
        // targets clear only their own pending refresh while unrelated worlds stay pending.
        std::fill(ws_.pending_mass_world.begin(), ws_.pending_mass_world.end(), uint8_t{1});
        if (snap.mass_factor_dt >= 0.0f) {
            ws_.mass_factor_dt = snap.mass_factor_dt;
        }
    }
    const int32_t step_delta = ws_.step_counter - snap.step_counter;
    const size_t closure_base = static_cast<size_t>(ws_.contact_pair_warm_capacity) *
                                static_cast<size_t>(WarmLayout::kRowsPerPair);

    for (size_t i = 0; i < targets.size(); ++i) {
        const size_t src = (snap.world_ids.size() == 1u) ? 0u : i;
        const int32_t tw = targets[i];
        int32_t q0 = 0, q1 = 0, d0 = 0, d1 = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0, j0 = 0, j1 = 0, c0 = 0, c1 = 0;
        world_coord_range(model_, tw, q0, q1);
        world_dof_range(model_, tw, d0, d1);
        world_art_range(model_, tw, a0, a1);
        world_body_range(model_, tw, b0, b1);
        world_joint_range(model_, tw, j0, j1);
        world_closure_range(model_, tw, c0, c1);

        if (state.q != nullptr && q1 > q0) {
            std::copy(snap.q[src].begin(), snap.q[src].end(), state.q + q0);
        }
        if (state.qd != nullptr && d1 > d0) {
            std::copy(snap.qd[src].begin(), snap.qd[src].end(), state.qd + d0);
        }

        // Clear existing world contact history first.
        reset_world_contact_history(tw);

        const int32_t p0 = (static_cast<size_t>(tw + 1) < ws_.pair_world_start.size())
            ? ws_.pair_world_start[static_cast<size_t>(tw)] : 0;
        const int32_t p1 = (static_cast<size_t>(tw + 1) < ws_.pair_world_start.size())
            ? ws_.pair_world_start[static_cast<size_t>(tw + 1)] : 0;
        const int32_t np = std::max(p1 - p0, 0);
        const int32_t nc = std::max(c1 - c0, 0);

        if (static_cast<size_t>(np) == snap.native_feature_slots[src].size()) {
            for (int32_t p = 0; p < np; ++p) {
                ws_.native_feature_slots[static_cast<size_t>(p0 + p)] = snap.native_feature_slots[src][static_cast<size_t>(p)];
                const size_t dst = static_cast<size_t>(p0 + p) * WarmLayout::kRowsPerPair;
                const size_t s_off = static_cast<size_t>(p) * WarmLayout::kRowsPerPair;
                for (int32_t k = 0; k < WarmLayout::kRowsPerPair; ++k) {
                    ws_.warm_lambda[dst + static_cast<size_t>(k)] = snap.warm_lambda[src][s_off + static_cast<size_t>(k)];
                }
            }
            if (!ws_.warm_contact_normals.empty() &&
                snap.warm_contact_normals[src].size() == static_cast<size_t>(np) * WarmLayout::kContactsPerPair) {
                for (int32_t p = 0; p < np; ++p) {
                    const size_t dst = static_cast<size_t>(p0 + p) * WarmLayout::kContactsPerPair;
                    const size_t s_off = static_cast<size_t>(p) * WarmLayout::kContactsPerPair;
                    for (int32_t k = 0; k < WarmLayout::kContactsPerPair; ++k) {
                        ws_.warm_contact_normals[dst + static_cast<size_t>(k)] =
                            snap.warm_contact_normals[src][s_off + static_cast<size_t>(k)];
                    }
                }
            }
        }

        const size_t src_cbase = snap.native_feature_slots[src].size() * WarmLayout::kRowsPerPair;
        for (int32_t c = 0; c < nc; ++c) {
            const size_t dst = closure_base + static_cast<size_t>(c0 + c) * 6u;
            const size_t s_off = src_cbase + static_cast<size_t>(c) * 6u;
            for (int32_t k = 0; k < 6 && s_off + static_cast<size_t>(k) < snap.warm_lambda[src].size(); ++k) {
                ws_.warm_lambda[dst + static_cast<size_t>(k)] = snap.warm_lambda[src][s_off + static_cast<size_t>(k)];
            }
        }

        if (static_cast<size_t>(tw) < ws_.position_lambda_snapshot.size() &&
            snap.position_lambda_snapshot[src].size() == ws_.position_lambda_snapshot[static_cast<size_t>(tw)].size()) {
            ws_.position_lambda_snapshot[static_cast<size_t>(tw)] = snap.position_lambda_snapshot[src];
        }
        if (static_cast<size_t>(tw) < rows_.worlds.size() &&
            snap.row_lambda[src].size() == rows_.worlds[static_cast<size_t>(tw)].lambda.size()) {
            rows_.worlds[static_cast<size_t>(tw)].lambda = snap.row_lambda[src];
        }
        bool factor_copied = true;
        if (a1 > a0) {
            const int32_t l_begin = ws_.art_mat_offset[static_cast<size_t>(a0)];
            const int32_t l_end = ws_.art_mat_offset[static_cast<size_t>(a1)];
            const size_t expected_len = static_cast<size_t>(std::max(l_end - l_begin, 0));
            if (expected_len > 0) {
                const bool has_h = src < snap.H.size() && expected_len == snap.H[src].size();
                const bool has_l = src < snap.L.size() && expected_len == snap.L[src].size();
                if (has_h) {
                    std::copy(snap.H[src].begin(), snap.H[src].end(), ws_.H.begin() + l_begin);
                }
                if (has_l) {
                    std::copy(snap.L[src].begin(), snap.L[src].end(), ws_.L.begin() + l_begin);
                }
                factor_copied = has_h && has_l;
            }
        }

        if (nc > 0) {
            std::copy(snap.closure_broken[src].begin(), snap.closure_broken[src].end(), ws_.closure_broken.begin() + c0);
            std::copy(snap.closure_row_scale[src].begin(), snap.closure_row_scale[src].end(),
                      ws_.closure_row_scale.begin() + c0 * 6);
        }
        if (!ws_.dahl_joint_init.empty() && static_cast<size_t>(j1 - j0) == snap.dahl_joint_init[src].size()) {
            std::copy(snap.dahl_joint_strain[src].begin(), snap.dahl_joint_strain[src].end(), ws_.dahl_joint_strain.begin() + j0);
            std::copy(snap.dahl_joint_stress[src].begin(), snap.dahl_joint_stress[src].end(), ws_.dahl_joint_stress.begin() + j0);
            std::copy(snap.dahl_joint_init[src].begin(), snap.dahl_joint_init[src].end(), ws_.dahl_joint_init.begin() + j0);
        }
        if (!ws_.dahl_closure_init.empty() && static_cast<size_t>(nc) == snap.dahl_closure_init[src].size()) {
            std::copy(snap.dahl_closure_strain[src].begin(), snap.dahl_closure_strain[src].end(), ws_.dahl_closure_strain.begin() + c0);
            std::copy(snap.dahl_closure_stress[src].begin(), snap.dahl_closure_stress[src].end(), ws_.dahl_closure_stress.begin() + c0);
            std::copy(snap.dahl_closure_init[src].begin(), snap.dahl_closure_init[src].end(), ws_.dahl_closure_init.begin() + c0);
        }
        if (!ws_.carried_valid.empty()) {
            if (static_cast<size_t>(b1 - b0) == snap.carried_body_twist[src].size()) {
                std::copy(snap.carried_body_twist[src].begin(), snap.carried_body_twist[src].end(), ws_.carried_body_twist.begin() + b0);
            }
            if (static_cast<size_t>(a1 - a0) == snap.carried_valid[src].size()) {
                std::copy(snap.carried_valid[src].begin(), snap.carried_valid[src].end(), ws_.carried_valid.begin() + a0);
            }
            if (static_cast<size_t>(q1 - q0) == snap.carried_expected_q[src].size()) {
                std::copy(snap.carried_expected_q[src].begin(), snap.carried_expected_q[src].end(), ws_.carried_expected_q.begin() + q0);
            }
            if (static_cast<size_t>(d1 - d0) == snap.carried_expected_qd[src].size()) {
                std::copy(snap.carried_expected_qd[src].begin(), snap.carried_expected_qd[src].end(), ws_.carried_expected_qd.begin() + d0);
            }
        }

        // Restore friction patch history with remapped world/body indices and shifted step stamp.
        for (const auto& entry : snap.friction_patch_history[src]) {
            FrictionPairKey k = entry.first;
            k.world = tw;
            if (k.body_a >= 0) k.body_a += b0;
            if (k.body_b >= 0) k.body_b += b0;
            FrictionPatchHistory hist = entry.second;
            if (hist.step > -1000000000) hist.step += step_delta;
            ws_.friction_patch_history[k] = std::move(hist);
        }

        // Restore external pair identities into free slots. When the contact shape map uses
        // global shape indices, external pair keys from another world refer to shapes owned by
        // that source world, so drop them cleanly when restoring/branching to a different world.
        const bool drop_global_external =
            model_.contact_body_of_shape_is_global && (tw != snap.world_ids[src]);
        if (!drop_global_external) {
            for (const auto& entry : snap.external_pair_entries[src]) {
                if (ws_.external_pair_identity_limit <= 0) break;
                int32_t free_id = -1;
                for (int32_t s = 0; s < ws_.external_pair_identity_limit; ++s) {
                    if (!ws_.external_pair_key_by_id[static_cast<size_t>(s)].has_value()) {
                        free_id = s;
                        break;
                    }
                }
                if (free_id < 0) break;
                ExternalPairKey k = entry.key;
                k.world = tw;
                ws_.external_pair_identity[k] = free_id;
                ws_.external_pair_key_by_id[static_cast<size_t>(free_id)] = k;
                ws_.external_feature_slots[static_cast<size_t>(free_id)] = entry.feature_slots;
                const size_t base = static_cast<size_t>(free_id) * WarmLayout::kRowsPerPair;
                for (int32_t j = 0; j < WarmLayout::kRowsPerPair && base + static_cast<size_t>(j) < ws_.warm_lambda.size(); ++j) {
                    ws_.warm_lambda[base + static_cast<size_t>(j)] = entry.warm_lambda[static_cast<size_t>(j)];
                }
                if (!ws_.warm_contact_normals.empty()) {
                    const size_t nbase = static_cast<size_t>(free_id) * WarmLayout::kContactsPerPair;
                    for (int32_t j = 0; j < WarmLayout::kContactsPerPair && nbase + static_cast<size_t>(j) < ws_.warm_contact_normals.size(); ++j) {
                        ws_.warm_contact_normals[nbase + static_cast<size_t>(j)] = entry.warm_normals[static_cast<size_t>(j)];
                    }
                }
            }
        }

        // Restore sleep state with rebased island roots.
        for (int32_t art = a0; art < a1; ++art) {
            SleepArticulationState st = snap.sleep_state[src][static_cast<size_t>(art - a0)];
            st.island_root = (st.island_root >= 0) ? (a0 + st.island_root) : art;
            ws_.sleep_state[static_cast<size_t>(art)] = std::move(st);
        }

        if (!ws_.last_body_parent_forces.empty() &&
            static_cast<size_t>(b1 - b0) == snap.body_parent_forces[src].size()) {
            std::copy(snap.body_parent_forces[src].begin(), snap.body_parent_forces[src].end(),
                      ws_.last_body_parent_forces.begin() + b0);
        }

        ws_.constraint_overflow[static_cast<size_t>(tw)] = snap.constraint_overflow[src];

        // Model compatibility checks (mass properties & link frames).
        std::vector<uint32_t> cur_mass, cur_frame;
        compute_world_model_keys(tw, cur_mass, cur_frame);
        const bool frame_mismatch = (cur_frame != snap.model_frame_keys[src]);
        const bool mass_mismatch = (cur_mass != snap.model_mass_keys[src]);
        if (frame_mismatch) {
            reset_world_contact_history(tw);
        }
        const int32_t interval = std::max<int32_t>(options_.mass_matrix_interval, 1);
        const bool dt_mismatch = (!full_restore && ws_.mass_factor_dt >= 0.0f &&
                                  snap.mass_factor_dt != ws_.mass_factor_dt);
        const bool stale =
            !factor_copied || mass_mismatch || dt_mismatch ||
            snap.pending_mass_world[src] != 0 ||
            (interval > 1 && (step_delta % interval) != 0);
        if (static_cast<size_t>(tw) < ws_.pending_mass_world.size()) {
            ws_.pending_mass_world[static_cast<size_t>(tw)] = stale ? 1u : 0u;
        }
    }

    if (ws_.mass_factor_dt < 0.0f) {
        invalidate_mass_matrix();
    } else if (!ws_.pending_mass_world.empty()) {
        bool all_pending = true;
        for (uint8_t p : ws_.pending_mass_world) {
            if (p == 0) {
                all_pending = false;
                break;
            }
        }
        if (all_pending) {
            invalidate_mass_matrix();
        }
    }
    return Status::Ok;
}

Status RefSolver::branch(
    StateView& state, int32_t source_world, const int32_t* targets, int32_t count
) {
    if (!is_valid_snapshot_state_view(model_, state)) return Status::InvalidArgument;
    if (source_world < 0 || source_world >= model_.world_count) return Status::InvalidArgument;
    if (targets == nullptr || count <= 0) return Status::Ok;

    std::vector<int32_t> filtered;
    std::unordered_set<int32_t> seen;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t tw = targets[i];
        if (tw < 0 || tw >= model_.world_count || !seen.insert(tw).second) {
            return Status::InvalidArgument;
        }
        if (tw != source_world) filtered.push_back(tw);
    }
    if (filtered.empty()) return Status::Ok;

    const WorldSnapshot one = snapshot(state, &source_world, 1);
    return restore(one, state, filtered.data(), static_cast<int32_t>(filtered.size()));
}

}  // namespace steel_ref
