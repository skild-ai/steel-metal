// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace steel_ref {

namespace {

using detail::art_of_body;
using detail::bits_to_float;
using detail::float_to_bits;
using detail::is_vec3_nonzero;
using detail::world_art_range;
using detail::world_closure_range;

// ── Sleep policy helpers (exact mirror of SleepPolicy.metal) ───────────────

inline float sleep_initial_age(float old_age, bool was_asleep, uint32_t island_flags) noexcept {
    return (was_asleep && (island_flags & kSleepPreviouslyAwake) != 0u) ? 0.0f : old_age;
}

inline bool sleep_is_supported_contact(float signed_gap) noexcept {
    return signed_gap <= 1.0e-5f;
}

inline bool sleep_motion_quiet(
    const Vec3f& linear, const Vec3f& angular, float linear_limit, float angular_limit
) noexcept {
    return length(linear) <= linear_limit && length(angular) <= angular_limit;
}

inline float sleep_material_displacement_sq_diag(
    const Vec3f& start_com, const Quatf& start_rot,
    const Vec3f& end_com, const Quatf& end_rot,
    const Vec3f& inertia_diag, float inv_mass
) noexcept {
    const Vec3f delta = end_com - start_com;
    const Quatf qa(-start_rot.x, -start_rot.y, -start_rot.z, start_rot.w);
    const Quatf& qb = end_rot;
    const Vec3f qv = qa.w * qb.imag() + qb.w * qa.imag() + cross(qa.imag(), qb.imag());
    const Vec3f chord = 2.0f * qv;
    return dot(delta, delta) + inv_mass * dot(chord, hadamard(inertia_diag, chord));
}

inline float sleep_first_order_displacement_sq_diag(
    const Vec3f& linear_vel, const Vec3f& local_angular_vel, float dt,
    const Vec3f& inertia_diag, float inv_mass
) noexcept {
    const Vec3f delta = linear_vel * dt;
    const Vec3f rot = local_angular_vel * dt;
    return dot(delta, delta) + inv_mass * dot(rot, hadamard(inertia_diag, rot));
}

inline bool sleep_displacement_quiet(float disp_sq, float thresh_sq) noexcept {
    return std::isfinite(disp_sq) && disp_sq < thresh_sq;
}

inline bool sleep_needs_support(const Vec3f& gravity, bool require_physical_support) noexcept {
    return require_physical_support || is_vec3_nonzero(gravity);
}

inline uint32_t sleep_node_flags(bool supported, bool needs_support, bool wake) noexcept {
    return ((supported || !needs_support) ? kSleepSupported : 0u) | (wake ? kSleepVetoed : 0u);
}

inline int32_t sleep_supported_node(int32_t a, int32_t b, bool touching) noexcept {
    return (touching && std::min(a, b) < 0) ? std::max(a, b) : -1;
}

inline bool sleep_can_age(uint32_t flags) noexcept {
    return (flags & kSleepVetoed) == 0u && (flags & kSleepSupported) != 0u;
}

inline float sleep_advance_age(float age, float elapsed, float limit, uint32_t flags) noexcept {
    return sleep_can_age(flags) ? std::min(age + elapsed, limit) : 0.0f;
}

inline bool sleep_is_ready(uint32_t flags) noexcept {
    return sleep_can_age(flags) && (flags & kSleepPending) == 0u;
}

}  // namespace

std::vector<SleepNodeInfo> compute_sleep_nodes(const ModelData& m) {
    std::vector<SleepNodeInfo> result(static_cast<size_t>(std::max(m.articulation_count, 0)));
    std::unordered_set<int32_t> constrained;
    if (!m.mimics.empty()) {
        for (const auto& mimic : m.mimics) {
            if (!mimic.enabled) continue;
            if (mimic.follower_dof >= 0 && static_cast<size_t>(mimic.follower_dof) < m.dof_joint.size()) {
                const int32_t fj = m.dof_joint[static_cast<size_t>(mimic.follower_dof)];
                if (fj >= 0 && static_cast<size_t>(fj) < m.joint_art.size()) {
                    constrained.insert(m.joint_art[static_cast<size_t>(fj)]);
                }
            }
            if (mimic.leader_dof >= 0 && static_cast<size_t>(mimic.leader_dof) < m.dof_joint.size()) {
                const int32_t lj = m.dof_joint[static_cast<size_t>(mimic.leader_dof)];
                if (lj >= 0 && static_cast<size_t>(lj) < m.joint_art.size()) {
                    constrained.insert(m.joint_art[static_cast<size_t>(lj)]);
                }
            }
        }
    }

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const size_t a = static_cast<size_t>(art);
        const int32_t d0 = m.art_dof_start[a];
        const int32_t d1 = d0 + m.art_dof_count[a];
        bool driven = false;
        for (int32_t d = d0; d < d1; ++d) {
            const size_t dd = static_cast<size_t>(d);
            if (m.target_ke[dd] > 0.0f || m.target_kd[dd] > 0.0f) {
                driven = true;
                break;
            }
            if (m.passive_stiffness[dd] > 0.0f) {
                const int32_t dj = (dd < m.dof_joint.size()) ? m.dof_joint[dd] : -1;
                if (dj < 0 || m.joint_type[static_cast<size_t>(dj)] != static_cast<int32_t>(JointType::Cable)) {
                    driven = true;
                    break;
                }
            }
        }
        const bool prescribed = (a < m.art_is_kinematic.size()) && (m.art_is_kinematic[a] != 0);
        const bool fixed_boundary = prescribed || (d0 == d1);
        const int32_t j0 = m.art_joint_start[a];
        const int32_t j1 = m.art_joint_start[a + 1];
        const int32_t root = (j0 < j1) ? m.joint_type[static_cast<size_t>(j0)]
                                       : static_cast<int32_t>(JointType::Fixed);
        const bool eligible = !fixed_boundary && !driven && (constrained.find(art) == constrained.end());
        uint32_t support = (root != static_cast<int32_t>(JointType::Free)) ? 1u : 0u;
        if (fixed_boundary) support |= 2u;
        if (root == static_cast<int32_t>(JointType::Fixed)) support |= 4u;
        result[a] = SleepNodeInfo{eligible, support};
    }
    return result;
}

void wake_bodies(
    const ModelData& m, Workspace& ws,
    const int32_t* bodies, int32_t count,
    uint32_t hold_steps
) {
    if (bodies == nullptr || count <= 0 || ws.sleep_state.empty()) return;
    std::unordered_set<int32_t> owners;
    owners.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const int32_t b = bodies[i];
        const int32_t art = art_of_body(m, b);
        if (art >= 0 && static_cast<size_t>(art) < ws.sleep_state.size()) {
            owners.insert(art);
        }
    }
    if (owners.empty()) return;

    std::unordered_set<int32_t> roots;
    for (int32_t art : owners) {
        const auto& st = ws.sleep_state[static_cast<size_t>(art)];
        if (st.asleep != 0 && st.island_root >= 0) {
            roots.insert(st.island_root);
        }
    }

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        auto& st = ws.sleep_state[static_cast<size_t>(art)];
        const bool match = (owners.find(art) != owners.end()) ||
                           (st.asleep != 0 && roots.find(st.island_root) != roots.end());
        if (!match) continue;
        st.quiet_steps = 0;
        st.hold_steps = std::max(st.hold_steps, hold_steps);
        st.asleep = 0;
        st.has_quiet_pose = 0;
        st.quiet_poses.clear();
    }
}

void wake_worlds(
    const ModelData& m, Workspace& ws,
    const uint8_t* world_mask,
    uint32_t hold_steps
) {
    if (ws.sleep_state.empty()) return;
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const int32_t w = m.art_world[static_cast<size_t>(art)];
        if (world_mask != nullptr && world_mask[w] == 0) continue;
        auto& st = ws.sleep_state[static_cast<size_t>(art)];
        st.quiet_steps = 0;
        st.hold_steps = std::max(st.hold_steps, hold_steps);
        st.asleep = 0;
        st.has_quiet_pose = 0;
        st.quiet_poses.clear();
    }
}

void update_sleep_islands(
    const ModelData& m, const Options& opt,
    const StateView& state, float dt,
    Workspace& ws, const RowStorage& rows
) {
    const size_t na = static_cast<size_t>(std::max(m.articulation_count, 0));
    if (ws.sleep_state.size() != na) {
        ws.sleep_state.assign(na, SleepArticulationState{});
    }
    if (na == 0) return;

    const bool use_time = (opt.sleep_quiet_time >= 0.0f);
    const float elapsed = opt.sleep_enabled ? (use_time ? dt : 1.0f) : 0.0f;
    const float limit = use_time ? opt.sleep_quiet_time
                                 : static_cast<float>(std::max<int32_t>(1, opt.sleep_steps));

    if (!opt.sleep_enabled || !(elapsed > 0.0f) || !std::isfinite(elapsed)) {
        for (int32_t art = 0; art < m.articulation_count; ++art) {
            auto& st = ws.sleep_state[static_cast<size_t>(art)];
            st.quiet_steps = 0;
            st.hold_steps = 0;
            st.asleep = 0;
            st.has_quiet_pose = 0;
            st.island_root = art;
            st.quiet_poses.clear();
        }
        return;
    }

    const std::vector<SleepNodeInfo> nodes = compute_sleep_nodes(m);
    const float motion_thresh_sq = (opt.sleep_motion_threshold > 0.0f)
        ? (opt.sleep_motion_threshold * opt.sleep_motion_threshold) : 0.0f;

    std::vector<int32_t> uf_parent(na, 0);
    std::vector<uint32_t> uf_flags(na, 0u);

    auto find_root = [&](int32_t art) noexcept -> int32_t {
        while (uf_parent[static_cast<size_t>(art)] != art) {
            uf_parent[static_cast<size_t>(art)] =
                uf_parent[static_cast<size_t>(uf_parent[static_cast<size_t>(art)])];
            art = uf_parent[static_cast<size_t>(art)];
        }
        return art;
    };

    auto union_arts = [&](int32_t a, int32_t b) noexcept {
        const int32_t ra = find_root(a);
        const int32_t rb = find_root(b);
        if (ra != rb) {
            uf_parent[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
        }
    };

    // Group step_contacts by world once so per-world loop is O(contacts + arts + closures).
    std::vector<std::vector<size_t>> contacts_by_world(static_cast<size_t>(std::max(m.world_count, 1)));
    for (size_t i = 0; i < ws.step_contacts.size(); ++i) {
        const int32_t w = ws.step_contacts[i].world;
        if (w >= 0 && static_cast<size_t>(w) < contacts_by_world.size()) {
            contacts_by_world[static_cast<size_t>(w)].push_back(i);
        }
    }

    const float closure_pos_tol = std::max(1.0e-4f, opt.sleep_linear_speed * dt);
    const float closure_pos_tol_sq = closure_pos_tol * closure_pos_tol;
    const float closure_ang_tol = std::max(1.0e-3f, opt.sleep_angular_speed * dt);
    const float closure_ang_tol_sq = closure_ang_tol * closure_ang_tol;

    const float* velocity = state.qd;

    for (int32_t w = 0; w < m.world_count; ++w) {
        int32_t a0 = 0, a1 = 0;
        world_art_range(m, w, a0, a1);

        // 1. Initialize union-find components (preserving previously sleeping islands).
        for (int32_t art = a0; art < a1; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (m.art_world[ai] != w) continue;
            auto& st = ws.sleep_state[ai];
            const bool inactive = (ai < ws.art_active.size() && ws.art_active[ai] == 0);
            const bool was_asleep = !inactive && (st.asleep != 0);
            const int32_t prev = st.island_root;
            const bool keep_parent = was_asleep && prev >= a0 && prev <= art;
            uf_parent[ai] = keep_parent ? prev : art;
            uf_flags[ai] = was_asleep ? kSleepSupported : kSleepPreviouslyAwake;
            if (inactive) {
                st.quiet_steps = 0;
                st.hold_steps = 0;
                st.asleep = 0;
            }
        }

        // 2. Apply contact island edges & support flags.
        auto apply_contact_edge = [&](int32_t body_a, int32_t body_b, bool supported,
                                      const Vec3f& rot_a, const Vec3f& rot_b) {
            int32_t a = body_a >= 0 ? art_of_body(m, body_a) : -1;
            int32_t b = body_b >= 0 ? art_of_body(m, body_b) : -1;
            const int32_t endpoints[2] = {a, b};
            for (int side = 0; side < 2; ++side) {
                const int32_t art = endpoints[side];
                const int32_t other = endpoints[1 - side];
                if (art < 0 || (nodes[static_cast<size_t>(art)].support_flags & 2u) == 0u) continue;
                if (other >= 0 && velocity != nullptr) {
                    const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
                    const int32_t d1 = d0 + m.art_dof_count[static_cast<size_t>(art)];
                    for (int32_t d = d0; d < d1; ++d) {
                        if (velocity[d] != 0.0f) {
                            uf_flags[static_cast<size_t>(other)] |= kSleepVetoed;
                            break;
                        }
                    }
                }
                if (side == 0) a = -1; else b = -1;
            }
            const int32_t sup = sleep_supported_node(a, b, supported);
            if (sup >= 0) uf_flags[static_cast<size_t>(sup)] |= kSleepSupported;
            if (a >= 0 && is_vec3_nonzero(rot_b)) uf_flags[static_cast<size_t>(a)] |= kSleepVetoed;
            if (b >= 0 && is_vec3_nonzero(rot_a)) uf_flags[static_cast<size_t>(b)] |= kSleepVetoed;
            if (a >= 0 && b >= 0) union_arts(a, b);
        };

        const auto& world_contacts = contacts_by_world[static_cast<size_t>(w)];
        if (!world_contacts.empty()) {
            for (size_t ci : world_contacts) {
                const ContactPoint& cp = ws.step_contacts[ci];
                const float signed_gap = dot(cp.point_b - cp.point_a, cp.normal);
                const bool supported = sleep_is_supported_contact(signed_gap);
                apply_contact_edge(cp.body_a, cp.body_b, supported, cp.motion_a.angular, cp.motion_b.angular);
            }
        } else if (static_cast<size_t>(w) < rows.worlds.size()) {
            // Fallback when step_contacts wasn't populated (e.g. row-level unit tests).
            const WorldRows& wr = rows.worlds[static_cast<size_t>(w)];
            for (int32_t i = 0; i < wr.count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (wr.type[idx] != RowType::Contact) continue;
                const bool supported = sleep_is_supported_contact(wr.phi[idx]);
                apply_contact_edge(wr.obs_body_a[idx], wr.obs_body_b[idx], supported, Vec3f::zero(), Vec3f::zero());
            }
        }

        // 3. Apply loop closures (matching steel_sleep_apply_closures).
        int32_t c0 = 0, c1 = 0;
        world_closure_range(m, w, c0, c1);
        for (int32_t c = c0; c < c1; ++c) {
            const size_t ci = static_cast<size_t>(c);
            if (!m.closure_is_initially_enabled(c)) continue;
            if (ci < ws.closure_broken.size() && ws.closure_broken[ci] != 0) continue;
            const int32_t body_a = m.closure_body_a[ci];
            const int32_t body_b = m.closure_body_b[ci];
            int32_t a = body_a >= 0 ? art_of_body(m, body_a) : -1;
            int32_t b = body_b >= 0 ? art_of_body(m, body_b) : -1;

            bool veto = false;
            if (ci < m.closure_target_linear.size() && is_vec3_nonzero(m.closure_target_linear[ci])) veto = true;
            if (ci < m.closure_target_angular.size() && is_vec3_nonzero(m.closure_target_angular[ci])) veto = true;
            if (!veto) {
                const Vec3f p_a = (body_a >= 0)
                    ? ws.body_q[static_cast<size_t>(body_a)].point(m.closure_r_a[ci])
                    : m.closure_r_a[ci];
                const Vec3f p_b = (body_b >= 0)
                    ? ws.body_q[static_cast<size_t>(body_b)].point(m.closure_r_b[ci])
                    : m.closure_r_b[ci];
                const Vec3f dp = p_b - p_a;
                if (dot(dp, dp) > closure_pos_tol_sq) {
                    veto = true;
                } else {
                    const bool is_hinge = (ci < m.closure_hinge_axis_a.size()) &&
                                          is_vec3_nonzero(m.closure_hinge_axis_a[ci]);
                    const bool is_weld = !is_hinge && (ci < m.closure_lock_rot.size()) &&
                                         (m.closure_lock_rot[ci] != 0);
                    const Quatf q_a = (body_a >= 0) ? ws.body_q[static_cast<size_t>(body_a)].rot : Quatf::identity();
                    const Quatf q_b = (body_b >= 0) ? ws.body_q[static_cast<size_t>(body_b)].rot : Quatf::identity();
                    if (is_weld) {
                        const Quatf q_err = q_b * (q_a * m.closure_rest_rot[ci]).conjugate();
                        if (4.0f * length_sq(q_err.imag()) > closure_ang_tol_sq) veto = true;
                    } else if (is_hinge) {
                        const Vec3f ax_a = q_a.act(m.closure_hinge_axis_a[ci]);
                        const Vec3f ax_b = q_b.act(m.closure_hinge_axis_b[ci]);
                        if (dot(ax_a, ax_b) < 0.0f || length_sq(cross(ax_a, ax_b)) > closure_ang_tol_sq) {
                            veto = true;
                        }
                    }
                }
            }
            if (veto) {
                if (a >= 0) uf_flags[static_cast<size_t>(a)] |= kSleepVetoed;
                if (b >= 0) uf_flags[static_cast<size_t>(b)] |= kSleepVetoed;
            }
            if (a < 0 && b >= 0) {
                uf_flags[static_cast<size_t>(b)] |= kSleepSupported;
            } else if (b < 0 && a >= 0) {
                uf_flags[static_cast<size_t>(a)] |= kSleepSupported;
            } else if (a >= 0 && b >= 0) {
                const int32_t endpoints[2] = {a, b};
                for (int side = 0; side < 2; ++side) {
                    const int32_t art = endpoints[side];
                    const int32_t other = endpoints[1 - side];
                    if (art < 0 || (nodes[static_cast<size_t>(art)].support_flags & 2u) == 0u) continue;
                    if (other >= 0) {
                        if (velocity != nullptr) {
                            const int32_t d0 = m.art_dof_start[static_cast<size_t>(art)];
                            const int32_t d1 = d0 + m.art_dof_count[static_cast<size_t>(art)];
                            for (int32_t d = d0; d < d1; ++d) {
                                if (velocity[d] != 0.0f) {
                                    uf_flags[static_cast<size_t>(other)] |= kSleepVetoed;
                                    break;
                                }
                            }
                        }
                        uf_flags[static_cast<size_t>(other)] |= kSleepSupported;
                    }
                    if (side == 0) a = -1; else b = -1;
                }
                if (a >= 0 && b >= 0 && a != b) union_arts(a, b);
            }
        }

        // 4. Per-articulation motion & control quietness check -> fold into island root.
        for (int32_t art = a0; art < a1; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (m.art_world[ai] != w) continue;
            if (ai < ws.art_active.size() && ws.art_active[ai] == 0) continue;

            auto& st = ws.sleep_state[ai];
            const Vec3f gravity = ws.gravity_for_art(art);
            const bool needs_support = sleep_needs_support(gravity, opt.sleep_requires_physical_support);
            bool quiet = nodes[ai].eligible && (st.hold_steps == 0u);

            if (quiet && state.applied_tau != nullptr) {
                const int32_t d0 = m.art_dof_start[ai];
                const int32_t d1 = d0 + m.art_dof_count[ai];
                for (int32_t d = d0; d < d1; ++d) {
                    if (state.applied_tau[d] != 0.0f) {
                        quiet = false;
                        break;
                    }
                }
            }

            const int32_t j_start = m.art_joint_start[ai];
            const int32_t j_end = m.art_joint_start[ai + 1];
            Vec3f prev_v = Vec3f::zero();
            Vec3f prev_w = Vec3f::zero();
            int32_t prev_j = -1;

            for (int32_t j = j_start; quiet && j < j_end; ++j) {
                const int32_t b = m.joint_child[static_cast<size_t>(j)];
                const size_t bi = static_cast<size_t>(b);
                if (state.body_wrenches != nullptr) {
                    const int32_t off = b * 6;
                    if (state.body_wrenches[off + 0] != 0.0f || state.body_wrenches[off + 1] != 0.0f ||
                        state.body_wrenches[off + 2] != 0.0f || state.body_wrenches[off + 3] != 0.0f ||
                        state.body_wrenches[off + 4] != 0.0f || state.body_wrenches[off + 5] != 0.0f) {
                        quiet = false;
                        break;
                    }
                }

                Vec3f v = Vec3f::zero();
                Vec3f ang_w = Vec3f::zero();
                const int32_t parent_j = m.joint_ancestor[static_cast<size_t>(j)];
                if (j == j_start || parent_j < j_start) {
                    v = Vec3f::zero();
                    ang_w = Vec3f::zero();
                } else if (parent_j == prev_j) {
                    v = prev_v;
                    ang_w = prev_w;
                } else {
                    for (int32_t p = parent_j; p >= j_start; p = m.joint_ancestor[static_cast<size_t>(p)]) {
                        for (int32_t d = m.joint_qd_start[static_cast<size_t>(p)];
                             d < m.joint_qd_start[static_cast<size_t>(p + 1)]; ++d) {
                            const float rate = velocity != nullptr ? velocity[d] : 0.0f;
                            v += ws.joint_s[static_cast<size_t>(d)].lin * rate;
                            ang_w += ws.joint_s[static_cast<size_t>(d)].ang * rate;
                        }
                    }
                }
                for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                     d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                    const float rate = velocity != nullptr ? velocity[d] : 0.0f;
                    v += ws.joint_s[static_cast<size_t>(d)].lin * rate;
                    ang_w += ws.joint_s[static_cast<size_t>(d)].ang * rate;
                }
                prev_v = v;
                prev_w = ang_w;
                prev_j = j;

                v += cross(ang_w, ws.body_com_world[bi] - ws.art_origin[ai]);
                if (!std::isfinite(dot(v, v)) || !std::isfinite(dot(ang_w, ang_w))) {
                    quiet = false;
                } else if (motion_thresh_sq > 0.0f && m.body_mass[bi] > 0.0f) {
                    const float inv_mass = 1.0f / m.body_mass[bi];
                    const Vec3f& inertia_diag = m.body_inertia[bi];
                    const size_t local_j = static_cast<size_t>(j - j_start);
                    float disp_sq = 0.0f;
                    if (st.has_quiet_pose != 0 && local_j < st.quiet_poses.size()) {
                        const Transformf& ref = st.quiet_poses[local_j];
                        disp_sq = sleep_material_displacement_sq_diag(
                            ref.pos, ref.rot, ws.body_com_world[bi], ws.body_q[bi].rot,
                            inertia_diag, inv_mass);
                    } else {
                        const Vec3f local_w = ws.body_q[bi].rot.act_inv(ang_w);
                        disp_sq = sleep_first_order_displacement_sq_diag(
                            v, local_w, dt, inertia_diag, inv_mass);
                    }
                    quiet = sleep_displacement_quiet(disp_sq, motion_thresh_sq);
                } else {
                    quiet = sleep_motion_quiet(v, ang_w, opt.sleep_linear_speed, opt.sleep_angular_speed);
                }
            }

            if (st.hold_steps > 0u) --st.hold_steps;
            const bool root_supported =
                (nodes[ai].support_flags & (opt.sleep_requires_physical_support ? 4u : 1u)) != 0u;
            const uint32_t art_flags = sleep_node_flags(root_supported, needs_support, !quiet);
            const uint32_t combined = uf_flags[ai] | art_flags;
            uf_flags[static_cast<size_t>(find_root(art))] |= combined;
        }

        // 5. Advance quiet age and update reference quiet poses.
        for (int32_t art = a0; art < a1; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (m.art_world[ai] != w) continue;
            auto& st = ws.sleep_state[ai];
            if (ai < ws.art_active.size() && ws.art_active[ai] == 0) {
                st.quiet_steps = 0;
                continue;
            }
            const int32_t root = find_root(art);
            const uint32_t root_flags = uf_flags[static_cast<size_t>(root)];
            const float old_age = bits_to_float(st.quiet_steps);
            const float age = sleep_initial_age(old_age, st.asleep != 0, root_flags);
            const float next = sleep_advance_age(age, elapsed, limit, root_flags);
            st.quiet_steps = float_to_bits(next);

            if (motion_thresh_sq > 0.0f) {
                const int32_t j_start = m.art_joint_start[ai];
                const int32_t j_end = m.art_joint_start[ai + 1];
                const size_t nj = static_cast<size_t>(std::max(j_end - j_start, 0));
                if (next == 0.0f || st.has_quiet_pose == 0 || st.quiet_poses.size() != nj) {
                    st.quiet_poses.resize(nj);
                    for (int32_t j = j_start; j < j_end; ++j) {
                        const int32_t b = m.joint_child[static_cast<size_t>(j)];
                        st.quiet_poses[static_cast<size_t>(j - j_start)] = Transformf(
                            ws.body_com_world[static_cast<size_t>(b)],
                            ws.body_q[static_cast<size_t>(b)].rot);
                    }
                    st.has_quiet_pose = 1;
                }
            }
            if (next < limit) {
                uf_flags[static_cast<size_t>(root)] |= kSleepPending;
            }
        }

        // 6. Commit island root and asleep flag.
        for (int32_t art = a0; art < a1; ++art) {
            const size_t ai = static_cast<size_t>(art);
            if (m.art_world[ai] != w) continue;
            auto& st = ws.sleep_state[ai];
            const bool inactive = (ai < ws.art_active.size() && ws.art_active[ai] == 0);
            const int32_t root = find_root(art);
            st.island_root = root;
            st.asleep = (!inactive && sleep_is_ready(uf_flags[static_cast<size_t>(root)])) ? 1u : 0u;
        }
    }
}

std::vector<uint8_t> RefSolver::body_awake() const {
    std::vector<uint8_t> out(static_cast<size_t>(std::max(model_.body_count, 0)), 1u);
    if (!options_.sleep_enabled) return out;
    for (int32_t j = 0; j < model_.joint_count; ++j) {
        const int32_t b = model_.joint_child[static_cast<size_t>(j)];
        const int32_t art = model_.joint_art[static_cast<size_t>(j)];
        if (b >= 0 && static_cast<size_t>(b) < out.size()) {
            out[static_cast<size_t>(b)] = ws_.art_is_asleep(art) ? 0u : 1u;
        }
    }
    return out;
}

void RefSolver::wake_bodies(const int32_t* bodies, int32_t count, uint32_t hold_steps) {
    if (!options_.sleep_enabled) return;
    steel_ref::wake_bodies(model_, ws_, bodies, count, hold_steps);
}

void RefSolver::wake_worlds(const uint8_t* world_mask, uint32_t hold_steps) {
    if (!options_.sleep_enabled) return;
    steel_ref::wake_worlds(model_, ws_, world_mask, hold_steps);
}

}  // namespace steel_ref
