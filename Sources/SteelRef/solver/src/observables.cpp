// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/runtime/observables.hpp"
#include "steel_ref/runtime/sleep.hpp"
#include "steel_ref/runtime/solver.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace steel_ref {

namespace {

using detail::art_of_body;
using detail::joint_of_body;

struct ResolvedContactId {
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    uint32_t feature = 0;
};

inline ResolvedContactId resolve_contact_identity(
    int32_t a, int32_t b, uint32_t feature, const std::vector<int32_t>& sources
) noexcept {
    if (sources.empty()) return {a, b, feature};
    const int32_t sa = (a >= 0 && static_cast<size_t>(a) < sources.size())
        ? sources[static_cast<size_t>(a)] : a;
    const int32_t sb = (b >= 0 && static_cast<size_t>(b) < sources.size())
        ? sources[static_cast<size_t>(b)] : b;
    uint32_t code = feature;
    if (sa != a) code ^= static_cast<uint32_t>(a) * 0x9e3779b1u;
    if (sb != b) code ^= static_cast<uint32_t>(b) * 0x85ebca6bu;
    return {sa, sb, code};
}

inline bool is_body_load_row(RowType t) noexcept {
    return t == RowType::Contact || t == RowType::Friction ||
           t == RowType::Rolling || t == RowType::Spin || t == RowType::Torsion;
}

inline bool is_pure_couple_row(RowType t) noexcept {
    return t == RowType::Rolling || t == RowType::Spin || t == RowType::Torsion;
}

struct ContactKey4 {
    int32_t w = 0, a = 0, b = 0, f = 0;
    bool operator==(const ContactKey4& o) const noexcept {
        return w == o.w && a == o.a && b == o.b && f == o.f;
    }
};

struct ContactKey4Hash {
    size_t operator()(const ContactKey4& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.w));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.a);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.b);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.f);
        return static_cast<size_t>(h);
    }
};

}  // namespace

void compute_contact_forces(
    const ModelData& m, float dt, Workspace& ws, const RowStorage& rows
) {
    ws.last_contact_forces.clear();
    if (!(dt > 0.0f) || !std::isfinite(dt)) {
        ws.last_obs_dt = 0.0f;
        return;
    }
    ws.last_obs_dt = dt;
    const float inv_dt = 1.0f / dt;
    const int32_t n_worlds = std::min(m.world_count, static_cast<int32_t>(rows.worlds.size()));

    for (int32_t w = 0; w < n_worlds; ++w) {
        const WorldRows& wr = rows.worlds[static_cast<size_t>(w)];
        std::vector<int32_t> index_of_row(static_cast<size_t>(std::max(wr.count, 0)), -1);
        for (int32_t i = 0; i < wr.count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const RowType t = wr.type[idx];
            if (t == RowType::Contact) {
                const int32_t body_a = wr.obs_body_a[idx];
                const int32_t body_b = wr.obs_body_b[idx];
                int32_t raw_sa = wr.obs_shape_a[idx];
                int32_t raw_sb = wr.obs_shape_b[idx];
                if (raw_sa < 0 && raw_sb < 0) {
                    raw_sa = m.built_in_shape_id(body_a);
                    raw_sb = m.built_in_shape_id(body_b);
                }
                const ResolvedContactId cid = resolve_contact_identity(
                    raw_sa, raw_sb, wr.obs_feature[idx], m.contact_shape_sources);
                const Vec3f dir = wr.obs_dir[idx];
                ContactForce cf;
                cf.world = w;
                cf.body_a = body_a;
                cf.body_b = std::max<int32_t>(body_b, -1);
                cf.shape_a = cid.shape_a;
                cf.shape_b = cid.shape_b;
                cf.feature = cid.feature;
                cf.point = 0.5f * (wr.obs_point_a[idx] + wr.obs_point_b[idx]);
                cf.normal = -dir;
                cf.wrench.force = dir * (wr.lambda[idx] * inv_dt);
                cf.wrench.torque = Vec3f::zero();
                index_of_row[idx] = static_cast<int32_t>(ws.last_contact_forces.size());
                ws.last_contact_forces.push_back(cf);
            } else if (t == RowType::Friction) {
                const int32_t p = wr.parent[idx];
                if (p >= 0 && p < wr.count && index_of_row[static_cast<size_t>(p)] >= 0) {
                    const int32_t out_idx = index_of_row[static_cast<size_t>(p)];
                    ws.last_contact_forces[static_cast<size_t>(out_idx)].wrench.force +=
                        wr.obs_dir[idx] * (wr.lambda[idx] * inv_dt);
                }
            }
        }
    }
}

void compute_body_parent_forces(
    const ModelData& m, const Options& /*opt*/, const StateView& state,
    float dt, Workspace& ws, const RowStorage& rows
) {
    const size_t nb = static_cast<size_t>(std::max(m.body_count, 0));
    if (ws.last_body_parent_forces.size() != nb) {
        ws.last_body_parent_forces.assign(nb, SpatialForce{});
    }
    if (!(dt > 0.0f) || !std::isfinite(dt) || nb == 0) return;

    const float inv_dt = 1.0f / dt;
    const float step = std::max(dt, 0.0f);
    const float lin_rate = std::max(m.authored_linear_damping, 0.0f);
    const float ang_rate = std::max(m.authored_angular_damping, 0.0f);
    const float max_rate = std::max(lin_rate, m.authored_angular_damping);
    const float damping_time = ops::drag_integration_time<float>(max_rate, step);
    const float linear_scale = 1.0f + damping_time * lin_rate;
    const float angular_scale = 1.0f + damping_time * ang_rate;

    std::vector<SpatialVecf> body_acc(nb, SpatialVecf::zero());
    std::vector<Vec3f> load_f(nb, Vec3f::zero());
    std::vector<Vec3f> load_t(nb, Vec3f::zero());

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const size_t ai = static_cast<size_t>(art);
        if (ai < ws.art_active.size() && ws.art_active[ai] == 0) continue;
        // A sleeping articulation retains its last published wrenches.
        if (ws.art_is_asleep(art)) continue;

        const int32_t j_start = m.art_joint_start[ai];
        const int32_t j_end = m.art_joint_start[ai + 1];
        const Vec3f origin = ws.art_origin[ai];

        // 1. Spatial acceleration about articulation origin from solved qdd.
        for (int32_t j = j_start; j < j_end; ++j) {
            const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            SpatialVecf acc = (parent >= 0) ? body_acc[static_cast<size_t>(parent)] : SpatialVecf::zero();
            for (int32_t d = m.joint_qd_start[static_cast<size_t>(j)];
                 d < m.joint_qd_start[static_cast<size_t>(j + 1)]; ++d) {
                const size_t dd = static_cast<size_t>(d);
                const float qdd = (ws.v_out[dd] - ws.qd_work[dd]) * inv_dt;
                acc += qdd * ws.joint_s[dd];
            }
            body_acc[static_cast<size_t>(child)] = acc;
        }

        // 2. Each body's inertial + bias load at its COM (excluding body_wrenches on kinematic bodies).
        for (int32_t j = j_start; j < j_end; ++j) {
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            const size_t ci = static_cast<size_t>(child);
            const Vec3f com = ws.body_com_world[ci] - origin;
            const Vec3f alpha = body_acc[ci].ang;
            const Quatf& rot = ws.body_q[ci].rot;
            const Vec3f inertial = rot.act(hadamard(m.body_inertia[ci], rot.act_inv(alpha)));
            Vec3f bias_f = ws.body_bias[ci].lin;
            Vec3f bias_t = ws.body_bias[ci].ang;
            if (state.body_wrenches != nullptr && m.body_kinematic[ci] != 0) {
                const int32_t off = child * 6;
                bias_f += Vec3f(state.body_wrenches[off + 0], state.body_wrenches[off + 1], state.body_wrenches[off + 2]);
                bias_t += Vec3f(state.body_wrenches[off + 3], state.body_wrenches[off + 4], state.body_wrenches[off + 5]);
            }
            const float m_eff = m.body_mass[ci] * linear_scale;
            load_f[ci] = m_eff * (body_acc[ci].lin + cross(alpha, com)) + bias_f;
            load_t[ci] = angular_scale * inertial + bias_t;
        }

        // 3. Subtract Cartesian contact/friction/rolling/spin/torsion loads acting on this articulation.
        const int32_t world = m.art_world[ai];
        if (world >= 0 && static_cast<size_t>(world) < rows.worlds.size()) {
            const WorldRows& wr = rows.worlds[static_cast<size_t>(world)];
            for (int32_t i = 0; i < wr.count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const RowType t = wr.type[idx];
                const float lam = wr.lambda[idx];
                if (!is_body_load_row(t) || lam == 0.0f) continue;
                const bool pure_couple = is_pure_couple_row(t);
                const Vec3f base_load = (lam * inv_dt) * wr.obs_dir[idx];
                for (int side = 0; side < 2; ++side) {
                    const int32_t body = (side == 0) ? wr.obs_body_a[idx] : wr.obs_body_b[idx];
                    if (body < 0 || art_of_body(m, body) != art) continue;
                    const Vec3f load = (side == 0) ? base_load : -base_load;
                    const size_t bi = static_cast<size_t>(body);
                    if (pure_couple) {
                        load_t[bi] -= load;
                    } else {
                        const Vec3f& pt = (side == 0) ? wr.obs_point_a[idx] : wr.obs_point_b[idx];
                        const Vec3f com_local = ws.body_com_world[bi] - origin;
                        const Vec3f lever = (pt - origin) - com_local;
                        load_f[bi] -= load;
                        load_t[bi] -= cross(lever, load);
                    }
                }
            }
        }

        // 4. Child-to-parent subtree accumulation and COM moment transfer.
        for (int32_t j = j_end - 1; j >= j_start; --j) {
            const int32_t parent = m.joint_parent[static_cast<size_t>(j)];
            const int32_t child = m.joint_child[static_cast<size_t>(j)];
            const size_t ci = static_cast<size_t>(child);
            const Vec3f force = load_f[ci];
            const Vec3f torque = load_t[ci];
            ws.last_body_parent_forces[ci] = SpatialForce{force, torque};
            if (parent >= 0) {
                const size_t pi = static_cast<size_t>(parent);
                const Vec3f lever = (ws.body_com_world[ci] - origin) - (ws.body_com_world[pi] - origin);
                load_f[pi] += force;
                load_t[pi] += torque + cross(lever, force);
            }
        }
    }
}

std::vector<SpatialForce> indexed_contact_forces(
    const std::vector<ContactForce>& forces,
    const int32_t* keys_xyzw, int32_t count
) {
    if (keys_xyzw == nullptr || count <= 0) return {};
    std::unordered_map<ContactKey4, Vec3f, ContactKey4Hash> table;
    table.reserve(forces.size() * 2u + 1u);
    for (const auto& cf : forces) {
        const ContactKey4 key{cf.world, cf.shape_a, cf.shape_b, static_cast<int32_t>(cf.feature)};
        auto it = table.find(key);
        if (it == table.end()) {
            table.emplace(key, cf.wrench.force);
        } else {
            it->second += cf.wrench.force;
        }
    }
    std::vector<SpatialForce> out(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const ContactKey4 key{
            keys_xyzw[i * 4 + 0], keys_xyzw[i * 4 + 1],
            keys_xyzw[i * 4 + 2], keys_xyzw[i * 4 + 3]};
        auto it = table.find(key);
        if (it != table.end()) {
            out[static_cast<size_t>(i)] = SpatialForce{it->second, Vec3f::zero()};
        } else {
            const ContactKey4 rev{key.w, key.b, key.a, key.f};
            auto rit = table.find(rev);
            if (rit != table.end()) {
                out[static_cast<size_t>(i)] = SpatialForce{-rit->second, Vec3f::zero()};
            }
        }
    }
    return out;
}

std::vector<BodyState> RefSolver::world_body_states(const StateView& state) {
    if (state.coord_count != model_.coord_count || state.dof_count != model_.dof_count ||
        (model_.coord_count > 0 && state.q == nullptr) ||
        (model_.dof_count > 0 && state.qd == nullptr)) {
        return {};
    }
    update_body_motion(state);
    std::vector<BodyState> out(static_cast<size_t>(std::max(model_.body_count, 0)));
    for (int32_t b = 0; b < model_.body_count; ++b) {
        const size_t bi = static_cast<size_t>(b);
        const int32_t art = art_of_body(model_, b);
        Transformf pose = ws_.body_q[bi];
        if (bi < model_.authored_body_rotation.size()) {
            const Quatf& r = model_.authored_body_rotation[bi];
            if (r.x != 0.0f || r.y != 0.0f || r.z != 0.0f || r.w != 1.0f) {
                pose.rot = (pose.rot * r.conjugate()).normalized();
            }
        }
        const SpatialVecf& vel = ws_.body_v[bi];
        const Vec3f origin = (art >= 0) ? ws_.art_origin[static_cast<size_t>(art)] : Vec3f::zero();
        out[bi] = BodyState{
            pose,
            vel.lin + cross(vel.ang, pose.pos - origin),
            vel.ang
        };
    }
    return out;
}

void RefSolver::apply_point_spring(
    int32_t body, const Vec3f& local_anchor, const Vec3f& world_target,
    float stiffness, float damping,
    const StateView& state, float* applied_tau
) {
    if (body < 0 || body >= model_.body_count || applied_tau == nullptr) return;
    if (state.coord_count != model_.coord_count || state.dof_count != model_.dof_count ||
        (model_.coord_count > 0 && state.q == nullptr) ||
        (model_.dof_count > 0 && state.qd == nullptr)) {
        return;
    }
    update_body_motion(state);
    const size_t bi = static_cast<size_t>(body);
    const Vec3f point = ws_.body_q[bi].point(local_anchor);
    int32_t joint = joint_of_body(model_, body);
    if (joint < 0) return;
    const int32_t art = model_.joint_art[static_cast<size_t>(joint)];
    const Vec3f origin = ws_.art_origin[static_cast<size_t>(art)];
    const Vec3f rel = point - origin;
    const SpatialVecf& v = ws_.body_v[bi];
    const Vec3f point_vel = v.lin + cross(v.ang, rel);
    const Vec3f force = stiffness * (world_target - point) - damping * point_vel;
    while (joint >= 0) {
        const int32_t ds = model_.joint_qd_start[static_cast<size_t>(joint)];
        const int32_t de = model_.joint_qd_start[static_cast<size_t>(joint + 1)];
        for (int32_t d = ds; d < de; ++d) {
            const SpatialVecf& s = ws_.joint_s[static_cast<size_t>(d)];
            const Vec3f v_row = s.lin + cross(s.ang, rel);
            applied_tau[d] += dot(v_row, force);
        }
        joint = model_.joint_ancestor[static_cast<size_t>(joint)];
    }
}

}  // namespace steel_ref
