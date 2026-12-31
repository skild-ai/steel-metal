// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/contact_stream.hpp"
#include "steel_ref/constraints/friction_patches.hpp"
#include "steel_ref/constraints/reduction.hpp"
#include "steel_ref/collision/analytic.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using detail::shape_table_offset;

inline bool body_has_response(const ModelData& m, int32_t body) noexcept {
    if (body < 0 || body >= m.body_count) return false;
    if (static_cast<int32_t>(m.body_has_response_dof.size()) == m.body_count) {
        return m.body_has_response_dof[static_cast<size_t>(body)] != 0;
    }
    int32_t j = m.joint_of_body(body);
    while (j >= 0) {
        if (!m.joint_is_prescribed(j) &&
            m.joint_qd_start[static_cast<size_t>(j + 1)] > m.joint_qd_start[static_cast<size_t>(j)]) {
            return true;
        }
        j = m.joint_ancestor[static_cast<size_t>(j)];
    }
    return false;
}

inline bool contact_can_respond(const ModelData& m, int32_t body_a, int32_t body_b) noexcept {
    return body_has_response(m, body_a) || body_has_response(m, body_b);
}

inline bool body_is_active(const Workspace& ws, int32_t body) noexcept {
    if (body < 0) return true;
    const size_t idx = static_cast<size_t>(body);
    return idx >= ws.body_active.size() || ws.body_active[idx] != 0;
}

inline bool external_payload_is_valid(
    const ContactRecord& rec, const ContactMaterial& mat
) noexcept {
    return std::isfinite(rec.point_a[0]) && std::isfinite(rec.point_a[1]) &&
           std::isfinite(rec.point_a[2]) && std::isfinite(rec.thickness_a) &&
           std::isfinite(rec.point_b[0]) && std::isfinite(rec.point_b[1]) &&
           std::isfinite(rec.point_b[2]) && std::isfinite(rec.thickness_b) &&
           std::isfinite(rec.friction) && rec.friction >= 0.0f &&
           std::isfinite(mat.restitution) && std::isfinite(mat.static_friction);
}

inline collision::primitive::PrimitiveShape to_primitive_shape(const ShapeDesc& s) noexcept {
    return collision::primitive::PrimitiveShape{
        static_cast<int32_t>(s.type),
        s.size};
}

inline void clear_warm_slots(Workspace& ws, int32_t pair, uint8_t reset_mask) noexcept {
    if (reset_mask == 0u) return;
    for (int32_t slot = 0; slot < WarmLayout::kContactsPerPair; ++slot) {
        if ((reset_mask & static_cast<uint8_t>(1u << slot)) == 0u) continue;
        for (int32_t row = 0; row < WarmLayout::kRowsPerContact; ++row) {
            const int32_t widx = WarmLayout::point_index(pair, slot, row);
            if (widx >= 0 && static_cast<size_t>(widx) < ws.warm_lambda.size()) {
                ws.warm_lambda[static_cast<size_t>(widx)] = 0.0f;
            }
        }
    }
}

struct BuiltinEmitContext {
    const ModelData& m;
    int32_t world;
    int32_t body_a;
    int32_t body_b;  // -1 = ground, <= -2 = static (-2 - idx), >= 0 = dynamic
    int32_t shape_a;
    int32_t shape_b;
    float friction;
    float restitution;
    float adhesion;
    float adhesive_gap;
    float torsion_radius;
    float compliance_ke;
    float compliance_kd;
    uint32_t reduction_group_a;
    uint32_t reduction_group_b;
    int32_t identity_base;
    std::vector<ContactPoint>& contacts;

    void emit(
        int32_t slot, uint32_t feature,
        const Vec3f& p_a, const Vec3f& p_b, const Vec3f& n_ab
    ) const {
        ContactPoint cp;
        cp.world = world;
        cp.body_a = body_a;
        cp.body_b = body_b;
        cp.shape_a = shape_a;
        cp.shape_b = shape_b;
        cp.feature = feature;
        cp.point_a = p_a;
        cp.point_b = p_b;
        cp.normal = n_ab;
        cp.grouping_gap = dot(
            Vec3d(n_ab.x, n_ab.y, n_ab.z),
            Vec3d(static_cast<double>(p_b.x) - static_cast<double>(p_a.x),
                  static_cast<double>(p_b.y) - static_cast<double>(p_a.y),
                  static_cast<double>(p_b.z) - static_cast<double>(p_a.z)));
        cp.mu = friction;
        cp.static_mu = friction;
        cp.restitution = restitution;
        cp.adhesion = adhesion;
        cp.adhesive_gap = adhesive_gap;
        cp.torsion_radius = torsion_radius;
        cp.compliance_ke = compliance_ke;
        cp.compliance_kd = compliance_kd;
        cp.identity = identity_base + slot;
        cp.reduction_group_a = reduction_group_a;
        cp.reduction_group_b = reduction_group_b;
        cp.motion_a = {};
        cp.motion_b = {};
        cp.external = false;
        cp.angular_friction = free_rigid_angular_friction(m, cp);
        contacts.push_back(cp);
    }
};

}  // namespace

void build_internal_pairs(
    const ModelData& m, ContactStorageMode storage,
    std::vector<int32_t>& out_a,
    std::vector<int32_t>& out_b,
    std::vector<int32_t>& out_world_start
) {
    out_a.clear();
    out_b.clear();
    out_world_start.assign(static_cast<size_t>(m.world_count + 1), 0);
    if (storage != ContactStorageMode::Compatible) {
        return;
    }

    std::vector<std::vector<int32_t>> world_bodies(static_cast<size_t>(m.world_count));
    for (int32_t b = 0; b < m.body_count; ++b) {
        if (m.body_shape[static_cast<size_t>(b)].type != ShapeType::None) {
            world_bodies[static_cast<size_t>(m.body_world[static_cast<size_t>(b)])].push_back(b);
        }
    }

    const int32_t per_world = std::max(m.body_count / std::max(m.world_count, 1), 1);
    const bool global_excl = m.collision_excluded_is_global;
    for (int32_t w = 0; w < m.world_count; ++w) {
        out_world_start[static_cast<size_t>(w)] = static_cast<int32_t>(out_a.size());
        const auto& bodies = world_bodies[static_cast<size_t>(w)];
        if (m.ground_enabled) {
            for (int32_t body : bodies) {
                if (!body_has_response(m, body)) continue;
                out_a.push_back(body);
                out_b.push_back(-1);
            }
        }
        for (int32_t body : bodies) {
            if (!body_has_response(m, body)) continue;
            const uint64_t local = static_cast<uint64_t>(static_cast<uint32_t>(
                global_excl ? body : (body % per_world)));
            for (int32_t s = 0; s < static_cast<int32_t>(m.static_shapes.size()); ++s) {
                const uint64_t key = (local << 32) | static_cast<uint64_t>(static_cast<uint32_t>(s));
                if (m.collision_excluded_static.find(key) != m.collision_excluded_static.end()) {
                    continue;
                }
                out_a.push_back(body);
                out_b.push_back(-2 - s);
            }
        }
        for (size_t i = 0; i < bodies.size(); ++i) {
            for (size_t j = i + 1; j < bodies.size(); ++j) {
                const int32_t bi = bodies[i];
                const int32_t bj = bodies[j];
                if (!body_has_response(m, bi) && !body_has_response(m, bj)) continue;
                const uint64_t li = static_cast<uint64_t>(static_cast<uint32_t>(
                    global_excl ? bi : (bi % per_world)));
                const uint64_t lj = static_cast<uint64_t>(static_cast<uint32_t>(
                    global_excl ? bj : (bj % per_world)));
                const uint64_t key = (std::min(li, lj) << 32) | std::max(li, lj);
                if (m.collision_excluded.find(key) != m.collision_excluded.end()) continue;
                out_a.push_back(bi);
                out_b.push_back(bj);
            }
        }
    }
    out_world_start[static_cast<size_t>(m.world_count)] = static_cast<int32_t>(out_a.size());
}

Status validate_external_contact_runs(
    const ModelData& m, const Capacity& cap, const Workspace& ws,
    const ContactStreamView& stream,
    std::vector<ExternalContactRun>& out_runs,
    std::string* err_msg,
    bool checked,
    std::vector<uint8_t>* pair_overflow_worlds
) {
    auto fail = [&](Status st, const std::string& msg) -> Status {
        if (err_msg != nullptr) *err_msg = msg;
        return st;
    };

    if (stream.candidate_count > stream.count) {
        return fail(Status::CapacityExceeded,
                    "capacityExceeded:" + std::to_string(stream.candidate_count) + ":" +
                        std::to_string(stream.count) +
                        "|external contact stream candidate_count exceeds count");
    }
    if (stream.count < 0 ||
        (stream.count > 0 && (stream.records == nullptr || stream.materials == nullptr))) {
        return fail(Status::InvalidArgument,
                    "invalidStorage:" + std::to_string(stream.count) +
                        "|external contact stream has invalid storage pointers or count");
    }

    const int32_t bodies_per_world = m.contact_body_of_shape_is_global
        ? 0
        : (m.body_count / std::max(m.world_count, 1));

    auto resolve_body = [&](int32_t shape, int32_t world, int32_t& out_body) -> Status {
        if (shape < 0) {
            out_body = -1;
            return Status::Ok;
        }
        if (static_cast<size_t>(shape) >= m.contact_body_of_shape.size()) {
            return fail(Status::InvalidArgument,
                        "invalidShape:" + std::to_string(shape) +
                            "|external contact references out-of-range shape index");
        }
        const int32_t local = m.contact_body_of_shape[static_cast<size_t>(shape)];
        if (local == std::numeric_limits<int32_t>::min()) {
            return fail(Status::InvalidArgument,
                        "disabledShape:" + std::to_string(shape) +
                            "|external contact references disabled shape");
        }
        out_body = local < 0 ? -1 : (local + world * bodies_per_world);
        if (out_body >= m.body_count) {
            return fail(Status::InvalidArgument,
                        "invalidShape:" + std::to_string(shape) +
                            "|external contact shape maps to out-of-range body");
        }
        if (out_body >= 0 && m.body_world[static_cast<size_t>(out_body)] != world) {
            return fail(Status::InvalidArgument,
                        "invalidShape:" + std::to_string(shape) +
                            "|external contact shape maps to a body in another world");
        }
        return Status::Ok;
    };

    std::vector<ExternalContactRun> runs;
    if (ws.external_pair_identity_limit > 0) {
        runs.reserve(static_cast<size_t>(std::min(stream.count, ws.external_pair_identity_limit)));
    }
    std::unordered_set<ExternalPairKey, ExternalPairKeyHash> closed_pairs;
    std::vector<int32_t> pairs_per_world(static_cast<size_t>(m.world_count), 0);
    std::vector<uint8_t> overflowed_worlds(static_cast<size_t>(m.world_count), 0u);
    bool any_world_overflowed = false;
    int32_t previous_world = -1;
    int32_t index = 0;

    while (index < stream.count) {
        const ContactRecord& first = stream.records[index];
        const int32_t world = first.world_index;
        if (world < 0 || world >= m.world_count) {
            return fail(Status::InvalidArgument,
                        "invalidWorld:" + std::to_string(world) + ":" + std::to_string(m.world_count) +
                            "|external contact has out-of-range world_index");
        }
        if (world < previous_world) {
            return fail(Status::InvalidArgument,
                        "nonContiguousPair:" + std::to_string(index) +
                            "|external contact worlds must be non-decreasing");
        }
        previous_world = world;

        const ExternalPairKey key{first.world_index, first.shape_a, first.shape_b, 0};
        if (closed_pairs.find(key) != closed_pairs.end()) {
            return fail(Status::InvalidArgument,
                        "nonContiguousPair:" + std::to_string(index) +
                            "|external contact pair records must be contiguous");
        }
        closed_pairs.insert(key);

        int32_t end = index + 1;
        while (end < stream.count) {
            const ContactRecord& rec = stream.records[end];
            if (rec.world_index != first.world_index ||
                rec.shape_a != first.shape_a ||
                rec.shape_b != first.shape_b) {
                break;
            }
            ++end;
        }

        const int32_t count = end - index;
        const ContactMaterial& pair_mat = stream.materials[index];
        for (int32_t c = index + 1; c < end; ++c) {
            const ContactRecord& rec = stream.records[c];
            const ContactMaterial& mat = stream.materials[c];
            if (!(rec.friction == first.friction) ||
                !(mat.restitution == pair_mat.restitution) ||
                !(mat.static_friction == pair_mat.static_friction)) {
                return fail(Status::InvalidArgument,
                            "inconsistentMaterial:" + std::to_string(c) +
                                "|external contact pair has inconsistent materials");
            }
        }

        constexpr int32_t kPageSize = WarmLayout::kContactsPerPair;
        std::unordered_set<int32_t> wide_features;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t feature = stream.records[index + i].feature;
            bool repeated = false;
            if (count > kPageSize) {
                repeated = !wide_features.insert(feature).second;
            } else {
                for (int32_t j = 0; j < i; ++j) {
                    if (stream.records[index + j].feature == feature) {
                        repeated = true;
                        break;
                    }
                }
            }
            if (repeated) {
                return fail(Status::InvalidArgument,
                            "duplicateFeature:" + std::to_string(world) + ":" +
                                std::to_string(first.shape_a) + ":" +
                                std::to_string(first.shape_b) + ":" +
                                std::to_string(feature) +
                                "|external contact pair contains duplicate feature code");
            }
        }

        int32_t body_a = -1;
        int32_t body_b = -1;
        Status st = resolve_body(first.shape_a, world, body_a);
        if (st != Status::Ok) return st;
        st = resolve_body(first.shape_b, world, body_b);
        if (st != Status::Ok) return st;
        if (body_a < 0 && body_b < 0) {
            return fail(Status::InvalidArgument,
                        "staticPair:" + std::to_string(index) +
                            "|external contact between two static shapes");
        }

        for (int32_t ci = index; ci < end; ++ci) {
            const ContactRecord& rec = stream.records[ci];
            const float nx = rec.normal[0];
            const float ny = rec.normal[1];
            const float nz = rec.normal[2];
            const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!(std::isfinite(nlen) && nlen > 1.0e-8f)) {
                return fail(Status::InvalidArgument,
                            "invalidNormal:" + std::to_string(ci) +
                                "|external contact has degenerate or non-finite normal");
            }
            if (!external_payload_is_valid(rec, stream.materials[ci])) {
                return fail(Status::InvalidArgument,
                            "invalidNumeric:" + std::to_string(ci) +
                                "|external contact has invalid numeric payload");
            }
        }

        if (!body_is_active(ws, body_a) || !body_is_active(ws, body_b) ||
            !contact_can_respond(m, body_a, body_b)) {
            index = end;
            continue;
        }

        const int32_t pages = (count + kPageSize - 1) / kPageSize;
        const size_t wu = static_cast<size_t>(world);
        const int64_t demanded_pairs = static_cast<int64_t>(pairs_per_world[wu]) + pages;
        if (overflowed_worlds[wu] != 0u || demanded_pairs > cap.max_contact_pairs_per_world) {
            if (checked) {
                return fail(Status::CapacityExceeded,
                            "pairCapacityExceeded:" + std::to_string(world) + ":" +
                                std::to_string(demanded_pairs) + ":" +
                                std::to_string(cap.max_contact_pairs_per_world) +
                                "|external contact pairs exceed max_contact_pairs_per_world");
            }
            overflowed_worlds[wu] = 1u;
            any_world_overflowed = true;
            if (pair_overflow_worlds != nullptr && wu < pair_overflow_worlds->size()) {
                (*pair_overflow_worlds)[wu] = 1u;
            }
            index = end;
            continue;
        }
        pairs_per_world[wu] = static_cast<int32_t>(demanded_pairs);
        for (int32_t page = 0; page < pages; ++page) {
            ExternalPairKey block = key;
            block.page = page;
            const int32_t start = index + page * kPageSize;
            runs.push_back(ExternalContactRun{block, start, std::min(end, start + kPageSize)});
        }
        index = end;
    }

    if (any_world_overflowed) {
        runs.erase(
            std::remove_if(runs.begin(), runs.end(), [&](const ExternalContactRun& run) {
                return run.key.world >= 0 &&
                       static_cast<size_t>(run.key.world) < overflowed_worlds.size() &&
                       overflowed_worlds[static_cast<size_t>(run.key.world)] != 0u;
            }),
            runs.end());
    }

    out_runs = std::move(runs);
    return Status::Ok;
}

std::vector<ContactPoint> collide_builtin(
    const ModelData& m, const Options& opt, float dt, Workspace& ws
) {
    std::vector<ContactPoint> contacts;
    if (ws.pair_body_a.empty() || !m.kinematic_rotations.empty()) {
        return contacts;
    }

    if (static_cast<int32_t>(ws.body_radius.size()) < m.body_count) {
        ws.body_radius.resize(static_cast<size_t>(m.body_count), 0.0f);
        for (int32_t b = 0; b < m.body_count; ++b) {
            ws.body_radius[static_cast<size_t>(b)] = m.body_shape[static_cast<size_t>(b)].patch_radius();
        }
    }
    if (static_cast<int32_t>(ws.body_speed_bound.size()) < m.body_count) {
        ws.body_speed_bound.assign(static_cast<size_t>(m.body_count), 0.0f);
    }
    if (ws.native_feature_slots.size() < ws.pair_body_a.size()) {
        ws.native_feature_slots.resize(ws.pair_body_a.size());
    }

    // Per-body point-speed bound for the speculative margin.
    for (int32_t b = 0; b < m.body_count; ++b) {
        const size_t bu = static_cast<size_t>(b);
        const int32_t art = m.art_of_body(b);
        const SpatialVecf& v = ws.body_v[bu];
        const Vec3f origin = (art >= 0) ? ws.art_origin[static_cast<size_t>(art)] : Vec3f::zero();
        const Vec3f v_com = v.lin + cross(v.ang, ws.body_com_world[bu] - origin);
        ws.body_speed_bound[bu] = length(v_com) + length(v.ang) * ws.body_radius[bu];
    }

    auto adhesion_of = [&](int32_t body) noexcept -> float {
        if (body >= 0) {
            return static_cast<size_t>(body) < m.body_adhesion.size()
                ? m.body_adhesion[static_cast<size_t>(body)]
                : 0.0f;
        }
        if (body == -1) return m.ground_adhesion;
        const size_t k = static_cast<size_t>(-2 - body);
        return k < m.static_adhesion.size() ? m.static_adhesion[k] : 0.0f;
    };

    auto torsion_of = [&](int32_t body) noexcept -> float {
        if (body >= 0) {
            return static_cast<size_t>(body) < m.body_torsion_radius.size()
                ? m.body_torsion_radius[static_cast<size_t>(body)]
                : 0.0f;
        }
        if (body == -1) return m.ground_torsion_radius;
        const size_t k = static_cast<size_t>(-2 - body);
        return k < m.static_torsion_radius.size() ? m.static_torsion_radius[k] : 0.0f;
    };

    std::vector<collision::primitive::PrimitiveContact> prim_contacts;
    prim_contacts.reserve(8);

    const size_t pair_count = ws.pair_body_a.size();
    for (size_t pair = 0; pair < pair_count; ++pair) {
        const size_t first_contact = contacts.size();
        const int32_t a = ws.pair_body_a[pair];
        const int32_t b_raw = ws.pair_body_b[pair];

        if (!body_is_active(ws, a) || !body_is_active(ws, b_raw) ||
            !contact_can_respond(m, a, b_raw)) {
            ws.native_feature_slots[pair].reset();
            continue;
        }

        const int32_t identity_base = static_cast<int32_t>(pair) * WarmLayout::kContactsPerPair;
        const int32_t world = m.body_world[static_cast<size_t>(a)];

        const float gap_a = m.shape_contact_gap(a);
        const float gap_b = m.shape_contact_gap(b_raw);
        const bool has_gap_a = !std::isnan(gap_a);
        const bool has_gap_b = !std::isnan(gap_b);
        const float base_gap = (has_gap_a ? gap_a : 0.5f * opt.contact_margin) +
                               (has_gap_b ? gap_b : 0.5f * opt.contact_margin);
        const float pair_speed = ws.body_speed_bound[static_cast<size_t>(a)] +
                                 (b_raw >= 0 ? ws.body_speed_bound[static_cast<size_t>(b_raw)] : 0.0f);
        float margin = 0.0f;
        if (opt.speculative_contact_gap_max >= 0.0f) {
            margin = std::nextafter(
                std::max(base_gap, std::min(opt.speculative_contact_gap_max, dt * pair_speed)),
                std::numeric_limits<float>::infinity());
        } else if (has_gap_a || has_gap_b) {
            margin = std::nextafter(base_gap, std::numeric_limits<float>::infinity());
        } else {
            margin = opt.contact_margin + opt.contact_speculative_scale * dt * pair_speed;
        }

        const Transformf& pose_a = ws.body_q[static_cast<size_t>(a)];
        const ShapeDesc& shape_a = m.body_shape[static_cast<size_t>(a)];
        const float f_a = m.body_friction[static_cast<size_t>(a)];
        const float r_a = m.body_restitution[static_cast<size_t>(a)];

        float f_b = m.ground_friction;
        float r_b = m.ground_restitution;
        if (b_raw >= 0) {
            f_b = m.body_friction[static_cast<size_t>(b_raw)];
            r_b = m.body_restitution[static_cast<size_t>(b_raw)];
        } else if (b_raw <= -2) {
            const size_t k = static_cast<size_t>(-2 - b_raw);
            f_b = m.static_friction[k];
            r_b = m.static_restitution[k];
        }

        const float ka = (static_cast<size_t>(a) < m.body_compliance_ke.size())
            ? m.body_compliance_ke[static_cast<size_t>(a)] : 0.0f;
        const float kb = (b_raw >= 0 && static_cast<size_t>(b_raw) < m.body_compliance_ke.size())
            ? m.body_compliance_ke[static_cast<size_t>(b_raw)] : 0.0f;
        const float da = (static_cast<size_t>(a) < m.body_compliance_kd.size())
            ? m.body_compliance_kd[static_cast<size_t>(a)] : 0.0f;
        const float db = (b_raw >= 0 && static_cast<size_t>(b_raw) < m.body_compliance_kd.size())
            ? m.body_compliance_kd[static_cast<size_t>(b_raw)] : 0.0f;
        const float ke_comb = (ka > 0.0f && kb > 0.0f)
            ? (ka * kb / (ka + kb))
            : ((ka > 0.0f && b_raw < 0) ? ka : 0.0f);

        const uint32_t ga = static_cast<uint32_t>(a);
        const uint32_t gb = b_raw >= 0
            ? static_cast<uint32_t>(b_raw)
            : static_cast<uint32_t>(m.body_count) + static_cast<uint32_t>(-1 - b_raw);

        BuiltinEmitContext emit_ctx{
            m,
            world,
            a,
            b_raw,
            m.built_in_shape_id(a),
            m.built_in_shape_id(b_raw),
            combine_material(f_a, f_b, opt.friction_combine),
            combine_material(r_a, r_b, opt.restitution_combine),
            adhesion_of(a) + adhesion_of(b_raw),
            base_gap,
            std::max(torsion_of(a), torsion_of(b_raw)),
            ke_comb,
            da + db,
            ga,
            gb,
            identity_base,
            contacts,
        };

        // Delegate primitive/ground narrowphase directly using shared `SteelRefBase` math & `FeatureSlots`.
        prim_contacts.clear();
        if (b_raw == -1) {
            collision::primitive::collide_primitive_ground(
                to_primitive_shape(shape_a), pose_a, margin, prim_contacts);
        } else {
            const Transformf& pose_b = (b_raw <= -2)
                ? m.static_poses[static_cast<size_t>(-2 - b_raw)]
                : ws.body_q[static_cast<size_t>(b_raw)];
            const ShapeDesc& shape_b = (b_raw <= -2)
                ? m.static_shapes[static_cast<size_t>(-2 - b_raw)]
                : m.body_shape[static_cast<size_t>(b_raw)];
            uint8_t reset_mask = 0u;
            collision::primitive::collide_primitive_pair(
                to_primitive_shape(shape_a), pose_a,
                to_primitive_shape(shape_b), pose_b,
                margin, &ws.native_feature_slots[pair], &reset_mask, prim_contacts);
            clear_warm_slots(ws, static_cast<int32_t>(pair), reset_mask);
        }

        for (const collision::primitive::PrimitiveContact& pc : prim_contacts) {
            emit_ctx.emit(pc.slot, pc.feature, pc.point_a, pc.point_b, pc.normal_ab);
        }

        if (contacts.size() == first_contact) {
            ws.native_feature_slots[pair].reset();
        }
    }

    // Speculative velocity-closing filter when speculative_contact_gap_max is configured.
    if (opt.speculative_contact_gap_max >= 0.0f) {
        const float cap = opt.speculative_contact_gap_max;
        auto point_velocity = [&](int32_t body, const Vec3f& point) noexcept -> Vec3f {
            if (body < 0) return Vec3f::zero();
            const size_t bu = static_cast<size_t>(body);
            const int32_t art = m.art_of_body(body);
            const Vec3f origin = (art >= 0) ? ws.art_origin[static_cast<size_t>(art)] : Vec3f::zero();
            const SpatialVecf& v = ws.body_v[bu];
            return v.lin + cross(v.ang, point - origin);
        };
        contacts.erase(
            std::remove_if(contacts.begin(), contacts.end(), [&](const ContactPoint& c) {
                const int32_t pair = c.identity / WarmLayout::kContactsPerPair;
                const float ga = m.shape_contact_gap(ws.pair_body_a[static_cast<size_t>(pair)]);
                const float gb = m.shape_contact_gap(ws.pair_body_b[static_cast<size_t>(pair)]);
                const float base = (!std::isnan(ga) ? ga : 0.5f * opt.contact_margin) +
                                   (!std::isnan(gb) ? gb : 0.5f * opt.contact_margin);
                const float gap = dot(c.point_b - c.point_a, c.normal);
                const float closing = dot(
                    c.normal,
                    point_velocity(c.body_a, c.point_a) - point_velocity(c.body_b, c.point_b));
                return gap > std::max(base, std::min(cap, std::max(0.0f, closing) * dt));
            }),
            contacts.end());
    }

    // Apply contact gap gate when finite.
    if (std::isfinite(opt.contact_gap_gate)) {
        const float gate = opt.contact_gap_gate;
        contacts.erase(
            std::remove_if(contacts.begin(), contacts.end(), [&](const ContactPoint& c) {
                return dot(c.point_b - c.point_a, c.normal) > gate;
            }),
            contacts.end());
    }

    return contacts;
}

std::vector<ContactPoint> import_external_contacts(
    const ModelData& m, const Options& opt,
    const ContactStreamView& stream,
    const std::vector<ExternalContactRun>& runs,
    Workspace& ws
) {
    std::vector<ContactPoint> result;
    if (runs.empty()) {
        return result;
    }
    result.reserve(static_cast<size_t>(std::max(stream.count, 0)));

    const int32_t limit = ws.external_pair_identity_limit > 0
        ? ws.external_pair_identity_limit
        : std::max(static_cast<int32_t>(runs.size()), ws.contact_pair_warm_capacity);
    if (static_cast<int32_t>(ws.external_pair_key_by_id.size()) < limit) {
        ws.external_pair_key_by_id.resize(static_cast<size_t>(limit));
    }
    if (static_cast<int32_t>(ws.external_feature_slots.size()) < limit) {
        ws.external_feature_slots.resize(static_cast<size_t>(limit));
    }

    const int32_t bodies_per_world = m.contact_body_of_shape_is_global
        ? 0
        : (m.body_count / std::max(m.world_count, 1));
    const size_t shape_count = m.contact_body_of_shape.size();

    auto resolve_body = [&](int32_t shape, int32_t world) noexcept -> int32_t {
        if (shape < 0 || static_cast<size_t>(shape) >= shape_count) return -1;
        const int32_t local = m.contact_body_of_shape[static_cast<size_t>(shape)];
        return local < 0 ? -1 : (local + world * bodies_per_world);
    };

    auto world_point = [&](const Vec3f& local, int32_t body) noexcept -> Vec3f {
        return body < 0 ? local : ws.body_q[static_cast<size_t>(body)].point(local);
    };

    auto accurate_point = [&](const Vec3f& local, int32_t body) noexcept -> Vec3d {
        const Vec3d ld(local.x, local.y, local.z);
        if (body < 0) return ld;
        const Transformf& pose = ws.body_q[static_cast<size_t>(body)];
        const Quatd qd(pose.rot.x, pose.rot.y, pose.rot.z, pose.rot.w);
        return qd.act(ld) + Vec3d(pose.pos.x, pose.pos.y, pose.pos.z);
    };

    // Reserve existing identities of active runs so O(1) recycling only evicts cold slots.
    std::unordered_set<int32_t> reserved_identities;
    reserved_identities.reserve(runs.size());
    for (const auto& run : runs) {
        auto it = ws.external_pair_identity.find(run.key);
        if (it != ws.external_pair_identity.end()) {
            reserved_identities.insert(it->second);
        }
    }

    int32_t next_reusable_identity = 0;
    const bool use_explicit_groups =
        (m.contact_reduction_groups.size() == shape_count && shape_count > 0);

    for (const auto& run : runs) {
        const int32_t count = run.end - run.start;
        if (count <= 0) continue;

        const int32_t body_a = resolve_body(run.key.shape_a, run.key.world);
        const int32_t body_b = resolve_body(run.key.shape_b, run.key.world);

        int32_t pair_identity = -1;
        auto existing_it = ws.external_pair_identity.find(run.key);
        if (existing_it != ws.external_pair_identity.end()) {
            pair_identity = existing_it->second;
        } else {
            while (next_reusable_identity < limit &&
                   reserved_identities.find(next_reusable_identity) != reserved_identities.end()) {
                ++next_reusable_identity;
            }
            if (next_reusable_identity >= limit) {
                continue;
            }
            const int32_t reusable = next_reusable_identity++;
            reserved_identities.insert(reusable);
            if (ws.external_pair_key_by_id[static_cast<size_t>(reusable)].has_value()) {
                ws.external_pair_identity.erase(
                    *ws.external_pair_key_by_id[static_cast<size_t>(reusable)]);
            }
            pair_identity = reusable;
            ws.external_pair_identity[run.key] = pair_identity;
            ws.external_pair_key_by_id[static_cast<size_t>(pair_identity)] = run.key;
            ws.external_feature_slots[static_cast<size_t>(pair_identity)].reset();
            const int32_t base = pair_identity * WarmLayout::kRowsPerPair;
            for (int32_t r = 0; r < WarmLayout::kRowsPerPair; ++r) {
                if (static_cast<size_t>(base + r) < ws.warm_lambda.size()) {
                    ws.warm_lambda[static_cast<size_t>(base + r)] = 0.0f;
                }
            }
        }

        int32_t features[8] = {};
        for (int32_t i = 0; i < count; ++i) {
            features[i] = stream.records[run.start + i].feature;
        }
        int32_t slots[8] = {};
        const uint8_t reset_mask =
            ws.external_feature_slots[static_cast<size_t>(pair_identity)].assign(
                features, count, slots);
        clear_warm_slots(ws, pair_identity, reset_mask);

        const size_t adh_off = shape_table_offset(
            m.contact_shape_adhesion.size(), shape_count, run.key.world, m.world_count);
        const size_t tor_off = shape_table_offset(
            m.contact_shape_torsion_radius.size(), shape_count, run.key.world, m.world_count);

        for (int32_t ci = run.start; ci < run.end; ++ci) {
            const ContactRecord& rec = stream.records[ci];
            const ContactMaterial& mat = stream.materials[ci];
            const Vec3f raw_n(rec.normal[0], rec.normal[1], rec.normal[2]);
            const Vec3f normal = raw_n / length(raw_n);
            const Vec3f local_a(rec.point_a[0], rec.point_a[1], rec.point_a[2]);
            const Vec3f local_b(rec.point_b[0], rec.point_b[1], rec.point_b[2]);
            const Vec3f point_a = world_point(local_a, body_a) + rec.thickness_a * normal;
            const Vec3f point_b = world_point(local_b, body_b) - rec.thickness_b * normal;

            if (std::isfinite(opt.contact_gap_gate) &&
                dot(point_b - point_a, normal) > opt.contact_gap_gate) {
                continue;
            }

            const Vec3d precise_n(normal.x, normal.y, normal.z);
            const Vec3d separation =
                accurate_point(local_b, body_b) -
                accurate_point(local_a, body_a) -
                (static_cast<double>(rec.thickness_a) + static_cast<double>(rec.thickness_b)) * precise_n;
            const double grouping_gap = dot(precise_n, separation);

            const float static_mu =
                (mat.static_friction >= 0.0f && std::isfinite(mat.static_friction))
                    ? mat.static_friction
                    : rec.friction;

            float adhesion = 0.0f;
            float adhesive_gap = 0.0f;
            if (!m.contact_shape_adhesion.empty()) {
                auto lookup_adh = [&](int32_t s) noexcept -> Vec2f {
                    if (s < 0) return Vec2f::zero();
                    const size_t idx = adh_off + static_cast<size_t>(s);
                    return idx < m.contact_shape_adhesion.size()
                        ? m.contact_shape_adhesion[idx]
                        : Vec2f::zero();
                };
                const Vec2f aa = lookup_adh(rec.shape_a);
                const Vec2f ab = lookup_adh(rec.shape_b);
                adhesion = aa.x + ab.x;
                adhesive_gap = aa.y + ab.y;
            }

            float torsion_radius = 0.0f;
            if (!m.contact_shape_torsion_radius.empty()) {
                auto lookup_tor = [&](int32_t s) noexcept -> float {
                    if (s < 0) return 0.0f;
                    const size_t idx = tor_off + static_cast<size_t>(s);
                    return idx < m.contact_shape_torsion_radius.size()
                        ? m.contact_shape_torsion_radius[idx]
                        : 0.0f;
                };
                torsion_radius = std::max(lookup_tor(rec.shape_a), lookup_tor(rec.shape_b));
            }

            auto lookup_group = [&](int32_t s) noexcept -> uint32_t {
                if (s < 0 || static_cast<size_t>(s) >= shape_count) return 0xffffffffu;
                return use_explicit_groups
                    ? m.contact_reduction_groups[static_cast<size_t>(s)]
                    : static_cast<uint32_t>(s);
            };

            const float ka = (body_a >= 0 && static_cast<size_t>(body_a) < m.body_compliance_ke.size())
                ? m.body_compliance_ke[static_cast<size_t>(body_a)] : 0.0f;
            const float kb = (body_b >= 0 && static_cast<size_t>(body_b) < m.body_compliance_ke.size())
                ? m.body_compliance_ke[static_cast<size_t>(body_b)] : 0.0f;
            const float da = (body_a >= 0 && static_cast<size_t>(body_a) < m.body_compliance_kd.size())
                ? m.body_compliance_kd[static_cast<size_t>(body_a)] : 0.0f;
            const float db = (body_b >= 0 && static_cast<size_t>(body_b) < m.body_compliance_kd.size())
                ? m.body_compliance_kd[static_cast<size_t>(body_b)] : 0.0f;
            const float ke_comb = (ka > 0.0f && kb > 0.0f)
                ? (ka * kb / (ka + kb))
                : ((ka > 0.0f && body_b < 0) ? ka : ((kb > 0.0f && body_a < 0) ? kb : 0.0f));

            const int32_t feature_slot = slots[ci - run.start];

            ContactPoint cp;
            cp.world = run.key.world;
            cp.body_a = body_a;
            cp.body_b = body_b;
            cp.shape_a = rec.shape_a;
            cp.shape_b = rec.shape_b;
            cp.feature = static_cast<uint32_t>(rec.feature);
            cp.point_a = point_a;
            cp.point_b = point_b;
            cp.normal = normal;
            cp.grouping_gap = grouping_gap;
            cp.mu = rec.friction;
            cp.static_mu = static_mu;
            cp.restitution = mat.restitution;
            cp.adhesion = adhesion;
            cp.adhesive_gap = adhesive_gap;
            cp.torsion_radius = torsion_radius;
            cp.compliance_ke = ke_comb;
            cp.compliance_kd = da + db;
            cp.identity = pair_identity * WarmLayout::kContactsPerPair + feature_slot;
            cp.reduction_group_a = lookup_group(rec.shape_a);
            cp.reduction_group_b = lookup_group(rec.shape_b);
            cp.motion_a = m.surface_rotation_for_shape(rec.shape_a);
            cp.motion_b = m.surface_rotation_for_shape(rec.shape_b);
            cp.external = true;
            cp.angular_friction = free_rigid_angular_friction(m, cp);
            result.push_back(cp);
        }
    }

    return result;
}

void reduce_contacts(
    const ModelData& m, const Options& opt,
    std::vector<ContactPoint>& contacts,
    const Workspace* ws
) {
    if (opt.contact_reduction_policy == ContactReductionPolicy::AllWitnesses ||
        contacts.size() <= 1) {
        return;
    }

    const int32_t count = static_cast<int32_t>(contacts.size());
    std::vector<ReducibleContact> reducible(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const ContactPoint& c = contacts[static_cast<size_t>(i)];
        ReducibleContact rc{};
        rc.index = i;
        rc.world = c.world;
        rc.body_a = c.body_a;
        rc.body_b = c.body_b;
        if (opt.contact_reduction_policy == ContactReductionPolicy::SupportPolygon && c.identity >= 0) {
            // Preserve per-page source identity for SupportPolygon compound-pair detection.
            rc.shape_a = c.identity / WarmLayout::kContactsPerPair;
            rc.shape_b = 0;
        } else {
            rc.shape_a = c.shape_a;
            rc.shape_b = c.shape_b;
        }
        uint32_t ga = c.reduction_group_a;
        uint32_t gb = c.reduction_group_b;
        if (!c.external && ga == 0u && gb == 0u && c.body_a != c.body_b) {
            ga = static_cast<uint32_t>(c.body_a);
            gb = c.body_b >= 0
                ? static_cast<uint32_t>(c.body_b)
                : static_cast<uint32_t>(m.body_count) + static_cast<uint32_t>(-1 - c.body_b);
        }
        rc.reduction_group_a = ga;
        rc.reduction_group_b = gb;
        rc.point_a = c.point_a;
        rc.point_b = c.point_b;
        rc.normal = c.normal;
        rc.gap = dot(c.normal, c.point_b - c.point_a);
        reducible[static_cast<size_t>(i)] = rc;
    }

    std::vector<Vec3f> body_positions;
    int32_t body_count = m.body_count;
    if (ws != nullptr && !ws->body_q.empty()) {
        body_positions.resize(ws->body_q.size());
        for (size_t b = 0; b < ws->body_q.size(); ++b) {
            body_positions[b] = ws->body_q[b].pos;
        }
        body_count = static_cast<int32_t>(ws->body_q.size());
    }

    const std::vector<int32_t> kept = reduce_contact_indices(
        opt.contact_reduction_policy,
        reducible.data(),
        count,
        opt.contact_reduction_cell_size,
        body_positions.empty() ? nullptr : body_positions.data(),
        body_count,
        opt.contact_margin);

    size_t write = 0;
    for (int32_t kept_idx : kept) {
        const size_t read = static_cast<size_t>(kept_idx);
        if (write != read) {
            contacts[write] = contacts[read];
        }
        ++write;
    }
    contacts.resize(write);
}

void reduce_contacts(
    const ModelData& m, const Options& opt,
    std::vector<ContactPoint>& contacts
) {
    reduce_contacts(m, opt, contacts, nullptr);
}

namespace stages {

Status collide_and_reduce(StepContext& ctx, void*) {
    ctx.ws.step_contacts.clear();

    if (ctx.external_contacts != nullptr) {
        std::vector<ExternalContactRun> local_runs;
        const std::vector<ExternalContactRun>* runs = ctx.external_runs;
        if (runs == nullptr) {
            const Status st = validate_external_contact_runs(
                ctx.model, ctx.capacity, ctx.ws, *ctx.external_contacts, local_runs);
            if (st != Status::Ok) {
                return st;
            }
            runs = &local_runs;
        }
        ctx.ws.step_contacts = import_external_contacts(
            ctx.model, ctx.options, *ctx.external_contacts, *runs, ctx.ws);

        // Speculative closing-velocity filter for external contacts (mirrors steel_predict_contacts).
        if (ctx.options.speculative_contact_gap_max >= 0.0f) {
            const float cap = ctx.options.speculative_contact_gap_max;
            const size_t shape_count = ctx.model.contact_body_of_shape.size();
            auto shape_gap = [&](int32_t world, int32_t s) noexcept -> float {
                if (s < 0 || ctx.model.contact_shape_gaps.empty()) {
                    return 0.5f * ctx.options.contact_margin;
                }
                const size_t off = shape_table_offset(
                    ctx.model.contact_shape_gaps.size(), shape_count, world, ctx.model.world_count);
                const size_t idx = off + static_cast<size_t>(s);
                return idx < ctx.model.contact_shape_gaps.size()
                    ? ctx.model.contact_shape_gaps[idx]
                    : 0.5f * ctx.options.contact_margin;
            };
            auto point_vel = [&](int32_t body, const Vec3f& pt) noexcept -> Vec3f {
                if (body < 0) return Vec3f::zero();
                const size_t bu = static_cast<size_t>(body);
                const int32_t art = ctx.model.art_of_body(body);
                const Vec3f origin = (art >= 0) ? ctx.ws.art_origin[static_cast<size_t>(art)] : Vec3f::zero();
                const SpatialVecf& v = ctx.ws.body_v[bu];
                return v.lin + cross(v.ang, pt - origin);
            };
            auto& sc = ctx.ws.step_contacts;
            sc.erase(
                std::remove_if(sc.begin(), sc.end(), [&](const ContactPoint& c) {
                    const float base = shape_gap(c.world, c.shape_a) + shape_gap(c.world, c.shape_b);
                    const float sep = dot(c.point_b - c.point_a, c.normal);
                    if (sep <= base) return false;
                    const float closing = dot(
                        c.normal,
                        point_vel(c.body_a, c.point_a) - point_vel(c.body_b, c.point_b));
                    return sep > std::min(cap, std::max(0.0f, closing) * ctx.dt);
                }),
                sc.end());
        }
    } else {
        if (ctx.storage != ContactStorageMode::Compatible) {
            return Status::InvalidArgument;
        }
        if (!ctx.model.kinematic_rotations.empty()) {
            return Status::Unsupported;
        }
        ctx.ws.step_contacts = collide_builtin(ctx.model, ctx.options, ctx.dt, ctx.ws);
    }

    reduce_contacts(ctx.model, ctx.options, ctx.ws.step_contacts, &ctx.ws);
    return Status::Ok;
}

}  // namespace stages

}  // namespace steel_ref
