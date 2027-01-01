// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/metal_codegen.hpp"
#include "tools_internal.hpp"

#include "steel_ref/abi/hash.hpp"
#include "steel_ref/dynamics/integrate.hpp"
#include "steel_ref/math/algebra.hpp"
#include "steel_ref/math/spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using namespace tools_detail;

struct WorldSpan {
    int32_t art_start = 0;
    int32_t art_end = 0;
    int32_t body_start = 0;
    int32_t body_end = 0;
    int32_t joint_start = 0;
    int32_t joint_end = 0;
    int32_t q_start = 0;
    int32_t q_end = 0;
    int32_t dof_start = 0;
    int32_t dof_end = 0;
    int32_t l_stride = 0;
    std::vector<int32_t> art_l_local;
    bool valid = false;
};

WorldSpan compute_world_span(const ModelData& m, int32_t world) {
    WorldSpan s;
    if (world < 0 || world >= m.world_count) return s;
    const size_t w = static_cast<size_t>(world);
    if (w + 1u >= m.world_art_start.size() ||
        w + 1u >= m.world_body_start.size() ||
        w + 1u >= m.world_joint_start.size() ||
        w + 1u >= m.world_coord_start.size() ||
        w + 1u >= m.world_dof_start.size()) {
        return s;
    }
    s.art_start = m.world_art_start[w];
    s.art_end = m.world_art_start[w + 1u];
    s.body_start = m.world_body_start[w];
    s.body_end = m.world_body_start[w + 1u];
    s.joint_start = m.world_joint_start[w];
    s.joint_end = m.world_joint_start[w + 1u];
    s.q_start = m.world_coord_start[w];
    s.q_end = m.world_coord_start[w + 1u];
    s.dof_start = m.world_dof_start[w];
    s.dof_end = m.world_dof_start[w + 1u];
    if (s.art_end < s.art_start || s.body_end < s.body_start ||
        s.joint_end < s.joint_start || s.q_end < s.q_start || s.dof_end < s.dof_start) {
        return s;
    }
    const int32_t na = s.art_end - s.art_start;
    s.art_l_local.resize(static_cast<size_t>(na), 0);
    int32_t off = 0;
    for (int32_t la = 0; la < na; ++la) {
        const size_t a = static_cast<size_t>(s.art_start + la);
        if (a >= m.art_dof_count.size() || m.art_dof_count[a] < 0) return s;
        const int32_t nd = m.art_dof_count[a];
        s.art_l_local[static_cast<size_t>(la)] = off;
        off += nd * nd;
    }
    s.l_stride = off;
    s.valid = true;
    return s;
}

struct ArtSpan {
    int32_t j_start = 0;
    int32_t j_end = 0;
    int32_t nb = 0;
    int32_t body_start = 0;
    int32_t q_start = 0;
    int32_t nq = 0;
    int32_t dof_start = 0;
    int32_t nd = 0;
    bool valid = false;
};

ArtSpan compute_art_span(const ModelData& m, int32_t art) {
    ArtSpan s;
    if (art < 0 || art >= m.articulation_count) return s;
    const size_t a = static_cast<size_t>(art);
    if (a + 1u >= m.art_joint_start.size() || a >= m.art_dof_start.size() ||
        a >= m.art_dof_count.size()) {
        return s;
    }
    s.j_start = m.art_joint_start[a];
    s.j_end = m.art_joint_start[a + 1u];
    s.nb = s.j_end - s.j_start;
    if (s.nb <= 0) return s;
    s.q_start = m.joint_q_start[static_cast<size_t>(s.j_start)];
    s.nq = m.joint_q_start[static_cast<size_t>(s.j_end)] - s.q_start;
    s.dof_start = m.art_dof_start[a];
    s.nd = m.art_dof_count[a];
    int32_t bmin = std::numeric_limits<int32_t>::max();
    int32_t bmax = std::numeric_limits<int32_t>::min();
    for (int32_t j = s.j_start; j < s.j_end; ++j) {
        const int32_t c = m.joint_child[static_cast<size_t>(j)];
        if (c < bmin) bmin = c;
        if (c > bmax) bmax = c;
    }
    if (bmin < 0 || (bmax - bmin + 1) != s.nb) return s;
    s.body_start = bmin;
    s.valid = true;
    return s;
}

bool world_metal_dynamics_eligible(const ModelData& m, const Options& opt, const WorldSpan& span) noexcept {
    if (!span.valid || m.has_cable_joints || m.has_dahl_hysteresis ||
        opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        return false;
    }
    if (span.art_end <= span.art_start || span.body_end <= span.body_start || span.dof_end <= span.dof_start) {
        return false;
    }
    for (int32_t b = span.body_start; b < span.body_end; ++b) {
        if (static_cast<size_t>(b) < m.body_kinematic.size() && m.body_kinematic[static_cast<size_t>(b)] != 0) {
            return false;
        }
    }
    for (int32_t d = span.dof_start; d < span.dof_end; ++d) {
        if (static_cast<size_t>(d) < m.joint_friction_load_coeff.size() &&
            m.joint_friction_load_coeff[static_cast<size_t>(d)] > 0.0f) {
            return false;
        }
    }
    return true;
}

/// Full constraint-free eligibility validation for `trace_world_metal_full_step` (which traces
/// unconstrained dynamics + integration with no constraint solver stage).
bool world_metal_full_step_eligible(const ModelData& m, const Options& opt, const WorldSpan& span) {
    if (!world_metal_dynamics_eligible(m, opt, span)) {
        return false;
    }
    if (!m.closure_body_a.empty() || !m.mimics.empty() ||
        !m.kinematic_rotations.empty() || !m.contact_body_of_shape.empty()) {
        return false;
    }

    const int32_t nb = span.body_end - span.body_start;
    std::vector<int32_t> colliding_locals;
    for (int32_t lb = 0; lb < nb; ++lb) {
        const size_t gb = static_cast<size_t>(span.body_start + lb);
        if (gb < m.body_shape.size() && m.body_shape[gb].type != ShapeType::None) {
            colliding_locals.push_back(lb);
        }
        if (gb < m.body_max_linear_speed.size() &&
            std::isfinite(m.body_max_linear_speed[gb]) && m.body_max_linear_speed[gb] > 0.0f) {
            return false;
        }
        if (gb < m.body_max_angular_speed.size() &&
            std::isfinite(m.body_max_angular_speed[gb]) && m.body_max_angular_speed[gb] > 0.0f) {
            return false;
        }
    }
    if (!colliding_locals.empty()) {
        if (m.ground_enabled || !m.static_shapes.empty()) return false;
        for (size_t i = 0; i < colliding_locals.size(); ++i) {
            for (size_t j = i + 1u; j < colliding_locals.size(); ++j) {
                const int32_t la = colliding_locals[i];
                const int32_t lb = colliding_locals[j];
                const int32_t ga = span.body_start + la;
                const int32_t gb = span.body_start + lb;
                const uint64_t key = m.collision_excluded_is_global
                    ? ((static_cast<uint64_t>(std::min(ga, gb)) << 32) | static_cast<uint64_t>(std::max(ga, gb)))
                    : ((static_cast<uint64_t>(std::min(la, lb)) << 32) | static_cast<uint64_t>(std::max(la, lb)));
                if (m.collision_excluded.find(key) == m.collision_excluded.end()) {
                    return false;
                }
            }
        }
    }

    for (int32_t d = span.dof_start; d < span.dof_end; ++d) {
        const size_t du = static_cast<size_t>(d);
        if (du < m.limit_lower.size() && std::isfinite(m.limit_lower[du])) return false;
        if (du < m.limit_upper.size() && std::isfinite(m.limit_upper[du])) return false;
        if (du < m.velocity_limit.size() && std::isfinite(m.velocity_limit[du]) && m.velocity_limit[du] > 0.0f) {
            return false;
        }
        if (du < m.joint_friction.size() && m.joint_friction[du] > 0.0f) return false;
        const bool has_drive_gain =
            (du < m.target_ke.size() && m.target_ke[du] > 0.0f) ||
            (du < m.target_kd.size() && m.target_kd[du] > 0.0f);
        const bool clamps_explicit =
            (du < m.clamps_explicit_drive_effort.size()) && (m.clamps_explicit_drive_effort[du] != 0);
        if (has_drive_gain && !clamps_explicit &&
            du < m.effort_limit.size() && std::isfinite(m.effort_limit[du]) && m.effort_limit[du] > 0.0f) {
            return false;
        }
    }
    return true;
}

bool art_metal_dynamics_eligible(const ModelData& m, const Options& opt, const ArtSpan& sp) noexcept {
    if (!sp.valid || m.has_cable_joints || m.has_dahl_hysteresis ||
        opt.sleep_enabled || opt.mass_matrix_interval > 1) {
        return false;
    }
    for (int32_t b = sp.body_start; b < sp.body_start + sp.nb; ++b) {
        if (static_cast<size_t>(b) < m.body_kinematic.size() && m.body_kinematic[static_cast<size_t>(b)] != 0) {
            return false;
        }
    }
    for (int32_t d = sp.dof_start; d < sp.dof_start + sp.nd; ++d) {
        if (static_cast<size_t>(d) < m.joint_friction_load_coeff.size() &&
            m.joint_friction_load_coeff[static_cast<size_t>(d)] > 0.0f) {
            return false;
        }
    }
    return true;
}

void record_art_metal_kin_outputs(
    TraceTape& tape,
    const ModelData& m,
    int32_t art,
    const TracedArtKinDyn& kd,
    int32_t body_offset,
    int32_t world_body_start,
    int32_t world_dof_start,
    int32_t art_out_index,
    uint32_t out_body_q,
    uint32_t out_body_com,
    uint32_t out_art_origin,
    uint32_t out_joint_s,
    uint32_t out_qd_work,
    uint32_t out_speed,
    uint32_t out_motion
) {
    const TraceScalar zero = ops::zero<TraceScalar>();
    const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
    const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];

    for (int32_t j = j_start; j < j_end; ++j) {
        const int32_t child = m.joint_child[static_cast<size_t>(j)];
        const int32_t ci = child - body_offset;
        const int32_t lb = child - world_body_start;
        const auto& bq = kd.body_q[static_cast<size_t>(ci)];
        const auto& bc = kd.body_com[static_cast<size_t>(ci)];
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 0), bq.pos.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 1), bq.pos.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 2), bq.pos.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 3), zero.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 4), bq.rot.x.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 5), bq.rot.y.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 6), bq.rot.z.id);
        tape.record_output(out_body_q, static_cast<uint32_t>(8 * lb + 7), bq.rot.w.id);

        tape.record_output(out_body_com, static_cast<uint32_t>(4 * lb + 0), bc.x.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * lb + 1), bc.y.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * lb + 2), bc.z.id);
        tape.record_output(out_body_com, static_cast<uint32_t>(4 * lb + 3), zero.id);

        tape.record_output(out_speed, static_cast<uint32_t>(lb), kd.body_speed[static_cast<size_t>(ci)].id);
        const auto& vc = kd.body_v_com[static_cast<size_t>(ci)];
        const auto& wa = kd.body_va[static_cast<size_t>(ci)];
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 0), vc.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 1), vc.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 2), vc.z.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 3), wa.x.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 4), wa.y.id);
        tape.record_output(out_motion, static_cast<uint32_t>(6 * lb + 5), wa.z.id);
    }

    tape.record_output(out_art_origin, static_cast<uint32_t>(4 * art_out_index + 0), kd.origin.x.id);
    tape.record_output(out_art_origin, static_cast<uint32_t>(4 * art_out_index + 1), kd.origin.y.id);
    tape.record_output(out_art_origin, static_cast<uint32_t>(4 * art_out_index + 2), kd.origin.z.id);
    tape.record_output(out_art_origin, static_cast<uint32_t>(4 * art_out_index + 3), zero.id);

    for (int32_t d = 0; d < art_nd; ++d) {
        const int32_t ld = dof_start - world_dof_start + d;
        const auto& js = kd.joint_s[static_cast<size_t>(d)];
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 0), js.lin.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 1), js.lin.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 2), js.lin.z.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 3), js.ang.x.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 4), js.ang.y.id);
        tape.record_output(out_joint_s, static_cast<uint32_t>(6 * ld + 5), js.ang.z.id);
        tape.record_output(out_qd_work, static_cast<uint32_t>(ld), kd.qd_work[static_cast<size_t>(d)].id);
    }
}

void emit_art_params_and_preamble(
    std::ostringstream& os,
    const std::string& fn,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    bool emit_structs
) {
    if (emit_structs) {
        os << "struct SteelArtInstanceOffsets {\n"
           << "    uint qOff;\n"
           << "    uint dOff;\n"
           << "    uint bOff;\n"
           << "    uint aOff;\n"
           << "    uint lOff;\n"
           << "};\n\n"
           << "struct SteelBakedArtDynamicsParams {\n"
           << "    uint worldCount;\n"
           << "    uint totalDofs;\n"
           << "    uint refreshMass;\n"
           << "    uint hasWorldGravity;\n"
           << "    float dt;\n"
           << "    float gx;\n"
           << "    float gy;\n"
           << "    float gz;\n"
           << "    uint hasObservationTime;\n"
           << "    uint predictContacts;\n"
           << "    uint instCount;\n"
           << "    uint writeObsTime;\n"
           << "};\n\n";
    }
    os << "kernel void " << fn << "(\n"
       << "    constant SteelBakedArtDynamicsParams& P [[buffer(0)]],\n"
       << "    const device float* qIn [[buffer(1)]],\n"
       << "    const device float* qdIn [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    const device float* bodyRadiusIn [[buffer(5)]],\n"
       << "    device float* bodyQOut [[buffer(6)]],\n"
       << "    device float* bodyComOut [[buffer(7)]],\n"
       << "    device float* artOriginOut [[buffer(8)]],\n"
       << "    device float* jointSOut [[buffer(9)]],\n"
       << "    device float* qdWorkOut [[buffer(10)]],\n"
       << "    device float* vHatOut [[buffer(11)]],\n"
       << "    device float* LOut [[buffer(12)]],\n"
       << "    device float* bodySpeedOut [[buffer(13)]],\n"
       << "    device float* observationTimeOut [[buffer(14)]],\n"
       << "    const device SteelArtInstanceOffsets* instOffsets [[buffer(15)]],\n"
       << "    uint tid [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    const uint totalInst = P.worldCount * P.instCount;\n"
       << "    if (tid >= totalInst) return;\n"
       << "    const uint w = tid / P.instCount;\n"
       << "    const uint instIdx = tid - w * P.instCount;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    const SteelArtInstanceOffsets off = instOffsets[instIdx];\n"
       << "    if (P.writeObsTime != 0u && instIdx == 0u && P.hasObservationTime != 0u) observationTimeOut[wu] = P.dt;\n"
       << "    const ulong qBase = wu * " << static_cast<uint64_t>(nq_world) << "ul + ulong(off.qOff);\n"
       << "    const ulong dBase = wu * " << static_cast<uint64_t>(nd_world) << "ul + ulong(off.dOff);\n"
       << "    const ulong bBase = wu * " << static_cast<uint64_t>(nb_world) << "ul + ulong(off.bOff);\n"
       << "    const ulong aBase = wu * " << static_cast<uint64_t>(na_world) << "ul + ulong(off.aOff);\n"
       << "    const ulong lBase = wu * " << static_cast<uint64_t>(l_stride_world) << "ul + ulong(off.lOff);\n"
       << "    const device float* q = qIn + qBase;\n"
       << "    const device float* qd = qdIn + dBase;\n"
       << "    const device float* tp = ctrlIn + dBase;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + dBase;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + dBase;\n"
       << "    const device float* rad = bodyRadiusIn + bBase;\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[aBase];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    device float* oBodyQ = bodyQOut + bBase * 8ul;\n"
       << "    device float* oBodyCom = bodyComOut + bBase * 4ul;\n"
       << "    device float* oArtOrigin = artOriginOut + aBase * 4ul;\n"
       << "    device float* oJointS = jointSOut + dBase * 6ul;\n"
       << "    device float* oQdWork = qdWorkOut + dBase;\n"
       << "    device float* oVHat = vHatOut + dBase;\n"
       << "    device float* oL = LOut + lBase;\n"
       << "    device float* oSpeed = bodySpeedOut + bBase;\n"
       << "    device float* oMotion = bodySpeedOut + ulong(P.worldCount) * "
       << static_cast<uint64_t>(nb_world) << "ul + bBase * 6ul;\n"
       << "    (void)q; (void)qd; (void)tp; (void)tv; (void)atau; (void)rad; (void)grav; (void)dtArr;\n"
       << "    (void)oBodyQ; (void)oBodyCom; (void)oArtOrigin; (void)oJointS;\n"
       << "    (void)oQdWork; (void)oVHat; (void)oL; (void)oSpeed; (void)oMotion;\n\n";
}

bool validate_dynamics_tape_slots(
    const TraceTape& tape,
    bool single_articulation,
    uint64_t& out_nq,
    uint64_t& out_nd,
    uint64_t& out_nb,
    uint64_t& out_na,
    uint64_t& out_l_stride
) noexcept {
    if (!tape_inputs_fit(tape, 8u)) return false;
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    if (out_slots.size() != 8u && out_slots.size() != 9u) return false;

    const uint64_t nq = in_slots[0].size;
    const uint64_t nd = in_slots[1].size;
    const uint64_t nb = in_slots[7].size;
    if (in_slots[2].size != nd || in_slots[3].size != nd ||
        in_slots[4].size != nd || in_slots[5].size != 3u || in_slots[6].size != 1u) {
        return false;
    }
    if ((out_slots[2].size % 4u) != 0u || out_slots[2].size < 4u) return false;
    const uint64_t na = out_slots[2].size / 4u;
    if (single_articulation && na != 1u) return false;

    if (out_slots[0].size != 8u * nb ||
        out_slots[1].size != 4u * nb ||
        out_slots[3].size != 6u * nd ||
        out_slots[4].size != nd ||
        out_slots[5].size != nd ||
        out_slots[7].size != nb) {
        return false;
    }
    if (out_slots.size() == 9u && out_slots[8].size != 6u * nb) return false;
    const uint64_t l_stride = out_slots[6].size;
    if (single_articulation && l_stride != nd * nd) return false;

    out_nq = nq;
    out_nd = nd;
    out_nb = nb;
    out_na = na;
    out_l_stride = l_stride;
    return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// World-Level Metal Dynamics & Full-Step Tracers + Emitters
// ════════════════════════════════════════════════════════════════════════════

TraceTape trace_world_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t world
) {
    const WorldSpan span = compute_world_span(m, world);
    if (!world_metal_dynamics_eligible(m, opt, span)) return TraceTape{};
    const int32_t na = span.art_end - span.art_start;
    const int32_t nb = span.body_end - span.body_start;
    const int32_t nq = span.q_end - span.q_start;
    const int32_t nd = span.dof_end - span.dof_start;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp   = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv   = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau  = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);
    const uint32_t slot_rad  = tape.add_input_slot("body_radius", static_cast<uint32_t>(nb));

    const uint32_t out_body_q     = tape.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
    const uint32_t out_body_com   = tape.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
    const uint32_t out_art_origin = tape.add_output_slot("art_origin", static_cast<uint32_t>(4 * na));
    const uint32_t out_joint_s    = tape.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
    const uint32_t out_qd_work    = tape.add_output_slot("qd_work", static_cast<uint32_t>(nd));
    const uint32_t out_vhat       = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));
    const uint32_t out_L          = tape.add_output_slot("L_ltl", static_cast<uint32_t>(span.l_stride));
    const uint32_t out_speed      = tape.add_output_slot("body_speed", static_cast<uint32_t>(nb));
    const uint32_t out_motion     = tape.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)]   = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)]   = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
    }

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
    const DynamicParamInputs no_dyn{};

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        if (j_start >= j_end) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);
        if (body_offset < span.body_start || body_offset + body_span > span.body_end) {
            return TraceTape{};
        }

        TracedArtKinDyn kd = trace_art_kin_id_tau_crba(
            m, opt, art,
            q.data() + (q_start - span.q_start),
            qd.data() + (dof_start - span.dof_start),
            tp.data() + (dof_start - span.dof_start),
            tv.data() + (dof_start - span.dof_start),
            atau.data() + (dof_start - span.dof_start),
            gravity, dt_s, no_dyn,
            q_start, dof_start, body_offset, body_span, j_start,
            /*prescale_velocities=*/true,
            body_radius.data() + (body_offset - span.body_start));

        record_art_metal_kin_outputs(
            tape, m, art, kd, body_offset, span.body_start, span.dof_start, la,
            out_body_q, out_body_com, out_art_origin, out_joint_s, out_qd_work, out_speed, out_motion);

        if (art_nd > 0) {
            const auto dof_parent = build_art_dof_parent(m, art);
            const auto hl_indices = build_art_hl_indices(dof_parent);
            std::vector<TraceScalar> L_art(static_cast<size_t>(art_nd * art_nd), zero);
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd), zero);
            std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd), zero);

            equilibrated_reverse_cholesky_sparse<TraceScalar>(
                kd.H.data(), L_art.data(), scale.data(), dof_parent, art_nd, rel_load);

            predictor_art_traced(
                m, art, L_art.data(), dof_parent, /*use_reverse_cholesky=*/true,
                kd.body_q.data(), kd.qd_work.data(), kd.tau.data(), v_hat.data(), dt_s,
                no_dyn, dof_start, body_offset);

            for (int32_t d = 0; d < art_nd; ++d) {
                tape.record_output(out_vhat, static_cast<uint32_t>(dof_start - span.dof_start + d),
                                   v_hat[static_cast<size_t>(d)].id);
            }
            // Record ONLY ancestor-chain lower-triangle entries (including symbolic zeros like
            // orthogonal axes); structurally zero non-ancestor entries are omitted so emitters
            // never skip ancestor writes while avoiding redundant non-ancestor zero stores.
            const uint32_t l_base = static_cast<uint32_t>(span.art_l_local[static_cast<size_t>(la)]);
            for (uint32_t idx : hl_indices) {
                tape.record_output(out_L, l_base + idx, L_art[idx].id);
            }
        }
    }

    tape.compact_dce();
    return tape;
}

TraceTape trace_world_metal_full_step(
    const ModelData& m,
    const Options& opt,
    int32_t world
) {
    const WorldSpan span = compute_world_span(m, world);
    if (!world_metal_full_step_eligible(m, opt, span)) return TraceTape{};
    const int32_t na = span.art_end - span.art_start;
    const int32_t nq = span.q_end - span.q_start;
    const int32_t nd = span.dof_end - span.dof_start;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp   = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv   = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau  = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);

    const uint32_t out_q  = tape.add_output_slot("q_next", static_cast<uint32_t>(nq));
    const uint32_t out_qd = tape.add_output_slot("qd_next", static_cast<uint32_t>(nd));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)]   = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)]   = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

    const TraceScalar zero = ops::zero<TraceScalar>();
    const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
    const DynamicParamInputs no_dyn{};

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];
        const int32_t art_nd = m.art_dof_count[static_cast<size_t>(art)];
        if (j_start >= j_end) continue;

        const int32_t q_start = m.joint_q_start[static_cast<size_t>(j_start)];
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        int32_t body_offset = 0, body_span = 0;
        compute_art_body_span(m, art, body_offset, body_span);

        TraceScalar* q_art = q.data() + (q_start - span.q_start);
        TraceScalar* qd_art = qd.data() + (dof_start - span.dof_start);

        TracedArtKinDyn kd = trace_art_kin_id_tau_crba(
            m, opt, art, q_art, qd_art,
            tp.data() + (dof_start - span.dof_start),
            tv.data() + (dof_start - span.dof_start),
            atau.data() + (dof_start - span.dof_start),
            gravity, dt_s, no_dyn,
            q_start, dof_start, body_offset, body_span, j_start,
            /*prescale_velocities=*/true);

        std::vector<TraceScalar> v_hat(static_cast<size_t>(art_nd), zero);
        if (art_nd > 0) {
            const auto dof_parent = build_art_dof_parent(m, art);
            std::vector<TraceScalar> L_art(static_cast<size_t>(art_nd * art_nd), zero);
            std::vector<TraceScalar> scale(static_cast<size_t>(art_nd), zero);

            equilibrated_reverse_cholesky_sparse<TraceScalar>(
                kd.H.data(), L_art.data(), scale.data(), dof_parent, art_nd, rel_load);

            predictor_art_traced(
                m, art, L_art.data(), dof_parent, /*use_reverse_cholesky=*/true,
                kd.body_q.data(), kd.qd_work.data(), kd.tau.data(), v_hat.data(), dt_s,
                no_dyn, dof_start, body_offset);
        }

        integrate_art<TraceScalar>(
            m, opt, art, v_hat.data(), v_hat.data(), dt_s,
            kd.body_q.data(), kd.body_com.data(), kd.origin, kd.joint_s.data(),
            q_art, qd_art, nullptr, q_start, dof_start, body_offset);
    }

    for (int32_t i = 0; i < nq; ++i) tape.record_output(out_q, static_cast<uint32_t>(i), q[static_cast<size_t>(i)].id);
    for (int32_t i = 0; i < nd; ++i) tape.record_output(out_qd, static_cast<uint32_t>(i), qd[static_cast<size_t>(i)].id);
    tape.compact_dce();
    return tape;
}

std::string emit_metal_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
) {
    uint64_t nq = 0, nd = 0, nb = 0, na = 0, l_stride = 0;
    if (!validate_dynamics_tape_slots(tape, /*single_articulation=*/false, nq, nd, nb, na, l_stride)) {
        return "";
    }
    const bool has_motion_out = (tape.output_slots().size() == 9u);

    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    const std::string fn = sanitize_ident(kernel_name, "steel_baked_dynamics");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal fused world dynamics kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct SteelBakedDynamicsParams {\n"
       << "    uint worldCount;\n"
       << "    uint totalDofs;\n"
       << "    uint refreshMass;\n"
       << "    uint hasWorldGravity;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint hasObservationTime;\n"
       << "    uint predictContacts;\n"
       << "    uint _pad1;\n"
       << "    uint _pad2;\n"
       << "};\n\n"
       << "kernel void " << fn << "(\n"
       << "    constant SteelBakedDynamicsParams& P [[buffer(0)]],\n"
       << "    const device float* qIn [[buffer(1)]],\n"
       << "    const device float* qdIn [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    const device float* bodyRadiusIn [[buffer(5)]],\n"
       << "    device float* bodyQOut [[buffer(6)]],\n"
       << "    device float* bodyComOut [[buffer(7)]],\n"
       << "    device float* artOriginOut [[buffer(8)]],\n"
       << "    device float* jointSOut [[buffer(9)]],\n"
       << "    device float* qdWorkOut [[buffer(10)]],\n"
       << "    device float* vHatOut [[buffer(11)]],\n"
       << "    device float* LOut [[buffer(12)]],\n"
       << "    device float* bodySpeedOut [[buffer(13)]],\n"
       << "    device float* observationTimeOut [[buffer(14)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    if (P.hasObservationTime != 0u) observationTimeOut[wu] = P.dt;\n"
       << "    const device float* q = qIn + wu * " << nq << "ul;\n"
       << "    const device float* qd = qdIn + wu * " << nd << "ul;\n"
       << "    const device float* tp = ctrlIn + wu * " << nd << "ul;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + wu * " << nd << "ul;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + wu * " << nd << "ul;\n"
       << "    const device float* rad = bodyRadiusIn + wu * " << nb << "ul;\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[wu * " << std::max<uint64_t>(na, 1u) << "ul];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    device float* oBodyQ = bodyQOut + wu * " << (8ull * nb) << "ul;\n"
       << "    device float* oBodyCom = bodyComOut + wu * " << (4ull * nb) << "ul;\n"
       << "    device float* oArtOrigin = artOriginOut + wu * " << (4ull * na) << "ul;\n"
       << "    device float* oJointS = jointSOut + wu * " << (6ull * nd) << "ul;\n"
       << "    device float* oQdWork = qdWorkOut + wu * " << nd << "ul;\n"
       << "    device float* oVHat = vHatOut + wu * " << nd << "ul;\n"
       << "    device float* oL = LOut + wu * " << l_stride << "ul;\n"
       << "    device float* oSpeed = bodySpeedOut + wu * " << nb << "ul;\n";
    if (has_motion_out) {
        os << "    device float* oMotion = bodySpeedOut + ulong(P.worldCount) * " << nb
           << "ul + wu * " << (6ull * nb) << "ul;\n"
           << "    (void)oMotion;\n";
    }
    os << "    (void)q; (void)qd; (void)tp; (void)tv; (void)atau; (void)rad; (void)grav; (void)dtArr;\n"
       << "    (void)oBodyQ; (void)oBodyCom; (void)oArtOrigin; (void)oJointS;\n"
       << "    (void)oQdWork; (void)oVHat; (void)oL; (void)oSpeed;\n\n";

    const std::vector<std::string> in_exprs = {"q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"};
    std::vector<std::string> out_exprs = {
        "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed"
    };
    if (has_motion_out) out_exprs.push_back("oMotion");

    SsaEmitOptions ssa;
    ssa.target = CodegenTarget::MetalSL;
    ssa.single_precision = true;
    ssa.schedule_live_range = true;
    ssa.enable_sincos_fusion = true;
    ssa.eager_output_stores = true;
    ssa.output_guards.push_back({6u, "P.refreshMass != 0u"});
    if (has_motion_out) ssa.output_guards.push_back({8u, "P.predictContacts != 0u"});
    // Every recorded entry in `out_L` is on an ancestor chain and MUST be written explicitly.
    ssa.skip_zero_const_out_slot = UINT32_MAX;
    emit_ssa_body(os, tape, ssa, in_exprs, out_exprs, "    ", "");
    os << "}\n";
    return os.str();
}

std::string emit_metal_full_step_kernel(
    const TraceTape& tape,
    const std::string& kernel_name
) {
    if (!tape_inputs_fit(tape, 7u) || tape.output_slots().size() != 2u) return "";
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    const uint32_t nq = in_slots[0].size;
    const uint32_t nd = in_slots[1].size;
    if (in_slots[2].size != nd || in_slots[3].size != nd || in_slots[4].size != nd ||
        in_slots[5].size != 3u || in_slots[6].size != 1u ||
        out_slots[0].size != nq || out_slots[1].size != nd) {
        return "";
    }

    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    const std::string fn = sanitize_ident(kernel_name, "steel_baked_full_step");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal fused multi-substep rollout kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct SteelBakedFullStepParams {\n"
       << "    uint worldCount;\n"
       << "    uint steps;\n"
       << "    uint totalDofs;\n"
       << "    uint artsPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint hasWorldGravity;\n"
       << "    uint _pad0;\n"
       << "    uint _pad1;\n"
       << "    uint _pad2;\n"
       << "};\n\n"
       << "kernel void " << fn << "(\n"
       << "    constant SteelBakedFullStepParams& P [[buffer(0)]],\n"
       << "    device float* qBuf [[buffer(1)]],\n"
       << "    device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* ctrlIn [[buffer(3)]],\n"
       << "    const device float4* worldGravity [[buffer(4)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofsU = ulong(P.totalDofs);\n"
       << "    device float* qDev = qBuf + wu * " << static_cast<uint64_t>(nq) << "ul;\n"
       << "    device float* qdDev = qdBuf + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* tp = ctrlIn + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* tv = ctrlIn + totalDofsU + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const device float* atau = ctrlIn + 2ul * totalDofsU + wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    float q[" << std::max(nq, 1u) << "] = {};\n"
       << "    float qd[" << std::max(nd, 1u) << "] = {};\n"
       << "    for (uint i = 0u; i < " << nq << "u; ++i) q[i] = qDev[i];\n"
       << "    for (uint i = 0u; i < " << nd << "u; ++i) qd[i] = qdDev[i];\n"
       << "    float grav[3];\n"
       << "    if (P.hasWorldGravity != 0u) {\n"
       << "        const float4 g4 = worldGravity[wu * ulong(P.artsPerWorld)];\n"
       << "        grav[0] = g4.x; grav[1] = g4.y; grav[2] = g4.z;\n"
       << "    } else {\n"
       << "        grav[0] = P.gx; grav[1] = P.gy; grav[2] = P.gz;\n"
       << "    }\n"
       << "    float dtArr[1] = { P.dt };\n"
       << "    (void)tp; (void)tv; (void)atau; (void)grav; (void)dtArr;\n"
       << "    for (uint step = 0u; step < P.steps; ++step) {\n"
       << "        float qNext[" << std::max(nq, 1u) << "] = {};\n"
       << "        float qdNext[" << std::max(nd, 1u) << "] = {};\n"
       << "        for (uint i = 0u; i < " << nq << "u; ++i) qNext[i] = q[i];\n"
       << "        for (uint i = 0u; i < " << nd << "u; ++i) qdNext[i] = qd[i];\n";

    SsaEmitOptions ssa;
    ssa.target = CodegenTarget::MetalSL;
    ssa.single_precision = true;
    ssa.schedule_live_range = true;
    ssa.enable_sincos_fusion = true;
    emit_ssa_body(os, tape, ssa, {"q", "qd", "tp", "tv", "atau", "grav", "dtArr"},
                  {"qNext", "qdNext"}, "        ", "");
    os << "        for (uint i = 0u; i < " << nq << "u; ++i) q[i] = qNext[i];\n"
       << "        for (uint i = 0u; i < " << nd << "u; ++i) qd[i] = qdNext[i];\n"
       << "    }\n"
       << "    for (uint i = 0u; i < " << nq << "u; ++i) qDev[i] = q[i];\n"
       << "    for (uint i = 0u; i < " << nd << "u; ++i) qdDev[i] = qd[i];\n"
       << "}\n";
    return os.str();
}

// ════════════════════════════════════════════════════════════════════════════
// Per-Articulation-Class Parallel Dynamics, In-Place 2-Stage Fission &
// Compiled Static-Tree Sparse `steel_response` Helpers
// ════════════════════════════════════════════════════════════════════════════

uint64_t compute_articulation_metal_hash(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    const ArtSpan sp = compute_art_span(m, art);
    if (!sp.valid) return 0ULL;

    uint64_t h = kFnv1aOffsetBasis;
    fnv1a_mix_u64(h, 0x4152544D4554414CULL);  // "ARTMETAL"
    fnv1a_mix_u64(h, kCompilerVersionTagHash);
    fnv1a_mix_u64(h, opt.compute_dynamics_options_hash());
    fnv1a_mix_u64(h, opt.fuse_joint_velocity_limits ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, std::isfinite(opt.velocity_limit_activation_fraction) ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, opt.closure_direct_solve ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, m.closure_body_a.empty() ? 0ULL : 1ULL);
    fnv1a_mix_f32(h, m.authored_linear_damping);
    fnv1a_mix_f32(h, m.authored_angular_damping);

    const size_t a = static_cast<size_t>(art);
    fnv1a_mix_i32(h, sp.nb);
    fnv1a_mix_i32(h, sp.nq);
    fnv1a_mix_i32(h, sp.nd);
    fnv1a_mix_i32(h, m.art_root_is_free[a]);
    const bool is_kin = a < m.art_is_kinematic.size() && m.art_is_kinematic[a] != 0;
    fnv1a_mix_u64(h, is_kin ? 1ULL : 0ULL);
    const bool is_speed_lim =
        std::find(m.speed_limited_arts.begin(), m.speed_limited_arts.end(), art) != m.speed_limited_arts.end();
    fnv1a_mix_u64(h, is_speed_lim ? 1ULL : 0ULL);

    for (int32_t j = sp.j_start; j < sp.j_end; ++j) {
        const size_t jj = static_cast<size_t>(j);
        const int32_t parent = m.joint_parent[jj];
        const int32_t child = m.joint_child[jj];
        const int32_t anc = m.joint_ancestor[jj];
        const int32_t nq_j = m.joint_q_start[jj + 1u] - m.joint_q_start[jj];
        const int32_t nd_j = m.joint_qd_start[jj + 1u] - m.joint_qd_start[jj];

        fnv1a_mix_i32(h, m.joint_type[jj]);
        fnv1a_mix_i32(h, parent < 0 ? -1 : (parent - sp.body_start));
        fnv1a_mix_i32(h, child - sp.body_start);
        fnv1a_mix_i32(h, anc < 0 ? -1 : (anc - sp.j_start));
        fnv1a_mix_i32(h, nq_j);
        fnv1a_mix_i32(h, nd_j);
        if (jj < m.joint_d6_linear_count.size()) fnv1a_mix_i32(h, m.joint_d6_linear_count[jj]);
        fnv1a_mix_transform(h, m.joint_xp[jj]);
        fnv1a_mix_transform(h, m.joint_xc[jj]);
        fnv1a_mix_vec3(h, m.joint_axis[jj]);
        if (jj < m.joint_rest_q.size()) fnv1a_mix_quat(h, m.joint_rest_q[jj]);

        const size_t cb = static_cast<size_t>(child);
        fnv1a_mix_f32(h, m.body_mass[cb]);
        fnv1a_mix_vec3(h, m.body_inertia[cb]);
        fnv1a_mix_vec3(h, m.body_com[cb]);
        if (cb < m.body_gravity_scale.size()) fnv1a_mix_f32(h, m.body_gravity_scale[cb]);
        if (cb < m.body_kinematic.size()) fnv1a_mix_i32(h, static_cast<int32_t>(m.body_kinematic[cb]));
        if (cb < m.body_linear_damping.size()) fnv1a_mix_f32(h, m.body_linear_damping[cb]);
        if (cb < m.body_angular_damping.size()) fnv1a_mix_f32(h, m.body_angular_damping[cb]);

        for (int32_t d = m.joint_qd_start[jj]; d < m.joint_qd_start[jj + 1u]; ++d) {
            const size_t dd = static_cast<size_t>(d);
            fnv1a_mix_vec3(h, m.solve_axis(d));
            fnv1a_mix_f32(h, m.armature[dd]);
            fnv1a_mix_f32(h, m.target_ke[dd]);
            fnv1a_mix_f32(h, m.target_kd[dd]);
            fnv1a_mix_f32(h, m.passive_stiffness[dd]);
            fnv1a_mix_f32(h, m.passive_damping[dd]);
            fnv1a_mix_f32(h, m.spring_reference[dd]);
            fnv1a_mix_f32(h, m.effort_limit[dd]);
            fnv1a_mix_u64(h, static_cast<uint64_t>(m.clamps_explicit_drive_effort[dd]));
            fnv1a_mix_f32(h, m.velocity_limit[dd]);
        }
    }
    return h == 0ULL ? 1ULL : h;
}

TraceTape trace_articulation_metal_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    const ArtSpan sp = compute_art_span(m, art);
    if (!art_metal_dynamics_eligible(m, opt, sp)) return TraceTape{};
    const int32_t nb = sp.nb;
    const int32_t nq = sp.nq;
    const int32_t nd = sp.nd;
    const int32_t l_stride = nd * nd;

    TraceTape tape;
    TraceTape::Scope scope(tape);

    const uint32_t slot_q    = tape.add_input_slot("q", static_cast<uint32_t>(nq));
    const uint32_t slot_qd   = tape.add_input_slot("qd", static_cast<uint32_t>(nd));
    const uint32_t slot_tp   = tape.add_input_slot("target_pos", static_cast<uint32_t>(nd));
    const uint32_t slot_tv   = tape.add_input_slot("target_vel", static_cast<uint32_t>(nd));
    const uint32_t slot_tau  = tape.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
    const uint32_t slot_grav = tape.add_input_slot("gravity", 3u);
    const uint32_t slot_dt   = tape.add_input_slot("dt", 1u);
    const uint32_t slot_rad  = tape.add_input_slot("body_radius", static_cast<uint32_t>(nb));

    const uint32_t out_body_q     = tape.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
    const uint32_t out_body_com   = tape.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
    const uint32_t out_art_origin = tape.add_output_slot("art_origin", 4u);
    const uint32_t out_joint_s    = tape.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
    const uint32_t out_qd_work    = tape.add_output_slot("qd_work", static_cast<uint32_t>(nd));
    const uint32_t out_vhat       = tape.add_output_slot("v_hat", static_cast<uint32_t>(nd));
    const uint32_t out_L          = tape.add_output_slot("L_ltl", static_cast<uint32_t>(l_stride));
    const uint32_t out_speed      = tape.add_output_slot("body_speed", static_cast<uint32_t>(nb));
    const uint32_t out_motion     = tape.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

    std::vector<TraceScalar> q(static_cast<size_t>(nq));
    for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
    std::vector<TraceScalar> qd(static_cast<size_t>(nd));
    std::vector<TraceScalar> tp(static_cast<size_t>(nd));
    std::vector<TraceScalar> tv(static_cast<size_t>(nd));
    std::vector<TraceScalar> atau(static_cast<size_t>(nd));
    for (int32_t i = 0; i < nd; ++i) {
        qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
        tp[static_cast<size_t>(i)]   = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
        tv[static_cast<size_t>(i)]   = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
        atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
    }
    const Vec3<TraceScalar> gravity(
        TraceScalar::input(slot_grav, 0u),
        TraceScalar::input(slot_grav, 1u),
        TraceScalar::input(slot_grav, 2u));
    const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
    std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
    }

    const DynamicParamInputs no_dyn{};
    TracedArtKinDyn kd = trace_art_kin_id_tau_crba(
        m, opt, art, q.data(), qd.data(), tp.data(), tv.data(), atau.data(),
        gravity, dt_s, no_dyn,
        sp.q_start, sp.dof_start, sp.body_start, sp.nb, sp.j_start,
        /*prescale_velocities=*/true, body_radius.data());

    record_art_metal_kin_outputs(
        tape, m, art, kd, sp.body_start, sp.body_start, sp.dof_start, 0,
        out_body_q, out_body_com, out_art_origin, out_joint_s, out_qd_work, out_speed, out_motion);

    if (nd > 0) {
        const TraceScalar zero = ops::zero<TraceScalar>();
        const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
        const auto dof_parent = build_art_dof_parent(m, art);
        const auto hl_indices = build_art_hl_indices(dof_parent);
        std::vector<TraceScalar> L_art(static_cast<size_t>(l_stride), zero);
        std::vector<TraceScalar> scale(static_cast<size_t>(nd), zero);
        std::vector<TraceScalar> v_hat(static_cast<size_t>(nd), zero);

        equilibrated_reverse_cholesky_sparse<TraceScalar>(
            kd.H.data(), L_art.data(), scale.data(), dof_parent, nd, rel_load);

        predictor_art_traced(
            m, art, L_art.data(), dof_parent, /*use_reverse_cholesky=*/true,
            kd.body_q.data(), kd.qd_work.data(), kd.tau.data(), v_hat.data(), dt_s,
            no_dyn, sp.dof_start, sp.body_start);

        for (int32_t d = 0; d < nd; ++d) {
            tape.record_output(out_vhat, static_cast<uint32_t>(d), v_hat[static_cast<size_t>(d)].id);
        }
        for (uint32_t idx : hl_indices) {
            tape.record_output(out_L, idx, L_art[idx].id);
        }
    }

    tape.compact_dce();
    return tape;
}

StagedArticulationMetalDynamics trace_articulation_metal_staged_dynamics(
    const ModelData& m,
    const Options& opt,
    int32_t art
) {
    StagedArticulationMetalDynamics plan;
    const ArtSpan sp = compute_art_span(m, art);
    if (!art_metal_dynamics_eligible(m, opt, sp) || sp.nd <= 0) return plan;

    const int32_t nb = sp.nb;
    const int32_t nq = sp.nq;
    const int32_t nd = sp.nd;
    const auto dof_parent = build_art_dof_parent(m, art);
    plan.h_l_indices = build_art_hl_indices(dof_parent);
    plan.nq = nq;
    plan.nd = nd;
    plan.nb = nb;
    plan.root_is_free = m.art_root_is_free[static_cast<size_t>(art)] != 0;
    const uint32_t hnz_count = static_cast<uint32_t>(plan.h_l_indices.size());
    const DynamicParamInputs no_dyn{};

    // Stage 0: FK -> ID -> Tau -> CRBA (H_nz written in-place to oL, tau in-place to oVHat).
    {
        TraceTape& t0 = plan.stage0_fk_id_crba;
        TraceTape::Scope scope(t0);

        const uint32_t slot_q    = t0.add_input_slot("q", static_cast<uint32_t>(nq));
        const uint32_t slot_qd   = t0.add_input_slot("qd", static_cast<uint32_t>(nd));
        const uint32_t slot_tp   = t0.add_input_slot("target_pos", static_cast<uint32_t>(nd));
        const uint32_t slot_tv   = t0.add_input_slot("target_vel", static_cast<uint32_t>(nd));
        const uint32_t slot_tau  = t0.add_input_slot("applied_tau", static_cast<uint32_t>(nd));
        const uint32_t slot_grav = t0.add_input_slot("gravity", 3u);
        const uint32_t slot_dt   = t0.add_input_slot("dt", 1u);
        const uint32_t slot_rad  = t0.add_input_slot("body_radius", static_cast<uint32_t>(nb));

        const uint32_t out_body_q     = t0.add_output_slot("body_q", static_cast<uint32_t>(8 * nb));
        const uint32_t out_body_com   = t0.add_output_slot("body_com", static_cast<uint32_t>(4 * nb));
        const uint32_t out_art_origin = t0.add_output_slot("art_origin", 4u);
        const uint32_t out_joint_s    = t0.add_output_slot("joint_s", static_cast<uint32_t>(6 * nd));
        const uint32_t out_qd_work    = t0.add_output_slot("qd_work", static_cast<uint32_t>(nd));
        const uint32_t out_tau        = t0.add_output_slot("tau_inplace", static_cast<uint32_t>(nd));
        const uint32_t out_hnz        = t0.add_output_slot("H_nz_inplace", hnz_count);
        const uint32_t out_speed      = t0.add_output_slot("body_speed", static_cast<uint32_t>(nb));
        const uint32_t out_motion     = t0.add_output_slot("body_motion", static_cast<uint32_t>(6 * nb));

        std::vector<TraceScalar> q(static_cast<size_t>(nq));
        for (int32_t i = 0; i < nq; ++i) q[static_cast<size_t>(i)] = TraceScalar::input(slot_q, static_cast<uint32_t>(i));
        std::vector<TraceScalar> qd(static_cast<size_t>(nd));
        std::vector<TraceScalar> tp(static_cast<size_t>(nd));
        std::vector<TraceScalar> tv(static_cast<size_t>(nd));
        std::vector<TraceScalar> atau(static_cast<size_t>(nd));
        for (int32_t i = 0; i < nd; ++i) {
            qd[static_cast<size_t>(i)]   = TraceScalar::input(slot_qd, static_cast<uint32_t>(i));
            tp[static_cast<size_t>(i)]   = TraceScalar::input(slot_tp, static_cast<uint32_t>(i));
            tv[static_cast<size_t>(i)]   = TraceScalar::input(slot_tv, static_cast<uint32_t>(i));
            atau[static_cast<size_t>(i)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(i));
        }
        const Vec3<TraceScalar> gravity(
            TraceScalar::input(slot_grav, 0u),
            TraceScalar::input(slot_grav, 1u),
            TraceScalar::input(slot_grav, 2u));
        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);
        std::vector<TraceScalar> body_radius(static_cast<size_t>(nb));
        for (int32_t b = 0; b < nb; ++b) {
            body_radius[static_cast<size_t>(b)] = TraceScalar::input(slot_rad, static_cast<uint32_t>(b));
        }

        TracedArtKinDyn kd = trace_art_kin_id_tau_crba(
            m, opt, art, q.data(), qd.data(), tp.data(), tv.data(), atau.data(),
            gravity, dt_s, no_dyn,
            sp.q_start, sp.dof_start, sp.body_start, sp.nb, sp.j_start,
            /*prescale_velocities=*/true, body_radius.data());

        record_art_metal_kin_outputs(
            t0, m, art, kd, sp.body_start, sp.body_start, sp.dof_start, 0,
            out_body_q, out_body_com, out_art_origin, out_joint_s, out_qd_work, out_speed, out_motion);

        for (int32_t d = 0; d < nd; ++d) {
            t0.record_output(out_tau, static_cast<uint32_t>(d), kd.tau[static_cast<size_t>(d)].id);
        }
        for (uint32_t k = 0; k < hnz_count; ++k) {
            t0.record_output(out_hnz, k, kd.H[plan.h_l_indices[k]].id);
        }
        t0.compact_dce();
    }

    // Stage 1: Sparse Reverse Equilibrated Cholesky + Predictor (in place over oL and oVHat).
    {
        TraceTape& t1 = plan.stage1_cholesky_predict;
        TraceTape::Scope scope(t1);

        const uint32_t slot_hnz = t1.add_input_slot("H_nz", hnz_count);
        const uint32_t slot_tau = t1.add_input_slot("tau", static_cast<uint32_t>(nd));
        const uint32_t slot_qdw = t1.add_input_slot("qd_work", static_cast<uint32_t>(nd));
        const uint32_t slot_bq0 = t1.add_input_slot("body_q_root", 8u);
        const uint32_t slot_dt  = t1.add_input_slot("dt", 1u);

        const uint32_t out_lnz  = t1.add_output_slot("L_nz", hnz_count);
        const uint32_t out_vhat = t1.add_output_slot("v_hat", static_cast<uint32_t>(nd));

        const TraceScalar zero = ops::zero<TraceScalar>();
        const TraceScalar rel_load = ops::constant<TraceScalar>(static_cast<double>(opt.mass_matrix_relative_load));
        const TraceScalar dt_s = TraceScalar::input(slot_dt, 0u);

        std::vector<TraceScalar> H_art(static_cast<size_t>(nd * nd), zero);
        for (uint32_t k = 0; k < hnz_count; ++k) {
            H_art[plan.h_l_indices[k]] = TraceScalar::input(slot_hnz, k);
        }
        std::vector<TraceScalar> tau(static_cast<size_t>(nd));
        std::vector<TraceScalar> qd_work(static_cast<size_t>(nd));
        for (int32_t d = 0; d < nd; ++d) {
            tau[static_cast<size_t>(d)] = TraceScalar::input(slot_tau, static_cast<uint32_t>(d));
            qd_work[static_cast<size_t>(d)] = TraceScalar::input(slot_qdw, static_cast<uint32_t>(d));
        }
        std::vector<Transform<TraceScalar>> body_q(static_cast<size_t>(nb));
        if (sp.nb == 1 && plan.root_is_free) {
            body_q[0].pos = Vec3<TraceScalar>(
                TraceScalar::input(slot_bq0, 0u), TraceScalar::input(slot_bq0, 1u), TraceScalar::input(slot_bq0, 2u));
            body_q[0].rot = Quat<TraceScalar>(
                TraceScalar::input(slot_bq0, 4u), TraceScalar::input(slot_bq0, 5u),
                TraceScalar::input(slot_bq0, 6u), TraceScalar::input(slot_bq0, 7u));
        }

        std::vector<TraceScalar> L_art(static_cast<size_t>(nd * nd), zero);
        std::vector<TraceScalar> scale(static_cast<size_t>(nd), zero);
        std::vector<TraceScalar> v_hat(static_cast<size_t>(nd), zero);

        equilibrated_reverse_cholesky_sparse<TraceScalar>(
            H_art.data(), L_art.data(), scale.data(), dof_parent, nd, rel_load);

        predictor_art_traced(
            m, art, L_art.data(), dof_parent, /*use_reverse_cholesky=*/true,
            body_q.data(), qd_work.data(), tau.data(), v_hat.data(), dt_s,
            no_dyn, sp.dof_start, sp.body_start);

        for (uint32_t k = 0; k < hnz_count; ++k) {
            t1.record_output(out_lnz, k, L_art[plan.h_l_indices[k]].id);
        }
        for (int32_t d = 0; d < nd; ++d) {
            t1.record_output(out_vhat, static_cast<uint32_t>(d), v_hat[static_cast<size_t>(d)].id);
        }
        t1.compact_dce();
    }
    return plan;
}

std::string emit_metal_articulation_dynamics_kernel(
    const TraceTape& tape,
    const std::string& kernel_name,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
) {
    uint64_t nq = 0, nd = 0, nb = 0, na = 0, l_art = 0;
    if (!validate_dynamics_tape_slots(tape, /*single_articulation=*/true, nq, nd, nb, na, l_art)) {
        return "";
    }
    if (nq_world < nq || nd_world < nd || nb_world < nb || na_world < 1u || l_stride_world < l_art) {
        return "";
    }
    const bool has_motion_out = (tape.output_slots().size() == 9u);

    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    const std::string fn = sanitize_ident(kernel_name, "steel_baked_art_dyn");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal per-articulation-class parallel dynamics kernel)\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);
    emit_art_params_and_preamble(os, fn, nq_world, nd_world, nb_world, na_world, l_stride_world, true);

    const std::vector<std::string> in_exprs = {"q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"};
    std::vector<std::string> out_exprs = {
        "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed"
    };
    if (has_motion_out) out_exprs.push_back("oMotion");

    SsaEmitOptions ssa;
    ssa.target = CodegenTarget::MetalSL;
    ssa.single_precision = true;
    ssa.schedule_live_range = true;
    ssa.enable_sincos_fusion = true;
    ssa.eager_output_stores = true;
    ssa.output_guards.push_back({6u, "P.refreshMass != 0u"});
    if (has_motion_out) ssa.output_guards.push_back({8u, "P.predictContacts != 0u"});
    // Every recorded entry in `out_L` is on an ancestor chain and MUST be written explicitly.
    ssa.skip_zero_const_out_slot = UINT32_MAX;
    emit_ssa_body(os, tape, ssa, in_exprs, out_exprs, "    ", "");
    os << "}\n";
    return os.str();
}

std::string emit_metal_articulation_staged_dynamics_kernels(
    const StagedArticulationMetalDynamics& plan,
    const std::string& prefix,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world
) {
    const TraceTape& s0 = plan.stage0_fk_id_crba;
    const TraceTape& s1 = plan.stage1_cholesky_predict;
    if (s0.outputs().empty() || s1.outputs().empty() || plan.h_l_indices.empty() ||
        plan.nq < 0 || plan.nd <= 0 || plan.nb <= 0) {
        return "";
    }
    const uint64_t nq = static_cast<uint64_t>(plan.nq);
    const uint64_t nd = static_cast<uint64_t>(plan.nd);
    const uint64_t nb = static_cast<uint64_t>(plan.nb);
    const uint64_t hnz = static_cast<uint64_t>(plan.h_l_indices.size());
    const uint64_t l_art = nd * nd;

    if (nq_world < nq || nd_world < nd || nb_world < nb || na_world < 1u || l_stride_world < l_art) {
        return "";
    }
    for (uint32_t idx : plan.h_l_indices) {
        if (static_cast<uint64_t>(idx) >= l_art) return "";
    }

    if (!tape_inputs_fit(s0, 8u) || s0.output_slots().size() != 9u ||
        !tape_inputs_fit(s1, 5u) || s1.output_slots().size() != 2u) {
        return "";
    }
    const auto& s0_in = s0.input_slots();
    const auto& s0_out = s0.output_slots();
    const auto& s1_in = s1.input_slots();
    const auto& s1_out = s1.output_slots();
    if (s0_in[0].size != nq || s0_in[1].size != nd || s0_in[2].size != nd ||
        s0_in[3].size != nd || s0_in[4].size != nd || s0_in[5].size != 3u ||
        s0_in[6].size != 1u || s0_in[7].size != nb ||
        s0_out[0].size != 8u * nb || s0_out[1].size != 4u * nb || s0_out[2].size != 4u ||
        s0_out[3].size != 6u * nd || s0_out[4].size != nd || s0_out[5].size != nd ||
        s0_out[6].size != hnz || s0_out[7].size != nb || s0_out[8].size != 6u * nb ||
        s1_in[0].size != hnz || s1_in[1].size != nd || s1_in[2].size != nd ||
        s1_in[3].size != 8u || s1_in[4].size != 1u ||
        s1_out[0].size != hnz || s1_out[1].size != nd) {
        return "";
    }

    std::vector<uint8_t> l0, i0, l1, i1;
    bool e0 = false, lg0 = false, e1 = false, lg1 = false;
    compute_liveness(s0, l0, i0, e0, lg0);
    compute_liveness(s1, l1, i1, e1, lg1);

    const std::string pfx = sanitize_ident(prefix, "steel_staged_art");
    std::ostringstream os;
    os << "// Generated by SteelRefTools (Metal in-place 2-stage fissioned articulation dynamics)\n"
       << "// Requires mass_matrix_interval == 1 (refreshMass != 0): stage0 writes ancestor-chain H\n"
       << "// into oL in place, and stage1 overwrites every ancestor-chain entry with factored L.\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n\n";
    emit_metal_math_helpers(os, e0 || e1, lg0 || lg1);

    // Stage 0: unconditionally writes all ancestor-chain H entries to oL and tau to oVHat.
    emit_art_params_and_preamble(
        os, pfx + "_stage0", nq_world, nd_world, nb_world, na_world, l_stride_world, true);
    {
        const std::vector<std::string> in0 = {"q", "qd", "tp", "tv", "atau", "grav", "dtArr", "rad"};
        const std::vector<std::string> out0 = {
            "oBodyQ", "oBodyCom", "oArtOrigin", "oJointS", "oQdWork", "oVHat", "oL", "oSpeed", "oMotion"
        };
        std::vector<std::vector<uint32_t>> out0_remap(9u);
        out0_remap[6u] = plan.h_l_indices;

        SsaEmitOptions ssa0;
        ssa0.target = CodegenTarget::MetalSL;
        ssa0.single_precision = true;
        ssa0.schedule_live_range = true;
        ssa0.enable_sincos_fusion = true;
        ssa0.eager_output_stores = true;
        ssa0.output_guards.push_back({8u, "P.predictContacts != 0u"});
        ssa0.out_index_remap = &out0_remap;
        ssa0.skip_zero_const_out_slot = UINT32_MAX;
        emit_ssa_body(os, s0, ssa0, in0, out0, "    ", "s0_");
    }
    os << "}\n\n";

    // Stage 1: unconditionally factors H -> L in place and writes EVERY ancestor-chain entry.
    // Eager output stores are disabled because stage1 aliases oL (H_nz -> L_nz) and oVHat (tau -> v_hat).
    emit_art_params_and_preamble(
        os, pfx + "_stage1", nq_world, nd_world, nb_world, na_world, l_stride_world, false);
    {
        const std::vector<std::string> in1 = {"oL", "oVHat", "oQdWork", "oBodyQ", "dtArr"};
        const std::vector<std::string> out1 = {"oL", "oVHat"};
        std::vector<std::vector<uint32_t>> in1_remap(5u);
        in1_remap[0u] = plan.h_l_indices;
        std::vector<std::vector<uint32_t>> out1_remap(2u);
        out1_remap[0u] = plan.h_l_indices;

        SsaEmitOptions ssa1;
        ssa1.target = CodegenTarget::MetalSL;
        ssa1.single_precision = true;
        ssa1.schedule_live_range = true;
        ssa1.enable_sincos_fusion = true;
        ssa1.eager_output_stores = false;
        ssa1.in_index_remap = &in1_remap;
        ssa1.out_index_remap = &out1_remap;
        ssa1.skip_zero_const_out_slot = UINT32_MAX;
        emit_ssa_body(os, s1, ssa1, in1, out1, "    ", "s1_");
    }
    os << "}\n";
    return os.str();
}

std::string emit_metal_sparse_response_helpers(
    const ModelData& m,
    int32_t world
) {
    if (m.world_count <= 0) return "";
    if (m.world_count > 1 && !m.is_uniform_world_layout) return "";

    const WorldSpan span = compute_world_span(m, world);
    if (!span.valid || span.art_end <= span.art_start) return "";
    const int32_t na = span.art_end - span.art_start;

    constexpr int32_t kMaxArtNd = 48;
    constexpr size_t kMaxDistinctClasses = 12u;

    struct SparsityClass {
        int32_t nd = 0;
        std::vector<int32_t> dof_parent;
    };
    std::vector<SparsityClass> classes;
    std::vector<int32_t> art_class(static_cast<size_t>(na), 0);
    int32_t max_art_nd = 0;

    for (int32_t la = 0; la < na; ++la) {
        const int32_t art = span.art_start + la;
        const size_t a = static_cast<size_t>(art);
        if (a >= m.art_dof_count.size()) return "";
        const int32_t nd = m.art_dof_count[a];
        if (nd < 0 || nd > kMaxArtNd) return "";
        if (nd > max_art_nd) max_art_nd = nd;
        auto dp = build_art_dof_parent(m, art);
        int32_t found = -1;
        for (size_t c = 0; c < classes.size(); ++c) {
            if (classes[c].nd == nd && classes[c].dof_parent == dp) {
                found = static_cast<int32_t>(c);
                break;
            }
        }
        if (found < 0) {
            if (classes.size() >= kMaxDistinctClasses) return "";
            found = static_cast<int32_t>(classes.size());
            classes.push_back(SparsityClass{nd, std::move(dp)});
        }
        art_class[static_cast<size_t>(la)] = found;
    }
    if (max_art_nd <= 0) return "";

    // Explicitly verify every world in [0, world_count) shares identical (na, art_dof_count, dof_parent).
    for (int32_t w = 0; w < m.world_count; ++w) {
        if (w == world) continue;
        const WorldSpan ws = compute_world_span(m, w);
        if (!ws.valid || (ws.art_end - ws.art_start) != na) return "";
        for (int32_t la = 0; la < na; ++la) {
            const int32_t art_w = ws.art_start + la;
            const auto& cls = classes[static_cast<size_t>(art_class[static_cast<size_t>(la)])];
            if (m.art_dof_count[static_cast<size_t>(art_w)] != cls.nd) return "";
            if (build_art_dof_parent(m, art_w) != cls.dof_parent) return "";
        }
    }

    std::ostringstream os;
    os << "// Auto-generated by SteelRefTools: static ancestor-tree sparse steel_response helpers\n"
       << "#include <metal_stdlib>\n"
       << "using namespace metal;\n"
       << "#define STEEL_COMPILED_SPARSE_RESPONSE 1\n"
       << "#define STEEL_COMPILED_NA_PER_WORLD " << na << "\n"
       << "#define STEEL_COMPILED_MAX_ART_DOF " << std::max(1, max_art_nd) << "\n\n";

    if (classes.size() > 1u) {
        os << "constant uchar kSteelCompiledArtSparsityClass[" << na << "] = { ";
        for (int32_t la = 0; la < na; ++la) {
            if (la > 0) os << ", ";
            os << art_class[static_cast<size_t>(la)];
        }
        os << " };\n\n";
    }

    auto emit_class_backsolve = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        os << pad << "int firstNz = " << n << ";\n";
        for (int32_t r = n - 1; r >= 0; --r) {
            os << pad << "if (y[" << r << "] != 0.0f) {\n"
               << pad << "    firstNz = " << r << ";\n"
               << pad << "    const float yr = y[" << r << "] / L[" << (r * n + r) << "];\n"
               << pad << "    y[" << r << "] = yr;\n";
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                os << pad << "    y[" << p << "] = fma(-L[" << (r * n + p) << "], yr, y[" << p << "]);\n";
            }
            os << pad << "}\n";
        }
        os << pad << "return firstNz;\n";
    };

    auto emit_class_fwsolve = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        for (int32_t r = 0; r < n; ++r) {
            os << pad << "if (" << r << " >= firstNz) {\n"
               << pad << "    float sv = y[" << r << "];\n";
            std::vector<int32_t> anc;
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                anc.push_back(p);
            }
            std::reverse(anc.begin(), anc.end());
            for (int32_t p : anc) {
                os << pad << "    sv = fma(-L[" << (r * n + p) << "], y[" << p << "], sv);\n";
            }
            os << pad << "    y[" << r << "] = sv / L[" << (r * n + r) << "];\n"
               << pad << "}\n";
        }
    };

    auto emit_class_backsolve_pair = [&](const SparsityClass& sc, const char* pad) {
        const int32_t n = sc.nd;
        os << pad << "float tc = 0.0f;\n";
        for (int32_t r = n - 1; r >= 0; --r) {
            os << pad << "if (y[" << r << "] != 0.0f || yNext[" << r << "] != 0.0f) {\n"
               << pad << "    const float invL = 1.0f / L[" << (r * n + r) << "];\n"
               << pad << "    const float yr = y[" << r << "] * invL;\n"
               << pad << "    const float yn = yNext[" << r << "] * invL;\n"
               << pad << "    y[" << r << "] = yr; yNext[" << r << "] = yn;\n"
               << pad << "    tc = fma(yr, yn, tc);\n";
            for (int32_t p = sc.dof_parent[static_cast<size_t>(r)]; p >= 0;
                 p = sc.dof_parent[static_cast<size_t>(p)]) {
                os << pad << "    { const float lrk = L[" << (r * n + p) << "]; y[" << p
                   << "] = fma(-lrk, yr, y[" << p << "]); yNext[" << p
                   << "] = fma(-lrk, yn, yNext[" << p << "]); }\n";
            }
            os << pad << "}\n";
        }
        os << pad << "return tc;\n";
    };

    os << "static inline int steel_compiled_sparse_backsolve(int art, const device float* L, thread float* y) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_backsolve(classes[0], "    ");
    } else {
        os << "    if (art < 0) return STEEL_COMPILED_MAX_ART_DOF;\n"
           << "    const uchar cls = kSteelCompiledArtSparsityClass[uint(art) % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_backsolve(classes[c], "        ");
            os << "    }\n";
        }
        os << "    default: return STEEL_COMPILED_MAX_ART_DOF;\n    }\n";
    }
    os << "}\n\n";

    os << "static inline void steel_compiled_sparse_fwsolve(int art, const device float* L, thread float* y, int firstNz) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_fwsolve(classes[0], "    ");
    } else {
        os << "    if (art < 0) return;\n"
           << "    const uchar cls = kSteelCompiledArtSparsityClass[uint(art) % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_fwsolve(classes[c], "        ");
            os << "        break;\n    }\n";
        }
        os << "    default: break;\n    }\n";
    }
    os << "}\n\n";

    os << "static inline float steel_compiled_sparse_backsolve_pair(int art, const device float* L, thread float* y, thread float* yNext) {\n";
    if (classes.size() == 1u) {
        os << "    (void)art;\n";
        emit_class_backsolve_pair(classes[0], "    ");
    } else {
        os << "    if (art < 0) return 0.0f;\n"
           << "    const uchar cls = kSteelCompiledArtSparsityClass[uint(art) % STEEL_COMPILED_NA_PER_WORLD];\n"
           << "    switch (cls) {\n";
        for (size_t c = 0; c < classes.size(); ++c) {
            os << "    case " << c << ": {\n";
            emit_class_backsolve_pair(classes[c], "        ");
            os << "    }\n";
        }
        os << "    default: return 0.0f;\n    }\n";
    }
    os << "}\n\n";

    return os.str();
}

}  // namespace steel_ref
