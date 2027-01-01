// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/constraints/closure_direct.hpp"
#include "steel_ref/constraints/closures.hpp"
#include "steel_ref/constraints/friction.hpp"
#include "steel_ref/constraints/friction_patches.hpp"
#include "steel_ref/constraints/impact.hpp"
#include "steel_ref/constraints/pgs_solver.hpp"
#include "steel_ref/constraints/pinch_blocks.hpp"
#include "steel_ref/constraints/propagation.hpp"
#include "steel_ref/constraints/row_assembly.hpp"
#include "steel_ref/dynamics/dynamics_kernels.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

inline void record_slot_body(WorldRows& r, int32_t row, int32_t slot, int32_t body) noexcept {
    const size_t idx = static_cast<size_t>(row) * 2u + static_cast<size_t>(slot);
    const int32_t current = r.slot_body[idx];
    r.slot_body[idx] = (current == -1 || current == body) ? body : -3;
}

inline float depenetration_speed(const ModelData& m, const Options& opt, int32_t body_a, int32_t body_b) noexcept {
    auto speed = [&](int32_t body) noexcept -> float {
        if (body < 0 || static_cast<size_t>(body) >= m.body_max_depenetration_speed.size()) {
            return std::numeric_limits<float>::infinity();
        }
        const float authored = m.body_max_depenetration_speed[static_cast<size_t>(body)];
        return authored > 0.0f ? authored : opt.max_depenetration_velocity;
    };
    return std::min(speed(body_a), speed(body_b));
}

inline bool art_holds_cable(const ModelData& m, int32_t art) noexcept {
    const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
    const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
    for (int32_t j = j0; j < j1; ++j) {
        if (m.joint_type[static_cast<size_t>(j)] == static_cast<int32_t>(JointType::Cable)) {
            return true;
        }
    }
    return false;
}

inline bool has_free_angular_materials(const ModelData& m) noexcept {
    if (m.ground_angular_friction.x > 0.0f || m.ground_angular_friction.y > 0.0f) return true;
    for (const auto& v : m.body_angular_friction) {
        if (v.x > 0.0f || v.y > 0.0f) return true;
    }
    for (const auto& v : m.static_angular_friction) {
        if (v.x > 0.0f || v.y > 0.0f) return true;
    }
    for (const auto& v : m.contact_shape_angular_friction) {
        if (v.x > 0.0f || v.y > 0.0f) return true;
    }
    return false;
}

/// Exact mirror of `SteelMetalRodTree.isEligible` (used to decide deferred propagation on cable trees).
bool is_rod_tree_eligible(const ModelData& m, const Options& opt, ContactResponse response) noexcept {
    if (response != ContactResponse::Propagation) return false;
    bool has_cable = false;
    for (int32_t t : m.joint_type) {
        if (t == static_cast<int32_t>(JointType::Cable)) {
            has_cable = true;
            break;
        }
    }
    if (!has_cable) return false;
    if (opt.observables != kObserveNone) return false;
    if (m.has_contact_torsion || m.has_contact_adhesion) return false;
    if (!m.kinematic_rotations.empty()) return false;
    if (opt.velocity_iterations > 0) return false;
    if (m.ground_restitution != 0.0f) return false;
    for (float r : m.body_restitution) { if (r > 0.0f) return false; }
    for (float r : m.static_restitution) { if (r > 0.0f) return false; }
    if (has_free_angular_materials(m)) return false;
    for (float f : m.joint_friction) { if (f > 0.0f) return false; }
    for (float c : m.joint_friction_load_coeff) { if (c > 0.0f) return false; }
    for (float v : m.velocity_limit) { if (v > 0.0f && std::isfinite(v)) return false; }

    for (const auto& mimic : m.mimics) {
        if (!mimic.enabled) continue;
        if (!std::isfinite(mimic.offset) || !std::isfinite(mimic.scale)) return false;
        if (mimic.follower_dof < 0 || static_cast<size_t>(mimic.follower_dof) >= m.dof_joint.size() ||
            mimic.leader_dof < 0 || static_cast<size_t>(mimic.leader_dof) >= m.dof_joint.size() ||
            mimic.follower_dof == mimic.leader_dof) {
            return false;
        }
        const int32_t jf = m.dof_joint[static_cast<size_t>(mimic.follower_dof)];
        const int32_t jl = m.dof_joint[static_cast<size_t>(mimic.leader_dof)];
        const int32_t tf = m.joint_type[static_cast<size_t>(jf)];
        const int32_t tl = m.joint_type[static_cast<size_t>(jl)];
        const bool sf = (tf == static_cast<int32_t>(JointType::Revolute) ||
                         tf == static_cast<int32_t>(JointType::Prismatic));
        const bool sl = (tl == static_cast<int32_t>(JointType::Revolute) ||
                         tl == static_cast<int32_t>(JointType::Prismatic));
        if (!sf || !sl) return false;
        if (m.art_world[static_cast<size_t>(m.joint_art[static_cast<size_t>(jf)])] !=
            m.art_world[static_cast<size_t>(m.joint_art[static_cast<size_t>(jl)])]) {
            return false;
        }
    }

    for (size_t c = 0; c < m.closure_body_a.size(); ++c) {
        const bool is_cable = c < m.closure_is_cable.size() && m.closure_is_cable[c] != 0;
        const bool hinge = !is_cable && c < m.closure_hinge_axis_a.size() &&
                           (m.closure_hinge_axis_a[c].x != 0.0f ||
                            m.closure_hinge_axis_a[c].y != 0.0f ||
                            m.closure_hinge_axis_a[c].z != 0.0f);
        const int32_t lock_rot = c < m.closure_lock_rot.size() ? m.closure_lock_rot[c] : 0;
        const float damp = c < m.closure_damping.size() ? m.closure_damping[c] : 0.0f;
        const float arm = c < m.closure_armature.size() ? m.closure_armature[c] : 0.0f;
        const float frac = c < m.closure_fracture.size() ? m.closure_fracture[c]
                                                         : std::numeric_limits<float>::infinity();
        if (hinge) return false;
        if (!is_cable && !((lock_rot == 0 || lock_rot == 1) && damp == 0.0f && arm == 0.0f)) return false;
        if (std::isfinite(frac) && frac >= 0.0f) return false;
    }

    for (size_t j = 0; j < m.joint_type.size(); ++j) {
        const int32_t t = m.joint_type[j];
        if (t == static_cast<int32_t>(JointType::Ball) || t == static_cast<int32_t>(JointType::Free)) {
            for (int32_t d = m.joint_qd_start[j]; d < m.joint_qd_start[j + 1u]; ++d) {
                const size_t du = static_cast<size_t>(d);
                if (m.passive_damping[du] > 0.0f || m.passive_stiffness[du] > 0.0f ||
                    m.target_ke[du] > 0.0f || m.target_kd[du] > 0.0f) {
                    return false;
                }
            }
        }
    }
    return true;
}

/// Helper: iterate member contact rows of a RowType::Torsion row `t_row`.
template <typename Fn>
inline void for_each_torsion_member(const WorldRows& r, int32_t t_row, Fn&& fn) {
    const size_t tu = static_cast<size_t>(t_row);
    const int32_t start = r.torsion_start[tu];
    const int32_t end = r.torsion_end[tu];
    if (start < 0 || end <= start || end > r.count) return;
    const bool has_stamps = (r.torsion_start[static_cast<size_t>(start)] == t_row);
    for (int32_t n = start; n < end; ++n) {
        const size_t nu = static_cast<size_t>(n);
        if (r.type[nu] != RowType::Contact) continue;
        if (has_stamps && r.torsion_start[nu] != t_row) continue;
        fn(n);
    }
}

// ── Pinch Block constants & helpers (PinchBlockCore.metal + PinchBlocks.metal) ──

constexpr int32_t kPinchKMax = 64;
constexpr int32_t kPinchKG = 16;
constexpr int32_t kPinchNB = 3 * kPinchKG;  // 48
constexpr int32_t kPinchGCap = (kPinchKMax / kPinchKG) * kPinchNB * kPinchNB;
constexpr float kPinchTau = 0.75f;
constexpr float kPinchOppose = 0.5f;
constexpr int32_t kPinchFWSteps = 8;
constexpr float kPinchCoupling = 0.05f;
constexpr int32_t kPinchInnerMax = 64;
constexpr float kPinchTol = 1.0e-5f;

inline int32_t pinch_uf_find(int32_t* uf, int32_t x) noexcept {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

int32_t pinch_fw_mark_core(
    int32_t k,
    const int32_t* cand_flag,
    const int32_t* cand_body_a,
    const int32_t* cand_body_b,
    const Vec3f* cand_norm,
    int32_t* cand_core
) noexcept {
    int32_t tested_bodies[kPinchKMax];
    int32_t tested_pinched[kPinchKMax];
    int32_t any_core = 0;
    int32_t n_tested = 0;

    for (int32_t p = 0; p < k; ++p) {
        const int32_t f = cand_flag[p];
        for (int32_t side = 0; side < 2; ++side) {
            if ((f & (1 << side)) == 0) continue;
            const int32_t body = (side == 0) ? cand_body_a[p] : cand_body_b[p];
            int32_t t_idx = -1;
            for (int32_t t = 0; t < n_tested; ++t) {
                if (tested_bodies[t] == body) {
                    t_idx = t;
                    break;
                }
            }
            int32_t is_pinched = 0;
            if (t_idx >= 0) {
                is_pinched = tested_pinched[t_idx];
            } else {
                Vec3f v = Vec3f::zero();
                bool started = false;
                for (int32_t step = 0; step <= kPinchFWSteps; ++step) {
                    float best = 1.0e30f;
                    Vec3f nbest = v;
                    for (int32_t q = 0; q < k; ++q) {
                        const int32_t fq = cand_flag[q];
                        for (int32_t ys = 0; ys < 2; ++ys) {
                            if ((fq & (1 << ys)) == 0) continue;
                            const int32_t by = (ys == 0) ? cand_body_a[q] : cand_body_b[q];
                            if (by != body) continue;
                            const Vec3f n = (ys == 0) ? cand_norm[q] : -cand_norm[q];
                            if (!started) {
                                v = n;
                                started = true;
                            }
                            const float d = dot(v, n);
                            if (d < best) {
                                best = d;
                                nbest = n;
                            }
                        }
                    }
                    if (!started) break;
                    if (step == kPinchFWSteps || dot(v, v) - best <= 1.0e-7f) break;
                    const Vec3f dv = nbest - v;
                    const float dd = dot(dv, dv);
                    if (dd <= 0.0f) break;
                    const float t = std::clamp(-dot(v, dv) / dd, 0.0f, 1.0f);
                    v += t * dv;
                }
                is_pinched = (started && length(v) < kPinchOppose) ? 1 : 0;
                if (n_tested < kPinchKMax) {
                    tested_bodies[n_tested] = body;
                    tested_pinched[n_tested] = is_pinched;
                    ++n_tested;
                }
            }
            if (is_pinched != 0) {
                cand_core[p] = 1;
                any_core = 1;
            }
        }
    }
    return any_core;
}

float pinch_lipschitz(int32_t n, const float* G, const float* creg) noexcept {
    float sG[kPinchNB];
    float sY[kPinchNB];
    for (int32_t a = 0; a < n; ++a) {
        sG[a] = 1.0f + 0.37f * static_cast<float>((a * 7) % 5);
    }
    float lg = 0.0f;
    for (int32_t a = 0; a < n; ++a) {
        float row_sum = creg[a];
        for (int32_t b = 0; b < n; ++b) {
            row_sum += std::fabs(G[b * n + a]);
        }
        lg = std::max(lg, row_sum);
    }
    float lmax = 0.0f;
    for (int32_t it = 0; it < 20; ++it) {
        float nrm = 0.0f;
        for (int32_t a = 0; a < n; ++a) {
            float acc = creg[a] * sG[a];
            for (int32_t b = 0; b < n; ++b) {
                acc += G[b * n + a] * sG[b];
            }
            sY[a] = acc;
            nrm += acc * acc;
        }
        nrm = std::sqrt(nrm);
        if (!(nrm > 1.0e-20f)) {
            lmax = 0.0f;
            break;
        }
        lmax = nrm;
        const float inv_nrm = 1.0f / nrm;
        for (int32_t a = 0; a < n; ++a) {
            sG[a] = sY[a] * inv_nrm;
        }
    }
    lmax = std::min(1.25f * lmax, lg);
    if (!(lmax > 0.0f)) lmax = lg;
    return std::max(lmax, 1.0e-20f);
}

void pinch_apg_solve(
    int32_t n, float pinch_l,
    const float* G, const float* u, const float* l0,
    const float* mu, const float* creg, const uint64_t* patch_mask,
    float* x
) noexcept {
    const float step = 1.0f / pinch_l;
    float theta = 1.0f;
    float y[kPinchNB];
    float grad[kPinchNB];
    float xn[kPinchNB];
    for (int32_t a = 0; a < n; ++a) {
        x[a] = l0[a];
        y[a] = l0[a];
    }

    for (int32_t it = 0; it < kPinchInnerMax; ++it) {
        for (int32_t a = 0; a < n; ++a) {
            float acc = u[a] + creg[a] * y[a];
            for (int32_t b = 0; b < n; ++b) {
                acc += G[a * n + b] * (y[b] - l0[b]);
            }
            grad[a] = acc;
        }

        // Normals first so pooled patch anchors sum all normal loads in their region.
        float rdot = 0.0f;
        float moved = 0.0f;
        for (int32_t a = 0; a < n; ++a) {
            if (mu[a] >= 0.0f) {
                const float val = std::max(y[a] - step * grad[a], 0.0f);
                xn[a] = val;
                rdot += grad[a] * (val - x[a]);
                moved = std::max(moved, std::fabs(val - x[a]));
            }
        }
        for (int32_t a = 0; a < n; ++a) {
            const float mu_a = mu[a];
            if (mu_a >= 0.0f && a + 2 < n && mu[a + 1] < 0.0f) {
                float t1 = 0.0f, t2 = 0.0f;
                if (mu_a > 0.0f) {
                    const uint64_t pm = patch_mask[a];
                    float load = xn[a];
                    if (pm != 0ULL && pm != (1ULL << static_cast<uint32_t>(a))) {
                        load = 0.0f;
                        for (int32_t b = 0; b < n; ++b) {
                            if ((pm & (1ULL << static_cast<uint32_t>(b))) != 0ULL) {
                                load += xn[b];
                            }
                        }
                    }
                    const float radius = std::max(mu_a * load, 0.0f);
                    t1 = y[a + 1] - step * grad[a + 1];
                    t2 = y[a + 2] - step * grad[a + 2];
                    const float mag = std::sqrt(t1 * t1 + t2 * t2);
                    if (mag > radius) {
                        const float sc = (mag > 0.0f) ? (radius / mag) : 0.0f;
                        t1 *= sc;
                        t2 *= sc;
                    }
                }
                xn[a + 1] = t1;
                xn[a + 2] = t2;
                rdot += grad[a + 1] * (t1 - x[a + 1]) + grad[a + 2] * (t2 - x[a + 2]);
                moved = std::max(moved, std::max(std::fabs(t1 - x[a + 1]), std::fabs(t2 - x[a + 2])));
            }
        }

        float theta_next = 0.5f * (-theta * theta + theta * std::sqrt(theta * theta + 4.0f));
        float beta = theta * (1.0f - theta) / (theta * theta + theta_next);
        if (rdot > 0.0f) {
            beta = 0.0f;
            theta_next = 1.0f;
        }
        for (int32_t a = 0; a < n; ++a) {
            y[a] = xn[a] + beta * (xn[a] - x[a]);
            x[a] = xn[a];
        }
        theta = theta_next;
        if (moved * pinch_l < kPinchTol) break;
    }

    // Non-finite safeguard.
    bool any_bad = false;
    for (int32_t a = 0; a < n; ++a) {
        if (!std::isfinite(x[a])) {
            any_bad = true;
            break;
        }
    }
    if (any_bad) {
        for (int32_t a = 0; a < n; ++a) x[a] = l0[a];
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Row Block Accumulation, Dot Products & Impulse Application
// ════════════════════════════════════════════════════════════════════════════

void accumulate_point_block(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& point, const Vec3f& dir, float sign
) {
    if (body < 0) return;
    const int32_t art = m.art_of_body(body);
    if (art < 0) return;
    const Vec3f rel = point - ws.art_origin[static_cast<size_t>(art)];
    accumulate_point_block_relative(m, ws, r, row, slot, body, rel, dir, sign);
}

void accumulate_point_block_relative(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& rel_point, const Vec3f& dir, float sign
) {
    if (body < 0) return;
    int32_t joint = m.joint_of_body(body);
    if (joint < 0) return;
    const int32_t art = m.joint_art[static_cast<size_t>(joint)];
    const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t width = m.art_dof_count[static_cast<size_t>(art)];
    const size_t ri = static_cast<size_t>(row);
    r.block_start[ri * 2u + static_cast<size_t>(slot)] = art_base;
    r.block_width[ri * 2u + static_cast<size_t>(slot)] = width;
    record_slot_body(r, row, slot, body);
    float* j_ptr = r.j_slot(row, slot);
    while (joint >= 0) {
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(joint)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(joint + 1)];
        for (int32_t d = ds; d < de; ++d) {
            const SpatialVecf& s = ws.joint_s[static_cast<size_t>(d)];
            const Vec3f v = s.lin + cross(s.ang, rel_point);
            j_ptr[d - art_base] += sign * dot(dir, v);
        }
        joint = m.joint_ancestor[static_cast<size_t>(joint)];
    }
}

void accumulate_angular_block(
    const ModelData& m, const Workspace& ws, WorldRows& r,
    int32_t row, int32_t slot, int32_t body,
    const Vec3f& dir, float sign
) {
    if (body < 0) return;
    int32_t joint = m.joint_of_body(body);
    if (joint < 0) return;
    const int32_t art = m.joint_art[static_cast<size_t>(joint)];
    const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
    const int32_t width = m.art_dof_count[static_cast<size_t>(art)];
    const size_t ri = static_cast<size_t>(row);
    r.block_start[ri * 2u + static_cast<size_t>(slot)] = art_base;
    r.block_width[ri * 2u + static_cast<size_t>(slot)] = width;
    record_slot_body(r, row, slot, body);
    float* j_ptr = r.j_slot(row, slot);
    while (joint >= 0) {
        const int32_t ds = m.joint_qd_start[static_cast<size_t>(joint)];
        const int32_t de = m.joint_qd_start[static_cast<size_t>(joint + 1)];
        for (int32_t d = ds; d < de; ++d) {
            j_ptr[d - art_base] += sign * dot(dir, ws.joint_s[static_cast<size_t>(d)].ang);
        }
        joint = m.joint_ancestor[static_cast<size_t>(joint)];
    }
}

float row_dot_velocity(const WorldRows& r, int32_t row, const float* v) noexcept {
    float s = 0.0f;
    const size_t ri = static_cast<size_t>(row);
    for (int32_t slot = 0; slot < 2; ++slot) {
        const int32_t width = r.block_width[ri * 2u + static_cast<size_t>(slot)];
        if (width <= 0) continue;
        const int32_t start = r.block_start[ri * 2u + static_cast<size_t>(slot)];
        const float* j_ptr = r.j_slot(row, slot);
        for (int32_t k = 0; k < width; ++k) {
            s += j_ptr[k] * v[start + k];
        }
    }
    return s;
}

float row_coupling_jy(const WorldRows& r, int32_t test, int32_t response, bool use_split) noexcept {
    float value = 0.0f;
    const size_t ti = static_cast<size_t>(test);
    const size_t ri = static_cast<size_t>(response);
    for (int32_t ts = 0; ts < 2; ++ts) {
        const int32_t tw = r.block_width[ti * 2u + static_cast<size_t>(ts)];
        if (tw <= 0) continue;
        const int32_t tb = r.block_start[ti * 2u + static_cast<size_t>(ts)];
        const float* jt_base = r.j_slot(test, ts);
        for (int32_t ys = 0; ys < 2; ++ys) {
            const int32_t yw = r.block_width[ri * 2u + static_cast<size_t>(ys)];
            if (yw <= 0) continue;
            const int32_t yb = r.block_start[ri * 2u + static_cast<size_t>(ys)];
            if (use_split && r.slot_body[ti * 2u + static_cast<size_t>(ts)] !=
                                 r.slot_body[ri * 2u + static_cast<size_t>(ys)]) {
                continue;
            }
            const int32_t lo = std::max(tb, yb);
            const int32_t hi = std::min(tb + tw, yb + yw);
            if (lo >= hi) continue;
            const float* jt = jt_base + (lo - tb);
            const float* yr = (use_split ? r.y_split_slot(response, ys) : r.y_slot(response, ys)) + (lo - yb);
            const int32_t len = hi - lo;
            for (int32_t k = 0; k < len; ++k) {
                value += jt[k] * yr[k];
            }
        }
    }
    return value;
}

void apply_row_impulse(
    const WorldRows& r, int32_t row, float delta, float* v, bool use_split
) noexcept {
    if (delta == 0.0f) return;
    const size_t ri = static_cast<size_t>(row);
    for (int32_t slot = 0; slot < 2; ++slot) {
        const int32_t width = r.block_width[ri * 2u + static_cast<size_t>(slot)];
        if (width <= 0) continue;
        const int32_t start = r.block_start[ri * 2u + static_cast<size_t>(slot)];
        const float* y_ptr = use_split ? r.y_split_slot(row, slot) : r.y_slot(row, slot);
        for (int32_t k = 0; k < width; ++k) {
            v[start + k] += y_ptr[k] * delta;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Propagation Mass-Splitting (SteelPropagation.swift)
// ════════════════════════════════════════════════════════════════════════════

std::vector<double> compute_tree_factor(
    const ModelData& m, const Workspace& ws, int32_t art
) {
    const int32_t n = m.art_dof_count[static_cast<size_t>(art)];
    const int32_t base = m.art_dof_start[static_cast<size_t>(art)];
    const float* chol = ws.L_ptr(art);
    std::vector<double> h(static_cast<size_t>(n * n), 0.0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int32_t k = 0; k <= j; ++k) {
                sum += static_cast<double>(chol[i * n + k]) * static_cast<double>(chol[j * n + k]);
            }
            h[static_cast<size_t>(i * n + j)] = sum;
            h[static_cast<size_t>(j * n + i)] = sum;
        }
    }
    for (int32_t k = n - 1; k >= 0; --k) {
        const double hkk = h[static_cast<size_t>(k * n + k)];
        if (!(hkk > 0.0)) continue;
        int32_t i = m.dof_parent_local[static_cast<size_t>(base + k)];
        while (i >= 0) {
            const double a = h[static_cast<size_t>(k * n + i)] / hkk;
            int32_t j = i;
            while (j >= 0) {
                h[static_cast<size_t>(i * n + j)] -= a * h[static_cast<size_t>(k * n + j)];
                j = m.dof_parent_local[static_cast<size_t>(base + j)];
            }
            h[static_cast<size_t>(k * n + i)] = a;
            i = m.dof_parent_local[static_cast<size_t>(base + i)];
        }
    }
    return h;
}

void prepare_propagation_responses(
    const ModelData& m, ContactResponse response, Workspace& ws, RowStorage& rows
) {
    if (response != ContactResponse::Propagation) return;

    const size_t nw = static_cast<size_t>(m.world_count);
    if (ws.propagation_bodies.size() < nw) ws.propagation_bodies.resize(nw);
    const size_t need_vel = static_cast<size_t>(m.body_count) * static_cast<size_t>(rows.block_dofs);
    if (ws.propagation_velocity.size() < need_vel) {
        ws.propagation_velocity.assign(need_vel, 0.0f);
    }

    std::vector<uint8_t> body_seen(static_cast<size_t>(m.body_count), 0);
    std::vector<int32_t> sharing(static_cast<size_t>(m.joint_count), 0);
    std::unordered_map<int32_t, std::vector<double>> factors;

    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        std::vector<int32_t> bodies;
        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            r.is_propagation[iu] = 0;
            const RowType rt = r.type[iu];
            if (rt != RowType::Contact && rt != RowType::Friction &&
                rt != RowType::Rolling && rt != RowType::Spin && rt != RowType::Torsion) {
                continue;
            }
            bool has_response = false;
            bool valid = true;
            for (int32_t slot = 0; slot < 2; ++slot) {
                if (r.block_width[iu * 2u + static_cast<size_t>(slot)] <= 0) continue;
                const int32_t body = r.slot_body[iu * 2u + static_cast<size_t>(slot)];
                if (body < 0) valid = false;
                else has_response = true;
            }
            if (!valid || !has_response) continue;
            r.is_propagation[iu] = 1;
            for (int32_t slot = 0; slot < 2; ++slot) {
                if (r.block_width[iu * 2u + static_cast<size_t>(slot)] <= 0) continue;
                const int32_t body = r.slot_body[iu * 2u + static_cast<size_t>(slot)];
                if (body_seen[static_cast<size_t>(body)] != 0) continue;
                body_seen[static_cast<size_t>(body)] = 1;
                bodies.push_back(body);
                int32_t joint = m.joint_of_body(body);
                while (joint >= 0) {
                    sharing[static_cast<size_t>(joint)] += 1;
                    joint = m.joint_ancestor[static_cast<size_t>(joint)];
                }
            }
        }
        ws.propagation_bodies[static_cast<size_t>(w)] = bodies;

        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            if (r.is_propagation[iu] == 0) continue;
            float diag = r.diag[iu];
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = r.block_width[iu * 2u + static_cast<size_t>(slot)];
                const float* j_ptr = r.j_slot(i, slot);
                const float* y_ptr = r.y_slot(i, slot);
                float* ys_ptr = r.y_split_slot(i, slot);
                for (int32_t k = 0; k < width; ++k) ys_ptr[k] = y_ptr[k];
                if (width <= 0) continue;
                const int32_t body = r.slot_body[iu * 2u + static_cast<size_t>(slot)];
                const int32_t base = r.block_start[iu * 2u + static_cast<size_t>(slot)];
                bool shared = false;
                int32_t joint = m.joint_of_body(body);
                while (joint >= 0) {
                    if (sharing[static_cast<size_t>(joint)] > 1) {
                        shared = true;
                        break;
                    }
                    joint = m.joint_ancestor[static_cast<size_t>(joint)];
                }
                if (!shared) continue;
                const int32_t art = m.art_of_dof[static_cast<size_t>(base)];
                auto it = factors.find(art);
                if (it == factors.end()) {
                    it = factors.emplace(art, compute_tree_factor(m, ws, art)).first;
                }
                const auto& factor = it->second;
                std::vector<double> y(static_cast<size_t>(width));
                for (int32_t k = 0; k < width; ++k) y[static_cast<size_t>(k)] = static_cast<double>(j_ptr[k]);
                // u = L^-T J^T, leaves to root.
                for (int32_t k = width - 1; k >= 0; --k) {
                    int32_t a = m.dof_parent_local[static_cast<size_t>(base + k)];
                    while (a >= 0) {
                        y[static_cast<size_t>(a)] -=
                            factor[static_cast<size_t>(k * width + a)] * y[static_cast<size_t>(k)];
                        a = m.dof_parent_local[static_cast<size_t>(base + a)];
                    }
                }
                for (int32_t k = 0; k < width; ++k) {
                    const double extra =
                        static_cast<double>(sharing[static_cast<size_t>(m.dof_joint[static_cast<size_t>(base + k)])] - 1);
                    const double dkk = factor[static_cast<size_t>(k * width + k)];
                    y[static_cast<size_t>(k)] = (extra > 0.0 && dkk > 0.0) ? (extra * y[static_cast<size_t>(k)] / dkk) : 0.0;
                }
                // x = L^-1 z, root to leaves.
                for (int32_t k = 0; k < width; ++k) {
                    int32_t a = m.dof_parent_local[static_cast<size_t>(base + k)];
                    while (a >= 0) {
                        y[static_cast<size_t>(k)] -=
                            factor[static_cast<size_t>(k * width + a)] * y[static_cast<size_t>(a)];
                        a = m.dof_parent_local[static_cast<size_t>(base + a)];
                    }
                }
                for (int32_t k = 0; k < width; ++k) {
                    const float value = static_cast<float>(y[static_cast<size_t>(k)]);
                    ys_ptr[k] += value;
                    diag += j_ptr[k] * value;
                }
            }
            r.diag_split[iu] = diag;
        }

        for (int32_t body : bodies) {
            body_seen[static_cast<size_t>(body)] = 0;
            int32_t joint = m.joint_of_body(body);
            while (joint >= 0) {
                sharing[static_cast<size_t>(joint)] = 0;
                joint = m.joint_ancestor[static_cast<size_t>(joint)];
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Pinch Blocks (PinchBlockCore.metal + PinchBlocks.metal)
// ════════════════════════════════════════════════════════════════════════════

void solve_pinch_blocks_world(
    const ModelData& m, const Options& opt, float dt,
    Workspace& ws, WorldRows& r, int32_t world
) {
    const int32_t row_count = r.count;
    if (row_count < 6) return;

    // Topology check (matches SteelMetalSolver.swift:1216-1227).
    int32_t arts_in_world = 0;
    bool has_non_free_art = false;
    const int32_t a0 = m.world_art_start[static_cast<size_t>(world)];
    const int32_t a1 = m.world_art_start[static_cast<size_t>(world + 1)];
    for (int32_t a = a0; a < a1; ++a) {
        ++arts_in_world;
        const int32_t j0 = m.art_joint_start[static_cast<size_t>(a)];
        const int32_t j1 = m.art_joint_start[static_cast<size_t>(a + 1)];
        const int32_t jc = j1 - j0;
        if (jc > 1 || (jc == 1 && m.joint_type[static_cast<size_t>(j0)] != static_cast<int32_t>(JointType::Free))) {
            has_non_free_art = true;
        }
    }
    if (arts_in_world < 2 || !has_non_free_art) return;

    // 1. Scan moving-moving contact rows where either side holds > PINCH_TAU of diagonal.
    int32_t cand_row[kPinchKMax];
    int32_t cand_flag[kPinchKMax];
    int32_t cand_body_a[kPinchKMax];
    int32_t cand_body_b[kPinchKMax];
    Vec3f cand_norm[kPinchKMax];
    int32_t cand_core[kPinchKMax];
    int32_t k = 0;

    for (int32_t i = 0; i < row_count && k < kPinchKMax; ++i) {
        const size_t iu = static_cast<size_t>(i);
        if (r.type[iu] != RowType::Contact) continue;
        const int32_t ba = r.obs_body_a[iu];
        const int32_t bb = r.obs_body_b[iu];
        const int32_t w0 = r.block_width[iu * 2u + 0u];
        const int32_t w1 = r.block_width[iu * 2u + 1u];
        if (ba < 0 || bb < 0 || w0 <= 0 || w1 <= 0) continue;
        const float* j0 = r.j_slot(i, 0);
        const float* y0 = r.y_slot(i, 0);
        const float* j1 = r.j_slot(i, 1);
        const float* y1 = r.y_slot(i, 1);
        float g0 = 0.0f, g1 = 0.0f;
        for (int32_t d = 0; d < w0; ++d) g0 += j0[d] * y0[d];
        for (int32_t d = 0; d < w1; ++d) g1 += j1[d] * y1[d];
        const float tot = g0 + g1;
        if (!(tot > 0.0f && g0 > 0.0f && g1 > 0.0f)) continue;
        int32_t flag = 0;
        if (g0 > kPinchTau * tot) flag |= 1;
        if (g1 > kPinchTau * tot) flag |= 2;
        if (flag == 0) continue;
        cand_row[k] = i;
        cand_flag[k] = flag;
        cand_body_a[k] = ba;
        cand_body_b[k] = bb;
        cand_norm[k] = r.obs_dir[iu];
        cand_core[k] = 0;
        ++k;
    }
    if (k < 2) return;

    // 2. 8-step Frank-Wolfe convex-hull opposition test on each flagged body.
    if (pinch_fw_mark_core(k, cand_flag, cand_body_a, cand_body_b, cand_norm, cand_core) == 0) {
        return;
    }

    // 3. Build coupling graph and Union-Find components.
    int32_t uf[kPinchKMax];
    float gnn_diag[kPinchKMax];
    for (int32_t p = 0; p < k; ++p) {
        uf[p] = p;
        gnn_diag[p] = std::max(r.diag[static_cast<size_t>(cand_row[p])], 0.0f);
    }
    for (int32_t p = 0; p < k; ++p) {
        if (!(gnn_diag[p] > 0.0f)) continue;
        for (int32_t q = p + 1; q < k; ++q) {
            if (!(gnn_diag[q] > 0.0f)) continue;
            const float gpq = row_coupling_jy(r, cand_row[p], cand_row[q], false);
            const float denom = std::sqrt(gnn_diag[p] * gnn_diag[q]);
            if (denom > 1.0e-20f && std::fabs(gpq) >= kPinchCoupling * denom) {
                const int32_t rp = pinch_uf_find(uf, p);
                const int32_t rq = pinch_uf_find(uf, q);
                if (rp != rq) {
                    if (rp < rq) uf[rq] = rp;
                    else uf[rp] = rq;
                }
            }
        }
    }

    float unused_beta = 0.0f;
    float contact_impedance = 0.0f;
    opt.resolved_contact_impedance(dt, opt.iterations, opt.velocity_iterations, 1, unused_beta, contact_impedance);
    const bool use_patches = (opt.friction_model == FrictionModel::Patch);

    // 4. Collect connected components, attach static contacts of pinched free bodies,
    //    assemble G = J Y, compute Lipschitz L, and solve each block with Nesterov APG.
    int32_t blk_contact_rows[kPinchKMax];
    int32_t n_out = 0;
    int32_t g_used = 0;

    int32_t row_id[kPinchNB];
    float blk_mu[kPinchNB];
    float blk_creg[kPinchNB];
    uint64_t blk_patch_mask[kPinchNB];
    float blk_G[kPinchNB * kPinchNB];
    float s_u[kPinchNB];
    float s_l0[kPinchNB];
    float s_x[kPinchNB];

    for (int32_t root = 0; root < k; ++root) {
        if (pinch_uf_find(uf, root) != root) continue;
        int32_t comp_size = 0;
        int32_t has_core = 0;
        for (int32_t p = 0; p < k; ++p) {
            if (pinch_uf_find(uf, p) == root) {
                ++comp_size;
                if (cand_core[p] != 0) has_core = 1;
            }
        }
        if (comp_size < 2 || has_core == 0) continue;

        const int32_t start = n_out;
        for (int32_t p = 0; p < k && n_out < kPinchKMax; ++p) {
            if (pinch_uf_find(uf, p) == root) {
                blk_contact_rows[n_out++] = cand_row[p];
            }
        }

        // Attach static-geometry contacts of any pinched free body in this component.
        bool has_free = false;
        for (int32_t i = start; i < n_out; ++i) {
            const size_t ru = static_cast<size_t>(blk_contact_rows[i]);
            const int32_t bx = r.obs_body_a[ru];
            const int32_t by = r.obs_body_b[ru];
            if (bx >= 0) {
                const int32_t art_x = m.art_of_body(bx);
                if (art_x >= 0 && m.art_root_is_free[static_cast<size_t>(art_x)] != 0) has_free = true;
            }
            if (by >= 0) {
                const int32_t art_y = m.art_of_body(by);
                if (art_y >= 0 && m.art_root_is_free[static_cast<size_t>(art_y)] != 0) has_free = true;
            }
        }
        if (has_free) {
            for (int32_t rr = 0; rr < row_count && n_out < kPinchKMax; ++rr) {
                const size_t rru = static_cast<size_t>(rr);
                if (r.type[rru] != RowType::Contact || !(r.diag[rru] > 0.0f)) continue;
                const int32_t bx = r.obs_body_a[rru];
                const int32_t by = r.obs_body_b[rru];
                if ((bx >= 0) == (by >= 0)) continue;
                const int32_t body = (bx >= 0) ? bx : by;
                const int32_t art_body = m.art_of_body(body);
                if (art_body < 0 || m.art_root_is_free[static_cast<size_t>(art_body)] == 0) {
                    continue;
                }
                bool in_comp = false;
                for (int32_t i = start; i < n_out; ++i) {
                    const size_t cu = static_cast<size_t>(blk_contact_rows[i]);
                    if (r.obs_body_a[cu] == body || r.obs_body_b[cu] == body) {
                        in_comp = true;
                        break;
                    }
                }
                if (!in_comp) continue;
                bool already = false;
                for (int32_t i = 0; i < n_out; ++i) {
                    if (blk_contact_rows[i] == rr) {
                        already = true;
                        break;
                    }
                }
                if (!already && (n_out - start < kPinchKG)) {
                    blk_contact_rows[n_out++] = rr;
                }
            }
        }

        int32_t first = start;
        while (first < n_out) {
            const int32_t last = std::min(first + kPinchKG, n_out);
            int32_t n = 0;
            for (int32_t c = first; c < last; ++c) {
                const int32_t rc = blk_contact_rows[c];
                int32_t t1 = -1, t2 = -1;
                const int32_t search_end = std::min(row_count, rc + 16);
                for (int32_t tr = rc + 1; tr < search_end; ++tr) {
                    const size_t tru = static_cast<size_t>(tr);
                    if (r.type[tru] == RowType::Friction && r.parent[tru] == rc) {
                        if (t1 < 0) t1 = tr;
                        else if (t2 < 0) {
                            t2 = tr;
                            break;
                        }
                    }
                }
                const int32_t need = (t1 >= 0 && t2 >= 0) ? 3 : 1;
                if (n + need > kPinchNB) break;
                const int32_t n_local = n;
                const size_t rcu = static_cast<size_t>(rc);
                const bool hard_target = (r.contact_flags[rcu] & kContactHardTarget) != 0;
                row_id[n] = rc;
                blk_creg[n] = hard_target ? 0.0f : (contact_impedance * std::max(r.diag[rcu] - opt.cfm, 0.0f));
                blk_mu[n] = (t1 >= 0 && t2 >= 0) ? std::max(r.mu[static_cast<size_t>(t1)], 0.0f) : 0.0f;
                blk_patch_mask[n] = 1ULL << static_cast<uint32_t>(n_local);
                ++n;
                if (t1 >= 0 && t2 >= 0) {
                    row_id[n] = t1;
                    blk_creg[n] = 0.0f;
                    blk_mu[n] = -static_cast<float>(n_local + 1);
                    blk_patch_mask[n] = 0ULL;
                    ++n;
                    row_id[n] = t2;
                    blk_creg[n] = 0.0f;
                    blk_mu[n] = -static_cast<float>(n_local + 1);
                    blk_patch_mask[n] = 0ULL;
                    ++n;
                }
            }

            if (n <= 0 || g_used + n * n > kPinchGCap) break;
            g_used += n * n;

            // Populate pooled patch-load bitmasks when friction patches are active.
            if (use_patches) {
                for (int32_t a = 0; a < n; ++a) {
                    if (blk_mu[a] >= 0.0f && a + 2 < n && blk_mu[a + 1] < 0.0f) {
                        const size_t t1u = static_cast<size_t>(row_id[a + 1]);
                        const int32_t load_start = r.friction_load[t1u * 2u + 0u];
                        const int32_t load_end = r.friction_load[t1u * 2u + 1u];
                        if (load_end > load_start) {
                            uint64_t pm = 0ULL;
                            for (int32_t b = 0; b < n; ++b) {
                                if (blk_mu[b] >= 0.0f) {
                                    const int32_t rb = row_id[b];
                                    if (rb >= load_start && rb < load_end) {
                                        pm |= (1ULL << static_cast<uint32_t>(b));
                                    }
                                }
                            }
                            if (pm != 0ULL) blk_patch_mask[a] = pm;
                        }
                    }
                }
            }

            // Assemble exact Delassus matrix G = J Y.
            for (int32_t a = 0; a < n; ++a) {
                for (int32_t b = a; b < n; ++b) {
                    const float val = row_coupling_jy(r, row_id[a], row_id[b], false);
                    blk_G[a * n + b] = val;
                    if (b != a) blk_G[b * n + a] = val;
                }
            }

            const float pinch_l = pinch_lipschitz(n, blk_G, blk_creg);

            // Evaluate live residuals u[a] = J_a v_out + rhs_a and warm starting impulses.
            for (int32_t a = 0; a < n; ++a) {
                const int32_t ra = row_id[a];
                s_u[a] = row_dot_velocity(r, ra, ws.v_out.data()) + r.rhs[static_cast<size_t>(ra)];
                s_l0[a] = r.lambda[static_cast<size_t>(ra)];
            }

            pinch_apg_solve(n, pinch_l, blk_G, s_u, s_l0, blk_mu, blk_creg, blk_patch_mask, s_x);

            for (int32_t a = 0; a < n; ++a) {
                const int32_t ra = row_id[a];
                r.lambda[static_cast<size_t>(ra)] = s_x[a];
                const float dl = s_x[a] - s_l0[a];
                if (dl != 0.0f) {
                    apply_row_impulse(r, ra, dl, ws.v_out.data(), false);
                }
            }

            first = last;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Velocity-Pass RHS
// ════════════════════════════════════════════════════════════════════════════

void compute_velocity_pass_rhs(
    const ModelData& m, const Options& opt, float dt, Workspace& ws,
    RowStorage& rows, std::vector<uint8_t>& world_impact
) {
    const bool steel_bias = (opt.impact_model == ImpactModel::SteelBias);
    world_impact.assign(static_cast<size_t>(m.world_count), 0);

    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            const RowType rt = r.type[iu];
            const float phi = r.phi[iu];
            float rhs = -r.target_velocity[iu];

            if (rt == RowType::Torsion) {
                bool any_touching = false;
                for_each_torsion_member(r, i, [&](int32_t member) {
                    if (any_touching) return;
                    const size_t mu_idx = static_cast<size_t>(member);
                    const float sep = r.phi[mu_idx];
                    if (sep <= Options::kContactEndGapSlop) {
                        any_touching = true;
                        return;
                    }
                    const float speed = row_dot_velocity(r, member, ws.v_snap.data()) - r.target_velocity[mu_idx];
                    if (sep + dt * speed <= Options::kContactEndGapSlop) {
                        any_touching = true;
                    }
                });
                if (!any_touching) {
                    r.torsion_radius[iu] = 0.0f;
                }
                r.rhs_unbiased[iu] = rhs;
                continue;
            }

            if (steel_bias) {
                if (rt == RowType::Contact) {
                    if ((r.contact_flags[iu] & kContactRebound) != 0) {
                        if (auto rebound = steel_rebound(
                                phi,
                                row_dot_velocity(r, i, ws.qd_work.data()) - r.target_velocity[iu],
                                row_dot_velocity(r, i, ws.v_hat.data()) - r.target_velocity[iu],
                                r.restitution[iu], dt, opt.restitution_velocity_threshold)) {
                            rhs -= *rebound;
                        }
                    } else if (phi > 0.0f &&
                               phi + dt * (row_dot_velocity(r, i, ws.v_snap.data()) - r.target_velocity[iu]) >
                                   Options::kContactEndGapSlop) {
                        rhs += phi / dt;
                    }
                } else if (rt == RowType::JointLimit) {
                    if (phi >= 0.0f) rhs += phi / dt;
                }
                r.rhs_unbiased[iu] = rhs;
                continue;
            }

            if (rt == RowType::Contact || rt == RowType::JointLimit) {
                const float e = (rt == RowType::Contact) ? r.restitution[iu] : 0.0f;
                bool impacted = false;
                if (auto impact = impact_targets(
                        phi,
                        row_dot_velocity(r, i, ws.qd_work.data()) - r.target_velocity[iu],
                        row_dot_velocity(r, i, ws.v_hat.data()) - r.target_velocity[iu],
                        e, dt, opt.restitution_velocity_threshold)) {
                    rhs -= impact->end_vel;
                    impacted = true;
                }
                if (!impacted && phi > 0.0f) {
                    const float jv = row_dot_velocity(r, i, ws.v_snap.data());
                    const float end_gap = phi + dt * (jv - r.target_velocity[iu]);
                    if (end_gap > Options::kContactEndGapSlop) {
                        rhs += phi / dt;
                    } else if (phi > Options::kContactEndGapSlop) {
                        r.contact_flags[iu] |= kContactImpact;
                    }
                }
                if ((r.contact_flags[iu] & kContactImpact) != 0) {
                    world_impact[static_cast<size_t>(w)] = 1;
                }
            }
            r.rhs_unbiased[iu] = rhs;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Pipeline Stages 8, 9, 10: build_rows, compute_responses, compute_rhs
// ════════════════════════════════════════════════════════════════════════════

namespace stages {

Status build_rows(StepContext& ctx, void* /*user_ctx*/) {
    const ModelData& m = ctx.model;
    const Options& opt = ctx.options;
    const Capacity& cap = ctx.capacity;
    const StateView& s = ctx.state;
    Workspace& ws = ctx.ws;
    RowStorage& rows = ctx.rows;
    const float dt = ctx.dt;
    const size_t nw = static_cast<size_t>(m.world_count);

    // Lazily build symbolic direct closure plan when enabled.
    if (opt.closure_direct_solve && !ws.closure_direct_plan && !m.closure_body_a.empty()) {
        ws.closure_direct_plan = build_closure_direct_model_plan(m);
    }

    // Filter step_contacts by contact_gap_gate and sleeping/active bodies.
    std::vector<ContactPoint> contacts;
    contacts.reserve(ws.step_contacts.size());
    const bool has_gap_gate = std::isfinite(opt.contact_gap_gate);
    for (const auto& c : ws.step_contacts) {
        if (has_gap_gate && dot(c.point_b - c.point_a, c.normal) > opt.contact_gap_gate) {
            continue;
        }
        if ((c.body_a >= 0 && ws.body_active[static_cast<size_t>(c.body_a)] == 0) ||
            (c.body_b >= 0 && ws.body_active[static_cast<size_t>(c.body_b)] == 0)) {
            continue;
        }
        const bool a_asleep = (c.body_a < 0) || ws.body_is_asleep(m, c.body_a);
        const bool b_asleep = (c.body_b < 0) || ws.body_is_asleep(m, c.body_b);
        if (a_asleep && b_asleep) continue;
        contacts.push_back(c);
    }

    if (!opt.contact_warmstart) {
        const size_t end = opt.closure_warmstart
            ? static_cast<size_t>(ws.contact_pair_warm_capacity) * static_cast<size_t>(WarmLayout::kRowsPerPair)
            : ws.warm_lambda.size();
        const size_t lim = std::min(end, ws.warm_lambda.size());
        for (size_t i = 0; i < lim; ++i) ws.warm_lambda[i] = 0.0f;
    } else if (ws.warm_contact_normals.empty()) {
        ws.warm_contact_normals.assign(
            static_cast<size_t>(ws.contact_pair_warm_capacity) * static_cast<size_t>(WarmLayout::kContactsPerPair),
            Vec3f::zero());
    }

    ws.row_capacity_usage.resize(nw);
    if (ws.constraint_overflow.size() != nw + 1u) {
        ws.constraint_overflow.assign(nw + 1u, 0);
    }
    std::vector<std::array<int32_t, 3>> family_requested;
    std::vector<std::array<int32_t, 3>> family_retained;
    if (cap.has_constraint_families) {
        family_requested.assign(nw, {0, 0, 0});
        family_retained.assign(nw, {0, 0, 0});
    }

    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        r.clear();
        ws.row_capacity_usage[static_cast<size_t>(w)] = {cap.max_rows_per_world, 0, 0};
    }

    auto reserve_rows = [&](int32_t w, int32_t count, int32_t family) -> bool {
        const size_t wu = static_cast<size_t>(w);
        if (cap.has_constraint_families) {
            const int32_t limit = (family == 0)
                ? cap.families.articulation
                : ((family == 1) ? cap.families.free_body : cap.families.effective_propagation());
            family_requested[wu][static_cast<size_t>(family)] += count;
            if (family_retained[wu][static_cast<size_t>(family)] + count > limit) {
                return false;
            }
            if (rows.worlds[wu].count + count > rows.worlds[wu].max_rows ||
                rows.worlds[wu].count + count > cap.max_rows_per_world) {
                ws.row_capacity_usage[wu].demanded += count;
                return false;
            }
            family_retained[wu][static_cast<size_t>(family)] += count;
            ws.row_capacity_usage[wu].demanded += count;
            ws.row_capacity_usage[wu].emitted += count;
            return true;
        }
        ws.row_capacity_usage[wu].demanded += count;
        const int32_t max_r = std::min(cap.max_rows_per_world, rows.worlds[wu].max_rows);
        if (rows.worlds[wu].count + count > max_r) {
            return false;
        }
        ws.row_capacity_usage[wu].emitted += count;
        return true;
    };

    auto alloc_row = [&](int32_t w, RowType rt, bool reserved, int32_t family = 0) -> int32_t {
        if (!reserved && !reserve_rows(w, 1, family)) return -1;
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        const int32_t i = r.count;
        r.init_row(i, rt);
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(r.stride);
        for (int32_t k = 0; k < r.stride; ++k) {
            r.J[base + static_cast<size_t>(k)] = 0.0f;
        }
        r.count = i + 1;
        return i;
    };

    // 1. Mimics.
    for (const auto& mimic : m.mimics) {
        const int32_t follower = mimic.follower_dof;
        const int32_t leader = mimic.leader_dof;
        const int32_t a = m.art_of_dof[static_cast<size_t>(follower)];
        const int32_t b = m.art_of_dof[static_cast<size_t>(leader)];
        if (ws.art_active[static_cast<size_t>(a)] == 0 || ws.art_active[static_cast<size_t>(b)] == 0) continue;
        if (ws.art_is_asleep(a) && ws.art_is_asleep(b)) continue;
        const int32_t w = m.art_world[static_cast<size_t>(a)];
        const int32_t i = alloc_row(w, RowType::Mimic, false, 0);
        if (i < 0) continue;
        if (!mimic.enabled) continue;
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        const size_t iu = static_cast<size_t>(i);
        const int32_t a_start = m.art_dof_start[static_cast<size_t>(a)];
        const int32_t b_start = m.art_dof_start[static_cast<size_t>(b)];
        const int32_t b_slot = (a == b) ? 0 : 1;
        r.block_start[iu * 2u + 0u] = a_start;
        r.block_width[iu * 2u + 0u] = m.art_dof_count[static_cast<size_t>(a)];
        r.block_start[iu * 2u + static_cast<size_t>(b_slot)] = b_start;
        r.block_width[iu * 2u + static_cast<size_t>(b_slot)] = m.art_dof_count[static_cast<size_t>(b)];
        r.j_slot(i, 0)[follower - a_start] = 1.0f;
        r.j_slot(i, b_slot)[leader - b_start] = -mimic.scale;
        r.phi[iu] = s.q[mimic.follower_coord] - mimic.offset - mimic.scale * s.q[mimic.leader_coord];
    }

    // 1a. Joint position limits.
    for (int32_t j = 0; j < m.joint_count; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const auto type = static_cast<JointType>(m.joint_type[ju]);
        if (!joint_has_scalar_coords(type)) continue;
        const int32_t art = m.joint_art[ju];
        if (ws.art_active[static_cast<size_t>(art)] == 0 || ws.art_is_asleep(art)) continue;
        const int32_t w = m.art_world[static_cast<size_t>(art)];
        const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_width = m.art_dof_count[static_cast<size_t>(art)];
        const int32_t ds = m.joint_qd_start[ju];
        const int32_t de = m.joint_qd_start[ju + 1u];
        const int32_t cs = m.joint_q_start[ju];
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const float qv = s.q[cs + d - ds];
            const float lower = m.limit_lower[du];
            const float upper = m.limit_upper[du];
            const float speed = ws.v_hat[du];
            const float reach = opt.joint_limit_activation_gap +
                (opt.joint_limit_activation_speed_scale > 0.0f
                    ? opt.joint_limit_activation_speed_scale * dt * std::fabs(speed)
                    : 0.0f);
            auto emit_limit = [&](float sign, float phi) {
                if (std::isfinite(reach) && phi > reach) return;
                const int32_t i = alloc_row(w, RowType::JointLimit, false, 0);
                if (i < 0) return;
                const size_t iu = static_cast<size_t>(i);
                r.block_start[iu * 2u + 0u] = art_base;
                r.block_width[iu * 2u + 0u] = art_width;
                r.j_slot(i, 0)[d - art_base] = sign;
                r.phi[iu] = phi;
            };
            if (std::isfinite(lower)) emit_limit(1.0f, qv - lower);
            if (std::isfinite(upper)) emit_limit(-1.0f, upper - qv);
        }
    }

    // 1b. Finite-effort implicit PD drives.
    for (int32_t j = 0; j < m.joint_count; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const auto type = static_cast<JointType>(m.joint_type[ju]);
        if (!joint_has_scalar_coords(type)) continue;
        const int32_t art = m.joint_art[ju];
        if (ws.art_active[static_cast<size_t>(art)] == 0 || ws.art_is_asleep(art)) continue;
        const int32_t w = m.art_world[static_cast<size_t>(art)];
        const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_width = m.art_dof_count[static_cast<size_t>(art)];
        const int32_t ds = m.joint_qd_start[ju];
        const int32_t de = m.joint_qd_start[ju + 1u];
        const int32_t cs = m.joint_q_start[ju];
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const float cap_eff = m.effort_limit[du];
            const float ke = m.target_ke[du];
            const float kd = m.target_kd[du];
            const float gain = ke * dt + kd;
            if (m.clamps_explicit_drive_effort[du] != 0 ||
                !std::isfinite(cap_eff) || !(cap_eff > 0.0f) || !(gain > 0.0f)) {
                continue;
            }
            const float error = s.target_pos[d] - s.q[cs + d - ds];
            const int32_t i = alloc_row(w, RowType::Drive, false, 0);
            if (i < 0) continue;
            const size_t iu = static_cast<size_t>(i);
            r.block_start[iu * 2u + 0u] = art_base;
            r.block_width[iu * 2u + 0u] = art_width;
            r.j_slot(i, 0)[d - art_base] = 1.0f;
            r.depenetration[iu] = m.velocity_limit[du];
            r.mu[iu] = 1.0f / (dt * gain);
            r.restitution[iu] = dt * cap_eff;
            r.target_velocity[iu] = (ke * error + kd * s.target_vel[d]) / gain;
            const float prev_lam =
                (static_cast<size_t>(w) < ws.position_lambda_snapshot.size() &&
                 iu < ws.position_lambda_snapshot[static_cast<size_t>(w)].size())
                    ? ws.position_lambda_snapshot[static_cast<size_t>(w)][iu]
                    : 0.0f;
            r.lambda[iu] = std::clamp(prev_lam, -dt * cap_eff, dt * cap_eff);
        }
    }

    // 1c. Dry joint friction.
    for (int32_t j = 0; j < m.joint_count; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const auto type = static_cast<JointType>(m.joint_type[ju]);
        if (!joint_has_scalar_coords(type) && type != JointType::Ball) continue;
        const int32_t art = m.joint_art[ju];
        if (ws.art_active[static_cast<size_t>(art)] == 0 || ws.art_is_asleep(art)) continue;
        const int32_t w = m.art_world[static_cast<size_t>(art)];
        const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_width = m.art_dof_count[static_cast<size_t>(art)];
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t d = m.joint_qd_start[ju]; d < m.joint_qd_start[ju + 1u]; ++d) {
            const size_t du = static_cast<size_t>(d);
            float friction = m.joint_friction[du];
            if (!(friction >= 0.0f) || !std::isfinite(friction)) continue;
            const float coeff = m.joint_friction_load_coeff[du];
            if (coeff > 0.0f && std::isfinite(coeff) && ju < ws.joint_friction_load.size()) {
                friction = std::min(friction + coeff * ws.joint_friction_load[ju],
                                    std::numeric_limits<float>::max());
            }
            if (!(friction > 0.0f)) continue;
            const int32_t i = alloc_row(w, RowType::JointFriction, false, 0);
            if (i < 0) continue;
            const size_t iu = static_cast<size_t>(i);
            r.block_start[iu * 2u + 0u] = art_base;
            r.block_width[iu * 2u + 0u] = art_width;
            r.j_slot(i, 0)[d - art_base] = 1.0f;
            r.restitution[iu] = std::min(friction * dt, std::numeric_limits<float>::max());
        }
    }
    for (int32_t w = 0; w < m.world_count; ++w) {
        rows.worlds[static_cast<size_t>(w)].limit_end = rows.worlds[static_cast<size_t>(w)].count;
    }

    // 2. Loop closures.
    for (int32_t w = 0; w < m.world_count; ++w) {
        const size_t wu = static_cast<size_t>(w);
        WorldRows& r = rows.worlds[wu];
        const int32_t before = r.count;
        const int32_t saved_max = r.max_rows;
        int32_t effective_max = std::min(saved_max, cap.max_rows_per_world);
        if (cap.has_constraint_families) {
            effective_max = std::min(effective_max, cap.families.articulation);
        }
        r.max_rows = effective_max;
        int32_t closure_demanded = 0;
        append_closure_rows(m, opt, dt, s.q, ws, r, w, closure_demanded);
        r.max_rows = saved_max;
        const int32_t closure_emitted = r.count - before;
        ws.row_capacity_usage[wu].demanded += closure_demanded;
        ws.row_capacity_usage[wu].emitted += closure_emitted;
        if (cap.has_constraint_families) {
            family_requested[wu][0] += closure_demanded;
            family_retained[wu][0] += closure_emitted;
        }
        r.closure_end = r.count;
    }

    // 3. Contacts, friction, rolling, spin, and articulated torsion.
    auto contact_family = [&](const ContactPoint& c) noexcept -> int32_t {
        if (!cap.has_constraint_families) return 0;
        const bool same =
            c.body_a >= 0 && c.body_b >= 0 &&
            m.art_of_body(c.body_a) == m.art_of_body(c.body_b);
        if (ctx.response == ContactResponse::Propagation && !same) return 2;
        return (is_free_rigid_or_static(m, c.body_a) && is_free_rigid_or_static(m, c.body_b)) ? 1 : 0;
    };

    auto emit_contact_row = [&](
        const ContactPoint& c, RowType rt,
        const Vec3f& dir, const Vec3f& pt_a, const Vec3f& pt_b
    ) -> int32_t {
        const int32_t i = alloc_row(c.world, rt, true);
        WorldRows& r = rows.worlds[static_cast<size_t>(c.world)];
        const size_t iu = static_cast<size_t>(i);
        const bool same_art =
            c.body_a >= 0 && c.body_b >= 0 &&
            m.art_of_body(c.body_a) == m.art_of_body(c.body_b);
        accumulate_point_block(m, ws, r, i, 0, c.body_a, pt_a, dir, 1.0f);
        const int32_t side_slot = (same_art || c.body_a < 0) ? 0 : 1;
        accumulate_point_block(m, ws, r, i, side_slot, c.body_b, pt_b, dir, -1.0f);
        r.target_velocity[iu] = dot(dir, c.motion_b.velocity_at(pt_b) - c.motion_a.velocity_at(pt_a));
        r.obs_body_a[iu] = c.body_a;
        r.obs_body_b[iu] = c.body_b;
        r.obs_shape_a[iu] = c.shape_a;
        r.obs_shape_b[iu] = c.shape_b;
        r.obs_feature[iu] = c.feature;
        r.obs_point_a[iu] = pt_a;
        r.obs_point_b[iu] = pt_b;
        r.obs_dir[iu] = dir;
        return i;
    };

    auto emit_angular_contact_row = [&](
        const ContactPoint& c, RowType rt, const Vec3f& axis, int32_t normal_row, float coeff
    ) -> int32_t {
        const int32_t i = alloc_row(c.world, rt, true);
        WorldRows& r = rows.worlds[static_cast<size_t>(c.world)];
        const size_t iu = static_cast<size_t>(i);
        const bool same_art =
            c.body_a >= 0 && c.body_b >= 0 &&
            m.art_of_body(c.body_a) == m.art_of_body(c.body_b);
        accumulate_angular_block(m, ws, r, i, 0, c.body_a, axis, 1.0f);
        const int32_t side_slot = (same_art || c.body_a < 0) ? 0 : 1;
        accumulate_angular_block(m, ws, r, i, side_slot, c.body_b, axis, -1.0f);
        r.parent[iu] = normal_row;
        r.mu[iu] = coeff;
        r.restitution[iu] = coeff;
        r.obs_body_a[iu] = c.body_a;
        r.obs_body_b[iu] = c.body_b;
        r.obs_shape_a[iu] = c.shape_a;
        r.obs_shape_b[iu] = c.shape_b;
        r.obs_feature[iu] = c.feature;
        r.obs_point_a[iu] = c.point_a;
        r.obs_point_b[iu] = c.point_b;
        r.obs_dir[iu] = axis;
        return i;
    };

    auto seed_contact_rows = [&](const ContactPoint& c, int32_t slot, int32_t n_rows) {
        if (c.identity < 0) return;
        WorldRows& r = rows.worlds[static_cast<size_t>(c.world)];
        const bool warm = opt.contact_warmstart;
        const float prev_dt = (ws.previous_warm_dt > 0.0f) ? ws.previous_warm_dt : dt;
        const float scale = warm ? (opt.contact_warmstart_decay * dt / prev_dt) : 1.0f;
        const int32_t pair = c.identity / WarmLayout::kContactsPerPair;
        const int32_t local_slot = c.identity % WarmLayout::kContactsPerPair;
        for (int32_t offset = 0; offset < n_rows; ++offset) {
            if (slot + offset >= r.count) break;
            const int32_t id = WarmLayout::point_index(pair, local_slot, offset);
            r.row_identity[static_cast<size_t>(slot + offset)] = id;
            if (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size()) {
                r.lambda[static_cast<size_t>(slot + offset)] = scale * ws.warm_lambda[static_cast<size_t>(id)];
            }
        }
        if (warm && static_cast<size_t>(c.identity) < ws.warm_contact_normals.size()) {
            const Vec3f n = -c.normal;
            const Vec3f old = ws.warm_contact_normals[static_cast<size_t>(c.identity)];
            ws.warm_contact_normals[static_cast<size_t>(c.identity)] = n;
            const size_t su = static_cast<size_t>(slot);
            const float pull = r.adhesion_pull[su];
            if (dot(n, old) <= 0.0f) r.lambda[su] = 0.0f;
            r.lambda[su] = std::max(-pull, r.lambda[su]);
            if (n_rows == 3 && slot + 2 < r.count) {
                if (dot(n, old) <= 0.0f) {
                    r.lambda[su + 1u] = 0.0f;
                    r.lambda[su + 2u] = 0.0f;
                    return;
                }
                Vec3f old_u, old_v, u, v;
                tangent_basis(old, old_u, old_v);
                tangent_basis(n, u, v);
                const Vec3f world_imp = old_u * r.lambda[su + 1u] + old_v * r.lambda[su + 2u];
                Vec2f value(dot(u, world_imp), dot(v, world_imp));
                const float radius = std::max(0.0f, r.mu[su + 1u] * std::max(r.lambda[su] + pull, 0.0f));
                const float len = length(value);
                if (len > radius && len > 0.0f) value *= (radius / len);
                r.lambda[su + 1u] = value.x;
                r.lambda[su + 2u] = value.y;
            }
        }
    };

    auto configure_compliance = [&](WorldRows& r, int32_t slot, const ContactPoint& c, float phi, int32_t split_n) {
        if (!opt.contact_compliance) return;
        if (!(c.compliance_ke > 0.0f || c.compliance_kd > 0.0f)) return;
        const float inv_n = 1.0f / static_cast<float>(std::max<int32_t>(split_n, 1));
        const float ke = c.compliance_ke * inv_n;
        const float kd = c.compliance_kd * inv_n;
        const float damping = (phi <= 0.0f) ? kd : 0.0f;
        const float den = dt * ke + damping;
        if (den > 0.0f && dt > 0.0f) {
            const size_t su = static_cast<size_t>(slot);
            r.compliance_gamma[su] = 1.0f / (dt * den);
            r.compliance_bias[su] = ke * phi / den;
        }
    };

    // Per-row torsion sidecar (only populated when articulated torsion is active).
    const bool build_torsion = m.has_contact_torsion && (friction_coupled_mode(opt.friction_model) == 0);
    struct TorsionRowMeta {
        float radius = 0.0f;
        int32_t owner = -1;
        Vec3f motion_ang_diff = Vec3f::zero();
    };
    std::vector<std::unordered_map<int32_t, TorsionRowMeta>> torsion_meta;
    if (build_torsion) torsion_meta.resize(nw);

    const bool uses_patches = (opt.friction_model == FrictionModel::Patch);
    if (uses_patches) {
        // Reconstruct pair -> global contact indices in the exact order build_friction_patches uses.
        std::unordered_map<FrictionPairKey, std::vector<int32_t>, FrictionPairKeyHash> pair_indices_map;
        pair_indices_map.reserve(contacts.size());
        for (int32_t idx = 0; idx < static_cast<int32_t>(contacts.size()); ++idx) {
            bool flipped = false;
            const FrictionPairKey pair = make_friction_pair(m, contacts[static_cast<size_t>(idx)], flipped);
            pair_indices_map[pair].push_back(idx);
        }

        const auto regions = build_friction_patches(m, opt, contacts, ws);
        for (const auto& reg : regions) {
            if (reg.contact_indices.empty()) continue;
            const int32_t w = reg.world;
            WorldRows& r = rows.worlds[static_cast<size_t>(w)];
            const auto& p_indices = pair_indices_map[reg.pair];
            const int32_t active_anchor_count = reg.carry_only ? 0 : reg.anchor_count;
            int32_t anchor_global[2] = {-1, -1};
            int32_t first_anchor = -1;
            for (int32_t k = 0; k < active_anchor_count; ++k) {
                const int32_t local_c = reg.history_record_idx[k];
                if (local_c >= 0 && static_cast<size_t>(local_c) < p_indices.size()) {
                    anchor_global[k] = p_indices[static_cast<size_t>(local_c)];
                    if (first_anchor < 0 || anchor_global[k] < first_anchor) {
                        first_anchor = anchor_global[k];
                    }
                }
            }
            int32_t angular_rows = 0;
            if (first_anchor >= 0) {
                const Vec2f ang = free_rigid_angular_friction(m, contacts[static_cast<size_t>(first_anchor)]);
                angular_rows = (ang.y > 0.0f ? 2 : 0) + (ang.x > 0.0f ? 1 : 0);
            }
            const int32_t region_total_rows =
                static_cast<int32_t>(reg.contact_indices.size()) + 2 * active_anchor_count + angular_rows;
            if (!cap.has_constraint_families && !reserve_rows(w, region_total_rows, 0)) {
                auto hist_it = ws.friction_patch_history.find(reg.pair);
                if (hist_it != ws.friction_patch_history.end()) {
                    for (int32_t k = 0; k < reg.anchor_count; ++k) {
                        const int32_t rec_idx = reg.history_record_idx[k];
                        if (rec_idx >= 0 && static_cast<size_t>(rec_idx) < hist_it->second.records.size()) {
                            hist_it->second.records[static_cast<size_t>(rec_idx)].valid = false;
                        }
                    }
                }
                continue;
            }

            const int32_t region_start = r.count;
            const int32_t region_contact_count = static_cast<int32_t>(reg.contact_indices.size());
            int32_t emitted_anchors = 0;

            for (int32_t global_c : reg.contact_indices) {
                const ContactPoint& c = contacts[static_cast<size_t>(global_c)];
                int32_t anchor_k = -1;
                for (int32_t k = 0; k < active_anchor_count; ++k) {
                    if (anchor_global[k] == global_c) {
                        anchor_k = k;
                        break;
                    }
                }
                if (cap.has_constraint_families) {
                    const int32_t width = 1 + (anchor_k >= 0 ? 2 : 0) + (global_c == first_anchor ? angular_rows : 0);
                    if (!reserve_rows(w, width, contact_family(c))) continue;
                }
                const Vec3f n = -c.normal;
                const float phi = dot(n, c.point_a - c.point_b);
                const int32_t slot = emit_contact_row(c, RowType::Contact, n, c.point_a, c.point_b);
                const size_t su = static_cast<size_t>(slot);
                r.phi[su] = phi;
                r.restitution[su] = c.restitution;
                r.depenetration[su] = depenetration_speed(m, opt, c.body_a, c.body_b);
                r.mu[su] = c.mu;
                r.adhesion_pull[su] = (c.adhesion > 0.0f && phi <= c.adhesive_gap) ? (c.adhesion * dt) : 0.0f;
                configure_compliance(r, slot, c, phi, region_contact_count);
                if (build_torsion) {
                    torsion_meta[static_cast<size_t>(w)][slot] = {
                        c.torsion_radius, region_start, c.motion_b.angular - c.motion_a.angular
                    };
                }

                if (anchor_k < 0) {
                    seed_contact_rows(c, slot, 1);
                    continue;
                }

                ++emitted_anchors;
                const Vec3f& loc = reg.anchor_locations[anchor_k];
                const Vec3f& disp = reg.anchor_displacements[anchor_k];
                const float share = 1.0f / static_cast<float>(active_anchor_count);
                const float mu_anchor = c.mu * share;
                Vec3f t0, t1;
                tangent_basis(n, t0, t1);
                const Vec3f dirs[2] = {t0, t1};
                for (int32_t k = 0; k < 2; ++k) {
                    const int32_t fi = emit_contact_row(c, RowType::Friction, dirs[k], loc, loc);
                    const size_t fiu = static_cast<size_t>(fi);
                    r.parent[fiu] = slot;
                    r.mu[fiu] = mu_anchor;
                    r.restitution[fiu] = mu_anchor;
                    r.phi[fiu] = Options::kPatchAnchorBeta * dot(disp, dirs[k]) / dt;
                }
                auto hist_it = ws.friction_patch_history.find(reg.pair);
                if (hist_it != ws.friction_patch_history.end()) {
                    const int32_t rec_idx = reg.history_record_idx[anchor_k];
                    if (rec_idx >= 0 && static_cast<size_t>(rec_idx) < hist_it->second.records.size()) {
                        hist_it->second.records[static_cast<size_t>(rec_idx)].row = slot + 1;
                    }
                }
                seed_contact_rows(c, slot, 3);

                if (global_c == first_anchor) {
                    const Vec2f ang = free_rigid_angular_friction(m, c);
                    if (ang.y > 0.0f) {
                        emit_angular_contact_row(c, RowType::Rolling, t0, slot, ang.y);
                        emit_angular_contact_row(c, RowType::Rolling, t1, slot, ang.y);
                    }
                    if (ang.x > 0.0f) {
                        emit_angular_contact_row(c, RowType::Spin, n, slot, ang.x);
                    }
                }
            }

            const int32_t region_end = r.count;
            if (reg.carry_only) {
                auto hist_it = ws.friction_patch_history.find(reg.pair);
                if (hist_it != ws.friction_patch_history.end()) {
                    for (int32_t k = 0; k < reg.anchor_count; ++k) {
                        const int32_t rec_idx = reg.history_record_idx[k];
                        if (rec_idx >= 0 && static_cast<size_t>(rec_idx) < hist_it->second.records.size()) {
                            hist_it->second.records[static_cast<size_t>(rec_idx)].support_row_start = region_start;
                            hist_it->second.records[static_cast<size_t>(rec_idx)].support_row_end = region_end;
                        }
                    }
                }
            }
            for (int32_t i = region_start; i < region_end; ++i) {
                const size_t iu = static_cast<size_t>(i);
                const RowType rt = r.type[iu];
                if (rt == RowType::Friction || rt == RowType::Rolling || rt == RowType::Spin) {
                    r.friction_load[iu * 2u + 0u] = region_start;
                    r.friction_load[iu * 2u + 1u] = region_end;
                    if (cap.has_constraint_families && rt == RowType::Friction &&
                        emitted_anchors == 1 && active_anchor_count == 2) {
                        r.mu[iu] *= 2.0f;
                        r.restitution[iu] *= 2.0f;
                    }
                }
            }
        }
    } else {
        ws.friction_patch_history.clear();
        // Count per-pair contacts when contact_compliance is active so (ke, kd) splits evenly.
        std::unordered_map<FrictionPairKey, int32_t, FrictionPairKeyHash> pair_counts;
        if (opt.contact_compliance) {
            for (const auto& c : contacts) {
                bool flipped = false;
                const FrictionPairKey pair = make_friction_pair(m, c, flipped);
                pair_counts[pair] += 1;
            }
        }
        for (const auto& c : contacts) {
            const int32_t w = c.world;
            WorldRows& r = rows.worlds[static_cast<size_t>(w)];
            const Vec2f ang = free_rigid_angular_friction(m, c);
            const int32_t angular_rows = (ang.y > 0.0f ? 2 : 0) + (ang.x > 0.0f ? 1 : 0);
            const int32_t width = 3 + angular_rows;
            if (!reserve_rows(w, width, contact_family(c))) continue;

            const Vec3f n = -c.normal;
            const float phi = dot(n, c.point_a - c.point_b);
            const int32_t slot = emit_contact_row(c, RowType::Contact, n, c.point_a, c.point_b);
            const size_t su = static_cast<size_t>(slot);
            r.phi[su] = phi;
            r.restitution[su] = c.restitution;
            r.depenetration[su] = depenetration_speed(m, opt, c.body_a, c.body_b);
            r.mu[su] = c.mu;
            r.adhesion_pull[su] = (c.adhesion > 0.0f && phi <= c.adhesive_gap) ? (c.adhesion * dt) : 0.0f;
            if (opt.contact_compliance) {
                bool flipped = false;
                const FrictionPairKey pair = make_friction_pair(m, c, flipped);
                configure_compliance(r, slot, c, phi, pair_counts[pair]);
            }
            if (build_torsion) {
                torsion_meta[static_cast<size_t>(w)][slot] = {
                    c.torsion_radius, slot, c.motion_b.angular - c.motion_a.angular
                };
            }

            Vec3f t0, t1;
            tangent_basis(n, t0, t1);
            const Vec3f dirs[2] = {t0, t1};
            for (int32_t k = 0; k < 2; ++k) {
                const int32_t fi = emit_contact_row(c, RowType::Friction, dirs[k], c.point_a, c.point_b);
                const size_t fiu = static_cast<size_t>(fi);
                r.parent[fiu] = slot;
                r.mu[fiu] = c.mu;
                r.restitution[fiu] = c.mu;
                r.phi[fiu] = 0.0f;
            }
            seed_contact_rows(c, slot, 3);

            if (ang.y > 0.0f) {
                emit_angular_contact_row(c, RowType::Rolling, t0, slot, ang.y);
                emit_angular_contact_row(c, RowType::Rolling, t1, slot, ang.y);
            }
            if (ang.x > 0.0f) {
                emit_angular_contact_row(c, RowType::Spin, n, slot, ang.x);
            }
        }
    }

    // 3b. Articulated Patch Torsion (`ArticulatedTorsion.metal`).
    if (build_torsion) {
        struct TorsionGroup {
            int32_t owner = -1;
            int32_t shape_a = -1;
            int32_t shape_b = -1;
            int32_t lead = -1;
            int32_t anchor = -1;
            float max_radius = 0.0f;
            std::vector<int32_t> members;
        };
        for (int32_t w = 0; w < m.world_count; ++w) {
            WorldRows& r = rows.worlds[static_cast<size_t>(w)];
            const auto& meta_map = torsion_meta[static_cast<size_t>(w)];
            if (meta_map.empty()) continue;
            const int32_t m_contacts = r.count;
            std::vector<TorsionGroup> groups;
            for (int32_t n = r.closure_end; n < m_contacts; ++n) {
                const size_t nu = static_cast<size_t>(n);
                if (r.type[nu] != RowType::Contact) continue;
                const int32_t a = r.obs_body_a[nu];
                const int32_t b = r.obs_body_b[nu];
                if (is_free_rigid_or_static(m, a) && is_free_rigid_or_static(m, b)) continue;
                auto it = meta_map.find(n);
                if (it == meta_map.end()) continue;
                const float radius = it->second.radius;
                const int32_t owner = it->second.owner;
                const bool anchor =
                    (n + 2 < m_contacts) &&
                    (r.type[nu + 1u] == RowType::Friction && r.parent[nu + 1u] == n) &&
                    (r.type[nu + 2u] == RowType::Friction && r.parent[nu + 2u] == n);
                const bool touching = (r.phi[nu] <= 1.0e-5f);
                if (!uses_patches && (!anchor || !touching || !(radius > 0.0f))) continue;

                const Vec3f& normal = r.obs_dir[nu];
                const Vec3f point = 0.5f * (r.obs_point_a[nu] + r.obs_point_b[nu]);
                const int32_t sa = r.obs_shape_a[nu];
                const int32_t sb = r.obs_shape_b[nu];

                int32_t found_group = -1;
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    const auto& g = groups[gi];
                    if (uses_patches) {
                        if (g.owner != owner) continue;
                    } else {
                        if (g.shape_a != sa || g.shape_b != sb) continue;
                        bool coplanar = true;
                        for (int32_t j : g.members) {
                            const size_t ju = static_cast<size_t>(j);
                            const Vec3f& jn = r.obs_dir[ju];
                            const Vec3f jp = 0.5f * (r.obs_point_a[ju] + r.obs_point_b[ju]);
                            if (dot(normal, jn) < 0.999f || std::fabs(dot(normal, point - jp)) > 1.0e-5f) {
                                coplanar = false;
                                break;
                            }
                        }
                        if (!coplanar) continue;
                    }
                    found_group = static_cast<int32_t>(gi);
                    break;
                }
                if (found_group < 0) {
                    TorsionGroup g;
                    g.owner = owner;
                    g.shape_a = sa;
                    g.shape_b = sb;
                    groups.push_back(std::move(g));
                    found_group = static_cast<int32_t>(groups.size() - 1u);
                }
                auto& g = groups[static_cast<size_t>(found_group)];
                g.members.push_back(n);
                g.max_radius = std::max(g.max_radius, radius);
                if (touching && g.lead < 0) g.lead = n;
                if (anchor && g.anchor < 0) g.anchor = n;
            }

            for (const auto& g : groups) {
                if (g.lead < 0 || g.anchor < 0 || !(g.max_radius > 0.0f)) continue;
                const float coeff = r.mu[static_cast<size_t>(g.anchor)];
                if (!(coeff > 0.0f)) continue;
                const size_t lu = static_cast<size_t>(g.lead);
                const int32_t a = r.obs_body_a[lu];
                const int32_t b = r.obs_body_b[lu];
                const bool same_art =
                    a >= 0 && b >= 0 &&
                    m.art_of_body(a) == m.art_of_body(b);
                const int32_t fam =
                    (cap.has_constraint_families && ctx.response == ContactResponse::Propagation && !same_art)
                        ? 2 : 0;
                const int32_t t_row = alloc_row(w, RowType::Torsion, false, fam);
                if (t_row < 0) continue;
                const size_t tu = static_cast<size_t>(t_row);
                const Vec3f& axis = r.obs_dir[lu];
                accumulate_angular_block(m, ws, r, t_row, 0, a, axis, 1.0f);
                const int32_t side_slot = (same_art || a < 0) ? 0 : 1;
                accumulate_angular_block(m, ws, r, t_row, side_slot, b, axis, -1.0f);
                r.parent[tu] = g.lead;
                r.mu[tu] = coeff;
                r.torsion_radius[tu] = g.max_radius;
                r.row_identity[tu] = -1;
                auto lead_meta_it = meta_map.find(g.lead);
                if (lead_meta_it != meta_map.end()) {
                    r.target_velocity[tu] = dot(axis, lead_meta_it->second.motion_ang_diff);
                }
                r.obs_body_a[tu] = a;
                r.obs_body_b[tu] = b;
                r.obs_shape_a[tu] = r.obs_shape_a[lu];
                r.obs_shape_b[tu] = r.obs_shape_b[lu];
                r.obs_feature[tu] = r.obs_feature[lu];
                r.obs_point_a[tu] = r.obs_point_a[lu];
                r.obs_point_b[tu] = r.obs_point_b[lu];
                r.obs_dir[tu] = axis;

                int32_t min_m = g.members.front();
                int32_t max_m = g.members.front();
                for (int32_t mem : g.members) {
                    min_m = std::min(min_m, mem);
                    max_m = std::max(max_m, mem);
                    r.torsion_start[static_cast<size_t>(mem)] = t_row;
                }
                r.torsion_start[tu] = min_m;
                r.torsion_end[tu] = max_m + 1;
            }
        }
    }

    for (int32_t w = 0; w < m.world_count; ++w) {
        rows.worlds[static_cast<size_t>(w)].contact_end = rows.worlds[static_cast<size_t>(w)].count;
    }

    // 4. Joint velocity limits (slot tail).
    for (int32_t j = 0; j < m.joint_count; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const auto type = static_cast<JointType>(m.joint_type[ju]);
        if (!joint_has_scalar_coords(type) && type != JointType::Free) continue;
        const int32_t art = m.joint_art[ju];
        if (ws.art_active[static_cast<size_t>(art)] == 0 || ws.art_is_asleep(art)) continue;
        const int32_t w = m.art_world[static_cast<size_t>(art)];
        const int32_t art_base = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t art_width = m.art_dof_count[static_cast<size_t>(art)];
        const int32_t ds = m.joint_qd_start[ju];
        const int32_t de = m.joint_qd_start[ju + 1u];
        const int32_t fam = is_free_rigid_or_static(m, m.joint_child[ju]) ? 1 : 0;
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t d = ds; d < de; ++d) {
            const size_t du = static_cast<size_t>(d);
            const float limit = m.velocity_limit[du];
            if (!(limit > 0.0f) || !std::isfinite(limit)) continue;
            const float frac = opt.velocity_limit_activation_fraction;
            const bool bounded_drive =
                m.clamps_explicit_drive_effort[du] == 0 &&
                std::isfinite(m.effort_limit[du]) && m.effort_limit[du] > 0.0f &&
                (m.target_ke[du] * dt + m.target_kd[du]) > 0.0f;
            if (std::isinf(frac) ||
                (bounded_drive && opt.fuse_joint_velocity_limits && ws.closure_direct_plan == nullptr)) {
                continue;
            }
            if (!bounded_drive && frac > 0.0f && std::fabs(ws.v_hat[du]) < frac * limit) continue;
            if (!reserve_rows(w, 2, fam)) continue;
            constexpr float kSigns[2] = {1.0f, -1.0f};
            for (float sign : kSigns) {
                const int32_t i = alloc_row(w, RowType::VelocityLimit, true, fam);
                const size_t iu = static_cast<size_t>(i);
                r.block_start[iu * 2u + 0u] = art_base;
                r.block_width[iu * 2u + 0u] = art_width;
                r.j_slot(i, 0)[d - art_base] = sign;
                r.target_velocity[iu] = -limit;
            }
        }
    }

    // Overflow flags.
    for (int32_t w = 0; w < m.world_count; ++w) {
        const size_t wu = static_cast<size_t>(w);
        bool overflow = ws.row_capacity_usage[wu].overflowed();
        if (cap.has_constraint_families) {
            for (size_t f = 0; f < 3u; ++f) {
                if (family_requested[wu][f] > family_retained[wu][f]) overflow = true;
            }
        }
        if (overflow) {
            ws.constraint_overflow[wu] = 1;
        }
    }

    return Status::Ok;
}

Status compute_responses(StepContext& ctx, void* user_ctx) {
    const auto* reg = static_cast<const SpecializationRegistry*>(user_ctx);
    const ModelData& m = ctx.model;
    const Options& opt = ctx.options;
    Workspace& ws = ctx.ws;
    RowStorage& rows = ctx.rows;
    const float dt = ctx.dt;
    const bool coupled = (friction_coupled_mode(opt.friction_model) != 0);

    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            float d = opt.cfm;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = r.block_width[iu * 2u + static_cast<size_t>(slot)];
                if (width <= 0) continue;
                const int32_t start = r.block_start[iu * 2u + static_cast<size_t>(slot)];
                const int32_t art = m.art_of_dof[static_cast<size_t>(start)];
                const float* j_ptr = r.j_slot(i, slot);
                float* y_ptr = r.y_slot(i, slot);
                for (int32_t k = 0; k < width; ++k) y_ptr[k] = j_ptr[k];
                dispatch_cholesky_solve_art(m, art, y_ptr, ws, reg);
                for (int32_t k = 0; k < width; ++k) d += j_ptr[k] * y_ptr[k];
            }
            const RowType rt = r.type[iu];
            if (rt == RowType::Bilateral) {
                const float raw = std::max(d - opt.cfm, 0.0f);
                const float frac = opt.closure_singular_diag / (opt.closure_singular_diag + raw);
                const float alpha = opt.closure_compliance * raw +
                                    (opt.closure_compliance_soft / (dt * dt)) * frac;
                d += alpha;
                r.mu[iu] = alpha;
            } else if (rt == RowType::Drive) {
                d += r.mu[iu];
                d -= opt.cfm;
            } else if (rt == RowType::Rotor) {
                d += r.mu[iu];
            } else if (rt == RowType::Contact && opt.contact_compliance && r.compliance_gamma[iu] > 0.0f) {
                d += r.compliance_gamma[iu];
            }
            r.diag[iu] = d;
        }

        if (coupled) {
            for (int32_t i = r.closure_end; i + 2 < r.contact_end; ++i) {
                const size_t iu = static_cast<size_t>(i);
                if (r.type[iu] == RowType::Contact &&
                    r.type[iu + 1u] == RowType::Friction && r.parent[iu + 1u] == i &&
                    r.type[iu + 2u] == RowType::Friction && r.parent[iu + 2u] == i) {
                    const float g_nn = std::max(r.diag[iu] - opt.cfm, 0.0f);
                    const float g_nt0 = row_coupling_jy(r, i, i + 1, false);
                    const float g_nt1 = row_coupling_jy(r, i, i + 2, false);
                    const float g_t0t0 = std::max(r.diag[iu + 1u] - opt.cfm, 0.0f);
                    const float g_t0t1 = row_coupling_jy(r, i + 2, i + 1, false);
                    const float g_t1t1 = std::max(r.diag[iu + 2u] - opt.cfm, 0.0f);
                    r.cone_g0[iu] = Vec3f(g_nn, g_nt0, g_nt1);
                    r.cone_g1[iu] = Vec3f(g_t0t0, g_t0t1, g_t1t1);
                }
            }
        }
    }

    prepare_propagation_responses(m, ctx.response, ws, rows);
    prepare_closure_factors(m, opt, ctx.dt, ws, rows, -1, false);
    return Status::Ok;
}

Status compute_rhs(StepContext& ctx, void* /*user_ctx*/) {
    const ModelData& m = ctx.model;
    const Options& opt = ctx.options;
    Workspace& ws = ctx.ws;
    RowStorage& rows = ctx.rows;
    const float dt = ctx.dt;
    const bool steel_bias = (opt.impact_model == ImpactModel::SteelBias);
    float contact_beta = opt.beta;
    float contact_imp_unused = 0.0f;
    opt.resolved_contact_impedance(dt, opt.iterations, opt.velocity_iterations, 1,
                                   contact_beta, contact_imp_unused);

    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            const float phi = r.phi[iu];
            float rhs = -r.target_velocity[iu];
            r.contact_flags[iu] = 0;
            const RowType rt = r.type[iu];

            if (rt == RowType::Contact || rt == RowType::JointLimit) {
                const bool is_contact = (rt == RowType::Contact);
                if (is_contact && opt.contact_compliance && r.compliance_gamma[iu] > 0.0f) {
                    r.rhs[iu] = r.compliance_bias[iu] - r.target_velocity[iu];
                    continue;
                }
                if (is_contact && phi > 0.0f) {
                    r.contact_flags[iu] |= kContactHardTarget;
                }
                if (is_contact && phi > Options::kContactEndGapSlop) {
                    r.contact_flags[iu] |= kContactInvalidHistory;
                }
                if (phi < 0.0f) {
                    const float row_beta = is_contact ? contact_beta : opt.beta;
                    const float recovery = row_beta * phi / dt;
                    rhs += is_contact ? std::max(recovery, -r.depenetration[iu]) : recovery;
                } else {
                    const float scale = (steel_bias && is_contact) ? opt.contact_speculative_scale : 1.0f;
                    rhs += scale * phi / dt;
                }
                const float e = is_contact ? r.restitution[iu] : 0.0f;
                if (steel_bias && is_contact) {
                    if (auto rebound = steel_rebound(
                            phi,
                            row_dot_velocity(r, i, ws.qd_work.data()) - r.target_velocity[iu],
                            row_dot_velocity(r, i, ws.v_hat.data()) - r.target_velocity[iu],
                            e, dt, opt.restitution_velocity_threshold)) {
                        rhs = -r.target_velocity[iu] - *rebound;
                        r.contact_flags[iu] |= static_cast<uint8_t>(kContactHardTarget | kContactRebound);
                    }
                }
                if (!steel_bias) {
                    if (auto impact = impact_targets(
                            phi,
                            row_dot_velocity(r, i, ws.qd_work.data()) - r.target_velocity[iu],
                            row_dot_velocity(r, i, ws.v_hat.data()) - r.target_velocity[iu],
                            e, dt, opt.restitution_velocity_threshold)) {
                        if (impact->has_rebound ||
                            std::max(std::fabs(phi + dt * impact->pos_vel),
                                     std::fabs(dt * (impact->pos_vel - impact->end_vel))) >
                                Options::kContactEndGapSlop) {
                            rhs = -r.target_velocity[iu] - impact->pos_vel;
                            r.contact_flags[iu] |= static_cast<uint8_t>(
                                kContactHardTarget | kContactInvalidHistory | kContactImpact);
                        }
                    }
                }
            } else if (rt == RowType::Mimic) {
                rhs += opt.beta * phi / dt;
            } else if (rt == RowType::Bilateral) {
                const float cap = opt.closure_max_recovery_velocity +
                                  std::fabs(row_dot_velocity(r, i, ws.v_hat.data()));
                rhs += std::clamp(opt.beta * phi / dt, -cap, cap);
            } else if (rt == RowType::Friction) {
                rhs += phi;
                if (i == r.parent[iu] + 2 && r.restitution[iu] > r.mu[iu] + 1.0e-6f) {
                    const Vec2f tangent(
                        row_dot_velocity(r, i - 1, ws.qd_work.data()) - r.target_velocity[iu - 1u],
                        row_dot_velocity(r, i, ws.qd_work.data()) - r.target_velocity[iu]);
                    if (length(tangent) > 1.0e-6f) {
                        r.contact_flags[iu] |= kContactStartedSliding;
                    }
                }
            }
            r.rhs[iu] = rhs;
        }
    }
    return Status::Ok;
}

}  // namespace stages

// ════════════════════════════════════════════════════════════════════════════
// Matrix-Free Projected Gauss-Seidel Sweep
// ════════════════════════════════════════════════════════════════════════════

void gs_solve_world(
    const ModelData& m, const Options& opt, ContactResponse response,
    int32_t world, int32_t iterations, int32_t closure_iters_per_iter,
    bool unbiased, bool reset_lambda, float dt,
    Workspace& ws, RowStorage& rows, bool supports_nesterov
) {
    WorldRows& r = rows.worlds[static_cast<size_t>(world)];
    const int32_t m_rows = r.count;
    if (m_rows <= 0) return;

    if (reset_lambda) {
        for (int32_t i = 0; i < m_rows; ++i) r.lambda[static_cast<size_t>(i)] = 0.0f;
    }
    if (iterations <= 0) return;

    const float* rhs_arr = unbiased ? r.rhs_unbiased.data() : r.rhs.data();
    bool propagation_world = false;
    if (response == ContactResponse::Propagation) {
        for (int32_t i = 0; i < m_rows; ++i) {
            if (r.is_propagation[static_cast<size_t>(i)] != 0) {
                propagation_world = true;
                break;
            }
        }
    }

    bool propagating = false;
    float* const v = ws.v_out.data();
    float* const pv = ws.propagation_velocity.empty() ? nullptr : ws.propagation_velocity.data();
    const int32_t block_dofs = r.block_dofs;

    auto uses_private = [&](int32_t i) noexcept -> bool {
        return propagating && r.is_propagation[static_cast<size_t>(i)] != 0;
    };
    auto diag_of = [&](int32_t i) noexcept -> float {
        return uses_private(i) ? r.diag_split[static_cast<size_t>(i)] : r.diag[static_cast<size_t>(i)];
    };

    float sweep_max_dv = 0.0f;

    auto apply_row = [&](int32_t i, float delta) noexcept {
        if (delta == 0.0f) return;
        sweep_max_dv = std::max(sweep_max_dv, std::fabs(delta) * diag_of(i));
        const size_t iu = static_cast<size_t>(i);
        if (uses_private(i) && pv != nullptr) {
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = r.block_width[iu * 2u + static_cast<size_t>(slot)];
                if (width <= 0) continue;
                float* copy = pv + static_cast<size_t>(r.slot_body[iu * 2u + static_cast<size_t>(slot)]) *
                                       static_cast<size_t>(block_dofs);
                const float* ys_ptr = r.y_split_slot(i, slot);
                for (int32_t k = 0; k < width; ++k) copy[k] += ys_ptr[k] * delta;
            }
            return;
        }
        apply_row_impulse(r, i, delta, v, false);
    };

    auto jv = [&](int32_t i) noexcept -> float {
        const size_t iu = static_cast<size_t>(i);
        if (uses_private(i) && pv != nullptr) {
            float s = 0.0f;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = r.block_width[iu * 2u + static_cast<size_t>(slot)];
                if (width <= 0) continue;
                const float* copy = pv + static_cast<size_t>(r.slot_body[iu * 2u + static_cast<size_t>(slot)]) *
                                             static_cast<size_t>(block_dofs);
                const float* j_ptr = r.j_slot(i, slot);
                for (int32_t k = 0; k < width; ++k) s += j_ptr[k] * copy[k];
            }
            return s;
        }
        return row_dot_velocity(r, i, v);
    };

    auto coupling = [&](int32_t test, int32_t resp) noexcept -> float {
        return row_coupling_jy(r, test, resp, uses_private(resp));
    };

    const float singular_diag = opt.cfm * 4.0f;
    float unused_beta = 0.0f;
    float contact_impedance = 0.0f;
    opt.resolved_contact_impedance(dt, opt.iterations, opt.velocity_iterations, 1,
                                   unused_beta, contact_impedance);
    const int coupled_mode = friction_coupled_mode(opt.friction_model);

    bool relax_support_friction = false;
    int32_t previous_pair = -1;
    int32_t peak_pair = -1;
    Vec2f previous_delta = Vec2f::zero();
    Vec2f peak_delta = Vec2f::zero();
    float peak_squared = 0.0f;
    bool reversed = false;

    auto tangent_block = [&](int32_t first) noexcept -> bool {
        if (first + 1 >= m_rows) return false;
        const size_t f0 = static_cast<size_t>(first);
        const size_t f1 = f0 + 1u;
        const RowType rt = r.type[f0];
        if ((rt != RowType::Friction && rt != RowType::Rolling) || r.type[f1] != rt) return false;
        const int32_t parent = r.parent[f0];
        if (parent < 0 || r.parent[f1] != parent) return false;
        const bool pair_start =
            (first == parent + 1) ||
            (rt == RowType::Rolling && first > 0 && r.type[f0 - 1u] != RowType::Rolling);
        if (!pair_start) return false;
        if (r.row_identity[static_cast<size_t>(parent)] < 0) return false;
        const float k00 = diag_of(first);
        const float k11 = diag_of(first + 1);
        if (!(k00 > 0.0f) || !(k11 > 0.0f)) return false;

        const float dynamic_mu = std::max(r.mu[f0], 0.0f);
        const float static_mu = std::max(r.restitution[f0], dynamic_mu);
        const bool has_static_band = (static_mu > dynamic_mu + 1.0e-6f);
        const bool already_slipped = (r.contact_flags[f1] & kContactStartedSliding) != 0;
        const float k01 = coupling(first + 1, first);
        const float determinant = k00 * k11 - k01 * k01;
        const float determinant_floor = std::max(opt.cfm * opt.cfm, std::fabs(k00 * k11) * 1.0e-6f);

        auto solve2 = [&](const Vec2f& res) noexcept -> Vec2f {
            if (std::isfinite(determinant) && determinant > determinant_floor) {
                return Vec2f(
                    (-k11 * res.x + k01 * res.y) / determinant,
                    (k01 * res.x - k00 * res.y) / determinant);
            }
            return Vec2f(-res.x / k00, -res.y / k11);
        };

        const Vec2f old(r.lambda[f0], r.lambda[f1]);
        const Vec2f velocity(
            jv(first) - r.target_velocity[f0],
            jv(first + 1) - r.target_velocity[f1]);
        const Vec2f residual(
            velocity.x + (rhs_arr[first] + r.target_velocity[f0]),
            velocity.y + (rhs_arr[first + 1] + r.target_velocity[f1]));

        Vec2f load_candidate = Vec2f::zero();
        if (has_static_band) {
            load_candidate = old + solve2(velocity);
        }

        const float normal = friction_normal_load(r, first);
        bool sliding = false;
        float friction = dynamic_mu;
        if (has_static_band) {
            const float static_radius = static_mu * normal;
            const float tolerance = static_radius * 1.0e-5f;
            sliding = (length(load_candidate) > static_radius + tolerance) || already_slipped;
            friction = sliding ? dynamic_mu : static_mu;
        }
        const float radius = friction * normal;
        const Vec2f& residual_to_solve = sliding ? velocity : residual;
        const Vec2f b = opt.omega * residual_to_solve -
                        Vec2f(k00 * old.x + k01 * old.y, k01 * old.x + k11 * old.y);
        Vec2f candidate = friction_disk(k00, k11, k01, b, radius);

        if (already_slipped) {
            const Vec2f start(
                row_dot_velocity(r, first, ws.qd_work.data()) - r.target_velocity[f0],
                row_dot_velocity(r, first + 1, ws.qd_work.data()) - r.target_velocity[f1]);
            const Vec2f free_v = velocity - Vec2f(k00 * old.x + k01 * old.y, k01 * old.x + k11 * old.y);
            if (auto event = friction_disk_event(k00, k11, k01, free_v, start, normal, dynamic_mu, static_mu)) {
                candidate = event->impulse;
                sliding = !event->sticking;
            }
        }

        if (!propagation_world && !unbiased && rt == RowType::Friction) {
            if (relax_support_friction) {
                const float limit = std::max((sliding ? dynamic_mu : static_mu) * normal, length(candidate));
                candidate = old + 0.5f * (candidate - old);
                const float mag = length(candidate);
                if (mag > limit && mag > 0.0f) candidate *= (limit / mag);
            } else {
                const Vec2f delta = candidate - old;
                const float sq = length_sq(delta);
                if (first == previous_pair) {
                    const float shorter = std::min(sq, length_sq(previous_delta));
                    reversed = length_sq(delta + previous_delta) < 0.25f * shorter;
                }
                if (sq > peak_squared) {
                    peak_squared = sq;
                    peak_pair = first;
                    peak_delta = delta;
                }
            }
        }

        r.lambda[f0] = candidate.x;
        apply_row(first, candidate.x - old.x);
        r.lambda[f1] = candidate.y;
        apply_row(first + 1, candidate.y - old.y);
        return true;
    };

    auto solve_row = [&](int32_t i) -> int32_t {
        const size_t iu = static_cast<size_t>(i);
        const RowType rt = r.type[iu];
        if (unbiased && rt == RowType::Drive) return i + 1;

        // Coupled 3x3 contact cone (Bisection, BisectionDeSaxce, CoulombNewton).
        if (coupled_mode != 0 && rt == RowType::Contact && i + 2 < m_rows &&
            r.type[iu + 1u] == RowType::Friction && r.parent[iu + 1u] == i &&
            r.type[iu + 2u] == RowType::Friction && r.parent[iu + 2u] == i &&
            diag_of(i) > singular_diag) {
            const Vec3f old(r.lambda[iu], r.lambda[iu + 1u], r.lambda[iu + 2u]);
            const float compl_term =
                (opt.contact_compliance && r.compliance_gamma[iu] > 0.0f)
                    ? (r.compliance_gamma[iu] * old.x)
                    : 0.0f;
            const float res_n = jv(i) + rhs_arr[i] + compl_term;
            const float res_t0 = jv(i + 1) + rhs_arr[i + 1];
            const float res_t1 = jv(i + 2) + rhs_arr[i + 2];

            Vec3f g0, g1;
            if (uses_private(i)) {
                g0 = Vec3f(
                    std::max(r.diag_split[iu] - opt.cfm, 0.0f),
                    coupling(i, i + 1),
                    coupling(i, i + 2));
                g1 = Vec3f(
                    std::max(r.diag_split[iu + 1u] - opt.cfm, 0.0f),
                    coupling(i + 2, i + 1),
                    std::max(r.diag_split[iu + 2u] - opt.cfm, 0.0f));
            } else {
                g0 = r.cone_g0[iu];
                g1 = r.cone_g1[iu];
            }

            const Vec3f u_free(
                res_n - (g0.x * old.x + g0.y * old.y + g0.z * old.z),
                res_t0 - (g0.y * old.x + g1.x * old.y + g1.y * old.z),
                res_t1 - (g0.z * old.x + g1.y * old.y + g1.z * old.z));
            const bool articulated_dense =
                !(is_free_rigid_or_static(m, r.obs_body_a[iu]) &&
                  is_free_rigid_or_static(m, r.obs_body_b[iu]));
            const auto solved = solve_contact_cone(
                coupled_mode, g0, g1, u_free, 0.0f,
                std::max(r.mu[iu + 1u], 0.0f), r.adhesion_pull[iu],
                opt.cfm, opt.omega, old, articulated_dense);
            const float next_vals[3] = {solved.ln, solved.lt0, solved.lt1};
            const float old_vals[3] = {old.x, old.y, old.z};
            for (int32_t k = 0; k < 3; ++k) {
                r.lambda[iu + static_cast<size_t>(k)] = next_vals[k];
                apply_row(i + k, next_vals[k] - old_vals[k]);
            }
            return i + 3;
        }

        if (tangent_block(i)) return i + 2;

        // Articulated patch torsion: shared Coulomb budget with region tangents.
        float torsion_limit = 0.0f;
        if (rt == RowType::Torsion) {
            float load = 0.0f;
            float sliding = 0.0f;
            for_each_torsion_member(r, i, [&](int32_t n) {
                const size_t nu = static_cast<size_t>(n);
                load += std::max(r.lambda[nu] + r.adhesion_pull[nu], 0.0f);
                if (n + 2 < i && r.type[nu + 1u] == RowType::Friction && r.parent[nu + 1u] == n) {
                    sliding += length(Vec2f(r.lambda[nu + 1u], r.lambda[nu + 2u]));
                }
            });
            const float budget = r.mu[iu] * load;
            if (sliding > budget && sliding > 0.0f) {
                const float scale = budget / sliding;
                for_each_torsion_member(r, i, [&](int32_t n) {
                    const size_t nu = static_cast<size_t>(n);
                    if (n + 2 >= i || r.type[nu + 1u] != RowType::Friction || r.parent[nu + 1u] != n) {
                        return;
                    }
                    for (int32_t k = 1; k <= 2; ++k) {
                        const int32_t t_row = n + k;
                        const size_t tru = static_cast<size_t>(t_row);
                        const float old_t = r.lambda[tru];
                        const float next_t = old_t * scale;
                        r.lambda[tru] = next_t;
                        apply_row(t_row, next_t - old_t);
                    }
                });
                torsion_limit = 0.0f;
            } else {
                torsion_limit = r.torsion_radius[iu] * std::max(budget - sliding, 0.0f);
            }
        }

        const float diag = diag_of(i);
        if (diag <= singular_diag) return i + 1;

        float residual = jv(i) + rhs_arr[i];
        float solve_diag = diag;
        const float old = r.lambda[iu];

        if (rt == RowType::Bilateral || rt == RowType::Drive || rt == RowType::Rotor) {
            residual += r.mu[iu] * old;
        } else if (rt == RowType::Contact) {
            if (opt.contact_compliance && r.compliance_gamma[iu] > 0.0f) {
                residual += r.compliance_gamma[iu] * old;
            } else if (contact_impedance > 0.0f && !unbiased &&
                       (r.contact_flags[iu] & kContactHardTarget) == 0) {
                const float raw_diag = std::max(diag - opt.cfm, 0.0f);
                const float alpha = contact_impedance * raw_diag;
                residual += alpha * old;
                solve_diag = diag + alpha;
            }
        }

        const float delta = -residual / solve_diag;
        const float relax = (rt == RowType::Drive) ? 1.0f : opt.omega;
        float neu = old + relax * delta;
        float delta_impulse = 0.0f;

        switch (rt) {
            case RowType::Drive:
            case RowType::JointFriction: {
                const float cap = r.restitution[iu];
                neu = std::clamp(neu, -cap, cap);
                delta_impulse = neu - old;
                break;
            }
            case RowType::Bilateral:
            case RowType::Rotor:
            case RowType::Mimic:
                delta_impulse = neu - old;
                break;
            case RowType::Torsion:
                neu = std::clamp(neu, -torsion_limit, torsion_limit);
                delta_impulse = neu - old;
                break;
            case RowType::Rolling:
            case RowType::Spin: {
                const float radius = std::max(r.mu[iu] * friction_normal_load(r, i), 0.0f);
                neu = std::clamp(neu, -radius, radius);
                delta_impulse = neu - old;
                break;
            }
            case RowType::Contact: {
                const float lower = -r.adhesion_pull[iu];
                neu = std::max(neu, lower);
                delta_impulse = neu - old;
                break;
            }
            case RowType::JointLimit:
            case RowType::VelocityLimit:
                neu = std::max(neu, 0.0f);
                delta_impulse = neu - old;
                break;
            case RowType::Friction: {
                const int32_t parent = r.parent[iu];
                const bool already_slipped =
                    (parent >= 0 && parent + 2 < m_rows) &&
                    ((r.contact_flags[static_cast<size_t>(parent + 2)] & kContactStartedSliding) != 0);
                const float normal_impulse = friction_normal_load(r, i);
                const float dynamic_radius = std::max(r.mu[iu] * normal_impulse, 0.0f);
                const float static_radius = std::max(r.restitution[iu] * normal_impulse, dynamic_radius);
                if (static_radius <= 0.0f) {
                    neu = 0.0f;
                    delta_impulse = neu - old;
                } else {
                    const int32_t sib = (i == parent + 1) ? (parent + 2) : (parent + 1);
                    const size_t sibu = static_cast<size_t>(sib);
                    const float without_anchor =
                        old + opt.omega * (delta + (rhs_arr[i] + r.target_velocity[iu]) / diag);
                    const float load_mag = std::sqrt(
                        without_anchor * without_anchor + r.lambda[sibu] * r.lambda[sibu]);
                    const bool sliding = already_slipped || (load_mag > static_radius);
                    if (sliding) neu = without_anchor;
                    r.lambda[iu] = neu;
                    const float mag = std::sqrt(neu * neu + r.lambda[sibu] * r.lambda[sibu]);
                    const float radius = sliding ? dynamic_radius : static_radius;
                    if (mag > radius && mag > 0.0f) {
                        const float scale = radius / mag;
                        neu *= scale;
                        const float sib_old = r.lambda[sibu];
                        const float sib_new = sib_old * scale;
                        r.lambda[sibu] = sib_new;
                        apply_row(sib, sib_new - sib_old);
                    }
                    delta_impulse = neu - old;
                }
                break;
            }
        }
        r.lambda[iu] = neu;
        apply_row(i, delta_impulse);
        return i + 1;
    };

    auto clamp_driven_speeds = [&]() {
        if (!opt.fuse_joint_velocity_limits || ws.closure_direct_plan != nullptr ||
            !std::isfinite(opt.velocity_limit_activation_fraction) || m.speed_limited_arts.empty()) {
            return;
        }
        for (int32_t i = 0; i < r.limit_end; ++i) {
            const size_t iu = static_cast<size_t>(i);
            if (r.type[iu] != RowType::Drive) continue;
            const float limit = r.depenetration[iu];
            if (!(limit > 0.0f) || !std::isfinite(limit)) continue;
            const float speed = jv(i);
            if (std::fabs(speed) <= limit) continue;
            const float diagonal = coupling(i, i) + opt.cfm;
            if (diagonal > 0.0f) {
                apply_row(i, (std::clamp(speed, -limit, limit) - speed) / diagonal);
            }
        }
    };

    if (propagation_world) {
        const auto& bodies = ws.propagation_bodies[static_cast<size_t>(world)];
        const bool defer_propagation = is_rod_tree_eligible(m, opt, response);
        const int32_t prop_interval = defer_propagation ? std::max(opt.propagation_interval, 1) : 1;
        std::vector<uint8_t> deferred_body(bodies.size(), 0);
        std::unordered_set<int32_t> deferred_set;
        if (prop_interval > 1) {
            for (size_t idx = 0; idx < bodies.size(); ++idx) {
                const int32_t body = bodies[idx];
                const int32_t art = m.art_of_body(body);
                if (art >= 0 && art_holds_cable(m, art)) {
                    deferred_body[idx] = 1;
                    deferred_set.insert(body);
                }
            }
        }
        std::vector<Vec2f> start_lambda(static_cast<size_t>(m_rows), Vec2f::zero());
        bool need_prop_reset = true;

        for (int32_t iter = 0; iter < iterations; ++iter) {
            int32_t i = 0;
            while (i < m_rows) {
                const size_t iu = static_cast<size_t>(i);
                if (r.is_propagation[iu] != 0 || r.type[iu] == RowType::VelocityLimit) {
                    ++i;
                    continue;
                }
                i = solve_row(i);
            }
            if (pv != nullptr) {
                for (size_t idx = 0; idx < bodies.size(); ++idx) {
                    if (!need_prop_reset && deferred_body[idx] != 0) continue;
                    const int32_t body = bodies[idx];
                    const int32_t art = m.art_of_body(body);
                    if (art < 0) continue;
                    const int32_t base = m.art_dof_start[static_cast<size_t>(art)];
                    const int32_t width = m.art_dof_count[static_cast<size_t>(art)];
                    float* copy = pv + static_cast<size_t>(body) * static_cast<size_t>(block_dofs);
                    for (int32_t k = 0; k < width; ++k) copy[k] = v[base + k];
                }
            }
            for (int32_t row = 0; row < m_rows; ++row) {
                const size_t ru = static_cast<size_t>(row);
                if (r.is_propagation[ru] == 0) continue;
                for (int32_t slot = 0; slot < 2; ++slot) {
                    if (!need_prop_reset &&
                        deferred_set.find(r.slot_body[ru * 2u + static_cast<size_t>(slot)]) != deferred_set.end()) {
                        continue;
                    }
                    start_lambda[ru][slot] = r.lambda[ru];
                }
            }
            propagating = true;
            i = 0;
            while (i < m_rows) {
                if (r.is_propagation[static_cast<size_t>(i)] == 0) {
                    ++i;
                    continue;
                }
                i = solve_row(i);
            }
            propagating = false;
            const bool do_propagate = ((iter + 1) % prop_interval == 0) || (iter + 1 == iterations);
            for (int32_t row = 0; row < m_rows; ++row) {
                const size_t ru = static_cast<size_t>(row);
                if (r.is_propagation[ru] == 0) continue;
                for (int32_t slot = 0; slot < 2; ++slot) {
                    if (!do_propagate &&
                        deferred_set.find(r.slot_body[ru * 2u + static_cast<size_t>(slot)]) != deferred_set.end()) {
                        continue;
                    }
                    const int32_t width = r.block_width[ru * 2u + static_cast<size_t>(slot)];
                    const float delta = r.lambda[ru] - start_lambda[ru][slot];
                    if (width <= 0 || delta == 0.0f) continue;
                    const int32_t start = r.block_start[ru * 2u + static_cast<size_t>(slot)];
                    const float* y_ptr = r.y_slot(row, slot);
                    for (int32_t k = 0; k < width; ++k) v[start + k] += y_ptr[k] * delta;
                }
            }
            need_prop_reset = do_propagate;
            for (int32_t row = 0; row < m_rows; ++row) {
                if (r.type[static_cast<size_t>(row)] == RowType::VelocityLimit) {
                    (void)solve_row(row);
                }
            }
            clamp_driven_speeds();
        }
    } else {
        const bool accelerate =
            supports_nesterov && opt.nesterov_momentum && response == ContactResponse::Immediate;
        std::vector<float> previous;
        std::vector<float> extrapolation;
        if (accelerate) {
            previous.assign(r.lambda.begin(), r.lambda.begin() + m_rows);
            extrapolation.assign(static_cast<size_t>(m_rows), 0.0f);
        }
        int32_t momentum_step = 0;
        const float convergence_eps = std::max(opt.convergence_epsilon, 0.0f);

        for (int32_t iteration = 0; iteration < iterations; ++iteration) {
            sweep_max_dv = 0.0f;
            previous_pair = peak_pair;
            previous_delta = peak_delta;
            peak_pair = -1;
            peak_squared = 0.0f;
            relax_support_friction = relax_support_friction || reversed;
            reversed = false;

            if (accelerate && iteration > 0) {
                float alignment = 0.0f;
                for (int32_t i = 0; i < m_rows; ++i) {
                    const size_t iu = static_cast<size_t>(i);
                    alignment += (r.lambda[iu] - previous[iu] - extrapolation[iu]) * extrapolation[iu];
                }
                momentum_step = (alignment < 0.0f) ? 0 : (momentum_step + 1);
                const float momentum = (momentum_step > 1)
                    ? static_cast<float>(momentum_step - 1) / static_cast<float>(momentum_step + 2)
                    : 0.0f;
                for (int32_t i = 0; i < m_rows; ++i) {
                    const size_t iu = static_cast<size_t>(i);
                    const float impulse = r.lambda[iu];
                    const float next = (r.type[iu] == RowType::VelocityLimit)
                        ? impulse
                        : (impulse + momentum * (impulse - previous[iu]));
                    previous[iu] = impulse;
                    extrapolation[iu] = next - impulse;
                    r.lambda[iu] = next;
                    apply_row(i, extrapolation[iu]);
                }
            }

            int32_t i = 0;
            while (i < m_rows) {
                if (i == r.limit_end && r.closure_end > r.limit_end) {
                    i = r.closure_end;
                    continue;
                }
                i = solve_row(i);
            }
            closure_block_sweep(m, opt, ws, r, world, unbiased, ws.v_out, sweep_max_dv);
            for (int32_t extra = 0; extra < closure_iters_per_iter; ++extra) {
                closure_block_sweep(m, opt, ws, r, world, unbiased, ws.v_out, sweep_max_dv);
            }
            clamp_driven_speeds();
            if (convergence_eps > 0.0f && sweep_max_dv <= convergence_eps) {
                break;
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Pipeline Stage 11: solve_constraints
// ════════════════════════════════════════════════════════════════════════════

namespace stages {

Status solve_constraints(StepContext& ctx, void* /*user_ctx*/) {
    using detail::steady_now_ns;
    const ModelData& m = ctx.model;
    const Options& opt = ctx.options;
    Workspace& ws = ctx.ws;
    RowStorage& rows = ctx.rows;
    const float dt = ctx.dt;
    const size_t nw = static_cast<size_t>(m.world_count);

    uint64_t t_stage = steady_now_ns();
    ws.v_out = ws.v_hat;
    const IterationBudget budget = opt.iteration_budget();

    if (opt.contact_warmstart && opt.friction_model == FrictionModel::Patch) {
        seed_friction_patch_impulses(m, opt, dt, ws, rows);
    }

    // Coupled direct loop-closure solve (position pass).
    std::vector<DirectClosureStepState> direct_states;
    if (opt.closure_direct_solve && ws.closure_direct_plan) {
        direct_states = solve_direct_closures(m, opt, ws, rows, /*unbiased=*/false);
        if (!direct_states.empty()) {
            prepare_closure_factors(m, opt, dt, ws, rows, -1, false);
        }
    }

    if (opt.closure_warmstart) {
        transfer_closure_loads(m, opt, dt, ws, rows, /*storing=*/false);
    }

    // Realize warm-started impulses in live velocity before first PGS sweep.
    for (int32_t w = 0; w < m.world_count; ++w) {
        const WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const float lam = r.lambda[static_cast<size_t>(i)];
            if (lam != 0.0f) {
                apply_row_impulse(r, i, lam, ws.v_out.data(), false);
            }
        }
    }
    uint64_t t_now = steady_now_ns();
    ws.last_timings.warm_start = static_cast<double>(t_now - t_stage) * 1.0e-9;
    t_stage = t_now;

    // Position PGS + optional Pinch Blocks.
    const bool run_pinch = opt.pinch_blocks && budget.position_iterations > 0 &&
                           !opt.contact_compliance &&
                           friction_coupled_mode(opt.friction_model) == 0 &&
                           !m.has_contact_adhesion &&
                           !m.has_contact_torsion;
    for (int32_t w = 0; w < m.world_count; ++w) {
        gs_solve_world(
            m, opt, ctx.response, w,
            budget.position_iterations, budget.closure_extra_iterations,
            /*unbiased=*/false, /*reset_lambda=*/false, dt,
            ws, rows, /*supports_nesterov=*/true);
        if (run_pinch) {
            solve_pinch_blocks_world(m, opt, dt, ws, rows.worlds[static_cast<size_t>(w)], w);
        }
    }

    if (!direct_states.empty()) {
        apply_direct_closure_reaction(m, ws, rows, direct_states);
    }
    t_now = steady_now_ns();
    ws.last_timings.position_pgs = static_cast<double>(t_now - t_stage) * 1.0e-9;
    t_stage = t_now;

    // Snapshot position impulses for next step's drive warm-start & observables.
    if (ws.position_lambda_snapshot.size() < nw) ws.position_lambda_snapshot.resize(nw);
    for (int32_t w = 0; w < m.world_count; ++w) {
        const WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        auto& snap = ws.position_lambda_snapshot[static_cast<size_t>(w)];
        if (snap.size() < static_cast<size_t>(r.count)) {
            snap.resize(static_cast<size_t>(r.count), 0.0f);
        }
        for (int32_t i = 0; i < r.count; ++i) {
            snap[static_cast<size_t>(i)] = r.lambda[static_cast<size_t>(i)];
        }
        for (size_t i = static_cast<size_t>(std::max(r.count, 0)); i < snap.size(); ++i) {
            snap[i] = 0.0f;
        }
    }

    // Persist converged impulses for next frame's warm start and fracture check.
    std::fill(ws.warm_lambda.begin(), ws.warm_lambda.end(), 0.0f);
    for (int32_t w = 0; w < m.world_count; ++w) {
        const WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const int32_t id = r.row_identity[static_cast<size_t>(i)];
            if (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size()) {
                ws.warm_lambda[static_cast<size_t>(id)] = r.lambda[static_cast<size_t>(i)];
            }
        }
    }

    // Closure fracture must see raw position impulses before canonical load transfer.
    evaluate_closure_fracture(m, dt, ws, rows);

    if (opt.closure_warmstart) {
        transfer_closure_loads(m, opt, dt, ws, rows, /*storing=*/true);
    }
    t_now = steady_now_ns();
    ws.last_timings.warm_persistence = static_cast<double>(t_now - t_stage) * 1.0e-9;
    t_stage = t_now;

    // Always capture position-pass velocity in v_snap for Stage 12 integration.
    ws.v_snap = ws.v_out;

    bool may_need_impact_completion = false;
    for (int32_t w = 0; w < m.world_count && !may_need_impact_completion; ++w) {
        const WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        for (int32_t i = 0; i < r.count; ++i) {
            const size_t iu = static_cast<size_t>(i);
            if ((r.contact_flags[iu] & kContactImpact) != 0 ||
                (((r.type[iu] == RowType::Contact && r.compliance_gamma[iu] == 0.0f) ||
                  r.type[iu] == RowType::JointLimit) &&
                 r.phi[iu] > Options::kContactEndGapSlop)) {
                may_need_impact_completion = true;
                break;
            }
        }
    }

    const bool needs_velocity_solve =
        budget.velocity_iterations > 0 ||
        (may_need_impact_completion && opt.impact_model == ImpactModel::AnalyticTargets);

    if (needs_velocity_solve) {
        t_stage = steady_now_ns();
        std::vector<uint8_t> world_impact;
        compute_velocity_pass_rhs(m, opt, dt, ws, rows, world_impact);

        std::vector<uint8_t> velocity_active_worlds(nw, 0);
        for (int32_t w = 0; w < m.world_count; ++w) {
            const size_t wu = static_cast<size_t>(w);
            velocity_active_worlds[wu] =
                (budget.velocity_iterations > 0 || world_impact[wu] != 0) ? 1 : 0;
        }

        std::vector<DirectClosureStepState> vel_direct_states;
        if (opt.closure_direct_solve && ws.closure_direct_plan) {
            vel_direct_states = solve_direct_closures(
                m, opt, ws, rows, /*unbiased=*/true, &direct_states, &velocity_active_worlds);
        }

        const int32_t completion = std::min(
            budget.position_iterations,
            opt.impact_completion_iterations >= 0
                ? opt.impact_completion_iterations
                : budget.position_iterations);

        for (int32_t w = 0; w < m.world_count; ++w) {
            const size_t wu = static_cast<size_t>(w);
            if (budget.velocity_iterations == 0 && world_impact[wu] == 0) continue;
            const int32_t iters = std::max(
                budget.velocity_iterations,
                world_impact[wu] != 0 ? completion : 0);
            gs_solve_world(
                m, opt, ctx.response, w,
                iters, budget.closure_extra_iterations,
                /*unbiased=*/true, /*reset_lambda=*/false, dt,
                ws, rows, /*supports_nesterov=*/true);
        }

        if (!vel_direct_states.empty()) {
            apply_direct_closure_reaction(m, ws, rows, vel_direct_states);
        }

        if (opt.contact_warmstart) {
            for (int32_t w = 0; w < m.world_count; ++w) {
                const WorldRows& r = rows.worlds[static_cast<size_t>(w)];
                for (int32_t i = 0; i < r.count; ++i) {
                    const size_t iu = static_cast<size_t>(i);
                    if (r.type[iu] == RowType::Contact || r.type[iu] == RowType::Friction) {
                        const int32_t id = r.row_identity[iu];
                        if (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size()) {
                            ws.warm_lambda[static_cast<size_t>(id)] = r.lambda[iu];
                        }
                    }
                }
            }
        }
        ws.last_timings.velocity_pgs = static_cast<double>(steady_now_ns() - t_stage) * 1.0e-9;
    }

    if (opt.friction_model == FrictionModel::Patch) {
        finish_friction_patches(m, opt, ws.v_out.data(), dt, ws, rows);
    }

    ws.previous_warm_dt = dt;
    ws.last_obs_dt = dt;
    return Status::Ok;
}

}  // namespace stages

}  // namespace steel_ref
