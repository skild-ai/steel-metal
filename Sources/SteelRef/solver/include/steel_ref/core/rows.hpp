// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/core/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace steel_ref {

// ── Warm-Start Layout Constants (matching SteelWarmLayout) ─────────────────

struct WarmLayout {
    static constexpr int32_t kContactsPerPair = 8;
    static constexpr int32_t kRowsPerContact = 3;
    static constexpr int32_t kPointRowsPerPair = kContactsPerPair * kRowsPerContact;  // 24
    static constexpr int32_t kPatchRowsPerPair = 6;
    static constexpr int32_t kRowsPerPair = kPointRowsPerPair + kPatchRowsPerPair;    // 30

    static constexpr int32_t point_index(int32_t pair, int32_t slot, int32_t row) noexcept {
        return pair * kRowsPerPair + slot * kRowsPerContact + row;
    }
    static constexpr int32_t patch_index(int32_t pair, int32_t row) noexcept {
        return pair * kRowsPerPair + kPointRowsPerPair + row;
    }
};

// ── Two-Block Sparse Constraint Rows (per world) ───────────────────────────

/// Int32-backed storage for RowType enabling strict-aliasing-clean zero-copy int32_t*
/// exposure to the C/Swift internal row view while keeping typed RowType access in C++.
struct RowTypeBuffer {
    std::vector<int32_t> raw;

    struct Ref {
        int32_t& slot;

        operator RowType() const noexcept { return static_cast<RowType>(slot); }
        Ref& operator=(RowType v) noexcept {
            slot = static_cast<int32_t>(v);
            return *this;
        }
        Ref& operator=(const Ref& other) noexcept {
            slot = other.slot;
            return *this;
        }
        friend bool operator==(const Ref& a, RowType b) noexcept {
            return a.slot == static_cast<int32_t>(b);
        }
        friend bool operator==(RowType a, const Ref& b) noexcept {
            return static_cast<int32_t>(a) == b.slot;
        }
        friend bool operator!=(const Ref& a, RowType b) noexcept {
            return a.slot != static_cast<int32_t>(b);
        }
        friend bool operator!=(RowType a, const Ref& b) noexcept {
            return static_cast<int32_t>(a) != b.slot;
        }
        friend bool operator==(const Ref& a, const Ref& b) noexcept {
            return a.slot == b.slot;
        }
        friend bool operator!=(const Ref& a, const Ref& b) noexcept {
            return a.slot != b.slot;
        }
        template <typename OStream>
        friend OStream& operator<<(OStream& os, const Ref& r) {
            os << r.slot;
            return os;
        }
    };

    void assign(size_t n, RowType v) { raw.assign(n, static_cast<int32_t>(v)); }
    size_t size() const noexcept { return raw.size(); }
    bool empty() const noexcept { return raw.empty(); }
    Ref operator[](size_t i) noexcept { return Ref{raw[i]}; }
    RowType operator[](size_t i) const noexcept { return static_cast<RowType>(raw[i]); }
    int32_t* data() noexcept { return raw.data(); }
    const int32_t* data() const noexcept { return raw.data(); }
};

struct WorldRows {
    int32_t max_rows = 0;
    int32_t stride = 0;  // 2 * block_dofs
    int32_t block_dofs = 0;

    int32_t count = 0;
    int32_t limit_end = 0;    // [0, limit_end): mimics, limits, drives, joint friction
    int32_t closure_end = 0;  // [limit_end, closure_end): closures
    int32_t contact_end = 0;  // [closure_end, contact_end): contacts, friction, rolling, spin, torsion
    // [contact_end, count): velocity limits

    // Flat two-block sparse storage
    std::vector<int32_t> block_start;      // [max_rows * 2]
    std::vector<int32_t> block_width;      // [max_rows * 2]
    std::vector<int32_t> slot_body;        // [max_rows * 2] (-1 none, -3 merged same-art)
    std::vector<float> J;                  // [max_rows * stride]
    std::vector<float> Y;                  // [max_rows * stride]
    std::vector<float> Y_split;            // [max_rows * stride]
    std::vector<float> diag;               // [max_rows]
    std::vector<float> diag_split;         // [max_rows]
    std::vector<float> rhs;                // [max_rows]
    std::vector<float> rhs_unbiased;       // [max_rows]
    std::vector<float> lambda;             // [max_rows]
    RowTypeBuffer type;                    // [max_rows] (int32_t-backed RowType)
    std::vector<int32_t> parent;           // [max_rows]
    std::vector<float> mu;                 // [max_rows]
    std::vector<float> phi;                // [max_rows]
    std::vector<float> restitution;        // [max_rows]
    std::vector<float> depenetration;      // [max_rows]
    std::vector<float> target_velocity;    // [max_rows]
    std::vector<uint8_t> contact_flags;    // [max_rows]
    std::vector<uint8_t> is_propagation;   // [max_rows]
    std::vector<int32_t> friction_load;    // [max_rows * 2]: (regionStart, regionEnd) or (0,0)
    std::vector<int32_t> row_identity;     // [max_rows]: flat index into warm_lambda, or -1

    // Full-feature extensions: adhesion, articulated torsion, compliance, coupled cones, observables
    std::vector<float> adhesion_pull;      // [max_rows]: pull = adhesion * dt
    std::vector<float> compliance_gamma;   // [max_rows]: per-contact compliance inverse mass
    std::vector<float> compliance_bias;    // [max_rows]: per-contact compliance RHS
    std::vector<float> torsion_radius;     // [max_rows]: patch radius for RowType::Torsion
    std::vector<int32_t> torsion_start;    // [max_rows]: member normal row range start
    std::vector<int32_t> torsion_end;      // [max_rows]: member normal row range end
    std::vector<Vec3f> cone_g0;            // [max_rows]: (g_nn, g_nt0, g_nt1)
    std::vector<Vec3f> cone_g1;            // [max_rows]: (g_t0t0, g_t0t1, g_t1t1)

    // Observation metadata per contact/friction row (used for contactForces & bodyParentForces)
    std::vector<int32_t> obs_body_a;       // [max_rows]
    std::vector<int32_t> obs_body_b;       // [max_rows]
    std::vector<int32_t> obs_shape_a;      // [max_rows]
    std::vector<int32_t> obs_shape_b;      // [max_rows]
    std::vector<uint32_t> obs_feature;     // [max_rows]
    std::vector<Vec3f> obs_point_a;        // [max_rows]
    std::vector<Vec3f> obs_point_b;        // [max_rows]
    std::vector<Vec3f> obs_dir;            // [max_rows]: world impulse direction on body A

    void allocate(int32_t max_r, int32_t blk_dofs) {
        max_rows = std::max(max_r, 1);
        block_dofs = std::max(blk_dofs, 6);
        stride = 2 * block_dofs;
        const size_t mr = static_cast<size_t>(max_rows);
        const size_t ms = mr * static_cast<size_t>(stride);
        block_start.assign(mr * 2, -1);
        block_width.assign(mr * 2, 0);
        slot_body.assign(mr * 2, -1);
        J.assign(ms, 0.0f);
        Y.assign(ms, 0.0f);
        Y_split.assign(ms, 0.0f);
        diag.assign(mr, 0.0f);
        diag_split.assign(mr, 0.0f);
        rhs.assign(mr, 0.0f);
        rhs_unbiased.assign(mr, 0.0f);
        lambda.assign(mr, 0.0f);
        type.assign(mr, RowType::Contact);
        parent.assign(mr, -1);
        mu.assign(mr, 0.0f);
        phi.assign(mr, 0.0f);
        restitution.assign(mr, 0.0f);
        depenetration.assign(mr, 0.0f);
        target_velocity.assign(mr, 0.0f);
        contact_flags.assign(mr, 0);
        is_propagation.assign(mr, 0);
        friction_load.assign(mr * 2, 0);
        row_identity.assign(mr, -1);

        adhesion_pull.assign(mr, 0.0f);
        compliance_gamma.assign(mr, 0.0f);
        compliance_bias.assign(mr, 0.0f);
        torsion_radius.assign(mr, 0.0f);
        torsion_start.assign(mr, 0);
        torsion_end.assign(mr, 0);
        cone_g0.assign(mr, Vec3f::zero());
        cone_g1.assign(mr, Vec3f::zero());

        obs_body_a.assign(mr, -1);
        obs_body_b.assign(mr, -1);
        obs_shape_a.assign(mr, -1);
        obs_shape_b.assign(mr, -1);
        obs_feature.assign(mr, 0);
        obs_point_a.assign(mr, Vec3f::zero());
        obs_point_b.assign(mr, Vec3f::zero());
        obs_dir.assign(mr, Vec3f::zero());
        clear();
    }

    void clear() noexcept {
        count = 0;
        limit_end = 0;
        closure_end = 0;
        contact_end = 0;
    }

    /// Initialize metadata for newly allocated row `i` before filling J/fields.
    void init_row(int32_t i, RowType row_type) noexcept {
        const size_t idx = static_cast<size_t>(i);
        block_start[idx * 2 + 0] = -1;
        block_start[idx * 2 + 1] = -1;
        block_width[idx * 2 + 0] = 0;
        block_width[idx * 2 + 1] = 0;
        slot_body[idx * 2 + 0] = -1;
        slot_body[idx * 2 + 1] = -1;
        diag[idx] = 0.0f;
        diag_split[idx] = 0.0f;
        rhs[idx] = 0.0f;
        rhs_unbiased[idx] = 0.0f;
        lambda[idx] = 0.0f;
        type[idx] = row_type;
        parent[idx] = -1;
        mu[idx] = 0.0f;
        phi[idx] = 0.0f;
        restitution[idx] = 0.0f;
        depenetration[idx] = 0.0f;
        target_velocity[idx] = 0.0f;
        contact_flags[idx] = 0;
        is_propagation[idx] = 0;
        friction_load[idx * 2 + 0] = 0;
        friction_load[idx * 2 + 1] = 0;
        row_identity[idx] = -1;
        adhesion_pull[idx] = 0.0f;
        compliance_gamma[idx] = 0.0f;
        compliance_bias[idx] = 0.0f;
        torsion_radius[idx] = 0.0f;
        torsion_start[idx] = 0;
        torsion_end[idx] = 0;
        cone_g0[idx] = Vec3f::zero();
        cone_g1[idx] = Vec3f::zero();
        obs_body_a[idx] = -1;
        obs_body_b[idx] = -1;
        obs_shape_a[idx] = -1;
        obs_shape_b[idx] = -1;
        obs_feature[idx] = 0;
        obs_point_a[idx] = Vec3f::zero();
        obs_point_b[idx] = Vec3f::zero();
        obs_dir[idx] = Vec3f::zero();
    }

    float* j_slot(int32_t row, int32_t slot) noexcept {
        return J.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
    const float* j_slot(int32_t row, int32_t slot) const noexcept {
        return J.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
    float* y_slot(int32_t row, int32_t slot) noexcept {
        return Y.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
    const float* y_slot(int32_t row, int32_t slot) const noexcept {
        return Y.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
    float* y_split_slot(int32_t row, int32_t slot) noexcept {
        return Y_split.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
    const float* y_split_slot(int32_t row, int32_t slot) const noexcept {
        return Y_split.data() + static_cast<size_t>(row) * static_cast<size_t>(stride) +
               static_cast<size_t>(slot) * static_cast<size_t>(block_dofs);
    }
};

struct RowStorage {
    int32_t block_dofs = 6;
    int32_t row_stride = 12;
    std::vector<WorldRows> worlds;

    void allocate(int32_t world_count, int32_t max_rows_per_world, int32_t blk_dofs) {
        block_dofs = std::max(blk_dofs, 6);
        row_stride = 2 * block_dofs;
        worlds.resize(static_cast<size_t>(world_count));
        for (auto& w : worlds) w.allocate(max_rows_per_world, block_dofs);
    }
};

}  // namespace steel_ref
