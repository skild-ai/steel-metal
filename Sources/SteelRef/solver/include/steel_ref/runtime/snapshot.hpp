// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace steel_ref {

/// Snapshot of one persistent external contact pair slot owned by a world.
struct ExternalPairSnapshotEntry {
    ExternalPairKey key{};
    FeatureSlots feature_slots{};
    std::array<float, WarmLayout::kRowsPerPair> warm_lambda{};
    std::array<Vec3f, WarmLayout::kContactsPerPair> warm_normals{};
};

/// Complete bitwise-replayable per-world state snapshot (state + all carried solver history).
/// Supports capturing any subset of worlds and restoring 1-to-N (broadcast) or N-to-N.
struct WorldSnapshot {
    std::vector<int32_t> world_ids;
    int32_t step_counter = 0;
    double time = 0.0;
    float previous_warm_dt = -1.0f;
    float mass_factor_dt = -1.0f;

    // Generalized coordinates & velocities (indexed by snapshot row 0..world_ids.size()-1)
    std::vector<std::vector<float>> q;
    std::vector<std::vector<float>> qd;

    // Warm-start impulses & contact normals (native pairs followed by closures per world)
    std::vector<std::vector<float>> warm_lambda;
    std::vector<std::vector<Vec3f>> warm_contact_normals;

    // Row & position impulses + mass matrices H and Cholesky factors L per world
    std::vector<std::vector<float>> position_lambda_snapshot;
    std::vector<std::vector<float>> row_lambda;
    std::vector<std::vector<float>> H;
    std::vector<std::vector<float>> L;

    // Loop-closure fracture & eigenbasis scales per world
    std::vector<std::vector<uint8_t>> closure_broken;
    std::vector<std::vector<float>> closure_row_scale;

    // Dahl hysteresis state (tree joints & cable closures) per world
    std::vector<std::vector<Vec3f>> dahl_joint_strain;
    std::vector<std::vector<Vec3f>> dahl_joint_stress;
    std::vector<std::vector<uint8_t>> dahl_joint_init;
    std::vector<std::vector<Vec3f>> dahl_closure_strain;
    std::vector<std::vector<Vec3f>> dahl_closure_stress;
    std::vector<std::vector<uint8_t>> dahl_closure_init;

    // Carried body twists for inextensible 3-DOF cable articulations per world
    std::vector<std::vector<SpatialVecf>> carried_body_twist;
    std::vector<std::vector<uint8_t>> carried_valid;
    std::vector<std::vector<float>> carried_expected_q;
    std::vector<std::vector<float>> carried_expected_qd;

    // Persistent friction patch history per world (with body indices & step stamps)
    std::vector<std::vector<std::pair<FrictionPairKey, FrictionPatchHistory>>> friction_patch_history;

    // Native contact feature slots per world
    std::vector<std::vector<FeatureSlots>> native_feature_slots;

    // External contact pair identities, feature slots, and warm-start impulses per world
    std::vector<std::vector<ExternalPairSnapshotEntry>> external_pair_entries;
    int32_t external_pair_next_evict = 0;

    // Sleep state per world (island_root stored relative to world_art_start[w])
    std::vector<std::vector<SleepArticulationState>> sleep_state;

    // Published body_parent_f wrenches per world
    std::vector<std::vector<SpatialForce>> body_parent_forces;

    // Per-world overflow & pending mass-matrix refresh flags
    std::vector<uint8_t> constraint_overflow;
    std::vector<uint8_t> pending_mass_world;

    // Bitwise model compatibility keys at capture time (mass properties & link frames)
    std::vector<std::vector<uint32_t>> model_mass_keys;
    std::vector<std::vector<uint32_t>> model_frame_keys;
};

/// Canonical, backend-independent dense view of one world's completed solver rows
/// and solved velocities, matching `SteelDebugSnapshot`.
struct DebugSnapshot {
    int32_t row_count = 0;
    int32_t dof_count = 0;
    std::vector<int32_t> row_types;
    std::vector<int32_t> row_block_starts;    // flat [row_count * 2]
    std::vector<int32_t> row_block_widths;    // flat [row_count * 2]
    std::vector<float> jacobian;              // row-major [row_count * dof_count]
    std::vector<float> response;              // row-major [row_count * dof_count]
    std::vector<float> diagonal;              // [row_count]
    std::vector<float> position_rhs;          // [row_count]
    std::vector<float> velocity_rhs;          // [row_count]
    std::vector<float> position_impulses;     // [row_count]
    std::vector<float> constraint_velocities; // [dof_count]
    std::vector<float> final_velocities;      // [dof_count]
};

}  // namespace steel_ref
