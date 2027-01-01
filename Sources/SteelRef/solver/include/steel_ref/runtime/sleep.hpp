// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

// Island sleep flags matching `SleepPolicy.metal`.
constexpr uint32_t kSleepSupported = 1u;
constexpr uint32_t kSleepVetoed = 2u;
constexpr uint32_t kSleepPending = 4u;
constexpr uint32_t kSleepPreviouslyAwake = 8u;

/// Static per-articulation sleep eligibility and root-support classification
/// matching `SteelModel.sleepNodes`.
struct SleepNodeInfo {
    bool eligible = false;
    /// Bit 0: non-free root joint
    /// Bit 1: fixed boundary (kinematic articulation or zero DOFs)
    /// Bit 2: fixed root joint
    uint32_t support_flags = 0;
};

/// Classify every articulation in `m` for island sleeping.
std::vector<SleepNodeInfo> compute_sleep_nodes(const ModelData& m);

/// Wake the articulations owning `bodies` and every sleeping articulation sharing
/// their sleep islands, holding them awake for at least `hold_steps` steps.
void wake_bodies(
    const ModelData& m, Workspace& ws,
    const int32_t* bodies, int32_t count,
    uint32_t hold_steps = 8
);

/// Wake every articulation in worlds selected by `world_mask` (`nullptr` wakes all worlds),
/// holding them awake for at least `hold_steps` steps.
void wake_worlds(
    const ModelData& m, Workspace& ws,
    const uint8_t* world_mask,
    uint32_t hold_steps = 8
);

/// Per-world union-find island sleeping update matching `SleepPolicy.metal` and
/// `Solver.metal::steel_update_sleep` (contact/closure island coupling, physical
/// support check, linear/angular speed & RMS material-displacement quiet test,
/// quiet aging in time or steps, and island-wide sleep/wake transitions).
void update_sleep_islands(
    const ModelData& m, const Options& opt,
    const StateView& state, float dt,
    Workspace& ws, const RowStorage& rows
);

}  // namespace steel_ref
