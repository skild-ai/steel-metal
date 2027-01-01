// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

/// Append all active loop-closure rows (point, weld, hinge, rotor, cable, grasp slots)
/// for `world` into `r`, accumulating raw row demand into `demanded`.
void append_closure_rows(
    const ModelData& m, const Options& opt, float dt, const float* q,
    Workspace& ws, WorldRows& r, int32_t world, int32_t& demanded);

/// Stage 1 closure row robustness: optional eigenbasis rotation, unit normalization,
/// and finite normalized `phi` clamp `[-0.5, 0.5]`.
void finalize_closure_row_group(
    const Options& opt, Workspace& ws, WorldRows& r,
    int32_t c, int32_t start, int32_t count, bool is_rotor, bool is_cable);

/// Factor local Schur complements (rank-aware in-place Cholesky) for unfactored closure
/// blocks in `world` (or all worlds when `world < 0`).
void prepare_closure_factors(
    const ModelData& m, const Options& opt, float dt, Workspace& ws, RowStorage& rows,
    int32_t world, bool seed_warm);

/// Coupled 3x3 / 5x5 / 6x6 Schur block sweep over unfactored closure blocks in `world`.
void closure_block_sweep(
    const ModelData& m, const Options& opt, Workspace& ws, WorldRows& r,
    int32_t world, bool unbiased, std::vector<float>& v, float& sweep_max_dv);

/// Evaluate force/torque fracture thresholds against persisted position impulses and
/// mark fractured closures as broken for subsequent steps.
void evaluate_closure_fracture(
    const ModelData& m, float dt, Workspace& ws, RowStorage& rows);

/// Retain or project canonical closure loads `E^T diag(scale) lambda / dt` across steps
/// when `opt.closure_warmstart` is enabled.
void transfer_closure_loads(
    const ModelData& m, const Options& opt, float dt, Workspace& ws,
    RowStorage& rows, bool storing);

}  // namespace steel_ref
