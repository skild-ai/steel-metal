// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/rows.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <vector>

namespace steel_ref {

/// Prepare mass-split propagation responses `Y_split` and `diag_split` and collect
/// contact-bearing bodies per world when `response == ContactResponse::Propagation`.
/// Exact mirror of `SteelPropagation.swift`.
void prepare_propagation_responses(
    const ModelData& m, ContactResponse response, Workspace& ws, RowStorage& rows);

/// Leaf-first tree factorization `H = L^T D L` (Featherstone RBDA Table 6.3) of
/// articulation `art`'s effective mass matrix reconstructed from its Cholesky factor.
std::vector<double> compute_tree_factor(
    const ModelData& m, const Workspace& ws, int32_t art);

}  // namespace steel_ref
