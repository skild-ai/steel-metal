// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/core/contacts.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref {

/// Deterministic internal body-pair enumeration matching `steelInternalPairs`.
void build_internal_pairs(
    const ModelData& m, ContactStorageMode storage,
    std::vector<int32_t>& out_a,
    std::vector<int32_t>& out_b,
    std::vector<int32_t>& out_world_start
);

/// Transactionally validates an external `ContactStreamView` without mutating solver
/// history and partitions it into 8-contact pair pages matching `validatedExternalContactRuns`.
Status validate_external_contact_runs(
    const ModelData& m, const Capacity& cap, const Workspace& ws,
    const ContactStreamView& stream,
    std::vector<ExternalContactRun>& out_runs,
    std::string* err_msg = nullptr,
    bool checked = true,
    std::vector<uint8_t>* pair_overflow_worlds = nullptr
);

/// Solver-side wrapper around `steel_ref::collision::primitive`'s primitive/ground narrowphase
/// (`collide_primitive_ground` and `collide_primitive_pair`), attaching solver warm-start
/// identities, persistent `FeatureSlots`, materials, and speculative/gap-gate filtering.
std::vector<ContactPoint> collide_builtin(
    const ModelData& m, const Options& opt, float dt, Workspace& ws
);

/// Commits persistent pair identities (O(1) cold-slot recycling) and feature slots,
/// reconstructs world surface witnesses and double-precision grouping gaps, and attaches
/// material/motion/adhesion/torsion/reduction metadata.
std::vector<ContactPoint> import_external_contacts(
    const ModelData& m, const Options& opt,
    const ContactStreamView& stream,
    const std::vector<ExternalContactRun>& runs,
    Workspace& ws
);

/// Applies the configured contact reduction policy via `steel_ref::reduce_contact_indices`:
/// - `ContactReductionPolicy::AllWitnesses`: no-op
/// - `ContactReductionPolicy::SupportPolygon`: 4-cluster x 4-corner hull reduction (compound pairs)
/// - `ContactReductionPolicy::SpatialExtremes`: 20-icosahedral-bin x 63x63 cell x 13-slot reduction
void reduce_contacts(
    const ModelData& m, const Options& opt,
    std::vector<ContactPoint>& contacts
);

/// Overload supplying `Workspace` so `SpatialExtremes` centers each body pair's 63x63 cell grid
/// on the reference body's world position (matching `Solver.metal` bit-for-bit).
void reduce_contacts(
    const ModelData& m, const Options& opt,
    std::vector<ContactPoint>& contacts,
    const Workspace* ws
);

namespace stages {

/// Pipeline Stage 7: ingests external contact streams or invokes built-in primitive collision
/// via `steel_ref::collision::primitive`, applies gap gates / speculative culling, and reduces
/// contacts into `ctx.ws.step_contacts`.
Status collide_and_reduce(StepContext& ctx, void* = nullptr);

}  // namespace stages

}  // namespace steel_ref
