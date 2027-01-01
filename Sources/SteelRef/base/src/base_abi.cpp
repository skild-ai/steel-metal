// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref_base.h"
#include "steel_ref/abi/registry.hpp"
#include "steel_ref/abi/stream_types.hpp"

#include <cstddef>
#include <cstring>

// ── Enforced Cross-Module Contact Stream ABI Layout & Alignment ────────────

static_assert(sizeof(steel_ref_contact_record) == 64, "steel_ref_contact_record must be 64 bytes");
static_assert(alignof(steel_ref_contact_record) == 4, "steel_ref_contact_record alignment must be 4 bytes");
static_assert(offsetof(steel_ref_contact_record, shape_a) == 0, "shape_a offset");
static_assert(offsetof(steel_ref_contact_record, shape_b) == 4, "shape_b offset");
static_assert(offsetof(steel_ref_contact_record, world_index) == 8, "world_index offset");
static_assert(offsetof(steel_ref_contact_record, feature) == 12, "feature offset");
static_assert(offsetof(steel_ref_contact_record, point_a) == 16, "point_a offset");
static_assert(offsetof(steel_ref_contact_record, thickness_a) == 28, "thickness_a offset");
static_assert(offsetof(steel_ref_contact_record, point_b) == 32, "point_b offset");
static_assert(offsetof(steel_ref_contact_record, thickness_b) == 44, "thickness_b offset");
static_assert(offsetof(steel_ref_contact_record, normal) == 48, "normal offset");
static_assert(offsetof(steel_ref_contact_record, friction) == 60, "friction offset");

static_assert(sizeof(steel_ref_contact_material) == 8, "steel_ref_contact_material must be 8 bytes");
static_assert(alignof(steel_ref_contact_material) == 4, "steel_ref_contact_material alignment must be 4 bytes");
static_assert(offsetof(steel_ref_contact_material, restitution) == 0, "restitution offset");
static_assert(offsetof(steel_ref_contact_material, static_friction) == 4, "static_friction offset");

extern "C" {

void steel_ref_error_clear(steel_ref_error* err) {
    if (err == nullptr) return;
    err->code = STEEL_REF_OK;
    err->message[0] = '\0';
}

steel_ref_registry* steel_ref_registry_create(void) {
    return new steel_ref_registry();
}

void steel_ref_registry_destroy(steel_ref_registry* reg) {
    delete reg;
}

}  // extern "C"
