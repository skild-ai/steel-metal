// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/stream_types.hpp"
#include "steel_ref/core/types.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace steel_ref {

// Single canonical cross-module contact stream types from `SteelRefBase`
// (exact 64-byte record / 8-byte material, standard 4-byte C/C++ alignment — zero UB).
using ExternalContactRecord = ContactRecord;
using ExternalContactMaterial = ContactMaterial;
using ExternalContactStreamView = ContactStreamView;

struct ExternalPairKey {
    int32_t world = 0;
    int32_t shape_a = 0;
    int32_t shape_b = 0;
    int32_t page = 0;

    bool operator==(const ExternalPairKey& o) const noexcept {
        return world == o.world && shape_a == o.shape_a && shape_b == o.shape_b && page == o.page;
    }
};

struct ExternalPairKeyHash {
    size_t operator()(const ExternalPairKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.world));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.shape_a);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.shape_b);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.page);
        return static_cast<size_t>(h);
    }
};

struct ExternalContactRun {
    ExternalPairKey key;
    int32_t start = 0;
    int32_t end = 0;
};

/// Normalized contact witness passed from collision/external import into row assembly.
struct ContactPoint {
    int32_t world = 0;
    int32_t body_a = -1;
    int32_t body_b = -1;     // -1 = ground, < -1 = static shape (-2 - idx)
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    uint32_t feature = 0;
    Vec3f point_a = Vec3f::zero();
    Vec3f point_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();  // unit normal A -> B (Steel row builder uses -normal on A, +normal on B)
    double grouping_gap = 0.0;
    float mu = 0.8f;
    float static_mu = 0.8f;
    float restitution = 0.0f;
    float adhesion = 0.0f;
    float adhesive_gap = 0.0f;
    float torsion_radius = 0.0f;
    Vec2f angular_friction = Vec2f::zero();  // (torsional, rolling)
    float compliance_ke = 0.0f;
    float compliance_kd = 0.0f;
    int32_t identity = -1;     // flat warm-start index for normal row
    uint32_t reduction_group_a = 0;
    uint32_t reduction_group_b = 0;
    SurfaceRotation motion_a{};
    SurfaceRotation motion_b{};
    bool external = false;
};

// ── Persistent Friction Patch History ──────────────────────────────────────

struct FrictionPairKey {
    int32_t world = 0;
    int32_t body_a = -1;
    int32_t body_b = -1;
    int32_t static_shape = -1;  // >=0 when static side has a distinct shape ID

    bool operator==(const FrictionPairKey& o) const noexcept {
        return world == o.world && body_a == o.body_a && body_b == o.body_b &&
               static_shape == o.static_shape;
    }
};

struct FrictionPairKeyHash {
    size_t operator()(const FrictionPairKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.world));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.body_a);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.body_b);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(k.static_shape);
        return static_cast<size_t>(h);
    }
};

struct FrictionAnchorRecord {
    Vec3f anchor_a = Vec3f::zero();
    Vec3f anchor_b = Vec3f::zero();
    Vec3f surface_a = Vec3f::zero();
    Vec3f surface_b = Vec3f::zero();
    Vec3f normal = Vec3f::zero();
    Vec3f displacement = Vec3f::zero();
    Vec3f tangent_impulse = Vec3f::zero();
    bool matched = false;
    int32_t support_row_start = 0;
    int32_t support_row_end = 0;
    float mu = 0.0f;
    Vec2f material = Vec2f::zero();
    int32_t shape_a = -1;
    int32_t shape_b = -1;
    bool flipped = false;
    int32_t owner = -1;
    bool valid = false;
    int32_t row = -1;
    int32_t anchor_index = 0;  // 0 or 1 within region
    int32_t region_id = -1;
};

struct FrictionPatchHistory {
    std::vector<FrictionAnchorRecord> records;
    Transformf pose_a = Transformf::identity();
    Transformf pose_b = Transformf::identity();
    int32_t step = -2147483647;
    float radius = 1.0f;
};

}  // namespace steel_ref
