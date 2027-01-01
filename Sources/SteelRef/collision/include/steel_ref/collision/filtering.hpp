// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/collision/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steel_ref::collision {

struct ShapeIdentity {
    int32_t shape = 0;
    int32_t world = 0;  // >= 0 replica world, or -1 shared static geometry

    bool operator==(const ShapeIdentity& o) const noexcept {
        return shape == o.shape && world == o.world;
    }
};

enum class GroupRuleKind : int32_t {
    Scene = 0,   // AVBD/Scene rule: 0 shared subject to collides_with_shared_geometry
    Newton = 1,  // Newton rule: 0 excluded, >0 meets self + <0, <0 meets all except self & 0
};

struct CollisionFilter {
    GroupRuleKind group_rule = GroupRuleKind::Scene;
    std::vector<int32_t> newton_groups;       // required when group_rule == Newton
    std::vector<PairIndex> excluded_shape_pairs;
};

struct PairKeyU32 {
    uint32_t a = 0;
    uint32_t b = 0;
};

/// Host-side pair filter matching `CollisionPairPolicy` in `CollisionFiltering.swift`.
struct PairPolicy {
    bool newton_groups = false;
    std::vector<int32_t> groups;
    std::vector<uint8_t> shared_geometry;
    std::vector<int32_t> worlds;
    std::vector<PairKeyU32> excluded_body_pairs;
    std::vector<PairKeyU32> excluded_shape_pairs;

    Status build(const CollisionScene& scene, const CollisionFilter& filter, std::string* err = nullptr);

    bool participates(int32_t collider) const noexcept {
        return !newton_groups || groups[static_cast<size_t>(collider)] != 0;
    }

    bool groups_collide(int32_t a, int32_t b) const noexcept;
    bool worlds_meet(int32_t a, int32_t b) const noexcept;
    bool bodies_excluded(int32_t body_a, int32_t body_b) const noexcept;
    bool shapes_excluded(int32_t col_a, int32_t col_b) const noexcept;

    bool pair_allowed(int32_t col_a, int32_t col_b, int32_t body_a, int32_t body_b) const noexcept {
        return groups_collide(col_a, col_b) &&
               worlds_meet(col_a, col_b) &&
               !bodies_excluded(body_a, body_b) &&
               !shapes_excluded(col_a, col_b);
    }
};

struct MappedPairIdentity {
    int32_t shape_a = 0;
    int32_t shape_b = 0;
    int32_t world = 0;
    Vec3f origin = Vec3f::zero();
};

/// Maps producer collider indices to solver shape IDs and per-world origins (`ContactExportLayout`).
struct ExportLayout {
    std::vector<ShapeIdentity> identities;
    std::vector<Vec3f> world_origins;
    bool configured = false;

    static ExportLayout identity_layout(int32_t collider_count);

    Status configure(
        const CollisionScene& scene,
        const std::vector<ShapeIdentity>& shapes,
        const std::vector<Vec3f>& origins,
        std::string* err = nullptr);

    Status map_pair(int32_t a, int32_t b, int32_t pair_idx, MappedPairIdentity& out, std::string* err = nullptr) const;
};

}  // namespace steel_ref::collision
