// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/collision/analytic.hpp"
#include "steel_ref/collision/broadphase.hpp"
#include "steel_ref/collision/convex.hpp"
#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/hooks.hpp"
#include "steel_ref/collision/mesh_sdf.hpp"
#include "steel_ref/collision/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace steel_ref::collision {

/// Standalone CPU reference producer of the backend-neutral rigid contact stream
/// (`BodyPoseRecord[] -> ContactStream`), mirroring `RigidContactCPUProducer.swift`
/// with pluggable broadphase / narrowphase / reduction specialization hooks and
/// differential verification against the unspecialized general pipeline.
class CollisionProducer {
public:
    static Status create(
        CollisionScene scene,
        CollisionFilter filter,
        std::unique_ptr<CollisionProducer>& out,
        CollisionHooks* hooks = nullptr,
        std::string* err = nullptr);

    static Status create(
        CollisionScene scene,
        CollisionFilter filter,
        std::unique_ptr<CollisionProducer>& out,
        Registry* reg,
        std::string* err = nullptr);

    static Status create(
        CollisionScene scene,
        CollisionFilter filter,
        std::unique_ptr<CollisionProducer>& out,
        std::nullptr_t,
        std::string* err = nullptr) {
        return create(std::move(scene), std::move(filter), out, static_cast<CollisionHooks*>(nullptr), err);
    }

    /// Map producer colliders to replica-local solver shapes and world origins
    /// (`RigidContactCPUProducer.configureRigidContactExport`).
    Status configure_export(
        const std::vector<ShapeIdentity>& shapes,
        const std::vector<Vec3f>& world_origins,
        std::string* err = nullptr);

    /// Rebuild contacts at the supplied body poses.
    /// Pass NaN for `margin_override` or `prediction_horizon_override` to use scene defaults.
    Status detect(
        const BodyPoseRecord* poses,
        int32_t pose_count,
        int32_t capacity,
        float margin_override,
        float prediction_horizon_override,
        ContactStream& out,
        std::string* err = nullptr);

    /// Produce contacts and bound the next refresh timestep using pair clearance
    /// and relative surface motion (`RigidContactCPUProducer.detect(..., maximumTimeStep:)`).
    Status detect_adaptive(
        const BodyPoseRecord* poses,
        int32_t pose_count,
        int32_t capacity,
        float max_time_step,
        float margin_override,
        ContactStream& out,
        float& out_time_step,
        std::string* err = nullptr);

    /// Estimate initial contact manifold point density at authored poses without running narrowphase.
    int32_t initial_manifold_point_estimate() const;

    /// Per-world contact demand from the last `detect`, before any capacity clipping.
    const std::vector<int32_t>& last_world_contact_demand() const noexcept {
        return last_world_contact_demand_;
    }

    /// Attach or detach a collision specialization / verification hook table (non-owning).
    void set_hooks(CollisionHooks* hooks) noexcept {
        hooks_ = hooks;
        registry_ = nullptr;
    }

    /// Attach or detach a shared `steel_ref::Registry` (non-owning); resolves `find_collision_hooks_mut(reg)`.
    void set_registry(Registry* reg) noexcept {
        registry_ = reg;
        hooks_ = find_collision_hooks_mut(reg);
    }

    const CollisionScene& scene() const noexcept { return scene_; }
    const PairPolicy& policy() const noexcept { return policy_; }
    const ExportLayout& layout() const noexcept { return layout_; }

private:
    struct BodyVelocity {
        Vec3f linear = Vec3f::zero();
        Vec3f angular = Vec3f::zero();
    };

    struct ExportedContact {
        ContactRecord record = make_contact_record();
        ContactMaterial material = make_contact_material();
    };

    CollisionProducer() = default;

    CollisionHooks* active_hooks() const noexcept {
        return registry_ != nullptr ? find_collision_hooks_mut(registry_) : hooks_;
    }

    CollisionProxy make_owner_proxy(int32_t body) const noexcept;
    Vec3f witness_world(const Vec3f& stored, const ColliderDesc& col) const noexcept;
    Vec3f witness_storage(const Vec3f& world, int32_t owner, const Vec3f& origin) const noexcept;

    static Status run_default_narrowphase(
        const NarrowphasePairContext& ctx,
        NarrowphasePairOutput& out,
        std::string* err);

    Status verify_broadphase(
        CollisionHooks& hooks,
        const BroadphaseContext& ctx,
        const std::vector<CandidatePair>& actual_pairs,
        std::string* err) const;

    Status verify_narrowphase(
        CollisionHooks& hooks,
        const CollisionHooks::HookEntry& hook,
        const NarrowphasePairContext& ctx,
        const NarrowphasePairOutput& actual_out,
        std::string* err) const;

    CollisionScene scene_{};
    PairPolicy policy_{};
    ExportLayout layout_{};
    CollisionHooks* hooks_ = nullptr;
    Registry* registry_ = nullptr;

    float largest_surface_margin_ = 0.0f;
    float largest_authored_gap_ = 0.0f;

    std::vector<Transformf> body_poses_;
    std::vector<BodyVelocity> body_velocities_;
    std::vector<int32_t> dynamic_bodies_;
    std::vector<uint32_t> pose_seen_generation_;
    uint32_t pose_generation_ = 0;

    std::vector<int32_t> active_collider_indices_;
    std::vector<WorldAABB> aabbs_;
    std::vector<CandidatePair> candidate_pairs_;
    std::vector<ExportedContact> exported_;
    std::vector<int32_t> last_world_contact_demand_;
};

}  // namespace steel_ref::collision
