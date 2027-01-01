// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/collision/filtering.hpp"
#include "steel_ref/collision/types.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace steel_ref::collision {

struct CandidatePair {
    int32_t proxy_a = 0;  // index into producer's active proxies (shape_a < shape_b)
    int32_t proxy_b = 0;
};

struct WorldAABB {
    Vec3f min = Vec3f::zero();
    Vec3f max = Vec3f::zero();
};

struct BroadphaseContext {
    const CollisionScene& scene;
    const PairPolicy& policy;
    const int32_t* active_collider_indices;
    int32_t active_count;
    const WorldAABB* aabbs;
    float broad_margin;
};

/// Custom broadphase hook (e.g. swap 1D SAP for spatial hash, BVH, or GPU broadphase).
using BroadphaseFn = void (*)(const BroadphaseContext& ctx, std::vector<CandidatePair>& out_pairs, void* user_ctx);

struct NarrowphasePairContext {
    const CollisionScene& scene;
    int32_t collider_a;
    int32_t collider_b;
    const CollisionProxy& body_a;
    const CollisionProxy& body_b;
    float margin;
    float surface_margins;
};

struct NarrowphasePairOutput {
    std::vector<RawContactPoint> contacts;
    Vec3f basis_n = Vec3f::zero();  // B -> A when contacts have !has_normal_ab
    Vec3f basis_t1 = Vec3f::zero();
    Vec3f basis_t2 = Vec3f::zero();
};

/// Custom narrowphase hook for a specific ShapeKind x ShapeKind or specific collider pair.
using NarrowphasePairFn = Status (*)(const NarrowphasePairContext& ctx, NarrowphasePairOutput& out, void* user_ctx);

/// Custom post-export contact reduction hook.
using ReductionHookFn = void (*)(ContactStream& stream, void* user_ctx);

struct CollisionVerificationReport {
    std::string hook_name;
    int32_t collider_a = -1;
    int32_t collider_b = -1;
    bool passed = true;
    int32_t expected_count = 0;
    int32_t actual_count = 0;
    double max_point_err = 0.0;
    double max_normal_err = 0.0;
    std::string message;
};

struct CollisionVerifierConfig {
    bool enabled = false;
    double point_tol = 1e-4;
    double normal_tol = 1e-4;
    bool abort_on_failure = false;
    std::vector<CollisionVerificationReport>* reports = nullptr;
};

/// Specialization hook table for the collision layer.
/// Allows injecting specialized broadphase, per-shape-kind narrowphase kernels,
/// per-collider-pair kernels, or custom contact reducers without changing any cross-module ABI.
class CollisionHooks {
public:
    BroadphaseFn broadphase_fn = nullptr;
    void* broadphase_ctx = nullptr;

    ReductionHookFn reduction_fn = nullptr;
    void* reduction_ctx = nullptr;

    CollisionVerifierConfig verifier{};
    mutable std::mutex verifier_mutex;

    struct HookEntry {
        NarrowphasePairFn fn = nullptr;
        void* ctx = nullptr;
        std::string name;
    };

    void register_broadphase(BroadphaseFn fn, void* ctx = nullptr) noexcept {
        broadphase_fn = fn;
        broadphase_ctx = ctx;
    }

    void register_reduction(ReductionHookFn fn, void* ctx = nullptr) noexcept {
        reduction_fn = fn;
        reduction_ctx = ctx;
    }

    /// Register a specialized narrowphase kernel for `(kind_a, kind_b)` (order-sensitive).
    /// Passing `fn == nullptr` unregisters any existing hook for `(kind_a, kind_b)`.
    void register_shape_pair(ShapeKind a, ShapeKind b, NarrowphasePairFn fn, void* ctx = nullptr,
                             std::string name = "shape_pair") {
        const uint32_t key = shape_pair_key(a, b);
        if (fn == nullptr) {
            by_shape_pair_.erase(key);
            return;
        }
        by_shape_pair_[key] = {fn, ctx, std::move(name)};
    }

    /// Register a specialized narrowphase kernel for an exact `(collider_a, collider_b)` pair.
    /// Passing `fn == nullptr` unregisters any existing hook for `(collider_a, collider_b)`.
    void register_collider_pair(int32_t col_a, int32_t col_b, NarrowphasePairFn fn, void* ctx = nullptr,
                                std::string name = "collider_pair") {
        const int32_t lo = col_a < col_b ? col_a : col_b;
        const int32_t hi = col_a < col_b ? col_b : col_a;
        const uint64_t key = collider_pair_key(lo, hi);
        if (fn == nullptr) {
            by_collider_pair_.erase(key);
            return;
        }
        by_collider_pair_[key] = {fn, ctx, std::move(name)};
    }

    const HookEntry* find_narrowphase(int32_t col_a, int32_t col_b, ShapeKind ka, ShapeKind kb) const noexcept {
        const int32_t lo = col_a < col_b ? col_a : col_b;
        const int32_t hi = col_a < col_b ? col_b : col_a;
        if (auto it = by_collider_pair_.find(collider_pair_key(lo, hi)); it != by_collider_pair_.end()) {
            return &it->second;
        }
        if (auto it = by_shape_pair_.find(shape_pair_key(ka, kb)); it != by_shape_pair_.end()) {
            return &it->second;
        }
        return nullptr;
    }

private:
    static uint32_t shape_pair_key(ShapeKind a, ShapeKind b) noexcept {
        return (static_cast<uint32_t>(static_cast<int32_t>(a)) << 16) |
               static_cast<uint32_t>(static_cast<int32_t>(b));
    }
    static uint64_t collider_pair_key(int32_t lo, int32_t hi) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(hi));
    }

    std::unordered_map<uint32_t, HookEntry> by_shape_pair_;
    std::unordered_map<uint64_t, HookEntry> by_collider_pair_;
};

/// Lazily create and return the `CollisionHooks` slot on a shared `steel_ref::Registry`.
inline CollisionHooks& collision_hooks(Registry& reg) {
    if (!reg.collision_hooks) {
        reg.collision_hooks = std::make_shared<CollisionHooks>();
    }
    return *static_cast<CollisionHooks*>(reg.collision_hooks.get());
}

/// Look up an existing `CollisionHooks` slot on a shared `steel_ref::Registry`, or `nullptr`.
inline const CollisionHooks* find_collision_hooks(const Registry* reg) noexcept {
    if (reg == nullptr || !reg->collision_hooks) return nullptr;
    return static_cast<const CollisionHooks*>(reg->collision_hooks.get());
}

/// Look up a mutable `CollisionHooks` slot on a shared `steel_ref::Registry`, or `nullptr`.
inline CollisionHooks* find_collision_hooks_mut(Registry* reg) noexcept {
    if (reg == nullptr || !reg->collision_hooks) return nullptr;
    return static_cast<CollisionHooks*>(reg->collision_hooks.get());
}

}  // namespace steel_ref::collision
