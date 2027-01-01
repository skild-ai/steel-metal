// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref_base.h"
#include "steel_ref/math/algebra.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace steel_ref {

// ── Unified Status ─────────────────────────────────────────────────────────

enum class Status : int32_t {
    Ok = STEEL_REF_OK,
    InvalidArgument = STEEL_REF_INVALID_ARGUMENT,
    Unsupported = STEEL_REF_UNSUPPORTED,
    CapacityExceeded = STEEL_REF_CAPACITY_EXCEEDED,
    NonFiniteState = STEEL_REF_NON_FINITE_STATE,
    InternalError = STEEL_REF_INTERNAL_ERROR,
    InvalidLayout = STEEL_REF_INVALID_LAYOUT,
    CrossWorldPair = STEEL_REF_CROSS_WORLD_PAIR,
    InvalidGeometry = STEEL_REF_INVALID_GEOMETRY,
    InvalidPose = STEEL_REF_INVALID_POSE,
    MissingBodyPose = STEEL_REF_MISSING_BODY_POSE,
    DuplicateBodyPose = STEEL_REF_DUPLICATE_BODY_POSE,
    InvalidContactNormal = STEEL_REF_INVALID_CONTACT_NORMAL,
    ConvexQueryFailed = STEEL_REF_CONVEX_QUERY_FAILED,
    InvalidTimeStep = STEEL_REF_INVALID_TIME_STEP,
};

// ── Material Combination Modes ─────────────────────────────────────────────

enum class FrictionCombineMode : uint32_t {
    GeometricMean = STEEL_REF_FRICTION_GEOMETRIC_MEAN,
    Multiply = STEEL_REF_FRICTION_MULTIPLY,
    Minimum = STEEL_REF_FRICTION_MINIMUM,
    Maximum = STEEL_REF_FRICTION_MAXIMUM,
    Average = STEEL_REF_FRICTION_AVERAGE,
};

enum class RestitutionCombineMode : uint32_t {
    Average = STEEL_REF_RESTITUTION_AVERAGE,
    Multiply = STEEL_REF_RESTITUTION_MULTIPLY,
    Minimum = STEEL_REF_RESTITUTION_MINIMUM,
    Maximum = STEEL_REF_RESTITUTION_MAXIMUM,
    GeometricMean = STEEL_REF_RESTITUTION_GEOMETRIC_MEAN,
};

enum class MaterialCombine : int32_t {
    Average = STEEL_REF_MATERIAL_AVERAGE,
    Min = STEEL_REF_MATERIAL_MIN,
    Multiply = STEEL_REF_MATERIAL_MULTIPLY,
    Max = STEEL_REF_MATERIAL_MAX,
};

inline float combine_friction(float a, float b, FrictionCombineMode m) noexcept {
    switch (m) {
        case FrictionCombineMode::GeometricMean: return std::sqrt(std::max(a * b, 0.0f));
        case FrictionCombineMode::Multiply: return a * b;
        case FrictionCombineMode::Minimum: return a < b ? a : b;
        case FrictionCombineMode::Maximum: return a > b ? a : b;
        case FrictionCombineMode::Average: return 0.5f * (a + b);
    }
    return std::sqrt(std::max(a * b, 0.0f));
}

inline float combine_restitution(float a, float b, RestitutionCombineMode m) noexcept {
    switch (m) {
        case RestitutionCombineMode::Average: return 0.5f * (a + b);
        case RestitutionCombineMode::Multiply: return a * b;
        case RestitutionCombineMode::Minimum: return a < b ? a : b;
        case RestitutionCombineMode::Maximum: return a > b ? a : b;
        case RestitutionCombineMode::GeometricMean: return std::sqrt(std::max(a * b, 0.0f));
    }
    return 0.5f * (a + b);
}

inline float combine_material(float a, float b, MaterialCombine mode) noexcept {
    switch (mode) {
        case MaterialCombine::Average: return 0.5f * (a + b);
        case MaterialCombine::Min: return a < b ? a : b;
        case MaterialCombine::Multiply: return a * b;
        case MaterialCombine::Max: return a > b ? a : b;
    }
    return 0.5f * (a + b);
}

// ── Single Canonical Cross-Module Contact Stream Types ─────────────────────

/// Single canonical 64-byte contact record (identical C and C++ struct — zero cast/alignment UB).
using ContactRecord = ::steel_ref_contact_record;
using ContactMaterial = ::steel_ref_contact_material;

static_assert(sizeof(ContactRecord) == 64, "ContactRecord must be 64 bytes");
static_assert(alignof(ContactRecord) == 4, "ContactRecord must keep C 4-byte alignment");
static_assert(sizeof(ContactMaterial) == 8, "ContactMaterial must be 8 bytes");
static_assert(alignof(ContactMaterial) == 4, "ContactMaterial must keep C 4-byte alignment");

inline ContactRecord make_contact_record() noexcept {
    ContactRecord r{};
    r.normal[2] = 1.0f;
    return r;
}

inline ContactMaterial make_contact_material(float restitution = 0.0f, float static_friction = -1.0f) noexcept {
    ContactMaterial m{};
    m.restitution = restitution;
    m.static_friction = static_friction;
    return m;
}

/// Non-owning view over a canonical contact stream (shared across collision & solver).
struct ContactStreamView {
    const ContactRecord* records = nullptr;
    const ContactMaterial* materials = nullptr;
    int32_t count = 0;
    int32_t candidate_count = 0;
};

/// Owning canonical contact stream emitted by `CollisionProducer`.
struct ContactStream {
    std::vector<ContactRecord> records;
    std::vector<ContactMaterial> materials;
    int32_t count = 0;
    int32_t candidate_count = 0;

    void clear(int32_t capacity = 0) {
        records.clear();
        materials.clear();
        if (capacity > 0) {
            records.reserve(static_cast<size_t>(capacity));
            materials.reserve(static_cast<size_t>(capacity));
        }
        count = 0;
        candidate_count = 0;
    }

    ContactStreamView view() const noexcept {
        return {
            records.empty() ? nullptr : records.data(),
            materials.empty() ? nullptr : materials.data(),
            count,
            candidate_count,
        };
    }
};

/// Input pose per scene body (mirrors `BodyPoseRecord`).
struct BodyPoseRecord {
    int32_t body = 0;
    Vec3f position = Vec3f::zero();
    Quatf rotation = Quatf::identity();
    Vec3f linear_velocity = Vec3f::zero();   // body-origin velocity
    Vec3f angular_velocity = Vec3f::zero();
};

// ── Shared 8-Slot Persistent Feature Cache ─────────────────────────────────

/// Bounded 8-slot persistent feature-to-slot cache matching `SteelContactFeatureSlots`.
/// Shared directly between primitive narrowphase and solver warm-start tracking.
struct FeatureSlots {
    std::array<int32_t, 8> feature_for_slot = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t occupied = 0;

    void reset() noexcept {
        feature_for_slot.fill(0);
        occupied = 0;
    }

    /// Assign up to 8 feature codes to persistent slots, preserving surviving features first
    /// and filling empty slots before evicting unused occupied slots.
    /// Returns a bitmask of slots whose warm history must be cleared.
    uint8_t assign(const int32_t* features, int32_t count, int32_t* out_slots) noexcept {
        const int32_t n = std::min(count, int32_t{8});
        uint8_t claimed = 0;
        uint8_t reset_mask = 0;
        for (int32_t i = 0; i < n; ++i) out_slots[i] = -1;

        // Pass 1: preserve surviving features in their existing slots.
        for (int32_t i = 0; i < n; ++i) {
            const int32_t f = features[i];
            for (int32_t s = 0; s < 8; ++s) {
                const uint8_t bit = static_cast<uint8_t>(1u << s);
                if ((occupied & bit) && !(claimed & bit) &&
                    feature_for_slot[static_cast<size_t>(s)] == f) {
                    out_slots[i] = s;
                    claimed |= bit;
                    break;
                }
            }
        }

        // Pass 2: assign newcomers to empty slots first (using prior-step `occupied`),
        // else evict unclaimed slots from the previous step.
        for (int32_t i = 0; i < n; ++i) {
            if (out_slots[i] >= 0) continue;
            int32_t chosen = -1;
            for (int32_t s = 0; s < 8; ++s) {
                const uint8_t bit = static_cast<uint8_t>(1u << s);
                if (!(occupied & bit) && !(claimed & bit)) {
                    chosen = s;
                    break;
                }
            }
            if (chosen < 0) {
                for (int32_t s = 0; s < 8; ++s) {
                    const uint8_t bit = static_cast<uint8_t>(1u << s);
                    if (!(claimed & bit)) {
                        chosen = s;
                        break;
                    }
                }
            }
            if (chosen >= 0) {
                const uint8_t bit = static_cast<uint8_t>(1u << chosen);
                out_slots[i] = chosen;
                feature_for_slot[static_cast<size_t>(chosen)] = features[i];
                claimed |= bit;
                reset_mask |= bit;
            }
        }
        occupied = claimed;
        return reset_mask;
    }
};

// ── Shared Geometry Helper ─────────────────────────────────────────────────

/// Translation-stable arithmetic mean of convex hull vertices (`stableConvexSupportCenter`).
inline Vec3f stable_convex_support_center(const Vec3f* vertices, size_t count) noexcept {
    if (!vertices || count == 0) return Vec3f::zero();
    const Vec3f base = vertices[0];
    Vec3f sum = Vec3f::zero();
    for (size_t i = 1; i < count; ++i) {
        sum += vertices[i] - base;
    }
    return base + sum / static_cast<float>(count);
}

// ── C POD <-> C++ Math Conversions (Single Definition) ─────────────────────

inline Vec2f from_c_vec2(steel_ref_vec2 v) noexcept { return Vec2f(v.x, v.y); }
inline steel_ref_vec2 to_c_vec2(const Vec2f& v) noexcept { return {v.x, v.y}; }
inline Vec3f from_c_vec3(steel_ref_vec3 v) noexcept { return Vec3f(v.x, v.y, v.z); }
inline steel_ref_vec3 to_c_vec3(const Vec3f& v) noexcept { return {v.x, v.y, v.z}; }
inline Quatf from_c_quat(steel_ref_quat q) noexcept { return Quatf(q.x, q.y, q.z, q.w); }
inline steel_ref_quat to_c_quat(const Quatf& q) noexcept { return {q.x, q.y, q.z, q.w}; }
inline Transformf from_c_transform(steel_ref_transform t) noexcept {
    return Transformf(from_c_vec3(t.pos), from_c_quat(t.rot));
}
inline steel_ref_transform to_c_transform(const Transformf& t) noexcept {
    return {to_c_vec3(t.pos), to_c_quat(t.rot)};
}

}  // namespace steel_ref
