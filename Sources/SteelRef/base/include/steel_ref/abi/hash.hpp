// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstring>

#include "steel_ref/math/algebra.hpp"

namespace steel_ref {

inline constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

inline void fnv1a_mix_u64(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= kFnv1aPrime;
}

inline void fnv1a_mix_u32(uint64_t& h, uint32_t v) noexcept {
    fnv1a_mix_u64(h, static_cast<uint64_t>(v));
}

inline void fnv1a_mix_i32(uint64_t& h, int32_t v) noexcept {
    fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
}

inline void fnv1a_mix_f32(uint64_t& h, float v) noexcept {
    if (v == 0.0f) v = 0.0f;  // Canonicalize -0.0f to +0.0f
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    fnv1a_mix_u64(h, static_cast<uint64_t>(bits));
}

inline void fnv1a_mix_vec3(uint64_t& h, const Vec3f& v) noexcept {
    fnv1a_mix_f32(h, v.x);
    fnv1a_mix_f32(h, v.y);
    fnv1a_mix_f32(h, v.z);
}

inline void fnv1a_mix_quat(uint64_t& h, const Quatf& q) noexcept {
    fnv1a_mix_f32(h, q.x);
    fnv1a_mix_f32(h, q.y);
    fnv1a_mix_f32(h, q.z);
    fnv1a_mix_f32(h, q.w);
}

inline void fnv1a_mix_transform(uint64_t& h, const Transformf& t) noexcept {
    fnv1a_mix_vec3(h, t.pos);
    fnv1a_mix_quat(h, t.rot);
}

}  // namespace steel_ref
