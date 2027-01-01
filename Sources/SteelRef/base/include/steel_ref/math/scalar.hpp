// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace steel_ref {

template <typename S>
struct ScalarTraits {
    static constexpr bool is_traced = false;
    using Bool = bool;
};

template <typename S>
inline constexpr bool is_traced_v = ScalarTraits<S>::is_traced;

template <typename S>
using BoolOf = typename ScalarTraits<S>::Bool;

template <typename S>
struct ScalarOps;

// ── Concrete IEEE-754 float / double specialization ──────────────────────────

template <typename F>
struct FloatScalarOps {
    static constexpr bool is_traced = false;
    using Bool = bool;

    static constexpr F zero() noexcept { return F(0); }
    static constexpr F one() noexcept { return F(1); }
    static constexpr F constant(double v) noexcept { return static_cast<F>(v); }
    static constexpr double concrete_value(F v) noexcept { return static_cast<double>(v); }

    static inline F abs(F x) noexcept { return std::fabs(x); }
    static inline F sqrt(F x) noexcept { return std::sqrt(x); }
    static inline F sin(F x) noexcept { return std::sin(x); }
    static inline F cos(F x) noexcept { return std::cos(x); }
    static inline F atan2(F y, F x) noexcept { return std::atan2(y, x); }
    static inline F exp(F x) noexcept { return std::exp(x); }
    static inline F expm1(F x) noexcept { return std::expm1(x); }
    static inline F log(F x) noexcept { return std::log(x); }
    static inline F log1p(F x) noexcept { return std::log1p(x); }
    static inline F pow(F a, F b) noexcept { return std::pow(a, b); }
    static inline F floor(F x) noexcept { return std::floor(x); }
    static inline F ceil(F x) noexcept { return std::ceil(x); }
    static inline F hypot(F a, F b) noexcept { return std::hypot(a, b); }
    static inline F min(F a, F b) noexcept { return a < b ? a : b; }
    static inline F max(F a, F b) noexcept { return a > b ? a : b; }
    static inline F select(bool c, F a, F b) noexcept { return c ? a : b; }

    static constexpr bool lt(F a, F b) noexcept { return a < b; }
    static constexpr bool le(F a, F b) noexcept { return a <= b; }
    static constexpr bool gt(F a, F b) noexcept { return a > b; }
    static constexpr bool ge(F a, F b) noexcept { return a >= b; }
    static constexpr bool eq(F a, F b) noexcept { return a == b; }
    static constexpr bool ne(F a, F b) noexcept { return a != b; }
    static inline bool is_finite(F x) noexcept { return std::isfinite(x); }
};

template <>
struct ScalarOps<float> : FloatScalarOps<float> {};

template <>
struct ScalarOps<double> : FloatScalarOps<double> {};

// ── Uniform unqualified math helpers (used by all traceable kernels) ────────

namespace ops {

template <typename S>
inline S zero() { return ScalarOps<S>::zero(); }

template <typename S>
inline S one() { return ScalarOps<S>::one(); }

template <typename S>
inline S constant(double v) { return ScalarOps<S>::constant(v); }

template <typename S>
inline S abs(const S& x) { return ScalarOps<S>::abs(x); }

template <typename S>
inline S sqrt(const S& x) { return ScalarOps<S>::sqrt(x); }

template <typename S>
inline S sin(const S& x) { return ScalarOps<S>::sin(x); }

template <typename S>
inline S cos(const S& x) { return ScalarOps<S>::cos(x); }

template <typename S>
inline S atan2(const S& y, const S& x) { return ScalarOps<S>::atan2(y, x); }

template <typename S>
inline S exp(const S& x) { return ScalarOps<S>::exp(x); }

template <typename S>
inline S expm1(const S& x) { return ScalarOps<S>::expm1(x); }

template <typename S>
inline S log(const S& x) { return ScalarOps<S>::log(x); }

template <typename S>
inline S log1p(const S& x) { return ScalarOps<S>::log1p(x); }

template <typename S>
inline S pow(const S& a, const S& b) { return ScalarOps<S>::pow(a, b); }

template <typename S>
inline S floor(const S& x) { return ScalarOps<S>::floor(x); }

template <typename S>
inline S ceil(const S& x) { return ScalarOps<S>::ceil(x); }

template <typename S>
inline S hypot(const S& a, const S& b) { return ScalarOps<S>::hypot(a, b); }

template <typename S>
inline S min(const S& a, const S& b) { return ScalarOps<S>::min(a, b); }

template <typename S>
inline S max(const S& a, const S& b) { return ScalarOps<S>::max(a, b); }

template <typename S>
inline S clamp(const S& x, const S& lo, const S& hi) {
    return min(max(x, lo), hi);
}

template <typename S>
inline S select(const BoolOf<S>& cond, const S& a, const S& b) {
    return ScalarOps<S>::select(cond, a, b);
}

template <typename S>
inline BoolOf<S> lt(const S& a, const S& b) { return ScalarOps<S>::lt(a, b); }

template <typename S>
inline BoolOf<S> le(const S& a, const S& b) { return ScalarOps<S>::le(a, b); }

template <typename S>
inline BoolOf<S> gt(const S& a, const S& b) { return ScalarOps<S>::gt(a, b); }

template <typename S>
inline BoolOf<S> ge(const S& a, const S& b) { return ScalarOps<S>::ge(a, b); }

template <typename S>
inline BoolOf<S> eq(const S& a, const S& b) { return ScalarOps<S>::eq(a, b); }

template <typename S>
inline BoolOf<S> ne(const S& a, const S& b) { return ScalarOps<S>::ne(a, b); }

template <typename S>
inline bool is_finite(const S& x) { return ScalarOps<S>::is_finite(x); }

/// Exact Steel drag integration time:
///   x = rate * dt
///   x < 0.01 ? dt * (0.5 + x * (1/12 - x^2 / 720)) : (x / -expm1(-x) - 1) / rate
template <typename S>
inline S drag_integration_time(const S& rate, const S& dt) {
    const S x = rate * dt;
    const S small_val = dt * (constant<S>(0.5) + x * (constant<S>(1.0 / 12.0) - (x * x) * constant<S>(1.0 / 720.0)));
    const S safe_rate = select(gt(rate, constant<S>(1e-12)), rate, one<S>());
    const S safe_x = select(gt(x, constant<S>(1e-6)), x, one<S>());
    const S large_val = (safe_x / (-expm1(-safe_x)) - one<S>()) / safe_rate;
    return select(lt(x, constant<S>(0.01)), small_val, large_val);
}

}  // namespace ops

}  // namespace steel_ref
