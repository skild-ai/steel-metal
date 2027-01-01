// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/codegen.hpp"
#include "tools_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

namespace {

std::string math_fn_name(TraceOp op, CodegenTarget target, bool single_precision) {
    const bool use_f = single_precision;
    switch (target) {
        case CodegenTarget::Cpp20:
            switch (op) {
                case TraceOp::Sqrt:  return "std::sqrt";
                case TraceOp::Abs:   return "std::fabs";
                case TraceOp::Sin:   return "std::sin";
                case TraceOp::Cos:   return "std::cos";
                case TraceOp::Atan2: return "std::atan2";
                case TraceOp::Exp:   return "std::exp";
                case TraceOp::Expm1: return "std::expm1";
                case TraceOp::Log:   return "std::log";
                case TraceOp::Log1p: return "std::log1p";
                case TraceOp::Pow:   return "std::pow";
                case TraceOp::Floor: return "std::floor";
                case TraceOp::Ceil:  return "std::ceil";
                default: return "";
            }
        case CodegenTarget::MetalSL:
            switch (op) {
                case TraceOp::Sqrt:  return "sqrt";
                case TraceOp::Rsqrt: return "rsqrt";
                case TraceOp::Abs:   return "fabs";
                case TraceOp::Sin:   return "sin";
                case TraceOp::Cos:   return "cos";
                case TraceOp::Atan2: return "atan2";
                case TraceOp::Exp:   return "exp";
                case TraceOp::Expm1: return "steel_expm1";
                case TraceOp::Log:   return "log";
                case TraceOp::Log1p: return "steel_log1p";
                case TraceOp::Pow:   return "pow";
                case TraceOp::Floor: return "floor";
                case TraceOp::Ceil:  return "ceil";
                default: return "";
            }
        case CodegenTarget::Cuda:
            switch (op) {
                case TraceOp::Sqrt:  return use_f ? "sqrtf" : "sqrt";
                case TraceOp::Rsqrt: return "steel_rsqrt";
                case TraceOp::Abs:   return use_f ? "fabsf" : "fabs";
                case TraceOp::Sin:   return use_f ? "sinf" : "sin";
                case TraceOp::Cos:   return use_f ? "cosf" : "cos";
                case TraceOp::Atan2: return use_f ? "atan2f" : "atan2";
                case TraceOp::Exp:   return use_f ? "expf" : "exp";
                case TraceOp::Expm1: return use_f ? "expm1f" : "expm1";
                case TraceOp::Log:   return use_f ? "logf" : "log";
                case TraceOp::Log1p: return use_f ? "log1pf" : "log1p";
                case TraceOp::Pow:   return use_f ? "powf" : "pow";
                case TraceOp::Floor: return use_f ? "floorf" : "floor";
                case TraceOp::Ceil:  return use_f ? "ceilf" : "ceil";
                default: return "";
            }
        case CodegenTarget::Cpp20Simd:
            switch (op) {
                case TraceOp::Sqrt:  return "s_sqrt";
                case TraceOp::Abs:   return "s_abs";
                case TraceOp::Sin:   return "s_sin";
                case TraceOp::Cos:   return "s_cos";
                case TraceOp::Atan2: return "s_atan2";
                case TraceOp::Exp:   return "s_exp";
                case TraceOp::Expm1: return "s_expm1";
                case TraceOp::Log:   return "s_log";
                case TraceOp::Log1p: return "s_log1p";
                case TraceOp::Pow:   return "s_pow";
                case TraceOp::Floor: return "s_floor";
                case TraceOp::Ceil:  return "s_ceil";
                default: return "";
            }
    }
    return "";
}

void emit_cuda_math_helpers(std::ostringstream& os) {
    os << "#ifndef STEEL_REF_CUDA_HELPERS_DEFINED\n"
       << "#define STEEL_REF_CUDA_HELPERS_DEFINED\n"
       << "__host__ __device__ inline float steel_rsqrt(float x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return rsqrtf(x);\n"
       << "#else\n"
       << "    return 1.0f / std::sqrt(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline double steel_rsqrt(double x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return rsqrt(x);\n"
       << "#else\n"
       << "    return 1.0 / std::sqrt(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline void steel_sincos(float x, float* s, float* c) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    sincosf(x, s, c);\n"
       << "#else\n"
       << "    *s = std::sin(x);\n"
       << "    *c = std::cos(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline void steel_sincos(double x, double* s, double* c) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    sincos(x, s, c);\n"
       << "#else\n"
       << "    *s = std::sin(x);\n"
       << "    *c = std::cos(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline bool steel_isfinite(float x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return isfinite(x);\n"
       << "#else\n"
       << "    return std::isfinite(x);\n"
       << "#endif\n"
       << "}\n"
       << "__host__ __device__ inline bool steel_isfinite(double x) {\n"
       << "#ifdef __CUDA_ARCH__\n"
       << "    return isfinite(x);\n"
       << "#else\n"
       << "    return std::isfinite(x);\n"
       << "#endif\n"
       << "}\n"
       << "#endif  // STEEL_REF_CUDA_HELPERS_DEFINED\n\n";
}

void emit_simd_helpers(std::ostringstream& os) {
    os << "#ifndef STEEL_REF_SIMD_OPS_DEFINED\n"
       << "#define STEEL_REF_SIMD_OPS_DEFINED\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdMask {\n"
       << "    bool lane[N]{};\n"
       << "};\n\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdPack {\n"
       << "    using value_type = T;\n"
       << "    static constexpr std::size_t width = N;\n"
       << "    T lane[N]{};\n"
       << "    constexpr SteelSimdPack() = default;\n"
       << "    constexpr explicit SteelSimdPack(T v) noexcept {\n"
       << "        for (std::size_t i = 0; i < N; ++i) lane[i] = v;\n"
       << "    }\n"
       << "    constexpr SteelSimdPack operator-() const noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = -lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator+(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] + b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator-(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] - b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator*(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] * b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "    friend constexpr SteelSimdPack operator/(const SteelSimdPack& a, const SteelSimdPack& b) noexcept {\n"
       << "        SteelSimdPack r{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] / b.lane[i];\n"
       << "        return r;\n"
       << "    }\n"
       << "};\n\n"
       << "template <typename V>\n"
       << "struct SteelSimdTraits {\n"
       << "    using mask_type = bool;\n"
       << "    static inline V splat(double x) noexcept { return static_cast<V>(x); }\n"
       << "    static constexpr bool mask_true() noexcept { return true; }\n"
       << "    static constexpr bool mask_false() noexcept { return false; }\n"
       << "};\n\n"
       << "template <typename T, std::size_t N>\n"
       << "struct SteelSimdTraits<SteelSimdPack<T, N>> {\n"
       << "    using mask_type = SteelSimdMask<T, N>;\n"
       << "    static inline SteelSimdPack<T, N> splat(double x) noexcept {\n"
       << "        return SteelSimdPack<T, N>(static_cast<T>(x));\n"
       << "    }\n"
       << "    static constexpr mask_type mask_true() noexcept {\n"
       << "        mask_type m{};\n"
       << "        for (std::size_t i = 0; i < N; ++i) m.lane[i] = true;\n"
       << "        return m;\n"
       << "    }\n"
       << "    static constexpr mask_type mask_false() noexcept { return mask_type{}; }\n"
       << "};\n\n"
       << "template <typename V, typename S>\n"
       << "inline V s_const(S v) noexcept { return SteelSimdTraits<V>::splat(static_cast<double>(v)); }\n"
       << "template <typename V>\n"
       << "constexpr typename SteelSimdTraits<V>::mask_type s_true() noexcept { return SteelSimdTraits<V>::mask_true(); }\n"
       << "template <typename V>\n"
       << "constexpr typename SteelSimdTraits<V>::mask_type s_false() noexcept { return SteelSimdTraits<V>::mask_false(); }\n\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_sqrt(T x) noexcept { return std::sqrt(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_abs(T x) noexcept { return std::fabs(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_sin(T x) noexcept { return std::sin(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_cos(T x) noexcept { return std::cos(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_exp(T x) noexcept { return std::exp(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_expm1(T x) noexcept { return std::expm1(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_log(T x) noexcept { return std::log(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_log1p(T x) noexcept { return std::log1p(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_floor(T x) noexcept { return std::floor(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_ceil(T x) noexcept { return std::ceil(x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_atan2(T y, T x) noexcept { return std::atan2(y, x); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline T s_pow(T a, T b) noexcept { return std::pow(a, b); }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_min(T a, T b) noexcept { return a < b ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_max(T a, T b) noexcept { return a > b ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_lt(T a, T b) noexcept { return a < b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_le(T a, T b) noexcept { return a <= b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_gt(T a, T b) noexcept { return a > b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_ge(T a, T b) noexcept { return a >= b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_eq(T a, T b) noexcept { return a == b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr bool s_ne(T a, T b) noexcept { return a != b; }\n"
       << "constexpr bool s_and(bool a, bool b) noexcept { return a && b; }\n"
       << "constexpr bool s_or(bool a, bool b) noexcept { return a || b; }\n"
       << "constexpr bool s_not(bool a) noexcept { return !a; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> constexpr T s_select(bool c, T a, T b) noexcept { return c ? a : b; }\n"
       << "template <typename T> requires std::is_floating_point_v<T> inline uint32_t s_max_trip_count(T x) noexcept {\n"
       << "    if (!std::isfinite(x) || x <= T(0)) return 0u;\n"
       << "    const double d = static_cast<double>(x);\n"
       << "    return d < 1048576.0 ? static_cast<uint32_t>(d + 0.5) : 1048576u;\n"
       << "}\n\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_sqrt(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::sqrt(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_abs(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::fabs(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_sin(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::sin(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_cos(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::cos(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_exp(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::exp(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_expm1(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::expm1(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_log(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::log(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_log1p(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::log1p(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_floor(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::floor(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_ceil(const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::ceil(x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_atan2(const SteelSimdPack<T, N>& y, const SteelSimdPack<T, N>& x) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::atan2(y.lane[i], x.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> inline SteelSimdPack<T, N> s_pow(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = std::pow(a.lane[i], b.lane[i]); return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_min(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] < b.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_max(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] > b.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_lt(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] < b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_le(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] <= b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_gt(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] > b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_ge(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] >= b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_eq(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] == b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_ne(const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] != b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_and(const SteelSimdMask<T, N>& a, const SteelSimdMask<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] && b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_or(const SteelSimdMask<T, N>& a, const SteelSimdMask<T, N>& b) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = a.lane[i] || b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdMask<T, N> s_not(const SteelSimdMask<T, N>& a) noexcept { SteelSimdMask<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = !a.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> constexpr SteelSimdPack<T, N> s_select(const SteelSimdMask<T, N>& c, const SteelSimdPack<T, N>& a, const SteelSimdPack<T, N>& b) noexcept { SteelSimdPack<T, N> r{}; for (std::size_t i = 0; i < N; ++i) r.lane[i] = c.lane[i] ? a.lane[i] : b.lane[i]; return r; }\n"
       << "template <typename T, std::size_t N> inline uint32_t s_max_trip_count(const SteelSimdPack<T, N>& x) noexcept {\n"
       << "    uint32_t m = 0u;\n"
       << "    for (std::size_t i = 0; i < N; ++i) {\n"
       << "        const uint32_t t = s_max_trip_count(x.lane[i]);\n"
       << "        if (t > m) m = t;\n"
       << "    }\n"
       << "    return m;\n"
       << "}\n"
       << "#endif  // STEEL_REF_SIMD_OPS_DEFINED\n\n";
}

}  // namespace

namespace tools_detail {

std::string sanitize_ident(const std::string& raw, const std::string& fallback) {
    if (raw.empty()) return fallback;
    std::string out;
    out.reserve(raw.size() + 1u);
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isalnum(c) || c == '_') {
            if (i == 0 && std::isdigit(c)) out.push_back('_');
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? fallback : out;
}

std::string format_literal(double v, bool single_precision) {
    if (single_precision) {
        if (!std::isfinite(v)) {
            if (std::isnan(v)) return "NAN";
            return v > 0.0 ? "INFINITY" : "-INFINITY";
        }
        constexpr double kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
        if (v > kFloatMax) return "INFINITY";
        if (v < -kFloatMax) return "-INFINITY";
        const float fv = static_cast<float>(v);
        if (!std::isfinite(fv)) {
            return fv > 0.0f ? "INFINITY" : "-INFINITY";
        }
        if (fv == 0.0f) return "0.0f";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(fv));
        std::string s(buf);
        if (s.find('.') == std::string::npos &&
            s.find('e') == std::string::npos &&
            s.find('E') == std::string::npos) {
            s += ".0";
        }
        s += 'f';
        return s;
    }
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return "static_cast<double>(NAN)";
        return v > 0.0 ? "static_cast<double>(INFINITY)" : "static_cast<double>(-INFINITY)";
    }
    if (v == 0.0) return "0.0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find('.') == std::string::npos &&
        s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

void emit_metal_math_helpers(std::ostringstream& os, bool need_expm1, bool need_log1p) {
    if (!need_expm1 && !need_log1p) return;
    os << "#ifndef STEEL_COMPILED_MATH_HELPERS\n"
       << "#define STEEL_COMPILED_MATH_HELPERS\n"
       << "static inline float steel_expm1(float x) {\n"
       << "    if (!isfinite(x)) return x < 0.0f ? -1.0f : x;\n"
       << "    return fabs(x) < 1.0e-3f ? (x * (1.0f + x * (0.5f + x * (1.0f / 6.0f)))) : (exp(x) - 1.0f);\n"
       << "}\n"
       << "static inline float steel_log1p(float x) {\n"
       << "    if (!isfinite(x)) return x < 0.0f ? NAN : x;\n"
       << "    return fabs(x) < 1.0e-3f ? (x * (1.0f + x * (-0.5f + x * (1.0f / 3.0f)))) : log(1.0f + x);\n"
       << "}\n"
       << "#endif  // STEEL_COMPILED_MATH_HELPERS\n\n";
}

void emit_ssa_body(
    std::ostringstream& os,
    const TraceTape& tape,
    const SsaEmitOptions& opts,
    const std::vector<std::string>& in_expr_prefix,
    const std::vector<std::string>& out_expr_prefix,
    const std::string& indent,
    const std::string& var_prefix
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    std::vector<uint8_t> live, in_used;
    bool dummy_e = false, dummy_l = false;
    compute_liveness(tape, live, in_used, dummy_e, dummy_l);

    std::vector<uint32_t> order;
    if (opts.schedule_live_range) {
        order = compute_live_range_schedule(tape);
    } else {
        order.reserve(nodes.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            if (live[i] && nodes[i].op != TraceOp::Const) order.push_back(i);
        }
    }

    // Deduplicate outputs by (slot, index), keeping the last-recorded write for each target.
    std::vector<size_t> final_outputs;
    {
        std::unordered_map<uint64_t, size_t> last_oi;
        last_oi.reserve(outputs.size());
        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const uint64_t key = (static_cast<uint64_t>(outputs[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs[oi].index);
            last_oi[key] = oi;
        }
        final_outputs.reserve(last_oi.size());
        for (size_t oi = 0; oi < outputs.size(); ++oi) {
            const uint64_t key = (static_cast<uint64_t>(outputs[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs[oi].index);
            if (last_oi[key] == oi) final_outputs.push_back(oi);
        }
    }

    auto slot_guard_cond = [&](uint32_t slot) -> const char* {
        for (const auto& g : opts.output_guards) {
            if (g.slot == slot && g.condition != nullptr) return g.condition;
        }
        return nullptr;
    };

    auto mapped_out_index = [&](uint32_t slot, uint32_t index) -> uint32_t {
        if (opts.out_index_remap != nullptr &&
            slot < opts.out_index_remap->size() &&
            index < (*opts.out_index_remap)[slot].size()) {
            return (*opts.out_index_remap)[slot][index];
        }
        return index;
    };

    const bool do_eager_outputs = opts.emit_outputs && opts.eager_output_stores;
    std::vector<std::vector<size_t>> eager_outs_for_node;
    if (do_eager_outputs) {
        eager_outs_for_node.resize(nodes.size());
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot < out_expr_prefix.size() && !out_expr_prefix[out.slot].empty() &&
                out.node_id < nodes.size() && nodes[out.node_id].op != TraceOp::Const) {
                eager_outs_for_node[out.node_id].push_back(oi);
            }
        }
    }

    const bool is_simd = (opts.target == CodegenTarget::Cpp20Simd);
    const bool single_prec = (opts.target == CodegenTarget::MetalSL) ? true : opts.single_precision;
    const std::string scalar_ty = is_simd ? "V" : (single_prec ? "float" : "double");
    const std::string zero_lit = single_prec ? "0.0f" : "0.0";
    const std::string one_lit = single_prec ? "1.0f" : "1.0";

    auto vname = [&](uint32_t id) -> std::string {
        return var_prefix + "v" + std::to_string(id);
    };

    auto ref_scalar = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            if (is_simd) return "s_const<V>(" + format_literal(nodes[id].imm, single_prec) + ")";
            return format_literal(nodes[id].imm, single_prec);
        }
        if (op_is_bool(nodes[id].op)) {
            if (is_simd) {
                return "s_select(" + vname(id) + ", s_const<V>(" + one_lit + "), s_const<V>(" + zero_lit + "))";
            }
            return "(" + vname(id) + " ? " + one_lit + " : " + zero_lit + ")";
        }
        return vname(id);
    };

    auto ref_bool = [&](uint32_t id) -> std::string {
        if (nodes[id].op == TraceOp::Const) {
            if (is_simd) return (nodes[id].imm != 0.0) ? "s_true<V>()" : "s_false<V>()";
            return (nodes[id].imm != 0.0) ? "true" : "false";
        }
        if (op_is_bool(nodes[id].op)) return vname(id);
        if (is_simd) return "s_ne(" + vname(id) + ", s_const<V>(" + zero_lit + "))";
        return "(" + vname(id) + " != " + zero_lit + ")";
    };

    auto emit_store = [&](const TraceOutput& out, const std::string& rhs) {
        const uint32_t dst_idx = mapped_out_index(out.slot, out.index);
        if (const char* cond = slot_guard_cond(out.slot)) {
            os << indent << "if (" << cond << ") "
               << out_expr_prefix[out.slot] << "[" << dst_idx << "] = " << rhs << ";\n";
        } else {
            os << indent << out_expr_prefix[out.slot] << "[" << dst_idx << "] = " << rhs << ";\n";
        }
    };

    auto emit_eager_for = [&](uint32_t nid) {
        if (!do_eager_outputs) return;
        for (size_t oi : eager_outs_for_node[nid]) {
            emit_store(outputs[oi], ref_scalar(nid));
        }
    };

    // Detect live (Sin(u), Cos(u)) and (Sqrt(u), Rsqrt(u)) pairs for hardware fusion.
    std::unordered_map<uint32_t, uint32_t> sin_by_arg, cos_by_arg, sqrt_by_arg, rsqrt_by_arg;
    std::vector<uint32_t> sincos_partner(nodes.size(), UINT32_MAX);
    std::vector<uint32_t> sqrtrsqrt_partner(nodes.size(), UINT32_MAX);
    std::vector<uint8_t> emitted_node(nodes.size(), 0);

    const bool can_sincos = opts.enable_sincos_fusion &&
        (opts.target == CodegenTarget::MetalSL || opts.target == CodegenTarget::Cuda);
    for (uint32_t id : order) {
        if (can_sincos && nodes[id].op == TraceOp::Sin) sin_by_arg[nodes[id].a] = id;
        if (can_sincos && nodes[id].op == TraceOp::Cos) cos_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Sqrt) sqrt_by_arg[nodes[id].a] = id;
        if (nodes[id].op == TraceOp::Rsqrt) rsqrt_by_arg[nodes[id].a] = id;
    }
    if (can_sincos) {
        for (const auto& [arg, sid] : sin_by_arg) {
            if (auto it = cos_by_arg.find(arg); it != cos_by_arg.end()) {
                sincos_partner[sid] = it->second;
                sincos_partner[it->second] = sid;
            }
        }
    }
    for (const auto& [arg, sqid] : sqrt_by_arg) {
        if (auto it = rsqrt_by_arg.find(arg); it != rsqrt_by_arg.end()) {
            sqrtrsqrt_partner[sqid] = it->second;
            sqrtrsqrt_partner[it->second] = sqid;
        }
    }

    std::vector<uint8_t> call_emitted(calls.size(), 0);
    std::vector<uint8_t> loop_emitted(loops.size(), 0);

    for (uint32_t i : order) {
        if (!live[i] || emitted_node[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Const) continue;

        if (n.op == TraceOp::CallResult) {
            const uint32_t cid = n.a;
            if (cid >= calls.size()) {
                os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
                   << " = " << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit) << ";\n";
                emitted_node[i] = 1;
                emit_eager_for(i);
                continue;
            }
            const std::string cbase = var_prefix + "c" + std::to_string(cid) + "_out";
            if (!call_emitted[cid]) {
                call_emitted[cid] = 1;
                const TraceCall& call = calls[cid];
                os << indent << scalar_ty << " " << cbase << "[" << std::max<uint32_t>(1u, call.output_count) << "];\n";
                os << indent << sanitize_ident(call.callee, "opaque_op") << "(";
                for (size_t k = 0; k < call.args.size(); ++k) {
                    if (k > 0) os << ", ";
                    os << ref_scalar(call.args[k]);
                }
                if (!call.args.empty()) os << ", ";
                os << cbase << ");\n";
            }
            os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
               << " = " << cbase << "[" << n.b << "];\n";
            emitted_node[i] = 1;
            emit_eager_for(i);
            continue;
        }

        if (n.op == TraceOp::LoopResult) {
            const uint32_t lid = n.a;
            if (lid >= loops.size()) {
                os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
                   << " = " << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit) << ";\n";
                emitted_node[i] = 1;
                emit_eager_for(i);
                continue;
            }
            const std::string lpre = var_prefix + "lp" + std::to_string(lid) + "_";
            if (!loop_emitted[lid]) {
                loop_emitted[lid] = 1;
                const TraceLoop& lp = loops[lid];
                const size_t k_state = lp.init_state.size();
                const size_t k_inv = lp.invariant_inputs.size();
                os << indent << scalar_ty << " " << lpre << "st[" << std::max<size_t>(1u, k_state) << "];\n";
                for (size_t k = 0; k < k_state; ++k) {
                    os << indent << lpre << "st[" << k << "] = " << ref_scalar(lp.init_state[k]) << ";\n";
                }
                if (k_inv > 0) {
                    os << indent << "const " << scalar_ty << " " << lpre << "inv[" << k_inv << "] = {\n";
                    for (size_t k = 0; k < k_inv; ++k) {
                        os << indent << "    " << ref_scalar(lp.invariant_inputs[k])
                           << (k + 1 < k_inv ? ",\n" : "\n");
                    }
                    os << indent << "};\n";
                }
                const std::string uint_ty = (opts.target == CodegenTarget::MetalSL) ? "uint" : "uint32_t";
                const bool has_runtime_trips = (lp.trip_count_input_slot != UINT32_MAX);
                const bool valid_runtime_slot =
                    has_runtime_trips &&
                    lp.trip_count_input_slot < in_expr_prefix.size() &&
                    !in_expr_prefix[lp.trip_count_input_slot].empty();
                const std::string half_lit = single_prec ? "0.5f" : "0.5";
                const std::string cap_lit = single_prec ? "1048576.0f" : "1048576.0";
                const std::string inf_lit = single_prec ? "INFINITY" : "static_cast<double>(INFINITY)";
                const std::string scalar_cast = single_prec ? "float" : "double";
                bool simd_masked_trips = false;

                if (has_runtime_trips) {
                    if (valid_runtime_slot) {
                        const std::string raw_in =
                            in_expr_prefix[lp.trip_count_input_slot] + "[" +
                            std::to_string(lp.trip_count_input_index) + "]";
                        if (is_simd) {
                            simd_masked_trips = true;
                            os << indent << "const auto " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint32_t " << lpre << "trips = s_max_trip_count("
                               << lpre << "raw_trips);\n";
                            os << indent << "const auto " << lpre << "trip_vec = s_select(\n"
                               << indent << "    s_and(s_gt(" << lpre << "raw_trips, s_const<V>("
                               << zero_lit << ")), s_lt(" << lpre << "raw_trips, s_const<V>(" << cap_lit << "))),\n"
                               << indent << "    s_floor(" << lpre << "raw_trips + s_const<V>(" << half_lit << ")),\n"
                               << indent << "    s_select(s_and(s_ge(" << lpre << "raw_trips, s_const<V>("
                               << cap_lit << ")), s_lt(" << lpre << "raw_trips, s_const<V>(" << inf_lit << "))),\n"
                               << indent << "             s_const<V>(" << cap_lit << "), s_const<V>(" << zero_lit << ")));\n";
                            if (!lp.body || k_state == 0) {
                                os << indent << "(void)" << lpre << "trip_vec;\n";
                            }
                        } else if (opts.target == CodegenTarget::MetalSL) {
                            os << indent << "const float " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint " << lpre << "trips = (isfinite(" << lpre
                               << "raw_trips) && " << lpre << "raw_trips > 0.0f) ? (" << lpre
                               << "raw_trips < 1048576.0f ? uint(" << lpre
                               << "raw_trips + 0.5f) : 1048576u) : 0u;\n";
                        } else {
                            const std::string fin_fn =
                                (opts.target == CodegenTarget::Cuda) ? "steel_isfinite" : "std::isfinite";
                            os << indent << "const " << scalar_ty << " " << lpre << "raw_trips = " << raw_in << ";\n";
                            os << indent << "const uint32_t " << lpre << "trips = (" << fin_fn << "(" << lpre
                               << "raw_trips) && " << lpre << "raw_trips > " << zero_lit << ") ? (" << lpre
                               << "raw_trips < " << cap_lit << " ? static_cast<uint32_t>(" << lpre
                               << "raw_trips + " << half_lit << ") : 1048576u) : 0u;\n";
                        }
                        os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                           << lpre << "it < " << lpre << "trips; ++" << lpre << "it) {\n";
                    } else {
                        os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                           << lpre << "it < 0u; ++" << lpre << "it) {\n";
                    }
                } else {
                    os << indent << "for (" << uint_ty << " " << lpre << "it = 0u; "
                       << lpre << "it < " << lp.iter_count << "u; ++" << lpre << "it) {\n";
                }
                if (lp.body) {
                    os << indent << "    " << scalar_ty << " " << lpre << "next["
                       << std::max<size_t>(1u, k_state) << "];\n";
                    for (size_t k = 0; k < k_state; ++k) {
                        os << indent << "    " << lpre << "next[" << k << "] = " << lpre << "st[" << k << "];\n";
                    }
                    SsaEmitOptions body_opts;
                    body_opts.target = opts.target;
                    body_opts.single_precision = opts.single_precision;
                    body_opts.schedule_live_range = opts.schedule_live_range;
                    body_opts.enable_sincos_fusion = opts.enable_sincos_fusion;
                    body_opts.eager_output_stores = true;
                    body_opts.emit_outputs = true;
                    emit_ssa_body(
                        os, *lp.body, body_opts,
                        {lpre + "st", k_inv > 0 ? (lpre + "inv") : ""},
                        {lpre + "next"},
                        indent + "    ", lpre);
                    if (simd_masked_trips && k_state > 0) {
                        os << indent << "    const auto " << lpre << "active = s_lt(s_const<V>(static_cast<"
                           << scalar_cast << ">(" << lpre << "it)), " << lpre << "trip_vec);\n";
                        for (size_t k = 0; k < k_state; ++k) {
                            os << indent << "    " << lpre << "st[" << k << "] = s_select("
                               << lpre << "active, " << lpre << "next[" << k << "], " << lpre << "st[" << k << "]);\n";
                        }
                    } else {
                        for (size_t k = 0; k < k_state; ++k) {
                            os << indent << "    " << lpre << "st[" << k << "] = " << lpre << "next[" << k << "];\n";
                        }
                    }
                }
                os << indent << "}\n";
            }
            os << indent << "const " << (is_simd ? "auto" : scalar_ty) << " " << vname(i)
               << " = " << lpre << "st[" << n.b << "];\n";
            emitted_node[i] = 1;
            emit_eager_for(i);
            continue;
        }

        if (can_sincos && (n.op == TraceOp::Sin || n.op == TraceOp::Cos) &&
            sincos_partner[i] != UINT32_MAX && !emitted_node[sincos_partner[i]]) {
            const uint32_t sid = (n.op == TraceOp::Sin) ? i : sincos_partner[i];
            const uint32_t cid = (n.op == TraceOp::Cos) ? i : sincos_partner[i];
            if (opts.target == CodegenTarget::MetalSL) {
                os << indent << "float " << vname(cid) << ";\n";
                os << indent << "const float " << vname(sid) << " = sincos("
                   << ref_scalar(n.a) << ", " << vname(cid) << ");\n";
            } else {
                os << indent << scalar_ty << " " << vname(sid) << ", " << vname(cid) << ";\n";
                os << indent << "steel_sincos(" << ref_scalar(n.a) << ", &" << vname(sid)
                   << ", &" << vname(cid) << ");\n";
            }
            emitted_node[sid] = 1;
            emitted_node[cid] = 1;
            emit_eager_for(sid);
            emit_eager_for(cid);
            continue;
        }

        if ((n.op == TraceOp::Sqrt || n.op == TraceOp::Rsqrt) &&
            sqrtrsqrt_partner[i] != UINT32_MAX && !emitted_node[sqrtrsqrt_partner[i]]) {
            const uint32_t sqid = (n.op == TraceOp::Sqrt) ? i : sqrtrsqrt_partner[i];
            const uint32_t rsqid = (n.op == TraceOp::Rsqrt) ? i : sqrtrsqrt_partner[i];
            const std::string decl = is_simd ? "auto" : scalar_ty;
            os << indent << "const " << decl << " " << vname(sqid) << " = "
               << math_fn_name(TraceOp::Sqrt, opts.target, single_prec) << "(" << ref_scalar(n.a) << ");\n";
            if (is_simd) {
                os << indent << "const auto " << vname(rsqid) << " = s_const<V>(" << one_lit << ") / "
                   << vname(sqid) << ";\n";
            } else {
                os << indent << "const " << scalar_ty << " " << vname(rsqid) << " = "
                   << one_lit << " / " << vname(sqid) << ";\n";
            }
            emitted_node[sqid] = 1;
            emitted_node[rsqid] = 1;
            emit_eager_for(sqid);
            emit_eager_for(rsqid);
            continue;
        }

        const bool is_bool = op_is_bool(n.op);
        const std::string decl_ty = is_simd ? "auto" : (is_bool ? "bool" : scalar_ty);
        os << indent << "const " << decl_ty << " " << vname(i) << " = ";
        switch (n.op) {
            case TraceOp::Input:
                if (n.input_slot < in_expr_prefix.size() && !in_expr_prefix[n.input_slot].empty()) {
                    uint32_t src_idx = n.input_index;
                    if (opts.in_index_remap != nullptr &&
                        n.input_slot < opts.in_index_remap->size() &&
                        n.input_index < (*opts.in_index_remap)[n.input_slot].size()) {
                        src_idx = (*opts.in_index_remap)[n.input_slot][n.input_index];
                    }
                    os << in_expr_prefix[n.input_slot] << "[" << src_idx << "]";
                } else {
                    os << (is_simd ? ("s_const<V>(" + zero_lit + ")") : zero_lit);
                }
                break;
            case TraceOp::Add: os << ref_scalar(n.a) << " + " << ref_scalar(n.b); break;
            case TraceOp::Sub: os << ref_scalar(n.a) << " - " << ref_scalar(n.b); break;
            case TraceOp::Mul: os << ref_scalar(n.a) << " * " << ref_scalar(n.b); break;
            case TraceOp::Div: os << ref_scalar(n.a) << " / " << ref_scalar(n.b); break;
            case TraceOp::Neg: os << "-" << ref_scalar(n.a); break;
            case TraceOp::Rsqrt:
                if (opts.target == CodegenTarget::MetalSL || opts.target == CodegenTarget::Cuda) {
                    os << math_fn_name(TraceOp::Rsqrt, opts.target, single_prec) << "(" << ref_scalar(n.a) << ")";
                } else if (is_simd) {
                    os << "s_const<V>(" << one_lit << ") / s_sqrt(" << ref_scalar(n.a) << ")";
                } else {
                    os << one_lit << " / std::sqrt(" << ref_scalar(n.a) << ")";
                }
                break;
            case TraceOp::Sqrt:
            case TraceOp::Abs:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Floor:
            case TraceOp::Ceil:
                os << math_fn_name(n.op, opts.target, single_prec) << "(" << ref_scalar(n.a) << ")";
                break;
            case TraceOp::Atan2:
            case TraceOp::Pow:
                os << math_fn_name(n.op, opts.target, single_prec)
                   << "(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Min:
                if (is_simd) os << "s_min(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else if (opts.target == CodegenTarget::Cpp20)
                    os << "(" << ref_scalar(n.a) << " < " << ref_scalar(n.b) << " ? " << ref_scalar(n.a) << " : " << ref_scalar(n.b) << ")";
                else if (opts.target == CodegenTarget::MetalSL)
                    os << "min(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else
                    os << (single_prec ? "fminf(" : "fmin(") << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::Max:
                if (is_simd) os << "s_max(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else if (opts.target == CodegenTarget::Cpp20)
                    os << "(" << ref_scalar(n.a) << " > " << ref_scalar(n.b) << " ? " << ref_scalar(n.a) << " : " << ref_scalar(n.b) << ")";
                else if (opts.target == CodegenTarget::MetalSL)
                    os << "max(" << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                else
                    os << (single_prec ? "fmaxf(" : "fmax(") << ref_scalar(n.a) << ", " << ref_scalar(n.b) << ")";
                break;
            case TraceOp::CmpLt:
                os << (is_simd ? "s_lt(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " < " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpLe:
                os << (is_simd ? "s_le(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " <= " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpGt:
                os << (is_simd ? "s_gt(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " > " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpGe:
                os << (is_simd ? "s_ge(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " >= " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpEq:
                os << (is_simd ? "s_eq(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " == " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::CmpNe:
                os << (is_simd ? "s_ne(" + ref_scalar(n.a) + ", " + ref_scalar(n.b) + ")"
                               : "(" + ref_scalar(n.a) + " != " + ref_scalar(n.b) + ")");
                break;
            case TraceOp::And:
                os << (is_simd ? "s_and(" + ref_bool(n.a) + ", " + ref_bool(n.b) + ")"
                               : "(" + ref_bool(n.a) + " && " + ref_bool(n.b) + ")");
                break;
            case TraceOp::Or:
                os << (is_simd ? "s_or(" + ref_bool(n.a) + ", " + ref_bool(n.b) + ")"
                               : "(" + ref_bool(n.a) + " || " + ref_bool(n.b) + ")");
                break;
            case TraceOp::Not:
                os << (is_simd ? "s_not(" + ref_bool(n.a) + ")"
                               : "(!" + ref_bool(n.a) + ")");
                break;
            case TraceOp::Select:
                os << (is_simd ? "s_select(" + ref_bool(n.a) + ", " + ref_scalar(n.b) + ", " + ref_scalar(n.c) + ")"
                               : "(" + ref_bool(n.a) + " ? " + ref_scalar(n.b) + " : " + ref_scalar(n.c) + ")");
                break;
            case TraceOp::Const:
            case TraceOp::CallResult:
            case TraceOp::LoopResult:
                break;
        }
        os << ";\n";
        emitted_node[i] = 1;
        emit_eager_for(i);
    }

    if (opts.emit_outputs) {
        for (size_t oi : final_outputs) {
            const auto& out = outputs[oi];
            if (out.slot >= out_expr_prefix.size() || out_expr_prefix[out.slot].empty() ||
                out.node_id >= nodes.size()) {
                continue;
            }
            const bool is_const = (nodes[out.node_id].op == TraceOp::Const);
            if (do_eager_outputs && !is_const) continue;
            if (is_const && out.slot == opts.skip_zero_const_out_slot && nodes[out.node_id].imm == 0.0) {
                continue;
            }
            emit_store(out, ref_scalar(out.node_id));
        }
    }
}

}  // namespace tools_detail

// ════════════════════════════════════════════════════════════════════════════
// Public Codegen Emitters (C++20 / C++20 SIMD / MetalSL / CUDA)
// ════════════════════════════════════════════════════════════════════════════

std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts) {
    using namespace tools_detail;
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();

    const bool is_simd = (opts.target == CodegenTarget::Cpp20Simd);
    const bool single_precision =
        (opts.target == CodegenTarget::MetalSL) ? true : opts.single_precision;
    const std::string scalar_type = is_simd ? "V" : (single_precision ? "float" : "double");

    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    std::vector<uint8_t> out_used(out_slots.size(), 0);
    for (const auto& out : tape.outputs()) {
        if (out.slot < out_slots.size()) out_used[out.slot] = 1;
    }

    std::vector<std::string> in_names(in_slots.size());
    std::vector<std::string> out_names(out_slots.size());
    for (size_t i = 0; i < in_slots.size(); ++i) {
        in_names[i] = "in_" + sanitize_ident(in_slots[i].name, "arg" + std::to_string(i));
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        out_names[i] = "out_" + sanitize_ident(out_slots[i].name, "res" + std::to_string(i));
    }

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape codegen (branch-free, sparse-pruned SSA)\n";
    if (opts.include_header) {
        switch (opts.target) {
            case CodegenTarget::Cpp20:
            case CodegenTarget::Cuda:
                os << "#include <cmath>\n#include <cstdint>\n\n";
                break;
            case CodegenTarget::Cpp20Simd:
                os << "#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <type_traits>\n\n";
                break;
            case CodegenTarget::MetalSL:
                os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
                break;
        }
    }
    if (opts.target == CodegenTarget::MetalSL) {
        emit_metal_math_helpers(os, need_expm1, need_log1p);
    } else if (opts.target == CodegenTarget::Cuda) {
        emit_cuda_math_helpers(os);
    } else if (opts.target == CodegenTarget::Cpp20Simd) {
        emit_simd_helpers(os);
    }

    const std::string fn_name = sanitize_ident(opts.function_name, "baked_kernel");
    switch (opts.target) {
        case CodegenTarget::Cpp20:
            if (opts.emit_extern_c) os << "extern \"C\" ";
            os << "void " << fn_name << "(\n";
            break;
        case CodegenTarget::Cpp20Simd:
            os << "template <typename V>\ninline void " << fn_name << "(\n";
            break;
        case CodegenTarget::MetalSL:
            os << "kernel void " << fn_name << "(\n";
            break;
        case CodegenTarget::Cuda:
            os << "__host__ __device__ inline void " << fn_name << "(\n";
            break;
    }

    uint32_t buf_idx = 0;
    const size_t total_params = in_slots.size() + out_slots.size();
    size_t p_idx = 0;
    for (size_t i = 0; i < in_slots.size(); ++i, ++p_idx) {
        const char* comma = (p_idx + 1 < total_params) ? "," : "";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "    const device " << scalar_type << "* __restrict__ " << in_names[i]
               << " [[buffer(" << buf_idx++ << ")]]" << comma << "\n";
        } else {
            os << "    const " << scalar_type << "* __restrict__ " << in_names[i] << comma << "\n";
        }
    }
    for (size_t i = 0; i < out_slots.size(); ++i, ++p_idx) {
        const char* comma = (p_idx + 1 < total_params) ? "," : "";
        if (opts.target == CodegenTarget::MetalSL) {
            os << "    device " << scalar_type << "* __restrict__ " << out_names[i]
               << " [[buffer(" << buf_idx++ << ")]]" << comma << "\n";
        } else {
            os << "    " << scalar_type << "* __restrict__ " << out_names[i] << comma << "\n";
        }
    }
    os << ") {\n";

    for (size_t i = 0; i < in_slots.size(); ++i) {
        if (!in_used[i]) os << "    (void)" << in_names[i] << ";\n";
    }
    for (size_t i = 0; i < out_slots.size(); ++i) {
        if (!out_used[i]) os << "    (void)" << out_names[i] << ";\n";
    }

    SsaEmitOptions ssa;
    ssa.target = opts.target;
    ssa.single_precision = single_precision;
    ssa.schedule_live_range = opts.schedule_live_range;
    ssa.enable_sincos_fusion = opts.enable_sincos_fusion;
    emit_ssa_body(os, tape, ssa, in_names, out_names, "    ", "");
    os << "}\n";
    return os.str();
}

std::string emit_metal_batched_world_step(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range,
    bool enable_sincos_fusion,
    bool solver_full_step_only
) {
    using namespace tools_detail;
    if (nq < 0 || nd < 0 || !validate_tape_slot_bounds(tape)) {
        return "";
    }
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();

    const bool has_drive_warm =
        (in_slots.size() == 8u && out_slots.size() == 3u &&
         in_slots[7].name == "drive_lam" && out_slots[2].name == "drive_lam_next" &&
         in_slots[7].size > 0u && in_slots[7].size == out_slots[2].size);
    const bool is_standard = (in_slots.size() == 7u && out_slots.size() == 2u);
    if (!is_standard && !has_drive_warm) {
        return "";
    }
    const uint32_t u_nq = static_cast<uint32_t>(nq);
    const uint32_t u_nd = static_cast<uint32_t>(nd);
    if (in_slots[0].size != u_nq || in_slots[1].size != u_nd ||
        in_slots[2].size != u_nd || in_slots[3].size != u_nd ||
        in_slots[4].size != u_nd || in_slots[5].size != 3u ||
        in_slots[6].size != 1u ||
        out_slots[0].size != u_nq || out_slots[1].size != u_nd) {
        return "";
    }
    const uint32_t n_drv = has_drive_warm ? in_slots[7].size : 0u;
    std::vector<uint32_t> active_dlam;
    if (has_drive_warm) {
        std::vector<uint8_t> seen(static_cast<size_t>(n_drv), 0u);
        for (const auto& out : tape.outputs()) {
            if (out.slot == 2u && out.index < n_drv && seen[out.index] == 0u) {
                seen[out.index] = 1u;
                active_dlam.push_back(out.index);
            }
        }
        std::sort(active_dlam.begin(), active_dlam.end());
    }

    const std::string pfx = sanitize_ident(prefix, "baked_world");
    std::vector<uint8_t> live, in_used;
    bool need_expm1 = false, need_log1p = false;
    compute_liveness(tape, live, in_used, need_expm1, need_log1p);

    std::ostringstream os;
    os << "// Auto-generated by SteelRef TraceTape Metal batched full-step codegen (1 thread = 1 world)\n"
       << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    emit_metal_math_helpers(os, need_expm1, need_log1p);

    os << "struct BakedStepParams {\n"
       << "    uint worldCount;\n"
       << "    uint substeps;\n"
       << "    uint ctrlPerWorld;\n"
       << "    float dt;\n"
       << "    float gx;\n"
       << "    float gy;\n"
       << "    float gz;\n"
       << "    uint iterations;\n"
       << "    uint lamStride;\n"
       << "};\n\n";

    // Register-resident 1-substep inline helper.
    // Input slots: 0:q, 1:qd, 2:tpos, 3:tvel, 4:atau, 5:grav, 6:dt [, 7:drive_lam].
    os << "static inline void " << pfx << "_step_reg(\n"
       << "    thread float* rq,\n"
       << "    thread float* rqd,\n"
       << "    const thread float* rtpos,\n"
       << "    const thread float* rtvel,\n"
       << "    const thread float* ratau,\n"
       << "    const thread float* rgrav,\n"
       << "    const thread float* rdt";
    if (has_drive_warm) {
        os << ",\n    thread float* rlam";
    }
    os << "\n) {\n"
       << "    float nq_out[" << std::max(1, nq) << "] = {0.0f};\n"
       << "    float nqd_out[" << std::max(1, nd) << "] = {0.0f};\n";
    if (has_drive_warm) {
        os << "    float nlam_out[" << n_drv << "] = {0.0f};\n";
    }
    for (int32_t i = 0; i < nq; ++i) os << "    nq_out[" << i << "] = rq[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    nqd_out[" << i << "] = rqd[" << i << "];\n";
    for (uint32_t k : active_dlam) os << "    nlam_out[" << k << "] = rlam[" << k << "];\n";
    os << "    (void)rq; (void)rqd; (void)rtpos; (void)rtvel; (void)ratau; (void)rgrav; (void)rdt;\n";
    if (has_drive_warm) os << "    (void)rlam;\n";

    std::vector<std::string> in_pfx = {"rq", "rqd", "rtpos", "rtvel", "ratau", "rgrav", "rdt"};
    std::vector<std::string> out_pfx = {"nq_out", "nqd_out"};
    if (has_drive_warm) {
        in_pfx.push_back("rlam");
        out_pfx.push_back("nlam_out");
    }
    SsaEmitOptions ssa;
    ssa.target = CodegenTarget::MetalSL;
    ssa.single_precision = true;
    ssa.schedule_live_range = schedule_live_range;
    ssa.enable_sincos_fusion = enable_sincos_fusion;
    emit_ssa_body(os, tape, ssa, in_pfx, out_pfx, "    ", "");

    for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = nq_out[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = nqd_out[" << i << "];\n";
    for (uint32_t k : active_dlam) os << "    rlam[" << k << "] = nlam_out[" << k << "];\n";
    os << "}\n\n";

    if (!solver_full_step_only) {
        auto emit_entry = [&](const std::string& suffix, bool fused_frame, bool soa) {
            os << "kernel void " << pfx << "_" << suffix << "(\n"
               << "    constant BakedStepParams& P [[buffer(0)]],\n"
               << "    device float* qBuf [[buffer(1)]],\n"
               << "    device float* qdBuf [[buffer(2)]],\n"
               << "    const device float* tposBuf [[buffer(3)]],\n"
               << "    const device float* tvelBuf [[buffer(4)]],\n"
               << "    const device float* atauBuf [[buffer(5)]],\n"
               << "    uint w [[thread_position_in_grid]]\n"
               << ") {\n"
               << "    if (w >= P.worldCount) return;\n"
               << "    const ulong wu = ulong(w);\n"
               << "    const ulong Wu = ulong(P.worldCount);\n"
               << "    (void)wu; (void)Wu;\n"
               << "    float rq[" << std::max(1, nq) << "] = {0.0f};\n"
               << "    float rqd[" << std::max(1, nd) << "] = {0.0f};\n"
               << "    float rtpos[" << std::max(1, nd) << "] = {0.0f};\n"
               << "    float rtvel[" << std::max(1, nd) << "] = {0.0f};\n"
               << "    float ratau[" << std::max(1, nd) << "] = {0.0f};\n";
            if (has_drive_warm) {
                os << "    float rlam[" << n_drv << "] = {0.0f};\n";
            }
            os << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
               << "    const float rdt[1] = {P.dt};\n";
            if (!soa) {
                os << "    const ulong qb = wu * " << static_cast<uint64_t>(nq) << "ul;\n"
                   << "    const ulong db = wu * " << static_cast<uint64_t>(nd) << "ul;\n"
                   << "    const ulong cb = P.ctrlPerWorld != 0u ? db : 0ul;\n"
                   << "    (void)qb; (void)db; (void)cb;\n";
                for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "ul];\n";
                for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[db + " << i << "ul];\n";
                for (int32_t i = 0; i < nd; ++i) {
                    os << "    rtpos[" << i << "] = tposBuf[cb + " << i << "ul];\n"
                       << "    rtvel[" << i << "] = tvelBuf[cb + " << i << "ul];\n"
                       << "    ratau[" << i << "] = atauBuf[cb + " << i << "ul];\n";
                }
            } else {
                os << "    const ulong cw = P.ctrlPerWorld != 0u ? wu : 0ul;\n"
                   << "    const ulong cW = P.ctrlPerWorld != 0u ? Wu : 1ul;\n"
                   << "    (void)cw; (void)cW;\n";
                for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[" << i << "ul * Wu + wu];\n";
                for (int32_t i = 0; i < nd; ++i) os << "    rqd[" << i << "] = qdBuf[" << i << "ul * Wu + wu];\n";
                for (int32_t i = 0; i < nd; ++i) {
                    os << "    rtpos[" << i << "] = tposBuf[" << i << "ul * cW + cw];\n"
                       << "    rtvel[" << i << "] = tvelBuf[" << i << "ul * cW + cw];\n"
                       << "    ratau[" << i << "] = atauBuf[" << i << "ul * cW + cw];\n";
                }
            }
            const std::string call_args = has_drive_warm
                ? "(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt, rlam);"
                : "(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt);";
            if (fused_frame) {
                os << "    for (uint s = 0u; s < P.substeps; ++s) {\n"
                   << "        " << pfx << "_step_reg" << call_args << "\n"
                   << "    }\n";
            } else {
                os << "    " << pfx << "_step_reg" << call_args << "\n";
            }
            if (!soa) {
                for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "ul] = rq[" << i << "];\n";
                for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "ul] = rqd[" << i << "];\n";
            } else {
                for (int32_t i = 0; i < nq; ++i) os << "    qBuf[" << i << "ul * Wu + wu] = rq[" << i << "];\n";
                for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[" << i << "ul * Wu + wu] = rqd[" << i << "];\n";
            }
            os << "}\n\n";
        };

        emit_entry("substep_aos", false, false);
        emit_entry("frame_aos", true, false);
        emit_entry("substep_soa", false, true);
        emit_entry("frame_soa", true, true);
    }

    // SteelMetalSolver-compatible full-step entry point (reads packed bControls = [tpos, tvel, atau]
    // and persists finite-effort drive warm-start impulses across dispatches via bPositionLambda).
    os << "kernel void " << pfx << "_solver_full_step(\n"
       << "    constant BakedStepParams& P [[buffer(0)]],\n"
       << "    device float* qBuf [[buffer(1)]],\n"
       << "    device float* qdBuf [[buffer(2)]],\n"
       << "    const device float* ctrlBuf [[buffer(3)]],\n"
       << "    device float* posLamBuf [[buffer(4)]],\n"
       << "    uint w [[thread_position_in_grid]]\n"
       << ") {\n"
       << "    if (w >= P.worldCount) return;\n"
       << "    const ulong wu = ulong(w);\n"
       << "    const ulong totalDofs = ulong(P.worldCount) * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    const ulong qb = wu * " << static_cast<uint64_t>(nq) << "ul;\n"
       << "    const ulong db = wu * " << static_cast<uint64_t>(nd) << "ul;\n"
       << "    (void)totalDofs; (void)qb; (void)db;\n"
       << "    float rq[" << std::max(1, nq) << "] = {0.0f};\n"
       << "    float rqd[" << std::max(1, nd) << "] = {0.0f};\n"
       << "    float rtpos[" << std::max(1, nd) << "] = {0.0f};\n"
       << "    float rtvel[" << std::max(1, nd) << "] = {0.0f};\n"
       << "    float ratau[" << std::max(1, nd) << "] = {0.0f};\n";
    if (has_drive_warm) {
        os << "    float rlam[" << n_drv << "] = {0.0f};\n"
           << "    const ulong lb = wu * ulong(P.lamStride);\n"
           << "    if (P.lamStride >= " << n_drv << "u) {\n";
        for (uint32_t k : active_dlam) {
            os << "        rlam[" << k << "] = posLamBuf[lb + " << k << "ul];\n";
        }
        os << "    }\n";
    } else {
        os << "    (void)posLamBuf;\n";
    }
    os << "    const float rgrav[3] = {P.gx, P.gy, P.gz};\n"
       << "    const float rdt[1] = {P.dt};\n";
    for (int32_t i = 0; i < nq; ++i) os << "    rq[" << i << "] = qBuf[qb + " << i << "ul];\n";
    for (int32_t i = 0; i < nd; ++i) {
        os << "    rqd[" << i << "] = qdBuf[db + " << i << "ul];\n"
           << "    rtpos[" << i << "] = ctrlBuf[db + " << i << "ul];\n"
           << "    rtvel[" << i << "] = ctrlBuf[totalDofs + db + " << i << "ul];\n"
           << "    ratau[" << i << "] = ctrlBuf[2ul * totalDofs + db + " << i << "ul];\n";
    }
    os << "    for (uint s = 0u; s < P.substeps; ++s) {\n"
       << "        " << pfx << "_step_reg(rq, rqd, rtpos, rtvel, ratau, rgrav, rdt"
       << (has_drive_warm ? ", rlam" : "") << ");\n"
       << "    }\n";
    if (has_drive_warm) {
        os << "    if (P.lamStride >= " << n_drv << "u) {\n";
        for (uint32_t k : active_dlam) {
            os << "        posLamBuf[lb + " << k << "ul] = rlam[" << k << "];\n";
        }
        os << "    }\n";
    }
    for (int32_t i = 0; i < nq; ++i) os << "    qBuf[qb + " << i << "ul] = rq[" << i << "];\n";
    for (int32_t i = 0; i < nd; ++i) os << "    qdBuf[db + " << i << "ul] = rqd[" << i << "];\n";
    os << "}\n";

    return os.str();
}

}  // namespace steel_ref
