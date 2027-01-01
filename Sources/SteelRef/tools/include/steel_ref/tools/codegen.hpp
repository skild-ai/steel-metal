// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/tools/trace_scalar.hpp"

#include <cstdint>
#include <string>

namespace steel_ref {

enum class CodegenTarget : uint8_t {
    Cpp20 = 0,
    MetalSL = 1,
    Cuda = 2,
    /// Portable C++20 templated SIMD kernel. Emits default scalar (`float`/`double`) and
    /// `SteelSimdPack<T, N>` helper overloads guarded by `#ifndef STEEL_REF_SIMD_OPS_DEFINED`
    /// so callers may either compile out-of-the-box or supply custom NEON/AVX overloads.
    Cpp20Simd = 3,
};

struct CodegenOptions {
    std::string function_name = "baked_kernel";
    CodegenTarget target = CodegenTarget::Cpp20;
    bool single_precision = true;
    bool emit_extern_c = true;
    bool include_header = true;
    bool schedule_live_range = true;
    bool enable_sincos_fusion = true;
};

/// Emit standalone, branch-free, sparse-pruned source code (C++20, C++20 SIMD,
/// Metal Shading Language, or CUDA) from a traced SSA `TraceTape`.
std::string emit_kernel(const TraceTape& tape, const CodegenOptions& opts);

/// Emit batched Metal full-step kernels (1 thread = 1 world) from `trace_world_full_step`:
///   - `<prefix>_solver_full_step` (compatible with `SteelMetalSolver`'s `bQ`/`bQd`/`bControls` layout)
///   - When `solver_full_step_only == false`, also emits `<prefix>_substep_aos`, `<prefix>_frame_aos`,
///     `<prefix>_substep_soa`, and `<prefix>_frame_soa`.
/// Automatically threads finite-effort drive warm-start impulses across substeps when the tape
/// includes the optional `drive_lam` / `drive_lam_next` slots.
std::string emit_metal_batched_world_step(
    const TraceTape& tape,
    const std::string& prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range = true,
    bool enable_sincos_fusion = true,
    bool solver_full_step_only = true
);

}  // namespace steel_ref
