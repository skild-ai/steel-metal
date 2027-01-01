// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref_tools.h"

#include "steel_ref/abi/registry.hpp"
#include "steel_ref/core/specialization.hpp"
#include "steel_ref/runtime/c_handles.hpp"
#include "steel_ref/tools/articulation_baker.hpp"
#include "steel_ref/tools/codegen.hpp"
#include "steel_ref/tools/metal_codegen.hpp"
#include "steel_ref/tools/trace_scalar.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace steel_ref;

static_assert(STEEL_REF_STAGE_COUNT == static_cast<int32_t>(StageId::Count),
              "steel_ref_stage_id count mismatch");
static_assert(STEEL_REF_STAGE_SLEEP_AND_OBSERVABLES == static_cast<int32_t>(StageId::SleepAndObservables),
              "steel_ref_stage_id value mismatch");
static_assert(STEEL_REF_CODEGEN_CPP20 == static_cast<int32_t>(CodegenTarget::Cpp20),
              "steel_ref_codegen_target CPP20 mismatch");
static_assert(STEEL_REF_CODEGEN_METAL_SL == static_cast<int32_t>(CodegenTarget::MetalSL),
              "steel_ref_codegen_target METAL_SL mismatch");
static_assert(STEEL_REF_CODEGEN_CUDA == static_cast<int32_t>(CodegenTarget::Cuda),
              "steel_ref_codegen_target CUDA mismatch");
static_assert(STEEL_REF_CODEGEN_CPP20_SIMD == static_cast<int32_t>(CodegenTarget::Cpp20Simd),
              "steel_ref_codegen_target CPP20_SIMD mismatch");
static_assert(static_cast<uint32_t>(STEEL_REF_BAKE_DYNAMIC_NONE) == static_cast<uint32_t>(BAKE_DYNAMIC_NONE),
              "steel_ref_bake_dynamic_mask NONE mismatch");
static_assert(static_cast<uint32_t>(STEEL_REF_BAKE_DYNAMIC_MASS_INERTIA) == static_cast<uint32_t>(BAKE_DYNAMIC_MASS_INERTIA),
              "steel_ref_bake_dynamic_mask MASS_INERTIA mismatch");
static_assert(static_cast<uint32_t>(STEEL_REF_BAKE_DYNAMIC_DRIVES) == static_cast<uint32_t>(BAKE_DYNAMIC_DRIVES),
              "steel_ref_bake_dynamic_mask DRIVES mismatch");
static_assert(static_cast<uint32_t>(STEEL_REF_BAKE_DYNAMIC_LIMITS) == static_cast<uint32_t>(BAKE_DYNAMIC_LIMITS),
              "steel_ref_bake_dynamic_mask LIMITS mismatch");
static_assert(static_cast<uint32_t>(STEEL_REF_BAKE_DYNAMIC_DAMPING) == static_cast<uint32_t>(BAKE_DYNAMIC_DAMPING),
              "steel_ref_bake_dynamic_mask DAMPING mismatch");
static_assert(STEEL_REF_COMPILE_FALLBACK_GENERAL == static_cast<int32_t>(CompilationStrategy::FallbackGeneral),
              "steel_ref_compilation_strategy FALLBACK_GENERAL mismatch");
static_assert(STEEL_REF_COMPILE_FULL_STEP_1T_PER_WORLD == static_cast<int32_t>(CompilationStrategy::FullStep1TPerWorld),
              "steel_ref_compilation_strategy FULL_STEP_1T_PER_WORLD mismatch");
static_assert(STEEL_REF_COMPILE_DYNAMICS_STAGE_1T_PER_WORLD == static_cast<int32_t>(CompilationStrategy::DynamicsStage1TPerWorld),
              "steel_ref_compilation_strategy DYNAMICS_STAGE_1T_PER_WORLD mismatch");
static_assert(STEEL_REF_COMPILE_STAGED_DYNAMICS == static_cast<int32_t>(CompilationStrategy::StagedDynamics),
              "steel_ref_compilation_strategy STAGED_DYNAMICS mismatch");

struct steel_ref_tape {
    TraceTape tape;
};

struct steel_ref_staged_art_metal {
    StagedArticulationMetalDynamics plan;
};

namespace {

struct StageHookSlot {
    steel_ref_stage_hook_fn fn = nullptr;
    void* user_ctx = nullptr;
};

struct ToolsRegistryCState {
    std::vector<VerificationReport> reports;
    std::vector<std::unique_ptr<BakedArticulationTape>> owned_baked;
    std::array<StageHookSlot, static_cast<size_t>(StageId::Count)> hooks{};
};

ToolsRegistryCState& ensure_tools_c_state(steel_ref_registry* reg) {
    if (!reg->reg.solver_c_state) {
        auto state = std::make_shared<ToolsRegistryCState>();
        reg->reg.solver_c_state = state;
        solver_registry(reg->reg).verifier.reports = &state->reports;
    }
    return *static_cast<ToolsRegistryCState*>(reg->reg.solver_c_state.get());
}

const ToolsRegistryCState* find_tools_c_state(const steel_ref_registry* reg) noexcept {
    if (reg == nullptr || !reg->reg.solver_c_state) return nullptr;
    return static_cast<const ToolsRegistryCState*>(reg->reg.solver_c_state.get());
}

Status c_stage_hook_trampoline(StepContext& ctx, void* user_ctx) {
    const auto* slot = static_cast<const StageHookSlot*>(user_ctx);
    if (slot == nullptr || slot->fn == nullptr) return Status::InternalError;
    steel_ref_state_view csv = to_c_state(ctx.state);
    const int32_t rc = slot->fn(current_active_c_solver(), &csv, ctx.dt, slot->user_ctx);
    return static_cast<Status>(rc);
}

BakeConfig from_c_bake_config(const steel_ref_bake_config* cfg) noexcept {
    BakeConfig out;
    if (cfg == nullptr) return out;
    out.use_reverse_cholesky = cfg->use_reverse_cholesky;
    out.loop_rolled_pgs = cfg->loop_rolled_pgs;
    out.schedule_live_range = cfg->schedule_live_range;
    out.dynamic_mask = cfg->dynamic_mask;
    if (cfg->fission_dof_threshold > 0) out.fission_dof_threshold = cfg->fission_dof_threshold;
    if (cfg->fission_live_threshold > 0) out.fission_live_threshold = cfg->fission_live_threshold;
    return out;
}

steel_ref_tape_stats to_c_tape_stats(const TraceTapeStats& st) noexcept {
    steel_ref_tape_stats out{};
    out.total_nodes = st.total_nodes;
    out.arith_nodes = st.arith_nodes;
    out.trans_nodes = st.trans_nodes;
    out.select_nodes = st.select_nodes;
    out.input_nodes = st.input_nodes;
    out.const_nodes = st.const_nodes;
    out.output_count = st.output_count;
    out.loop_count = st.loop_count;
    out.call_count = st.call_count;
    out.loop_body_nodes = st.loop_body_nodes;
    out.peak_live_values = st.peak_live_values;
    out.scheduled_peak_live_values = st.scheduled_peak_live_values;
    return out;
}

size_t copy_string_out(const std::string& str, char* out_buf, size_t out_buf_cap) noexcept {
    if (out_buf != nullptr && out_buf_cap > 0) {
        const size_t n = std::min(str.size(), out_buf_cap - 1u);
        if (n > 0) std::memcpy(out_buf, str.data(), n);
        out_buf[n] = '\0';
    }
    return str.size();
}

void clear_string_out(char* out_buf, size_t out_buf_cap) noexcept {
    if (out_buf != nullptr && out_buf_cap > 0) out_buf[0] = '\0';
}

steel_ref_tape* wrap_nonempty_tape(TraceTape&& traced) {
    if (traced.outputs().empty()) return nullptr;
    auto* handle = new steel_ref_tape();
    handle->tape = std::move(traced);
    return handle;
}

std::string non_empty_or(const char* s, const char* fallback) {
    return (s != nullptr && s[0] != '\0') ? std::string(s) : std::string(fallback);
}

}  // namespace

extern "C" {

steel_ref_bake_config steel_ref_bake_config_default(void) {
    BakeConfig def;
    steel_ref_bake_config out{};
    out.use_reverse_cholesky = def.use_reverse_cholesky;
    out.loop_rolled_pgs = def.loop_rolled_pgs;
    out.schedule_live_range = def.schedule_live_range;
    out.dynamic_mask = def.dynamic_mask;
    out.fission_dof_threshold = def.fission_dof_threshold;
    out.fission_live_threshold = def.fission_live_threshold;
    return out;
}

const char* steel_ref_tools_compiler_version_tag(void) {
    return compiler_version_tag();
}

// ── Symbolic Tracing & Codegen C API ───────────────────────────────────────

steel_ref_tape* steel_ref_trace_articulation_fk(
    const steel_ref_model* model,
    int32_t art
) {
    if (model == nullptr || art < 0 || art >= model->data.articulation_count) return nullptr;
    try {
        ModelData integrated = model->data;
        integrated.finalize_integrated();
        return wrap_nonempty_tape(trace_articulation_fk(integrated, art));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_solver_articulation_fk(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        const ModelData& m = solver->impl->model();
        if (art < 0 || art >= m.articulation_count) return nullptr;
        return wrap_nonempty_tape(trace_articulation_fk(m, art));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_articulation_dynamics(
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art
) {
    if (model == nullptr || art < 0 || art >= model->data.articulation_count) return nullptr;
    try {
        ModelData integrated = model->data;
        integrated.finalize_integrated();
        return wrap_nonempty_tape(trace_articulation_free_dynamics(integrated, from_c_options(opt), art));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_solver_articulation_dynamics(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        const ModelData& m = solver->impl->model();
        if (art < 0 || art >= m.articulation_count) return nullptr;
        return wrap_nonempty_tape(trace_articulation_free_dynamics(m, solver->impl->options(), art));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_solver_world_metal_dynamics(
    const steel_ref_solver* solver,
    int32_t world
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        const ModelData& m = solver->impl->model();
        if (world < 0 || world >= m.world_count) return nullptr;
        return wrap_nonempty_tape(trace_world_metal_dynamics(m, solver->impl->options(), world));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_solver_world_metal_full_step(
    const steel_ref_solver* solver,
    int32_t world
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        const ModelData& m = solver->impl->model();
        if (world < 0 || world >= m.world_count) return nullptr;
        return wrap_nonempty_tape(trace_world_metal_full_step(m, solver->impl->options(), world));
    } catch (...) {
        return nullptr;
    }
}

steel_ref_tape* steel_ref_trace_solver_world_full_step(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        const ModelData& m = solver->impl->model();
        if (world < 0 || world >= m.world_count) return nullptr;
        return wrap_nonempty_tape(trace_world_full_step(
            m, solver->impl->options(), world, from_c_bake_config(config)));
    } catch (...) {
        return nullptr;
    }
}

uint64_t steel_ref_solver_world_compilation_hash(
    const steel_ref_solver* solver,
    int32_t world,
    const steel_ref_bake_config* config
) {
    if (solver == nullptr || !solver->impl) return 0ULL;
    try {
        const ModelData& m = solver->impl->model();
        if (world < 0 || world >= m.world_count) return 0ULL;
        return compute_world_compilation_hash(
            m, solver->impl->options(), world, from_c_bake_config(config));
    } catch (...) {
        return 0ULL;
    }
}

steel_ref_compilation_decision steel_ref_solver_choose_compilation_plan(
    const steel_ref_solver* solver,
    int32_t world_count,
    bool has_dynamic_contacts,
    const steel_ref_bake_config* config
) {
    steel_ref_compilation_decision out{};
    if (solver == nullptr || !solver->impl) return out;
    try {
        const CompilationDecision dec = choose_compilation_plan(
            solver->impl->model(), solver->impl->options(), world_count, has_dynamic_contacts,
            from_c_bake_config(config));
        out.strategy = static_cast<int32_t>(dec.strategy);
        out.dofs_per_world = dec.dofs_per_world;
        out.world_count = dec.world_count;
        out.estimated_nodes = dec.estimated_nodes;
        out.estimated_peak_live = dec.estimated_peak_live;
        return out;
    } catch (...) {
        return steel_ref_compilation_decision{};
    }
}

size_t steel_ref_tape_node_count(const steel_ref_tape* tape) {
    return tape != nullptr ? tape->tape.nodes().size() : 0u;
}

size_t steel_ref_tape_output_count(const steel_ref_tape* tape) {
    return tape != nullptr ? tape->tape.outputs().size() : 0u;
}

void steel_ref_tape_get_stats(const steel_ref_tape* tape, steel_ref_tape_stats* out_stats) {
    if (out_stats == nullptr) return;
    *out_stats = steel_ref_tape_stats{};
    if (tape == nullptr) return;
    try {
        *out_stats = to_c_tape_stats(compute_tape_stats(tape->tape));
    } catch (...) {
        *out_stats = steel_ref_tape_stats{};
    }
}

size_t steel_ref_tape_emit_code(
    const steel_ref_tape* tape,
    const char* function_name,
    int32_t target,
    bool single_precision,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr || target < STEEL_REF_CODEGEN_CPP20 || target > STEEL_REF_CODEGEN_CPP20_SIMD) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        CodegenOptions cg;
        cg.function_name = non_empty_or(function_name, "baked_kernel");
        cg.target = static_cast<CodegenTarget>(target);
        cg.single_precision = single_precision;
        return copy_string_out(emit_kernel(tape->tape, cg), out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

size_t steel_ref_tape_emit_metal_world_step(
    const steel_ref_tape* tape,
    const char* prefix,
    int32_t nq,
    int32_t nd,
    bool schedule_live_range,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr || nq < 0 || nd < 0) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_batched_world_step(
            tape->tape, non_empty_or(prefix, "baked_world"), nq, nd, schedule_live_range);
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

size_t steel_ref_tape_emit_metal_dynamics_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_dynamics_kernel(
            tape->tape, non_empty_or(kernel_name, "steel_baked_dynamics"));
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

size_t steel_ref_tape_emit_metal_full_step_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_full_step_kernel(
            tape->tape, non_empty_or(kernel_name, "steel_baked_full_step"));
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

uint64_t steel_ref_solver_articulation_metal_hash(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return 0ULL;
    try {
        return compute_articulation_metal_hash(solver->impl->model(), solver->impl->options(), art);
    } catch (...) {
        return 0ULL;
    }
}

steel_ref_tape* steel_ref_solver_trace_articulation_metal_dynamics(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        return wrap_nonempty_tape(trace_articulation_metal_dynamics(
            solver->impl->model(), solver->impl->options(), art));
    } catch (...) {
        return nullptr;
    }
}

size_t steel_ref_tape_emit_metal_articulation_dynamics_kernel(
    const steel_ref_tape* tape,
    const char* kernel_name,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    char* out_buf,
    size_t out_buf_cap
) {
    if (tape == nullptr) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_articulation_dynamics_kernel(
            tape->tape, non_empty_or(kernel_name, "steel_baked_art_dyn"),
            nq_world, nd_world, nb_world, na_world, l_stride_world);
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

steel_ref_staged_art_metal* steel_ref_solver_trace_articulation_metal_staged_dynamics(
    const steel_ref_solver* solver,
    int32_t art
) {
    if (solver == nullptr || !solver->impl) return nullptr;
    try {
        StagedArticulationMetalDynamics plan =
            trace_articulation_metal_staged_dynamics(solver->impl->model(), solver->impl->options(), art);
        if (plan.stage0_fk_id_crba.outputs().empty() || plan.stage1_cholesky_predict.outputs().empty()) {
            return nullptr;
        }
        auto* out = new steel_ref_staged_art_metal();
        out->plan = std::move(plan);
        return out;
    } catch (...) {
        return nullptr;
    }
}

size_t steel_ref_staged_art_metal_emit(
    const steel_ref_staged_art_metal* plan,
    const char* prefix,
    uint32_t nq_world,
    uint32_t nd_world,
    uint32_t nb_world,
    uint32_t na_world,
    uint32_t l_stride_world,
    char* out_buf,
    size_t out_buf_cap
) {
    if (plan == nullptr) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_articulation_staged_dynamics_kernels(
            plan->plan, non_empty_or(prefix, "steel_staged_art"),
            nq_world, nd_world, nb_world, na_world, l_stride_world);
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

void steel_ref_staged_art_metal_stats(
    const steel_ref_staged_art_metal* plan,
    steel_ref_tape_stats* out_stage0_stats,
    steel_ref_tape_stats* out_stage1_stats,
    int32_t* out_hnz_count
) {
    if (out_stage0_stats != nullptr) *out_stage0_stats = steel_ref_tape_stats{};
    if (out_stage1_stats != nullptr) *out_stage1_stats = steel_ref_tape_stats{};
    if (out_hnz_count != nullptr) *out_hnz_count = 0;
    if (plan == nullptr) return;
    try {
        if (out_stage0_stats != nullptr) {
            *out_stage0_stats = to_c_tape_stats(compute_tape_stats(plan->plan.stage0_fk_id_crba));
        }
        if (out_stage1_stats != nullptr) {
            *out_stage1_stats = to_c_tape_stats(compute_tape_stats(plan->plan.stage1_cholesky_predict));
        }
        if (out_hnz_count != nullptr) {
            *out_hnz_count = static_cast<int32_t>(plan->plan.h_l_indices.size());
        }
    } catch (...) {
        if (out_stage0_stats != nullptr) *out_stage0_stats = steel_ref_tape_stats{};
        if (out_stage1_stats != nullptr) *out_stage1_stats = steel_ref_tape_stats{};
        if (out_hnz_count != nullptr) *out_hnz_count = 0;
    }
}

void steel_ref_staged_art_metal_destroy(steel_ref_staged_art_metal* plan) {
    delete plan;
}

size_t steel_ref_solver_emit_metal_sparse_response_helpers(
    const steel_ref_solver* solver,
    int32_t world,
    char* out_buf,
    size_t out_buf_cap
) {
    if (solver == nullptr || !solver->impl) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
    try {
        const std::string code = emit_metal_sparse_response_helpers(solver->impl->model(), world);
        return copy_string_out(code, out_buf, out_buf_cap);
    } catch (...) {
        clear_string_out(out_buf, out_buf_cap);
        return 0u;
    }
}

void steel_ref_tape_destroy(steel_ref_tape* tape) {
    delete tape;
}

// ── Specialization Registry & Verifier C API ───────────────────────────────

int32_t steel_ref_registry_register_stage_hook(
    steel_ref_registry* reg,
    int32_t stage_id,
    steel_ref_stage_hook_fn fn,
    void* user_ctx
) {
    if (reg == nullptr || stage_id < 0 || stage_id >= STEEL_REF_STAGE_COUNT) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
        SpecializationRegistry& sreg = solver_registry(reg->reg);
        const size_t idx = static_cast<size_t>(stage_id);
        if (fn == nullptr) {
            c_state.hooks[idx] = StageHookSlot{};
            sreg.register_stage(static_cast<StageId>(stage_id), nullptr, nullptr);
        } else {
            c_state.hooks[idx] = StageHookSlot{fn, user_ctx};
            sreg.register_stage(
                static_cast<StageId>(stage_id),
                &c_stage_hook_trampoline,
                &c_state.hooks[idx]);
        }
        return STEEL_REF_OK;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_registry_register_baked_articulation(
    steel_ref_registry* reg,
    const steel_ref_model* model,
    const steel_ref_options* opt,
    int32_t art,
    bool by_morphology_hash
) {
    if (reg == nullptr || model == nullptr || art < 0 ||
        art >= model->data.articulation_count) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        ModelData integrated = model->data;
        integrated.finalize_integrated();
        auto baked = std::make_unique<BakedArticulationTape>(
            bake_articulation(integrated, from_c_options(opt), art));
        const ArticulationKernelSet ks = make_tape_backed_kernels(baked.get());

        ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
        SpecializationRegistry& sreg = solver_registry(reg->reg);
        if (by_morphology_hash) {
            sreg.register_morphology(baked->morphology_hash, ks);
        } else {
            sreg.register_articulation(art, ks);
        }
        c_state.owned_baked.push_back(std::move(baked));
        return STEEL_REF_OK;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

int32_t steel_ref_registry_register_baked_solver_articulation(
    steel_ref_registry* reg,
    const steel_ref_solver* solver,
    int32_t art,
    bool by_morphology_hash
) {
    if (reg == nullptr || solver == nullptr || !solver->impl) {
        return STEEL_REF_INVALID_ARGUMENT;
    }
    try {
        const ModelData& m = solver->impl->model();
        if (art < 0 || art >= m.articulation_count) {
            return STEEL_REF_INVALID_ARGUMENT;
        }
        auto baked = std::make_unique<BakedArticulationTape>(
            bake_articulation(m, solver->impl->options(), art));
        const ArticulationKernelSet ks = make_tape_backed_kernels(baked.get());

        ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
        SpecializationRegistry& sreg = solver_registry(reg->reg);
        if (by_morphology_hash) {
            sreg.register_morphology(baked->morphology_hash, ks);
        } else {
            sreg.register_articulation(art, ks);
        }
        c_state.owned_baked.push_back(std::move(baked));
        return STEEL_REF_OK;
    } catch (...) {
        return STEEL_REF_INTERNAL_ERROR;
    }
}

void steel_ref_registry_enable_verifier(
    steel_ref_registry* reg,
    bool enabled,
    double abs_tol,
    double rel_tol,
    bool abort_on_failure
) {
    if (reg == nullptr) return;
    try {
        ToolsRegistryCState& c_state = ensure_tools_c_state(reg);
        SpecializationRegistry& sreg = solver_registry(reg->reg);
        sreg.verifier.enabled = enabled;
        sreg.verifier.abs_tol = abs_tol;
        sreg.verifier.rel_tol = rel_tol;
        sreg.verifier.abort_on_failure = abort_on_failure;
        sreg.verifier.reports = &c_state.reports;
        c_state.reports.clear();
    } catch (...) {
    }
}

size_t steel_ref_registry_verifier_report_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0u;
    try {
        if (const auto* sreg = find_solver_registry(&reg->reg);
            sreg != nullptr && sreg->verifier.reports != nullptr) {
            return sreg->verifier.reports->size();
        }
        const auto* c_state = find_tools_c_state(reg);
        return c_state != nullptr ? c_state->reports.size() : 0u;
    } catch (...) {
        return 0u;
    }
}

size_t steel_ref_registry_verifier_failure_count(const steel_ref_registry* reg) {
    if (reg == nullptr) return 0u;
    try {
        const std::vector<VerificationReport>* reports = nullptr;
        if (const auto* sreg = find_solver_registry(&reg->reg);
            sreg != nullptr && sreg->verifier.reports != nullptr) {
            reports = sreg->verifier.reports;
        } else if (const auto* c_state = find_tools_c_state(reg); c_state != nullptr) {
            reports = &c_state->reports;
        }
        if (reports == nullptr) return 0u;
        size_t failures = 0u;
        for (const auto& r : *reports) {
            if (!r.passed) ++failures;
        }
        return failures;
    } catch (...) {
        return 0u;
    }
}

}  // extern "C"
