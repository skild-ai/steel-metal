# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(SteelRef VERSION 0.2.0 LANGUAGES C CXX)

option(STEEL_REF_BUILD_TOOLS "Build optional SteelRefTools (tracing, codegen, specialization)" ON)
option(STEEL_REF_BUILD_TESTS "Build SteelRef C++ and C99 test suites" ON)
option(STEEL_REF_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(steel_ref_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4)
        if(STEEL_REF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        if(STEEL_REF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ── Layer 1: steel_ref_base ──────────────────────────────────────────────────
# Shared scalar/spatial/algebra math, 64-byte / 4-byte-aligned contact stream
# ABI, FeatureSlots, unified Status/error, and layer-agnostic Registry.

add_library(steel_ref_base STATIC
    base/src/base_abi.cpp
)
add_library(steel_ref::base ALIAS steel_ref_base)

target_compile_features(steel_ref_base PUBLIC cxx_std_20)
set_target_properties(steel_ref_base PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(steel_ref_base
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/base/include>
        $<INSTALL_INTERFACE:include>
)
steel_ref_apply_warnings(steel_ref_base)
if(UNIX AND NOT APPLE)
    target_link_libraries(steel_ref_base PUBLIC m)
endif()

# ── Layer 2: steel_ref_collision ─────────────────────────────────────────────
# Standalone CPU collision producer (broadphase, analytic/convex/MeshSDF
# narrowphase, collision hooks). Depends ONLY on steel_ref_base — never sees
# solver/include or tools/include.

add_library(steel_ref_collision STATIC
    collision/src/analytic_narrowphase.cpp
    collision/src/collision_c_api.cpp
    collision/src/convex_narrowphase.cpp
    collision/src/filtering_and_broadphase.cpp
    collision/src/mesh_sdf_narrowphase.cpp
    collision/src/producer.cpp
)
add_library(steel_ref::collision ALIAS steel_ref_collision)

target_compile_features(steel_ref_collision PUBLIC cxx_std_20)
set_target_properties(steel_ref_collision PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(steel_ref_collision
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/collision/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(steel_ref_collision PUBLIC steel_ref_base)
steel_ref_apply_warnings(steel_ref_collision)

# ── Layer 3: steel_ref_solver ────────────────────────────────────────────────
# Core rigid/articulated physics solver, contact stream import/reduction,
# friction laws, loop closures, PGS, sleeping, observables, snapshots, and
# C99 public/internal ABIs. Depends on base + collision — never sees tools.

add_library(steel_ref_solver STATIC
    solver/src/closures_and_direct.cpp
    solver/src/constraints_and_pgs.cpp
    solver/src/contact_stream.cpp
    solver/src/friction_patches.cpp
    solver/src/live_edits.cpp
    solver/src/observables.cpp
    solver/src/reduction.cpp
    solver/src/sleep.cpp
    solver/src/snapshot.cpp
    solver/src/solver_c_api.cpp
    solver/src/solver_core.cpp
    solver/src/solver_internal_c_api.cpp
    solver/src/step_pipeline.cpp
)
add_library(steel_ref::solver ALIAS steel_ref_solver)

target_compile_features(steel_ref_solver PUBLIC cxx_std_20)
set_target_properties(steel_ref_solver PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(steel_ref_solver
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/solver/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(steel_ref_solver PUBLIC steel_ref_base steel_ref_collision)
steel_ref_apply_warnings(steel_ref_solver)

# Convenience umbrella target matching core runtime (base + collision + solver).
add_library(steel_ref INTERFACE)
add_library(steel_ref::steel_ref ALIAS steel_ref)
target_link_libraries(steel_ref INTERFACE steel_ref_solver)

# ── Layer 4 (Optional): steel_ref_tools ──────────────────────────────────────
# Symbolic TraceScalar SSA DAG, C++20/MetalSL/CUDA codegen, runtime-dt
# articulation baker, and C99 specialization/verifier helpers.

if(STEEL_REF_BUILD_TOOLS)
    add_library(steel_ref_tools STATIC
        tools/src/dynamics_tracer.cpp
        tools/src/metal_backend.cpp
        tools/src/ssa_emitter.cpp
        tools/src/tape_ir.cpp
        tools/src/tape_scheduler.cpp
        tools/src/tools_c_api.cpp
    )
    add_library(steel_ref::tools ALIAS steel_ref_tools)

    target_compile_features(steel_ref_tools PUBLIC cxx_std_20)
    set_target_properties(steel_ref_tools PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(steel_ref_tools
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tools/include>
            $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(steel_ref_tools PUBLIC steel_ref_base steel_ref_solver)
    steel_ref_apply_warnings(steel_ref_tools)
endif()

# ── Test Suites (Layer-Enforced) ─────────────────────────────────────────────

if(STEEL_REF_BUILD_TESTS)
    include(CTest)

    function(steel_ref_add_cpp_test test_name test_src link_target)
        add_executable(${test_name} "${test_src}")
        target_link_libraries(${test_name} PRIVATE ${link_target})
        target_compile_features(${test_name} PRIVATE cxx_std_20)
        set_target_properties(${test_name} PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        steel_ref_apply_warnings(${test_name})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    # Collision tests link ONLY steel_ref_collision (zero solver dependency).
    steel_ref_add_cpp_test(test_filtering_and_broadphase
        tests/test_filtering_and_broadphase.cpp steel_ref_collision)
    steel_ref_add_cpp_test(test_analytic_and_convex
        tests/test_analytic_and_convex.cpp steel_ref_collision)
    steel_ref_add_cpp_test(test_mesh_sdf_and_producer
        tests/test_mesh_sdf_and_producer.cpp steel_ref_collision)
    steel_ref_add_cpp_test(test_collision_specialization
        tests/test_collision_specialization.cpp steel_ref_collision)

    # Core solver tests link ONLY steel_ref_solver (zero tools dependency).
    steel_ref_add_cpp_test(test_math_and_dynamics
        tests/test_math_and_dynamics.cpp steel_ref_solver)
    steel_ref_add_cpp_test(test_constraints_and_friction
        tests/test_constraints_and_friction.cpp steel_ref_solver)
    steel_ref_add_cpp_test(test_closures_and_modes
        tests/test_closures_and_modes.cpp steel_ref_solver)
    steel_ref_add_cpp_test(test_observables_and_runtime
        tests/test_observables_and_runtime.cpp steel_ref_solver)

    # Strict C99 ABI test (base + collision + solver + optional tools).
    add_executable(test_c_api tests/test_c_api.c)
    if(STEEL_REF_BUILD_TOOLS)
        target_link_libraries(test_c_api PRIVATE steel_ref_tools)
        target_compile_definitions(test_c_api PRIVATE STEEL_REF_HAVE_TOOLS=1)
    else()
        target_link_libraries(test_c_api PRIVATE steel_ref_solver)
    endif()
    set_target_properties(test_c_api PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    steel_ref_apply_warnings(test_c_api)
    add_test(NAME test_c_api COMMAND test_c_api)

    # Optional tools tests (tracing, codegen, JIT baking, differential verification).
    if(STEEL_REF_BUILD_TOOLS)
        steel_ref_add_cpp_test(test_tracing_and_specialization
            tests/test_tracing_and_specialization.cpp steel_ref_tools)
        target_compile_definitions(test_tracing_and_specialization PRIVATE
            STEEL_REF_TEST_CXX="${CMAKE_CXX_COMPILER}"
        )
        if(APPLE AND CMAKE_OSX_SYSROOT)
            target_compile_definitions(test_tracing_and_specialization PRIVATE
                STEEL_REF_TEST_SYSROOT="${CMAKE_OSX_SYSROOT}"
            )
        endif()
        if(UNIX AND NOT APPLE)
            target_link_libraries(test_tracing_and_specialization PRIVATE ${CMAKE_DL_LIBS})
        endif()
    endif()
endif()
