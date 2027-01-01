// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver

/// Result of optional constraint-stage Metal specialization (`steel_response` and `steel_gs_solve`).
struct SteelConstraintSpecializationResult {
    let responsePipeline: MTLComputePipelineState?
    let gsSolve: SteelMetalCompiledGsSolve?
    let sparseResponseHeader: String
    let compileSeconds: Double
    let coldCompiled: Bool
}

/// Validates that a compiled `steel_gs_solve` pipeline fits a full SIMD group of `32 / worldLanes`
/// worlds inside both threadgroup memory (after `staticThreadgroupMemoryLength`) and the pipeline's
/// `maxTotalThreadsPerThreadgroup` limit.
func steelValidateGsSolvePipeline(
    _ pipeline: MTLComputePipelineState,
    device: MTLDevice,
    maxWorldDofs: Int,
    closureScratchBytes: Int,
    worldLanes: Int,
    cooperativeLambdaBytes: Int
) -> Bool {
    guard worldLanes > 0, 32 % worldLanes == 0, pipeline.maxTotalThreadsPerThreadgroup >= 32 else {
        return false
    }
    let perWorldBytes = ((maxWorldDofs * MemoryLayout<Float>.stride + 15) / 16) * 16
    let perWorldScratch = perWorldBytes + closureScratchBytes + cooperativeLambdaBytes
    let worldsPerSimd = 32 / worldLanes
    let availableTG = device.maxThreadgroupMemoryLength - pipeline.staticThreadgroupMemoryLength
    return availableTG >= perWorldScratch * worldsPerSimd
}

/// Optionally compiles static ancestor-tree sparse `steel_response` and lane-tuned `steel_gs_solve`
/// pipelines for medium/high-DOF contact-rich models without altering collision math.
func steelCompileConstraintSpecializations(
    solver: SteelMetalSolver,
    profile: SteelMetalCompilationProfile,
    singleModel: SteelModel,
    cpuRef: SteelCPUSolver
) -> SteelConstraintSpecializationResult {
    guard profile.canBuildSpecializedConstraintLibrary,
          !solver.isHeterogeneousWorlds,
          !profile.usesCompactRows
    else {
        return SteelConstraintSpecializationResult(
            responsePipeline: nil,
            gsSolve: nil,
            sparseResponseHeader: "",
            compileSeconds: 0,
            coldCompiled: false)
    }

    let device = solver.device
    let maxArtNd = singleModel.articulationDofCount.map(Int.init).max() ?? 0
    // Sparse `steel_response` is only compiled in when `!STEEL_DEVICE_DYNAMICS_SCRATCH`.
    let wantsSparseResp = !profile.usesDeviceDynamicsScratch && (maxArtNd >= 12 && maxArtNd <= 48)
    var targetLanes = profile.worldLanes
    var targetLambdaBytes = 0

    if profile.serialWorldDofs == 0 && profile.colorGroups == 1 && profile.factorRows
        && profile.worldLanes == 32 && solver.model.worldCount >= 32
    {
        // Most contact/joint rows involve a single limb (ancestor depth <= longestFactorRow / 2);
        // packing 2 worlds per SIMDgroup (16 lanes/world) doubles GPU solve parallelism up to
        // 32-entry factor rows, and 4 worlds/SIMDgroup (8 lanes) wins when <= 8 entries.
        let cand: Int
        if profile.longestFactorRow <= 8 && solver.model.worldCount >= 64 {
            cand = 8
        } else if profile.longestFactorRow <= 32 {
            cand = 16
        } else {
            cand = 32
        }
        if cand < 32 {
            let perWorldBase = ((profile.maxWorldDofs * MemoryLayout<Float>.stride + 15) / 16) * 16
                + profile.closureScratchBytes
            let worldsPerSimd = 32 / cand
            if perWorldBase * worldsPerSimd <= device.maxThreadgroupMemoryLength {
                let remaining = device.maxThreadgroupMemoryLength / worldsPerSimd - perWorldBase
                let cachedRowLimit = max(remaining / 16, 0) * 4
                let newLamBytes = solver.capacity.maxRowsPerWorld <= cachedRowLimit
                    ? ((solver.capacity.maxRowsPerWorld * MemoryLayout<Float>.stride + 15) / 16) * 16
                    : 0
                if newLamBytes > 0 {
                    targetLanes = cand
                    targetLambdaBytes = newLamBytes
                }
            }
        }
    }

    let sparseResponseHeader = wantsSparseResp
        ? cpuRef.emitMetalSparseResponseHelpers(world: 0)
        : ""
    let wantsSpecGs = (targetLanes != profile.worldLanes)
    guard !sparseResponseHeader.isEmpty || wantsSpecGs else {
        return SteelConstraintSpecializationResult(
            responsePipeline: nil,
            gsSolve: nil,
            sparseResponseHeader: "",
            compileSeconds: 0,
            coldCompiled: false)
    }

    let tSpec0 = CFAbsoluteTimeGetCurrent()
    var specResponsePipeline: MTLComputePipelineState? = nil
    var specGsSolve: SteelMetalCompiledGsSolve? = nil
    var coldCompiled = false

    if let specLib = try? solver.makeSpecializedConstraintLibrary(
        extraHeader: sparseResponseHeader,
        worldLanesOverride: wantsSpecGs ? targetLanes : nil,
        deviceSolveLambdasOverride: wantsSpecGs ? (targetLambdaBytes == 0) : nil
    ) {
        if !sparseResponseHeader.isEmpty,
           let respFn = specLib.makeFunction(name: "steel_response"),
           let respPso = try? device.makeComputePipelineState(function: respFn)
        {
            specResponsePipeline = respPso
            coldCompiled = true
        }
        if wantsSpecGs,
           let gsFn = specLib.makeFunction(name: "steel_gs_solve"),
           let gsPso = try? device.makeComputePipelineState(function: gsFn),
           steelValidateGsSolvePipeline(
               gsPso,
               device: device,
               maxWorldDofs: profile.maxWorldDofs,
               closureScratchBytes: profile.closureScratchBytes,
               worldLanes: targetLanes,
               cooperativeLambdaBytes: targetLambdaBytes)
        {
            specGsSolve = SteelMetalCompiledGsSolve(
                label: "steel_gs_solve_L\(targetLanes)",
                pipeline: gsPso,
                worldLanes: targetLanes,
                cooperativeLambdaBytes: targetLambdaBytes)
            coldCompiled = true
        }
    }

    return SteelConstraintSpecializationResult(
        responsePipeline: specResponsePipeline,
        gsSolve: specGsSolve,
        sparseResponseHeader: specResponsePipeline != nil ? sparseResponseHeader : "",
        compileSeconds: CFAbsoluteTimeGetCurrent() - tSpec0,
        coldCompiled: coldCompiled)
}
