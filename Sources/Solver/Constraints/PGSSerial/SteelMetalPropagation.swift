// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// Metal state of Newton's `articulated_contact_response="propagation"`
/// (see `SteelPropagation.swift` for the formulation and
/// `Shaders/steel_propagation.metal` for the kernels).
final class SteelMetalPropagation {
    let prepareClassify: MTLComputePipelineState
    let prepareSplit: MTLComputePipelineState
    let prepareFinalize: MTLComputePipelineState
    let solve: MTLComputePipelineState
    let dofJoint, dofParent: MTLBuffer
    let slotBody, ySplit, diagSplit, flagsSplit, k01Split, lambdaStart: MTLBuffer
    let bodyVelocity, bodyList, worldBodyCount: MTLBuffer
    let jointShare, bodyMark, artMark, tree: MTLBuffer
    /// Per world: the rows touching each articulation, in row order (prepare kernel).
    let rowsByArticulation: MTLBuffer

    init(
        library: MTLLibrary, device: MTLDevice, model: SteelModel,
        maxRows: Int, rowStride: Int, blockDofs: Int, factorFloats: Int,
        makeRowBuffer: ((Int, String) throws -> MTLBuffer)? = nil
    ) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw NSError(
                    domain: "Steel", code: 2,
                    userInfo: [
                        NSLocalizedDescriptionKey: "missing propagation kernel \(name)"
                    ])
            }
            return try device.makeLabeledPipeline(function)
        }
        prepareClassify = try pipeline("steel_prop_prepare_classify")
        prepareSplit = try pipeline("steel_prop_prepare_split")
        prepareFinalize = try pipeline("steel_prop_prepare_finalize")
        solve = try pipeline("steel_prop_solve")
        func buffer(_ name: String, bytes: Int) throws -> MTLBuffer {
            let length = max(bytes, 16)
            BufferLedger.record("propagation \(name)", bytes: length)
            guard length <= device.maxBufferLength,
                let result = device.makeBuffer(length: length, options: .storageModeShared)
            else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: length)
            }
            memset(result.contents(), 0, length)
            result.label = "Steel propagation \(name)"
            return result
        }
        func ints(_ name: String, _ values: [Int32]) throws -> MTLBuffer {
            let result = try buffer(name, bytes: values.count * 4)
            values.withUnsafeBytes { result.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            return result
        }
        let rows = model.worldCount * maxRows
        dofJoint = try ints("DOF joints", model.dofJoint)
        dofParent = try ints("DOF parents", model.dofParentLocal)
        slotBody = try buffer("slot bodies", bytes: rows * 8)
        if let makeRowBuffer {
            ySplit = try makeRowBuffer(rowStride * 4, "propagation split responses")
        } else {
            ySplit = try buffer("split responses", bytes: rows * rowStride * 4)
        }
        diagSplit = try buffer("split diagonals", bytes: rows * 4)
        flagsSplit = try buffer("split flags", bytes: 2 * rows * 4)
        k01Split = try buffer("split tangent coupling", bytes: rows * 4)
        lambdaStart = try buffer("sweep start impulses", bytes: rows * 4)
        bodyVelocity = try buffer("body velocity copies", bytes: model.bodyCount * blockDofs * 4)
        bodyList = try buffer("body lists", bytes: 2 * rows * 16)
        worldBodyCount = try buffer("world body counts", bytes: model.worldCount * 4)
        jointShare = try buffer("joint sharing", bytes: model.jointCount * 4)
        bodyMark = try buffer("body marks", bytes: model.bodyCount * 4)
        artMark = try buffer("articulation marks", bytes: model.articulationCount * 4)
        tree = try buffer("tree factors", bytes: factorFloats * 4)
        let worldArticulations = model.isUniformWorldLayout
            ? model.articulationCount / max(model.worldCount, 1)
            : max(model.maxWorldArticulations, 1)
        rowsByArticulation = try buffer(
            "rows by articulation",
            bytes: model.worldCount * (worldArticulations + 1 + 2 * maxRows) * 4)
    }

    /// Classify the step's rows and form the split responses. Runs once per
    /// step, after the response kernel.
    func encodePrepare(
        _ gpu: SteelMetalSolver, _ enc: MTLComputeCommandEncoder,
        bind: () -> Void
    ) {
        guard gpu.model.worldCount > 0 else { return }
        let M = { (n: String) in gpu.bModel[n]! }
        bind()
        let buffers: [MTLBuffer] = [
            gpu.bRowCount, gpu.bRowType, gpu.bRowParent, gpu.bRowBlockMeta, gpu.bRowBodies,
            M("bodyJoint"), M("jointArticulation"), M("jointAncestor"), M("artLStart"), gpu.bL,
            dofJoint, dofParent, gpu.bRowJ, gpu.bRowY, gpu.bRowDiag,
            slotBody, ySplit, diagSplit, k01Split, bodyList, worldBodyCount,
            jointShare, bodyMark, artMark, tree, M("artDofStart"), M("artDofCount"), rowsByArticulation,
        ]
        for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
        if let scratch = gpu.bModel["largeResponseScratch"] { enc.setBuffer(scratch, offset: 0, index: 29) }
        if gpu.isHeterogeneousWorlds { enc.setBuffer(M("worldArtStart"), offset: 0, index: 30) }

        // Phase 1: per-world classification, jointShare accumulation, and rowsByArticulation.
        gpu.dispatch(enc, prepareClassify, threads: gpu.model.worldCount)

        // Phase 2: per-row parallel split-response triangular solves using the active-row
        // 2D world-coherent indirect dispatch arguments computed before steel_response.
        enc.setComputePipelineState(prepareSplit)
        enc.dispatchThreadgroups(
            indirectBuffer: gpu.bRowDispatchArgs, indirectBufferOffset: 36,
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // Phase 3: parallel split tangent couplings and per-step scratch reset.
        enc.setComputePipelineState(prepareFinalize)
        let finalizeWidth = max(32, min(64, (prepareFinalize.maxTotalThreadsPerThreadgroup / 32) * 32))
        enc.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: finalizeWidth, height: 1, depth: 1))
    }

    /// One position or velocity pass of the propagation sweep.
    func encodeSolve(
        _ gpu: SteelMetalSolver, _ enc: MTLComputeCommandEncoder,
        params: inout SteelMetalSolver.Params, rhs: MTLBuffer
    ) {
        guard gpu.model.worldCount > 0 else { return }
        enc.setComputePipelineState(solve)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        let buffers: [MTLBuffer] = [
            gpu.bRowBlockMeta, gpu.bRowCount, gpu.bRowJ, gpu.bRowY, gpu.bRowDiag, rhs,
            gpu.bRowType, gpu.bRowParent, gpu.bRowMu, gpu.bRowLambda, gpu.bVOut,
            gpu.bRowSolveAux, gpu.bRowRest,
            slotBody, ySplit, diagSplit, flagsSplit, k01Split, lambdaStart, bodyVelocity,
            bodyList, worldBodyCount, rowsByArticulation, gpu.bModel["dofArticulation"]!,
            gpu.bModel["artDofStart"]!,
        ]
        for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
        if gpu.isHeterogeneousWorlds {
            enc.setBuffer(gpu.bModel["worldDofStart"]!, offset: 0, index: 26)
            enc.setBuffer(gpu.bModel["worldArtStart"]!, offset: 0, index: 27)
        }
        let solveWidth = max(32, min(128, (solve.maxTotalThreadsPerThreadgroup / 32) * 32))
        enc.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: solveWidth, height: 1, depth: 1))
    }
}
