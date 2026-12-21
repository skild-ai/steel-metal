// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Utils

/// Metal GPU backend for the coupled sparse direct loop-closure solver
/// (`K = H + J_c^T W J_c`) with `closure_direct_contacts="sweep"` contact coupling.
final class SteelMetalClosureDirect {
    private struct ClosureDirectParamsGPU {
        var eps: Float
        var pivotFloor: Float
        var pivotShift: Float
        var nsolve: UInt32
        var responseRefinements: UInt32
        var instanceCount: UInt32
        var simdGroupsPerTG: UInt32
        var tgStride: UInt32
        var useTG: UInt32
        var parallelSweep: UInt32 = 0
    }

    private struct PlanGPU {
        var n: Int32
        var naMax: Int32
        var nnz: Int32
        var supernodeCount: Int32
        var levelCount: Int32
        var closureCount: Int32
        var maxSupport: Int32
        var pad: Int32 = 0

        var ancestorsOff: Int32
        var naOff: Int32
        var permOff: Int32
        var ipermOff: Int32

        var snC0Off: Int32
        var snWOff: Int32
        var snQOff: Int32
        var lvlSnOff: Int32
        var lvlStartOff: Int32

        var colOffOff: Int32
        var rowIdxOff: Int32
        var updStartOff: Int32
        var pairsOff: Int32
        var relOff: Int32

        var rowPtrOff: Int32
        var rowColOff: Int32
        var rowEntOff: Int32

        var hIdxOff: Int32
        var asmPtrOff: Int32
        var asmRecOff: Int32

        var gPtrOff: Int32
        var gListOff: Int32
        var hPtrOff: Int32
        var hListOff: Int32

        var supStartOff: Int32
        var supDofOff: Int32
    }

    private struct InstanceGPU {
        var articulation: Int32
        var world: Int32
        var dofStart: Int32
        var dofCount: Int32

        var planIndex: Int32
        var closureListOff: Int32
        var closureCount: Int32
        var rowTrackOff: Int32

        var haOff: Int32
        var lOff: Int32
        var scaledJOff: Int32
        var sqrtWOff: Int32

        var qOff: Int32
        var initLambdaOff: Int32
        var vClosureOff: Int32
        var vecOff: Int32

        var zOff: Int32
        var shiftedOff: Int32
        var pad1: Int32 = 0
        var pad2: Int32 = 0
    }

    /// Maximum looped-articulation instance count that uses the latency-oriented parallel
    /// Step 7 row sweep for the register-resident 1-thread kernel (`n <= 8`).
    private static let parallelSweepMaxThreadInstances = 16
    /// Maximum looped-articulation instance count and L2 workspace budget for the parallel
    /// Step 7 row sweep on the cooperative SIMD-group kernel (`n > 8`). Above either bound,
    /// Step 7 stays fused inside `steel_closure_direct_solve` (throughput path).
    private static let parallelSweepMaxCoopInstances = 512
    private static let parallelSweepMaxL2Bytes = 4 * 1024 * 1024

    let modelPlan: SteelClosureDirectModelPlan
    var hasUnfactoredClosures: Bool { modelPlan.isFactoredClosure.contains(false) }
    private let solvePipeline: MTLComputePipelineState
    private let sweepRowsPipeline: MTLComputePipelineState
    private let reactionPipeline: MTLComputePipelineState
    private let useThreadSolveKernel: Bool
    private let useThreadReactionKernel: Bool
    private let useParallelSweep: Bool
    private let sweepTGBytes: Int

    private let bPlans: MTLBuffer
    private let bInstances: MTLBuffer
    private let bPlanInts: MTLBuffer
    private let bPlanPairs: MTLBuffer
    private let bPlanAsmRec: MTLBuffer
    private let bPlanVec2: MTLBuffer
    private let bInstanceClosures: MTLBuffer
    private let bClosureOwner: MTLBuffer
    private let bWork: MTLBuffer
    private let bRowTrack: MTLBuffer
    private let bSweepArgs: MTLBuffer
    private let responseRefinements: Int

    private let solveSimdGroupsPerTG: Int
    private let solveTGStrideFloats: Int
    private let solveUseTGFlags: UInt32
    private let solveTGBytes: Int

    private let reactSimdGroupsPerTG: Int
    private let reactTGStrideFloats: Int
    private let reactUseTG: Bool
    private let reactTGBytes: Int

    init(
        device: MTLDevice,
        library: MTLLibrary,
        modelPlan: SteelClosureDirectModelPlan,
        maxRowsPerWorld: Int,
        options: SteelOptions
    ) throws {
        self.modelPlan = modelPlan
        self.responseRefinements = options.closureDirectResponseRefinements
        let maxPlanN = modelPlan.plans.map(\.n).max() ?? 0
        let maxPlanNNZ = modelPlan.plans.map(\.nnz).max() ?? 0
        let maxPlanHa = modelPlan.plans.map { $0.n * $0.naMax }.max() ?? 0
        // 1-thread-per-articulation register-resident path wins 4-5x for small/medium linkages
        // (n <= 8, nnz <= 36); larger mechanisms use the 32-lane SIMD-group TG-SRAM kernel.
        self.useThreadSolveKernel = maxPlanN <= 8 && maxPlanNNZ <= 36 && maxPlanHa <= 64
        self.useThreadReactionKernel = maxPlanN <= 32

        self.solvePipeline = try device.makeLabeledPipeline(
            library.makeFunction(name: useThreadSolveKernel ? "steel_closure_direct_solve_thread" : "steel_closure_direct_solve")!)
        self.sweepRowsPipeline = try device.makeLabeledPipeline(
            library.makeFunction(name: "steel_closure_direct_sweep_rows")!)
        self.reactionPipeline = try device.makeLabeledPipeline(
            library.makeFunction(name: useThreadReactionKernel ? "steel_closure_direct_reaction_thread" : "steel_closure_direct_reaction")!)

        func upload<T>(_ array: [T], label: String) throws -> MTLBuffer {
            let bytes = max(array.count * MemoryLayout<T>.stride, 16)
            BufferLedger.record(label, bytes: bytes)
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: bytes)
            }
            if !array.isEmpty {
                _ = array.withUnsafeBytes { raw in
                    memcpy(buf.contents(), raw.baseAddress!, raw.count)
                }
            } else {
                memset(buf.contents(), 0, bytes)
            }
            return buf
        }

        // Pack shared symbolic plans.
        var planInts: [Int32] = []
        var planPairs: [SIMD4<Int32>] = []
        var planAsmRec: [SIMD4<Int32>] = []
        var planVec2: [SIMD2<Int32>] = []
        var planDescs: [PlanGPU] = []
        planDescs.reserveCapacity(modelPlan.plans.count)

        @inline(__always) func appendInts(_ src: [Int32]) -> Int32 {
            let off = Int32(planInts.count)
            planInts.append(contentsOf: src)
            return off
        }

        for p in modelPlan.plans {
            let ancestorsOff = appendInts(p.ancestors)
            let naOff = appendInts(p.na)
            let permOff = appendInts(p.perm)
            let ipermOff = appendInts(p.iperm)
            let snC0Off = appendInts(p.snC0)
            let snWOff = appendInts(p.snW)
            let snQOff = appendInts(p.snQ)
            let lvlSnOff = appendInts(p.lvlSn)
            let lvlStartOff = appendInts(p.lvlStart)
            let colOffOff = appendInts(p.colOff)
            let rowIdxOff = appendInts(p.rowIdx)
            let updStartOff = appendInts(p.updStart)
            let pairsOff = Int32(planPairs.count)
            planPairs.append(contentsOf: p.pairs)
            let relOff = appendInts(p.rel)
            let rowPtrOff = appendInts(p.rowPtr)
            let rowColOff = appendInts(p.rowCol)
            let rowEntOff = appendInts(p.rowEnt)
            let hIdxOff = appendInts(p.hIdx)
            let asmPtrOff = appendInts(p.asmPtr)
            let asmRecOff = Int32(planAsmRec.count)
            for rec in p.asmRec {
                planAsmRec.append(SIMD4(rec.x, rec.y, rec.z, 0))
            }
            let gPtrOff = appendInts(p.gPtr)
            let gListOff = Int32(planVec2.count)
            planVec2.append(contentsOf: p.gList)
            let hPtrOff = appendInts(p.hPtr)
            let hListOff = Int32(planVec2.count)
            planVec2.append(contentsOf: p.hList)

            var supStart: [Int32] = [0]
            var supDof: [Int32] = []
            for sup in p.supports {
                supDof.append(contentsOf: sup)
                supStart.append(Int32(supDof.count))
            }
            let supStartOff = appendInts(supStart)
            let supDofOff = appendInts(supDof)

            planDescs.append(PlanGPU(
                n: Int32(p.n), naMax: Int32(p.naMax), nnz: Int32(p.nnz),
                supernodeCount: Int32(p.supernodeCount), levelCount: Int32(p.levelCount),
                closureCount: Int32(p.supports.count), maxSupport: Int32(p.maxSupport),
                ancestorsOff: ancestorsOff, naOff: naOff, permOff: permOff, ipermOff: ipermOff,
                snC0Off: snC0Off, snWOff: snWOff, snQOff: snQOff, lvlSnOff: lvlSnOff, lvlStartOff: lvlStartOff,
                colOffOff: colOffOff, rowIdxOff: rowIdxOff, updStartOff: updStartOff, pairsOff: pairsOff, relOff: relOff,
                rowPtrOff: rowPtrOff, rowColOff: rowColOff, rowEntOff: rowEntOff,
                hIdxOff: hIdxOff, asmPtrOff: asmPtrOff, asmRecOff: asmRecOff,
                gPtrOff: gPtrOff, gListOff: gListOff, hPtrOff: hPtrOff, hListOff: hListOff,
                supStartOff: supStartOff, supDofOff: supDofOff))
        }

        // Pack per-instance descriptors and lay out compact float/int workspace.
        var instanceClosures: [Int32] = []
        var closureOwner = [SIMD2<Int32>](
            repeating: SIMD2<Int32>(-1, -1), count: max(modelPlan.isFactoredClosure.count, 1))
        var instanceDescs: [InstanceGPU] = []
        instanceDescs.reserveCapacity(modelPlan.instances.count)
        var workFloats = 0
        var trackInts = 0

        for (instIdx, inst) in modelPlan.instances.enumerated() {
            let p = modelPlan.plans[inst.planIndex]
            let clOff = Int32(instanceClosures.count)
            for (kl, c) in inst.closureIndices.enumerated() {
                if c >= 0 && c < closureOwner.count {
                    closureOwner[c] = SIMD2<Int32>(Int32(instIdx), Int32(kl))
                }
            }
            instanceClosures.append(contentsOf: inst.closureIndices.map(Int32.init))
            let rowTrackOff = Int32(trackInts)
            trackInts += inst.closureIndices.count * 2 + 1

            let haOff = Int32(workFloats); workFloats += p.n * p.naMax
            let lOff = Int32(workFloats); workFloats += p.nnz
            let scaledJOff = Int32(workFloats); workFloats += inst.closureIndices.count * 6 * p.maxSupport
            let sqrtWOff = Int32(workFloats); workFloats += inst.closureIndices.count * 6
            let qOff = Int32(workFloats); workFloats += inst.closureIndices.count * 6
            let initLambdaOff = Int32(workFloats); workFloats += inst.closureIndices.count * 6
            let vClosureOff = Int32(workFloats); workFloats += p.n
            let vecOff = Int32(workFloats); workFloats += 5 * p.n
            let zOff: Int32
            if options.closureDirectResponseRefinements > 0 {
                zOff = Int32(workFloats)
                workFloats += maxRowsPerWorld * p.n
            } else {
                zOff = 0
            }
            let shiftedOff = Int32(workFloats); workFloats += 1

            instanceDescs.append(InstanceGPU(
                articulation: Int32(inst.articulation),
                world: Int32(inst.world),
                dofStart: Int32(inst.dofStart),
                dofCount: Int32(inst.dofCount),
                planIndex: Int32(inst.planIndex),
                closureListOff: clOff,
                closureCount: Int32(inst.closureIndices.count),
                rowTrackOff: rowTrackOff,
                haOff: haOff, lOff: lOff, scaledJOff: scaledJOff, sqrtWOff: sqrtWOff,
                qOff: qOff, initLambdaOff: initLambdaOff, vClosureOff: vClosureOff, vecOff: vecOff,
                zOff: zOff, shiftedOff: shiftedOff))
        }

        self.bPlans = try upload(planDescs, label: "closure direct plans")
        self.bInstances = try upload(instanceDescs, label: "closure direct instances")
        self.bPlanInts = try upload(planInts, label: "closure direct plan ints")
        self.bPlanPairs = try upload(planPairs, label: "closure direct plan pairs")
        self.bPlanAsmRec = try upload(planAsmRec, label: "closure direct plan asm")
        self.bPlanVec2 = try upload(planVec2, label: "closure direct plan vec2")
        self.bInstanceClosures = try upload(instanceClosures, label: "closure direct instance closures")
        self.bClosureOwner = try upload(closureOwner, label: "closure direct closure owner")

        let workBytes = max(workFloats * MemoryLayout<Float>.stride, 16)
        BufferLedger.record("closure direct workspace", bytes: workBytes)
        guard let wb = device.makeBuffer(length: workBytes, options: .storageModePrivate) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "closure direct workspace", bytes: workBytes)
        }
        self.bWork = wb

        let trackBytes = max(trackInts * MemoryLayout<Int32>.stride, 16)
        BufferLedger.record("closure direct row track", bytes: trackBytes)
        guard let tb = device.makeBuffer(length: trackBytes, options: .storageModePrivate) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "closure direct row track", bytes: trackBytes)
        }
        self.bRowTrack = tb

        let sweepInit: [UInt32] = [0, UInt32(modelPlan.instances.count), 1, 0]
        self.bSweepArgs = try upload(sweepInit, label: "closure direct sweep args")

        // Size on-chip threadgroup SRAM for hot per-instance working arrays:
        // Ha (n*naMax) + L (nnz, or max(nnz, n*n) when artL staging fits) + 5*n vectors
        // + optional scaledJ/sqrtW/Q closure staging (useTG bit 4) when it fits in 32 KB.
        // Cap multi-SIMD-group TG footprint at 16 KB so multiple TGs stay resident per core.
        let tgMaxBytes = min(Int(device.maxThreadgroupMemoryLength), 32_768)
        let tgMultiBudgetBytes = min(tgMaxBytes, 16_384)
        let maxSolveFloatsFull = modelPlan.instances.map { inst -> Int in
            let p = modelPlan.plans[inst.planIndex]
            let base = p.n * p.naMax + max(p.n * p.n, p.nnz + 5 * p.n)
            return base + inst.closureIndices.count * 6 * (p.maxSupport + 2)
        }.max() ?? 0
        let maxSolveFloatsStaged = modelPlan.plans.map { p in
            p.n * p.naMax + max(p.n * p.n, p.nnz + 5 * p.n)
        }.max() ?? 0
        let maxSolveFloatsSparse = modelPlan.plans.map { p in
            p.n * p.naMax + p.nnz + 5 * p.n
        }.max() ?? 0
        let solveStrideFull = (maxSolveFloatsFull + 3) & ~3
        let solveStrideStaged = (maxSolveFloatsStaged + 3) & ~3
        let solveStrideSparse = (maxSolveFloatsSparse + 3) & ~3
        let fullBytes = solveStrideFull * MemoryLayout<Float>.stride
        let stagedBytes = solveStrideStaged * MemoryLayout<Float>.stride
        let sparseBytes = solveStrideSparse * MemoryLayout<Float>.stride
        if fullBytes > 0 && fullBytes * 4 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 4
            self.solveTGStrideFloats = solveStrideFull
            self.solveUseTGFlags = 7 // TG SRAM + stage artL + stage scaledJ/sqrtW/Q
            self.solveTGBytes = fullBytes * 4
        } else if fullBytes > 0 && fullBytes * 2 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 2
            self.solveTGStrideFloats = solveStrideFull
            self.solveUseTGFlags = 7
            self.solveTGBytes = fullBytes * 2
        } else if fullBytes > 0 && fullBytes <= tgMaxBytes && modelPlan.instances.count <= 4 {
            self.solveSimdGroupsPerTG = 1
            self.solveTGStrideFloats = solveStrideFull
            self.solveUseTGFlags = 7
            self.solveTGBytes = fullBytes
        } else if stagedBytes > 0 && stagedBytes * 4 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 4
            self.solveTGStrideFloats = solveStrideStaged
            self.solveUseTGFlags = 3 // TG SRAM + stage artL in TG
            self.solveTGBytes = stagedBytes * 4
        } else if stagedBytes > 0 && stagedBytes * 2 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 2
            self.solveTGStrideFloats = solveStrideStaged
            self.solveUseTGFlags = 3
            self.solveTGBytes = stagedBytes * 2
        } else if stagedBytes > 0 && stagedBytes <= tgMaxBytes {
            self.solveSimdGroupsPerTG = 1
            self.solveTGStrideFloats = solveStrideStaged
            self.solveUseTGFlags = 3
            self.solveTGBytes = stagedBytes
        } else if sparseBytes > 0 && sparseBytes * 4 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 4
            self.solveTGStrideFloats = solveStrideSparse
            self.solveUseTGFlags = 1 // TG SRAM, stream artL from L2
            self.solveTGBytes = sparseBytes * 4
        } else if sparseBytes > 0 && sparseBytes * 2 <= tgMultiBudgetBytes {
            self.solveSimdGroupsPerTG = 2
            self.solveTGStrideFloats = solveStrideSparse
            self.solveUseTGFlags = 1
            self.solveTGBytes = sparseBytes * 2
        } else if sparseBytes > 0 && sparseBytes <= tgMaxBytes {
            self.solveSimdGroupsPerTG = 1
            self.solveTGStrideFloats = solveStrideSparse
            self.solveUseTGFlags = 1
            self.solveTGBytes = sparseBytes
        } else {
            self.solveSimdGroupsPerTG = 1
            self.solveTGStrideFloats = 0
            self.solveUseTGFlags = 0
            self.solveTGBytes = 16
        }

        let maxN = modelPlan.plans.map(\.n).max() ?? 0
        let sweepFloats = ((3 * maxN) + 3) & ~3
        let sweepBytes = max(sweepFloats * MemoryLayout<Float>.stride, 16)
        let sweepFactorBytes = modelPlan.instances.reduce(0) { acc, inst in
            let p = modelPlan.plans[inst.planIndex]
            return acc + (p.n * p.naMax + p.nnz + p.n + 1) * MemoryLayout<Float>.stride
        }
        if useThreadSolveKernel {
            self.useParallelSweep = modelPlan.instances.count <= Self.parallelSweepMaxThreadInstances
                && sweepBytes <= tgMaxBytes
        } else {
            self.useParallelSweep = modelPlan.instances.count <= Self.parallelSweepMaxCoopInstances
                && sweepFactorBytes <= Self.parallelSweepMaxL2Bytes
                && sweepBytes <= tgMaxBytes
        }
        self.sweepTGBytes = sweepBytes

        let reactStride = (maxN + 3) & ~3
        let reactPerInstBytes = reactStride * MemoryLayout<Float>.stride
        if reactPerInstBytes > 0 && reactPerInstBytes * 4 <= tgMultiBudgetBytes {
            self.reactSimdGroupsPerTG = 4
            self.reactTGStrideFloats = reactStride
            self.reactUseTG = true
            self.reactTGBytes = reactPerInstBytes * 4
        } else if reactPerInstBytes > 0 && reactPerInstBytes <= tgMaxBytes {
            self.reactSimdGroupsPerTG = 1
            self.reactTGStrideFloats = reactStride
            self.reactUseTG = true
            self.reactTGBytes = reactPerInstBytes
        } else {
            self.reactSimdGroupsPerTG = 1
            self.reactTGStrideFloats = 0
            self.reactUseTG = false
            self.reactTGBytes = 16
        }
    }

    private func makeParams(
        options: SteelOptions,
        simdGroupsPerTG: Int,
        tgStrideFloats: Int,
        useTGFlags: UInt32,
        skipSweep: Bool = false
    ) -> ClosureDirectParamsGPU {
        let eps = options.closureDirectEps
        let pivotFloor = options.effectiveClosureDirectPivotFloor
        return ClosureDirectParamsGPU(
            eps: eps,
            pivotFloor: pivotFloor,
            pivotShift: options.closureDirectPivotShift,
            nsolve: UInt32(max(1, 1 + options.closureDirectRefinements)),
            responseRefinements: UInt32(max(0, responseRefinements)),
            instanceCount: UInt32(modelPlan.instances.count),
            simdGroupsPerTG: UInt32(simdGroupsPerTG),
            tgStride: UInt32(tgStrideFloats),
            useTG: useTGFlags,
            parallelSweep: skipSweep ? 2 : (useParallelSweep ? 1 : 0))
    }

    func encodeSolve(
        _ solver: SteelMetalSolver,
        _ enc: MTLComputeCommandEncoder,
        params: inout SteelMetalSolver.Params,
        rhs: MTLBuffer,
        skipSweep: Bool = false
    ) {
        var cp = makeParams(
            options: solver.options,
            simdGroupsPerTG: solveSimdGroupsPerTG,
            tgStrideFloats: solveTGStrideFloats,
            useTGFlags: solveUseTGFlags,
            skipSweep: skipSweep)
        enc.setComputePipelineState(solvePipeline)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<ClosureDirectParamsGPU>.stride, index: 1)
        let buffers: [MTLBuffer] = [
            bPlans, bInstances, bPlanInts, bPlanPairs, bPlanAsmRec, bPlanVec2, bInstanceClosures,
            solver.bModel["artLStart"]!, solver.bL, solver.bRowCount, solver.bRowType, solver.bRowBlockMeta,
            solver.bRowJ, solver.bRowY, solver.bRowDiag, rhs, solver.bRowLambda, solver.bVOut,
            solver.bClosureFactors, bWork, bRowTrack, bSweepArgs, bClosureOwner,
        ]
        for (i, b) in buffers.enumerated() {
            enc.setBuffer(b, offset: 0, index: i + 2)
        }
        if useThreadSolveKernel {
            let tgSize = min(64, max(32, solvePipeline.threadExecutionWidth))
            let tgCount = (modelPlan.instances.count + tgSize - 1) / tgSize
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
        } else {
            enc.setThreadgroupMemoryLength(solveTGBytes, index: 0)
            let tgCount = (modelPlan.instances.count + solveSimdGroupsPerTG - 1) / solveSimdGroupsPerTG
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: solveSimdGroupsPerTG * 32, height: 1, depth: 1))
        }
        if useParallelSweep && !skipSweep {
            enc.setComputePipelineState(sweepRowsPipeline)
            enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            enc.setBytes(&cp, length: MemoryLayout<ClosureDirectParamsGPU>.stride, index: 1)
            let sweepBuffers: [MTLBuffer] = [
                bPlans, bInstances, bPlanInts, bPlanVec2,
                solver.bRowCount, solver.bRowType, solver.bRowBlockMeta,
                solver.bRowJ, solver.bRowY, solver.bRowDiag, bWork, bRowTrack, bClosureOwner,
            ]
            for (i, b) in sweepBuffers.enumerated() {
                enc.setBuffer(b, offset: 0, index: i + 2)
            }
            enc.setThreadgroupMemoryLength(sweepTGBytes, index: 0)
            enc.dispatchThreadgroups(
                indirectBuffer: bSweepArgs,
                indirectBufferOffset: 0,
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
    }

    func encodeReaction(
        _ solver: SteelMetalSolver,
        _ enc: MTLComputeCommandEncoder,
        params: inout SteelMetalSolver.Params
    ) {
        var cp = makeParams(
            options: solver.options,
            simdGroupsPerTG: reactSimdGroupsPerTG,
            tgStrideFloats: reactTGStrideFloats,
            useTGFlags: reactUseTG ? 1 : 0)
        enc.setComputePipelineState(reactionPipeline)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<ClosureDirectParamsGPU>.stride, index: 1)
        let buffers: [MTLBuffer] = [
            bPlans, bInstances, bPlanInts,
            solver.bRowCount, solver.bRowType, solver.bRowBlockMeta,
            solver.bRowLambda, solver.bVOut, bWork, bRowTrack, bSweepArgs, bClosureOwner,
        ]
        for (i, b) in buffers.enumerated() {
            enc.setBuffer(b, offset: 0, index: i + 2)
        }
        if useThreadReactionKernel {
            let tgSize = min(64, max(32, reactionPipeline.threadExecutionWidth))
            let tgCount = (modelPlan.instances.count + tgSize - 1) / tgSize
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
        } else {
            enc.setThreadgroupMemoryLength(reactTGBytes, index: 0)
            let tgCount = (modelPlan.instances.count + reactSimdGroupsPerTG - 1) / reactSimdGroupsPerTG
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: reactSimdGroupsPerTG * 32, height: 1, depth: 1))
        }
    }
}
