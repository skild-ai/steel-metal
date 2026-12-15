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
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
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
        var pad0: Int32 = 0
        var pad1: Int32 = 0
        var pad2: Int32 = 0
    }

    let modelPlan: SteelClosureDirectModelPlan
    private let solvePipeline: MTLComputePipelineState
    private let reactionPipeline: MTLComputePipelineState

    private let bPlans: MTLBuffer
    private let bInstances: MTLBuffer
    private let bPlanInts: MTLBuffer
    private let bPlanPairs: MTLBuffer
    private let bPlanAsmRec: MTLBuffer
    private let bPlanVec2: MTLBuffer
    private let bInstanceClosures: MTLBuffer
    private let bWork: MTLBuffer
    private let bRowTrack: MTLBuffer
    private let responseRefinements: Int

    init(
        device: MTLDevice,
        library: MTLLibrary,
        modelPlan: SteelClosureDirectModelPlan,
        maxRowsPerWorld: Int,
        options: SteelOptions
    ) throws {
        self.modelPlan = modelPlan
        self.responseRefinements = options.closureDirectResponseRefinements

        self.solvePipeline = try device.makeLabeledPipeline(library.makeFunction(name: "steel_closure_direct_solve")!)
        self.reactionPipeline = try device.makeLabeledPipeline(library.makeFunction(name: "steel_closure_direct_reaction")!)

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
        var instanceDescs: [InstanceGPU] = []
        instanceDescs.reserveCapacity(modelPlan.instances.count)
        var workFloats = 0
        var trackInts = 0

        for inst in modelPlan.instances {
            let p = modelPlan.plans[inst.planIndex]
            let clOff = Int32(instanceClosures.count)
            instanceClosures.append(contentsOf: inst.closureIndices.map(Int32.init))
            let rowTrackOff = Int32(trackInts)
            trackInts += inst.closureIndices.count * 2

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
                zOff: zOff))
        }

        self.bPlans = try upload(planDescs, label: "closure direct plans")
        self.bInstances = try upload(instanceDescs, label: "closure direct instances")
        self.bPlanInts = try upload(planInts, label: "closure direct plan ints")
        self.bPlanPairs = try upload(planPairs, label: "closure direct plan pairs")
        self.bPlanAsmRec = try upload(planAsmRec, label: "closure direct plan asm")
        self.bPlanVec2 = try upload(planVec2, label: "closure direct plan vec2")
        self.bInstanceClosures = try upload(instanceClosures, label: "closure direct instance closures")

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
    }

    private func makeParams(options: SteelOptions) -> ClosureDirectParamsGPU {
        let eps = options.closureDirectEps
        let pivotFloor = 1.0e-4 * min(1.0, eps / 1.0e-3)
        return ClosureDirectParamsGPU(
            eps: eps,
            pivotFloor: pivotFloor,
            pivotShift: options.closureDirectPivotShift,
            nsolve: UInt32(max(1, 1 + options.closureDirectRefinements)),
            responseRefinements: UInt32(max(0, responseRefinements)),
            instanceCount: UInt32(modelPlan.instances.count))
    }

    func encodeSolve(
        _ solver: SteelMetalSolver,
        _ enc: MTLComputeCommandEncoder,
        params: inout SteelMetalSolver.Params,
        rhs: MTLBuffer
    ) {
        var cp = makeParams(options: solver.options)
        enc.setComputePipelineState(solvePipeline)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<ClosureDirectParamsGPU>.stride, index: 1)
        let buffers: [MTLBuffer] = [
            bPlans, bInstances, bPlanInts, bPlanPairs, bPlanAsmRec, bPlanVec2, bInstanceClosures,
            solver.bModel["artLStart"]!, solver.bL, solver.bRowCount, solver.bRowType, solver.bRowBlockMeta,
            solver.bRowJ, solver.bRowY, solver.bRowDiag, rhs, solver.bRowLambda, solver.bVOut,
            solver.bClosureFactors, bWork, bRowTrack,
        ]
        for (i, b) in buffers.enumerated() {
            enc.setBuffer(b, offset: 0, index: i + 2)
        }
        enc.dispatchThreadgroups(
            MTLSize(width: modelPlan.instances.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func encodeReaction(
        _ solver: SteelMetalSolver,
        _ enc: MTLComputeCommandEncoder,
        params: inout SteelMetalSolver.Params
    ) {
        var cp = makeParams(options: solver.options)
        enc.setComputePipelineState(reactionPipeline)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<ClosureDirectParamsGPU>.stride, index: 1)
        let buffers: [MTLBuffer] = [
            bPlans, bInstances, bPlanInts,
            solver.bRowCount, solver.bRowType, solver.bRowBlockMeta,
            solver.bRowLambda, solver.bVOut, bWork, bRowTrack,
        ]
        for (i, b) in buffers.enumerated() {
            enc.setBuffer(b, offset: 0, index: i + 2)
        }
        enc.dispatchThreadgroups(
            MTLSize(width: modelPlan.instances.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
