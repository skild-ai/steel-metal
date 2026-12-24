// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// Self-contained GPU-resident Pinch Block detection and exact Delassus block solve
/// for Steel's immediate contact response (ported from newton#58).
///
/// Activated automatically whenever a world has at least two moving articulations
/// (including free bodies, which are single-body free-root articulations).
/// Worlds without a pinched body early-exit on the GPU with zero CPU/GPU sync.
final class SteelPinchBlocks {
    static let kMax = 64
    static let kg = 16
    static let nb = 3 * kg
    static let gCap = (kMax / kg) * nb * nb

    let detectAndBuild: MTLComputePipelineState
    let solve: MTLComputePipelineState

    let bBlkNg: MTLBuffer
    let bBlkGs: MTLBuffer
    let bBlkGoff: MTLBuffer
    let bBlkRowId: MTLBuffer
    let bBlkMu: MTLBuffer
    let bBlkCreg: MTLBuffer
    let bBlkL: MTLBuffer
    let bBlkG: MTLBuffer
    let bBlkStatus: MTLBuffer
    let bBlkPatchMask: MTLBuffer

    private let worldCount: Int

    init(device: MTLDevice, library: MTLLibrary, worldCount: Int) throws {
        self.worldCount = worldCount
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw SteelConfigurationError.unsupported("missing pinch block kernel \(name)")
            }
            return try device.makeLabeledPipeline(fn)
        }
        detectAndBuild = try pipeline("steel_pinch_detect_and_build")
        solve = try pipeline("steel_pinch_solve")

        func makeZeroBuf(count: Int, stride: Int, label: String, shared: Bool = false) -> MTLBuffer {
            let bytes = max(count * stride, 16)
            let buf = device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)!
            buf.label = label
            if shared { memset(buf.contents(), 0, buf.length) }
            return buf
        }

        let w = max(worldCount, 1)
        bBlkNg = makeZeroBuf(count: w, stride: 4, label: "pinch blkNg", shared: true)
        bBlkGs = makeZeroBuf(count: w * (Self.kMax + 1), stride: 4, label: "pinch blkGs", shared: true)
        bBlkGoff = makeZeroBuf(count: w * (Self.kMax + 1), stride: 4, label: "pinch blkGoff")
        bBlkRowId = makeZeroBuf(count: w * 3 * Self.kMax, stride: 4, label: "pinch blkRowId")
        bBlkMu = makeZeroBuf(count: w * 3 * Self.kMax, stride: 4, label: "pinch blkMu")
        bBlkCreg = makeZeroBuf(count: w * 3 * Self.kMax, stride: 4, label: "pinch blkCreg")
        bBlkL = makeZeroBuf(count: w * Self.kMax, stride: 4, label: "pinch blkL")
        bBlkG = makeZeroBuf(count: w * Self.gCap, stride: 4, label: "pinch blkG")
        bBlkStatus = makeZeroBuf(count: w, stride: 4, label: "pinch blkStatus", shared: true)
        bBlkPatchMask = makeZeroBuf(count: w * 3 * Self.kMax, stride: 8, label: "pinch blkPatchMask")
    }

    /// Number of active pinch blocks detected on the most recent step for `world`.
    func detectedBlockCount(world: Int) -> Int {
        guard world >= 0 && world < worldCount else { return 0 }
        return Int(bBlkNg.contents().assumingMemoryBound(to: Int32.self)[world])
    }

    /// Number of contacts included in pinch blocks on the most recent step for `world`.
    func detectedContactCount(world: Int) -> Int {
        let ng = detectedBlockCount(world: world)
        guard ng > 0 else { return 0 }
        let gs = bBlkGs.contents().assumingMemoryBound(to: Int32.self)
        return Int(gs[world * (Self.kMax + 1) + ng])
    }

    /// Largest single pinch block row count detected on the most recent step for `world`.
    func maxDetectedBlockRows(world: Int) -> Int {
        let ng = detectedBlockCount(world: world)
        guard ng > 0 else { return 0 }
        let gs = bBlkGs.contents().assumingMemoryBound(to: Int32.self)
        let base = world * (Self.kMax + 1)
        var best = 0
        for g in 0..<ng {
            best = max(best, Int(gs[base + g + 1] - gs[base + g]))
        }
        return best
    }

    func encodeDetectAndBuild(_ solver: SteelMetalSolver,
                              _ enc: MTLComputeCommandEncoder,
                              params: inout SteelMetalSolver.Params) {
        enc.setComputePipelineState(detectAndBuild)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBuffer(solver.bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(solver.bRowCount, offset: 0, index: 2)
        enc.setBuffer(solver.bRowJ, offset: 0, index: 3)
        enc.setBuffer(solver.bRowY, offset: 0, index: 4)
        enc.setBuffer(solver.bRowDiag, offset: 0, index: 5)
        enc.setBuffer(solver.bRowType, offset: 0, index: 6)
        enc.setBuffer(solver.bRowParent, offset: 0, index: 7)
        enc.setBuffer(solver.bRowMu, offset: 0, index: 8)
        enc.setBuffer(solver.bRowBodies, offset: 0, index: 9)
        enc.setBuffer(solver.bModel["bodyJoint"]!, offset: 0, index: 10)
        enc.setBuffer(solver.bModel["jointArticulation"]!, offset: 0, index: 11)
        enc.setBuffer(solver.bModel["artRootIsFree"]!, offset: 0, index: 12)
        enc.setBuffer(bBlkNg, offset: 0, index: 13)
        enc.setBuffer(bBlkGs, offset: 0, index: 14)
        enc.setBuffer(bBlkGoff, offset: 0, index: 15)
        enc.setBuffer(bBlkRowId, offset: 0, index: 16)
        enc.setBuffer(bBlkMu, offset: 0, index: 17)
        enc.setBuffer(bBlkCreg, offset: 0, index: 18)
        enc.setBuffer(bBlkL, offset: 0, index: 19)
        enc.setBuffer(bBlkG, offset: 0, index: 20)
        enc.setBuffer(bBlkStatus, offset: 0, index: 21)
        enc.setBuffer(solver.bRowSolveAux, offset: 0, index: 22)
        enc.setBuffer(bBlkPatchMask, offset: 0, index: 23)
        if solver.isHeterogeneousWorlds {
            enc.setBuffer(solver.bModel["worldDofStart"]!, offset: 0, index: 24)
        }
        let worldDofs = max(solver.maxWorldDofs, 1)
        let denseFloats = max(worldDofs, 2 * solver.rowBlockDofs)
        let detectSimdgroups = (4 * denseFloats * 4 <= 8192) ? 4 : 1
        let denseBytes = ((detectSimdgroups * denseFloats * 4) + 15) / 16 * 16
        enc.setThreadgroupMemoryLength(denseBytes, index: 0)
        enc.dispatchThreadgroups(
            MTLSize(width: worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: detectSimdgroups * 32, height: 1, depth: 1))
    }

    func encodeSolve(_ solver: SteelMetalSolver,
                     _ enc: MTLComputeCommandEncoder,
                     params: inout SteelMetalSolver.Params,
                     rhs: MTLBuffer) {
        let worldDofs = solver.maxWorldDofs
        guard worldDofs > 0 else { return }
        enc.setComputePipelineState(solve)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        enc.setBuffer(solver.bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(solver.bRowJ, offset: 0, index: 2)
        enc.setBuffer(solver.bRowY, offset: 0, index: 3)
        enc.setBuffer(rhs, offset: 0, index: 4)
        enc.setBuffer(solver.bRowLambda, offset: 0, index: 5)
        enc.setBuffer(solver.bVOut, offset: 0, index: 6)
        enc.setBuffer(solver.bModel["dofArticulation"]!, offset: 0, index: 7)
        enc.setBuffer(solver.bModel["artDofStart"]!, offset: 0, index: 8)
        enc.setBuffer(solver.bModel["artDofCount"]!, offset: 0, index: 9)
        enc.setBuffer(solver.bModel["artLStart"]!, offset: 0, index: 10)
        enc.setBuffer(solver.bL, offset: 0, index: 11)
        enc.setBuffer(bBlkNg, offset: 0, index: 12)
        enc.setBuffer(bBlkGs, offset: 0, index: 13)
        enc.setBuffer(bBlkGoff, offset: 0, index: 14)
        enc.setBuffer(bBlkRowId, offset: 0, index: 15)
        enc.setBuffer(bBlkMu, offset: 0, index: 16)
        enc.setBuffer(bBlkCreg, offset: 0, index: 17)
        enc.setBuffer(bBlkL, offset: 0, index: 18)
        enc.setBuffer(bBlkG, offset: 0, index: 19)
        enc.setBuffer(bBlkPatchMask, offset: 0, index: 20)
        if solver.isHeterogeneousWorlds {
            enc.setBuffer(solver.bModel["worldDofStart"]!, offset: 0, index: 21)
        }
        let velBytes = ((worldDofs * 4) + 15) / 16 * 16
        enc.setThreadgroupMemoryLength(velBytes, index: 0)
        enc.dispatchThreadgroups(
            MTLSize(width: worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
