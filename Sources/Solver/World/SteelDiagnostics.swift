// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import SteelRefBase
import SteelRefSolver

public struct SteelStageTimings: Sendable, Equatable {
    /// Build from labeled encoder intervals; unknown labels are ignored.
    init(stages: [(label: String, seconds: Double)], total: Double) {
        for (label, seconds) in stages {
            switch label {
            case "Steel dynamics": fusedDynamicsMassFactor += seconds
            case "Steel contacts": contactProduction += seconds
            case "Steel row assembly": contactRowAssembly += seconds
            case "Steel response": responseSolve += seconds
            case "Steel warm start": warmStart += seconds
            case "Steel position solve": positionPGS += seconds
            case "Steel warm persistence": warmPersistence += seconds
            case "Steel velocity solve": velocityPGS += seconds
            case "Steel integration": integration += seconds
            default: break
            }
        }
        self.total = total
    }
    /// Metal intentionally fuses forward/inverse dynamics, CRBA, and dense
    /// Cholesky into one per-articulation kernel. This field is nonzero for
    /// that backend because splitting it merely to profile would change the
    /// throughput design being measured.
    public var fusedDynamicsMassFactor: Double = 0
    public var forwardInverseDynamics: Double = 0
    public var massMatrix: Double = 0
    public var factorization: Double = 0
    public var contactProduction: Double = 0
    public var contactRowAssembly: Double = 0
    public var responseSolve: Double = 0
    public var warmStart: Double = 0
    public var positionPGS: Double = 0
    public var warmPersistence: Double = 0
    public var velocityPGS: Double = 0
    public var integration: Double = 0
    public var total: Double = 0

    public init() {}
}

/// Canonical, backend-independent view of one world's completed solver
/// stages. Sparse two-block rows are expanded into the world's dense DOF
/// window only for diagnostics, so CPU and Metal can be compared without
/// exposing either backend's padding or buffer layout.
public struct SteelDebugSnapshot: Sendable {
    public let rowCount: Int
    public let dofCount: Int
    public let rowTypes: [Int32]
    public let rowBlockStarts: [SIMD2<Int32>]
    public let rowBlockWidths: [SIMD2<Int32>]
    public let jacobian: [Float]
    public let response: [Float]
    public let diagonal: [Float]
    public let positionRHS: [Float]
    public let velocityRHS: [Float]
    public let positionImpulses: [Float]
    /// Velocity after the constraint solve, before pose drift and damping.
    /// Use this with the stored Jacobian to evaluate the solved contact law.
    public let constraintVelocities: [Float]
    public let finalVelocities: [Float]
}

private func steelWorldDofRange(_ model: SteelModel, world: Int) -> Range<Int> {
    precondition((0..<model.worldCount).contains(world), "world out of range")
    let articulations = (0..<model.articulationCount).filter {
        Int(model.articulationWorld[$0]) == world
    }
    guard let first = articulations.first, let last = articulations.last else {
        return 0..<0
    }
    let lower = Int(model.articulationDofStart[first])
    let upper = Int(
        model.articulationDofStart[last]
            + model.articulationDofCount[last])
    return lower..<upper
}

extension SteelCPUSolver {
    /// Snapshot after `step` returns. Intended for focused parity tests and
    /// diagnostics, not the simulation hot path.
    public func debugSnapshot(
        state: SteelState,
        world: Int = 0
    ) -> SteelDebugSnapshot {
        state.preconditionLayout(for: model)
        precondition((0..<model.worldCount).contains(world), "world out of range")
        var view = steel_ref_debug_snapshot_view()
        let handle: OpaquePointer? = withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_debug_snapshot_capture(refSolver, pState, Int32(world), &view)
        }
        defer {
            if let handle { steel_ref_debug_snapshot_destroy(handle) }
        }
        let count = Int(view.row_count)
        let dofs = Int(view.dof_count)
        let types: [Int32] = count > 0 && view.row_types != nil
            ? Array(UnsafeBufferPointer(start: view.row_types, count: count)) : []
        var starts: [SIMD2<Int32>] = []
        var widths: [SIMD2<Int32>] = []
        starts.reserveCapacity(count)
        widths.reserveCapacity(count)
        if count > 0, let pStarts = view.row_block_starts, let pWidths = view.row_block_widths {
            for r in 0..<count {
                starts.append(SIMD2(pStarts[r * 2], pStarts[r * 2 + 1]))
                widths.append(SIMD2(pWidths[r * 2], pWidths[r * 2 + 1]))
            }
        }
        let matCount = count * dofs
        let j: [Float] = matCount > 0 && view.jacobian != nil
            ? Array(UnsafeBufferPointer(start: view.jacobian, count: matCount)) : []
        let y: [Float] = matCount > 0 && view.response != nil
            ? Array(UnsafeBufferPointer(start: view.response, count: matCount)) : []
        let diag: [Float] = count > 0 && view.diagonal != nil
            ? Array(UnsafeBufferPointer(start: view.diagonal, count: count)) : []
        let posRhs: [Float] = count > 0 && view.position_rhs != nil
            ? Array(UnsafeBufferPointer(start: view.position_rhs, count: count)) : []
        let velRhs: [Float] = count > 0 && view.velocity_rhs != nil
            ? Array(UnsafeBufferPointer(start: view.velocity_rhs, count: count)) : []
        let posLambda: [Float] = count > 0 && view.position_impulses != nil
            ? Array(UnsafeBufferPointer(start: view.position_impulses, count: count)) : []
        let cVel: [Float] = dofs > 0 && view.constraint_velocities != nil
            ? Array(UnsafeBufferPointer(start: view.constraint_velocities, count: dofs)) : []
        let fVel: [Float] = dofs > 0 && view.final_velocities != nil
            ? Array(UnsafeBufferPointer(start: view.final_velocities, count: dofs)) : []
        return SteelDebugSnapshot(
            rowCount: count, dofCount: dofs,
            rowTypes: types, rowBlockStarts: starts,
            rowBlockWidths: widths, jacobian: j, response: y,
            diagonal: diag, positionRHS: posRhs, velocityRHS: velRhs,
            positionImpulses: posLambda,
            constraintVelocities: cVel, finalVelocities: fVel)
    }
}

extension SteelMetalSolver {
    /// Snapshot after `run` returns (the run already synchronizes its command
    /// buffer). Metal's specialized row blocks are expanded into the same
    /// dense representation as the CPU oracle.
    public func debugSnapshot(world: Int = 0) -> SteelDebugSnapshot {
        let range = steelWorldDofRange(model, world: world)
        let dofs = range.count
        let counts = bRowCount.contents().assumingMemoryBound(to: Int32.self)
        let count = Int(counts[world])
        let globalBase = world * maxRows
        let metadata = bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
        func readFloats(_ buffer: MTLBuffer, slotCount: Int) -> [Float] {
            let floatCount = max(slotCount, 0) * rowStride
            guard floatCount > 0 else { return [] }
            let byteCount = floatCount * MemoryLayout<Float>.stride
            if buffer.storageMode == .private {
                guard let staging = device.makeBuffer(length: byteCount, options: .storageModeShared),
                      let cmd = queue.makeCommandBuffer()
                else { return [Float](repeating: 0, count: floatCount) }
                syncSparseMappings(to: cmd)
                guard let blit = cmd.makeBlitCommandEncoder() else {
                    return [Float](repeating: 0, count: floatCount)
                }
                blit.copy(from: buffer, sourceOffset: 0, to: staging, destinationOffset: 0, size: byteCount)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                let ptr = staging.contents().assumingMemoryBound(to: Float.self)
                return Array(UnsafeBufferPointer(start: ptr, count: floatCount))
            }
            let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: ptr, count: floatCount))
        }
        let compactBase = usesCompactRows ? Int(counts[4 * model.worldCount + 2 + world]) : 0
        let compactTotal = usesCompactRows ? Int(counts[4 * model.worldCount + 2 + model.worldCount]) : 0
        let rowJ = readFloats(bRowJ, slotCount: max(count, 0) * model.worldCount)
        let rowY = readFloats(bRowY, slotCount: usesCompactRows ? compactTotal : max(count, 0) * model.worldCount)
        let rowType = bRowType.contents().assumingMemoryBound(to: Int32.self)
        let diag = bRowDiag.contents().assumingMemoryBound(to: Float.self)
        let rhs = bRowRhs.contents().assumingMemoryBound(to: Float.self)
        let rhsU = bRowRhsU.contents().assumingMemoryBound(to: Float.self)
        let positionLambda = bPositionLambda.contents()
            .assumingMemoryBound(to: Float.self)
        let constraintVelocity = bVOut.contents().assumingMemoryBound(to: Float.self)
        let qd = bQd.contents().assumingMemoryBound(to: Float.self)

        var types: [Int32] = []
        var starts: [SIMD2<Int32>] = []
        var widths: [SIMD2<Int32>] = []
        var j = [Float](repeating: 0, count: count * dofs)
        var y = j
        types.reserveCapacity(count)
        starts.reserveCapacity(count)
        widths.reserveCapacity(count)
        for row in 0..<count {
            let global = globalBase + row
            let slotIndex = row * model.worldCount + world
            let ySlotIndex = usesCompactRows ? (compactBase + row) : slotIndex
            let meta = global * 8
            let rowStarts = SIMD2(metadata[meta], metadata[meta + 2])
            let rowWidths = SIMD2(metadata[meta + 1], metadata[meta + 3])
            starts.append(rowStarts)
            widths.append(rowWidths)
            types.append(rowType[global])
            for slot in 0..<2 {
                let width = Int(rowWidths[slot])
                let start = Int(rowStarts[slot])
                guard width > 0 else { continue }
                let sourceBase = slotIndex * rowStride + slot * rowBlockDofs
                let ySourceBase = ySlotIndex * rowStride + slot * rowBlockDofs
                let targetBase = row * dofs + start - range.lowerBound
                for k in 0..<width
                where targetBase + k >= row * dofs
                    && targetBase + k < (row + 1) * dofs
                {
                    j[targetBase + k] = rowJ[sourceBase + k]
                    if !factorRows { y[targetBase + k] = rowY[ySourceBase + k] }
                }
            }
            if factorRows {
                // (value, world dof) entries of z.
                let entries = Int(metadata[meta + 7])
                for e in 0..<entries {
                    let value = rowY[ySlotIndex * rowStride + 2 * e]
                    let dof = Int(rowY[ySlotIndex * rowStride + 2 * e + 1].bitPattern)
                    y[row * dofs + dof] = value
                }
            }
        }
        if factorRows {
            // z = L^-T J^T (H = L^T L); the response is M^-1 J^T = L^-1 z, per articulation block.
            let factor = bL.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<count {
                for slot in 0..<2 {
                    let width = Int(widths[row][slot])
                    let start = Int(starts[row][slot])
                    guard width > 0 else { continue }
                    guard let art = model.articulationDofStart.indices.first(where: {
                        model.articulationDofStart[$0] == Int32(start)
                            && Int(model.articulationDofCount[$0]) == width
                    })
                    else { preconditionFailure("a row block is its articulation's block") }
                    let n = width
                    let lBase = artLStartHost[art]
                    let base = row * dofs + start - range.lowerBound
                    for k in 0..<n {
                        var sum = y[base + k]
                        for i in 0..<k { sum -= factor[lBase + k * n + i] * y[base + i] }
                        y[base + k] = sum / factor[lBase + k * n + k]
                    }
                }
            }
        }
        return SteelDebugSnapshot(
            rowCount: count, dofCount: dofs,
            rowTypes: types, rowBlockStarts: starts,
            rowBlockWidths: widths, jacobian: j, response: y,
            diagonal: (0..<count).map { diag[globalBase + $0] },
            positionRHS: (0..<count).map { rhs[globalBase + $0] },
            velocityRHS: (0..<count).map { rhsU[globalBase + $0] },
            positionImpulses: (0..<count).map {
                positionLambda[globalBase + $0]
            },
            constraintVelocities: range.map { constraintVelocity[$0] },
            finalVelocities: range.map { qd[$0] })
    }
}

/// Active status of optional solver optimizations and contact paths, with explicit reasons
/// whenever a feature is inactive so solver downgrades are never silent.
public struct SteelSolverActiveFeatures: Equatable, Sendable {
    public struct FeatureStatus: Equatable, Sendable {
        public let active: Bool
        public let disabledReason: String?

        public init(active: Bool, disabledReason: String? = nil) {
            self.active = active
            self.disabledReason = disabledReason
        }
    }

    /// GPU pinch-block APG solver for opposed grasps.
    public let pinchBlocks: FeatureStatus
    /// Human-readable descriptions of features that were requested or eligible by default
    /// but disabled due to solver option or scene topology interactions.
    public let downgrades: [String]

    public init(
        pinchBlocks: FeatureStatus,
        downgrades: [String]
    ) {
        self.pinchBlocks = pinchBlocks
        self.downgrades = downgrades
    }
}

private func steelEvaluateSerialActiveFeatures(
    options: SteelOptions,
    pinchBlocksActive: Bool,
    pinchBlocksInactiveReason: String?
) -> SteelSolverActiveFeatures {
    var downgrades: [String] = []
    let pinchStatus = SteelSolverActiveFeatures.FeatureStatus(
        active: pinchBlocksActive,
        disabledReason: pinchBlocksActive ? nil : pinchBlocksInactiveReason
    )
    if options.pinchBlocks && !pinchStatus.active, let reason = pinchStatus.disabledReason {
        downgrades.append("pinchBlocks: \(reason)")
    }
    return SteelSolverActiveFeatures(
        pinchBlocks: pinchStatus,
        downgrades: downgrades
    )
}

extension SteelMetalSolver {
    /// Current active status of optional solver features and any option/topology downgrades.
    public var activeFeatures: SteelSolverActiveFeatures {
        steelEvaluateSerialActiveFeatures(
            options: options,
            pinchBlocksActive: pinchBlocks != nil,
            pinchBlocksInactiveReason: pinchBlocksInactiveReason
        )
    }
}

extension SteelCPUSolver {
    /// Current active status of optional solver features and any option/topology downgrades.
    public var activeFeatures: SteelSolverActiveFeatures {
        steelEvaluateSerialActiveFeatures(
            options: options,
            pinchBlocksActive: options.pinchBlocks && pinchBlocksInactiveReason == nil,
            pinchBlocksInactiveReason: options.pinchBlocks
                ? pinchBlocksInactiveReason
                : "disabled by SteelOptions.pinchBlocks = false"
        )
    }
}
