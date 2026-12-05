// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// A small persistent state in an otherwise dense step response. Transport
/// maps incoming history to visible state and outgoing history. Local columns
/// describe the new history before composing it with the force kick.
struct SteelStepHistory {
    let slots: Int
    let local, transport, inputs: MTLBuffer

    init(_ solver: SteelMetalSolver, slots: Int) throws {
        self.slots = slots
        let total = solver.model.dofCount, worlds = solver.model.worldCount, n = total / worlds
        func allocate(_ words: Int, _ mode: MTLResourceOptions) throws -> MTLBuffer {
            guard words <= min(Int(UInt32.max), solver.device.maxBufferLength / 4),
                let b = solver.device.makeBuffer(length: words * 4, options: mode)
            else { throw SteelConfigurationError.unsupported("persistent step response exceeds device capacity") }
            return b
        }
        local = try allocate(4 * total * slots, .storageModePrivate)
        transport = try allocate(worlds * slots * (2 * n + slots), .storageModeShared)
        inputs = try allocate(5 * total * slots, .storageModeShared)
    }
}

/// Jacobians of the two solved velocities for constant-mass, affine bilateral
/// systems. The response uses the recorded active rows and their shared coordinates.
final class SteelAffineConstraintResponse {
    let columns: MTLBuffer
    private let recordedStatus: MTLBuffer
    let history: SteelStepHistory?
    private let seedStored, gatherStored: MTLComputePipelineState
    private let seedWorlds, seedRows, seedVelocity, pack: MTLComputePipelineState

    /// Temporary buffers used only while encoding a step on the solver queue.
    /// Response columns and impulse history belong to the individual tape.
    struct Scratch {
        let batch: Int
        let velocity, incoming, impulses, targets, rhs, status, slopes, workspace: MTLBuffer

        init(_ solver: SteelMetalSolver, batch: Int) throws {
            self.batch = batch
            let worlds = solver.model.worldCount, total = solver.model.dofCount
            let rows = worlds * solver.maxRows
            func allocate(_ words: Int) throws -> MTLBuffer {
                let bytes = 4 * words
                guard words <= Int(UInt32.max), bytes <= solver.device.maxBufferLength,
                    let buffer = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
                else { throw SteelMetalRunError.scratchAllocationFailed(name: "constraint response", bytes: bytes) }
                return buffer
            }
            velocity = try allocate(total * batch)
            incoming = try allocate(total * batch)
            impulses = try allocate(rows * batch)
            targets = try allocate(4 * rows * batch)
            rhs = try allocate(rows * batch)
            status = try allocate(worlds * batch)
            slopes = try allocate(8 * rows)
            workspace = try allocate(worlds * SteelConstraintSolutionTape.Pass.adjointWordsPerWorld(solver) * batch)
        }
    }

    let scratch: Scratch

    static func applies(to solver: SteelMetalSolver) -> Bool {
        let m = solver.model
        return solver.articulatedContactResponse == .immediate
            && (!m.closureBodyA.isEmpty || !m.mimicConstraints.isEmpty)
            && m.jointType.allSatisfy { $0 == SteelJointType.fixed.rawValue || $0 == SteelJointType.prismatic.rawValue }
            && !solver.options.sleepEnabled
    }

    init(solver: SteelMetalSolver) throws {
        try solver.enableConstraintPullback()
        guard let library = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        seedWorlds = try pipeline("steel_affine_seed_worlds")
        seedRows = try pipeline("steel_affine_seed_rows")
        seedStored = try pipeline("steel_affine_seed_history")
        gatherStored = try pipeline("steel_affine_gather_history")
        seedVelocity = try pipeline("steel_affine_seed_velocity")
        pack = try pipeline("steel_affine_response_columns")
        let total = solver.model.dofCount, n = total / solver.model.worldCount
        let limit = min(Int(UInt32.max), solver.device.maxBufferLength / 16)
        guard total <= limit / 2 / n,
            let buffer = solver.device.makeBuffer(length: 2 * n * total * 16, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("bilateral response exceeds Metal buffer capacity") }
        columns = buffer
        let slots = solver.options.contactWarmStart ? 6 * solver.model.closureBodyA.count / solver.model.worldCount : 0
        let statusBytes = (2 * n + slots) * solver.model.worldCount * MemoryLayout<Int32>.stride
        guard let statuses = solver.device.makeBuffer(length: statusBytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "affine solve status", bytes: statusBytes)
        }
        recordedStatus = statuses
        let worlds = solver.model.worldCount, capacity = worlds * solver.maxRows
        let constraintWords = worlds * SteelConstraintSolutionTape.Pass.adjointWordsPerWorld(solver)
        let bytesPerSeed = 4 * (worlds + 2 * total + 8 * capacity + constraintWords)
        let batch = min(2 * n + slots, max(1, (4 * 1024 * 1024) / bytesPerSeed))
        if let existing = solver.affineScratch, existing.batch >= batch {
            scratch = existing
        } else {
            scratch = try Scratch(solver, batch: batch)
            solver.affineScratch = scratch
        }
        if slots > 0 {
            history = try SteelStepHistory(solver, slots: slots)
        } else {
            history = nil
        }
    }

    func validate(worlds: Int) throws {
        let codes = UnsafeBufferPointer(start: recordedStatus.contents().assumingMemoryBound(to: Int32.self),
                                        count: recordedStatus.length / MemoryLayout<Int32>.stride)
        if let i = codes.firstIndex(of: -2) {
            throw SteelMetalRunError.executionFailed(status: -2, message: "affine constraint adjoint failed in world \(i % worlds), seed \(i / worlds)")
        }
    }

    func capture(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, solution: SteelConstraintSolutionTape) throws
    {
        guard let first = solution.passes.first else {
            throw SteelConfigurationError.unsupported("missing constraint solution")
        }
        let worlds = first.worlds, rows = first.rows, total = solver.model.dofCount, n = total / worlds
        let capacity = worlds * rows
        let outputs = 2 * n + (history?.slots ?? 0)
        var identities = SIMD2(
            UInt32(history?.slots ?? 0), UInt32(solver.warmPairCapacity * SteelWarmLayout.rowsPerPair))
        let batch = scratch.batch, velocity = scratch.velocity, incoming = scratch.incoming
        let impulses = scratch.impulses, targets = scratch.targets, rhs = scratch.rhs, status = scratch.status
        for offset in stride(from: 0, to: outputs, by: batch) {
            let seeds = min(batch, outputs - offset)
            var p = SIMD4(UInt32(worlds), UInt32(n), UInt32(rows), UInt32(offset))
            func bind(_ buffers: [MTLBuffer]) {
                encoder.setBytes(&p, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 0)
                for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            }
            func velocitySeed(position: Bool) {
                var flag = UInt32(position ? 1 : 0)
                bind([velocity])
                encoder.setBytes(&flag, length: 4, index: 2)
                solver.dispatch(encoder, seedVelocity, threads: total * seeds)
            }
            bind([first.inputs[1], first.inputs[5], status])
            solver.dispatch(encoder, seedWorlds, threads: worlds * seeds)
            encoder.setBuffer(impulses, offset: 0, index: 0)
            encoder.setBuffer(targets, offset: 0, index: 1)
            solver.dispatch(encoder, seedRows, threads: capacity * seeds)
            velocitySeed(position: false)
            for pass in solution.passes.reversed() {
                if pass === first {
                    velocitySeed(position: true)
                    if history != nil {
                        bind([first.inputs[1], first.inputs[0], impulses])
                        encoder.setBytes(&identities, length: 8, index: 4)
                        solver.dispatch(encoder, seedStored, threads: capacity * seeds)
                    }
                }
                try pass.encodePullback(
                    solver: solver, encoder: encoder, velocity: velocity, impulse: impulses,
                    rhs: rhs, status: status, incoming: incoming, seeds: seeds, workspace: scratch.workspace)
                try pass.encodeTargetPullback(
                    solver: solver, encoder: encoder, rhs: rhs, rowInputs: targets, seeds: seeds)
            }
            if let history {
                bind([first.inputs[1], first.inputs[0], impulses])
                encoder.setBytes(&identities, length: 8, index: 4)
                encoder.setBuffer(status, offset: 0, index: 5)
                encoder.setBuffer(history.transport, offset: 0, index: 6)
                solver.dispatch(encoder, gatherStored, threads: worlds * seeds * history.slots)
            }
            bind([
                first.inputs[1], first.inputs[0], solver.bRowJ, targets, velocity, status, columns,
                history?.local ?? columns, recordedStatus,
            ])
            solver.dispatch(encoder, pack, threads: total * seeds)
        }
    }
}
