// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Branch data for differentiating the finite sequence of immediate projected
/// sweeps. Each pass has independent warm impulses and a restart schedule.
final class SteelConstraintSweepTape {
    // The forward step builds these once, before either position or velocity solves.
    // A new physics step gets its own copy even in a multi-step recording.
    var positionWarmRejection, terminalWarmRejection: MTLBuffer?
    private var actuation: SteelActuationDifferential?
    private(set) var mass: SteelConstraintMassDifferential?
    private(set) var warmTransfer: MTLBuffer?
    func recordWarmTransfer(_ solver: SteelMetalSolver) throws -> MTLBuffer {
        let bytes = solver.model.worldCount * solver.maxRows * 96
        guard let buffer = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "warm impulse transfer", bytes: bytes) }
        warmTransfer = buffer
        return buffer
    }
    private var anchorInputs: MTLBuffer?
    func recordAnchors(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pairs: Int) throws -> MTLBuffer {
        let slots = max(pairs, 1) * SteelMetalSolver.slotsPerPair
        let bytes = slots * 15 * 16
        guard bytes <= solver.device.maxBufferLength,
            let buffer = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "matched friction anchors", bytes: bytes) }
        guard let lib = solver.sweepLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let clear = try SteelShaderResources.backwardPipeline("steel_clear_anchor_matches", in: lib)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        solver.dispatch(encoder, clear, threads: slots)
        anchorInputs = buffer
        return buffer
    }
    var finalClocks: SteelLinkedFlowDifferential.ClockResponse?
    let includesKineticResponse: Bool
    init(includingKineticResponse: Bool = false) { self.includesKineticResponse = includingKineticResponse }

    struct RowSystem {
        let jacobian, response, diagonal, types, parents, friction, bounds, flags, closure, mass: MTLBuffer

        let physicalJacobian: MTLBuffer?
        let targetSlopes: MTLBuffer
        let incomingSpeed, forceSpeed: MTLBuffer?

        init(
            _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, targetSlopes: MTLBuffer,
            params: SteelMetalSolver.Params, kinetic: Bool = false, recordVelocities: Bool = false
        ) throws {
            self.targetSlopes = targetSlopes
            incomingSpeed =
                recordVelocities
                ? try SteelConstraintSweepTape.snapshot(solver.bQdWork, solver: solver, encoder: encoder) : nil
            forceSpeed =
                kinetic ? try SteelConstraintSweepTape.snapshot(solver.bVHat, solver: solver, encoder: encoder) : nil
            func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
                try SteelConstraintSweepTape.snapshot(source, solver: solver, encoder: encoder)
            }
            if solver.factorRows && kinetic {
                jacobian = try snapshot(solver.bRowJ)
                physicalJacobian = jacobian
                guard let lib = solver.sweepLibrary,
                    let y = solver.device.makeBuffer(length: solver.bRowY.length, options: .storageModePrivate)
                else { throw SteelMetalRunError.commandBufferUnavailable }
                response = y
                var p = params, accumulate: UInt32 = 0
                encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
                for (i, value) in [
                    solver.bModel["topo"]!, solver.bRowCount, solver.bRowBlockMeta, solver.bModel["dofArticulation"]!,
                    solver.bL, jacobian, y, y,
                ].enumerated() { encoder.setBuffer(value, offset: 0, index: i + 1) }
                encoder.setBytes(&accumulate, length: 4, index: 9)
                let pipeline = try SteelShaderResources.backwardPipeline("steel_mass_response_solve", in: lib)
                solver.dispatch(encoder, pipeline, threads: 2 * solver.model.worldCount * solver.maxRows)
            } else {
                response = try snapshot(solver.bRowY)
                jacobian = solver.factorRows ? response : try snapshot(solver.bRowJ)
                physicalJacobian = kinetic ? jacobian : nil
            }
            diagonal = try snapshot(solver.bRowDiag)
            types = try snapshot(solver.bRowType)
            parents = try snapshot(solver.bRowParent)
            friction = try snapshot(solver.bRowMu)
            bounds = try snapshot(solver.bRowRest)
            flags = try snapshot(solver.bRowSolveAux)
            closure = try snapshot(solver.bClosureFactors)
            // The unfactored variant never dereferences this binding.
            mass = solver.factorRows || kinetic ? try snapshot(solver.bL) : diagonal
        }
    }

    static func snapshot(
        _ source: MTLBuffer, length: Int? = nil, solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder
    ) throws -> MTLBuffer {
        let bytes = length ?? source.length
        guard let out = solver.device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw SteelConfigurationError.unsupported("constraint sweep input exceeds Metal buffer capacity")
        }
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        var count = UInt32(bytes / 4)
        encoder.setBytes(&count, length: 4, index: 2)
        solver.dispatch(encoder, solver.copyDofs, threads: Int(count))
        return out
    }

    final class Pass {
        let worlds, rows, maxIterations, sweepPitch: Int
        var kineticPrediction: SteelLinkedFlowDifferential.Prediction?
        private(set) var physicalJacobian: MTLBuffer?
        let params: SteelMetalSolver.Params
        private(set) var inputs: [MTLBuffer] = []
        let storage: MTLBuffer
        private(set) var targetSlopes: MTLBuffer?
        private(set) var incomingSpeed: MTLBuffer?
        private var forceSpeed: MTLBuffer?
        private var endSpeed: MTLBuffer?

        init(solver: SteelMetalSolver, params: SteelMetalSolver.Params) throws {
            worlds = solver.model.worldCount
            rows = solver.maxRows
            maxIterations = Int(max(params.iterations, params.velocityIterations))
            self.params = params
            let impulseWords = rows * (params.fuseVelocityLimits != 0 && params.clampsDrivenVelocities != 0 ? 2 : 1)
            sweepPitch = 1 + impulseWords + rows + (rows + 7) / 8 + Int(params.closureExtraIters) * rows
            // The first region is the regular solve plan (int2 per row).
            // Then one actual iteration count per world and, for each
            // sweep/world, its restart coefficient, impulses, optional motor projections,
            // tangent residuals and one branch byte per disjoint tangent pair.
            let limit = min(solver.device.maxBufferLength / 4, Int(UInt32.max))
            let prefix = 2 * worlds * rows
            guard prefix <= limit - worlds, sweepPitch <= limit / worlds,
                maxIterations <= (limit - prefix - worlds) / (worlds * sweepPitch),
                let storage = solver.device.makeBuffer(
                    length: 4 * (prefix + worlds + maxIterations * worlds * sweepPitch), options: .storageModeShared)
            else { throw SteelConfigurationError.unsupported("constraint sweep tape exceeds Metal buffer capacity") }
            // Empty worlds and skipped refinement passes exit before writing their count.
            memset(storage.contents().advanced(by: 4 * prefix), 0, worlds * 4)
            self.storage = storage
            storage.label = "Steel recorded solve plan and sweeps"
        }

        func captureInputs(
            solver: SteelMetalSolver, system: RowSystem, encoder: MTLComputeCommandEncoder
        ) throws {
            // The velocity pass can edit torsion metadata. The observation tail is unrelated to the solve.
            physicalJacobian = system.physicalJacobian
            targetSlopes = system.targetSlopes
            incomingSpeed = system.incomingSpeed
            forceSpeed = system.forceSpeed
            let capacity = worlds * rows
            let metaWords =
                8 * capacity + (solver.compoundPatches == nil ? 0 : SteelMetalSolver.compoundLinkWords(rows: capacity))
            inputs = try [
                SteelConstraintSweepTape.snapshot(
                    solver.bRowBlockMeta, length: 4 * metaWords, solver: solver, encoder: encoder),
                SteelConstraintSweepTape.snapshot(solver.bRowCount, solver: solver, encoder: encoder),
                system.jacobian, system.response, system.diagonal,
                system.types, system.parents, system.friction, system.bounds, system.flags, system.closure, system.mass,
                SteelConstraintSweepTape.snapshot(solver.bRowLambda, solver: solver, encoder: encoder),
            ]
        }

        func copy(solver: SteelMetalSolver, input: MTLBuffer, encoder: MTLComputeCommandEncoder) throws {
            inputs.append(try SteelConstraintSweepTape.snapshot(input, solver: solver, encoder: encoder))
        }

        func captureEnd(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder) throws {
            guard incomingSpeed != nil else { return }
            endSpeed = try SteelConstraintSweepTape.snapshot(solver.bVOut, solver: solver, encoder: encoder)
        }

        /// Transpose the executed sweeps at fixed geometry and mass. The input
        /// velocity and impulse seeds are overwritten with their cotangents. Zero
        /// status once per chain so a later reverse pass preserves its first failure.
        /// Incoming receives the extra derivative through a within-step slip event.
        func encodePullback(
            solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, velocity: MTLBuffer,
            impulse: MTLBuffer, rhs: MTLBuffer, status: MTLBuffer, incoming: MTLBuffer, seeds: Int = 1,
            response: MTLBuffer? = nil, jacobian: MTLBuffer? = nil
        ) throws {
            guard inputs.count == 14, let nativePipeline = solver.reverseSweepPipeline else {
                throw SteelConfigurationError.unsupported("constraint sweep capture is incomplete")
            }
            let pipeline =
                try solver.factorRows && physicalJacobian != nil ? solver.physicalSweepPullback() : nativePipeline
            let scratchWords = seeds * worlds * rows * 2
            let scratch: MTLBuffer
            if solver.sweepThreadgroupBytes > 0 {
                scratch = rhs  // The cooperative variant keeps all its scratch in threadgroup memory.
            } else if let buffer = solver.device.makeBuffer(length: scratchWords * 4, options: .storageModePrivate) {
                scratch = buffer
            } else {
                throw SteelConfigurationError.unsupported("constraint sweep pullback exceeds Metal buffer capacity")
            }
            var pp = params
            encoder.setBytes(&pp, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let model = solver.bModel
            let buffers =
                inputs + [
                    storage, model["dofArticulation"]!, model["artDofCount"]!,
                    model["artLStart"]!, velocity, impulse, rhs, scratch, status, incoming,
                ]
            for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
            var geometry: UInt32 = response == nil ? 0 : 1
            encoder.setBuffer(response ?? rhs, offset: 0, index: 25)
            var primal = rhs
            if jacobian != nil {
                guard response != nil, endSpeed != nil, incomingSpeed != nil,
                    physicalJacobian != nil || !solver.factorRows,
                    let work = solver.device.makeBuffer(length: velocity.length, options: .storageModePrivate)
                else {
                    throw SteelConfigurationError.unsupported("moving row pullback requires physical sweep velocities")
                }
                geometry = 3
                primal = work
            }
            for (i, b) in [jacobian ?? rhs, endSpeed ?? rhs, primal, incomingSpeed ?? rhs].enumerated() {
                encoder.setBuffer(b, offset: 0, index: 27 + i)
            }
            encoder.setBytes(&geometry, length: 4, index: 26)
            if solver.sweepThreadgroupBytes > 0 {
                encoder.setThreadgroupMemoryLength(solver.sweepThreadgroupBytes, index: 0)
                solver.dispatch(encoder, pipeline, threads: 32 * worlds * seeds, threadgroup: 32)
            } else {
                solver.dispatch(encoder, pipeline, threads: worlds * seeds)
            }
        }

        /// Accumulate this pass's RHS cotangent on gap, incoming speed, free speed and target.
        /// A position refinement uses the original position targets. The derivative of its
        /// additional curvature projection belongs to the kinetic predictor.
        func encodeTargetPullback(
            solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, rhs: MTLBuffer, rowInputs: MTLBuffer,
            seeds: Int = 1
        ) throws {
            guard let targetSlopes, let pipeline = solver.sweepTargetPullback,
                rhs.length >= seeds * worlds * rows * 4, rowInputs.length >= seeds * worlds * rows * 16
            else { throw SteelConfigurationError.unsupported("incomplete constraint target pullback") }
            var args = SIMD4(UInt32(rows), UInt32(params.velocityPass != 0 ? 1 : 0), UInt32(worlds * rows), 0)
            encoder.setBytes(&args, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 0)
            for (i, value) in [inputs[1], targetSlopes, rhs, rowInputs].enumerated() {
                encoder.setBuffer(value, offset: 0, index: i + 1)
            }
            solver.dispatch(encoder, pipeline, threads: seeds * worlds * rows)
        }

        func accumulateTargetJacobian(
            _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
            rhs: MTLBuffer, jacobian: MTLBuffer, seeds: Int
        ) throws {
            guard let library = solver.sweepLibrary, let targetSlopes, let incomingSpeed, let forceSpeed
            else { throw SteelConfigurationError.unsupported("missing row target speeds") }
            var p = params, prediction: UInt32 = kineticPrediction == nil ? 0 : 1
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let buffers = [
                inputs[0], inputs[1], inputs[5], targetSlopes, incomingSpeed, forceSpeed,
                kineticPrediction?.values ?? forceSpeed, rhs, jacobian,
            ]
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            encoder.setBytes(&prediction, length: 4, index: 10)
            let kernel = try SteelShaderResources.backwardPipeline("steel_target_jacobian_pull", in: library)
            solver.dispatch(encoder, kernel, threads: worlds * rows * seeds)
        }

        /// Pull the recorded curvature-projection RHS through the *entering*
        /// velocity of this predictor. The first projection reads the incoming
        /// state, subsequent projections read the preceding position solve.
        func encodeCurvaturePullback(
            _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
            rhs: MTLBuffer, pose: MTLBuffer, speed: MTLBuffer, seeds: Int = 1
        ) throws {
            guard let curve = kineticPrediction, let j = physicalJacobian else { return }
            let n = solver.model.dofCount
            guard let library = solver.sweepLibrary,
                let projected = solver.device.makeBuffer(
                    length: 4 * n * seeds,
                    options: .storageModePrivate)
            else {
                throw SteelMetalRunError.scratchAllocationFailed(
                    name: "curvature cotangent", bytes: 4 * n * seeds)
            }
            let project = try SteelShaderResources.backwardPipeline("steel_curvature_row_cotangent", in: library)
            let pull = try SteelShaderResources.backwardPipeline("steel_curvature_input_cotangent", in: library)
            var p = params
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            for (i, b) in [inputs[0], inputs[1], inputs[5], j, rhs, projected].enumerated() {
                encoder.setBuffer(b, offset: 0, index: i + 1)
            }
            solver.dispatch(encoder, project, threads: seeds * n)
            var width = UInt32(curve.width)
            encoder.setBytes(&width, length: 4, index: 1)
            for (i, b) in [
                solver.bModel["dofArticulation"]!, solver.bModel["artDofStart"]!, curve.columns,
                projected, pose, speed,
            ].enumerated() { encoder.setBuffer(b, offset: 0, index: i + 2) }
            solver.dispatch(encoder, pull, threads: seeds * n)
        }

        /// Access only after the recorded command buffer completes.
        func iterationCount(world: Int) -> Int {
            let log = storage.contents().assumingMemoryBound(to: Float.self)
            return Int(log[2 * worlds * rows + world])
        }

        func sweep(world: Int, iteration: Int) -> UnsafeBufferPointer<Float> {
            let log = storage.contents().assumingMemoryBound(to: Float.self)
            let start = 2 * worlds * rows + worlds + (iteration * worlds + world) * sweepPitch
            return UnsafeBufferPointer(start: log + start, count: rows + 1)
        }
    }

    private(set) var passes: [Pass] = []

    func captureActuation(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, rows: RowSystem,
                          params: SteelMetalSolver.Params) throws {
        mass = try SteelConstraintMassDifferential(solver, encoder: encoder, params: params, anchors: anchorInputs)
        actuation = try SteelActuationDifferential(solver, encoder: encoder, rows: rows, params: params)
    }

    func encodeActuationPullback(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
                                 motion: MotionInputs, seeds: Int = 1) throws -> MTLBuffer {
        guard let actuation, let first = passes.first, let jacobian = first.physicalJacobian else {
            throw SteelConfigurationError.unsupported("missing constraint actuation recording")
        }
        return try actuation.pullback(solver, encoder: encoder, first: first, jacobian: jacobian,
                                      motion: motion, seeds: seeds)
    }

    func accumulateKickPullback(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
        motion: MotionInputs, controls: MTLBuffer, seeds: Int = 1, stored: StoredContactState? = nil
    ) throws {
        guard let actuation, let first = passes.first, let mass else {
            throw SteelConfigurationError.unsupported("missing step dynamics")
        }
        try actuation.pullState(
            solver, encoder: encoder, motion: motion, controls: controls, params: first.params, seeds: seeds)
        try mass.pull(
            solver, encoder: encoder, pass: first, response: motion.response, pose: motion.directPose, seeds: seeds,
            jacobian: motion.jacobian)
        if let jacobian = motion.jacobian {
            try mass.pullClosures(
                solver, encoder: encoder, pass: first, jacobian: jacobian, targets: motion.targets,
                pose: motion.directPose, seeds: seeds)
            try mass.pullContacts(
                solver, encoder: encoder, pass: first, jacobian: jacobian, targets: motion.targets,
                pose: motion.directPose, speed: motion.incoming, seeds: seeds, stored: stored?.anchors,
                warm: warmTransfer, impulses: motion.initialImpulses, priorFrame: stored?.frame)
        }
    }

    func append(solver: SteelMetalSolver, params: SteelMetalSolver.Params) throws -> Pass {
        let pass = try Pass(solver: solver, params: params)
        passes.append(pass)
        return pass
    }
}

extension SteelConstraintSweepTape {
    struct StoredContactState {
        let position, terminal, frame: MTLBuffer
        let anchors: MTLBuffer?
    }

    func transferContactHistory(
        _ solver: SteelMetalSolver, to earlier: SteelConstraintSweepTape,
        encoder: MTLComputeCommandEncoder, incoming: MTLBuffer, targets: MTLBuffer, future: MTLBuffer?
    ) throws -> StoredContactState {
        guard let first = passes.first, let old = earlier.passes.first, let warmTransfer, let lib = solver.sweepLibrary
        else { throw SteelConfigurationError.unsupported("incomplete warm impulse recording") }
        let rows = first.rows * first.worlds
        func allocate(_ words: Int = 1) throws -> MTLBuffer {
            guard let b = solver.device.makeBuffer(length: rows * 4 * words, options: .storageModePrivate)
            else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "persisted impulse adjoint", bytes: rows * 4)
            }
            return b
        }
        let anchors = try mass?.transferAnchorHistory(
            solver, encoder: encoder, pass: first, old: old, targets: targets, future: future)
        let stored = try StoredContactState(
            position: allocate(), terminal: allocate(), frame: allocate(8), anchors: anchors)
        var params = first.params
        encoder.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [
            first.inputs[1], first.inputs[0], first.inputs[5], first.inputs[6], first.inputs[12], warmTransfer,
            incoming,
        ].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        solver.dispatch(
            encoder, try SteelShaderResources.backwardPipeline("steel_pull_warm_loads", in: lib), threads: first.worlds)
        for (i, b) in [
            old.inputs[1], old.inputs[0], first.inputs[1], warmTransfer, incoming, stored.position, stored.terminal,
            stored.frame,
        ].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i)
        }
        solver.dispatch(
            encoder, try SteelShaderResources.backwardPipeline("steel_pull_warm_impulses", in: lib), threads: rows)
        return stored
    }

    /// Conditional on the entering row geometry and warm impulses. The returned
    /// target cotangents retain the signed-gap and authored-target contributions
    /// for their producers. The force cotangent is complete at fixed q and v.
    struct MotionInputs {
        let directPose, incoming, force, targets, initialImpulses, status, response: MTLBuffer
        let jacobian: MTLBuffer?
    }

    func encodeMotionPullback(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
        poseSeed: MTLBuffer, speedSeed: MTLBuffer, seeds: Int = 1, speedSeedOffset: Int = 0,
        workspace: SteelSweepWorkspace? = nil, stored: StoredContactState? = nil
    ) throws -> MotionInputs {
        guard let first = passes.first, let physicalJ = first.physicalJacobian, let lib = solver.sweepLibrary
        else {
            throw SteelConfigurationError.unsupported("a recorded step with independent kinetic clocks is required")
        }
        let n = solver.model.dofCount, w = first.worlds, capacity = w * first.rows
        func buffer(_ words: Int, zero: Bool = false, reusable: Bool = true) throws -> MTLBuffer {
            guard seeds > 0, words <= solver.device.maxBufferLength / 4 / seeds
            else { throw SteelConfigurationError.unsupported("motion cotangent exceeds device capacity") }
            let bytes = words * seeds * 4, b: MTLBuffer
            if let workspace, reusable {
                b = try workspace.buffer(solver.device, bytes: bytes)
            } else if let allocation = solver.device.makeBuffer(length: bytes, options: .storageModeShared) {
                b = allocation
            } else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "motion cotangent", bytes: bytes)
            }
            if zero { memset(b.contents(), 0, b.length) }
            return b
        }
        let pose = try buffer(n), incoming = try buffer(n), force = try buffer(n)
        let response = try buffer(solver.bRowY.length / 4, zero: true)
        let jacobian = mass?.hasMovingRows == true ? try buffer(solver.bRowJ.length / 4, zero: true) : nil
        let positional = try buffer(n), work = try buffer(n), slip = try buffer(n)
        let impulse = try buffer(capacity, zero: true), rhs = try buffer(capacity)
        let targets = try buffer(4 * capacity, zero: true), status = try buffer(w, zero: true, reusable: false)
        func bind(_ values: [MTLBuffer], at first: Int) {
            for (i, b) in values.enumerated() { encoder.setBuffer(b, offset: 0, index: first + i) }
        }
        func run(_ name: String, _ count: Int) throws {
            let pipeline = try SteelShaderResources.backwardPipeline(name, in: lib)
            solver.dispatch(encoder, pipeline, threads: count * seeds)
        }
        // With scalar integration there is no kinetic rejection test. The
        // ordinary warm impulse enters the position pass unchanged.
        let positionRejected = try positionWarmRejection ?? buffer(w, zero: true)
        let rejected = terminalWarmRejection ?? positionRejected
        var p = first.params
        func parameters() {
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        }
        parameters()
        if let clocks = finalClocks {
            var width = UInt32(clocks.width)
            encoder.setBytes(&width, length: 4, index: 1)
            bind(
                [
                    solver.bModel["dofArticulation"]!, solver.bModel["artDofStart"]!, clocks.columns, poseSeed,
                    speedSeed,
                    pose, incoming, force, positional, work,
            ], at: 2)
            encoder.setBuffer(speedSeed, offset: speedSeedOffset, index: 6)
            try run("steel_split_clock_pull", n)
        } else {
            var separate: UInt32 = passes.contains { $0.params.velocityPass != 0 } ? 1 : 0
            encoder.setBytes(&separate, length: 4, index: 1)
            bind([poseSeed, speedSeed, pose, incoming, force, positional, work], at: 2)
            encoder.setBuffer(speedSeed, offset: speedSeedOffset, index: 3)
            try run("steel_scalar_clock_pull", n)
        }
        let storedPosition = stored == nil ? nil : passes.last { $0.params.velocityPass == 0 }
        if let stored {
            bind([stored.terminal, impulse], at: 0)
            try run("steel_add_speed_cotangent", capacity)
        }
        for pass in passes.reversed() {
            if let stored, pass === storedPosition {
                bind([stored.position, impulse], at: 0)
                try run("steel_add_speed_cotangent", capacity)
            }
            try pass.encodePullback(
                solver: solver, encoder: encoder, velocity: work, impulse: impulse, rhs: rhs,
                status: status, incoming: slip, seeds: seeds, response: response, jacobian: jacobian)
            if let jacobian {
                try pass.accumulateTargetJacobian(solver, encoder: encoder, rhs: rhs, jacobian: jacobian, seeds: seeds)
            }
            try pass.encodeTargetPullback(solver: solver, encoder: encoder, rhs: rhs, rowInputs: targets, seeds: seeds)
            bind([slip, incoming], at: 0)
            try run("steel_add_speed_cotangent", n)
            if pass.params.velocityPass != 0 {
                p = pass.params
                parameters()
                bind(
                    [
                        pass.inputs[1], pass.inputs[0], pass.inputs[5], pass.inputs[3], rejected, work, impulse,
                        pass.inputs[12], response,
                    ], at: 1)
                try run("steel_linked_warm_rows", capacity)
                parameters()
                bind([rejected, positional, force, work], at: 1)
                try run("steel_terminal_warm_velocity", n)
            } else {
                try pass.encodeCurvaturePullback(
                    solver, encoder: encoder, rhs: rhs, pose: pose,
                    speed: pass === first ? incoming : work, seeds: seeds)
            }
        }
        p = first.params
        parameters()
        bind(
            [
                first.inputs[1], first.inputs[0], first.inputs[5], first.inputs[3], positionRejected, work, impulse,
                first.inputs[12], response,
            ], at: 1)
        try run("steel_linked_warm_rows", capacity)
        parameters()
        bind(
            [first.inputs[0], first.inputs[1], physicalJ, targets, work, incoming, force, first.inputs[5], pose], at: 1)
        try run("steel_contact_input_cotangent", n)
        return MotionInputs(
            directPose: pose, incoming: incoming, force: force, targets: targets, initialImpulses: impulse,
            status: status, response: response, jacobian: jacobian)
    }
}
