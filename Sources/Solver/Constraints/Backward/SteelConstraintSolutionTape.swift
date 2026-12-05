// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Constraint solution and row geometry at the end of each physics solve pass.
final class SteelConstraintSolutionTape {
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
        let bytes = slots * 26 * 16
        guard bytes <= solver.device.maxBufferLength,
            let buffer = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "matched friction anchors", bytes: bytes) }
        guard let lib = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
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
                ? try SteelConstraintSolutionTape.snapshot(solver.bQdWork, solver: solver, encoder: encoder) : nil
            forceSpeed =
                kinetic ? try SteelConstraintSolutionTape.snapshot(solver.bVHat, solver: solver, encoder: encoder) : nil
            func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
                try SteelConstraintSolutionTape.snapshot(source, solver: solver, encoder: encoder)
            }
            if solver.factorRows && kinetic {
                jacobian = try snapshot(solver.bRowJ)
                physicalJacobian = jacobian
                guard let lib = solver.constraintPullbackLibrary,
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
            throw SteelConfigurationError.unsupported("constraint solution input exceeds Metal buffer capacity")
        }
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        var count = UInt32(bytes / 4)
        encoder.setBytes(&count, length: 4, index: 2)
        solver.dispatch(encoder, solver.copyDofs, threads: Int(count))
        return out
    }

    final class Pass {
        let worlds, rows: Int
        var kineticPrediction: SteelLinkedFlowDifferential.Prediction?
        private(set) var physicalJacobian: MTLBuffer?
        let params: SteelMetalSolver.Params
        private(set) var inputs: [MTLBuffer] = []
        private(set) var targetSlopes: MTLBuffer?
        private(set) var incomingSpeed: MTLBuffer?
        private var forceSpeed: MTLBuffer?
        private var solveRHS, endSpeed: MTLBuffer?
        private(set) var result: MTLBuffer?

        init(solver: SteelMetalSolver, params: SteelMetalSolver.Params) throws {
            worlds = solver.model.worldCount
            rows = solver.maxRows
            self.params = params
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
                SteelConstraintSolutionTape.snapshot(
                    solver.bRowBlockMeta, length: 4 * metaWords, solver: solver, encoder: encoder),
                SteelConstraintSolutionTape.snapshot(solver.bRowCount, solver: solver, encoder: encoder),
                system.jacobian, system.response, system.diagonal,
                system.types, system.parents, system.friction, system.bounds, system.flags, system.closure, system.mass,
                SteelConstraintSolutionTape.snapshot(solver.bRowLambda, solver: solver, encoder: encoder),
            ]
        }

        func captureRHS(_ rhs: MTLBuffer, solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder) throws {
            solveRHS = try SteelConstraintSolutionTape.snapshot(rhs, solver: solver, encoder: encoder)
        }

        func captureEnd(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder) throws {
            result = try SteelConstraintSolutionTape.snapshot(solver.bRowLambda, solver: solver, encoder: encoder)
            endSpeed = try SteelConstraintSolutionTape.snapshot(solver.bVOut, solver: solver, encoder: encoder)
        }

        static func adjointWordsPerWorld(_ solver: SteelMetalSolver) -> Int {
            // Match the projection, Krylov and overflow factorization layouts in Metal.
            let dofs = solver.model.dofCount / solver.model.worldCount
            let sparse = (26 * solver.maxRows + 3 * dofs + 4) & ~3
            let dense = overflowFactorWidth(solver)
            return sparse + ((dense * (dense + 6) + 3) & ~3)
        }

        private static let localFactorWidth = 80
        private static let overflowFactorLanes = 128

        private static func overflowFactorWidth(_ solver: SteelMetalSolver) -> Int {
            solver.maxRows > localFactorWidth ? min(solver.maxRows, 192) : 0
        }

        func encodePullback(
            solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, velocity: MTLBuffer,
            impulse: MTLBuffer, rhs: MTLBuffer, status: MTLBuffer, incoming: MTLBuffer, seeds: Int = 1,
            response: MTLBuffer? = nil, jacobian: MTLBuffer? = nil, workspace: MTLBuffer? = nil, diagnostics: MTLBuffer? = nil
        ) throws {
            guard inputs.count == 13, let nativePipeline = solver.constraintPullback,
                let result, let solveRHS, let endSpeed
            else { throw SteelConfigurationError.unsupported("constraint solution recording is incomplete") }
            var pipeline = try solver.factorRows && physicalJacobian != nil ? solver.physicalConstraintPullback() : nativePipeline
            if let diagnostics {
                pipeline = try solver.constraintResidualPullback()
                encoder.setBuffer(diagnostics, offset: 0, index: 30)
            }
            let stride = Self.adjointWordsPerWorld(solver)
            let words = seeds * worlds * stride
            guard words <= solver.device.maxBufferLength / 4 else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "constraint adjoint", bytes: words * 4)
            }
            guard let scratch = workspace ?? solver.device.makeBuffer(length: words * 4, options: .storageModePrivate),
                scratch.length >= words * 4
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "constraint adjoint", bytes: words * 4) }
            var pp = params
            encoder.setBytes(&pp, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let model = solver.bModel
            let buffers = inputs + [
                result, solveRHS, endSpeed, model["dofArticulation"]!, model["artDofCount"]!, model["artLStart"]!,
                velocity, impulse, rhs, incoming, status, scratch, response ?? rhs, jacobian ?? rhs,
            ]
            for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
            let geometry: UInt32 = response == nil ? 0 : jacobian == nil ? 1 : 3
            let directCapacity = min(rows, Self.localFactorWidth)
            var options = SIMD4(geometry, UInt32(directCapacity), UInt32(Self.overflowFactorWidth(solver)), 0)
            encoder.setBytes(&options, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 28)
            encoder.setBuffer(incomingSpeed ?? endSpeed, offset: 0, index: 29)
            encoder.setThreadgroupMemoryLength(4 * directCapacity * (directCapacity + 6), index: 0)
            let lanes = options.z == 0 ? 32 : Self.overflowFactorLanes
            solver.dispatch(encoder, pipeline, threads: lanes * worlds * seeds, threadgroup: lanes)
        }

        /// Accumulate this pass's RHS cotangent on gap, incoming speed, free speed and target.
        /// A position refinement uses the original position targets. The derivative of its
        /// additional curvature projection belongs to the kinetic predictor.
        func encodeTargetPullback(
            solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, rhs: MTLBuffer, rowInputs: MTLBuffer,
            seeds: Int = 1
        ) throws {
            guard let targetSlopes, let pipeline = solver.constraintTargetPullback,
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
            guard let library = solver.constraintPullbackLibrary, let targetSlopes, let incomingSpeed, let forceSpeed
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
            guard let library = solver.constraintPullbackLibrary,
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

extension SteelConstraintSolutionTape {
    struct StoredContactState {
        let position, terminal, frame: MTLBuffer
        let anchors, interval: MTLBuffer?
    }

    func transferContactHistory(
        _ solver: SteelMetalSolver, to earlier: SteelConstraintSolutionTape,
        encoder: MTLComputeCommandEncoder, incoming: MTLBuffer, targets: MTLBuffer, future: MTLBuffer?, interval: MTLBuffer?
    ) throws -> StoredContactState {
        guard let first = passes.first, let old = earlier.passes.first, let warmTransfer, let lib = solver.constraintPullbackLibrary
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
            solver, encoder: encoder, pass: first, old: old, earlier: earlier.mass, targets: targets, future: future)
        let stored = try StoredContactState(
            position: allocate(), terminal: allocate(), frame: allocate(8), anchors: anchors, interval: interval)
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
        let jacobian, interval: MTLBuffer?
    }

    func encodeMotionPullback(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
        poseSeed: MTLBuffer, speedSeed: MTLBuffer, seeds: Int = 1, speedSeedOffset: Int = 0,
        workspace: SteelBackwardWorkspace? = nil, stored: StoredContactState? = nil, carryInterval: Bool = false,
        diagnostics: MTLBuffer? = nil
    ) throws -> MotionInputs {
        guard let first = passes.first, let physicalJ = first.physicalJacobian, let lib = solver.constraintPullbackLibrary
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
        let constraintWorkspace = try buffer(w * Pass.adjointWordsPerWorld(solver))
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
        var priorInterval: MTLBuffer?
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
            var hasLater: UInt32 = stored?.interval == nil ? 0 : 1
            bind([clocks.interval.inputs, stored?.interval ?? poseSeed], at: 12)
            encoder.setBytes(&hasLater, length: 4, index: 14)
            try run("steel_split_clock_pull", n)
            if carryInterval {
                let previous = try buffer(solver.model.articulationCount, reusable: false)
                bind([solver.bModel["artDofStart"]!, clocks.interval.state, clocks.interval.carry, poseSeed], at: 1)
                encoder.setBuffer(speedSeed, offset: speedSeedOffset, index: 5)
                encoder.setBuffer(stored?.interval ?? poseSeed, offset: 0, index: 6)
                encoder.setBytes(&hasLater, length: 4, index: 7)
                encoder.setBuffer(previous, offset: 0, index: 8)
                try run("steel_kinetic_interval_pull", solver.model.articulationCount)
                priorInterval = previous
            }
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
                status: status, incoming: slip, seeds: seeds, response: response, jacobian: jacobian,
                workspace: constraintWorkspace, diagnostics: diagnostics)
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
            status: status, response: response, jacobian: jacobian, interval: priorInterval)
    }
}
