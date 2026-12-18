// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Constraint solution and row geometry at the end of each physics solve pass.
final class SteelConstraintSolutionTape {
    // The forward step builds these once, before either position or velocity solves.
    // A new physics step gets its own copy even in a multi-step recording.
    private var actuation: SteelActuationDifferential?
    private(set) var mass: SteelConstraintMassDifferential?
    private(set) var warmTransfer: MTLBuffer?
    var implicitRegularization: Float = 0
    func recordWarmTransfer(_ solver: SteelMetalSolver) throws -> MTLBuffer {
        let bytes = solver.model.worldCount * solver.maxRows * 96
        guard let buffer = Self.privateBuffer(solver, bytes: bytes)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "warm impulse transfer", bytes: bytes) }
        warmTransfer = buffer
        return buffer
    }
    private var anchorInputs: MTLBuffer?
    func recordAnchors(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pairs: Int) throws -> MTLBuffer {
        let slots = max(pairs, 1) * SteelMetalSolver.slotsPerPair
        let bytes = slots * 26 * 16
        guard bytes <= solver.device.maxBufferLength,
            let buffer = Self.privateBuffer(solver, bytes: bytes)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "matched friction anchors", bytes: bytes) }
        guard let lib = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let clear = try SteelShaderResources.backwardPipeline("steel_clear_anchor_matches", in: lib)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        solver.dispatch(encoder, clear, threads: slots)
        anchorInputs = buffer
        return buffer
    }
    // Metal keeps a suballocation alive while any recorded command still holds
    // its buffer. An overlapping external pullback may spill to a standalone
    // allocation but can never overwrite its inputs.
    private let recordHeap: MTLHeap?
    private var privateBytes = 0

    func nextRecording(on device: MTLDevice) -> SteelConstraintSolutionTape {
        if let recordHeap, recordHeap.size >= privateBytes {
            return SteelConstraintSolutionTape(recordingEndpoint: true, heap: recordHeap)
        }
        let desc = MTLHeapDescriptor()
        desc.storageMode = .private
        desc.hazardTrackingMode = .tracked
        desc.size = privateBytes
        return SteelConstraintSolutionTape(
            recordingEndpoint: true, heap: privateBytes > 0 ? device.makeHeap(descriptor: desc) : nil)
    }

    static func privateBuffer(_ solver: SteelMetalSolver, bytes: Int) -> MTLBuffer? {
        if let tape = solver.recordingTape?.constraintSolution, tape.recordsEndpoint {
            let opts: MTLResourceOptions = [.storageModePrivate, .hazardTrackingModeTracked]
            let sa = solver.device.heapBufferSizeAndAlign(length: bytes, options: opts)
            tape.privateBytes += (sa.size + sa.align - 1) / sa.align * sa.align
            if let b = tape.recordHeap?.makeBuffer(length: bytes, options: opts) { return b }
        }
        return solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
    }

    let recordsEndpoint: Bool
    private var eulerCoordinates, eulerSpeed: MTLBuffer?

    init(recordingEndpoint: Bool = false, heap: MTLHeap? = nil) {
        recordsEndpoint = recordingEndpoint
        recordHeap = heap
    }

    func captureIntegration(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, velocity: MTLBuffer) throws {
        if solver.model.jointType.contains(where: {
            $0 == SteelJointType.ball.rawValue || $0 == SteelJointType.free.rawValue || $0 == SteelJointType.cable.rawValue
        }) {
            eulerCoordinates = try Self.snapshot(solver.bQ, solver: solver, encoder: encoder)
            eulerSpeed = try Self.snapshot(velocity, solver: solver, encoder: encoder)
        }
    }

    struct RowSystem {
        let jacobian, response, diagonal, types, parents, friction, bounds, flags, closure, mass: MTLBuffer

        let physicalJacobian: MTLBuffer?
        let targetSlopes: MTLBuffer
        let incomingSpeed, forceSpeed: MTLBuffer?

        init(
            _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, targetSlopes: MTLBuffer,
            physicalResponse: MTLBuffer?, recordingEndpoint: Bool
        ) throws {
            self.targetSlopes = targetSlopes
            incomingSpeed =
                recordingEndpoint
                ? try SteelConstraintSolutionTape.snapshot(solver.bQdWork, solver: solver, encoder: encoder) : nil
            forceSpeed =
                recordingEndpoint ? try SteelConstraintSolutionTape.snapshot(solver.bVHat, solver: solver, encoder: encoder) : nil
            func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
                try SteelConstraintSolutionTape.snapshot(source, solver: solver, encoder: encoder)
            }
            func snapshotRows(_ source: MTLBuffer) throws -> MTLBuffer {
                guard let library = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
                let count = solver.model.worldCount * solver.maxRows * solver.rowStride
                guard let out = SteelConstraintSolutionTape.privateBuffer(solver, bytes: count * 4) else {
                    throw SteelConfigurationError.unsupported("constraint row tape exceeds Metal buffer capacity")
                }
                let kernel = try SteelShaderResources.backwardPipeline("steel_capture_tape_rows", in: library)
                var worlds = UInt32(solver.model.worldCount)
                encoder.setBuffer(source, offset: 0, index: 0)
                encoder.setBuffer(out, offset: 0, index: 1)
                encoder.setBytes(&worlds, length: 4, index: 2)
                solver.dispatch(encoder, kernel, threads: solver.model.worldCount * solver.mappedRowCapacity * solver.rowStride)
                return out
            }
            if let physicalResponse {
                jacobian = try snapshotRows(solver.bRowJ)
                physicalJacobian = jacobian
                response = physicalResponse
            } else {
                response = try snapshotRows(solver.bRowY)
                jacobian = solver.factorRows ? response : try snapshotRows(solver.bRowJ)
                physicalJacobian = recordingEndpoint ? jacobian : nil
            }
            diagonal = try snapshot(solver.bRowDiag)
            types = try snapshot(solver.bRowType)
            parents = try snapshot(solver.bRowParent)
            friction = try snapshot(solver.bRowMu)
            bounds = try snapshot(solver.bRowRest)
            flags = try snapshot(solver.bRowSolveAux)
            closure = try snapshot(solver.bClosureFactors)
            // The unfactored variant never dereferences this binding.
            mass = solver.factorRows || recordingEndpoint ? try snapshot(solver.bL) : diagonal
        }
    }

    static func snapshot(
        _ source: MTLBuffer, length: Int? = nil, options: MTLResourceOptions = .storageModePrivate,
        solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder
    ) throws -> MTLBuffer {
        let bytes = length ?? source.length
        let allocation =
            options == .storageModePrivate
            ? privateBuffer(solver, bytes: bytes) : solver.device.makeBuffer(length: bytes, options: options)
        guard let out = allocation else {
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
        private(set) var physicalJacobian: MTLBuffer?
        let params: SteelMetalSolver.Params
        private(set) var inputs: [MTLBuffer] = []
        private(set) var targetSlopes: MTLBuffer?
        private(set) var incomingSpeed: MTLBuffer?
        private(set) var forceSpeed: MTLBuffer?
        private var solveRHS, endSpeed: MTLBuffer?
        private var pinch: (plan: MTLBuffer, impulses: MTLBuffer, speed: MTLBuffer)?
        private(set) var pinchCount = 0
        private(set) var rowBound: Int?

        func finishRecording() {
            // Recording has already synchronized. A bound on all emitted rows
            // also bounds the active system, for every choice of reverse seed.
            guard inputs.count > 1 else { return }
            let counts = inputs[1].contents().assumingMemoryBound(to: Int32.self)
            rowBound = Int(UnsafeBufferPointer(start: counts, count: worlds).max() ?? 0)
            if let plan = pinch?.plan {
                let header = plan.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
                pinchCount = (0..<worlds).reduce(0) { max($0, Int(header[$1].x)) }
                if pinchCount == 0 { pinch = nil }
            }
        }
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
                SteelConstraintSolutionTape.snapshot(solver.bRowCount, options: .storageModeShared, solver: solver, encoder: encoder),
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

        // Save membership and the exact normal-load mask used by each disk.
        // The dense block matrices and all APG iterates stay off the tape.
        func capturePinch(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, blocks: SteelPinchBlocks) throws {
            let bytes = worlds * (rows + 1) * MemoryLayout<SIMD2<Int32>>.stride
            guard let library = solver.constraintPullbackLibrary,
                let plan = solver.device.makeBuffer(length: bytes, options: .storageModeShared)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "pinch membership", bytes: bytes) }
            var p = params
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let buffers = [
                inputs[0], inputs[1], blocks.bBlkNg, blocks.bBlkGs, blocks.bBlkRowId,
                blocks.bBlkMu, blocks.bBlkPatchMask, plan,
            ]
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            let kernel = try SteelShaderResources.backwardPipeline("steel_capture_pinch", in: library)
            solver.dispatch(encoder, kernel, threads: worlds)
            pinch = try (
                plan, SteelConstraintSolutionTape.snapshot(solver.bRowLambda, solver: solver, encoder: encoder),
                SteelConstraintSolutionTape.snapshot(solver.bVOut, solver: solver, encoder: encoder)
            )
        }

        private var directCapacity: Int { min(max(1, rowBound ?? rows), rows, Self.localFactorWidth) }
        private static func overflowCapacity(rows: Int, bound: Int?) -> Int {
            (bound ?? rows) > localFactorWidth ? min(rows, 192) : 0
        }

        func adjointWordsPerWorld(_ solver: SteelMetalSolver) -> Int {
            Self.adjointWordsPerWorld(solver, bound: rowBound)
        }

        static func adjointWordsPerWorld(_ solver: SteelMetalSolver, bound: Int? = nil) -> Int {
            // Match the projection, Krylov and overflow factorization layouts in Metal.
            let dofs = solver.model.dofCount / solver.model.worldCount
            let sparse = (26 * solver.maxRows + 3 * dofs + 4) & ~3
            let dense = overflowCapacity(rows: solver.maxRows, bound: bound)
            return sparse + ((dense * (dense + 6) + 3) & ~3)
        }

        private static let localFactorWidth = 80
        private static let overflowFactorLanes = 128

        func encodePullback(
            solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, velocity: MTLBuffer,
            impulse: MTLBuffer, rhs: MTLBuffer, status: MTLBuffer, incoming: MTLBuffer, seeds: Int = 1,
            response: MTLBuffer? = nil, jacobian: MTLBuffer? = nil, workspace: MTLBuffer? = nil,
            diagnostics: MTLBuffer? = nil, implicitRegularization: Float = 0
        ) throws {
            guard inputs.count == 13, let nativePipeline = solver.constraintPullback,
                let result, let solveRHS, let endSpeed
            else { throw SteelConfigurationError.unsupported("constraint solution recording is incomplete") }
            var pipeline = try solver.factorRows && physicalJacobian != nil ? solver.physicalConstraintPullback() : nativePipeline
            if let diagnostics {
                pipeline = try solver.constraintResidualPullback()
                encoder.setBuffer(diagnostics, offset: 0, index: 30)
            }
            let stride = adjointWordsPerWorld(solver)
            let words = seeds * worlds * stride
            guard words <= solver.device.maxBufferLength / 4 else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "constraint adjoint", bytes: words * 4)
            }
            guard let scratch = workspace ?? solver.device.makeBuffer(length: words * 4, options: .storageModePrivate),
                scratch.length >= words * 4
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "constraint adjoint", bytes: words * 4) }
            let groups = pinchCount
            let blockRHS: MTLBuffer?
            if pinch != nil, groups > 0 {
                guard let buffer = solver.device.makeBuffer(length: rhs.length, options: .storageModePrivate)
                else { throw SteelMetalRunError.scratchAllocationFailed(name: "pinch RHS", bytes: rhs.length) }
                encoder.setBuffer(buffer, offset: 0, index: 0)
                var count = UInt32(buffer.length / 4)
                encoder.setBytes(&count, length: 4, index: 1)
                solver.dispatch(encoder, solver.fillZero, threads: Int(count))
                blockRHS = buffer
            } else {
                blockRHS = nil
            }
            var pp = params
            encoder.setBytes(&pp, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let model = solver.bModel
            let buffers = inputs + [
                result, solveRHS, endSpeed, model["dofArticulation"]!, model["artDofCount"]!, model["artLStart"]!,
                velocity, impulse, rhs, incoming, status, scratch, response ?? rhs, jacobian ?? rhs,
            ]
            for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
            let geometry: UInt32 = response == nil ? 0 : jacobian == nil ? 1 : 3
            let overflow = Self.overflowCapacity(rows: rows, bound: rowBound)
            var options = SIMD4(geometry, UInt32(directCapacity), UInt32(overflow), implicitRegularization.bitPattern)
            encoder.setBytes(&options, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 28)
            encoder.setBuffer(incomingSpeed ?? endSpeed, offset: 0, index: 29)
            let localBytes = 4 * directCapacity * (directCapacity + 6)
            encoder.setThreadgroupMemoryLength((localBytes + 15) & ~15, index: 0)
            let lanes = options.z == 0 ? 32 : Self.overflowFactorLanes
            if let pinch, let blockRHS, groups > 0 {
                // Pinch groups contain contact rows only. Binding 11 is otherwise the closure factor table.
                encoder.setBuffer(pinch.plan, offset: 0, index: 11)
                encoder.setBuffer(result, offset: 0, index: 13)
                encoder.setBuffer(pinch.impulses, offset: 0, index: 14)
                encoder.setBuffer(pinch.speed, offset: 0, index: 16)
                encoder.setBuffer(blockRHS, offset: 0, index: 22)
                // Each group updates velocity and its own impulses. Pass their cotangents
                // to the preceding group, and finally to the ordinary PGS endpoint.
                for group in (1...groups).reversed() {
                    options.x = geometry | (UInt32(group) << 2)
                    encoder.setBytes(&options, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 28)
                    solver.dispatch(encoder, pipeline, threads: lanes * worlds * seeds, threadgroup: lanes)
                }
                for index in [11, 13, 14, 16, 22] { encoder.setBuffer(buffers[index - 1], offset: 0, index: index) }
                options.x = geometry
                encoder.setBytes(&options, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 28)
            }
            solver.dispatch(encoder, pipeline, threads: lanes * worlds * seeds, threadgroup: lanes)
            if let blockRHS, let lib = solver.constraintPullbackLibrary {
                encoder.setBuffer(blockRHS, offset: 0, index: 0)
                encoder.setBuffer(rhs, offset: 0, index: 1)
                let add = try SteelShaderResources.backwardPipeline("steel_add_speed_cotangent", in: lib)
                solver.dispatch(encoder, add, threads: worlds * rows * seeds)
            }
        }

        /// Accumulate this pass's RHS cotangent on gap, incoming speed, free speed and target.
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
            var p = params
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            let buffers = [
                inputs[0], inputs[1], targetSlopes, incomingSpeed, forceSpeed, rhs, jacobian,
            ]
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            let kernel = try SteelShaderResources.backwardPipeline("steel_target_jacobian_pull", in: library)
            solver.dispatch(encoder, kernel, threads: worlds * rows * seeds)
        }

    }

    private(set) var passes: [Pass] = []

    func adjointWordsPerWorld(_ solver: SteelMetalSolver) -> Int {
        passes.map { $0.adjointWordsPerWorld(solver) }.max() ?? 0
    }

    func finishRecording() {
        for pass in passes { pass.finishRecording() }
    }

    func captureActuation(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, rows: RowSystem,
                          params: SteelMetalSolver.Params) throws {
        mass = try SteelConstraintMassDifferential(solver, encoder: encoder, params: params, anchors: anchorInputs)
        actuation = try SteelActuationDifferential(solver, encoder: encoder, rows: rows, params: params)
    }

    func encodeActuationPullback(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
                                 motion: MotionInputs, seeds: Int = 1) throws -> MTLBuffer {
        guard let actuation, let first = passes.first, let jacobian = first.physicalJacobian, let mass else {
            throw SteelConfigurationError.unsupported("missing constraint actuation recording")
        }
        return try actuation.pullback(solver, encoder: encoder, first: first, jacobian: jacobian, frames: mass.frames,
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
            jacobian: motion.jacobian, workspace: motion.workspace)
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
        let anchors: MTLBuffer?
    }

    func transferContactHistory(
        _ solver: SteelMetalSolver, to earlier: SteelConstraintSolutionTape,
        encoder: MTLComputeCommandEncoder, incoming: MTLBuffer, targets: MTLBuffer, future: MTLBuffer?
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
        let workspace: SteelBackwardWorkspace?
        let directPose, incoming, force, targets, initialImpulses, status, response: MTLBuffer
        let jacobian: MTLBuffer?
    }

    func encodeMotionPullback(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
        poseSeed: MTLBuffer, speedSeed: MTLBuffer, seeds: Int = 1, poseSeedOffset: Int = 0, speedSeedOffset: Int = 0,
        workspace: SteelBackwardWorkspace? = nil, stored: StoredContactState? = nil,
        diagnostics: MTLBuffer? = nil
    ) throws -> MotionInputs {
        guard let first = passes.first, let physicalJ = first.physicalJacobian, let lib = solver.constraintPullbackLibrary
        else {
            throw SteelConfigurationError.unsupported("a recorded constraint endpoint is required")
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
        let response = try buffer(solver.bRowY.length / 4)
        let jacobian = mass?.hasMovingRows == true ? try buffer(solver.bRowJ.length / 4) : nil
        let positional = try buffer(n), work = try buffer(n), slip = try buffer(n)
        let impulse = try buffer(capacity, zero: true), rhs = try buffer(capacity)
        let targets = try buffer(4 * capacity, zero: true), status = try buffer(w, zero: true, reusable: false)
        let constraintWorkspace = try buffer(w * adjointWordsPerWorld(solver))
        func bind(_ values: [MTLBuffer], at first: Int) {
            for (i, b) in values.enumerated() { encoder.setBuffer(b, offset: 0, index: first + i) }
        }
        func run(_ name: String, _ count: Int) throws {
            let pipeline = try SteelShaderResources.backwardPipeline(name, in: lib)
            solver.dispatch(encoder, pipeline, threads: count * seeds)
        }
        // Only emitted rows participate in the solve and geometry pullback. Zero
        // their cotangents on the GPU rather than touching the full row capacity
        // on the CPU at each substep. Take the union across the recorded passes.
        let bound = passes.map { $0.rowBound ?? first.rows }.max() ?? first.rows
        if bound > 0 {
            var clear = SIMD4(UInt32(w), UInt32(first.rows), UInt32(bound), UInt32(jacobian == nil ? 0 : 1))
            encoder.setBytes(&clear, length: 16, index: 0)
            bind([response, jacobian ?? response], at: 1)
            try run("steel_clear_geometry_cotangents", w * bound * solver.rowStride)
        }
        var p = first.params
        func parameters() {
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        }
        parameters()
        var separate: UInt32 = passes.contains { $0.params.velocityPass != 0 } ? 1 : 0
        encoder.setBytes(&separate, length: 4, index: 1)
        bind([poseSeed, speedSeed, pose, incoming, force, positional, work], at: 2)
        encoder.setBuffer(poseSeed, offset: poseSeedOffset, index: 2)
        encoder.setBuffer(speedSeed, offset: speedSeedOffset, index: 3)
        if let eulerCoordinates, let eulerSpeed {
            bind([solver.bModel["topo"]!, eulerCoordinates, eulerSpeed, solver.bModel["jointXc"]!,
                  solver.bModel["bodyCom"]!], at: 9)
            try run("steel_euler_endpoint_pull", solver.model.jointCount)
        } else {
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
                workspace: constraintWorkspace, diagnostics: diagnostics,
                implicitRegularization: implicitRegularization)
            if let jacobian {
                try pass.accumulateTargetJacobian(solver, encoder: encoder, rhs: rhs, jacobian: jacobian, seeds: seeds)
            }
            try pass.encodeTargetPullback(solver: solver, encoder: encoder, rhs: rhs, rowInputs: targets, seeds: seeds)
            bind([slip, incoming], at: 0)
            try run("steel_add_speed_cotangent", n)
            if pass.params.velocityPass != 0 {
                bind([positional, work], at: 0)
                try run("steel_add_speed_cotangent", n)
            }
        }
        p = first.params
        parameters()
        bind(
            [first.inputs[0], first.inputs[1], physicalJ, targets, work, incoming, force, first.inputs[5], pose], at: 1)
        try run("steel_contact_input_cotangent", n)
        return MotionInputs(
            workspace: workspace, directPose: pose, incoming: incoming, force: force, targets: targets,
            initialImpulses: impulse,
            status: status, response: response, jacobian: jacobian)
    }
}
