// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

/// Legacy probe descriptor retained for ABI compatibility; the unified implicit endpoint tape does not use probes.
public struct SteelFootProbe {
    public let link: Int
    public let point: SIMD3<Float>
    public let radius: Float

    public init(link: Int, point: SIMD3<Float>, radius: Float = 0) {
        self.link = link
        self.point = point
        self.radius = radius
    }
}

public enum SteelProbeTerrain {
    case plane(height: Float)
    case box(center: SIMD3<Float>, halfExtents: SIMD3<Float>)
}

/// Tracks contiguous recording generations across steps for reverse endpoint cursors.
public final class SteelContactAnchorHistory {
    public var generation: UInt64 = 0
    var expectedStep: UInt64 = 0

    public init() {}

    public func invalidate(_ mask: [Bool]? = nil) {
        if let mask, mask.allSatisfy({ !$0 }) { return }
        generation &+= 1
        expectedStep = UInt64.max
    }

    func expectNext(_ step: UInt64) {
        expectedStep = step
    }
}

package enum SteelBackwardBuffer: UInt32 {
    case factors, probeJacobian, probeSamples, driveGains, freeColumns, effectiveMass, activeDrives
    case rootQuaternions = 9
    case supportModes, contactBasis, contactGeometry, anchorBirth, anchorResponse, rigidDrift, constraintResponse,
        impulseHistoryTransport, impulseHistoryInputs, executedResponse
}

/// Reusable tape for a single synchronous serial control interval using the
/// unified implicit endpoint adjoint. Ordinary steps never write this tape.
public final class SteelBackwardTape {
    struct Config {
        var worlds, bodies, probes, maxRows: UInt32
        var duration, dt, band, friction: Float
        var center, halfSize: SIMD4<Float>
        var rigidRotations: UInt32 = 0
        var hasBodyDamping: UInt32 = 0
        var hasConstraintResponse: UInt32 = 0
    }

    struct FreeParameters {
        var gravity: SIMD4<Float>
        var counts: SIMD4<UInt32>
        var stops: SIMD4<Float>
        var rootAngularDamping: Float
        var newtonIntegrator: UInt32
        init(_ p: SteelMetalSolver.Params) {
            gravity = SIMD4(p.gravityX, p.gravityY, p.gravityZ, Float(p.hasWorldGravity))
            counts = SIMD4(p.bodyCount, p.dofCount, p.hasBodyWrenches, p.iterations)
            stops = SIMD4(p.beta, p.limitGap, p.limitSpeedScale, p.cfm)
            rootAngularDamping = p.angularDamping
            newtonIntegrator = 1
        }
    }

    private let resident: SteelResidentSolver
    private let solver: SteelMetalSolver
    private let executedResponse: SteelExecutedStepResponse
    package var hasExecutedResponse: Bool { true }
    package var requiresContactBlocks: Bool { false }
    private var endpointGeneration: UInt64 = 0
    private(set) var constraintSolution: SteelConstraintSolutionTape?
    package var impulseHistorySlots: Int { 0 }
    package var hasConstraintResponse: Bool { false }
    package var rigidRotationCount: UInt32 { 0 }
    package var anchorPointCount: UInt32 { 0 }
    public var contactRowCapacity: UInt32 { 0 }
    private weak var following: SteelBackwardTape?
    private var groupedRoot: (
        pipeline: MTLComputePipelineState, pose: MTLBuffer, offsets: MTLBuffer, layout: SIMD2<UInt32>
    )?
    private var config: Config
    private var recorded = false
    private var encoded = 0
    public let dofCount: Int
    public let siteCount: Int = 0
    public var implicitRegularization: Float = 0 {
        didSet { constraintSolution?.implicitRegularization = implicitRegularization }
    }
    public var forwardGPUTime: Double { resident.lastGPUTime }

    public init(
        resident: SteelResidentSolver, probes: [SteelFootProbe] = [], terrain: SteelProbeTerrain = .plane(height: 0),
        band: Float = 0.04, friction: Float = 0.8, barrierEnergy: Float = 0.00001,
        finiteDifference: Bool = false
    ) throws {
        let solver = resident.solver, m = solver.model, w = m.worldCount
        func fail(_ reason: String) -> SteelConfigurationError { .unsupported("serial backward tape: " + reason) }
        guard !solver.options.pinchBlocks else {
            throw fail("pinchBlocks are not supported")
        }
        guard !solver.options.patchWrenchContacts else {
            throw fail("patchWrenchContacts are not supported")
        }
        guard solver.articulatedTorsionK == nil else {
            throw fail("articulated contact torsion is not supported")
        }
        guard probes.isEmpty else {
            throw fail("legacy foot probes are removed; use the implicit endpoint tape")
        }
        guard !finiteDifference else {
            throw fail("legacy support-mode finite-difference probes are removed; use the implicit endpoint tape")
        }
        guard solver.articulatedContactResponse == .immediate, !solver.options.sleepEnabled else {
            throw fail("implicit endpoint tape requires immediate articulated contact response and sleep disabled")
        }
        guard w > 0, Self.hasReplicatedTopology(m) else {
            throw fail("batch worlds must have matching body, joint, and DOF topology")
        }
        let n = m.dofCount / w, b = m.bodyCount / w
        guard n > 0, band.isFinite, band > 0, friction.isFinite, friction >= 0 else {
            throw fail("positive DOF count and band and nonnegative friction required")
        }
        guard barrierEnergy.isFinite, barrierEnergy > 0 else { throw fail("positive contact barrier energy required") }
        let maxIndex = Int(UInt32.max)
        guard w <= maxIndex / n / n else {
            throw fail("tape exceeds the device indexing range")
        }
        let tree = Self.jointTree(m)
        guard tree.allSatisfy({ ($0.z != 3 || $0.x < 0) }),
            !solver.hasPrescribedMotion, m.authoredLinearDamping == 0, m.authoredAngularDamping == 0,
            w <= Int(UInt32.max) / 2 / n / n
        else {
            throw SteelConfigurationError.unsupported(
                "free-motion VJP requires a Newton rigid joint tree with scalar joints and optional moving root")
        }
        if m.jointFrictionLoadCoefficient.contains(where: { $0 != 0 }) {
            throw SteelConfigurationError.unsupported("free-motion VJP does not support load-dependent joint friction")
        }
        try resident.synchronize()
        try solver.enableTapeObservations()
        self.solver = solver
        self.resident = resident
        self.dofCount = m.dofCount
        self.config = Config(
            worlds: UInt32(w), bodies: UInt32(b), probes: 0, maxRows: UInt32(solver.maxRows),
            duration: 0, dt: 0, band: band, friction: friction, center: .zero, halfSize: .zero,
            hasBodyDamping: solver.hasBodyDamping ? 1 : 0)
        self.executedResponse = try SteelExecutedStepResponse(solver)
    }

    private static func hasReplicatedTopology(_ model: SteelModel) -> Bool {
        let worlds = model.worldCount
        guard model.jointCount == model.bodyCount, model.jointCount.isMultiple(of: worlds),
            model.dofCount.isMultiple(of: worlds), model.coordCount.isMultiple(of: worlds),
            model.articulationCount.isMultiple(of: worlds)
        else { return false }
        let joints = model.jointCount / worlds
        let dofs = model.dofCount / worlds
        let coordinates = model.coordCount / worlds
        let articulations = model.articulationCount / worlds

        for world in 0..<worlds {
            let jointBase = world * joints
            let articulationBase = world * articulations
            for local in 0..<joints {
                let joint = jointBase + local
                let ancestor = model.jointAncestor[local]
                let expectedAncestor = ancestor < 0 ? ancestor : ancestor + Int32(jointBase)
                guard model.bodyWorld[joint] == Int32(world), model.jointChild[joint] == Int32(joint),
                    model.jointAncestor[joint] == expectedAncestor, model.jointType[joint] == model.jointType[local],
                    model.jointD6LinearDofCount[joint] == model.jointD6LinearDofCount[local],
                    model.jointQdStart[joint] == model.jointQdStart[local] + Int32(world * dofs),
                    model.jointQStart[joint] == model.jointQStart[local] + Int32(world * coordinates),
                    model.jointArticulation[joint] == model.jointArticulation[local] + Int32(articulationBase)
                else { return false }
            }
            for local in 0..<articulations {
                let articulation = articulationBase + local
                guard model.articulationWorld[articulation] == Int32(world),
                    model.articulationJointStart[articulation] == model.articulationJointStart[local] + Int32(jointBase),
                    model.articulationDofCount[articulation] == model.articulationDofCount[local]
                else { return false }
            }
        }
        return true
    }

    static func jointTree(_ m: SteelModel) -> [SIMD4<Int32>] {
        (0..<(m.jointCount / m.worldCount)).map { j in
            var kind = m.jointType[j]
            if kind == SteelJointType.d6.rawValue {
                kind += 16 * m.jointD6LinearDofCount[j] + 128 * (m.jointQdStart[j + 1] - m.jointQdStart[j])
            }
            return SIMD4(m.jointAncestor[j], m.jointChild[j], kind, m.jointQdStart[j])
        }
    }

    static func encodeInverseDynamics(
        _ solver: SteelMetalSolver, encoder enc: MTLComputeCommandEncoder,
        config: inout Config, properties: inout FreeParameters, tree: MTLBuffer,
        acceleration: MTLBuffer, columns: MTLBuffer, loads: MTLBuffer?,
        pipeline: MTLComputePipelineState
    ) {
        let m = solver.bModel
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        let inputs = [
            tree, solver.bBodyQ, solver.bBodyComWorld, m["jointXc"]!, m["bodyCom"]!,
            m["bodyMass"]!, m["bodyInertia"]!, solver.bJointS, solver.bQdWork, acceleration, solver.bControls,
        ]
        for (i, b) in inputs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 12)
        for (i, b) in [m["worldGravity"]!, m["jointArticulation"]!, columns].enumerated() {
            enc.setBuffer(b, offset: 0, index: 13 + i)
        }
        if let loads { enc.setBuffer(loads, offset: 0, index: 16) }
        enc.setBuffer(m["dofParams"]!, offset: 0, index: 17)
        enc.setBuffer(m["jointXp"]!, offset: 0, index: 18)
        solver.dispatch(enc, pipeline, threads: 2 * solver.model.dofCount, threadgroup: 32)
    }

    private func startConstraintRecording() {
        executedResponse.reset()
        let next =
            constraintSolution?.nextRecording(on: solver.device) ?? SteelConstraintSolutionTape(recordingEndpoint: true)
        next.implicitRegularization = implicitRegularization
        constraintSolution = next
    }

    package func validateExecutedPullback() throws { try executedResponse.validate() }

    package func prepareEndpoint(history: SteelContactAnchorHistory, step: UInt64) {
        if history.expectedStep != step { history.invalidate() }
        history.invalidate()
        history.expectNext(step + 1)
        endpointGeneration = history.generation
    }

    package func discardRecording() {
        recorded = false
    }

    package func record(
        substeps: Int, dt: Float, blockingStep: Bool = false, advance: () throws -> Void
    ) throws {
        recorded = false
        if !blockingStep { try resident.synchronize() }
        try steelValidateTimeStep(dt)
        guard substeps == 1 else {
            throw SteelConfigurationError.unsupported("a native tape records one physics substep; use recordSequence for held controls")
        }
        guard solver.recordingTape == nil else {
            throw SteelConfigurationError.unsupported("nested backward tape recording")
        }
        encoded = 0
        startConstraintRecording()
        config.duration = dt
        config.dt = dt
        solver.recordingTape = self
        defer { solver.recordingTape = nil }
        try advance()
        if !blockingStep { try resident.synchronize() }
        guard encoded == substeps, resident.lastRunFailures.isEmpty else {
            throw SteelConfigurationError.unsupported("incomplete or failed tape interval")
        }
        constraintSolution?.finishRecording()
        recorded = true
    }

    package static func recordSequence(
        _ tapes: [SteelBackwardTape], dt: Float, everySubstep: Bool = true,
        blockingStep: Bool = false, advance: () throws -> Void
    ) throws {
        guard let first = tapes.first, first.solver.recordingTape == nil,
            tapes.allSatisfy({ $0.resident === first.resident }),
            Set(tapes.map(ObjectIdentifier.init)).count == tapes.count
        else { throw SteelConfigurationError.unsupported("a sequence needs distinct tapes from one serial simulator") }
        try steelValidateTimeStep(dt)
        if !blockingStep { try first.resident.synchronize() }
        for tape in tapes { tape.recorded = false }
        let solver = first.solver, model = solver.model
        let roots = (0..<(model.jointCount / model.worldCount)).compactMap { joint -> UInt32? in
            guard model.jointType[joint] == SteelJointType.free.rawValue, model.jointAncestor[joint] < 0 else { return nil }
            return UInt32(model.jointQStart[joint]) + 3
        }
        if !roots.isEmpty && tapes.contains(where: { $0.groupedRoot == nil }) {
            let source = try SteelShaderResources.source("Serial/RootSnapshot")
            let library = try SteelShaderResources.library(
                device: solver.device, source: source, options: MTLCompileOptions())
            let pipeline = try SteelShaderResources.backwardPipeline("backward_root_snapshot", in: library)
            let layout = SIMD2(UInt32(model.coordCount / model.worldCount), UInt32(roots.count))
            guard let offsets = roots.withUnsafeBytes({ raw in
                solver.device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }) else { throw SteelConfigurationError.unsupported("cannot allocate root snapshot offsets") }
            for tape in tapes where tape.groupedRoot == nil {
                guard let pose = solver.device.makeBuffer(
                    length: model.worldCount * roots.count * 16, options: .storageModeShared)
                else { throw SteelConfigurationError.unsupported("cannot allocate root snapshots") }
                tape.groupedRoot = (pipeline, pose, offsets, layout)
            }
        }
        for (i, tape) in tapes.enumerated() {
            tape.encoded = 0
            tape.startConstraintRecording()
            tape.config.dt = dt
            tape.config.duration = dt
            tape.following = i + 1 < tapes.count ? tapes[i + 1] : nil
        }
        let previousCadence = first.resident.contactCadence
        if everySubstep { first.resident.contactCadence = .everySubstep }
        solver.recordingTape = first
        defer {
            solver.recordingTape = nil
            first.resident.contactCadence = previousCadence
            for tape in tapes { tape.following = nil }
        }
        try advance()
        if !blockingStep { try first.resident.synchronize() }
        guard first.resident.lastRunFailures.isEmpty && tapes.allSatisfy({ $0.encoded == 1 }) else {
            throw SteelConfigurationError.unsupported("incomplete grouped tape recording")
        }
        for tape in tapes {
            tape.constraintSolution?.finishRecording()
            tape.recorded = true
        }
    }

    func capture(_ enc: MTLComputeCommandEncoder, dt: Float) throws {
        guard dt == config.dt else { throw SteelConfigurationError.unsupported("tape timestep mismatch") }
        encoded += 1
    }

    func finishConstraintCapture(_ enc: MTLComputeCommandEncoder) throws {}

    func collectLoad(_ enc: MTLComputeCommandEncoder, positionVelocity: MTLBuffer) {
        if let root = groupedRoot {
            var layout = root.layout
            enc.setBuffer(solver.bQ, offset: 0, index: 0)
            enc.setBuffer(root.pose, offset: 0, index: 1)
            enc.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
            var worlds = config.worlds
            enc.setBytes(&worlds, length: 4, index: 3)
            enc.setBuffer(root.offsets, offset: 0, index: 4)
            solver.dispatch(enc, root.pipeline, threads: Int(worlds) * Int(layout.y))
        }
        if let following { solver.recordingTape = following }
    }

    package func copyAnchorLineage(
        generation: inout UInt64, origins: UnsafeMutableBufferPointer<UInt64>, indices: UnsafeMutableBufferPointer<Int32>
    ) throws {
        guard recorded, origins.isEmpty, indices.isEmpty else {
            throw SteelConfigurationError.unsupported("incorrect anchor lineage shape or missing recording")
        }
        generation = endpointGeneration
    }

    public func copyNormalImpulses(to output: UnsafeMutableBufferPointer<Float>) throws {
        guard recorded, output.isEmpty else {
            throw SteelConfigurationError.unsupported("expected empty probe impulse readout for implicit endpoint tape")
        }
    }

    package func copyContactResiduals(to output: UnsafeMutableBufferPointer<Float>) throws {
        guard recorded, output.count == Int(config.worlds) else {
            throw SteelConfigurationError.unsupported("expected one residual per world on a completed tape")
        }
        output.initialize(repeating: 0)
    }

    package func recordedBuffer(_ kind: SteelBackwardBuffer) throws -> MTLBuffer {
        let buffer: MTLBuffer? = switch kind {
        case .rootQuaternions: groupedRoot?.pose
        case .executedResponse:
            if recorded, let constraintSolution {
                try executedResponse.columns(solver, constraintSolution)
            } else {
                nil
            }
        default: nil
        }
        guard recorded, let buffer else {
            throw SteelConfigurationError.unsupported("expected a recorded tape buffer: \(kind)")
        }
        return buffer
    }

    package static func pullEndpoints(
        _ tapes: [SteelBackwardTape], seeds: MTLBuffer, results: [MTLBuffer],
        residuals: UnsafeMutableBufferPointer<Float>? = nil
    ) throws -> [Double] {
        let cursor = try ReverseCursor(tapes)
        return try cursor.pull(start: 0, seeds: seeds, results: results, residuals: residuals)
    }

    package final class ReverseCursor {
        private let tapes: [SteelBackwardTape]
        private let generation: UInt64
        private var end: Int
        private var stored: SteelConstraintSolutionTape.StoredContactState?

        package init(_ tapes: [SteelBackwardTape]) throws {
            guard let first = tapes.first,
                tapes.allSatisfy({ $0.recorded && $0.resident === first.resident }),
                zip(tapes, tapes.dropFirst()).allSatisfy({ $1.endpointGeneration == $0.endpointGeneration + 1 })
            else { throw SteelConfigurationError.unsupported("expected consecutive endpoint tapes from one simulator") }
            self.tapes = tapes
            generation = first.endpointGeneration
            end = tapes.count
        }

        package func pull(
            start: Int, seeds: MTLBuffer, results: [MTLBuffer], seedOffset: Int = 0, resultStride: Int = 0,
            residuals: UnsafeMutableBufferPointer<Float>? = nil
        ) throws -> [Double] {
            guard start >= 0, start < end, results.count == end - start,
                (max(0, start - 1)..<end).allSatisfy({ i in
                    tapes[i].recorded && tapes[i].endpointGeneration == generation + UInt64(i)
                })
            else { throw SteelConfigurationError.unsupported("expected the next unchanged reverse interval") }
            let solver = tapes[start].solver
            let diagnosticBytes = solver.model.worldCount * MemoryLayout<SIMD4<Float>>.stride
            let worldSteps = results.count * solver.model.worldCount
            let fields = residuals?.count == 5 * worldSteps ? 5 : 4
            let diagnostics = try residuals.map { out -> MTLBuffer in
                guard out.count == worldSteps * fields else {
                    throw SteelConfigurationError.unsupported("expected four residuals and an optional roundoff flag per substep and world")
                }
                guard let b = solver.device.makeBuffer(length: diagnosticBytes, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "solve residuals", bytes: diagnosticBytes)
                }
                return b
            }
            var elapsed = [Double](repeating: 0, count: results.count)
            var pending: [(Int, MTLCommandBuffer, SteelExecutedStepResponse)] = []
            let depth = diagnostics == nil ? 2 : 1
            func completeOldest() throws {
                let (i, command, response) = pending.removeFirst()
                command.waitUntilCompleted()
                guard command.status == .completed else {
                    throw SteelMetalRunError.executionFailed(
                        status: Int(command.status.rawValue),
                        message: command.error?.localizedDescription ?? "endpoint sequence pullback failed")
                }
                try response.validate()
                if let out = residuals?.baseAddress, let diagnostics {
                    let samples = diagnostics.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                    for world in 0..<solver.model.worldCount {
                        let v = samples[world], row = out.advanced(by: (i * solver.model.worldCount + world) * fields)
                        row[0] = v.x
                        row[1] = v.y
                        row[2] = v.z
                        row[3] = abs(v.w)
                        if fields == 5 { row[4] = v.w.sign == .minus ? 1 : 0 }
                    }
                }
                elapsed[i] = command.gpuEndTime - command.gpuStartTime
            }
            defer { for (_, command, _) in pending { command.waitUntilCompleted() } }
            let upper = end
            end = -1
            for i in (start..<upper).reversed() {
                let local = i - start
                if pending.count == depth { try completeOldest() }
                let t = tapes[i]
                guard let solution = t.constraintSolution,
                    let command = solver.queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
                else { throw SteelMetalRunError.commandEncoderUnavailable }
                solution.implicitRegularization = t.implicitRegularization
                do {
                    if let diagnostics { memset(diagnostics.contents(), 0, diagnosticBytes) }
                    let initial = try t.executedResponse.encode(
                        solver, solution, encoder: encoder,
                        inputs: i + 1 == upper ? seeds : results[local + 1], output: results[local],
                        inputOffset: i + 1 == upper ? seedOffset : (local + 1) * resultStride,
                        outputOffset: local * resultStride, command: command, stored: stored, diagnostics: diagnostics)
                    if i > 0, let old = tapes[i - 1].constraintSolution {
                        stored = try solution.transferContactHistory(
                            solver, to: old, encoder: encoder, incoming: initial.impulses, targets: initial.targets,
                            future: stored?.anchors)
                    }
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                command.commit()
                pending.append((local, command, t.executedResponse))
            }
            while !pending.isEmpty { try completeOldest() }
            end = start
            return elapsed
        }
    }

    public func encodeBackward(
        into enc: MTLComputeCommandEncoder, stateSeeds: MTLBuffer,
        normalImpulseSeeds: MTLBuffer, gradients: MTLBuffer
    ) throws {
        try encodeBackward(
            into: enc, stateSeeds: stateSeeds, normalImpulseSeeds: normalImpulseSeeds,
            gradients: gradients, command: nil)
    }

    package func encodeBackward(
        into enc: MTLComputeCommandEncoder, stateSeeds: MTLBuffer, normalImpulseSeeds: MTLBuffer,
        gradients: MTLBuffer, command: MTLCommandBuffer?
    ) throws {
        guard recorded, stateSeeds.length >= 8 * dofCount, gradients.length >= 20 * dofCount,
            [stateSeeds, normalImpulseSeeds, gradients].allSatisfy({ $0.device.registryID == solver.device.registryID }),
            stateSeeds !== gradients, normalImpulseSeeds !== gradients,
            let constraintSolution
        else {
            throw SteelConfigurationError.unsupported(
                "tape requires a completed recording and distinct, correctly sized Metal buffers")
        }
        constraintSolution.implicitRegularization = implicitRegularization
        try executedResponse.encode(
            solver, constraintSolution, encoder: enc, inputs: stateSeeds, output: gradients, command: command)
    }
}
