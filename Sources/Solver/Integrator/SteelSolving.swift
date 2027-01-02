// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Collision
import Scene

/// Where a solver writes body poses for a consumer such as a renderer: two shared-storage buffers
/// of `float4` values, world-major, `posesPerWorld` entries per world of which the first
/// `bodiesPerWorld` are the solver's bodies in body order (a consumer may keep extra entries, such
/// as an anchor body, after them; they are left untouched). Positions are a body origin's
/// `(x, y, z, 0)`, rotations `(x, y, z, w)` with `w` the real part.
public struct SteelPoseTarget {
    public let positions: MTLBuffer
    public let rotations: MTLBuffer
    public let posesPerWorld: Int

    public init(positions: MTLBuffer, rotations: MTLBuffer, posesPerWorld: Int) {
        self.positions = positions
        self.rotations = rotations
        self.posesPerWorld = posesPerWorld
    }
}

/// A point of a body pulled toward a target, as the mouse does in a viewer.
public struct SteelPull: Sendable, Equatable {
    public var body: Int
    /// The grabbed point in the body's frame.
    public var localPoint: SIMD3<Float>
    public var target: SIMD3<Float>

    public init(body: Int, localPoint: SIMD3<Float>, target: SIMD3<Float>) {
        self.body = body
        self.localPoint = localPoint
        self.target = target
    }
}

/// What every solver shares with whoever drives it, whichever solve mode and backend it is.
///
/// The shared state has one layout, the model's: joint coordinates, joint rates and the controls
/// travel as a `SteelState`, and body poses go into a `SteelPoseTarget`. Everything else a solver
/// holds (rows, contacts, schedules, warm starts) is its own, allocated when it is created, and
/// no consumer sees it. A viewer, a headless runner or a benchmark therefore drives the CPU
/// reference, the serial Metal solvers and the colored step through the same calls.
public protocol SteelSolving: AnyObject {
    var worldCount: Int { get }
    /// Bodies per world in the shared layout.
    var bodiesPerWorld: Int { get }

    /// Advances `frames` frames of `substeps` solver steps of `dt` seconds each with the current
    /// controls, and returns when they are done. A solver that detects contacts once a frame does
    /// so at the start of each; to the others a frame is only so many steps.
    func advance(frames: Int, substeps: Int, dt: Float) throws
    /// Advances one frame of `substeps` solver steps of `dt` seconds each, calling `prepareStep`
    /// before each substep to populate `state`'s controls. Solvers that support GPU staging submit
    /// all substeps in one command buffer.
    func advanceFrame(
        substeps: Int, dt: Float, state: inout SteelState,
        prepareStep: (_ step: Int, _ state: inout SteelState) -> Bool
    ) throws
    /// Whether `advanceFrame(substeps:dt:state:prepareStep:)` batches all substeps into one submission.
    var supportsBatchedFrameControls: Bool { get }
    /// Copies the joint coordinates, the joint rates and the time into `state`; its controls are
    /// left alone.
    func download(into state: inout SteelState)
    /// Replaces drive targets, applied joint forces, and body wrenches.
    func uploadControls(_ state: SteelState) throws
    /// Replaces the whole state and clears the solver's history (warm starts, friction anchors,
    /// broken closures), for a reset.
    func upload(_ state: SteelState) throws
    /// Writes every body's pose after the last `advance` into `target`.
    func publishPoses(into target: SteelPoseTarget) throws

    /// Takes a pull, or nil to let go, and says whether the solver applies it itself. When it
    /// does not, the driver applies the pull as joint forces through `uploadControls`.
    func setPull(_ pull: SteelPull?) -> Bool
    /// Changes the solver options in place, keeping the state and the history; false when this
    /// solver fixes them at creation, and a new one has to be made from the current state.
    func setOptions(_ options: SteelOptions) -> Bool
    /// Changes gravity in place; false when this solver fixes it at creation.
    func setGravity(_ gravity: SIMD3<Float>) -> Bool

    /// GPU seconds of the last `advance`, for solvers that run on one.
    var lastGPUTime: Double? { get }
    /// The most constraint rows a world asked for during the last `advance`, for solvers with a
    /// row capacity; zero for the others.
    var peakRowDemand: Int { get }
    var brokenClosureCount: Int { get }
    /// Where contacts come from, in words.
    var contactPath: String { get }
}

public extension SteelSolving {
    var supportsBatchedFrameControls: Bool { false }

    func advanceFrame(
        substeps: Int, dt: Float, state: inout SteelState,
        prepareStep: (_ step: Int, _ state: inout SteelState) -> Bool
    ) throws {
        for step in 0..<substeps {
            if prepareStep(step, &state) {
                try uploadControls(state)
            }
            try advance(frames: 1, substeps: 1, dt: dt)
        }
    }
}

/// Backend used to run a loaded scene.
public enum SteelBackend: String, Hashable, Sendable, CaseIterable, CustomStringConvertible {
    /// `SteelCPUSolver`, the inspectable reference implementation.
    case cpu
    /// `SteelMetalSolver` (or the resident loop with a contact producer).
    case metal

    public var description: String { rawValue }

    /// Accepts `cpu` and `metal`, in any case.
    public init?(name: String) {
        self.init(rawValue: name.lowercased())
    }

    /// Builds the solver and uploads `state`, with cleared solver history.
    /// Throws `SteelMetalModelError` when the model exceeds a Metal kernel limit for the requested
    /// schedule, and other errors for Metal setup failures or an invalid state.
    ///
    /// - Parameters:
    ///   - contacts: when given, the scene collides by SteelCollision's colliders
    ///     in the binding. Immediate response and serial propagation read the contact producer,
    ///     while packed colored propagation collides the colliders itself.
    ///   - articulatedContactResponse: omitted for the mode default. Colored defaults to propagation
    ///     unless direct or eigenbasis closures require immediate response.
    ///   - frameDuration, substeps: the frame the colored step is packed for; every `advance` may
    ///     ask for another.
    public func makeSolver(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        mode: SteelSolveMode = .serial, contacts: RigidContactBinding? = nil,
        articulatedContactResponse: SteelArticulatedContactResponse? = nil,
        frameDuration: Float = 1.0 / 60, substeps: Int = 4, name: String = "scene"
    ) throws -> any SteelSolving {
        let response = articulatedContactResponse
            ?? mode.defaultResponse(for: options, hasClosures: !model.closureBodyA.isEmpty)
        if mode == .colored && self != .metal {
            throw SteelConfigurationError.unsupported("the colored step requires the Metal backend")
        }
        if mode == .colored && response == .propagation {
            guard let device = MTLCreateSystemDefaultDevice() else {
                throw SteelConfigurationError.unsupported("the colored step requires a Metal device")
            }
            let input = try ColoredSceneInput(
                name: name, model: model, state: state, options: options, frameDuration: Double(frameDuration),
                substeps: substeps, colliders: contacts.map { ($0.scene, $0.bodyTargets) })
            let colored = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device)
            colored.time = state.time
            try colored.uploadControls(state)
            return colored
        }
        switch self {
        case .cpu:
            let feed = try contacts.map {
                try CPUContactFeed($0, model: model, options: options, capacity: capacity)
            }
            return try CPUStepper(
                model: model, state: state, options: options, capacity: capacity, contacts: feed,
                response: response)
        case .metal:
            let configuration = SteelSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
            if let contacts {
                return try ResidentStepper(
                    model: model, state: state, options: options, capacity: capacity, contacts: contacts,
                    configuration: configuration)
            }
            return try MetalStepper(
                model: model, state: state, options: options, capacity: capacity,
                configuration: configuration)
        }
    }
}

/// `SteelCPUSolver`, with the state it steps and, when contacts come from SteelCollision's
/// producer, the feed that hands them over before every step.
private final class CPUStepper: SteelSolving {
    private let solver: SteelCPUSolver
    private let model: SteelModel
    private var state: SteelState
    private let contacts: CPUContactFeed?
    private(set) var peakRowDemand = 0

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        contacts: CPUContactFeed?,
        response: SteelArticulatedContactResponse
    ) throws {
        solver = try SteelCPUSolver(
            model: model, options: options,
            configuration: SteelSolverConfiguration(articulatedContactResponse: response), capacity: capacity)
        self.model = model
        self.state = state
        self.contacts = contacts
    }

    var worldCount: Int { model.worldCount }
    var bodiesPerWorld: Int { model.bodyCount / max(model.worldCount, 1) }

    func advance(frames: Int, substeps: Int, dt: Float) throws {
        peakRowDemand = 0
        for _ in 0..<frames * substeps {
            if let contacts {
                try solver.step(&state, contacts: try contacts.hostContacts(state), dt: dt)
            } else {
                try solver.stepChecked(&state, dt: dt)
            }
            peakRowDemand = max(peakRowDemand, solver.rowCapacityUsage.map(\.demanded).max() ?? 0)
        }
    }

    func download(into target: inout SteelState) {
        target.time = state.time
        target.q = state.q
        target.qd = state.qd
    }

    func uploadControls(_ controls: SteelState) {
        state.targetPos = controls.targetPos
        state.targetVel = controls.targetVel
        state.appliedTau = controls.appliedTau
        state.bodyWrenches = controls.bodyWrenches
    }

    func upload(_ replacement: SteelState) {
        solver.resetHistory()
        state = replacement
    }

    func publishPoses(into target: SteelPoseTarget) {
        let poses = solver.worldPoses(state)
        let positions = target.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = target.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for world in 0..<worldCount {
            for body in 0..<bodiesPerWorld {
                let pose = poses[world * bodiesPerWorld + body]
                positions[world * target.posesPerWorld + body] = SIMD4(pose.position, 0)
                rotations[world * target.posesPerWorld + body] = pose.rotation.vector
            }
        }
    }

    func setPull(_ pull: SteelPull?) -> Bool { false }
    /// Gravity is part of the model.
    func setGravity(_ gravity: SIMD3<Float>) -> Bool { false }
    func setOptions(_ options: SteelOptions) -> Bool {
        if options.closureWarmStart && solver.articulatedContactResponse != .immediate
            && !solver.model.closureBodyA.isEmpty { return false }
        solver.options = options
        return true
    }

    var lastGPUTime: Double? { nil }
    var brokenClosureCount: Int { solver.brokenClosureCount }
    var contactPath: String {
        contacts == nil ? "built-in contacts" : "producer contacts fed from the host every substep"
    }
}

/// Adapts the Metal solver and its shared pose buffers.
private final class MetalStepper: SteelSolving {
    private let solver: SteelMetalSolver
    private let model: SteelModel
    /// Publishes the solver's body poses on the GPU, created on first use.
    private var posePublisher: (publisher: SteelBodyPosePublisher, positions: MTLBuffer, rotations: MTLBuffer)?
    private(set) var peakRowDemand = 0

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        configuration: SteelSolverConfiguration
    ) throws {
        solver = try SteelMetalSolver(
            model: model, options: options, configuration: configuration, capacity: capacity)
        try solver.uploadChecked(state, resetSolverHistory: true)
        self.model = model
    }

    var worldCount: Int { model.worldCount }
    var bodiesPerWorld: Int { model.bodyCount / max(model.worldCount, 1) }

    func advance(frames: Int, substeps: Int, dt: Float) throws {
        try solver.run(steps: frames * substeps, dt: dt)
        peakRowDemand = solver.rowCapacityUsage.map(\.demanded).max() ?? 0
    }

    func download(into state: inout SteelState) { solver.download(into: &state) }
    func uploadControls(_ state: SteelState) { solver.uploadControls(state) }
    func upload(_ state: SteelState) throws { try solver.uploadChecked(state, resetSolverHistory: true) }

    func publishPoses(into target: SteelPoseTarget) throws {
        if posePublisher == nil {
            let bytes = max(model.bodyCount * 16, 16)
            guard let device = MTLCreateSystemDefaultDevice(),
                let positions = device.makeBuffer(length: bytes, options: .storageModeShared),
                let rotations = device.makeBuffer(length: bytes, options: .storageModeShared)
            else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "published body poses", bytes: bytes)
            }
            posePublisher = (
                try SteelBodyPosePublisher(solver: solver, positions: positions, rotations: rotations), positions,
                rotations
            )
        }
        try posePublisher!.publisher.publish()
        target.copy(
            positions: posePublisher!.positions, rotations: posePublisher!.rotations, worlds: worldCount,
            bodies: bodiesPerWorld)
    }

    func setPull(_ pull: SteelPull?) -> Bool { false }
    /// Gravity is part of the model.
    func setGravity(_ gravity: SIMD3<Float>) -> Bool { false }
    func setOptions(_ options: SteelOptions) -> Bool {
        if options.closureWarmStart != solver.options.closureWarmStart
            && !solver.model.closureBodyA.isEmpty { return false }
        solver.options = options
        return true
    }

    var lastGPUTime: Double? { solver.lastGPUTime }
    var brokenClosureCount: Int { solver.brokenClosureCount }
    var contactPath: String { "built-in contacts" }
}

/// `SteelResidentSolver`: Metal with SteelCollision's producer inside its loop, so no state comes
/// back to the host between steps.
private final class ResidentStepper: SteelSolving {
    private let solver: SteelResidentSolver
    private let model: SteelModel
    /// The resident state has no time of its own.
    private var time: Double
    private(set) var peakRowDemand = 0
    private var controlStaging: MTLBuffer?
    private var stagedBodyWrenches = false

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity, contacts: RigidContactBinding?,
        configuration: SteelSolverConfiguration
    ) throws {
        if let contacts {
            solver = try SteelResidentSolver(
                model: model, initialState: state, producer: try contacts.makeGPUProducer(),
                bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins, options: options,
                capacity: capacity, configuration: configuration)
            solver.contactCadence = .everySubstep
        } else {
            solver = try SteelResidentSolver(
                model: model, initialState: state, options: options, capacity: capacity,
                configuration: configuration)
        }
        self.model = model
        time = state.time
    }

    var worldCount: Int { model.worldCount }
    var bodiesPerWorld: Int { model.bodyCount / max(model.worldCount, 1) }

    var supportsBatchedFrameControls: Bool { true }

    func advance(frames: Int, substeps: Int, dt: Float) throws {
        peakRowDemand = 0
        defer { peakRowDemand = solver.lastRunRowDemand.max() ?? 0 }
        try solver.run(steps: frames * substeps, dt: dt)
        time += Double(frames * substeps) * Double(dt)
    }

    func advanceFrame(
        substeps: Int, dt: Float, state: inout SteelState,
        prepareStep: (_ step: Int, _ state: inout SteelState) -> Bool
    ) throws {
        guard substeps > 0 else { return }
        peakRowDemand = 0
        defer { peakRowDemand = solver.lastRunRowDemand.max() ?? 0 }
        let dofBytes = model.dofCount * MemoryLayout<Float>.stride
        let hasWrenches = !state.bodyWrenches.isEmpty
        let copyBytes =
            hasWrenches
            ? (model.dofCount * 3 + model.bodyCount * 6) * MemoryLayout<Float>.stride
            : model.dofCount * 3 * MemoryLayout<Float>.stride
        let strideBytes = ((max(copyBytes, 16) + 15) / 16) * 16
        let totalBytes = substeps * strideBytes
        if controlStaging == nil || controlStaging!.length < totalBytes {
            guard let buf = solver.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "resident control staging", bytes: totalBytes)
            }
            controlStaging = buf
        }
        let staging = controlStaging!
        let base = staging.contents()
        for step in 0..<substeps {
            _ = prepareStep(step, &state)
            let dst = base + step * strideBytes
            if dofBytes > 0 {
                state.targetPos.withUnsafeBytes { raw in
                    if let p = raw.baseAddress { dst.copyMemory(from: p, byteCount: dofBytes) }
                }
                state.targetVel.withUnsafeBytes { raw in
                    if let p = raw.baseAddress { (dst + dofBytes).copyMemory(from: p, byteCount: dofBytes) }
                }
                state.appliedTau.withUnsafeBytes { raw in
                    if let p = raw.baseAddress { (dst + 2 * dofBytes).copyMemory(from: p, byteCount: dofBytes) }
                }
            }
            if hasWrenches {
                let wrenchBytes = model.bodyCount * 6 * MemoryLayout<Float>.stride
                state.bodyWrenches.withUnsafeBytes { raw in
                    if let p = raw.baseAddress { (dst + 3 * dofBytes).copyMemory(from: p, byteCount: wrenchBytes) }
                }
            }
        }
        if hasWrenches != stagedBodyWrenches {
            try solver.uploadControls(state)
            stagedBodyWrenches = hasWrenches
        }
        try solver.runWithIdempotentInputCopy(steps: substeps, dt: dt) { command, residentState, step in
            guard copyBytes > 0 else { return }
            guard let blit = command.makeBlitCommandEncoder() else {
                throw SteelMetalRunError.commandEncoderUnavailable
            }
            blit.copy(
                from: staging, sourceOffset: step * strideBytes,
                to: residentState.controls, destinationOffset: 0, size: copyBytes)
            blit.endEncoding()
        }
        time += Double(substeps) * Double(dt)
    }

    func download(into state: inout SteelState) {
        // Every run is blocking, so the shared state buffers are complete.
        let buffers = solver.state
        state.q = Array(
            UnsafeBufferPointer(
                start: buffers.coordinates.contents().assumingMemoryBound(to: Float.self), count: model.coordCount))
        state.qd = Array(
            UnsafeBufferPointer(
                start: buffers.velocities.contents().assumingMemoryBound(to: Float.self), count: model.dofCount))
        state.time = time
    }

    func uploadControls(_ state: SteelState) throws {
        try solver.uploadControls(state)
        stagedBodyWrenches = !state.bodyWrenches.isEmpty
    }

    func upload(_ state: SteelState) throws {
        try solver.upload(state)
        stagedBodyWrenches = !state.bodyWrenches.isEmpty
        time = state.time
    }

    func publishPoses(into target: SteelPoseTarget) {
        let state = solver.state
        target.copy(
            positions: state.bodyPositions, rotations: state.bodyRotations, worlds: worldCount, bodies: bodiesPerWorld)
    }

    func setPull(_ pull: SteelPull?) -> Bool { false }
    /// Gravity is part of the model.
    func setGravity(_ gravity: SIMD3<Float>) -> Bool { false }
    /// The resident loop fixes its options when it is created.
    func setOptions(_ options: SteelOptions) -> Bool { false }

    var lastGPUTime: Double? { solver.lastGPUTime }
    var brokenClosureCount: Int { solver.brokenClosureCount }
    var contactPath: String {
        solver.usesExternalContacts ? "producer contacts in the resident loop" : "built-in contacts in the resident loop"
    }
}

private extension SteelPoseTarget {
    /// Copies world-major `float4` poses with `bodies` per world into this target's layout.
    func copy(positions: MTLBuffer, rotations: MTLBuffer, worlds: Int, bodies: Int) {
        let bytes = bodies * 16
        for world in 0..<worlds {
            let source = world * bodies * 16, destination = world * posesPerWorld * 16
            (self.positions.contents() + destination).copyMemory(from: positions.contents() + source, byteCount: bytes)
            (self.rotations.contents() + destination).copyMemory(from: rotations.contents() + source, byteCount: bytes)
        }
    }
}

/// Supplies fresh producer contacts from the current host state.
private final class CPUContactFeed {
    private let contacts: RigidContactBinding
    private let kinematics: SteelCPUSolver
    private let cpu: RigidContactCPUProducer
    private let contactCapacity: Int

    init(_ contacts: RigidContactBinding, model: SteelModel, options: SteelOptions, capacity: SteelCapacity) throws {
        self.contacts = contacts
        kinematics = SteelCPUSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
        contactCapacity = capacity.maxContactPairsPerWorld * collisionContactsPerPair * model.worldCount
        cpu = try contacts.makeCPUProducer()
    }

    func hostContacts(_ state: SteelState) throws -> RigidContactStream {
        let poses = kinematics.bodyPoseStream(state, sceneBodyOfSteelBody: contacts.bodyTargets)
        return try cpu.detect(poses: poses, capacity: contactCapacity)
    }
}

/// Contact slots per pair in the CPU stream (one manifold's worth).
private let collisionContactsPerPair = 8
