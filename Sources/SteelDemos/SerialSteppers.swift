import Foundation
import Metal
import SteelCollision
import SteelCore
import SteelMetal

/// The serial solvers behind `SteelSolving`: the CPU reference stepping a host state, the Metal
/// solver stepping its own buffers, and the resident loop, which keeps poses, detection and the
/// solve on the GPU. `DemoSolver` picks one.

/// `SteelCPUSolver`, with the state it steps and, when contacts come from SteelCollision's
/// producer, the feed that hands them over before every step.
final class CPUStepper: SteelSolving {
    private let solver: SteelCPUSolver
    private let model: SteelModel
    private var state: SteelState
    private let contacts: DemoContactFeed?
    private(set) var peakRowDemand = 0

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        contacts: DemoContactFeed?,
        response: SteelArticulatedContactResponse
    ) throws {
        solver =
            response == .immediate
            ? SteelCPUSolver(model: model, options: options, capacity: capacity)
            : try SteelCPUSolver(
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
        solver.options = options
        return true
    }

    var lastGPUTime: Double? { nil }
    var brokenClosureCount: Int { solver.brokenClosureCount }
    var contactPath: String {
        contacts == nil ? "built-in contacts" : "producer contacts fed from the host every substep"
    }
}

/// `SteelMetalSolver`. With a contact feed it reads the state back every substep to publish poses
/// to the producer (scenes the resident loop does not take: prescribed rotation, sleeping).
final class MetalStepper: SteelSolving {
    private let solver: SteelMetalSolver
    private let model: SteelModel
    private let contacts: DemoContactFeed?
    /// The state read back for the contact feed.
    private var readback: SteelState
    /// Publishes the solver's body poses on the GPU, created on first use.
    private var posePublisher: (publisher: SteelBodyPosePublisher, positions: MTLBuffer, rotations: MTLBuffer)?
    private var steppedGPUTime: Double?
    private(set) var peakRowDemand = 0

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
        contacts: DemoContactFeed?,
        response: SteelArticulatedContactResponse
    ) throws {
        solver = try SteelMetalSolver(
            model: model, options: options, capacity: capacity, articulatedContactResponse: response)
        try solver.uploadChecked(state, resetSolverHistory: true)
        self.model = model
        self.contacts = contacts
        readback = state
    }

    var worldCount: Int { model.worldCount }
    var bodiesPerWorld: Int { model.bodyCount / max(model.worldCount, 1) }

    func advance(frames: Int, substeps: Int, dt: Float) throws {
        steppedGPUTime = nil
        guard let contacts else {
            try solver.run(steps: frames * substeps, dt: dt)
            peakRowDemand = solver.rowCapacityUsage.map(\.demanded).max() ?? 0
            return
        }
        peakRowDemand = 0
        var seconds = 0.0
        for _ in 0..<frames * substeps {
            solver.download(into: &readback)
            try solver.run(steps: 1, dt: dt, metalContacts: try contacts.deviceContacts(readback, dt: dt))
            seconds += solver.lastGPUTime
            peakRowDemand = max(peakRowDemand, solver.rowCapacityUsage.map(\.demanded).max() ?? 0)
        }
        steppedGPUTime = seconds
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
        solver.options = options
        return true
    }

    var lastGPUTime: Double? { steppedGPUTime ?? solver.lastGPUTime }
    var brokenClosureCount: Int { solver.brokenClosureCount }
    var contactPath: String {
        contacts == nil ? "built-in contacts" : "producer contacts fed from the host every substep"
    }
}

/// `SteelResidentSolver`: Metal with SteelCollision's producer inside its loop, so no state comes
/// back to the host between steps.
final class ResidentStepper: SteelSolving {
    private let solver: SteelResidentSolver
    private let model: SteelModel
    /// The resident state has no time of its own.
    private var time: Double
    private(set) var peakRowDemand = 0

    init(
        model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity, contacts: DemoContacts,
        response: SteelArticulatedContactResponse
    ) throws {
        solver = try SteelResidentSolver(
            model: model, initialState: state, producer: try contacts.makeGPUProducer(),
            bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins, options: options,
            capacity: capacity, articulatedContactResponse: response)
        self.model = model
        time = state.time
    }

    var worldCount: Int { model.worldCount }
    var bodiesPerWorld: Int { model.bodyCount / max(model.worldCount, 1) }

    func advance(frames: Int, substeps: Int, dt: Float) throws {
        peakRowDemand = 0
        defer { peakRowDemand = solver.lastRunRowDemand.max() ?? 0 }
        try solver.run(steps: frames * substeps, dt: dt)
        time += Double(frames * substeps) * Double(dt)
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

    func uploadControls(_ state: SteelState) {
        let controls = solver.state.controls.contents().assumingMemoryBound(to: Float.self)
        for (block, values) in [state.targetPos, state.targetVel, state.appliedTau].enumerated() {
            precondition(values.count == model.dofCount, "control block has the wrong size")
            values.withUnsafeBufferPointer { source in
                if let base = source.baseAddress {
                    (controls + block * model.dofCount).update(from: base, count: values.count)
                }
            }
        }
    }

    func upload(_ state: SteelState) throws {
        try solver.upload(state)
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
    var contactPath: String { "producer contacts in the resident loop" }
}

extension SteelPoseTarget {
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
