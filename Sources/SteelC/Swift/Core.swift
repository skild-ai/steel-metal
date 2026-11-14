// The only file of the C layer that touches the solver. At the module rename
// only these two imports change.
import SteelCore
import SteelMetal

import CSteel
import Foundation
import Metal
import simd

/// Classify a solver error into a C status code.
func steelClassify(_ error: Error) -> steel_status {
    switch error {
    case let error as FPGSMetalRunError:
        switch error {
        case .rowCapacityExceeded: return steel_status(STEEL_ERROR_CAPACITY)
        case .nonFiniteState: return steel_status(STEEL_ERROR_NON_FINITE)
        default: return steel_status(STEEL_ERROR_METAL)
        }
    case let error as FPGSStepError:
        switch error {
        case .rowCapacityExceeded: return steel_status(STEEL_ERROR_CAPACITY)
        case .nonFiniteState: return steel_status(STEEL_ERROR_NON_FINITE)
        }
    case is FPGSMetalModelError: return steel_status(STEEL_ERROR_UNSUPPORTED)
    case is FPGSInputError: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
    default: return steel_status(STEEL_ERROR_METAL)
    }
}

// MARK: - Model

/// Template for one world: a list of articulations, each a list of links.
/// Validates eagerly, because FPGSModel/FPGSJoint construction uses
/// preconditions that would terminate the host process.
final class SteelModelBuilder {
    private(set) var articulations: [[steel_link_desc]] = []
    var gravity = SIMD3<Float>(0, 0, -9.81)

    func beginArticulation() { articulations.append([]) }

    func addLink(_ link: steel_link_desc) throws -> Int32 {
        guard link.struct_size == UInt32(MemoryLayout<steel_link_desc>.size) else {
            throw SteelCError.invalid("steel_link_desc.struct_size is \(link.struct_size), expected \(MemoryLayout<steel_link_desc>.size)")
        }
        if articulations.isEmpty { beginArticulation() }
        let index = Int32(articulations[articulations.count - 1].count)
        guard let type = FPGSJointType(rawValue: link.joint_type) else {
            throw SteelCError.invalid("unknown joint type \(link.joint_type)")
        }
        if index == 0 {
            guard link.parent == -1 else { throw SteelCError.invalid("the first link of an articulation must have parent -1") }
        } else {
            guard link.parent >= 0 && link.parent < index else {
                throw SteelCError.invalid("link \(index): parent \(link.parent) must be an earlier link of the same articulation")
            }
            guard type != .free else { throw SteelCError.invalid("link \(index): free joints are only supported at articulation roots") }
        }
        func finite(_ name: String, _ values: [Float], nonnegative: Bool = false) throws {
            for value in values where !value.isFinite || (nonnegative && value < 0) {
                throw SteelCError.invalid("link \(index): \(name) must be finite\(nonnegative ? " and nonnegative" : "") (got \(value))")
            }
        }
        try finite("parent_anchor", tuple3(link.parent_anchor.position) + tuple4(link.parent_anchor.rotation))
        try finite("child_anchor", tuple3(link.child_anchor.position) + tuple4(link.child_anchor.rotation))
        try finite("axis", tuple3(link.axis))
        try finite("com", tuple3(link.com))
        try finite("mass", [link.mass], nonnegative: true)
        try finite("inertia", tuple3(link.inertia), nonnegative: true)
        try finite("gravity_scale", [link.gravity_scale], nonnegative: true)
        try finite("armature/target_ke/target_kd", [link.armature, link.target_ke, link.target_kd], nonnegative: true)
        try finite("passive_stiffness/passive_damping", [link.passive_stiffness, link.passive_damping], nonnegative: true)
        if (link.passive_stiffness != 0 || link.passive_damping != 0) && !(type == .ball || type == .revolute || type == .prismatic) {
            throw SteelCError.invalid("link \(index): passive stiffness/damping need a revolute, prismatic or ball joint")
        }
        for (name, value) in [("effort_limit", link.effort_limit), ("velocity_limit", link.velocity_limit),
                              ("limit_lower", link.limit_lower), ("limit_upper", link.limit_upper)] where value.isNaN {
            throw SteelCError.invalid("link \(index): \(name) is NaN")
        }
        guard link.limit_lower <= link.limit_upper else {
            throw SteelCError.invalid("link \(index): limit_lower > limit_upper")
        }
        for rotation in [link.parent_anchor.rotation, link.child_anchor.rotation] where simd_length(SIMD4(tuple4(rotation))) < 1e-6 {
            throw SteelCError.invalid("link \(index): anchor rotation quaternion is zero")
        }
        if (type == .revolute || type == .prismatic) && simd_length(SIMD3(tuple3(link.axis))) < 1e-6 {
            throw SteelCError.invalid("link \(index): joint axis is zero")
        }
        articulations[articulations.count - 1].append(link)
        return index
    }

    /// Instantiate `worlds` replicas. Every link gets one external collision
    /// shape (shape i -> local body i); the resident pipeline requires a
    /// nonempty shape table even when no producer ever emits a contact.
    func makeModel(worlds: Int) throws -> FPGSModel {
        let nonEmpty = articulations.filter { !$0.isEmpty }
        guard !nonEmpty.isEmpty else { throw SteelCError.invalid("model has no links") }
        var bodyBase = 0
        let built = nonEmpty.map { links -> FPGSArticulation in
            defer { bodyBase += links.count }
            let bodies = links.map { link in
                FPGSBody(mass: link.mass, inertia: F3(tuple3(link.inertia)), com: F3(tuple3(link.com)),
                         gravityScale: link.gravity_scale)
            }
            let joints = links.enumerated().map { index, link in
                FPGSJoint(type: FPGSJointType(rawValue: link.joint_type)!, parent: link.parent, child: Int32(index),
                          parentAnchor: transform(link.parent_anchor), childAnchor: transform(link.child_anchor),
                          axis: F3(tuple3(link.axis)), armature: link.armature,
                          targetKe: link.target_ke, targetKd: link.target_kd,
                          passiveStiffness: link.passive_stiffness, passiveDamping: link.passive_damping,
                          effortLimit: link.effort_limit, limitLower: link.limit_lower,
                          limitUpper: link.limit_upper, velocityLimit: link.velocity_limit)
            }
            return FPGSArticulation(bodies: bodies, joints: joints)
        }
        var model = FPGSModel(articulations: built, worlds: worlds, gravity: F3(gravity))
        model.contactBodyOfShape = (0..<bodyBase).map(Int32.init)
        return model
    }

    var linkCount: Int { articulations.reduce(0) { $0 + $1.count } }
}

private func tuple3(_ t: (Float, Float, Float)) -> [Float] { [t.0, t.1, t.2] }
private func tuple4(_ t: (Float, Float, Float, Float)) -> [Float] { [t.0, t.1, t.2, t.3] }

private func transform(_ t: steel_transform) -> Transform {
    let r = t.rotation
    let q = simd_normalize(simd_quatf(ix: r.0, iy: r.1, iz: r.2, r: r.3))
    return Transform(position: F3(t.position.0, t.position.1, t.position.2), rotation: q)
}

// MARK: - Collision producer

/// A collision producer that never emits a contact. The resident pipeline
/// requires a producer; this one lets articulations without collision (the
/// vertical slice) run until a real producer (analytic ground/primitive pairs,
/// or the scene I/O collision pipeline) is available.
///
/// Its motion target receives every body's pose from the resident solver's
/// publication pass (body i -> target i): float4 positions (xyz, w unused) and
/// float4 (x, y, z, w) rotations, which the C ABI exposes as the
/// BODY_POSITION / BODY_ROTATION output buffers.
final class SteelNullContactProducer: RigidContactMetalProducer {
    let device: MTLDevice
    let target: RigidBodyMetalMotionTarget
    private let batch: RigidContactMetalBatch
    private var reserved: MTLCommandBuffer?

    init(device: MTLDevice, bodyCount: Int) throws {
        func zeros(_ bytes: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate \(bytes) bytes for the contact producer")
            }
            memset(buffer.contents(), 0, bytes)
            return buffer
        }
        self.device = device
        let bytes = max(bodyCount, 1) * 16
        let rotations = try zeros(bytes)
        let quaternions = rotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(bodyCount, 1))
        for body in 0..<max(bodyCount, 1) { quaternions[body] = SIMD4(0, 0, 0, 1) }
        target = RigidBodyMetalMotionTarget(positions: try zeros(bytes), rotations: rotations,
            linearVelocities: try zeros(bytes), angularVelocities: try zeros(bytes), bodyCount: bodyCount)
        target.positions.label = "steel.body_position"
        target.rotations.label = "steel.body_rotation"
        // Capacity one pair; the header says zero pairs were emitted.
        let storage = RigidContactMetalStorage(records: try zeros(8 * 64), materials: try zeros(8 * 8),
            pairContactCounts: try zeros(4), pairShapes: try zeros(8), pairFeatures: try zeros(32),
            pairWorlds: try zeros(4), pairCapacity: 1)
        batch = RigidContactMetalBatch(storage: storage, header: try zeros(16))
    }

    func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget { target }

    func reserveRigidEncoding(into command: MTLCommandBuffer) throws {
        if let reserved, reserved !== command,
           reserved.status != .completed && reserved.status != .error {
            throw SteelCError(Int32(STEEL_ERROR_INTERNAL), "contact producer already reserved by an unfinished command")
        }
        reserved = command
    }

    func cancelRigidEncoding(_ command: MTLCommandBuffer) throws {
        if reserved === command { reserved = nil }
    }

    func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch { batch }
}

// MARK: - Simulation

/// Batched simulation with sim-owned, shared-storage I/O buffers.
///
/// The solver's own state buffers are only reachable inside the resident
/// run callbacks, so the observation and control buffers exposed through the
/// C ABI are separate MTLBuffers, copied on the GPU inside the step's command
/// buffer: controls -> solver before the first substep, solver q/qd ->
/// observations after the last substep.
final class SteelSimulation {
    static let inputIDs: [Int] = [Int(STEEL_BUFFER_TARGET_POS), Int(STEEL_BUFFER_TARGET_VEL), Int(STEEL_BUFFER_JOINT_TORQUE)]
    static let poseIDs: [Int] = [Int(STEEL_BUFFER_BODY_POSITION), Int(STEEL_BUFFER_BODY_ROTATION)]

    let device: MTLDevice
    let worlds, coordsPerWorld, dofsPerWorld, linksPerWorld: Int
    let dt: Float
    private let model: FPGSModel
    private let producer: SteelNullContactProducer
    private let resident: FPGSResidentSolver
    /// Forward kinematics only, for the body poses of reset states.
    private let kinematics: FPGSCPUSolver
    /// Indexed by steel_buffer_id.
    let buffers: [MTLBuffer]
    private let mask: MTLBuffer
    private var resetQ: [Float], resetQd: [Float]
    /// Body poses of the reset state (positions, then rotations), float4 per body.
    private var resetPoses: (positions: [SIMD4<Float>], rotations: [SIMD4<Float>]) = ([], [])
    private var resetPending = false
    private var bindings: [Int: (buffer: MTLBuffer, offset: Int)] = [:]
    private var failure: String?
    private(set) var time: Double = 0
    private(set) var substepCount: UInt64 = 0

    init(builder: SteelModelBuilder, desc: steel_sim_desc) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_sim_desc>.size) else {
            throw SteelCError.invalid("steel_sim_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_sim_desc>.size)")
        }
        guard desc.worlds >= 1 else { throw SteelCError.invalid("worlds must be at least 1") }
        guard desc.dt.isFinite && desc.dt > 0 else { throw SteelCError.invalid("dt must be finite and positive (got \(desc.dt))") }
        guard desc.iterations >= 1 else { throw SteelCError.invalid("iterations must be at least 1") }
        guard desc.max_rows_per_world >= 1, desc.max_contact_pairs_per_world >= 1 else {
            throw SteelCError.invalid("row and contact pair capacities must be at least 1")
        }
        let mode: FPGSGPUSolveMode
        switch desc.solve_mode {
        case steel_solve_mode(STEEL_SOLVE_SERIAL): mode = .serial
        case steel_solve_mode(STEEL_SOLVE_COLORED): mode = .colored
        default: throw SteelCError.invalid("unknown solve mode \(desc.solve_mode)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "no Metal device")
        }
        let worlds = Int(desc.worlds)
        let model = try builder.makeModel(worlds: worlds)
        var options = FPGSOptions()
        options.iterations = Int(desc.iterations)
        options.velocityIterations = Int(desc.velocity_iterations)
        let capacity = FPGSCapacity(maxRowsPerWorld: Int(desc.max_rows_per_world),
                                    maxContactPairsPerWorld: Int(desc.max_contact_pairs_per_world))
        let producer = try SteelNullContactProducer(device: device, bodyCount: model.bodyCount)
        let initial = FPGSState(model: model)
        resident = try FPGSResidentSolver(model: model, initialState: initial, producer: producer,
            bodyTargets: Array(0..<model.bodyCount),
            worldOrigins: Array(repeating: F3.zero, count: worlds),
            options: options, capacity: capacity, solveMode: mode)
        self.device = device
        self.model = model
        self.producer = producer
        kinematics = FPGSCPUSolver(model: model, options: options, capacity: FPGSCapacity(maxRowsPerWorld: 64),
                                   contactStorage: .externalOnly)
        self.worlds = worlds
        coordsPerWorld = model.coordCount / worlds
        dofsPerWorld = model.dofCount / worlds
        linksPerWorld = model.bodyCount / worlds
        dt = desc.dt
        func shared(_ count: Int, _ name: String) throws -> MTLBuffer {
            let bytes = max(count * 4, 16)
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate \(name) (\(bytes) bytes)")
            }
            memset(buffer.contents(), 0, bytes)
            buffer.label = "steel.\(name)"
            return buffer
        }
        buffers = [try shared(model.coordCount, "joint_q"), try shared(model.dofCount, "joint_qd"),
                   try shared(model.dofCount, "target_pos"), try shared(model.dofCount, "target_vel"),
                   try shared(model.dofCount, "joint_torque"),
                   producer.target.positions, producer.target.rotations]
        mask = try shared(worlds, "reset_mask")
        resetQ = initial.q
        resetQd = initial.qd
        write(initial.q, to: Int(STEEL_BUFFER_JOINT_Q))
        write(initial.qd, to: Int(STEEL_BUFFER_JOINT_QD))
        write(initial.targetPos, to: Int(STEEL_BUFFER_TARGET_POS))
        write(initial.targetVel, to: Int(STEEL_BUFFER_TARGET_VEL))
        publishResetPoses(initial.q)
    }

    /// Shape of a buffer, world-major: [worlds, n], or [worlds, links, 4] for body poses.
    func shape(_ id: Int) -> [Int] {
        if Self.poseIDs.contains(id) { return [worlds, linksPerWorld, 4] }
        return [worlds, id == Int(STEEL_BUFFER_JOINT_Q) ? coordsPerWorld : dofsPerWorld]
    }

    /// Element count of a buffer (all buffers are float32).
    func elementCount(_ id: Int) -> Int { shape(id).reduce(1, *) }

    /// Writes the body poses of the reset state `q` into the pose buffers and keeps a copy for
    /// masked resets. Forward kinematics on the CPU: `FPGSResidentSolver.readDeviceState` would
    /// publish them on the GPU, but after a failed step it re-reports that step's stale
    /// diagnostics, so it cannot serve set_state's recovery.
    private func publishResetPoses(_ q: [Float]) {
        var state = FPGSState(model: model)
        state.q = q
        let poses = kinematics.worldPoses(state)
        resetPoses = (poses.map { SIMD4($0.position, 0) }, poses.map { $0.rotation.vector })
        for (id, values) in [(Int(STEEL_BUFFER_BODY_POSITION), resetPoses.positions),
                             (Int(STEEL_BUFFER_BODY_ROTATION), resetPoses.rotations)] {
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress, bytes.count > 0 else { return }
                buffers[id].contents().copyMemory(from: base, byteCount: bytes.count)
            }
        }
    }

    private func write(_ values: [Float], to id: Int) {
        values.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress, bytes.count > 0 else { return }
            buffers[id].contents().copyMemory(from: base, byteCount: bytes.count)
        }
    }

    func bind(_ id: Int, buffer: MTLBuffer, offset: Int, length: Int) throws {
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        guard buffer.device.registryID == device.registryID else {
            throw SteelCError.invalid("bound MTLBuffer belongs to a different Metal device")
        }
        let expected = elementCount(id) * 4
        guard length == expected else {
            throw SteelCError.invalid("bound input has \(length) bytes, expected \(expected)")
        }
        guard offset >= 0, offset + length <= buffer.length else {
            throw SteelCError.invalid("bound range [\(offset), \(offset + length)) exceeds the MTLBuffer length \(buffer.length)")
        }
        bindings[id] = (buffer, offset)
    }

    func unbind(_ id: Int) throws {
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        bindings[id] = nil
    }

    func step(_ substeps: Int) throws {
        let bound = bindings
        bindings = [:]
        if let failure {
            throw SteelCError(Int32(STEEL_ERROR_SIM_FAILED), "simulation failed earlier (\(failure)); call set_state to recover")
        }
        guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
        let pending = resetPending
        let dofs = model.dofCount, coords = model.coordCount
        let inputs = Self.inputIDs.map { buffers[$0] }
        let (q, qd) = (buffers[Int(STEEL_BUFFER_JOINT_Q)], buffers[Int(STEEL_BUFFER_JOINT_QD)])
        var encodedAll = false
        do {
            try resident.run(steps: substeps, dt: dt, resetMask: pending ? mask : nil, afterStepInterval: substeps,
                beforeStep: { command, state, index in
                    guard index == 0 else { return }
                    guard let blit = command.makeBlitCommandEncoder() else {
                        throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                    }
                    for (id, source) in bound.sorted(by: { $0.key < $1.key }) {
                        blit.copy(from: source.buffer, sourceOffset: source.offset, to: self.buffers[id],
                                  destinationOffset: 0, size: dofs * 4)
                    }
                    // Controls are three global DOF blocks: position, velocity, torque.
                    if dofs > 0 {
                        for (block, input) in inputs.enumerated() {
                            blit.copy(from: input, sourceOffset: 0, to: state.controls,
                                      destinationOffset: block * dofs * 4, size: dofs * 4)
                        }
                    }
                    blit.endEncoding()
                },
                afterStep: { command, state, _ in
                    guard let blit = command.makeBlitCommandEncoder() else {
                        throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                    }
                    if coords > 0 { blit.copy(from: state.coordinates, sourceOffset: 0, to: q, destinationOffset: 0, size: coords * 4) }
                    if dofs > 0 { blit.copy(from: state.velocities, sourceOffset: 0, to: qd, destinationOffset: 0, size: dofs * 4) }
                    blit.endEncoding()
                    encodedAll = true
                })
        } catch {
            if encodedAll {
                // The command was submitted: the GPU consumed the reset mask and
                // advanced state. The resident solver now refuses to run until
                // upload, so record why.
                resetPending = false
                time += Double(substeps) * Double(dt)
                substepCount += UInt64(substeps)
                failure = String(describing: error)
            }
            throw error
        }
        resetPending = false
        time += Double(substeps) * Double(dt)
        substepCount += UInt64(substeps)
    }

    /// Mark worlds for reset (applied on the GPU at the start of the next
    /// step) and publish their reset state to the observation buffers now.
    func reset(_ selected: (Int) -> Bool) {
        let flags = mask.contents().assumingMemoryBound(to: UInt32.self)
        let q = buffers[Int(STEEL_BUFFER_JOINT_Q)].contents().assumingMemoryBound(to: Float.self)
        let qd = buffers[Int(STEEL_BUFFER_JOINT_QD)].contents().assumingMemoryBound(to: Float.self)
        let positions = buffers[Int(STEEL_BUFFER_BODY_POSITION)].contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = buffers[Int(STEEL_BUFFER_BODY_ROTATION)].contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let (nq, nd, nb) = (coordsPerWorld, dofsPerWorld, linksPerWorld)
        for world in 0..<worlds where selected(world) {
            flags[world] = 1
            resetPending = true
            for i in 0..<nq { q[world * nq + i] = resetQ[world * nq + i] }
            for i in 0..<nd { qd[world * nd + i] = resetQd[world * nd + i] }
            for i in world * nb..<(world + 1) * nb {
                positions[i] = resetPoses.positions[i]
                rotations[i] = resetPoses.rotations[i]
            }
        }
    }

    func setState(q: [Float], qd: [Float]) throws {
        guard q.count == model.coordCount else { throw SteelCError.invalid("q has \(q.count) values, expected \(model.coordCount)") }
        guard qd.count == model.dofCount else { throw SteelCError.invalid("qd has \(qd.count) values, expected \(model.dofCount)") }
        var state = FPGSState(model: model)
        state.q = q
        state.qd = qd
        // Controls are caller-owned inputs copied in by every step; the
        // uploaded values only seed the solver's per-world reset template.
        state.targetPos = Array(repeating: 0, count: model.dofCount)
        state.targetVel = Array(repeating: 0, count: model.dofCount)
        try resident.upload(state)
        resetQ = q
        resetQd = qd
        write(q, to: Int(STEEL_BUFFER_JOINT_Q))
        write(qd, to: Int(STEEL_BUFFER_JOINT_QD))
        memset(mask.contents(), 0, mask.length)
        resetPending = false
        failure = nil
        time = 0
        substepCount = 0
        publishResetPoses(q)
    }
}
