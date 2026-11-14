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
    case let error as FPGSResidentError:
        switch error {
        case .failedWorlds: return steel_status(STEEL_ERROR_SIM_FAILED)
        case .contactsIncomplete: return steel_status(STEEL_ERROR_CAPACITY)
        case .unsupported: return steel_status(STEEL_ERROR_UNSUPPORTED)
        case .reentrant, .invalidWorlds, .invalidState, .foreignSnapshot:
            return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
        }
    case let error as FPGSConfigurationError:
        switch error {
        // Newton raises ValueError for this combination.
        case .coloredRequiresPropagation: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
        case .unsupported: return steel_status(STEEL_ERROR_UNSUPPORTED)
        }
    case is FPGSMetalModelError: return steel_status(STEEL_ERROR_UNSUPPORTED)
    case is FPGSInputError: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
    case is FPGSShaderResourceError: return steel_status(STEEL_ERROR_METAL)
    default: return steel_status(STEEL_ERROR_METAL)
    }
}

/// The shader directory as a C string with static storage.
func steelShaderDirectory() throws -> UnsafePointer<CChar> {
    let path = try FPGSShaderResources.shaderDirectory().path
    shaderDirectoryLock.lock()
    defer { shaderDirectoryLock.unlock() }
    if let cached = shaderDirectoryString { return UnsafePointer(cached) }
    let copy = strdup(path)!
    shaderDirectoryString = copy
    return UnsafePointer(copy)
}
private let shaderDirectoryLock = NSLock()
nonisolated(unsafe) private var shaderDirectoryString: UnsafeMutablePointer<CChar>?

// MARK: - Model

/// Template for one world: a list of articulations, each a list of links.
/// Validates eagerly, because FPGSModel/FPGSJoint construction uses
/// preconditions that would terminate the host process.
final class SteelModelBuilder {
    private(set) var articulations: [[steel_link_desc]] = []
    var gravity = SIMD3<Float>(0, 0, -9.81)
    var ground: (enabled: Bool, friction: Float, restitution: Float) = (false, 0.8, 0)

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
        try finite("shape_size", tuple3(link.shape_size), nonnegative: true)
        try finite("friction", [link.friction], nonnegative: true)
        guard link.restitution.isFinite, link.restitution >= 0, link.restitution <= 1 else {
            throw SteelCError.invalid("link \(index): restitution must be in [0, 1] (got \(link.restitution))")
        }
        _ = try shape(link, index: index)
        for rotation in [link.parent_anchor.rotation, link.child_anchor.rotation] where simd_length(SIMD4(tuple4(rotation))) < 1e-6 {
            throw SteelCError.invalid("link \(index): anchor rotation quaternion is zero")
        }
        if (type == .revolute || type == .prismatic) && simd_length(SIMD3(tuple3(link.axis))) < 1e-6 {
            throw SteelCError.invalid("link \(index): joint axis is zero")
        }
        articulations[articulations.count - 1].append(link)
        return index
    }

    /// The collision shape of a link, validated.
    func shape(_ link: steel_link_desc, index: Int32) throws -> FPGSShape {
        let size = tuple3(link.shape_size)
        func positive(_ values: ArraySlice<Float>) throws {
            guard values.allSatisfy({ $0 > 0 }) else {
                throw SteelCError.invalid("link \(index): shape_size \(Array(values)) must be positive")
            }
        }
        switch link.shape_type {
        case steel_shape_type(STEEL_SHAPE_NONE): return .none
        case steel_shape_type(STEEL_SHAPE_SPHERE): try positive(size[0..<1]); return .sphere(radius: size[0])
        case steel_shape_type(STEEL_SHAPE_BOX): try positive(size[0..<3]); return .box(F3(size[0], size[1], size[2]))
        case steel_shape_type(STEEL_SHAPE_CAPSULE):
            try positive(size[0..<1])
            guard size[1] >= 0 else { throw SteelCError.invalid("link \(index): capsule half length is negative") }
            return .capsule(radius: size[0], halfLength: size[1])
        default: throw SteelCError.invalid("link \(index): unknown shape type \(link.shape_type)")
        }
    }

    /// Instantiate `worlds` replicas. Contacts come from the solver's built-in
    /// narrow phase over these shapes and the ground plane; a link never
    /// collides with its parent link.
    func makeModel(worlds: Int) throws -> FPGSModel {
        let nonEmpty = articulations.filter { !$0.isEmpty }
        guard !nonEmpty.isEmpty else { throw SteelCError.invalid("model has no links") }
        var bodyBase = 0
        var excluded = Set<UInt64>()
        let built = try nonEmpty.map { links -> FPGSArticulation in
            defer { bodyBase += links.count }
            let bodies = try links.enumerated().map { index, link in
                FPGSBody(mass: link.mass, inertia: F3(tuple3(link.inertia)), com: F3(tuple3(link.com)),
                         shape: try shape(link, index: Int32(index)), friction: link.friction,
                         restitution: link.restitution, gravityScale: link.gravity_scale)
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
            for (index, link) in links.enumerated() where link.parent >= 0 {
                let a = UInt64(bodyBase + Int(link.parent)), b = UInt64(bodyBase + index)
                excluded.insert(min(a, b) << 32 | max(a, b))
            }
            return FPGSArticulation(bodies: bodies, joints: joints)
        }
        var model = FPGSModel(articulations: built, worlds: worlds, gravity: F3(gravity))
        model.collisionExcluded = excluded
        model.groundEnabled = ground.enabled
        model.groundFriction = ground.friction
        model.groundRestitution = ground.restitution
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


// MARK: - Simulation

/// A batched simulation over the resident solver. The buffers handed out
/// through the C ABI are the solver's own memory: q, qd and body poses are
/// outputs; the three control blocks of the solver's control buffer are
/// inputs. Nothing is copied per step except device-bound inputs.
final class SteelSimulation {
    static let inputIDs: [Int] = [Int(STEEL_BUFFER_TARGET_POS), Int(STEEL_BUFFER_TARGET_VEL), Int(STEEL_BUFFER_JOINT_TORQUE)]

    let device: MTLDevice
    let worlds, coordsPerWorld, dofsPerWorld, linksPerWorld: Int
    let dt: Float
    let resident: FPGSResidentSolver
    private let model: FPGSModel
    private var bindings: [Int: (buffer: MTLBuffer, offset: Int)] = [:]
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
        let mode: FPGSSolveMode
        switch desc.solve_mode {
        case steel_solve_mode(STEEL_SOLVE_SERIAL): mode = .serial
        case steel_solve_mode(STEEL_SOLVE_COLORED): mode = .colored
        default: throw SteelCError.invalid("unknown solve mode \(desc.solve_mode)")
        }
        let response: FPGSArticulatedContactResponse
        switch desc.contact_response {
        case steel_contact_response(STEEL_RESPONSE_IMMEDIATE): response = .immediate
        case steel_contact_response(STEEL_RESPONSE_PROPAGATION): response = .propagation
        default: throw SteelCError.invalid("unknown contact response \(desc.contact_response)")
        }
        var options: FPGSOptions
        switch desc.options_preset {
        case steel_options_preset(STEEL_PRESET_DEFAULT): options = FPGSOptions()
        case steel_options_preset(STEEL_PRESET_NEWTON): options = .newtonSteel
        default: throw SteelCError.invalid("unknown options preset \(desc.options_preset)")
        }
        let policy: FPGSResidentFailurePolicy
        switch desc.failure_policy {
        case steel_failure_policy(STEEL_FAILURE_STRICT): policy = .strict
        case steel_failure_policy(STEEL_FAILURE_ISOLATE): policy = .isolate
        case steel_failure_policy(STEEL_FAILURE_AUTO_RESET): policy = .autoReset
        default: throw SteelCError.invalid("unknown failure policy \(desc.failure_policy)")
        }
        // Newton's validation: colored requires propagation.
        let configuration = try FPGSSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "no Metal device")
        }
        let worlds = Int(desc.worlds)
        var model = try builder.makeModel(worlds: worlds)
        try Self.applyWorldParameters(desc, to: &model)
        options.iterations = Int(desc.iterations)
        options.velocityIterations = Int(desc.velocity_iterations)
        let capacity = FPGSCapacity(maxRowsPerWorld: Int(desc.max_rows_per_world),
                                    maxContactPairsPerWorld: Int(desc.max_contact_pairs_per_world))
        resident = try FPGSResidentSolver(model: model, initialState: FPGSState(model: model), options: options,
                                          capacity: capacity, configuration: configuration,
                                          failurePolicy: policy, device: device)
        self.device = device
        self.model = model
        self.worlds = worlds
        coordsPerWorld = model.coordCount / worlds
        dofsPerWorld = model.dofCount / worlds
        linksPerWorld = model.bodyCount / worlds
        dt = desc.dt
    }

    /// Per-world masses, frictions and drive gains (domain randomization).
    /// Every replica starts from the same template, so world w owns bodies
    /// [w * links, (w + 1) * links) and DOFs [w * dofs, (w + 1) * dofs).
    static func applyWorldParameters(_ desc: steel_sim_desc, to model: inout FPGSModel) throws {
        let bodies = model.bodyCount, dofs = model.dofCount
        func values(_ pointer: UnsafePointer<Float>?, _ count: Int, _ name: String,
                    _ valid: (Float) -> Bool) throws -> [Float]? {
            guard let pointer else { return nil }
            let array = Array(UnsafeBufferPointer(start: pointer, count: count))
            if let index = array.firstIndex(where: { !$0.isFinite || !valid($0) }) {
                throw SteelCError.invalid("\(name)[\(index)] = \(array[index]) is out of range")
            }
            return array
        }
        if let scale = try values(desc.link_mass_scale, bodies, "link_mass_scale", { $0 > 0 }) {
            for body in 0..<bodies {
                model.bodyMass[body] *= scale[body]
                model.bodyInertia[body] *= scale[body]
            }
        }
        if let friction = try values(desc.link_friction, bodies, "link_friction", { $0 >= 0 }) {
            model.bodyFriction = friction
        }
        if let scale = try values(desc.drive_gain_scale, dofs, "drive_gain_scale", { $0 >= 0 }) {
            for dof in 0..<dofs {
                model.targetKe[dof] *= scale[dof]
                model.targetKd[dof] *= scale[dof]
            }
        }
    }

    /// The MTLBuffer, byte offset, shape and direction of a buffer id.
    func view(_ id: Int) throws -> (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool) {
        let state = resident.state
        let dofBlock = worlds * dofsPerWorld * 4
        switch id {
        case STEEL_BUFFER_JOINT_Q: return (state.coordinates, 0, [worlds, coordsPerWorld], false)
        case STEEL_BUFFER_JOINT_QD: return (state.velocities, 0, [worlds, dofsPerWorld], false)
        case STEEL_BUFFER_TARGET_POS: return (state.controls, 0, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_TARGET_VEL: return (state.controls, dofBlock, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_JOINT_TORQUE: return (state.controls, 2 * dofBlock, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_BODY_POSITION: return (state.bodyPositions, 0, [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_ROTATION: return (state.bodyRotations, 0, [worlds, linksPerWorld, 4], false)
        default: throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }

    func bind(_ id: Int, buffer: MTLBuffer, offset: Int, length: Int) throws {
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        guard buffer.device.registryID == device.registryID else {
            throw SteelCError.invalid("bound MTLBuffer belongs to a different Metal device")
        }
        let expected = worlds * dofsPerWorld * 4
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

    func step(_ substeps: Int, wait: Bool = true) throws {
        let bound = bindings
        bindings = [:]
        guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
        let views = try bound.keys.sorted().map { (try view($0), bound[$0]!) }
        let bytes = worlds * dofsPerWorld * 4
        var submitted = false
        defer {
            if submitted {
                time += Double(substeps) * Double(dt)
                substepCount += UInt64(substeps)
            }
        }
        try resident.run(steps: substeps, dt: dt, afterStepInterval: substeps, waitUntilCompleted: wait,
            beforeStep: { command, _, index in
                guard index == 0, !views.isEmpty, bytes > 0 else { return }
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                }
                for (target, source) in views {
                    blit.copy(from: source.buffer, sourceOffset: source.offset, to: target.buffer,
                              destinationOffset: target.offset, size: bytes)
                }
                blit.endEncoding()
            },
            afterStep: { _, _, _ in submitted = true })
    }

    /// Convert a uint8 mask (worlds or worlds + 1 entries) to a Bool mask.
    func mask(_ pointer: UnsafePointer<UInt8>?, _ count: UInt64) throws -> [Bool] {
        guard let pointer else { return Array(repeating: true, count: worlds) }
        guard count == UInt64(worlds) || count == UInt64(worlds + 1) else {
            throw SteelCError.invalid("mask has \(count) entries, expected \(worlds) or \(worlds + 1)")
        }
        return (0..<Int(count)).map { pointer[$0] != 0 }
    }

    func indices(_ pointer: UnsafePointer<UInt32>?, _ count: UInt64, default all: [Int]? = nil) throws -> [Int] {
        guard let pointer else {
            if let all { return all }
            throw SteelCError.invalid("world index list is null")
        }
        return (0..<Int(count)).map { Int(pointer[$0]) }
    }

    func source(_ source: steel_source) throws -> FPGSResidentSource {
        if let host = source.host {
            return .host(Array(UnsafeBufferPointer(start: host, count: Int(source.count))))
        }
        guard let raw = source.mtl_buffer,
              let buffer = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? MTLBuffer else {
            throw SteelCError.invalid("steel_source has neither host floats nor an MTLBuffer")
        }
        return .device(buffer, offset: Int(source.byte_offset))
    }

    func writeState(_ slot: steel_state_slot, worlds: UnsafePointer<UInt32>?, count: UInt64,
                    q: steel_source, qd: steel_source?) throws {
        let target: FPGSResidentStateSlot
        switch slot {
        case steel_state_slot(STEEL_STATE_CURRENT): target = .current
        case steel_state_slot(STEEL_STATE_RESET): target = .reset
        default: throw SteelCError.invalid("unknown state slot \(slot)")
        }
        let selected = try indices(worlds, count, default: Array(0..<self.worlds))
        try resident.writeState(target, worlds: selected, coordinates: try source(q),
                                velocities: try qd.map { try source($0) })
    }

    func setState(q: [Float], qd: [Float]) throws {
        guard q.count == model.coordCount else { throw SteelCError.invalid("q has \(q.count) values, expected \(model.coordCount)") }
        guard qd.count == model.dofCount else { throw SteelCError.invalid("qd has \(qd.count) values, expected \(model.dofCount)") }
        var state = FPGSState(model: model)
        state.q = q
        state.qd = qd
        // Controls are caller-owned inputs: upload validates the zero
        // controls of `state`, then the caller's bytes are put back as they were.
        let controls = resident.state.controls
        let saved = Array(UnsafeBufferPointer(start: controls.contents().assumingMemoryBound(to: Float.self),
                                              count: 3 * model.dofCount))
        state.targetPos = Array(repeating: 0, count: model.dofCount)
        state.targetVel = Array(repeating: 0, count: model.dofCount)
        state.appliedTau = Array(repeating: 0, count: model.dofCount)
        let result = Result { try resident.upload(state) }
        saved.withUnsafeBufferPointer { values in
            guard let base = values.baseAddress else { return }
            controls.contents().assumingMemoryBound(to: Float.self).update(from: base, count: values.count)
        }
        try result.get()
        time = 0
        substepCount = 0
    }

    func worldStatus() throws -> [UInt8] {
        try resident.synchronize()
        var status = [UInt8](repeating: 0, count: worlds)
        for w in resident.failedWorlds { status[w] |= UInt8(STEEL_WORLD_FAILED) }
        for failure in resident.lastRunFailures {
            if failure.rowCapacityExceeded { status[failure.world] |= UInt8(STEEL_WORLD_LAST_CAPACITY) }
            if failure.nonFinite { status[failure.world] |= UInt8(STEEL_WORLD_LAST_NON_FINITE) }
        }
        return status
    }
}

/// A snapshot handle: the solver snapshot plus the sim it belongs to.
final class SteelSnapshot {
    let snapshot: FPGSResidentSnapshot
    init(_ snapshot: FPGSResidentSnapshot) { self.snapshot = snapshot }
}
