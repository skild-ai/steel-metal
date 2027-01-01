// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The only file of the C layer that touches the solver. At the module rename
// only these two imports change.
import Scene
import Solver
import SolverTools

import CSteel
import Collision
import Foundation
import Metal
import simd

/// Classify a solver error into a C status code.
func steelClassify(_ error: Error) -> steel_status {
    switch error {
    case RigidContactGPUProducer.ProducerError.pairCapacity,
        RigidContactGPUProducer.ProducerError.contactPairCapacity,
        RigidContactGPUProducer.ProducerError.worldPairCapacity,
        ColoredSolverError.capacity:
        return steel_status(STEEL_ERROR_CAPACITY)
    case let error as SteelContactStreamError:
        switch error {
        case .capacityExceeded, .pairCapacityExceeded:
            return steel_status(STEEL_ERROR_CAPACITY)
        default:
            return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
        }
    case is ColoredSceneError, is SteelCompilationError:
        return steel_status(STEEL_ERROR_UNSUPPORTED)
    case let error as SteelMetalRunError:
        switch error {
        case .rowCapacityExceeded: return steel_status(STEEL_ERROR_ROW_CAPACITY)
        case .torsionCapacityExceeded: return steel_status(STEEL_ERROR_CAPACITY)
        case .nonFiniteState: return steel_status(STEEL_ERROR_NON_FINITE)
        default: return steel_status(STEEL_ERROR_METAL)
        }
    case let error as SteelStepError:
        switch error {
        case .rowCapacityExceeded: return steel_status(STEEL_ERROR_ROW_CAPACITY)
        case .nonFiniteState: return steel_status(STEEL_ERROR_NON_FINITE)
        }
    case let error as SteelResidentError:
        switch error {
        case .failedWorlds: return steel_status(STEEL_ERROR_SIM_FAILED)
        case .contactsIncomplete: return steel_status(STEEL_ERROR_CAPACITY)
        case .unsupported: return steel_status(STEEL_ERROR_UNSUPPORTED)
        case .reentrant, .invalidWorlds, .invalidState, .foreignSnapshot:
            return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
        }
    case let error as SteelConfigurationError:
        switch error {
        case .unsupported: return steel_status(STEEL_ERROR_UNSUPPORTED)
        }
    case is SceneCompileError: return steel_status(STEEL_ERROR_UNSUPPORTED_FEATURE)
    case is SceneDescriptionError: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
    case is SteelMetalModelError: return steel_status(STEEL_ERROR_UNSUPPORTED)
    case is SteelInputError, is SteelRefInvalidArgumentError: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
    case is SteelShaderResourceError: return steel_status(STEEL_ERROR_METAL)
    default: return steel_status(STEEL_ERROR_METAL)
    }
}

/// The shader directory as a C string with static storage.
func steelShaderDirectory() throws -> UnsafePointer<CChar> {
    let path = try SteelShaderResources.shaderDirectory().path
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

/// C strings owned by a model and every sim built from it (names returned by
/// the info queries stay valid as long as either lives).
final class SteelNameTable {
    private var storage: [UnsafeMutablePointer<CChar>] = []
    private let empty = strdup("")!
    func intern(_ value: String) -> UnsafePointer<CChar> {
        guard !value.isEmpty else { return UnsafePointer(empty) }
        let copy = strdup(value)!
        storage.append(copy)
        return UnsafePointer(copy)
    }
    deinit {
        storage.forEach { free($0) }
        free(empty)
    }
}

/// Validated per-shape or ground contact material fields shared by link, shape and ground descriptors.
struct SteelShapeMaterialFields {
    var adhesion: Float
    var contactGap: Float?
    var surfaceMargin: Float
    var torsionRadius: Float
    var angularFriction: SIMD2<Float>
    var contactDimension: Int?

    static func validate(
        gap: Float, surfaceMargin: Float, adhesion: Float,
        torsionRadius: Float, torsionalFriction: Float, rollingFriction: Float,
        contactDimension: Int32
    ) throws -> Self {
        guard adhesion.isFinite, adhesion >= 0 else {
            throw SteelCError.invalid("shape adhesion must be finite and nonnegative")
        }
        let resolvedGap: Float?
        if gap.isNaN {
            resolvedGap = nil
        } else {
            guard gap.isFinite, abs(gap) <= .greatestFiniteMagnitude / 4 else {
                throw SteelCError.invalid("invalid shape gap")
            }
            resolvedGap = gap
        }
        guard surfaceMargin.isFinite, abs(surfaceMargin) <= .greatestFiniteMagnitude / 4 else {
            throw SteelCError.invalid("invalid surface margin")
        }
        guard SteelContactTorsion.validRadius(Double(torsionRadius)) else {
            throw SteelCError.invalid(SteelContactTorsion.invalidRadius)
        }
        guard torsionalFriction >= 0, rollingFriction >= 0, torsionalFriction.isFinite, rollingFriction.isFinite else {
            throw SteelCError.invalid("torsional and rolling friction must be finite and nonnegative")
        }
        let dim: Int?
        if contactDimension == 0 {
            dim = nil
        } else {
            guard [3, 4, 6].contains(Int(contactDimension)) else {
                throw SteelCError.invalid("contact dimension must be 0 (auto), 3, 4 or 6")
            }
            dim = Int(contactDimension)
        }
        return Self(
            adhesion: adhesion, contactGap: resolvedGap, surfaceMargin: surfaceMargin,
            torsionRadius: torsionRadius, angularFriction: SIMD2(torsionalFriction, rollingFriction),
            contactDimension: dim)
    }

    func apply(to shape: inout SceneDescription.Shape) {
        shape.adhesion = Double(adhesion)
        if let contactGap { shape.gap = Double(contactGap) }
        shape.surfaceMargin = Double(surfaceMargin)
        shape.minTorsionalPatchRadius = Double(torsionRadius)
        shape.material.torsionalFriction = Double(angularFriction.x)
        shape.material.rollingFriction = Double(angularFriction.y)
        shape.material.contactDimension = contactDimension
    }
}

/// One collision shape, model-wide.
struct SteelShapeRecord {
    var link: Int
    var type: steel_shape_type
    var size: SIMD3<Float>
    var pose: Transform
    var friction: Float
    var restitution: Float
    var adhesion: Float
    var contactGap: Float?
    var surfaceMargin: Float = 0
    var torsionRadius: Float = 0
    var angularFriction: SIMD2<Float> = .zero
    var contactDimension: Int?
    var group: UInt32
    var vertices: [F3]

    /// A centred primitive the built-in narrow phase represents exactly.
    var builtIn: SteelShape? {
        guard group == 0, pose == .identity else { return nil }
        switch type {
        case steel_shape_type(STEEL_SHAPE_SPHERE): return .sphere(radius: size.x)
        case steel_shape_type(STEEL_SHAPE_BOX): return .box(size)
        case steel_shape_type(STEEL_SHAPE_CAPSULE): return .capsule(radius: size.x, halfLength: size.y)
        default: return nil
        }
    }
}

/// One link: its descriptor (name pointers cleared) and copied names.
struct SteelLinkRecord {
    var desc: steel_link_desc
    var name: UnsafePointer<CChar>
    var jointName: UnsafePointer<CChar>
    var articulation: Int
    /// Model-wide index of the parent link, -1 = world.
    var parent: Int
}

/// Template for one world: a list of articulations, each a list of links,
/// plus collision shapes and filters. Validates eagerly, because
/// SteelModel/SteelJoint construction uses preconditions that would terminate
/// the host process.
final class SteelModelBuilder {
    private(set) var articulations: [[steel_link_desc]] = []
    private(set) var links: [SteelLinkRecord] = []
    private(set) var shapes: [SteelShapeRecord] = []
    private(set) var filters: [(Int, Int)] = []
    var freeArmatures: [Int: [Float]] = [:]
    let names = SteelNameTable()
    private var linkNames: [String: Int] = [:]
    var gravity = SIMD3<Float>(0, 0, -9.81)
    var groundAngularFriction: SIMD2<Float> = .zero
    var groundContactDimension: Int?
    var groundContactGap: Float?
    var groundSurfaceMargin: Float = 0
    var groundTorsionRadius: Float = 0
    var groundAdhesion: Float = 0
    var ground: (enabled: Bool, friction: Float, restitution: Float) = (false, 0.8, 0)
    /// A model read from a file (steel_model_load): complete, compiled by SceneCompiler per sim.
    var closures: [SteelLoopClosure] = []
    var mimics: [(follower: Int, leader: Int, offset: Float, scale: Float, enabled: Bool)] = []
    private(set) var imported: SteelImportedModel?

    init() {}

    /// The builder of a loaded model: its links are the one-world compilation's bodies.
    init(imported model: SteelImportedModel) {
        imported = model
        links = model.linkRecords(names: names)
        articulations = [links.map(\.desc)]
    }

    /// Starts an articulation of links added to a loaded model.
    private var importedArticulationStarts = false

    /// Shape-pair filters name the C API's shape numbering, which a loaded model does not have.
    func checkEditable() throws {
        guard imported == nil else {
            throw SteelCError.invalid("shape-pair filters cannot be added to a model loaded from a file")
        }
    }

    /// Refreshes the link records of a loaded model after an edit.
    private func refreshImported() {
        guard let imported else { return }
        links = imported.linkRecords(names: names)
        articulations = [links.map(\.desc)]
    }

    /// Model-wide link of every collision shape.
    var shapeLinks: [Int] { imported?.shapeLinks ?? shapes.map(\.link) }

    func beginArticulation() {
        if imported != nil {
            importedArticulationStarts = true
            return
        }
        articulations.append([])
    }

    func addLink(_ link: steel_link_desc) throws -> Int32 {
        if let imported {
            guard link.struct_size == UInt32(MemoryLayout<steel_link_desc>.size) else {
                throw SteelCError.invalid(
                    "steel_link_desc.struct_size is \(link.struct_size), expected \(MemoryLayout<steel_link_desc>.size)"
                )
            }
            let starts = importedArticulationStarts || imported.addedArticulation.isEmpty
            importedArticulationStarts = false
            let index = try imported.addLink(link, startsArticulation: starts)
            refreshImported()
            return index
        }
        guard link.struct_size == UInt32(MemoryLayout<steel_link_desc>.size) else {
            throw SteelCError.invalid(
                "steel_link_desc.struct_size is \(link.struct_size), expected \(MemoryLayout<steel_link_desc>.size)")
        }
        try link.validateAxes()
        if articulations.isEmpty { beginArticulation() }
        let index = Int32(articulations[articulations.count - 1].count)
        guard let type = SteelJointType(rawValue: link.joint_type) else {
            throw SteelCError.invalid("unknown joint type \(link.joint_type)")
        }
        if index == 0 {
            guard link.parent == -1 else {
                throw SteelCError.invalid("the first link of an articulation must have parent -1")
            }
        } else {
            guard link.parent >= -1 && link.parent < index else {
                throw SteelCError.invalid(
                    "link \(index): parent \(link.parent) must be the world or an earlier link of the same articulation")
            }
            guard type != .free else {
                throw SteelCError.invalid("link \(index): free joints are only supported at articulation roots")
            }
        }
        func finite(_ name: String, _ values: [Float], nonnegative: Bool = false) throws {
            for value in values where !value.isFinite || (nonnegative && value < 0) {
                throw SteelCError.invalid(
                    "link \(index): \(name) must be finite\(nonnegative ? " and nonnegative" : "") (got \(value))")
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
        try finite(
            "passive_stiffness/passive_damping", [link.passive_stiffness, link.passive_damping], nonnegative: true)
        if (link.passive_stiffness != 0 || link.passive_damping != 0)
            && !(type == .ball || type == .revolute || type == .prismatic || type == .d6)
        {
            throw SteelCError.invalid(
                "link \(index): passive stiffness/damping need a revolute, prismatic or ball joint")
        }
        if type == .ball && link.passive_stiffness != 0 {
            // Newton integrates passive springs on scalar coordinates only; ball damping is kept.
            throw SteelCError.invalid("link \(index): a ball joint takes passive damping but no passive stiffness")
        }
        for (name, value) in [
            ("effort_limit", link.effort_limit), ("velocity_limit", link.velocity_limit),
            ("limit_lower", link.limit_lower), ("limit_upper", link.limit_upper),
        ] where value.isNaN {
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
        for rotation in [link.parent_anchor.rotation, link.child_anchor.rotation]
        where simd_length(SIMD4(tuple4(rotation))) < 1e-6 {
            throw SteelCError.invalid("link \(index): anchor rotation quaternion is zero")
        }
        if (type == .revolute || type == .prismatic) && simd_length(SIMD3(tuple3(link.axis))) < 1e-6 {
            throw SteelCError.invalid("link \(index): joint axis is zero")
        }
        let global = links.count
        var own: SteelShapeRecord?
        if link.shape_type != steel_shape_type(STEEL_SHAPE_NONE) {
            guard
                [STEEL_SHAPE_SPHERE, STEEL_SHAPE_BOX, STEEL_SHAPE_CAPSULE, STEEL_SHAPE_CYLINDER, STEEL_SHAPE_CONE, STEEL_SHAPE_ELLIPSOID].map(steel_shape_type.init).contains(
                    link.shape_type)
            else {
                throw SteelCError.invalid(
                    "link \(index): shape_type \(link.shape_type) is not a centered convex primitive; "
                        + "add hulls with steel_model_add_shape")
            }
            let mat = try SteelShapeMaterialFields.validate(
                gap: link.gap, surfaceMargin: link.surface_margin, adhesion: link.adhesion,
                torsionRadius: link.torsion_radius, torsionalFriction: link.torsional_friction,
                rollingFriction: link.rolling_friction, contactDimension: link.contact_dimension)
            own = try Self.shape(
                link: global, type: link.shape_type, size: SIMD3(tuple3(link.shape_size)),
                pose: .identity, friction: link.friction, restitution: link.restitution, material: mat,
                group: 0, vertices: [], what: "link \(index)")
        }
        let name = link.name.map { String(cString: $0) } ?? ""
        let jointName = link.joint_name.map { String(cString: $0) } ?? ""
        if !name.isEmpty {
            guard linkNames[name] == nil else { throw SteelCError.invalid("link name \"\(name)\" is used twice") }
        }
        if !jointName.isEmpty, links.contains(where: { String(cString: $0.jointName) == jointName }) {
            throw SteelCError.invalid("joint name \"\(jointName)\" is used twice")
        }
        var stored = link
        stored.name = nil
        stored.joint_name = nil
        let first = links.count - Int(index)
        links.append(
            SteelLinkRecord(
                desc: stored, name: names.intern(name), jointName: names.intern(jointName),
                articulation: articulations.count - 1,
                parent: link.parent < 0 ? -1 : first + Int(link.parent)))
        if !name.isEmpty { linkNames[name] = global }
        if let own { shapes.append(own) }
        articulations[articulations.count - 1].append(stored)
        return index
    }

    /// A validated shape record.
    static func shape(
        link: Int, type: steel_shape_type, size: SIMD3<Float>, pose: Transform, friction: Float,
        restitution: Float, material: SteelShapeMaterialFields, group: UInt32, vertices: [F3], what: String
    ) throws -> SteelShapeRecord {
        func positive(_ count: Int) throws {
            guard (0..<count).allSatisfy({ size[$0] > 0 && size[$0].isFinite }) else {
                throw SteelCError.invalid("\(what): shape size \(size) must be positive and finite")
            }
        }
        switch type {
        case steel_shape_type(STEEL_SHAPE_PLANE):
            guard size.x.isFinite && size.y.isFinite && size.x >= 0 && size.y >= 0 else {
                throw SteelCError.invalid("\(what): plane half extents must be finite and nonnegative")
            }
        case steel_shape_type(STEEL_SHAPE_SPHERE): try positive(1)
        case steel_shape_type(STEEL_SHAPE_BOX), steel_shape_type(STEEL_SHAPE_ELLIPSOID): try positive(3)
        case steel_shape_type(STEEL_SHAPE_CYLINDER), steel_shape_type(STEEL_SHAPE_CONE):
            try positive(1)
            guard size.y.isFinite && size.y >= 0 else { throw SteelCError.invalid("\(what): invalid half-height") }
            if type == steel_shape_type(STEEL_SHAPE_CYLINDER), !(size.z.isFinite && (size.z == 0 || size.z >= size.y)) {
                throw SteelCError.invalid("\(what): barrel radius must be zero or at least the half-height")
            }
        case steel_shape_type(STEEL_SHAPE_CAPSULE):
            try positive(1)
            guard size.y >= 0, size.y.isFinite else {
                throw SteelCError.invalid("\(what): capsule half length is negative")
            }
        case steel_shape_type(STEEL_SHAPE_CONVEX_HULL):
            guard (4...SceneCollider.maximumRawHullVertices).contains(vertices.count) else {
                throw SteelCError.invalid("\(what): a convex hull needs at least four 32-bit-indexed vertices (got \(vertices.count))")
            }
            guard vertices.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                throw SteelCError.invalid("\(what): convex hull vertices must be finite")
            }
            let lo = vertices.reduce(F3(repeating: .infinity)) { simd_min($0, $1) }
            let hi = vertices.reduce(F3(repeating: -.infinity)) { simd_max($0, $1) }
            guard (0..<3).allSatisfy({ hi[$0] - lo[$0] > 1e-6 }) else {
                throw SteelCError.invalid("\(what): convex hull vertices are degenerate (flat)")
            }
        default: throw SteelCError.invalid("\(what): unknown shape type \(type)")
        }
        guard friction.isFinite, friction >= 0 else {
            throw SteelCError.invalid("\(what): friction must be finite and nonnegative")
        }
        guard restitution.isFinite, restitution >= 0, restitution <= 1 else {
            throw SteelCError.invalid("\(what): restitution must be in [0, 1]")
        }
        guard [pose.position.x, pose.position.y, pose.position.z].allSatisfy(\.isFinite) else {
            throw SteelCError.invalid("\(what): shape pose must be finite")
        }
        return SteelShapeRecord(
            link: link, type: type, size: size, pose: pose, friction: friction,
            restitution: restitution, adhesion: material.adhesion, contactGap: material.contactGap,
            surfaceMargin: material.surfaceMargin, torsionRadius: material.torsionRadius,
            angularFriction: material.angularFriction, contactDimension: material.contactDimension,
            group: group, vertices: vertices)
    }

    func addShape(link: Int, _ desc: steel_shape_desc) throws -> Int32 {
        if let imported {
            guard desc.struct_size == UInt32(MemoryLayout<steel_shape_desc>.size) else {
                throw SteelCError.invalid(
                    "steel_shape_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_shape_desc>.size)"
                )
            }
            var vertices: [F3] = []
            if let pointer = desc.vertices {
                vertices = (0..<Int(desc.vertex_count)).map {
                    F3(pointer[$0 * 3], pointer[$0 * 3 + 1], pointer[$0 * 3 + 2])
                }
            }
            let index = try imported.addShape(link: link, desc, vertices: vertices)
            refreshImported()
            return index
        }
        guard desc.struct_size == UInt32(MemoryLayout<steel_shape_desc>.size) else {
            throw SteelCError.invalid(
                "steel_shape_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_shape_desc>.size)")
        }
        guard links.indices.contains(link) else {
            throw SteelCError.invalid("shape link \(link) is not one of the \(links.count) links added so far")
        }
        let r = desc.pose.rotation
        guard tuple4(r).allSatisfy(\.isFinite), simd_length(SIMD4(tuple4(r))) > 1e-6 else {
            throw SteelCError.invalid("link \(link): shape rotation must be a finite nonzero quaternion")
        }
        var vertices: [F3] = []
        if desc.type == steel_shape_type(STEEL_SHAPE_CONVEX_HULL) {
            guard let pointer = desc.vertices, desc.vertex_count > 0 else {
                throw SteelCError.invalid("link \(link): a convex hull needs vertices")
            }
            vertices = (0..<Int(desc.vertex_count)).map {
                F3(pointer[$0 * 3], pointer[$0 * 3 + 1], pointer[$0 * 3 + 2])
            }
        }
        let mat = try SteelShapeMaterialFields.validate(
            gap: desc.gap, surfaceMargin: desc.surface_margin, adhesion: desc.adhesion,
            torsionRadius: desc.torsion_radius, torsionalFriction: desc.torsional_friction,
            rollingFriction: desc.rolling_friction, contactDimension: desc.contact_dimension)
        shapes.append(
            try Self.shape(
                link: link, type: desc.type, size: SIMD3(tuple3(desc.size)),
                pose: transform(desc.pose), friction: desc.friction,
                restitution: desc.restitution, material: mat, group: desc.collision_group,
                vertices: vertices, what: "link \(link)"))
        return Int32(shapes.count - 1)
    }

    func setFreeArmature(_ diagonal: [Float], link: Int) throws {
        guard links.indices.contains(link), links[link].desc.joint_type == STEEL_JOINT_FREE,
              diagonal.count == 6, diagonal.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw SteelCError.invalid("expected a free root and six finite nonnegative armatures")
        }
        if let imported {
            let body = imported.layout.sceneBodyOfSteelBody[link]
            try imported.edit { scene in
                guard let j = scene.joints.firstIndex(where: { $0.child == body && $0.kind == .free }) else {
                    throw SteelCError.invalid("no free root for requested link")
                }
                for k in 0..<6 { scene.joints[j].dofs[k].armature = Double(diagonal[k]) }
            }
        } else {
            freeArmatures[link] = diagonal
        }
    }

    func setGround(_ desc: steel_ground_desc) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_ground_desc>.size) else {
            throw SteelCError.invalid(
                "steel_ground_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_ground_desc>.size)")
        }
        guard desc.friction.isFinite, desc.friction >= 0 else {
            throw SteelCError.invalid("ground friction must be finite and nonnegative")
        }
        guard desc.restitution.isFinite, desc.restitution >= 0, desc.restitution <= 1 else {
            throw SteelCError.invalid("ground restitution must be in [0, 1]")
        }
        let mat = try SteelShapeMaterialFields.validate(
            gap: desc.gap, surfaceMargin: desc.surface_margin, adhesion: desc.adhesion,
            torsionRadius: desc.torsion_radius, torsionalFriction: desc.torsional_friction,
            rollingFriction: desc.rolling_friction, contactDimension: desc.contact_dimension)
        let enabled = desc.enabled != 0
        ground = (enabled, desc.friction, desc.restitution)
        groundAdhesion = enabled ? mat.adhesion : 0
        groundContactGap = enabled ? mat.contactGap : nil
        groundSurfaceMargin = enabled ? mat.surfaceMargin : 0
        groundTorsionRadius = enabled ? mat.torsionRadius : 0
        groundAngularFriction = enabled ? mat.angularFriction : .zero
        groundContactDimension = enabled ? mat.contactDimension : nil
        // A loaded model's ground is a plane shape of its description (named "ground").
        try imported?.edit { d in
            while let g = d.shapes.lastIndex(where: { $0.name == "ground" && $0.geometry == .plane }) {
                d.removeShape(at: g)
            }
            if enabled {
                var plane = SceneDescription.Shape.ground(friction: Double(desc.friction))
                plane.material.restitution = Double(desc.restitution)
                mat.apply(to: &plane)
                d.shapes.append(plane)
            }
        }
    }

    func filterShapePair(_ a: Int, _ b: Int) throws {
        try checkEditable()
        guard shapes.indices.contains(a), shapes.indices.contains(b), a != b else {
            throw SteelCError.invalid(
                "shape pair (\(a), \(b)) must name two different shapes of the \(shapes.count) added")
        }
        filters.append((min(a, b), max(a, b)))
    }

    /// Shapes the built-in narrow phase cannot represent, or nil when it can.
    var builtInObstacle: String? {
        if groundSurfaceMargin != 0 || (groundContactGap ?? 0) < 0 || shapes.contains(where: { $0.surfaceMargin != 0 || ($0.contactGap ?? 0) < 0 }) {
            return "physical surface margins and negative generation gaps require the collision pipeline"
        }
        if let filter = filters.first { return "shape-pair filter (\(filter.0), \(filter.1))" }
        var count = [Int](repeating: 0, count: links.count)
        for (index, shape) in shapes.enumerated() {
            count[shape.link] += 1
            if count[shape.link] > 1 { return "link \(shape.link) has several shapes" }
            if shape.builtIn == nil {
                let kind = ["none", "sphere", "box", "capsule", "unused", "convex hull",
                            "cylinder", "cone", "ellipsoid", "plane"][Int(shape.type)]
                if shape.group != 0 { return "shape \(index) has collision group \(shape.group)" }
                if shape.pose != .identity { return "shape \(index) (\(kind)) is not centred on its link" }
                return "shape \(index) is a \(kind)"
            }
        }
        return nil
    }

    /// Instantiate `worlds` replicas. With `builtInShapes` the links carry
    /// their shape for the built-in narrow phase (and the ground plane is
    /// the model's); otherwise contacts come from the collision pipeline and
    /// the model has no shapes. A link never collides with its parent link.
    func makeModel(worlds: Int, builtInShapes: Bool) throws -> SteelModel {
        let nonEmpty = articulations.filter { !$0.isEmpty }
        guard !nonEmpty.isEmpty else { throw SteelCError.invalid("model has no links") }
        var bodyBase = 0
        var excluded = Set<UInt64>()
        var shapeOf = [SteelShape](repeating: .none, count: links.count)
        var frictionOf = links.map(\.desc.friction), restitutionOf = links.map(\.desc.restitution)
        if builtInShapes {
            for shape in shapes {
                shapeOf[shape.link] = shape.builtIn ?? .none
                frictionOf[shape.link] = shape.friction
                restitutionOf[shape.link] = shape.restitution
            }
        }
        let built = nonEmpty.map { links -> SteelArticulation in
            defer { bodyBase += links.count }
            let bodies = links.enumerated().map { index, link in
                var body = SteelBody(
                    mass: link.mass, inertia: F3(tuple3(link.inertia)), com: F3(tuple3(link.com)),
                    shape: shapeOf[bodyBase + index], friction: frictionOf[bodyBase + index],
                    restitution: restitutionOf[bodyBase + index], gravityScale: link.gravity_scale)
                body.kinematic = link.kinematic != 0
                body.angularDamping = link.angular_damping
                body.linearDamping = link.linear_damping
                body.maxLinearSpeed = link.max_linear_speed
                body.maxAngularSpeed = link.max_angular_speed
                body.maxDepenetrationSpeed = link.max_depenetration_speed
                return body
            }
            let joints = links.enumerated().map { index, link in
                let isD6 = link.joint_type == STEEL_JOINT_D6
                let isCable = link.joint_type == STEEL_JOINT_CABLE
                var joint = SteelJoint(
                    type: SteelJointType(rawValue: link.joint_type)!, parent: link.parent, child: Int32(index),
                    parentAnchor: transform(link.parent_anchor), childAnchor: transform(link.child_anchor),
                    axis: F3(tuple3(link.axis)), armature: link.armature,
                    targetKe: link.target_ke, targetKd: link.target_kd,
                    passiveStiffness: link.passive_stiffness, passiveDamping: link.passive_damping,
                    effortLimit: link.effort_limit, limitLower: link.limit_lower,
                    limitUpper: link.limit_upper, velocityLimit: link.velocity_limit,
                    d6Axes: isD6 ? link.axes.map { simd_normalize($0.direction) } : [],
                    d6LinearDofCount: isD6 ? Int(link.d6_linear) : 0)
                if isCable {
                    joint.cableInextensible = link.d6_linear == 0
                    let rq = SIMD4<Float>(tuple4(link.cable_rest_rotation))
                    joint.restRotation = simd_length_squared(rq) > 1e-12
                        ? Quat(vector: simd_normalize(rq))
                        : Quat(real: 1, imag: .zero)
                    joint.dahlEpsMax = link.dahl_eps_max
                    joint.dahlTau = link.dahl_tau
                    joint.cableStiffness = link.axes.map(\.passive_stiffness)
                    joint.cableDamping = link.axes.map(\.passive_damping)
                }
                joint.springReference = link.spring_reference
                joint.friction = link.joint_friction
                joint.frictionLoadCoefficient = link.joint_friction_load_coefficient
                joint.clampsExplicitDriveEffort = link.clamp_explicit_drive_effort != 0
                return joint
            }
            for (index, link) in links.enumerated() where link.parent >= 0 {
                let a = UInt64(bodyBase + Int(link.parent)), b = UInt64(bodyBase + index)
                excluded.insert(min(a, b) << 32 | max(a, b))
            }
            return SteelArticulation(bodies: bodies, joints: joints)
        }
        let hasWorldRootForest = nonEmpty.contains { $0.dropFirst().contains { $0.parent == -1 } }
        var model = SteelModel(articulations: built, worlds: worlds, gravity: F3(gravity), closures: closures,
                               allowWorldRootForest: hasWorldRootForest)
        for w in 0..<worlds {
            for (link, diagonal) in freeArmatures {
                let first = Int(model.jointQdStart[w * links.count + link])
                model.armature.replaceSubrange(first..<first + 6, with: diagonal)
            }
            for mimic in mimics {
                let follower = w * links.count + mimic.follower, leader = w * links.count + mimic.leader
                for axis in 0..<links[mimic.follower].desc.velocityWidth {
                    model.mimicConstraints.append(SteelMimicConstraint(
                        followerDof: Int(model.jointQdStart[follower]) + axis,
                        leaderDof: Int(model.jointQdStart[leader]) + axis,
                        followerCoordinate: Int(model.jointQStart[follower]) + axis,
                        leaderCoordinate: Int(model.jointQStart[leader]) + axis, offset: mimic.offset, scale: mimic.scale, enabled: mimic.enabled))
                }
            }
        }
        if builtInShapes && shapes.contains(where: { $0.adhesion > 0 }) {
            model.bodyAdhesion = Array(repeating: 0, count: model.bodyCount)
            for w in 0..<worlds {
                for shape in shapes { model.bodyAdhesion[w * links.count + shape.link] = shape.adhesion }
            }
        }
        for w in 0..<worlds {
            for (link, record) in links.enumerated() where record.desc.joint_type == STEEL_JOINT_D6 {
                let first = Int(model.jointQdStart[w * links.count + link])
                for (k, axis) in record.desc.axes.enumerated() { axis.apply(to: &model, dof: first + k) }
            }
        }
        model.collisionExcluded = excluded
        if builtInShapes && shapes.contains(where: { $0.contactGap != nil }) {
            model.bodyContactGaps = Array(repeating: nil, count: model.bodyCount)
            for w in 0..<worlds {
                for shape in shapes { model.bodyContactGaps[w * links.count + shape.link] = shape.contactGap }
            }
        }
        model.groundContactGap = groundContactGap
        model.groundEnabled = builtInShapes && ground.enabled
        let groundAngular = SteelShapeAngularMaterial(groundAngularFriction, dimension: groundContactDimension)
        model.groundAngularFriction = ground.enabled ? groundAngular.effective : .zero
        if ground.enabled, groundContactDimension != nil { model.builtinAngularMaterial[-1] = groundAngular }
        if builtInShapes {
            model.contactShapeOfBody = Array(repeating: -1, count: links.count)
            for (i, shape) in shapes.enumerated() { model.contactShapeOfBody[shape.link] = Int32(i) }
            if ground.enabled { model.groundContactShape = Int32(shapes.count) }
            for shape in shapes where shape.angularFriction != .zero || shape.contactDimension != nil {
                let raw = SteelShapeAngularMaterial(shape.angularFriction, dimension: shape.contactDimension)
                for w in 0..<worlds {
                    let body = w * links.count + shape.link
                    model.bodyAngularFriction[body] = raw.effective
                    if shape.contactDimension != nil { model.builtinAngularMaterial[body] = raw }
                }
            }
        }
        model.groundTorsionRadius = ground.enabled ? groundTorsionRadius : 0
        if builtInShapes && shapes.contains(where: { $0.torsionRadius != 0 }) {
            for w in 0..<worlds {
                for shape in shapes { model.bodyTorsionRadius[w * links.count + shape.link] = shape.torsionRadius }
            }
        }
        model.groundAdhesion = ground.enabled ? groundAdhesion : 0
        model.groundFriction = ground.friction
        model.groundRestitution = ground.restitution
        return model
    }

    var linkCount: Int { links.count }

    /// Layout of a link from joint types alone (model order), as SteelModel lays it out.
    func linkInfo(_ link: Int, coordStart: Int? = nil, dofStart: Int? = nil) throws -> steel_link_info {
        guard links.indices.contains(link) else {
            throw SteelCError.invalid("link \(link) is outside 0..<\(links.count)")
        }
        if let imported, coordStart == nil {
            let m = imported.layout.model
            return try linkInfo(link, coordStart: Int(m.jointQStart[link]), dofStart: Int(m.jointQdStart[link]))
        }
        var coord = 0, dof = 0
        for record in links[..<link] {
            coord += record.desc.coordinateWidth
            dof += record.desc.velocityWidth
        }
        let record = links[link]
        var info = steel_link_info()
        info.struct_size = UInt32(MemoryLayout<steel_link_info>.size)
        info.name = record.name
        info.joint_name = record.jointName
        info.joint_type = record.desc.joint_type
        info.parent = Int32(record.parent)
        info.articulation = UInt32(record.articulation)
        info.coord_start = UInt32(coordStart ?? coord)
        info.coord_count = UInt32(record.desc.coordinateWidth)
        info.dof_start = UInt32(dofStart ?? dof)
        info.dof_count = UInt32(record.desc.velocityWidth)
        info.shape_count = UInt32(shapeLinks.filter { $0 == link }.count)
        info.driven = (record.desc.target_ke != 0 || record.desc.target_kd != 0
            || record.desc.axes.contains { $0.target_ke != 0 || $0.target_kd != 0 }) ? 1 : 0
        info.limit_lower = record.desc.limit_lower
        info.limit_upper = record.desc.limit_upper
        info.effort_limit = record.desc.effort_limit
        return info
    }
}

private func tuple3(_ t: (Float, Float, Float)) -> [Float] { [t.0, t.1, t.2] }
private func tuple4(_ t: (Float, Float, Float, Float)) -> [Float] { [t.0, t.1, t.2, t.3] }

func transform(_ t: steel_transform) -> Transform {
    let r = t.rotation
    let q = simd_normalize(simd_quatf(ix: r.0, iy: r.1, iz: r.2, r: r.3))
    return Transform(position: F3(t.position.0, t.position.1, t.position.2), rotation: q)
}

// MARK: - Simulation

/// A simulation with the common C state and control layout. Serial exposes
/// resident buffers directly. Colored publishes its packed state into shared
/// buffers after each synchronous step.
final class SteelSimulation {
    static let inputIDs: [Int] = [
        Int(STEEL_BUFFER_TARGET_POS), Int(STEEL_BUFFER_TARGET_VEL), Int(STEEL_BUFFER_JOINT_TORQUE),
        Int(STEEL_BUFFER_BODY_WRENCH),
    ]

    let metalDevice: MTLDevice?
    var device: MTLDevice {
        guard let metalDevice else {
            preconditionFailure("Metal device requested on a simulation without Metal")
        }
        return metalDevice
    }
    let worlds, coordsPerWorld, dofsPerWorld, linksPerWorld: Int
    let dt: Float
    private enum Backend {
        case serial(SteelResidentSolver, contacts: steel_contacts)
        case batched(SteelBatchedResidentSolver, contacts: steel_contacts)
        case colored(SteelColoredSimulation)
        case cpu(SteelCPUSimulation)
    }
    private let backend: Backend
    let endpointHistory = SteelEndpointHistory()
    let articulatedResponse: SteelArticulatedContactResponse
    private let observables: SteelObservables
    var useBucketInputs: Bool = false

    var totalDofs: Int {
        batched?.unifiedState.totalDofs ?? (worlds * dofsPerWorld)
    }

    var totalBodies: Int {
        batched?.unifiedState.totalBodies ?? (worlds * linksPerWorld)
    }

    func setBucketInputs(_ enabled: Bool) throws {
        try synchronize()
        if enabled && !bindings.isEmpty {
            throw SteelCError.invalid(
                "cannot enable bucket inputs while device input bindings are pending; step first")
        }
        useBucketInputs = enabled
    }

    var colored: SteelColoredSimulation? {
        if case .colored(let solver) = backend { return solver }
        return nil
    }
    var batched: SteelBatchedResidentSolver? {
        if case .batched(let solver, _) = backend { return solver }
        return nil
    }
    var cpu: SteelCPUSimulation? {
        if case .cpu(let sim) = backend { return sim }
        return nil
    }
    var resident: SteelResidentSolver {
        get throws {
            switch backend {
            case .serial(let serial, _): return serial
            case .batched(let batched, _):
                if batched.buckets.count == 1 && batched.unifiedState.isZeroCopyAlias {
                    try batched.synchronize()
                    return batched.buckets[0].residentSolver
                }
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "this operation requires a single-bucket homogeneous simulation")
            case .colored:
                throw Self.unsupportedColored("this operation")
            case .cpu:
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "this operation requires the Metal backend")
            }
        }
    }

    var contactPipeline: steel_contacts {
        switch backend {
        case .serial(_, let contacts), .batched(_, let contacts): return contacts
        case .colored: return steel_contacts(STEEL_CONTACTS_COLORED)
        case .cpu(let cpu): return cpu.contacts
        }
    }

    var activeBackend: steel_backend {
        switch backend {
        case .cpu: return steel_backend(STEEL_BACKEND_CPU)
        case .serial, .batched, .colored: return steel_backend(STEEL_BACKEND_METAL)
        }
    }

    var lastStepUsedCompiled: Bool {
        switch backend {
        case .serial(let serial, _):
            return serial.lastRunUsedSpecializedFullStep
                || serial.lastStepUsedSpecializedDynamics
                || serial.lastStepUsedSpecializedResponse
                || serial.lastStepUsedSpecializedGsSolve
        case .batched(let batched, _):
            guard batched.buckets.count == 1 && batched.unifiedState.isZeroCopyAlias else { return false }
            let r = batched.buckets[0].residentSolver
            return r.lastRunUsedSpecializedFullStep
                || r.lastStepUsedSpecializedDynamics
                || r.lastStepUsedSpecializedResponse
                || r.lastStepUsedSpecializedGsSolve
        case .colored:
            return false
        case .cpu(let cpu):
            return cpu.lastStepUsedCompiled
        }
    }

    private static func unsupportedColored(_ feature: String) -> SteelCError {
        SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "\(feature) is unavailable with the colored solver")
    }
    private var principalRotation: [Quat] = []

    private let model: SteelModel
    /// Link records, names and shapes as the model was when the sim was created.
    let links: [SteelLinkRecord]
    let shapeLinks: [Int]
    let names: SteelNameTable
    private var bindings: [Int: (buffer: MTLBuffer, offset: Int)] = [:]
    private(set) var time: Double = 0
    private(set) var substepCount: UInt64 = 0

    init(builder: SteelModelBuilder, desc: steel_sim_desc, closureWarmStart: Int32 = -1) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_sim_desc>.size) else {
            throw SteelCError.invalid(
                "steel_sim_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_sim_desc>.size)")
        }
        guard desc.worlds >= 1 else { throw SteelCError.invalid("worlds must be at least 1") }
        guard desc.dt.isFinite && desc.dt > 0 else {
            throw SteelCError.invalid("dt must be finite and positive (got \(desc.dt))")
        }
        guard desc.iterations >= 1 else { throw SteelCError.invalid("iterations must be at least 1") }
        let mode = try desc.resolvedSolveMode()
        let (response, requestedOptions) = try desc.solverSettings(
            scene: builder.imported?.description, mode: mode, closureWarmStart: closureWarmStart,
            builderHasClosures: !builder.closures.isEmpty)
        let familyLimits = try desc.constraintFamilyLimits() ?? requestedOptions.constraintFamilies
        if familyLimits?.propagation != nil && response != .propagation {
            throw SteelCError.invalid("propagation_constraint_max requires the propagation response")
        }
        var options = requestedOptions
        options.iterations = Int(desc.iterations)
        options.velocityIterations = Int(desc.velocity_iterations)
        func compileImported(_ imported: SteelImportedModel, worlds: Int, contacts: SceneContactSource) throws -> CompiledScene {
            try SteelImportedModel.compile(
                imported.description, worlds: worlds, contacts: contacts,
                lenient: imported.lenient, options: options, response: response, mode: mode)
        }
        observables = options.observables
        let policy = try Self.resolveFailurePolicy(desc.failure_policy)
        let configuration = SteelSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
        let probedDevice = MTLCreateSystemDefaultDevice()
        let resolvedBackend: steel_backend
        switch desc.backend {
        case steel_backend(STEEL_BACKEND_AUTO):
            resolvedBackend = probedDevice != nil
                ? steel_backend(STEEL_BACKEND_METAL)
                : steel_backend(STEEL_BACKEND_CPU)
        case steel_backend(STEEL_BACKEND_METAL):
            resolvedBackend = steel_backend(STEEL_BACKEND_METAL)
        case steel_backend(STEEL_BACKEND_CPU):
            resolvedBackend = steel_backend(STEEL_BACKEND_CPU)
        default:
            throw SteelCError.invalid("unknown backend \(desc.backend)")
        }
        let worlds = Int(desc.worlds)
        let collisionPairBudget = desc.collision_pair_budget == 0 ? nil : Int(desc.collision_pair_budget)
        func resolvedCapacity(for model: SteelModel) -> SteelCapacity {
            let auto = SteelCapacity.recommended(for: model, constraintFamilies: familyLimits)
            return SteelCapacity(
                maxRowsPerWorld: desc.max_rows_per_world == 0 ? auto.maxRowsPerWorld : Int(desc.max_rows_per_world),
                maxContactPairsPerWorld: desc.max_contact_pairs_per_world == 0
                    ? auto.maxContactPairsPerWorld : Int(desc.max_contact_pairs_per_world),
                constraintFamilies: familyLimits)
        }
        let isCPU = resolvedBackend == steel_backend(STEEL_BACKEND_CPU)
        if isCPU {
            guard mode == .serial else {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "colored solve_mode is only supported on the Metal backend; use solve_mode='serial' with backend='cpu'")
            }
        } else {
            guard probedDevice != nil else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "no Metal device")
            }
        }
        if !isCPU && mode == .colored && response == .propagation {
            let device = probedDevice!
            guard collisionPairBudget == nil else { throw Self.unsupportedColored("collision pair budget") }
            guard desc.contacts == STEEL_CONTACTS_AUTO,
                desc.failure_policy == STEEL_FAILURE_STRICT,
                desc.link_mass_scale == nil, desc.link_friction == nil, desc.drive_gain_scale == nil
            else { throw Self.unsupportedColored("the requested simulation configuration") }
            guard !options.observables.contains(.bodyParentForce) else {
                throw Self.unsupportedColored("body_parent_f")
            }
            var defaults = steel_sim_desc()
            steel_sim_desc_init(&defaults)
            guard desc.max_rows_per_world == defaults.max_rows_per_world,
                desc.max_contact_pairs_per_world == defaults.max_contact_pairs_per_world
            else { throw Self.unsupportedColored("serial contact and row capacities") }
            let model: SteelModel
            if let imported = builder.imported {
                if imported.description.worldCount > 1 {
                    throw SteelCError.invalid(
                        "scene has \(imported.description.worldCount) worlds; pass world=0..<\(imported.description.worldCount) "
                            + "when loading for solve_mode='colored', or use solve_mode='serial' for multi-world batching")
                }
                let compiled = try compileImported(imported, worlds: 1, contacts: .automatic)
                model = compiled.model
                principalRotation = compiled.principalRotation
                options = compiled.options
            } else {
                model = try builder.makeModel(worlds: 1, builtInShapes: false)
            }
            articulatedResponse = response
            backend = .colored(
                try SteelColoredSimulation(
                    builder: builder, model: model, options: options, worlds: worlds, dt: desc.dt, device: device,
                    familyLimits: familyLimits, response: response))
            links = builder.links
            shapeLinks = builder.shapeLinks
            names = builder.names
            self.metalDevice = device
            self.model = model
            self.worlds = worlds
            coordsPerWorld = model.coordCount
            dofsPerWorld = model.dofCount
            linksPerWorld = model.bodyCount
            dt = desc.dt
            return
        }
        if let imported = builder.imported {
            let contacts = try Self.resolveSceneContactSource(desc.contacts)
            if imported.description.worldCount > 1 {
                guard !isCPU else {
                    throw SteelCError(
                        Int32(STEEL_ERROR_UNSUPPORTED),
                        "multi-world heterogeneous scenes require the Metal backend; load a single world with world=0..<\(imported.description.worldCount) for backend='cpu'")
                }
                let device = probedDevice!
                guard worlds == 1 || worlds == imported.description.worldCount else {
                    throw SteelCError.invalid(
                        "multi-world model has \(imported.description.worldCount) authored worlds; pass worlds=\(imported.description.worldCount) or worlds=1")
                }
                guard collisionPairBudget == nil else {
                    throw SteelCError(
                        Int32(STEEL_ERROR_UNSUPPORTED),
                        "collision_pair_budget is not supported on multi-world batched simulations; use max_contact_pairs_per_world instead")
                }
                guard desc.link_mass_scale == nil, desc.link_friction == nil, desc.drive_gain_scale == nil else {
                    throw SteelCError.invalid(
                        "link_mass_scale, link_friction and drive_gain_scale are only supported for single-world homogeneous models")
                }
                var descCopy = imported.description
                descCopy.solver.options = options
                descCopy.solver.articulatedContactResponse = response
                descCopy.solver.solveMode = mode
                let compiledBatch: CompiledBatchScene
                do {
                    compiledBatch = try SceneCompiler.compileBatched(
                        descCopy,
                        options: SceneCompileOptions(lenient: imported.lenient, contacts: contacts))
                } catch let error as SceneCompileError {
                    throw SteelCError(
                        Int32(STEEL_ERROR_UNSUPPORTED_FEATURE),
                        "unsupported feature \(error.feature.rawValue) at \(error.issue.location): \(error.issue.detail)",
                        element: error.issue.location)
                } catch let error as SceneDescriptionError {
                    throw SteelCError(Int32(STEEL_ERROR_INVALID_ARGUMENT), error.description, element: error.path)
                }
                let firstModel = compiledBatch.buckets[0].compiled.model
                let capOverride: CompiledBatchScene.CapacityOverride? =
                    (desc.max_rows_per_world != 0 || desc.max_contact_pairs_per_world != 0 || familyLimits != nil)
                    ? CompiledBatchScene.CapacityOverride(
                        maxRowsPerWorld: desc.max_rows_per_world == 0 ? nil : Int(desc.max_rows_per_world),
                        maxContactPairsPerWorld: desc.max_contact_pairs_per_world == 0 ? nil : Int(desc.max_contact_pairs_per_world),
                        constraintFamilies: familyLimits)
                    : nil
                let batchedSolver = try compiledBatch.makeResidentSolver(
                    device: device,
                    configuration: configuration,
                    capacityOverride: capOverride,
                    failurePolicy: policy)
                let resolvedContacts: steel_contacts = compiledBatch.plan.resolvedContactSource == .producer
                    ? steel_contacts(STEEL_CONTACTS_PIPELINE) : steel_contacts(STEEL_CONTACTS_BUILT_IN)
                articulatedResponse = response
                backend = .batched(batchedSolver, contacts: resolvedContacts)
                if batchedSolver.unifiedState.isZeroCopyAlias {
                    principalRotation = compiledBatch.buckets[0].compiled.principalRotation
                }
                links = builder.links
                shapeLinks = builder.shapeLinks
                names = builder.names
                self.metalDevice = device
                self.model = firstModel
                self.worlds = compiledBatch.worldCount
                let u = batchedSolver.unifiedState
                let uniform = u.worldCount > 0 && (0..<u.worldCount).allSatisfy { w in
                    (u.worldCoordStart[w + 1] - u.worldCoordStart[w]) == (u.worldCoordStart[1] - u.worldCoordStart[0])
                        && (u.worldDofStart[w + 1] - u.worldDofStart[w]) == (u.worldDofStart[1] - u.worldDofStart[0])
                        && (u.worldBodyStart[w + 1] - u.worldBodyStart[w]) == (u.worldBodyStart[1] - u.worldBodyStart[0])
                }
                coordsPerWorld = uniform ? (u.worldCoordStart[1] - u.worldCoordStart[0]) : 0
                dofsPerWorld = uniform ? (u.worldDofStart[1] - u.worldDofStart[0]) : 0
                linksPerWorld = uniform ? (u.worldBodyStart[1] - u.worldBodyStart[0]) : 0
                dt = desc.dt
                return
            }
            let compiled = try compileImported(imported, worlds: worlds, contacts: contacts)
            var model = compiled.model
            principalRotation = compiled.principalRotation
            let linkFriction = try Self.applyWorldParameters(desc, to: &model)
            options = compiled.options
            let capacity = resolvedCapacity(for: model)
            let finalModel: SteelModel
            if let binding = compiled.contacts {
                model.setContactPatchLinkFriction(linkFriction)
                if isCPU {
                    let pipeline = try SteelCPUSimulation.makeExternalPipeline(
                        binding: binding, linkFriction: linkFriction)
                    let cpuSim = try SteelCPUSimulation(
                        model: model, options: options, configuration: configuration,
                        capacity: capacity, worlds: worlds, dt: desc.dt,
                        failurePolicy: policy, contacts: steel_contacts(STEEL_CONTACTS_PIPELINE),
                        principalRotations: compiled.principalRotation,
                        externalProducer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                        collisionPairBudget: collisionPairBudget, device: probedDevice)
                    backend = .cpu(cpuSim)
                    finalModel = cpuSim.model
                } else {
                    let device = probedDevice!
                    let pipeline = try SteelCollisionPipeline(
                        binding: binding, model: model, linkFriction: linkFriction, device: device,
                        contactPairBudget: collisionPairBudget)
                    let solver = try SteelResidentSolver(
                        model: model, initialState: SteelState(model: model),
                        producer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                        worldOrigins: binding.worldOrigins, options: options, capacity: capacity,
                        configuration: configuration, failurePolicy: policy)
                    try solver.setLinkFrames(compiled.principalRotation)
                    backend = .serial(solver, contacts: steel_contacts(STEEL_CONTACTS_PIPELINE))
                    finalModel = model
                }
            } else {
                guard collisionPairBudget == nil else {
                    throw SteelCError.invalid("collision_pair_budget requires the collision pipeline")
                }
                if isCPU {
                    let cpuSim = try SteelCPUSimulation(
                        model: model, options: options, configuration: configuration,
                        capacity: capacity, worlds: worlds, dt: desc.dt,
                        failurePolicy: policy, contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN),
                        principalRotations: compiled.principalRotation, device: probedDevice)
                    backend = .cpu(cpuSim)
                    finalModel = cpuSim.model
                } else {
                    let device = probedDevice!
                    let solver = try SteelResidentSolver(
                        model: model, initialState: SteelState(model: model), options: options,
                        capacity: capacity, configuration: configuration,
                        failurePolicy: policy, device: device)
                    try solver.setLinkFrames(compiled.principalRotation)
                    backend = .serial(solver, contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN))
                    finalModel = model
                }
            }
            articulatedResponse = configuration.articulatedContactResponse
            links = builder.links
            shapeLinks = builder.shapeLinks
            names = builder.names
            self.metalDevice = probedDevice
            self.model = finalModel
            self.worlds = worlds
            coordsPerWorld = finalModel.coordCount / worlds
            dofsPerWorld = finalModel.dofCount / worlds
            linksPerWorld = finalModel.bodyCount / worlds
            dt = desc.dt
            return
        }
        var (model, usePipeline, resolvedConfiguration, linkFriction) = try Self.resolveSerialContactsAndModel(
            builder: builder, desc: desc, worlds: worlds, mode: mode,
            configuration: configuration, collisionPairBudget: collisionPairBudget)
        let finalModel: SteelModel
        if usePipeline {
            let geometry = SteelCollisionGeometry(builder)
            if isCPU {
                let pipeline = try SteelCPUSimulation.makeExternalPipeline(
                    builder: geometry, worlds: worlds, dt: desc.dt,
                    margin: options.contactMargin, linkFriction: linkFriction)
                Self.populateExternalContactMaterials(
                    into: &model, builder: builder, options: options,
                    contactBodyOfShape: pipeline.contactBodyOfShape,
                    patchLeaves: pipeline.patchLeaves, linkFriction: linkFriction)
                let cpuSim = try SteelCPUSimulation(
                    model: model, options: options, configuration: resolvedConfiguration,
                    capacity: resolvedCapacity(for: model), worlds: worlds, dt: desc.dt,
                    failurePolicy: policy, contacts: steel_contacts(STEEL_CONTACTS_PIPELINE),
                    externalProducer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                    collisionPairBudget: collisionPairBudget, device: probedDevice)
                backend = .cpu(cpuSim)
                finalModel = cpuSim.model
            } else {
                let device = probedDevice!
                let pipeline = try SteelCollisionPipeline(
                    builder: geometry, worlds: worlds, dt: desc.dt, margin: options.contactMargin,
                    linkFriction: linkFriction, device: device, contactPairBudget: collisionPairBudget)
                Self.populateExternalContactMaterials(
                    into: &model, builder: builder, options: options,
                    contactBodyOfShape: pipeline.contactBodyOfShape,
                    patchLeaves: pipeline.patchLeaves, linkFriction: linkFriction)
                backend = .serial(
                    try SteelResidentSolver(
                        model: model, initialState: SteelState(model: model),
                        producer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                        worldOrigins: Array(repeating: .zero, count: worlds), options: options,
                        capacity: resolvedCapacity(for: model),
                        configuration: resolvedConfiguration, failurePolicy: policy),
                    contacts: steel_contacts(STEEL_CONTACTS_PIPELINE))
                finalModel = model
            }
        } else if isCPU {
            let cpuSim = try SteelCPUSimulation(
                model: model, options: options, configuration: resolvedConfiguration,
                capacity: resolvedCapacity(for: model), worlds: worlds, dt: desc.dt,
                failurePolicy: policy, contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN),
                device: probedDevice)
            backend = .cpu(cpuSim)
            finalModel = cpuSim.model
        } else {
            let device = probedDevice!
            backend = .serial(
                try SteelResidentSolver(
                    model: model, initialState: SteelState(model: model), options: options,
                    capacity: resolvedCapacity(for: model), configuration: resolvedConfiguration,
                    failurePolicy: policy, device: device),
                contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN))
            finalModel = model
        }
        articulatedResponse = resolvedConfiguration.articulatedContactResponse
        links = builder.links
        shapeLinks = builder.shapes.map(\.link)
        names = builder.names
        self.metalDevice = probedDevice
        self.model = finalModel
        self.worlds = worlds
        coordsPerWorld = finalModel.coordCount / worlds
        dofsPerWorld = finalModel.dofCount / worlds
        linksPerWorld = finalModel.bodyCount / worlds
        dt = desc.dt
    }

    private static func resolveFailurePolicy(_ policy: steel_failure_policy) throws -> SteelResidentFailurePolicy {
        switch policy {
        case steel_failure_policy(STEEL_FAILURE_STRICT): return .strict
        case steel_failure_policy(STEEL_FAILURE_ISOLATE): return .isolate
        case steel_failure_policy(STEEL_FAILURE_AUTO_RESET): return .autoReset
        default: throw SteelCError.invalid("unknown failure policy \(policy)")
        }
    }

    private static func resolveSceneContactSource(_ contacts: steel_contacts) throws -> SceneContactSource {
        switch contacts {
        case steel_contacts(STEEL_CONTACTS_AUTO): return .automatic
        case steel_contacts(STEEL_CONTACTS_BUILT_IN): return .builtIn
        case steel_contacts(STEEL_CONTACTS_PIPELINE): return .producer
        default: throw SteelCError.invalid("unknown contacts \(contacts)")
        }
    }

    private static func resolveSerialContactsAndModel(
        builder: SteelModelBuilder,
        desc: steel_sim_desc,
        worlds: Int,
        mode: SteelSolveMode,
        configuration: SteelSolverConfiguration,
        collisionPairBudget: Int?
    ) throws -> (model: SteelModel, usePipeline: Bool, configuration: SteelSolverConfiguration, linkFriction: [Float]?) {
        let obstacle = builder.builtInObstacle
        let hasCableLinks = builder.links.contains { $0.desc.joint_type == STEEL_JOINT_CABLE }
        let usePipeline: Bool
        switch desc.contacts {
        case steel_contacts(STEEL_CONTACTS_AUTO):
            usePipeline = obstacle != nil || (hasCableLinks && builder.links.count > 48)
        case steel_contacts(STEEL_CONTACTS_BUILT_IN):
            if let obstacle {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "the built-in narrow phase cannot represent this model: \(obstacle); use the collision pipeline")
            }
            usePipeline = false
        case steel_contacts(STEEL_CONTACTS_PIPELINE):
            usePipeline = true
        default:
            throw SteelCError.invalid("unknown contacts \(desc.contacts)")
        }
        guard usePipeline || collisionPairBudget == nil else {
            throw SteelCError.invalid("collision_pair_budget requires the collision pipeline")
        }
        var model = try builder.makeModel(worlds: worlds, builtInShapes: !usePipeline)
        let resolvedConfiguration: SteelSolverConfiguration
        if desc.contact_response == steel_contact_response(STEEL_RESPONSE_AUTO),
           mode == .serial, hasCableLinks,
           model.closureBodyA.isEmpty
        {
            resolvedConfiguration = SteelSolverConfiguration(articulatedContactResponse: .propagation)
        } else {
            resolvedConfiguration = configuration
        }
        let linkFriction = try Self.applyWorldParameters(desc, to: &model)
        return (model, usePipeline, resolvedConfiguration, linkFriction)
    }

    private static func populateExternalContactMaterials(
        into model: inout SteelModel,
        builder: SteelModelBuilder,
        options: SteelOptions,
        contactBodyOfShape: [Int32],
        patchLeaves: [SteelContactPatchLeaf],
        linkFriction: [Float]?
    ) {
        model.contactBodyOfShape = contactBodyOfShape
        model.contactPatchLeaves = patchLeaves
        model.setContactPatchLinkFriction(linkFriction)
        if options.speculativeContactGapMax != nil || builder.groundContactGap != nil
            || builder.shapes.contains(where: { $0.contactGap != nil })
        {
            let fallback = options.contactMargin / 2
            model.contactShapeGaps = builder.shapes.map { $0.contactGap ?? fallback }
            if builder.ground.enabled { model.contactShapeGaps.append(builder.groundContactGap ?? fallback) }
        }
        model.setContactReductionMaterials(contactBodyOfShape.indices.map { i in
            guard builder.shapes.indices.contains(i) else { return SteelContactReductionMaterial() }
            let s = builder.shapes[i]
            return SteelContactReductionMaterial(
                friction: s.friction, restitution: s.restitution,
                angular: .init(s.angularFriction, dimension: s.contactDimension), adhesion: s.adhesion,
                torsionRadius: s.torsionRadius,
                generationGap: Double(s.contactGap ?? options.contactMargin / 2))
        })
        let groundAngular = SteelShapeAngularMaterial(
            builder.groundAngularFriction, dimension: builder.groundContactDimension)
        for (i, s) in builder.shapes.enumerated() where s.contactDimension != nil {
            model.externalAngularMaterial[i] = .init(s.angularFriction, dimension: s.contactDimension)
        }
        if builder.ground.enabled, builder.groundContactDimension != nil {
            model.externalAngularMaterial[builder.shapes.count] = groundAngular
        }
        if builder.shapes.contains(where: { $0.angularFriction != .zero })
            || builder.groundAngularFriction != .zero
        {
            model.contactShapeAngularFriction = builder.shapes.map {
                SteelShapeAngularMaterial($0.angularFriction, dimension: $0.contactDimension).effective
            }
            if builder.ground.enabled { model.contactShapeAngularFriction.append(groundAngular.effective) }
        }
        if builder.shapes.contains(where: { $0.torsionRadius != 0 }) || builder.groundTorsionRadius != 0 {
            model.contactShapeTorsionRadius = builder.shapes.map(\.torsionRadius)
            if builder.ground.enabled { model.contactShapeTorsionRadius.append(builder.groundTorsionRadius) }
        }
        if (builder.ground.enabled && builder.groundAdhesion > 0)
            || builder.shapes.contains(where: { $0.adhesion != 0 })
        {
            model.contactShapeAdhesion = builder.shapes.map {
                SIMD2($0.adhesion, $0.contactGap ?? options.contactMargin / 2)
            }
            if builder.ground.enabled {
                model.contactShapeAdhesion.append(
                    SIMD2(builder.groundAdhesion, builder.groundContactGap ?? options.contactMargin / 2))
            }
        }
    }

    /// Heterogeneous multi-model simulation constructor (`steel_sim_create_heterogeneous`).
    init(
        heterogeneousBuilders builders: [SteelModelBuilder],
        counts: [Int],
        desc: steel_sim_desc,
        closureWarmStart: Int32 = -1
    ) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_sim_desc>.size) else {
            throw SteelCError.invalid(
                "steel_sim_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_sim_desc>.size)")
        }
        guard !builders.isEmpty, builders.count == counts.count else {
            throw SteelCError.invalid("heterogeneous sim requires at least one model")
        }
        guard counts.allSatisfy({ $0 >= 1 }) else {
            throw SteelCError.invalid("each model count must be at least 1")
        }
        guard desc.dt.isFinite && desc.dt > 0 else {
            throw SteelCError.invalid("dt must be finite and positive (got \(desc.dt))")
        }
        guard desc.iterations >= 1 else { throw SteelCError.invalid("iterations must be at least 1") }
        let mode = try desc.resolvedSolveMode()
        let hasClosures = builders.contains {
            !$0.closures.isEmpty || ($0.imported?.description.joints.contains(where: \.isLoopClosure) == true)
        }
        let hasCableLinks = builders.contains { b in
            b.links.contains { $0.desc.joint_type == STEEL_JOINT_CABLE }
                || (b.imported?.description.joints.contains {
                    if case .cable = $0.kind { return true }
                    return false
                } == true)
        }
        let (rawResponse, requestedOptions) = try desc.solverSettings(
            scene: builders.first?.imported?.description, mode: mode, closureWarmStart: closureWarmStart,
            builderHasClosures: hasClosures)
        let response: SteelArticulatedContactResponse =
            (desc.contact_response == steel_contact_response(STEEL_RESPONSE_AUTO)
                && mode == .serial && hasCableLinks && !hasClosures)
            ? .propagation
            : rawResponse
        let familyLimits = try desc.constraintFamilyLimits() ?? requestedOptions.constraintFamilies
        if familyLimits?.propagation != nil && response != .propagation {
            throw SteelCError.invalid("propagation_constraint_max requires the propagation response")
        }
        articulatedResponse = response
        var options = requestedOptions
        options.iterations = Int(desc.iterations)
        options.velocityIterations = Int(desc.velocity_iterations)
        observables = options.observables
        let policy = try Self.resolveFailurePolicy(desc.failure_policy)
        guard desc.collision_pair_budget == 0 else {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "collision_pair_budget is not supported on heterogeneous batched simulations; use max_contact_pairs_per_world instead")
        }
        guard desc.link_mass_scale == nil, desc.link_friction == nil, desc.drive_gain_scale == nil else {
            throw SteelCError.invalid(
                "link_mass_scale, link_friction and drive_gain_scale are not supported with steel_sim_create_heterogeneous")
        }
        let contacts = try Self.resolveSceneContactSource(desc.contacts)
        let configuration = SteelSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
        switch desc.backend {
        case steel_backend(STEEL_BACKEND_AUTO), steel_backend(STEEL_BACKEND_METAL):
            break
        case steel_backend(STEEL_BACKEND_CPU):
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "heterogeneous multi-model batching is only supported on the Metal backend; use backend='metal'")
        default:
            throw SteelCError.invalid("unknown backend \(desc.backend)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "no Metal device")
        }

        var worldScenes: [SceneDescription] = []
        worldScenes.reserveCapacity(counts.reduce(0, +))
        let anyLenient = builders.contains { $0.imported?.lenient == true }
        for (builder, count) in zip(builders, counts) {
            let scene = try builder.toSceneDescription()
            if scene.worldCount == 1 {
                for _ in 0..<count { worldScenes.append(scene) }
            } else {
                for _ in 0..<count {
                    for w in 0..<scene.worldCount {
                        worldScenes.append(try scene.localWorld(w))
                    }
                }
            }
        }
        let compiledBatch: CompiledBatchScene
        do {
            var combined = try SceneDescription.combining(worldScenes, name: "steel_heterogeneous")
            combined.solver.options = options
            combined.solver.articulatedContactResponse = response
            combined.solver.solveMode = mode
            compiledBatch = try SceneCompiler.compileBatched(
                combined,
                options: SceneCompileOptions(lenient: anyLenient, contacts: contacts))
        } catch let error as SceneCompileError {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED_FEATURE),
                "unsupported feature \(error.feature.rawValue) at \(error.issue.location): \(error.issue.detail)",
                element: error.issue.location)
        } catch let error as SceneDescriptionError {
            throw SteelCError(Int32(STEEL_ERROR_INVALID_ARGUMENT), error.description, element: error.path)
        }
        let firstModel = compiledBatch.buckets[0].compiled.model
        let capOverride: CompiledBatchScene.CapacityOverride? =
            (desc.max_rows_per_world != 0 || desc.max_contact_pairs_per_world != 0 || familyLimits != nil)
            ? CompiledBatchScene.CapacityOverride(
                maxRowsPerWorld: desc.max_rows_per_world == 0 ? nil : Int(desc.max_rows_per_world),
                maxContactPairsPerWorld: desc.max_contact_pairs_per_world == 0 ? nil : Int(desc.max_contact_pairs_per_world),
                constraintFamilies: familyLimits)
            : nil
        let batchedSolver = try compiledBatch.makeResidentSolver(
            device: device,
            configuration: configuration,
            capacityOverride: capOverride,
            failurePolicy: policy)
        let resolvedContacts: steel_contacts = compiledBatch.plan.resolvedContactSource == .producer
            ? steel_contacts(STEEL_CONTACTS_PIPELINE) : steel_contacts(STEEL_CONTACTS_BUILT_IN)
        backend = .batched(batchedSolver, contacts: resolvedContacts)
        if batchedSolver.unifiedState.isZeroCopyAlias {
            principalRotation = compiledBatch.buckets[0].compiled.principalRotation
        }
        links = builders[0].links
        shapeLinks = builders[0].shapeLinks
        names = builders[0].names
        self.metalDevice = device
        self.model = firstModel
        self.worlds = compiledBatch.worldCount
        let u = batchedSolver.unifiedState
        let uniform = u.worldCount > 0 && (0..<u.worldCount).allSatisfy { w in
            (u.worldCoordStart[w + 1] - u.worldCoordStart[w]) == (u.worldCoordStart[1] - u.worldCoordStart[0])
                && (u.worldDofStart[w + 1] - u.worldDofStart[w]) == (u.worldDofStart[1] - u.worldDofStart[0])
                && (u.worldBodyStart[w + 1] - u.worldBodyStart[w]) == (u.worldBodyStart[1] - u.worldBodyStart[0])
        }
        coordsPerWorld = uniform ? (u.worldCoordStart[1] - u.worldCoordStart[0]) : 0
        dofsPerWorld = uniform ? (u.worldDofStart[1] - u.worldDofStart[0]) : 0
        linksPerWorld = uniform ? (u.worldBodyStart[1] - u.worldBodyStart[0]) : 0
        dt = desc.dt
    }

    /// Per-world masses, frictions and drive gains (domain randomization).
    /// Every replica starts from the same template, so world w owns bodies
    /// [w * links, (w + 1) * links) and DOFs [w * dofs, (w + 1) * dofs).
    /// Returns the per-world link frictions, which the collision pipeline applies to the shapes.
    @discardableResult
    static func applyWorldParameters(_ desc: steel_sim_desc, to model: inout SteelModel) throws -> [Float]? {
        let bodies = model.bodyCount, dofs = model.dofCount
        func values(
            _ pointer: UnsafePointer<Float>?, _ count: Int, _ name: String,
            _ valid: (Float) -> Bool
        ) throws -> [Float]? {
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
        let friction = try values(desc.link_friction, bodies, "link_friction", { $0 >= 0 })
        if let friction { model.bodyFriction = friction }
        if let scale = try values(desc.drive_gain_scale, dofs, "drive_gain_scale", { $0 >= 0 }) {
            for dof in 0..<dofs {
                model.targetKe[dof] *= scale[dof]
                model.targetKd[dof] *= scale[dof]
            }
        }
        return friction
    }

    /// The MTLBuffer, byte offset, shape and direction of a buffer id.
    func view(_ id: Int) throws -> (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool) {
        if let cpu {
            return try cpu.mtlView(id)
        }
        if let batched {
            let u = batched.unifiedState
            let uniform = isHomogeneous
            let dofBlock = u.totalDofs * 4
            let inputWritable = u.isZeroCopyAlias || !useBucketInputs
            switch id {
            case STEEL_BUFFER_JOINT_Q:
                return (u.coordinates, 0, uniform ? [worlds, coordsPerWorld] : [u.totalCoords], false)
            case STEEL_BUFFER_JOINT_QD:
                return (u.velocities, 0, uniform ? [worlds, dofsPerWorld] : [u.totalDofs], false)
            case STEEL_BUFFER_TARGET_POS:
                return (u.controls, 0, uniform ? [worlds, dofsPerWorld] : [u.totalDofs], inputWritable)
            case STEEL_BUFFER_TARGET_VEL:
                return (u.controls, dofBlock, uniform ? [worlds, dofsPerWorld] : [u.totalDofs], inputWritable)
            case STEEL_BUFFER_JOINT_TORQUE:
                return (u.controls, 2 * dofBlock, uniform ? [worlds, dofsPerWorld] : [u.totalDofs], inputWritable)
            case STEEL_BUFFER_BODY_POSITION:
                return (u.bodyPositions, 0, uniform ? [worlds, linksPerWorld, 4] : [u.totalBodies, 4], false)
            case STEEL_BUFFER_BODY_ROTATION:
                return (u.linkRotations, 0, uniform ? [worlds, linksPerWorld, 4] : [u.totalBodies, 4], false)
            case STEEL_BUFFER_BODY_WRENCH:
                batched.enableBodyWrenches()
                return (u.controls, 3 * dofBlock, uniform ? [worlds, linksPerWorld, 6] : [u.totalBodies, 6], inputWritable)
            case STEEL_BUFFER_BODY_PARENT_F:
                if batched.unifiedState.isZeroCopyAlias, let bucket = batched.buckets.first {
                    guard observables.contains(.bodyParentForce),
                          let buffer = bucket.residentSolver.bodyParentForceBuffer else {
                        throw SteelCError.invalid("body_parent_f was not requested at construction")
                    }
                    return (buffer, 0, uniform ? [worlds, linksPerWorld, 6] : [u.totalBodies, 6], false)
                }
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "body_parent_f is exposed per bucket on multi-bucket heterogeneous sims")
            default:
                throw SteelCError.invalid("unknown buffer id \(id)")
            }
        }
        let buffers: (q: MTLBuffer, qd: MTLBuffer, inputs: MTLBuffer, xyz: MTLBuffer, xyzw: MTLBuffer)
        if let colored {
            buffers = (
                colored.coordinates, colored.velocities, colored.controls, colored.poses.positions,
                colored.poses.rotations
            )
        } else {
            let state = try resident.state
            buffers = (state.coordinates, state.velocities, state.controls, state.bodyPositions, state.linkRotations)
        }
        let dofBlock = worlds * dofsPerWorld * 4
        if id == STEEL_BUFFER_BODY_WRENCH {
            if let colored {
                colored.readsBodyWrenches = true
            } else {
                _ = try resident.bodyWrenchControl()
            }
            return (buffers.inputs, 3 * dofBlock, [worlds, linksPerWorld, 6], true)
        }
        switch id {
        case STEEL_BUFFER_JOINT_Q: return (buffers.q, 0, [worlds, coordsPerWorld], false)
        case STEEL_BUFFER_JOINT_QD: return (buffers.qd, 0, [worlds, dofsPerWorld], false)
        case STEEL_BUFFER_TARGET_POS: return (buffers.inputs, 0, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_TARGET_VEL: return (buffers.inputs, dofBlock, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_JOINT_TORQUE: return (buffers.inputs, 2 * dofBlock, [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_BODY_POSITION: return (buffers.xyz, 0, [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_ROTATION: return (buffers.xyzw, 0, [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_PARENT_F:
            guard observables.contains(.bodyParentForce), let buffer = try resident.bodyParentForceBuffer else {
                throw SteelCError.invalid("body_parent_f was not requested at construction")
            }
            return (buffer, 0, [worlds, linksPerWorld, 6], false)
        default: throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }

    func bind(_ id: Int, buffer: MTLBuffer, offset: Int, length: Int) throws {
        guard colored == nil else { throw Self.unsupportedColored("device-bound controls") }
        guard let device = metalDevice else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "device-bound controls require a Metal device")
        }
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        guard buffer.device.registryID == device.registryID else {
            throw SteelCError.invalid("bound MTLBuffer belongs to a different Metal device")
        }
        let targetView = try view(id)
        guard targetView.writable else {
            throw SteelCError.invalid(
                "unified input buffer \(id) is read-only while bucket inputs are enabled; disable bucket inputs first")
        }
        let expected = targetView.shape.reduce(4, *)
        guard length == expected else {
            throw SteelCError.invalid("bound input has \(length) bytes, expected \(expected)")
        }
        guard offset >= 0, offset + length <= buffer.length else {
            throw SteelCError.invalid(
                "bound range [\(offset), \(offset + length)) exceeds the MTLBuffer length \(buffer.length)")
        }
        bindings[id] = (buffer, offset)
    }

    func unbind(_ id: Int) throws {
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        bindings[id] = nil
    }

    func step(
        _ substeps: Int, wait: Bool = true,
        observationInterval: Int? = nil,
        encodeControl: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        encodeObservation: ((MTLCommandBuffer, Int) throws -> Void)? = nil
    ) throws {
        if let cpu {
            guard wait else {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "asynchronous stepping (steel_sim_step_async / wait=False) is only supported on the Metal backend")
            }
            guard encodeControl == nil && encodeObservation == nil && observationInterval == nil else {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "device-encoded stepping (steel_sim_step_encoded) is only supported on the Metal backend")
            }
            let bound = bindings
            bindings = [:]
            guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
            for id in bound.keys.sorted() {
                let source = bound[id]!
                let target = try cpu.rawView(id)
                let bytes = target.shape.reduce(4, *)
                guard bytes > 0 else { continue }
                try cpu.copyBoundInput(from: source.buffer, offset: source.offset, to: target.data, bytes: bytes)
            }
            let beforeSteps = cpu.substepCount
            defer {
                let delta = cpu.substepCount - beforeSteps
                if delta > 0 {
                    time += Double(delta) * Double(dt)
                    substepCount += delta
                }
            }
            _ = try cpu.step(substeps: substeps)
            return
        }
        if let colored {
            guard wait else { throw Self.unsupportedColored("asynchronous stepping") }
            let encoded = observationInterval != nil || encodeControl != nil || encodeObservation != nil
            if !encoded {
                guard (1...ColoredScenePacker.Capacity.substeps).contains(substeps) else {
                    throw SteelCError.invalid(
                        "colored stepping requires 1–\(ColoredScenePacker.Capacity.substeps) substeps")
                }
            }
            let before = colored.time
            defer {
                if colored.time > before {
                    time = colored.time
                    substepCount += UInt64(substeps)
                }
            }
            try colored.step(
                substeps: substeps, dt: dt, observationInterval: observationInterval,
                encodeControl: encodeControl, encodeObservation: encodeObservation)
            return
        }
        if let batched {
            let bound = bindings
            bindings = [:]
            guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
            let views = try bound.keys.sorted().map { (try view($0), bound[$0]!) }
            let beforeSteps = batched.stepCount
            defer {
                let delta = batched.stepCount >= beforeSteps ? (batched.stepCount - beforeSteps) : 0
                if delta > 0 {
                    time += Double(delta) * Double(dt)
                    substepCount += delta
                }
            }
            if encodeControl == nil && encodeObservation == nil && wait {
                if !views.isEmpty {
                    try batched.synchronize()
                    guard let copyCmd = batched.queue.makeCommandBuffer(),
                          let blit = copyCmd.makeBlitCommandEncoder() else {
                        throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                    }
                    for (target, source) in views {
                        let bytes = target.shape.reduce(4, *)
                        guard bytes > 0 else { continue }
                        blit.copy(
                            from: source.buffer, sourceOffset: source.offset, to: target.buffer,
                            destinationOffset: target.offset, size: bytes)
                    }
                    blit.endEncoding()
                    copyCmd.commit()
                    copyCmd.waitUntilCompleted()
                }
                try batched.run(steps: substeps, dt: dt, syncUnifiedInputs: !useBucketInputs)
                return
            }
            // Drain any prior in-flight async/encoded command and pre-map full sparse capacity
            // BEFORE creating the command buffer so newly allocated placement heaps are committed
            // to the queue residency set before the command buffer begins encoding.
            try batched.synchronize()
            try batched.ensureFullSparseCapacity()
            guard let command = batched.queue.makeCommandBuffer() else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a Metal command buffer")
            }
            if !views.isEmpty {
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                }
                for (target, source) in views {
                    let bytes = target.shape.reduce(4, *)
                    guard bytes > 0 else { continue }
                    blit.copy(
                        from: source.buffer, sourceOffset: source.offset, to: target.buffer,
                        destinationOffset: target.offset, size: bytes)
                }
                blit.endEncoding()
            }
            if encodeControl == nil && encodeObservation == nil {
                try batched.encodeStep(
                    into: command, steps: substeps, dt: dt,
                    syncUnifiedInputs: !useBucketInputs, syncUnifiedOutputs: true,
                    clearDiagnostics: true)
            } else {
                try batched.encodeRollout(
                    into: command, steps: substeps, dt: dt,
                    observationInterval: observationInterval,
                    encodeControl: encodeControl,
                    encodeObservation: encodeObservation,
                    syncUnifiedInputs: !useBucketInputs)
            }
            command.commit()
            if wait {
                try batched.finalizeExternalCommand(command)
            } else {
                batched.trackExternalCommand(command)
            }
            return
        }
        let bound = bindings
        bindings = [:]
        guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
        let views = try bound.keys.sorted().map { (try view($0), bound[$0]!) }
        let resident = try self.resident
        let beforeSteps = resident.stepCount
        defer {
            let delta = resident.stepCount - beforeSteps
            if delta > 0 {
                time += Double(delta) * Double(dt)
                substepCount += UInt64(delta)
            }
        }
        let inputCopy: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)? = views.isEmpty ? nil : {
            command, _, index in
            if index == 0 {
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create a blit encoder")
                }
                for (target, source) in views {
                    let bytes = target.shape.reduce(4, *)
                    guard bytes > 0 else { continue }
                    blit.copy(
                        from: source.buffer, sourceOffset: source.offset, to: target.buffer,
                        destinationOffset: target.offset, size: bytes)
                }
                blit.endEncoding()
            }
        }
        if encodeControl == nil && encodeObservation == nil {
            try resident.runWithIdempotentInputCopy(
                steps: substeps, dt: dt, afterStepInterval: observationInterval ?? substeps,
                waitUntilCompleted: wait, beforeStep: inputCopy)
        } else {
            try resident.run(
                steps: substeps, dt: dt, afterStepInterval: observationInterval ?? substeps,
                waitUntilCompleted: wait,
                beforeStep: { command, state, index in
                    try inputCopy?(command, state, index)
                    try encodeControl?(command, index)
                },
                afterStep: encodeObservation.map { obs in { command, _, index in try obs(command, index) } })
        }
    }

    /// Convert a uint8 mask (worlds or worlds + 1 entries) to a Bool mask.
    func mask(_ pointer: UnsafePointer<UInt8>?, _ count: UInt64) throws -> [Bool] {
        guard let pointer else { return Array(repeating: true, count: worlds + 1) }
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

    func source(_ source: steel_source) throws -> SteelResidentSource {
        if let host = source.host {
            return .host(Array(UnsafeBufferPointer(start: host, count: Int(source.count))))
        }
        guard let raw = source.mtl_buffer,
            let buffer = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? MTLBuffer
        else {
            throw SteelCError.invalid("steel_source has neither host floats nor an MTLBuffer")
        }
        return .device(buffer, offset: Int(source.byte_offset))
    }

    func writeState(
        _ slot: steel_state_slot, worlds: UnsafePointer<UInt32>?, count: UInt64,
        q: steel_source, qd: steel_source?
    ) throws {
        let target: SteelResidentStateSlot
        switch slot {
        case steel_state_slot(STEEL_STATE_CURRENT): target = .current
        case steel_state_slot(STEEL_STATE_RESET): target = .reset
        default: throw SteelCError.invalid("unknown state slot \(slot)")
        }
        let selected = try indices(worlds, count, default: Array(0..<self.worlds))
        let coordinates = try source(q), velocities = try qd.map { try source($0) }
        if let cpu {
            try cpu.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities)
            if slot == STEEL_STATE_CURRENT { invalidateEndpoints(in: selected) }
        } else if let colored {
            try colored.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities, dt: dt)
        } else if let batched {
            if batched.unifiedState.isZeroCopyAlias && batched.buckets.count == 1 {
                try resident.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities)
                if slot == STEEL_STATE_CURRENT { invalidateEndpoints(in: selected) }
                return
            }
            guard case .host(let qValues) = coordinates else {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "device-buffer write_state requires a single-bucket homogeneous simulation; pass host arrays for multi-bucket or ragged sims")
            }
            let qdValues: [Float]?
            if let velocities {
                guard case .host(let values) = velocities else {
                    throw SteelCError(
                        Int32(STEEL_ERROR_UNSUPPORTED),
                        "device-buffer write_state requires a single-bucket homogeneous simulation; pass host arrays for multi-bucket or ragged sims")
                }
                qdValues = values
            } else {
                qdValues = nil
            }
            try batched.writeState(target, worlds: selected, q: qValues, qd: qdValues)
            if slot == STEEL_STATE_CURRENT { invalidateEndpoints(in: selected) }
        } else {
            try resident.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities)
            if slot == STEEL_STATE_CURRENT { invalidateEndpoints(in: selected) }
        }
    }

    func invalidateEndpoints(in selected: [Int]) {
        var mask = Array(repeating: false, count: worlds)
        for i in selected { mask[i] = true }
        endpointHistory.invalidate(mask)
    }

    func setState(q: [Float], qd: [Float]) throws {
        if let batched {
            try batched.setState(q: q, qd: qd)
            endpointHistory.invalidate()
            time = 0
            substepCount = 0
            return
        }
        guard q.count == worlds * coordsPerWorld else {
            throw SteelCError.invalid("q has \(q.count) values, expected \(worlds * coordsPerWorld)")
        }
        guard qd.count == worlds * dofsPerWorld else {
            throw SteelCError.invalid("qd has \(qd.count) values, expected \(worlds * dofsPerWorld)")
        }
        if let cpu {
            try cpu.setState(q: q, qd: qd)
            endpointHistory.invalidate()
            time = 0
            substepCount = 0
            return
        }
        if let colored {
            try colored.setState(q: q, qd: qd, dt: dt)
            time = 0
            substepCount = 0
            return
        }
        var state = SteelState(model: model)
        state.q = q
        state.qd = qd
        // Controls are caller-owned inputs: upload validates the zero
        // controls of `state`, then the caller's bytes are put back as they were.
        let controls = try resident.state.controls
        let saved = Array(
            UnsafeBufferPointer(
                start: controls.contents().assumingMemoryBound(to: Float.self),
                count: 3 * model.dofCount + 6 * model.bodyCount))
        state.targetPos = Array(repeating: 0, count: model.dofCount)
        state.targetVel = Array(repeating: 0, count: model.dofCount)
        state.appliedTau = Array(repeating: 0, count: model.dofCount)
        let result = Result { try resident.upload(state) }
        saved.withUnsafeBufferPointer { values in
            guard let base = values.baseAddress else { return }
            controls.contents().assumingMemoryBound(to: Float.self).update(from: base, count: values.count)
        }
        try result.get()
        endpointHistory.invalidate()
        time = 0
        substepCount = 0
    }

    func branch(from source: Int, to targets: [Int]) throws {
        if let cpu {
            try cpu.branch(from: source, to: targets)
            return
        }
        try resident.branch(from: source, to: targets)
    }

    func snapshot(worlds selected: [Int]?) throws -> SteelSnapshot {
        if let cpu {
            return SteelSnapshot(try cpu.snapshot(worlds: selected))
        }
        return SteelSnapshot(try resident.snapshot(worlds: selected))
    }

    func restore(_ held: SteelSnapshot, worlds selected: [Int]?) throws {
        if let cpu {
            guard case .cpu(let cpuSnap) = held.storage else {
                throw SteelCError.invalid("snapshot does not belong to this simulation")
            }
            try cpu.restore(cpuSnap, worlds: selected)
            return
        }
        guard case .resident(let resSnap) = held.storage else {
            throw SteelCError.invalid("snapshot does not belong to this simulation")
        }
        try resident.restore(resSnap, worlds: selected)
        invalidateEndpoints(in: selected ?? Array(0..<worlds))
    }

    func contactForces() throws -> [SteelContactForce] {
        guard observables.contains(.contactForce) else { throw SteelCError.invalid("contact_f was not requested at construction") }
        switch backend {
        case .serial(let serial, _): return try serial.contactForces()
        case .batched(let batched, _):
            return try batched.contactForces()
        case .colored(let colored): return colored.contactForces()
        case .cpu(let cpu): return cpu.contactForces()
        }
    }

    func updateShapeMaterial(body: Int, slot: Int, world: Int?, friction: Float?, restitution: Float?) throws {
        guard body >= -1, body < linksPerWorld, slot >= 0, world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("invalid body, slot or world for contact material")
        }
        if let cpu {
            try cpu.updateShapeMaterial(body: body, slot: slot, world: world, friction: friction, restitution: restitution)
        } else if let colored {
            try colored.solver.updateShapeMaterial(body: body, slot: slot, world: world, friction: friction, restitution: restitution)
        } else {
            try resident.updateShapeMaterial(body: body, slot: slot, world: world, friction: friction, restitution: restitution)
            invalidateEndpoints(in: world.map { [$0] } ?? Array(0..<worlds))
        }
    }

    func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int?) throws {
        guard (0..<dofsPerWorld).contains(dof), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("DOF or world is out of range")
        }
        if let cpu { try cpu.updateJointDOF(dof, update, world: world) }
        else if let colored { try colored.solver.updateJointDOF(dof, update, world: world) }
        else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.updateJointDOFs(selected.map { $0 * dofsPerWorld + dof }, update)
        }
    }

    func setIterations(_ count: Int) throws {
        try synchronize()
        if let cpu { try cpu.setIterations(count) }
        else if let colored { try colored.solver.setIterations(count) }
        else if let batched { try batched.setIterations(count) }
        else { try resident.setIterations(count) }
    }

    func updateLinkFrames(_ body: Int, _ update: SteelLinkFrameUpdate, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored {
            try colored.solver.updateLinkFrames(body, principalFrames(update, body: body), world: world)
            return
        }
        // Authored worlds may differ in their principal frames; replicas share one edit.
        let bodies = (world.map { [$0] } ?? Array(0..<worlds)).map { $0 * linksPerWorld + body }
        let frames = bodies.map { principalFrames(update, body: $0) }
        let apply: ([Int], SteelLinkFrameUpdate) throws -> Void
        if let cpu {
            apply = cpu.updateLinkFrames
        } else {
            let target = try resident
            apply = target.updateLinkFrames
        }
        if frames.allSatisfy({ $0 == frames[0] }) {
            try apply(bodies, frames[0])
        } else {
            for (b, frame) in zip(bodies, frames) { try apply([b], frame) }
        }
    }

    /// An imported model's joint frames and COM are compiled in each body's principal frame;
    /// edits arrive in the description frames, as shape poses and closure anchors do.
    private func principalFrames(_ update: SteelLinkFrameUpdate, body: Int) -> SteelLinkFrameUpdate {
        guard !principalRotation.isEmpty, let j = model.jointChild.firstIndex(of: Int32(body)) else { return update }
        let parentBody = Int(model.jointParent[j])
        let parent = parentBody >= 0 ? principalRotation[parentBody].inverse : Quat(ix: 0, iy: 0, iz: 0, r: 1)
        let child = principalRotation[body].inverse
        func frame(_ q: Quat, _ x: Transform) -> Transform {
            Transform(position: q.act(x.position), rotation: (q * x.rotation).normalized)
        }
        return SteelLinkFrameUpdate(parent: update.parent.map { frame(parent, $0) },
                                    child: update.child.map { frame(child, $0) })
    }

    func setBodyInertia(_ body: Int, mass: Float, inertia: SIMD3<Float>, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let cpu {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try cpu.setBodyInertia(selected.map { $0 * linksPerWorld + body }, mass: mass, inertia: inertia)
        } else if let colored {
            try colored.solver.setBodyInertia(body, mass: mass, inertia: inertia, world: world)
        } else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.setBodyInertia(selected.map { $0 * linksPerWorld + body }, mass: mass, inertia: inertia)
        }
    }

    /// Mass properties in the authored link frame. A tensor whose principal axes differ from the
    /// link's compiled ones turns the compiled frame onto them; the principal rotations follow.
    func setBodyMassProperties(_ body: Int, _ update: SteelMassPropertiesUpdate, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        let identity = Quat(real: 1, imag: .zero)
        if let colored {
            let frame = principalRotation.isEmpty ? identity : principalRotation[body]
            try colored.solver.setBodyMassProperties(body, update, principalRotation: frame, world: world)
            return
        }
        let bodies = (world.map { [$0] } ?? Array(0..<worlds)).map { $0 * linksPerWorld + body }
        let edited: Quat?
        if let cpu {
            edited = try cpu.setBodyMassProperties(bodies, update)
        } else {
            let frames = bodies.map { principalRotation.isEmpty ? identity : principalRotation[$0] }
            edited = try resident.setBodyMassProperties(bodies, update, principalRotations: frames)
        }
        // The edit clears the worlds' contact warm starts, and a turned frame their friction anchors,
        // so a reverse cursor must not carry impulse or anchor gradients across it.
        invalidateEndpoints(in: bodies.map { $0 / linksPerWorld })
        guard let frame = edited,
              !(principalRotation.isEmpty && frame.vector == identity.vector) else { return }
        if principalRotation.isEmpty { principalRotation = Array(repeating: identity, count: worlds * linksPerWorld) }
        let turned = bodies.filter { principalRotation[$0].vector != frame.vector }
        for b in bodies { principalRotation[b] = frame }
        // On Metal, body_rotation uses explicit linkFrames; on CPU, SteelRef::world_body_states
        // already applies its updated authored_body_rotation.
        if !turned.isEmpty, cpu == nil {
            try resident.setLinkFrames(principalRotation)
        }
    }

    private var currentGravity: [SIMD3<Float>] = []

    func setWorldGravity(_ vectors: [SIMD3<Float>], world: Int? = nil) throws {
        var field = vectors
        if let world {
            guard (0..<worlds).contains(world), vectors.count == 1 else { throw SteelCError.invalid("invalid gravity world") }
            if currentGravity.count == worlds {
                field = currentGravity
            } else if let batched {
                field = batched.authoredWorldGravities
            } else if model.worldGravities.count == worlds {
                field = model.worldGravities
            } else {
                field = Array(repeating: currentGravity.first ?? model.gravity, count: worlds)
            }
            field[world] = vectors[0]
        }
        if let cpu { try cpu.setWorldGravity(field) }
        else if let colored { try colored.solver.setWorldGravity(field) }
        else if let batched { try batched.setWorldGravity(field) }
        else { try resident.setWorldGravity(field) }
        currentGravity = field.count == 1 ? Array(repeating: field[0], count: worlds) : field
    }

    func bodyAwake() throws -> [Bool] {
        switch backend {
        case .serial(let serial, _): return try serial.bodyAwake()
        case .batched(let batched, _):
            try batched.synchronize()
            var result = [Bool](repeating: true, count: batched.unifiedState.totalBodies)
            let uStart = batched.unifiedState.worldBodyStart
            for bucket in batched.buckets {
                let awake = try bucket.residentSolver.bodyAwake()
                let bStart = bucket.compiled.model.worldBodyStart
                for (lw, uw) in bucket.sourceWorlds.enumerated() {
                    let s0 = Int(bStart[lw]), s1 = Int(bStart[lw + 1])
                    let d0 = uStart[uw]
                    for k in 0..<(s1 - s0) { result[d0 + k] = awake[s0 + k] }
                }
            }
            return result
        case .colored(let colored): return colored.bodyAwake
        case .cpu(let cpu): return cpu.bodyAwake
        }
    }

    func setArticulationActivity(_ active: [Bool]) throws {
        if let batched {
            try batched.synchronize()
            let totalArts = batched.buckets.reduce(0) { $0 + $1.compiled.model.articulationCount }
            guard active.count == totalArts else {
                throw SteelCError.invalid("articulation activity mask has \(active.count) entries, expected \(totalArts)")
            }
            let plan = batched.compiled.plan
            for bucket in batched.buckets {
                let bm = bucket.compiled.model
                var localActive = [Bool](repeating: true, count: bm.articulationCount)
                for (lw, uw) in bucket.sourceWorlds.enumerated() {
                    let u0 = plan.worldArticulationStart[uw], u1 = plan.worldArticulationStart[uw + 1]
                    let b0 = Int(bm.worldArticulationStart[lw])
                    for k in 0..<(u1 - u0) { localActive[b0 + k] = active[u0 + k] }
                }
                try bucket.residentSolver.setArticulationActivity(localActive)
            }
            return
        }
        guard active.count == model.articulationCount else {
            throw SteelCError.invalid(
                "articulation activity mask has \(active.count) entries, expected \(model.articulationCount)")
        }
        switch backend {
        case .serial(let serial, _):
            try serial.setArticulationActivity(active)
        case .batched: break
        case .colored(let colored):
            try colored.setArticulationActivity(active, model: model)
        case .cpu(let cpu):
            try cpu.setArticulationActivity(active)
        }
    }

    func setBodyActive(_ body: Int, active: Bool) throws {
        if let batched {
            try batched.synchronize()
            let uStart = batched.unifiedState.worldBodyStart
            guard (0..<batched.unifiedState.totalBodies).contains(body) else {
                throw SteelCError.invalid("body index \(body) out of range 0..<\(batched.unifiedState.totalBodies)")
            }
            var userWorld = 0
            while userWorld + 1 < uStart.count && body >= uStart[userWorld + 1] { userWorld += 1 }
            let localOffset = body - uStart[userWorld]
            let loc = batched.compiled.plan.bucketOfWorld[userWorld]
            let bucket = batched.buckets[loc.bucket]
            let bucketBody = Int(bucket.compiled.model.worldBodyStart[loc.localWorld]) + localOffset
            try bucket.residentSolver.setBodyActive(bucketBody, active: active)
            return
        }
        guard (0..<model.bodyCount).contains(body) else {
            throw SteelCError.invalid("body index \(body) out of range 0..<\(model.bodyCount)")
        }
        switch backend {
        case .serial(let serial, _):
            try serial.setBodyActive(body, active: active)
        case .batched: break
        case .colored(let colored):
            let perWorld = max(linksPerWorld, 1)
            let world = body / perWorld
            let localBody = body % perWorld
            try colored.solver.setBodyActive(localBody, active: active, world: world)
        case .cpu(let cpu):
            try cpu.setBodyActive(body, active: active)
        }
    }

    func setContactRefreshSubsteps(_ count: Int) throws {
        guard count >= 1 else { throw SteelCError.invalid("contact refresh interval must be positive") }
        guard colored == nil else { throw Self.unsupportedColored("external contact refresh interval") }
        if cpu != nil { return }
        if let batched {
            batched.contactCadence = .perRun(maxSubsteps: count)
            return
        }
        try resident.contactCadence = .perRun(maxSubsteps: count)
    }

    func synchronize() throws {
        switch backend {
        case .serial(let serial, _): try serial.synchronize()
        case .batched(let batched, _): try batched.synchronize()
        case .colored(let colored): colored.solver.waitUntilIdle()
        case .cpu: break
        }
    }

    func reset(mask: [Bool], historyOnly: Bool, allWorlds: Bool = false) throws {
        if let cpu {
            try cpu.reset(mask: mask, historyOnly: historyOnly, allWorlds: allWorlds)
        } else if let colored {
            try colored.reset(mask: mask, dt: dt, historyOnly: historyOnly, allWorlds: allWorlds)
        } else if let batched {
            if historyOnly {
                try batched.resetHistory(worldMask: mask)
            } else {
                try batched.reset(worldMask: mask)
            }
        } else if historyOnly {
            try resident.resetHistory(worldMask: mask)
        } else {
            try resident.reset(worldMask: mask)
        }
        endpointHistory.invalidate(mask)
        if let colored, !historyOnly { colored.solver.resetConstraintFlags(mask: mask) }
    }

    func worldStatus() throws -> [UInt8] {
        if let cpu { return cpu.status }
        if let colored { return colored.status }
        if let batched {
            let flags = try batched.worldStatusFlags()
            return flags.map { f in
                var bits: UInt8 = 0
                if f.failed { bits |= UInt8(STEEL_WORLD_FAILED) }
                if f.rowCapacityExceeded { bits |= UInt8(STEEL_WORLD_LAST_CAPACITY) }
                if f.nonFinite { bits |= UInt8(STEEL_WORLD_LAST_NON_FINITE) }
                if f.contactsIncomplete { bits |= UInt8(STEEL_WORLD_LAST_CONTACTS) }
                return bits
            }
        }
        let resident = try resident
        try resident.synchronize()
        var status = [UInt8](repeating: 0, count: worlds)
        for w in resident.failedWorlds { status[w] |= UInt8(STEEL_WORLD_FAILED) }
        for failure in resident.lastRunFailures {
            if failure.rowCapacityExceeded { status[failure.world] |= UInt8(STEEL_WORLD_LAST_CAPACITY) }
            if failure.nonFinite { status[failure.world] |= UInt8(STEEL_WORLD_LAST_NON_FINITE) }
            if failure.contactsIncomplete { status[failure.world] |= UInt8(STEEL_WORLD_LAST_CONTACTS) }
        }
        return status
    }

    func memoryUsage() -> steel_memory_usage {
        var usage = steel_memory_usage()
        switch backend {
        case .serial(let serial, _):
            usage.allocated_bytes = UInt64(serial.device.currentAllocatedSize)
            usage.recommended_max_bytes = UInt64(serial.device.recommendedMaxWorkingSetSize)
            usage.sparse_resident_bytes = UInt64(serial.sparseRowResidentBytes)
            usage.sparse_virtual_bytes = UInt64(serial.sparseRowVirtualBytes)
            usage.mapped_rows_per_world = UInt32(serial.mappedRowCapacity)
            usage.max_rows_per_world = UInt32(serial.maxRowsPerWorld)
        case .batched(let batched, _):
            usage.allocated_bytes = UInt64(batched.device.currentAllocatedSize)
            usage.recommended_max_bytes = UInt64(batched.device.recommendedMaxWorkingSetSize)
            usage.sparse_resident_bytes = UInt64(batched.sparseTotalResidentBytes)
            usage.sparse_virtual_bytes = UInt64(batched.sparseTotalVirtualBytes)
            usage.mapped_rows_per_world = UInt32(batched.buckets.map(\.residentSolver.mappedRowCapacity).max() ?? 0)
            usage.max_rows_per_world = UInt32(batched.buckets.map(\.residentSolver.maxRowsPerWorld).max() ?? 0)
        case .colored(let colored):
            let device = colored.solver.device
            usage.allocated_bytes = UInt64(device.currentAllocatedSize)
            usage.recommended_max_bytes = UInt64(device.recommendedMaxWorkingSetSize)
            usage.sparse_resident_bytes = UInt64(colored.solver.sparseResidentBytes)
            usage.sparse_virtual_bytes = UInt64(colored.solver.sparseVirtualBytes)
        case .cpu(let cpu):
            if let device = cpu.device {
                usage.allocated_bytes = UInt64(device.currentAllocatedSize)
                usage.recommended_max_bytes = UInt64(device.recommendedMaxWorkingSetSize)
            }
        }
        return usage
    }

    // MARK: - Kernel Compilation

    static func fallbackCompileReport(
        backend: steel_backend,
        dofsPerWorld: Int,
        worlds: Int
    ) -> steel_compile_report {
        var out = steel_compile_report()
        out.struct_size = UInt32(MemoryLayout<steel_compile_report>.size)
        out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL)
        out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_NONE)
        out.backend = backend
        out.dofs_per_world = UInt32(dofsPerWorld)
        out.world_count = UInt32(worlds)
        out.compile_ms = 0
        out.verification_passed = 0
        out.max_error = 0
        out.injected = 0
        out.rolled_pgs = 0
        return out
    }

    private func fallbackCompileReport(backend: steel_backend) -> steel_compile_report {
        Self.fallbackCompileReport(backend: backend, dofsPerWorld: dofsPerWorld, worlds: worlds)
    }

    func compile(options: steel_compile_options) throws -> steel_compile_report {
        guard options.struct_size == UInt32(MemoryLayout<steel_compile_options>.size) else {
            throw SteelCError.invalid(
                "steel_compile_options.struct_size is \(options.struct_size), expected \(MemoryLayout<steel_compile_options>.size)")
        }
        guard options.verify_tolerance.isFinite && options.verify_tolerance >= 0 else {
            throw SteelCError.invalid("verify_tolerance must be finite and nonnegative")
        }
        guard options.verify == 0 || options.verify_steps >= 1 else {
            throw SteelCError.invalid("verify_steps must be at least 1 when verify is enabled")
        }
        let swiftMode: SteelCompilationMode
        switch options.mode {
        case steel_compile_mode(STEEL_COMPILE_MODE_AUTO): swiftMode = .automatic
        case steel_compile_mode(STEEL_COMPILE_MODE_FULL_STEP): swiftMode = .fullStep
        case steel_compile_mode(STEEL_COMPILE_MODE_DYNAMICS_STAGE): swiftMode = .dynamicsStage
        case steel_compile_mode(STEEL_COMPILE_MODE_DISABLED): swiftMode = .disabled
        default:
            throw SteelCError.invalid("unknown compile mode \(options.mode)")
        }
        try synchronize()
        switch backend {
        case .cpu(let cpu):
            return try cpu.compile(options: options)
        case .serial(let serial, _):
            return try compileMetalResident(serial, swiftMode: swiftMode, options: options)
        case .batched(let batched, _):
            if batched.buckets.count == 1 && batched.unifiedState.isZeroCopyAlias {
                return try compileMetalResident(batched.buckets[0].residentSolver, swiftMode: swiftMode, options: options)
            }
            if swiftMode == .disabled || options.allow_fallback != 0 {
                return fallbackCompileReport(backend: steel_backend(STEEL_BACKEND_METAL))
            }
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "kernel compilation requires a homogeneous serial Metal or CPU simulation")
        case .colored:
            if swiftMode == .disabled || options.allow_fallback != 0 {
                return fallbackCompileReport(backend: steel_backend(STEEL_BACKEND_METAL))
            }
            throw Self.unsupportedColored("kernel compilation")
        }
    }

    private func compileMetalResident(
        _ target: SteelResidentSolver,
        swiftMode: SteelCompilationMode,
        options: steel_compile_options
    ) throws -> steel_compile_report {
        var swiftOpts = SteelCompilationOptions()
        swiftOpts.mode = swiftMode
        swiftOpts.bakeConfig.loopRolledPGS = options.loop_rolled_pgs != 0
        swiftOpts.bakeConfig.scheduleLiveRange = options.schedule_live_range != 0
        swiftOpts.verifyOnFirstBake = options.verify != 0
        swiftOpts.verifyTolerance = options.verify_tolerance
        swiftOpts.verifySteps = Int(options.verify_steps)
        swiftOpts.verifyDT = dt
        swiftOpts.allowFallbackOnVerificationFailure = options.allow_fallback != 0
        if let dirPtr = options.cache_dir, dirPtr[0] != 0 {
            swiftOpts.cacheDirectory = URL(fileURLWithPath: String(cString: dirPtr))
        }
        let report: SteelCompilationReport
        do {
            report = try target.compile(options: swiftOpts)
        } catch let error as SteelCompilationError {
            if options.allow_fallback != 0 {
                try target.clearCompiledHooks()
                return fallbackCompileReport(backend: steel_backend(STEEL_BACKEND_METAL))
            }
            throw error
        }
        var out = steel_compile_report()
        out.struct_size = UInt32(MemoryLayout<steel_compile_report>.size)
        switch report.strategy {
        case .fallbackGeneral:
            out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL)
        case .fullStep1TPerWorld:
            out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_FULL_STEP)
        case .dynamicsStage1TPerWorld:
            out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_DYNAMICS_STAGE)
        case .stagedDynamics:
            out.strategy = steel_compile_strategy(STEEL_COMPILE_STRATEGY_STAGED_DYNAMICS)
        }
        if report.fromMemoryCache {
            out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_MEMORY)
        } else if report.fromBinaryArchive {
            out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_ARCHIVE)
        } else if report.injected || report.compileSeconds > 0 {
            out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_COLD)
        } else {
            out.cache_tier = steel_compile_cache_tier(STEEL_COMPILE_CACHE_NONE)
        }
        out.backend = steel_backend(STEEL_BACKEND_METAL)
        out.dofs_per_world = UInt32(dofsPerWorld)
        out.world_count = UInt32(worlds)
        out.compile_ms = (report.traceSeconds + report.compileSeconds) * 1000.0
        out.verification_passed = (report.verificationPassed ?? false) ? 1 : 0
        out.max_error = report.verificationMaxError ?? 0
        out.injected = report.injected ? 1 : 0
        out.rolled_pgs = (report.strategy == .fullStep1TPerWorld && report.injected && (report.stats?.loopCount ?? 0) > 0) ? 1 : 0
        return out
    }

    func clearCompiled() throws {
        try synchronize()
        switch backend {
        case .serial(let serial, _):
            try serial.clearCompiledHooks()
        case .batched(let batched, _):
            if batched.buckets.count == 1 && batched.unifiedState.isZeroCopyAlias {
                try batched.buckets[0].residentSolver.clearCompiledHooks()
            }
        case .cpu(let cpu):
            cpu.clearCompiled()
        case .colored:
            break
        }
    }
}

extension SteelSimulation {
    /// Names and layout of a link; coordinate and dof starts from the solver's model.
    func linkInfo(_ link: Int) throws -> steel_link_info {
        guard links.indices.contains(link) else {
            throw SteelCError.invalid("link \(link) is outside 0..<\(links.count)")
        }
        let record = links[link]
        var info = steel_link_info()
        info.struct_size = UInt32(MemoryLayout<steel_link_info>.size)
        info.name = record.name
        info.joint_name = record.jointName
        info.joint_type = record.desc.joint_type
        info.parent = Int32(record.parent)
        info.articulation = UInt32(record.articulation)
        // Steel joint j of user world 0 is model-wide link j (for batched sims, look up
        // user world 0 in its actual compiled bucket rather than assuming bucket 0 holds world 0).
        if let batched {
            let loc = batched.compiled.plan.bucketOfWorld[0]
            let bm = batched.buckets[loc.bucket].compiled.model
            let jBase = Int(bm.worldJointStart[loc.localWorld])
            let jEnd = Int(bm.worldJointStart[loc.localWorld + 1])
            let qBase = Int(bm.worldCoordStart[loc.localWorld])
            let dBase = Int(bm.worldDofStart[loc.localWorld])
            let j = jBase + link
            guard j < jEnd else {
                throw SteelCError.invalid("link \(link) is outside world 0 joint range 0..<\(jEnd - jBase)")
            }
            info.coord_start = UInt32(Int(bm.jointQStart[j]) - qBase)
            info.coord_count = UInt32(bm.jointQStart[j + 1] - bm.jointQStart[j])
            info.dof_start = UInt32(Int(bm.jointQdStart[j]) - dBase)
            info.dof_count = UInt32(bm.jointQdStart[j + 1] - bm.jointQdStart[j])
        } else {
            info.coord_start = UInt32(model.jointQStart[link])
            info.coord_count = UInt32(model.jointQStart[link + 1] - model.jointQStart[link])
            info.dof_start = UInt32(model.jointQdStart[link])
            info.dof_count = UInt32(model.jointQdStart[link + 1] - model.jointQdStart[link])
        }
        info.shape_count = UInt32(shapeLinks.filter { $0 == link }.count)
        info.driven = (record.desc.target_ke != 0 || record.desc.target_kd != 0
            || record.desc.axes.contains { $0.target_ke != 0 || $0.target_kd != 0 }) ? 1 : 0
        info.limit_lower = record.desc.limit_lower
        info.limit_upper = record.desc.limit_upper
        info.effort_limit = record.desc.effort_limit
        return info
    }
}

/// A snapshot handle: the solver snapshot plus the sim it belongs to.
final class SteelSnapshot {
    enum Storage {
        case resident(SteelResidentSnapshot)
        case cpu(SteelCPUSnapshot)
    }
    let storage: Storage
    var worldCount: Int {
        switch storage {
        case .resident(let snapshot): return snapshot.worlds.count
        case .cpu(let snapshot): return snapshot.worlds.count
        }
    }
    init(_ snapshot: SteelResidentSnapshot) { self.storage = .resident(snapshot) }
    init(_ snapshot: SteelCPUSnapshot) { self.storage = .cpu(snapshot) }
}
