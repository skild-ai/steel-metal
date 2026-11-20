// The only file of the C layer that touches the solver. At the module rename
// only these two imports change.
import SteelCore
import SteelMetal
import SteelScene

import CSteel
import Foundation
import Metal
import simd

/// Classify a solver error into a C status code.
func steelClassify(_ error: Error) -> steel_status {
    switch error {
    case ColoredSolverError.capacity:
        return steel_status(STEEL_ERROR_CAPACITY)
    case is ColoredSceneError:
        return steel_status(STEEL_ERROR_UNSUPPORTED)
    case let error as SteelMetalRunError:
        switch error {
        case .rowCapacityExceeded, .torsionCapacityExceeded: return steel_status(STEEL_ERROR_CAPACITY)
        case .nonFiniteState: return steel_status(STEEL_ERROR_NON_FINITE)
        default: return steel_status(STEEL_ERROR_METAL)
        }
    case let error as SteelStepError:
        switch error {
        case .rowCapacityExceeded: return steel_status(STEEL_ERROR_CAPACITY)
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
    case is SteelMetalModelError: return steel_status(STEEL_ERROR_UNSUPPORTED)
    case is SteelConstraintUpdateError, is SteelInputError: return steel_status(STEEL_ERROR_INVALID_ARGUMENT)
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
    var heightfields: [(field: SceneHeightfield, pose: ScenePose, friction: Float, restitution: Float, gap: Float?)] = []
    private(set) var filters: [(Int, Int)] = []
    private var freeArmatures: [Int: [Float]] = [:]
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
                        + "add tori and hulls with steel_model_add_shape")
            }
            own = try Self.shape(
                link: global, type: link.shape_type, size: SIMD3(tuple3(link.shape_size)),
                pose: .identity, friction: link.friction, restitution: link.restitution, adhesion: link.adhesion,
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
        restitution: Float, adhesion: Float, group: UInt32, vertices: [F3], what: String
    ) throws -> SteelShapeRecord {
        guard adhesion.isFinite, adhesion >= 0 else { throw SteelCError.invalid("shape adhesion must be finite and nonnegative") }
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
        case steel_shape_type(STEEL_SHAPE_TORUS):
            try positive(2)
            guard size.y < size.x else {
                throw SteelCError.invalid("\(what): torus minor radius must be below the major radius")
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
            restitution: restitution, adhesion: adhesion, group: group, vertices: vertices)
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
        shapes.append(
            try Self.shape(
                link: link, type: desc.type, size: SIMD3(tuple3(desc.size)),
                pose: transform(desc.pose), friction: desc.friction,
                restitution: desc.restitution, adhesion: desc.adhesion, group: desc.collision_group,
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

    func editColliderMaterial(link: Int, slot: Int, native: (inout SteelShapeRecord) -> Void,
                              ground editGround: () -> Void, importedShape: (inout SceneDescription.Shape) -> Void) throws {
        guard slot >= 0, link >= -1 else { throw SteelCError.invalid("invalid shape link or collider slot") }
        if let imported {
            try imported.edit { scene in
                if link == -1 {
                    let planes = scene.shapes.indices.filter { scene.shapes[$0].body == nil && scene.shapes[$0].geometry == .plane }
                    guard planes.indices.contains(slot) else { throw SteelCError.invalid("unknown static plane") }
                    importedShape(&scene.shapes[planes[slot]])
                } else {
                    guard imported.layout.sceneBodyOfSteelBody.indices.contains(link) else { throw SteelCError.invalid("unknown shape link") }
                    let body = imported.layout.sceneBodyOfSteelBody[link]
                    let indices = scene.shapes.indices.filter { scene.shapes[$0].body == body }
                    guard indices.indices.contains(slot) else { throw SteelCError.invalid("unknown link collider") }
                    importedShape(&scene.shapes[indices[slot]])
                }
            }
        } else if link == -1 {
            guard slot == 0, ground.enabled else { throw SteelCError.invalid("unknown static plane") }
            editGround()
        } else {
            let indices = shapes.indices.filter { shapes[$0].link == link }
            guard indices.indices.contains(slot) else { throw SteelCError.invalid("unknown link collider") }
            native(&shapes[indices[slot]])
        }
    }

    func setShapeGap(_ gap: Float, link: Int, slot: Int) throws {
        guard gap.isFinite && abs(gap) <= .greatestFiniteMagnitude / 4 else { throw SteelCError.invalid("invalid shape gap") }
        try editColliderMaterial(link: link, slot: slot, native: { $0.contactGap = gap },
                                 ground: { groundContactGap = gap }, importedShape: { $0.gap = Double(gap) })
    }

    func setSurfaceMargin(_ margin: Float, link: Int, slot: Int) throws {
        guard margin.isFinite && abs(margin) <= .greatestFiniteMagnitude / 4 else {
            throw SteelCError.invalid("invalid surface margin")
        }
        try editColliderMaterial(link: link, slot: slot, native: { $0.surfaceMargin = margin },
                                 ground: { groundSurfaceMargin = margin }, importedShape: { $0.surfaceMargin = Double(margin) })
    }

    func setTorsionRadius(_ radius: Float, link: Int, slot: Int) throws {
        guard SteelContactTorsion.validRadius(Double(radius)) else { throw SteelCError.invalid(SteelContactTorsion.invalidRadius) }
        try editColliderMaterial(link: link, slot: slot, native: { $0.torsionRadius = radius },
                                  ground: { groundTorsionRadius = radius }, importedShape: { $0.minTorsionalPatchRadius = Double(radius) })
    }

    func setContactDimension(_ dimension: Int, link: Int, slot: Int) throws {
        guard [3, 4, 6].contains(dimension) else { throw SteelCError.invalid("contact dimension must be 3, 4 or 6") }
        try editColliderMaterial(link: link, slot: slot, native: { $0.contactDimension = dimension },
                                 ground: { groundContactDimension = dimension }) { $0.material.contactDimension = dimension }
    }

    func setAngularFriction(_ angular: SIMD2<Float>, link: Int, slot: Int) throws {
        guard angular.x >= 0, angular.y >= 0, angular.x.isFinite, angular.y.isFinite else {
            throw SteelCError.invalid("torsional and rolling friction must be finite and nonnegative")
        }
        try editColliderMaterial(link: link, slot: slot, native: { $0.angularFriction = angular }, ground: { groundAngularFriction = angular }) {
            $0.material.torsionalFriction = Double(angular.x)
            $0.material.rollingFriction = Double(angular.y)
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
        if !heightfields.isEmpty { return "sampled terrain requires the collision pipeline" }
        if let filter = filters.first { return "shape-pair filter (\(filter.0), \(filter.1))" }
        var count = [Int](repeating: 0, count: links.count)
        for (index, shape) in shapes.enumerated() {
            count[shape.link] += 1
            if count[shape.link] > 1 { return "link \(shape.link) has several shapes" }
            if shape.builtIn == nil {
                let kind = ["none", "sphere", "box", "capsule", "torus", "convex hull",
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
                var joint = SteelJoint(
                    type: SteelJointType(rawValue: link.joint_type)!, parent: link.parent, child: Int32(index),
                    parentAnchor: transform(link.parent_anchor), childAnchor: transform(link.child_anchor),
                    axis: F3(tuple3(link.axis)), armature: link.armature,
                    targetKe: link.target_ke, targetKd: link.target_kd,
                    passiveStiffness: link.passive_stiffness, passiveDamping: link.passive_damping,
                    effortLimit: link.effort_limit, limitLower: link.limit_lower,
                    limitUpper: link.limit_upper, velocityLimit: link.velocity_limit,
                    d6Axes: link.axes.map { simd_normalize($0.direction) }, d6LinearDofCount: Int(link.d6_linear))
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
        info.driven = record.desc.target_ke != 0 || record.desc.target_kd != 0 ? 1 : 0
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

    let device: MTLDevice
    let worlds, coordsPerWorld, dofsPerWorld, linksPerWorld: Int
    let dt: Float
    private enum Backend {
        case serial(SteelResidentSolver, contacts: steel_contacts)
        case colored(SteelColoredSimulation)
    }
    private let backend: Backend
    let deterministic: SteelDeterminism
    var warnConstraintOverflow: Bool {
        get {
            switch backend {
            case .serial(let solver, _): return solver.warnConstraintOverflow
            case .colored(let colored): return colored.solver.warnConstraintOverflow
            }
        }
        set {
            switch backend {
            case .serial(let solver, _): solver.warnConstraintOverflow = newValue
            case .colored(let colored): colored.solver.warnConstraintOverflow = newValue
            }
        }
    }
    var importedEqualities: [SceneDescription.ImportedEquality]
    let articulatedResponse: SteelArticulatedContactResponse
    private let observables: SteelObservables

    var colored: SteelColoredSimulation? {
        if case .colored(let solver) = backend { return solver }
        return nil
    }
    var resident: SteelResidentSolver {
        get throws {
            guard case .serial(let serial, _) = backend else { throw Self.unsupportedColored("this operation") }
            return serial
        }
    }

    var contactPipeline: steel_contacts {
        switch backend {
        case .serial(_, let contacts): return contacts
        case .colored: return steel_contacts(STEEL_CONTACTS_COLORED)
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

    init(builder: SteelModelBuilder, desc: steel_sim_desc, useColored: Bool = false, overrides: steel_solver_overrides? = nil, familyLimits: SteelConstraintFamilyLimits? = nil,
         inheritFamilyWarning: Bool = false) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_sim_desc>.size) else {
            throw SteelCError.invalid(
                "steel_sim_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_sim_desc>.size)")
        }
        // An unconverted equality compiles (leniently) disabled.
        importedEqualities = (builder.imported?.description.importedEqualities ?? []).map {
            $0.hasProjection ? $0 : .init(hasProjection: false, enabled: false, world: $0.world)
        }
        guard desc.worlds >= 1 else { throw SteelCError.invalid("worlds must be at least 1") }
        guard desc.dt.isFinite && desc.dt > 0 else {
            throw SteelCError.invalid("dt must be finite and positive (got \(desc.dt))")
        }
        guard desc.iterations >= 1 else { throw SteelCError.invalid("iterations must be at least 1") }
        guard desc.max_rows_per_world >= 1, desc.max_contact_pairs_per_world >= 1 else {
            throw SteelCError.invalid("row and contact pair capacities must be at least 1")
        }
        let mode: SteelSolveMode = useColored ? .colored : .serial
        let (response, requestedOptions) = try desc.solverSettings(scene: builder.imported?.description.solver, mode: mode)
        var familyLimits = familyLimits ?? requestedOptions.constraintFamilies
        if inheritFamilyWarning {
            familyLimits?.warnConstraintOverflow = requestedOptions.constraintFamilies?.warnConstraintOverflow ?? requestedOptions.warnConstraintOverflow
        }
        if familyLimits?.propagation != nil && response != .propagation {
            throw SteelCError.invalid("propagation_constraint_max requires the propagation response")
        }
        articulatedResponse = response
        var options = requestedOptions
        try overrides?.apply(to: &options)
        deterministic = options.deterministic
        options.iterations = Int(desc.iterations)
        options.velocityIterations = Int(desc.velocity_iterations)
        func compileImported(_ imported: SteelImportedModel, worlds: Int, contacts: SceneContactSource) throws -> CompiledScene {
            let compiled = try SteelImportedModel.compile(imported.description, worlds: worlds, contacts: contacts,
                                                         lenient: imported.lenient, options: options, response: response, mode: mode)
            if requestedOptions.enableBilateralPreelimination && !compiled.options.enableBilateralPreelimination {
                let cause = compiled.issues.first { $0.location == "solver.enable_bilateral_preelimination" }
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), cause?.detail ?? "bilateral pre-elimination unavailable")
            }
            if desc.propagation_same_articulation_rows == 1 && !compiled.options.propagationSameArticulationRows {
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "same-articulation rows require propagation")
            }
            return compiled
        }
        observables = options.observables
        let policy: SteelResidentFailurePolicy
        switch desc.failure_policy {
        case steel_failure_policy(STEEL_FAILURE_STRICT): policy = .strict
        case steel_failure_policy(STEEL_FAILURE_ISOLATE): policy = .isolate
        case steel_failure_policy(STEEL_FAILURE_AUTO_RESET): policy = .autoReset
        default: throw SteelCError.invalid("unknown failure policy \(desc.failure_policy)")
        }
        let configuration = SteelSolverConfiguration(articulatedContactResponse: response)
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "no Metal device")
        }
        let worlds = Int(desc.worlds)
        let capacity = SteelCapacity(
            maxRowsPerWorld: Int(desc.max_rows_per_world),
            maxContactPairsPerWorld: Int(desc.max_contact_pairs_per_world), constraintFamilies: familyLimits)
        if useColored {
            guard desc.contacts == STEEL_CONTACTS_AUTO,
                desc.failure_policy == STEEL_FAILURE_STRICT,
                desc.friction_law != STEEL_FRICTION_MATERIAL,
                desc.link_mass_scale == nil, desc.link_friction == nil, desc.drive_gain_scale == nil
            else { throw Self.unsupportedColored("the requested simulation configuration") }
            var defaults = steel_sim_desc()
            steel_sim_desc_init(&defaults)
            guard desc.max_rows_per_world == defaults.max_rows_per_world,
                desc.max_contact_pairs_per_world == defaults.max_contact_pairs_per_world
            else { throw Self.unsupportedColored("serial contact and row capacities") }
            let model: SteelModel
            if let imported = builder.imported {
                let compiled = try compileImported(imported, worlds: 1, contacts: .automatic)
                model = compiled.model
                principalRotation = compiled.principalRotation
                options = compiled.options
            } else {
                model = try builder.makeModel(worlds: 1, builtInShapes: false)
            }
            backend = .colored(
                try SteelColoredSimulation(
                    builder: builder, model: model, options: options, worlds: worlds, dt: desc.dt, device: device,
                    familyLimits: familyLimits, response: response))
            links = builder.links
            shapeLinks = builder.shapeLinks
            names = builder.names
            self.device = device
            self.model = model
            self.worlds = worlds
            coordsPerWorld = model.coordCount
            dofsPerWorld = model.dofCount
            linksPerWorld = model.bodyCount
            dt = desc.dt
            return
        }
        if let imported = builder.imported {
            let contacts: SceneContactSource
            switch desc.contacts {
            case steel_contacts(STEEL_CONTACTS_AUTO): contacts = .automatic
            case steel_contacts(STEEL_CONTACTS_BUILT_IN): contacts = .builtIn
            case steel_contacts(STEEL_CONTACTS_PIPELINE): contacts = .producer
            default: throw SteelCError.invalid("unknown contacts \(desc.contacts)")
            }
            // Loading selects one world of a multi-world folder, so the sim's worlds are replicas.
            guard imported.description.worldCount == 1 else {
                throw SteelCError.invalid("a loaded model must hold one world; load a scene folder with world=k")
            }
            let compiled = try compileImported(imported, worlds: worlds, contacts: contacts)
            var model = compiled.model
            principalRotation = compiled.principalRotation
            let linkFriction = try Self.applyWorldParameters(desc, to: &model)
            options = compiled.options
            if let binding = compiled.contacts {
                model.setContactPatchLinkFriction(linkFriction)
                let pipeline = try SteelCollisionPipeline(
                    binding: binding, model: model, linkFriction: linkFriction, device: device)
                backend = .serial(
                    try SteelResidentSolver(
                        model: model, initialState: SteelState(model: model),
                        producer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                        worldOrigins: binding.worldOrigins, options: options, capacity: capacity,
                        configuration: configuration, failurePolicy: policy),
                    contacts: steel_contacts(STEEL_CONTACTS_PIPELINE))
            } else {
                backend = .serial(
                    try SteelResidentSolver(
                        model: model, initialState: SteelState(model: model), options: options,
                        capacity: capacity, configuration: configuration,
                        failurePolicy: policy, device: device), contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN))
            }
            links = builder.links
            shapeLinks = builder.shapeLinks
            names = builder.names
            self.device = device
            self.model = model
            self.worlds = worlds
            coordsPerWorld = model.coordCount / worlds
            dofsPerWorld = model.dofCount / worlds
            linksPerWorld = model.bodyCount / worlds
            dt = desc.dt
            return
        }
        let obstacle = builder.builtInObstacle
        let usePipeline: Bool
        switch desc.contacts {
        case steel_contacts(STEEL_CONTACTS_AUTO): usePipeline = obstacle != nil
        case steel_contacts(STEEL_CONTACTS_BUILT_IN):
            if let obstacle {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED),
                    "the built-in narrow phase cannot represent this model: \(obstacle); use the collision pipeline")
            }
            usePipeline = false
        case steel_contacts(STEEL_CONTACTS_PIPELINE): usePipeline = true
        default: throw SteelCError.invalid("unknown contacts \(desc.contacts)")
        }
        var model = try builder.makeModel(worlds: worlds, builtInShapes: !usePipeline)
        let linkFriction = try Self.applyWorldParameters(desc, to: &model)
        if usePipeline {
            let pipeline = try SteelCollisionPipeline(
                builder: builder, worlds: worlds, dt: desc.dt, margin: options.contactMargin,
                linkFriction: linkFriction, device: device)
            model.contactBodyOfShape = pipeline.contactBodyOfShape
            model.contactPatchLeaves = pipeline.patchLeaves
            model.setContactPatchLinkFriction(linkFriction)
            let terrainLeaves = pipeline.contactBodyOfShape.count - builder.shapes.count - (builder.ground.enabled ? 1 : 0)
            if terrainLeaves > 0 {
                let start = pipeline.contactBodyOfShape.count - terrainLeaves
                model.contactShapeSources = Array(0..<start)
                model.contactTerrainGrids = Array(repeating: nil, count: start)
                for (index, terrain) in builder.heightfields.enumerated() {
                    let leaves = 2 * (terrain.field.columns - 1) * (terrain.field.rows - 1)
                    model.contactShapeSources.append(contentsOf: repeatElement(start + index, count: leaves))
                    model.contactTerrainGrids.append(contentsOf: repeatElement(terrain.field.contactGrid(frame: terrain.pose.transform) as SteelTerrainContactGrid?, count: leaves))
                }
            }
            if options.speculativeContactGapMax != nil || builder.groundContactGap != nil || builder.shapes.contains(where: { $0.contactGap != nil })
                || builder.heightfields.contains(where: { $0.gap != nil }) {
                let fallback = options.contactMargin / 2
                model.contactShapeGaps = builder.shapes.map { $0.contactGap ?? fallback }
                if builder.ground.enabled { model.contactShapeGaps.append(builder.groundContactGap ?? fallback) }
                for terrain in builder.heightfields {
                    let leaves = 2 * (terrain.field.columns - 1) * (terrain.field.rows - 1)
                    model.contactShapeGaps.append(contentsOf: repeatElement(terrain.gap ?? fallback, count: leaves))
                }
            }
            model.setContactReductionMaterials(pipeline.contactBodyOfShape.indices.map { i in
                guard builder.shapes.indices.contains(i) else { return SteelContactReductionMaterial() }
                let s = builder.shapes[i]
                return SteelContactReductionMaterial(friction: s.friction, restitution: s.restitution,
                    angular: .init(s.angularFriction, dimension: s.contactDimension), adhesion: s.adhesion,
                    torsionRadius: s.torsionRadius, generationGap: Double(s.contactGap ?? options.contactMargin / 2))
            })
            let groundAngular = SteelShapeAngularMaterial(builder.groundAngularFriction, dimension: builder.groundContactDimension)
            for (i, s) in builder.shapes.enumerated() where s.contactDimension != nil {
                model.externalAngularMaterial[i] = .init(s.angularFriction, dimension: s.contactDimension)
            }
            if builder.ground.enabled, builder.groundContactDimension != nil {
                model.externalAngularMaterial[builder.shapes.count] = groundAngular
            }
            if builder.shapes.contains(where: { $0.angularFriction != .zero }) || builder.groundAngularFriction != .zero {
                model.contactShapeAngularFriction = builder.shapes.map { SteelShapeAngularMaterial($0.angularFriction, dimension: $0.contactDimension).effective }
                if builder.ground.enabled { model.contactShapeAngularFriction.append(groundAngular.effective) }
                model.contactShapeAngularFriction.append(contentsOf: repeatElement(.zero, count: terrainLeaves))
            }
            if builder.shapes.contains(where: { $0.torsionRadius != 0 }) || builder.groundTorsionRadius != 0 {
                model.contactShapeTorsionRadius = builder.shapes.map(\.torsionRadius)
                if builder.ground.enabled { model.contactShapeTorsionRadius.append(builder.groundTorsionRadius) }
                model.contactShapeTorsionRadius.append(contentsOf: repeatElement(0, count: terrainLeaves))
            }
            if (builder.ground.enabled && builder.groundAdhesion > 0) || builder.shapes.contains(where: { $0.adhesion != 0 }) {
                model.contactShapeAdhesion = builder.shapes.map { SIMD2($0.adhesion, $0.contactGap ?? options.contactMargin / 2) }
                if builder.ground.enabled { model.contactShapeAdhesion.append(SIMD2(builder.groundAdhesion, builder.groundContactGap ?? options.contactMargin / 2)) }
                model.contactShapeAdhesion.append(contentsOf: repeatElement(.zero, count: terrainLeaves))
            }
            backend = .serial(
                try SteelResidentSolver(
                    model: model, initialState: SteelState(model: model),
                    producer: pipeline.producer, bodyTargets: pipeline.bodyTargets,
                    worldOrigins: Array(repeating: .zero, count: worlds), options: options, capacity: capacity,
                    configuration: configuration, failurePolicy: policy),
                contacts: steel_contacts(STEEL_CONTACTS_PIPELINE))
        } else {
            backend = .serial(
                try SteelResidentSolver(
                    model: model, initialState: SteelState(model: model), options: options,
                    capacity: capacity, configuration: configuration,
                    failurePolicy: policy, device: device), contacts: steel_contacts(STEEL_CONTACTS_BUILT_IN))
        }
        links = builder.links
        shapeLinks = builder.shapes.map(\.link)
        names = builder.names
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
        let buffers: (q: MTLBuffer, qd: MTLBuffer, inputs: MTLBuffer, xyz: MTLBuffer, xyzw: MTLBuffer)
        if let colored {
            buffers = (
                colored.coordinates, colored.velocities, colored.controls, colored.poses.positions,
                colored.poses.rotations
            )
        } else {
            let state = try resident.state
            buffers = (state.coordinates, state.velocities, state.controls, state.bodyPositions, state.bodyRotations)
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
        default: throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }

    func bind(_ id: Int, buffer: MTLBuffer, offset: Int, length: Int) throws {
        guard colored == nil else { throw Self.unsupportedColored("device-bound controls") }
        guard Self.inputIDs.contains(id) else { throw SteelCError.invalid("buffer \(id) is not an input") }
        guard buffer.device.registryID == device.registryID else {
            throw SteelCError.invalid("bound MTLBuffer belongs to a different Metal device")
        }
        let expected = try view(id).shape.reduce(4, *)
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

    func step(_ substeps: Int, wait: Bool = true) throws {
        if let colored {
            guard wait else { throw Self.unsupportedColored("asynchronous stepping") }
            guard (1...ColoredScenePacker.Capacity.substeps).contains(substeps) else {
                throw SteelCError.invalid(
                    "colored stepping requires 1–\(ColoredScenePacker.Capacity.substeps) substeps")
            }
            let before = colored.time
            defer {
                if colored.time > before {
                    time = colored.time
                    substepCount += UInt64(substeps)
                }
            }
            try colored.step(substeps: substeps, dt: dt)
            return
        }
        let bound = bindings
        bindings = [:]
        guard substeps >= 1 else { throw SteelCError.invalid("substeps must be at least 1") }
        let views = try bound.keys.sorted().map { (try view($0), bound[$0]!) }
        var submitted = false
        defer {
            if submitted {
                time += Double(substeps) * Double(dt)
                substepCount += UInt64(substeps)
            }
        }
        try resident.run(
            steps: substeps, dt: dt, afterStepInterval: substeps, waitUntilCompleted: wait,
            beforeStep: { command, _, index in
                guard index == 0, !views.isEmpty else { return }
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
            },
            afterStep: { _, _, _ in submitted = true })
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
        if let colored {
            try colored.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities, dt: dt)
        } else {
            try resident.writeState(target, worlds: selected, coordinates: coordinates, velocities: velocities)
        }
    }

    func setState(q: [Float], qd: [Float]) throws {
        guard q.count == worlds * coordsPerWorld else {
            throw SteelCError.invalid("q has \(q.count) values, expected \(worlds * coordsPerWorld)")
        }
        guard qd.count == worlds * dofsPerWorld else {
            throw SteelCError.invalid("qd has \(qd.count) values, expected \(worlds * dofsPerWorld)")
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
        time = 0
        substepCount = 0
    }

    var constraintCounts: (mimics: Int, closures: Int) {
        let copies = model.worldCount
        return (model.mimicConstraints.count / copies, model.closureBodyA.count / copies)
    }

    func updateMimic(_ index: Int, offset: Float?, scale: Float?, enabled: Bool?, world: Int? = nil) throws {
        let count = constraintCounts.mimics
        guard (0..<count).contains(index) else { throw SteelCError.invalid("mimic row index is out of range") }
        guard world.map({ (0..<worlds).contains($0) }) ?? true else { throw SteelCError.invalid("world index is out of range") }
        switch backend {
        case .serial(let serial, _):
            for world in world.map({ [$0] }) ?? Array(0..<worlds) {
                try serial.updateMimic(world * count + index, offset: offset, scale: scale, enabled: enabled)
            }
        case .colored(let colored):
            try colored.solver.updateMimic(index, offset: offset, scale: scale, enabled: enabled, world: world)
        }
    }

    func updateLoopClosure(_ index: Int, enabled: Bool?, parentAnchor: F3?, childAnchor: F3?,
                           parentAxis: F3?, childAxis: F3?, rotation: Quat?, world: Int? = nil) throws {
        let count = constraintCounts.closures
        guard (0..<count).contains(index) else { throw SteelCError.invalid("loop closure index is out of range") }
        func principalFrame(_ body: Int32) -> Quat {
            guard body >= 0, !principalRotation.isEmpty else { return Quat(ix: 0, iy: 0, iz: 0, r: 1) }
            return principalRotation[Int(body)]
        }
        let parent = principalFrame(model.closureBodyA[index]), child = principalFrame(model.closureBodyB[index])
        let a = parentAnchor.map(parent.inverse.act), b = childAnchor.map(child.inverse.act)
        let axisA = parentAxis.map(parent.inverse.act), axisB = childAxis.map(child.inverse.act)
        let rest = rotation.map { parent.inverse * $0 * child }
        guard world.map({ (0..<worlds).contains($0) }) ?? true else { throw SteelCError.invalid("world index is out of range") }
        switch backend {
        case .serial(let serial, _):
            for world in world.map({ [$0] }) ?? Array(0..<worlds) {
                try serial.updateLoopClosure(world * count + index, enabled: enabled,
                                            parentAnchor: a, childAnchor: b, parentHingeAxis: axisA,
                                            childHingeAxis: axisB, restRotation: rest)
            }
        case .colored(let colored):
            try colored.solver.updateLoopClosure(index, enabled: enabled, parentAnchor: a, childAnchor: b,
                                                parentHingeAxis: axisA, childHingeAxis: axisB, restRotation: rest, world: world)
        }
    }

    func contactMatches() throws -> SteelContactMatchReport {
        switch backend {
        case .serial(let resident, _): return try resident.contactMatchReport()
        case .colored(let colored): return try colored.solver.contactMatchReport()
        }
    }

    func contactForces() throws -> [SteelContactForce] {
        guard observables.contains(.contactForce) else { throw SteelCError.invalid("contact_f was not requested at construction") }
        switch backend {
        case .serial(let serial, _): return try serial.contactForces()
        case .colored(let colored): return colored.contactForces()
        }
    }

    func bodyParentForces() throws -> [SteelSpatialForce] {
        guard observables.contains(.bodyParentForce) else { throw SteelCError.invalid("body_parent_f was not requested at construction") }
        switch backend {
        case .serial(let serial, _): return try serial.bodyParentForces()
        case .colored(let colored): return colored.bodyParentForces()
        }
    }

    func updateShapeGeometry(body: Int, slot: Int, pose: Transform?, source: Int?, sourceSlot: Int, world: Int?,
                             gap: Float? = nil, margin: Float? = nil) throws {
        guard (-1..<linksPerWorld).contains(body), source.map({ (-1..<linksPerWorld).contains($0) }) ?? true,
              world.map({ (0..<worlds).contains($0) }) ?? true else { throw SteelCError.invalid("invalid shape owner or world") }
        try synchronize()
        let local = pose.map { authored in
            guard principalRotation.indices.contains(body) else { return authored }
            let axes = principalRotation[body].inverse
            return Transform(position: axes.act(authored.position), rotation: axes * authored.rotation)
        }
        if let colored {
            try colored.solver.updateShapeGeometry(body: body, slot: slot, pose: local, sourceBody: source, sourceSlot: sourceSlot, world: world, gap: gap, margin: margin)
        } else {
            try resident.updateShapeGeometry(body: body, slot: slot, pose: local, sourceBody: source, sourceSlot: sourceSlot, world: world, gap: gap, margin: margin)
        }
    }

    func updateShapeMaterial(body: Int, slot: Int, world: Int?, update: SteelShapeMaterialUpdate) throws {
        guard body >= -1, body < linksPerWorld, slot >= 0, world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("invalid body, slot or world for contact material")
        }
        if let colored { try colored.solver.updateShapeMaterial(body: body, slot: slot, world: world, update: update) }
        else { try resident.updateShapeMaterial(body: body, slot: slot, world: world, update: update) }
    }

    func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int?) throws {
        guard (0..<dofsPerWorld).contains(dof), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("DOF or world is out of range")
        }
        if let colored { try colored.solver.updateJointDOF(dof, update, world: world) }
        else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.updateJointDOFs(selected.map { $0 * dofsPerWorld + dof }, update)
        }
    }

    func updateStepSettings(_ update: SteelRuntimeSettings) throws {
        try synchronize()
        if let colored { try colored.solver.updateStepSettings(update) }
        else { try resident.updateStepSettings(update) }
    }

    func setBodyPrescribed(_ body: Int, prescribed: Bool, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored { try colored.solver.setBodyPrescribed(body, prescribed: prescribed, world: world) }
        else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.setBodyPrescribed(selected.map { $0 * linksPerWorld + body }, prescribed: prescribed)
        }
    }

    func updateBodyMotion(_ body: Int, _ update: SteelBodyMotionUpdate, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored { try colored.solver.updateBodyMotion(body, update, world: world) }
        else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.updateBodyMotion(selected.map { $0 * linksPerWorld + body }, update)
        }
    }

    func setBodyGravity(_ body: Int, enabled: Bool, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored { try colored.solver.setBodyGravity(body, enabled: enabled, world: world) }
        else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.setBodyGravity(selected.map { $0 * linksPerWorld + body }, enabled: enabled)
        }
    }

    func updateLinkFrames(_ body: Int, _ update: SteelLinkFrameUpdate, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored {
            try colored.solver.updateLinkFrames(body, principalFrames(update, body: body), world: world)
        } else {
            let bodies = (world.map { [$0] } ?? Array(0..<worlds)).map { $0 * linksPerWorld + body }
            // Authored worlds may differ in their principal frames; replicas share one edit.
            let frames = bodies.map { principalFrames(update, body: $0) }
            if frames.allSatisfy({ $0 == frames[0] }) {
                try resident.updateLinkFrames(bodies, frames[0])
            } else {
                for (b, frame) in zip(bodies, frames) { try resident.updateLinkFrames([b], frame) }
            }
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
                                    child: update.child.map { frame(child, $0) }, com: update.com.map(child.act))
    }

    func setBodyInertia(_ body: Int, mass: Float, inertia: SIMD3<Float>, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        if let colored {
            try colored.solver.setBodyInertia(body, mass: mass, inertia: inertia, world: world)
        } else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.setBodyInertia(selected.map { $0 * linksPerWorld + body }, mass: mass, inertia: inertia)
        }
    }

    func setBodyInertia(_ body: Int, mass: Float, tensor: simd_float3x3, world: Int?) throws {
        guard (0..<linksPerWorld).contains(body), world.map({ (0..<worlds).contains($0) }) ?? true else {
            throw SteelCError.invalid("body or world is out of range")
        }
        do { _ = try SteelBodyInertiaTensor(mass: mass, tensor: tensor) }
        catch { throw SteelCError.invalid("mass and body-frame tensor must be finite, symmetric and positive definite") }
        // Imported links keep their original description frame as the public basis.
        // Independent replicas are assembled from that same authored model.
        let basis = principalRotation.isEmpty ? matrix_identity_float3x3 : simd_float3x3(principalRotation[body])
        let compiled = basis.transpose * tensor * basis
        if let colored {
            try colored.solver.setBodyInertia(body, mass: mass, tensor: compiled, world: world)
        } else {
            let selected = world.map { [$0] } ?? Array(0..<worlds)
            try resident.setBodyInertia(selected.map { $0 * linksPerWorld + body }, mass: mass, tensor: compiled)
        }
    }

    private var currentGravity: [SIMD3<Float>] = []

    func setWorldGravity(_ vectors: [SIMD3<Float>], world: Int? = nil) throws {
        var field = vectors
        if let world {
            guard (0..<worlds).contains(world), vectors.count == 1 else { throw SteelCError.invalid("invalid gravity world") }
            field = currentGravity.count == worlds ? currentGravity : Array(repeating: currentGravity.first ?? model.gravity, count: worlds)
            field[world] = vectors[0]
        }
        if let colored { try colored.solver.setWorldGravity(field) }
        else { try resident.setWorldGravity(field) }
        currentGravity = field
    }

    func bodyAwake() throws -> [Bool] {
        switch backend {
        case .serial(let serial, _): return try serial.bodyAwake()
        case .colored(let colored): return colored.bodyAwake
        }
    }

    func synchronize() throws {
        switch backend {
        case .serial(let serial, _): try serial.synchronize()
        case .colored(let colored): colored.solver.waitUntilIdle()
        }
    }

    func reset(mask: [Bool], historyOnly: Bool, allWorlds: Bool = false) throws {
        if let colored {
            try colored.reset(mask: mask, dt: dt, historyOnly: historyOnly, allWorlds: allWorlds)
        } else if historyOnly {
            try resident.resetHistory(worldMask: mask)
        } else {
            try resident.reset(worldMask: mask)
        }
        if let colored, !historyOnly { colored.solver.resetConstraintFlags(mask: mask) }
    }

    func worldStatus() throws -> [UInt8] {
        if let colored { return colored.status }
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
        // Steel joint j of world 0 is model-wide link j.
        info.coord_start = UInt32(model.jointQStart[link])
        info.coord_count = UInt32(model.jointQStart[link + 1] - model.jointQStart[link])
        info.dof_start = UInt32(model.jointQdStart[link])
        info.dof_count = UInt32(model.jointQdStart[link + 1] - model.jointQdStart[link])
        info.shape_count = UInt32(shapeLinks.filter { $0 == link }.count)
        info.driven = record.desc.target_ke != 0 || record.desc.target_kd != 0 ? 1 : 0
        info.limit_lower = record.desc.limit_lower
        info.limit_upper = record.desc.limit_upper
        info.effort_limit = record.desc.effort_limit
        return info
    }
}

/// A snapshot handle: the solver snapshot plus the sim it belongs to.
final class SteelSnapshot {
    let snapshot: SteelResidentSnapshot
    init(_ snapshot: SteelResidentSnapshot) { self.snapshot = snapshot }
}
