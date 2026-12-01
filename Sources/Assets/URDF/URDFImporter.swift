// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene
import Solver

/// Imports a URDF robot into a `SceneDescription`.
///
/// Conventions (ROS REP 103, URDF spec): X forward, Y left, Z up, metres, radians; `rpy` is
/// fixed-axis roll-pitch-yaw (`Rz(yaw) Ry(pitch) Rx(roll)`). A joint's `origin` is the joint frame
/// in the parent link frame and the child link frame coincides with the joint frame
/// (`childFrame` identity); `axis` is in the joint frame. `inertial/origin` places the COM and
/// rotates the inertia tensor's frame, which is rotated into the link frame (`R I R^T`). The
/// description uses the same axes, so nothing is converted.
///
/// Mapped: links (mass, inertia), joints `revolute`, `continuous`, `prismatic`, `fixed`,
/// `floating` (a free joint, root only) and `planar` (a two-linear one-angular D6, which the
/// compiler rejects), `limit` (lower/upper, velocity, effort as the drive bound and actuator
/// range), `dynamics/@damping` and `@friction` (Coulomb joint friction), `mimic` between scalar joints, collision and visual
/// `box`, `sphere`, `cylinder`, `capsule` (a common extension) and `mesh` (OBJ, STL; collision as
/// the convex hull), material colors. URDF has no actuator gains: `Options.drive` gives the movable
/// joints a position drive. Everything else is listed in the report.
public struct URDFImporter {
    public struct Options: Sendable {
        public enum Base: Sendable, Equatable {
            /// The root link welded to the world at `basePose`.
            case fixed
            /// The root link on a free joint at `basePose`.
            case floating
        }
        public var base: Base = .fixed
        public var basePose: ScenePose = .identity
        /// Position drive (stiffness, damping) on every revolute, continuous and prismatic joint,
        /// targeting its initial position, bounded by the joint's `limit/@effort`. Nil: no drives.
        public var drive: (stiffness: Double, damping: Double)? = (stiffness: 400, damping: 40)
        /// Package roots for `package://name/...` mesh paths; unlisted packages are searched for as
        /// a directory named `name` above the URDF file.
        public var packages: [String: URL] = [:]
        /// Largest collision hull kept for a mesh (reduced from inside beyond it).
        public var maxHullVertices = SceneCompiler.defaultMaxHullVertices
        /// Add a ground plane at z = 0.
        public var ground = true
        /// Contact friction of every shape (URDF has none).
        public var friction = 0.8
        /// Collisions between links of the robot; false puts every robot shape in one negative
        /// collision group (they still collide with the ground and other objects). Parent-child
        /// link pairs never collide.
        public var selfCollisions = false
        /// Policy for links that omit `<inertial>`.
        public var missingInertia: MissingInertiaPolicy = .computeFromGeometry()

        public init() {}
    }

    public let options: Options

    public init(options: Options = Options()) { self.options = options }

    /// Imports the URDF file at `url`.
    public func load(_ url: URL) throws -> ImportedAsset {
        let root = try XMLTree.parse(contentsOf: url)
        return try load(root, file: url.lastPathComponent, base: url.deletingLastPathComponent())
    }

    /// Imports URDF text; mesh paths resolve against `base`.
    public func load(xml: Data, file: String = "robot.urdf", base: URL) throws -> ImportedAsset {
        try load(try XMLTree.parse(xml, file: file), file: file, base: base)
    }

    func load(_ root: XMLElement, file: String, base: URL) throws -> ImportedAsset {
        var builder = URDFBuilder(options: options, file: file, base: base)
        return try builder.build(root)
    }
}

struct URDFBuilder {
    let options: URDFImporter.Options
    let file: String
    let base: URL
    let reader: AttributeReader
    var report = AssetImportReport()
    var scene: SceneDescription
    var materials: [String: SIMD3<Double>] = [:]
    var bodyOfLink: [String: Int] = [:]
    var shapesOfBody: [Int: [Int]] = [:]
    /// Collision group of robot shapes.
    var group: Int { options.selfCollisions ? 1 : -2 }

    init(options: URDFImporter.Options, file: String, base: URL) {
        self.options = options
        self.file = file
        self.base = base
        reader = AttributeReader(file: file)
        scene = SceneDescription(name: "robot")
    }

    mutating func build(_ robot: XMLElement) throws -> ImportedAsset {
        guard robot.name == "robot" else {
            throw AssetImportError.structure(
                file: file, element: robot.name, reason: "the root element of a URDF is <robot>")
        }
        scene.name = robot.attribute("name") ?? "robot"
        for m in robot.children("material") {
            if let name = m.attribute("name"), let c = try color(m, path: "robot/\(m.label)") { materials[name] = c }
        }
        for link in robot.children("link") { try addLink(link) }
        let joints = robot.children("joint")
        var childLinks = Set<String>()
        for joint in joints {
            let path = "robot/\(joint.label)"
            let child = try reader.required(joint.child("child")?.attribute("link"), joint, "child/@link", path: path)
            guard childLinks.insert(child).inserted else {
                throw AssetImportError.structure(
                    file: file, element: path, reason: "link \(child) is the child of two joints")
            }
        }
        let roots = robot.children("link").compactMap { $0.attributes["name"] }.filter { !childLinks.contains($0) }
        guard roots.count == 1, let rootLink = roots.first, let rootBody = bodyOfLink[rootLink] else {
            throw AssetImportError.structure(
                file: file, element: "robot",
                reason:
                    "a URDF needs exactly one root link (a link that is no joint's child), found \(roots.count): \(roots.joined(separator: ", "))"
            )
        }
        switch options.base {
        case .fixed:
            scene.joints.append(
                .fixed("world_to_\(rootLink)", parent: nil, child: rootBody, parentFrame: options.basePose))
        case .floating:
            scene.joints.append(.free("world_to_\(rootLink)", child: rootBody, pose: options.basePose))
        }
        for joint in joints { try addJoint(joint) }
        if let m = pendingMimics.first {
            throw AssetImportError.structure(
                file: file, element: "robot/joint[@name='\(scene.joints[m.joint].name)']/mimic",
                reason: "mimicked joint \(m.leader) does not exist")
        }
        // Parent and child links never collide.
        for joint in scene.joints {
            guard let parent = joint.parent else { continue }
            for a in shapesOfBody[parent] ?? [] {
                for b in shapesOfBody[joint.child] ?? [] {
                    scene.excludedShapePairs.append(.init(a, b))
                }
            }
        }
        if options.ground { scene.shapes.append(.ground(friction: options.friction)) }
        for e in robot.children where !["link", "joint", "material"].contains(e.name) {
            report.ignore(
                "robot/\(e.label)", nil,
                "<\(e.name)> has no counterpart (transmissions, Gazebo and plugin tags are not read)")
        }
        scene.hideShapesUnderVisuals()
        return ImportedAsset(scene: scene, report: report)
    }

    // MARK: links

    mutating func addLink(_ link: XMLElement) throws {
        let path = "robot/\(link.label)"
        let name = try reader.required(link.attribute("name"), link, "name", path: path)
        guard bodyOfLink[name] == nil else {
            throw AssetImportError.structure(file: file, element: path, reason: "a second link named \(name)")
        }
        let index = scene.bodies.count
        var collisionShapes: [SceneDescription.Shape] = []
        for (k, c) in link.children("collision").enumerated() {
            let cpath = path + "/collision[\(k)]"
            guard let g = try geometry(c, path: cpath, forCollision: true) else { continue }
            var shape = SceneDescription.Shape(
                name: c.attribute("name") ?? "\(name)/collision\(k)", body: index,
                pose: try pose(c.child("origin"), path: cpath + "/origin"),
                geometry: g.collision, material: .init(friction: options.friction))
            shape.collisionGroup = group
            collisionShapes.append(shape)
        }
        var body: SceneDescription.Body
        if let inertial = link.child("inertial") {
            let ipath = path + "/inertial"
            let origin = try pose(inertial.child("origin"), path: ipath + "/origin")
            let massElement = try reader.required(inertial.child("mass"), inertial, "mass", path: ipath)
            let mass = try reader.required(
                try reader.number(massElement, "value", path: ipath + "/mass"), massElement, "value",
                path: ipath + "/mass")
            guard mass >= 0 else {
                throw AssetImportError.invalidValue(
                    file: file, element: ipath + "/mass", attribute: "value", value: "\(mass)",
                    reason: "must be non-negative")
            }
            let i = try reader.required(inertial.child("inertia"), inertial, "inertia", path: ipath)
            func v(_ key: String) throws -> Double { try reader.number(i, key, path: ipath + "/inertia") ?? 0 }
            let tensor = [
                try v("ixx"), try v("ixy"), try v("ixz"), try v("ixy"), try v("iyy"), try v("iyz"),
                try v("ixz"), try v("iyz"), try v("izz"),
            ]
            body = SceneDescription.Body(
                name: name, mass: mass, inertia: AssetGeometry.rotate(inertia: tensor, by: origin.rotation),
                centerOfMass: origin.position)
        } else {
            let parts = collisionShapes.map { (geometry: $0.geometry, pose: $0.pose, mass: Double?.none, density: Double?.none) }
            let total = try AssetGeometry.resolveMissingInertia(
                parts: parts, policy: options.missingInertia, file: file, path: path, report: &report)
            body = SceneDescription.Body(
                name: name, mass: total.mass, inertia: total.inertia, centerOfMass: total.com)
        }
        scene.bodies.append(body)
        bodyOfLink[name] = index
        for shape in collisionShapes {
            shapesOfBody[index, default: []].append(scene.shapes.count)
            scene.shapes.append(shape)
        }
        for (k, v) in link.children("visual").enumerated() {
            let vpath = path + "/visual[\(k)]"
            guard let g = try geometry(v, path: vpath, forCollision: false) else { continue }
            var rgb = SIMD3<Double>(0.7, 0.7, 0.7)
            if let m = v.child("material") {
                if let c = try color(m, path: vpath + "/material") {
                    rgb = c
                } else if let n = m.attribute("name"), let c = materials[n] {
                    rgb = c
                }
                if m.child("texture") != nil { report.ignore(vpath + "/material", "texture", "textures are not drawn") }
            }
            scene.visuals.append(
                .init(
                    name: v.attribute("name") ?? "\(name)/visual\(k)", body: index,
                    pose: try pose(v.child("origin"), path: vpath + "/origin"), geometry: g.visual, color: rgb))
        }
        for e in link.children where !["inertial", "collision", "visual"].contains(e.name) {
            report.ignore(path + "/\(e.name)", nil, "unknown link element")
        }
    }

    // MARK: joints

    mutating func addJoint(_ joint: XMLElement) throws {
        let path = "robot/\(joint.label)"
        let name = try reader.required(joint.attribute("name"), joint, "name", path: path)
        let type = try reader.required(joint.attribute("type"), joint, "type", path: path)
        let parentLink = try reader.required(
            joint.child("parent")?.attribute("link"), joint, "parent/@link", path: path)
        let childLink = try reader.required(joint.child("child")?.attribute("link"), joint, "child/@link", path: path)
        guard let parent = bodyOfLink[parentLink] else {
            throw AssetImportError.structure(
                file: file, element: path, reason: "parent link \(parentLink) does not exist")
        }
        guard let child = bodyOfLink[childLink] else {
            throw AssetImportError.structure(
                file: file, element: path, reason: "child link \(childLink) does not exist")
        }
        let frame = try pose(joint.child("origin"), path: path + "/origin")
        let axis =
            try joint.child("axis").flatMap { try reader.vector($0, "xyz", path: path + "/axis") } ?? SIMD3(1, 0, 0)
        guard simd_length(axis) > 0 else {
            throw AssetImportError.invalidValue(
                file: file, element: path + "/axis", attribute: "xyz", value: "0 0 0",
                reason: "the axis must be nonzero")
        }
        let kind: SceneDescription.Joint.Kind
        switch type {
        case "revolute", "continuous": kind = .revolute
        case "prismatic": kind = .prismatic
        case "fixed": kind = .fixed
        case "floating": kind = .free
        case "planar": kind = .d6(linear: 2, angular: 1)
        default: throw AssetImportError.unknownJointType(file: file, element: path, type: type)
        }
        // A floating joint below the root is kept; the compiler rejects free joints that are not roots.
        var j = SceneDescription.Joint(name: name, kind: kind, parent: parent, child: child, parentFrame: frame)
        if kind == .revolute || kind == .prismatic {
            var dof = SceneDescription.Dof(axis: simd_normalize(axis))
            var effort: Double?
            if let limit = joint.child("limit") {
                let lpath = path + "/limit"
                if type != "continuous" {
                    dof.lower = try reader.number(limit, "lower", path: lpath) ?? 0
                    dof.upper = try reader.number(limit, "upper", path: lpath) ?? 0
                } else if limit.attributes["lower"] != nil || limit.attributes["upper"] != nil {
                    report.ignore(lpath, "lower/upper", "a continuous joint has no position limits")
                }
                if let v = try reader.number(limit, "velocity", path: lpath), v > 0 { dof.velocityLimit = v }
                if let e = try reader.number(limit, "effort", path: lpath), e > 0 { effort = e }
            } else if type != "continuous" {
                throw AssetImportError.missingAttribute(file: file, element: path, attribute: "limit")
            }
            if let dyn = joint.child("dynamics") {
                dof.passiveDamping = try reader.number(dyn, "damping", path: path + "/dynamics") ?? 0
                dof.friction = try reader.number(dyn, "friction", path: path + "/dynamics") ?? 0
            }
            if let gains = options.drive {
                dof.drive = SceneDescription.Drive(stiffness: gains.stiffness, damping: gains.damping, maxForce: effort)
            }
            j.dofs = [dof]
            scene.actuators.append(
                .init(
                    name: name, joint: scene.joints.count, kind: options.drive == nil ? .force : .position,
                    controlRange: effort.map { -$0...$0 }))
        } else if kind == .d6(linear: 2, angular: 1) {
            let n = simd_normalize(axis)
            let u = simd_normalize(simd_cross(n, abs(n.x) < 0.9 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0)))
            j.dofs = [
                SceneDescription.Dof(axis: u), SceneDescription.Dof(axis: simd_cross(n, u)),
                SceneDescription.Dof(axis: n),
            ]
        }
        if let mimic = joint.child("mimic") {
            let leaderName = try reader.required(mimic.attribute("joint"), mimic, "joint", path: path + "/mimic")
            pendingMimics.append(
                (
                    scene.joints.count, leaderName,
                    try reader.number(mimic, "offset", path: path + "/mimic") ?? 0,
                    try reader.number(mimic, "multiplier", path: path + "/mimic") ?? 1
                ))
        }
        for tag in ["calibration", "safety_controller"] where joint.child(tag) != nil {
            report.ignore(path + "/\(tag)", nil, "no counterpart in the solver")
        }
        scene.joints.append(j)
        resolveMimics()
    }

    var pendingMimics: [(joint: Int, leader: String, offset: Double, scale: Double)] = []

    mutating func resolveMimics() {
        pendingMimics.removeAll { m in
            guard let leader = scene.joint(named: m.leader) else { return false }
            scene.joints[m.joint].mimic = .init(leader: leader, offset: m.offset, scale: m.scale)
            return true
        }
    }

    // MARK: values

    func pose(_ origin: XMLElement?, path: String) throws -> ScenePose {
        guard let origin else { return .identity }
        let xyz = try reader.vector(origin, "xyz", path: path) ?? .zero
        let rpy = try reader.vector(origin, "rpy", path: path) ?? .zero
        return ScenePose(position: xyz, rotation: Rotations.rpy(rpy))
    }

    func color(_ material: XMLElement, path: String) throws -> SIMD3<Double>? {
        guard let c = material.child("color"), let rgba = try reader.numbers(c, "rgba", count: 4, path: path + "/color")
        else { return nil }
        return SIMD3(rgba[0], rgba[1], rgba[2])
    }

    /// The collision and the visual form of a `<geometry>`.
    mutating func geometry(
        _ e: XMLElement, path: String, forCollision: Bool
    )
        throws -> (collision: SceneDescription.Geometry, visual: SceneDescription.Visual.Geometry)?
    {
        guard let g = e.child("geometry"), let shape = g.children.first else {
            throw AssetImportError.missingAttribute(file: file, element: path, attribute: "geometry")
        }
        let gpath = path + "/geometry/\(shape.name)"
        let prim: SceneDescription.Geometry
        switch shape.name {
        case "box":
            let size = try reader.required(try reader.vector(shape, "size", path: gpath), shape, "size", path: gpath)
            prim = .box(halfExtents: size / 2)
        case "sphere":
            prim = .sphere(
                radius: try reader.positive(
                    try reader.required(try reader.number(shape, "radius", path: gpath), shape, "radius", path: gpath),
                    shape, "radius", path: gpath))
        case "cylinder", "capsule":
            let r = try reader.required(try reader.number(shape, "radius", path: gpath), shape, "radius", path: gpath)
            let l = try reader.required(try reader.number(shape, "length", path: gpath), shape, "length", path: gpath)
            prim =
                shape.name == "cylinder"
                ? .cylinder(radius: r, halfLength: l / 2) : .capsule(radius: r, halfLength: l / 2)
        case "mesh":
            let filename = try reader.required(shape.attribute("filename"), shape, "filename", path: gpath)
            let scale = try reader.vector(shape, "scale", path: gpath) ?? SIMD3(1, 1, 1)
            let url = AssetGeometry.resolve(filename, base: base, packages: options.packages)
            let mesh = try AssetGeometry.loadMesh(url, file: file, element: gpath).transformed(scale: scale)
            // A visual mesh is drawn as is; only collision meshes need their hull.
            guard forCollision else { return (.plane, .mesh(mesh)) }
            let hull = try AssetGeometry.collisionHull(
                mesh, maxVertices: options.maxHullVertices, element: gpath,
                report: &report, file: file, path: url.path)
            return (.convexHull(hull), .mesh(mesh))
        default:
            throw AssetImportError.invalidValue(
                file: file, element: path + "/geometry", attribute: "(element)", value: shape.name,
                reason: "geometry is box, sphere, cylinder, capsule or mesh")
        }
        return (prim, .shape(prim))
    }
}
