// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene
import Utils

/// One MJCF import: sections, the body tree, geoms, actuators, equalities, exclusions.
struct MJCFBuilder {
    let options: MJCFImporter.Options
    let file: String
    let base: URL
    let root: XMLElement
    var report = AssetImportReport()
    var scene = SceneDescription(name: "mjcf")
    var compiler: MJCFCompiler
    var defaults = MJCFDefaults(root: nil, file: "", report: &dummyReport)
    /// Mesh assets: name -> (file URL, scale).
    var meshes: [String: (url: URL, scale: SIMD3<Double>)] = [:]
    var meshCache: [String: TriangleMesh] = [:]
    var materials: [String: SIMD3<Double>] = [:]
    /// Description body of each named MJCF body, its world pose at the reference configuration,
    /// its parent body, and its shapes.
    var bodyOfName: [String: Int] = [:]
    var worldPose: [Int: ScenePose] = [:]
    var parentOf: [Int: Int] = [:]
    var shapesOfBody: [Int: [Int]] = [:]
    var equalitySites: [String: (body: Int?, pose: ScenePose)] = [:]
    var referencedSites = Set<String>()
    var jointOfName: [String: Int] = [:]
    /// Authored MJCF `ref` (metres for slides, radians for hinges) by joint index,
    /// used to shift position actuator `ctrlrange` into Steel's reference-relative coordinates.
    var jointReference: [Int: Double] = [:]
    var firstTopLevel = true

    init(options: MJCFImporter.Options, file: String, base: URL, root: XMLElement) {
        self.options = options
        self.file = file
        self.base = base
        self.root = root
        compiler = MJCFCompiler(meshDirectory: base)
    }

    mutating func build() throws -> ImportedAsset {
        scene.name = root.attributes["model"] ?? "mjcf"
        try readCompiler()
        try readOption()
        defaults = MJCFDefaults(root: MJCFIncludes.merged(root, "default"), file: file, report: &report)
        try readAssets()
        guard let world = MJCFIncludes.merged(root, "worldbody") else {
            throw AssetImportError.structure(file: file, element: "mujoco", reason: "no <worldbody>")
        }
        if let equalities = MJCFIncludes.merged(root, "equality") {
            for e in equalities.children where e.name == "connect" || e.name == "weld" {
                let a = try attributes(e, childclass: nil, path: "equality/\(e.label)")
                referencedSites.formUnion([a.string("site1"), a.string("site2")].compactMap { $0 })
            }
        }
        // A static body holding the world's own geoms is not needed: they are static shapes.
        for child in world.children {
            switch child.name {
            case "body":
                try addBody(
                    child, parent: nil, parentPose: .identity, childclass: world.attributes["childclass"],
                    path: "worldbody/\(child.label)")
            case "site":
                try readEqualitySite(child, body: nil, childclass: world.attributes["childclass"], path: "worldbody/\(child.label)")
            case "geom": try addGeom(child, body: nil, childclass: nil, path: "worldbody/\(child.label)")
            default:
                report.ignore("worldbody/\(child.label)", nil, "<\(child.name)> has no counterpart in the simulation")
            }
        }
        try readActuators()
        try readEqualities()
        try readContact()
        // Parent and child bodies never collide (MuJoCo's default parent filter).
        for (child, parent) in parentOf {
            for a in shapesOfBody[parent] ?? [] {
                for b in shapesOfBody[child] ?? [] {
                    scene.excludedShapePairs.append(.init(a, b))
                }
            }
        }
        if options.groundIfMissing, !scene.shapes.contains(where: { $0.geometry == .plane }) {
            scene.shapes.append(.ground())
            report.convert("worldbody", nil, "no plane in the model: a ground plane at z = 0 was added")
        }
        let known: Set<String> = [
            "compiler", "option", "default", "asset", "worldbody", "actuator", "equality", "contact",
        ]
        for e in root.children where !known.contains(e.name) {
            report.ignore(
                "mujoco/\(e.name)", nil,
                "<\(e.name)> is not read (sensors, tendons, keyframes, visual and size settings have no counterpart)")
        }
        scene.hideShapesUnderVisuals()
        return ImportedAsset(scene: scene, report: report)
    }

    // MARK: sections

    mutating func readCompiler() throws {
        for c in root.children("compiler") {
            let a = MJCFAttributes(values: c.attributes, path: "compiler", file: file)
            if let angle = a.string("angle") {
                guard angle == "degree" || angle == "radian" else {
                    throw a.invalid("angle", "expected degree or radian")
                }
                compiler.degrees = angle == "degree"
            }
            if let seq = a.string("eulerseq") { compiler.eulerSequence = seq }
            if let dir = a.string("meshdir") ?? a.string("assetdir") {
                compiler.meshDirectory = base.appendingPathComponent(dir)
            }
            if let auto = try a.bool("autolimits") { compiler.autoLimits = auto }
            if a.string("inertiafromgeom") != nil { compiler.inertiaFromGeoms = try a.bool("inertiafromgeom") }
            if let boundMass = try a.number("boundmass") {
                guard boundMass >= 0 else { throw a.invalid("boundmass", "must be non-negative") }
                compiler.boundMass = boundMass
            }
            if let boundInertia = try a.number("boundinertia") {
                guard boundInertia >= 0 else { throw a.invalid("boundinertia", "must be non-negative") }
                compiler.boundInertia = boundInertia
            }
            if a.string("coordinate") == "global" {
                throw AssetImportError.invalidValue(
                    file: file, element: "compiler", attribute: "coordinate", value: "global",
                    reason: "global coordinates were removed from MuJoCo and are not read")
            }
            let known: Set<String> = [
                "angle", "eulerseq", "meshdir", "assetdir", "autolimits", "inertiafromgeom", "boundmass",
                "boundinertia", "coordinate", "texturedir",
            ]
            for key in a.unknown(known) { report.ignore("compiler", key, "compiler setting not read") }
        }
    }

    mutating func readOption() throws {
        for o in root.children("option") {
            let a = MJCFAttributes(values: o.attributes, path: "option", file: file)
            if let g = try a.vector("gravity") { scene.gravity = g }
            if let dt = try a.number("timestep") {
                guard dt > 0 else { throw a.invalid("timestep", "must be positive") }
                let substeps = max(1, Int((scene.timing.frameDuration / dt).rounded()))
                scene.timing.substeps = substeps
                report.convert(
                    "option", "timestep",
                    "solver step \(dt) s as \(substeps) substeps of a 1/60 s frame (step \(scene.timing.stepDuration) s)"
                )
            }
            for key in a.unknown(["gravity", "timestep"]) {
                report.ignore("option", key, "MuJoCo solver option without a counterpart")
            }
            for child in o.children { report.ignore("option/\(child.name)", nil, "not read") }
        }
    }

    mutating func readAssets() throws {
        guard let assets = MJCFIncludes.merged(root, "asset") else { return }
        for e in assets.children {
            let path = "asset/\(e.label)"
            let a = MJCFAttributes(values: defaults.resolved(e, childclass: nil), path: path, file: file)
            switch e.name {
            case "mesh":
                guard let f = a.string("file") else {
                    throw AssetImportError.missingAttribute(file: file, element: path, attribute: "file")
                }
                let name = a.string("name") ?? URL(fileURLWithPath: f).deletingPathExtension().lastPathComponent
                meshes[name] = (
                    compiler.meshDirectory.appendingPathComponent(f), try a.vector("scale") ?? SIMD3(1, 1, 1)
                )
                for key in a.unknown(["name", "file", "scale", "class"]) {
                    report.ignore(path, key, "mesh attribute not read")
                }
            case "material":
                if let name = a.string("name"), let rgba = try a.numbers("rgba", count: 4) {
                    materials[name] = SIMD3(rgba[0], rgba[1], rgba[2])
                }
                for key in a.unknown(["name", "rgba", "class"]) {
                    report.ignore(path, key, "material attribute not drawn")
                }
            default:
                report.ignore(path, nil, "<\(e.name)> assets are not read (textures, height fields, skins)")
            }
        }
    }

    // MARK: body tree

    /// With geometry inertia disabled, return whether this subtree supplies inertia to its parent.
    @discardableResult
    mutating func addBody(
        _ e: XMLElement, parent: Int?, parentPose: ScenePose, childclass: String?, path: String
    ) throws -> Bool {
        let a = MJCFAttributes(values: e.attributes, path: path, file: file)
        let childclass = a.string("childclass") ?? childclass
        if let cls = a.string("childclass"), !defaults.has(cls) {
            throw a.invalid("childclass", "no default class \(cls)")
        }
        let local = ScenePose(position: try a.vector("pos") ?? .zero, rotation: try compiler.orientation(a))
        let pose = parentPose * local
        let name = a.string("name") ?? "body\(scene.bodies.count)"
        for key in a.unknown([
            "name", "pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "childclass", "mocap", "gravcomp",
        ]) {
            report.ignore(path, key, "body attribute not read")
        }
        if a.string("mocap") == "true" {
            report.ignore(path, "mocap", "mocap bodies are not supported; simulated as an ordinary body")
        }

        // Keep shapes even when the compiler excludes them from mass properties.
        var parts: [(mass: Double, com: SIMD3<Double>, inertia: [Double])] = []
        var pendingGeoms: [(XMLElement, String)] = []
        for g in e.children("geom") {
            let gpath = path + "/\(g.label)"
            pendingGeoms.append((g, gpath))
            if compiler.inertiaFromGeoms != false,
                let part = try geomMass(g, childclass: childclass, path: gpath)
            {
                parts.append(part)
            }
        }
        var body = try bodyMass(e, name: name, geoms: parts, path: path)
        if let gravcomp = try a.number("gravcomp"), gravcomp != 0 {
            // MuJoCo pushes the body up at its centre of mass with gravcomp times its weight:
            // gravity scaled by 1 - gravcomp. A scale below zero (buoyancy) has no counterpart.
            if gravcomp <= 1 {
                body.gravityScale = 1 - gravcomp
            } else {
                report.ignore(path, "gravcomp", "gravity compensation above 1 (a net upward force) is not applied")
            }
        }
        let joints = e.children.filter { $0.name == "joint" || $0.name == "freejoint" }
        let (index, welded) = try addJoints(
            joints, body: body, parent: parent, local: local, pose: pose, childclass: childclass, path: path)
        bodyOfName[name] = index
        worldPose[index] = pose
        if let parent { parentOf[index] = parent }
        for (g, gpath) in pendingGeoms { try addGeom(g, body: index, childclass: childclass, path: gpath) }
        var hasWeldedInertia = false
        for child in e.children {
            switch child.name {
            case "body":
                let contributes = try addBody(
                    child, parent: index, parentPose: pose, childclass: childclass, path: path + "/\(child.label)")
                if contributes { hasWeldedInertia = true }
            case "site":
                try readEqualitySite(child, body: index, childclass: childclass, path: path + "/\(child.label)")
            case "geom", "joint", "freejoint", "inertial": continue
            default:
                report.ignore(path + "/\(child.label)", nil, "<\(child.name)> has no counterpart in the simulation")
            }
        }

        guard compiler.inertiaFromGeoms == false else { return false }
        let minValue = 1e-15  // MuJoCo mjMINVAL
        let hasInertia = body.mass >= minValue && PrincipalAxes(rowMajor: body.inertia).moments.min() >= minValue
        if !welded && !hasInertia && !hasWeldedInertia {
            throw AssetImportError.structure(
                file: file, element: path,
                reason:
                    "inertiafromgeom=false requires positive mass and principal moments on this body or a welded descendant"
            )
        }
        return welded && (hasInertia || hasWeldedInertia)
    }

    mutating func readEqualitySite(_ element: XMLElement, body: Int?, childclass: String?, path: String) throws {
        let a = try attributes(element, childclass: childclass, path: path)
        guard let name = a.string("name"), referencedSites.contains(name) else {
            report.ignore(path, nil, "site has no equality constraint")
            return
        }
        var position = try a.vector("pos") ?? .zero
        let rotation = try compiler.orientation(a)
        if let ends = try a.numbers("fromto", count: 6) {
            position = (SIMD3(ends[0], ends[1], ends[2]) + SIMD3(ends[3], ends[4], ends[5])) * 0.5
        }
        equalitySites[name] = (body, ScenePose(position: position, rotation: rotation))
    }

    /// The body's mass properties: `<inertial>`, or the sum of its geoms' (MuJoCo's
    /// `inertiafromgeom`).
    mutating func bodyMass(
        _ e: XMLElement, name: String,
        geoms: [(mass: Double, com: SIMD3<Double>, inertia: [Double])], path: String
    ) throws -> SceneDescription.Body {
        let rawBody = try rawBodyMass(e, name: name, geoms: geoms, path: path)
        return applyMassBounds(rawBody)
    }

    private func applyMassBounds(_ body: SceneDescription.Body) -> SceneDescription.Body {
        guard compiler.boundMass > 0 || compiler.boundInertia > 0 else { return body }
        let mass = max(body.mass, compiler.boundMass)
        var inertia = body.inertia
        if compiler.boundInertia > 0 {
            let axes = PrincipalAxes(rowMajor: inertia)
            let clamped = simd_max(axes.moments, SIMD3(repeating: compiler.boundInertia))
            if clamped != axes.moments {
                let r = axes.rotation
                let scaled = simd_double3x3(columns: (r.columns.0 * clamped.x, r.columns.1 * clamped.y, r.columns.2 * clamped.z))
                let rebuilt = scaled * r.transpose
                inertia = [
                    rebuilt[0][0], rebuilt[1][0], rebuilt[2][0],
                    rebuilt[0][1], rebuilt[1][1], rebuilt[2][1],
                    rebuilt[0][2], rebuilt[1][2], rebuilt[2][2],
                ]
            }
        }
        return SceneDescription.Body(name: body.name, mass: mass, inertia: inertia, centerOfMass: body.centerOfMass)
    }

    private mutating func rawBodyMass(
        _ e: XMLElement, name: String,
        geoms: [(mass: Double, com: SIMD3<Double>, inertia: [Double])], path: String
    ) throws -> SceneDescription.Body {
        if let inertial = e.child("inertial"), compiler.inertiaFromGeoms != true {
            let ipath = path + "/inertial"
            let a = MJCFAttributes(values: inertial.attributes, path: ipath, file: file)
            guard let mass = try a.number("mass") else {
                throw AssetImportError.missingAttribute(file: file, element: ipath, attribute: "mass")
            }
            let frame = ScenePose(position: try a.vector("pos") ?? .zero, rotation: try compiler.orientation(a))
            var tensor: [Double]
            if let d = try a.vector("diaginertia") {
                tensor = [d.x, 0, 0, 0, d.y, 0, 0, 0, d.z]
            } else if let f = try a.numbers("fullinertia", count: 6) {
                tensor = [f[0], f[3], f[4], f[3], f[1], f[5], f[4], f[5], f[2]]
            } else {
                throw AssetImportError.missingAttribute(file: file, element: ipath, attribute: "diaginertia")
            }
            tensor = AssetGeometry.rotate(inertia: tensor, by: frame.rotation)
            return SceneDescription.Body(name: name, mass: mass, inertia: tensor, centerOfMass: frame.position)
        }
        if compiler.inertiaFromGeoms != true, case .error = options.missingInertia {
            throw AssetImportError.structure(
                file: file, element: path,
                reason: "missing <inertial> (required by missingInertia = .error)")
        }
        if compiler.inertiaFromGeoms == false {
            return SceneDescription.Body(name: name, mass: 0, principalInertia: .zero)
        }
        let total = AssetGeometry.combine(geoms)
        if total.mass <= 0 {
            if case .computeOrPlaceholder(_, let placeholderMass) = options.missingInertia {
                let inertia = [Double](repeating: 0, count: 9).enumerated().map { $0.offset % 4 == 0 ? 1e-3 * placeholderMass : 0 }
                report.convert(
                    path, nil,
                    "placeholder: no <inertial> and no massive geoms; assigned \(placeholderMass) kg and diagonal inertia \(1e-3 * placeholderMass)")
                return SceneDescription.Body(name: name, mass: placeholderMass, inertia: inertia, centerOfMass: .zero)
            }
            report.convert(
                path, nil, "no <inertial> and no massive geoms: left massless (a moving body needs mass from its children)")
        }
        return SceneDescription.Body(name: name, mass: total.mass, inertia: total.inertia, centerOfMass: total.com)
    }

    /// Joints of one body. None: welded to the parent; one: that joint; several: a chain through
    /// massless frames, the last moving the body. Returns the body's index and whether it is welded.
    mutating func addJoints(
        _ joints: [XMLElement], body: SceneDescription.Body, parent: Int?, local: ScenePose,
        pose: ScenePose, childclass: String?, path: String
    ) throws -> (index: Int, welded: Bool) {
        let isTopLevel = parent == nil
        let firstTop = isTopLevel && firstTopLevel
        if isTopLevel { firstTopLevel = false }
        var specs = try joints.map { try jointSpec($0, childclass: childclass, path: path + "/\($0.label)") }
        let hasFree = specs.contains { $0.kind == .free }
        if firstTop && options.base == .fixed && hasFree {
            specs.removeAll { $0.kind == .free }
            report.convert(path, "freejoint", "welded to the world (base option fixed)")
        } else if firstTop && options.base == .floating && !hasFree && specs.isEmpty {
            specs = [JointSpec(name: "\(body.name)_free", kind: .free, position: .zero, dofs: nil)]
            report.convert(path, nil, "free joint added (base option floating)")
        }
        if hasFree && specs.count > 1 {
            throw AssetImportError.structure(
                file: file, element: path, reason: "a free joint must be the body's only joint")
        }
        if specs.isEmpty {
            let index = append(body)
            scene.joints.append(.fixed("\(body.name)_weld", parent: parent, child: index, parentFrame: local))
            return (index, true)
        }
        if let spec = specs.first, spec.kind == .free {
            let index = append(body)
            var joint = SceneDescription.Joint.free(spec.name, child: index, pose: pose)
            joint.parent = parent  // a nested free joint: the compiler rejects it
            jointOfName[spec.name] = scene.joints.count
            if spec.reference != 0 { jointReference[scene.joints.count] = spec.reference }
            scene.joints.append(joint)
            return (index, false)
        }
        if specs.count > 1 {
            report.convert(
                path, nil, "\(specs.count) joints in one body: a chain through \(specs.count - 1) massless frames")
        }
        var parentBody = parent
        var parentFrameBase = local
        var index = -1
        for (k, spec) in specs.enumerated() {
            let last = k == specs.count - 1
            index =
                last
                ? append(body)
                : append(SceneDescription.Body(name: "\(body.name)_frame\(k)", mass: 0, principalInertia: .zero))
            let at = ScenePose(position: spec.position)
            var joint = SceneDescription.Joint(
                name: spec.name, kind: spec.kind, parent: parentBody, child: index,
                parentFrame: parentFrameBase * at, childFrame: at)
            if let dofs = spec.dofs { joint.dofs = dofs }
            jointOfName[spec.name] = scene.joints.count
            if spec.reference != 0 { jointReference[scene.joints.count] = spec.reference }
            scene.joints.append(joint)
            parentBody = index
            parentFrameBase = .identity
        }
        return (index, false)
    }

    mutating func append(_ body: SceneDescription.Body) -> Int {
        scene.bodies.append(body)
        return scene.bodies.count - 1
    }

    struct JointSpec {
        var name: String
        var kind: SceneDescription.Joint.Kind
        var position: SIMD3<Double>
        var dofs: [SceneDescription.Dof]?
        var reference: Double = 0
    }

    mutating func jointSpec(_ e: XMLElement, childclass: String?, path: String) throws -> JointSpec {
        let a = MJCFAttributes(values: defaults.resolved(e, childclass: childclass), path: path, file: file)
        let name = a.string("name") ?? "joint\(scene.joints.count)"
        if e.name == "freejoint" {
            return JointSpec(name: name, kind: .free, position: .zero, dofs: nil)
        }
        let type = a.string("type") ?? "hinge"
        let known: Set<String> = [
            "name", "type", "pos", "axis", "range", "limited", "damping", "armature", "stiffness",
            "springref", "ref", "class", "frictionloss",
        ]
        for key in a.unknown(known) { report.ignore(path, key, "joint attribute not read") }
        let frictionLoss = try a.number("frictionloss") ?? 0
        let position = try a.vector("pos") ?? .zero
        let range = try a.numbers("range", count: 2)
        let limited = try a.bool("limited") ?? (compiler.autoLimits ? range != nil : false)
        switch type {
        case "hinge", "slide":
            let axis = try a.vector("axis") ?? SIMD3(0, 0, 1)
            guard simd_length(axis) > 0 else { throw a.invalid("axis", "the axis must be nonzero") }
            var dof = SceneDescription.Dof(axis: simd_normalize(axis))
            let hinge = type == "hinge"
            func value(_ v: Double) -> Double { hinge ? compiler.angle(v) : v }
            // The authored body frames already represent qpos = ref. Steel measures joint
            // displacement from those frames, including limits and the passive spring rest point.
            let reference = value(try a.number("ref") ?? 0)
            if limited, let r = range {
                dof.lower = value(r[0]) - reference
                dof.upper = value(r[1]) - reference
            }
            dof.passiveDamping = try a.number("damping") ?? 0
            dof.armature = try a.number("armature") ?? 0
            dof.friction = frictionLoss
            dof.passiveStiffness = try a.number("stiffness") ?? 0
            dof.springReference = value(try a.number("springref") ?? 0) - reference
            return JointSpec(
                name: name, kind: hinge ? .revolute : .prismatic, position: position, dofs: [dof],
                reference: reference)
        case "ball":
            if limited { report.ignore(path, "range", "a ball joint's cone limit is not in the solver") }
            let damping = try a.number("damping") ?? 0, armature = try a.number("armature") ?? 0
            let stiffness = try a.number("stiffness") ?? 0
            let dofs = SceneDescription.Joint.defaultDofs(.ball).map { d -> SceneDescription.Dof in
                var d = d
                d.passiveDamping = damping
                d.armature = armature
                d.passiveStiffness = stiffness
                d.friction = frictionLoss
                return d
            }
            return JointSpec(name: name, kind: .ball, position: position, dofs: dofs)
        case "free":
            return JointSpec(name: name, kind: .free, position: .zero, dofs: nil)
        default:
            throw AssetImportError.unknownJointType(file: file, element: path, type: type)
        }
    }
}

/// Placeholder report for the defaults initializer before the real one runs.
private var dummyReport = AssetImportReport()
