// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Darwin
import Foundation
import Scene
import Solver

/// Writes the authored bodies, joints, initial state and geometry to a new Newton scene folder.
/// Meshes are already in local coordinates in SceneDescription and are embedded in scene.bin.
public enum SceneFolderWriter {
    public static func write(_ scene: SceneDescription, to folder: URL, control: JSONValue? = nil) throws {
        try scene.validate()
        guard scene.worldCount == 1, scene.worldGravities.isEmpty,
            scene.bodies.allSatisfy({ $0.world == 0 && $0.passthrough == nil }),
            scene.importedEqualities.isEmpty, scene.solver.solveMode == .serial
        else {
            throw SteelSceneError.invalid(
                "scene",
                "export currently requires a single serial world without source equalities or passthrough bodies"
            )
        }

        let compiled = try SceneCompiler.compile(scene)
        let states = compiled.initialBodyStates()
        let bodies = SceneBodies(
            count: scene.bodies.count, mass: scene.bodies.map(\.mass),
            inertia: scene.bodies.map { .init(rowMajor: $0.inertia) },
            com: scene.bodies.map { vector($0.centerOfMass) },
            q: states.map { .init(position: SIMD3<Double>($0.position), rotation: SIMD4<Double>($0.rotation.vector)) },
            twist: states.map {
                .init(linear: SIMD3<Double>($0.linearVelocity), angular: SIMD3<Double>($0.angularVelocity))
            },
            label: scene.bodies.map(\.name), kinematic: scene.bodies.map(\.kinematic),
            noGravity: scene.bodies.map { !$0.affectedByGravity }, angularDamping: scene.bodies.map(\.angularDamping),
            maxLinearVelocity: scene.bodies.map(\.maxLinearSpeed),
            maxAngularVelocity: scene.bodies.map(\.maxAngularSpeed),
            maxDepenetrationVelocity: scene.bodies.map(\.maxDepenetrationSpeed),
            linearDamping: scene.bodies.map(\.linearDamping))
        var geometry = FolderGeometry()
        let shapes = try scene.shapes.map { try geometry.shape($0) }
        let visuals = try scene.visuals.map { try geometry.visual($0) }
        var joints = try jointArrays(scene, compiled: compiled)
        let mimics = try mimicRows(scene, joints: &joints)
        let authored = scene.solver.options
        var options: [String: JSONValue] = [
            "baumgarte": .number(Double(authored.beta)),
            "relaxation": .number(Double(authored.omega)),
            "contact_speculative_scale": .number(Double(authored.contactSpeculativeScale)),
            "velocity_limit_activation_fraction": .number(Double(authored.velocityLimitActivationFraction)),
            "contact_warmstart": .bool(authored.contactWarmStart),
            "enable_joint_limits": .bool(true), "enable_joint_velocity_limits": .bool(true),
            "enable_joint_friction": .bool(true),
            "articulated_contact_response": .string(
                scene.solver.articulatedContactResponse == .propagation ? "propagation" : "immediate"),
        ]
        if let hertz = authored.contactHertz {
            options["contact_hertz"] = .number(Double(hertz))
            options["contact_damping_ratio"] = .number(Double(authored.contactDampingRatio))
        }
        let drives = scene.joints.flatMap(\.dofs).compactMap(\.drive)
        // A finite force bound chooses a constraint row unless the drive clamps explicit effort only.
        let bounded = drives.filter { $0.maxForce != nil }
        if let first = bounded.first {
            guard bounded.allSatisfy({ $0.clampsExplicitEffort == first.clampsExplicitEffort }),
                first.clampsExplicitEffort || drives.count == bounded.count
            else {
                throw SteelSceneError.invalid("joints", "a folder has one drive mode for all joints")
            }
            let augmentedMode = authored.scaleSaturatedDrives ? "scaled" : "augmented"
            options["drive_mode"] = .string(first.clampsExplicitEffort ? augmentedMode : "rows")
        } else if authored.scaleSaturatedDrives {
            options["drive_mode"] = .string("scaled")
        }
        let portable = SceneSolverOptions(raw: options)
        let fps = 1 / scene.timing.frameDuration
        let baseline = try SceneCompiler.solverSettings(
            portable, iterations: authored.iterations, dt: 1 / fps / Double(scene.timing.substeps)
        ) { throw SceneCompileError.unsupported($0) }
        let document = SceneDocument(
            gravity: vector(scene.gravity), fps: fps, substeps: scene.timing.substeps,
            iterations: scene.solver.options.iterations, bodies: bodies, joints: joints, shapes: shapes,
            filters: scene.excludedShapePairs.map { SceneShapePair($0.a, $0.b) },
            mimics: mimics,
            metalActuators: scene.actuators.isEmpty ? nil : scene.actuators,
            metalSolver: try SceneFolderSolver.overrides(for: authored, relativeTo: baseline.options),
            targets: BinRange(off: 0, n: 0), targetFrames: 0, driven: 0, integralCount: 0, demo: scene.name,
            control: control, solver: portable)
        let camera = scene.camera.map { SceneCamera(eye: vector($0.eye), target: vector($0.target)) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = try encoder.encode(FolderDocument(document: document, visuals: visuals, camera: camera))
        try publish(to: folder) { staging in
            try geometry.data.write(to: staging.appendingPathComponent("scene.bin"))
            try json.write(to: staging.appendingPathComponent("scene.json"))
        }
    }

    static func publish(to folder: URL, populate: (URL) throws -> Void) throws {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: folder.path) else { throw CocoaError(.fileWriteFileExists) }
        let staging = folder.deletingLastPathComponent().appendingPathComponent(".steel-scene-" + UUID().uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        try populate(staging)
        let checked = try SteelScene.load(from: staging)
        for index in checked.rendering.document.visuals.indices {
            // External visual meshes are normally read lazily.
            if case .file? = checked.rendering.document.visuals[index].mesh {
                _ = try checked.rendering.mesh(ofVisual: index)
            }
        }
        guard renamex_np(staging.path, folder.path, UInt32(RENAME_EXCL)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    private static func mimicRows(_ scene: SceneDescription, joints: inout SceneJoints) throws -> [SceneMimic] {
        let followers = Set(scene.mimicConstraints.map(\.follower))
        var ordered: [SceneDescription.MimicConstraint] = []
        // A folder's explicit rows override its joint-owned mimic for that follower. Move the
        // overlapping joint-owned row and every subsequent joint-owned row into the explicit
        // list so native compilation (joint order first, then additional rows) stays unchanged.
        if let first = scene.joints.indices.first(where: { followers.contains($0) && scene.joints[$0].mimic != nil }) {
            for i in first..<scene.joints.count {
                guard let mimic = scene.joints[i].mimic else { continue }
                joints.mimicJoint?[i] = -1
                ordered.append(.init(follower: i, leader: mimic.leader, offset: mimic.offset, scale: mimic.scale))
            }
        }
        ordered.append(contentsOf: scene.mimicConstraints)
        return try ordered.map { row in
            let mimic = row.relationship
            let follower = scene.joints[row.follower].kind, leader = scene.joints[mimic.leader].kind
            guard follower == .revolute || follower == .prismatic, leader == .revolute || leader == .prismatic
            else { throw SteelSceneError.invalid("mimics", "ordered folder rows require revolute or prismatic joints") }
            return .init(
                follower: row.follower, leader: mimic.leader, c0: mimic.offset, c1: mimic.scale, enabled: row.enabled)
        }
    }

    private static func jointArrays(_ scene: SceneDescription, compiled: CompiledScene) throws -> SceneJoints {
        let joints = scene.joints
        var types = [Int](), dimensions = [SceneDofDim]()
        var articulations = Array(repeating: -1, count: joints.count)
        for (steel, index) in compiled.sceneJointOfSteelJoint.enumerated() {
            articulations[index] = joints[index].sourceArticulation ?? Int(compiled.model.jointArticulation[steel])
        }
        var q = [Double](), qd = [Double](), targets = [Double](), restQ = [Double]()
        var hasCables = false
        for joint in joints {
            let type: SceneJointType
            let linear: Int
            switch joint.kind {
            case .fixed: (type, linear) = (.fixed, 0)
            case .revolute: (type, linear) = (.revolute, 0)
            case .prismatic: (type, linear) = (.prismatic, 1)
            case .ball: (type, linear) = (.ball, 0)
            case .free: (type, linear) = (.free, 3)
            case .distance: (type, linear) = (.distance, 3)
            case .d6(let l, _): (type, linear) = (.d6, l)
            case .cable(let l, _):
                (type, linear) = (.cable, l)
                hasCables = true
            }
            types.append(type.rawValue)
            dimensions.append(.init(linear: linear, angular: joint.dofs.count - linear))
            let positions = joint.position ?? joint.kind.neutralCoordinates
            q += positions
            restQ += joint.restPosition ?? joint.kind.neutralCoordinates
            qd += joint.velocity ?? Array(repeating: 0, count: joint.dofs.count)
            var target = positions
            for (k, dof) in joint.dofs.enumerated() {
                if let drive = dof.drive { target[k] = drive.targetPosition }
            }
            targets += target
        }
        let dofs = joints.flatMap(\.dofs)
        return SceneJoints(
            count: joints.count, type: types, parent: joints.map { $0.parent ?? -1 }, child: joints.map(\.child),
            xP: joints.map { transform($0.parentFrame) }, xC: joints.map { transform($0.childFrame) },
            axis: dofs.map { vector($0.axis) }, dofDim: dimensions,
            mimicJoint: joints.map { $0.mimic?.leader ?? -1 },
            mimicCoeffs: joints.map { .init(c0: $0.mimic?.offset ?? 0, c1: $0.mimic?.scale ?? 1) },
            qStart: scene.coordinateStarts, qdStart: scene.dofStarts, articulation: articulations,
            enabled: joints.map(\.loopEnabled),
            q: q, armature: dofs.map(\.armature), ke: dofs.map { $0.drive?.stiffness ?? 0 },
            kd: dofs.map { $0.drive?.damping ?? 0 },
            effort: dofs.map { $0.drive?.maxForce ?? 0 },
            lower: dofs.map { $0.lower.isFinite ? $0.lower : -NewtonSceneConversion.unlimitedPositionBound },
            upper: dofs.map { $0.upper.isFinite ? $0.upper : NewtonSceneConversion.unlimitedPositionBound },
            velLimit: dofs.map { $0.velocityLimit ?? NewtonSceneConversion.unlimitedVelocityBound },
            friction: dofs.map(\.friction),
            frictionLoadCoefficient: dofs.map(\.frictionLoadCoefficient), springStiffness: dofs.map(\.passiveStiffness),
            springRef: dofs.map(\.springReference), passiveDamping: dofs.map(\.passiveDamping),
            targetQ: targets, targetQd: dofs.map { $0.drive?.targetVelocity ?? 0 }, label: joints.map(\.name), qd: qd,
            restQ: hasCables ? restQ : nil,
            dahlEpsMax: hasCables ? joints.map(\.dahlEpsMax) : nil,
            dahlTau: hasCables ? joints.map(\.dahlTau) : nil)
    }

    fileprivate static func vector(_ v: SIMD3<Double>) -> SceneVec3 { SceneVec3(v.x, v.y, v.z) }
    fileprivate static func transform(_ p: ScenePose) -> SceneTransform {
        .init(position: p.position, rotation: p.rotation.vector)
    }
}

private struct FolderDocument: Encodable {
    let document: SceneDocument
    let visuals: [SceneVisual]
    let camera: SceneCamera?
    enum Keys: String, CodingKey { case visuals, info, camera }
    func encode(to encoder: Encoder) throws {
        try document.encode(to: encoder)
        var root = encoder.container(keyedBy: Keys.self)
        try root.encode(visuals, forKey: .visuals)
        if let camera {
            var info = root.nestedContainer(keyedBy: Keys.self, forKey: .info)
            try info.encode(camera, forKey: .camera)
        }
    }
}

private struct FolderGeometry {
    var data = Data()

    mutating func append(_ words: [UInt32]) -> BinRange {
        let range = BinRange(off: data.count, n: words.count)
        words.map(\.littleEndian).withUnsafeBytes { data.append(contentsOf: $0) }
        return range
    }

    mutating func positions(_ vertices: [SIMD3<Float>]) -> BinRange {
        append(vertices.flatMap { [$0.x.bitPattern, $0.y.bitPattern, $0.z.bitPattern] })
    }

    mutating func hull(_ geometry: SceneDescription.Geometry) throws -> SceneHullRef {
        let h: ConvexHull
        switch geometry {
        case .convexHull(let existing): h = existing
        case .box(let half):
            var corners = [SIMD3<Float>]()
            for x: Float in [-1, 1] {
                for y: Float in [-1, 1] {
                    for z: Float in [-1, 1] { corners.append(SIMD3(x, y, z) * SIMD3<Float>(half)) }
                }
            }
            h = try ConvexHull(points: corners)
        case .sphere(let r):
            h = try sampledHull { $0 * Float(r) }
        case .capsule(let r, let half):
            h = try sampledHull { $0 * Float(r) + SIMD3(0, 0, $0.z >= 0 ? Float(half) : -Float(half)) }
        case .cylinder(let r, let half, let barrel):
            h = try sampledHull {
                BodyShape.cylinder.curvedSupport(direction: $0, size: SIMD3(Float(r), Float(half), Float(barrel)))
            }
        default: throw SteelSceneError.invalid("geometry", "export of \(geometry.name) is not implemented")
        }
        return SceneHullRef(
            verts: positions(h.vertices),
            facePlanes: append(
                h.facePlanes.flatMap {
                    [$0.x.bitPattern, $0.y.bitPattern, $0.z.bitPattern, $0.w.bitPattern]
                }), faceStart: append(h.faceStart), faceVerts: append(h.faceVertices), nv: h.vertices.count,
            nf: h.faceCount)
    }

    /// The folder format requires a fallback hull even when it also specifies the analytic collider.
    private func sampledHull(_ support: (SIMD3<Float>) -> SIMD3<Float>) throws -> ConvexHull {
        var points: [SIMD3<Float>] = []
        for latitude in 0...12 {
            let elevation = Float.pi * (Float(latitude) / 12 - 0.5)
            for sector in 0..<24 {
                let angle = 2 * Float.pi * Float(sector) / 24
                points.append(support(SIMD3(cos(elevation) * cos(angle), cos(elevation) * sin(angle), sin(elevation))))
            }
        }
        return try ConvexHull(points: points)
    }

    mutating func shape(_ s: SceneDescription.Shape) throws -> SceneShape {
        var shape = SceneShape(
            label: s.name, object: s.object, color: s.color.map(SceneFolderWriter.vector), visible: s.visible,
            body: s.body ?? -1, xf: SceneFolderWriter.transform(s.pose), type: SceneGeoType.convexMesh.rawValue,
            mu: s.material.friction, gap: s.gap, margin: s.surfaceMargin, adhesion: s.adhesion,
            restitution: s.material.restitution, muTorsional: s.material.torsionalFriction,
            muRolling: s.material.rollingFriction,
            group: s.collisionGroup, world: s.world, condim: s.material.angular.resolvedDimension,
            ke: s.material.contactStiffness, kd: s.material.contactDamping, torsionRadius: s.minTorsionalPatchRadius)
        switch s.geometry {
        case .plane, .rectangularPlane:
            shape.type = SceneGeoType.plane.rawValue
            shape.plane = true
            if case .rectangularPlane(let half) = s.geometry { shape.scale = SceneVec3(half.x, half.y, 0) }
        default:
            shape.hull = try hull(s.geometry)
            switch s.geometry {
            case .box(let half):
                shape.type = SceneGeoType.box.rawValue
                shape.box = SceneFolderWriter.vector(half)
            case .sphere(let r):
                shape.type = SceneGeoType.sphere.rawValue
                shape.prim = ScenePrimitive(kind: 1, r: r, h: 0)
            case .capsule(let r, let half):
                shape.type = SceneGeoType.capsule.rawValue
                shape.prim = ScenePrimitive(kind: 2, r: r, h: half)
            case .cylinder(let r, let half, let barrel):
                shape.type = SceneGeoType.cylinder.rawValue
                shape.scale = SceneVec3(r, half, barrel)
            default: break
            }
        }
        return shape
    }

    mutating func visual(_ v: SceneDescription.Visual) throws -> SceneVisual {
        var visual = SceneVisual(
            label: v.name, object: v.object, body: v.body ?? -1, xf: SceneFolderWriter.transform(v.pose),
            color: SceneFolderWriter.vector(v.color))
        switch v.geometry {
        case .mesh(let mesh):
            let verts = positions(mesh.positions)
            let indices = append(mesh.triangles.flatMap { [$0.x, $0.y, $0.z] })
            visual.mesh = .inline(positions: verts, indices: indices, uvs: nil, texture: nil, crease: mesh.flatShaded)
        case .shape(let geometry): visual.hull = try hull(geometry)
        }
        return visual
    }
}
