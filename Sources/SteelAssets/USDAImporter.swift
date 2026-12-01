// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelCore
import SteelScene

/// Imports the UsdPhysics subset of a USDA (text) layer into a `SceneDescription`, natively.
///
/// Read (attribute names are UsdPhysics' and UsdGeom's):
/// - stage `metersPerUnit` (UsdGeom fallback 0.01) and `upAxis` (fallback "Y": rotated to +Z),
///   `kilogramsPerUnit`;
/// - transforms: `xformOp:translate`, `xformOp:orient` (quaternions written `(w, x, y, z)`),
///   `xformOp:rotateXYZ`/`rotateX`/`rotateY`/`rotateZ` (degrees), `xformOp:scale` (folded into
///   geometry sizes), `xformOp:transform`, in `xformOpOrder`;
/// - `PhysicsScene`: `physics:gravityDirection`, `physics:gravityMagnitude`;
/// - `PhysicsRigidBodyAPI` (`physics:rigidBodyEnabled`, `physics:kinematicEnabled`,
///   `physics:velocity`, `physics:angularVelocity` in degrees/s), `PhysicsMassAPI`
///   (`physics:mass`, `physics:density`, `physics:centerOfMass`, `physics:diagonalInertia`,
///   `physics:principalAxes`); without mass, mass from the collision shapes at the density
///   (default 1000 kg/m^3);
/// - `PhysicsCollisionAPI` on `Cube` (`size`), `Sphere` (`radius`), `Capsule`, `Cylinder`, `Cone`
///   (`radius`, `height`, `axis`), `Mesh` (`points`, `faceVertexCounts`, `faceVertexIndices`, as
///   its convex hull whatever `physics:approximation` says) and `Plane` (`axis`); static when no
///   rigid-body ancestor; `physics:collisionEnabled`;
/// - `material:binding:physics` to a `PhysicsMaterialAPI` prim: `physics:dynamicFriction`,
///   `physics:restitution`, `newton:contactStiffness`, `newton:contactDamping`;
/// - joints `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint` (`physics:axis`,
///   `physics:lowerLimit`/`upperLimit`, degrees for revolute), `PhysicsSphericalJoint`,
///   `PhysicsFixedJoint`: `physics:body0`/`body1`, `physics:localPos0/1`, `physics:localRot0/1`,
///   `physics:jointEnabled`, `physics:excludeFromArticulation` (a loop closure),
///   `physics:collisionEnabled`; `PhysicsDriveAPI:angular|linear` (`drive:*:physics:stiffness`,
///   `damping`, `targetPosition`, `targetVelocity`, `maxForce`; angular gains per degree are
///   converted to per radian);
/// - geometry without `PhysicsCollisionAPI` is drawn (`primvars:displayColor`).
///
/// Not read (reported): composition arcs (references, payloads, inherits, variants, sublayers),
/// `PhysicsJoint` D6 joints with `PhysicsLimitAPI`, `PhysicsDistanceJoint`, `PhysicsFilteredPairsAPI`,
/// `PhysicsCollisionGroup`, articulation-level settings, time samples, and binary `.usdc`/`.usdz`
/// layers (ModelIO reads their geometry but not the UsdPhysics schema).
public struct USDAImporter {
    public struct Options: Sendable {
        /// Largest collision hull kept for a mesh (reduced from inside beyond it).
        public var maxHullVertices = SceneCompiler.defaultMaxHullVertices
        /// Add a ground plane at z = 0 when the stage has no plane.
        public var groundIfMissing = true
        /// Policy for rigid bodies that omit explicit mass/inertia properties.
        public var missingInertia: MissingInertiaPolicy = .computeFromGeometry()
        public init() {}
    }

    public let options: Options
    public init(options: Options = Options()) { self.options = options }

    public func load(_ url: URL) throws -> ImportedAsset {
        guard url.pathExtension.lowercased() == "usda" else {
            throw AssetImportError.unreadableFile(
                path: url.path,
                reason: "only text USD (.usda) is read; convert binary layers with `usdcat -o file.usda file.usdc`")
        }
        let text: String
        do { text = try String(contentsOf: url, encoding: .utf8) } catch {
            throw AssetImportError.unreadableFile(path: url.path, reason: error.localizedDescription)
        }
        return try load(text: text, file: url.lastPathComponent)
    }

    public func load(text: String, file: String = "stage.usda") throws -> ImportedAsset {
        var parser = try USDAParser(text: text, file: file)
        let layer = try parser.parse()
        var builder = USDABuilder(layer: layer, file: file, options: options)
        return try builder.build()
    }
}

struct USDABuilder {
    let layer: USDALayer
    let file: String
    let options: USDAImporter.Options
    var report = AssetImportReport()
    var scene = SceneDescription(name: "usd")
    /// Metres per stage unit and the up-axis correction applied to every root transform.
    var unit = 0.01
    var kilograms = 1.0
    var up = ScenePose.identity
    var primByPath: [String: USDPrim] = [:]
    var bodyOfPath: [String: Int] = [:]
    /// World pose (rigid part, metres) of every body.
    var bodyPose: [Int: ScenePose] = [:]
    var shapesOfBody: [Int: [Int]] = [:]
    var collisionParts:
        [Int: [(mass: Double?, density: Double?, geometry: SceneDescription.Geometry, pose: ScenePose)]] = [:]

    init(layer: USDALayer, file: String, options: USDAImporter.Options) {
        self.layer = layer
        self.file = file
        self.options = options
    }

    mutating func build() throws -> ImportedAsset {
        if let m = layer.metadata["metersPerUnit"]?.number {
            unit = m
        } else {
            report.convert("stage", "metersPerUnit", "absent: UsdGeom's fallback 0.01 (centimetres) applies")
        }
        if let k = layer.metadata["kilogramsPerUnit"]?.number { kilograms = k }
        let upAxis = layer.metadata["upAxis"]?.string ?? "Y"
        if upAxis == "Y" {
            up = ScenePose(rotation: simd_quatd(angle: .pi / 2, axis: SIMD3(1, 0, 0)))
            report.convert(
                "stage", "upAxis",
                "Y up rotated to Z up (+90 degrees about X)\(layer.metadata["upAxis"] == nil ? "; absent, UsdGeom's fallback Y" : "")"
            )
        }
        for (path, key) in layer.unsupportedMetadata { report.ignore(path, key, "composition arcs are not composed") }
        for root in layer.roots { index(root) }
        for root in layer.roots { try visit(root, world: up, scale: SIMD3(repeating: unit), body: nil) }
        try finishBodies()
        for prim in primByPath.values.sorted(by: { $0.path < $1.path }) where prim.typeName.hasSuffix("Joint") {
            try addJoint(prim)
        }
        // Bodies no joint holds float.
        let held = Set(scene.joints.filter { !$0.isLoopClosure }.map(\.child))
        for b in scene.bodies.indices where !held.contains(b) {
            var joint = SceneDescription.Joint.free(
                "\(scene.bodies[b].name)_free", child: b, pose: bodyPose[b] ?? .identity)
            joint.velocity = initialVelocity[b]
            scene.joints.append(joint)
        }
        if options.groundIfMissing, !scene.shapes.contains(where: { $0.geometry == .plane }) {
            scene.shapes.append(.ground())
            report.convert("stage", nil, "no plane: a ground plane at z = 0 was added")
        }
        for prim in primByPath.values.sorted(by: { $0.path < $1.path }) {
            for key in prim.attributes.keys.sorted() where !prim.consumed.contains(key) && Self.reportable(key) {
                report.ignore(prim.path, key, "attribute not read")
            }
            for schema in prim.apiSchemas where !Self.knownSchemas.contains(where: { schema.hasPrefix($0) }) {
                report.ignore(prim.path, schema, "API schema not read")
            }
        }
        scene.hideShapesUnderVisuals()
        return ImportedAsset(scene: scene, report: report)
    }

    static let knownSchemas = [
        "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI",
        "PhysicsMaterialAPI", "PhysicsDriveAPI", "PhysicsArticulationRootAPI", "MaterialBindingAPI",
    ]

    /// Physics attributes are reported when unread; plain display and authoring metadata is not.
    static func reportable(_ key: String) -> Bool {
        key.hasPrefix("physics:") || key.hasPrefix("drive:") || key.hasPrefix("limit:") || key.hasPrefix("physxJoint:")
    }

    mutating func index(_ prim: USDPrim) {
        primByPath[prim.path] = prim
        for child in prim.children { index(child) }
    }

    var initialVelocity: [Int: [Double]] = [:]

    // MARK: prim tree

    /// The prim's local transform: its rigid part and its scale.
    func localTransform(_ prim: USDPrim) throws -> (pose: ScenePose, scale: SIMD3<Double>) {
        let order = prim.attribute("xformOpOrder")?.items.compactMap(\.string) ?? []
        var pose = ScenePose.identity
        var scale = SIMD3<Double>(1, 1, 1)
        for op in order {
            // `!resetXformStack!` would discard the parent transforms; the importer keeps them.
            if op == "!resetXformStack!" { continue }
            guard let value = prim.attribute(op) else {
                throw AssetImportError.missingAttribute(file: file, element: prim.path, attribute: op)
            }
            let n = value.numbers ?? []
            let name = op.split(separator: ":").dropFirst().first.map(String.init) ?? ""
            switch name {
            case "translate":
                guard n.count == 3 else { throw invalid(prim, op, "a translation has 3 numbers") }
                pose = pose * ScenePose(position: SIMD3(n[0], n[1], n[2]) * scale)
            case "orient":
                guard n.count == 4 else { throw invalid(prim, op, "a quaternion has 4 numbers (w, x, y, z)") }
                pose = pose * ScenePose(rotation: simd_quatd(ix: n[1], iy: n[2], iz: n[3], r: n[0]).normalized)
            case "rotateXYZ", "rotateX", "rotateY", "rotateZ", "rotateZYX":
                let r = n.map { $0 * .pi / 180 }
                let q: simd_quatd
                switch name {
                case "rotateX": q = simd_quatd(angle: r.first ?? 0, axis: SIMD3(1, 0, 0))
                case "rotateY": q = simd_quatd(angle: r.first ?? 0, axis: SIMD3(0, 1, 0))
                case "rotateZ": q = simd_quatd(angle: r.first ?? 0, axis: SIMD3(0, 0, 1))
                default:
                    guard r.count == 3 else { throw invalid(prim, op, "a rotation has 3 angles") }
                    // rotateXYZ: X first, then Y, then Z (fixed axes).
                    q =
                        Rotations.euler(SIMD3(r[0], r[1], r[2]), sequence: name == "rotateXYZ" ? "XYZ" : "ZYX")
                        ?? simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
                }
                pose = pose * ScenePose(rotation: q)
            case "scale":
                guard n.count == 3 else { throw invalid(prim, op, "a scale has 3 numbers") }
                scale *= SIMD3(n[0], n[1], n[2])
            case "transform":
                guard n.count == 16 else { throw invalid(prim, op, "a matrix4d has 16 numbers") }
                // Row-vector convention: rows 0-2 hold the rotated (scaled) axes, row 3 the translation.
                let axes = (0..<3).map { SIMD3(n[4 * $0], n[4 * $0 + 1], n[4 * $0 + 2]) }
                let s = SIMD3(simd_length(axes[0]), simd_length(axes[1]), simd_length(axes[2]))
                let m = simd_double3x3(columns: (axes[0] / s.x, axes[1] / s.y, axes[2] / s.z))
                pose = pose * ScenePose(position: SIMD3(n[12], n[13], n[14]), rotation: simd_quatd(m).normalized)
                scale *= s
            default:
                throw invalid(prim, op, "transform op not read")
            }
        }
        return (pose, scale)
    }

    func invalid(_ prim: USDPrim, _ attribute: String, _ reason: String) -> AssetImportError {
        .invalidValue(
            file: file, element: prim.path, attribute: attribute, value: "\(prim.attributes[attribute] ?? .none)",
            reason: reason)
    }

    /// Walks the tree: rigid bodies, collision shapes and visuals. `world` is the prim's parent's
    /// world pose with positions in metres; `scale` turns local lengths into metres.
    mutating func visit(
        _ prim: USDPrim, world parentWorld: ScenePose, scale parentScale: SIMD3<Double>, body: Int?
    ) throws {
        let local = try localTransform(prim)
        let world = parentWorld * ScenePose(position: local.pose.position * parentScale, rotation: local.pose.rotation)
        let scale = parentScale * local.scale
        var body = body
        if prim.typeName == "PhysicsScene" {
            if let d = prim.attribute("physics:gravityDirection")?.numbers, d.count == 3 {
                let m = prim.attribute("physics:gravityMagnitude")?.number ?? 9.81 / unit
                scene.gravity = up.rotation.act(simd_normalize(SIMD3(d[0], d[1], d[2]))) * m * unit
            }
            return
        }
        if prim.has("PhysicsRigidBodyAPI"), prim.attribute("physics:rigidBodyEnabled")?.number != 0 {
            if body != nil {
                report.convert(prim.path, nil, "a rigid body inside another rigid body is simulated as its own body")
            }
            body = try addBody(prim, pose: world, scale: scale)
        }
        if ["Cube", "Sphere", "Capsule", "Cylinder", "Cone", "Mesh", "Plane"].contains(prim.typeName) {
            try addGeometry(prim, world: world, scale: scale, body: body)
        }
        for child in prim.children { try visit(child, world: world, scale: scale, body: body) }
    }

    mutating func addBody(_ prim: USDPrim, pose: ScenePose, scale: SIMD3<Double>) throws -> Int {
        var body = SceneDescription.Body(name: prim.name, mass: 0, inertia: [Double](repeating: 0, count: 9))
        body.kinematic = prim.attribute("physics:kinematicEnabled")?.number == 1
        if let v = prim.attribute("physics:velocity")?.numbers, v.count == 3,
            let w = prim.attribute("physics:angularVelocity")?.numbers, w.count == 3
        {
            let lin = up.rotation.act(SIMD3(v[0], v[1], v[2]) * unit)
            let ang = up.rotation.act(SIMD3(w[0], w[1], w[2]) * .pi / 180)
            initialVelocity[scene.bodies.count] = [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]
        }
        scene.bodies.append(body)
        let index = scene.bodies.count - 1
        bodyOfPath[prim.path] = index
        bodyPose[index] = pose
        massSpecs[index] = (
            prim.attribute("physics:mass")?.number, prim.attribute("physics:density")?.number,
            prim.attribute("physics:centerOfMass")?.numbers, prim.attribute("physics:diagonalInertia")?.numbers,
            prim.attribute("physics:principalAxes")?.numbers, scale
        )
        return index
    }

    var massSpecs:
        [Int: (
            mass: Double?, density: Double?, com: [Double]?, inertia: [Double]?, axes: [Double]?, scale: SIMD3<Double>
        )] = [:]

    /// Mass properties from `PhysicsMassAPI`, completed from the collision shapes.
    mutating func finishBodies() throws {
        for b in scene.bodies.indices {
            guard let spec = massSpecs[b] else { continue }
            let path = bodyOfPath.first { $0.value == b }?.key ?? scene.bodies[b].name
            let explicitInertia = spec.inertia?.count == 3 && spec.inertia?.contains(where: { $0 > 0 }) == true
            var estimatedOpenMesh = false
            var missingOpenMeshVolume = false
            let parts = (collisionParts[b] ?? []).compactMap {
                part -> (mass: Double, com: SIMD3<Double>, inertia: [Double])? in
                let props: (volume: Double, centroid: SIMD3<Double>, inertia: [Double])?
                if case let .meshSDF(field) = part.geometry, !field.topology.isClosedManifold,
                    !explicitInertia, !scene.bodies[b].kinematic {
                    let hull = try? ConvexHull(points: field.vertices.map { $0 + field.center })
                    props = hull?.massProperties
                    if let props, props.volume > 0 { estimatedOpenMesh = true }
                    else { missingOpenMeshVolume = true }
                } else {
                    props = MassProperties.of(part.geometry)
                }
                guard let props, props.volume > 0 else { return nil }
                let m = part.mass ?? (part.density ?? spec.density ?? 1000) * props.volume
                let s = m / props.volume
                return (
                    m, part.pose.act(props.centroid),
                    AssetGeometry.rotate(inertia: props.inertia.map { $0 * s }, by: part.pose.rotation)
                )
            }
            var total = AssetGeometry.combine(parts)
            if missingOpenMeshVolume {
                // A partial tensor cannot describe a body with a missing collider contribution.
                total = try AssetGeometry.resolveMissingInertia(
                    parts: [], policy: options.missingInertia, file: file, path: path, report: &report)
            } else if estimatedOpenMesh {
                report.convert(path, "physics:diagonalInertia", "estimated mass properties from the open mesh's convex envelope")
            }
            if let mass = spec.mass, mass > 0 {
                let factor = total.mass > 0 ? mass * kilograms / total.mass : 0
                total.inertia = total.inertia.map { $0 * factor }
                total.mass = mass * kilograms
            }
            if let c = spec.com, c.count == 3 { total.com = SIMD3(c[0], c[1], c[2]) * spec.scale }
            if let d = spec.inertia, d.count == 3, d.contains(where: { $0 > 0 }) {
                let axes =
                    spec.axes.map { simd_quatd(ix: $0[1], iy: $0[2], iz: $0[3], r: $0[0]) }
                    ?? simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
                let s = kilograms * unit * unit
                total.inertia = AssetGeometry.rotate(
                    inertia: [d[0] * s, 0, 0, 0, d[1] * s, 0, 0, 0, d[2] * s], by: axes)
            }
            if total.mass <= 0 && !scene.bodies[b].kinematic {
                let resolved = try AssetGeometry.resolveMissingInertia(
                    parts: [], policy: options.missingInertia, file: file, path: path, report: &report)
                total = (resolved.mass, total.com, resolved.inertia)
            }
            scene.bodies[b].mass = total.mass
            scene.bodies[b].inertia = total.inertia
            scene.bodies[b].centerOfMass = total.com
        }
    }

    // MARK: geometry

    mutating func addGeometry(_ prim: USDPrim, world: ScenePose, scale: SIMD3<Double>, body: Int?) throws {
        let axis = prim.attribute("axis")?.string ?? "Z"
        let axisRotation: simd_quatd
        switch axis {
        case "X": axisRotation = simd_quatd(angle: .pi / 2, axis: SIMD3(0, 1, 0))
        case "Y": axisRotation = simd_quatd(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
        default: axisRotation = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
        }
        // Lengths along the shape's own axes after the accumulated scale.
        let s = scale
        func uniform(_ what: String) -> Double {
            if abs(s.x - s.y) > 1e-9 * abs(s.x) || abs(s.x - s.z) > 1e-9 * abs(s.x) {
                report.convert(prim.path, "xformOp:scale", "non-uniform scale on a \(what): the largest factor is used")
            }
            return max(abs(s.x), abs(s.y), abs(s.z))
        }
        var pose = ScenePose(position: world.position, rotation: world.rotation)
        let geometry: SceneDescription.Geometry
        var mesh: TriangleMesh?
        let collisionEnabled = prim.has("PhysicsCollisionAPI") && prim.attribute("physics:collisionEnabled")?.number != 0
        switch prim.typeName {
        case "Cube":
            let size = prim.attribute("size")?.number ?? 2
            geometry = .box(halfExtents: abs(s) * size / 2)
        case "Sphere":
            let radii = abs(s) * (prim.attribute("radius")?.number ?? 1)
            geometry = radii.x == radii.y && radii.x == radii.z ? .sphere(radius: radii.x) : .ellipsoid(radii: radii)
        case "Capsule", "Cylinder", "Cone":
            let k = uniform(prim.typeName.lowercased())
            let r = (prim.attribute("radius")?.number ?? (prim.typeName == "Capsule" ? 0.5 : 1)) * k
            let h = (prim.attribute("height")?.number ?? (prim.typeName == "Capsule" ? 1 : 2)) * k / 2
            pose = ScenePose(position: pose.position, rotation: pose.rotation * axisRotation)
            geometry =
                prim.typeName == "Capsule"
                ? .capsule(radius: r, halfLength: h)
                : prim.typeName == "Cylinder" ? .cylinder(radius: r, halfLength: h) : .cone(radius: r, halfLength: h)
        case "Plane":
            pose = ScenePose(position: pose.position, rotation: pose.rotation * axisRotation)
            geometry = .plane
        default:  // Mesh
            guard let points = prim.attribute("points")?.items.compactMap({ $0.numbers }), !points.isEmpty,
                points.allSatisfy({ $0.count == 3 })
            else {
                throw AssetImportError.missingAttribute(file: file, element: prim.path, attribute: "points")
            }
            let counts = prim.attribute("faceVertexCounts")?.numbers?.map(Int.init) ?? []
            let indices = prim.attribute("faceVertexIndices")?.numbers?.map { UInt32($0) } ?? []
            var triangles: [SIMD3<UInt32>] = []
            var at = 0
            for n in counts {
                guard n >= 3, at + n <= indices.count else {
                    throw invalid(prim, "faceVertexCounts", "faces do not match faceVertexIndices")
                }
                for i in 1..<(n - 1) { triangles.append(SIMD3(indices[at], indices[at + i], indices[at + i + 1])) }
                at += n
            }
            guard triangles.allSatisfy({ Int(max($0.x, $0.y, $0.z)) < points.count }) else {
                throw invalid(prim, "faceVertexIndices", "an index is out of range")
            }
            let reverse = (prim.attribute("orientation")?.string == "leftHanded") != (s.x * s.y * s.z < 0)
            let m = TriangleMesh(
                positions: points.map { SIMD3<Float>(Float($0[0] * s.x), Float($0[1] * s.y), Float($0[2] * s.z)) },
                triangles: reverse ? triangles.map { SIMD3($0.x, $0.z, $0.y) } : triangles)
            mesh = m
            if collisionEnabled, let resolution = prim.attribute("steel:sdfResolution") {
                guard case let .number(sdfResolution) = resolution, (8...256).contains(sdfResolution),
                      sdfResolution.rounded() == sdfResolution else {
                    throw invalid(prim, "steel:sdfResolution", "expected an integer from 8 to 256")
                }
                var padding = 0.01
                if let authored = prim.attribute("steel:sdfPadding") {
                    guard case let .number(value) = authored, value >= 0, Float(value * unit).isFinite else {
                        throw invalid(prim, "steel:sdfPadding", "expected finite nonnegative padding")
                    }
                    padding = value * unit
                }
                let soup = SurfaceMesh(vertices: m.positions,
                    normals: Array(repeating: .zero, count: m.positions.count),
                    triangles: m.triangles.map { (Int($0.x), Int($0.y), Int($0.z)) })
                do {
                    geometry = .meshSDF(try MeshSDF(mesh: soup, resolution: Int(sdfResolution), padding: Float(padding)))
                } catch {
                    throw invalid(prim, "steel:sdfResolution", "could not cook collision mesh: \(error)")
                }
            } else if collisionEnabled {
                geometry = .convexHull(
                    try AssetGeometry.collisionHull(
                        m, maxVertices: options.maxHullVertices, element: prim.path,
                        report: &report, file: file, path: prim.path))
                if let approx = prim.attribute("physics:approximation")?.string, approx != "convexHull" {
                    report.convert(prim.path, "physics:approximation", "\"\(approx)\" collides as the convex hull")
                }
            } else {
                geometry = .plane  // unused: drawn as its mesh
            }
        }
        let local = body.map { (bodyPose[$0] ?? .identity).inverse * pose } ?? pose
        let color = prim.attribute("primvars:displayColor")?.items.first?.numbers.flatMap {
            $0.count == 3 ? SIMD3($0[0], $0[1], $0[2]) : nil
        }
        guard collisionEnabled else {
            let visual: SceneDescription.Visual.Geometry = mesh.map { .mesh($0) } ?? .shape(geometry)
            if geometry != .plane || mesh != nil {
                scene.visuals.append(
                    .init(
                        name: prim.path, body: body, pose: local, geometry: visual, color: color ?? SIMD3(0.7, 0.7, 0.7)
                    ))
            }
            return
        }
        var shape = SceneDescription.Shape(name: prim.path, body: body, pose: local, geometry: geometry)
        shape.color = color
        if let authored = prim.attribute("newton:steel:min_torsional_patch_radius") ?? prim.attribute("physxCollision:minTorsionalPatchRadius") {
            guard let radius = authored.number, radius >= 0, radius <= Double(Float.greatestFiniteMagnitude) else {
                throw invalid(prim, "minTorsionalPatchRadius", "must be finite and non-negative [m]")
            }
            shape.minTorsionalPatchRadius = radius * unit
        }
        if let authored = prim.attribute("newton:steel:adhesion") {
            guard let force = authored.number, force >= 0, force <= Double(Float.greatestFiniteMagnitude) / 2 else {
                throw invalid(prim, "newton:steel:adhesion", "must be finite and non-negative [N]")
            }
            shape.adhesion = force
        }
        if let material = prim.relationship("material:binding:physics")?.first.flatMap({ primByPath[$0] }) {
            if let mu = material.attribute("physics:dynamicFriction")?.number { shape.material.friction = mu }
            if let e = material.attribute("physics:restitution")?.number { shape.material.restitution = e }
            // Newton's compliant-contact coefficients. Force per length and force per speed scale
            // with the stage mass unit only.
            for (attribute, key) in [("newton:contactStiffness", \SceneDescription.Material.contactStiffness),
                                     ("newton:contactDamping", \SceneDescription.Material.contactDamping)] {
                guard let authored = material.attribute(attribute) else { continue }
                guard let value = authored.number, value >= 0, (value * kilograms).isFinite,
                      value * kilograms <= Double(Float.greatestFiniteMagnitude) else {
                    throw invalid(material, attribute, "expected a finite non-negative contact coefficient")
                }
                shape.material[keyPath: key] = value * kilograms
            }
            if material.attribute("physics:staticFriction") != nil {
                report.ignore(
                    material.path, "physics:staticFriction", "one friction coefficient: the dynamic one is used")
            }
        }
        if let mesh {
            shape.visible = false
            scene.visuals.append(
                .init(
                    name: prim.path, body: body, pose: local, geometry: .mesh(mesh),
                    color: color ?? SIMD3(0.7, 0.7, 0.7)))
        }
        if let body {
            shapesOfBody[body, default: []].append(scene.shapes.count)
            collisionParts[body, default: []].append(
                (
                    prim.attribute("physics:mass")?.number, prim.attribute("physics:density")?.number,
                    geometry, local
                ))
        }
        scene.shapes.append(shape)
    }

    // MARK: joints

    mutating func addJoint(_ prim: USDPrim) throws {
        let kind: SceneDescription.Joint.Kind
        switch prim.typeName {
        case "PhysicsRevoluteJoint": kind = .revolute
        case "PhysicsPrismaticJoint": kind = .prismatic
        case "PhysicsSphericalJoint": kind = .ball
        case "PhysicsFixedJoint": kind = .fixed
        default:
            report.ignore(prim.path, nil, "\(prim.typeName) is not read (generic D6 joints, distance joints)")
            return
        }
        if prim.attribute("physics:jointEnabled")?.number == 0 {
            report.ignore(prim.path, nil, "disabled joint")
            return
        }
        func body(_ key: String) throws -> Int? {
            guard let target = prim.relationship(key)?.first else { return nil }
            // A joint may name a prim below the rigid body: its nearest rigid-body ancestor.
            var path = target
            while !path.isEmpty {
                if let b = bodyOfPath[path] { return b }
                path = String(path[..<(path.lastIndex(of: "/") ?? path.startIndex)])
            }
            throw AssetImportError.structure(
                file: file, element: prim.path, reason: "\(key) \(target) is not a rigid body")
        }
        let b0 = try body("physics:body0"), b1 = try body("physics:body1")
        func frame(_ i: Int, _ b: Int?) -> ScenePose {
            let p = prim.attribute("physics:localPos\(i)")?.numbers ?? [0, 0, 0]
            let r = prim.attribute("physics:localRot\(i)")?.numbers ?? [1, 0, 0, 0]
            let scale = b.flatMap { massSpecs[$0]?.scale } ?? SIMD3(repeating: unit)
            let position = p.count == 3 ? SIMD3(p[0], p[1], p[2]) * scale : .zero
            let rotation =
                r.count == 4
                ? simd_quatd(ix: r[1], iy: r[2], iz: r[3], r: r[0]).normalized : simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
            // A world-side frame is in stage coordinates: apply the up-axis correction.
            return b == nil
                ? up * ScenePose(position: position, rotation: rotation)
                : ScenePose(position: position, rotation: rotation)
        }
        // The child is body1; with only body0 named, the roles swap.
        var (parent, child, parentFrame, childFrame) = (b0, b1, frame(0, b0), frame(1, b1))
        if child == nil { (parent, child, parentFrame, childFrame) = (nil, b0, frame(1, nil), frame(0, b0)) }
        guard let child else {
            throw AssetImportError.structure(
                file: file, element: prim.path, reason: "a joint needs physics:body0 or physics:body1")
        }
        let axisName = prim.attribute("physics:axis")?.string ?? "X"
        let axis: SIMD3<Double> = axisName == "Y" ? SIMD3(0, 1, 0) : axisName == "Z" ? SIMD3(0, 0, 1) : SIMD3(1, 0, 0)
        var joint = SceneDescription.Joint(
            name: prim.name, kind: kind, parent: parent, child: child,
            parentFrame: parentFrame, childFrame: childFrame)
        let alreadyHeld = scene.joints.contains { !$0.isLoopClosure && $0.child == child }
        joint.isLoopClosure = prim.attribute("physics:excludeFromArticulation")?.number == 1 || alreadyHeld
        if kind == .revolute || kind == .prismatic {
            let angular = kind == .revolute
            let toSI = angular ? Double.pi / 180 : unit
            var dof = SceneDescription.Dof(axis: axis)
            if let lo = prim.attribute("physics:lowerLimit")?.number, lo.isFinite, abs(lo) < 1e30 {
                dof.lower = lo * toSI
            }
            if let hi = prim.attribute("physics:upperLimit")?.number, hi.isFinite, abs(hi) < 1e30 {
                dof.upper = hi * toSI
            }
            let ns = "drive:\(angular ? "angular" : "linear"):physics:"
            if prim.has("PhysicsDriveAPI") {
                // Gains per degree (angular) or per stage unit (linear) to SI.
                let k = prim.attribute(ns + "stiffness")?.number ?? 0, c = prim.attribute(ns + "damping")?.number ?? 0
                let gain = angular ? 180 / Double.pi : 1 / unit
                var drive = SceneDescription.Drive(
                    stiffness: k * gain, damping: c * gain,
                    targetPosition: (prim.attribute(ns + "targetPosition")?.number ?? 0) * toSI,
                    targetVelocity: (prim.attribute(ns + "targetVelocity")?.number ?? 0) * toSI)
                if let f = prim.attribute(ns + "maxForce")?.number, f.isFinite, f > 0, f < 1e30 { drive.maxForce = f }
                if prim.attribute(ns + "type")?.string == "acceleration" {
                    report.convert(prim.path, ns + "type", "an acceleration drive is applied as a force drive")
                }
                dof.drive = drive
                scene.actuators.append(.init(name: prim.name, joint: scene.joints.count, kind: .position))
            }
            joint.dofs = [dof]
            joint.position = [
                initialCoordinate(
                    kind: kind, parent: parent, child: child, parentFrame: parentFrame,
                    childFrame: childFrame, axis: axis)
            ]
        }
        if prim.attribute("physics:collisionEnabled")?.number != 1 {
            for a in parent.flatMap({ shapesOfBody[$0] }) ?? [] {
                for b in shapesOfBody[child] ?? [] {
                    scene.excludedShapePairs.append(.init(a, b))
                }
            }
        }
        scene.joints.append(joint)
    }

    /// The joint coordinate that reproduces the authored body poses: the angle about (or the
    /// distance along) the axis between the two joint frames.
    func initialCoordinate(
        kind: SceneDescription.Joint.Kind, parent: Int?, child: Int, parentFrame: ScenePose,
        childFrame: ScenePose, axis: SIMD3<Double>
    ) -> Double {
        let wp = parent.map { bodyPose[$0] ?? .identity } ?? .identity
        let wc = bodyPose[child] ?? .identity
        let relative = (wp * parentFrame).inverse * (wc * childFrame)
        if kind == .prismatic { return simd_dot(relative.position, axis) }
        let q = relative.rotation
        return 2 * atan2(simd_dot(q.imag, axis), q.real)
    }
}
