import Foundation
import simd
import SteelScene

extension MJCFBuilder {
    static let geomAttributes: Set<String> = [
        "name", "class", "type", "size", "pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "fromto", "mesh",
        "rgba", "material", "friction", "contype", "conaffinity", "condim", "density", "mass", "group", "margin",
        "gap", "adhesion", "solref", "solimp", "priority", "solmix",
    ]

    struct GeomShape {
        var geometry: SceneDescription.Geometry
        /// Geom frame in the body frame.
        var pose: ScenePose
        /// The mesh to draw, for mesh geoms (in the geom frame).
        var mesh: TriangleMesh?
    }

    func attributes(_ g: XMLElement, childclass: String?, path: String) throws -> MJCFAttributes {
        if let cls = g.attributes["class"], !defaults.has(cls) {
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: "class", value: cls, reason: "no default class \(cls)")
        }
        return MJCFAttributes(values: defaults.resolved(g, childclass: childclass), path: path, file: file)
    }

    /// The geom's geometry and frame; nil for types without a counterpart (reported).
    mutating func geomShape(_ a: MJCFAttributes) throws -> GeomShape? {
        let type = a.string("type") ?? "sphere"
        var pose = ScenePose(position: try a.vector("pos") ?? .zero, rotation: try compiler.orientation(a))
        var length: Double?
        if let ft = try a.numbers("fromto", count: 6) {
            let p0 = SIMD3(ft[0], ft[1], ft[2]), p1 = SIMD3(ft[3], ft[4], ft[5])
            guard simd_length(p1 - p0) > 0 else { throw a.invalid("fromto", "the two points coincide") }
            pose = ScenePose(position: 0.5 * (p0 + p1), rotation: Rotations.zAxis(onto: p1 - p0))
            length = 0.5 * simd_length(p1 - p0)
        }
        func size(_ n: Int) throws -> [Double] {
            guard let s = try a.leading("size", count: n) else {
                throw AssetImportError.missingAttribute(file: file, element: a.path, attribute: "size")
            }
            return s
        }
        switch type {
        case "plane": return GeomShape(geometry: .plane, pose: pose, mesh: nil)
        case "sphere": return GeomShape(geometry: .sphere(radius: try size(1)[0]), pose: pose, mesh: nil)
        case "capsule", "cylinder":
            let r = try size(1)[0]
            let h = try length ?? (try size(2))[1]
            return GeomShape(
                geometry: type == "capsule" ? .capsule(radius: r, halfLength: h) : .cylinder(radius: r, halfLength: h),
                pose: pose, mesh: nil)
        case "box":
            if let length {
                let r = try size(1)[0]
                return GeomShape(geometry: .box(halfExtents: SIMD3(r, r, length)), pose: pose, mesh: nil)
            }
            let s = try size(3)
            return GeomShape(geometry: .box(halfExtents: SIMD3(s[0], s[1], s[2])), pose: pose, mesh: nil)
        case "ellipsoid":
            let s = try size(3)
            report.convert(a.path, "type", "ellipsoid collides as the hull of 62 surface points")
            return GeomShape(
                geometry: .convexHull(try Self.ellipsoidHull(SIMD3(s[0], s[1], s[2]))), pose: pose, mesh: nil)
        case "mesh":
            guard let name = a.string("mesh") else {
                throw AssetImportError.missingAttribute(file: file, element: a.path, attribute: "mesh")
            }
            guard let asset = meshes[name] else {
                throw AssetImportError.structure(
                    file: file, element: a.path, reason: "mesh asset \(name) is not defined in <asset>")
            }
            if a.values["pos"] != nil || a.values["quat"] != nil || a.values["euler"] != nil {
                report.convert(
                    a.path, "pos",
                    "mesh geom frame taken relative to the mesh file's coordinates (MuJoCo would first recentre the mesh on its inertial frame)"
                )
            }
            let mesh: TriangleMesh
            if let cached = meshCache[name] {
                mesh = cached
            } else {
                mesh = try AssetGeometry.loadMesh(asset.url, file: file, element: a.path).transformed(
                    scale: asset.scale)
                meshCache[name] = mesh
            }
            let hull = try AssetGeometry.collisionHull(
                mesh, maxVertices: options.maxHullVertices, element: a.path,
                report: &report, file: file, path: asset.url.path)
            return GeomShape(geometry: .convexHull(hull), pose: pose, mesh: mesh)
        default:
            report.ignore(a.path, "type", "geom type \(type) has no counterpart (height fields, SDFs)")
            return nil
        }
    }

    /// The geom's mass, COM and inertia in the body frame (density 1000 kg/m^3 unless `mass` or
    /// `density` say otherwise; meshes by their convex hull).
    mutating func geomMass(
        _ g: XMLElement, childclass: String?, path: String
    ) throws
        -> (mass: Double, com: SIMD3<Double>, inertia: [Double])?
    {
        let a = try attributes(g, childclass: childclass, path: path)
        guard let shape = try geomShape(a) else { return nil }
        // A closed mesh by its own volume (as MuJoCo), otherwise by the collision hull.
        var props = MassProperties.of(shape.geometry)
        if let mesh = shape.mesh {
            let own = MassProperties.of(vertices: mesh.positions.map(SIMD3<Double>.init), triangles: mesh.triangles)
            if own.volume > 0 {
                props = own
            } else {
                report.convert(a.path, "mesh", "mesh is not closed: inertia from its convex hull")
            }
        }
        guard let props, props.volume > 0 else { return nil }
        let mass = try a.number("mass") ?? (try a.number("density") ?? 1000) * props.volume
        guard mass > 0 else { return nil }
        let scale = mass / props.volume
        return (
            mass, shape.pose.act(props.centroid),
            AssetGeometry.rotate(inertia: props.inertia.map { $0 * scale }, by: shape.pose.rotation)
        )
    }

    /// A geom as a collision shape (and a visual for meshes), or a visual alone when
    /// contype = conaffinity = 0.
    mutating func addGeom(_ g: XMLElement, body: Int?, childclass: String?, path: String) throws {
        let a = try attributes(g, childclass: childclass, path: path)
        for key in a.unknown(Self.geomAttributes) { report.ignore(path, key, "geom attribute not read") }
        for key in ["solref", "solimp", "priority", "solmix"] where a.values[key] != nil {
            report.ignore(path, key, "MuJoCo contact softness/priority has no counterpart")
        }
        guard let shape = try geomShape(a) else { return }
        // The geom's own material wins over an rgba inherited from a default class (MuJoCo).
        var color = SIMD3<Double>(0.5, 0.5, 0.5)
        if g.attributes["rgba"] == nil, let m = a.string("material"), let c = materials[m] {
            color = c
        } else if let rgba = try a.numbers("rgba", count: 4) {
            color = SIMD3(rgba[0], rgba[1], rgba[2])
        } else if let m = a.string("material"), let c = materials[m] {
            color = c
        }
        let contype = try a.number("contype") ?? 1, conaffinity = try a.number("conaffinity") ?? 1
        let name = a.string("name") ?? "geom\(scene.shapes.count)"
        if contype == 0 && conaffinity == 0 {
            let visual: SceneDescription.Visual.Geometry = shape.mesh.map { .mesh($0) } ?? .shape(shape.geometry)
            if shape.geometry != .plane {
                scene.visuals.append(.init(name: name, body: body, pose: shape.pose, geometry: visual, color: color))
            }
            return
        }
        if !(contype == 1 && conaffinity == 1) {
            report.convert(
                path, "contype",
                "contype \(Int(contype)) / conaffinity \(Int(conaffinity)) bitmasks collide as the default (everything)"
            )
        }
        var s = SceneDescription.Shape(name: name, body: body, pose: shape.pose, geometry: shape.geometry)
        if let f = try a.numbers("friction"), let slide = f.first { s.material.friction = slide }
        let condim = try a.number("condim") ?? 3
        if condim > 3, let f = try a.numbers("friction"), f.count >= 2 {
            s.material.torsionalFriction = f[1]
            s.material.rollingFriction = f.count >= 3 && condim > 4 ? f[2] : 0
        } else if condim == 1 {
            report.convert(path, "condim", "frictionless contact (condim 1) collides with friction 0")
            s.material.friction = 0
        }
        if let gap = try a.number("gap") { s.gap = max(gap, 0) }
        else if let margin = try a.number("margin") { s.gap = max(margin, 0) }
        if let force = try a.number("adhesion") {
            guard force >= 0 && force <= Double(Float.greatestFiniteMagnitude) / 2 else {
                throw a.invalid("adhesion", "must be finite and non-negative [N]")
            }
            s.adhesion = force
        }
        s.color = color
        if let mesh = shape.mesh {
            s.visible = false
            scene.visuals.append(.init(name: name, body: body, pose: shape.pose, geometry: .mesh(mesh), color: color))
        }
        if let body { shapesOfBody[body, default: []].append(scene.shapes.count) }
        scene.shapes.append(s)
    }

    /// The hull of 62 points on an ellipsoid (6 latitudes x 10 longitudes and the poles).
    static func ellipsoidHull(_ r: SIMD3<Double>) throws -> ConvexHull {
        var points: [SIMD3<Float>] = [SIMD3(0, 0, Float(r.z)), SIMD3(0, 0, Float(-r.z))]
        for i in 1...6 {
            let theta = Double.pi * Double(i) / 7
            for k in 0..<10 {
                let phi = 2 * Double.pi * Double(k) / 10
                points.append(
                    SIMD3<Float>(SIMD3(r.x * sin(theta) * cos(phi), r.y * sin(theta) * sin(phi), r.z * cos(theta))))
            }
        }
        return try ConvexHullBuilder.hull(of: points)
    }
}
