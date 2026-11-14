import SteelCore
import SteelScene
import SteelSceneIO
import SteelViewerRender
import simd

extension VisualScene {
    /// The visuals of a scene folder compiled with `SceneCompiler`.
    ///
    /// Drawn: the folder's visuals (meshes and visual hulls, with their colors), and for every body
    /// without visuals its visible collision shapes (spheres and capsules analytically, everything
    /// else as its convex hull) in the shape colors. A body with neither is drawn as its inertia box.
    /// A plane at z = 0 facing up becomes the renderer's ground plane; other planes are drawn as
    /// thin 20 m tiles. Visuals are moved into the solver's (principal-axis) body frames. Bodies of
    /// Newton worlds other than the first are not described: the renderer instances world 0.
    /// The camera is `info.camera`.
    public init(scene: SteelScene, compiled: CompiledScene) throws {
        let bodiesPerWorld = compiled.sceneBodyOfFPGSBody.count / max(compiled.worldCount, 1)
        let rendering = scene.rendering
        var shapes: [VisualShape] = []
        var showsGround = false

        // Where a shape with frame `xf` in scene body `body` (-1: world) goes; nil outside world 0.
        func place(_ body: Int, _ xf: SceneTransform) -> (VisualShape.Attachment, Transform)? {
            let local = Self.transform(xf)
            guard body >= 0 else { return (.world, local) }
            let fpgs = compiled.fpgsBodyOfSceneBody[body]
            guard fpgs >= 0 else {
                // Static or kinematic: drawn where it starts.
                return (.world, Self.transform(scene.bodies.q[body]) * local)
            }
            guard fpgs < bodiesPerWorld else { return nil }
            let principal = Transform(position: .zero, rotation: compiled.principalRotation[fpgs].inverse)
            return (.body(fpgs), principal * local)
        }

        var bodiesWithVisuals = Set<Int>()
        for (index, visual) in rendering.document.visuals.enumerated() {
            guard let (attachment, transform) = place(visual.body, visual.xf) else { continue }
            let geometry: VisualGeometry
            if let mesh = try rendering.mesh(ofVisual: index) {
                geometry = try Self.mesh(mesh, field: "visuals[\(index)]")
            } else if let hull = try rendering.hull(ofVisual: index) {
                geometry = Self.mesh(hull)
            } else {
                continue
            }
            shapes.append(VisualShape(attachment: attachment, geometry: geometry, transform: transform,
                                      color: Self.color(visual.color)))
            bodiesWithVisuals.insert(visual.body)
        }

        var drawnBodies = bodiesWithVisuals
        for (index, shape) in scene.shapes.enumerated() {
            if shape.isPlane, shape.body < 0, Self.isGroundPlane(shape.xf) {
                showsGround = true
                continue
            }
            let style = rendering.document.shapeStyles.indices.contains(index) ? rendering.document.shapeStyles[index] : nil
            guard !bodiesWithVisuals.contains(shape.body), style?.visible != false else { continue }
            guard let (attachment, transform) = place(shape.body, shape.xf) else { continue }
            let color = style?.color.map(Self.color) ?? Self.palette(index)
            let geometry: VisualGeometry
            var frame = transform
            if shape.isPlane {
                geometry = .box(size: SIMD3(20, 20, 0.02))
                frame = transform * Transform(position: F3(0, 0, -0.01), rotation: Quat(real: 1, imag: .zero))
            } else if let prim = shape.prim, prim.kind == 1 {
                geometry = .sphere(radius: Float(prim.r))
            } else if let prim = shape.prim, prim.kind == 2 {
                geometry = .capsule(length: Float(2 * prim.h), radius: Float(prim.r))
            } else if let hull = scene.hull(ofShape: index) {
                geometry = Self.mesh(hull)
            } else {
                continue
            }
            shapes.append(VisualShape(attachment: attachment, geometry: geometry, transform: frame, color: color))
            drawnBodies.insert(shape.body)
        }

        for fpgs in 0..<bodiesPerWorld where !drawnBodies.contains(compiled.sceneBodyOfFPGSBody[fpgs]) {
            let model = compiled.model
            shapes.append(VisualShape(attachment: .body(fpgs),
                                      geometry: .inertiaBox(mass: model.bodyMass[fpgs], inertia: model.bodyInertia[fpgs]),
                                      transform: Transform(position: model.bodyCom[fpgs], rotation: Quat(real: 1, imag: .zero)),
                                      color: Self.palette(compiled.sceneBodyOfFPGSBody[fpgs])))
        }

        let camera = rendering.document.camera.map {
            VisualCamera(eye: SIMD3<Float>($0.eye.simd), target: SIMD3<Float>($0.target.simd))
        }
        self.init(bodiesPerWorld: bodiesPerWorld, shapes: shapes, camera: camera, showsGround: showsGround)
    }

    static func transform(_ xf: SceneTransform) -> Transform {
        let r = SIMD4<Float>(xf.rotation)
        return Transform(position: SIMD3<Float>(xf.position), rotation: Quat(vector: r).normalized)
    }

    static func color(_ rgb: SceneVec3) -> SIMD3<Float> { SIMD3<Float>(rgb.simd) }

    /// A plane through the origin whose normal is +z: what the renderer's ground plane draws.
    static func isGroundPlane(_ xf: SceneTransform) -> Bool {
        let up = transform(xf).rotation.act(F3(0, 0, 1))
        return abs(xf.position.z) < 1e-6 && up.z > 1 - 1e-5
    }

    /// A visual mesh; creased meshes get flat normals.
    static func mesh(_ mesh: SceneVisualMesh, field: String) throws -> VisualGeometry {
        let count = mesh.positions.count / 3
        guard mesh.positions.count % 3 == 0, mesh.indices.count % 3 == 0 else {
            throw ViewerError.load("\(field): mesh arrays are not whole vertices and triangles")
        }
        if let bad = mesh.indices.first(where: { Int($0) >= count }) {
            throw ViewerError.load("\(field): triangle index \(bad) is out of range for \(count) vertices")
        }
        let vertices = (0..<count).map { SIMD3(mesh.positions[3 * $0], mesh.positions[3 * $0 + 1], mesh.positions[3 * $0 + 2]) }
        let triangles = stride(from: 0, to: mesh.indices.count, by: 3).map {
            SIMD3(mesh.indices[$0], mesh.indices[$0 + 1], mesh.indices[$0 + 2])
        }
        return .mesh(vertices: vertices, triangles: triangles, flat: mesh.crease)
    }

    /// A convex hull as a flat-shaded mesh: each face polygon as a triangle fan.
    static func mesh(_ hull: SceneConvexHull) -> VisualGeometry {
        var triangles: [SIMD3<UInt32>] = []
        for face in 0..<hull.faceCount {
            let corners = Array(hull.face(face))
            for i in stride(from: 1, to: corners.count - 1, by: 1) {
                triangles.append(SIMD3(corners[0], corners[i], corners[i + 1]))
            }
        }
        return .mesh(vertices: hull.vertices, triangles: triangles, flat: true)
    }
}
