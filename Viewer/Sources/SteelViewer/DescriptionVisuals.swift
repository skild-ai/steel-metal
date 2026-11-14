import SteelCore
import SteelScene
import SteelViewerRender
import simd

extension VisualScene {
    /// The visuals of a scene description compiled with `SceneCompiler`.
    ///
    /// Drawn: the description's visuals (meshes and shapes, with their colors), and every collision
    /// shape marked visible, in its color. A body with neither is drawn
    /// as its inertia box. A static plane at z = 0 facing up becomes the renderer's ground plane;
    /// other planes are drawn as 2.4 m tiles (larger ones would dominate the camera framing).
    /// Visuals are moved into the solver's (principal-axis) body frames, so the renderer gets
    /// solver poses as is. Bodies of worlds other than the first
    /// are not described: the renderer instances world 0.
    ///
    /// With `collisionOnly`, the visuals are left out and every collision shape is drawn, visible
    /// or not, in its color: what the solver collides.
    public init(description d: SceneDescription, compiled: CompiledScene, collisionOnly: Bool = false) {
        let bodiesPerWorld = compiled.sceneBodyOfSteelBody.count / max(compiled.worldCount, 1)
        var shapes: [VisualShape] = []
        var showsGround = false

        // Where something in the frame `pose` of description body `body` (nil: world) goes.
        func place(_ body: Int?, _ pose: ScenePose) -> (VisualShape.Attachment, Transform)? {
            guard let body else { return (.world, pose.transform) }
            let steel = compiled.steelBodyOfSceneBody[body]
            guard steel >= 0, steel < bodiesPerWorld else { return nil }
            let principal = Transform(position: .zero, rotation: compiled.principalRotation[steel].inverse)
            return (.body(steel), principal * pose.transform)
        }

        var bodiesWithVisuals = Set<Int?>()
        for visual in d.visuals where !collisionOnly {
            guard let (attachment, transform) = place(visual.body, visual.pose) else { continue }
            let geometry: VisualGeometry
            switch visual.geometry {
            case .mesh(let mesh): geometry = .mesh(vertices: mesh.positions, triangles: mesh.triangles, flat: mesh.flatShaded)
            case .shape(let g): geometry = Self.geometry(g)
            }
            shapes.append(VisualShape(attachment: attachment, geometry: geometry, transform: transform,
                                      color: SIMD3<Float>(visual.color)))
            bodiesWithVisuals.insert(visual.body)
        }

        var drawnBodies = bodiesWithVisuals
        for (index, shape) in d.shapes.enumerated() {
            if shape.geometry == .plane, shape.body == nil, Self.isGroundPlane(shape.pose) {
                showsGround = true
                continue
            }
            // Importers decide visibility: a shape marked visible is drawn even when its body has
            // visuals (box_turn's box carries thin label plates as visuals and is itself a visible
            // collision box; skipping it left only the plates, so the box looked see-through).
            guard shape.visible || collisionOnly else { continue }
            guard let (attachment, transform) = place(shape.body, shape.pose) else { continue }
            var frame = transform
            if shape.geometry == .plane {
                frame = transform * Transform(position: F3(0, 0, -0.01), rotation: Quat(real: 1, imag: .zero))
            }
            shapes.append(VisualShape(attachment: attachment, geometry: Self.geometry(shape.geometry), transform: frame,
                                      color: shape.color.map { SIMD3<Float>($0) } ?? Self.palette(index)))
            drawnBodies.insert(shape.body)
        }

        let model = compiled.model
        for steel in 0..<bodiesPerWorld where !drawnBodies.contains(compiled.sceneBodyOfSteelBody[steel]) && model.bodyMass[steel] > 0 {
            shapes.append(VisualShape(attachment: .body(steel),
                                      geometry: .inertiaBox(mass: model.bodyMass[steel], inertia: model.bodyInertia[steel]),
                                      transform: Transform(position: model.bodyCom[steel], rotation: Quat(real: 1, imag: .zero)),
                                      color: Self.palette(compiled.sceneBodyOfSteelBody[steel])))
        }
        let camera = d.camera.map { VisualCamera(eye: SIMD3<Float>($0.eye), target: SIMD3<Float>($0.target)) }
        self.init(bodiesPerWorld: bodiesPerWorld, shapes: shapes, camera: camera, showsGround: showsGround)
    }

    /// The renderer's form of a description geometry: primitives analytically, cylinders and cones
    /// as 32-sided solids, hulls as flat-shaded meshes, planes as 2.4 m tiles.
    static func geometry(_ g: SceneDescription.Geometry) -> VisualGeometry {
        switch g {
        case .sphere(let r): return .sphere(radius: Float(r))
        case let .capsule(r, h): return .capsule(length: Float(2 * h), radius: Float(r))
        case .box(let h): return .box(size: SIMD3<Float>(2 * h))
        case let .cylinder(r, h), let .cone(r, h):
            var points: [SIMD3<Float>] = []
            for k in 0..<32 {
                let a = 2 * Double.pi * Double(k) / 32
                points.append(SIMD3<Float>(Float(r * cos(a)), Float(r * sin(a)), Float(-h)))
                if case .cylinder = g { points.append(SIMD3<Float>(Float(r * cos(a)), Float(r * sin(a)), Float(h))) }
            }
            if case .cone = g { points.append(SIMD3(0, 0, Float(h))) }
            guard let hull = try? ConvexHull(points: points) else { return .sphere(radius: Float(r)) }
            return .mesh(vertices: hull.vertices, triangles: hull.triangles, flat: true)
        case .convexHull(let hull): return .mesh(vertices: hull.vertices, triangles: hull.triangles, flat: true)
        case .plane: return .box(size: SIMD3(2.4, 2.4, 0.02))
        }
    }

    /// A plane through the origin whose normal is +z: what the renderer's ground plane draws.
    static func isGroundPlane(_ pose: ScenePose) -> Bool {
        abs(pose.position.z) < 1e-6 && pose.rotation.act(SIMD3<Double>(0, 0, 1)).z > 1 - 1e-5
    }
}
