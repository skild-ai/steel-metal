import SteelCore
import SteelMetal
import SteelViewerRender
import simd

extension VisualScene {
    /// The visuals of a demo scene (`PhysicsScene`) compiled with `SteelSceneCompiler`.
    ///
    /// Every rendered collider is drawn: on a simulated body in its body frame, on a static body in
    /// the world. A body without rendered colliders or meshes is drawn as its own shape. The
    /// demos' ground slab (a large static box whose top is z = 0) is replaced by the renderer's
    /// ground plane. Convex-hull colliders are drawn as their analytic shape (hull vertices are
    /// not triangulated here). The camera comes from `settings.camera*`.
    public init(scene: PhysicsScene, bodyMap: SteelBodyMap) {
        let bodiesPerWorld = bodyMap.sceneBodyOfSteelBody.count
        var shapes: [VisualShape] = []
        var drawn = Set<Int>()
        func attach(_ sceneBody: Int, _ local: Transform) -> (VisualShape.Attachment, Transform)? {
            let body = scene.bodies[sceneBody]
            if let steel = bodyMap.steelBodyOfSceneBody[sceneBody], steel < bodiesPerWorld {
                return (.body(steel), local)
            }
            // A dynamic body the compiler left out (a particle) is not simulated: skip it.
            guard !body.isDynamic else { return nil }
            return (.world, Transform(position: body.position, rotation: body.rotation) * local)
        }
        for collider in scene.colliders where collider.isRendered && scene.bodies.indices.contains(collider.body) {
            let owner = scene.bodies[collider.body]
            guard !Self.isGroundSlab(owner),
                let (attachment, transform) = attach(
                    collider.body, Transform(position: collider.localPosition, rotation: collider.localRotation))
            else { continue }
            shapes.append(
                VisualShape(
                    attachment: attachment, geometry: Self.geometry(collider.shape, size: collider.size),
                    transform: transform, color: collider.renderColor ?? Self.palette(collider.body)))
            drawn.insert(collider.body)
        }
        for mesh in scene.rigidMeshes where scene.bodies.indices.contains(mesh.body) {
            guard
                let (attachment, transform) = attach(
                    mesh.body, Transform(position: mesh.localPosition, rotation: mesh.localRotation))
            else { continue }
            let triangles = mesh.triangles.map { SIMD3(UInt32($0.0), UInt32($0.1), UInt32($0.2)) }
            shapes.append(
                VisualShape(
                    attachment: attachment,
                    geometry: .mesh(vertices: mesh.vertices, triangles: triangles, flat: false),
                    transform: transform, color: mesh.color))
            drawn.insert(mesh.body)
        }
        for (index, body) in scene.bodies.enumerated() where !drawn.contains(index) && !Self.isGroundSlab(body) {
            guard let (attachment, transform) = attach(index, .identity) else { continue }
            shapes.append(
                VisualShape(
                    attachment: attachment, geometry: Self.geometry(body.shape, size: body.size),
                    transform: transform, color: Self.palette(index)))
        }
        self.init(
            bodiesPerWorld: bodiesPerWorld, shapes: shapes, camera: Self.camera(scene.settings),
            showsGround: true)
    }

    static func geometry(_ shape: BodyShape, size: F3) -> VisualGeometry {
        switch shape {
        case .box: return .box(size: size)
        case .sphere: return .sphere(radius: size.x / 2)
        case .capsule: return .capsule(length: size.x, radius: size.y)
        case .cylinder: return geometry(.cylinder(radius: Double(size.x), halfLength: Double(size.y), barrelRadius: Double(size.z)))
        case .cone: return geometry(.cone(radius: Double(size.x), halfLength: Double(size.y)))
        case .ellipsoid: return geometry(.ellipsoid(radii: SIMD3<Double>(size)))
        case .torus: return .torus(majorRadius: size.x, minorRadius: size.y)
        }
    }

    /// The demos' floor: a static box at least 50 m wide whose top face is z = 0.
    static func isGroundSlab(_ body: SceneBody) -> Bool {
        !body.isDynamic && body.shape == .box && body.size.x >= 50 && body.size.y >= 50
            && abs(body.rotation.real) > 1 - 1e-6 && abs(body.position.z + body.size.z / 2) < 1e-4
    }

    static func camera(_ settings: SimSettings) -> VisualCamera? {
        guard settings.cameraDistance > 0 else { return nil }
        func or(_ value: Float, _ fallback: Float) -> Float { value.isNaN ? fallback : value }
        return VisualCamera(
            target: SIMD3(or(settings.cameraTargetX, 0), or(settings.cameraTargetY, 0), settings.cameraTargetZ),
            distance: settings.cameraDistance,
            azimuth: or(settings.cameraAzimuth, VisualCamera.defaultAzimuth),
            elevation: or(settings.cameraElevation, VisualCamera.defaultElevation))
    }

    /// A stable color per body for shapes without an authored one.
    static func palette(_ index: Int) -> SIMD3<Float> {
        let colors: [SIMD3<Float>] = [
            SIMD3(0.80, 0.42, 0.25), SIMD3(0.27, 0.52, 0.78), SIMD3(0.40, 0.68, 0.40), SIMD3(0.85, 0.73, 0.30),
            SIMD3(0.60, 0.45, 0.75), SIMD3(0.30, 0.68, 0.70), SIMD3(0.78, 0.40, 0.52), SIMD3(0.62, 0.62, 0.66),
        ]
        return colors[index % colors.count]
    }
}
