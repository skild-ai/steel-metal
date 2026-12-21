// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import Solver
import SteelViewerRender
import simd

extension VisualScene {
    /// The visuals of a scene description compiled with `SceneCompiler`.
    ///
    /// Drawn: the description's visuals (meshes and shapes, with their colors), and every collision
    /// shape marked visible, in its color. A body with neither is drawn
    /// as its inertia box. The first static plane facing straight up becomes the renderer's
    /// checkered ground at its height (as the WebGPU viewer draws every plane as a 1000 m checker
    /// floor); other planes are drawn as 2.4 m tiles (larger ones would dominate the camera
    /// framing). Visuals named in `textures` carry those images.
    /// Visuals are moved into the solver's (principal-axis) body frames, so the renderer gets
    /// solver poses as is. Bodies of worlds other than the first
    /// are not described: the renderer instances world 0.
    ///
    /// With `collisionOnly`, the visuals are left out and every collision shape is drawn, visible
    /// or not, in its color: what the solver collides.
    public init(
        description d: SceneDescription, compiled: CompiledScene, collisionOnly: Bool = false,
        textures: [String: VisualTexture] = [:]
    ) {
        let bodiesPerWorld = compiled.sceneBodyOfSteelBody.count / max(compiled.worldCount, 1)
        let model = compiled.model
        self.init(
            description: d, bodiesPerWorld: bodiesPerWorld, collisionOnly: collisionOnly, textures: textures,
            frame: { body in
                let steel = compiled.steelBodyOfSceneBody[body]
                guard steel >= 0, steel < bodiesPerWorld else { return nil }
                return (steel, Transform(position: .zero, rotation: compiled.principalRotation[steel].inverse))
            },
            undrawn: { drawn in
                (0..<bodiesPerWorld).filter {
                    let sceneBody = compiled.sceneBodyOfSteelBody[$0]
                    let isVisible = d.bodies.indices.contains(sceneBody) ? d.bodies[sceneBody].visible : true
                    return !drawn.contains(sceneBody) && model.bodyMass[$0] > 0 && isVisible
                }.map { steel in
                    VisualShape(
                        attachment: .body(steel),
                        geometry: .inertiaBox(mass: model.bodyMass[steel], inertia: model.bodyInertia[steel]),
                        transform: Transform(position: model.bodyCom[steel], rotation: Quat(real: 1, imag: .zero)),
                        color: Self.palette(compiled.sceneBodyOfSteelBody[steel]))
                }
            })
    }

    /// The visuals of a scene description whose bodies are drawn as they are described: body `b`
    /// of the description is pose `b`, in the description's own body frame. This is what the
    /// colored step publishes, since it runs the described bodies directly.
    public init(description d: SceneDescription, collisionOnly: Bool = false, textures: [String: VisualTexture] = [:]) {
        self.init(
            description: d, bodiesPerWorld: d.bodies.count, collisionOnly: collisionOnly, textures: textures,
            frame: { ($0, .identity) },
            undrawn: { drawn in
                d.bodies.indices.filter { !drawn.contains($0) && d.bodies[$0].mass > 0 && d.bodies[$0].visible }.map { body in
                    let inertia = d.bodies[body].inertia
                    return VisualShape(
                        attachment: .body(body),
                        geometry: .inertiaBox(
                            mass: Float(d.bodies[body].mass),
                            inertia: SIMD3(Float(inertia[0]), Float(inertia[4]), Float(inertia[8]))),
                        transform: Transform(
                            position: SIMD3<Float>(d.bodies[body].centerOfMass), rotation: Quat(real: 1, imag: .zero)),
                        color: Self.palette(body))
                }
            })
    }

    /// - Parameters:
    ///   - textures: images by visual name.
    ///   - frame: for a description body, the pose index it is drawn with and the transform from
    ///     the description's body frame to that pose's frame; nil for a body that is not drawn.
    ///   - undrawn: shapes for the bodies left with nothing to draw, given the description bodies
    ///     that have something.
    private init(
        description d: SceneDescription, bodiesPerWorld: Int, collisionOnly: Bool, textures: [String: VisualTexture],
        frame: (Int) -> (index: Int, toPose: Transform)?, undrawn: (Set<Int?>) -> [VisualShape]
    ) {
        var shapes: [VisualShape] = []
        var ground: Float?
        var floorObject: ContactObject?
        var pieces = ConvexPieceColors()

        // Where something in the frame `pose` of description body `body` (nil: world) goes.
        func place(_ body: Int?, _ pose: ScenePose) -> (VisualShape.Attachment, Transform)? {
            guard let body else { return (.world, pose.transform) }
            guard let placed = frame(body) else { return nil }
            return (.body(placed.index), placed.toPose * pose.transform)
        }

        var bodiesWithVisuals = Set<Int?>()
        for visual in d.visuals where !collisionOnly {
            guard let (attachment, transform) = place(visual.body, visual.pose) else { continue }
            let geometry: VisualGeometry
            switch visual.geometry {
            case .mesh(let mesh):
                geometry = .mesh(vertices: mesh.positions, triangles: mesh.triangles, flat: mesh.flatShaded)
            case .shape(let g): geometry = Self.geometry(g)
            }
            shapes.append(
                VisualShape(
                    attachment: attachment, geometry: geometry, transform: transform,
                    color: SIMD3<Float>(visual.color), texture: textures[visual.name], object: visual.object))
            bodiesWithVisuals.insert(visual.body)
        }

        var drawnBodies = bodiesWithVisuals
        for (index, shape) in d.shapes.enumerated() {
            if collisionOnly && shape.collisionGroup == 0 { continue }
            if ground == nil, shape.geometry == .plane, shape.body == nil, Self.facesUp(shape.pose) {
                floorObject = ContactObject(body: nil, object: shape.object, shapeIndex: index)
                ground = Float(shape.pose.position.z)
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
            var color = shape.color.map { SIMD3<Float>($0) } ?? Self.palette(index)
            if collisionOnly, shape.isConvexMeshCollider {
                color = pieces.next(body: shape.body ?? -1, base: shape.color.map { SIMD3<Float>($0) })
            }
            shapes.append(
                VisualShape(
                    attachment: attachment, geometry: Self.geometry(shape.geometry), transform: frame, color: color,
                    object: shape.object, shapeIndex: index))
            drawnBodies.insert(shape.body)
        }

        if !collisionOnly { shapes.append(contentsOf: undrawn(drawnBodies)) }
        let camera = d.camera.map { VisualCamera(eye: SIMD3<Float>($0.eye), target: SIMD3<Float>($0.target)) }
        self.init(
            bodiesPerWorld: bodiesPerWorld, shapes: shapes, camera: camera, showsGround: ground != nil,
            groundHeight: ground ?? 0)
        groundObject = floorObject
        hasConvexDecomposition = pieces.hasCompound
    }

    /// The renderer's form of a description geometry: primitives analytically, cylinders and cones
    /// as 32-sided solids, hulls as flat-shaded meshes, planes as 2.4 m tiles.
    static func geometry(_ g: SceneDescription.Geometry) -> VisualGeometry {
        switch g {
        case .sphere(let r): return .sphere(radius: Float(r))
        case let .capsule(r, h): return .capsule(length: Float(2 * h), radius: Float(r))
        case .box(let h): return .box(size: SIMD3<Float>(2 * h))
        case .cylinder, .cone, .ellipsoid:
            let kind: BodyShape, size: F3
            switch g {
            case let .cylinder(r, h, b): (kind, size) = (.cylinder, F3(Float(r), Float(h), Float(b)))
            case let .cone(r, h): (kind, size) = (.cone, F3(Float(r), Float(h), 0))
            case let .ellipsoid(r): (kind, size) = (.ellipsoid, F3(r))
            default: preconditionFailure()
            }
            // Only the drawing is tessellated. Sample exact local support points.
            var points: [F3] = []
            for latitude in 0...12 {
                let elevation = Float.pi * (Float(latitude) / 12 - 0.5)
                for k in 0..<32 {
                    let a = 2 * Float.pi * Float(k) / 32
                    let d = F3(cos(elevation) * cos(a), cos(elevation) * sin(a), sin(elevation))
                    points.append(kind.curvedSupport(direction: d, size: size))
                }
            }
            guard let hull = try? ConvexHull(points: points) else { return .sphere(radius: size.x) }
            return .mesh(vertices: hull.vertices, triangles: hull.triangles, flat: false)
        case .convexHull(let hull): return .mesh(vertices: hull.vertices, triangles: hull.triangles, flat: true)
        case .meshSDF(let field):
            return .mesh(vertices: field.vertices.map { $0 + field.center }, triangles: field.triangles, flat: true)
        case .rectangularPlane(let h): return .box(size: F3(Float(2 * h.x), Float(2 * h.y), 0))
        case .plane: return .box(size: SIMD3(2.4, 2.4, 0.02))
        }
    }

    /// A plane whose normal is +z: a floor the renderer's ground plane can draw at its height.
    static func facesUp(_ pose: ScenePose) -> Bool {
        pose.rotation.act(SIMD3<Double>(0, 0, 1)).z > 1 - 1e-5
    }
}
