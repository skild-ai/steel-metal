// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import MetalSimRenderer
import simd
import Scene

/// A `VisualScene` turned into the renderer's `GPUSimPoseScene`, with the bookkeeping to feed it
/// poses.
///
/// The renderer attaches every mesh to a body, so world-fixed meshes hang off one extra "anchor"
/// body per world whose pose is the identity; render body `b < bodiesPerWorld` is solver body `b`.
@MainActor
public final class RenderScene {
    public let scene: GPUSimPoseScene
    public let visuals: VisualScene
    public let worlds: Int
    /// Render bodies per world: the simulated bodies, plus the anchor when there is one.
    public let renderBodiesPerWorld: Int
    /// Per-world index of the anchor body, if world-fixed meshes need one.
    public let anchorBody: Int?
    /// Default camera, framing every world (in the display frame).
    public let camera: VisualCamera
    /// Where each world is drawn relative to the simulation frame: its place in the grid of
    /// batched worlds, lowered by the floor's height so the floor meets the renderer's ground.
    private let gridSpacing: Float
    public let worldOffsets: [SIMD3<Float>]
    /// What lowers the floor to the renderer's ground at z = 0: (0, 0, -groundHeight) when the
    /// ground is shown, else zero. The camera and every world are drawn moved by it.
    public let floorOffset: SIMD3<Float>
    /// The images the meshes use; the renderer drawing this scene must have been made with them.
    public let textures: SceneTextures
    private var packedPositions: [SIMD4<Float>]
    private var packedRotations: [SIMD4<Float>]

    /// - Parameters:
    ///   - poses: initial solver body poses of every world (world-major), for framing and spacing.
    ///   - spacing: grid spacing of batched worlds; nil derives it from world 0's extent.
    ///   - textures: the images of a renderer already drawing another scene, to draw this one
    ///     in the same renderer; nil loads `visuals.textureImages`. Every image the shapes use
    ///     must be among them.
    public init(
        device: MTLDevice, visuals: VisualScene, worlds: Int, poses: [Transform], spacing: Float? = nil,
        textures: SceneTextures? = nil, reserveMeshAnchor: Bool = false
    ) throws {
        precondition(worlds >= 1)
        let needsAnchor = reserveMeshAnchor || visuals.needsMeshAnchor
        let anchor = needsAnchor ? visuals.bodiesPerWorld : nil
        renderBodiesPerWorld = visuals.bodiesPerWorld + (needsAnchor ? 1 : 0)
        anchorBody = anchor
        self.visuals = visuals
        self.worlds = worlds
        let textures = try textures ?? SceneTextures(device: device, images: visuals.textureImages)
        self.textures = textures

        var primitives: [GPUSimPoseScene.Primitive] = []
        var meshes: [GPUSimPoseScene.Mesh] = []
        for shape in visuals.shapes {
            let body: Int?
            switch shape.attachment {
            case .body(let index): body = index
            case .world: body = nil
            }
            let primitive: GPUSimRenderPrimitive
            switch shape.geometry {
            case .box(let size): primitive = .box(size: size)
            case .sphere(let radius): primitive = .sphere(radius: radius)
            case .capsule(let length, let radius): primitive = .capsule(length: length, radius: radius)
            case .mesh(let vertices, let triangles, let flat):
                var materialID: UInt32 = 0
                if let texture = shape.texture {
                    guard texture.coordinates.count == vertices.count else {
                        throw ViewerError.rendering(
                            "\(texture.image.lastPathComponent): \(texture.coordinates.count) texture coordinates for a mesh of \(vertices.count) vertices"
                        )
                    }
                    materialID = try textures.materialID(of: texture.image)
                }
                let (mesh, coordinates) = Self.triangleMesh(
                    vertices, triangles, flat: flat, coordinates: shape.texture?.coordinates)
                meshes.append(
                    GPUSimPoseScene.Mesh(
                        body: body ?? anchor ?? 0, mesh: mesh,
                        localPosition: shape.transform.position, localRotation: shape.transform.rotation,
                        color: shape.color, textureCoordinates: coordinates, materialID: materialID))
                continue
            }
            if shape.texture != nil { throw ViewerError.rendering("only meshes carry textures") }
            primitives.append(
                GPUSimPoseScene.Primitive(
                    body: body, shape: primitive, localPosition: shape.transform.position,
                    localRotation: shape.transform.rotation, color: shape.color))
        }

        let worldZero = Array(poses.prefix(visuals.bodiesPerWorld))
        let bounds =
            visuals.bounds(poses: worldZero)
            ?? (SIMD3<Float>(repeating: -1), SIMD3<Float>(repeating: 1))
        let extent = bounds.upper - bounds.lower
        let floor = SIMD3<Float>(0, 0, visuals.showsGround ? -visuals.groundHeight : 0)
        floorOffset = floor
        gridSpacing = spacing ?? WorldGrid.spacing(extent: SIMD2(extent.x, extent.y))
        let grid = WorldGrid.offsets(worlds: worlds, spacing: gridSpacing)
        worldOffsets = grid.map { $0 + floor }
        var camera = Self.framing(visuals.camera, bounds: bounds, offsets: grid)
        camera.target += floor
        self.camera = camera

        do {
            scene = try GPUSimPoseScene(
                device: device, bodiesPerWorld: renderBodiesPerWorld, primitives: primitives,
                meshes: meshes, worldCount: worlds)
        } catch {
            throw ViewerError.rendering("cannot build the pose scene: \(error)")
        }
        scene.worldOffsets = worldOffsets
        packedPositions = Array(repeating: SIMD4(0, 0, 0, 0), count: worlds * renderBodiesPerWorld)
        packedRotations = Array(repeating: SIMD4(0, 0, 0, 1), count: worlds * renderBodiesPerWorld)
        try update(poses: poses)
    }

    /// Builds the other drawing of the same simulation in the current pose-buffer layout.
    public func replacingVisuals(with visuals: VisualScene) throws -> RenderScene {
        let poses =
            shownPoses?.poses()
            ?? (0..<(worlds * visuals.bodiesPerWorld)).map { body in
                let i = body / visuals.bodiesPerWorld * renderBodiesPerWorld + body % visuals.bodiesPerWorld
                return Transform(
                    position: simd_make_float3(packedPositions[i]), rotation: Quat(vector: packedRotations[i]))
            }
        return try RenderScene(
            device: textures.device, visuals: visuals, worlds: worlds, poses: poses,
            spacing: gridSpacing, textures: textures, reserveMeshAnchor: anchorBody != nil)
    }

    /// Copies solver body poses (world-major, `worlds * visuals.bodiesPerWorld`) into the scene.
    public func update(poses: [Transform]) throws {
        let simBodies = visuals.bodiesPerWorld
        guard poses.count == worlds * simBodies else {
            throw ViewerError.rendering("expected \(worlds * simBodies) body poses, got \(poses.count)")
        }
        for world in 0..<worlds {
            for body in 0..<simBodies {
                let pose = poses[world * simBodies + body]
                packedPositions[world * renderBodiesPerWorld + body] = SIMD4(pose.position, 0)
                packedRotations[world * renderBodiesPerWorld + body] = pose.rotation.vector
            }
        }
        do {
            try scene.setPoses(packedPositions: packedPositions, packedRotations: packedRotations)
            shownPoses = nil
        } catch {
            throw ViewerError.simulation("the solver produced an invalid body pose: \(error)")
        }
    }

    /// Reads poses straight from the simulator's GPU buffers from now on (no copies): `float4`
    /// positions and `(x, y, z, w)` rotations, world-major, one per solver body. Call
    /// `posesDidChange()` after each step that rewrote them.
    public func bindPoseBuffers(positions: MTLBuffer, rotations: MTLBuffer) throws {
        guard anchorBody == nil else {
            throw ViewerError.rendering("world-fixed meshes need an anchor body, which bound pose buffers do not have")
        }
        do {
            try scene.bindPoseBuffers(positions: positions, rotations: rotations)
        } catch {
            throw ViewerError.rendering("cannot bind the pose buffers: \(error)")
        }
    }

    /// Draws `poses` from now on, read in place (the pose scene snapshots them when it encodes a
    /// frame, so the caller may hand the buffers back to a writer after the draw call).
    public func show(_ poses: PoseBuffers) throws {
        guard poses.worlds == worlds, poses.posesPerWorld == renderBodiesPerWorld else {
            throw ViewerError.rendering("pose buffers do not match the scene's layout")
        }
        guard poses.isValid else { throw ViewerError.simulation("the solver produced an invalid body pose") }
        if shownPoses !== poses {
            do {
                try scene.bindPoseBuffers(positions: poses.positions, rotations: poses.rotations)
            } catch {
                throw ViewerError.rendering("cannot bind the pose buffers: \(error)")
            }
            shownPoses = poses
        } else {
            scene.posesDidChange()
        }
    }

    /// The pose buffers `show` bound last (nil after `update(poses:)`).
    public private(set) var shownPoses: PoseBuffers?

    /// Records that bound pose buffers were rewritten.
    public func posesDidChange() { scene.posesDidChange() }

    /// The scene's camera, or one fitted to world 0's bounds, widened to see every world.
    static func framing(
        _ authored: VisualCamera?, bounds: (lower: SIMD3<Float>, upper: SIMD3<Float>),
        offsets: [SIMD3<Float>]
    ) -> VisualCamera {
        let center = (bounds.lower + bounds.upper) / 2
        let radius = max(simd_length(bounds.upper - bounds.lower) / 2, 0.25)
        var camera = authored ?? VisualCamera(target: center, distance: radius * 2.8)
        guard offsets.count > 1 else { return camera }
        let lower = offsets.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1) }
        let upper = offsets.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1) }
        camera.target += (lower + upper) / 2
        camera.distance = max(camera.distance, (simd_length(upper - lower) / 2 + radius) * 2.2)
        return camera
    }

    /// The renderer's mesh, and the texture coordinates per renderer vertex; none without
    /// `coordinates`.
    static func triangleMesh(
        _ vertices: [SIMD3<Float>], _ triangles: [SIMD3<UInt32>], flat: Bool,
        coordinates: [SIMD2<Float>]?
    ) -> (GPUSimTriangleMesh, [SIMD2<Float>]) {
        let uvs = coordinates ?? []
        guard flat else {
            return (
                GPUSimTriangleMesh(vertices: vertices, triangles: triangles.map { (Int($0.x), Int($0.y), Int($0.z)) }),
                uvs
            )
        }
        // One vertex per corner, with the face normal: hard edges everywhere.
        var corners: [SIMD3<Float>] = [], normals: [SIMD3<Float>] = [], cornerCoordinates: [SIMD2<Float>] = []
        corners.reserveCapacity(triangles.count * 3)
        normals.reserveCapacity(triangles.count * 3)
        for t in triangles {
            let a = vertices[Int(t.x)], b = vertices[Int(t.y)], c = vertices[Int(t.z)]
            let n = simd_cross(b - a, c - a)
            let normal = simd_length_squared(n) > 1e-20 ? simd_normalize(n) : SIMD3(0, 0, 1)
            corners += [a, b, c]
            normals += [normal, normal, normal]
            if !uvs.isEmpty { cornerCoordinates += [uvs[Int(t.x)], uvs[Int(t.y)], uvs[Int(t.z)]] }
        }
        return (
            GPUSimTriangleMesh(
                vertices: corners, normals: normals,
                triangles: (0..<triangles.count).map { (3 * $0, 3 * $0 + 1, 3 * $0 + 2) }),
            cornerCoordinates
        )
    }
}
