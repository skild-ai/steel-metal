import CSteelViewer
import Metal
import simd
import SteelCore
import SteelViewerRender

/// What a viewer handle owns: the pose scene, reading the simulator's pose buffers in place.
@MainActor
final class ViewerHandle {
    let device: MTLDevice
    let scene: RenderScene

    init(_ desc: steel_viewer_desc) throws {
        guard desc.struct_size == UInt32(MemoryLayout<steel_viewer_desc>.size) else {
            throw ViewerCError.invalid(
                "steel_viewer_desc.struct_size is \(desc.struct_size), expected \(MemoryLayout<steel_viewer_desc>.size)"
            )
        }
        guard desc.worlds >= 1, desc.bodies_per_world >= 1 else {
            throw ViewerCError.invalid("worlds and bodies_per_world must be at least 1")
        }
        let worlds = Int(desc.worlds), bodies = Int(desc.bodies_per_world)
        let positions = try Self.buffer(desc.body_positions, "body_positions", entries: worlds * bodies)
        let rotations = try Self.buffer(desc.body_rotations, "body_rotations", entries: worlds * bodies)
        guard positions.device.registryID == rotations.device.registryID else {
            throw ViewerCError.invalid("the pose buffers belong to different Metal devices")
        }
        let shapes = try (0..<Int(desc.shape_count)).map { index -> VisualShape in
            guard let base = desc.shapes else {
                throw ViewerCError.invalid("shapes is null but shape_count is \(desc.shape_count)")
            }
            return try Self.shape(base[index], index: index, bodies: bodies)
        }
        let camera =
            desc.has_camera != 0
            ? VisualCamera(eye: Self.vector(desc.camera_eye), target: Self.vector(desc.camera_target)) : nil
        guard desc.world_spacing.isFinite, desc.world_spacing >= 0 else {
            throw ViewerCError.invalid("world_spacing must be finite and nonnegative")
        }
        let visuals = VisualScene(
            bodiesPerWorld: bodies, shapes: shapes, camera: camera, showsGround: desc.shows_ground != 0)

        // The current poses frame the camera; the buffers are shared storage (checked above).
        let p = positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let r = rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let poses = (0..<worlds * bodies).map { i -> Transform in
            let q =
                simd_length_squared(r[i]) > 1e-12
                ? simd_quatf(vector: r[i]).normalized : simd_quatf(real: 1, imag: .zero)
            return Transform(position: SIMD3(p[i].x, p[i].y, p[i].z), rotation: q)
        }
        device = positions.device
        scene = try RenderScene(
            device: device, visuals: visuals, worlds: worlds, poses: poses,
            spacing: desc.world_spacing > 0 ? desc.world_spacing : nil)
        try scene.bindPoseBuffers(positions: positions, rotations: rotations)
    }

    private static func buffer(_ pointer: UnsafeMutableRawPointer?, _ name: String, entries: Int) throws -> MTLBuffer {
        guard let pointer, let buffer = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? MTLBuffer
        else {
            throw ViewerCError.invalid("\(name) is not an MTLBuffer")
        }
        guard buffer.storageMode == .shared else { throw ViewerCError.invalid("\(name) must use shared storage") }
        guard buffer.length >= entries * 16 else {
            throw ViewerCError.invalid(
                "\(name) holds \(buffer.length) bytes; \(entries) float4 entries need \(entries * 16)")
        }
        return buffer
    }

    private static func shape(_ s: steel_viewer_shape, index: Int, bodies: Int) throws -> VisualShape {
        func fail(_ message: String) -> ViewerCError { .invalid("shape \(index): \(message)") }
        guard s.struct_size == UInt32(MemoryLayout<steel_viewer_shape>.size) else {
            throw fail("struct_size is \(s.struct_size), expected \(MemoryLayout<steel_viewer_shape>.size)")
        }
        guard (0..<bodies).contains(Int(s.body)) else {
            throw fail("body \(s.body) is out of range for \(bodies) bodies")
        }
        let size = vector(s.size), position = vector(s.position), color = vector(s.color)
        let rotation = SIMD4(s.rotation.0, s.rotation.1, s.rotation.2, s.rotation.3)
        let values = [
            size.x, size.y, size.z, position.x, position.y, position.z, rotation.x, rotation.y, rotation.z,
            rotation.w, color.x, color.y, color.z, s.mass,
        ]
        guard values.allSatisfy(\.isFinite), simd_length_squared(rotation) > 1e-12 else {
            throw fail("values must be finite with a nonzero rotation")
        }
        let geometry: VisualGeometry
        switch Int(s.kind) {
        case Int(STEEL_VIEWER_BOX):
            guard size.x > 0, size.y > 0, size.z > 0 else { throw fail("a box needs positive extents") }
            geometry = .box(size: size)
        case Int(STEEL_VIEWER_SPHERE):
            guard size.x > 0 else { throw fail("a sphere needs a positive radius") }
            geometry = .sphere(radius: size.x)
        case Int(STEEL_VIEWER_CAPSULE):
            guard size.x >= 0, size.y > 0 else {
                throw fail("a capsule needs a nonnegative length and a positive radius")
            }
            geometry = .capsule(length: size.x, radius: size.y)
        case Int(STEEL_VIEWER_INERTIA_BOX):
            geometry = .inertiaBox(mass: s.mass, inertia: size)
        default:
            throw fail("unknown kind \(s.kind)")
        }
        return VisualShape(
            attachment: .body(Int(s.body)), geometry: geometry,
            transform: Transform(position: position, rotation: simd_quatf(vector: rotation).normalized),
            color: color)
    }

    private static func vector(_ t: (Float, Float, Float)) -> SIMD3<Float> { SIMD3(t.0, t.1, t.2) }

    /// A player that calls the C step function once per frame.
    func player(
        title: String, playing: Bool, step: steel_viewer_step_fn, user: UnsafeMutableRawPointer?
    ) -> ExternalPlayer {
        var time = 0.0
        return ExternalPlayer(renderScene: scene, title: title, playing: playing, time: { time }) {
            var now = time
            let result = step(user, &now)
            time = now
            guard result >= 0 else {
                throw ViewerCError(
                    status: steel_viewer_status(STEEL_VIEWER_ERROR_CALLBACK), description: "the step callback failed")
            }
            return result > 0
        }
    }
}
