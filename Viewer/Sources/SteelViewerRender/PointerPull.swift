// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import MetalSimRenderer
import simd
import SteelCore

/// The ray from the camera through the pointer, in the display frame, with the camera it came from.
public struct PointerRay: Equatable {
    public var origin: SIMD3<Float>
    /// Unit direction.
    public var direction: SIMD3<Float>
    public var eye: SIMD3<Float>
    /// The camera's unit view direction.
    public var forward: SIMD3<Float>

    public init(origin: SIMD3<Float>, direction: SIMD3<Float>, eye: SIMD3<Float>, forward: SIMD3<Float>) {
        self.origin = origin
        self.direction = simd_normalize(direction)
        self.eye = eye
        self.forward = simd_normalize(forward)
    }
}

extension GPUSimRenderer {
    /// The ray through `point` (top-left origin) of a view of `size`.
    public func pointerRay(at point: CGPoint, in size: CGSize) -> PointerRay {
        let ray = ray(at: point, in: size)
        let view = viewMatrix
        return PointerRay(
            origin: ray.origin, direction: ray.dir, eye: eyePosition,
            forward: -SIMD3(view.columns.0.z, view.columns.1.z, view.columns.2.z))
    }
}

/// A body held by the pointer, as the WebGPU viewer's `DragPull` holds one: the grab point stays
/// where it was grabbed on the body, and the target follows the pointer in the plane through the
/// anchor that faces the camera. The wheel moves anchor and target together towards the camera or
/// away from it.
public struct PointerPull: Equatable {
    /// Solver body, world-major.
    public let body: Int
    /// The grab point in the body frame.
    public let localAnchor: SIMD3<Float>
    /// The display offset of the body's world.
    public let offset: SIMD3<Float>
    /// A point of the drag plane, in the simulation frame.
    public private(set) var anchor: SIMD3<Float>
    /// Where the grab point is pulled, in the simulation frame.
    public private(set) var target: SIMD3<Float>

    /// Metres the anchor moves per wheel pixel (DragPull's `WHEEL_DEPTH_PER_DELTA`).
    public static let depthPerWheelPixel: Float = 0.0005

    /// Grabs solver body `body`, posed at `pose`, at `point` (simulation frame).
    public init(body: Int, pose: Transform, point: SIMD3<Float>, offset: SIMD3<Float>) {
        self.body = body
        localAnchor = pose.inverse.point(point)
        self.offset = offset
        anchor = point
        target = point
    }

    /// Moves the target to where `ray` meets the drag plane; a ray parallel to it, or meeting it
    /// behind the camera, leaves the target where it is.
    public mutating func follow(_ ray: PointerRay) {
        let origin = ray.origin - offset
        let denominator = simd_dot(ray.direction, ray.forward)
        guard abs(denominator) > 1e-9 else { return }
        let t = simd_dot(anchor - origin, ray.forward) / denominator
        guard t >= 0 else { return }
        target = origin + t * ray.direction
    }

    /// Moves the drag plane along the line from the anchor to `eye` (display frame): a negative
    /// wheel delta (scrolling up) brings it closer, a positive one takes it away.
    public mutating func changeDepth(wheelPixels: Float, eye: SIMD3<Float>) {
        let toward = eye - offset - anchor
        guard simd_length_squared(toward) > 0 else { return }
        let step = simd_normalize(toward) * (-wheelPixels * Self.depthPerWheelPixel)
        anchor += step
        target += step
    }

    /// The grab point on the body posed at `pose`, and the target, in the display frame.
    public func line(pose: Transform) -> PullLine {
        PullLine(grab: pose.point(localAnchor) + offset, target: target + offset)
    }
}

/// What the drag marks connect, in the display frame.
public struct PullLine: Equatable {
    /// The grabbed point on the body, where the body is drawn.
    public var grab: SIMD3<Float>
    public var target: SIMD3<Float>

    public init(grab: SIMD3<Float>, target: SIMD3<Float>) {
        self.grab = grab
        self.target = target
    }
}

extension RenderScene {
    /// A pull of the point `ray` hits first on a body that `draggable` accepts (solver body,
    /// world-major), with the bodies posed at `poses`; nil when it hits none.
    public func pull(_ ray: PointerRay, poses: [Transform], draggable: (Int) -> Bool) -> PointerPull? {
        let offsets = worldOffsets, perWorld = visuals.bodiesPerWorld
        guard
            let hit = visuals.pick(
                origin: ray.origin, direction: ray.direction, poses: poses, offsets: offsets,
                accepts: { draggable($0 * perWorld + $1) })
        else { return nil }
        let body = hit.world * perWorld + hit.body
        return PointerPull(body: body, pose: poses[body], point: hit.point, offset: offsets[hit.world])
    }
}
