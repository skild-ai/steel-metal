// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import SteelCore

/// One set of body poses in a `RenderScene`'s layout, in shared memory: world-major, `posesPerWorld`
/// entries per world, the first `bodiesPerWorld` of them the simulated bodies and the rest (the
/// anchor body, when there is one) fixed at the identity. Positions are `float4 (x, y, z, 0)`,
/// rotations `float4 (x, y, z, w)`.
///
/// Not synchronized: whoever holds a `PoseBuffers` (see `PoseRing`) is its only writer or reader.
public final class PoseBuffers: @unchecked Sendable {
    public let positions: MTLBuffer
    public let rotations: MTLBuffer
    public let worlds: Int
    /// Simulated bodies per world.
    public let bodiesPerWorld: Int
    /// Render bodies per world (`bodiesPerWorld`, plus an anchor).
    public let posesPerWorld: Int

    init(device: MTLDevice, worlds: Int, bodiesPerWorld: Int, posesPerWorld: Int) throws {
        let bytes = max(worlds * posesPerWorld * 16, 16)
        guard let positions = device.makeBuffer(length: bytes, options: .storageModeShared),
            let rotations = device.makeBuffer(length: bytes, options: .storageModeShared)
        else {
            throw ViewerError.rendering("cannot allocate pose buffers")
        }
        positions.label = "Viewer pose positions"
        rotations.label = "Viewer pose rotations"
        self.positions = positions
        self.rotations = rotations
        self.worlds = worlds
        self.bodiesPerWorld = bodiesPerWorld
        self.posesPerWorld = posesPerWorld
        let p = positions.contents().bindMemory(to: SIMD4<Float>.self, capacity: worlds * posesPerWorld)
        let r = rotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: worlds * posesPerWorld)
        for i in 0..<worlds * posesPerWorld {
            p[i] = .zero
            r[i] = SIMD4(0, 0, 0, 1)
        }
    }

    /// Writes simulated body poses (world-major, `worlds * bodiesPerWorld`).
    public func write(_ poses: [Transform]) {
        precondition(
            poses.count == worlds * bodiesPerWorld, "expected \(worlds * bodiesPerWorld) poses, got \(poses.count)")
        let p = positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let r = rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for world in 0..<worlds {
            for body in 0..<bodiesPerWorld {
                let pose = poses[world * bodiesPerWorld + body]
                p[world * posesPerWorld + body] = SIMD4(pose.position, 0)
                r[world * posesPerWorld + body] = pose.rotation.vector
            }
        }
    }

    /// The simulated bodies' poses, world-major (for picking).
    public func poses() -> [Transform] {
        (0..<worlds * bodiesPerWorld).map(pose)
    }

    /// Simulated body `body`'s pose (world-major index, as in `poses()`).
    public func pose(_ body: Int) -> Transform {
        precondition((0..<worlds * bodiesPerWorld).contains(body), "body \(body) is not simulated")
        let i = body / bodiesPerWorld * posesPerWorld + body % bodiesPerWorld
        let p = positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)[i]
        let q = rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)[i]
        return Transform(position: SIMD3(p.x, p.y, p.z), rotation: Quat(real: q.w, imag: SIMD3(q.x, q.y, q.z)))
    }

    /// Whether every simulated pose is finite with a nonzero rotation.
    public var isValid: Bool {
        let p = positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let r = rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for world in 0..<worlds {
            for body in 0..<bodiesPerWorld {
                let i = world * posesPerWorld + body
                let n = simd_length_squared(r[i])
                guard p[i].x.isFinite, p[i].y.isFinite, p[i].z.isFinite, n.isFinite, n > 1e-12 else { return false }
            }
        }
        return true
    }
}
