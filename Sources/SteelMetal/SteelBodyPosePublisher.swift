// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore

/// Body poses of an `SteelMetalSolver` published on the GPU into caller-owned
/// buffers, for renderers and observers of the non-resident solver: the
/// forward kinematics of the solver's current q, one float4 position
/// (x, y, z, 0) and one float4 quaternion (x, y, z, w) per body, in model
/// body order. The resident solver publishes the same layout itself
/// (`SteelResidentState.bodyPositions` / `bodyRotations`).
///
/// Encode into a command on the solver's device after the step that should
/// be shown; the solver's q must not change until that command completes.
/// Like the solver, not thread-safe.
public final class SteelBodyPosePublisher {
    private let solver: SteelMetalSolver
    private let publication: SteelDeviceMotionPublication
    public let positions, rotations: MTLBuffer

    /// `positions` and `rotations` must hold `bodyCount` float4 values each
    /// and live on the solver's device.
    public init(solver: SteelMetalSolver, positions: MTLBuffer, rotations: MTLBuffer) throws {
        let bodies = solver.model.bodyCount
        guard let velocities = solver.device.makeBuffer(length: max(bodies * 16, 16), options: .storageModePrivate)
        else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "pose publication velocities", bytes: bodies * 16)
        }
        guard positions.length >= bodies * 16, rotations.length >= bodies * 16 else {
            throw SteelMetalRunError.invalidContactBuffers("pose buffers hold fewer than \(bodies) float4 values")
        }
        self.solver = solver
        self.positions = positions
        self.rotations = rotations
        publication = try SteelDeviceMotionPublication(
            solver: solver, bodyTargets: Array(0..<bodies),
            worldOrigins: Array(repeating: .zero, count: solver.model.worldCount),
            positions: positions, rotations: rotations, linear: velocities, angular: velocities)
    }

    /// Encode the publication (one dispatch per articulation).
    public func encode(into encoder: MTLComputeCommandEncoder) {
        publication.encode(into: encoder)
    }

    /// Publish now in a command of its own and wait for it.
    public func publish() throws {
        guard let command = solver.queue.makeCommandBuffer() else { throw SteelMetalRunError.commandBufferUnavailable }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        encode(into: encoder)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "command did not complete")
        }
    }
}
