// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Compiled kinematic handoff for a resident pipeline. Mapping and replica
/// origins upload once; every publication evaluates the current GPU state.
/// The caller owns command ordering and the destination's lifetime.
final class SteelDeviceMotionPublication {
    private struct PrescribedRotation {
        let target: SIMD4<UInt32>
        let origin, rotation, angularVelocity: SIMD4<Float>
    }

    private let prescribedRotations: MTLBuffer?
    private let prescribedCount: Int
    private let solver: SteelMetalSolver
    private let targets, origins: MTLBuffer
    private let positions, rotations, linear, angular: MTLBuffer

    init(
        solver: SteelMetalSolver, bodyTargets: [Int], worldOrigins: [F3],
        positions: MTLBuffer, rotations: MTLBuffer,
        linear: MTLBuffer, angular: MTLBuffer,
        prescribedMotion: [SteelKinematicRotation] = []
    ) throws {
        let active = bodyTargets.filter { $0 >= 0 } + prescribedMotion.map(\.sceneBody)
        guard bodyTargets.count == solver.model.bodyCount,
            worldOrigins.count == solver.model.worldCount,
            worldOrigins.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
            Set(active).count == active.count,
            prescribedMotion.allSatisfy({ $0.sceneBody >= 0 && $0.sceneBody <= Int(UInt32.max) }),
            bodyTargets.allSatisfy({ $0 >= -1 && $0 <= Int(Int32.max) }),
            [positions, rotations, linear, angular].allSatisfy({ buffer in
                buffer.device.registryID == solver.device.registryID
                    && (active.max().map { $0 < buffer.length / 16 } ?? true)
            })
        else {
            throw SteelMetalRunError.invalidContactBuffers("invalid body publication mapping, origins or destination")
        }
        self.solver = solver
        self.positions = positions
        self.rotations = rotations
        self.linear = linear
        self.angular = angular
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            let result = values.withUnsafeBytes { bytes in
                if bytes.isEmpty {
                    return solver.device.makeBuffer(length: 16, options: .storageModeShared)
                }
                return bytes.baseAddress.flatMap {
                    solver.device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
                }
            }
            guard let result else {
                throw SteelMetalRunError.scratchAllocationFailed(
                    name: "body publication", bytes: values.count * MemoryLayout<T>.stride)
            }
            return result
        }
        targets = try buffer(bodyTargets.map(Int32.init))
        origins = try buffer(worldOrigins.map { SIMD4($0, 0) })
        prescribedCount = prescribedMotion.count
        prescribedRotations = prescribedMotion.isEmpty ? nil : try buffer(prescribedMotion.map {
            PrescribedRotation(
                target: SIMD4(UInt32($0.sceneBody), 0, 0, 0), origin: SIMD4($0.initialPose.position, 0),
                rotation: $0.initialPose.rotation.vector, angularVelocity: SIMD4($0.angularVelocity, 0))
        })
    }

    func encode(
        into encoder: MTLComputeCommandEncoder, time: Double = 0,
        localPoses: (positions: MTLBuffer, rotations: MTLBuffer)? = nil,
        cullSleepingWorldOnly: Bool = false
    ) {
        var parameters = solver.params(dt: 1, velocityPass: false)
        encoder.setBytes(&parameters, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        let model = solver.bModel
        for (index, buffer) in [
            model["topo"]!, model["jointXp"]!, model["jointXc"]!, model["jointAxis"]!,
            model["bodyCom"]!, solver.bQ, solver.bQd, solver.bBodyQ, solver.bBodyComWorld,
            targets, origins, positions, rotations, linear, angular,
        ].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        if let scratch = model["largeDynamicsScratch"] { encoder.setBuffer(scratch, offset: 0, index: 16) }
        // Collision may use a sparse body mapping and shifted world origins. The resident
        // view exposes every body in model order and its own world-local coordinates.
        // Bit 0: publish local poses; bit 1: cull sleeping bodies in broadphase (posLin.w = -1);
        // bit 2: only cull when the entire world is asleep (safe with multi-substep contact reuse).
        var publishFlags: UInt32 = (localPoses == nil ? 0 : 1)
            | (solver.options.sleepEnabled ? 2 : 0)
            | (cullSleepingWorldOnly ? 4 : 0)
        encoder.setBytes(&publishFlags, length: MemoryLayout<UInt32>.stride, index: 17)
        encoder.setBuffer(localPoses?.positions ?? positions, offset: 0, index: 18)
        encoder.setBuffer(localPoses?.rotations ?? rotations, offset: 0, index: 19)
        encoder.setBuffer(solver.bArtAsleep, offset: 0, index: 21)
        encoder.setBuffer(solver.bControls, offset: 0, index: 22)
        encoder.setComputePipelineState(solver.publishMotion)
        if let depth = model["publishJointDepth"] {
            encoder.setBuffer(depth, offset: 0, index: 20)
            encoder.dispatchThreadgroups(MTLSize(width: solver.model.articulationCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else if solver.model.articulationCount > 0 {
            encoder.dispatchThreads(
                MTLSize(width: solver.model.articulationCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: min(64, solver.publishMotion.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
        if let prescribedRotations, let pipeline = solver.publishPrescribedMotion {
            var seconds = Float(time)
            encoder.setBytes(&seconds, length: MemoryLayout<Float>.stride, index: 0)
            for (index, buffer) in [prescribedRotations, positions, rotations, linear, angular].enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: index + 1)
            }
            encoder.setComputePipelineState(pipeline)
            encoder.dispatchThreads(
                MTLSize(width: prescribedCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(prescribedCount, pipeline.maxTotalThreadsPerThreadgroup),
                                              height: 1, depth: 1))
        }
    }
}
