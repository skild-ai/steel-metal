import Metal
import SteelCore

/// Compiled kinematic handoff for a resident pipeline. Mapping and replica
/// origins upload once; every publication evaluates the current GPU state.
/// The caller owns command ordering and the destination's lifetime.
final class SteelDeviceMotionPublication {
    private let solver: SteelMetalSolver
    private let targets, origins: MTLBuffer
    private let positions, rotations, linear, angular: MTLBuffer

    init(
        solver: SteelMetalSolver, bodyTargets: [Int], worldOrigins: [F3],
        positions: MTLBuffer, rotations: MTLBuffer,
        linear: MTLBuffer, angular: MTLBuffer
    ) throws {
        let active = bodyTargets.filter { $0 >= 0 }
        guard bodyTargets.count == solver.model.bodyCount,
            worldOrigins.count == solver.model.worldCount,
            worldOrigins.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
            Set(active).count == active.count,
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
                bytes.baseAddress.flatMap {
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
    }

    func encode(into encoder: MTLComputeCommandEncoder) {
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
        encoder.setComputePipelineState(solver.publishMotion)
        encoder.dispatchThreads(
            MTLSize(width: solver.model.articulationCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(64, solver.publishMotion.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
}
