#if compiler(>=6.2)
import Foundation
import Metal
@testable import SteelMetal
import XCTest
import simd

@available(macOS 26.0, iOS 26.0, *)
final class SteelReducedTests: XCTestCase {
    private func device() throws -> MTLDevice {
        guard let gpu = MTLCreateSystemDefaultDevice(), gpu.supportsFamily(.metal4), gpu.supportsFamily(.apple7) else {
            throw XCTSkip("reduced dynamics require Metal 4 on Apple silicon")
        }
        return gpu
    }

    /// One extension mode: x(q) = (1+q)X, F(q) = diag(1+q, 1, 1).
    private func axialAsset() throws -> (asset: SteelReducedAsset, directory: URL) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        func write<T>(_ name: String, _ values: [T]) throws {
            try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name + ".bin")) }
        }
        let header: [String: Any] = ["format": "steel_reduced_v1", "cubature": 1, "listed": 1,
                                     "nodes": 1, "internal": 1, "modes": 1, "mode_offset": 0,
                                     "framed": 0, "dofs": 1, "order": 0, "frame_words": 52, "pairs": 2]
        try JSONSerialization.data(withJSONObject: header).write(to: directory.appendingPathComponent("header.json"))
        try write("positions", [Float(0.5), 0, 0, 1, 0, 0])
        try write("weights", [Float(1)])
        try write("material", [Float(100), 200])
        try write("density_at_points", [Float(1)])
        try write("pair_offsets", [Int32(0), 1, 2])
        try write("pair_nodes", [Int32(0), 0])
        try write("pair_weights", [Float(1), 0, 0, 0, 1, 0, 0, 0])
        var frame = [Float](repeating: 0, count: 52)
        frame[16] = 1
        frame[32] = 1
        frame[48] = 1
        try write("pair_frames", frame + frame)
        var mode = [Float](repeating: 0, count: 24)
        mode[0] = 0.5
        mode[3] = 1
        mode[12] = 1
        mode[15] = 1
        try write("pair_modes", mode)
        try write("node_parents", [Int32(-1)])
        try write("node_clamped", [Int32(0)])
        try write("node_coordinates", [Int32](repeating: -1, count: 12))
        try write("node_attachments", [Float](repeating: 0, count: 3))
        try write("node_attachment_frames", [Float](repeating: 0, count: 52))
        try write("node_attachment_columns", [Float](repeating: 0, count: 9))
        try write("node_attachment_modes", [Float](repeating: 0, count: 3))
        return (try SteelReducedAsset(contentsOf: directory), directory)
    }

    func testAxialModeUsesPointJacobianAndBDFHistory() throws {
        let (asset, _) = try axialAsset()
        let h: Float = 0.025
        let solver = try SteelReducedSolver(asset: asset, device: device(), timeStep: h,
                                            gravity: .zero,
                                            pointLoads: [SteelReducedPointLoad(point: 0, force: SIMD3(4, 0, 0))])
        let initial = try solver.snapshot()
        XCTAssertEqual(initial.points, [SIMD3(1, 0, 0)])
        XCTAssertEqual(initial.pointJacobians, [1, 0, 0])
        var q: Float = 0, previousQ: Float = 0, velocity: Float = 0, previousV: Float = 0
        for step in 0..<8 {
            try solver.advance()
            let snapshot = try solver.snapshot()
            let startup = step < 2
            let target = startup ? q + h * velocity
                : (4 * q - previousQ) / 3 + (2 * h / 9) * (4 * velocity - previousV)
            let K: Float = 400, M: Float = 0.25
            let inertia = (startup ? 1 : 2.25) * M / (h*h)
            let next = (inertia * target + 4) / (K + inertia)
            let nextV = startup ? (next - q) / h : (3 * next - 4 * q + previousQ) / (2*h)
            previousQ = q
            previousV = velocity
            q = next
            velocity = nextV
            XCTAssertEqual(snapshot.substeps, UInt32(step + 1))
            XCTAssertEqual(snapshot.coordinates[0], q, accuracy: 2e-6)
            XCTAssertEqual(snapshot.points[0].x, 1 + q, accuracy: 2e-6)
        }
    }

    func testAssetRejectsNonmonotonePairOffsets() throws {
        let (_, directory) = try axialAsset()
        let offsets: [Int32] = [0, 3, 2]
        try offsets.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("pair_offsets.bin")) }
        XCTAssertThrowsError(try SteelReducedAsset(contentsOf: directory))
    }

    private struct StepParameters {
        var gravityAndTimeStep: SIMD4<Float> = SIMD4(0, 0, -9.81, 1.0 / 240)
        var coordinates, internalCoordinates: UInt32
        var cubature: UInt32 = 1
        var probes: UInt32 = 0
        var loads: UInt32 = 0
        var framed: UInt32 = 0
        var regularization: Float = 1e-6
        var drag: Float = 0
    }

    private func upload<T>(_ values: [T], to gpu: MTLDevice) throws -> MTLBuffer {
        try values.withUnsafeBytes {
            try XCTUnwrap(gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared))
        }
    }

    private func runStepKernels(_ kernels: [(String, [MTLBuffer])], on gpu: MTLDevice) throws {
        let library = try SteelReducedSolver.shaderLibrary(device: gpu)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        for (name, buffers) in kernels {
            let function = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try gpu.makeComputePipelineState(function: function)
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, command.error?.localizedDescription ?? "")
    }

    func testCommitReorthonormalizesFreeFrame() throws {
        let gpu = try device()
        let parameters = try upload([StepParameters(coordinates: 6, internalCoordinates: 0, framed: 1)], to: gpu)
        // Seed the small non-orthogonality that can accumulate over a long rollout.
        let frame: [Float] = [1.002, 0.005, 0, 0, 0.997, 0.003, 0.001, 0, 1.004]
            + [Float](repeating: 0, count: 9)
        let state = try upload([Float(0.02), -0.03, 0.01] + [Float](repeating: 0, count: 9) + frame, to: gpu)
        let output = try upload([Float](repeating: 0, count: 7), to: gpu)
        let history = try upload([Float](repeating: 0, count: 12), to: gpu)
        let empty = try upload([Float(0)], to: gpu)
        let status = try upload([UInt32(0), 0], to: gpu)
        try runStepKernels([("reducedCommit", [parameters, state, output, empty, history, empty, status])], on: gpu)

        let r = state.contents().assumingMemoryBound(to: Float.self) + 12
        let x = SIMD3(r[0], r[3], r[6]), y = SIMD3(r[1], r[4], r[7]), z = SIMD3(r[2], r[5], r[8])
        for axis in [x, y, z] { XCTAssertEqual(simd_length(axis), 1, accuracy: 2e-6) }
        XCTAssertEqual(simd_dot(x, y), 0, accuracy: 2e-6)
        XCTAssertEqual(simd_dot(x, z), 0, accuracy: 2e-6)
        XCTAssertEqual(simd_dot(y, z), 0, accuracy: 2e-6)
        XCTAssertEqual(simd_dot(simd_cross(x, y), z), 1, accuracy: 2e-6)
    }

    func testFailedIterationRollsBackAndStopsSubsequentPasses() throws {
        let gpu = try device()
        let count = 129 // Include coordinates beyond the commit threadgroup width.
        let parameters = try upload([StepParameters(coordinates: UInt32(count),
                                                     internalCoordinates: UInt32(count), probes: 1, loads: 1)], to: gpu)
        let state = try upload([Float](repeating: 3, count: count)
                               + [Float](repeating: 2, count: count)
                               + [Float](repeating: 0, count: 18), to: gpu)
        let output = try upload([Float](repeating: 0, count: 7), to: gpu)
        let probes = try upload([Float](repeating: 1, count: 3 + 3 * count), to: gpu)
        let history = try upload([Float](repeating: 0, count: 12), to: gpu)
        let probeHistory = try upload([Float](repeating: 0, count: 6), to: gpu)
        let status = try upload([UInt32(7), 1], to: gpu)
        let masses = try upload([Float(1)], to: gpu)
        let inputs = try upload([Float](repeating: 42, count: 7), to: gpu)
        let system = try upload([Float](repeating: 17, count: count * count + count), to: gpu)
        let loads = try upload([UInt32(0), 0, 0, Float(5).bitPattern, 0, 0, 0, 0], to: gpu)
        try runStepKernels([
            ("reducedCommit", [parameters, state, output, probes, history, probeHistory, status]),
            ("reducedBegin", [parameters, state, masses, history, inputs, status]),
            ("reducedPointLoads", [parameters, loads, probes, probeHistory, system, status]),
            ("reducedCommit", [parameters, state, output, probes, history, probeHistory, status]),
        ], on: gpu)

        let coordinates = state.contents().assumingMemoryBound(to: Float.self)
        XCTAssertTrue(UnsafeBufferPointer(start: coordinates, count: count).allSatisfy { $0 == 2 })
        let words = status.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(words[0], 7)
        XCTAssertEqual(words[1], 2)
        XCTAssertEqual(inputs.contents().load(as: Float.self), 42)
        XCTAssertEqual(system.contents().load(as: Float.self), 17)
    }

    private struct Reference: Decodable {
        struct Checkpoint: Decodable {
            let frame: Int
            let points: [[Float]]
        }
        let substeps, iterations, pinCount: Int
        let frameDuration, dampingTime, pinStiffness, pinDamping: Float
        let origin, gravity: [Float]
        let checkpoints: [Checkpoint]
    }

    func testCMGBeamAndForkParity() throws {
        guard let root = ProcessInfo.processInfo.environment["STEEL_REDUCED_PARITY"] else {
            throw XCTSkip("set STEEL_REDUCED_PARITY to the generated CMG reference directory")
        }
        let gpu = try device()
        for name in ["beam", "fork"] {
            let directory = URL(fileURLWithPath: root).appendingPathComponent(name)
            let asset = try SteelReducedAsset(contentsOf: directory)
            let reference = try JSONDecoder().decode(
                Reference.self, from: Data(contentsOf: directory.appendingPathComponent("reference.json")))
            func vector(_ v: [Float]) -> SIMD3<Float> { SIMD3(v[0], v[1], v[2]) }
            let pinLoads = (0..<reference.pinCount).map {
                SteelReducedPointLoad(point: $0, stiffness: reference.pinStiffness, damping: reference.pinDamping)
            }
            let solver = try SteelReducedSolver(
                asset: asset, device: gpu, timeStep: reference.frameDuration/Float(reference.substeps),
                iterations: reference.iterations, gravity: vector(reference.gravity),
                dampingTime: reference.dampingTime, translation: vector(reference.origin), pointLoads: pinLoads)
            var previous = 0
            for checkpoint in reference.checkpoints {
                for _ in previous..<checkpoint.frame { try solver.advance(substeps: reference.substeps) }
                previous = checkpoint.frame
                let snapshot = try solver.snapshot()
                let measured = snapshot.points.dropFirst(reference.pinCount)
                let error = zip(measured, checkpoint.points).map { simd_distance($0, vector($1)) }.max()!
                print("\(name) frame \(checkpoint.frame): max probe error \(error * 1e3) mm")
                XCTAssertLessThan(error, 2e-5, "\(name) frame \(checkpoint.frame)")
            }
        }
    }
}
#endif
