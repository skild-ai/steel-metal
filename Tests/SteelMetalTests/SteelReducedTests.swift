#if compiler(>=6.2)
import Foundation
import Metal
import SteelMetal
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
