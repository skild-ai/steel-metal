// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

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

    private struct Scenario {
        let solver: SteelResidentSolver
        let timeStep: Float

        func advance(substeps: Int = 1) throws { try solver.run(steps: substeps, dt: timeStep) }
        func snapshot() throws -> SteelReducedSnapshot { try solver.reducedSnapshot(body: 0) }
    }

    private func makeScenario(
        asset: SteelReducedAsset, device: MTLDevice, timeStep: Float, iterations: Int = 3,
        gravity: SIMD3<Float> = .zero, dampingTime: Float = 0, initialCoordinates: [Float]? = nil,
        translation: SIMD3<Float> = .zero, rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        pointLoads: [SteelReducedPointLoad] = []
    ) throws -> Scenario {
        var model = SteelModel(articulations: [], worlds: 1, gravity: gravity)
        model.groundEnabled = false
        let initial = SteelReducedInitialState(coordinates: initialCoordinates, translation: translation, rotation: rotation)
        let body = SteelReducedBody(asset: asset, initialStates: [initial], iterations: iterations,
                                    dampingTime: dampingTime, pointLoads: pointLoads)
        return Scenario(solver: try SteelResidentSolver(
            model: model, initialState: SteelState(model: model), capacity: SteelCapacity(maxRowsPerWorld: 1),
            device: device, reducedBodies: [body]), timeStep: timeStep)
    }

    private struct SkeletalFixture {
        var parents: [Int32] = [-1]
        var coordinateIndices = [Int32](repeating: -1, count: 12)
        var attachments: [SIMD3<Float>] = [.zero]
        var attachmentParameters: [Float] = [0]
        var contributingNode: Int32 = 0
    }

    // Write minimal, deterministic tables using the same file format that a
    // caller loads. Each point takes its full weight from one skeletal member.
    private func makeAsset(
        cubature: [SIMD3<Float>],
        probes: [SIMD3<Float>],
        freeFrame: Bool = false,
        modes: Int = 0,
        chartBasis: [Float] = [],
        skeleton: SkeletalFixture = SkeletalFixture()
    ) throws -> (asset: SteelReducedAsset, directory: URL) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        func write<T>(_ name: String, _ values: [T]) throws {
            try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name + ".bin")) }
        }
        func frame(arcParameter: Float) -> [Float] {
            var record = [Float](repeating: 0, count: 52)
            record[0] = arcParameter
            record[16] = 1
            record[32] = 1
            record[48] = 1
            return record
        }

        let points = cubature + probes
        let nodes = skeleton.parents.count
        let skeletalCoordinates = Int(skeleton.coordinateIndices.max() ?? -1) + 1
        let internalCoordinates = skeletalCoordinates + modes
        let header: [String: Any] = [
            "format": "steel_reduced_v1", "cubature": cubature.count, "listed": probes.count,
            "nodes": nodes, "internal": internalCoordinates, "modes": modes, "mode_offset": skeletalCoordinates,
            "framed": freeFrame ? 1 : 0, "dofs": internalCoordinates + (freeFrame ? 6 : 0),
            "order": 0, "frame_words": 52, "pairs": points.count,
        ]
        try JSONSerialization.data(withJSONObject: header).write(to: directory.appendingPathComponent("header.json"))
        try write("positions", points.flatMap { [$0.x, $0.y, $0.z] })
        try write("weights", [Float](repeating: 1 / Float(cubature.count), count: cubature.count))
        try write("material", cubature.flatMap { _ -> [Float] in [100, 200] })
        try write("density_at_points", [Float](repeating: 1, count: cubature.count))
        try write("pair_offsets", (0...points.count).map(Int32.init))
        try write("pair_nodes", [Int32](repeating: skeleton.contributingNode, count: points.count))
        try write("pair_weights", points.flatMap { _ -> [Float] in [1, 0, 0, 0] })
        try write("pair_frames", points.flatMap { _ in frame(arcParameter: 0) })
        try write("pair_modes", chartBasis)
        try write("node_parents", skeleton.parents)
        try write("node_clamped", [Int32](repeating: 0, count: nodes))
        try write("node_coordinates", skeleton.coordinateIndices)
        try write("node_attachments", skeleton.attachments.flatMap { [$0.x, $0.y, $0.z] })
        try write("node_attachment_frames", skeleton.attachmentParameters.flatMap { frame(arcParameter: $0) })
        let identityColumns: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        try write("node_attachment_columns", skeleton.parents.flatMap { _ in identityColumns })
        try write("node_attachment_modes", [Float](repeating: 0, count: 3 * nodes * modes))
        return (try SteelReducedAsset(contentsOf: directory), directory)
    }

    /// One extension mode: x(q) = (1+q)X, F(q) = diag(1+q, 1, 1).
    private func axialAsset(probeCoordinates: [Float] = [1]) throws -> (asset: SteelReducedAsset, directory: URL) {
        let restPositions = [Float(0.5)] + probeCoordinates
        let chartBasis = restPositions.flatMap { x -> [Float] in [x, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] }
        return try makeAsset(cubature: [SIMD3(0.5, 0, 0)], probes: probeCoordinates.map { SIMD3($0, 0, 0) },
                             modes: 1, chartBasis: chartBasis)
    }

    func testAxialModeUsesPointJacobianAndBDFHistory() throws {
        let (asset, _) = try axialAsset()
        let h: Float = 0.025
        let solver = try makeScenario(asset: asset, device: device(), timeStep: h,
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

    func testResidentSubstepsAndRestoreAcrossBodySlotsAndWorlds() throws {
        let gpu = try device()
        let (asset, _) = try axialAsset()
        let (twoProbes, _) = try axialAsset(probeCoordinates: [1, 1.5])
        let bodies = [
            SteelReducedBody(asset: asset, initialStates: [
                .init(coordinates: [0.125], translation: SIMD3(0, 1, 0)),
                .init(coordinates: [0.25], translation: SIMD3(0, 2, 0)),
            ]),
            SteelReducedBody(asset: twoProbes, initialStates: [
                .init(coordinates: [0.375], translation: SIMD3(0, 3, 0)),
                .init(coordinates: [0.5], translation: SIMD3(0, 4, 0)),
            ]),
        ]
        var model = SteelModel(articulations: [], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        let solver = try SteelResidentSolver(
            model: model, initialState: SteelState(model: model), capacity: SteelCapacity(maxRowsPerWorld: 1),
            device: gpu, reducedBodies: bodies)
        let output = try XCTUnwrap(solver.reducedPointPositions)
        XCTAssertEqual(output.bodyRanges, [0..<1, 1..<3])
        XCTAssertEqual(output.pointsPerWorld, 3)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let event = try XCTUnwrap(gpu.makeSharedEvent())
        solver.completionEvent = event
        let dt: Float = 1.0 / 240
        try solver.run(steps: 2, dt: dt, waitUntilCompleted: false)
        let readback = try upload([SIMD4<Float>](repeating: .zero, count: 6), to: gpu)
        let draw = try XCTUnwrap(queue.makeCommandBuffer())
        draw.encodeWaitForEvent(event, value: 2)
        let blit = try XCTUnwrap(draw.makeBlitCommandEncoder())
        blit.copy(from: output.positions, sourceOffset: 0, to: readback, destinationOffset: 0, size: readback.length)
        blit.endEncoding()
        draw.commit()
        draw.waitUntilCompleted()
        XCTAssertEqual(draw.status, .completed)
        try solver.synchronize()

        let points = readback.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for world in 0..<2 {
            for body in 0..<2 {
                let positions = try solver.reducedSnapshot(body: body, world: world).points
                for (point, position) in zip(output.bodyRanges[body], positions) {
                    XCTAssertEqual(points[3 * world + point], SIMD4(position, 1))
                }
            }
        }
        XCTAssertEqual((0..<6).map { points[$0].y }, [1, 3, 3, 2, 4, 4])
        XCTAssertLessThan(points[0].x, 1.125)
        let saved = try solver.snapshot(worlds: [0])
        try solver.run(steps: 3, dt: dt)
        let next0 = try solver.reducedSnapshot(body: 0, world: 0)
        let next1 = try solver.reducedSnapshot(body: 1, world: 0)
        let otherWorld = try solver.reducedSnapshot(body: 1, world: 1)
        try solver.restore(saved)
        XCTAssertEqual(try solver.reducedSnapshot(body: 1, world: 1).points, otherWorld.points)
        try solver.run(steps: 3, dt: dt)
        XCTAssertEqual(try solver.reducedSnapshot(body: 0, world: 0).coordinates, next0.coordinates)
        XCTAssertEqual(try solver.reducedSnapshot(body: 1, world: 0).coordinates, next1.coordinates)
        try solver.reset(worldMask: [false, true])
        XCTAssertEqual(try solver.reducedSnapshot(body: 1, world: 1).coordinates, [0.5])
        XCTAssertEqual(try solver.reducedSnapshot(body: 1, world: 1).substeps, 0)
        XCTAssertEqual(try solver.reducedSnapshot(body: 1, world: 0).coordinates, next1.coordinates)
    }

    func testFailedResidentReducedWorldCanBeRestored() throws {
        let (asset, _) = try axialAsset()
        var model = SteelModel(articulations: [], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        let body = SteelReducedBody(asset: asset, initialStates: [
            .init(coordinates: [0.1]), .init(coordinates: [1e20]),
        ])
        let solver = try SteelResidentSolver(
            model: model, initialState: SteelState(model: model), capacity: SteelCapacity(maxRowsPerWorld: 1),
            device: device(), reducedBodies: [body])
        let initial = try solver.snapshot(worlds: [0])
        let dt: Float = 1.0 / 240
        XCTAssertThrowsError(try solver.run(steps: 1, dt: dt)) { error in
            XCTAssertEqual(error as? SteelResidentError, .reducedSubstepFailed(worlds: [1]))
        }
        XCTAssertEqual(solver.failedWorlds, [1])
        XCTAssertEqual(try solver.reducedSnapshot(body: 0, world: 0).substeps, 1)
        try solver.restore(initial, worlds: [1])
        XCTAssertTrue(solver.failedWorlds.isEmpty)
        try solver.run(steps: 1, dt: dt)
        XCTAssertEqual(try solver.reducedSnapshot(body: 0, world: 0).substeps, 2)
        XCTAssertEqual(try solver.reducedSnapshot(body: 0, world: 1).substeps, 1)
    }

    func testRigidAndReducedBodiesAdvanceInTheSameResidentSubstep() throws {
        let (asset, _) = try axialAsset()
        let rigid = SteelBody(mass: 1, inertia: SIMD3(repeating: 1), shape: .sphere(radius: 0.1))
        let articulation = SteelArticulation(bodies: [rigid], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [articulation], worlds: 1, allowWorldRootForest: true)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q[2] = 1
        let reduced = SteelReducedBody(asset: asset, initialStates: [.init(coordinates: [0.125])])
        let solver = try SteelResidentSolver(
            model: model, initialState: state, device: device(), reducedBodies: [reduced])
        let dt: Float = 1.0 / 240
        try solver.run(steps: 2, dt: dt)
        try solver.download(into: &state)
        let result = try solver.reducedSnapshot(body: 0)
        XCTAssertEqual(solver.stepCount, 2)
        XCTAssertEqual(result.substeps, 2)
        XCTAssertLessThan(state.q[2], 1)
        XCTAssertLessThan(result.coordinates[0], 0.125)
    }

    private struct StepParameters {
        var timeStep: Float = 1.0 / 240
        var coordinates, internalCoordinates: UInt32
        var cubature: UInt32 = 1
        var probes: UInt32 = 0
        var loads: UInt32 = 0
        var framed: UInt32 = 0
        var regularization: Float = 1e-6
        var drag: Float = 0
        var renderPointStride: UInt32 = 0
    }

    private func upload<T>(_ values: [T], to gpu: MTLDevice) throws -> MTLBuffer {
        try values.withUnsafeBytes {
            try XCTUnwrap(gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared))
        }
    }

    private func runStepKernels(_ kernels: [(String, [MTLBuffer])], on gpu: MTLDevice,
                                threads: Int = 128, scratchBytes: Int = 0) throws {
        let library = try ReducedStage.shaderLibrary(device: gpu)
        let queue = try XCTUnwrap(gpu.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        for (name, buffers) in kernels {
            let function = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try gpu.makeComputePipelineState(function: function)
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
            if scratchBytes > 0 { encoder.setThreadgroupMemoryLength(scratchBytes, index: 0) }
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, command.error?.localizedDescription ?? "")
    }

    func testDenseReducedSolveAcrossFactorizationPaths() throws {
        let gpu = try device()
        let onChipLimit = ReducedLimits.onChipCoordinates
        for count in [onChipLimit, onChipLimit + 1, ReducedLimits.maximumCoordinates] {
            let diagonal = (0..<count).map { Float(2 + $0 % 5) }
            let coupling = (0..<count).map { Float($0 % 9 - 4) / 32 }
            let expected = (0..<count).map { Float($0 % 11 - 5) / 8 }
            let configuration = StepParameters(coordinates: UInt32(count), internalCoordinates: UInt32(count))
            let projection = zip(coupling, expected).reduce(Float(0)) { $0 + $1.0 * $1.1 }

            // H = diag(diagonal) + coupling * coupling^T. The solver adds
            // regularization times diag(H) before solving for the increment.
            var system = [Float](repeating: 0, count: count * count + count)
            for row in 0..<count {
                for column in 0..<count {
                    system[row * count + column] = coupling[row] * coupling[column]
                }
                let diagonalIndex = row * count + row
                system[diagonalIndex] += diagonal[row]
                let regularizedDiagonal = diagonal[row] + configuration.regularization * system[diagonalIndex]
                system[count * count + row] = -(regularizedDiagonal * expected[row] + coupling[row] * projection)
            }

            let parameters = try upload([configuration], to: gpu)
            let coefficients = try upload(system, to: gpu)
            let output = try upload([Float](repeating: 0, count: 4), to: gpu)
            let state = try upload([Float](repeating: 0, count: count), to: gpu)
            let status = try upload([UInt32(0), 0, 0, 0], to: gpu)
            let factor = try XCTUnwrap(gpu.makeBuffer(length: count * (count + 1) * MemoryLayout<Float>.stride,
                                                       options: .storageModeShared))
            let columns = count <= onChipLimit ? count : ReducedLimits.panelColumns + 1
            let scratchBytes = MemoryLayout<Float>.stride * (count * columns + 2 * count)
            try runStepKernels([("reducedFactorAndUpdate", [parameters, coefficients, output, state, status, factor])],
                               on: gpu, threads: 256, scratchBytes: (scratchBytes + 15) / 16 * 16)

            XCTAssertEqual(status.contents().assumingMemoryBound(to: UInt32.self)[1], 0, "DOFs \(count)")
            let persisted = factor.contents().assumingMemoryBound(to: Float.self)
            XCTAssertGreaterThan(persisted[0], 0)
            XCTAssertEqual(persisted[1], persisted[count])
            XCTAssertEqual(persisted[count * count], 1 / sqrt(system[0]), accuracy: 1e-6)
            let coordinates = state.contents().assumingMemoryBound(to: Float.self)
            for (index, value) in expected.enumerated() {
                XCTAssertEqual(coordinates[index], value, accuracy: 5e-5, "DOFs \(count), coordinate \(index)")
            }
        }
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
        let status = try upload([UInt32(0), 0, 0, 0], to: gpu)
        try runStepKernels([("reducedCommit", [parameters, state, output, empty, history, empty, status, empty])], on: gpu)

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
        let status = try upload([UInt32(7), 1, 7, 0], to: gpu)
        let masses = try upload([Float(1)], to: gpu)
        let inputs = try upload([Float](repeating: 42, count: 7), to: gpu)
        let system = try upload([Float](repeating: 17, count: count * count + count), to: gpu)
        let loads = try upload([UInt32(0), 0, 0, Float(5).bitPattern, 0, 0, 0, 0], to: gpu)
        try runStepKernels([
            ("reducedCommit", [parameters, state, output, probes, history, probeHistory, status, probes]),
            ("reducedBegin", [parameters, state, masses, history, inputs, status, output]),
            ("reducedPointLoads", [parameters, loads, probes, probeHistory, system, status]),
            ("reducedCommit", [parameters, state, output, probes, history, probeHistory, status, probes]),
        ], on: gpu)

        let coordinates = state.contents().assumingMemoryBound(to: Float.self)
        XCTAssertTrue(UnsafeBufferPointer(start: coordinates, count: count).allSatisfy { $0 == 2 })
        let words = status.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(words[0], 7)
        XCTAssertEqual(words[1], 2)
        XCTAssertEqual(inputs.contents().load(as: Float.self), 42)
        XCTAssertEqual(system.contents().load(as: Float.self), 17)
    }

    func testParentBendTransportsChildProbeAndJacobian() throws {
        var coordinateIndices = [Int32](repeating: -1, count: 24)
        coordinateIndices[0] = 0
        let attachment = SIMD3<Float>(1, 0, 0)
        let skeleton = SkeletalFixture(parents: [-1, 0], coordinateIndices: coordinateIndices,
                                       attachments: [.zero, attachment], attachmentParameters: [0, 1],
                                       contributingNode: 1)
        let (asset, _) = try makeAsset(cubature: [SIMD3(1.5, 0, 0)], probes: [SIMD3(2, 0, 0)],
                                      skeleton: skeleton)
        let angle: Float = 0.4
        let solver = try makeScenario(asset: asset, device: device(), timeStep: 1.0 / 240,
                                            gravity: .zero, initialCoordinates: [angle])
        let snapshot = try solver.snapshot()

        // A unit lever arm rotates around the attachment with the parent.
        XCTAssertEqual(snapshot.points[0].x, 1 + cos(angle), accuracy: 2e-6)
        XCTAssertEqual(snapshot.points[0].y, sin(angle), accuracy: 2e-6)
        XCTAssertEqual(snapshot.points[0].z, 0, accuracy: 2e-6)
        XCTAssertEqual(snapshot.pointJacobians[0], -sin(angle), accuracy: 2e-6)
        XCTAssertEqual(snapshot.pointJacobians[1], cos(angle), accuracy: 2e-6)
        XCTAssertEqual(snapshot.pointJacobians[2], 0, accuracy: 2e-6)
    }

    func testFreeFallPreservesFrameAndPointOffset() throws {
        let probe = SIMD3<Float>(0.25, 0.25, 0.25)
        let (asset, _) = try makeAsset(
            cubature: [.zero, SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)],
            probes: [probe], freeFrame: true)
        let timeStep: Float = 1.0 / 60
        let gravity = SIMD3<Float>(0, 0, -9)
        let origin = SIMD3<Float>(0.125, -0.25, 0.5)
        let rotation = simd_quatf(angle: 0.4, axis: SIMD3(0, 0, 1))
        let solver = try makeScenario(asset: asset, device: device(), timeStep: timeStep,
                                            gravity: gravity, translation: origin, rotation: rotation)
        try solver.advance(substeps: 4)
        let result = try solver.snapshot()

        // In units of g·h², two backward-Euler positions are 1 and 3.
        // BDF2 has v_n = n·h·g, giving positions 17/3 and 83/9 at steps 3 and 4.
        let expectedOrigin = origin + (Float(83) / 9) * timeStep * timeStep * gravity
        let rotatedProbe = rotation.act(probe)
        XCTAssertEqual(result.substeps, 4)
        XCTAssertLessThan(simd_distance(result.translation, expectedOrigin), 2e-6)
        XCTAssertLessThan(simd_distance(result.points[0], expectedOrigin + rotatedProbe), 2e-6)
        XCTAssertLessThan(simd_distance(result.rotation.act(probe), rotatedProbe), 2e-6)

        let halfStep = timeStep / 2
        try solver.solver.run(steps: 1, dt: halfStep)
        let afterChange = try solver.snapshot()
        let expectedAfterChange = expectedOrigin + halfStep * (4 * timeStep + halfStep) * gravity
        XCTAssertLessThan(simd_distance(afterChange.translation, expectedAfterChange), 3e-6)
        XCTAssertEqual(afterChange.substeps, 5)

        // A small world-frame rotation about an axis moves the probe along axis × offset.
        let worldAxes: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        for (column, axis) in worldAxes.enumerated() {
            let expected = simd_cross(axis, rotatedProbe)
            for row in 0..<3 {
                XCTAssertEqual(result.pointJacobians[6 * row + column], expected[row], accuracy: 2e-6)
            }
        }
    }
}
#endif
