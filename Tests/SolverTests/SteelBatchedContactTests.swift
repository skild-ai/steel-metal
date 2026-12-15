// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelBatchedContactTests: XCTestCase {
    private func buffer<T>(_ values: [T], _ device: MTLDevice) -> MTLBuffer {
        guard !values.isEmpty else { return device.makeBuffer(length: 16, options: .storageModeShared)! }
        return values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
    }

    private func stream(
        _ pairs: [(Int32, Int32)], _ device: MTLDevice,
        includeWorlds: Bool = true
    ) -> SteelMetalContactStream {
        let records = pairs.flatMap { world, shape in
            Array(
                repeating: RigidContactRecord(
                    shapeA: shape, shapeB: -1,
                    worldIndex: world, feature: 7, pointA: .zero, thicknessA: 0,
                    pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5), count: 8)
        }
        return SteelMetalContactStream(
            records: buffer(records, device),
            materials: buffer(Array(repeating: RigidContactMaterial(restitution: 0), count: records.count), device),
            pairContactCounts: buffer(pairs.map { _ in UInt32(1) }, device),
            pairShapes: buffer(pairs.map { SIMD2($0.1, -1) }, device),
            pairFeatures: buffer([Int32](repeating: 7, count: records.count), device),
            pairWorlds: includeWorlds ? buffer(pairs.map(\.0), device) : nil,
            pairCount: pairs.count, candidatePairCount: pairs.count, pairCapacity: pairs.count)
    }

    func testInterleavedWorldsPreserveHistoryAndRejectInvalidFramesTransactionally() throws {
        var scene = PhysicsScene(name: "world-contact-isolation")
        for i in 0..<3 {
            _ = scene.addBody(
                size: F3(repeating: 0.2), density: 1, friction: 0.5,
                position: F3(Float(i), 0, 1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3)
        let solver = try SteelMetalSolver(
            model: compiled.model,
            capacity: SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 2), contactStorage: .externalOnly)
        let device = solver.device
        func prepare(_ pairs: [(Int32, Int32)]) throws {
            _ = try solver.prepareExternalContacts(stream(pairs, device))
        }
        func ints(_ b: MTLBuffer, _ count: Int) -> [Int32] {
            Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Int32.self), count: count))
        }
        func key(_ w: Int32, _ s: Int32) -> SteelMetalSolver.ExternalPairKey {
            .init(world: w, shapeA: s, shapeB: -1)
        }
        try prepare([(2, 0), (0, 1), (2, 1)])
        XCTAssertEqual(ints(solver.bExternalWorldPairStart, 4), [0, 1, 1, 3])
        XCTAssertEqual(ints(solver.bExternalSourcePair, 3), [1, 0, 2])
        XCTAssertEqual(ints(solver.bExternalPairBodyA, 3), [1, 6, 7])
        func readWarmStore() throws -> [Float] {
            let count = solver.bWarmStore.length / MemoryLayout<Float>.stride
            if solver.bWarmStore.storageMode == .private {
                let dst = try XCTUnwrap(device.makeBuffer(length: solver.bWarmStore.length, options: .storageModeShared))
                let cmd = try XCTUnwrap(solver.queue.makeCommandBuffer())
                solver.syncSparseMappings(to: cmd)
                let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                blit.copy(from: solver.bWarmStore, sourceOffset: 0, to: dst, destinationOffset: 0, size: solver.bWarmStore.length)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                return Array(UnsafeBufferPointer(start: dst.contents().assumingMemoryBound(to: Float.self), count: count))
            }
            return Array(UnsafeBufferPointer(start: solver.bWarmStore.contents().assumingMemoryBound(to: Float.self), count: count))
        }
        func writeWarmFloat(at index: Int, value: Float) throws {
            let offset = index * MemoryLayout<Float>.stride
            if solver.bWarmStore.storageMode == .private {
                let src = try XCTUnwrap(device.makeBuffer(length: MemoryLayout<Float>.stride, options: .storageModeShared))
                src.contents().assumingMemoryBound(to: Float.self)[0] = value
                let cmd = try XCTUnwrap(solver.queue.makeCommandBuffer())
                solver.syncSparseMappings(to: cmd)
                let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                blit.copy(from: src, sourceOffset: 0, to: solver.bWarmStore, destinationOffset: offset, size: MemoryLayout<Float>.stride)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            } else {
                solver.bWarmStore.contents().assumingMemoryBound(to: Float.self)[index] = value
            }
        }
        let stride = SteelWarmLayout.rowsPerPair
        let survivor = try XCTUnwrap(solver.externalPairIdentities[key(2, 1)])
        try writeWarmFloat(at: Int(survivor) * stride, value: 19)
        // Same local shape/feature in distinct worlds must have distinct histories.
        try prepare([(0, 0), (2, 1), (0, 1)])
        XCTAssertNil(solver.externalPairIdentities[key(2, 0)])
        XCTAssertEqual(solver.externalPairIdentities[key(2, 1)], survivor)
        let warmAfter = try readWarmStore()
        XCTAssertEqual(warmAfter[Int(survivor) * stride], 19)
        let newID = try XCTUnwrap(solver.externalPairIdentities[key(0, 0)])
        XCTAssertEqual(warmAfter[Int(newID) * stride], 0)

        let identities = solver.externalPairIdentities
        let savedWarm = warmAfter
        let savedStarts = ints(solver.bExternalWorldPairStart, 4)
        var invalid = [
            stream([(0, 0), (3, 1)], device),  // bad late world
            stream([(0, 0), (0, 1), (0, 2)], device),  // one world over capacity
            stream([(0, 0), (2, 1), (0, 0)], device),  // late duplicate
            stream([(0, 0)], device, includeWorlds: false),
        ]
        let tooMany = stream([(0, 0)], device)
        tooMany.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)[0] = 9
        invalid.append(tooMany)
        let badFeature = stream([(0, 0)], device)
        badFeature.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)[0] = 2
        invalid.append(badFeature)
        let small = stream([(0, 0)], device)
        invalid.append(
            SteelMetalContactStream(
                records: small.records, materials: small.materials,
                pairContactCounts: small.pairContactCounts, pairShapes: small.pairShapes,
                pairFeatures: small.pairFeatures, pairWorlds: small.pairWorlds,
                pairCount: Int.max, candidatePairCount: Int.max, pairCapacity: Int.max))
        for bad in invalid {
            XCTAssertThrowsError(try solver.prepareExternalContacts(bad))
            XCTAssertEqual(solver.externalPairIdentities, identities)
            XCTAssertEqual(try readWarmStore(), savedWarm)
            XCTAssertEqual(ints(solver.bExternalWorldPairStart, 4), savedStarts)
        }
        _ = try solver.prepareExternalContacts(stream([], device, includeWorlds: false))
        XCTAssertTrue(solver.externalPairIdentities.isEmpty)
        XCTAssertEqual(ints(solver.bExternalWorldPairStart, 4), [0, 0, 0, 0])
    }

    func testDeviceRejectsGeometryFromWrongWorld() throws {
        var scene = PhysicsScene(name: "wrong-world-payload")
        _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.5, position: F3(0, 0, 1))
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3)
        let solver = try SteelMetalSolver(model: compiled.model, contactStorage: .externalOnly)
        solver.upload(compiled.initialState)
        let contacts = stream([(2, 0)], solver.device)
        contacts.records.contents().assumingMemoryBound(to: RigidContactRecord.self)[0].worldIndex = 0
        XCTAssertThrowsError(try solver.run(steps: 1, dt: 0.001, metalContacts: contacts)) { error in
            guard case SteelMetalRunError.invalidDeviceContacts(1) = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
    }
}
