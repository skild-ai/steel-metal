import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelBatchedContactTests: XCTestCase {
    private func buffer<T>(_ values: [T], _ device: MTLDevice) -> MTLBuffer {
        guard !values.isEmpty else { return device.makeBuffer(length: 16, options: .storageModeShared)! }
        return values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
    }

    private func stream(_ pairs: [(Int32, Int32)], _ device: MTLDevice,
                        includeWorlds: Bool = true) -> SteelMetalContactStream {
        let records = pairs.flatMap { world, shape in
            Array(repeating: RigidContactRecord(shapeA: shape, shapeB: -1,
                worldIndex: world, feature: 7, pointA: .zero, thicknessA: 0,
                pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5), count: 8)
        }
        return SteelMetalContactStream(records: buffer(records, device),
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
            _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.5,
                              position: F3(Float(i), 0, 1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3)
        for mode in SteelGPUSolveMode.allCases {
            let solver = try SteelMetalSolver(model: compiled.model,
                capacity: SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 2),
                solveMode: mode, contactStorage: .externalOnly)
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
            let warm = solver.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            let stride = SteelWarmLayout.rowsPerPair
            let survivor = try XCTUnwrap(solver.externalPairIdentities[key(2, 1)])
            warm[Int(survivor) * stride] = 19
            // Same local shape/feature in distinct worlds must have distinct histories.
            try prepare([(0, 0), (2, 1), (0, 1)])
            XCTAssertNil(solver.externalPairIdentities[key(2, 0)])
            XCTAssertEqual(solver.externalPairIdentities[key(2, 1)], survivor)
            XCTAssertEqual(warm[Int(survivor) * stride], 19)
            let newID = try XCTUnwrap(solver.externalPairIdentities[key(0, 0)])
            XCTAssertEqual(warm[Int(newID) * stride], 0)

            let identities = solver.externalPairIdentities
            let savedWarm = Data(bytes: solver.bWarmStore.contents(), count: solver.bWarmStore.length)
            let savedStarts = ints(solver.bExternalWorldPairStart, 4)
            var invalid = [stream([(0, 0), (3, 1)], device), // bad late world
                           stream([(0, 0), (0, 1), (0, 2)], device), // one world over capacity
                           stream([(0, 0), (2, 1), (0, 0)], device), // late duplicate
                           stream([(0, 0)], device, includeWorlds: false)]
            let tooMany = stream([(0, 0)], device)
            tooMany.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)[0] = 9
            invalid.append(tooMany)
            let badFeature = stream([(0, 0)], device)
            badFeature.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)[0] = 2
            invalid.append(badFeature)
            let small = stream([(0, 0)], device)
            invalid.append(SteelMetalContactStream(records: small.records, materials: small.materials,
                pairContactCounts: small.pairContactCounts, pairShapes: small.pairShapes,
                pairFeatures: small.pairFeatures, pairWorlds: small.pairWorlds,
                pairCount: Int.max, candidatePairCount: Int.max, pairCapacity: Int.max))
            for bad in invalid {
                XCTAssertThrowsError(try solver.prepareExternalContacts(bad))
                XCTAssertEqual(solver.externalPairIdentities, identities)
                XCTAssertEqual(Data(bytes: solver.bWarmStore.contents(), count: solver.bWarmStore.length), savedWarm)
                XCTAssertEqual(ints(solver.bExternalWorldPairStart, 4), savedStarts)
            }
            _ = try solver.prepareExternalContacts(stream([], device, includeWorlds: false))
            XCTAssertTrue(solver.externalPairIdentities.isEmpty)
            XCTAssertEqual(ints(solver.bExternalWorldPairStart, 4), [0, 0, 0, 0])
        }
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
