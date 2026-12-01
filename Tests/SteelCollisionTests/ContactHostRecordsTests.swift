// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import SteelCore
@testable import SteelCollision

final class ContactHostRecordsTests: XCTestCase {
    func testCandidateReaderUsesInlineStrideAndPackedOverflow() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try XCTUnwrap(values.withUnsafeBytes { data in
                device.makeBuffer(bytes: data.baseAddress!, length: data.count, options: .storageModeShared)
            })
        }
        func record(_ feature: Int32) -> RigidContactRecord {
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0, feature: feature,
                pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                normal: SIMD3(0, 0, 1), friction: 0)
        }
        // Pair 0 has 16 inline slots and two overflow rows at offset 8.
        // Pair 1 has just one inline row.
        var records = (0..<16).map { record(Int32($0)) }
        records += [record(18)] + Array(repeating: record(-1), count: 23)
        records += [record(16), record(17)]
        let aux = try buffer([UInt32(0), 0])
        let storage = try RigidContactMetalStorage(
            records: buffer(records), materials: aux,
            pairContactCounts: buffer([UInt32(18), 1]), pairShapes: aux, pairFeatures: aux,
            pairCapacity: 2, contactStride: 16,
            overflow: .init(pairOffsets: buffer([UInt32(8), 0]), rowCapacity: 10, maxContactsPerPair: 32))
        let actual = try storage.hostRecords(pairCount: 2)
        XCTAssertEqual(actual.map(\.feature), Array(0...18).map(Int32.init))
    }
}
