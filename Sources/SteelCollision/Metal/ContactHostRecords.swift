// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelCore

extension RigidContactMetalStorage {
    func hostRecords(pairCount: Int) throws -> [RigidContactRecord] {
        guard (0...pairCapacity).contains(pairCount) else {
            throw RigidContactGPUProducer.ProducerError.invalidEncoding("invalid contact pair count")
        }
        let counts = pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let records = self.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
        let offsets = overflow?.pairOffsets.contents().assumingMemoryBound(to: UInt32.self)
        let inlineRows = pairCapacity * contactStride
        var contacts: [RigidContactRecord] = []
        for pair in 0..<pairCount {
            let count = Int(counts[pair])
            let inline = min(count, contactStride)
            contacts.append(contentsOf: UnsafeBufferPointer(start: records + pair * contactStride, count: inline))
            if count > inline {
                guard let overflow, let offsets, count <= overflow.maxContactsPerPair else {
                    throw RigidContactGPUProducer.ProducerError.invalidEncoding("invalid contact overflow count")
                }
                let start = Int(offsets[pair]), extra = count - inline
                guard start <= overflow.rowCapacity, extra <= overflow.rowCapacity - start else {
                    throw RigidContactGPUProducer.ProducerError.invalidEncoding("invalid contact overflow offset")
                }
                contacts.append(contentsOf: UnsafeBufferPointer(start: records + inlineRows + start, count: extra))
            }
        }
        contacts.sort {
            ($0.worldIndex, $0.shapeA, $0.shapeB, $0.feature) < ($1.worldIndex, $1.shapeA, $1.shapeB, $1.feature)
        }
        return contacts
    }
}
