// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// The evaluator's GPU work lists and scratch offsets, prepared once per asset.
struct ReducedPlan {
    // These word addresses mirror the instance table in Deformation.metal.
    private enum Word: Int {
        case coordinates = 1, startCoordinates, committedFrame, terms, dampingTime
        case inertiaStiffness, inertiaTarget, appliedForce, system, probeResults, output
        case jacobian, weightedJacobian, splitProducts, placement, sampleTotals
        case jacobianStride, productStride, sampleRows, splits
        case productTileColumns = 22, productTileRows, cubaturePositions
        case mapWork = 26, probeCount = 31, greenStrain = 34, stiffnessScale = 37
        case contributionsPerGroup = 41, attachmentWork

        static let scratch: [Word] = [
            .jacobian, .weightedJacobian, .splitProducts, .placement, .sampleTotals, .mapWork, .greenStrain, .attachmentWork,
        ]
    }

    private let instance: [UInt32]
    let front, placementOnly, cubatureAndLoadedPoints, observationPoints, values, finish: [UInt32]
    let products: [SIMD3<UInt32>]
    let productBlocks: [UInt32]
    let scratchWords: Int

    init(asset: SteelReducedAsset, dampingTime: Float, loadedPoints: [Int]) throws {
        let b = asset.header, n = b.dofs, p = b.cubature
        let tile = 64, block = 32
        func ceilDivide(_ count: Int, _ size: Int) -> Int { (count + size - 1) / size }
        let tilesA = ceilDivide(n, tile), tilesB = ceilDivide(n + 1, tile)
        let ldA = tilesA * tile, ldB = tilesB * tile, numBlocks = ceilDivide(12 * p, block)
        let residualTile = UInt64(1) << (n / tile)
        var blockMasks = [UInt64](repeating: 0, count: numBlocks)
        for k in 0..<numBlocks {
            for sample in (k * block / 12)...min(p - 1, ((k + 1) * block - 1) / 12) {
                blockMasks[k] |= asset.cubatureTiles[sample]
            }
        }
        var tiles: [(id: Int, blocks: [Int])] = []
        for row in 0..<tilesA {
            for column in row..<tilesB {
                let blocks = blockMasks.indices.filter {
                    blockMasks[$0] & (1 << row) != 0 && (blockMasks[$0] | residualTile) & (1 << column) != 0
                }
                if !blocks.isEmpty { tiles.append((row | (column << 16), blocks)) }
            }
        }
        let perSplit = max(1, min(0xffff, ceilDivide(tiles.reduce(0) { $0 + $1.blocks.count }, 80)))
        var workProducts = [SIMD3<UInt32>]()
        var blocks = [UInt32]()
        var splits = 1
        for tileWork in tiles {
            for (split, start) in stride(from: 0, to: tileWork.blocks.count, by: perSplit).enumerated() {
                let size = min(perSplit, tileWork.blocks.count - start)
                workProducts.append(SIMD3(UInt32(tileWork.id), UInt32(blocks.count + start), UInt32(size | (split << 16))))
                splits = max(splits, split + 1)
            }
            blocks.append(contentsOf: tileWork.blocks.map(UInt32.init))
        }

        var words = [UInt32](repeating: 0, count: 48)
        var used = 0
        func allocate(_ word: Word, _ count: Int) throws {
            guard used + ceilDivide(count, 64)*64 <= Int(UInt32.max) else {
                throw SteelReducedError.invalidAsset("solver scratch exceeds the GPU address range")
            }
            words[word.rawValue] = UInt32(used)
            used += ceilDivide(count, 64) * 64
        }
        let pairsPerGroup = 32 / max(3, b.order)
        words[Word.startCoordinates.rawValue] = UInt32(n)           // q at substep start
        words[Word.committedFrame.rawValue] = UInt32(2 * n)       // frame
        words[Word.terms.rawValue] = 1 | 2 | 8 | (dampingTime > 0 ? 4 : 0)
        words[Word.dampingTime.rawValue] = dampingTime.bitPattern
        words[Word.inertiaTarget.rawValue] = UInt32(p)           // inertia targets
        words[Word.appliedForce.rawValue] = UInt32(4 * p)       // forces
        try allocate(.jacobian, numBlocks * block * ldA)
        try allocate(.weightedJacobian, numBlocks * block * ldB)
        try allocate(.splitProducts, splits * ldA * ldB)
        try allocate(.placement, 18 + (12 + 12 * n + 114) * b.nodes + 16)
        try allocate(.sampleTotals, 4 * p)
        words[Word.jacobianStride.rawValue] = UInt32(ldA)
        words[Word.productStride.rawValue] = UInt32(ldB)
        words[Word.sampleRows.rawValue] = UInt32(numBlocks * block)
        words[Word.splits.rawValue] = UInt32(splits)
        words[Word.productTileColumns.rawValue] = UInt32(tilesB)
        words[Word.productTileRows.rawValue] = UInt32(tilesA)
        words[Word.cubaturePositions.rawValue] = 4                  // cubature positions in the output
        try allocate(.mapWork, b.pairs * (84 + 21 * b.order) * 4)
        words[Word.probeCount.rawValue] = UInt32(b.listed)
        try allocate(.greenStrain, 9 * p + 4)        // previous Green strain and evaluator counters
        words[Word.stiffnessScale.rawValue] = Float(1).bitPattern
        words[Word.contributionsPerGroup.rawValue] = UInt32(pairsPerGroup)
        if b.nodes > 1 { try allocate(.attachmentWork, b.nodes * (84 + 21 * b.order) * 4) }

        instance = words
        front = [UInt32.max] + stride(from: 0, to: b.pairs, by: pairsPerGroup).map { UInt32($0) }
        placementOnly = [UInt32.max - 1]
        cubatureAndLoadedPoints = (0..<p).map { UInt32($0) }
            + loadedPoints.map { UInt32(p + $0) }
        observationPoints = (p..<(p + b.listed)).map { UInt32($0) }
        values = stride(from: 0, to: p + b.listed, by: 32).map { UInt32($0) }
        let matrixChunks = ceilDivide(n, 16)
        finish = (0..<(matrixChunks * matrixChunks + ceilDivide(n, 32))).map { UInt32($0) }
        products = workProducts
        productBlocks = blocks
        scratchWords = used
    }

    func instanceWords(world: Int, stateStride: Int, inputStride: Int, systemStride: Int,
                       probeStride: Int, outputStride: Int) -> [UInt32] {
        var row = instance
        let stateBase = UInt32(world * stateStride), inputBase = UInt32(world * inputStride)
        row[Word.coordinates.rawValue] = stateBase
        row[Word.startCoordinates.rawValue] += stateBase
        row[Word.committedFrame.rawValue] += stateBase
        for word in [Word.inertiaStiffness, .inertiaTarget, .appliedForce] {
            row[word.rawValue] += inputBase
        }
        row[Word.system.rawValue] = UInt32(world * systemStride)
        row[Word.probeResults.rawValue] = UInt32(world * probeStride)
        row[Word.output.rawValue] = UInt32(world * outputStride)
        let scratchBase = UInt32(world * scratchWords)
        for word in Word.scratch { row[word.rawValue] += scratchBase }
        return row
    }
}
