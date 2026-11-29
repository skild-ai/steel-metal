import Metal

/// The evaluator's GPU work lists and scratch offsets, prepared once per asset.
struct ReducedPlan {
    let instance: [UInt32]
    let front, placementOnly, cubatureAndLoadedPoints, observationPoints, values, finish: [SIMD2<UInt32>]
    let products: [SIMD4<UInt32>]
    let productBlocks: [UInt32]
    let scratchWords: Int

    init(asset: SteelReducedAsset, dampingPerStep: Float, loadedPoints: [Int]) throws {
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
        var workProducts = [SIMD4<UInt32>]()
        var blocks = [UInt32]()
        var splits = 1
        for tileWork in tiles {
            for (split, start) in stride(from: 0, to: tileWork.blocks.count, by: perSplit).enumerated() {
                let size = min(perSplit, tileWork.blocks.count - start)
                workProducts.append(SIMD4(0, UInt32(tileWork.id), UInt32(blocks.count + start), UInt32(size | (split << 16))))
                splits = max(splits, split + 1)
            }
            blocks.append(contentsOf: tileWork.blocks.map(UInt32.init))
        }

        // The words mirror IT_ in Evaluate.metal. Buffers use 32-bit word offsets.
        var words = [UInt32](repeating: 0, count: 48)
        var used = 0
        func allocate(_ word: Int, _ count: Int) throws {
            guard used + ceilDivide(count, 64)*64 <= Int(UInt32.max) else {
                throw SteelReducedError.invalidAsset("solver scratch exceeds the GPU address range")
            }
            words[word] = UInt32(used)
            used += ceilDivide(count, 64) * 64
        }
        let pairsPerGroup = 32 / max(3, b.order)
        words[2] = UInt32(n)           // q at substep start
        words[3] = UInt32(2 * n)       // frame
        words[4] = 1 | 2 | 8 | (dampingPerStep > 0 ? 4 : 0)
        words[5] = dampingPerStep.bitPattern
        words[7] = UInt32(p)           // inertia targets
        words[8] = UInt32(4 * p)       // forces
        try allocate(12, numBlocks * block * ldA)
        try allocate(13, numBlocks * block * ldB)
        try allocate(14, splits * ldA * ldB)
        try allocate(15, 18 + (12 + 12 * n + 114) * b.nodes + 16)
        try allocate(16, 4 * p)
        words[17] = UInt32(ldA)
        words[18] = UInt32(ldB)
        words[19] = UInt32(numBlocks * block)
        words[20] = UInt32(splits)
        words[22] = UInt32(tilesB)
        words[23] = UInt32(tilesA)
        words[24] = 4                  // cubature positions in the output
        try allocate(26, b.pairs * (84 + 21 * b.order) * 4)
        words[27] = UInt32.max
        words[31] = UInt32(b.listed)
        try allocate(34, 9 * p + 4)        // previous Green strain and evaluator counters
        words[35] = UInt32.max
        words[36] = 1
        words[37] = Float(1).bitPattern
        words[41] = UInt32(pairsPerGroup)
        if b.nodes > 1 { try allocate(42, b.nodes * (84 + 21 * b.order) * 4) }

        instance = words
        front = [SIMD2(0, UInt32.max)] + stride(from: 0, to: b.pairs, by: pairsPerGroup).map { SIMD2(0, UInt32($0)) }
        placementOnly = [SIMD2(0, UInt32.max - 1)]
        cubatureAndLoadedPoints = (0..<p).map { SIMD2(0, UInt32($0)) }
            + loadedPoints.map { SIMD2(0, UInt32(p + $0)) }
        observationPoints = (p..<(p + b.listed)).map { SIMD2(0, UInt32($0)) }
        values = stride(from: 0, to: p + b.listed, by: 32).map { SIMD2(0, UInt32($0)) }
        let matrixChunks = ceilDivide(n, 16)
        finish = (0..<(matrixChunks * matrixChunks + ceilDivide(n, 32))).map { SIMD2(0, UInt32($0)) }
        products = workProducts
        productBlocks = blocks
        scratchWords = used
    }
}
