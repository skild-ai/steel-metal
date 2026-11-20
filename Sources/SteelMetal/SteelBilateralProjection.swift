// Copyright (c) 2026 The Steel Metal Authors
// SPDX-License-Identifier: Apache-2.0

extension SteelCPUSolver {
    struct BilateralBlock {
        let world: Int
        let start: Int
        let width: Int
        let rows: [Int]
        let factor: [Float]

        func solve(_ rhs: inout [Float]) {
            let n = rows.count
            for i in 0..<n {
                for j in 0..<i { rhs[i] -= factor[i * n + j] * rhs[j] }
                rhs[i] /= factor[i * n + i]
            }
            for i in (0..<n).reversed() {
                for j in (i + 1)..<n { rhs[i] -= factor[j * n + i] * rhs[j] }
                rhs[i] /= factor[i * n + i]
            }
        }
    }

    /// Build the regularized Schur factor per articulation and correct the response of
    /// every row outside that bilateral block. Keep the bilateral rows in the sweep.
    func correctBilateralResponses() -> [BilateralBlock] {
        guard options.enableBilateralPreelimination else { return [] }
        var byArticulation = [[Int]](repeating: [], count: model.articulationCount)
        for world in 0..<model.worldCount {
            let r = rows[world]
            for i in 0..<r.count {
                guard r.type[i] == .bilateral || (options.bilateralPreeliminationIncludeMimics && r.type[i] == .mimic)
                else { continue }
                let width = Int(r.blockWidth[i][0])
                guard width > 0, r.blockWidth[i][1] == 0 else { continue }
                let offset = i * rowStride
                let norm = (0..<width).reduce(Float(0)) { $0 + r.J[offset + $1] * r.J[offset + $1] }
                guard norm > 1e-10 else { continue }
                byArticulation[articulationOfDof[Int(r.blockStart[i][0])]].append(i)
            }
        }

        var blocks: [BilateralBlock] = []
        for (art, selected) in byArticulation.enumerated() where !selected.isEmpty && !kinematicArticulations[art] {
            let n = selected.count
            let world = Int(model.articulationWorld[art])
            let r = rows[world]
            let width = Int(model.articulationDofCount[art])
            let start = Int(model.articulationDofStart[art])
            var factor = [Float](repeating: 0, count: n * n)
            for i in 0..<n {
                for j in 0...i {
                    let ji = selected[i] * rowStride, yj = selected[j] * rowStride
                    var value: Float = 0
                    for d in 0..<width { value += r.J[ji + d] * r.Y[yj + d] }
                    if i == j { value += 1e-3 * value + max(options.cfm, 1e-7) }
                    for k in 0..<j { value -= factor[i * n + k] * factor[j * n + k] }
                    factor[i * n + j] = i == j ? max(value, 1e-20).squareRoot() : value / factor[j * n + j]
                }
            }
            let block = BilateralBlock(world: world, start: start, width: width, rows: selected, factor: factor)
            blocks.append(block)
            for i in 0..<r.count where !selected.contains(i) {
                for slot in 0..<2 where Int(r.blockStart[i][slot]) == start && r.blockWidth[i][slot] > 0 {
                    let offset = i * rowStride + slot * blockDofs
                    var coupling = selected.map { row in
                        let base = row * rowStride
                        return (0..<width).reduce(Float(0)) { $0 + r.J[base + $1] * r.Y[offset + $1] }
                    }
                    if coupling.allSatisfy({ $0 == 0 }) { continue }
                    block.solve(&coupling)
                    for d in 0..<width {
                        var correction: Float = 0
                        for (k, row) in selected.enumerated() { correction += r.Y[row * rowStride + d] * coupling[k] }
                        r.Y[offset + d] -= correction
                        r.diag[i] -= r.J[offset + d] * correction
                    }
                }
            }
        }
        return blocks
    }

    /// Project only the predictor, with the position-sweep bias of each bilateral row.
    func projectBilateralVelocity(_ blocks: [BilateralBlock]) {
        for block in blocks {
            let r = rows[block.world]
            var residual = block.rows.map { row in
                let offset = row * rowStride
                return (0..<block.width).reduce(r.rhs[row]) { $0 + r.J[offset + $1] * vOut[block.start + $1] }
            }
            block.solve(&residual)
            for d in 0..<block.width {
                var correction: Float = 0
                for (k, row) in block.rows.enumerated() { correction += r.Y[row * rowStride + d] * residual[k] }
                vOut[block.start + d] -= correction
            }
        }
    }
}
