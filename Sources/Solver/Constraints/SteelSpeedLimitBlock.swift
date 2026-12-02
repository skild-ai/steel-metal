// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// Dual active-set projection. The inverse is the response matrix of the active
/// faces inverted, so a new impulse can leave the other active speeds fixed.
struct SteelSpeedLimitBlock {
    private var rows = SIMD8<Int>(repeating: 0)
    private var reaction = SIMD8<Float>.zero
    private var inverse = [SIMD8<Float>](repeating: .zero, count: 8)
    private var count = 0

    private mutating func release(_ k: Int) {
        count -= 1
        let last = count
        let pivot = inverse[k][k]
        for i in 0...last where i != k {
            for j in 0...last where j != k {
                inverse[i][j] -= inverse[i][k] * inverse[k][j] / pivot
            }
        }
        if k != last {
            for i in 0..<last where i != k {
                inverse[i][k] = inverse[last][i]
                inverse[k][i] = inverse[last][i]
            }
            inverse[k][k] = inverse[last][last]
            rows[k] = rows[last]
            reaction[k] = reaction[last]
        }
    }

    mutating func project(
        row: Int, correction: Float, diagonal: Float,
        cross: (Int, Int) -> Float, apply: (Int, Float) -> Void
    ) {
        if count == 8 { count = 0 }
        var remaining = correction
        var accumulated: Float = 0
        while true {
            var column = SIMD8<Float>.zero, direction = SIMD8<Float>.zero
            var pivot = diagonal
            for k in 0..<count { column[k] = cross(rows[k], row) }
            for k in 0..<count {
                for j in 0..<count { direction[k] += inverse[k][j] * column[j] }
                pivot -= column[k] * direction[k]
            }
            if !(pivot > 1e-5 * diagonal) {
                count = 0
                pivot = diagonal
            }
            var impulse = remaining / pivot, fraction: Float = 1
            var leaving: Int?
            for k in 0..<count {
                let withdrawn = direction[k] * impulse
                if withdrawn * reaction[k] > 0 {
                    let available = reaction[k] / withdrawn
                    if available < fraction {
                        fraction = available
                        leaving = k
                    }
                }
            }
            impulse *= fraction
            for k in 0..<count {
                let delta = -direction[k] * impulse
                reaction[k] += delta
                apply(rows[k], delta)
            }
            apply(row, impulse)
            accumulated += impulse
            if let leaving {
                remaining *= 1 - fraction
                release(leaving)
                continue
            }
            for k in 0..<count {
                for j in 0..<count { inverse[k][j] += direction[k] * direction[j] / pivot }
                inverse[k][count] = -direction[k] / pivot
                inverse[count][k] = inverse[k][count]
            }
            inverse[count][count] = 1 / pivot
            rows[count] = row
            reaction[count] = accumulated
            count += 1
            return
        }
    }
}
