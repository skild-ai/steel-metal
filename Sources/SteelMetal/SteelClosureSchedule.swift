/// Dependency waves preserve the authored Gauss–Seidel order: closures that
/// share an articulation remain ordered; only commuting blocks run together.
/// Built once from immutable topology. Broken closures retain an inactive slot.
struct SteelClosureSchedule {
    var order: [Int32] = []
    var waveStart: [Int32] = [0]
    var worldWaveStart: [Int32] = [0]
    var parallelism = 1

    init(_ model: SteelModel) {
        guard !model.closureBodyA.isEmpty else { return }
        var owner = [Int](repeating: -1, count: model.bodyCount)
        for j in 0..<model.jointCount {
            let art = Int(model.jointArticulation[j])
            if model.articulationDofCount[art] > 0 {
                owner[Int(model.jointChild[j])] = art
            }
        }
        var lastWave = [Int](repeating: -1, count: model.articulationCount)
        for w in 0..<model.worldCount {
            var waves: [[Int32]] = []
            for c in Int(model.closureWorldStart[w])..<Int(model.closureWorldStart[w+1]) {
                let bodyA = Int(model.closureBodyA[c]), bodyB = Int(model.closureBodyB[c])
                let a = bodyA >= 0 ? owner[bodyA] : -1, b = owner[bodyB]
                let wave = max(a >= 0 ? lastWave[a] : -1, b >= 0 ? lastWave[b] : -1)+1
                while waves.count <= wave { waves.append([]) }
                waves[wave].append(Int32(c))
                if a >= 0 { lastWave[a] = wave }
                if b >= 0 { lastWave[b] = wave }
            }
            for wave in waves {
                parallelism = max(parallelism,min(8,wave.count))
                order.append(contentsOf: wave)
                waveStart.append(Int32(order.count))
            }
            worldWaveStart.append(Int32(waveStart.count-1))
        }
    }
}
