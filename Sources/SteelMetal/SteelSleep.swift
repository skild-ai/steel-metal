import SteelCore

extension SteelMetalSolver {
    /// Keep the selected bodies awake for at least this many steps. Call between completed runs.
    public func wake(bodies: [Int], holdSteps: Int = 8) {
        guard options.sleepEnabled else { return }
        let state = bSleepState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        for body in bodies where model.jointArticulation.indices.contains(body) {
            let art = Int(model.jointArticulation[body])
            guard (0..<model.articulationCount).contains(art) else { continue }
            state[art].x = 0
            state[art].y = max(state[art].y, UInt32(clamping: holdSteps))
            asleep[art] = 0
        }
    }

    public var sleepingArticulationCount: Int {
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<model.articulationCount).count { asleep[$0] != 0 }
    }
}
