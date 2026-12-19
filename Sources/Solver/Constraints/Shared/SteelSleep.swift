// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

extension SteelMetalSolver {
    /// Keep the selected bodies awake for at least this many steps. Call between completed runs.
    public func wake(bodies: [Int], holdSteps: Int = 8) {
        guard options.sleepEnabled else { return }
        let state = bSleepState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        let quietPoses = bSleepQuietPose.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let requested = Set(bodies)
        let owners = Set(model.jointChild.indices.compactMap { joint in
            requested.contains(Int(model.jointChild[joint])) ? Int(model.jointArticulation[joint]) : nil
        })
        let roots = Set(owners.compactMap { asleep[$0] != 0 ? state[$0].z : nil })
        for art in 0..<model.articulationCount where owners.contains(art) || (asleep[art] != 0 && roots.contains(state[art].z)) {
            state[art].x = 0
            state[art].y = max(state[art].y, UInt32(clamping: holdSteps))
            asleep[art] = 0
            for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                quietPoses[2 * Int(model.jointChild[j])] = .zero
            }
        }
    }

    /// One flag per body in model order, read after the last GPU step completes.
    public var bodyAwake: [Bool] {
        var result = Array(repeating: true, count: model.bodyCount)
        guard options.sleepEnabled else { return result }
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        for j in model.jointChild.indices {
            result[Int(model.jointChild[j])] = asleep[Int(model.jointArticulation[j])] == 0
        }
        return result
    }

    public var sleepingArticulationCount: Int {
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<model.articulationCount).count { asleep[$0] != 0 }
    }
}
