import Foundation
import Metal
import SteelCore
import simd

/// Quiescence: stop simulating articulations that have held still.
///
/// A dense manipulation scene spends most of its time with almost every body
/// resting on a support while one or two move. Those resting bodies still
/// cost a contact pair, its rows and a solve every substep. Sleeping removes
/// all of that: the integrator skips the articulation, and any pair whose
/// dynamic sides are all asleep is dropped before it is uploaded, so it never
/// reaches the row builder.
///
/// Scope is deliberately narrow. Only a single-body free articulation, a
/// free rigid body, is eligible. An articulated mechanism keeps running, so
/// this cannot quietly freeze a robot mid-motion.
///
/// Waking is the caller's responsibility wherever contact cannot express it.
/// A prescribed body carries no articulation, so a gripper closing on a
/// sleeping part is invisible to the contact graph; the application knows
/// where its kinematic geometry is and calls ``wake(bodies:)``.
extension SteelMetalSolver {
    /// Articulations that are single-body and free-rooted, the only ones
    /// eligible to sleep.
    private func prepareSleepStorage() {
        guard sleepQuiet.count != model.articulationCount else { return }
        sleepQuiet = [Int32](repeating: 0, count: model.articulationCount)
        sleeping = [Bool](repeating: false, count: model.articulationCount)
        sleepHold = [Int32](repeating: 0, count: model.articulationCount)
        sleepEligible = (0..<model.articulationCount).map { art in
            let start = Int(model.articulationDofStart[art])
            let end = Int(model.articulationDofStart[art + 1])
            return end - start == 6 && model.articulationRootIsFree(art)
        }
    }

    /// Keep these bodies awake, and wake them if they are asleep. The hold
    /// lapses on its own so a part set back down can settle again.
    public func wake(bodies: [Int], holdSteps: Int = 8) {
        guard options.sleepEnabled else { return }
        prepareSleepStorage()
        var changed = false
        for body in bodies {
            guard body >= 0, body < model.jointArticulation.count else { continue }
            let art = Int(model.jointArticulation[body])
            guard art >= 0, art < sleeping.count else { continue }
            sleepHold[art] = Int32(max(Int(sleepHold[art]), holdSteps))
            sleepQuiet[art] = 0
            if sleeping[art] {
                sleeping[art] = false
                changed = true
            }
        }
        if changed { publishSleepFlags() }
    }

    public var sleepingArticulationCount: Int { sleeping.reduce(0) { $0 + ($1 ? 1 : 0) } }

    /// True when every dynamic side of this pair is asleep, so the pair can
    /// be dropped: no side of it can move this step.
    func pairIsDormant(_ bodyA: Int32, _ bodyB: Int32) -> Bool {
        guard options.sleepEnabled, !sleeping.isEmpty else { return false }
        var sawDynamic = false
        for body in [bodyA, bodyB] where body >= 0 {
            let art = Int(model.jointArticulation[Int(body)])
            guard art >= 0, art < sleeping.count else { return false }
            sawDynamic = true
            if !sleeping[art] { return false }
        }
        return sawDynamic
    }

    /// Recompute sleep from this substep's measured velocities and contact
    /// graph. Called after the pairs are known; the resulting state governs
    /// the next substep, so a body is never culled in the same step that it
    /// first looked still.
    func updateSleep(pairArticulations: [(Int, Int)], counts: [Int]) {
        guard options.sleepEnabled else {
            if !sleeping.isEmpty, sleeping.contains(true) {
                sleeping = [Bool](repeating: false, count: sleeping.count)
                publishSleepFlags()
            }
            return
        }
        prepareSleepStorage()
        let qd = bQd.contents().assumingMemoryBound(to: Float.self)
        let capacity = bQd.length / MemoryLayout<Float>.stride
        for art in 0..<model.articulationCount {
            guard sleepEligible[art] else {
                sleepQuiet[art] = 0
                continue
            }
            if sleepHold[art] > 0 {
                sleepHold[art] -= 1
                sleepQuiet[art] = 0
                continue
            }
            let start = Int(model.articulationDofStart[art])
            guard start + 6 <= capacity else {
                sleepQuiet[art] = 0
                continue
            }
            var linear: Float = 0, angular: Float = 0
            for axis in 0..<3 {
                linear = max(linear, abs(qd[start + axis]))
                angular = max(angular, abs(qd[start + 3 + axis]))
            }
            let still =
                linear <= options.sleepLinearSpeed
                && angular <= options.sleepAngularSpeed
            sleepQuiet[art] = still ? sleepQuiet[art] + 1 : 0
        }

        var next = (0..<model.articulationCount).map {
            sleepEligible[$0] && Int(sleepQuiet[$0]) >= options.sleepSteps
        }
        // A pair with one side moving wakes the other, and that wake
        // propagates through the pile until nothing changes. Without the
        // fixpoint a body could sleep while resting on a body that is
        // itself about to be pushed out from under it.
        var settled = false
        while !settled {
            settled = true
            for pair in pairArticulations.indices where counts[pair] > 0 {
                let (a, b) = pairArticulations[pair]
                guard a >= 0, b >= 0, next[a] != next[b] else { continue }
                next[a] = false
                next[b] = false
                settled = false
            }
        }
        guard next != sleeping else { return }
        sleeping = next
        publishSleepFlags()
    }

    func publishSleepFlags() {
        let flags = bArtAsleep.contents().assumingMemoryBound(to: UInt8.self)
        for art in 0..<min(sleeping.count, bArtAsleep.length) {
            flags[art] = sleeping[art] ? 1 : 0
        }
    }
}

extension SteelModel {
    /// Whether this articulation's root joint is a free joint, which makes a
    /// single-body articulation an unconstrained rigid body.
    func articulationRootIsFree(_ art: Int) -> Bool {
        let start = Int(articulationJointStart[art])
        guard start < jointType.count else { return false }
        return jointType[start] == SteelJointType.free.rawValue
    }
}
