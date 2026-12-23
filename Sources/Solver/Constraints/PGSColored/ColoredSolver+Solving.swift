// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene

/// Each frame submits its substeps together. Independent worlds use a world-major host layout.
extension ColoredSolver: SteelSolving {
    public var worldCount: Int { batchWorlds }
    public var bodiesPerWorld: Int { scene.sharedBodyCount }

    public func advance(frames: Int, substeps count: Int, dt: Float) throws {
        guard (1...ColoredScenePacker.Capacity.substeps).contains(count), frames >= 0 else {
            throw ColoredSolverError.scene("invalid frame or substep count")
        }
        try steelValidateTimeStep(dt)
        substeps = count
        frameDuration = Double(count) * Double(dt)
        var seconds = 0.0
        for _ in 0..<frames {
            let commands = try step()
            commands.waitUntilCompleted()
            if let error = commands.error { throw error }
            try checkStepCapacity()
            seconds += commands.gpuEndTime - commands.gpuStartTime
        }
        lastAdvanceGPUSeconds = seconds
    }

    public func download(into state: inout SteelState) {
        for world in 0..<worldCount {
            readJointState(coordinates: &state.q, rates: &state.qd, world: world,
                           coordinateOffset: world * jointCoordinateCount, rateOffset: world * jointDofCount)
        }
        state.time = time
    }

    private func validateControls(_ state: SteelState) throws {
        guard state.bodyWrenches.isEmpty || state.bodyWrenches.count == 6 * bodiesPerWorld * worldCount else {
            throw SteelInputError.stateLayout
        }
        if let i = state.bodyWrenches.firstIndex(where: { !$0.isFinite }) {
            throw SteelInputError.nonFiniteValue(field: "bodyWrenches", index: i)
        }
        let inputs = [state.targetPos, state.targetVel, state.appliedTau]
        guard inputs.allSatisfy({ $0.count == worldCount * jointDofCount && $0.allSatisfy(\.isFinite) }) else {
            throw SteelInputError.stateLayout
        }
    }

    public func uploadControls(_ state: SteelState) throws {
        try validateControls(state)
        writeControls(state)
    }

    private func writeControls(_ state: SteelState) {
        for world in 0..<worldCount {
            let range = world * jointDofCount..<(world + 1) * jointDofCount
            setJointForces(state.appliedTau[range], bodyWrenches: state.bodyWrenches, world: world)
            setDriveTargets(positions: state.targetPos[range], velocities: state.targetVel[range], world: world)
        }
        hadBodyWrenches = !state.bodyWrenches.isEmpty
    }

    /// The step starts from the state its scene was packed with: an upload of that state resets
    /// it, and any other is refused.
    public func upload(_ state: SteelState) throws {
        guard state.q.count == worldCount * jointCoordinateCount, state.qd.count == worldCount * jointDofCount else {
            throw SteelInputError.stateLayout
        }
        try validateControls(state)
        func matches(_ values: [Float], initial: [Float]) -> Bool {
            for world in 0..<worldCount {
                let start = world * initial.count
                for (i, value) in initial.enumerated() {
                    let incoming = values[start + i]
                    guard incoming.isFinite, abs(value - incoming) <= 1e-4 * max(1, abs(incoming)) else { return false }
                }
            }
            return true
        }
        guard state.time.isFinite, matches(state.q, initial: initialCoordinates), matches(state.qd, initial: initialRates) else {
            throw ColoredSceneError.unsupported(
                "an upload of a state other than the one its scene was packed with; pack the scene from that state")
        }
        reset()
        writeControls(state)
        time = state.time
    }

    public func publishPoses(into target: SteelPoseTarget) {
        let positions = target.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = target.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        precondition(target.posesPerWorld >= bodiesPerWorld)
        let slots = min(target.positions.length, target.rotations.length) / MemoryLayout<SIMD4<Float>>.stride
        precondition(target.posesPerWorld <= slots / worldCount)
        for world in 0..<worldCount {
            let start = world * target.posesPerWorld
            for body in 0..<bodiesPerWorld {
                let frame = bodyFrame(body, world: world)
                positions[start + body] = SIMD4(frame.position, 0)
                rotations[start + body] = frame.orientation
            }
        }
    }

    /// The step applies a pull itself, on the GPU.
    public func setPull(_ pull: SteelPull?) -> Bool {
        if let pull {
            guard (0..<scene.bodyCount).contains(pull.body) else { return false }
            setPick(body: pull.body, localPoint: pull.localPoint, target: pull.target)
        } else {
            releasePick()
        }
        return true
    }

    /// Change the iteration count and runtime contact impedance options for adjustable scenes.
    public func setOptions(_ options: SteelOptions) -> Bool {
        if options.closureWarmStart && (scene.constants["NPIN"] ?? 0) > 0 { return false }
        if options.contactSurfaceNormalVelocity { return false }
        guard options.velocityIterations == Int(scene.constants["VELITERS"] ?? 0) else { return false }
        guard options.scaleSaturatedDrives == runtimeOptions.scaleSaturatedDrives else { return false }
        let hertz = options.contactHertz ?? 0
        guard hertz.isFinite, hertz >= 0,
              options.contactDampingRatio.isFinite, options.contactDampingRatio >= 0 else { return false }
        if hertz > 0 {
            let hasCompliance = (scene.constants["COMPL"] ?? 0) != 0
            let hasAdhesion = (scene.constants["ADHESION"] ?? 0) != 0
            let hasCoupledFriction = (scene.constants["FMODE"] ?? 0) != 0
            if hasCompliance || hasAdhesion || hasCoupledFriction { return false }
        }
        do {
            try setIterations(options.iterations)
            runtimeOptions.contactHertz = options.contactHertz
            runtimeOptions.contactDampingRatio = options.contactDampingRatio
            return true
        } catch { return false }
    }

    public func setGravity(_ gravity: SIMD3<Float>) -> Bool {
        do {
            try setWorldGravity([gravity])
            return true
        } catch { return false }
    }

    public var lastGPUTime: Double? { lastAdvanceGPUSeconds }
    public var peakRowDemand: Int { 0 }
    public var brokenClosureCount: Int { brokenClosures }
    public var contactPath: String {
        if detectsContactsEverySubstep { return "contacts detected every substep, on the GPU" }
        if let slack = detectionSlack, slack > 0 {
            return "GPU contacts refreshed each frame and when motion deviates by more than \(slack) body radii"
        }
        return "contacts detected once per frame, on the GPU"
    }
}
