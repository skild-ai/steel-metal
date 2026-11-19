import Foundation
import Metal
import simd

/// The colored step behind the interface every solver shares. A frame of an `advance` is a frame
/// of the step: its substeps go to the GPU as one submission, with contacts detected in the first.
extension ColoredSolver: SteelSolving {
    public var worldCount: Int { 1 }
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
            try checkCapacity()
            seconds += commands.gpuEndTime - commands.gpuStartTime
        }
        lastAdvanceGPUSeconds = seconds
    }

    public func download(into state: inout SteelState) {
        readJointState(coordinates: &state.q, rates: &state.qd)
        state.time = time
    }

    public func uploadControls(_ state: SteelState) throws {
        let inputs = [state.targetPos, state.targetVel, state.appliedTau]
        guard inputs.allSatisfy({ $0.count == jointDofCount && $0.allSatisfy(\.isFinite) }) else {
            throw SteelInputError.stateLayout
        }
        setJointForces(state.appliedTau)
        setDriveTargets(positions: state.targetPos, velocities: state.targetVel)
    }

    /// The step starts from the state its scene was packed with: an upload of that state resets
    /// it, and any other is refused.
    public func upload(_ state: SteelState) throws {
        reset()
        var packed = state
        readJointState(coordinates: &packed.q, rates: &packed.qd)
        let same =
            zip(packed.q, state.q).allSatisfy { abs($0 - $1) <= 1e-4 * max(1, abs($1)) }
            && zip(packed.qd, state.qd).allSatisfy { abs($0 - $1) <= 1e-4 * max(1, abs($1)) }
        guard same else {
            throw ColoredSceneError.unsupported(
                "an upload of a state other than the one its scene was packed with; pack the scene from that state")
        }
        try uploadControls(state)
        time = state.time
    }

    public func publishPoses(into target: SteelPoseTarget) {
        let positions = target.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = target.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for body in 0..<bodiesPerWorld {
            let frame = bodyFrame(body)
            positions[body] = SIMD4(frame.position, 0)
            rotations[body] = frame.orientation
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

    /// The iteration count changes in place where the scene allows it; the rest of the options
    /// are compiled into the kernels.
    public func setOptions(_ options: SteelOptions) -> Bool {
        guard options.velocityIterations == Int(scene.constants["VELITERS"] ?? 0) else { return false }
        if options.iterations != iterations {
            guard iterationsAreAdjustable else { return false }
            iterations = options.iterations
        }
        return true
    }

    public func setGravity(_ gravity: SIMD3<Float>) -> Bool {
        self.gravity = gravity
        return true
    }

    public var lastGPUTime: Double? { lastAdvanceGPUSeconds }
    public var peakRowDemand: Int { 0 }
    public var brokenClosureCount: Int { brokenClosures }
    public var contactPath: String { "contacts detected once per frame, on the GPU" }
}
