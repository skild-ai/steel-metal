import simd
import SteelCore
import SteelMetal

/// A body's state in Newton's conventions: the pose of the Newton body frame (not FPGS's principal
/// frame) and the COM velocity, both in world coordinates. This is what Newton's `body_q` /
/// `body_qd` hold.
public struct NewtonBodyState: Sendable, Equatable {
    public var position: F3
    public var rotation: Quat
    public var linearVelocity: F3
    public var angularVelocity: F3

    public init(position: F3, rotation: Quat, linearVelocity: F3, angularVelocity: F3) {
        self.position = position
        self.rotation = rotation
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
    }
}

/// A scene compiled into the FPGS solver model, with the maps back to the scene's Newton layout.
///
/// FPGS orders bodies articulation by articulation (child == joint index inside each) and world by
/// world; it may also rotate a body frame onto the inertia's principal axes. Everything a caller
/// compares against Newton therefore goes through the maps here (`newtonJointQ`, `newtonBodyStates`).
public struct CompiledScene {
    /// The compiled model. Mutable so a caller can adjust it (for example drive targets) before
    /// constructing a solver; the maps below assume its layout is kept.
    public var model: FPGSModel
    public var settings: CompiledSolverSettings
    public var options: FPGSOptions { settings.options }
    /// Newton's `articulated_contact_response`, passed to the solver constructors.
    public var articulatedContactResponse: FPGSArticulatedContactResponse {
        settings.articulatedContactResponse == "propagation" ? .propagation : .immediate
    }
    /// Newton's `solve_mode` with the response, validated by Newton's rule.
    public var configuration: FPGSSolverConfiguration {
        get throws {
            try FPGSSolverConfiguration(solveMode: settings.newtonSolveMode == "colored" ? .colored : .serial,
                                        articulatedContactResponse: articulatedContactResponse)
        }
    }
    /// Initial state: the scene's `joints.q` / `joints.qd` (or free-root twists) and drive targets.
    public let initialState: FPGSState
    /// Solver step: `1 / fps / substeps` seconds.
    public let dt: Double
    public let substeps: Int
    public let worldCount: Int
    /// Row and contact-pair capacity sized for this scene.
    public let capacity: FPGSCapacity
    /// Features that were not compiled exactly (lenient mode only; empty in strict mode).
    public let issues: [SceneCompileIssue]

    /// FPGS body (global) -> scene body.
    public let sceneBodyOfFPGSBody: [Int]
    /// Scene body -> FPGS body (global).
    public let fpgsBodyOfSceneBody: [Int]
    /// FPGS joint (global) -> scene joint; loop joints are closures and do not appear.
    public let sceneJointOfFPGSJoint: [Int]
    /// Scene coordinate -> FPGS coordinate, -1 for coordinates of loop joints.
    public let fpgsCoordOfSceneCoord: [Int]
    /// Scene dof -> FPGS dof, -1 for dofs of loop joints.
    public let fpgsDofOfSceneDof: [Int]
    /// World of every scene coordinate / dof (0 in a single-world scene).
    public let worldOfSceneCoord: [Int]
    public let worldOfSceneDof: [Int]
    /// Scene coordinates that are quaternion components, as (start, count 4) runs: compared up to sign.
    public let sceneQuaternionStarts: [Int]
    /// Per FPGS body: orientation of the FPGS (principal) body frame in the Newton body frame.
    public let principalRotation: [Quat]
    /// Per FPGS body: COM in the FPGS body frame.
    let fpgsCom: [F3]

    /// Newton `joint_q` (scene coordinate layout) from an FPGS state. Loop-joint coordinates are 0.
    public func newtonJointQ(_ state: FPGSState) -> [Float] {
        fpgsCoordOfSceneCoord.map { $0 >= 0 ? state.q[$0] : 0 }
    }

    /// Newton `joint_qd` (scene dof layout) from an FPGS state.
    public func newtonJointQd(_ state: FPGSState) -> [Float] {
        fpgsDofOfSceneDof.map { $0 >= 0 ? state.qd[$0] : 0 }
    }

    /// Writes Newton-layout coordinates and velocities into `state` for the scene coordinates/dofs of
    /// the selected worlds (all worlds when nil). Drive targets and applied forces are untouched.
    public func write(newtonJointQ q: [Float], jointQd qd: [Float], into state: inout FPGSState,
                      worlds: Set<Int>? = nil) {
        precondition(q.count == fpgsCoordOfSceneCoord.count && qd.count == fpgsDofOfSceneDof.count)
        for (i, c) in fpgsCoordOfSceneCoord.enumerated() where c >= 0 {
            if let worlds, !worlds.contains(worldOfSceneCoord[i]) { continue }
            state.q[c] = q[i]
        }
        for (i, d) in fpgsDofOfSceneDof.enumerated() where d >= 0 {
            if let worlds, !worlds.contains(worldOfSceneDof[i]) { continue }
            state.qd[d] = qd[i]
        }
    }

    /// Newton `body_q` / `body_qd` per scene body from FPGS body states
    /// (`FPGSCPUSolver.worldBodyStates`, whose linear velocity is at the body origin).
    public func newtonBodyStates(_ fpgs: [FPGSBodyState]) -> [NewtonBodyState] {
        precondition(fpgs.count == sceneBodyOfFPGSBody.count)
        var out = [NewtonBodyState](repeating: NewtonBodyState(position: .zero, rotation: Quat(real: 1, imag: .zero),
                                                               linearVelocity: .zero, angularVelocity: .zero),
                                    count: fpgsBodyOfSceneBody.count)
        for (b, s) in fpgs.enumerated() {
            let comWorld = s.pose.rotation.act(fpgsCom[b])
            let rotation = principalRotation[b].real == 1 && principalRotation[b].imag == .zero
                ? s.pose.rotation
                : (s.pose.rotation * principalRotation[b].inverse).normalized
            out[sceneBodyOfFPGSBody[b]] = NewtonBodyState(
                position: s.pose.position, rotation: rotation,
                linearVelocity: s.linearVelocity + simd_cross(s.angularVelocity, comWorld),
                angularVelocity: s.angularVelocity)
        }
        return out
    }
}
