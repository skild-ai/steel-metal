import simd
import SteelCollision
import SteelCore
import SteelMetal

/// A body's state in the description's conventions: the pose of the description's body frame (not
/// FPGS's principal frame) and the COM velocity, both in world coordinates.
public struct SceneBodyState: Sendable, Equatable {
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

/// A description compiled into the FPGS solver model, with the maps back to the description.
///
/// FPGS orders bodies tree by tree (child == joint index inside each) and world by world; it may
/// also rotate a body frame onto the inertia's principal axes. Everything a caller compares
/// against the description therefore goes through the maps here (`jointQ`, `bodyStates`); names
/// resolve through `dofs(ofJoint:)` and `body(named:)`.
public struct CompiledScene {
    /// The compiled model. Mutable so a caller can adjust it (for example drive targets) before
    /// constructing a solver; the maps below assume its layout is kept.
    public var model: FPGSModel
    /// Solver options: the description's, with the contact margin and free-body damping written.
    public var options: FPGSOptions
    public let solveMode: FPGSSolveMode
    public let articulatedContactResponse: FPGSArticulatedContactResponse
    /// The solve mode with the response, validated.
    public var configuration: FPGSSolverConfiguration {
        get throws {
            try FPGSSolverConfiguration(solveMode: solveMode, articulatedContactResponse: articulatedContactResponse)
        }
    }
    /// Initial state: the joints' positions and velocities and the drive targets.
    public let initialState: FPGSState
    /// Solver step, seconds: the frame duration divided into `substeps`.
    public let dt: Double
    public let substeps: Int
    public let worldCount: Int
    /// Row and contact-pair capacity sized for this scene.
    public let capacity: FPGSCapacity
    /// Features that were not compiled exactly (lenient mode only; empty in strict mode). Front ends
    /// that convert another format first may prepend their own.
    public var issues: [SceneCompileIssue]

    /// FPGS body (global) -> description body.
    public let sceneBodyOfFPGSBody: [Int]
    /// Description body -> FPGS body (global).
    public let fpgsBodyOfSceneBody: [Int]
    /// FPGS joint (global) -> description joint; loop closures do not appear.
    public let sceneJointOfFPGSJoint: [Int]
    /// Description coordinate -> FPGS coordinate, -1 for coordinates of loop closures.
    public let fpgsCoordOfSceneCoord: [Int]
    /// Description dof -> FPGS dof, -1 for dofs of loop closures.
    public let fpgsDofOfSceneDof: [Int]
    /// World of every description coordinate / dof.
    public let worldOfSceneCoord: [Int]
    public let worldOfSceneDof: [Int]
    /// Description coordinates that start a quaternion (4 components, compared up to sign).
    public let sceneQuaternionStarts: [Int]
    /// Per FPGS body: orientation of the FPGS (principal) body frame in the description body frame.
    public let principalRotation: [Quat]
    /// The collision scene bound to the model's bodies, when contacts come from SteelCollision's
    /// producer (`SceneContactSource`); nil when the built-in narrow phase generates them. With a
    /// binding the model has no built-in shapes or ground: every solver step takes its contacts
    /// from a producer made by `contacts.makeCPUProducer()` (CPU solver) or
    /// `makeGPUProducer(maxPairsPerBody:)` (Metal), fed the FPGS body poses through
    /// `contacts.bodyTargets` (`FPGSCPUSolver.bodyPoseStream`). `model.contactBodyOfShape` maps
    /// the binding's template colliders to the model's bodies.
    public let contacts: RigidContactBinding?
    /// Where this scene's contacts come from: `.builtIn` or `.producer`.
    public var contactSource: SceneContactSource { contacts == nil ? .builtIn : .producer }
    /// Description joint and body names.
    public let jointNames: [String]
    public let bodyNames: [String]
    /// Start of each description joint's dofs, plus the total.
    let sceneDofStarts: [Int]
    /// Per FPGS body: COM in the FPGS body frame.
    let fpgsCom: [F3]

    // MARK: Names

    /// The per-world FPGS dofs of the joint called `name` (world 0's joint), as controllers address
    /// them (`ControlCommands.setTargetPosition(_:world:dof:)`); nil for an unknown name or a loop
    /// closure.
    public func dofs(ofJoint name: String) -> [Int]? {
        guard let j = jointNames.firstIndex(of: name) else { return nil }
        let dofs = (sceneDofStarts[j]..<sceneDofStarts[j + 1]).map { fpgsDofOfSceneDof[$0] }
        return dofs.allSatisfy({ $0 >= 0 }) ? dofs : nil
    }

    /// The single dof of a revolute or prismatic joint called `name`.
    public func dof(ofJoint name: String) -> Int? {
        guard let dofs = dofs(ofJoint: name), dofs.count == 1 else { return nil }
        return dofs[0]
    }

    /// The FPGS body (world 0) of the body called `name`.
    public func body(named name: String) -> Int? {
        bodyNames.firstIndex(of: name).map { fpgsBodyOfSceneBody[$0] }
    }

    // MARK: Layout maps

    /// Joint coordinates in the description's layout from an FPGS state. Loop-closure coordinates
    /// are 0.
    public func jointQ(_ state: FPGSState) -> [Float] {
        fpgsCoordOfSceneCoord.map { $0 >= 0 ? state.q[$0] : 0 }
    }

    /// Joint velocities in the description's dof layout from an FPGS state.
    public func jointQd(_ state: FPGSState) -> [Float] {
        fpgsDofOfSceneDof.map { $0 >= 0 ? state.qd[$0] : 0 }
    }

    /// Writes description-layout coordinates and velocities into `state` for the coordinates/dofs of
    /// the selected worlds (all worlds when nil). Drive targets and applied forces are untouched.
    public func write(jointQ q: [Float], jointQd qd: [Float], into state: inout FPGSState,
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

    /// Description body states from FPGS body states (`FPGSCPUSolver.worldBodyStates`, whose
    /// linear velocity is at the body origin).
    public func bodyStates(_ fpgs: [FPGSBodyState]) -> [SceneBodyState] {
        precondition(fpgs.count == sceneBodyOfFPGSBody.count)
        var out = [SceneBodyState](repeating: SceneBodyState(position: .zero, rotation: Quat(real: 1, imag: .zero),
                                                             linearVelocity: .zero, angularVelocity: .zero),
                                   count: fpgsBodyOfSceneBody.count)
        for (b, s) in fpgs.enumerated() {
            let comWorld = s.pose.rotation.act(fpgsCom[b])
            out[sceneBodyOfFPGSBody[b]] = SceneBodyState(
                position: s.pose.position, rotation: descriptionFramePose(s.pose, fpgsBody: b).rotation,
                linearVelocity: s.linearVelocity + simd_cross(s.angularVelocity, comWorld),
                angularVelocity: s.angularVelocity)
        }
        return out
    }

    /// The world pose of a description body frame from its FPGS body pose (`FPGSCPUSolver.worldPoses`):
    /// what a renderer attaches description-frame visuals to.
    public func descriptionFramePose(_ pose: Transform, fpgsBody b: Int) -> Transform {
        let r = principalRotation[b]
        guard !(r.real == 1 && r.imag == .zero) else { return pose }
        return Transform(position: pose.position, rotation: (pose.rotation * r.inverse).normalized)
    }
}
