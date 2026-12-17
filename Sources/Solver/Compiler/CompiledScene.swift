// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Collision
import Scene

/// A body's state in the description's conventions: the pose of the description's body frame (not
/// Steel's principal frame) and the COM velocity, both in world coordinates.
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

/// A description compiled into the Steel solver model, with the maps back to the description.
///
/// Steel orders bodies tree by tree (child == joint index inside each) and world by world; it may
/// also rotate a body frame onto the inertia's principal axes. Everything a caller compares
/// against the description therefore goes through the maps here (`jointQ`, `bodyStates`); names
/// resolve through `dofs(ofJoint:)` and `body(named:)`.
public struct CompiledScene {
    /// The compiled model. Mutable so a caller can adjust it (for example drive targets) before
    /// constructing a solver; the maps below assume its layout is kept.
    public var model: SteelModel
    /// Solver options: the description's, with the contact margin and free-body damping written.
    public var options: SteelOptions
    /// The authored schedule. Colored propagation uses a packed step.
    public let solveMode: SteelSolveMode
    public let articulatedContactResponse: SteelArticulatedContactResponse
    /// Schedule and articulated contact response requested by the scene.
    public var configuration: SteelSolverConfiguration {
        SteelSolverConfiguration(solveMode: solveMode, articulatedContactResponse: articulatedContactResponse)
    }
    /// Initial state: the joints' positions and velocities and the drive targets.
    public let initialState: SteelState
    /// Solver step, seconds: the frame duration divided into `substeps`.
    public let dt: Double
    public let substeps: Int
    public let worldCount: Int
    /// Row and contact-pair capacity sized for this scene.
    public var capacity: SteelCapacity
    /// Features that were not compiled exactly (lenient mode only; empty in strict mode). Front ends
    /// that convert another format first may prepend their own.
    public var issues: [SceneCompileIssue]

    /// Steel body (global) -> description body.
    public let sceneBodyOfSteelBody: [Int]
    /// Description body -> Steel body (global).
    public let steelBodyOfSceneBody: [Int]
    /// Steel joint (global) -> description joint; loop closures do not appear.
    public let sceneJointOfSteelJoint: [Int]
    /// Description coordinate -> Steel coordinate, -1 for coordinates of loop closures.
    public let steelCoordOfSceneCoord: [Int]
    /// Description dof -> Steel dof, -1 for dofs of loop closures.
    public let steelDofOfSceneDof: [Int]
    /// Source slots belonging to loop joints have no independent dynamics.
    let closureCoordinates, closureRates: [Int: Float]
    /// World of every description coordinate / dof.
    public let worldOfSceneCoord: [Int]
    public let worldOfSceneDof: [Int]
    /// Description coordinates that start a quaternion (4 components, compared up to sign).
    public let sceneQuaternionStarts: [Int]
    /// Per Steel body: orientation of the Steel (principal) body frame in the description body frame.
    public let principalRotation: [Quat]
    /// The collision scene bound to the model's bodies, when contacts come from SteelCollision's
    /// producer (`SceneContactSource`); nil when the built-in narrow phase generates them. With a
    /// binding the model has no built-in shapes or ground: every solver step takes its contacts
    /// from a producer made by `contacts.makeCPUProducer()` (CPU solver) or
    /// `makeGPUProducer(maxPairsPerBody:)` (Metal), fed the Steel body poses through
    /// `contacts.bodyTargets` (`SteelCPUSolver.bodyPoseStream`). `model.contactBodyOfShape` maps
    /// the binding's template colliders to the model's bodies.
    public let contacts: RigidContactBinding?
    /// Where this scene's contacts come from: `.builtIn` or `.producer`.
    public var contactSource: SceneContactSource { contacts == nil ? .builtIn : .producer }
    /// Description joint and body names.
    public let jointNames: [String]
    public let bodyNames: [String]
    /// Start of each description joint's dofs, plus the total.
    let sceneDofStarts: [Int]
    /// Per Steel body: COM in the Steel body frame.
    let steelCom: [F3]

    // MARK: Names

    /// The per-world Steel dofs of the joint called `name` (world 0's joint), as controllers address
    /// them (`ControlCommands.setTargetPosition(_:world:dof:)`); nil for an unknown name or a loop
    /// closure.
    public func dofs(ofJoint name: String) -> [Int]? {
        guard let j = jointNames.firstIndex(of: name) else { return nil }
        let dofs = (sceneDofStarts[j]..<sceneDofStarts[j + 1]).map { steelDofOfSceneDof[$0] }
        return dofs.allSatisfy({ $0 >= 0 }) ? dofs : nil
    }

    /// The single dof of a revolute or prismatic joint called `name`.
    public func dof(ofJoint name: String) -> Int? {
        guard let dofs = dofs(ofJoint: name), dofs.count == 1 else { return nil }
        return dofs[0]
    }

    /// The Steel body (world 0) of the body called `name`.
    public func body(named name: String) -> Int? {
        bodyNames.firstIndex(of: name).map { steelBodyOfSceneBody[$0] }
    }

    // MARK: Layout maps

    /// Joint coordinates in the authored layout. Loop-only slots retain their source values.
    public func jointQ(_ state: SteelState) -> [Float] {
        steelCoordOfSceneCoord.enumerated().map { i, c in c >= 0 ? state.q[c] : closureCoordinates[i, default: 0] }
    }

    /// Joint velocities in the description's dof layout from an Steel state.
    public func jointQd(_ state: SteelState) -> [Float] {
        steelDofOfSceneDof.enumerated().map { i, d in d >= 0 ? state.qd[d] : closureRates[i, default: 0] }
    }

    /// Writes description-layout coordinates and velocities into `state` for the coordinates/dofs of
    /// the selected worlds (all worlds when nil). Drive targets and applied forces are untouched.
    public func write(
        jointQ q: [Float], jointQd qd: [Float], into state: inout SteelState,
        worlds: Set<Int>? = nil
    ) {
        precondition(q.count == steelCoordOfSceneCoord.count && qd.count == steelDofOfSceneDof.count)
        for (i, c) in steelCoordOfSceneCoord.enumerated() where c >= 0 {
            if let worlds, !worlds.contains(worldOfSceneCoord[i]) { continue }
            state.q[c] = q[i]
        }
        for (i, d) in steelDofOfSceneDof.enumerated() where d >= 0 {
            if let worlds, !worlds.contains(worldOfSceneDof[i]) { continue }
            state.qd[d] = qd[i]
        }
    }

    /// Description body states from Steel body states (`SteelCPUSolver.worldBodyStates`, whose
    /// linear velocity is at the body origin).
    public func bodyStates(_ steel: [SteelBodyState]) -> [SceneBodyState] {
        precondition(steel.count == sceneBodyOfSteelBody.count)
        var out = [SceneBodyState](
            repeating: SceneBodyState(
                position: .zero, rotation: Quat(real: 1, imag: .zero),
                linearVelocity: .zero, angularVelocity: .zero),
            count: steelBodyOfSceneBody.count)
        for (b, s) in steel.enumerated() {
            let comWorld = s.pose.rotation.act(steelCom[b])
            out[sceneBodyOfSteelBody[b]] = SceneBodyState(
                position: s.pose.position, rotation: descriptionFramePose(s.pose, steelBody: b).rotation,
                linearVelocity: s.linearVelocity + simd_cross(s.angularVelocity, comWorld),
                angularVelocity: s.angularVelocity)
        }
        return out
    }

    /// The world pose of a description body frame from its Steel body pose (`SteelCPUSolver.worldPoses`):
    /// what a renderer attaches description-frame visuals to.
    public func descriptionFramePose(_ pose: Transform, steelBody b: Int) -> Transform {
        let r = principalRotation[b]
        guard !(r.real == 1 && r.imag == .zero) else { return pose }
        return Transform(position: pose.position, rotation: (pose.rotation * r.inverse).normalized)
    }
}

extension CompiledScene {
    public struct Outcome {
        /// Frames simulated (the frame that went non-finite, when `finite` is false).
        public var frames: Int
        public var finite: Bool
        /// Largest |qd| entry at the end.
        public var peakSpeed: Float
        public var state: SteelState
    }

    /// Simulates `frames` frames of `substeps` solver steps.
    public func run(frames: Int, on backend: SteelBackend) throws -> Outcome {
        var capacity = self.capacity
        var state = initialState
        func makeSolver() throws -> any SteelSolving {
            try backend.makeSolver(
                model: model, state: state, options: options, capacity: capacity,
                mode: solveMode, contacts: contacts, articulatedContactResponse: articulatedContactResponse,
                frameDuration: Float(dt * Double(substeps)), substeps: substeps)
        }
        var solver = try makeSolver()
        for frame in 0..<frames {
            var attempts = 0
            while true {
                do {
                    try solver.advance(frames: 1, substeps: substeps, dt: Float(dt))
                    break
                } catch {
                    guard let next = capacity.grown(for: error), attempts < 6 else { throw error }
                    attempts += 1
                    capacity = next
                    solver = try makeSolver()
                }
            }
            solver.download(into: &state)
            let finite = state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite)
            if !finite {
                return Outcome(frames: frame + 1, finite: false, peakSpeed: .nan, state: state)
            }
        }
        let peak = state.qd.map(abs).max() ?? 0
        return Outcome(frames: frames, finite: true, peakSpeed: peak, state: state)
    }
}
