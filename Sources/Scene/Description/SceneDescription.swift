// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// A rigid multibody scene in this repository's own terms: bodies, joints with their degrees of
/// freedom, drives and limits, collision shapes with local poses and materials, filters, visuals,
/// worlds and solver settings. `SceneCompiler` turns it into the solver model and, when needed,
/// the collision producer's inputs. The importers (`SteelAssets`: URDF, MJCF, USD) build one; so
/// can a script, field by field.
///
/// Conventions: SI units, +Z up, quaternions as `simd_quatd` (real part separate). A body's frame
/// is its origin frame (not its centre of mass); joints follow
/// `X_world_child = X_world_parent * parentFrame * J(q) * childFrame^-1`, where `J(q)` moves along
/// or about the dof axes, given in the joint frame. See Documentation/Assets.md.
///
/// Everything is addressed by index; names (`Body.name`, `Joint.name`, `Shape.name`) are for
/// people and controllers (`joint(named:)`, `CompiledScene.dof(ofJoint:)`).
public struct SceneDescription: Sendable {
    public var name: String
    /// World gravity, m/s^2.
    public var gravity = SIMD3<Double>(0, 0, -9.81)
    /// When present, one acceleration per local world. Shared bodies use the top-level gravity.
    public var worldGravities: [SIMD3<Double>] = []
    public var timing = Timing()
    public var solver = Solver()
    /// Number of independent worlds. Every body names its world (`Body.world`); all worlds must have
    /// the same structure (they may differ in values). `replicated(worlds:)` builds them from one.
    public var worldCount = 1
    public var bodies: [Body] = []
    public var joints: [Joint] = []
    /// Additional authored equality rows. Entries identify their follower explicitly so
    /// several constraints may act on one joint.
    public var mimicConstraints: [MimicConstraint] = []
    /// Source equality flags are independent of the hard constraint that actually applies forces.
    public struct ImportedEquality: Sendable {
        public let hasProjection: Bool
        public var enabled: Bool
        public var world: Int
        public init(hasProjection: Bool, enabled: Bool, world: Int = 0) {
            self.hasProjection = hasProjection
            self.enabled = enabled
            self.world = world
        }
    }
    public var importedEqualities: [ImportedEquality] = []
    public var shapes: [Shape] = []
    /// Shape pairs (indices into `shapes`) that never collide.
    public var excludedShapePairs: [ShapePair] = []
    public var visuals: [Visual] = []
    /// What actuates which dof, as the source model described it (informational: the drives that
    /// act are on `Joint.dofs`).
    public var actuators: [Actuator] = []
    /// A suggested initial view.
    public var camera: Camera?

    public init(name: String) { self.name = name }

    /// Frame length and solver substeps: the solver step is `frameDuration / substeps`.
    public struct Timing: Sendable, Equatable {
        public var frameDuration = 1.0 / 60
        public var substeps = 4
        public init(frameDuration: Double = 1.0 / 60, substeps: Int = 4) {
            self.frameDuration = frameDuration
            self.substeps = substeps
        }
        public var stepDuration: Double { frameDuration / Double(substeps) }
    }

    /// Solver settings. The compiler writes `contactMargin` (from the shapes' gaps) and, when free
    /// bodies set it, `angularDamping`; everything else is passed through.
    public struct Solver: Sendable, Codable {
        public var solveMode: SteelSolveMode
        public var options: SteelOptions
        // Keep an omitted response distinct until compilation sees the actual topology.
        private var selectedResponse: SteelArticulatedContactResponse?
        private enum CodingKeys: String, CodingKey {
            case solveMode, options
            case selectedResponse = "articulatedContactResponse"
        }
        public var articulatedContactResponse: SteelArticulatedContactResponse {
            get { response(hasClosures: false) }
            set { selectedResponse = newValue }
        }

        package func response(hasClosures: Bool) -> SteelArticulatedContactResponse {
            selectedResponse ?? solveMode.defaultResponse(for: options, hasClosures: hasClosures)
        }

        public init(
            options: SteelOptions = Solver.defaultOptions,
            articulatedContactResponse: SteelArticulatedContactResponse? = nil,
            solveMode: SteelSolveMode = .serial
        ) {
            self.solveMode = solveMode
            self.options = options
            self.selectedResponse = articulatedContactResponse
        }

        /// Steel's own defaults with 8 position iterations, an unbounded depenetration speed and
        /// hard contacts: zero contact regularization, as Newton's `SolverSteel` defaults to. The
        /// regularization softens every loaded contact, so a pressed body sinks in proportion to the
        /// load (2.8 mm under 100 N at 0.01, against 0.4 mm at 0).
        public static var defaultOptions: SteelOptions {
            var options = SteelOptions()
            options.iterations = 8
            options.maxDepenetrationVelocity = 1.0e6
            options.contactRegularization = 0
            return options
        }
    }

    public struct Camera: Sendable, Equatable {
        public var eye: SIMD3<Double>
        public var target: SIMD3<Double>
        public init(eye: SIMD3<Double>, target: SIMD3<Double>) {
            self.eye = eye
            self.target = target
        }
    }

    /// Two shape indices.
    public struct ShapePair: Sendable, Hashable {
        public var a: Int
        public var b: Int
        public init(_ a: Int, _ b: Int) {
            self.a = min(a, b)
            self.b = max(a, b)
        }
    }

    /// An actuator of the source model: which joint dof it moves and how.
    public struct Actuator: Sendable, Equatable, Codable {
        public enum Kind: String, Sendable, Codable {
            /// A position servo (drive stiffness, and damping when given).
            case position
            /// A velocity servo (drive damping).
            case velocity
            /// A force or torque input (`ControlCommands.setJointForce`), scaled by `gear`.
            case force
        }
        public var name: String
        public var joint: Int
        /// Dof within the joint.
        public var dof: Int
        public var kind: Kind
        public var gear: Double
        /// Allowed command range, when the source gives one.
        public var controlRange: ClosedRange<Double>?
        public init(
            name: String, joint: Int, dof: Int = 0, kind: Kind, gear: Double = 1,
            controlRange: ClosedRange<Double>? = nil
        ) {
            self.name = name
            self.joint = joint
            self.dof = dof
            self.kind = kind
            self.gear = gear
            self.controlRange = controlRange
        }
    }

    // MARK: Lookups

    public func body(named name: String) -> Int? { bodies.firstIndex { $0.name == name } }
    public func joint(named name: String) -> Int? { joints.firstIndex { $0.name == name } }
    public func shape(named name: String) -> Int? { shapes.firstIndex { $0.name == name } }

    /// Start of each joint's coordinates in the description's coordinate layout (joints in order,
    /// `Joint.Kind.coordinateCount` each), plus the total at the end.
    public var coordinateStarts: [Int] {
        var starts = [0]
        for j in joints { starts.append(starts[starts.count - 1] + j.kind.coordinateCount) }
        return starts
    }

    /// Start of each joint's dofs in the description's dof layout, plus the total at the end.
    public var dofStarts: [Int] {
        var starts = [0]
        for j in joints { starts.append(starts[starts.count - 1] + j.dofs.count) }
        return starts
    }
}

extension SceneDescription {
    /// Removes shape `index`, dropping its exclusions and renumbering the others.
    public mutating func removeShape(at index: Int) {
        shapes.remove(at: index)
        excludedShapePairs = excludedShapePairs.compactMap { p in
            guard p.a != index, p.b != index else { return nil }
            return ShapePair(p.a > index ? p.a - 1 : p.a, p.b > index ? p.b - 1 : p.b)
        }
    }
}
