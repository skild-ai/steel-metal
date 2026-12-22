// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd

/// What the colored step is packed from: one world's bodies, joints, collision shapes and solver
/// settings, in the units and frames of the scene description. `ColoredScenePacker` lays it out
/// for the kernels. Front ends build it: a scene description (`SceneCompiler`), or a Newton
/// scene folder (`SteelNewtonScene`).
public struct ColoredSceneInput: Sendable {
    /// What the front end substituted while building this input (for example mesh colliders that
    /// collide as their convex hulls). Never fails the build; callers surface it.
    public var issues: [SceneCompileIssue] = []

    /// A rigid transform: `p_parent = rotation * p_child + position`.
    public struct Pose: Sendable, Equatable {
        public var position: SIMD3<Double>
        /// Unit quaternion (x, y, z, w).
        public var rotation: SIMD4<Double>
        public init(position: SIMD3<Double> = .zero, rotation: SIMD4<Double> = SIMD4(0, 0, 0, 1)) {
            self.position = position
            self.rotation = rotation
        }
    }

    public struct Body: Sendable {
        /// Authored Newton world; a global body belongs to world -1.
        public var world = 0
        public var mass: Double
        /// Inertia about the centre of mass in the body frame, row-major 3 x 3.
        public var inertia: [Double]
        public var centreOfMass: SIMD3<Double>
        /// World pose of the body's origin.
        public var pose: Pose
        /// Centre-of-mass linear and angular velocity in world coordinates, when the body moves at
        /// the start.
        public var twist: (linear: SIMD3<Double>, angular: SIMD3<Double>)?
        /// A prescribed twist and infinite mass.
        public var kinematic = false
        /// Analytic surfaces may advance their pose from their twist. Authored Newton bodies keep the input pose.
        var advancesKinematicPose = false
        /// Output-only twist for a Newton body outside every articulation.
        public var passthroughTwist: SteelBodyTwist?
        package var sourceGravity: SIMD3<Double>?
        public var gravityDisabled = false
        /// World-frame force and torque at the centre of mass at the start of the scene.
        public var appliedWrench = SteelSpatialForce()
        public var angularDamping = 0.05
        public var linearDamping = 0.0
        /// Speed caps; negative for none.
        public var maxLinearSpeed = -1.0, maxAngularSpeed = -1.0, maxDepenetrationSpeed = -1.0

        public init(mass: Double, inertia: [Double], centreOfMass: SIMD3<Double>, pose: Pose) {
            self.mass = mass
            self.inertia = inertia
            self.centreOfMass = centreOfMass
            self.pose = pose
        }
    }

    public enum JointKind: Int, Sendable {
        case prismatic = 0, revolute, ball, fixed, free, distance, d6, cable
    }

    public struct Dof: Sendable {
        /// The axis in the joint frame.
        public var axis: SIMD3<Double>
        public var armature = 0.0
        /// The drive: stiffness, damping and effort limit.
        public var stiffness = 0.0, damping = 0.0, effort = 0.0
        /// Overrides the scene mode for this motor. Nil uses the scene option.
        public var driveAsRow: Bool?
        /// Newton augmented drives clamp the explicit effort and keep their implicit diagonal.
        public var clampsExplicitDriveEffort = false
        /// Position bounds; at or beyond 1e10 in magnitude means none on that side.
        public var lower = -1e10, upper = 1e10
        /// At or above 1e6: none.
        public var velocityLimit = 1e6
        public var friction = 0.0, frictionLoadCoefficient = 0.0
        public var passiveDamping = 0.0, springStiffness = 0.0, springReference = 0.0
        public var targetVelocity = 0.0

        public init(axis: SIMD3<Double>) { self.axis = axis }
    }

    public struct Joint: Sendable {
        public var kind: JointKind
        /// The parent body, or -1 for the world.
        public var parent: Int
        public var child: Int
        /// The articulation the joint belongs to; joints of one articulation are listed parents
        /// first. Negative: the joint closes a loop.
        public var articulation: Int
        /// The joint frame in the parent's frame and in the child's.
        public var parentFrame: Pose, childFrame: Pose
        /// Of a D6 or cable joint: how many of its dofs are linear (they come first).
        public var linearDofs = 0
        /// Rest quaternion (x, y, z, w) for a cable joint.
        public var cableRestRotation = SIMD4<Double>(0, 0, 0, 1)
        /// Dahl hysteresis parameters for a cable joint (0 disables Dahl).
        public var dahlEpsMax = 0.0, dahlTau = 0.0
        /// A revolute closure can have an axis without allocating a joint coordinate or rate.
        public var loopAxis: SIMD3<Double>?
        /// Whether this loop joint emits rows initially.
        public var loopEnabled = true
        public var dofs: [Dof] = []
        /// Initial coordinates: one per dof of a prismatic, revolute or D6 joint, a quaternion for
        /// a ball joint, position and quaternion for a free one.
        public var coordinates: [Double] = []
        /// Position targets in the layout of `coordinates`.
        public var targetCoordinates: [Double] = []
        /// Initial rates, one per dof; empty: at rest. A free joint rooted in the world moves with
        /// its body's `twist` instead.
        public var rates: [Double] = []

        public init(kind: JointKind, parent: Int, child: Int, articulation: Int, parentFrame: Pose, childFrame: Pose) {
            self.kind = kind
            self.parent = parent
            self.child = child
            self.articulation = articulation
            self.parentFrame = parentFrame
            self.childFrame = childFrame
        }
    }

    /// A follower joint whose coordinates track a leader's: `q_follower = offset + ratio * q_leader`.
    public struct Mimic: Sendable {
        public var follower: Int, leader: Int
        public var offset: Double, ratio: Double
        /// A particular DOF pair, or nil to couple all corresponding scalar coordinates.
        public var coordinatePair: SIMD2<Int32>?
        public var enabled: Bool

        public init(
            follower: Int, leader: Int, offset: Double, ratio: Double,
            coordinatePair: SIMD2<Int32>? = nil, enabled: Bool = true
        ) {
            (self.follower, self.leader, self.offset, self.ratio) = (follower, leader, offset, ratio)
            self.coordinatePair = coordinatePair
            self.enabled = enabled
        }
    }

    /// A convex hull in a shape's frame. Faces are polygons, counter-clockwise seen from outside.
    public struct Hull: Sendable {
        /// x, y, z per vertex.
        public var vertices: [Float]
        /// Outward unit normal and offset per face: `dot(n, x) == d` on the face.
        public var facePlanes: [Float]
        /// Where each face starts in `faceVertices`, with the total last.
        public var faceStart: [UInt32]
        public var faceVertices: [UInt32]
        public init(vertices: [Float], facePlanes: [Float], faceStart: [UInt32], faceVertices: [UInt32]) {
            (self.vertices, self.facePlanes, self.faceStart, self.faceVertices) = (
                vertices, facePlanes, faceStart, faceVertices
            )
        }
        public var vertexCount: Int { vertices.count / 3 }
        public var faceCount: Int { faceStart.count - 1 }
    }

    /// The kind of geometry a shape was made from, by the narrow phase's codes (Newton's
    /// `GeoType`), with a Steel mesh SDF extension.
    public enum Geometry: Int, Sendable {
        case plane = 1, sphere = 3, capsule = 4, ellipsoid = 5, cylinder = 6, box = 7, mesh = 8, cone = 9, convexHull =
            10
        case meshSDF = 11
    }

    /// A sphere, or a capsule along the shape's Z axis.
    public struct Round: Sendable {
        public var isCapsule: Bool
        public var radius: Double
        /// Half the length of a capsule's cylindrical part; zero for a sphere.
        public var halfHeight: Double
        public init(isCapsule: Bool, radius: Double, halfHeight: Double) {
            (self.isCapsule, self.radius, self.halfHeight) = (isCapsule, radius, halfHeight)
        }
    }

    public struct Shape: Sendable {
        /// Object name shared with authored visuals, and the original collider index before filtering.
        public var object: String?
        public var sourceIndex: Int?
        /// The body the shape is fixed to, or -1 for the world.
        public var body: Int
        /// The shape's frame in its body's frame.
        public var pose: Pose
        /// Source shape for contact observations when a collision shape has several leaves.
        public var sourceShape: Int?
        public var geometry: Geometry
        /// The index of the shape's hull in `hulls`; every shape but a plane has one.
        public var hull: Int?
        /// For a mesh SDF, the hull encloses the field's source mesh for broad-phase bounds.
        public internal(set) var meshSDF: MeshSDF?
        /// A sphere's or capsule's analytic form, next to its hull.
        public var round: Round?
        /// Dimensions for the analytic convex support map. The hull only bounds these shapes.
        public var curvedScale: SIMD3<Double>?
        public var friction: Double
        public var gap = 0.001
        public var surfaceMargin = 0.0
        /// Pull per contact point [N], summed over the two shapes.
        public var adhesion = 0.0
        public var restitution = 0.0, torsionalFriction = 0.0, rollingFriction = 0.0
        /// 3: point friction; from 4 torsional and from 6 rolling rows.
        public var contactDimension = 3
        /// Contact stiffness and damping, for compliant contacts.
        public var stiffness = 0.0, damping = 0.0
        /// The least radius of the contact patch that torsion acts through.
        public var torsionRadius = 0.0
        /// 0 meets nothing; a positive group meets itself and negative groups; a negative group
        /// meets everything but itself.
        public var collidesWithSharedGeometry = true
        public var group = -1
        /// The world the shape is in; negative: every world.
        public var world = -1
        /// Shapes of one body with the same key share a contact-reduction group. Front ends that
        /// tell apart an unset material value from a zero put that in the key.
        public var reductionKey: [Double?] = []
        /// Authored coefficient identity when the source format distinguishes missing values from zero.
        public var authoredMaterial: ColoredMaterialKey?

        public init(body: Int, pose: Pose, geometry: Geometry, friction: Double) {
            self.body = body
            self.pose = pose
            self.geometry = geometry
            self.friction = friction
        }
    }

    public enum CombineRule: Int, Sendable { case average = 0, minimum, multiply, maximum }
    public enum FrictionMode: Int, Sendable {
        /// Fixed-normal Coulomb friction with persistent friction patches (β = 0.2).
        case patch = 0
        /// Fixed-normal Coulomb friction at contact witness points without persistent anchors (β = 0).
        case point = 4
        case bisection = 1
        case bisectionDeSaxce = 2
        case coulombNewton = 3

        var coupledCode: Int { self == .patch || self == .point ? 0 : rawValue }
        public var isFixedNormal: Bool { coupledCode == 0 }
        public var usesPersistentPatches: Bool { self == .patch }
    }

    /// Solver settings, with the values an unset one takes.
    public struct Options: Sendable {
        public var massMatrixInterval = 1
        public var jointLimits = false, jointVelocityLimits = false
        /// Whether a velocity limit joins the dof's other rows or is a row of its own.
        public var fusedVelocityLimits = true
        public var velocityLimitActivationFraction = 0.0
        /// The gap at which a joint limit becomes active; nil: 0.05 with a closing-speed rule.
        public var jointLimitActivationGap: Double?
        public var jointLimitActivationSpeedScale: Double?
        public var driveRows = false, activeVelocityDrives = false

        public var frictionMode: FrictionMode = .patch {
            didSet { frictionModeAuthored = true }
        }
        private var frictionModeAuthored = false
        /// Last-substep force outputs to retain.
        public var observables: SteelObservables = []
        public var frictionCombine = CombineRule.average, restitutionCombine = CombineRule.average
        public var convergenceEpsilon = 0.0

        public var restitution = true
        public var restitutionSpeedThreshold = 0.5
        public var compliance = false {
            didSet {
                if compliance && !frictionModeAuthored && frictionMode == .patch {
                    frictionMode = .point
                    frictionModeAuthored = false
                } else if !compliance && !frictionModeAuthored && frictionMode == .point {
                    frictionMode = .patch
                    frictionModeAuthored = false
                }
            }
        }
        public var regularization = 0.0
        public var contactHertz: Double? = nil
        public var contactDampingRatio = 1.0
        public var scaleSaturatedDrives = false
        public var contactSurfaceNormalVelocity = false
        public var warmStart = false
        public var warmStartDecay = 1.0
        public var baumgarte = 0.2, cfm = 1e-6, relaxation = 1.0
        public var speculativeScale = 1.0, gapGate = 1e30
        public var contactReductionPolicy: SteelContactReductionPolicy = .spatialExtremes
        public var bodyPairCellSize = SteelContactReductionPolicy.defaultCellSize
        public var speculativeContactGapMax: Float?
        public var contactPreparationError: String? {
            contactReductionPolicy.cellSizeError(Float(bodyPairCellSize))
        }
        /// How soft a closure is: its compliance as a fraction of its bodies' response.
        public var closureCompliance = 0.02

        public var momentum = false
        public var pinchBlocks = false
        public var contactsThenJoints = false
        public var velocityIterations = 0.0

        public var sleeping = false
        public var sleepRequiresPhysicalSupport = false
        public var sleepLinearThreshold = 0.05, sleepAngularThreshold = 0.15, sleepQuietTime = 0.5
        /// When positive, limits RMS material displacement [m] over the quiet interval instead of speed.
        public var sleepMotionThreshold = 0.0

        /// Capacities of the working buffers; nil: sized from the scene (`ColoredScenePacker.Capacities`).
        public var constraintFamilies: SteelConstraintFamilyLimits?
        public var constraintFamilyResponse: SteelArticulatedContactResponse = .propagation
        public var maxPairs: Int?, maxContacts: Int?, maxBodyPairs: Int?, maxArticulationRows: Int?
        /// Whether the host sequences the step over many threadgroups; nil: by the scene's size.
        public var sequenced: Bool?

        public init() {}
    }

    /// Joint targets sampled once a frame, played by the step itself.
    public struct BakedTargets: Sendable {
        public var frames: Int
        /// The leading dofs the targets drive.
        public var driven: Int
        /// `values[frame * driven + dof]`.
        public var values: [Float]
        /// Hold each sample for its frame instead of interpolating.
        public var held = false
        /// The leading driven dofs that get an integral correction.
        public var integralCount = 0
        public init(frames: Int, driven: Int, values: [Float]) {
            (self.frames, self.driven, self.values) = (frames, driven, values)
        }
    }

    /// The one scripted controller: a wheel dof driven so that a fader coordinate follows the
    /// scene's clock (indices are scene coordinate and dof indices).
    public struct FaderControl: Sendable {
        public var faderCoordinate: Int, wheelDof: Int
        public var travel: Double, maxSpeed: Double
        public init(faderCoordinate: Int, wheelDof: Int, travel: Double, maxSpeed: Double) {
            (self.faderCoordinate, self.wheelDof, self.travel, self.maxSpeed) = (
                faderCoordinate, wheelDof, travel, maxSpeed
            )
        }
    }

    /// A loop closure between any two bodies, or a body and the world: a pin holds a point of
    /// each together, and a weld their relative orientation as well. (A pin between two links of
    /// one articulation can also be a loop joint, which is solved in that articulation's own
    /// coordinates.)
    public struct Closure: Sendable {
        /// The first body, or -1 for the world.
        public var bodyA: Int
        public var bodyB: Int
        /// The held point in each body's frame (in the world's for the world).
        public var anchorA: SIMD3<Double>, anchorB: SIMD3<Double>
        public var weld = false
        public var enabled = true
        /// The hinge line in each local body frame (world space for a world parent).
        public var hingeAxes: (parent: SIMD3<Double>, child: SIMD3<Double>)?
        /// Of a weld: B's orientation in A's frame.
        public var restRotation = SIMD4<Double>(0, 0, 0, 1)
        /// Of a pin: an inertia and a damping of the two bodies' relative rotation.
        public var relativeInertia = 0.0, relativeDamping = 0.0
        /// The force or torque at which the closure breaks for good; nil: never.
        public var fracture: Double?
        /// Whether the linear force counts toward breaking, as a weld's torque always does.
        public var fractureCountsForce = false

        public init(bodyA: Int, bodyB: Int, anchorA: SIMD3<Double>, anchorB: SIMD3<Double>) {
            (self.bodyA, self.bodyB, self.anchorA, self.anchorB) = (bodyA, bodyB, anchorA, anchorB)
        }
    }

    /// Which bodies the mouse spring may pull.
    public enum Dragging: Sendable { case none, undriven, all }

    public var name: String
    /// Local worlds sharing this packed scene, before any independent batch replication.
    public var localWorldCount = 1
    public var localWorldGravities: [SIMD3<Double>] = []
    public var gravity = SIMD3<Double>(0, 0, -9.81)
    public var framesPerSecond = 60.0
    public var substeps = 1, iterations = 1
    public var bodies: [Body] = []
    /// The leading bodies a consumer of the step's poses knows; nil: all. A front end that adds
    /// bodies of its own puts them after these.
    public var sharedBodies: Int?
    public var joints: [Joint] = []
    public var mimics: [Mimic] = []
    public var closures: [Closure] = []
    enum AuthoredLoop: Hashable, Sendable {
        case joint(Int)
        case bodies(Int)
    }

    /// The compiled-model bridge carries its closure order through packing.
    var authoredLoopOrder: [AuthoredLoop]?
    public var shapes: [Shape] = []
    public var hulls: [Hull] = []
    /// Pairs of shapes that never collide; of the first copy when there are `replicas`.
    public var excludedShapePairs: [(Int, Int)] = []
    /// SteelCore uses group zero for shared geometry. Newton uses signed groups and disables zero.
    package var usesNativeCollisionGroups = false
    /// Copies of one scene held side by side (`replicated(worlds:)`): bodies, joints, closures and
    /// shapes are listed copy by copy in the same order, hulls and baked targets are those of one
    /// copy, and shapes of different copies never meet.
    public var replicas = 1
    public var options = Options()
    public var bakedTargets: BakedTargets?
    public var control: FaderControl?
    public var dragging = Dragging.undriven

    public init(name: String) { self.name = name }
}

extension ColoredSceneInput {
    /// The scene's joint state at the start, in its joints' order: each joint's coordinates,
    /// rates and drive targets. A free joint rooted in the world takes its body's twist as its
    /// rates, the centre of mass's linear velocity then the angular velocity, in the axes of its
    /// parent frame, as the serial model's state does.
    public var initialState: SteelState {
        var q: [Float] = [], qd: [Float] = [], targets: [Float] = [], targetRates: [Float] = []
        for joint in joints {
            q += joint.coordinates.map(Float.init)
            let scalar = joint.kind == .prismatic || joint.kind == .revolute || joint.kind == .d6
            for (k, dof) in joint.dofs.enumerated() {
                targets.append(scalar && k < joint.targetCoordinates.count ? Float(joint.targetCoordinates[k]) : 0)
                targetRates.append(Float(dof.targetVelocity))
            }
            if joint.kind == .free, joint.parent < 0, let twist = bodies[joint.child].twist {
                let toParent = simd_quatd(vector: joint.parentFrame.rotation).inverse
                for part in [toParent.act(twist.linear), toParent.act(twist.angular)] {
                    qd += [Float(part.x), Float(part.y), Float(part.z)]
                }
            } else {
                qd += joint.rates.isEmpty ? [Float](repeating: 0, count: joint.dofs.count) : joint.rates.map(Float.init)
            }
        }
        var state = SteelState(q: q, qd: qd, targetPos: targets, targetVel: targetRates)
        let shared = bodies.prefix(sharedBodies ?? bodies.count)
        if shared.contains(where: { $0.appliedWrench != SteelSpatialForce() }) {
            state.bodyWrenches = shared.flatMap { body -> [Float] in
                let w = body.appliedWrench
                return [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z]
            }
        }
        return state
    }

    /// Which bodies a pull may act on: free bodies, and the links of an articulation that a joint
    /// lets move, unless the articulation is driven (all of them when `dragging` is `.all`);
    /// never a kinematic body, and none when `dragging` is `.none`.
    public var draggableBodies: [Bool] {
        var jointsOf: [Int: [Int]] = [:]
        for (j, joint) in joints.enumerated() where joint.articulation >= 0 {
            jointsOf[joint.articulation, default: []].append(j)
        }
        var movable = [Bool?](repeating: nil, count: bodies.count)
        var articulationOf = [Int](repeating: -1, count: bodies.count)
        var driven: [Int: Bool] = [:]
        for (articulation, members) in jointsOf {
            // A lone free joint is handled by the independent rigid-body solver.
            if members.count == 1, joints[members[0]].kind == .free { continue }
            driven[articulation] = members.contains { joints[$0].dofs.contains { $0.stiffness > 0 || $0.damping > 0 } }
            for j in members {
                let joint = joints[j]
                let parentMovable =
                    joint.parent >= 0 && articulationOf[joint.parent] == articulation && movable[joint.parent] == true
                movable[joint.child] = !joint.dofs.isEmpty || parentMovable
                articulationOf[joint.child] = articulation
            }
        }
        return bodies.indices.map { body in
            if dragging == .none || bodies[body].kinematic { return false }
            guard let link = movable[body] else { return true }
            return link && (dragging == .all || driven[articulationOf[body]] != true)
        }
    }
}
