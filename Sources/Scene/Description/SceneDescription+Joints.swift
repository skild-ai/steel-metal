// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

extension SceneDescription {
    public struct MimicConstraint: Sendable {
        public var follower: Int
        public var relationship: Joint.Mimic
        public var enabled: Bool

        public init(follower: Int, leader: Int, offset: Double = 0, scale: Double = 1, enabled: Bool = true) {
            self.follower = follower
            self.enabled = enabled
            relationship = Joint.Mimic(leader: leader, offset: offset, scale: scale)
        }
    }

    /// A joint between a parent body (nil: the world) and a child body.
    ///
    /// Joints that are not loop closures form trees: every body is the child of exactly one tree
    /// joint, and each tree hangs from one joint whose parent is the world (a free joint for a
    /// floating base). The compiler derives the articulations from that structure; joint order
    /// does not matter. A loop closure (`isLoopClosure`) connects two bodies already placed by
    /// trees: ball, revolute and fixed closures are supported.
    public struct Joint: Sendable {
        public enum Kind: Sendable, Equatable {
            case revolute, prismatic, ball, fixed, free
            /// Constrains the distance between anchors, with lower/upper bounds on dofs[0].
            case distance
            /// Generic joint: `linear` translations then `angular` rotations about the dof axes.
            case d6(linear: Int, angular: Int)
            /// An elastic rod: extensible `(3, 3)` (7 coords, 6 dofs) or inextensible `(0, 3)` (4 coords, 3 dofs).
            case cable(linear: Int, angular: Int)

            /// Generalized coordinates: 1 per scalar joint, ball and inextensible cable `qx qy qz qw`,
            /// free, distance and extensible cable `px py pz qx qy qz qw`, one per dof for D6.
            public var coordinateCount: Int {
                switch self {
                case .revolute, .prismatic: return 1
                case .ball: return 4
                case .fixed: return 0
                case .free, .distance: return 7
                case let .d6(l, a): return l + a
                case let .cable(l, a): return l + (a == 3 ? 4 : a)
                }
            }

            public var dofCount: Int {
                switch self {
                case .revolute, .prismatic: return 1
                case .ball: return 3
                case .fixed: return 0
                case .free, .distance: return 6
                case let .d6(l, a), let .cable(l, a): return l + a
                }
            }

            public var name: String {
                switch self {
                case .revolute: return "revolute"
                case .prismatic: return "prismatic"
                case .ball: return "ball"
                case .fixed: return "fixed"
                case .free: return "free"
                case .distance: return "distance"
                case .d6: return "d6"
                case .cable: return "cable"
                }
            }

            /// Coordinates of the zero pose: zeros, identity quaternions last (w).
            public var neutralCoordinates: [Double] {
                switch self {
                case .ball: return [0, 0, 0, 1]
                case .free, .distance: return [0, 0, 0, 0, 0, 0, 1]
                case let .cable(l, a) where a == 3:
                    return [Double](repeating: 0, count: l) + [0, 0, 0, 1]
                default: return [Double](repeating: 0, count: coordinateCount)
                }
            }
        }

        /// `q_follower = offset + scale * q_leader`, per corresponding scalar coordinate.
        public struct Mimic: Sendable, Equatable {
            public var leader: Int
            public var offset: Double
            public var scale: Double
            public init(leader: Int, offset: Double = 0, scale: Double = 1) {
                self.leader = leader
                self.offset = offset
                self.scale = scale
            }
        }

        public var name: String
        public var kind: Kind
        /// Parent body, nil for the world.
        public var parent: Int?
        public var child: Int
        /// Joint frame in the parent body frame (world frame for a world parent).
        public var parentFrame: ScenePose
        /// Joint frame in the child body frame.
        public var childFrame: ScenePose
        /// One entry per dof (`kind.dofCount`), axes in the joint frame.
        public var dofs: [Dof]
        /// Initial coordinates (`kind.coordinateCount`); nil: `kind.neutralCoordinates`. A free
        /// joint's coordinates are the child origin's world pose (with identity frames).
        public var position: [Double]?
        /// Initial velocities, one per DOF. Free joints use COM linear velocity and angular
        /// velocity in world axes. Distance joints use relative anchor linear and angular velocity.
        public var velocity: [Double]?
        /// Structural rest coordinates for elastic cable joints (`kind.coordinateCount`); nil: neutral.
        public var restPosition: [Double]?
        /// Optional Dahl hysteresis parameters for elastic cable joints (0 disables hysteresis).
        public var dahlEpsMax = 0.0
        public var dahlTau = 0.0
        public var isLoopClosure = false
        /// Whether a loop closure emits rows initially. Only meaningful for loop joints.
        public var loopEnabled = true
        /// The source articulation ID, when an input format groups several world-rooted trees.
        public var sourceArticulation: Int?
        public var mimic: Mimic?

        public init(
            name: String, kind: Kind, parent: Int?, child: Int, parentFrame: ScenePose = .identity,
            childFrame: ScenePose = .identity, dofs: [Dof]? = nil
        ) {
            self.name = name
            self.kind = kind
            self.parent = parent
            self.child = child
            self.parentFrame = parentFrame
            self.childFrame = childFrame
            self.dofs = dofs ?? Self.defaultDofs(kind)
        }

        /// Ball and free dofs about (and along) the joint frame's axes; scalar joints about +Z.
        public static func defaultDofs(_ kind: Kind) -> [Dof] {
            let x = SIMD3<Double>(1, 0, 0), y = SIMD3<Double>(0, 1, 0), z = SIMD3<Double>(0, 0, 1)
            switch kind {
            case .revolute, .prismatic: return [Dof(axis: z)]
            case .ball: return [Dof(axis: x), Dof(axis: y), Dof(axis: z)]
            case .fixed: return []
            case .free, .distance: return [x, y, z, x, y, z].map { Dof(axis: $0) }
            case let .d6(l, a), let .cable(l, a):
                return (0..<l).map { Dof(axis: [x, y, z][$0 % 3]) }
                    + (0..<a).map { Dof(axis: [x, y, z][$0 % 3]) }
            }
        }

        /// A revolute joint about `axis` (joint frame).
        public static func revolute(
            _ name: String, parent: Int?, child: Int, parentFrame: ScenePose,
            childFrame: ScenePose = .identity, axis: SIMD3<Double>
        ) -> Joint {
            Joint(
                name: name, kind: .revolute, parent: parent, child: child, parentFrame: parentFrame,
                childFrame: childFrame, dofs: [Dof(axis: axis)])
        }

        /// A free joint placing `child` at `pose` in the world.
        public static func free(_ name: String, child: Int, pose: ScenePose) -> Joint {
            var joint = Joint(name: name, kind: .free, parent: nil, child: child)
            let q = pose.rotation
            joint.position = [pose.position.x, pose.position.y, pose.position.z, q.imag.x, q.imag.y, q.imag.z, q.real]
            return joint
        }

        /// A fixed joint welding `child` to `parent` (nil: the world) at `pose`.
        public static func fixed(
            _ name: String, parent: Int?, child: Int, parentFrame: ScenePose,
            childFrame: ScenePose = .identity
        ) -> Joint {
            Joint(
                name: name, kind: .fixed, parent: parent, child: child, parentFrame: parentFrame, childFrame: childFrame
            )
        }
    }

    /// One degree of freedom of a joint.
    public struct Dof: Sendable, Equatable {
        /// Axis in the joint frame (normalized by the compiler).
        public var axis: SIMD3<Double>
        /// Rotor inertia added to the mass matrix, kg m^2 or kg.
        public var armature = 0.0
        public var drive: Drive?
        /// Position limits (rad or m). A distance joint stores radial limits on its first DOF.
        public var lower = -Double.infinity
        public var upper = Double.infinity
        /// Speed limit (rad/s or m/s); nil: none. Scalar dofs only.
        public var velocityLimit: Double?
        /// Passive spring towards `springReference`, N m/rad or N/m.
        public var passiveStiffness = 0.0
        public var springReference = 0.0
        /// Passive viscous damping, N m s/rad or N s/m.
        public var passiveDamping = 0.0
        /// Coulomb joint friction, N or N m.
        public var friction = 0.0
        /// Adds a multiple of the magnitude of the unconstrained transmitted wrench to dry friction.
        public var frictionLoadCoefficient = 0.0

        public init(axis: SIMD3<Double>) { self.axis = axis }

        public var isLimited: Bool { lower.isFinite || upper.isFinite }
    }

    /// A PD drive on one dof: force `stiffness (target - q) + damping (targetVelocity - qd)`,
    /// solved implicitly. A finite effort cap defaults to a bounded constraint row.
    public struct Drive: Sendable, Equatable {
        public var stiffness: Double
        public var damping: Double
        public var targetPosition = 0.0
        public var targetVelocity = 0.0
        /// Force or torque bound, N or N m; nil: unbounded.
        public var maxForce: Double?
        /// Match Newton's augmented drive by bounding the explicit effort while retaining the implicit tangent.
        public var clampsExplicitEffort = false

        public init(
            stiffness: Double, damping: Double, targetPosition: Double = 0, targetVelocity: Double = 0,
            maxForce: Double? = nil
        ) {
            self.stiffness = stiffness
            self.damping = damping
            self.targetPosition = targetPosition
            self.targetVelocity = targetVelocity
            self.maxForce = maxForce
        }
    }
}
