// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

extension SceneDescription {
    /// A rigid body. Mass properties are about the centre of mass, in the body frame.
    public struct Body: Sendable {
        public var name: String
        /// kg. Must be positive for a body that moves.
        public var mass: Double
        /// Row-major 3x3 inertia tensor about the COM in the body frame, kg m^2. Need not be
        /// diagonal: the compiler rotates the solver's body frame onto its principal axes.
        public var inertia: [Double]
        /// COM in the body frame, m.
        public var centerOfMass: SIMD3<Double>
        /// Local world, or -1 for a shared body.
        public var world = 0
        /// State held by a body outside all articulations. Its collision geometry is stationary,
        /// including for friction, while its published twist remains the supplied value.
        public var passthrough: (pose: ScenePose, twist: SteelBodyTwist)?
        // Preserve the source gravity of a global articulation when selecting a local world.
        package var sourceGravity: SIMD3<Double>?
        public var affectedByGravity = true
        /// Optional scalar gravity multiplier (overrides `affectedByGravity` when set).
        public var gravityScale: Double?
        /// A prescribed body contributes contact velocity but has no dynamic response.
        public var kinematic = false
        /// Angular velocity damping of a free body, 1/s; nil: the solver option's value.
        public var angularDamping: Double?
        /// Linear velocity damping of a free body, 1/s.
        public var linearDamping = 0.0
        /// Optional per-body linear and angular speed caps, m/s and rad/s.
        public var maxLinearSpeed: Double?
        public var maxAngularSpeed: Double?
        /// Cap on the speed at which contacts push this body out of penetration, m/s; nil uses the solver default.
        public var maxDepenetrationSpeed: Double?
        /// Whether the viewer draws a fallback inertia box when the body carries no visuals or visible shapes.
        public var visible = true

        public init(name: String, mass: Double, inertia: [Double], centerOfMass: SIMD3<Double> = .zero) {
            self.name = name
            self.mass = mass
            self.inertia = inertia
            self.centerOfMass = centerOfMass
        }

        /// A body with a diagonal inertia tensor.
        public init(name: String, mass: Double, principalInertia d: SIMD3<Double>, centerOfMass: SIMD3<Double> = .zero)
        {
            self.init(name: name, mass: mass, inertia: [d.x, 0, 0, 0, d.y, 0, 0, 0, d.z], centerOfMass: centerOfMass)
        }

        /// A solid box of the given half extents and mass, centred on the body origin.
        public static func box(name: String, mass: Double, halfExtents h: SIMD3<Double>) -> Body {
            let s = 4 * h * h
            return Body(
                name: name, mass: mass,
                principalInertia: mass / 12 * SIMD3(s.y + s.z, s.x + s.z, s.x + s.y))
        }
    }
}


extension SceneDescription {
    /// Fixed solver anchors have no coordinates or rates. Appending these after authored joints
    /// preserves the Newton coordinate layout and the indices used by loop and mimic rows.
    public func resolvingPassthroughBodies() -> SceneDescription {
        guard bodies.contains(where: { $0.passthrough != nil }) else { return self }
        let assigned = Set(joints.filter { !$0.isLoopClosure }.map(\.child))
        var scene = self
        for (i, body) in bodies.enumerated() where !assigned.contains(i) {
            guard let state = body.passthrough else { continue }
            scene.bodies[i].kinematic = true
            scene.joints.append(Joint(name: "", kind: .fixed, parent: nil, child: i, parentFrame: state.pose))
        }
        return scene
    }
}
