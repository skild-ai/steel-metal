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
        /// The world this body belongs to (0 ..< `worldCount`).
        public var world = 0
        public var affectedByGravity = true
        /// Prescribed motion (not supported by the solver: rejected).
        public var kinematic = false
        /// Angular velocity damping of a free body, 1/s; nil: the solver option's value. The solver
        /// has one value for all free bodies.
        public var angularDamping: Double?
        /// Linear velocity damping of a free body, 1/s (not supported: rejected when nonzero).
        public var linearDamping = 0.0
        /// Speed caps, m/s and rad/s (not supported: rejected when finite).
        public var maxLinearSpeed: Double?
        public var maxAngularSpeed: Double?
        /// Cap on the speed at which contacts push this body out of penetration, m/s; the solver
        /// has one value for all bodies.
        public var maxDepenetrationSpeed: Double?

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
