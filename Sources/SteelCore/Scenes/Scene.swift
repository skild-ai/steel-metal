import simd

// Backend-agnostic scene description, consumed by both the CPU reference
// solver and the Metal GPU solver (and by tests for parity checks).

public enum BodyShape: Hashable, Sendable {
    case box
    case sphere  // size.x = diameter (size.y/z ignored)
    case torus  // size.x = major (spine) radius, size.y = minor (tube) radius
    case capsule  // size.x = cylinder length (along local z), size.y = radius
    case cylinder  // end radius, half-height along local Z, barrel radius (zero for flat sides)
    case cone  // base radius, half-height along local Z; apex at +half-height
    case ellipsoid  // local semi-axes

    public var isCurvedConvex: Bool { self == .cylinder || self == .cone || self == .ellipsoid }

    public func validCurvedSize(_ s: F3) -> Bool {
        guard s.x.isFinite, s.y.isFinite, s.z.isFinite, s.x > 0 else { return false }
        if self == .ellipsoid { return s.y > 0 && s.z > 0 }
        return s.y >= 0 && (self != .cylinder || s.z == 0 || s.z >= s.y)
    }

    public func curvedSupport(direction d: F3, size s: F3) -> F3 {
        if self == .ellipsoid {
            let ad = s * d
            return simd_length_squared(ad) > 1e-30 ? s * simd_normalize(ad) : F3(s.x, 0, 0)
        }
        let xy = SIMD2(d.x, d.y), lateral = simd_length(xy)
        let radial = lateral > 0 ? xy / lateral : SIMD2(1, 0)
        if self == .cone {
            if 2 * s.y * d.z >= s.x * lateral { return F3(0, 0, s.y) }
            return F3(radial * s.x, -s.y)
        }
        precondition(self == .cylinder)
        if s.z == 0 {
            return F3(radial * s.x, d.z == 0 ? 0 : (d.z > 0 ? s.y : -s.y))
        }
        let length = simd_length(d)
        let z = length == 0 ? 0 : max(-s.y, min(s.y, s.z * d.z / length))
        let denominator = sqrt(max(0, (s.z - z) * (s.z + z))) + sqrt(max(0, (s.z - s.y) * (s.z + s.y)))
        let r = denominator > 0 ? s.x + (s.y - z) * (s.y + z) / denominator : s.x
        return F3(radial * r, z)
    }

    /// Unit-density mass and principal moments about the centre of mass.
    public func curvedMassProperties(size s: SIMD3<Double>) -> (volume: Double, inertia: SIMD3<Double>) {
        let r = s.x, h = s.y
        if self == .ellipsoid {
            let m = 4 * Double.pi / 3 * r * h * s.z, q = s * s
            return (m, (m / 5) * SIMD3(q.y + q.z, q.x + q.z, q.x + q.y))
        }
        if self == .cone {
            let m = 2 * Double.pi / 3 * r * r * h
            let side = 0.15 * m * (r * r + h * h)
            return (m, SIMD3(side, side, 0.3 * m * r * r))
        }
        if s.z == 0 {
            let m = 2 * Double.pi * r * r * h, side = m * (3 * r * r + 4 * h * h) / 12
            return (m, SIMD3(side, side, 0.5 * m * r * r))
        }
        // Newton integrates the circular side profile at 32 Gauss–Legendre nodes.
        // Its even moments need only the positive half of the rule.
        var volume = 0.0, axial = 0.0, radial = 0.0
        let end = sqrt(max(0, (s.z - h) * (s.z + h)))
        for (node, weight) in Self.barrelQuadrature {
            let z = h * node, den = sqrt(max(0, (s.z - z) * (s.z + z))) + end
            let profile = den > 0 ? r + (h - z) * (h + z) / den : r
            let disk = 2 * Double.pi * weight * h * profile * profile
            volume += disk
            axial += disk * 0.5 * profile * profile
            radial += disk * (0.25 * profile * profile + z * z)
        }
        return (volume, SIMD3(radial, radial, axial))
    }

    private static let barrelQuadrature: [(Double, Double)] = [
        (0.04830766568773832, 0.09654008851472785),
        (0.1444719615827965, 0.09563872007927485),
        (0.2392873622521371, 0.09384439908080448),
        (0.3318686022821277, 0.09117387869576392),
        (0.4213512761306353, 0.08765209300440389),
        (0.5068999089322294, 0.08331192422694686),
        (0.5877157572407623, 0.07819389578707027),
        (0.6630442669302152, 0.07234579410884844),
        (0.7321821187402897, 0.0658222227763617),
        (0.7944837959679424, 0.05868409347853562),
        (0.84936761373257, 0.05099805926237626),
        (0.8963211557660521, 0.0428358980222269),
        (0.9349060759377397, 0.03427386291302156),
        (0.9647622555875064, 0.02539206530926193),
        (0.9856115115452683, 0.01627439473090628),
        (0.9972638618494816, 0.007018610009469141),
    ]

    public func curvedBoundsHalf(size s: F3) -> F3 {
        if self == .ellipsoid { return s }
        let r = self == .cylinder && s.z > 0 ? curvedSupport(direction: F3(1, 0, 0), size: s).x : s.x
        return F3(r, r, s.y)
    }

    public func curvedBoundingRadius(size s: F3) -> Float {
        if self == .ellipsoid { return s.max() }
        return max(simd_length(SIMD2(s.x, s.y)), curvedBoundsHalf(size: s).x)
    }
}

/// Contact-material coefficient combination. The legacy AVBD demos use the
/// geometric mean; PhysX scenes can request their authored combine mode
/// without pre-distorting either collider's material values.
public enum FrictionCombineMode: UInt32, Equatable, Sendable {
    case geometricMean = 0
    case multiply = 1
    case minimum = 2
    case maximum = 3
    case average = 4

    public func combine(_ a: Float, _ b: Float) -> Float {
        switch self {
        case .geometricMean: return sqrt(max(a * b, 0))
        case .multiply: return a * b
        case .minimum: return min(a, b)
        case .maximum: return max(a, b)
        case .average: return 0.5 * (a + b)
        }
    }
}

/// Contact restitution combination, mirroring `FrictionCombineMode` so
/// imported scenes can request their authored semantics. Backends without a
/// restitution model (the AVBD position-level solver) ignore these values;
/// impulse-level backends (Steel) consume them. Newton's Steel
/// combines by arithmetic mean of the two shapes' finite coefficients, so
/// `.average` is the default.
public enum RestitutionCombineMode: UInt32, Equatable, Sendable {
    case average = 0
    case multiply = 1
    case minimum = 2
    case maximum = 3
    case geometricMean = 4

    public func combine(_ a: Float, _ b: Float) -> Float {
        switch self {
        case .average: return 0.5 * (a + b)
        case .multiply: return a * b
        case .minimum: return min(a, b)
        case .maximum: return max(a, b)
        case .geometricMean: return sqrt(max(a * b, 0))
        }
    }
}

public struct SceneBody {
    public var size: F3
    public var density: Float  // 0 = static
    /// Static friction coefficient. `dynamicFriction` defaults to this value
    /// for legacy scenes that author one Coulomb coefficient.
    public var friction: Float
    public var dynamicFriction: Float
    /// Contact restitution coefficient in [0, 1]. Zero (the default for every
    /// legacy scene and for MJCF imports, which have no restitution concept)
    /// means perfectly inelastic contact. Consumed by impulse-level backends;
    /// the AVBD solver ignores it.
    public var restitution: Float = 0
    /// Effective torsional contact radius in scene-length units. A positive
    /// value bounds the contact-normal twisting torque by normal load times
    /// this coefficient. Zero preserves ideal Coulomb point contact.
    public var torsionalFriction: Float
    public var position: F3
    public var rotation: Quat
    public var velocity: F3
    /// Initial angular velocity in world coordinates [rad/s].
    public var angularVelocity: F3 = .zero
    public var shape: BodyShape
    /// Optional authoritative inertial properties in the body's local frame.
    /// Importers use these instead of deriving mass and inertia from the
    /// collision primitive's density. Both values must be supplied together.
    public var mass: Float?
    public var diagonalInertia: F3?
    /// Multiplier applied to world gravity for this body. Articulated robot
    /// controllers commonly balance passive forces by disabling gravity on
    /// their links while manipulated objects retain ordinary gravity.
    public var gravityScale: Float
    /// 3-DOF particle (paper: vertices with M = mI, 3x3 blocks). Collides
    /// as a sphere of `size.x/2` (cloth/soft thickness) but carries no
    /// rotational state.
    public var isParticle: Bool = false

    public var isDynamic: Bool { (mass ?? (density > 0 ? 1 : 0)) > 0 }

    @_disfavoredOverload
    public init(
        size: F3, density: Float, friction: Float,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float = 0, position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero), velocity: F3 = .zero,
        shape: BodyShape = .box, mass: Float? = nil,
        diagonalInertia: F3? = nil, gravityScale: Float = 1,
        restitution: Float = 0
    ) {
        precondition(
            restitution >= 0 && restitution <= 1,
            "restitution must lie in [0, 1]")
        precondition(
            gravityScale >= 0 && gravityScale.isFinite,
            "gravity scale must be finite and nonnegative")
        precondition(
            torsionalFriction >= 0 && torsionalFriction.isFinite,
            "torsional friction must be finite and nonnegative")
        precondition(
            (mass == nil) == (diagonalInertia == nil),
            "explicit mass and diagonal inertia must be supplied together")
        if let mass, let diagonalInertia {
            precondition(
                mass >= 0 && diagonalInertia.x >= 0
                    && diagonalInertia.y >= 0 && diagonalInertia.z >= 0,
                "inertial properties must be nonnegative")
            precondition(
                mass == 0
                    || (diagonalInertia.x > 0
                        && diagonalInertia.y > 0 && diagonalInertia.z > 0),
                "dynamic bodies require positive principal inertia")
        }
        switch shape {
        case .sphere: self.size = F3(repeating: size.x)
        default: self.size = size
        }
        self.density = density
        self.friction = friction
        self.dynamicFriction = dynamicFriction ?? friction
        self.restitution = restitution
        self.torsionalFriction = torsionalFriction
        self.position = position
        self.rotation = rotation
        self.velocity = velocity
        self.shape = shape
        self.mass = mass
        self.diagonalInertia = diagonalInertia
        self.gravityScale = gravityScale
    }

    /// Source-compatible initializer for scenes authored before separate
    /// dynamic friction and explicit inertial properties were introduced.
    public init(
        size: F3, density: Float, friction: Float, position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero),
        velocity: F3 = .zero, shape: BodyShape = .box
    ) {
        self.init(
            size: size, density: density, friction: friction,
            dynamicFriction: friction, torsionalFriction: 0,
            position: position,
            rotation: rotation, velocity: velocity, shape: shape,
            mass: nil, diagonalInertia: nil, gravityScale: 1)
    }
}

/// Face polygons supplied with a raw convex support map. They are independent of the
/// serialized convex asset format and use indices into the collider's own vertex array.
package struct ConvexFaceLoops: Sendable, Equatable {
    package var planes: [SIMD4<Float>]
    package var starts: [UInt32]
    package var indices: [UInt32]
    package init(planes: [SIMD4<Float>], starts: [UInt32], indices: [UInt32]) {
        self.planes = planes
        self.starts = starts
        self.indices = indices
    }
}

/// A collision primitive rigidly attached to a `SceneBody`.
///
/// Keeping collision geometry separate from inertial bodies is required by
/// real robot assets: one link can have several deliberately simplified
/// contact shapes, while its mass and principal inertia come from the source
/// MJCF/URDF instead of those shapes. `localPosition` and `localRotation` are
/// expressed in the owning body's frame.
public struct SceneCollider {
    /// Raw support maps and their uploaded vertex ranges use 32-bit unsigned indices.
    public static let maximumRawHullVertices = Int(UInt32.max)
    package var convexFaceLoops: ConvexFaceLoops?

    /// Raw hulls are stored centered. Their source frame remains the one authored by
    /// the caller, including when the producer replaces or moves a live shape.
    package var inlineHullSourceCenter: F3 = .zero
    package var sourceLocalPose: Transform {
        get {
            let center = meshSDF?.center ?? inlineHullSourceCenter
            return Transform(position: localPosition - localRotation.act(center), rotation: localRotation)
        }
        set {
            localPosition = newValue.point(meshSDF?.center ?? inlineHullSourceCenter)
            localRotation = newValue.rotation
        }
    }

    /// The positive local Z half-space boundary. Its broad-phase extent is unbounded.
    public var isInfinitePlane = false
    /// Per-side contact generation distance. Nil uses half the collision scene's resting band.
    public var contactGap: Float?
    /// Outward shift of the physical contact surface, in metres.
    public var surfaceMargin: Float = 0
    public var body: Int
    public var size: F3
    public var friction: Float
    public var dynamicFriction: Float
    /// Contact restitution coefficient in [0, 1]; see `SceneBody.restitution`.
    public var restitution: Float = 0
    /// Effective torsional contact radius in scene-length units. This is a
    /// contact-law property, not extra collision geometry.
    public var torsionalFriction: Float
    public var localPosition: F3
    public var localRotation: Quat
    public var shape: BodyShape
    /// Optional convex-hull vertices in the collider's centered local frame.
    /// When non-empty they replace the analytic `shape` for collision while
    /// `size` remains the local AABB extent used by broad phase/debug tools.
    /// Keeping hull data on colliders (rather than inertial bodies) permits
    /// exact imported robot contact geometry without changing link mass.
    public var convexHullVertices: [F3]
    /// Index into `PhysicsScene.convexAssets` for cooked, shared hull data.
    /// The legacy inline vertices above remain source-compatible, while this
    /// reference lets replicated bodies and compound parts share one immutable
    /// vertex/topology payload instead of copying it into every collider.
    public var convexAssetID: Int?
    /// An immutable triangle-mesh distance field, shared by replicated colliders.
    public private(set) var meshSDF: MeshSDF?
    /// Collision domain used by batched simulations. Group zero is shared
    /// geometry; nonzero groups collide with shared geometry and themselves,
    /// but never with a different nonzero group.
    public var collisionGroup: UInt32
    /// Whether this collider may contact group-zero shared geometry. This is
    /// independent of replica isolation: a policy replay can expose extra
    /// robot primitives to a same-replica projectile without also changing
    /// the task's authored terrain-contact model.
    public var collidesWithSharedGeometry: Bool
    /// Whether this analytic primitive participates in broad-phase and
    /// contact generation. Keeping this independent of `isRendered` lets
    /// imported robot models retain their visual proxy geometry while a task
    /// selects a reduced collision model (for example MuJoCo Playground's
    /// feet-only H1 training scene).
    public var collisionEnabled: Bool
    /// Optional authored display color. Physics ignores this value; when it
    /// is nil the renderer keeps the normal body/graph palette.
    public var renderColor: F3?
    /// Physics collision remains enabled when false; only analytic debug
    /// rendering omits this primitive. Imported robot assets use this for
    /// protective contact geoms that look misleading without the visual mesh.
    public var isRendered: Bool
    /// Preserve the legacy rotation-invariant contact anchor for a centered
    /// standalone round body. Offset compound shapes use material/body-local
    /// anchors so their centers rotate correctly with the link.
    public var usesWorldSpaceRoundAnchor: Bool

    public init(
        body: Int, size: F3, friction: Float,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float = 0,
        restitution: Float = 0,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        shape: BodyShape = .box,
        convexHullVertices: [F3] = [],
        convexAssetID: Int?,
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        usesWorldSpaceRoundAnchor: Bool = false,
        isRendered: Bool = true,
        renderColor: F3? = nil
    ) {
        precondition(body >= 0, "collider requires a valid body owner")
        precondition(
            restitution >= 0 && restitution <= 1,
            "restitution must lie in [0, 1]")
        precondition(
            torsionalFriction >= 0 && torsionalFriction.isFinite,
            "torsional friction must be finite and nonnegative")
        switch shape {
        case .sphere: self.size = F3(repeating: size.x)
        default: self.size = size
        }
        self.body = body
        self.friction = friction
        self.dynamicFriction = dynamicFriction ?? friction
        self.restitution = restitution
        self.torsionalFriction = torsionalFriction
        self.localPosition = localPosition
        self.localRotation = localRotation.normalized
        self.shape = shape
        self.convexHullVertices = convexHullVertices
        self.convexAssetID = convexAssetID
        self.collisionGroup = collisionGroup
        self.collidesWithSharedGeometry = collidesWithSharedGeometry
        self.collisionEnabled = collisionEnabled
        self.isRendered = isRendered
        self.usesWorldSpaceRoundAnchor = usesWorldSpaceRoundAnchor
        self.renderColor = renderColor
    }

    /// Adds a collision mesh with its authored, uncentred source frame.
    public init(
        body: Int, meshSDF: MeshSDF, friction: Float, restitution: Float = 0,
        localPosition: F3 = .zero, localRotation: Quat = Quat(real: 1, imag: .zero),
        collisionGroup: UInt32 = 0
    ) {
        self.init(
            body: body, size: meshSDF.size, friction: friction, restitution: restitution,
            localPosition: localPosition + localRotation.normalized.act(meshSDF.center),
            localRotation: localRotation, collisionGroup: collisionGroup, isRendered: false)
        self.meshSDF = meshSDF
    }

    /// Source- and ABI-compatible initializer from before shared convex
    /// assets were introduced. Asset-backed callers use the overload above
    /// and pass an explicit scene-table index.
    public init(
        body: Int, size: F3, friction: Float,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float = 0,
        restitution: Float = 0,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        shape: BodyShape = .box,
        convexHullVertices: [F3] = [],
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        usesWorldSpaceRoundAnchor: Bool = false,
        isRendered: Bool = true,
        renderColor: F3? = nil
    ) {
        self.init(
            body: body, size: size, friction: friction,
            dynamicFriction: dynamicFriction,
            torsionalFriction: torsionalFriction,
            restitution: restitution,
            localPosition: localPosition, localRotation: localRotation,
            shape: shape, convexHullVertices: convexHullVertices,
            convexAssetID: nil, collisionGroup: collisionGroup,
            collidesWithSharedGeometry: collidesWithSharedGeometry,
            collisionEnabled: collisionEnabled,
            usesWorldSpaceRoundAnchor: usesWorldSpaceRoundAnchor,
            isRendered: isRendered, renderColor: renderColor)
    }
}

/// How a powered hinge converts its command into bounded joint effort.
///
/// All modes have fixed, authored gains. Solver conditioning is never used
/// as actuator state, so the plant remains stationary across timesteps,
/// solver iteration counts, and episode resets.
public enum JointMotorMode: Sendable, Equatable {
    /// Position PD stamped implicitly into the position-level solve. This is
    /// robust for stiff interactive mechanisms and larger timesteps.
    case implicitPositionPD
    /// Position PD evaluated once at the beginning of the physics step and
    /// applied as a constant bounded torque, matching MuJoCo/Isaac control
    /// loops and common robot low-level controllers.
    case explicitTorquePD
    /// Velocity feedback evaluated once per physics step:
    /// `torque = kd * (targetVelocity - jointVelocity)`.
    case velocity
}

public struct SceneJoint {
    /// Elastic rod constitutive law. Mutually exclusive with hinge/motor,
    /// prismatic, fracture, and adaptive joint stiffness parameters.
    public var cable: CableJointMaterial? = nil
    public var bodyA: Int  // -1 = world
    public var bodyB: Int
    public var rA: F3
    public var rB: F3
    public var stiffnessLin: Float
    public var stiffnessAng: Float
    public var fracture: Float
    /// Include linear lambda in the fracture criterion (tension release,
    /// e.g. sling straps). Default false: linear lambda is penalty-scaled
    /// and spikes transiently on hard welds, so it would pop mortar.
    public var fractureLinear: Bool
    /// Hinge axis in body B's LOCAL frame. When set, the angular constraint
    /// leaves rotation about this axis free (1-DOF revolute joint).
    public var hingeAxis: F3?
    /// Translation axis in A's local frame (world frame for bodyA == -1).
    /// Leaves only translation along this axis free. Use stiffnessAng = infinity
    /// to preserve orientation. Limits are signed B-minus-A anchor displacement.
    public var prismaticAxis: F3? = nil
    public var translationLimits: ClosedRange<Float>? = nil
    /// Motor command: hinge angle (radians), or signed B-minus-A anchor
    /// displacement (meters) for an implicit-PD prismatic motor.
    /// Hinge velocity mode uses radians per second.
    public var motorTarget: Float
    /// Absolute joint-effort limit (N·m for hinges, N for sliders).
    /// Zero disables the motor. The name is retained for source compatibility.
    public var motorTorque: Float
    /// Legacy continuous drive rate. Compatibility-authored position motors
    /// advance their wrapped target by this many radians per second.
    public var motorRate: Float
    /// Fixed physical gains. Position modes use both `motorStiffness` (kp)
    /// and `motorDamping` (kd). Velocity mode requires zero stiffness and
    /// uses `motorDamping` as its velocity gain. Damping has units of torque
    /// per angular velocity for hinges; slider gains use N/m and N/(m/s).
    public var motorStiffness: Float
    public var motorDamping: Float
    public var motorMode: JointMotorMode
    /// Reflected rotor/joint inertia about the hinge coordinate (kg m^2).
    /// This is a joint-space mass term, distinct from damping and the two
    /// links' spatial inertia.
    public var armature: Float
    /// Relative angular damping of a ball joint, N m s/rad. Zero adds no loss.
    /// Anchors remain hard; this is independent of whole-body damping.
    public var passiveDamping: Float = 0
    /// Hinge twist limits (radians). lo < hi enables; real arms have them —
    /// without limits a decelerating arm can tumble over the top and wedge.
    public var limitLo: Float
    public var limitHi: Float
    /// GPU hinge stop stiffness (N m / rad); preserve the historical default.
    public var limitStiffness: Float = 4.0e4
    public var response: JointResponse? = nil
    public var breakLoad: JointBreakLoad? = nil
    /// Keep contacts between the two jointed bodies. Off by default: jointed
    /// pairs are excluded from collision, which suits links whose geometry
    /// overlaps at the joint. Turn it on when the parts are shaped to touch,
    /// e.g. a hinged door that must rest on its frame, a latch that must meet
    /// a housing stop, or a hinge whose stop is molded geometry.
    public var collideConnected: Bool = false

    @_disfavoredOverload
    public init(
        bodyA: Int, bodyB: Int, rA: F3, rB: F3,
        stiffnessLin: Float = .infinity, stiffnessAng: Float = 0,
        fracture: Float = .infinity, fractureLinear: Bool = false,
        hingeAxis: F3? = nil, prismaticAxis: F3? = nil,
        translationLimits: ClosedRange<Float>? = nil, motorTarget: Float = 0,
        motorTorque: Float = 0, motorStiffness: Float = 0,
        motorDamping: Float = 0,
        motorMode: JointMotorMode = .implicitPositionPD,
        armature: Float = 0, passiveDamping: Float = 0,
        limitLo: Float = 1, limitHi: Float = -1
    ) {
        precondition(
            motorTarget.isFinite && motorTorque.isFinite
                && motorStiffness.isFinite && motorDamping.isFinite
                && armature.isFinite,
            "motor parameters and armature must be finite")
        precondition(
            motorTorque >= 0 && motorStiffness >= 0
                && motorDamping >= 0 && armature >= 0,
            "motor parameters and armature must be nonnegative")
        if motorTorque > 0 {
            precondition(
                hingeAxis != nil || prismaticAxis != nil,
                "a powered joint must define a hinge or prismatic axis")
            switch motorMode {
            case .implicitPositionPD, .explicitTorquePD:
                precondition(
                    motorStiffness > 0,
                    "position PD requires positive stiffness")
            case .velocity:
                precondition(
                    motorStiffness == 0 && motorDamping > 0,
                    "velocity control requires zero stiffness and positive damping")
            }
        }
        self.bodyA = bodyA
        self.bodyB = bodyB
        self.rA = rA
        self.rB = rB
        self.stiffnessLin = stiffnessLin
        self.stiffnessAng = stiffnessAng
        self.fracture = fracture
        self.fractureLinear = fractureLinear
        self.hingeAxis = hingeAxis.map(normalize)
        self.prismaticAxis = prismaticAxis
        self.translationLimits = translationLimits
        self.motorTarget = motorTarget
        self.motorTorque = motorTorque
        self.motorRate = 0
        self.motorStiffness = motorStiffness
        self.motorDamping = motorDamping
        self.motorMode = motorMode
        precondition(passiveDamping.isFinite && passiveDamping >= 0)
        precondition(
            passiveDamping == 0
                || (hingeAxis == nil && prismaticAxis == nil
                    && stiffnessLin == .infinity && stiffnessAng == 0),
            "scene passive damping currently requires a ball joint")
        self.passiveDamping = passiveDamping
        self.armature = armature
        self.limitLo = limitLo
        self.limitHi = limitHi
    }

    /// Source-compatible motor initializer. The original motor was a
    /// bounded position servo with a fixed gain of 400; a nonzero rate
    /// continuously advanced that servo's wrapped target.
    public init(
        bodyA: Int, bodyB: Int, rA: F3, rB: F3,
        stiffnessLin: Float = .infinity, stiffnessAng: Float = 0,
        fracture: Float = .infinity, fractureLinear: Bool = false,
        hingeAxis: F3? = nil, motorTarget: Float = 0,
        motorTorque: Float = 0, motorRate: Float = 0,
        limitLo: Float = 1, limitHi: Float = -1
    ) {
        precondition(motorRate.isFinite, "motor rate must be finite")
        self.init(
            bodyA: bodyA, bodyB: bodyB, rA: rA, rB: rB,
            stiffnessLin: stiffnessLin, stiffnessAng: stiffnessAng,
            fracture: fracture, fractureLinear: fractureLinear,
            hingeAxis: hingeAxis, motorTarget: motorTarget,
            motorTorque: motorTorque,
            motorStiffness: motorTorque > 0 ? 400 : 0,
            motorDamping: 0,
            motorMode: .implicitPositionPD,
            armature: 0, limitLo: limitLo, limitHi: limitHi)
        self.motorRate = motorRate
    }
}

/// Cloth surface triangle over three 3-DOF particles. Triangles are the
/// collision surface of thin soft bodies (V-T and E-E contacts, plus rigid
/// features against the face), and — when mu > 0 — StVK membrane elements
/// with quadratic bending across shared edges (bend > 0).
public struct SceneTri {
    public var ids: (Int, Int, Int)
    public var mu: Float  // membrane shear/stretch stiffness (0 = contact only)
    public var lambda: Float  // membrane area-preservation stiffness
    public var bend: Float  // bending stiffness across shared edges
    /// Enables self-contact for this connected soft surface. Inter-component
    /// contact remains enabled. Thin shells default to self-contact.
    public var selfCollisionEnabled: Bool

    public init(
        ids: (Int, Int, Int), mu: Float = 0, lambda: Float = 0,
        bend: Float = 0, selfCollisionEnabled: Bool = true
    ) {
        self.ids = ids
        self.mu = mu
        self.lambda = lambda
        self.bend = bend
        self.selfCollisionEnabled = selfCollisionEnabled
    }
}

/// Stable Neo-Hookean tetrahedron over four 3-DOF particles.
public struct SceneTet {
    public var ids: (Int, Int, Int, Int)
    public var mu: Float
    public var lambda: Float
    /// Whether non-adjacent boundary primitives in this connected tet body
    /// may collide with one another. Inter-body soft contact is always
    /// enabled. Keeping volumetric self-contact explicit avoids spending the
    /// surface collision budget on ordinary local volume deformation, while
    /// still allowing foldable or hollow tet assets to opt in.
    public var selfCollisionEnabled: Bool

    public init(ids: (Int, Int, Int, Int), mu: Float, lambda: Float) {
        self.init(
            ids: ids, mu: mu, lambda: lambda,
            selfCollisionEnabled: false)
    }

    public init(
        ids: (Int, Int, Int, Int), mu: Float, lambda: Float,
        selfCollisionEnabled: Bool
    ) {
        self.ids = ids
        self.mu = mu
        self.lambda = lambda
        self.selfCollisionEnabled = selfCollisionEnabled
    }
}

/// A visual-only vertex embedded in a simulated tetrahedron. The four ids
/// point at 3-DOF soft-body particles; `weights` are rest-pose barycentric
/// coordinates in that tet. Rendering updates this vertex from the current
/// tet deformation every frame, while collision remains owned by the tet
/// boundary triangles.
public struct SceneSkinnedVertex {
    public var color: F3?
    public var ids: (Int, Int, Int, Int)
    public var weights: SIMD4<Float>
    public var restNormal: F3
    public var restInv0: F3
    public var restInv1: F3
    public var restInv2: F3

    public init(
        ids: (Int, Int, Int, Int), weights: SIMD4<Float>,
        restNormal: F3,
        restInv0: F3 = .zero,
        restInv1: F3 = .zero,
        restInv2: F3 = .zero, color: F3? = nil
    ) {
        self.color = color
        self.ids = ids
        self.weights = weights
        self.restNormal = restNormal
        self.restInv0 = restInv0
        self.restInv1 = restInv1
        self.restInv2 = restInv2
    }
}

/// Visual mesh skinned to a tetrahedral soft body. Triangles index the local
/// `vertices` array. This mesh is not used for contact generation.
public struct SceneSkinnedMesh {
    public var vertices: [SceneSkinnedVertex]
    public var triangles: [(Int, Int, Int)]
    public var bodyIDs: [Int]

    public init(
        vertices: [SceneSkinnedVertex],
        triangles: [(Int, Int, Int)],
        bodyIDs: [Int] = []
    ) {
        self.vertices = vertices
        self.triangles = triangles
        self.bodyIDs = bodyIDs
    }
}

/// A visual-only triangle mesh rigidly attached to a simulated body. Physics
/// remains owned by the body's authored primitive/convex colliders; this mesh
/// exists so imported CAD can retain its true appearance without turning a
/// high-resolution triangle surface into dynamic contact geometry.
public struct SceneRigidMesh {
    public var body: Int
    public var vertices: [F3]
    public var normals: [F3]
    public var triangles: [(Int, Int, Int)]
    public var localPosition: F3
    public var localRotation: Quat
    public var color: F3
    public var roughness: Float
    public var metallic: Float
    public var textureCoordinates: [SIMD2<Float>]
    public var materialID: UInt32

    public init(
        body: Int, mesh: SurfaceMesh,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        color: F3 = F3(0.24, 0.28, 0.34),
        roughness: Float = 0.45, metallic: Float = 0,
        textureCoordinates: [SIMD2<Float>] = [], materialID: UInt32 = 0
    ) {
        precondition(body >= 0)
        precondition(
            roughness.isFinite && metallic.isFinite
                && (0...1).contains(roughness) && (0...1).contains(metallic),
            "PBR roughness and metallic must be in 0...1")
        self.body = body
        vertices = mesh.vertices
        normals = mesh.normals
        triangles = mesh.triangles
        self.localPosition = localPosition
        self.localRotation = localRotation.normalized
        self.color = color
        precondition(textureCoordinates.isEmpty || textureCoordinates.count == mesh.vertices.count)
        precondition(materialID <= 16_777_216)
        self.textureCoordinates = textureCoordinates
        self.materialID = materialID
        self.roughness = roughness
        self.metallic = metallic
    }
}

public struct SceneSpring {
    public var bodyA: Int
    public var bodyB: Int
    public var rA: F3
    public var rB: F3
    public var stiffness: Float
    public var rest: Float  // < 0: use current distance
    /// Hard rod: inextensible distance element handled with the augmented
    /// Lagrangian dual machinery (paper's hard constraints).
    public var hard: Bool

    public init(
        bodyA: Int, bodyB: Int, rA: F3, rB: F3, stiffness: Float,
        rest: Float = -1, hard: Bool = false
    ) {
        self.bodyA = bodyA
        self.bodyB = bodyB
        self.rA = rA
        self.rB = rB
        self.stiffness = stiffness
        self.rest = rest
        self.hard = hard
    }
}

/// Kinematic rotation applied to a static body every step (e.g. rollers,
/// paddle wheels). The body stays mass-0 for the solver; only its pose is
/// advanced, and contacts react to the new pose mechanically.
public struct SceneSpinner {
    public var body: Int
    public var axis: F3
    public var omega: Float  // rad/s

    public init(body: Int, axis: F3, omega: Float) {
        self.body = body
        self.axis = normalize(axis)
        self.omega = omega
    }
}

/// A rigid-body pair that must not generate contacts. This complements the
/// automatic exclusion of directly jointed and spring-connected bodies and
/// maps directly to MJCF `<exclude>` entries.
public struct SceneCollisionExclusion {
    public var bodyA: Int
    public var bodyB: Int

    public init(bodyA: Int, bodyB: Int) {
        precondition(bodyA >= 0 && bodyB >= 0 && bodyA != bodyB)
        self.bodyA = bodyA
        self.bodyB = bodyB
    }
}

public struct SimSettings {
    public var dt: Float = 1.0 / 60.0
    public var gravity: Float = -10.0
    public var iterations: Int = 10
    /// Normal contact slop/detection margin in scene length units. Legacy
    /// meter-scale demos use 1 cm; centimeter-scale robotics tasks should use
    /// a smaller value so thin workpieces do not rest deeply interpenetrated.
    /// This is also the rigid-contact equilibrium skin, so an oversized value
    /// visibly permits geometry to settle below the rendered surface.
    public var collisionMargin: Float = 0.01
    /// Optional cap on additional rigid contact prediction from witness closing velocity.
    public var speculativeContactGapMax: Float?
    /// Optional contact slop for deformable V-T, E-E, and rigid-triangle
    /// constraints. `nil` preserves the legacy radius-scaled 2 mm...1 cm
    /// heuristic. Small-scale manipulation scenes can choose a tighter value
    /// without shrinking the rigid broadphase margin for the whole robot.
    /// Must be finite and strictly positive when set.
    public var deformableCollisionMargin: Float? = nil
    /// Bitwise-reproducible solves for scenes with cloth or tets. Deformable
    /// scenes normally color only their mesh topology and let contacts and
    /// bending hinges between same-color bodies race (an unordered Jacobi
    /// step), which the penalty contacts tolerate but which makes every run
    /// differ at the last bit and, in contact-rich or chaotic scenes, far
    /// beyond it. With this on, such scenes use the per-frame contact-aware
    /// coloring rigid scenes already use, so every coupling is strictly
    /// ordered. Costs more colors (more primal dispatches per iteration) and
    /// a per-frame recoloring. Rigid-only scenes are reproducible either way.
    public var deterministic: Bool = false
    /// Compaction stiffening for tetrahedral soft bodies. The stable
    /// Neo-Hookean volume term is bounded as a tet is crushed flat, so a
    /// low-modulus plush pinched by a torque-limited gripper collapses to a
    /// sheet with no grip. Below volume ratio `tetCompactionOnset` (0 = off)
    /// the bulk stiffness is raised by `tetCompactionGain` times lambda,
    /// modelling stuffing that compacts and then stiffens sharply. Softness
    /// in bending, shear and moderate compression is unchanged.
    public var tetCompactionOnset: Float = 0
    public var tetCompactionGain: Float = 0
    public var frictionCombineMode: FrictionCombineMode = .geometricMean
    /// Restitution pair combination for impulse-level backends. `.average`
    /// matches Newton Steel (arithmetic mean of finite coefficients).
    /// The AVBD backend has no restitution model and ignores this setting.
    public var restitutionCombineMode: RestitutionCombineMode = .average
    public var alpha: Float = 0.99
    // 10000 matches the reference avbd-demo3d default (its in-code note
    // calls the higher, unit-split betas "a minor upgrade from the paper");
    // 5000 was an early-port value and converges visibly slower on stacks.
    public var betaLin: Float = 10000.0
    public var betaAng: Float = 100.0
    public var gamma: Float = 0.999
    /// Dual variable bound (paper Sec. 4): prevents unbounded force
    /// accumulation when conflicting contacts cannot all be satisfied
    /// (e.g. wedged chainmail links). Large = effectively off.
    public var lambdaMax: Float = 1.0e6
    /// Hard-rod dual decay exponent vs per-frame rod rotation (0 = off).
    /// Carried lambda re-applied along rotated rod directions pumps the
    /// pendulum modes of swinging sheets.
    public var rodDecayPow: Float = 0
    /// Per-second damping applied to non-ballistic 3-DOF particle velocity
    /// residuals only. Uniform gravity is preserved so soft bodies and
    /// rigid bodies free-fall at the same rate; damping bleeds
    /// solver/contact/internal jitter.
    public var particleDamping: Float = 0
    /// Isotropic viscous drag for rigid-body translation and rotation
    /// (per second). Zero preserves legacy ballistic behavior. Hanging-chain
    /// form finding uses modest drag to model thread/air dissipation so the
    /// apparatus converges instead of oscillating indefinitely.
    public var rigidLinearDamping: Float = 0
    public var rigidAngularDamping: Float = 0
    /// Internal sheet viscosity: per-frame blend of each particle velocity
    /// toward its topological 1-ring average (0..1). Damps relative flutter
    /// (bending-rate viscosity), preserves bulk motion.
    public var clothViscosity: Float = 0
    /// Default camera framing for this scene: orbit distance and target
    /// height (0 = renderer default). Small cloth rigs drown at the
    /// rigid-rig default distance of 30.
    public var cameraDistance: Float = 0
    public var cameraTargetZ: Float = 0
    /// Optional scene-specific camera framing. NaN means that the renderer's
    /// interactive default remains in charge. These values affect rendering
    /// only; training scenes and physics never consume them.
    public var cameraTargetX: Float = .nan
    public var cameraTargetY: Float = .nan
    public var cameraAzimuth: Float = .nan
    public var cameraElevation: Float = .nan
    /// Cloth render thickness as a fraction of the contact radius.
    /// 0 (default) = flat sheets: one layer, no extrusion, no hem rims.
    /// 1 = extrude the full contact skin (layered cloth visually touches).
    /// Tet-boundary surfaces always keep their outward offset.
    public var clothRenderScale: Float = 0

    public init() {}
}

public struct PhysicsScene {
    public var name: String
    public var bodies: [SceneBody] = []
    public var colliders: [SceneCollider] = []
    /// Immutable cooked convex geometry shared by collider instances.
    public private(set) var convexAssets: [ConvexHullAsset] = []
    /// Digest-to-index accelerator for immutable registered geometry. Exact
    /// digest-preimage equality still closes the collision boundary.
    private var convexAssetIndexByDigest: [String: Int] = [:]
    public var joints: [SceneJoint] = []
    public internal(set) var cables: [SceneCable] = []
    /// Optional coarse SE(3) solver blocks for stiff deformable assemblies.
    /// This accelerates their shared motion; every vertex retains its ordinary
    /// deformation DOFs. Groups must be disjoint and contain complete elastic
    /// elements. Metal supports solids with shell features and ball-joint
    /// handles; Planar-DAT, volume self-contact and torsional contact are rejected.
    public var rigidMotionGroups: [[Int]] = []
    public var springs: [SceneSpring] = []
    public var tets: [SceneTet] = []
    public var tris: [SceneTri] = []
    public var skinnedMeshes: [SceneSkinnedMesh] = []
    public var rigidMeshes: [SceneRigidMesh] = []
    public var spinners: [SceneSpinner] = []
    public var collisionExclusions: [SceneCollisionExclusion] = []
    public var settings = SimSettings()

    public init(name: String) {
        self.name = name
    }

    /// Conservative, pose-independent collision eligibility shared by backend
    /// preflight checks. Broad phases still apply their spatial tests later;
    /// this predicate only removes pairs that can never produce a force.
    package func canPotentiallyCollide(
        colliderA aIndex: Int, colliderB bIndex: Int
    ) -> Bool {
        guard colliders.indices.contains(aIndex),
            colliders.indices.contains(bIndex), aIndex != bIndex
        else {
            return false
        }
        let a = colliders[aIndex]
        let b = colliders[bIndex]
        guard a.collisionEnabled, b.collisionEnabled,
            bodies.indices.contains(a.body), bodies.indices.contains(b.body),
            a.body != b.body,
            bodies[a.body].isDynamic || bodies[b.body].isDynamic
        else {
            return false
        }
        if a.collisionGroup != 0 && b.collisionGroup != 0
            && a.collisionGroup != b.collisionGroup
        {
            return false
        }
        if a.collisionGroup == 0 && b.collisionGroup != 0
            && !b.collidesWithSharedGeometry
        {
            return false
        }
        if b.collisionGroup == 0 && a.collisionGroup != 0
            && !a.collidesWithSharedGeometry
        {
            return false
        }

        let lower = min(a.body, b.body)
        let upper = max(a.body, b.body)
        if collisionExclusions.contains(where: {
            min($0.bodyA, $0.bodyB) == lower
                && max($0.bodyA, $0.bodyB) == upper
        }) {
            return false
        }
        if joints.contains(where: {
            $0.bodyA >= 0 && !$0.collideConnected
                && min($0.bodyA, $0.bodyB) == lower
                && max($0.bodyA, $0.bodyB) == upper
        }) {
            return false
        }
        if springs.contains(where: {
            min($0.bodyA, $0.bodyB) == lower
                && max($0.bodyA, $0.bodyB) == upper
        }) {
            return false
        }
        return true
    }

    @discardableResult
    @_disfavoredOverload
    public mutating func addBody(
        size: F3, density: Float, friction: Float,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float = 0,
        restitution: Float = 0, position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero),
        velocity: F3 = .zero, shape: BodyShape = .box,
        mass: Float? = nil,
        diagonalInertia: F3? = nil,
        gravityScale: Float = 1,
        collisionGroup: UInt32 = 0,
        collisionEnabled: Bool = true
    ) -> Int {
        bodies.append(
            SceneBody(
                size: size, density: density, friction: friction,
                dynamicFriction: dynamicFriction,
                torsionalFriction: torsionalFriction,
                position: position, rotation: rotation, velocity: velocity,
                shape: shape, mass: mass,
                diagonalInertia: diagonalInertia,
                gravityScale: gravityScale,
                restitution: restitution))
        let body = bodies.count - 1
        if collisionEnabled {
            colliders.append(
                SceneCollider(
                    body: body, size: size, friction: friction,
                    dynamicFriction: dynamicFriction,
                    torsionalFriction: torsionalFriction,
                    restitution: restitution, shape: shape,
                    convexAssetID: nil,
                    collisionGroup: collisionGroup,
                    // Only shapes whose closest point is rotation-invariant about
                    // their centre keep a world-space contact anchor. A dynamic
                    // capsule is a long link: its contact point is a material
                    // point that must rotate with the body, and the narrowphase
                    // only restores static-friction anchors for body-local
                    // anchors. A static capsule never rotates, so both forms are
                    // identical and the world offset keeps existing rail scenes
                    // on their exact float trajectory.
                    usesWorldSpaceRoundAnchor: shape == .sphere || shape == .torus
                        || (shape == .capsule && !bodies[body].isDynamic)))
        }
        return body
    }

    /// Source-compatible body insertion using the original material model.
    @discardableResult
    public mutating func addBody(
        size: F3, density: Float, friction: Float,
        position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero),
        velocity: F3 = .zero,
        shape: BodyShape = .box
    ) -> Int {
        addBody(
            size: size, density: density, friction: friction,
            dynamicFriction: friction, torsionalFriction: 0,
            position: position,
            rotation: rotation, velocity: velocity, shape: shape,
            mass: nil, diagonalInertia: nil, gravityScale: 1,
            collisionGroup: 0, collisionEnabled: true)
    }

    /// Attach an additional collision primitive without changing body mass or
    /// inertia. Imported robot links normally call `addBody(...,
    /// collisionEnabled: false)` and then add every source collision geom.
    /// Omitted coefficients inherit the body material. An explicit `friction`
    /// supplies both Coulomb coefficients unless `dynamicFriction` is also set,
    /// matching SceneBody and SceneCollider's single-coefficient constructors.
    @discardableResult
    public mutating func addCollider(
        body: Int, size: F3,
        friction: Float? = nil,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float? = nil,
        restitution: Float? = nil,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        shape: BodyShape = .box,
        convexHullVertices: [F3] = [],
        convexAssetID: Int?,
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        isRendered: Bool = true,
        renderColor: F3? = nil
    ) -> Int {
        precondition(bodies.indices.contains(body), "collider owner out of range")
        precondition(
            convexAssetID == nil
                || convexAssets.indices.contains(convexAssetID!),
            "convex collider asset out of range")
        precondition(
            convexAssetID == nil || convexHullVertices.isEmpty,
            "a collider cannot use both inline and shared convex geometry")
        colliders.append(
            SceneCollider(
                body: body, size: size, friction: friction ?? bodies[body].friction,
                dynamicFriction: dynamicFriction
                    ?? friction ?? bodies[body].dynamicFriction,
                torsionalFriction: torsionalFriction
                    ?? bodies[body].torsionalFriction,
                restitution: restitution ?? bodies[body].restitution,
                localPosition: localPosition, localRotation: localRotation,
                shape: shape, convexHullVertices: convexHullVertices,
                convexAssetID: convexAssetID,
                collisionGroup: collisionGroup,
                collidesWithSharedGeometry: collidesWithSharedGeometry,
                collisionEnabled: collisionEnabled,
                usesWorldSpaceRoundAnchor: false,
                isRendered: isRendered,
                renderColor: renderColor))
        return colliders.count - 1
    }

    /// Compatibility overload retaining the original public function type.
    @discardableResult
    public mutating func addCollider(
        body: Int, size: F3,
        friction: Float? = nil,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float? = nil,
        restitution: Float? = nil,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        shape: BodyShape = .box,
        convexHullVertices: [F3] = [],
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        isRendered: Bool = true,
        renderColor: F3? = nil
    ) -> Int {
        addCollider(
            body: body, size: size, friction: friction,
            dynamicFriction: dynamicFriction,
            torsionalFriction: torsionalFriction,
            restitution: restitution,
            localPosition: localPosition, localRotation: localRotation,
            shape: shape, convexHullVertices: convexHullVertices,
            convexAssetID: nil, collisionGroup: collisionGroup,
            collidesWithSharedGeometry: collidesWithSharedGeometry,
            collisionEnabled: collisionEnabled, isRendered: isRendered,
            renderColor: renderColor)
    }

    /// Register immutable cooked hull geometry once. Stable identity is used
    /// only as a fast lookup; equality closes the hash-collision boundary.
    @discardableResult
    public mutating func registerConvexAsset(_ asset: ConvexHullAsset) -> Int {
        if let existing = convexAssetIndexByDigest[asset.digest] {
            precondition(
                convexAssets[existing].hasSameDigestGeometry(as: asset),
                "convex asset digest collision")
            return existing
        }
        convexAssets.append(asset)
        let index = convexAssets.count - 1
        convexAssetIndexByDigest[asset.digest] = index
        return index
    }

    /// Attach a validated shared convex hull to a rigid body. Asset vertices
    /// remain in their source mesh frame; the runtime derives a centered
    /// support representation without changing this authored transform.
    @discardableResult
    public mutating func addConvexCollider(
        body: Int, asset: ConvexHullAsset, friction: Float? = nil,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float? = nil,
        restitution: Float? = nil,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        isRendered: Bool = false,
        renderColor: F3? = nil
    ) -> Int {
        let assetID = registerConvexAsset(asset)
        let registeredAsset = convexAssets[assetID]
        let geometryBounds = registeredAsset.geometryBounds()
        return addCollider(
            body: body,
            size: geometryBounds.max - geometryBounds.min,
            friction: friction, dynamicFriction: dynamicFriction,
            torsionalFriction: torsionalFriction,
            restitution: restitution,
            localPosition: localPosition, localRotation: localRotation,
            shape: .box, convexAssetID: assetID,
            collisionGroup: collisionGroup,
            collidesWithSharedGeometry: collidesWithSharedGeometry,
            collisionEnabled: collisionEnabled, isRendered: isRendered,
            renderColor: renderColor)
    }

    /// Attach every part of a cooked convex decomposition to one inertial
    /// body. Parts preserve the caller's transform/material/filter contract;
    /// no part contributes mass or inertia a second time.
    @discardableResult
    public mutating func addConvexCompound(
        body: Int, asset: ConvexCompoundAsset, friction: Float? = nil,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float? = nil,
        restitution: Float? = nil,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        isRendered: Bool = false
    ) -> [Int] {
        asset.parts.map { part in
            addConvexCollider(
                body: body, asset: part, friction: friction,
                dynamicFriction: dynamicFriction,
                torsionalFriction: torsionalFriction,
                restitution: restitution,
                localPosition: localPosition, localRotation: localRotation,
                collisionGroup: collisionGroup,
                collidesWithSharedGeometry: collidesWithSharedGeometry,
                collisionEnabled: collisionEnabled,
                isRendered: isRendered)
        }
    }

    /// Attach an authored convex hull to a rigid body. `vertices` are in the
    /// supplied collider frame and need not be centered; this method derives
    /// a tight AABB and shifts the collider origin without changing geometry.
    /// This compatibility path stores centered inline vertices. New assets
    /// should use `addConvexCollider(body:asset:...)` so replicas share one
    /// validated topology payload.
    @discardableResult
    public mutating func addConvexCollider(
        body: Int, vertices: [F3], friction: Float? = nil,
        dynamicFriction: Float? = nil,
        torsionalFriction: Float? = nil,
        restitution: Float? = nil,
        localPosition: F3 = .zero,
        localRotation: Quat = Quat(real: 1, imag: .zero),
        collisionGroup: UInt32 = 0,
        collidesWithSharedGeometry: Bool = true,
        collisionEnabled: Bool = true,
        isRendered: Bool = false
    ) -> Int {
        precondition(bodies.indices.contains(body), "collider owner out of range")
        precondition(
            vertices.count >= 4 && vertices.count <= SceneCollider.maximumRawHullVertices,
            "a raw convex collider needs at least four vertices with 32-bit indices")
        var lo = F3(repeating: .greatestFiniteMagnitude)
        var hi = F3(repeating: -.greatestFiniteMagnitude)
        for vertex in vertices {
            precondition(
                vertex.x.isFinite && vertex.y.isFinite && vertex.z.isFinite,
                "convex collider vertices must be finite")
            lo = simd_min(lo, vertex)
            hi = simd_max(hi, vertex)
        }
        let center = (lo + hi) * 0.5
        let centered = vertices.map { $0 - center }
        let normalizedRotation = localRotation.normalized
        let index = addCollider(
            body: body, size: hi - lo, friction: friction,
            dynamicFriction: dynamicFriction,
            torsionalFriction: torsionalFriction,
            restitution: restitution,
            localPosition: localPosition + normalizedRotation.act(center),
            localRotation: normalizedRotation, shape: .box,
            convexHullVertices: centered,
            convexAssetID: nil,
            collisionGroup: collisionGroup,
            collidesWithSharedGeometry: collidesWithSharedGeometry,
            collisionEnabled: collisionEnabled, isRendered: isRendered)
        colliders[index].inlineHullSourceCenter = center
        return index
    }

    @discardableResult
    public mutating func addSphere(
        diameter: Float, density: Float, friction: Float,
        torsionalFriction: Float = 0,
        position: F3, velocity: F3 = .zero,
        restitution: Float = 0
    ) -> Int {
        addBody(
            size: F3(repeating: diameter), density: density, friction: friction,
            torsionalFriction: torsionalFriction,
            restitution: restitution, position: position,
            velocity: velocity, shape: .sphere)
    }

    @discardableResult
    public mutating func addCapsule(
        length: Float, radius: Float, density: Float,
        friction: Float,
        torsionalFriction: Float = 0, position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero),
        velocity: F3 = .zero,
        restitution: Float = 0
    ) -> Int {
        addBody(
            size: F3(length, radius, 0), density: density, friction: friction,
            torsionalFriction: torsionalFriction,
            restitution: restitution, position: position,
            rotation: rotation, velocity: velocity, shape: .capsule)
    }

    @discardableResult
    public mutating func addTorus(
        major: Float, minor: Float, density: Float,
        friction: Float,
        torsionalFriction: Float = 0, position: F3,
        rotation: Quat = Quat(real: 1, imag: .zero),
        velocity: F3 = .zero,
        restitution: Float = 0
    ) -> Int {
        addBody(
            size: F3(major, minor, 0), density: density, friction: friction,
            torsionalFriction: torsionalFriction,
            restitution: restitution,
            position: position, rotation: rotation, velocity: velocity,
            shape: .torus)
    }

    public mutating func addJoint(_ j: SceneJoint) { joints.append(j) }
    public mutating func addSpinner(_ sp: SceneSpinner) { spinners.append(sp) }
    public mutating func addCollisionExclusion(bodyA: Int, bodyB: Int) {
        precondition(
            bodies.indices.contains(bodyA) && bodies.indices.contains(bodyB),
            "collision exclusion body out of range")
        collisionExclusions.append(.init(bodyA: bodyA, bodyB: bodyB))
    }

    /// Adds an inert joint slot for interactive dragging (stiffness 0 keeps
    /// it disabled until a physics backend activates it). Returns its index.
    @discardableResult
    public mutating func addDragSlot() -> Int {
        joints.append(
            SceneJoint(
                bodyA: -1, bodyB: 0, rA: .zero, rB: .zero,
                stiffnessLin: 0, stiffnessAng: 0))
        return joints.count - 1
    }
    /// Add a 3-DOF particle (soft-body vertex). `mass` is explicit since
    /// particles represent lumped vertex mass, not volume.
    @discardableResult
    public mutating func addParticle(
        radius: Float, mass: Float, friction: Float = 0.5,
        position: F3, velocity: F3 = .zero
    ) -> Int {
        // density chosen so the sphere volume formula reproduces `mass`
        let vol = 4.0 / 3.0 * Float.pi * radius * radius * radius
        var b = SceneBody(
            size: F3(repeating: radius * 2), density: mass / vol,
            friction: friction, position: position,
            velocity: velocity, shape: .sphere)
        b.isParticle = true
        bodies.append(b)
        let body = bodies.count - 1
        colliders.append(
            SceneCollider(
                body: body, size: b.size, friction: friction, shape: .sphere,
                convexAssetID: nil,
                usesWorldSpaceRoundAnchor: true))
        return body
    }

    public mutating func addSpring(_ s: SceneSpring) { springs.append(s) }
    public mutating func addTet(_ t: SceneTet) { tets.append(t) }
    public mutating func addTri(_ t: SceneTri) { tris.append(t) }
    public mutating func addSkinnedMesh(_ m: SceneSkinnedMesh) { skinnedMeshes.append(m) }

    /// Attach detailed rendering geometry without adding mass or collision.
    public mutating func addRigidMesh(_ mesh: SceneRigidMesh) {
        precondition(bodies.indices.contains(mesh.body), "rigid mesh owner out of range")
        precondition(
            mesh.vertices.count == mesh.normals.count,
            "rigid mesh needs one normal per vertex")
        rigidMeshes.append(mesh)
    }

}

/// Physics features a scene actually uses, so multi-backend hosts can ask
/// "which engines can run this scene?" instead of hard-coding pairings.
/// Backends publish a supported set; a scene computes its required set.
public struct SceneFeatures: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    public static let rigidBodies = SceneFeatures(rawValue: 1 << 0)
    public static let hingeJoints = SceneFeatures(rawValue: 1 << 1)
    public static let sphericalJoints = SceneFeatures(rawValue: 1 << 2)
    public static let weldJoints = SceneFeatures(rawValue: 1 << 3)
    public static let convexHulls = SceneFeatures(rawValue: 1 << 4)
    public static let capsules = SceneFeatures(rawValue: 1 << 5)
    public static let tori = SceneFeatures(rawValue: 1 << 6)
    /// Static geometry other than the z = 0 ground plane.
    public static let customStaticGeometry = SceneFeatures(rawValue: 1 << 7)
    public static let particles = SceneFeatures(rawValue: 1 << 8)
    public static let cloth = SceneFeatures(rawValue: 1 << 9)
    public static let softBodies = SceneFeatures(rawValue: 1 << 10)
    public static let springs = SceneFeatures(rawValue: 1 << 11)
    public static let restitution = SceneFeatures(rawValue: 1 << 12)
    /// Authored motion of world-fixed collision surfaces.
    public static let kinematicSurfaces = SceneFeatures(rawValue: 1 << 13)
    /// Authored contact-normal twisting resistance.
    public static let torsionalFriction = SceneFeatures(rawValue: 1 << 14)
    public static let meshSDF = SceneFeatures(rawValue: 1 << 15)
}

extension PhysicsScene {
    /// The feature set this scene requires from a backend.
    public var requiredFeatures: SceneFeatures {
        var f: SceneFeatures = []
        for body in bodies {
            if body.isParticle {
                f.insert(.particles)
                continue
            }
            if body.isDynamic {
                f.insert(.rigidBodies)
                if body.restitution > 0 { f.insert(.restitution) }
                if body.torsionalFriction > 0 { f.insert(.torsionalFriction) }
                switch body.shape {
                case .capsule: f.insert(.capsules)
                case .torus: f.insert(.tori)
                default: break
                }
            } else {
                // Static bodies other than a ground slab at/below z = 0
                // require general static collision.
                let top = body.position.z + body.size.z / 2
                if body.shape != .box || top > 1e-4 {
                    f.insert(.customStaticGeometry)
                }
            }
        }
        for collider in colliders {
            if collider.collisionEnabled && collider.meshSDF != nil { f.insert(.meshSDF) }
            if !collider.convexHullVertices.isEmpty || collider.convexAssetID != nil {
                f.insert(.convexHulls)
            }
            if collider.shape == .capsule { f.insert(.capsules) }
            if collider.restitution > 0 { f.insert(.restitution) }
            if collider.torsionalFriction > 0 {
                f.insert(.torsionalFriction)
            }
        }
        for joint in joints {
            if joint.hingeAxis != nil {
                f.insert(.hingeJoints)
            } else if joint.stiffnessAng > 0 {
                f.insert(.weldJoints)
            } else {
                f.insert(.sphericalJoints)
            }
        }
        if !springs.isEmpty { f.insert(.springs) }
        if !spinners.isEmpty { f.insert(.kinematicSurfaces) }
        if !tris.isEmpty { f.insert(.cloth) }
        if !tets.isEmpty { f.insert(.softBodies) }
        return f
    }
}
