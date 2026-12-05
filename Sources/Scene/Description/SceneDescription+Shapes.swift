// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

extension SceneDescription {
    /// Collision geometry, in the shape's own frame.
    public enum Geometry: Sendable, Equatable {
        case sphere(radius: Double)
        /// Axis along local Z; `halfLength` excludes the caps.
        case capsule(radius: Double, halfLength: Double)
        case box(halfExtents: SIMD3<Double>)
        case ellipsoid(radii: SIMD3<Double>)
        /// Radius at the ends and half-height along local Z. Nonzero barrel radius bows the sides outward.
        case cylinder(radius: Double, halfLength: Double, barrelRadius: Double = 0)
        /// Axis along local Z, apex at +halfLength.
        case cone(radius: Double, halfLength: Double)
        case convexHull(ConvexHull)
        case meshSDF(MeshSDF)
        /// A zero-thickness rectangle in local XY. Each dimension is a half extent.
        case rectangularPlane(halfExtents: SIMD2<Double>)
        /// The infinite plane z = 0 of the shape frame, normal +Z.
        case plane

        /// Bounding radius when a shape contributes to a body envelope without a contact leaf.
        package var patchRadius: Double {
            switch self {
            case let .sphere(radius): return radius
            case let .capsule(radius, halfLength), let .cylinder(radius, halfLength, _),
                 let .cone(radius, halfLength): return radius + halfLength
            case let .box(halfExtents): return simd_length(halfExtents)
            case let .ellipsoid(radii): return radii.max()
            case let .rectangularPlane(halfExtents): return simd_length(halfExtents)
            case .plane: return 1e6
            case let .meshSDF(field): return Double(simd_length(field.center) + 0.5 * simd_length(field.size))
            case let .convexHull(hull):
                guard let first = hull.vertices.first else { return 0 }
                var lower = first, upper = first
                for point in hull.vertices.dropFirst() {
                    lower = simd_min(lower, point)
                    upper = simd_max(upper, point)
                }
                return 0.5 * Double(simd_length(upper - lower))
            }
        }

        public var name: String {
            switch self {
            case .sphere: return "sphere"
            case .capsule: return "capsule"
            case .box: return "box"
            case .ellipsoid: return "ellipsoid"
            case .cylinder: return "cylinder"
            case .cone: return "cone"
            case .convexHull: return "convex hull"
            case .meshSDF: return "mesh SDF"
            case .rectangularPlane: return "rectangular plane"
            case .plane: return "plane"
            }
        }
    }

    /// Contact material of a shape. Pair values are the average of the two shapes'.
    public struct Material: Sendable, Equatable {
        /// Coulomb friction coefficient.
        public var friction: Double
        /// Restitution coefficient in [0, 1].
        public var restitution: Double
        /// Normal contact stiffness [N/m] and damping [N s/m] for compliant contact (Newton's
        /// material `contact_stiffness`/`contact_damping`). Zero keeps the contact rigid. They act
        /// only with `contact_compliance`, which the colored solver supports and the serial solver
        /// rejects (SteelSolverConfiguration), so with compliance off both solvers ignore them.
        public var contactStiffness = 0.0
        public var contactDamping = 0.0
        /// Torsional and rolling friction lengths. A dimension of 4 enables spin and 6 adds rolling.
        public var contactDimension: Int?
        package var angular: SteelShapeAngularMaterial {
            SteelShapeAngularMaterial(SIMD2(Float(torsionalFriction), Float(rollingFriction)), dimension: contactDimension)
        }
        public var torsionalFriction = 0.0
        public var rollingFriction = 0.0

        public init(friction: Double = 0.8, restitution: Double = 0) {
            self.friction = friction
            self.restitution = restitution
        }
    }

    /// A collision shape attached to a body (or static, `body == nil`).
    public struct Shape: Sendable {
        /// Authored shape index for a collision leaf generated during compilation.
        package var sourceShape: Int?
        public var name: String
        public var object: String?
        /// Owning body; nil for static geometry.
        public var body: Int?
        /// Shape frame in the body frame (world frame for static shapes).
        public var pose: ScenePose
        public var geometry: Geometry
        /// Set when an imported analytic primitive is stored as a tessellated hull.
        public var hullRepresentsPrimitive = false
        public var isConvexMeshCollider: Bool {
            if case .convexHull = geometry { return !hullRepresentsPrimitive }
            return false
        }
        public var material = Material()
        /// Contact margin, m: contacts are produced when two shapes are closer than the sum of
        /// their gaps.
        public var gap = 0.001
        public var surfaceMargin = 0.0
        /// Pull per contact point [N]. The two colliding shapes contribute additively.
        public var adhesion = 0.0
        /// Newton steel:min_torsional_patch_radius, in metres.
        public var minTorsionalPatchRadius = 0.0
        /// Collision group: 0 collides with nothing; a positive group with itself and with negative
        /// groups; a negative group with everything except the same negative group. Default 1
        /// (everything with the default collides); put the shapes of one robot in a shared negative
        /// group to turn its self-collisions off.
        public var collisionGroup = 1
        /// World of a static shape: nil is shared by every world. Body shapes are in their body's
        /// world.
        public var world: Int?
        /// Display color for viewers (RGB in [0, 1]) and whether to draw the shape. Viewers draw a
        /// visible shape also when its body has visuals: importers hide collision geometry that a
        /// visual already shows (URDF and MJCF collision under visuals, Newton without VISIBLE).
        public var color: SIMD3<Double>?
        public var visible = true

        public init(
            name: String = "", body: Int?, pose: ScenePose = .identity, geometry: Geometry,
            material: Material = Material()
        ) {
            self.name = name
            self.body = body
            self.pose = pose
            self.geometry = geometry
            self.material = material
        }

        /// The ground: a static plane z = 0 with normal +Z.
        public static func ground(friction: Double = 0.8) -> Shape {
            Shape(name: "ground", body: nil, geometry: .plane, material: Material(friction: friction))
        }

        /// Newton's group rule (see `collisionGroup`).
        public static func groupsCollide(_ a: Int, _ b: Int) -> Bool {
            if a == 0 || b == 0 { return false }
            return a > 0 ? (a == b || b < 0) : a != b
        }
    }

    /// Geometry that is only drawn, attached to a body (or static).
    public struct Visual: Sendable {
        public enum Geometry: Sendable {
            case mesh(TriangleMesh)
            case shape(SceneDescription.Geometry)
        }

        public var name: String
        public var object: String?
        public var body: Int?
        public var pose: ScenePose
        public var geometry: Geometry
        /// RGB in [0, 1].
        public var color: SIMD3<Double>

        public init(
            name: String = "", body: Int?, pose: ScenePose = .identity, geometry: Geometry,
            color: SIMD3<Double> = SIMD3(0.7, 0.7, 0.7), object: String? = nil
        ) {
            self.name = name
            self.body = body
            self.pose = pose
            self.geometry = geometry
            self.color = color
            self.object = object
        }
    }
}

/// An indexed triangle mesh (counter-clockwise triangles seen from outside).
public struct TriangleMesh: Sendable, Equatable {
    public var positions: [SIMD3<Float>]
    public var triangles: [SIMD3<UInt32>]
    /// Normals should be split at hard edges (flat shading).
    public var flatShaded: Bool

    public init(positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>], flatShaded: Bool = false) {
        self.positions = positions
        self.triangles = triangles
        self.flatShaded = flatShaded
    }

    /// The mesh scaled per axis, then transformed by `pose`.
    public func transformed(scale: SIMD3<Double> = SIMD3(1, 1, 1), pose: ScenePose = .identity) -> TriangleMesh {
        var out = self
        out.positions = positions.map { SIMD3<Float>(pose.act(SIMD3<Double>($0) * scale)) }
        // A mirroring scale flips the winding.
        if scale.x * scale.y * scale.z < 0 { out.triangles = triangles.map { SIMD3($0.x, $0.z, $0.y) } }
        return out
    }
}

extension SceneDescription {
    /// Marks the collision shapes of every body that has visuals as not visible, so viewers draw
    /// such a body by its visuals alone (what the URDF, MJCF and USDA importers want).
    public mutating func hideShapesUnderVisuals() {
        let drawn = Set(visuals.compactMap(\.body))
        for index in shapes.indices where shapes[index].body.map(drawn.contains) == true {
            shapes[index].visible = false
        }
    }
}
