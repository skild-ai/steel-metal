// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

// Small fixed-length values that `scene.json` writes as plain arrays. Each one decodes strictly: an
// array of the wrong length is an error naming the field and the expected layout.

/// A value stored in JSON as an array of exactly `count` scalars.
protocol FixedLengthJSONArray: Codable {
    associatedtype Scalar: Codable
    static var count: Int { get }
    /// The expected layout, for error messages (for example "px py pz qx qy qz qw").
    static var layout: String { get }
    init(scalars: [Scalar])
    var scalars: [Scalar] { get }
}

extension FixedLengthJSONArray {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let values = try container.decode([Scalar].self)
        guard values.count == Self.count else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription:
                    "expected an array of \(Self.count) numbers (\(Self.layout)), found \(values.count)")
        }
        self.init(scalars: values)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(scalars)
    }
}

/// Three numbers: a point, a direction or an RGB color.
public struct SceneVec3: FixedLengthJSONArray, Equatable, Sendable {
    public var x: Double, y: Double, z: Double
    public init(_ x: Double, _ y: Double, _ z: Double) {
        self.x = x
        self.y = y
        self.z = z
    }
    public var simd: SIMD3<Double> { SIMD3(x, y, z) }

    static let count = 3
    static let layout = "x y z"
    init(scalars s: [Double]) { self.init(s[0], s[1], s[2]) }
    var scalars: [Double] { [x, y, z] }
}

/// A rigid transform as Newton writes it: position, then a unit quaternion in (x, y, z, w) order.
/// It maps points from the child frame into the parent frame: `p_parent = R(q) * p_child + position`.
public struct SceneTransform: FixedLengthJSONArray, Equatable, Sendable {
    public var position: SIMD3<Double>
    /// Quaternion (x, y, z, w); `w` is the real part.
    public var rotation: SIMD4<Double>

    public init(position: SIMD3<Double>, rotation: SIMD4<Double>) {
        self.position = position
        self.rotation = rotation
    }

    public static let identity = SceneTransform(position: .zero, rotation: SIMD4(0, 0, 0, 1))

    static let count = 7
    static let layout = "px py pz qx qy qz qw"
    init(scalars s: [Double]) {
        self.init(position: SIMD3(s[0], s[1], s[2]), rotation: SIMD4(s[3], s[4], s[5], s[6]))
    }
    var scalars: [Double] { [position.x, position.y, position.z, rotation.x, rotation.y, rotation.z, rotation.w] }
}

/// A 3x3 matrix in row-major order (Newton's `body_inertia`, flattened to 9 numbers).
public struct SceneMatrix3: FixedLengthJSONArray, Equatable, Sendable {
    /// Row-major entries: `m[r * 3 + c]`.
    public var m: [Double]
    public init(rowMajor m: [Double]) {
        precondition(m.count == 9)
        self.m = m
    }
    public subscript(row: Int, column: Int) -> Double { m[row * 3 + column] }
    public var diagonal: SIMD3<Double> { SIMD3(m[0], m[4], m[8]) }
    /// True when every off-diagonal entry is zero (principal axes aligned with the body frame).
    public var isDiagonal: Bool { m[1] == 0 && m[2] == 0 && m[3] == 0 && m[5] == 0 && m[6] == 0 && m[7] == 0 }

    static let count = 9
    static let layout = "row-major 3x3"
    init(scalars s: [Double]) { m = s }
    var scalars: [Double] { m }
}

/// A body's spatial velocity as the exporter writes it: COM linear velocity, then angular velocity,
/// both in world coordinates.
public struct SceneTwist: FixedLengthJSONArray, Equatable, Sendable {
    public var linear: SIMD3<Double>
    public var angular: SIMD3<Double>
    public init(linear: SIMD3<Double>, angular: SIMD3<Double>) {
        self.linear = linear
        self.angular = angular
    }

    static let count = 6
    static let layout = "vx vy vz wx wy wz"
    init(scalars s: [Double]) { self.init(linear: SIMD3(s[0], s[1], s[2]), angular: SIMD3(s[3], s[4], s[5])) }
    var scalars: [Double] { [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z] }
}

/// Newton's `joint_dof_dim`: how many of a joint's dofs are linear and how many angular. The linear
/// dofs come first in the joint's dof range.
public struct SceneDofDim: FixedLengthJSONArray, Equatable, Sendable {
    public var linear: Int
    public var angular: Int
    public init(linear: Int, angular: Int) {
        self.linear = linear
        self.angular = angular
    }

    static let count = 2
    static let layout = "linear angular"
    init(scalars s: [Int]) { self.init(linear: s[0], angular: s[1]) }
    var scalars: [Int] { [linear, angular] }
}

/// Mimic coefficients: `q_follower = c0 + c1 * q_leader`, per coordinate.
public struct SceneMimicCoefficients: FixedLengthJSONArray, Equatable, Sendable {
    public var c0: Double
    public var c1: Double
    public init(c0: Double, c1: Double) {
        self.c0 = c0
        self.c1 = c1
    }

    static let count = 2
    static let layout = "c0 c1"
    init(scalars s: [Double]) { self.init(c0: s[0], c1: s[1]) }
    var scalars: [Double] { [c0, c1] }
}

/// A pair of indices into `shapes` that must never collide.
public struct SceneShapePair: FixedLengthJSONArray, Equatable, Hashable, Sendable {
    public var a: Int
    public var b: Int
    public init(_ a: Int, _ b: Int) {
        self.a = a
        self.b = b
    }

    static let count = 2
    static let layout = "shape shape"
    init(scalars s: [Int]) { self.init(s[0], s[1]) }
    var scalars: [Int] { [a, b] }
}

/// A run of 4-byte elements in a binary file: `off` is a BYTE offset from the start of the file, `n`
/// the number of ELEMENTS (float32 or uint32, little-endian).
public struct BinRange: Codable, Equatable, Hashable, Sendable {
    public var off: Int
    public var n: Int
    public init(off: Int, n: Int) {
        self.off = off
        self.n = n
    }
}

/// Newton's `JointType` codes, as the exporter writes them in `joints.type` (and lists in
/// `joint_type_names`).
public enum SceneJointType: Int, Codable, CaseIterable, Sendable {
    case prismatic = 0
    case revolute = 1
    case ball = 2
    case fixed = 3
    case free = 4
    case distance = 5
    case d6 = 6
    case cable = 7

    /// The Newton enum name, as it appears in `joint_type_names`.
    public var newtonName: String {
        switch self {
        case .prismatic: return "PRISMATIC"
        case .revolute: return "REVOLUTE"
        case .ball: return "BALL"
        case .fixed: return "FIXED"
        case .free: return "FREE"
        case .distance: return "DISTANCE"
        case .d6: return "D6"
        case .cable: return "CABLE"
        }
    }

    /// (coordinates, dofs) for types with a fixed layout; nil for D6 and cable, whose counts come
    /// from `dof_dim`.
    public var fixedLayout: (coords: Int, dofs: Int)? {
        switch self {
        case .prismatic, .revolute: return (1, 1)
        case .ball: return (4, 3)
        case .fixed: return (0, 0)
        case .free, .distance: return (7, 6)
        case .d6, .cable: return nil
        }
    }
}

/// Newton's `GeoType` codes, as the exporter writes them in `shapes[].type` (and lists in
/// `geo_type_names`).
public enum SceneGeoType: Int, Codable, CaseIterable, Sendable {
    case none = 0
    case plane = 1
    case heightField = 2
    case sphere = 3
    case capsule = 4
    case ellipsoid = 5
    case cylinder = 6
    case box = 7
    case mesh = 8
    case cone = 9
    case convexMesh = 10
    case gaussian = 11

    public var newtonName: String {
        switch self {
        case .none: return "NONE"
        case .plane: return "PLANE"
        case .heightField: return "HFIELD"
        case .sphere: return "SPHERE"
        case .capsule: return "CAPSULE"
        case .ellipsoid: return "ELLIPSOID"
        case .cylinder: return "CYLINDER"
        case .box: return "BOX"
        case .mesh: return "MESH"
        case .cone: return "CONE"
        case .convexMesh: return "CONVEX_MESH"
        case .gaussian: return "GAUSSIAN"
        }
    }
}

/// Newton's `JointTargetMode` codes (`joints.target_mode`).
public enum SceneTargetMode: Int, Codable, Sendable {
    case none = 0
    case position = 1
    case velocity = 2
    case positionVelocity = 3
    case effort = 4
}
