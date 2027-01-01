// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelRefBase
import SteelRefCollision
import simd

/// A translation-stable interior point for a finite convex support cloud,
/// delegated to `SteelRefCollision` (`steel_ref_col_stable_convex_support_center`).
@inline(__always)
func stableConvexSupportCenter(_ vertices: [F3]) -> F3 {
    precondition(!vertices.isEmpty)
    let packed = vertices.map(toColVec3)
    return packed.withUnsafeBufferPointer { buf in
        fromColVec3(steel_ref_col_stable_convex_support_center(buf.baseAddress, buf.count))
    }
}

/// Thin Swift adapter over `SteelRef`'s deterministic C++20 convex narrowphase
/// (GJK, MPR, box-feature, and multi-contact manifold sampling).
public enum ConvexNarrowPhase {
    public enum Operand: String, Equatable, Sendable {
        case a
        case b
    }

    public enum ShapeKind: String, Equatable, Sendable {
        case box
        case sphere
        case capsule
        case convexHull
        case rectangularPlane
        case cylinder, cone, ellipsoid
    }

    public enum Algorithm: String, Equatable, Sendable {
        case mpr
        case gjk
        case boxFeature
    }

    public enum Stage: String, Equatable, Sendable {
        case validation
        case mpr
        case gjk
        case manifold
    }

    public enum Parameter: String, Equatable, Sendable {
        case halfExtents
        case radius
        case halfHeight
        case majorRadius
        case minorRadius
        case position
        case orientation
        case margin
        case contactThreshold
    }

    public enum Failure: Error, Equatable, Sendable {
        case nonFiniteParameter(operand: Operand?, parameter: Parameter)
        case nonPositiveParameter(operand: Operand, parameter: Parameter)
        case negativeParameter(operand: Operand, parameter: Parameter)
        case invalidOrientation(operand: Operand)
        case invalidHullVertexCount(operand: Operand, actual: Int, allowed: ClosedRange<Int>)
        case nonFiniteHullVertex(operand: Operand, index: Int)
        case degenerateHull(operand: Operand)
        case invalidIterationLimit(Int)
        case nonFiniteComputation(stage: Stage)
        case didNotConverge(stage: Stage)
    }

    public struct Pose: Sendable {
        public var position: F3
        public var orientation: Quat

        public init(
            position: F3 = .zero,
            orientation: Quat = Quat(real: 1, imag: .zero)
        ) {
            self.position = position
            self.orientation = orientation
        }

        public static var identity: Pose { Pose() }
    }

    /// Shape dimensions are local-space dimensions. Capsules use the local Z axis.
    /// Convex hull vertices must already be cooked and are bounded by the shared runtime hull vertex limit.
    public enum Shape: Sendable {
        case box(halfExtents: F3)
        case rectangularPlane(halfExtents: SIMD2<Float>)
        case sphere(radius: Float)
        case capsule(radius: Float, halfHeight: Float)
        case cylinder(radius: Float, halfHeight: Float, barrelRadius: Float = 0)
        case cone(radius: Float, halfHeight: Float)
        case ellipsoid(radii: F3)
        case convexHull(vertices: [F3])

        public var kind: ShapeKind {
            switch self {
            case .box: .box
            case .rectangularPlane: .rectangularPlane
            case .sphere: .sphere
            case .capsule: .capsule
            case .cylinder: .cylinder
            case .cone: .cone
            case .ellipsoid: .ellipsoid
            case .convexHull: .convexHull
            }
        }
    }

    public struct Options: Equatable, Sendable {
        public var marginA: Float
        public var marginB: Float
        public var contactThreshold: Float
        public var maximumIterations: Int

        public init(
            marginA: Float = 0,
            marginB: Float = 0,
            contactThreshold: Float = 0.02,
            maximumIterations: Int = 30
        ) {
            self.marginA = marginA
            self.marginB = marginB
            self.contactThreshold = contactThreshold
            self.maximumIterations = maximumIterations
        }
    }

    public struct Contact: Equatable, Sendable {
        public var pointA: F3
        public var pointB: F3
        public var normalAtoB: F3
        public var signedDistance: Float
        public var sortKey: UInt8

        public var center: F3 { (pointA + pointB) * 0.5 }
    }

    public struct Manifold: Equatable, Sendable {
        public var algorithm: Algorithm
        public var signedDistance: Float
        public var normalAtoB: F3
        public var contacts: [Contact]

        public var intersects: Bool { signedDistance <= 0 }
    }

    private final class ValidatedShapeBox {
        let handle: OpaquePointer
        init(_ handle: OpaquePointer) { self.handle = handle }
        deinit { steel_ref_col_convex_shape_destroy(handle) }
    }

    /// Prepare a validated convex shape once for batched point signed-distance queries.
    static func pointDistance(to shape: Shape) -> ((F3) -> (distance: Float, gradient: F3)?)? {
        guard let handle = try? validateHandle(shape, operand: .a) else { return nil }
        let box = ValidatedShapeBox(handle)
        return { point in
            var dist: Float = 0
            var grad = steel_ref_vec3(x: 0, y: 0, z: 0)
            guard steel_ref_col_convex_point_distance(box.handle, toColVec3(point), &dist, &grad) else {
                return nil
            }
            return (dist, fromColVec3(grad))
        }
    }

    /// Query two convex shapes via `SteelRefCollision`. Every successful value is finite and
    /// deterministic; invalid or unsupported inputs return typed failures before arithmetic can NaN.
    public static func query(
        shapeA: Shape,
        poseA: Pose = .identity,
        shapeB: Shape,
        poseB: Pose = .identity,
        options: Options = Options()
    ) -> Result<Manifold, Failure> {
        let handleA: OpaquePointer
        let handleB: OpaquePointer
        do {
            handleA = try validateHandle(shapeA, operand: .a)
        } catch let failure as Failure {
            return .failure(failure)
        } catch {
            return .failure(.nonFiniteComputation(stage: .validation))
        }
        defer { steel_ref_col_convex_shape_destroy(handleA) }

        do {
            handleB = try validateHandle(shapeB, operand: .b)
        } catch let failure as Failure {
            return .failure(failure)
        } catch {
            return .failure(.nonFiniteComputation(stage: .validation))
        }
        defer { steel_ref_col_convex_shape_destroy(handleB) }

        do {
            try validatePose(poseA, operand: .a)
            try validatePose(poseB, operand: .b)
            try validateOptions(options)
        } catch let failure as Failure {
            return .failure(failure)
        } catch {
            return .failure(.nonFiniteComputation(stage: .validation))
        }

        var cOpt = steel_ref_col_convex_options()
        steel_ref_col_convex_options_init(&cOpt)
        cOpt.margin_a = options.marginA
        cOpt.margin_b = options.marginB
        cOpt.contact_threshold = options.contactThreshold
        cOpt.max_iterations = Int32(options.maximumIterations)

        var cManifold = steel_ref_col_convex_manifold()
        var failKind: Int32 = Int32(STEEL_REF_COL_CONVEX_FAIL_NONE.rawValue)
        let ok = steel_ref_col_convex_query_validated(
            handleA,
            toColTransform(position: poseA.position, orientation: poseA.orientation),
            handleB,
            toColTransform(position: poseB.position, orientation: poseB.orientation),
            &cOpt,
            &cManifold,
            &failKind,
            nil)

        guard ok else {
            return .failure(mapQueryFailure(failKind))
        }

        let alg: Algorithm
        switch UInt32(cManifold.algorithm) {
        case STEEL_REF_COL_CONVEX_ALG_MPR.rawValue: alg = .mpr
        case STEEL_REF_COL_CONVEX_ALG_BOX_FEATURE.rawValue: alg = .boxFeature
        default: alg = .gjk
        }

        let maxContacts = Int(STEEL_REF_COL_MAX_CONVEX_CONTACTS)
        let count = min(max(Int(cManifold.contact_count), 0), maxContacts)
        var contacts: [Contact] = []
        contacts.reserveCapacity(count)
        withUnsafePointer(to: &cManifold.contacts) { tuplePtr in
            tuplePtr.withMemoryRebound(
                to: steel_ref_col_convex_contact.self, capacity: maxContacts
            ) { ptr in
                for i in 0..<count {
                    let c = ptr[i]
                    contacts.append(Contact(
                        pointA: fromColVec3(c.point_a),
                        pointB: fromColVec3(c.point_b),
                        normalAtoB: fromColVec3(c.normal_a_to_b),
                        signedDistance: c.signed_distance,
                        sortKey: c.sort_key))
                }
            }
        }

        return .success(Manifold(
            algorithm: alg,
            signedDistance: cManifold.signed_distance,
            normalAtoB: fromColVec3(cManifold.normal_a_to_b),
            contacts: contacts))
    }

    // MARK: - Input Validation & C Handle Marshaling

    private static func isFinite(_ value: F3) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite
    }

    private static func isFinite(_ value: SIMD4<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite && value.w.isFinite
    }

    private static func validatePose(_ pose: Pose, operand: Operand) throws {
        guard isFinite(pose.position) else {
            throw Failure.nonFiniteParameter(operand: operand, parameter: .position)
        }
        guard isFinite(pose.orientation.vector) else {
            throw Failure.nonFiniteParameter(operand: operand, parameter: .orientation)
        }
        let normSquared = simd_length_squared(pose.orientation.vector)
        guard normSquared.isFinite, normSquared > 1.0e-12 else {
            throw Failure.invalidOrientation(operand: operand)
        }
    }

    private static func validateOptions(_ options: Options) throws {
        guard options.marginA.isFinite else {
            throw Failure.nonFiniteParameter(operand: nil, parameter: .margin)
        }
        guard options.marginB.isFinite else {
            throw Failure.nonFiniteParameter(operand: nil, parameter: .margin)
        }
        guard options.marginA >= 0, options.marginB >= 0 else {
            throw Failure.negativeParameter(
                operand: options.marginA < 0 ? .a : .b,
                parameter: .margin)
        }
        guard options.contactThreshold.isFinite else {
            throw Failure.nonFiniteParameter(operand: nil, parameter: .contactThreshold)
        }
        guard options.contactThreshold >= 0 else {
            throw Failure.negativeParameter(operand: .a, parameter: .contactThreshold)
        }
        guard (1...128).contains(options.maximumIterations) else {
            throw Failure.invalidIterationLimit(options.maximumIterations)
        }
    }

    private static func validateHandle(_ shape: Shape, operand: Operand) throws -> OpaquePointer {
        var desc = steel_ref_col_convex_shape_desc()
        var packedHull: [steel_ref_vec3] = []

        switch shape {
        case .rectangularPlane(let half):
            guard half.x.isFinite && half.y.isFinite else {
                throw Failure.nonFiniteParameter(operand: operand, parameter: .halfExtents)
            }
            guard half.min() >= 0 && half.max() > 0 else {
                throw Failure.nonPositiveParameter(operand: operand, parameter: .halfExtents)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_RECTANGULAR_PLANE.rawValue)
            desc.size = steel_ref_vec3(x: half.x, y: half.y, z: 0)

        case .box(let half):
            guard isFinite(half) else {
                throw Failure.nonFiniteParameter(operand: operand, parameter: .halfExtents)
            }
            guard half.x > 0, half.y > 0, half.z > 0 else {
                throw Failure.nonPositiveParameter(operand: operand, parameter: .halfExtents)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_BOX.rawValue)
            desc.size = toColVec3(half)

        case .sphere(let radius):
            guard radius.isFinite else {
                throw Failure.nonFiniteParameter(operand: operand, parameter: .radius)
            }
            guard radius > 0 else {
                throw Failure.nonPositiveParameter(operand: operand, parameter: .radius)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_SPHERE.rawValue)
            desc.size = steel_ref_vec3(x: radius, y: 0, z: 0)

        case .ellipsoid(let radii):
            guard isFinite(radii) else {
                throw Failure.nonFiniteParameter(operand: operand, parameter: .halfExtents)
            }
            guard radii.min() > 0 else {
                throw Failure.nonPositiveParameter(operand: operand, parameter: .halfExtents)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_ELLIPSOID.rawValue)
            desc.size = toColVec3(radii)

        case let .capsule(radius, halfHeight):
            try validateAxial(radius: radius, halfHeight: halfHeight, operand: operand)
            desc.kind = Int32(STEEL_REF_COL_CONVEX_CAPSULE.rawValue)
            desc.size = steel_ref_vec3(x: radius, y: halfHeight, z: 0)

        case let .cylinder(radius, halfHeight, barrelRadius):
            try validateAxial(radius: radius, halfHeight: halfHeight, operand: operand)
            guard barrelRadius.isFinite else {
                throw Failure.nonFiniteParameter(operand: operand, parameter: .radius)
            }
            guard barrelRadius == 0 || barrelRadius >= halfHeight else {
                throw Failure.negativeParameter(operand: operand, parameter: .radius)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_CYLINDER.rawValue)
            desc.size = steel_ref_vec3(x: radius, y: halfHeight, z: barrelRadius)

        case let .cone(radius, halfHeight):
            try validateAxial(radius: radius, halfHeight: halfHeight, operand: operand)
            desc.kind = Int32(STEEL_REF_COL_CONVEX_CONE.rawValue)
            desc.size = steel_ref_vec3(x: radius, y: halfHeight, z: 0)

        case .convexHull(let vertices):
            let allowed = 4...SceneCollider.maximumRawHullVertices
            guard allowed.contains(vertices.count) else {
                throw Failure.invalidHullVertexCount(
                    operand: operand, actual: vertices.count, allowed: allowed)
            }
            for (index, vertex) in vertices.enumerated() where !isFinite(vertex) {
                throw Failure.nonFiniteHullVertex(operand: operand, index: index)
            }
            desc.kind = Int32(STEEL_REF_COL_CONVEX_HULL.rawValue)
            packedHull = vertices.map(toColVec3)
        }

        var failKind: Int32 = Int32(STEEL_REF_COL_CONVEX_FAIL_NONE.rawValue)
        let handle: OpaquePointer? = packedHull.withUnsafeBufferPointer { buf in
            desc.hull_vertices = buf.baseAddress
            desc.hull_vertex_count = buf.count
            return steel_ref_col_convex_validate(
                &desc,
                operand == .a ? 0 : 1,
                &failKind,
                nil)
        }
        guard let handle else {
            if UInt32(failKind) == STEEL_REF_COL_CONVEX_FAIL_DEGENERATE_HULL.rawValue {
                throw Failure.degenerateHull(operand: operand)
            }
            throw Failure.nonFiniteComputation(stage: .validation)
        }
        return handle
    }

    private static func validateAxial(radius: Float, halfHeight: Float, operand: Operand) throws {
        guard radius.isFinite else {
            throw Failure.nonFiniteParameter(operand: operand, parameter: .radius)
        }
        guard halfHeight.isFinite else {
            throw Failure.nonFiniteParameter(operand: operand, parameter: .halfHeight)
        }
        guard radius > 0 else {
            throw Failure.nonPositiveParameter(operand: operand, parameter: .radius)
        }
        guard halfHeight >= 0 else {
            throw Failure.negativeParameter(operand: operand, parameter: .halfHeight)
        }
    }

    private static func mapQueryFailure(_ failKind: Int32) -> Failure {
        switch UInt32(failKind) {
        case STEEL_REF_COL_CONVEX_FAIL_DID_NOT_CONVERGE_GJK.rawValue:
            return .didNotConverge(stage: .gjk)
        case STEEL_REF_COL_CONVEX_FAIL_DID_NOT_CONVERGE_MPR.rawValue:
            return .didNotConverge(stage: .mpr)
        case STEEL_REF_COL_CONVEX_FAIL_NON_FINITE_RESULT.rawValue:
            return .nonFiniteComputation(stage: .manifold)
        case STEEL_REF_COL_CONVEX_FAIL_DEGENERATE_HULL.rawValue:
            return .degenerateHull(operand: .a)
        case STEEL_REF_COL_CONVEX_FAIL_INVALID_ORIENTATION.rawValue:
            return .invalidOrientation(operand: .a)
        default:
            return .nonFiniteComputation(stage: .validation)
        }
    }
}
