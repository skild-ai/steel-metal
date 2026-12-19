// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd

/// Shapes for a `ColoredSceneInput`, with the hull each one collides or is bounded by. Every front
/// end builds its boxes, spheres, capsules and planes here.
extension ColoredSceneInput {
    /// A box centred on the shape's frame. It collides as its hull.
    public mutating func box(body: Int, pose: Pose, halfExtents: SIMD3<Double>, friction: Double) -> Shape {
        var shape = Shape(body: body, pose: pose, geometry: .box, friction: friction)
        shape.hull = addBoxHull(halfExtents: halfExtents)
        return shape
    }

    /// A sphere. It collides by its radius; the hull only bounds it.
    public mutating func sphere(body: Int, pose: Pose, radius: Double, friction: Double) -> Shape {
        var shape = Shape(body: body, pose: pose, geometry: .sphere, friction: friction)
        shape.round = Round(isCapsule: false, radius: radius, halfHeight: 0)
        shape.hull = addBoxHull(halfExtents: SIMD3(repeating: radius))
        return shape
    }

    /// A capsule along the shape's Z axis; `halfHeight` leaves out the caps. It collides by its
    /// radius and axis; the hull only bounds it.
    public mutating func capsule(body: Int, pose: Pose, radius: Double, halfHeight: Double, friction: Double) -> Shape {
        var shape = Shape(body: body, pose: pose, geometry: .capsule, friction: friction)
        shape.round = Round(isCapsule: true, radius: radius, halfHeight: halfHeight)
        shape.hull = addBoxHull(halfExtents: SIMD3(radius, radius, halfHeight + radius))
        return shape
    }

    public mutating func curved(body: Int, pose: Pose, kind: BodyShape, size: SIMD3<Double>, friction: Double) -> Shape {
        precondition(kind.isCurvedConvex)
        let geometry: Geometry = kind == .cylinder ? .cylinder : (kind == .cone ? .cone : .ellipsoid)
        var shape = Shape(body: body, pose: pose, geometry: geometry, friction: friction)
        shape.curvedScale = size
        shape.hull = addBoxHull(halfExtents: SIMD3<Double>(kind.curvedBoundsHalf(size: F3(size))))
        return shape
    }

    /// A cooked mesh field. The pose refers to the source mesh's authored origin.
    public mutating func meshSDF(body: Int, pose: Pose, field: MeshSDF, friction: Double) -> Shape {
        var shape = Shape(body: body, pose: pose, geometry: .meshSDF, friction: friction)
        shape.meshSDF = field
        shape.hull = addBoxHull(halfExtents: 0.5 * SIMD3<Double>(field.size))
        return shape
    }

    /// The XY plane of `pose`, facing its +Z, fixed in the world.
    public static func plane(pose: Pose = Pose(), friction: Double) -> Shape {
        Shape(body: -1, pose: pose, geometry: .plane, friction: friction)
    }

    /// A hull given by its vertices, face planes and face polygons. Returns its index.
    public mutating func addHull(
        vertices: [SIMD3<Float>], facePlanes: [SIMD4<Float>], faceStart: [UInt32], faceVertices: [UInt32]
    ) -> Int {
        addHull(ConvexHull(vertices: vertices, facePlanes: facePlanes, faceStart: faceStart, faceVertices: faceVertices))
    }

    @discardableResult
    package mutating func addHull(_ hull: ConvexHull) -> Int {
        hulls.append(Hull(
            vertices: hull.vertices.flatMap { [$0.x, $0.y, $0.z] },
            facePlanes: hull.facePlanes.flatMap { [$0.x, $0.y, $0.z, $0.w] },
            faceStart: hull.faceStart, faceVertices: hull.faceVertices))
        return hulls.count - 1
    }

    /// The hull of a box centred on the origin: eight corners (bit 0 of a corner's index picks its
    /// side along X, bit 1 along Y, bit 2 along Z) and six faces, counter-clockwise seen from
    /// outside. Returns its index.
    public mutating func addBoxHull(halfExtents: SIMD3<Double>) -> Int {
        let h = SIMD3<Float>(halfExtents)
        let corners = (0..<8).map { corner in
            SIMD3<Float>(corner & 1 == 0 ? -h.x : h.x, corner & 2 == 0 ? -h.y : h.y, corner & 4 == 0 ? -h.z : h.z)
        }
        let faces: [(corners: [UInt32], plane: SIMD4<Float>)] = [
            ([0, 4, 6, 2], SIMD4(-1, 0, 0, h.x)), ([1, 3, 7, 5], SIMD4(1, 0, 0, h.x)),
            ([0, 1, 5, 4], SIMD4(0, -1, 0, h.y)), ([2, 6, 7, 3], SIMD4(0, 1, 0, h.y)),
            ([0, 2, 3, 1], SIMD4(0, 0, -1, h.z)), ([4, 5, 7, 6], SIMD4(0, 0, 1, h.z)),
        ]
        return addHull(
            vertices: corners, facePlanes: faces.map(\.plane), faceStart: (0...6).map { UInt32($0 * 4) },
            faceVertices: faces.flatMap(\.corners))
    }
}

extension ColoredSceneInput.Options {
    /// The serial solver's options, for the settings the two modes share. `stepDuration` turns the
    /// serial solver's count of quiet steps before sleep into a time.
    public init(_ solver: SteelOptions, stepDuration: Double) {
        self.init()

        momentum = solver.nesterovMomentum
        observables = solver.observables
        massMatrixInterval = solver.massMatrixInterval
        constraintFamilies = solver.constraintFamilies
        fusedVelocityLimits = solver.fuseJointVelocityLimits
        velocityLimitActivationFraction = Double(solver.velocityLimitActivationFraction)
        jointLimitActivationGap = Double(solver.jointLimitActivationGap)
        jointLimitActivationSpeedScale = Double(solver.jointLimitActivationSpeedScale)
        frictionMode = ColoredSceneInput.FrictionMode(rawValue: Int(solver.frictionModel.coupledMode)) ?? .fixedNormal
        frictionAnchorBeta = Double(solver.frictionAnchorBeta)
        contactReductionPolicy = solver.contactReductionPolicy
        bodyPairCellSize = Double(solver.contactReductionCellSize)
        speculativeContactGapMax = solver.speculativeContactGapMax
        frictionCombine = ColoredSceneInput.CombineRule(rawValue: Int(solver.frictionCombine.rawValue)) ?? .average
        restitutionCombine =
            ColoredSceneInput.CombineRule(rawValue: Int(solver.restitutionCombine.rawValue)) ?? .average
        sharedAnchor = solver.contactSharedAnchor
        sharedFrictionAnchor = solver.contactFrictionSharedAnchor
        freeTorsionalFriction = solver.freeRigidTorsionalFriction.map(Double.init) ?? -1
        freeRollingFriction = solver.freeRigidRollingFriction.map(Double.init) ?? -1
        restitutionSpeedThreshold = Double(solver.restitutionVelocityThreshold)
        regularization = Double(solver.contactRegularization)
        compliance = solver.contactCompliance
        warmStart = solver.contactWarmStart
        warmStartDecay = Double(solver.contactWarmStartDecay)
        frictionPositionIterations = Double(solver.contactFrictionPositionIterations)
        frictionGapMax = Double(solver.contactFrictionGapMax)
        convergenceEpsilon = Double(solver.convergenceEpsilon)
        baumgarte = Double(solver.beta)
        cfm = Double(solver.cfm)
        relaxation = Double(solver.omega)
        speculativeScale = Double(solver.contactSpeculativeScale)
        velocityIterations = Double(solver.velocityIterations)
        gapGate = min(Double(solver.contactGapGate), 1e30)
        sleeping = solver.sleepEnabled
        sleepRequiresPhysicalSupport = solver.sleepRequiresPhysicalSupport
        sleepLinearThreshold = Double(solver.sleepLinearSpeed)
        sleepAngularThreshold = Double(solver.sleepAngularSpeed)
        sleepMotionThreshold = Double(solver.sleepMotionThreshold)
        sleepQuietTime = solver.sleepQuietTime.map(Double.init) ?? Double(solver.sleepSteps) * stepDuration
    }
}


extension ColoredSceneInput.Shape {
    var collisionPose: ColoredSceneInput.Pose {
        guard let meshSDF else { return pose }
        let rotation = simd_quatd(vector: pose.rotation).normalized
        return .init(position: pose.position + rotation.act(SIMD3<Double>(meshSDF.center)), rotation: pose.rotation)
    }
}
