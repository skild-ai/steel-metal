import Metal
import simd
import SteelCore

public struct SteelObservables: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    public static let contactForce = Self(rawValue: 1 << 0)
    public static let bodyParentForce = Self(rawValue: 1 << 1)
}

public struct SteelSpatialForce: Equatable, Sendable {
    /// World-frame force [N].
    public var force: F3
    /// World-frame moment [N m] about the associated centre.
    public var torque: F3

    public init(force: F3 = .zero, torque: F3 = .zero) {
        self.force = force
        self.torque = torque
    }

}

public struct SteelContactForce: Equatable, Sendable {
    public let world: Int
    public let bodyA: Int, bodyB: Int
    /// Stream or packed-scene shape index. Native serial collision reports -1.
    public let shapeA: Int, shapeB: Int
    public let feature: UInt32
    /// Midpoint of the row's witnesses before integration.
    public let point: F3
    /// Unit normal from side A to side B.
    public let normal: F3
    /// Linear force on side A. Side B receives the opposite force. As in Newton
    /// CONTACT_F, pure contact couples have no component in this output.
    public let wrench: SteelSpatialForce
}

extension SIMD4 where Scalar == Float {
    var steelXYZ: F3 { F3(x, y, z) }
}

extension SteelMetalSolver {
    private struct ObservedRow {
        var ids: SIMD4<Int32>
        var direction, pointA, pointB: SIMD4<Float>
    }

    private enum ObservedRowType: Int32 {
        case contact = 0, friction = 2
    }

    /// Forces of live contact rows of the last completed substep, in row order.
    /// A native pressure patch has one force at the patch rather than a unique
    /// decomposition across each of its pressure witnesses.
    public func contactForces() -> [SteelContactForce] {
        guard observables.contains(.contactForce), bObservationTime != nil else { return [] }
        let totalRows = model.worldCount * maxRows
        let features = bRowBlockMeta.contents().advanced(by: totalRows * 96).assumingMemoryBound(to: SIMD4<Int32>.self)
        let parents = bRowParent.contents().assumingMemoryBound(to: Int32.self)
        var indexOfRow = [Int: Int]()
        var result: [SteelContactForce] = []
        forEachObservedRow { world, row, kind, record, value in
            if kind == .contact {
                let feature = record.ids.z >= 0 ? features[Int(record.ids.z)] : SIMD4(-1, -1, -1, 0)
                indexOfRow[row] = result.count
                result.append(SteelContactForce(
                    world: world, bodyA: Int(record.ids.x), bodyB: max(Int(record.ids.y), -1),
                    shapeA: Int(feature.x), shapeB: Int(feature.y), feature: UInt32(bitPattern: feature.w),
                    point: (record.pointA.steelXYZ + record.pointB.steelXYZ) * 0.5,
                    normal: -record.direction.steelXYZ, wrench: SteelSpatialForce(force: value)))
            } else if kind == .friction, let output = indexOfRow[world * maxRows + Int(parents[row])] {
                let contact = result[output]
                result[output] = SteelContactForce(
                    world: contact.world, bodyA: contact.bodyA, bodyB: contact.bodyB, shapeA: contact.shapeA,
                    shapeB: contact.shapeB, feature: contact.feature, point: contact.point, normal: contact.normal,
                    wrench: SteelSpatialForce(force: contact.wrench.force + value))
            }
        }
        return result
    }

    /// Inbound joint wrenches in model body order, in world axes about each body's
    /// start-of-substep centre of mass. Uses the final solved velocity before damping
    /// and retains the last valid result of each sleeping articulation.
    public func bodyParentForces() -> [SteelSpatialForce] {
        guard let bParentReactions else { return [] }
        let values = bParentReactions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let valid = values + 4 * model.bodyCount
        return (0..<model.bodyCount).map { body in
            let art = Int(model.jointArticulation[body])
            guard valid[art].x > 0 else { return SteelSpatialForce() }
            return SteelSpatialForce(force: values[2 * body].steelXYZ, torque: values[2 * body + 1].steelXYZ)
        }
    }

    func invalidateObservations(worlds: some Sequence<Int>) {
        guard let bObservationTime else { return }
        let dt = bObservationTime.contents().assumingMemoryBound(to: Float.self)
        let valid = bParentReactions?.contents().assumingMemoryBound(to: SIMD4<Float>.self).advanced(by: 4 * model.bodyCount)
        let artPerWorld = model.articulationCount / model.worldCount
        for world in worlds {
            dt[world] = 0
            if let valid {
                valid.advanced(by: world * artPerWorld).update(repeating: .zero, count: artPerWorld)
            }
        }
    }

    private func forEachObservedRow(
        _ action: (Int, Int, ObservedRowType, ObservedRow, F3) -> Void
    ) {
        guard let bObservationTime else { return }
        let dt = bObservationTime.contents().assumingMemoryBound(to: Float.self)
        let totalRows = model.worldCount * maxRows
        let records = bRowBlockMeta.contents().advanced(by: totalRows * 32).assumingMemoryBound(to: ObservedRow.self)
        let counts = bRowCount.contents().assumingMemoryBound(to: Int32.self)
        let types = bRowType.contents().assumingMemoryBound(to: Int32.self)
        let impulse = bRowLambda.contents().assumingMemoryBound(to: Float.self)
        for world in 0..<model.worldCount where dt[world] > 0 {
            for i in 0..<Int(counts[world]) {
                let row = world * maxRows + i
                guard let type = ObservedRowType(rawValue: types[row]) else { continue }
                let record = records[row]
                action(world, row, type, record, record.direction.steelXYZ * (impulse[row] / dt[world]))
            }
        }
    }
}

extension SteelResidentSolver {
    public func contactForces() throws -> [SteelContactForce] {
        try synchronize()
        return solver.contactForces()
    }

    public func bodyParentForces() throws -> [SteelSpatialForce] {
        try synchronize()
        return solver.bodyParentForces()
    }
}
