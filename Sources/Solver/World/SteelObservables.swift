// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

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
    /// Stream, packed-scene, or local built-in shape index.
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

extension SteelContactForce {
    /// Project live rows onto a producer's original slot order. Each key is (world, shape A,
    /// shape B, feature), with the feature word interpreted as a bit pattern. An omitted row
    /// contributes zero. An input with swapped shape sides receives the opposite world force.
    public static func indexed(_ rows: [Self], by keys: [SIMD4<Int32>]) -> [SteelSpatialForce] {
        var forces: [SIMD4<Int32>: F3] = [:]
        for row in rows {
            let key = SIMD4(Int32(row.world), Int32(row.shapeA), Int32(row.shapeB), Int32(bitPattern: row.feature))
            forces[key, default: .zero] += row.wrench.force
        }
        return keys.map { key in
            if let force = forces[key] { return SteelSpatialForce(force: force) }
            let reverse = SIMD4(key.x, key.z, key.y, key.w)
            return SteelSpatialForce(force: -(forces[reverse] ?? .zero))
        }
    }
}

extension SteelModel {
    func builtInShapeID(body: Int) -> Int {
        let bodies = max(bodyCount / max(worldCount, 1), 1)
        if body >= 0 {
            let local = body % bodies
            return contactShapeOfBody.indices.contains(local) ? Int(contactShapeOfBody[local]) : local
        }
        if body == -1 { return groundContactShape >= 0 ? Int(groundContactShape) : bodies }
        let index = -2 - body
        return contactShapeOfStatic.indices.contains(index) ? Int(contactShapeOfStatic[index]) : bodies + 1 + index
    }
}

/// Keep the public shape index stable when one authored shape produces several independent manifolds.
func contactIdentity(_ a: Int, _ b: Int, feature: UInt32, sources: [Int]) -> (Int, Int, UInt32) {
    guard !sources.isEmpty else { return (a, b, feature) }
    let sa = sources.indices.contains(a) ? sources[a] : a
    let sb = sources.indices.contains(b) ? sources[b] : b
    var code = feature
    if sa != a { code ^= UInt32(truncatingIfNeeded: a) &* 0x9e3779b1 }
    if sb != b { code ^= UInt32(truncatingIfNeeded: b) &* 0x85ebca6b }
    return (sa, sb, code)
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
        let linkBytes = compoundPatches == nil ? 0 : Self.compoundLinkWords(rows: totalRows) * 4
        let features = bRowBlockMeta.contents().advanced(by: totalRows * 96 + linkBytes).assumingMemoryBound(to: SIMD4<Int32>.self)
        let parents = bRowParent.contents().assumingMemoryBound(to: Int32.self)
        var indexOfRow = [Int: Int]()
        var result: [SteelContactForce] = []
        forEachObservedRow { world, row, kind, record, value in
            if kind == .contact {
                let feature = record.ids.z >= 0 ? features[Int(record.ids.z)] : SIMD4(-1, -1, -1, 0)
                let native = feature.z < 0
                let a = native ? model.builtInShapeID(body: Int(record.ids.x)) : Int(feature.x)
                let b = native ? model.builtInShapeID(body: Int(record.ids.y)) : Int(feature.y)
                let (shapeA, shapeB, key) = contactIdentity(a, b,
                    feature: UInt32(bitPattern: feature.w), sources: model.contactShapeSources)
                indexOfRow[row] = result.count
                result.append(SteelContactForce(
                    world: world, bodyA: Int(record.ids.x), bodyB: max(Int(record.ids.y), -1),
                    shapeA: shapeA, shapeB: shapeB, feature: key,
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

    /// Return the force on side A in every input slot, including zero values for filtered and
    /// unused slots. Supply the external stream used by the last completed substep.
    public func contactForces(for stream: RigidContactStream) -> [SteelSpatialForce] {
        let keys = stream.records.prefix(stream.count).map { record -> SIMD4<Int32> in
            let (a, b, feature) = contactIdentity(Int(record.shapeA), Int(record.shapeB),
                feature: UInt32(bitPattern: record.feature), sources: model.contactShapeSources)
            return SIMD4(record.worldIndex, Int32(a), Int32(b), Int32(bitPattern: feature))
        }
        let live = SteelContactForce.indexed(contactForces(), by: keys)
        return live + Array(repeating: SteelSpatialForce(), count: stream.records.count - live.count)
    }

    /// Newton's `body_parent_f` of the last completed substep: the wrench each body receives
    /// from its parent through its inbound joint, in body order (world-major). The force is in
    /// world axes and the torque is about the body's centre of mass. It is the inverse dynamics
    /// of the solved motion (acceleration from the velocities the dynamics started from, after
    /// velocity-limit prescaling) less gravity, body wrenches (except on kinematic bodies, as in
    /// Newton) and the solved contact impulses / dt on the body's subtree; drives, limits and
    /// other joint-space rows enter through the acceleration. Only a run's last substep computes
    /// it (every substep while sleeping is enabled). Sleeping articulations keep their last
    /// values. State uploads and history resets zero the affected worlds. Empty unless
    /// `.bodyParentForce` was selected at construction.
    public func bodyParentForces() -> [SteelSpatialForce] {
        guard let bBodyParentForce else { return [] }
        let values = bBodyParentForce.contents().assumingMemoryBound(to: Float.self)
        return (0..<model.bodyCount).map { body in
            let w = values + 6 * body
            return SteelSpatialForce(force: F3(w[0], w[1], w[2]), torque: F3(w[3], w[4], w[5]))
        }
    }

    /// The shared buffer behind `bodyParentForces()`: six floats per body, force then torque.
    public var bodyParentForceBuffer: MTLBuffer? { bBodyParentForce }

    /// Zero the published `body_parent_f` of `worlds` (host writes; call between runs).
    func clearBodyParentForces(worlds: some Sequence<Int>) {
        guard let bBodyParentForce else { return }
        let cleared = Set(worlds)
        guard !cleared.isEmpty else { return }
        let values = bBodyParentForce.contents().assumingMemoryBound(to: Float.self)
        for body in 0..<model.bodyCount where cleared.contains(Int(model.bodyWorld[body])) {
            (values + 6 * body).update(repeating: 0, count: 6)
        }
    }

    func invalidateObservations(worlds: some Sequence<Int>) {
        guard let bObservationTime else { return }
        let dt = bObservationTime.contents().assumingMemoryBound(to: Float.self)
        for world in worlds { dt[world] = 0 }
    }

    private func forEachObservedRow(
        _ action: (Int, Int, ObservedRowType, ObservedRow, F3) -> Void
    ) {
        guard let bObservationTime else { return }
        let dt = bObservationTime.contents().assumingMemoryBound(to: Float.self)
        let totalRows = model.worldCount * maxRows
        let linkBytes = compoundPatches == nil ? 0 : Self.compoundLinkWords(rows: totalRows) * 4
        let records = bRowBlockMeta.contents().advanced(by: totalRows * 32 + linkBytes).assumingMemoryBound(to: ObservedRow.self)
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

    /// `SteelMetalSolver.bodyParentForces()` after the submitted steps complete.
    public func bodyParentForces() throws -> [SteelSpatialForce] {
        try synchronize()
        return solver.bodyParentForces()
    }

    /// Stable shared view of `bodyParentForces()`, written by the last substep of each run and by
    /// each substep an `afterStep` callback follows; nil unless requested. Resets and state writes
    /// zero the affected worlds, and `branch` and `restore` copy it with the rest of the state.
    /// Observe the ownership rules for outputs.
    public var bodyParentForceBuffer: MTLBuffer? { solver.bodyParentForceBuffer }
}
