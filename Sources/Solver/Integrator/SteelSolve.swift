// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelRefBase
import SteelRefSolver
import simd

// Constraint stages and contact stream adapters delegated to the C++20 `SteelRef` engine.

extension SteelCPUSolver {

    struct ContactPoint {
        var world: Int
        var bodyA: Int  // -1 = static world geometry
        var bodyB: Int
        var pointA: F3  // world
        var pointB: F3  // world
        var normal: F3  // world, A -> B (Newton convention)
        var groupingGap: Float? = nil
        var friction: Float  // dynamic/sliding coefficient
        var staticFriction: Float = .nan
        var restitution: Float
        /// Stable warm-start identity: pairIndex * 8 + slot.
        var identity: Int = -1
        var externalShapes: SIMD2<Int32>? = nil
        var producerFeature: UInt32? = nil
        var motionA = SteelSurfaceRotation()
        var motionB = SteelSurfaceRotation()
        // Optional full-feature payload preserved across SteelRef round-trips.
        var adhesion: Float = 0
        var adhesiveGap: Float = 0
        var torsionRadius: Float = 0
        var angularFriction: SIMD2<Float> = .zero
        var complianceKe: Float = 0
        var complianceKd: Float = 0
        var reductionGroupA: UInt32 = 0
        var reductionGroupB: UInt32 = 0
        var isExternal: Bool = false
    }

    struct ExternalContactRun {
        let key: ExternalPairKey
        let start: Int
        let end: Int
        let world: Int
        let bodyA: Int
        let bodyB: Int
    }

    // ── ContactPoint <-> steel_ref_contact_point Marshaling ─────────────────

    private static func fromCRefContact(_ c: steel_ref_contact_point) -> ContactPoint {
        let shapes: SIMD2<Int32>? = c.external ? SIMD2(c.shape_a, c.shape_b) : nil
        let feature: UInt32? = c.external ? c.feature : nil
        return ContactPoint(
            world: Int(c.world),
            bodyA: Int(c.body_a),
            bodyB: Int(c.body_b),
            pointA: fromCRef(c.point_a),
            pointB: fromCRef(c.point_b),
            normal: fromCRef(c.normal),
            groupingGap: c.has_grouping_gap ? Float(c.grouping_gap) : nil,
            friction: c.mu,
            staticFriction: c.static_mu,
            restitution: c.restitution,
            identity: Int(c.identity),
            externalShapes: shapes,
            producerFeature: feature,
            motionA: SteelSurfaceRotation(
                origin: SIMD4(fromCRef(c.motion_a_origin), 0),
                angular: SIMD4(fromCRef(c.motion_a_angular), 0)),
            motionB: SteelSurfaceRotation(
                origin: SIMD4(fromCRef(c.motion_b_origin), 0),
                angular: SIMD4(fromCRef(c.motion_b_angular), 0)),
            adhesion: c.adhesion,
            adhesiveGap: c.adhesive_gap,
            torsionRadius: c.torsion_radius,
            angularFriction: fromCRef(c.angular_friction),
            complianceKe: c.compliance_ke,
            complianceKd: c.compliance_kd,
            reductionGroupA: c.reduction_group_a,
            reductionGroupB: c.reduction_group_b,
            isExternal: c.external)
    }

    private static func toCRefContact(_ c: ContactPoint) -> steel_ref_contact_point {
        let ext = c.isExternal || c.externalShapes != nil
        return steel_ref_contact_point(
            world: Int32(c.world),
            body_a: Int32(c.bodyA),
            body_b: Int32(c.bodyB),
            shape_a: c.externalShapes?.x ?? -1,
            shape_b: c.externalShapes?.y ?? -1,
            feature: c.producerFeature ?? 0,
            point_a: toCRef(c.pointA),
            point_b: toCRef(c.pointB),
            normal: toCRef(c.normal),
            grouping_gap: c.groupingGap.map(Double.init) ?? 0.0,
            has_grouping_gap: c.groupingGap != nil,
            mu: c.friction,
            static_mu: c.staticFriction,
            restitution: c.restitution,
            adhesion: c.adhesion,
            adhesive_gap: c.adhesiveGap,
            torsion_radius: c.torsionRadius,
            angular_friction: toCRef(c.angularFriction),
            compliance_ke: c.complianceKe,
            compliance_kd: c.complianceKd,
            identity: Int32(c.identity),
            reduction_group_a: c.reductionGroupA,
            reduction_group_b: c.reductionGroupB,
            motion_a_origin: steel_ref_vec3(x: c.motionA.origin.x, y: c.motionA.origin.y, z: c.motionA.origin.z),
            motion_a_angular: steel_ref_vec3(x: c.motionA.angular.x, y: c.motionA.angular.y, z: c.motionA.angular.z),
            motion_b_origin: steel_ref_vec3(x: c.motionB.origin.x, y: c.motionB.origin.y, z: c.motionB.origin.z),
            motion_b_angular: steel_ref_vec3(x: c.motionB.angular.x, y: c.motionB.angular.y, z: c.motionB.angular.z),
            external: ext)
    }

    private func readStepContactsFromRef() -> [ContactPoint] {
        let count = Int(steel_ref_get_step_contacts(refSolver, nil, 0))
        guard count > 0 else { return [] }
        var buf = [steel_ref_contact_point](repeating: steel_ref_contact_point(), count: count)
        let written = Int(buf.withUnsafeMutableBufferPointer { p in
            steel_ref_get_step_contacts(refSolver, p.baseAddress, Int32(count))
        })
        return (0..<min(written, count)).map { Self.fromCRefContact(buf[$0]) }
    }

    // ── Built-in Collision & External Contact Stream Adapters ───────────────

    func collide(_ state: SteelState, dt: Float = 1.0 / 240) -> [ContactPoint] {
        precondition(
            model.kinematicRotations.isEmpty,
            "prescribed rotation requires an external contact producer")
        precondition(
            contactStorage == .compatible,
            "Steel external-only solver requires a contact stream")
        steel_ref_collide(refSolver, dt)
        return readStepContactsFromRef()
    }

    func validatedExternalContactRuns(_ stream: RigidContactStream) throws -> [ExternalContactRun] {
        guard stream.candidateCount <= stream.count else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidateCount, emitted: stream.count)
        }
        guard stream.count >= 0,
            stream.count <= stream.records.count,
            stream.count <= stream.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: stream.count, records: stream.records.count,
                materials: stream.materials.count)
        }
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let runCount: Int32 = withExternalContactStream(stream) { pStream in
            steel_ref_validate_external_runs(refSolver, pStream, nil, 0, &err)
        }
        if runCount < 0 {
            throw parseSteelContactStreamError(steelRefErrorMessage(err), stream: stream)
        }
        guard runCount > 0 else { return [] }
        var raw = [Int32](repeating: 0, count: Int(runCount) * 3)
        let written: Int32 = withExternalContactStream(stream) { pStream in
            raw.withUnsafeMutableBufferPointer { pOut in
                steel_ref_validate_external_runs(
                    refSolver, pStream, pOut.baseAddress, runCount, nil)
            }
        }
        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        func resolveBody(_ shape: Int32, world: Int) -> Int {
            guard shape >= 0 else { return -1 }
            let local = model.contactBodyOfShape[Int(shape)]
            return local < 0 ? -1 : Int(local) + world * bodiesPerWorld
        }
        let n = min(Int(written), Int(runCount))
        var runs: [ExternalContactRun] = []
        runs.reserveCapacity(n)
        for i in 0..<n {
            let start = Int(raw[i * 3])
            let end = Int(raw[i * 3 + 1])
            let page = Int(raw[i * 3 + 2])
            let rec = stream.records[start]
            let world = Int(rec.worldIndex)
            let key = ExternalPairKey(
                world: rec.worldIndex, shapeA: rec.shapeA, shapeB: rec.shapeB, page: page)
            runs.append(ExternalContactRun(
                key: key, start: start, end: end, world: world,
                bodyA: resolveBody(rec.shapeA, world: world),
                bodyB: resolveBody(rec.shapeB, world: world)))
        }
        return runs
    }

    func contactPoints(from stream: RigidContactStream) throws -> [ContactPoint] {
        guard stream.candidateCount <= stream.count else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidateCount, emitted: stream.count)
        }
        guard stream.count >= 0,
            stream.count <= stream.records.count,
            stream.count <= stream.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: stream.count, records: stream.records.count,
                materials: stream.materials.count)
        }
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let rc: Int32 = withExternalContactStream(stream) { pStream in
            steel_ref_import_contacts(refSolver, pStream, &err)
        }
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            throw parseSteelContactStreamError(steelRefErrorMessage(err), stream: stream)
        }
        return readStepContactsFromRef()
    }

    /// Compatibility producer for the primitive shapes implemented in SteelRef.
    public func rigidContacts(for state: SteelState, dt: Float) -> RigidContactStream {
        steelPreconditionTimeStep(dt)
        updateBodyMotion(state)
        let contacts = collide(state, dt: dt)
        var stream = RigidContactStream(
            capacity: capacity.maxContactPairsPerWorld * model.worldCount * 8)
        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        let globalShapeTable = (model.contactBodyOfShapeIsGlobal || !model.isUniformWorldLayout)
            && model.contactShapeOfBody.count == model.bodyCount
        func shape(of body: Int) -> Int32 {
            let local = globalShapeTable ? body : (body % max(bodiesPerWorld, 1))
            guard model.contactShapeOfBody.indices.contains(local) else { return Int32.min }
            return model.contactShapeOfBody[local]
        }
        let poses = bodyQ
        for contact in contacts {
            let pair = contact.identity / 8
            guard pairBodyA.indices.contains(pair) else { continue }
            let rawB = Int(pairBodyB[pair])
            let shapeA = shape(of: Int(pairBodyA[pair]))
            let shapeB: Int32
            if rawB >= 0 {
                shapeB = shape(of: rawB)
            } else if rawB == -1 {
                shapeB = model.groundContactShape
            } else {
                let staticIndex = -2 - rawB
                shapeB = model.contactShapeOfStatic.indices.contains(staticIndex)
                    ? model.contactShapeOfStatic[staticIndex] : Int32.min
            }
            guard shapeA != Int32.min, shapeB != Int32.min else { continue }
            let pointA = contact.bodyA >= 0 ? poses[contact.bodyA].inverse.point(contact.pointA) : contact.pointA
            let pointB = contact.bodyB >= 0 ? poses[contact.bodyB].inverse.point(contact.pointB) : contact.pointB
            stream.append(
                RigidContactRecord(
                    shapeA: shapeA, shapeB: shapeB,
                    worldIndex: Int32(contact.world),
                    feature: Int32(contact.identity % 8),
                    pointA: pointA, thicknessA: 0,
                    pointB: pointB, thicknessB: 0,
                    normal: contact.normal, friction: contact.friction),
                material: RigidContactMaterial(restitution: contact.restitution))
        }
        return stream
    }

    // ── Stage-by-Stage Constraint Solve Entry Points ────────────────────────

    func buildRows(_ state: SteelState, contacts detected: [ContactPoint], dt: Float) {
        let cContacts = detected.map(Self.toCRefContact)
        cContacts.withUnsafeBufferPointer { pPts in
            _ = steel_ref_set_step_contacts(refSolver, pPts.baseAddress, Int32(cContacts.count))
        }
        withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_build_rows(refSolver, pState, dt)
        }
    }

    func computeResponses(dt: Float) {
        steel_ref_compute_responses(refSolver, dt)
    }

    func computeRhs(dt: Float) {
        steel_ref_compute_rhs(refSolver, dt)
    }

    func gsSolve(
        world w: Int, iterations: Int,
        closureIterationsPerIteration: Int = 1,
        unbiased: Bool = false, resetLambda: Bool = true, dt: Float = 0
    ) {
        steel_ref_gs_solve(
            refSolver, Int32(w), Int32(iterations),
            Int32(closureIterationsPerIteration), unbiased, resetLambda, dt)
    }
}
