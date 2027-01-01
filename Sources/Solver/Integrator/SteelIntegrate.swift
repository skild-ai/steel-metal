// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelRefBase
import SteelRefSolver
import simd

extension SteelCPUSolver {

    /// Integrate generalized coordinates from the solved velocity
    /// (symplectic Euler).
    func integrate(_ state: inout SteelState, velocity: [Float], dt: Float) {
        integrate(
            &state, positionVelocity: velocity,
            finalVelocity: velocity, dt: dt)
    }

    /// Integrate the pose from the position pass while committing the final
    /// velocity pass in one traversal. With no velocity pass the two inputs
    /// alias.
    func integrate(
        _ state: inout SteelState,
        positionVelocity: [Float], finalVelocity: [Float],
        dt: Float
    ) {
        precondition(
            positionVelocity.count == model.dofCount
                && finalVelocity.count == model.dofCount)
        withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            positionVelocity.withUnsafeBufferPointer { pPos in
                finalVelocity.withUnsafeBufferPointer { pFin in
                    steel_ref_integrate(refSolver, pState, pPos.baseAddress, pFin.baseAddress, dt)
                }
            }
        }
    }

    /// Stages shared by internal and externally generated contacts.
    func prepareStep(_ state: SteelState, dt: Float) {
        state.preconditionLayout(for: model)
        steelPreconditionTimeStep(dt)
        withStateView(state, bodyCount: model.bodyCount) { pState in
            var view = pState.pointee
            _ = steel_ref_prepare_step(refSolver, &view, dt)
        }
    }

    /// Validated primitive step. Overflow is rejected before integration;
    /// non-finite output is reported instead of accepted as a trajectory.
    public func stepChecked(_ state: inout SteelState, dt: Float) throws {
        guard model.kinematicRotations.isEmpty else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        try state.validateInput(for: model)
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            steel_ref_step(refSolver, pState, dt, true, &err)
        }
        switch rc {
        case Int32(STEEL_REF_OK.rawValue):
            return
        case Int32(STEEL_REF_CAPACITY_EXCEEDED.rawValue):
            throw SteelStepError.rowCapacityExceeded(rowCapacityUsage)
        case Int32(STEEL_REF_NON_FINITE_STATE.rawValue):
            throw SteelStepError.nonFiniteState
        default:
            let msg = steelRefErrorMessage(err)
            throw SteelConfigurationError.unsupported(msg.isEmpty ? "stepChecked failed (status \(rc))" : msg)
        }
    }

    /// Full step consuming contacts produced outside the solver. Local
    /// witness points are reconstructed after forward kinematics, so the
    /// stream remains valid across a solver-owned substep.
    public func step(
        _ state: inout SteelState, contacts: RigidContactStream,
        dt: Float
    ) throws {
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        try state.validateInput(for: model)
        guard contacts.candidateCount <= contacts.count else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: contacts.candidateCount, emitted: contacts.count)
        }
        guard contacts.count >= 0,
            contacts.count <= contacts.records.count,
            contacts.count <= contacts.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: contacts.count, records: contacts.records.count,
                materials: contacts.materials.count)
        }
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            withExternalContactStream(contacts) { pStream in
                steel_ref_step_with_contacts(refSolver, pState, pStream, dt, &err)
            }
        }
        switch rc {
        case Int32(STEEL_REF_OK.rawValue):
            return
        case Int32(STEEL_REF_NON_FINITE_STATE.rawValue):
            throw SteelStepError.nonFiniteState
        case Int32(STEEL_REF_INVALID_ARGUMENT.rawValue):
            let msg = steelRefErrorMessage(err)
            throw parseSteelContactStreamError(msg, stream: contacts)
        case Int32(STEEL_REF_CAPACITY_EXCEEDED.rawValue):
            let msg = steelRefErrorMessage(err)
            if msg.hasPrefix("pairCapacityExceeded:") || msg.hasPrefix("capacityExceeded:") {
                throw parseSteelContactStreamError(msg, stream: contacts)
            }
            throw SteelStepError.rowCapacityExceeded(rowCapacityUsage)
        default:
            let msg = steelRefErrorMessage(err)
            throw SteelConfigurationError.unsupported(msg.isEmpty ? "step(contacts:) failed (status \(rc))" : msg)
        }
    }

    /// Unchecked primitive step used by non-strict failure policies (`isolate` / `autoReset`):
    /// caps overflowing worlds at `maxRowsPerWorld`, integrates all worlds independently, and
    /// leaves `rowCapacityUsage` populated so callers can flag or reset failed worlds without
    /// freezing finite failed worlds.
    package func stepUnchecked(_ state: inout SteelState, dt: Float) throws {
        guard model.kinematicRotations.isEmpty else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            steel_ref_step(refSolver, pState, dt, false, &err)
        }
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            let msg = steelRefErrorMessage(err)
            throw SteelConfigurationError.unsupported(msg.isEmpty ? "stepUnchecked failed (status \(rc))" : msg)
        }
    }

    /// Unchecked external-contact step used by non-strict failure policies (`isolate` / `autoReset`):
    /// caps overflowing per-world contact pairs and constraint rows while integrating every world
    /// independently, exposing per-world overflows via `externalPairOverflow` and `rowCapacityUsage`.
    package func stepUnchecked(
        _ state: inout SteelState, contacts: RigidContactStream,
        dt: Float
    ) throws {
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        guard contacts.count >= 0,
            contacts.count <= contacts.records.count,
            contacts.count <= contacts.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: contacts.count, records: contacts.records.count,
                materials: contacts.materials.count)
        }
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let rc: Int32 = withMutableStateView(&state, bodyCount: model.bodyCount) { pState in
            withExternalContactStream(contacts) { pStream in
                steel_ref_step_with_contacts_checked(refSolver, pState, pStream, dt, false, &err)
            }
        }
        switch rc {
        case Int32(STEEL_REF_OK.rawValue):
            return
        case Int32(STEEL_REF_INVALID_ARGUMENT.rawValue):
            let msg = steelRefErrorMessage(err)
            throw parseSteelContactStreamError(msg, stream: contacts)
        case Int32(STEEL_REF_CAPACITY_EXCEEDED.rawValue):
            let msg = steelRefErrorMessage(err)
            if msg.hasPrefix("pairCapacityExceeded:") || msg.hasPrefix("capacityExceeded:") {
                throw parseSteelContactStreamError(msg, stream: contacts)
            }
            throw SteelStepError.rowCapacityExceeded(rowCapacityUsage)
        default:
            let msg = steelRefErrorMessage(err)
            throw SteelConfigurationError.unsupported(
                msg.isEmpty ? "stepUnchecked(contacts:) failed (status \(rc))" : msg)
        }
    }

    /// Per-world external contact pair overflow flags from the most recent unchecked step.
    package var externalPairOverflow: [Bool] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_external_pair_overflow(refSolver, &count), count > 0 else {
            return Array(repeating: false, count: model.worldCount)
        }
        return (0..<Int(count)).map { ptr[$0] != 0 }
    }
}
