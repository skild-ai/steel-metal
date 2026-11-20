import CSteel
import Foundation
import SteelMetal

extension SteelSimulation {
    func snapshotConstraintStatus() throws {
        if let colored { try colored.solver.snapshotConstraintStatus() }
        else { try resident.snapshotConstraintStatus() }
    }

    func capacityFlags(snapshot: Bool) throws -> [UInt32] {
        if let colored {
            return try snapshot ? colored.solver.constraintOverflowSnapshot() : colored.solver.constraintOverflow()
        }
        return try resident.constraintOverflow(snapshot: snapshot)
    }

}

@_cdecl("steel_sim_snapshot_constraint_status")
public func steelSnapshotConstraintStatus(_ sim: OpaquePointer?) -> steel_status {
    steelCall { try unbox(sim, SteelSimulation.self).snapshotConstraintStatus() }
}
@_cdecl("steel_sim_check_constraint_capacity")
public func steelCheckConstraintCapacity(_ sim: OpaquePointer?, _ snapshot: UInt32) -> steel_status {
    steelCall {
        let solver = try unbox(sim, SteelSimulation.self)
        let flags = try solver.capacityFlags(snapshot: snapshot != 0)
        let bad = flags.indices.filter { flags[$0] != 0 }
        if !bad.isEmpty {
            throw SteelCError(Int32(STEEL_ERROR_CAPACITY), "Steel capacity exceeded: dropped contacts or constraint rows in entries \(bad)")
        }
    }
}
@_cdecl("steel_sim_get_warn_constraint_overflow")
public func steelGetWarnConstraintOverflow(_ sim: OpaquePointer?, _ enabled: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let enabled else { throw SteelCError.invalid("missing warning setting output") }
        enabled.pointee = try unbox(sim, SteelSimulation.self).warnConstraintOverflow ? 1 : 0
    }
}
@_cdecl("steel_sim_set_warn_constraint_overflow")
public func steelWarnConstraintOverflow(_ sim: OpaquePointer?, _ enabled: UInt32) -> steel_status {
    steelCall {
        guard enabled <= 1 else { throw SteelCError.invalid("warn_constraint_overflow must be boolean") }
        try unbox(sim, SteelSimulation.self).warnConstraintOverflow = enabled != 0
    }
}
@_cdecl("steel_sim_constraint_overflow")
public func steelConstraintOverflow(_ sim: OpaquePointer?, _ flags: UnsafeMutablePointer<UInt32>?, _ count: UInt32) -> steel_status {
    steelCall {
        let solver = try unbox(sim, SteelSimulation.self)
        guard let flags, Int(count) == solver.worlds + 1 else { throw SteelCError.invalid("expected worlds + 1 overflow flags") }
        let values = try solver.capacityFlags(snapshot: false)
        guard values.count == Int(count) else { throw SteelCError.invalid("the solver has \(values.count) overflow flags, expected \(count)") }
        flags.update(from: values, count: values.count)
    }
}
@_cdecl("steel_sim_constraint_watermarks")
public func steelConstraintWatermarks(_ sim: OpaquePointer?, _ marks: UnsafeMutablePointer<UInt32>?, _ count: UInt32) -> steel_status {
    steelCall {
        let solver = try unbox(sim, SteelSimulation.self)
        guard let marks, count == 16 else { throw SteelCError.invalid("expected 16 constraint watermarks") }
        let values = try solver.colored?.solver.constraintRowWatermarks() ?? solver.resident.constraintRowWatermarks()
        marks.update(from: values, count: values.count)
    }
}
