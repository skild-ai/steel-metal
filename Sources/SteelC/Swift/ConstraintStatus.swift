// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Foundation
import Solver

extension SteelSimulation {
    func capacityFlags() throws -> [UInt32] {
        if let cpu { return cpu.capacityFlags() }
        if let colored { return colored.solver.constraintOverflow() }
        if let batched { return try batched.constraintOverflow() }
        return try resident.constraintOverflow()
    }
}

@_cdecl("steel_sim_check_constraint_capacity")
public func steelCheckConstraintCapacity(_ sim: OpaquePointer?) -> steel_status {
    steelCall {
        let flags = try unbox(sim, SteelSimulation.self).capacityFlags()
        let bad = flags.indices.filter { flags[$0] != 0 }
        if !bad.isEmpty {
            throw SteelCError(Int32(STEEL_ERROR_CAPACITY), "Steel capacity exceeded: dropped contacts or constraint rows in entries \(bad)")
        }
    }
}
@_cdecl("steel_sim_constraint_overflow")
public func steelConstraintOverflow(_ sim: OpaquePointer?, _ flags: UnsafeMutablePointer<UInt32>?, _ count: UInt32) -> steel_status {
    steelCall {
        let solver = try unbox(sim, SteelSimulation.self)
        guard let flags, Int(count) == solver.worlds + 1 else { throw SteelCError.invalid("expected worlds + 1 overflow flags") }
        let values = try solver.capacityFlags()
        guard values.count == Int(count) else { throw SteelCError.invalid("the solver has \(values.count) overflow flags, expected \(count)") }
        flags.update(from: values, count: values.count)
    }
}
