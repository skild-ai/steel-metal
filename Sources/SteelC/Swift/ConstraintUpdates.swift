import CSteel
import simd

private func constraintEnabled(_ value: Int32) throws -> Bool? {
    switch value {
    case -1: return nil
    case 0: return false
    case 1: return true
    default: throw SteelCError.invalid("enabled must be -1, 0 or 1")
    }
}

@_cdecl("steel_sim_imported_equality_count")
public func steelSimImportedEqualityCount(_ handle: OpaquePointer?, _ count: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let count else { throw SteelCError.invalid("null equality count output") }
        count.pointee = UInt32(try unbox(handle, SteelSimulation.self).importedEqualities.count)
    }
}

@_cdecl("steel_sim_set_imported_equality_enabled")
public func steelSimSetImportedEqualityEnabled(_ handle: OpaquePointer?, _ row: UInt32, _ enabled: UInt32) -> steel_status {
    steelCall {
        let sim = try unbox(handle, SteelSimulation.self)
        guard enabled <= 1, sim.importedEqualities.indices.contains(Int(row)) else { throw SteelCError.invalid("invalid equality row or enable flag") }
        guard enabled == 0 || sim.importedEqualities[Int(row)].hasProjection else {
            throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "enabled MuJoCo equality has no matching Newton loop joint or mimic")
        }
        sim.importedEqualities[Int(row)].enabled = enabled != 0
    }
}

@_cdecl("steel_sim_constraint_counts")
public func steelSimConstraintCounts(
    _ handle: OpaquePointer?, _ rows: UnsafeMutablePointer<UInt32>?, _ loops: UnsafeMutablePointer<UInt32>?
) -> steel_status {
    return steelCall {
        guard let rows, let loops else { throw SteelCError.invalid("null constraint count output") }
        let counts = try unbox(handle, SteelSimulation.self).constraintCounts
        rows.pointee = UInt32(counts.mimics)
        loops.pointee = UInt32(counts.closures)
    }
}

@_cdecl("steel_sim_update_mimic")
public func steelSimUpdateMimic(
    _ handle: OpaquePointer?, _ row: UInt32, _ offset: UnsafePointer<Float>?, _ scale: UnsafePointer<Float>?,
    _ enabled: Int32
) -> steel_status {
    steelSimUpdateMimicWorld(handle, -1, row, offset, scale, enabled)
}

@_cdecl("steel_sim_update_mimic_world")
public func steelSimUpdateMimicWorld(
    _ handle: OpaquePointer?, _ world: Int32, _ row: UInt32, _ offset: UnsafePointer<Float>?, _ scale: UnsafePointer<Float>?,
    _ enabled: Int32
) -> steel_status {
    return steelCall {
        guard world >= -1 else { throw SteelCError.invalid("world index is out of range") }
        try unbox(handle, SteelSimulation.self).updateMimic(
            Int(row), offset: offset?.pointee, scale: scale?.pointee, enabled: constraintEnabled(enabled), world: world < 0 ? nil : Int(world))
    }
}

@_cdecl("steel_sim_update_loop_closure")
public func steelSimUpdateLoopClosure(
    _ handle: OpaquePointer?, _ index: UInt32, _ enabled: Int32, _ parentAnchor: UnsafePointer<Float>?,
    _ childAnchor: UnsafePointer<Float>?, _ parentAxis: UnsafePointer<Float>?, _ childAxis: UnsafePointer<Float>?,
    _ rotation: UnsafePointer<Float>?
) -> steel_status {
    steelSimUpdateLoopClosureWorld(handle, -1, index, enabled, parentAnchor, childAnchor, parentAxis, childAxis, rotation)
}

@_cdecl("steel_sim_update_loop_closure_world")
public func steelSimUpdateLoopClosureWorld(
    _ handle: OpaquePointer?, _ world: Int32, _ index: UInt32, _ enabled: Int32, _ parentAnchor: UnsafePointer<Float>?,
    _ childAnchor: UnsafePointer<Float>?, _ parentAxis: UnsafePointer<Float>?, _ childAxis: UnsafePointer<Float>?,
    _ rotation: UnsafePointer<Float>?
) -> steel_status {
    func vector(_ v: UnsafePointer<Float>?) -> SIMD3<Float>? { v.map { SIMD3($0[0], $0[1], $0[2]) } }
    return steelCall {
        guard world >= -1 else { throw SteelCError.invalid("world index is out of range") }
        try unbox(handle, SteelSimulation.self).updateLoopClosure(
            Int(index), enabled: constraintEnabled(enabled), parentAnchor: vector(parentAnchor),
            childAnchor: vector(childAnchor), parentAxis: vector(parentAxis), childAxis: vector(childAxis),
            rotation: rotation.map { simd_quatf(vector: SIMD4($0[0], $0[1], $0[2], $0[3])) }, world: world < 0 ? nil : Int(world))
    }
}
