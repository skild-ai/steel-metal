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
    return steelCall {
        try unbox(handle, SteelSimulation.self).updateMimic(
            Int(row), offset: offset?.pointee, scale: scale?.pointee, enabled: constraintEnabled(enabled))
    }
}

@_cdecl("steel_sim_update_loop_closure")
public func steelSimUpdateLoopClosure(
    _ handle: OpaquePointer?, _ index: UInt32, _ enabled: Int32, _ parentAnchor: UnsafePointer<Float>?,
    _ childAnchor: UnsafePointer<Float>?, _ parentAxis: UnsafePointer<Float>?, _ childAxis: UnsafePointer<Float>?,
    _ rotation: UnsafePointer<Float>?
) -> steel_status {
    func vector(_ v: UnsafePointer<Float>?) -> SIMD3<Float>? { v.map { SIMD3($0[0], $0[1], $0[2]) } }
    return steelCall {
        try unbox(handle, SteelSimulation.self).updateLoopClosure(
            Int(index), enabled: constraintEnabled(enabled), parentAnchor: vector(parentAnchor),
            childAnchor: vector(childAnchor), parentAxis: vector(parentAxis), childAxis: vector(childAxis),
            rotation: rotation.map { simd_quatf(vector: SIMD4($0[0], $0[1], $0[2], $0[3])) })
    }
}
