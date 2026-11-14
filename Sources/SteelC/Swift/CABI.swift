// @_cdecl entry points declared in CSteel/include/steel.h. Handles are retained
// Swift objects passed as opaque pointers; no Swift type crosses the boundary.
import CSteel
import Foundation
import Metal

private func box<T: AnyObject>(_ object: T) -> OpaquePointer {
    OpaquePointer(Unmanaged.passRetained(object).toOpaque())
}

private func unbox<T: AnyObject>(_ handle: OpaquePointer?, _ type: T.Type) throws -> T {
    guard let handle else { throw SteelCError.invalid("null \(type) handle") }
    return Unmanaged<T>.fromOpaque(UnsafeRawPointer(handle)).takeUnretainedValue()
}

private func release<T: AnyObject>(_ handle: OpaquePointer?, _ type: T.Type) {
    guard let handle else { return }
    Unmanaged<T>.fromOpaque(UnsafeRawPointer(handle)).release()
}

// MARK: - Model

@_cdecl("steel_model_create")
public func steelModelCreate(_ out: UnsafeMutablePointer<OpaquePointer?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = box(SteelModelBuilder())
    }
}

@_cdecl("steel_model_destroy")
public func steelModelDestroy(_ model: OpaquePointer?) {
    release(model, SteelModelBuilder.self)
}

@_cdecl("steel_model_set_gravity")
public func steelModelSetGravity(_ model: OpaquePointer?, _ gravity: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let gravity else { throw SteelCError.invalid("gravity is null") }
        let g = SIMD3(gravity[0], gravity[1], gravity[2])
        guard g.x.isFinite, g.y.isFinite, g.z.isFinite else { throw SteelCError.invalid("gravity must be finite") }
        builder.gravity = g
    }
}

@_cdecl("steel_model_begin_articulation")
public func steelModelBeginArticulation(_ model: OpaquePointer?) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).beginArticulation() }
}

@_cdecl("steel_model_add_link")
public func steelModelAddLink(_ model: OpaquePointer?, _ desc: UnsafePointer<steel_link_desc>?,
                              _ outLink: UnsafeMutablePointer<Int32>?) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc else { throw SteelCError.invalid("desc is null") }
        let index = try builder.addLink(desc.pointee)
        outLink?.pointee = index
    }
}

// MARK: - Sim

@_cdecl("steel_sim_create")
public func steelSimCreate(_ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?,
                           _ out: UnsafeMutablePointer<OpaquePointer?>?) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc, let out else { throw SteelCError.invalid("desc or out is null") }
        out.pointee = nil
        out.pointee = box(try SteelSimulation(builder: builder, desc: desc.pointee))
    }
}

@_cdecl("steel_sim_destroy")
public func steelSimDestroy(_ sim: OpaquePointer?) {
    release(sim, SteelSimulation.self)
}

@_cdecl("steel_sim_get_info")
public func steelSimGetInfo(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<steel_sim_info>?) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        var info = steel_sim_info()
        info.struct_size = UInt32(MemoryLayout<steel_sim_info>.size)
        info.worlds = UInt32(simulation.worlds)
        info.coords_per_world = UInt32(simulation.coordsPerWorld)
        info.dofs_per_world = UInt32(simulation.dofsPerWorld)
        info.links_per_world = UInt32(simulation.linksPerWorld)
        info.dt = simulation.dt
        info.time = simulation.time
        info.substep_count = simulation.substepCount
        out.pointee = info
    }
}

@_cdecl("steel_sim_get_buffer")
public func steelSimGetBuffer(_ sim: OpaquePointer?, _ id: steel_buffer_id,
                              _ out: UnsafeMutablePointer<steel_buffer>?) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        guard id >= 0 && id < steel_buffer_id(STEEL_BUFFER_COUNT) else { throw SteelCError.invalid("unknown buffer id \(id)") }
        let buffer = simulation.buffers[Int(id)]
        var view = steel_buffer()
        view.data = buffer.contents()
        view.byte_length = UInt64(simulation.elementCount(Int(id)) * 4)
        view.mtl_buffer = Unmanaged.passUnretained(buffer as AnyObject).toOpaque()
        view.byte_offset = 0
        view.dtype = steel_dtype(STEEL_DTYPE_FLOAT32)
        let shape = simulation.shape(Int(id)).map(Int64.init)
        var strides = Array(repeating: Int64(1), count: shape.count)
        for axis in stride(from: shape.count - 2, through: 0, by: -1) { strides[axis] = strides[axis + 1] * shape[axis + 1] }
        func padded(_ values: [Int64]) -> (Int64, Int64, Int64, Int64) {
            let v = values + Array(repeating: 0, count: 4 - values.count)
            return (v[0], v[1], v[2], v[3])
        }
        view.ndim = Int32(shape.count)
        view.shape = padded(shape)
        view.strides = padded(strides)
        view.writable = SteelSimulation.inputIDs.contains(Int(id)) ? 1 : 0
        out.pointee = view
    }
}

@_cdecl("steel_sim_bind_device_input")
public func steelSimBindDeviceInput(_ sim: OpaquePointer?, _ id: steel_buffer_id, _ mtlBuffer: UnsafeMutableRawPointer?,
                                    _ byteOffset: UInt64, _ byteLength: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let mtlBuffer else { return try simulation.unbind(Int(id)) }
        guard let buffer = Unmanaged<AnyObject>.fromOpaque(mtlBuffer).takeUnretainedValue() as? MTLBuffer else {
            throw SteelCError.invalid("mtl_buffer is not an MTLBuffer")
        }
        try simulation.bind(Int(id), buffer: buffer, offset: Int(byteOffset), length: Int(byteLength))
    }
}

@_cdecl("steel_sim_step")
public func steelSimStep(_ sim: OpaquePointer?, _ substeps: UInt32) -> steel_status {
    steelCall { try unbox(sim, SteelSimulation.self).step(Int(substeps)) }
}

@_cdecl("steel_sim_reset")
public func steelSimReset(_ sim: OpaquePointer?, _ mask: UnsafePointer<UInt8>?, _ count: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        if let mask {
            guard count == UInt64(simulation.worlds) else {
                throw SteelCError.invalid("reset mask has \(count) entries, expected \(simulation.worlds)")
            }
            simulation.reset { mask[$0] != 0 }
        } else {
            simulation.reset { _ in true }
        }
    }
}

@_cdecl("steel_sim_set_state")
public func steelSimSetState(_ sim: OpaquePointer?, _ q: UnsafePointer<Float>?, _ qCount: UInt64,
                             _ qd: UnsafePointer<Float>?, _ qdCount: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let q else { throw SteelCError.invalid("q is null") }
        let qValues = Array(UnsafeBufferPointer(start: q, count: Int(qCount)))
        let qdValues = qd.map { Array(UnsafeBufferPointer(start: $0, count: Int(qdCount))) }
            ?? Array(repeating: 0, count: simulation.worlds * simulation.dofsPerWorld)
        try simulation.setState(q: qValues, qd: qdValues)
    }
}
