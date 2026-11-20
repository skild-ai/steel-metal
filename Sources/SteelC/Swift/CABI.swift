// @_cdecl entry points declared in CSteel/include/steel.h. Handles are retained
// Swift objects passed as opaque pointers; no Swift type crosses the boundary.
import CSteel
import SteelScene
import SteelMetal
import Foundation
import Metal
import simd

private func box<T: AnyObject>(_ object: T) -> OpaquePointer {
    OpaquePointer(Unmanaged.passRetained(object).toOpaque())
}

func unbox<T: AnyObject>(_ handle: OpaquePointer?, _ type: T.Type) throws -> T {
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
        try builder.imported?.edit { $0.gravity = SIMD3<Double>(g) }
    }
}

@_cdecl("steel_model_begin_articulation")
public func steelModelBeginArticulation(_ model: OpaquePointer?) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).beginArticulation() }
}

@_cdecl("steel_model_add_link")
public func steelModelAddLink(
    _ model: OpaquePointer?, _ desc: UnsafePointer<steel_link_desc>?,
    _ outLink: UnsafeMutablePointer<Int32>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc else { throw SteelCError.invalid("desc is null") }
        let index = try builder.addLink(desc.pointee)
        outLink?.pointee = index
    }
}

@_cdecl("steel_model_add_mimic")
public func steelModelAddMimic(_ model: OpaquePointer?, _ follower: Int32, _ leader: Int32, _ offset: Float, _ scale: Float, _ enabled: UInt32) -> steel_status {
    steelCall {
        guard enabled <= 1 else { throw SteelCError.invalid("enabled must be zero or one") }
        try unbox(model, SteelModelBuilder.self).addMimic(follower: Int(follower), leader: Int(leader), offset: offset,
                                                        scale: scale, enabled: enabled != 0)
    }
}

@_cdecl("steel_model_add_closure")
public func steelModelAddClosure(_ model: OpaquePointer?, _ kind: Int32, _ parent: Int32, _ child: Int32,
                                _ a: UnsafePointer<steel_transform>?, _ b: UnsafePointer<steel_transform>?, _ enabled: UInt32) -> steel_status {
    steelCall {
        guard let a, let b else { throw SteelCError.invalid("closure frames are required") }
        guard enabled <= 1 else { throw SteelCError.invalid("enabled must be zero or one") }
        try unbox(model, SteelModelBuilder.self).addClosure(kind: kind, parent: Int(parent), child: Int(child),
                                                          a: a.pointee, b: b.pointee, enabled: enabled != 0)
    }
}

// MARK: - Sim

@_cdecl("steel_sim_create")
public func steelSimCreate(
    _ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc, let out else { throw SteelCError.invalid("desc or out is null") }
        out.pointee = nil
        out.pointee = box(try SteelSimulation(builder: builder, desc: desc.pointee))
    }
}

@_cdecl("steel_sim_create_colored")
public func steelSimCreateColored(
    _ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc, let out else { throw SteelCError.invalid("desc or out is null") }
        out.pointee = nil
        out.pointee = box(try SteelSimulation(builder: builder, desc: desc.pointee, useColored: true))
    }
}

@_cdecl("steel_sim_create_with_options")
public func steelSimCreateWithOptions(
    _ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?, _ colored: UInt32,
    _ overrides: UnsafePointer<steel_solver_overrides>?, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = nil
        guard let desc, let overrides, overrides.pointee.struct_size == MemoryLayout<steel_solver_overrides>.size,
              colored <= 1 else { throw SteelCError.invalid("invalid solver overrides, solve mode or descriptor") }
        let builder = try unbox(model, SteelModelBuilder.self)
        out.pointee = box(try SteelSimulation(builder: builder, desc: desc.pointee, useColored: colored == 1, overrides: overrides.pointee))
    }
}

@_cdecl("steel_sim_create_with_constraint_limits")
public func steelSimWithLimits(_ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?, _ colored: UInt32,
    _ overrides: UnsafePointer<steel_solver_overrides>?, _ limits: UnsafePointer<steel_constraint_limits>?,
    _ out: UnsafeMutablePointer<OpaquePointer?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing simulation output") }
        out.pointee = nil
        guard let desc, let l = limits?.pointee, l.struct_size == MemoryLayout<steel_constraint_limits>.size,
              colored <= 1, l.row_watermark <= 1, l.warn_constraint_overflow <= 1 || l.warn_constraint_overflow == UInt32.max,
              l.articulation > 0, l.free_body > 0,
              overrides == nil || overrides!.pointee.struct_size == MemoryLayout<steel_solver_overrides>.size else {
            throw SteelCError.invalid("invalid constraint limits, solver overrides or solve mode")
        }
        let limits = SteelConstraintFamilyLimits(articulation: Int(l.articulation), freeBody: Int(l.free_body),
            propagation: l.propagation == 0 ? nil : Int(l.propagation),
            rowWatermark: l.row_watermark != 0, warnConstraintOverflow: l.warn_constraint_overflow != 0)
        guard limits.articulation + limits.freeBody + limits.effectivePropagation <= Int(UInt16.max) else {
            throw SteelCError.invalid("constraint capacities exceed the packed row index range")
        }
        out.pointee = box(try SteelSimulation(builder: unbox(model, SteelModelBuilder.self), desc: desc.pointee,
            useColored: colored == 1, overrides: overrides?.pointee, familyLimits: limits,
            inheritFamilyWarning: l.warn_constraint_overflow == UInt32.max))
    }
}

@_cdecl("steel_sim_destroy")
public func steelSimDestroy(_ sim: OpaquePointer?) {
    release(sim, SteelSimulation.self)
}

@_cdecl("steel_sim_get_determinism")
public func steelSimGetDeterminism(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<Int32>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("determinism output is null") }
        out.pointee = try unbox(sim, SteelSimulation.self).deterministic.rawValue
    }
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
        info.shapes_per_world = UInt32(simulation.shapeLinks.count)
        info.contact_pipeline = simulation.contactPipeline
        info.contact_response = steel_contact_response(
            simulation.articulatedResponse == .propagation ? STEEL_RESPONSE_PROPAGATION : STEEL_RESPONSE_IMMEDIATE)
        out.pointee = info
    }
}

@_cdecl("steel_sim_get_buffer")
public func steelSimGetBuffer(
    _ sim: OpaquePointer?, _ id: steel_buffer_id,
    _ out: UnsafeMutablePointer<steel_buffer>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        let view = try simulation.view(Int(id))
        let count = view.shape.reduce(1, *)
        var buffer = steel_buffer()
        buffer.data = view.buffer.contents().advanced(by: view.offset)
        buffer.byte_length = UInt64(count * 4)
        buffer.mtl_buffer = Unmanaged.passUnretained(view.buffer as AnyObject).toOpaque()
        buffer.byte_offset = UInt64(view.offset)
        buffer.dtype = steel_dtype(STEEL_DTYPE_FLOAT32)
        buffer.ndim = Int32(view.shape.count)
        var shape = [Int64](repeating: 0, count: Int(STEEL_MAX_DIMS))
        var strides = shape
        var stride: Int64 = 1
        for axis in view.shape.indices.reversed() {
            shape[axis] = Int64(view.shape[axis])
            strides[axis] = stride
            stride *= Int64(view.shape[axis])
        }
        buffer.shape = (shape[0], shape[1], shape[2], shape[3])
        buffer.strides = (strides[0], strides[1], strides[2], strides[3])
        buffer.writable = view.writable ? 1 : 0
        out.pointee = buffer
    }
}

@_cdecl("steel_sim_bind_device_input")
public func steelSimBindDeviceInput(
    _ sim: OpaquePointer?, _ id: steel_buffer_id, _ mtlBuffer: UnsafeMutableRawPointer?,
    _ byteOffset: UInt64, _ byteLength: UInt64
) -> steel_status {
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
        try simulation.reset(mask: try simulation.mask(mask, count), historyOnly: false)
    }
}

@_cdecl("steel_sim_reset_history")
public func steelSimResetHistory(_ sim: OpaquePointer?, _ mask: UnsafePointer<UInt8>?, _ count: UInt64) -> steel_status
{
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        try simulation.reset(mask: try simulation.mask(mask, count), historyOnly: true, allWorlds: mask == nil)
    }
}

@_cdecl("steel_sim_set_state")
public func steelSimSetState(
    _ sim: OpaquePointer?, _ q: UnsafePointer<Float>?, _ qCount: UInt64,
    _ qd: UnsafePointer<Float>?, _ qdCount: UInt64
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let q else { throw SteelCError.invalid("q is null") }
        let qValues = Array(UnsafeBufferPointer(start: q, count: Int(qCount)))
        let qdValues =
            qd.map { Array(UnsafeBufferPointer(start: $0, count: Int(qdCount))) }
            ?? Array(repeating: 0, count: simulation.worlds * simulation.dofsPerWorld)
        try simulation.setState(q: qValues, qd: qdValues)
    }
}

@_cdecl("steel_sim_write_state")
public func steelSimWriteState(
    _ sim: OpaquePointer?, _ slot: steel_state_slot, _ worlds: UnsafePointer<UInt32>?,
    _ worldCount: UInt64, _ q: UnsafePointer<steel_source>?,
    _ qd: UnsafePointer<steel_source>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let q else { throw SteelCError.invalid("q is null") }
        try simulation.writeState(slot, worlds: worlds, count: worldCount, q: q.pointee, qd: qd?.pointee)
    }
}

@_cdecl("steel_sim_branch")
public func steelSimBranch(
    _ sim: OpaquePointer?, _ source: UInt32, _ targets: UnsafePointer<UInt32>?,
    _ count: UInt64
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        try simulation.resident.branch(from: Int(source), to: try simulation.indices(targets, count))
    }
}

@_cdecl("steel_sim_snapshot")
public func steelSimSnapshot(
    _ sim: OpaquePointer?, _ worlds: UnsafePointer<UInt32>?, _ count: UInt64,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = nil
        let selected = worlds == nil ? nil : try simulation.indices(worlds, count)
        out.pointee = box(SteelSnapshot(try simulation.resident.snapshot(worlds: selected)))
    }
}

@_cdecl("steel_sim_restore")
public func steelSimRestore(
    _ sim: OpaquePointer?, _ snapshot: OpaquePointer?, _ worlds: UnsafePointer<UInt32>?,
    _ count: UInt64
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        let held = try unbox(snapshot, SteelSnapshot.self)
        let selected = worlds == nil ? nil : try simulation.indices(worlds, count)
        try simulation.resident.restore(held.snapshot, worlds: selected)
    }
}

@_cdecl("steel_snapshot_world_count")
public func steelSnapshotWorldCount(_ snapshot: OpaquePointer?) -> UInt64 {
    guard let held = try? unbox(snapshot, SteelSnapshot.self) else { return 0 }
    return UInt64(held.snapshot.worlds.count)
}

@_cdecl("steel_snapshot_destroy")
public func steelSnapshotDestroy(_ snapshot: OpaquePointer?) {
    release(snapshot, SteelSnapshot.self)
}

@_cdecl("steel_sim_get_indexed_contact_forces")
public func steelSimGetIndexedContactForces(_ sim: OpaquePointer?, _ keys: UnsafePointer<Int32>?,
                                            _ count: UInt64, _ output: UnsafeMutablePointer<Float>?) -> steel_status {
    steelCall {
        let rows = try unbox(sim, SteelSimulation.self).contactForces()
        guard count > 0 else { return }
        guard let keys, let output, count <= UInt64(Int.max / 6) else { throw SteelCError.invalid("invalid contact force slots") }
        let ids = (0..<Int(count)).map { i in SIMD4(keys[4*i], keys[4*i+1], keys[4*i+2], keys[4*i+3]) }
        for (i, value) in SteelContactForce.indexed(rows, by: ids).enumerated() {
            for k in 0..<3 { output[i * 6 + k] = value.force[k]; output[i * 6 + 3 + k] = 0 }
        }
    }
}

@_cdecl("steel_sim_get_contact_matches")
public func steelSimGetContactMatches(_ sim: OpaquePointer?, _ broken: UInt32, _ out: UnsafeMutablePointer<steel_contact_match>?,
                                      _ capacity: UInt64, _ count: UnsafeMutablePointer<UInt64>?) -> steel_status {
    steelCall {
        guard let count, broken <= 1 else { throw SteelCError.invalid("invalid contact match query") }
        let report = try unbox(sim, SteelSimulation.self).contactMatches()
        let rows = broken == 0 ? report.current : report.broken
        count.pointee = UInt64(rows.count)
        guard let out else { return }
        guard capacity >= rows.count else { throw SteelCError.invalid("contact match output is too small") }
        for (index, row) in rows.enumerated() {
            out[index] = steel_contact_match(world: Int32(row.world), shape_a: Int32(row.shapeA), shape_b: Int32(row.shapeB),
                index: Int32(row.index), previous_index: Int32(row.previousIndex), feature: row.feature)
        }
    }
}

@_cdecl("steel_sim_get_contact_forces")
public func steelSimGetContactForces(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<steel_contact_force>?,
                                     _ capacity: UInt64, _ count: UnsafeMutablePointer<UInt64>?) -> steel_status {
    steelCall {
        guard let count else { throw SteelCError.invalid("contact count is required") }
        let rows = try unbox(sim, SteelSimulation.self).contactForces()
        count.pointee = UInt64(rows.count)
        guard let out else { return }
        guard capacity >= UInt64(rows.count) else { throw SteelCError.invalid("contact-force output is too small") }
        for (i, row) in rows.enumerated() {
            var result = steel_contact_force()
            result.world = Int32(row.world)
            result.body_a = Int32(row.bodyA)
            result.body_b = Int32(row.bodyB)
            result.shape_a = Int32(row.shapeA)
            result.shape_b = Int32(row.shapeB)
            result.feature = row.feature
            result.point = (row.point.x, row.point.y, row.point.z)
            result.normal = (row.normal.x, row.normal.y, row.normal.z)
            let f = row.wrench.force, t = row.wrench.torque
            result.force = (f.x, f.y, f.z)
            result.torque = (t.x, t.y, t.z)
            out[i] = result
        }
    }
}

@_cdecl("steel_sim_get_body_parent_forces")
public func steelSimGetBodyParentForces(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<Float>?, _ count: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out, count == UInt64(simulation.worlds * simulation.linksPerWorld * 6) else {
            throw SteelCError.invalid("body-parent force output requires six floats per body")
        }
        let forces = try simulation.bodyParentForces()
        if forces.isEmpty {
            out.update(repeating: 0, count: Int(count))
            return
        }
        guard forces.count == simulation.worlds * simulation.linksPerWorld else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "incomplete body-parent force capture")
        }
        for (i, row) in forces.enumerated() {
            for k in 0..<3 {
                out[i * 6 + k] = row.force[k]
                out[i * 6 + 3 + k] = row.torque[k]
            }
        }
    }
}

@_cdecl("steel_sim_get_body_awake")
public func steelSimGetBodyAwake(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<UInt8>?, _ count: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out, count == UInt64(simulation.worlds * simulation.linksPerWorld) else {
            throw SteelCError.invalid("body-awake output requires one byte per body per world")
        }
        for (index, awake) in try simulation.bodyAwake().enumerated() { out[index] = awake ? 1 : 0 }
    }
}

@_cdecl("steel_sim_get_world_status")
public func steelSimGetWorldStatus(
    _ sim: OpaquePointer?, _ out: UnsafeMutablePointer<UInt8>?,
    _ count: UInt64
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        guard count == UInt64(simulation.worlds) else {
            throw SteelCError.invalid("status has \(count) entries, expected \(simulation.worlds)")
        }
        for (index, value) in try simulation.worldStatus().enumerated() { out[index] = value }
    }
}

@_cdecl("steel_model_set_free_armature")
public func steelModelSetFreeArmature(_ model: OpaquePointer?, _ link: Int32, _ diagonal: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard let diagonal else { throw SteelCError.invalid("missing free armature diagonal") }
        try unbox(model, SteelModelBuilder.self).setFreeArmature(Array(UnsafeBufferPointer(start: diagonal, count: 6)), link: Int(link))
    }
}

@_cdecl("steel_model_set_shape_contact_dimension")
public func steelModelSetShapeContactDimension(_ model: OpaquePointer?, _ link: Int32, _ slot: Int32, _ dimension: Int32) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).setContactDimension(Int(dimension), link: Int(link), slot: Int(slot)) }
}

@_cdecl("steel_model_set_shape_angular_friction")
public func steelModelSetShapeAngularFriction(_ model: OpaquePointer?, _ link: Int32, _ slot: Int32, _ spin: Float, _ roll: Float) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).setAngularFriction(SIMD2(spin, roll), link: Int(link), slot: Int(slot)) }
}

@_cdecl("steel_model_set_shape_surface_margin")
public func steelModelSetShapeSurfaceMargin(_ handle: OpaquePointer?, _ body: Int32, _ slot: UInt32, _ margin: Float) -> steel_status {
    steelCall { try unbox(handle, SteelModelBuilder.self).setSurfaceMargin(margin, link: Int(body), slot: Int(slot)) }
}

@_cdecl("steel_model_set_shape_gap")
public func steelModelSetShapeGap(_ model: OpaquePointer?, _ link: Int32, _ slot: Int32, _ gap: Float) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).setShapeGap(gap, link: Int(link), slot: Int(slot)) }
}

@_cdecl("steel_model_set_shape_torsion_radius")
public func steelModelSetShapeTorsionRadius(_ model: OpaquePointer?, _ link: Int32, _ slot: Int32, _ radius: Float) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).setTorsionRadius(radius, link: Int(link), slot: Int(slot)) }
}

@_cdecl("steel_model_set_ground_adhesion")
public func steelModelSetGroundAdhesion(_ model: OpaquePointer?, _ force: Float) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard force.isFinite, force >= 0, builder.ground.enabled else {
            throw SteelCError.invalid("ground adhesion requires an enabled ground and a finite nonnegative force")
        }
        try builder.imported?.edit { scene in
            guard let index = scene.shapes.lastIndex(where: { $0.name == "ground" && $0.geometry == .plane }) else {
                throw SteelCError.invalid("ground plane is missing")
            }
            scene.shapes[index].adhesion = Double(force)
        }
        builder.groundAdhesion = force
    }
}

@_cdecl("steel_model_set_ground")
public func steelModelSetGround(
    _ model: OpaquePointer?, _ enabled: Int32, _ friction: Float,
    _ restitution: Float
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard friction.isFinite, friction >= 0 else {
            throw SteelCError.invalid("ground friction must be finite and nonnegative")
        }
        guard restitution.isFinite, restitution >= 0, restitution <= 1 else {
            throw SteelCError.invalid("ground restitution must be in [0, 1]")
        }
        builder.ground = (enabled != 0, friction, restitution)
        builder.groundAdhesion = 0
        // A loaded model's ground is a plane shape of its description (named "ground").
        try builder.imported?.edit { d in
            while let g = d.shapes.lastIndex(where: { $0.name == "ground" && $0.geometry == .plane }) {
                d.removeShape(at: g)
            }
            if enabled != 0 {
                var ground = SceneDescription.Shape.ground(friction: Double(friction))
                ground.material.restitution = Double(restitution)
                d.shapes.append(ground)
            }
        }
    }
}

@_cdecl("steel_shader_directory")
public func steelShaderDirectoryC(_ out: UnsafeMutablePointer<UnsafePointer<CChar>?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = try steelShaderDirectory()
    }
}

@_cdecl("steel_sim_step_async")
public func steelSimStepAsync(_ sim: OpaquePointer?, _ substeps: UInt32) -> steel_status {
    steelCall { try unbox(sim, SteelSimulation.self).step(Int(substeps), wait: false) }
}

@_cdecl("steel_sim_set_world_gravity")
public func steelSimSetWorldGravity(
    _ sim: OpaquePointer?, _ values: UnsafePointer<Float>?, _ count: UInt32
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let values, count == 1 || Int(count) == simulation.worlds else {
            throw SteelCError.invalid("gravity needs one xyz vector or one per world")
        }
        let vectors = (0..<Int(count)).map { world in
            SIMD3(values[3 * world], values[3 * world + 1], values[3 * world + 2])
        }
        try simulation.setWorldGravity(vectors)
    }
}

@_cdecl("steel_sim_update_shape_geometry")
public func steelSimUpdateShapeGeometry(_ handle: OpaquePointer?, _ world: Int32, _ body: Int32, _ slot: UInt32,
    _ pose: UnsafePointer<steel_transform>?, _ sourceBody: Int32, _ sourceSlot: UInt32) -> steel_status {
    steelSimUpdateShapeGeometryProperties(handle, world, body, slot, pose, sourceBody, sourceSlot, nil, nil)
}

@_cdecl("steel_sim_update_shape_geometry_properties")
public func steelSimUpdateShapeGeometryProperties(_ handle: OpaquePointer?, _ world: Int32, _ body: Int32, _ slot: UInt32,
    _ pose: UnsafePointer<steel_transform>?, _ sourceBody: Int32, _ sourceSlot: UInt32,
    _ gap: UnsafePointer<Float>?, _ margin: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1, sourceBody >= -2, sourceBody != -2 || pose != nil || gap != nil || margin != nil,
              [gap?.pointee, margin?.pointee].compactMap({ $0 }).allSatisfy({ $0.isFinite && abs($0) <= .greatestFiniteMagnitude / 4 }) else {
            throw SteelCError.invalid("invalid world, geometry, gap or surface margin")
        }
        try unbox(handle, SteelSimulation.self).updateShapeGeometry(body: Int(body), slot: Int(slot),
            pose: pose.map { transform($0.pointee) }, source: sourceBody == -2 ? nil : Int(sourceBody),
            sourceSlot: Int(sourceSlot), world: world < 0 ? nil : Int(world), gap: gap?.pointee, margin: margin?.pointee)
    }
}

@_cdecl("steel_sim_update_shape_material")
public func steelSimUpdateShapeMaterial(_ sim: OpaquePointer?, _ world: Int32, _ body: Int32, _ slot: UInt32,
                                        _ friction: UnsafePointer<Float>?, _ restitution: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1, friction.map({ $0.pointee.isFinite && $0.pointee >= 0 }) ?? true,
              restitution.map({ $0.pointee.isFinite && (0...1).contains($0.pointee) }) ?? true else {
            throw SteelCError.invalid("invalid world, friction or restitution")
        }
        try unbox(sim, SteelSimulation.self).updateShapeMaterial(body: Int(body), slot: Int(slot),
            world: world >= 0 ? Int(world) : nil,
            update: SteelShapeMaterialUpdate(friction: friction?.pointee, restitution: restitution?.pointee))
    }
}

@_cdecl("steel_sim_update_shape_properties")
public func steelSimUpdateShapeProperties(_ sim: OpaquePointer?, _ world: Int32, _ body: Int32, _ slot: UInt32,
                                          _ values: UnsafePointer<steel_shape_material_update>?) -> steel_status {
    steelSimUpdateShapePropertiesV2(sim, world, body, slot, values, nil)
}

@_cdecl("steel_sim_update_shape_properties_v2")
public func steelSimUpdateShapePropertiesV2(_ sim: OpaquePointer?, _ world: Int32, _ body: Int32, _ slot: UInt32,
                                            _ values: UnsafePointer<steel_shape_material_update>?,
                                            _ patchRadius: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1, let p = values?.pointee else { throw SteelCError.invalid("invalid world or missing shape material") }
        let update = SteelShapeMaterialUpdate(friction: p.friction?.pointee, restitution: p.restitution?.pointee,
            adhesion: p.adhesion?.pointee, torsionalFriction: p.torsional_friction?.pointee,
            rollingFriction: p.rolling_friction?.pointee, contactDimension: p.contact_dimension.map { Int($0.pointee) },
            minTorsionalPatchRadius: patchRadius?.pointee)
        do { try update.validate() }
        catch { throw SteelCError.invalid(String(describing: error)) }
        try unbox(sim, SteelSimulation.self).updateShapeMaterial(body: Int(body), slot: Int(slot),
            world: world >= 0 ? Int(world) : nil, update: update)
    }
}

@_cdecl("steel_sim_set_body_kinematic")
public func steelSimSetBodyKinematic(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32, _ enabled: UInt32) -> steel_status {
    steelCall {
        guard world >= -1, enabled <= 1 else { throw SteelCError.invalid("invalid kinematic flag or world") }
        try unbox(sim, SteelSimulation.self).setBodyPrescribed(Int(link), prescribed: enabled != 0, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_update_body_motion")
public func steelSimUpdateBodyMotion(_ sim: OpaquePointer?, _ world: Int32, _ body: UInt32,
    _ linearDamping: UnsafePointer<Float>?, _ angularDamping: UnsafePointer<Float>?,
    _ maxLinearSpeed: UnsafePointer<Float>?, _ maxAngularSpeed: UnsafePointer<Float>?,
    _ maxDepenetrationSpeed: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1 else { throw SteelCError.invalid("invalid world for body motion properties") }
        let update = SteelBodyMotionUpdate(linearDamping: linearDamping?.pointee, angularDamping: angularDamping?.pointee,
            maxLinearSpeed: maxLinearSpeed?.pointee, maxAngularSpeed: maxAngularSpeed?.pointee,
            maxDepenetrationSpeed: maxDepenetrationSpeed?.pointee)
        do { try update.validate() } catch { throw SteelCError.invalid(String(describing: error)) }
        try unbox(sim, SteelSimulation.self).updateBodyMotion(Int(body), update, world: world < 0 ? nil : Int(world))
    }
}

@_cdecl("steel_sim_set_body_gravity")
public func steelSimSetBodyGravity(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32, _ enabled: UInt32) -> steel_status {
    steelCall {
        guard world >= -1, enabled <= 1 else { throw SteelCError.invalid("invalid body gravity flag or world") }
        try unbox(sim, SteelSimulation.self).setBodyGravity(Int(link), enabled: enabled != 0, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_update_link_frames")
public func steelSimUpdateLinkFrames(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32,
    _ parent: UnsafePointer<steel_transform>?, _ child: UnsafePointer<steel_transform>?,
    _ com: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1 else { throw SteelCError.invalid("invalid world") }
        let update = SteelLinkFrameUpdate(parent: parent.map { transform($0.pointee) },
            child: child.map { transform($0.pointee) }, com: com.map { SIMD3($0[0], $0[1], $0[2]) })
        try unbox(sim, SteelSimulation.self).updateLinkFrames(Int(link), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_joint_limits")
public func steelSimSetJointLimits(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
    _ lower: UnsafePointer<Float>?, _ upper: UnsafePointer<Float>?, _ velocity: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1 else { throw SteelCError.invalid("invalid world") }
        let update = SteelJointDOFUpdate(lower: lower?.pointee, upper: upper?.pointee, velocityLimit: velocity?.pointee)
        try unbox(sim, SteelSimulation.self).updateJointDOF(Int(dof), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_joint_axis")
public func steelSimSetJointAxis(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
                                 _ xyz: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard let xyz, world >= -1 else { throw SteelCError.invalid("invalid joint axis or world") }
        let axis = SIMD3(xyz[0], xyz[1], xyz[2])
        guard axis.x.isFinite, axis.y.isFinite, axis.z.isFinite, axis != .zero else {
            throw SteelCError.invalid("a joint axis must be finite and nonzero")
        }
        try unbox(sim, SteelSimulation.self).updateJointDOF(Int(dof), SteelJointDOFUpdate(axis: axis),
                                                            world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_joint_limits_and_effort")
public func steelSimSetJointLimitsAndEffort(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
    _ lower: UnsafePointer<Float>?, _ upper: UnsafePointer<Float>?, _ velocity: UnsafePointer<Float>?,
    _ effort: Float) -> steel_status {
    steelCall {
        guard world >= -1, !effort.isNaN else { throw SteelCError.invalid("invalid world or NaN effort limit") }
        let update = SteelJointDOFUpdate(lower: lower?.pointee, upper: upper?.pointee,
                                         velocityLimit: velocity?.pointee, effortLimit: effort)
        try unbox(sim, SteelSimulation.self).updateJointDOF(Int(dof), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_joint_friction")
public func steelSimSetJointFriction(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
                                    _ friction: UnsafePointer<Float>?, _ load: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1, friction != nil || load != nil,
              [friction, load].compactMap({ $0?.pointee }).allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw SteelCError.invalid("supply a nonnegative, finite joint friction coefficient and a valid world")
        }
        let update = SteelJointDOFUpdate(friction: friction?.pointee, frictionLoadCoefficient: load?.pointee)
        try unbox(sim, SteelSimulation.self).updateJointDOF(Int(dof), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_update_joint_dof")
public func steelSimUpdateJointDOF(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
    _ armature: UnsafePointer<Float>?, _ stiffness: UnsafePointer<Float>?, _ damping: UnsafePointer<Float>?,
    _ passiveStiffness: UnsafePointer<Float>?, _ passiveDamping: UnsafePointer<Float>?,
    _ reference: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        let values = [armature, stiffness, damping, passiveStiffness, passiveDamping].compactMap { $0?.pointee }
        guard world >= -1, values.allSatisfy({ $0.isFinite && $0 >= 0 }), reference?.pointee.isFinite != false else {
            throw SteelCError.invalid("invalid world or nonfinite/negative joint coefficient")
        }
        let update = SteelJointDOFUpdate(armature: armature?.pointee, stiffness: stiffness?.pointee,
            damping: damping?.pointee, passiveStiffness: passiveStiffness?.pointee,
            passiveDamping: passiveDamping?.pointee, springReference: reference?.pointee)
        try unbox(sim, SteelSimulation.self).updateJointDOF(Int(dof), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_body_inertia")
public func steelSimSetBodyInertia(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32, _ mass: Float,
                                   _ inertia: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard let inertia, world >= -1 else { throw SteelCError.invalid("invalid inertia or world") }
        let moments = SIMD3(inertia[0], inertia[1], inertia[2])
        guard mass.isFinite, mass > 0, moments.x.isFinite, moments.y.isFinite, moments.z.isFinite, moments.min() > 0 else {
            throw SteelCError.invalid("mass and principal moments must be positive and finite")
        }
        try unbox(sim, SteelSimulation.self).setBodyInertia(
            Int(link), mass: mass, inertia: moments, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_body_inertia_tensor")
public func steelSimSetBodyInertiaTensor(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32, _ mass: Float,
                                         _ values: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard let values, world >= -1 else { throw SteelCError.invalid("invalid inertia or world") }
        let tensor = simd_float3x3(rows: (0..<3).map { r in SIMD3(values[3*r], values[3*r+1], values[3*r+2]) })
        try unbox(sim, SteelSimulation.self).setBodyInertia(Int(link), mass: mass, tensor: tensor,
                                                           world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_set_gravity_at_world")
public func steelSimSetGravityAtWorld(
    _ sim: OpaquePointer?, _ world: UInt32, _ xyz: UnsafePointer<Float>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let xyz else { throw SteelCError.invalid("gravity is null") }
        try simulation.setWorldGravity([SIMD3(xyz[0], xyz[1], xyz[2])], world: Int(world))
    }
}

@_cdecl("steel_sim_synchronize")
public func steelSimSynchronize(_ sim: OpaquePointer?) -> steel_status {
    steelCall { try unbox(sim, SteelSimulation.self).synchronize() }
}

// MARK: - Shapes, names, layout, loading

@_cdecl("steel_model_add_shape")
public func steelModelAddShape(
    _ model: OpaquePointer?, _ link: Int32, _ desc: UnsafePointer<steel_shape_desc>?,
    _ outShape: UnsafeMutablePointer<Int32>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc else { throw SteelCError.invalid("desc is null") }
        let index = try builder.addShape(link: Int(link), desc.pointee)
        outShape?.pointee = index
    }
}

/// Adds shared static terrain. Heights are metres in row-major (Y, X) order.
@_cdecl("steel_model_add_heightfield")
public func steelModelAddHeightfield(
    _ model: OpaquePointer?, _ rows: UInt32, _ columns: UInt32, _ hx: Float, _ hy: Float,
    _ heights: UnsafePointer<Float>?, _ count: UInt64, _ pose: UnsafePointer<steel_transform>?,
    _ friction: Float, _ restitution: Float, _ gap: Float
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard rows >= 2, columns >= 2, count == UInt64(rows) * UInt64(columns), count <= UInt32.max,
              let heights, let pose, friction.isFinite, friction >= 0, (0...1).contains(restitution),
              gap.isFinite, gap == -1 || gap >= 0 else { throw SteelCError.invalid("invalid heightfield dimensions, material or gap") }
        let q = pose.pointee.rotation, p = pose.pointee.position
        let rotation = [q.0, q.1, q.2, q.3]
        guard [p.0, p.1, p.2].allSatisfy(\.isFinite), rotation.allSatisfy(\.isFinite),
              rotation.reduce(0, { $0 + $1 * $1 }) > 1e-12 else { throw SteelCError.invalid("invalid heightfield pose") }
        let field: SceneHeightfield
        do {
            field = try SceneHeightfield(rows: Int(rows), columns: Int(columns), halfExtents: SIMD2(hx, hy),
                                        heights: Array(UnsafeBufferPointer(start: heights, count: Int(count))))
        } catch { throw SteelCError.invalid("invalid heightfield: \(error)") }
        let frame = SteelImportedModel.pose(pose.pointee)
        if let imported = builder.imported {
            try imported.edit { scene in
                var shape = SceneDescription.Shape(body: nil, pose: frame, geometry: .heightfield(field),
                                                   material: .init(friction: Double(friction), restitution: Double(restitution)))
                if gap >= 0 { shape.gap = Double(gap) }
                scene.shapes.append(shape)
            }
        } else {
            builder.heightfields.append((field, frame, friction, restitution, gap >= 0 ? gap : nil))
        }
    }
}

@_cdecl("steel_sim_update_step_settings")
public func steelSimUpdateStepSettings(_ sim: OpaquePointer?, _ input: UnsafePointer<steel_step_settings>?) -> steel_status {
    steelCall {
        guard let p = input?.pointee else { throw SteelCError.invalid("missing step settings") }
        var update = SteelRuntimeSettings()
        update.baumgarte = p.baumgarte?.pointee
        update.relaxation = p.relaxation?.pointee
        update.warmStartDecay = p.warmstart_decay?.pointee
        update.restitutionSpeed = p.restitution_speed?.pointee
        update.speculativeScale = p.speculative_scale?.pointee
        update.contactGap = p.contact_gap?.pointee
        update.frictionGap = p.friction_gap?.pointee
        if let active = p.active_velocity_drives?.pointee {
            guard active == 0 || active == 1 else { throw SteelCError.invalid("invalid velocity drive mode") }
            update.activeVelocityDrives = active == 1
        }
        do { try unbox(sim, SteelSimulation.self).updateStepSettings(update) }
        catch let error as SteelConfigurationError { throw SteelCError.invalid("\(error)") }
    }
}

@_cdecl("steel_model_filter_shape_pair")
public func steelModelFilterShapePair(_ model: OpaquePointer?, _ a: Int32, _ b: Int32) -> steel_status {
    steelCall { try unbox(model, SteelModelBuilder.self).filterShapePair(Int(a), Int(b)) }
}

@_cdecl("steel_model_link_count")
public func steelModelLinkCount(_ model: OpaquePointer?) -> UInt32 {
    guard let builder = try? unbox(model, SteelModelBuilder.self) else { return 0 }
    return UInt32(builder.linkCount)
}

@_cdecl("steel_model_shape_count")
public func steelModelShapeCount(_ model: OpaquePointer?) -> UInt32 {
    guard let builder = try? unbox(model, SteelModelBuilder.self) else { return 0 }
    return UInt32(builder.shapeLinks.count)
}

@_cdecl("steel_model_get_link_info")
public func steelModelGetLinkInfo(
    _ model: OpaquePointer?, _ link: UInt32,
    _ out: UnsafeMutablePointer<steel_link_info>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = try builder.linkInfo(Int(link))
    }
}

@_cdecl("steel_sim_get_link_info")
public func steelSimGetLinkInfo(
    _ sim: OpaquePointer?, _ link: UInt32,
    _ out: UnsafeMutablePointer<steel_link_info>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = try simulation.linkInfo(Int(link))
    }
}

/// A robot or scene file through SteelAssets' importers (by extension) into a SceneDescription;
/// sims compile it with SceneCompiler (Documentation/Assets.md).
@_cdecl("steel_model_load")
public func steelModelLoad(
    _ path: UnsafePointer<CChar>?, _ options: UnsafePointer<steel_load_options>?,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    loadModel(path, options: options, sourceWorld: nil, out: out)
}

@_cdecl("steel_model_load_world")
public func steelModelLoadWorld(
    _ path: UnsafePointer<CChar>?, _ options: UnsafePointer<steel_load_options>?, _ world: UInt32,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    loadModel(path, options: options, sourceWorld: Int(world), out: out)
}

private func loadModel(
    _ path: UnsafePointer<CChar>?, options: UnsafePointer<steel_load_options>?, sourceWorld: Int?,
    out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let path, let out else { throw SteelCError.invalid("path or out is null") }
        out.pointee = nil
        var fixedBase = false, scale: Float = 1, lenient = false
        if let options {
            // Version 3 callers pass the struct without `lenient`.
            let size = Int(options.pointee.struct_size)
            let full = MemoryLayout<steel_load_options>.size
            let v3 = MemoryLayout<steel_load_options>.offset(of: \steel_load_options.lenient) ?? full
            guard size == full || size == v3 else {
                throw SteelCError.invalid("steel_load_options.struct_size is \(size), expected \(full)")
            }
            fixedBase = options.pointee.fixed_base != 0
            scale = options.pointee.scale
            lenient = size == full && options.pointee.lenient != 0
        }
        let model = try SteelImportedModel.load(
            path: String(cString: path), fixedBase: fixedBase, scale: scale,
            lenient: lenient, sourceWorld: sourceWorld)
        out.pointee = box(SteelModelBuilder(imported: model))
    }
}

@_cdecl("steel_model_prefers_colored")
public func steelModelPrefersColored(_ model: OpaquePointer?) -> UInt32 {
    (try? unbox(model, SteelModelBuilder.self).imported?.prefersColored) == true ? 1 : 0
}

@_cdecl("steel_model_get_import_report")
public func steelModelGetImportReport(
    _ model: OpaquePointer?, _ out: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = builder.imported.map { UnsafePointer($0.report) } ?? steelLastErrorElementEmpty()
    }
}
