// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// @_cdecl entry points declared in CSteel/include/steel.h. Handles are retained
// Swift objects passed as opaque pointers; no Swift type crosses the boundary.
import CSteel
import Scene
import Solver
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
    autoreleasepool { Unmanaged<T>.fromOpaque(UnsafeRawPointer(handle)).release() }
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
        try builder.imported?.edit {
            $0.gravity = SIMD3<Double>(g)
            $0.worldGravities = []
        }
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
    steelSimCreateWithClosureWarmStart(model, desc, -1, out)
}

@_cdecl("steel_sim_create_with_closure_warmstart")
public func steelSimCreateWithClosureWarmStart(
    _ model: OpaquePointer?, _ desc: UnsafePointer<steel_sim_desc>?,
    _ closureWarmStart: Int32, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        let builder = try unbox(model, SteelModelBuilder.self)
        guard let desc, let out else { throw SteelCError.invalid("desc or out is null") }
        out.pointee = nil
        out.pointee = box(try SteelSimulation(builder: builder, desc: desc.pointee, closureWarmStart: closureWarmStart))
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
        info.shapes_per_world = simulation.isHomogeneous ? UInt32(simulation.shapeLinks.count) : 0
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
        if let cpu = simulation.cpu {
            out.pointee = fillRawSteelBuffer(try cpu.rawView(Int(id)))
            return
        }
        out.pointee = fillSteelBuffer(try simulation.view(Int(id)))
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

@_cdecl("steel_sim_step_encoded")
public func steelSimStepEncoded(
    _ sim: OpaquePointer?, _ substeps: UInt32, _ interval: UInt32, _ before: steel_metal_step_encoder?,
    _ after: steel_metal_step_encoder?, _ context: UnsafeMutableRawPointer?
) -> steel_status {
    steelCall {
        guard interval > 0, substeps > 0, substeps % interval == 0 else {
            throw SteelCError.invalid("substeps must be a positive multiple of the observation interval")
        }
        func encoder(_ callback: steel_metal_step_encoder?) -> ((MTLCommandBuffer, Int) throws -> Void)? {
            guard let callback else { return nil }
            return { command, index in
                let pointer = Unmanaged.passUnretained(command as AnyObject).toOpaque()
                guard callback(context, pointer, UInt32(index)) == 0 else {
                    throw SteelCError.invalid("Metal encoder failed at substep \(index)")
                }
            }
        }
        try unbox(sim, SteelSimulation.self).step(
            Int(substeps), observationInterval: Int(interval),
            encodeControl: encoder(before), encodeObservation: encoder(after))
    }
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
            ?? Array(repeating: 0, count: simulation.totalDofs)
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
        try simulation.branch(from: Int(source), to: try simulation.indices(targets, count))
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
        out.pointee = box(try simulation.snapshot(worlds: selected))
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
        try simulation.restore(held, worlds: selected)
    }
}

@_cdecl("steel_snapshot_world_count")
public func steelSnapshotWorldCount(_ snapshot: OpaquePointer?) -> UInt64 {
    guard let held = try? unbox(snapshot, SteelSnapshot.self) else { return 0 }
    return UInt64(held.worldCount)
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

@_cdecl("steel_sim_get_body_awake")
public func steelSimGetBodyAwake(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<UInt8>?, _ count: UInt64) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        let expected = simulation.totalBodies
        guard let out, count == UInt64(expected) else {
            throw SteelCError.invalid("body-awake output requires \(expected) bytes (one per body), got \(count)")
        }
        let flags = try simulation.bodyAwake()
        guard flags.count == expected else {
            throw SteelCError.invalid("body-awake count \(flags.count) did not match expected \(expected)")
        }
        for (index, awake) in flags.enumerated() { out[index] = awake ? 1 : 0 }
    }
}

@_cdecl("steel_sim_set_articulation_activity")
public func steelSimSetArticulationActivity(
    _ sim: OpaquePointer?, _ active: UnsafePointer<UInt8>?, _ count: UInt64
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let active else { throw SteelCError.invalid("active mask is null") }
        let flags = (0..<Int(count)).map { active[$0] != 0 }
        try simulation.setArticulationActivity(flags)
    }
}

@_cdecl("steel_sim_set_body_active")
public func steelSimSetBodyActive(
    _ sim: OpaquePointer?, _ body: UInt32, _ active: UInt8
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        try simulation.setBodyActive(Int(body), active: active != 0)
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

@_cdecl("steel_sim_memory_usage")
public func steelSimMemoryUsage(
    _ sim: OpaquePointer?, _ out: UnsafeMutablePointer<steel_memory_usage>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        out.pointee = simulation.memoryUsage()
    }
}

@_cdecl("steel_model_set_free_armature")
public func steelModelSetFreeArmature(_ model: OpaquePointer?, _ link: Int32, _ diagonal: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard let diagonal else { throw SteelCError.invalid("missing free armature diagonal") }
        try unbox(model, SteelModelBuilder.self).setFreeArmature(Array(UnsafeBufferPointer(start: diagonal, count: 6)), link: Int(link))
    }
}

@_cdecl("steel_model_set_ground")
public func steelModelSetGround(_ model: OpaquePointer?, _ desc: UnsafePointer<steel_ground_desc>?) -> steel_status {
    steelCall {
        guard let desc else { throw SteelCError.invalid("ground descriptor is null") }
        try unbox(model, SteelModelBuilder.self).setGround(desc.pointee)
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
            friction: friction?.pointee, restitution: restitution?.pointee)
    }
}

@_cdecl("steel_sim_update_link_frames")
public func steelSimUpdateLinkFrames(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32,
    _ parent: UnsafePointer<steel_transform>?, _ child: UnsafePointer<steel_transform>?) -> steel_status {
    steelCall {
        guard world >= -1 else { throw SteelCError.invalid("invalid world") }
        let update = SteelLinkFrameUpdate(parent: parent.map { transform($0.pointee) }, child: child.map { transform($0.pointee) })
        try unbox(sim, SteelSimulation.self).updateLinkFrames(Int(link), update, world: world >= 0 ? Int(world) : nil)
    }
}

@_cdecl("steel_sim_update_joint_dof")
public func steelSimUpdateJointDOF(_ sim: OpaquePointer?, _ world: Int32, _ dof: UInt32,
    _ armature: UnsafePointer<Float>?, _ stiffness: UnsafePointer<Float>?, _ damping: UnsafePointer<Float>?,
    _ effort: UnsafePointer<Float>?, _ friction: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        let values = [armature, stiffness, damping, friction].compactMap { $0?.pointee }
        guard world >= -1, values.allSatisfy({ $0.isFinite && $0 >= 0 }), effort?.pointee.isNaN != true else {
            throw SteelCError.invalid("invalid world, nonfinite or negative joint coefficient, or NaN effort")
        }
        let update = SteelJointDOFUpdate(armature: armature?.pointee, stiffness: stiffness?.pointee,
            damping: damping?.pointee, effortLimit: effort?.pointee, friction: friction?.pointee)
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

@_cdecl("steel_sim_set_body_mass_properties")
public func steelSimSetBodyMassProperties(_ sim: OpaquePointer?, _ world: Int32, _ link: UInt32,
                                          _ mass: UnsafePointer<Float>?, _ com: UnsafePointer<Float>?,
                                          _ inertia: UnsafePointer<Float>?) -> steel_status {
    steelCall {
        guard world >= -1 else { throw SteelCError.invalid("invalid world") }
        let tensor = inertia.map { m in
            simd_float3x3(rows: [SIMD3(m[0], m[1], m[2]), SIMD3(m[3], m[4], m[5]), SIMD3(m[6], m[7], m[8])])
        }
        let update = SteelMassPropertiesUpdate(mass: mass?.pointee, com: com.map { SIMD3($0[0], $0[1], $0[2]) },
                                               inertia: tensor)
        do { try update.validate() } catch let error as SteelConfigurationError {
            throw SteelCError.invalid(error.description)
        }
        try unbox(sim, SteelSimulation.self).setBodyMassProperties(
            Int(link), update, world: world >= 0 ? Int(world) : nil)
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

@_cdecl("steel_sim_set_iterations")
public func steelSimSetIterations(_ sim: OpaquePointer?, _ iterations: UInt32) -> steel_status {
    steelCall {
        do { try unbox(sim, SteelSimulation.self).setIterations(Int(iterations)) }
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

@_cdecl("steel_sim_set_contact_refresh_substeps")
public func steelSimSetContactRefreshSubsteps(_ sim: OpaquePointer?, _ substeps: UInt32) -> steel_status {
    steelCall {
        try unbox(sim, SteelSimulation.self).setContactRefreshSubsteps(Int(substeps))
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
            let size = Int(options.pointee.struct_size)
            let full = MemoryLayout<steel_load_options>.size
            guard size == full else {
                throw SteelCError.invalid("steel_load_options.struct_size is \(size), expected \(full)")
            }
            fixedBase = options.pointee.fixed_base != 0
            scale = options.pointee.scale
            lenient = options.pointee.lenient != 0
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

// MARK: - Heterogeneous Batching

private func fillRawSteelBuffer(
    _ view: (data: UnsafeMutableRawPointer, mtlBuffer: MTLBuffer?, offset: Int, shape: [Int], writable: Bool)
) -> steel_buffer {
    let count = view.shape.reduce(1, *)
    var buffer = steel_buffer()
    buffer.data = view.data
    buffer.byte_length = UInt64(count * 4)
    buffer.mtl_buffer = view.mtlBuffer.map { Unmanaged.passUnretained($0 as AnyObject).toOpaque() }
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
    return buffer
}

private func fillSteelBuffer(
    _ view: (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool)
) -> steel_buffer {
    fillRawSteelBuffer((
        data: view.buffer.contents().advanced(by: view.offset),
        mtlBuffer: view.buffer,
        offset: view.offset,
        shape: view.shape,
        writable: view.writable
    ))
}

@_cdecl("steel_sim_create_heterogeneous")
public func steelSimCreateHeterogeneous(
    _ models: UnsafePointer<OpaquePointer?>?,
    _ counts: UnsafePointer<UInt32>?,
    _ numModels: UInt32,
    _ desc: UnsafePointer<steel_sim_desc>?,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let models, numModels >= 1, let desc, let out else {
            throw SteelCError.invalid("models, desc, and out must be non-null with num_models >= 1")
        }
        out.pointee = nil
        var builders: [SteelModelBuilder] = []
        builders.reserveCapacity(Int(numModels))
        var resolvedCounts: [Int] = []
        resolvedCounts.reserveCapacity(Int(numModels))
        for i in 0..<Int(numModels) {
            builders.append(try unbox(models[i], SteelModelBuilder.self))
            let c = counts.map { Int($0[i]) } ?? 1
            guard c >= 1 else { throw SteelCError.invalid("counts[\(i)] must be >= 1") }
            resolvedCounts.append(c)
        }
        out.pointee = box(try SteelSimulation(
            heterogeneousBuilders: builders, counts: resolvedCounts, desc: desc.pointee))
    }
}

@_cdecl("steel_sim_is_homogeneous")
public func steelSimIsHomogeneous(_ sim: OpaquePointer?) -> UInt32 {
    guard let simulation = try? unbox(sim, SteelSimulation.self) else { return 0 }
    return simulation.isHomogeneous ? 1 : 0
}

@_cdecl("steel_sim_world_offsets")
public func steelSimWorldOffsets(
    _ sim: OpaquePointer?,
    _ coordStart: UnsafeMutablePointer<UInt32>?,
    _ dofStart: UnsafeMutablePointer<UInt32>?,
    _ bodyStart: UnsafeMutablePointer<UInt32>?,
    _ count: UInt32
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        let expected = simulation.worlds + 1
        guard Int(count) == expected else {
            throw SteelCError.invalid("count is \(count), expected worlds + 1 (\(expected))")
        }
        let offsets = simulation.worldOffsets()
        if let coordStart {
            offsets.coords.withUnsafeBufferPointer { coordStart.update(from: $0.baseAddress!, count: expected) }
        }
        if let dofStart {
            offsets.dofs.withUnsafeBufferPointer { dofStart.update(from: $0.baseAddress!, count: expected) }
        }
        if let bodyStart {
            offsets.bodies.withUnsafeBufferPointer { bodyStart.update(from: $0.baseAddress!, count: expected) }
        }
    }
}

@_cdecl("steel_sim_bucket_count")
public func steelSimBucketCount(_ sim: OpaquePointer?) -> UInt32 {
    guard let simulation = try? unbox(sim, SteelSimulation.self) else { return 0 }
    return UInt32(simulation.bucketCount)
}

@_cdecl("steel_sim_bucket_info")
public func steelSimBucketInfo(
    _ sim: OpaquePointer?,
    _ bucketIdx: UInt32,
    _ out: UnsafeMutablePointer<steel_bucket_info>?,
    _ worldIds: UnsafeMutablePointer<UInt32>?,
    _ worldIdsCapacity: UInt32
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        let result = try simulation.bucketInfo(Int(bucketIdx))
        out.pointee = result.info
        if let worldIds {
            guard Int(worldIdsCapacity) >= result.worldIds.count else {
                throw SteelCError.invalid("world_ids_capacity (\(worldIdsCapacity)) < bucket world_count (\(result.worldIds.count))")
            }
            if !result.worldIds.isEmpty {
                result.worldIds.withUnsafeBufferPointer {
                    worldIds.update(from: $0.baseAddress!, count: result.worldIds.count)
                }
            }
        }
    }
}

@_cdecl("steel_sim_bucket_buffer")
public func steelSimBucketBuffer(
    _ sim: OpaquePointer?,
    _ bucketIdx: UInt32,
    _ id: steel_buffer_id,
    _ out: UnsafeMutablePointer<steel_buffer>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let out else { throw SteelCError.invalid("out is null") }
        if let cpu = simulation.cpu {
            guard bucketIdx == 0 else {
                throw SteelCError.invalid("bucket index \(bucketIdx) out of range 0..<1")
            }
            out.pointee = fillRawSteelBuffer(try cpu.rawView(Int(id)))
            return
        }
        let view = try simulation.bucketView(Int(bucketIdx), id: Int(id))
        out.pointee = fillSteelBuffer(view)
    }
}

@_cdecl("steel_sim_set_bucket_inputs")
public func steelSimSetBucketInputs(_ sim: OpaquePointer?, _ enabled: UInt8) -> steel_status {
    steelCall {
        try unbox(sim, SteelSimulation.self).setBucketInputs(enabled != 0)
    }
}

// MARK: - Compilation & Backend Queries

@_cdecl("steel_sim_compile")
public func steelSimCompile(
    _ sim: OpaquePointer?,
    _ options: UnsafePointer<steel_compile_options>?,
    _ outReport: UnsafeMutablePointer<steel_compile_report>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        var resolved = steel_compile_options()
        if let options {
            resolved = options.pointee
        } else {
            steel_compile_options_init(&resolved)
        }
        let report = try simulation.compile(options: resolved)
        outReport?.pointee = report
    }
}

@_cdecl("steel_sim_clear_compiled")
public func steelSimClearCompiled(_ sim: OpaquePointer?) -> steel_status {
    steelCall {
        try unbox(sim, SteelSimulation.self).clearCompiled()
    }
}

@_cdecl("steel_sim_get_backend")
public func steelSimGetBackend(
    _ sim: OpaquePointer?,
    _ outBackend: UnsafeMutablePointer<steel_backend>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let outBackend else { throw SteelCError.invalid("out_backend is null") }
        outBackend.pointee = simulation.activeBackend
    }
}

@_cdecl("steel_sim_last_step_used_compiled")
public func steelSimLastStepUsedCompiled(
    _ sim: OpaquePointer?,
    _ outUsed: UnsafeMutablePointer<Int32>?
) -> steel_status {
    steelCall {
        let simulation = try unbox(sim, SteelSimulation.self)
        guard let outUsed else { throw SteelCError.invalid("out_used is null") }
        outUsed.pointee = simulation.lastStepUsedCompiled ? 1 : 0
    }
}
