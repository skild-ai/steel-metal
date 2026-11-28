import CSteel
import Metal
import simd
import SteelMetal

/// The array-based ABI stages host arrays in reusable shared Metal buffers.
private final class ProxyHandle {
    let sim: SteelSimulation
    let tape: SteelBackwardProxy
    let queue: MTLCommandQueue
    let seeds, impulseSeeds, result: MTLBuffer

    init(
        sim: SteelSimulation, probes: [SteelFootProbe], terrain: SteelProxyTerrain,
        band: Float, friction: Float
    ) throws {
        self.sim = sim
        tape = try SteelBackwardProxy(
            resident: sim.resident, probes: probes, terrain: terrain, band: band, friction: friction)
        guard let q = sim.device.makeCommandQueue(),
            let s = sim.device.makeBuffer(length: tape.dofCount * 8, options: .storageModeShared),
            let p = sim.device.makeBuffer(length: max(4, tape.siteCount * 4), options: .storageModeShared),
            let r = sim.device.makeBuffer(length: tape.dofCount * 20, options: .storageModeShared)
        else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        queue = q
        seeds = s
        impulseSeeds = p
        result = r
    }
}

@_cdecl("steel_proxy_create")
public func steelProxyCreate(
    _ sim: OpaquePointer?, _ links: UnsafePointer<Int32>?, _ points: UnsafePointer<Float>?,
    _ count: UInt32, _ box: Int32, _ terrain: UnsafePointer<Float>?, _ band: Float, _ friction: Float,
    _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let out, let terrain, box == 0 || box == 1 else { throw SteelCError.invalid("invalid proxy descriptor") }
        out.pointee = nil
        let simulation = try unbox(sim, SteelSimulation.self)
        var sites: [SteelFootProbe] = []
        if count > 0 {
            guard let links, let points else { throw SteelCError.invalid("missing probe data") }
            for i in 0..<Int(count) {
                let p = points + 4 * i
                let link = Int(links[i])
                let principal = try simulation.linkPrincipalRotation(link)
                sites.append(
                    SteelFootProbe(link: link, point: principal.inverse.act(SIMD3(p[0], p[1], p[2])), radius: p[3]))
            }
        }
        let geometry: SteelProxyTerrain =
            box == 0
            ? .plane(height: terrain[2])
            : .box(
                center: SIMD3(terrain[0], terrain[1], terrain[2]),
                halfExtents: SIMD3(terrain[3], terrain[4], terrain[5]))
        let proxy = try ProxyHandle(sim: simulation, probes: sites, terrain: geometry, band: band, friction: friction)
        out.pointee = OpaquePointer(Unmanaged.passRetained(proxy).toOpaque())
    }
}

@_cdecl("steel_proxy_enable_free_motion")
public func steelProxyEnableFreeMotion(_ handle: OpaquePointer?) -> steel_status {
    steelCall { try unbox(handle, ProxyHandle.self).tape.enableFreeMotion() }
}

@_cdecl("steel_proxy_enable_contact_rows")
public func steelProxyEnableContactRows(_ handle: OpaquePointer?) -> steel_status {
    steelCall { try unbox(handle, ProxyHandle.self).tape.enableContactRows() }
}

@_cdecl("steel_proxy_enable_contact_geometry")
public func steelProxyEnableContactGeometry(_ handle: OpaquePointer?) -> steel_status {
    steelCall { try unbox(handle, ProxyHandle.self).tape.enableContactGeometry() }
}

@_cdecl("steel_proxy_set_contact_response_time")
public func steelProxySetContactResponseTime(_ handle: OpaquePointer?, _ seconds: Float) -> steel_status {
    steelCall { try unbox(handle, ProxyHandle.self).tape.setContactResponseTime(seconds) }
}

@_cdecl("steel_proxy_step")
public func steelProxyStep(
    _ handle: OpaquePointer?, _ substeps: UInt32, _ gpuSeconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        let p = try unbox(handle, ProxyHandle.self)
        try p.tape.record(substeps: Int(substeps), dt: p.sim.dt) { try p.sim.step(Int(substeps)) }
        gpuSeconds?.pointee = p.tape.forwardGPUTime
    }
}

@_cdecl("steel_proxy_step_sequence")
public func steelProxyStepSequence(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32,
    _ gpuSeconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        guard count > 0, let handles else { throw SteelCError.invalid("empty proxy sequence") }
        let sequence = try (0..<Int(count)).map { try unbox(handles[$0], ProxyHandle.self) }
        let first = sequence[0]
        try SteelBackwardProxy.recordSequence(sequence.map(\.tape), dt: first.sim.dt) {
            try first.sim.step(sequence.count)
        }
        gpuSeconds?.pointee = first.tape.forwardGPUTime
    }
}

@_cdecl("steel_proxy_backward")
public func steelProxyBackward(
    _ handle: OpaquePointer?, _ seeds: UnsafePointer<Float>?, _ dofs: UInt64,
    _ normal: UnsafePointer<Float>?, _ sites: UInt64, _ output: UnsafeMutablePointer<Float>?,
    _ seconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        let p = try unbox(handle, ProxyHandle.self)
        guard dofs == p.tape.dofCount, sites == p.tape.siteCount, let seeds, let output else {
            throw SteelCError.invalid("incorrect proxy seed or output shape")
        }
        memcpy(p.seeds.contents(), seeds, Int(dofs) * 8)
        if let normal {
            memcpy(p.impulseSeeds.contents(), normal, Int(sites) * 4)
        } else {
            memset(p.impulseSeeds.contents(), 0, p.impulseSeeds.length)
        }
        guard let cb = p.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        do {
            try p.tape.encodeBackward(
                into: enc, stateSeeds: p.seeds, normalImpulseSeeds: p.impulseSeeds, gradients: p.result)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(cb.status.rawValue), message: cb.error?.localizedDescription ?? "proxy backward failed")
        }
        memcpy(output, p.result.contents(), Int(dofs) * 20)
        seconds?.pointee = cb.gpuEndTime - cb.gpuStartTime
    }
}

@_cdecl("steel_proxy_destroy")
public func steelProxyDestroy(_ handle: OpaquePointer?) {
    if let handle { Unmanaged<ProxyHandle>.fromOpaque(UnsafeRawPointer(handle)).release() }
}

@_cdecl("steel_sim_serial_gpu_time")
public func steelSimSerialGPUTime(_ sim: OpaquePointer?, _ seconds: UnsafeMutablePointer<Double>?) -> steel_status {
    steelCall {
        guard let seconds else { throw SteelCError.invalid("missing timing output") }
        let serial = try unbox(sim, SteelSimulation.self).resident
        try serial.synchronize()
        seconds.pointee = serial.lastGPUTime
    }
}

@_cdecl("steel_proxy_get_normal_impulses")
public func steelProxyGetNormalImpulses(
    _ handle: OpaquePointer?, _ output: UnsafeMutablePointer<Float>?, _ sites: UInt64
) -> steel_status {
    steelCall {
        let p = try unbox(handle, ProxyHandle.self)
        guard sites == p.tape.siteCount, sites == 0 || output != nil else {
            throw SteelCError.invalid("expected one impulse per world and probe")
        }
        try p.tape.copyNormalImpulses(to: UnsafeMutableBufferPointer(start: output, count: Int(sites)))
    }
}

@_cdecl("steel_proxy_recorded_buffer")
public func steelProxyRecordedBuffer(
    _ handle: OpaquePointer?, _ index: UInt32, _ output: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) -> steel_status {
    steelCall {
        guard let output else { throw SteelCError.invalid("missing Metal buffer output") }
        let proxy = try unbox(handle, ProxyHandle.self)
        output.pointee = Unmanaged.passRetained(try proxy.tape.recordedBuffer(Int(index)) as AnyObject).toOpaque()
    }
}

@_cdecl("steel_proxy_release_buffer")
public func steelProxyReleaseBuffer(_ buffer: UnsafeMutableRawPointer?) {
    if let buffer { Unmanaged<AnyObject>.fromOpaque(buffer).release() }
}

@_cdecl("steel_fd_configure")
public func steelFDConfigure(_ sim: OpaquePointer?, _ base: UInt32, _ left: Int32, _ right: Int32,
                             _ gap: Float, _ speed: Float) -> steel_status {
    steelCall {
        let machine = try unbox(sim, SteelSimulation.self)
        guard left >= 0, right >= -1 else { throw SteelCError.invalid("invalid support link") }
        let feet = right == -1 ? [Int(left)] : [Int(left), Int(right)]
        try machine.resident.enableContactProbeBatch(base: Int(base), feet: feet, gap: gap, speed: speed)
    }
}

@_cdecl("steel_proxy_enable_support_modes")
public func steelProxyEnableSupportModes(_ handle: OpaquePointer?) -> steel_status {
    steelCall { try unbox(handle, ProxyHandle.self).tape.enableContactGeometry(supportModes: true) }
}

@_cdecl("steel_fd_step")
public func steelFDStep(_ sim: OpaquePointer?, _ substeps: UInt32,
                        _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing contact difference output") }
        out.pointee = nil
        let machine = try unbox(sim, SteelSimulation.self)
        let buffer = try machine.resident.recordContactProbeColumns(substeps: Int(substeps)) {
            try machine.step(Int(substeps))
        }
        out.pointee = Unmanaged.passRetained(buffer as AnyObject).toOpaque()
    }
}

@_cdecl("steel_fd_velocity")
public func steelFDVelocity(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing contact probe buffer output") }
        let machine = try unbox(sim, SteelSimulation.self)
        out.pointee = Unmanaged.passRetained(try machine.resident.contactProbeVelocityBuffer() as AnyObject).toOpaque()
    }
}
