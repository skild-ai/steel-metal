import Metal
import SteelCore

/// A spherical site in the solver's link frame. Sites on the same foot share its load.
public struct SteelFootProbe {
    public let link: Int
    public let point: SIMD3<Float>
    public let radius: Float

    public init(link: Int, point: SIMD3<Float>, radius: Float = 0) {
        self.link = link
        self.point = point
        self.radius = radius
    }
}

public enum SteelProxyTerrain {
    case plane(height: Float)
    case box(center: SIMD3<Float>, halfExtents: SIMD3<Float>)
}

/// Reusable tape for a single synchronous serial control interval. Use separate
/// tapes for successive steps in a rollout. Ordinary steps never write this tape.
public final class SteelBackwardProxy {
    private struct Config {
        var worlds, bodies, probes, maxRows: UInt32
        var duration, dt, band, friction: Float
        var center, halfSize: SIMD4<Float>
    }
    private struct Site {
        var pointRadius: SIMD4<Float>
        var body: UInt32
        var share: Float
        var padding = SIMD2<UInt32>.zero
    }
    private let resident: SteelResidentSolver
    private let solver: SteelMetalSolver
    private let captureFactors, captureDrives, captureProbes, accumulateLoad, backward: MTLComputePipelineState
    private let factorBlocks, coordinates, sites, factors, gains, jacobian, samples: MTLBuffer
    private struct FreeMotion {
        let prepare, factorize, differentiate, rotation, backward: MTLComputePipelineState
        let factorLanes: Int
        let tree, columns, effective, active, acceleration: MTLBuffer
    }
    private var freeMotion: FreeMotion?
    private struct ContactRows {
        let capture, backward: MTLComputePipelineState
        let basis: MTLBuffer
    }
    private var contactRows: ContactRows?
    private var contactResponseTime: Float = 0
    private struct ContactGeometry {
        let prepare, wrenches, differentiate, constraints, capture, backward: MTLComputePipelineState
        let loads, sources, slopes, bodyJoint, radius: MTLBuffer
    }
    private var analyticSupportModes: (pipeline: MTLComputePipelineState, output: MTLBuffer)?
    private var geometry: ContactGeometry?
    private weak var following: SteelBackwardProxy?
    private var groupedRoot: (pipeline: MTLComputePipelineState, pose: MTLBuffer, layout: SIMD2<UInt32>)?
    private var config: Config
    private var recorded = false
    private var encoded = 0
    public let dofCount, siteCount: Int  // totals over worlds
    public var forwardGPUTime: Double { resident.lastGPUTime }

    public init(
        resident: SteelResidentSolver, probes: [SteelFootProbe], terrain: SteelProxyTerrain,
        band: Float = 0.04, friction: Float = 0.8
    ) throws {
        let solver = resident.solver, m = solver.model, w = m.worldCount
        let n = m.dofCount / w, b = m.bodyCount / w
        func fail(_ reason: String) -> SteelConfigurationError { .unsupported("serial backward proxy: " + reason) }
        guard n > 0, band.isFinite, band > 0, friction.isFinite, friction >= 0 else {
            throw fail("positive DOF count and band and nonnegative friction required")
        }
        if !probes.isEmpty && !solver.observables.contains(.contactForce) {
            throw fail("foot load requires the contact_f observable")
        }
        // The kernels index world-major arrays with 32-bit device offsets.
        let maxIndex = Int(UInt32.max)
        guard w <= maxIndex / n / n, probes.count <= maxIndex / w / n else {
            throw fail("proxy exceeds the device indexing range")
        }
        // Each native factor is local to its articulation. The contact Jacobian
        // spans both endpoints in the world's concatenated generalized coordinates.
        var blocks = Array(repeating: SIMD4<Int32>.zero, count: m.dofCount)
        for a in 0..<m.articulationCount where m.articulationDofCount[a] > 0 {
            let world = Int(m.articulationWorld[a]), start = Int(m.articulationDofStart[a])
            let width = Int(m.articulationDofCount[a]), local = start - world * n
            guard local >= 0 && local + width <= n else { throw fail("invalid world DOF layout") }
            let block = SIMD4(Int32(solver.artLStartHost[a]), Int32(local), Int32(width), 0)
            for d in start..<(start + width) { blocks[d] = block }
        }
        guard blocks.allSatisfy({ $0.z > 0 }) else { throw fail("unmapped generalized coordinate") }
        var coords = Array(repeating: Int32(-1), count: m.dofCount)
        for j in 0..<m.jointCount {
            let kind = m.jointType[j]
            if kind == SteelJointType.free.rawValue && m.jointAncestor[j] < 0 {
                let body = m.jointChild[j] % Int32(b)
                for axis in 0..<6 { coords[Int(m.jointQdStart[j]) + axis] = -2 - 6 * body - Int32(axis) }
            }
            if kind == SteelJointType.revolute.rawValue || kind == SteelJointType.prismatic.rawValue
                || kind == SteelJointType.d6.rawValue
            {
                for d in m.jointQdStart[j]..<m.jointQdStart[j + 1] {
                    coords[Int(d)] = m.jointQStart[j] + d - m.jointQdStart[j]
                }
            }
        }
        func finite(_ p: SIMD3<Float>) -> Bool { p.x.isFinite && p.y.isFinite && p.z.isFinite }
        var center = SIMD4<Float>.zero, size = SIMD4<Float>.zero
        switch terrain {
        case .plane(let height):
            guard height.isFinite else { throw fail("invalid plane height") }
            center.z = height
        case .box(let middle, let half):
            guard finite(middle), finite(half), half.x > 0, half.y > 0, half.z > 0 else { throw fail("invalid box") }
            center = SIMD4(middle, 0)
            size = SIMD4(half, 1)
        }
        let counts = Dictionary(grouping: probes, by: \.link).mapValues(\.count)
        let siteData: [Site] = try probes.map { p in
            guard (0..<b).contains(p.link),
                (0..<w).allSatisfy({ m.articulationDofCount[Int(m.jointArticulation[$0 * b + p.link])] > 0 }),
                finite(p.point), p.radius.isFinite, p.radius >= 0
            else { throw fail("invalid probe link, point or radius") }
            return Site(pointRadius: SIMD4(p.point, p.radius), body: UInt32(p.link), share: 1 / Float(counts[p.link]!))
        }
        self.solver = solver
        self.resident = resident
        dofCount = m.dofCount
        siteCount = w * probes.count
        config = Config(
            worlds: UInt32(w), bodies: UInt32(b), probes: UInt32(probes.count), maxRows: UInt32(solver.maxRows),
            duration: 0, dt: 0, band: band, friction: friction, center: center, halfSize: size)
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["PROXY_DOFS": NSNumber(value: n)]
        let library = try SteelShaderResources.library(
            device: solver.device, source: SteelShaderResources.source("Serial/BackwardProxy"), options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw fail("missing kernel " + name) }
            return try solver.device.makeLabeledPipeline(function)
        }
        captureFactors = try pipeline("proxy_factors")
        captureDrives = try pipeline("proxy_drives")
        captureProbes = try pipeline("proxy_probes")
        accumulateLoad = try pipeline("proxy_load")
        backward = try pipeline("proxy_backward")
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= solver.device.maxBufferLength,
                let result = solver.device.makeBuffer(length: max(16, bytes), options: .storageModeShared)
            else {
                throw fail("tape exceeds Metal buffer capacity")
            }
            return result
        }
        func upload<T>(_ values: [T]) throws -> MTLBuffer {
            let b = try buffer(MemoryLayout<T>.stride * values.count)
            values.withUnsafeBytes { if let base = $0.baseAddress { memcpy(b.contents(), base, $0.count) } }
            return b
        }
        factorBlocks = try upload(blocks)
        coordinates = try upload(coords)
        sites = try upload(siteData)
        factors = try buffer(w * n * n * 4)
        gains = try buffer(m.dofCount * 8)
        jacobian = try buffer(siteCount * n * 16)
        samples = try buffer(siteCount * 64)
    }

    /// Analytic one-substep inverse-dynamics differential for Newton joint trees.
    public func enableFreeMotion() throws {
        let m = solver.model, w = Int(config.worlds), n = dofCount / w
        let joints = m.jointCount / w
        let tree = (0..<joints).map { j in
            SIMD4(m.jointAncestor[j], m.jointChild[j], m.jointType[j], m.jointQdStart[j])
        }
        for a in 0..<m.articulationCount where m.articulationWorld[a] == 0 {
            let start = Int(m.articulationJointStart[a]), end = Int(m.articulationJointStart[a + 1])
            if end == start + 1 && m.jointType[start] == SteelJointType.free.rawValue {
                let inertia = m.bodyInertia[Int(m.jointChild[start])]
                guard inertia.x == inertia.y && inertia.y == inertia.z else {
                    throw SteelConfigurationError.unsupported("anisotropic single-body gyroscopic derivative")
                }
            }
        }
        guard solver.options.integrator == .semiImplicitEuler,
            tree.allSatisfy({ [0, 1, 2, 3].contains($0.z) && ($0.z != 3 || $0.x < 0) }),
            !solver.hasPrescribedMotion, m.authoredLinearDamping == 0, m.authoredAngularDamping == 0,
            m.jointFriction.allSatisfy({ $0 <= 0 }), m.jointFrictionLoadCoefficient.allSatisfy({ $0 == 0 }),
            m.passiveStiffness.allSatisfy({ $0 == 0 }), m.passiveDamping.allSatisfy({ $0 == 0 }),
            w <= Int(UInt32.max) / 2 / n / n
        else {
            throw SteelConfigurationError.unsupported(
                "free-motion VJP requires a Newton rigid joint tree with scalar joints and optional moving root")
        }
        let compile = MTLCompileOptions()
        compile.preprocessorMacros = ["PROXY_DOFS": NSNumber(value: n), "PROXY_JOINTS": NSNumber(value: tree.count)]
        let source =
            try SteelShaderResources.source("Serial/BackwardProxy") + "\n"
            + SteelShaderResources.source("Serial/FreeMotionProxy")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: compile)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw SteelConfigurationError.unsupported(name) }
            return try solver.device.makeLabeledPipeline(f)
        }
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= solver.device.maxBufferLength,
                let b = solver.device.makeBuffer(length: bytes, options: .storageModeShared)
            else {
                throw SteelConfigurationError.unsupported("free-motion tape allocation failed")
            }
            return b
        }
        let packed = try buffer(tree.count * MemoryLayout<SIMD4<Int32>>.stride)
        tree.withUnsafeBytes { _ = memcpy(packed.contents(), $0.baseAddress!, $0.count) }
        let cooperative = ProcessInfo.processInfo.environment["STEEL_COOPERATIVE_FORWARD"] == "1"
            ? library.makeFunction(name: "free_effective_factor_group") : nil
        let factorize: MTLComputePipelineState
        if let cooperative {
            factorize = try solver.device.makeLabeledPipeline(cooperative)
        } else {
            factorize = try pipeline("free_effective_factor")
        }
        freeMotion = try FreeMotion(
            prepare: pipeline("free_joint_solve"), factorize: factorize,
            differentiate: pipeline("free_inverse_differential"), rotation: pipeline("free_root_rotation"),
            backward: pipeline("proxy_backward_free"), factorLanes: cooperative == nil ? 1 : 32, tree: packed, columns: buffer(w * 2 * n * n * 4),
            effective: buffer(w * n * n * 4), active: buffer(w * n * 16), acceleration: buffer(w * n * 4))
        recorded = false
    }

    public func enableContactRows() throws {
        guard freeMotion != nil else {
            throw SteelConfigurationError.unsupported("contact rows require a free-motion tape")
        }
        let w = Int(config.worlds), n = dofCount / w
        let count = w * (solver.maxRows * (n + 1) + 1)
        guard count <= Int(UInt32.max), count <= solver.device.maxBufferLength / 8,
            let basis = solver.device.makeBuffer(length: count * 8, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("contact-row tape exceeds Metal buffer capacity") }
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["PROXY_DOFS": NSNumber(value: n)]
        let source =
            try SteelShaderResources.source("Serial/BackwardProxy") + "\n"
            + SteelShaderResources.source("Shared/SerialContactState") + "\n"
            + SteelShaderResources.source("Serial/ContactRowsProxy")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: options)
        guard let capture = library.makeFunction(name: "proxy_contact_rows"),
            let backward = library.makeFunction(name: "proxy_backward_rows")
        else { throw SteelConfigurationError.unsupported("missing contact-row pipelines") }
        contactRows = try ContactRows(
            capture: solver.device.makeLabeledPipeline(capture),
            backward: solver.device.makeLabeledPipeline(backward), basis: basis)
        recorded = false
    }

    /// Time constant in seconds of the contact derivative used by the backward pass.
    public func setContactResponseTime(_ seconds: Float) throws {
        guard contactRows != nil, seconds.isFinite && seconds >= 0 else {
            throw SteelConfigurationError.unsupported(
                "contact response time requires contact rows and a finite nonnegative duration")
        }
        contactResponseTime = seconds
        recorded = false
    }

    /// Differentiate the loaded inertia, rotating contact levers and witness velocity
    /// for the fixed active set. Spherical supports use a world-fixed plane normal.
    public func enableContactGeometry(supportModes: Bool = false) throws {
        guard let free = freeMotion, contactRows != nil, !solver.observables.isEmpty else {
            throw SteelConfigurationError.unsupported("contact geometry requires contact rows and solver observations")
        }
        let w = Int(config.worlds), n = dofCount / w, b = Int(config.bodies)
        let joints = free.tree.length / MemoryLayout<SIMD4<Int32>>.stride
        let compile = MTLCompileOptions()
        compile.preprocessorMacros = [
            "PROXY_DOFS": NSNumber(value: n), "PROXY_JOINTS": NSNumber(value: joints),
            "CONTACT_GEOMETRY": NSNumber(value: 1),
        ]
        let source = try ["Serial/BackwardProxy", "Serial/FreeMotionProxy", "Shared/SerialContactState",
                          "Serial/ContactRowsProxy", "Serial/ContactGeometryProxy"]
            .map { try SteelShaderResources.source($0) }.joined(separator: "\n")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: compile)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw SteelConfigurationError.unsupported(name)
            }
            return try solver.device.makeLabeledPipeline(function)
        }
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= solver.device.maxBufferLength,
                let result = solver.device.makeBuffer(length: bytes, options: .storageModeShared)
            else { throw SteelConfigurationError.unsupported("contact geometry tape exceeds Metal buffer capacity") }
            return result
        }
        let joint = try buffer(b * 4), radii = try buffer(b * 4)
        let map = joint.contents().assumingMemoryBound(to: Int32.self)
        let size = radii.contents().assumingMemoryBound(to: Float.self)
        let tree = free.tree.contents().assumingMemoryBound(to: SIMD4<Int32>.self)
        let probes = sites.contents().assumingMemoryBound(to: Site.self)
        for i in 0..<b {
            map[i] = -1
            if case .sphere(let radius) = solver.model.bodyShape[i] { size[i] = radius } else { size[i] = 0 }
            let model = solver.model
            let leaves = model.contactBodyOfShape.indices.compactMap { s -> SteelContactPatchLeaf? in
                guard model.contactBodyOfShape[s] == Int32(i), model.contactPatchLeaves.indices.contains(s)
                else { return nil }
                return model.contactPatchLeaves[s]
            }
            if let first = leaves.first {
                size[i] = leaves.allSatisfy { $0.isSphere && $0.radius == first.radius } ? first.radius : 0
            } else if size[i] == 0 {
                let authored = (0..<Int(config.probes)).filter { probes[$0].body == UInt32(i) }.map {
                    probes[$0].pointRadius.w
                }
                if let radius = authored.first, authored.allSatisfy({ $0 == radius }) { size[i] = radius }
            }
        }
        for i in 0..<joints { map[Int(tree[i].y)] = Int32(i) }
        if supportModes {
            let count = Int(config.probes), half = count / 2
            guard half > 0, count == 2 * half, config.halfSize.w == 0,
                probes[0].body != probes[half].body,
                (0..<count).allSatisfy({ probes[$0].body == probes[$0 < half ? 0 : half].body })
            else {
                throw SteelConfigurationError.unsupported("support modes require two equally sampled support links in left/right order on a plane")
            }
            analyticSupportModes = try (pipeline("contact_analytic_support_modes"), buffer(w * 8 * n * 4))
        } else {
            analyticSupportModes = nil
        }
        geometry = try ContactGeometry(
            prepare: pipeline("contact_realized_drives"), wrenches: pipeline("contact_wrenches"),
            differentiate: pipeline("free_inverse_differential"), constraints: pipeline("contact_velocity_columns"),
            capture: pipeline("proxy_contact_rows"), backward: pipeline("proxy_backward_geometry"),
            loads: buffer(w * b * 5 * 16), sources: buffer(w * solver.maxRows * 16), slopes: buffer(w * solver.maxRows * n * 4),
            bodyJoint: joint, radius: radii)
        recorded = false
    }

    /// Run an ordinary synchronous simulator step under capture. On any failure
    /// the previous tape is invalidated. Gradients never cross failed/reset worlds.
    public func record(substeps: Int, dt: Float, advance: () throws -> Void) throws {
        recorded = false
        try resident.synchronize()
        try steelValidateTimeStep(dt)
        guard substeps > 0, freeMotion == nil || substeps == 1, (Float(substeps) * dt).isFinite,
            solver.recordingProxy == nil
        else {
            throw SteelConfigurationError.unsupported("invalid or nested backward proxy recording")
        }
        encoded = 0
        config.duration = Float(substeps) * dt
        config.dt = dt
        solver.recordingProxy = self
        defer { solver.recordingProxy = nil }
        try advance()
        try resident.synchronize()
        guard encoded == substeps, resident.lastRunFailures.isEmpty else {
            throw SteelConfigurationError.unsupported("incomplete or failed proxy interval")
        }
        recorded = true
    }

    /// Record successive one-step tapes in one submission, preserving a contact refresh every step.
    public static func recordSequence(_ tapes: [SteelBackwardProxy], dt: Float, advance: () throws -> Void) throws {
        guard let first = tapes.first, first.solver.recordingProxy == nil,
            tapes.allSatisfy({ $0.resident === first.resident }),
            Set(tapes.map(ObjectIdentifier.init)).count == tapes.count
        else { throw SteelConfigurationError.unsupported("a sequence needs distinct tapes from one serial simulator") }
        try steelValidateTimeStep(dt)
        try first.resident.synchronize()
        for tape in tapes { tape.recorded = false }
        let solver = first.solver, model = solver.model
        let art = model.articulationDofCount.firstIndex(where: { $0 > 0 })!
        let root = Int(model.articulationJointStart[art])
        let hasRoot = model.jointType[root] == SteelJointType.free.rawValue
        if hasRoot && tapes.contains(where: { $0.groupedRoot == nil }) {
            let source = try SteelShaderResources.source("Serial/ProxyRootSnapshot")
            let library = try SteelShaderResources.library(
                device: solver.device, source: source, options: MTLCompileOptions())
            guard let function = library.makeFunction(name: "proxy_root_snapshot") else {
                throw SteelConfigurationError.unsupported("missing root snapshot kernel")
            }
            let pipeline = try solver.device.makeLabeledPipeline(function)
            let layout = SIMD2(UInt32(model.coordCount / model.worldCount), UInt32(model.jointQStart[root]) + 3)
            for tape in tapes where tape.groupedRoot == nil {
                guard let pose = solver.device.makeBuffer(length: model.worldCount * 16, options: .storageModeShared)
                else { throw SteelConfigurationError.unsupported("cannot allocate root snapshots") }
                tape.groupedRoot = (pipeline, pose, layout)
            }
        }
        for (i, tape) in tapes.enumerated() {
            tape.encoded = 0
            tape.config.dt = dt
            tape.config.duration = dt
            tape.following = i + 1 < tapes.count ? tapes[i + 1] : nil
        }
        let previousCadence = first.resident.contactCadence
        first.resident.contactCadence = .everySubstep
        solver.recordingProxy = first
        defer {
            solver.recordingProxy = nil
            first.resident.contactCadence = previousCadence
            for tape in tapes { tape.following = nil }
        }
        try advance()
        try first.resident.synchronize()
        guard first.resident.lastRunFailures.isEmpty && tapes.allSatisfy({ $0.encoded == 1 }) else {
            throw SteelConfigurationError.unsupported("incomplete grouped proxy recording")
        }
        for tape in tapes { tape.recorded = true }
    }

    private func bind(
        _ enc: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
        _ buffers: [MTLBuffer], _ threads: Int, threadgroup: Int = 0
    ) {
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        solver.dispatch(enc, pipeline, threads: threads, threadgroup: threadgroup)
    }

    private func observedRows(_ enc: MTLComputeCommandEncoder, at index: Int) {
        let rows = Int(config.worlds) * solver.maxRows
        let prefix = 8 * rows + (solver.compoundPatches == nil ? 0 : SteelMetalSolver.compoundLinkWords(rows: rows))
        enc.setBuffer(solver.bRowBlockMeta, offset: prefix * 4, index: index)
    }

    private func captureInverseDynamics(_ enc: MTLComputeCommandEncoder, _ free: FreeMotion) {
        let m = solver.bModel
        struct FreeParameters {
            var gravity: SIMD4<Float>
            var counts: SIMD4<UInt32>
            var stops: SIMD4<Float>
            var rootAngularDamping: Float
        }
        let params = solver.params(dt: config.dt, velocityPass: false)
        var properties = FreeParameters(
            gravity: SIMD4(params.gravityX, params.gravityY, params.gravityZ, Float(params.hasWorldGravity)),
            counts: SIMD4(params.bodyCount, params.dofCount, params.hasBodyWrenches, params.iterations),
            stops: SIMD4(params.beta, params.limitGap, params.limitSpeedScale, params.cfm),
            rootAngularDamping: params.angularDamping)
        if let geo = geometry {
            var stride = UInt32(solver.rowStride)
            enc.setBytes(&stride, length: 4, index: 16)
            enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 15)
            bind(
                enc, geo.prepare,
                [
                    solver.bRowCount, solver.bRowType, solver.bRowBlockMeta, solver.bRowJ,
                    solver.bRowLambda, solver.bRowPhi, m["dofParams"]!, solver.bQdWork, solver.bVOut,
                    coordinates, gains, free.active, free.acceleration, m["bodyCom"]!,
                ], dofCount)
            observedRows(enc, at: 9)
            bind(
                enc, geo.wrenches,
                [
                    solver.bRowCount, solver.bRowType, solver.bRowParent, solver.bRowLambda,
                    solver.bBodyComWorld, geo.radius, geo.loads,
                ], solver.model.bodyCount)
        } else {
            enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 11)
            enc.setBuffer(m["bodyCom"]!, offset: 0, index: 12)
            bind(
                enc, free.prepare,
                [
                    factors, m["dofParams"]!, solver.bControls, solver.bQ, solver.bQdWork,
                    solver.bVHat, coordinates, free.effective, free.active, free.acceleration,
                ], Int(config.worlds))
        }
        bind(
            enc, free.factorize, [factors, m["dofParams"]!, free.active, free.effective],
            Int(config.worlds) * free.factorLanes, threadgroup: free.factorLanes == 1 ? 0 : free.factorLanes)
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        let inputs = [
            free.tree, solver.bBodyQ, solver.bBodyComWorld, m["jointXc"]!, m["bodyCom"]!,
            m["bodyMass"]!, m["bodyInertia"]!, solver.bJointS, solver.bQdWork, free.acceleration, solver.bControls,
        ]
        for (i, b) in inputs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 12)
        for (i, b) in [m["worldGravity"]!, m["jointArticulation"]!, free.columns].enumerated() {
            enc.setBuffer(b, offset: 0, index: 13 + i)
        }
        if let geo = geometry { enc.setBuffer(geo.loads, offset: 0, index: 16) }
        solver.dispatch(enc, geometry?.differentiate ?? free.differentiate, threads: 2 * dofCount, threadgroup: 32)
    }

    func capture(_ enc: MTLComputeCommandEncoder, dt: Float) throws {
        guard dt == config.dt else { throw SteelConfigurationError.unsupported("proxy timestep mismatch") }
        defer { encoded += 1 }
        guard encoded == 0 else { return }
        let m = solver.bModel
        bind(enc, captureFactors, [solver.bL, factorBlocks, factors], factors.length / 4)
        bind(
            enc, captureDrives, [m["dofParams"]!, solver.bControls, solver.bQ, solver.bQd, coordinates, gains], dofCount
        )
        if geometry == nil, let free = freeMotion { captureInverseDynamics(enc, free) }
        if siteCount > 0 {
            bind(
                enc, captureProbes,
                [
                    sites, solver.bBodyQ, solver.bArtOrigin, m["jointArticulation"]!, m["bodyJoint"]!,
                    m["jointAncestor"]!, m["jointQdStart"]!, solver.bJointS, solver.bVHat, factors, jacobian, samples,
                ], siteCount)
        }
    }

    func collectLoad(_ enc: MTLComputeCommandEncoder, positionVelocity: MTLBuffer) {
        // The solver may integrate pose from a distinct pre-impact velocity.
        // Record its normalized quaternion increment after active rows are finalized.
        defer {
            if let free = freeMotion {
                bind(enc, free.rotation, [coordinates, positionVelocity, free.active], dofCount)
            }
            if let root = groupedRoot {
                var layout = root.layout
                enc.setBuffer(solver.bQ, offset: 0, index: 0)
                enc.setBuffer(root.pose, offset: 0, index: 1)
                enc.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
                var worlds = config.worlds
                enc.setBytes(&worlds, length: 4, index: 3)
                solver.dispatch(enc, root.pipeline, threads: Int(worlds))
            }
            if let following { solver.recordingProxy = following }
        }
        if let rows = contactRows, let free = freeMotion {
            if geometry != nil { captureInverseDynamics(enc, free) }
            struct ContactOptions {
                var stride, sharedLoads: UInt32
                var beta, dt, responseTime, anchorBeta, regularization, cfm: Float
            }
            let p = solver.params(dt: config.dt, velocityPass: false)
            // A separate terminal velocity pass and coupled-cone variants have
            // different row equations. The normal regularizer below belongs to
            // the ordinary position-pass normal.
            let regularization = positionVelocity === solver.bVOut && solver.options.frictionModel.coupledMode == 0
                ? p.contactRegularization : 0
            var opt = ContactOptions(
                stride: UInt32(solver.rowStride), sharedLoads: p.newtonFriction == 2 ? 1 : 0,
                beta: p.beta, dt: p.dt, responseTime: contactResponseTime, anchorBeta: p.frictionAnchorBeta,
                regularization: regularization, cfm: p.cfm)
            enc.setBytes(&opt, length: MemoryLayout<ContactOptions>.stride, index: 13)
            enc.setBuffer(solver.bFrictionPatches, offset: 0, index: 15)
            enc.setBuffer(solver.bRowDiag, offset: 0, index: 16)
            enc.setBuffer(solver.bRowSolveAux, offset: 0, index: 17)
            if let geo = geometry { enc.setBuffer(geo.sources, offset: 0, index: 14) }
            bind(
                enc, geometry?.capture ?? rows.capture,
                [
                    solver.bRowCount, solver.bRowType, solver.bRowParent, solver.bRowJ,
                    solver.bRowBlockMeta, solver.bRowLambda, solver.bRowMu, solver.bRowPhi, free.effective, free.active,
                    solver.bVOut, rows.basis,
                ], Int(config.worlds))
            if let geo = geometry {
                if let modes = analyticSupportModes {
                    observedRows(enc, at: 5)
                    bind(enc, modes.pipeline, [rows.basis, geo.sources, sites, modes.output], Int(config.worlds)*8)
                }
                observedRows(enc, at: 14)
                bind(
                    enc, geo.constraints,
                    [
                        free.tree, solver.bBodyQ, solver.bBodyComWorld, solver.bModel["jointXc"]!,
                        solver.bModel["bodyCom"]!, solver.bJointS, solver.bVOut, geo.bodyJoint, geo.radius, rows.basis,
                        geo.sources,
                        geo.slopes, solver.bRowParent,
                    ], dofCount)
            }
        }
        guard siteCount > 0 else { return }
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        enc.setBuffer(sites, offset: 0, index: 1)
        let rows = Int(config.worlds) * solver.maxRows
        let prefix = 8 * rows + (solver.compoundPatches == nil ? 0 : SteelMetalSolver.compoundLinkWords(rows: rows))
        enc.setBuffer(solver.bRowBlockMeta, offset: prefix * 4, index: 2)
        for (i, b) in [solver.bRowCount, solver.bRowType, solver.bRowLambda, samples, solver.bRowParent].enumerated() {
            enc.setBuffer(b, offset: 0, index: 3 + i)
        }
        solver.dispatch(enc, accumulateLoad, threads: siteCount)
    }

    /// Projected normal impulse [N s] accumulated from realized substeps.
    /// A foot with multiple probes divides its load evenly between them.
    public func copyNormalImpulses(to output: UnsafeMutableBufferPointer<Float>) throws {
        guard recorded, output.count == siteCount else {
            throw SteelConfigurationError.unsupported("expected a recorded impulse per world and probe")
        }
        let data = samples.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<siteCount { output[i] = data[16 * i + 8] }
    }

    public var contactRowCapacity: UInt32 { config.maxRows }

    /// Borrowed buffers for a recorded interval, valid until the tape is recorded again.
    public func recordedBuffer(_ index: Int) throws -> MTLBuffer {
        // Legacy raw-buffer callers assume one row slot per DOF. Reject an
        // incompatible view instead of exporting the wrong per-world stride.
        if (index == 7 || index == 8) && solver.maxRows != dofCount / Int(config.worlds) {
            throw SteelConfigurationError.unsupported("use capacity-sized contact-row buffers (11 and 12)")
        }
        if index == 11, recorded, let rows = contactRows { return rows.basis }
        if (index == 8 || index == 12), recorded, let geo = geometry { return geo.slopes }
        if index == 10, recorded, let modes = analyticSupportModes { return modes.output }
        if index == 9, recorded, let root = groupedRoot { return root.pose }
        let buffers =
            [factors, jacobian, samples, gains] + (freeMotion.map { [$0.columns, $0.effective, $0.active] } ?? [])
            + (contactRows.map { [$0.basis] } ?? [])
        guard recorded, buffers.indices.contains(index) else {
            throw SteelConfigurationError.unsupported("expected a recorded proxy buffer")
        }
        return buffers[index]
    }

    /// World-major float32 within each plane. Seeds are (tangent pose, velocity)
    /// and optional normal impulses per probe. Outputs are (tangent pose, velocity,
    /// position target, velocity target, torque). Caller owns the command and buffers.
    public func encodeBackward(
        into enc: MTLComputeCommandEncoder, stateSeeds: MTLBuffer,
        normalImpulseSeeds: MTLBuffer, gradients: MTLBuffer
    ) throws {
        guard recorded, stateSeeds.length >= 8 * dofCount, gradients.length >= 20 * dofCount,
            normalImpulseSeeds.length >= 4 * siteCount,
            [stateSeeds, normalImpulseSeeds, gradients].allSatisfy({ $0.device.registryID == solver.device.registryID }
            ),
            stateSeeds !== gradients, normalImpulseSeeds !== gradients
        else {
            throw SteelConfigurationError.unsupported(
                "proxy requires a completed recording and distinct, correctly sized Metal buffers")
        }
        bind(
            enc, geometry?.backward ?? contactRows?.backward ?? freeMotion?.backward ?? backward,
            [factors, jacobian, samples, gains, stateSeeds, normalImpulseSeeds, gradients]
                + (freeMotion.map { [$0.columns, $0.effective, $0.active] } ?? [])
                + (contactRows.map { [$0.basis] } ?? []) + (geometry.map { [$0.slopes] } ?? []),
            Int(config.worlds))
    }
}
