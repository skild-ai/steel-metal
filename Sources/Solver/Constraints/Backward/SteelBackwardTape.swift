// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

/// An optional impulse readout in a link frame. Sites on the same link share its measured load.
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

public enum SteelProbeTerrain {
    case plane(height: Float)
    case box(center: SIMD3<Float>, halfExtents: SIMD3<Float>)
}

package enum SteelBackwardBuffer: UInt32 {
    case factors, probeJacobian, probeSamples, driveGains, freeColumns, effectiveMass, activeDrives
    case rootQuaternions = 9
    case supportModes, contactBasis, contactGeometry, anchorBirth, anchorResponse, rigidDrift, constraintResponse,
        impulseHistoryTransport, impulseHistoryInputs, executedResponse
}

/// Reusable tape for a single synchronous serial control interval. Use separate
/// tapes for successive steps in a rollout. Ordinary steps never write this tape.
public final class SteelBackwardTape {
    struct Config {
        var worlds, bodies, probes, maxRows: UInt32
        var duration, dt, band, friction: Float
        var center, halfSize: SIMD4<Float>
        var rigidRotations: UInt32 = 0
        var hasBodyDamping: UInt32 = 0
        var hasConstraintResponse: UInt32 = 0
    }
    private struct Site {
        var pointRadius: SIMD4<Float>
        var body: UInt32
        var share: Float
        var padding = SIMD2<UInt32>.zero
    }
    private let resident: SteelResidentSolver
    private let solver: SteelMetalSolver
    private struct ContactCapture {
        let captureFactors, captureDrives, captureProbes, accumulateLoad: MTLComputePipelineState
        let factorBlocks, coordinates, wrappedDrives, sites, factors, gains, jacobian, samples: MTLBuffer
    }
    private var contactCapture: ContactCapture?
    private struct FreeMotion {
        let prepare, factorize, differentiate, rotation, impulseForce: MTLComputePipelineState
        let factorLanes: Int
        let tree, columns, effective, active, acceleration: MTLBuffer
    }
    private var freeMotion: FreeMotion?
    private var affineConstraints: SteelAffineConstraintResponse?
    private var executedResponse: SteelExecutedStepResponse?
    package var hasExecutedResponse: Bool { executedResponse != nil }
    package var requiresContactBlocks: Bool { !hasExecutedResponse || siteCount > 0 }
    private var endpointGeneration: UInt64 = 0
    private var stepHistory: SteelStepHistory? { affineConstraints?.history }
    private var stepResponse: MTLBuffer? { affineConstraints?.columns }
    private(set) var constraintSolution: SteelConstraintSolutionTape?
    package var impulseHistorySlots: Int { stepHistory?.slots ?? 0 }
    package var hasConstraintResponse: Bool { stepResponse != nil }
    private var rigidDrift: (pipeline: MTLComputePipelineState, ids: MTLBuffer, columns: MTLBuffer)?
    package var rigidRotationCount: UInt32 { config.rigidRotations }
    private struct ContactRows {
        let capture, backward: MTLComputePipelineState
        let basis: MTLBuffer
    }
    private var contactRows: ContactRows?
    private struct ContactGeometry {
        let prepare, wrenches, differentiate, constraints, capture, backward: MTLComputePipelineState
        let loads, sources, slopes, bodyJoint, radius: MTLBuffer
    }
    private var analyticSupportModes: (pipeline: MTLComputePipelineState, output: MTLBuffer)?
    private var geometry: ContactGeometry?
    private var blockLibrary: MTLLibrary?
    private var blocks: SteelContactBlocks?
    private var deferContactSolve = false
    private var pendingContactSolve = false
    private var blockHistory: SteelContactAnchorHistory?
    private weak var following: SteelBackwardTape?
    private var groupedRoot: (
        pipeline: MTLComputePipelineState, pose: MTLBuffer, offsets: MTLBuffer, layout: SIMD2<UInt32>
    )?
    private let barrierEnergy: Float
    private var config: Config
    private var recorded = false
    private var encoded = 0
    public let dofCount, siteCount: Int  // totals over worlds
    public var forwardGPUTime: Double { resident.lastGPUTime }

    public init(
        resident: SteelResidentSolver, probes: [SteelFootProbe] = [], terrain: SteelProbeTerrain = .plane(height: 0),
        band: Float = 0.04, friction: Float = 0.8, barrierEnergy: Float = 0.00001,
        finiteDifference: Bool = false
    ) throws {
        let solver = resident.solver, m = solver.model, w = m.worldCount
        func fail(_ reason: String) -> SteelConfigurationError { .unsupported("serial backward tape: " + reason) }
        guard w > 0, Self.hasReplicatedTopology(m) else {
            throw fail("batch worlds must have matching body, joint, and DOF topology")
        }
        let n = m.dofCount / w, b = m.bodyCount / w
        guard n > 0, band.isFinite, band > 0, friction.isFinite, friction >= 0 else {
            throw fail("positive DOF count and band and nonnegative friction required")
        }
        guard barrierEnergy.isFinite, barrierEnergy > 0 else { throw fail("positive contact barrier energy required") }
        try resident.synchronize()
        try solver.enableTapeObservations()
        // The kernels index world-major arrays with 32-bit device offsets.
        let maxIndex = Int(UInt32.max)
        guard w <= maxIndex / n / n, probes.count <= maxIndex / w / n else {
            throw fail("tape exceeds the device indexing range")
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
        self.barrierEnergy = barrierEnergy
        dofCount = m.dofCount
        siteCount = w * probes.count
        config = Config(
            worlds: UInt32(w), bodies: UInt32(b), probes: UInt32(probes.count), maxRows: UInt32(solver.maxRows),
            duration: 0, dt: 0, band: band, friction: friction, center: center, halfSize: size, hasBodyDamping: solver.hasBodyDamping ? 1 : 0)
        try enableFreeMotion(finiteDifference: finiteDifference)
        if requiresContactBlocks {
            contactCapture = try makeContactCapture(siteData)
            try enableContactRows()
            try enableContactGeometry(supportModes: finiteDifference)
        }
        if !hasExecutedResponse && SteelAffineConstraintResponse.applies(to: solver) {
            affineConstraints = try SteelAffineConstraintResponse(solver: solver)
            config.hasConstraintResponse = 1
        }
    }

    private func makeContactCapture(_ siteData: [Site]) throws -> ContactCapture {
        let m = solver.model, w = m.worldCount, n = m.dofCount / w, b = m.bodyCount / w
        func fail(_ reason: String) -> SteelConfigurationError { .unsupported("serial backward tape: " + reason) }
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
            if kind == SteelJointType.ball.rawValue {
                for axis in 0..<3 { coords[Int(m.jointQdStart[j]) + axis] = Int32.min + Int32(axis) }
            }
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
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["BACKWARD_DOFS": NSNumber(value: n)]
        let library = try SteelShaderResources.library(
            device: solver.device, source: SteelShaderResources.source("Serial/BackwardTape"), options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= solver.device.maxBufferLength,
                let result = solver.device.makeBuffer(length: max(16, bytes), options: .storageModeShared)
            else { throw fail("tape exceeds Metal buffer capacity") }
            return result
        }
        func upload<T>(_ values: [T]) throws -> MTLBuffer {
            let b = try buffer(MemoryLayout<T>.stride * values.count)
            values.withUnsafeBytes { if let base = $0.baseAddress { memcpy(b.contents(), base, $0.count) } }
            return b
        }
        let wrapped = m.dofJoint.map { joint -> Int32 in
            solver.options.integrator != .semiImplicitEuler
                && m.jointType[Int(joint)] == SteelJointType.revolute.rawValue ? 1 : 0
        }
        return try ContactCapture(
            captureFactors: pipeline("backward_factors"), captureDrives: pipeline("backward_drives"),
            captureProbes: pipeline("backward_probes"), accumulateLoad: pipeline("backward_load"),
            factorBlocks: upload(blocks), coordinates: upload(coords), wrappedDrives: upload(wrapped),
            sites: upload(siteData), factors: buffer(w * n * n * 4), gains: buffer(m.dofCount * 8),
            jacobian: buffer(siteCount * n * 16), samples: buffer(siteCount * 64))
    }

    // The Metal tree is stored once, with world-local indices. Body and joint
    // parameters are still read per world.
    private static func hasReplicatedTopology(_ model: SteelModel) -> Bool {
        let worlds = model.worldCount
        guard model.jointCount == model.bodyCount, model.jointCount.isMultiple(of: worlds),
            model.dofCount.isMultiple(of: worlds), model.coordCount.isMultiple(of: worlds),
            model.articulationCount.isMultiple(of: worlds)
        else { return false }
        let joints = model.jointCount / worlds
        let dofs = model.dofCount / worlds
        let coordinates = model.coordCount / worlds
        let articulations = model.articulationCount / worlds

        for world in 0..<worlds {
            let jointBase = world * joints
            let articulationBase = world * articulations
            for local in 0..<joints {
                let joint = jointBase + local
                let ancestor = model.jointAncestor[local]
                let expectedAncestor = ancestor < 0 ? ancestor : ancestor + Int32(jointBase)
                guard model.bodyWorld[joint] == Int32(world), model.jointChild[joint] == Int32(joint),
                    model.jointAncestor[joint] == expectedAncestor, model.jointType[joint] == model.jointType[local],
                    model.jointD6LinearDofCount[joint] == model.jointD6LinearDofCount[local],
                    model.jointQdStart[joint] == model.jointQdStart[local] + Int32(world * dofs),
                    model.jointQStart[joint] == model.jointQStart[local] + Int32(world * coordinates),
                    model.jointArticulation[joint] == model.jointArticulation[local] + Int32(articulationBase)
                else { return false }
            }
            for local in 0..<articulations {
                let articulation = articulationBase + local
                guard model.articulationWorld[articulation] == Int32(world),
                    model.articulationJointStart[articulation] == model.articulationJointStart[local] + Int32(jointBase),
                    model.articulationDofCount[articulation] == model.articulationDofCount[local]
                else { return false }
            }
        }
        return true
    }

    static func jointTree(_ m: SteelModel) -> [SIMD4<Int32>] {
        (0..<(m.jointCount / m.worldCount)).map { j in
            var kind = m.jointType[j]
            if kind == SteelJointType.d6.rawValue {
                kind += 16 * m.jointD6LinearDofCount[j] + 128 * (m.jointQdStart[j + 1] - m.jointQdStart[j])
            }
            return SIMD4(m.jointAncestor[j], m.jointChild[j], kind, m.jointQdStart[j])
        }
    }

    /// Analytic one-substep inverse-dynamics differential for Newton joint trees.
    private func enableFreeMotion(finiteDifference: Bool) throws {
        let m = solver.model, w = Int(config.worlds), n = dofCount / w
        guard solver.linkedFlow == nil else {
            throw SteelConfigurationError.unsupported(
                "backward tape does not support adaptive kinetic flow; select semi-implicit Euler (the newton preset in Python)")
        }
        let tree = Self.jointTree(m)
        let isolated = m.freeRotationFlows
        let supportedDrift = (0..<m.articulationCount).allSatisfy { a in
            if isolated[a] { return true }
            let begin = Int(m.articulationJointStart[a]), end = Int(m.articulationJointStart[a + 1])
            return (begin..<end).allSatisfy { j in
                let k = m.jointType[j]
                if k == SteelJointType.ball.rawValue && end == begin + 1 {
                    let body = Int(m.jointChild[j]), inertia = m.bodyInertia[body]
                    return m.jointXc[j].position == m.bodyCom[body]
                        && inertia.x == inertia.y && inertia.x == inertia.z
                }
                return k == SteelJointType.fixed.rawValue || k == SteelJointType.prismatic.rawValue
                    || (m.articulationDofCount[a] == 1 && k == SteelJointType.revolute.rawValue)
            }
        }
        let scalarIntegration = m.jointType.allSatisfy {
            $0 == SteelJointType.fixed.rawValue || $0 == SteelJointType.prismatic.rawValue
                || $0 == SteelJointType.revolute.rawValue
        }
        let scalarSolve = solver.options.integrator != .semiImplicitEuler && !supportedDrift && scalarIntegration
        // Dry joint friction has a bounded solve row even in a contact-free tree.
        // The hard endpoint also handles coupled rotating trees with authored rows.
        // Explicit probes and independent rigid contacts keep their existing tape.
        let rotatingTree = (0..<m.articulationCount).contains { a in
            let joints = Int(m.articulationJointStart[a])..<Int(m.articulationJointStart[a + 1])
            let moving = joints.filter { m.jointQdStart[$0 + 1] > m.jointQdStart[$0] }
            return moving.count > 1 && moving.contains { m.jointType[$0] != SteelJointType.prismatic.rawValue }
        }
        let authoredRows = !m.contactBodyOfShape.isEmpty || m.bodyShape.contains { $0 != .none }
            || m.limitLower.contains(where: \.isFinite) || m.limitUpper.contains(where: \.isFinite)
            || !m.closureBodyA.isEmpty || !m.mimicConstraints.isEmpty
        let hasDryJointFriction = m.jointFriction.contains { $0 > 0 }
        let eulerEndpoint = solver.options.integrator == .semiImplicitEuler
            && (hasDryJointFriction || (rotatingTree && authoredRows))
        if (eulerEndpoint || scalarSolve) && siteCount == 0 && !finiteDifference
            && solver.articulatedContactResponse == .immediate
            && !solver.options.sleepEnabled
        {
            executedResponse = try SteelExecutedStepResponse(solver)
        }
        guard
            solver.options.integrator == .semiImplicitEuler || supportedDrift || executedResponse != nil,
            tree.allSatisfy({ ($0.z != 3 || $0.x < 0) }),
            !solver.hasPrescribedMotion, m.authoredLinearDamping == 0, m.authoredAngularDamping == 0,
            w <= Int(UInt32.max) / 2 / n / n
        else {
            throw SteelConfigurationError.unsupported(
                "free-motion VJP requires a Newton rigid joint tree with scalar joints and optional moving root")
        }
        if m.jointFrictionLoadCoefficient.contains(where: { $0 != 0 }) {
            throw SteelConfigurationError.unsupported("free-motion VJP does not support load-dependent joint friction")
        }
        if hasExecutedResponse { return }
        let compile = MTLCompileOptions()
        compile.preprocessorMacros = ["BACKWARD_DOFS": NSNumber(value: n), "BACKWARD_JOINTS": NSNumber(value: tree.count)]
        let source =
            try SteelShaderResources.source("Serial/BackwardTape") + "\n"
            + SteelShaderResources.source("Serial/FreeMotionBackward")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: compile)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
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
        let groupedFactor = (8...64).contains(n) && solver.device.maxThreadgroupMemoryLength >= n * n * 4
            ? try pipeline("free_effective_factor_group") : nil
        let factor: MTLComputePipelineState
        let lanes: Int
        if let groupedFactor, groupedFactor.threadExecutionWidth == 32 {
            factor = groupedFactor
            lanes = 32
        } else {
            factor = try pipeline("free_effective_factor")
            lanes = 1
        }
        freeMotion = try FreeMotion(
            prepare: pipeline("free_joint_solve"), factorize: factor,
            differentiate: pipeline("free_inverse_differential"), rotation: pipeline("free_root_rotation"),
            impulseForce: pipeline("backward_impulse_force"), factorLanes: lanes, tree: packed,
            columns: buffer(w * 2 * n * n * 4),
            effective: buffer(w * n * n * 4), active: buffer(w * n * 16), acceleration: buffer(w * n * 4))
        let arts = m.articulationCount / w
        let rootSlots = (0..<arts).filter { art in (0..<w).contains { isolated[$0 * arts + art] } }
        if !rootSlots.isEmpty {
            config.rigidRotations = UInt32(rootSlots.count)
            let entries: [SIMD4<UInt32>] = (0..<w).flatMap { world in
                rootSlots.map { local in
                    let art = world * arts + local
                    let j = Int(m.articulationJointStart[art])
                    return SIMD4(UInt32(j), UInt32(m.jointChild[j]), UInt32(m.jointQdStart[j] + 3), isolated[art] ? 1 : 0)
                }
            }
            let ids = try buffer(entries.count * MemoryLayout<SIMD4<UInt32>>.stride)
            entries.withUnsafeBytes { raw in _ = memcpy(ids.contents(), raw.baseAddress!, raw.count) }
            let driftSource = try ["Shared/GyroscopicVelocity", "Shared/FreeRotation", "Serial/BackwardTape",
                                   "Serial/RigidDriftBackward"].map { try SteelShaderResources.source($0) }.joined(separator: "\n")
            let lib = try SteelShaderResources.library(device: solver.device, source: driftSource, options: compile)
            rigidDrift = try (SteelShaderResources.backwardPipeline("capture_rigid_drift", in: lib),
                              ids, buffer(entries.count * 16 * 16))
        }
        recorded = false
    }

    private func enableContactRows() throws {
        guard freeMotion != nil else {
            throw SteelConfigurationError.unsupported("contact rows require a free-motion tape")
        }
        let w = Int(config.worlds), n = dofCount / w
        let extended = solver.supportsFreeAngularMaterials || solver.articulatedTorsionK != nil
        let count = extended ? w * (solver.maxRows * (n + 1) + 1) : 1
        guard count <= Int(UInt32.max), count <= solver.device.maxBufferLength / 8,
            let basis = solver.device.makeBuffer(length: count * 8, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("contact-row tape exceeds Metal buffer capacity") }
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["BACKWARD_DOFS": NSNumber(value: n)]
        let source =
            try SteelShaderResources.source("Serial/BackwardTape") + "\n"
            + SteelShaderResources.source("Shared/SerialContactState") + "\n"
            + SteelShaderResources.source("Serial/ContactRowsBackward")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: options)
        contactRows = try ContactRows(
            capture: SteelShaderResources.backwardPipeline("backward_contact_rows", in: library),
            backward: SteelShaderResources.backwardPipeline("backward_backward_rows", in: library), basis: basis)
        recorded = false
    }

    /// Differentiate the loaded inertia, rotating contact levers and witness velocity
    /// for the fixed active set. Spherical supports use a world-fixed plane normal.
    private func enableContactGeometry(supportModes: Bool = false) throws {
        guard let free = freeMotion, let capture = contactCapture, contactRows != nil, solver.hasObservedRows else {
            throw SteelConfigurationError.unsupported("contact geometry requires contact rows and solver observations")
        }
        let w = Int(config.worlds), n = dofCount / w, b = Int(config.bodies)
        let joints = free.tree.length / MemoryLayout<SIMD4<Int32>>.stride
        let compile = MTLCompileOptions()
        compile.preprocessorMacros = [
            "BACKWARD_DOFS": NSNumber(value: n), "BACKWARD_JOINTS": NSNumber(value: joints),
            "CONTACT_GEOMETRY": NSNumber(value: 1),
        ]
        let source = try ["Serial/BackwardTape", "Serial/FreeMotionBackward", "Shared/SerialContactState",
            "Serial/ContactRowsBackward", "Serial/ContactGeometryBackward", "Serial/ContactBlocks",
        ]
        .map { try SteelShaderResources.source($0) }.joined(separator: "\n")
        let library = try SteelShaderResources.library(device: solver.device, source: source, options: compile)
        blockLibrary = library
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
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
        let probes = capture.sites.contents().assumingMemoryBound(to: Site.self)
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
            guard half > 0, count == 2 * half,
                probes[0].body != probes[half].body,
                (0..<count).allSatisfy({ probes[$0].body == probes[$0 < half ? 0 : half].body })
            else {
                throw SteelConfigurationError.unsupported("support modes require two equally sampled support links in left/right order")
            }
            analyticSupportModes = try (pipeline("contact_analytic_support_modes"), buffer(w * 12 * n * 4))
        } else {
            analyticSupportModes = nil
        }
        let extendedRowCount =
            solver.supportsFreeAngularMaterials || solver.articulatedTorsionK != nil ? w * solver.maxRows : 1
        geometry = try ContactGeometry(
            prepare: pipeline("contact_realized_drives"), wrenches: pipeline("contact_wrenches"),
            differentiate: pipeline("free_inverse_differential"), constraints: pipeline("contact_velocity_columns"),
            capture: pipeline("backward_contact_rows"), backward: pipeline("backward_backward_geometry"),
            loads: buffer(w * b * 5 * 16), sources: buffer(extendedRowCount * 16),
            slopes: buffer(extendedRowCount * n * 4),
            bodyJoint: joint, radius: radii)
        recorded = false
    }

    /// Record one ordinary hard step. Supply a separate candidate query at the
    /// incoming pose, in the same world-local shape/body layout as the solver.
    /// Reuse the history across contiguous tapes and invalidate it on state edits.
    public func record(
        dt: Float, step: UInt64, candidates: [RigidContactRecord],
        shapeBodies: [Int32], shapes: [SteelContactPatchLeaf] = [], history: SteelContactAnchorHistory,
        advance: () throws -> Void
    ) throws {
        try resident.synchronize()
        if requiresContactBlocks {
            try prepareContactBlocks(
                candidates, shapeBodies: shapeBodies, shapes: shapes, history: history, step: step, dt: dt)
        } else {
            prepareEndpoint(history: history, step: step)
        }
        try record(substeps: 1, dt: dt, advance: advance)
        try finishContactBlocks(step: step + 1)
    }

    private func startConstraintRecording() {
        executedResponse?.reset()
        constraintSolution =
            executedResponse != nil
            ? constraintSolution?.nextRecording(on: solver.device) ?? SteelConstraintSolutionTape(recordingEndpoint: true)
            : affineConstraints.map { _ in SteelConstraintSolutionTape() }
    }

    package func validateExecutedPullback() throws { try executedResponse?.validate() }

    /// Run an ordinary synchronous simulator step under capture. On any failure
    /// the previous tape is invalidated. Gradients never cross failed/reset worlds.
    package func record(
        substeps: Int, dt: Float, blockingStep: Bool = false, advance: () throws -> Void
    ) throws {
        recorded = false
        if !blockingStep { try resident.synchronize() }
        try steelValidateTimeStep(dt)
        guard substeps == 1 else {
            throw SteelConfigurationError.unsupported("a native tape records one physics substep; use recordSequence for held controls")
        }
        guard solver.recordingTape == nil else {
            throw SteelConfigurationError.unsupported("nested backward tape recording")
        }
        encoded = 0
        startConstraintRecording()
        config.duration = dt
        config.dt = dt
        solver.recordingTape = self
        defer { solver.recordingTape = nil }
        try advance()
        if !blockingStep { try resident.synchronize() }
        guard encoded == substeps, resident.lastRunFailures.isEmpty else {
            throw SteelConfigurationError.unsupported("incomplete or failed tape interval")
        }
        try affineConstraints?.validate(worlds: solver.model.worldCount)
        constraintSolution?.finishRecording()
        recorded = true
    }

    /// Record successive one-step tapes in one submission, preserving a contact refresh every step.
    package static func recordSequence(
        _ tapes: [SteelBackwardTape], dt: Float, everySubstep: Bool = true,
        blockingStep: Bool = false, advance: () throws -> Void
    ) throws {
        guard let first = tapes.first, first.solver.recordingTape == nil,
            tapes.allSatisfy({ $0.resident === first.resident }),
            Set(tapes.map(ObjectIdentifier.init)).count == tapes.count
        else { throw SteelConfigurationError.unsupported("a sequence needs distinct tapes from one serial simulator") }
        try steelValidateTimeStep(dt)
        if !blockingStep { try first.resident.synchronize() }
        for tape in tapes { tape.recorded = false }
        let solver = first.solver, model = solver.model
        let roots = (0..<(model.jointCount / model.worldCount)).compactMap { joint -> UInt32? in
            guard model.jointType[joint] == SteelJointType.free.rawValue, model.jointAncestor[joint] < 0 else { return nil }
            return UInt32(model.jointQStart[joint]) + 3
        }
        if !roots.isEmpty && tapes.contains(where: { $0.groupedRoot == nil }) {
            let source = try SteelShaderResources.source("Serial/RootSnapshot")
            let library = try SteelShaderResources.library(
                device: solver.device, source: source, options: MTLCompileOptions())
            let pipeline = try SteelShaderResources.backwardPipeline("backward_root_snapshot", in: library)
            let layout = SIMD2(UInt32(model.coordCount / model.worldCount), UInt32(roots.count))
            guard let offsets = roots.withUnsafeBytes({ raw in
                solver.device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }) else { throw SteelConfigurationError.unsupported("cannot allocate root snapshot offsets") }
            for tape in tapes where tape.groupedRoot == nil {
                guard let pose = solver.device.makeBuffer(
                    length: model.worldCount * roots.count * 16, options: .storageModeShared)
                else { throw SteelConfigurationError.unsupported("cannot allocate root snapshots") }
                tape.groupedRoot = (pipeline, pose, offsets, layout)
            }
        }
        for (i, tape) in tapes.enumerated() {
            tape.encoded = 0
            tape.startConstraintRecording()
            tape.config.dt = dt
            tape.config.duration = dt
            tape.following = i + 1 < tapes.count ? tapes[i + 1] : nil
        }
        let previousCadence = first.resident.contactCadence
        if everySubstep { first.resident.contactCadence = .everySubstep }
        solver.recordingTape = first
        defer {
            solver.recordingTape = nil
            first.resident.contactCadence = previousCadence
            for tape in tapes { tape.following = nil }
        }
        try advance()
        if !blockingStep { try first.resident.synchronize() }
        guard first.resident.lastRunFailures.isEmpty && tapes.allSatisfy({ $0.encoded == 1 }) else {
            throw SteelConfigurationError.unsupported("incomplete grouped tape recording")
        }
        for tape in tapes { try tape.affineConstraints?.validate(worlds: solver.model.worldCount) }
        for tape in tapes {
            tape.constraintSolution?.finishRecording()
            tape.recorded = true
        }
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

    private func captureInverseDynamics(_ enc: MTLComputeCommandEncoder, _ free: FreeMotion, _ capture: ContactCapture) {
        let m = solver.bModel
        var properties = FreeParameters(solver.params(dt: config.dt, velocityPass: false))
        if let geo = geometry {
            var stride = UInt32(solver.rowStride)
            enc.setBytes(&stride, length: 4, index: 16)
            enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 15)
            bind(
                enc, geo.prepare,
                [
                    solver.bRowCount, solver.bRowType, solver.bRowBlockMeta, solver.bRowJ,
                    solver.bRowLambda, solver.bRowPhi, m["dofParams"]!, solver.bQdWork, solver.bVOut,
                    capture.coordinates, capture.gains, free.active, free.acceleration, m["bodyCom"]!,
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
                    capture.factors, m["dofParams"]!, solver.bControls, solver.bQ, solver.bQdWork,
                    solver.bVHat, capture.coordinates, free.effective, free.active, free.acceleration,
                ], Int(config.worlds))
        }
        bind(
            enc, free.factorize, [capture.factors, m["dofParams"]!, free.active, free.effective],
            Int(config.worlds) * free.factorLanes, threadgroup: free.factorLanes == 1 ? 0 : free.factorLanes)
        Self.encodeInverseDynamics(
            solver, encoder: enc, config: &config, properties: &properties, tree: free.tree,
            acceleration: free.acceleration, columns: free.columns, loads: geometry?.loads,
            pipeline: geometry?.differentiate ?? free.differentiate)
    }

    struct FreeParameters {
        var gravity: SIMD4<Float>
        var counts: SIMD4<UInt32>
        var stops: SIMD4<Float>
        var rootAngularDamping: Float
        var newtonIntegrator: UInt32
        init(_ p: SteelMetalSolver.Params) {
            gravity = SIMD4(p.gravityX, p.gravityY, p.gravityZ, Float(p.hasWorldGravity))
            counts = SIMD4(p.bodyCount, p.dofCount, p.hasBodyWrenches, p.iterations)
            stops = SIMD4(p.beta, p.limitGap, p.limitSpeedScale, p.cfm)
            rootAngularDamping = p.angularDamping
            newtonIntegrator = p.newtonIntegrator
        }
    }

    static func encodeInverseDynamics(
        _ solver: SteelMetalSolver, encoder enc: MTLComputeCommandEncoder,
        config: inout Config, properties: inout FreeParameters, tree: MTLBuffer,
        acceleration: MTLBuffer, columns: MTLBuffer, loads: MTLBuffer?,
        pipeline: MTLComputePipelineState
    ) {
        let m = solver.bModel
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        let inputs = [
            tree, solver.bBodyQ, solver.bBodyComWorld, m["jointXc"]!, m["bodyCom"]!,
            m["bodyMass"]!, m["bodyInertia"]!, solver.bJointS, solver.bQdWork, acceleration, solver.bControls,
        ]
        for (i, b) in inputs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
        enc.setBytes(&properties, length: MemoryLayout<FreeParameters>.stride, index: 12)
        for (i, b) in [m["worldGravity"]!, m["jointArticulation"]!, columns].enumerated() {
            enc.setBuffer(b, offset: 0, index: 13 + i)
        }
        if let loads { enc.setBuffer(loads, offset: 0, index: 16) }
        enc.setBuffer(m["dofParams"]!, offset: 0, index: 17)
        enc.setBuffer(m["jointXp"]!, offset: 0, index: 18)
        enc.setBuffer(m["artRootIsFree"]!, offset: 0, index: 19)
        solver.dispatch(enc, pipeline, threads: 2 * solver.model.dofCount, threadgroup: 32)
    }

    func capture(_ enc: MTLComputeCommandEncoder, dt: Float) throws {
        guard dt == config.dt else { throw SteelConfigurationError.unsupported("tape timestep mismatch") }
        defer { encoded += 1 }
        guard encoded == 0, let capture = contactCapture else { return }
        let m = solver.bModel
        bind(enc, capture.captureFactors, [solver.bL, capture.factorBlocks, capture.factors], capture.factors.length / 4)
        bind(
            enc, capture.captureDrives,
            [m["dofParams"]!, solver.bControls, solver.bQ, solver.bQd, capture.coordinates, capture.gains, capture.wrappedDrives], dofCount
        )
        if geometry == nil, let free = freeMotion { captureInverseDynamics(enc, free, capture) }
        if siteCount > 0 {
            bind(
                enc, capture.captureProbes,
                [
                    capture.sites, solver.bBodyQ, solver.bArtOrigin, m["jointArticulation"]!, m["bodyJoint"]!,
                    m["jointAncestor"]!, m["jointQdStart"]!, solver.bJointS, solver.bVHat, capture.factors, capture.jacobian, capture.samples,
                ], siteCount)
        }
    }

    func finishConstraintCapture(_ enc: MTLComputeCommandEncoder) throws {
        if let affineConstraints, let constraintSolution {
            try affineConstraints.capture(solver, encoder: enc, solution: constraintSolution)
            self.constraintSolution = nil
        }
    }

    func collectLoad(_ enc: MTLComputeCommandEncoder, positionVelocity: MTLBuffer) {
        // The solver may integrate pose from a distinct pre-impact velocity.
        // Record its normalized quaternion increment after active rows are finalized.
        let capture = contactCapture
        defer {
            if let free = freeMotion, let capture {
                var newton: UInt32 = solver.options.integrator == .semiImplicitEuler ? 1 : 0
                enc.setBytes(&newton, length: 4, index: 4)
                bind(enc, free.rotation, [capture.coordinates, positionVelocity, free.active], dofCount)
                if let drift = rigidDrift {
                    let m = solver.bModel
                    bind(
                        enc, drift.pipeline,
                        [
                            drift.ids, solver.bBodyQ, m["jointXp"]!, m["jointXc"]!, m["bodyCom"]!,
                            m["bodyInertia"]!, m["dofParams"]!, positionVelocity, solver.bVOut, drift.columns,
                            free.active,
                        ],
                        Int(config.worlds * config.rigidRotations))
                }
                if let b = blocks, let geo = geometry {
                    enc.setBuffer(geo.sources, offset: 0, index: 7)
                    observedRows(enc, at: 8)
                    var l = b.layout
                    enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 6)
                    var deferAnchors: UInt32 = deferContactSolve ? 1 : 0
                    enc.setBytes(&deferAnchors, length: 4, index: 9)
                    enc.setBuffer(rigidDrift?.columns ?? capture.gains, offset: 0, index: 10)
                    bind(
                        enc, b.kernels.historyKernel, [b.sites, b.basis, solver.bBodyQ, free.active, b.anchorResponse],
                        Int(config.worlds * l.points) * 6)
                }
            }
            if let root = groupedRoot {
                var layout = root.layout
                enc.setBuffer(solver.bQ, offset: 0, index: 0)
                enc.setBuffer(root.pose, offset: 0, index: 1)
                enc.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
                var worlds = config.worlds
                enc.setBytes(&worlds, length: 4, index: 3)
                enc.setBuffer(root.offsets, offset: 0, index: 4)
                solver.dispatch(enc, root.pipeline, threads: Int(worlds) * Int(layout.y))
            }
            if let following { solver.recordingTape = following }
        }
        guard let capture else { return }
        if geometry != nil, let free = freeMotion { captureInverseDynamics(enc, free, capture) }
        if let rows = contactRows, let free = freeMotion, blocks == nil || blocks?.kernels.overlay != nil {
            struct ContactOptions {
                var stride, sharedLoads: UInt32
                var beta, dt, anchorBeta, regularization, cfm: Float
            }
            let p = solver.params(dt: config.dt, velocityPass: false)
            // A separate terminal velocity pass and coupled-cone variants have
            // different row equations. The normal regularizer below belongs to
            // the ordinary position-pass normal.
            let regularization = positionVelocity === solver.bVOut && solver.options.frictionModel.coupledMode == 0
                ? p.contactRegularization : 0
            var opt = ContactOptions(
                stride: UInt32(solver.rowStride), sharedLoads: p.newtonFriction == 2 ? 1 : 0,
                beta: p.beta, dt: p.dt, anchorBeta: p.frictionAnchorBeta,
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
                    var extendedOnly: UInt32 = 0, capacity = config.maxRows
                    enc.setBytes(&extendedOnly, length: 4, index: 6)
                    enc.setBuffer(rows.basis, offset: 0, index: 7)
                    enc.setBytes(&capacity, length: 4, index: 8)
                    bind(enc, modes.pipeline, [rows.basis, geo.sources, capture.sites, modes.output], Int(config.worlds) * 12)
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
        if let history = stepHistory, let free = freeMotion {
            bind(enc,free.impulseForce,[history.local,free.effective,free.active,free.columns,history.inputs],
                 Int(config.worlds)*history.slots)
        }
        if let blocks, let free = freeMotion { captureBlocks(enc, blocks, free, capture, positionVelocity: positionVelocity) }
        guard siteCount > 0 else { return }
        enc.setBytes(&config, length: MemoryLayout<Config>.stride, index: 0)
        enc.setBuffer(capture.sites, offset: 0, index: 1)
        let rows = Int(config.worlds) * solver.maxRows
        let prefix = 8 * rows + (solver.compoundPatches == nil ? 0 : SteelMetalSolver.compoundLinkWords(rows: rows))
        enc.setBuffer(solver.bRowBlockMeta, offset: prefix * 4, index: 2)
        for (i, b) in [solver.bRowCount, solver.bRowType, solver.bRowLambda, capture.samples, solver.bRowParent].enumerated() {
            enc.setBuffer(b, offset: 0, index: 3 + i)
        }
        solver.dispatch(enc, capture.accumulateLoad, threads: siteCount)
    }

    /// Endpoint-only hard tapes consume the solver's own contact stream. Advance
    /// the recording generation even though no auxiliary probe anchors are born.
    package func prepareEndpoint(history: SteelContactAnchorHistory, step: UInt64) {
        if history.expectedStep != step { history.invalidate() }
        history.invalidate()
        history.expectNext(step + 1)
        endpointGeneration = history.generation
    }

    package func prepareContactBlocks(
        _ records: [RigidContactRecord], shapeBodies: [Int32], shapes: [SteelContactPatchLeaf],
        history: SteelContactAnchorHistory, step: UInt64, dt: Float, batch: Bool = false
    ) throws {
        guard !pendingContactSolve else {
            throw SteelConfigurationError.unsupported("finish the outstanding backward batch before reusing its tape")
        }
        recorded = false
        deferContactSolve = false
        guard let library = blockLibrary else {
            throw SteelConfigurationError.unsupported("contact geometry recording required")
        }
        if history.expectedStep != step { history.invalidate() }
        history.generation += 1
        let w = Int(config.worlds), bodies = Int(config.bodies)
        guard shapeBodies.allSatisfy({ $0 >= -1 && $0 < bodies }),
            records.allSatisfy({ r in
                r.worldIndex >= 0 && Int(r.worldIndex) < w && r.shapeA >= -1 && r.shapeB >= -1
                    && Int(r.shapeA) < shapeBodies.count && Int(r.shapeB) < shapeBodies.count
                    && r.normalAndFriction.w >= 0 && abs(simd_length_squared(r.normal) - 1) < 0.001
                    && [r.pointAAndThickness, r.pointBAndThickness, r.normalAndFriction].allSatisfy {
                        $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite
                    }
            })
        else { throw SteelConfigurationError.unsupported("invalid scene contact witness or body index") }
        let grouped = Dictionary(grouping: records, by: { Int($0.worldIndex) })
        let points = max(1, grouped.values.map(\.count).max() ?? 0)
        let n = dofCount / w
        let limit = min(Int(UInt32.max), solver.device.maxBufferLength / 4)
        // Check before multiplying. The Newton workspace contains two dense
        // K by K matrices and ten vectors per world, where K = 3 * points.
        guard points <= limit / w / 12 / n,
            points <= (limit / w / 3 / points - 10) / 6
        else {
            throw SteelConfigurationError.unsupported("contact block workspace exceeds device capacity")
        }
        let positions = resident.state.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = resident.state.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        func xyz(_ x: SIMD4<Float>) -> SIMD3<Float> { SIMD3(x.x, x.y, x.z) }
        var sites = Array(repeating: SteelBlockSite(), count: w * points)
        var keys = Array<SteelContactAnchorKey?>(repeating: nil, count: sites.count)
        var current = Array<SteelContactAnchor?>(repeating: nil, count: sites.count), previous = current
        let beta = solver.options.frictionAnchorBeta
        let materialAnchor: Float = solver.params(dt: dt, velocityPass: false).newtonFriction == 2 ? 1 : 0
        for world in 0..<w {
            let contacts = grouped[world] ?? []
            let multiplicity = Dictionary(grouping: contacts, by: { SIMD2($0.shapeA, $0.shapeB) })
            for (slot, r) in contacts.enumerated() {
                let i = world * points + slot
                let a = r.shapeA < 0 ? -1 : shapeBodies[Int(r.shapeA)]
                let b = r.shapeB < 0 ? -1 : shapeBodies[Int(r.shapeB)]
                func point(_ body: Int32, _ x: SIMD3<Float>, inverse: Bool = false) -> SIMD3<Float> {
                    guard body >= 0 else { return x }
                    let j = world * bodies + Int(body), q = simd_quatf(vector: rotations[j]), p = xyz(positions[j])
                    return inverse ? q.inverse.act(x - p) : p + q.act(x)
                }
                let normal = -r.normal
                let mid = (point(a, r.pointA) + point(b, r.pointB) + (r.thicknessB - r.thicknessA) * normal) * 0.5
                let key = SteelContactAnchorKey(world: r.worldIndex, a: r.shapeA, b: r.shapeB, feature: r.feature)
                let fresh = SteelContactAnchor(
                    localA: point(a, mid, inverse: true), localB: point(b, mid, inverse: true),
                    normal: normal, generation: history.generation, ordinal: i)
                let prev = history.contacts[key].flatMap { simd_dot($0.normal, normal) > 0.9 ? $0 : nil }
                let anchor = prev ?? fresh
                keys[i] = key
                current[i] = fresh
                previous[i] = prev
                sites[i].key = r.metadata
                sites[i].ids = SIMD4(a, b, prev == nil ? 0 : 1, 1)
                sites[i].a = r.pointAAndThickness
                sites[i].b = r.pointBAndThickness
                sites[i].normal = SIMD4(normal, solver.options.frictionEnabled ? r.friction : 0)
                for (side, shape) in [r.shapeA, r.shapeB].enumerated() where shapes.indices.contains(Int(shape)) {
                    let leaf = shapes[Int(shape)]
                    sites[i].radii[side] = leaf.isSphere ? leaf.radius : 0
                }
                sites[i].anchorA = SIMD4(anchor.localA, 0)
                sites[i].anchorB = SIMD4(anchor.localB, 0)
                // Split the barrier energy across the witnesses of a shape pair.
                let energy = barrierEnergy / Float(multiplicity[SIMD2(r.shapeA, r.shapeB)]!.count)
                sites[i].settings = SIMD4(energy, beta / dt, materialAnchor, 0)
            }
        }
        blocks = try SteelContactBlocks(
            solver: solver, library: library, sites: sites, keys: keys, current: current,
            lineage: previous, generation: history.generation, points: points, dt: dt)
        blockHistory = history
        if let b = blocks, batch, solver.device.argumentBuffersSupport == .tier2 {
            deferContactSolve = analyticSupportModes == nil && b.kernels.overlay == nil
        }
    }

    private struct ContactPackLayout {
        let points, shapes, pairs, stride: UInt32
        let energy, gain, materialAnchor, friction: Float
        let generation: UInt64
    }

    package func prepareDeviceContactBlocks(
        points: Int, history: SteelContactAnchorHistory, step: UInt64, dt: Float, batch: Bool
    ) throws {
        guard !pendingContactSolve, let library = blockLibrary else {
            throw SteelConfigurationError.unsupported("contact geometry recording required with no pending batch")
        }
        recorded = false
        if history.expectedStep != step { history.invalidate() }
        let worlds = Int(config.worlds)
        if history.deviceAnchors?.points != points {
            history.deviceAnchors = try SteelDeviceContactAnchors(device: solver.device, points: points, worlds: worlds)
        }
        history.generation += 1
        let b: SteelContactBlocks
        if let previous = blocks, let device = previous.deviceTape,
            device.anchors === history.deviceAnchors, previous.layout.dt == dt,
            previous.kernels.overlay == nil
        {
            try previous.prepareNextDeviceRecording(generation: history.generation)
            b = previous
        } else {
            b = try SteelContactBlocks(
                solver: solver, library: library, generation: history.generation, points: points, dt: dt,
                deviceAnchors: history.deviceAnchors)
            blocks = b
        }
        blockHistory = history
        deferContactSolve = batch && solver.device.argumentBuffersSupport == .tier2
            && analyticSupportModes == nil && b.kernels.overlay == nil
    }

    package func encodeDeviceContactBlocks(
        into command: MTLCommandBuffer, candidates: RigidContactMetalBatch, geometry: SteelDeviceContactGeometry
    ) throws {
        let storage = candidates.storage
        guard let b = blocks, let tape = b.deviceTape, let pairWorlds = storage.pairWorlds,
            storage.overflow == nil, let enc = command.makeComputeCommandEncoder()
        else { throw SteelMetalRunError.invalidContactBuffers("device contact tape requires a bounded candidate stream") }
        var layout = ContactPackLayout(
            points: b.layout.points, shapes: UInt32(geometry.count), pairs: UInt32(storage.pairCapacity),
            stride: UInt32(storage.contactStride), energy: barrierEnergy, gain: solver.options.frictionAnchorBeta / config.dt,
            materialAnchor: solver.params(dt: config.dt, velocityPass: false).newtonFriction == 2 ? 1 : 0,
            friction: solver.options.frictionEnabled ? 1 : 0, generation: b.generation)
        enc.setBytes(&layout, length: MemoryLayout<ContactPackLayout>.stride, index: 12)
        bind(enc, b.kernels.packSites,
            [candidates.header, pairWorlds, storage.pairContactCounts, storage.records, geometry.shapes,
             solver.bBodyQ, tape.anchors.buffer, b.sites, tape.fresh, tape.lineage, tape.invalid],
            Int(config.worlds) * 32, threadgroup: 32)
        enc.endEncoding()
    }

    package func discardRecording() {
        recorded = false
        deferContactSolve = false
        pendingContactSolve = false
        blocks?.scratch = nil
    }

    package func finishContactBlocks(step: UInt64) throws {
        guard let b = blocks, let history = blockHistory else { return }
        if !deferContactSolve { try checkContactResidual(b, history) }
        pendingContactSolve = deferContactSolve
        if deferContactSolve { recorded = false }
        if let tape = b.deviceTape {
            let invalid = UnsafeBufferPointer(
                start: tape.invalid.contents().assumingMemoryBound(to: UInt32.self), count: Int(config.worlds))
            if invalid.contains(1) {
                discardRecording()
                history.invalidate()
                throw SteelConfigurationError.unsupported("invalid or overflowing device contact candidates")
            }
            if !pendingContactSolve { b.scratch = nil }
            history.expectedStep = step
            return
        }
        let status = b.status.contents().assumingMemoryBound(to: Int32.self)
        history.contacts.removeAll(keepingCapacity: true)
        for (i, k) in b.keys.enumerated() {
            guard let k else { continue }
            if status[i] & 1 == 0 { b.lineage[i] = nil }
            if status[i] & 2 != 0, let fresh = b.current[i] {
                if status[i] & 1 != 0 && b.lineage[i] == nil {
                    // This hard anchor predates the recorded rollout.
                    history.contacts[k] = SteelContactAnchor(
                        localA: fresh.localA, localB: fresh.localB, normal: fresh.normal, generation: 0, ordinal: 0)
                } else {
                    history.contacts[k] = b.lineage[i] ?? fresh
                }
            }
        }
        if !pendingContactSolve { b.scratch = nil }
        history.expectedStep = step
    }

    private func checkContactResidual(_ b: SteelContactBlocks, _ history: SteelContactAnchorHistory) throws {
        let residual = UnsafeBufferPointer(
            start: b.errors.contents().assumingMemoryBound(to: Float.self), count: Int(config.worlds))
        guard residual.allSatisfy({ $0.isFinite }) else {
            recorded = false
            history.invalidate()
            throw SteelConfigurationError.unsupported("conditional Coulomb solve failed, residual \(Array(residual))")
        }
        if residual.contains(where: { $0.sign == .minus }) { history.reportDamping() }
    }

    /// Finish independent contact linearizations from a closed-loop rollout in one GPU submission.
    package static func finishBatch(_ tapes: [SteelBackwardTape]) throws {
        guard let first = tapes.first, tapes.allSatisfy({ $0.resident === first.resident }),
            Set(tapes.map(ObjectIdentifier.init)).count == tapes.count
        else {
            throw SteelConfigurationError.unsupported("a backward batch requires distinct tapes from one simulator")
        }
        let pending = tapes.filter { $0.pendingContactSolve }
        guard !pending.isEmpty else { return }
        // A failed submission invalidates every pending output while keeping the tapes reusable.
        var success = false
        defer {
            for t in pending {
                t.pendingContactSolve = false
                t.deferContactSolve = false
                t.recorded = success
                t.blocks?.scratch = nil
            }
        }
        let solver = first.solver
        var entries: [SteelContactBatchEntry] = []
        var resources: [MTLResource] = []
        for t in pending {
            let b = t.blocks!, active = t.freeMotion!.active, scratch = b.scratch!
            entries.append(
                SteelContactBatchEntry(
                    basis: b.basis.gpuAddress, sites: b.sites.gpuAddress, bias: b.bias.gpuAddress,
                    scratch: scratch.gpuAddress, errors: b.errors.gpuAddress, anchors: b.anchorResponse.gpuAddress,
                    active: active.gpuAddress, rigid: t.rigidDrift?.columns.gpuAddress ?? 0,
                    layout: b.layout, rigidRotations: t.rigidRotationCount))
            if let rigid = t.rigidDrift { resources.append(rigid.columns) }
            resources.append(contentsOf: [b.basis, b.sites, b.bias, scratch, b.errors, b.anchorResponse, active])
        }
        guard
            let table = entries.withUnsafeBytes({ bytes in
                solver.device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
            }), let command = solver.queue.makeCommandBuffer(), let enc = command.makeComputeCommandEncoder()
        else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let kernels = pending[0].blocks!.kernels
        var worlds = first.config.worlds
        let systems = pending.count * Int(worlds)
        enc.useResources(resources, usage: [.read, .write])
        enc.setBuffer(table, offset: 0, index: 0)
        enc.setBytes(&worlds, length: 4, index: 1)
        solver.dispatch(enc, kernels.batchSolve, threads: systems * 32, threadgroup: 32)
        enc.memoryBarrier(scope: .buffers)
        solver.dispatch(enc, kernels.batchAnchors, threads: systems * 32, threadgroup: 32)
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "batched contact pullback failed")
        }
        for t in pending { try t.checkContactResidual(t.blocks!, t.blockHistory!) }
        success = true
    }

    private func captureBlocks(
        _ enc: MTLComputeCommandEncoder, _ b: SteelContactBlocks, _ free: FreeMotion, _ capture: ContactCapture, positionVelocity: MTLBuffer
    ) {
        var l = b.layout, stride = UInt32(solver.rowStride)
        let m = solver.bModel, worlds = Int(config.worlds), points = Int(l.points)
        enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 9)
        observedRows(enc, at: 5)
        let params = solver.params(dt: config.dt, velocityPass: false)
        let regularization =
            positionVelocity === solver.bVOut && solver.options.frictionModel.coupledMode == 0
            ? params.contactRegularization : 0
        var compliance = SIMD2(regularization, params.cfm)
        enc.setBuffer(solver.bRowDiag, offset: 0, index: 10)
        enc.setBuffer(solver.bRowSolveAux, offset: 0, index: 11)
        enc.setBytes(&compliance, length: 8, index: 12)
        enc.setBuffer(solver.bRowLambda, offset: 0, index: 13)
        enc.setBuffer(solver.bRowParent, offset: 0, index: 14)
        enc.setBuffer(solver.bFrictionPatches, offset: 0, index: 6)
        enc.setBuffer(b.status, offset: 0, index: 7)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 8)
        bind(
            enc, b.kernels.anchorStatus, [b.sites, solver.bRowCount, solver.bRowType, solver.bRowBlockMeta],
            worlds * points)
        if let tape = b.deviceTape {
            enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 5)
            bind(enc, b.kernels.retainAnchors, [b.status, tape.fresh, tape.lineage, tape.anchors.buffer], worlds * points)
        }
        enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 12)
        bind(
            enc, b.kernels.witnesses,
            [
                b.sites, solver.bBodyQ, solver.bArtOrigin, m["jointArticulation"]!, m["bodyJoint"]!,
                m["jointAncestor"]!, m["jointQdStart"]!, solver.bJointS, b.basis, b.geometry, b.birth,
            ], worlds * points)
        enc.setBytes(&stride, length: 4, index: 10)
        bind(
            enc, b.kernels.incident,
            [
                solver.bRowCount, solver.bRowType, solver.bRowBlockMeta, solver.bRowJ, solver.bRowLambda,
                free.effective, free.active, solver.bVOut, b.incidentVelocity,
            ], worlds * b.kernels.incidentLanes, threadgroup: b.kernels.incidentLanes == 1 ? 0 : 32)
        enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 7)
        bind(
            enc, b.kernels.responses, [b.basis, free.effective, free.active, b.incidentVelocity, b.sites, b.bias],
            worlds * 3 * points)
        enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 6)
        if deferContactSolve {
            bind(enc, b.kernels.headers, [b.sites, b.basis], worlds)
        } else {
            let solveBuffers = [b.basis, b.sites, b.bias, b.scratch!, b.errors]
            bind(enc, b.kernels.solve, solveBuffers, worlds * 32, threadgroup: 32)
        }
        if let geo = geometry {
            enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 12)
            enc.setBuffer(free.columns, offset: 0, index: 13)
            enc.setBuffer(geo.radius, offset: 0, index: 14)
            bind(
                enc, b.kernels.velocityColumns,
                [
                    free.tree, solver.bBodyQ, solver.bBodyComWorld, m["jointXc"]!, m["bodyCom"]!,
                    solver.bJointS, solver.bVOut, geo.bodyJoint, b.sites, b.geometry, b.basis,
                ], dofCount)
        }
        if let modes = analyticSupportModes {
            enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 5)
            bind(enc, b.kernels.modeKernel, [b.sites, b.basis, capture.sites, modes.output], worlds * 12)
        }
        if let overlay = b.kernels.overlay, let geo = geometry, let rows = contactRows {
            enc.setBytes(&l, length: MemoryLayout<SteelBlockLayout>.stride, index: 9)
            bind(
                enc, overlay,
                [solver.bRowCount, solver.bRowType, rows.basis, geo.slopes, b.basis, b.geometry, b.sites, b.errors],
                worlds)
            if let modes = analyticSupportModes {
                // For angular contacts the measured columns must replace the
                // same coupled hard constraints used by the nominal tape.
                observedRows(enc, at: 5)
                var extendedOnly: UInt32 = 1
                enc.setBytes(&extendedOnly, length: 4, index: 6)
                enc.setBuffer(b.basis, offset: 0, index: 7)
                var capacity = b.layout.slots
                enc.setBytes(&capacity, length: 4, index: 8)
                bind(enc, modes.pipeline, [rows.basis, geo.sources, capture.sites, modes.output], worlds * 12)
            }
        }
    }

    package func copyAnchorLineage(
        _ generation: inout UInt64, _ origins: UnsafeMutableBufferPointer<UInt64>,
        _ indices: UnsafeMutableBufferPointer<Int32>
    ) throws {
        if recorded, !requiresContactBlocks, origins.isEmpty, indices.isEmpty {
            generation = endpointGeneration
            return
        }
        guard recorded, let b = blocks, origins.count == Int(config.worlds * b.layout.points),
            indices.count == origins.count
        else {
            throw SteelConfigurationError.unsupported("incorrect anchor lineage shape or missing recording")
        }
        generation = b.generation
        if let tape = b.deviceTape {
            let anchors = tape.lineage.contents().assumingMemoryBound(to: SteelDeviceContactAnchor.self)
            for i in origins.indices {
                origins[i] = anchors[i].generation
                indices[i] = anchors[i].ordinal
            }
            return
        }
        for i in origins.indices {
            origins[i] = b.lineage[i]?.generation ?? 0
            indices[i] = Int32(b.lineage[i]?.ordinal ?? 0)
        }
    }

    /// Projected normal impulse [N s] accumulated from realized substeps.
    /// A foot with multiple probes divides its load evenly between them.
    public func copyNormalImpulses(to output: UnsafeMutableBufferPointer<Float>) throws {
        guard recorded, output.count == siteCount else {
            throw SteelConfigurationError.unsupported("expected a recorded impulse per world and probe")
        }
        guard let capture = contactCapture else { return } // Endpoint-only tapes contain zero probes.
        let data = capture.samples.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<siteCount { output[i] = data[16 * i + 8] }
    }

    package var anchorPointCount: UInt32 { blocks?.layout.points ?? 0 }
    public var contactRowCapacity: UInt32 { requiresContactBlocks ? (blocks?.layout.slots ?? config.maxRows) : 0 }

    package func copyContactResiduals(to output: UnsafeMutableBufferPointer<Float>) throws {
        if recorded, !requiresContactBlocks, output.count == Int(config.worlds) {
            // No auxiliary nonlinear contact solve was requested.
            output.initialize(repeating: 0)
            return
        }
        guard recorded, let b = blocks, output.count == Int(config.worlds) else {
            throw SteelConfigurationError.unsupported("expected one residual per world on a completed contact tape")
        }
        output.baseAddress!.update(from: b.errors.contents().assumingMemoryBound(to: Float.self), count: output.count)
    }

    /// Borrowed buffers for a recorded interval, valid until the tape is recorded again.
    package func recordedBuffer(_ kind: SteelBackwardBuffer) throws -> MTLBuffer {
        let buffer: MTLBuffer? = switch kind {
        case .factors: contactCapture?.factors
        case .probeJacobian: contactCapture?.jacobian
        case .probeSamples: contactCapture?.samples
        case .driveGains: contactCapture?.gains
        case .freeColumns: freeMotion?.columns
        case .effectiveMass: freeMotion?.effective
        case .activeDrives: freeMotion?.active
        case .rootQuaternions: groupedRoot?.pose
        case .supportModes: analyticSupportModes?.output
        case .contactBasis: blocks?.basis
        case .contactGeometry: blocks?.geometry
        case .anchorBirth: blocks?.birth
        case .anchorResponse: blocks?.anchorResponse
        case .rigidDrift: rigidDrift?.columns
        case .constraintResponse: stepResponse
        case .impulseHistoryTransport: stepHistory?.transport
        case .impulseHistoryInputs: stepHistory?.inputs
            case .executedResponse:
                if recorded, let executedResponse, let constraintSolution {
                    try executedResponse.columns(solver, constraintSolution)
                } else {
                    nil
                }
            }
        guard recorded, let buffer else {
            throw SteelConfigurationError.unsupported("expected a recorded tape buffer: \(kind)")
        }
        return buffer
    }

    /// Transpose a contiguous hard rollout, including the finite position and
    /// terminal impulses that the next substep actually accepted. Bound the number
    /// of live workspaces while the CPU encodes ahead of GPU execution.
    package static func pullEndpoints(
        _ tapes: [SteelBackwardTape], seeds: MTLBuffer, results: [MTLBuffer],
        residuals: UnsafeMutableBufferPointer<Float>? = nil
    ) throws -> [Double] {
        let cursor = try ReverseCursor(tapes)
        return try cursor.pull(start: 0, seeds: seeds, results: results, residuals: residuals)
    }

    /// A reverse traversal may pause at a policy decision to add its reward and
    /// feedback cotangent. Keep contact impulses and anchor sensitivities
    /// alive across the pause just as in an uninterrupted endpoint pullback.
    package final class ReverseCursor {
        private let tapes: [SteelBackwardTape]
        private let generation: UInt64
        private var end: Int
        private var stored: SteelConstraintSolutionTape.StoredContactState?

        package init(_ tapes: [SteelBackwardTape]) throws {
            guard let first = tapes.first,
                tapes.allSatisfy({ $0.recorded && !$0.requiresContactBlocks && $0.resident === first.resident }),
                zip(tapes, tapes.dropFirst()).allSatisfy({ $1.endpointGeneration == $0.endpointGeneration + 1 })
            else { throw SteelConfigurationError.unsupported("expected consecutive endpoint tapes from one simulator") }
            self.tapes = tapes
            generation = first.endpointGeneration
            end = tapes.count
        }

        package func pull(
            start: Int, seeds: MTLBuffer, results: [MTLBuffer], seedOffset: Int = 0, resultStride: Int = 0,
            residuals: UnsafeMutableBufferPointer<Float>? = nil
        ) throws -> [Double] {
            guard start >= 0, start < end, results.count == end - start,
                (max(0, start - 1)..<end).allSatisfy({ i in
                    tapes[i].recorded && tapes[i].endpointGeneration == generation + UInt64(i)
                })
            else { throw SteelConfigurationError.unsupported("expected the next unchanged reverse interval") }
            let solver = tapes[start].solver
            let diagnosticBytes = solver.model.worldCount * MemoryLayout<SIMD4<Float>>.stride
            let worldSteps = results.count * solver.model.worldCount
            let fields = residuals?.count == 5 * worldSteps ? 5 : 4
            let diagnostics = try residuals.map { out -> MTLBuffer in
                guard out.count == worldSteps * fields else {
                    throw SteelConfigurationError.unsupported("expected four residuals and an optional roundoff flag per substep and world")
                }
                guard let b = solver.device.makeBuffer(length: diagnosticBytes, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "solve residuals", bytes: diagnosticBytes)
                }
                return b
            }
            var elapsed = [Double](repeating: 0, count: results.count)
            var pending: [(Int, MTLCommandBuffer, SteelExecutedStepResponse)] = []
            // Residual readback reuses one shared buffer. Otherwise the next step
            // depends only on GPU writes ordered by this solver's command queue.
            let depth = diagnostics == nil ? 2 : 1
            func completeOldest() throws {
                let (i, command, response) = pending.removeFirst()
                command.waitUntilCompleted()
                guard command.status == .completed else {
                    throw SteelMetalRunError.executionFailed(
                        status: Int(command.status.rawValue),
                        message: command.error?.localizedDescription ?? "endpoint sequence pullback failed")
                }
                try response.validate()
                if let out = residuals?.baseAddress, let diagnostics {
                    let samples = diagnostics.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                    for world in 0..<solver.model.worldCount {
                        let v = samples[world], row = out.advanced(by: (i * solver.model.worldCount + world) * fields)
                        row[0] = v.x
                        row[1] = v.y
                        row[2] = v.z
                        row[3] = abs(v.w)
                        if fields == 5 { row[4] = v.w.sign == .minus ? 1 : 0 }
                    }
                }
                elapsed[i] = command.gpuEndTime - command.gpuStartTime
            }
            defer { for (_, command, _) in pending { command.waitUntilCompleted() } }
            let upper = end
            end = -1 // A failed GPU solve may already have transferred some history.
            for i in (start..<upper).reversed() {
                let local = i - start
                if pending.count == depth { try completeOldest() }
                let t = tapes[i]
                guard let response = t.executedResponse, let solution = t.constraintSolution,
                    let command = solver.queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
                else { throw SteelMetalRunError.commandEncoderUnavailable }
                do {
                    if let diagnostics { memset(diagnostics.contents(), 0, diagnosticBytes) }
                    let initial = try response.encode(
                        solver, solution, encoder: encoder,
                        inputs: i + 1 == upper ? seeds : results[local + 1], output: results[local],
                        inputOffset: i + 1 == upper ? seedOffset : (local + 1) * resultStride,
                        outputOffset: local * resultStride, command: command, stored: stored, diagnostics: diagnostics)
                    if i > 0, let old = tapes[i - 1].constraintSolution {
                        stored = try solution.transferContactHistory(
                            solver, to: old, encoder: encoder, incoming: initial.impulses, targets: initial.targets,
                            future: stored?.anchors)
                    }
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                command.commit()
                pending.append((local, command, response))
            }
            while !pending.isEmpty { try completeOldest() }
            end = start
            return elapsed
        }
    }

    /// World-major float32 within each plane. Seeds are (tangent pose, velocity)
    /// and optional normal impulses per probe. Outputs are (tangent pose, velocity,
    /// position target, velocity target, torque). Caller owns the command and buffers.
    public func encodeBackward(
        into enc: MTLComputeCommandEncoder, stateSeeds: MTLBuffer,
        normalImpulseSeeds: MTLBuffer, gradients: MTLBuffer
    ) throws {
        try encodeBackward(
            into: enc, stateSeeds: stateSeeds, normalImpulseSeeds: normalImpulseSeeds,
            gradients: gradients, command: nil)
    }

    package func encodeBackward(
        into enc: MTLComputeCommandEncoder, stateSeeds: MTLBuffer, normalImpulseSeeds: MTLBuffer,
        gradients: MTLBuffer, command: MTLCommandBuffer?
    ) throws {
        guard recorded, stateSeeds.length >= 8 * dofCount, gradients.length >= 20 * dofCount,
            normalImpulseSeeds.length >= 4 * siteCount,
            [stateSeeds, normalImpulseSeeds, gradients].allSatisfy({ $0.device.registryID == solver.device.registryID }
            ),
            stateSeeds !== gradients, normalImpulseSeeds !== gradients
        else {
            throw SteelConfigurationError.unsupported(
                "tape requires a completed recording and distinct, correctly sized Metal buffers")
        }
        if let executedResponse, let constraintSolution {
            try executedResponse.encode(
                solver, constraintSolution, encoder: enc, inputs: stateSeeds, output: gradients, command: command)
            return
        }
        guard let capture = contactCapture, let free = freeMotion,
            let pipeline = geometry?.backward ?? contactRows?.backward
        else { throw SteelConfigurationError.unsupported("missing contact backward recording") }
        let hardRows = config.maxRows
        config.maxRows = contactRowCapacity
        defer { config.maxRows = hardRows }
        bind(
            enc, pipeline,
            [capture.factors, capture.jacobian, capture.samples, capture.gains, stateSeeds, normalImpulseSeeds, gradients]
                + [free.columns, free.effective, free.active]
                + (contactRows.map { [blocks?.basis ?? $0.basis] } ?? [])
                + (geometry.map {
                    [blocks?.geometry ?? $0.slopes, rigidDrift?.columns ?? capture.gains, stepResponse ?? capture.gains]
                } ?? []),
            Int(config.worlds))
    }
}
