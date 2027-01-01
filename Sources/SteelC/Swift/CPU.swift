// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Collision
import Foundation
import Metal
import Scene
import Solver
import SolverTools
import simd

/// Lazily cached Metal command queue helper for reading non-shared `MTLBuffer`s on the CPU backend.
final class SteelMTLReadbackHelper {
    let device: MTLDevice
    private var cachedQueue: MTLCommandQueue?

    init(device: MTLDevice) {
        self.device = device
    }

    private func commandQueue() throws -> MTLCommandQueue {
        if let queue = cachedQueue { return queue }
        guard let queue = device.makeCommandQueue() else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot create Metal command queue for buffer readback")
        }
        cachedQueue = queue
        return queue
    }

    /// Copy `bytes` from `buffer` at `offset` into `destination` (safe for aliasing/overlapping memory).
    func copy(from buffer: MTLBuffer, offset: Int, to destination: UnsafeMutableRawPointer, bytes: Int) throws {
        guard bytes > 0 else { return }
        if buffer.storageMode == .shared {
            let src = buffer.contents().advanced(by: offset)
            if src != destination {
                memmove(destination, src, bytes)
            }
            return
        }
        let queue = try commandQueue()
        guard let staging = device.makeBuffer(length: bytes, options: .storageModeShared),
              let cmd = queue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder()
        else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot read device buffer")
        }
        blit.copy(from: buffer, sourceOffset: offset, to: staging, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let error = cmd.error { throw error }
        memmove(destination, staging.contents(), bytes)
    }

    /// Read `count` Float32 elements from `buffer` at `offset`.
    func readFloats(from buffer: MTLBuffer, offset: Int, count: Int) throws -> [Float] {
        let bytes = count * MemoryLayout<Float>.stride
        guard buffer.device.registryID == device.registryID, offset >= 0, offset % 4 == 0,
              bytes <= buffer.length, offset <= buffer.length - bytes
        else {
            throw SteelCError.invalid("device state buffer range is invalid")
        }
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        try out.withUnsafeMutableBytes { dst in
            try copy(from: buffer, offset: offset, to: dst.baseAddress!, bytes: bytes)
        }
        return out
    }
}

/// Shared-memory buffer backing CPU simulation views. Uses a shared `MTLBuffer` when a Metal
/// device is available so `.numpy()`, `.mlx()`, and `__dlpack__` all work zero-copy on unified
/// memory, and falls back to 16-byte aligned host memory on headless non-Metal hosts.
private final class CPUBufferStorage {
    let mtlBuffer: MTLBuffer?
    let pointer: UnsafeMutableRawPointer
    let byteLength: Int
    private let ownsAllocation: Bool

    init(floatCount: Int, device: MTLDevice?) throws {
        let bytes = max(floatCount, 1) * MemoryLayout<Float>.stride
        self.byteLength = bytes
        if let device {
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate shared CPU state buffer")
            }
            memset(buf.contents(), 0, bytes)
            self.mtlBuffer = buf
            self.pointer = buf.contents()
            self.ownsAllocation = false
        } else {
            let raw = UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: 16)
            raw.initializeMemory(as: UInt8.self, repeating: 0, count: bytes)
            self.mtlBuffer = nil
            self.pointer = raw
            self.ownsAllocation = true
        }
    }

    deinit {
        if ownsAllocation {
            pointer.deallocate()
        }
    }

    var floats: UnsafeMutablePointer<Float> {
        pointer.assumingMemoryBound(to: Float.self)
    }
}

/// Snapshot captured from a `SteelCPUSimulation`.
final class SteelCPUSnapshot {
    weak var owner: SteelCPUSimulation?
    let worlds: [Int]
    let refSnapshot: SteelRefWorldSnapshot
    let status: [UInt8]
    let isolatedSnapshots: [Int: (q: [Float], qd: [Float])]

    init(
        owner: SteelCPUSimulation,
        worlds: [Int],
        refSnapshot: SteelRefWorldSnapshot,
        status: [UInt8],
        isolatedSnapshots: [Int: (q: [Float], qd: [Float])]
    ) {
        self.owner = owner
        self.worlds = worlds
        self.refSnapshot = refSnapshot
        self.status = status
        self.isolatedSnapshots = isolatedSnapshots
    }
}

private struct CPUExternalCollision {
    let producer: RigidContactCPUProducer
    let bodyTargets: [Int]
    var contactCapacity: Int
    let pairBudget: Int?
}

/// Adapts the C/C++20 `SteelRef` CPU reference solver (`SteelCPUSolver`) to the shared C ABI
/// buffer layout, mirroring `SteelColoredSimulation` with zero-copy unified-memory buffers.
final class SteelCPUSimulation {
    let solver: SteelCPUSolver
    let worlds: Int
    let coordsPerWorld: Int
    let dofsPerWorld: Int
    let linksPerWorld: Int
    let dt: Float
    let failurePolicy: SteelResidentFailurePolicy
    let contacts: steel_contacts
    let device: MTLDevice?

    private let readback: SteelMTLReadbackHelper?
    private let observables: SteelObservables
    private var externalCollision: CPUExternalCollision?
    private var state: SteelState
    private var resetState: SteelState
    private(set) var status: [UInt8]
    private(set) var substepCount: UInt64 = 0
    private(set) var lastStepUsedCompiled: Bool = false
    var readsBodyWrenches: Bool = false

    /// Sticky per-world + global external-contact overflow flags (OR'd with solver row overflow).
    private var stickyExternalOverflow: [Bool]
    /// Frozen/NaN published state for worlds isolated under `.isolate`, while working `state` stays finite.
    private var isolatedSnapshots: [Int: (q: [Float], qd: [Float])] = [:]
    /// Caller-requested articulation activity vs currently applied solver activity (when worlds are suppressed).
    private var userArticulationActive: [Bool]
    private var appliedArticulationActive: [Bool]
    /// Whole-world activity mask applied via `setWorldActive` on models with mimics/closures.
    private var appliedWorldActive: [Bool]

    private let coordinatesStorage: CPUBufferStorage
    private let velocitiesStorage: CPUBufferStorage
    private let controlsStorage: CPUBufferStorage
    private let bodyPositionsStorage: CPUBufferStorage
    private let bodyRotationsStorage: CPUBufferStorage
    private let parentWrenchesStorage: CPUBufferStorage?

    var model: SteelModel { solver.model }
    var time: Double { state.time }
    private var supportsRuntimeActivity: Bool {
        model.closureBodyA.isEmpty && model.mimicConstraints.isEmpty
    }

    init(
        model: SteelModel,
        options: SteelOptions,
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity,
        worlds: Int,
        dt: Float,
        failurePolicy: SteelResidentFailurePolicy,
        contacts: steel_contacts,
        principalRotations: [Quat] = [],
        externalProducer: RigidContactCPUProducer? = nil,
        bodyTargets: [Int] = [],
        collisionPairBudget: Int? = nil,
        device: MTLDevice?
    ) throws {
        if options.observables.contains(.bodyParentForce) && !model.closureBodyA.isEmpty {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "body_parent_f is not supported on models with loop closures")
        }
        let contactStorage: SteelContactStorage = externalProducer != nil ? .externalOnly : .compatible
        let cpuSolver = try SteelCPUSolver(
            model: model,
            options: options,
            configuration: configuration,
            capacity: capacity,
            contactStorage: contactStorage,
            authoredBodyRotations: principalRotations)
        self.solver = cpuSolver
        self.worlds = worlds
        self.coordsPerWorld = cpuSolver.model.coordCount / worlds
        self.dofsPerWorld = cpuSolver.model.dofCount / worlds
        self.linksPerWorld = cpuSolver.model.bodyCount / worlds
        self.dt = dt
        self.failurePolicy = failurePolicy
        self.contacts = contacts
        self.device = device
        self.readback = device.map(SteelMTLReadbackHelper.init)
        self.observables = options.observables
        if let externalProducer {
            let pairLimit = collisionPairBudget ?? (capacity.maxContactPairsPerWorld * worlds)
            let cap = max(pairLimit * 8, 64)
            self.externalCollision = CPUExternalCollision(
                producer: externalProducer,
                bodyTargets: bodyTargets,
                contactCapacity: cap,
                pairBudget: collisionPairBudget)
        } else {
            self.externalCollision = nil
        }

        let initial = SteelState(model: cpuSolver.model)
        self.state = initial
        self.resetState = initial
        self.status = Array(repeating: 0, count: worlds)
        self.stickyExternalOverflow = Array(repeating: false, count: worlds + 1)
        let allActive = Array(repeating: true, count: cpuSolver.model.articulationCount)
        self.userArticulationActive = allActive
        self.appliedArticulationActive = allActive
        self.appliedWorldActive = Array(repeating: true, count: worlds)

        self.coordinatesStorage = try CPUBufferStorage(floatCount: worlds * coordsPerWorld, device: device)
        self.velocitiesStorage = try CPUBufferStorage(floatCount: worlds * dofsPerWorld, device: device)
        self.controlsStorage = try CPUBufferStorage(
            floatCount: 3 * worlds * dofsPerWorld + 6 * worlds * linksPerWorld,
            device: device)
        self.bodyPositionsStorage = try CPUBufferStorage(floatCount: 4 * worlds * linksPerWorld, device: device)
        self.bodyRotationsStorage = try CPUBufferStorage(floatCount: 4 * worlds * linksPerWorld, device: device)
        if options.observables.contains(.bodyParentForce) {
            self.parentWrenchesStorage = try CPUBufferStorage(floatCount: 6 * worlds * linksPerWorld, device: device)
        } else {
            self.parentWrenchesStorage = nil
        }

        let totalDofs = worlds * dofsPerWorld
        let ctrl = controlsStorage.floats
        Self.write(state.targetPos, to: ctrl)
        Self.write(state.targetVel, to: ctrl + totalDofs)
        Self.write(state.appliedTau, to: ctrl + 2 * totalDofs)

        publish(includeParentWrenches: false)
    }

    // MARK: - External CPU Collision Pipelines

    static func makeExternalPipeline(
        builder: SteelCollisionGeometry,
        worlds: Int,
        dt: Float,
        margin: Float,
        linkFriction: [Float]?
    ) throws -> (
        producer: RigidContactCPUProducer,
        bodyTargets: [Int],
        contactBodyOfShape: [Int32],
        patchLeaves: [SteelContactPatchLeaf]
    ) {
        let built = SteelCollisionSceneData(
            builder: builder, worlds: worlds, dt: dt, margin: margin,
            linkFriction: linkFriction, name: "steel-c-cpu")
        let producer = try mapCollisionProducerError {
            let p = try RigidContactCPUProducer(scene: built.scene, filter: built.filter)
            try p.configureRigidContactExport(
                shapes: built.identities,
                worldOrigins: Array(repeating: .zero, count: worlds))
            return p
        }
        return (producer, built.bodyTargets, built.contactBodyOfShape, built.patchLeaves)
    }

    static func makeExternalPipeline(
        binding: RigidContactBinding,
        linkFriction: [Float]?
    ) throws -> (producer: RigidContactCPUProducer, bodyTargets: [Int]) {
        let scene = SteelCollisionSceneData.sceneWithLinkFriction(from: binding, linkFriction: linkFriction)
        let producer = try mapCollisionProducerError {
            let p = try RigidContactCPUProducer(scene: scene, filter: binding.filter)
            if let identities = binding.identities {
                try p.configureRigidContactExport(shapes: identities, worldOrigins: binding.worldOrigins)
            }
            return p
        }
        return (producer, binding.bodyTargets)
    }

    // MARK: - Buffer Views & Bound Input Copy

    func rawView(
        _ id: Int
    ) throws -> (data: UnsafeMutableRawPointer, mtlBuffer: MTLBuffer?, offset: Int, shape: [Int], writable: Bool) {
        let dofBlock = worlds * dofsPerWorld * MemoryLayout<Float>.stride
        switch id {
        case STEEL_BUFFER_JOINT_Q:
            return (
                coordinatesStorage.pointer, coordinatesStorage.mtlBuffer, 0,
                [worlds, coordsPerWorld], false)
        case STEEL_BUFFER_JOINT_QD:
            return (
                velocitiesStorage.pointer, velocitiesStorage.mtlBuffer, 0,
                [worlds, dofsPerWorld], false)
        case STEEL_BUFFER_TARGET_POS:
            return (
                controlsStorage.pointer, controlsStorage.mtlBuffer, 0,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_TARGET_VEL:
            return (
                controlsStorage.pointer.advanced(by: dofBlock), controlsStorage.mtlBuffer, dofBlock,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_JOINT_TORQUE:
            return (
                controlsStorage.pointer.advanced(by: 2 * dofBlock), controlsStorage.mtlBuffer, 2 * dofBlock,
                [worlds, dofsPerWorld], true)
        case STEEL_BUFFER_BODY_POSITION:
            return (
                bodyPositionsStorage.pointer, bodyPositionsStorage.mtlBuffer, 0,
                [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_ROTATION:
            return (
                bodyRotationsStorage.pointer, bodyRotationsStorage.mtlBuffer, 0,
                [worlds, linksPerWorld, 4], false)
        case STEEL_BUFFER_BODY_WRENCH:
            readsBodyWrenches = true
            return (
                controlsStorage.pointer.advanced(by: 3 * dofBlock), controlsStorage.mtlBuffer, 3 * dofBlock,
                [worlds, linksPerWorld, 6], true)
        case STEEL_BUFFER_BODY_PARENT_F:
            guard observables.contains(.bodyParentForce), let pw = parentWrenchesStorage else {
                throw SteelCError.invalid("body_parent_f was not requested at construction")
            }
            return (pw.pointer, pw.mtlBuffer, 0, [worlds, linksPerWorld, 6], false)
        default:
            throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }

    func mtlView(_ id: Int) throws -> (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool) {
        let v = try rawView(id)
        guard let buf = v.mtlBuffer else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "Metal buffer view is unavailable without a Metal device")
        }
        return (buf, v.offset, v.shape, v.writable)
    }

    func copyBoundInput(
        from buffer: MTLBuffer,
        offset: Int,
        to destination: UnsafeMutableRawPointer,
        bytes: Int
    ) throws {
        guard let readback else {
            throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot read bound device input without a Metal device")
        }
        try readback.copy(from: buffer, offset: offset, to: destination, bytes: bytes)
    }

    // MARK: - Stepping

    @discardableResult
    func step(substeps: Int) throws -> Int {
        guard substeps >= 1 else {
            throw SteelCError.invalid("substeps must be at least 1")
        }
        if failurePolicy == .strict && status.contains(where: { $0 & UInt8(STEEL_WORLD_FAILED) != 0 }) {
            throw SteelCError(Int32(STEEL_ERROR_SIM_FAILED), "restore failed worlds before stepping again")
        }

        for w in 0..<worlds {
            status[w] &= UInt8(STEEL_WORLD_FAILED)
        }

        let ctrl = controlsStorage.floats
        let totalDofs = worlds * dofsPerWorld
        if totalDofs > 0 {
            state.targetPos = Array(UnsafeBufferPointer(start: ctrl, count: totalDofs))
            state.targetVel = Array(UnsafeBufferPointer(start: ctrl + totalDofs, count: totalDofs))
            state.appliedTau = Array(UnsafeBufferPointer(start: ctrl + 2 * totalDofs, count: totalDofs))
        }
        if readsBodyWrenches {
            let wrenchFloats = 6 * worlds * linksPerWorld
            state.bodyWrenches = wrenchFloats > 0
                ? Array(UnsafeBufferPointer(start: ctrl + 3 * totalDofs, count: wrenchFloats))
                : []
        } else {
            state.bodyWrenches = []
        }

        var suppressedWorlds = Set(isolatedSnapshots.keys)
        var pendingAutoResetWorlds = Set<Int>()

        // Detect non-finite control inputs per world before calling into SteelRef validation.
        let badControlWorlds = nonFiniteControlWorlds(excluding: suppressedWorlds)
        if !badControlWorlds.isEmpty {
            switch failurePolicy {
            case .strict:
                lastStepUsedCompiled = false
                for w in badControlWorlds {
                    status[w] |= UInt8(STEEL_WORLD_FAILED) | UInt8(STEEL_WORLD_LAST_NON_FINITE)
                }
                publish(includeParentWrenches: false)
                throw SteelStepError.nonFiniteState
            case .isolate:
                for w in badControlWorlds {
                    status[w] |= UInt8(STEEL_WORLD_FAILED) | UInt8(STEEL_WORLD_LAST_NON_FINITE)
                    isolatedSnapshots[w] = (
                        q: Array(repeating: Float.nan, count: coordsPerWorld),
                        qd: Array(repeating: Float.nan, count: dofsPerWorld))
                    suppressedWorlds.insert(w)
                }
            case .autoReset:
                for w in badControlWorlds {
                    status[w] = (status[w] & ~UInt8(STEEL_WORLD_FAILED)) | UInt8(STEEL_WORLD_LAST_NON_FINITE)
                    pendingAutoResetWorlds.insert(w)
                    suppressedWorlds.insert(w)
                }
            }
        }

        for w in suppressedWorlds {
            sanitizeWorkingWorld(w, resetPose: true)
        }
        syncEffectiveActivity(suppressed: suppressedWorlds)

        var completed = 0
        var usedCompiled = false
        for _ in 0..<substeps {
            let substepStartTime = state.time
            if suppressedWorlds.count >= worlds {
                state.time = substepStartTime + Double(dt)
                completed += 1
                substepCount += 1
                continue
            }

            let compiledActive = solver.hasCompiledHooks
            if failurePolicy == .strict {
                do {
                    if let ext = externalCollision {
                        let poses = solver.bodyPoseStream(state, sceneBodyOfSteelBody: ext.bodyTargets)
                        let stream = try detectExternalContacts(poses: poses)
                        if stream.candidateCount > stream.count {
                            throw SteelContactStreamError.capacityExceeded(
                                demanded: stream.candidateCount, emitted: stream.count)
                        }
                        if let budget = ext.pairBudget {
                            let pairs = Self.countDistinctPairs(in: stream)
                            if pairs > budget {
                                throw SteelCError(
                                    Int32(STEEL_ERROR_CAPACITY),
                                    "\(pairs) pairs with contacts exceed the collision producer capacity \(budget)")
                            }
                        }
                        try solver.step(&state, contacts: stream, dt: dt)
                    } else {
                        try solver.stepChecked(&state, dt: dt)
                    }
                    completed += 1
                    substepCount += 1
                    if compiledActive && solver.hasCompiledHooks {
                        usedCompiled = true
                    }
                } catch let error as SteelStepError {
                    switch error {
                    case .rowCapacityExceeded(let usage):
                        let bad = activeFailingWorlds(
                            usage.enumerated().compactMap { w, u in (w < worlds && u.overflowed) ? w : nil },
                            excluding: suppressedWorlds)
                        try failStrict(
                            worlds: bad, lastBit: UInt8(STEEL_WORLD_LAST_CAPACITY),
                            restoreTime: substepStartTime, error: error)
                    case .nonFiniteState:
                        let bad = activeFailingWorlds(nonFiniteWorlds(), excluding: suppressedWorlds)
                        try failStrict(
                            worlds: bad, lastBit: UInt8(STEEL_WORLD_LAST_NON_FINITE),
                            restoreTime: substepStartTime, error: error)
                    }
                } catch let error as SteelContactStreamError {
                    switch error {
                    case .pairCapacityExceeded(let w, _, _):
                        if (0..<worlds).contains(w) {
                            stickyExternalOverflow[w] = true
                        } else {
                            stickyExternalOverflow[worlds] = true
                        }
                        let bad = activeFailingWorlds(
                            (0..<worlds).contains(w) ? [w] : [],
                            excluding: suppressedWorlds)
                        try failStrict(
                            worlds: bad, lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS),
                            restoreTime: substepStartTime, error: error)
                    case .capacityExceeded:
                        let bad = activeFailingWorlds([], excluding: suppressedWorlds)
                        stickyExternalOverflow[worlds] = true
                        for w in bad { stickyExternalOverflow[w] = true }
                        try failStrict(
                            worlds: bad, lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS),
                            restoreTime: substepStartTime, error: error)
                    default:
                        lastStepUsedCompiled = false
                        state.time = substepStartTime
                        publish(includeParentWrenches: false)
                        throw error
                    }
                } catch let error as SteelCError where error.status == steel_status(STEEL_ERROR_CAPACITY) {
                    let bad = activeFailingWorlds([], excluding: suppressedWorlds)
                    stickyExternalOverflow[worlds] = true
                    for w in bad { stickyExternalOverflow[w] = true }
                    try failStrict(
                        worlds: bad, lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS),
                        restoreTime: substepStartTime, error: error)
                } catch {
                    lastStepUsedCompiled = false
                    state.time = substepStartTime
                    publish(includeParentWrenches: false)
                    throw error
                }
                continue
            }

            // Non-strict policies (ISOLATE / AUTO_RESET): run unchecked so finite worlds that
            // exceed row or contact-pair capacities are capped per world and keep stepping on
            // their own (matching Metal & steel.h), while only non-finite worlds are suppressed.
            do {
                var globalContactOverflow = false
                if let ext = externalCollision {
                    let poses = solver.bodyPoseStream(state, sceneBodyOfSteelBody: ext.bodyTargets)
                    let rawStream = try detectExternalContacts(poses: poses)
                    let stream = suppressedWorlds.isEmpty
                        ? rawStream
                        : Self.filterContactStream(rawStream, excluding: suppressedWorlds)
                    if stream.candidateCount > stream.count {
                        throw SteelContactStreamError.capacityExceeded(
                            demanded: stream.candidateCount, emitted: stream.count)
                    }
                    if let budget = ext.pairBudget {
                        let pairs = Self.countDistinctPairs(in: stream)
                        if pairs > budget {
                            if solver.capacity.constraintFamilies == nil {
                                stickyExternalOverflow[worlds] = true
                                for w in 0..<worlds where !suppressedWorlds.contains(w) {
                                    stickyExternalOverflow[w] = true
                                }
                                throw SteelCError(
                                    Int32(STEEL_ERROR_CAPACITY),
                                    "\(pairs) pairs with contacts exceed the collision producer capacity \(budget)")
                            }
                            globalContactOverflow = true
                        }
                    }
                    try solver.stepUnchecked(&state, contacts: stream, dt: dt)
                } else {
                    try solver.stepUnchecked(&state, dt: dt)
                }

                // Flag per-world row capacity overflows (finite worlds keep stepping under ISOLATE).
                let usage = solver.rowCapacityUsage
                for w in 0..<min(worlds, usage.count) where !suppressedWorlds.contains(w) && usage[w].overflowed {
                    markFiniteWorldFailure(w, lastBit: UInt8(STEEL_WORLD_LAST_CAPACITY), pendingAutoReset: &pendingAutoResetWorlds)
                }

                // Flag per-world or global external contact overflows.
                if externalCollision != nil {
                    let pairOver = solver.externalPairOverflow
                    for w in 0..<min(worlds, pairOver.count) where !suppressedWorlds.contains(w) && pairOver[w] {
                        stickyExternalOverflow[w] = true
                        markFiniteWorldFailure(w, lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS), pendingAutoReset: &pendingAutoResetWorlds)
                    }
                    if globalContactOverflow {
                        stickyExternalOverflow[worlds] = true
                        for w in 0..<worlds where !suppressedWorlds.contains(w) {
                            stickyExternalOverflow[w] = true
                            markFiniteWorldFailure(w, lastBit: UInt8(STEEL_WORLD_LAST_CONTACTS), pendingAutoReset: &pendingAutoResetWorlds)
                        }
                    }
                }

                // Only worlds that actually became non-finite are snapshotted & suppressed.
                let badNonFinite = nonFiniteWorlds().filter { !suppressedWorlds.contains($0) }
                if !badNonFinite.isEmpty {
                    suppressFailedWorlds(
                        badNonFinite, lastBit: UInt8(STEEL_WORLD_LAST_NON_FINITE),
                        snapshotFrom: (state.q, state.qd),
                        suppressed: &suppressedWorlds,
                        pendingAutoReset: &pendingAutoResetWorlds)
                }

                completed += 1
                substepCount += 1
                if compiledActive && solver.hasCompiledHooks {
                    usedCompiled = true
                }
            } catch {
                lastStepUsedCompiled = false
                state.time = substepStartTime
                publish(includeParentWrenches: false)
                throw error
            }
        }

        if !pendingAutoResetWorlds.isEmpty {
            var resetMask = [Bool](repeating: false, count: worlds)
            for w in pendingAutoResetWorlds {
                resetMask[w] = true
                let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
                let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
                state.q[qRange] = resetState.q[qRange]
                state.qd[vRange] = resetState.qd[vRange]
            }
            try solver.resetHistory(worldMask: resetMask)
            zeroParentWrenches(worlds: Array(pendingAutoResetWorlds))
            syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
        }

        lastStepUsedCompiled = usedCompiled
        publish(includeParentWrenches: observables.contains(.bodyParentForce))
        return completed
    }

    private func nonFiniteWorlds() -> [Int] {
        var bad: [Int] = []
        for w in 0..<worlds {
            let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
            let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
            if !state.q[qRange].allSatisfy(\.isFinite) || !state.qd[vRange].allSatisfy(\.isFinite) {
                bad.append(w)
            }
        }
        return bad
    }

    private func nonFiniteControlWorlds(excluding suppressed: Set<Int>) -> [Int] {
        var bad: [Int] = []
        let wrenchPerWorld = 6 * linksPerWorld
        for w in 0..<worlds where !suppressed.contains(w) {
            let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
            if !state.targetPos[vRange].allSatisfy(\.isFinite)
                || !state.targetVel[vRange].allSatisfy(\.isFinite)
                || !state.appliedTau[vRange].allSatisfy(\.isFinite)
            {
                bad.append(w)
                continue
            }
            if !state.bodyWrenches.isEmpty && wrenchPerWorld > 0 {
                let wRange = w * wrenchPerWorld..<(w + 1) * wrenchPerWorld
                if !state.bodyWrenches[wRange].allSatisfy(\.isFinite) {
                    bad.append(w)
                }
            }
        }
        return bad
    }

    private func activeFailingWorlds(_ candidates: [Int], excluding suppressed: Set<Int>) -> [Int] {
        if !candidates.isEmpty {
            return candidates.filter { !suppressed.contains($0) }
        }
        return (0..<worlds).filter { !suppressed.contains($0) }
    }

    private func failStrict(
        worlds bad: [Int],
        lastBit: UInt8,
        restoreTime: Double,
        error: Error
    ) throws -> Never {
        lastStepUsedCompiled = false
        state.time = restoreTime
        for w in bad { status[w] |= UInt8(STEEL_WORLD_FAILED) | lastBit }
        publish(includeParentWrenches: false)
        throw error
    }

    private func markFiniteWorldFailure(
        _ w: Int,
        lastBit: UInt8,
        pendingAutoReset: inout Set<Int>
    ) {
        switch failurePolicy {
        case .strict:
            break
        case .isolate:
            status[w] |= UInt8(STEEL_WORLD_FAILED) | lastBit
        case .autoReset:
            status[w] = (status[w] & ~UInt8(STEEL_WORLD_FAILED)) | lastBit
            pendingAutoReset.insert(w)
        }
    }

    private func suppressFailedWorlds(
        _ bad: [Int],
        lastBit: UInt8,
        snapshotFrom source: (q: [Float], qd: [Float]),
        suppressed: inout Set<Int>,
        pendingAutoReset: inout Set<Int>
    ) {
        switch failurePolicy {
        case .strict:
            break
        case .isolate:
            for w in bad {
                status[w] |= UInt8(STEEL_WORLD_FAILED) | lastBit
                let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
                let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
                isolatedSnapshots[w] = (q: Array(source.q[qRange]), qd: Array(source.qd[vRange]))
                suppressed.insert(w)
                sanitizeWorkingWorld(w, resetPose: true)
            }
        case .autoReset:
            for w in bad {
                status[w] = (status[w] & ~UInt8(STEEL_WORLD_FAILED)) | lastBit
                pendingAutoReset.insert(w)
                suppressed.insert(w)
                sanitizeWorkingWorld(w, resetPose: true)
            }
        }
        syncEffectiveActivity(suppressed: suppressed)
    }

    private func sanitizeWorkingWorld(_ w: Int, resetPose: Bool) {
        let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
        let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
        if resetPose {
            state.q[qRange] = resetState.q[qRange]
            state.qd[vRange] = resetState.qd[vRange]
        }
        for d in vRange {
            state.targetPos[d] = 0
            state.targetVel[d] = 0
            state.appliedTau[d] = 0
        }
        if !state.bodyWrenches.isEmpty && linksPerWorld > 0 {
            let w0 = w * 6 * linksPerWorld
            for i in w0..<(w0 + 6 * linksPerWorld) {
                state.bodyWrenches[i] = 0
            }
        }
    }

    private func syncEffectiveActivity(suppressed: Set<Int>) {
        if supportsRuntimeActivity {
            guard model.articulationCount > 0 else { return }
            var desired = userArticulationActive
            if !suppressed.isEmpty {
                for art in 0..<model.articulationCount {
                    if suppressed.contains(Int(model.articulationWorld[art])) {
                        desired[art] = false
                    }
                }
            }
            guard desired != appliedArticulationActive else { return }
            if (try? solver.setArticulationActivity(desired)) != nil {
                appliedArticulationActive = desired
                for w in 0..<worlds { appliedWorldActive[w] = !suppressed.contains(w) }
            }
            return
        }
        var desiredWorlds = Array(repeating: true, count: worlds)
        for w in suppressed where (0..<worlds).contains(w) {
            desiredWorlds[w] = false
        }
        guard desiredWorlds != appliedWorldActive else { return }
        if (try? solver.setWorldActive(desiredWorlds)) != nil {
            appliedWorldActive = desiredWorlds
        }
    }

    /// Obtain a complete, untruncated contact stream across all worlds so per-world pair limits
    /// and any explicit aggregate budget are enforced against full demand.
    private func detectExternalContacts(poses: BodyPoseStream) throws -> RigidContactStream {
        guard let ext = externalCollision else {
            preconditionFailure("detectExternalContacts called without externalCollision")
        }
        var stream = try ext.producer.detect(
            poses: poses, capacity: ext.contactCapacity, predictionHorizon: dt)
        if stream.candidateCount > stream.count {
            let required = stream.candidateCount
            stream = try ext.producer.detect(
                poses: poses, capacity: required, predictionHorizon: dt)
            externalCollision?.contactCapacity = max(ext.contactCapacity, required)
        }
        return stream
    }

    private static func filterContactStream(
        _ stream: RigidContactStream,
        excluding suppressed: Set<Int>
    ) -> RigidContactStream {
        guard stream.count > 0 else { return stream }
        var keptCount = 0
        for i in 0..<stream.count where !suppressed.contains(Int(stream.records[i].worldIndex)) {
            keptCount += 1
        }
        if keptCount == stream.count { return stream }
        var filtered = RigidContactStream(capacity: keptCount)
        var out = 0
        for i in 0..<stream.count {
            let rec = stream.records[i]
            if suppressed.contains(Int(rec.worldIndex)) { continue }
            filtered.records[out] = rec
            filtered.materials[out] = stream.materials[i]
            out += 1
        }
        filtered.count = out
        filtered.candidateCount = out
        return filtered
    }

    private static func countDistinctPairs(in stream: RigidContactStream) -> Int {
        guard stream.count > 0 else { return 0 }
        var pairs = 0
        var prevW: Int32 = .min
        var prevA: Int32 = .min
        var prevB: Int32 = .min
        for i in 0..<stream.count {
            let rec = stream.records[i]
            if rec.worldIndex != prevW || rec.shapeA != prevA || rec.shapeB != prevB {
                pairs += 1
                prevW = rec.worldIndex
                prevA = rec.shapeA
                prevB = rec.shapeB
            }
        }
        return pairs
    }

    // MARK: - State, Reset, Branch, Snapshot

    func setState(q: [Float], qd: [Float]) throws {
        guard q.count == worlds * coordsPerWorld else {
            throw SteelCError.invalid("q has \(q.count) values, expected \(worlds * coordsPerWorld)")
        }
        guard qd.count == worlds * dofsPerWorld else {
            throw SteelCError.invalid("qd has \(qd.count) values, expected \(worlds * dofsPerWorld)")
        }
        try validateStateRows(q: q, qd: qd, rowCount: worlds)
        state.q = q
        state.qd = qd
        state.time = 0
        resetState.q = q
        resetState.qd = qd
        resetState.time = 0
        solver.resetHistory()
        status = Array(repeating: 0, count: worlds)
        stickyExternalOverflow = Array(repeating: false, count: worlds + 1)
        isolatedSnapshots.removeAll()
        syncEffectiveActivity(suppressed: [])
        zeroParentWrenches(worlds: Array(0..<worlds))
        publish(includeParentWrenches: false)
    }

    func writeState(
        _ slot: SteelResidentStateSlot,
        worlds selected: [Int],
        coordinates: SteelResidentSource,
        velocities: SteelResidentSource?
    ) throws {
        guard Set(selected).count == selected.count, selected.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("world indices must be distinct and in range")
        }
        guard !selected.isEmpty else { return }

        let q = try readSource(coordinates, count: selected.count * coordsPerWorld)
        let v = try velocities.map { try readSource($0, count: selected.count * dofsPerWorld) }
            ?? Array(repeating: 0, count: selected.count * dofsPerWorld)
        try validateStateRows(q: q, qd: v, rowCount: selected.count)

        if slot == .reset {
            for (row, w) in selected.enumerated() {
                resetState.q[w * coordsPerWorld..<(w + 1) * coordsPerWorld] =
                    q[row * coordsPerWorld..<(row + 1) * coordsPerWorld]
                resetState.qd[w * dofsPerWorld..<(w + 1) * dofsPerWorld] =
                    v[row * dofsPerWorld..<(row + 1) * dofsPerWorld]
            }
        } else {
            var mask = [Bool](repeating: false, count: worlds)
            for (row, w) in selected.enumerated() {
                state.q[w * coordsPerWorld..<(w + 1) * coordsPerWorld] =
                    q[row * coordsPerWorld..<(row + 1) * coordsPerWorld]
                state.qd[w * dofsPerWorld..<(w + 1) * dofsPerWorld] =
                    v[row * dofsPerWorld..<(row + 1) * dofsPerWorld]
                mask[w] = true
                status[w] = 0
                isolatedSnapshots.removeValue(forKey: w)
            }
            syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
            try solver.resetHistory(worldMask: mask)
            zeroParentWrenches(worlds: selected)
            publish(includeParentWrenches: false)
        }
    }

    func reset(mask: [Bool], historyOnly: Bool, allWorlds: Bool) throws {
        guard mask.count == worlds || mask.count == worlds + 1 else {
            throw SteelCError.invalid("mask has \(mask.count) entries, expected \(worlds) or \(worlds + 1)")
        }
        let selected = (0..<worlds).filter { mask[$0] }
        if allWorlds {
            solver.resetHistory()
        } else if !selected.isEmpty || (mask.count > worlds && mask[worlds]) {
            try solver.resetHistory(worldMask: mask)
        }
        for w in selected { stickyExternalOverflow[w] = false }
        if allWorlds || (mask.count > worlds && mask[worlds]) {
            stickyExternalOverflow[worlds] = false
        }
        zeroParentWrenches(worlds: selected)
        if historyOnly { return }
        guard !selected.isEmpty else { return }
        for w in selected {
            status[w] = 0
            isolatedSnapshots.removeValue(forKey: w)
            let qRange = w * coordsPerWorld..<(w + 1) * coordsPerWorld
            let vRange = w * dofsPerWorld..<(w + 1) * dofsPerWorld
            state.q[qRange] = resetState.q[qRange]
            state.qd[vRange] = resetState.qd[vRange]
        }
        syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
        publish(includeParentWrenches: false)
    }

    func branch(from source: Int, to targets: [Int]) throws {
        guard (0..<worlds).contains(source) else {
            throw SteelCError.invalid("source world \(source) is out of range 0..<\(worlds)")
        }
        guard Set(targets).count == targets.count, targets.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("target world indices must be distinct and in range")
        }
        let filtered = targets.filter { $0 != source }
        guard !filtered.isEmpty else { return }
        try solver.branch(state: &state, sourceWorld: source, targets: filtered)
        for t in filtered {
            status[t] = status[source]
            if let iso = isolatedSnapshots[source] {
                isolatedSnapshots[t] = iso
            } else {
                isolatedSnapshots.removeValue(forKey: t)
            }
        }
        syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
        publish(includeParentWrenches: observables.contains(.bodyParentForce))
    }

    func snapshot(worlds selected: [Int]?) throws -> SteelCPUSnapshot {
        let target = selected ?? Array(0..<worlds)
        guard !target.isEmpty else {
            throw SteelCError.invalid("snapshot requires at least one world")
        }
        guard Set(target).count == target.count, target.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("snapshot world indices must be distinct and in range")
        }
        guard let refSnap = solver.snapshot(state: state, worlds: target) else {
            throw SteelCError(Int32(STEEL_ERROR_INTERNAL), "failed to capture CPU simulation snapshot")
        }
        let savedStatus = target.map { status[$0] }
        var savedIsolated: [Int: (q: [Float], qd: [Float])] = [:]
        for (row, w) in target.enumerated() {
            if let iso = isolatedSnapshots[w] {
                savedIsolated[row] = iso
            }
        }
        return SteelCPUSnapshot(
            owner: self,
            worlds: target,
            refSnapshot: refSnap,
            status: savedStatus,
            isolatedSnapshots: savedIsolated)
    }

    func restore(_ snap: SteelCPUSnapshot, worlds selected: [Int]?) throws {
        guard snap.owner === self else {
            throw SteelCError.invalid("snapshot does not belong to this simulation")
        }
        let targets = selected ?? snap.worlds
        guard Set(targets).count == targets.count, targets.allSatisfy((0..<worlds).contains) else {
            throw SteelCError.invalid("restore target worlds must be distinct and in range")
        }
        guard targets.count == snap.worlds.count || snap.worlds.count == 1 else {
            throw SteelCError.invalid(
                "snapshot holds \(snap.worlds.count) worlds, cannot restore into \(targets.count) targets")
        }
        guard !targets.isEmpty else { return }
        let savedTime = state.time
        try solver.restore(snap.refSnapshot, state: &state, targetWorlds: targets)
        state.time = savedTime
        for (i, w) in targets.enumerated() {
            let src = snap.worlds.count == 1 ? 0 : i
            status[w] = snap.status[src]
            if let iso = snap.isolatedSnapshots[src] {
                isolatedSnapshots[w] = iso
            } else {
                isolatedSnapshots.removeValue(forKey: w)
            }
        }
        syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
        publish(includeParentWrenches: observables.contains(.bodyParentForce))
    }

    // MARK: - Live Edits & Observables

    func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        try solver.setWorldGravity(vectors)
    }

    func setIterations(_ count: Int) throws {
        guard count >= 1 else {
            throw SteelCError.invalid("iterations must be positive")
        }
        guard solver.options.iterations != count else { return }
        solver.options.iterations = count
        invalidateCompiledHooks()
    }

    func updateShapeMaterial(
        body: Int, slot: Int, world: Int?, friction: Float?, restitution: Float?
    ) throws {
        if externalCollision != nil {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "update_shape_material is not supported with the CPU external collision pipeline")
        }
        try solver.updateShapeMaterial(
            body: body, slot: slot, world: world, friction: friction, restitution: restitution)
    }

    func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int?) throws {
        let selected = world.map { [$0] } ?? Array(0..<worlds)
        try solver.updateJointDOFs(selected.map { $0 * dofsPerWorld + dof }, update)
        invalidateCompiledHooks()
    }

    func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        try solver.updateLinkFrames(bodies, update)
        invalidateCompiledHooks()
        publish(includeParentWrenches: false)
    }

    func setBodyInertia(_ bodies: [Int], mass: Float, inertia: SIMD3<Float>) throws {
        try solver.setBodyInertia(bodies, mass: mass, inertia: inertia)
        invalidateCompiledHooks()
    }

    func setBodyMassProperties(_ bodies: [Int], _ update: SteelMassPropertiesUpdate) throws -> Quat? {
        let edited = try solver.setBodyMassProperties(bodies, update)
        invalidateCompiledHooks()
        publish(includeParentWrenches: false)
        return edited
    }

    func contactForces() -> [SteelContactForce] {
        solver.contactForces()
    }

    var bodyAwake: [Bool] {
        solver.bodyAwake
    }

    func setArticulationActivity(_ active: [Bool]) throws {
        var effective = active
        if !isolatedSnapshots.isEmpty {
            for art in 0..<min(effective.count, model.articulationCount) {
                if isolatedSnapshots[Int(model.articulationWorld[art])] != nil {
                    effective[art] = false
                }
            }
        }
        try solver.setArticulationActivity(effective)
        userArticulationActive = active
        appliedArticulationActive = effective
        var anyDeactivated = false
        for art in 0..<min(active.count, model.articulationCount) where !active[art] {
            zeroArticulationVelocities(art)
            anyDeactivated = true
        }
        if anyDeactivated {
            Self.write(state.qd, to: velocitiesStorage.floats)
            writeIsolatedVelocitySnapshots()
        }
    }

    func setBodyActive(_ body: Int, active: Bool) throws {
        try solver.setBodyActive(body, active: active)
        if let j = model.jointChild.firstIndex(of: Int32(body)) {
            let art = Int(model.jointArticulation[j])
            if userArticulationActive.indices.contains(art) {
                userArticulationActive[art] = active
                appliedArticulationActive[art] = active
            }
            if !active {
                zeroArticulationVelocities(art)
                Self.write(state.qd, to: velocitiesStorage.floats)
                writeIsolatedVelocitySnapshots()
            }
            if isolatedSnapshots[Int(model.articulationWorld[art])] != nil {
                syncEffectiveActivity(suppressed: Set(isolatedSnapshots.keys))
            }
        }
    }

    func capacityFlags() -> [UInt32] {
        let raw = solver.constraintOverflow
        var out = [UInt32](repeating: 0, count: worlds + 1)
        for i in 0..<min(raw.count, worlds + 1) where raw[i] {
            out[i] = 1
        }
        for i in 0..<min(stickyExternalOverflow.count, worlds + 1) where stickyExternalOverflow[i] {
            out[i] = 1
        }
        return out
    }

    // MARK: - Compilation

    func compile(options: steel_compile_options) throws -> steel_compile_report {
        switch options.mode {
        case steel_compile_mode(STEEL_COMPILE_MODE_DISABLED):
            clearCompiled()
            return SteelSimulation.fallbackCompileReport(
                backend: steel_backend(STEEL_BACKEND_CPU), dofsPerWorld: dofsPerWorld, worlds: worlds)
        case steel_compile_mode(STEEL_COMPILE_MODE_FULL_STEP):
            if options.allow_fallback != 0 {
                clearCompiled()
                return SteelSimulation.fallbackCompileReport(
                    backend: steel_backend(STEEL_BACKEND_CPU), dofsPerWorld: dofsPerWorld, worlds: worlds)
            }
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED),
                "full_step compilation mode is only supported on the Metal backend; use 'auto' or 'dynamics' on CPU")
        case steel_compile_mode(STEEL_COMPILE_MODE_AUTO),
             steel_compile_mode(STEEL_COMPILE_MODE_DYNAMICS_STAGE):
            let report = try solver.compile(
                dt: dt,
                verify: options.verify != 0,
                verifyTolerance: options.verify_tolerance,
                verifySteps: Int(options.verify_steps),
                allowFallbackOnVerificationFailure: options.allow_fallback != 0,
                allowFallbackOnIneligibility: options.allow_fallback != 0)
            if !report.injected {
                lastStepUsedCompiled = false
            }
            var out = SteelSimulation.fallbackCompileReport(
                backend: steel_backend(STEEL_BACKEND_CPU), dofsPerWorld: dofsPerWorld, worlds: worlds)
            out.strategy = steel_compile_strategy(
                report.injected ? STEEL_COMPILE_STRATEGY_CPU_BAKED : STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL)
            out.compile_ms = report.compileMs
            out.verification_passed = (report.verificationPassed == true) ? 1 : 0
            out.max_error = report.maxError
            out.injected = report.injected ? 1 : 0
            return out
        default:
            throw SteelCError.invalid("unknown compile mode \(options.mode)")
        }
    }

    func clearCompiled() {
        solver.clearCompiledHooks()
        lastStepUsedCompiled = false
    }

    private func invalidateCompiledHooks() {
        if solver.hasCompiledHooks {
            solver.clearCompiledHooks()
        }
        lastStepUsedCompiled = false
    }

    // MARK: - Helpers

    private func zeroArticulationVelocities(_ art: Int) {
        let ds = Int(model.articulationDofStart[art])
        let de = Int(model.articulationDofStart[art + 1])
        for d in ds..<de where d < state.qd.count {
            state.qd[d] = 0
        }
    }

    private func writeIsolatedVelocitySnapshots() {
        guard !isolatedSnapshots.isEmpty, dofsPerWorld > 0 else { return }
        let velPtr = velocitiesStorage.floats
        for (w, snap) in isolatedSnapshots {
            Self.write(snap.qd, to: velPtr.advanced(by: w * dofsPerWorld))
        }
    }

    private func validateStateRows(q: [Float], qd: [Float], rowCount: Int) throws {
        guard q.allSatisfy(\.isFinite), qd.allSatisfy(\.isFinite) else {
            throw SteelCError.invalid("state contains non-finite values")
        }
        let m = solver.model
        let j0 = Int(m.worldJointStart[0])
        let j1 = Int(m.worldJointStart[1])
        let qBase0 = Int(m.worldCoordStart[0])
        for row in 0..<rowCount {
            let rowBase = row * coordsPerWorld
            for j in j0..<j1 {
                guard let type = SteelJointType(rawValue: m.jointType[j]),
                      type == .ball || type == .free
                else { continue }
                let localStart = Int(m.jointQStart[j]) - qBase0 + (type == .ball ? 0 : 3)
                let start = rowBase + localStart
                var sq = 0.0
                for k in 0..<4 {
                    let v = Double(q[start + k])
                    sq += v * v
                }
                guard abs(sq - 1.0) <= 0.001 else {
                    throw SteelCError.invalid("non-unit quaternion in row \(row) joint \(j - j0)")
                }
            }
        }
    }

    private func readSource(_ source: SteelResidentSource, count: Int) throws -> [Float] {
        switch source {
        case .host(let values):
            guard values.count == count else {
                throw SteelCError.invalid("wrong state buffer size (got \(values.count), expected \(count))")
            }
            return values
        case .device(let buffer, let offset):
            guard let readback else {
                throw SteelCError(Int32(STEEL_ERROR_METAL), "device state source requires a Metal device")
            }
            return try readback.readFloats(from: buffer, offset: offset, count: count)
        }
    }

    private func zeroParentWrenches(worlds indices: [Int]) {
        guard let pw = parentWrenchesStorage, linksPerWorld > 0 else { return }
        let stride = linksPerWorld * 6
        let bytes = stride * MemoryLayout<Float>.stride
        for w in indices {
            memset(pw.pointer.advanced(by: w * bytes), 0, bytes)
        }
    }

    private static func write(_ values: [Float], to pointer: UnsafeMutablePointer<Float>) {
        values.withUnsafeBufferPointer {
            if let base = $0.baseAddress, !$0.isEmpty {
                pointer.update(from: base, count: $0.count)
            }
        }
    }

    private func publish(includeParentWrenches: Bool) {
        Self.write(state.q, to: coordinatesStorage.floats)
        Self.write(state.qd, to: velocitiesStorage.floats)
        // `SteelRef::world_body_states` already transforms poses into each body's authored link frame.
        let bodyStates = solver.worldBodyStates(state)
        let posPtr = bodyPositionsStorage.pointer.assumingMemoryBound(to: SIMD4<Float>.self)
        let rotPtr = bodyRotationsStorage.pointer.assumingMemoryBound(to: SIMD4<Float>.self)
        let totalBodies = worlds * linksPerWorld
        for i in 0..<min(bodyStates.count, totalBodies) {
            let pose = bodyStates[i].pose
            posPtr[i] = SIMD4(pose.position, 0)
            rotPtr[i] = pose.rotation.vector
        }
        if !isolatedSnapshots.isEmpty {
            let coordPtr = coordinatesStorage.floats
            let velPtr = velocitiesStorage.floats
            for (w, snap) in isolatedSnapshots {
                if coordsPerWorld > 0 {
                    Self.write(snap.q, to: coordPtr.advanced(by: w * coordsPerWorld))
                }
                if dofsPerWorld > 0 {
                    Self.write(snap.qd, to: velPtr.advanced(by: w * dofsPerWorld))
                }
                if !snap.q.allSatisfy(\.isFinite) && linksPerWorld > 0 {
                    let b0 = w * linksPerWorld
                    for b in b0..<(b0 + linksPerWorld) {
                        posPtr[b] = SIMD4(repeating: Float.nan)
                        rotPtr[b] = SIMD4(repeating: Float.nan)
                    }
                }
            }
        }
        if includeParentWrenches, let pw = parentWrenchesStorage {
            let wrenches = solver.bodyParentForces()
            let dst = pw.floats
            for i in 0..<min(wrenches.count, totalBodies) {
                let f = wrenches[i].force
                let t = wrenches[i].torque
                let base = i * 6
                dst[base + 0] = f.x
                dst[base + 1] = f.y
                dst[base + 2] = f.z
                dst[base + 3] = t.x
                dst[base + 4] = t.y
                dst[base + 5] = t.z
            }
        }
    }
}
