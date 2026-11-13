import Metal
import SteelCore

/// Buffers valid for GPU encoding inside a resident run. Layout is world-major
/// q/qd; controls contains three global DOF blocks: position, velocity, torque.
/// Read state and write controls on the GPU. State resets use the reset mask;
/// do not mutate/read shared storage on the CPU while a run is being encoded.
public struct FPGSResidentState {
    public let coordinates, velocities, controls, bodyTransforms: MTLBuffer
    public let resetCoordinates, resetVelocities, resetControls: MTLBuffer
    public let coordinatesPerWorld, dofsPerWorld, worldCount: Int
}

/// Owns an exclusive FPGS state/history domain. One submission per rollout,
/// fresh collision every substep, no legacy host-contact identity transitions.
/// Like the underlying solvers, this object requires serialized caller access.
public final class FPGSResidentSolver {
    public let model: FPGSModel
    public let options: FPGSOptions
    public let device: MTLDevice
    public var lastGPUTime: Double { solver.lastGPUTime }
    let solver: FPGSMetalSolver // Temporary internal visibility for resident qualification.
    private let producer: RigidContactMetalProducer
    private let preparation: FPGSDeviceContactPreparation
    private let publication: FPGSDeviceMotionPublication
    private let resetQ, resetQd, resetControls: MTLBuffer
    private var running = false
    private var failure: Error?
    /// Sample GPU stage intervals of the first substep of the next run.
    public var profileNextStep = false
    /// Milliseconds per labeled stage of that substep; "other" is the
    /// command's remaining GPU time (collision and command overhead).
    public private(set) var lastStageTimings: [String: Double]?

    /// Newton-named configuration (see `FPGSSolverConfiguration`).
    public convenience init(model: FPGSModel, initialState: FPGSState,
                            producer: RigidContactMetalProducer, bodyTargets: [Int], worldOrigins: [F3],
                            options: FPGSOptions = FPGSOptions(), capacity: FPGSCapacity = FPGSCapacity(),
                            configuration: FPGSSolverConfiguration) throws {
        try self.init(model: model, initialState: initialState, producer: producer,
                      bodyTargets: bodyTargets, worldOrigins: worldOrigins, options: options,
                      capacity: capacity, solveMode: configuration.solveMode,
                      articulatedContactResponse: configuration.articulatedContactResponse)
    }

    public init(model: FPGSModel, initialState: FPGSState,
                producer: RigidContactMetalProducer, bodyTargets: [Int], worldOrigins: [F3],
                options: FPGSOptions = FPGSOptions(), capacity: FPGSCapacity = FPGSCapacity(),
                solveMode: FPGSGPUSolveMode = .serial,
                articulatedContactResponse: FPGSArticulatedContactResponse = .immediate) throws {
        guard model.kinematicRotations.isEmpty else {
            throw FPGSInputError.kinematicContactsRequireExternalStream
        }
        try initialState.validateInput(for: model)
        self.model = model
        self.options = options
        self.producer = producer
        device = producer.device
        solver = try FPGSMetalSolver(model: model, options: options, capacity: capacity,
            device: producer.device, solveMode: solveMode, contactStorage: .externalOnly,
            articulatedContactResponse: articulatedContactResponse)
        try solver.validateSolveSchedule()
        try solver.prepareColoredScratch()
        try solver.uploadChecked(initialState, resetSolverHistory: true)
        let target = try producer.prepareRigidMotionTarget()
        guard bodyTargets.allSatisfy({ $0 >= -1 && $0 < target.bodyCount }) else {
            throw FPGSMetalRunError.invalidContactBuffers("body target exceeds producer body count")
        }
        publication = try FPGSDeviceMotionPublication(solver: solver, bodyTargets: bodyTargets,
            worldOrigins: worldOrigins, positions: target.positions, rotations: target.rotations,
            linear: target.linearVelocities, angular: target.angularVelocities)
        preparation = try FPGSDeviceContactPreparation(solver: solver)
        func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
            guard let buffer = producer.device.makeBuffer(bytes:source.contents(),length:source.length,options:.storageModeShared) else {
                throw FPGSMetalRunError.scratchAllocationFailed(name:"reset state",bytes:source.length)
            }
            return buffer
        }
        resetQ = try snapshot(solver.bQ)
        resetQd = try snapshot(solver.bQd)
        resetControls = try snapshot(solver.bControls)

    }

    private var deviceState: FPGSResidentState {
        FPGSResidentState(coordinates: solver.bQ, velocities: solver.bQd, controls: solver.bControls, bodyTransforms: solver.bBodyQ,
            resetCoordinates: resetQ, resetVelocities: resetQd, resetControls: resetControls,
            coordinatesPerWorld: model.coordCount/model.worldCount, dofsPerWorld: model.dofCount/model.worldCount,
            worldCount: model.worldCount)
    }

    /// Encode a GPU observation of the current state, with fresh body poses and
    /// no physics advance. The callback is read-only and must not retain the
    /// state buffers, submit the command or reenter this owner. Output buffers
    /// belong to the caller. Completion synchronizes once at this boundary.
    public func readDeviceState(_ encode: (MTLCommandBuffer, FPGSResidentState) throws -> Void) throws {
        guard !running else { throw FPGSMetalRunError.invalidContactBuffers("recursive resident read") }
        if let failure { throw failure }
        running = true
        defer { running = false }
        guard let command = solver.queue.makeCommandBuffer() else { throw FPGSMetalRunError.commandBufferUnavailable }
        try producer.reserveRigidEncoding(into: command)
        do {
            guard let poses = command.makeComputeCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
            publication.encode(into: poses)
            poses.endEncoding()
            try encode(command, deviceState)
        } catch {
            try producer.cancelRigidEncoding(command)
            throw error
        }
        command.commit()
        command.waitUntilCompleted()
        do { try solver.finishResidentCommand(command) }
        catch { failure = error; throw error }
    }

    /// Encoding callbacks may enqueue controls and observations/rewards on this
    /// command. They must not submit it, wait on it, or call back into this owner.
    /// State views must not escape the callbacks. beforeStep follows consumption
    /// of any pending reset mask; a mask written there applies next substep.
    /// afterStep sees fresh poses every afterStepInterval steps. afterReset runs
    /// after consuming masks written by afterStep and refreshing reset poses.
    /// A failed submitted batch is unusable until upload restores complete state.
    public func run(steps: Int, dt: Float, resetMask: MTLBuffer? = nil, afterStepInterval: Int = 1,
        beforeStep: ((MTLCommandBuffer, FPGSResidentState, Int) throws -> Void)? = nil,
        afterStep: ((MTLCommandBuffer, FPGSResidentState, Int) throws -> Void)? = nil,
        afterReset: ((MTLCommandBuffer, FPGSResidentState, Int) throws -> Void)? = nil) throws {
        guard !running else { throw FPGSMetalRunError.invalidContactBuffers("recursive resident run") }
        if let failure { throw failure }
        try fpgsValidateTimeStep(dt)
        guard afterStepInterval > 0 else { throw FPGSMetalRunError.invalidContactBuffers("observation interval must be positive") }
        guard afterReset == nil || (resetMask != nil && afterStep != nil) else {
            throw FPGSMetalRunError.invalidContactBuffers("afterReset requires a reset mask and afterStep callback")
        }
        guard steps >= 0 else { throw FPGSInputError.stepCount(steps) }
        guard steps > 0 else { return }
        if let mask = resetMask {
            guard mask.device.registryID == device.registryID, mask.length >= model.worldCount*4 else {
                throw FPGSMetalRunError.invalidContactBuffers("reset mask device or capacity mismatch")
            }
        }
        running = true
        defer { running = false }
        guard let command = solver.queue.makeCommandBuffer() else { throw FPGSMetalRunError.commandBufferUnavailable }
        try producer.reserveRigidEncoding(into: command)
        let oldCounter = solver.stepCounter, oldFactorTimeStep = solver.massFactorTimeStep
        let oldTime = solver.simulationTime
        let state = deviceState
        let sampler = profileNextStep ? try FPGSStageSampler(device: device) : nil
        profileNextStep = false
        var calibration = FPGSStageSampler.Calibration()
        sampler?.begin(&calibration)
        func stageEncoder(_ label: String, _ step: Int) throws -> MTLComputeCommandEncoder {
            if let sampler, step == 0 { return try sampler.makeStageEncoder(command, label) }
            guard let encoder = command.makeComputeCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
            return encoder
        }
        do {
            guard let clear = command.makeBlitCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
            for buffer in [solver.bRunDiagnostics, solver.bInvalidExternalContact, preparation.errors] {
                clear.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
            }
            clear.endEncoding()
            for step in 0..<steps {
                if let resetMask {
                    guard let motion = command.makeComputeCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
                    preparation.encodeReset(mask:resetMask,initialQ:resetQ,initialQd:resetQd,
                        initialControls:resetControls,into:motion)
                    motion.endEncoding()
                }
                try beforeStep?(command, state, step)
                let poses = try stageEncoder("FPGS publication", step)
                publication.encode(into: poses)
                poses.endEncoding()
                let contacts = try producer.encodeRigidContacts(into: command)
                var encoder = try stageEncoder("FPGS preparation", step)
                do {
                    try preparation.encode(contacts, into: encoder)
                    if sampler != nil, step == 0 {
                        encoder.endEncoding()
                        encoder = try stageEncoder("FPGS dynamics", step)
                    }
                    let last = try solver.encodeStep(encoder,
                        stageEncoder: sampler != nil && step == 0 ? { try? stageEncoder($0, step) } : nil,
                        dt: dt, refreshMass: resetMask != nil || solver.needsMassRefresh(dt: dt),
                        externalPairCount: solver.externalPairCapacity, externalRecords: contacts.storage.records,
                        externalMaterials: contacts.storage.materials, externalPairCounts: contacts.storage.pairContactCounts,
                        devicePairCount: preparation.totalPairs, devicePairDispatch: preparation.solveDispatch)
                    last.endEncoding()
                } catch {
                    // Without a stage callback encodeStep retains this encoder.
                    // End it before discarding the unsubmitted command.
                    encoder.endEncoding()
                    throw error
                }
                solver.massFactorTimeStep = dt
                solver.stepCounter += 1
                solver.simulationTime += Double(dt)
                if (step+1) % afterStepInterval == 0, afterStep != nil {
                    guard let poses = command.makeComputeCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
                    publication.encode(into: poses)
                    poses.endEncoding()
                    try afterStep?(command, state, step)
                    if let afterReset, let resetMask {
                        guard let resets = command.makeComputeCommandEncoder() else { throw FPGSMetalRunError.commandEncoderUnavailable }
                        preparation.encodeReset(mask:resetMask,initialQ:resetQ,initialQd:resetQd,
                            initialControls:resetControls,into:resets)
                        publication.encode(into:resets)
                        resets.endEncoding()
                        try afterReset(command,state,step)
                    }
                }
            }
        } catch {
            try producer.cancelRigidEncoding(command)
            solver.stepCounter = oldCounter
            solver.simulationTime = oldTime
            solver.massFactorTimeStep = oldFactorTimeStep
            throw error // unsubmitted command is discarded; state/history unchanged
        }
        command.commit()
        command.waitUntilCompleted()
        sampler?.end(&calibration)
        do {
            try solver.finishResidentCommand(command)
            if let sampler {
                var stages: [String: Double] = [:]
                var sum = 0.0
                for (label, seconds) in try sampler.resolve(total: solver.lastGPUTime, calibration: calibration) {
                    stages[label, default: 0] += seconds * 1000; sum += seconds
                }
                stages["other"] = max(solver.lastGPUTime - sum, 0) * 1000
                lastStageTimings = stages
            }
            let errorBits = preparation.errors.contents().assumingMemoryBound(to: UInt32.self).pointee
            guard errorBits == 0 else {
                throw FPGSMetalRunError.invalidContactBuffers("resident contact preparation failed (bits \(errorBits)); restore state")
            }
        } catch {
            failure = error
            throw error
        }
    }

    public func download(into state: inout FPGSState) throws {
        guard !running else { throw FPGSMetalRunError.invalidContactBuffers("host read during resident run") }
        if let failure { throw failure }
        try state.validateInput(for: model)
        solver.download(into: &state)
    }

    /// Recovery/reinitialization boundary. Clears all warm/contact history; it
    /// never imports a host adapter's identity table into the resident domain.
    public func upload(_ state: FPGSState) throws {
        guard !running else { throw FPGSMetalRunError.invalidContactBuffers("host upload during resident run") }
        try solver.uploadChecked(state, resetSolverHistory: true)
        preparation.resetHistory()
        for (source,target) in [(solver.bQ,resetQ),(solver.bQd,resetQd),(solver.bControls,resetControls)] {
            target.contents().copyMemory(from:source.contents(),byteCount:source.length)
        }
        failure = nil
    }
}
