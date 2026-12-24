// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Collision
import Utils
import simd

/// The parameter block of one substep, as the kernels declare it (`StepParams` in Common.metal).
private struct StepParameters {
    var dt: Float = 0
    var substep: UInt32 = 0
    /// Which half of the warm-start and anchor tables this substep reads; the other is written.
    var parity: UInt32 = 0
    var iterations: UInt32 = 0
    var phase: Float = 0
    var frameDt: Float = 0
    var baumgarte: Float = 0
    var maxDepenetration: Float = 0
    var gravity = SIMD4<Float>()
    var substeps: UInt32 = 0
    var warmStartScale: Float = 0
    var targetFrames: UInt32 = 0
    var drivenDofs: UInt32 = 0
    var integralCount: UInt32 = 0
    var contactImpedance: Float = 0
    var detectionSlack: Float = 0
    var narrowGroups: UInt32 = 0
    /// The grabbed point in its body's frame, with the body index in w.
    var pickLocal = SIMD4<Float>()
    /// Where the grabbed point is pulled to, with 1 in w while a grab is active.
    var pickTarget = SIMD4<Float>()
    var colorStep: UInt32 = 0
    var relaxation: Float = 1
    var restitutionSpeed: Float = 0
    var speculativeScale: Float = 1
    var contactGap: Float = 0
    var contactBeta: Float = 0.2
    var activeVelocityDrives: UInt32 = 0
    var freeSpeedLimits: UInt32 = 0
    var convergenceEpsilon: Float = 0
    var amort = SIMD4<UInt32>()

    init() {}

    init(common: SteelCommonStepParameters, gravityMode: Float) {
        dt = common.dt
        iterations = common.iterations
        baumgarte = common.baumgarte
        contactBeta = common.contactBeta
        maxDepenetration = common.maxDepenetration
        gravity = SIMD4(common.gravity, gravityMode)
        warmStartScale = common.warmStartScale
        contactImpedance = common.contactImpedance
        relaxation = common.relaxation
        restitutionSpeed = common.restitutionSpeed
        speculativeScale = common.speculativeScale
        contactGap = common.contactGap
        convergenceEpsilon = common.convergenceEpsilon
    }
}

/// Counters the step leaves for the host.
public struct ColoredStatistics: Equatable, Sendable {
    /// Contacts and colors of the last substep.
    public var contacts = 0, colors = 0
    /// Bodies asleep after the last substep.
    public var sleepingNodes = 0
    /// Peaks since the last reset. Detected contacts, broad-phase pairs and contact body pairs are
    /// counted before they are clipped to the scene's capacities (`ColoredPackedScene.capacity`), so a
    /// peak over a capacity means the step lost some; `ColoredSolver` stops the process when it sees one.
    public var peakDetectedContacts = 0, peakPairs = 0, peakBodyPairs = 0, peakColors = 0, peakDenseRows = 0
    /// The most shapes the broad phase had to test against every shape (BroadPhase.metal): those
    /// too large for its grid, as a plane is. Many of them make the broad phase slow, never wrong.
    public var peakLargeShapes = 0

    /// Each peak that is bounded by a capacity, with that capacity and the key of the scene's
    /// `solver` block that sets it.
    public func peaks(
        against capacity: ColoredScenePacker.Capacities
    ) -> [(name: String, peak: Int, capacity: Int, sceneKey: String)] {
        let keys = ColoredScenePacker.Capacities.sceneKeys
        return [
            ("broad-phase pairs", peakPairs, capacity.pairs, keys.pairs),
            ("detected contacts", peakDetectedContacts, capacity.contacts, keys.contacts),
            ("contact body pairs", peakBodyPairs, capacity.units, keys.units),
            ("rows inside articulations", peakDenseRows, capacity.articulationRows, keys.articulationRows),
        ]
    }
}

/// The colored step of one scene on one device.
///
/// A frame is every substep encoded into one compute pass of one command buffer; nothing waits on
/// the GPU in between. `step()` returns as soon as the frame is committed, and the body poses in
/// `poses` are those of the last completed frame.
public final class ColoredSolver {
    private typealias Code = ColoredStepCode
    public let scene: ColoredPackedScene
    private let hasFreeSpeedLimits: Bool
    var runtimeOptions: SteelOptions

    /// Change the iteration count of a scene whose kernels do not compile it.
    public func setIterations(_ count: Int) throws {
        try setRuntimeIterations(count)
    }

    /// Current active status of optional solver features and any option/topology downgrades.
    public var activeFeatures: SteelSolverActiveFeatures {
        let pinchActive = (scene.constants["PINCH_BLOCKS"] ?? 0) != 0
        let pinchReason: String?
        if pinchActive {
            pinchReason = nil
        } else if !runtimeOptions.pinchBlocks {
            pinchReason = "disabled by SteelOptions.pinchBlocks = false"
        } else {
            pinchReason = "requires at least one articulation"
        }
        var downgrades: [String] = []
        if runtimeOptions.pinchBlocks && !pinchActive, let reason = pinchReason {
            downgrades.append("pinchBlocks: \(reason)")
        }
        if prepareInterval > 1, let reason = prepareIntervalFallbackReason {
            downgrades.append("prepareInterval: clamped to 1 (\(reason))")
        }
        return SteelSolverActiveFeatures(
            pinchBlocks: .init(active: pinchActive, disabledReason: pinchReason),
            downgrades: downgrades
        )
    }
    private let globalContactWorlds: Int
    public let device: MTLDevice
    public internal(set) var frame = 0
    /// Seconds a frame simulates, in `substeps` steps. Starts at the scene's.
    var frameDuration: Double
    /// Simulated seconds since creation or the last reset.
    public var time = 0.0
    /// GPU seconds of the last frame that `advance` stepped.
    var lastAdvanceGPUSeconds: Double?
    /// Substeps per frame, from 1 to `ColoredScenePacker.Capacity.substeps`. Starts at the scene's.
    var substeps: Int {
        didSet { precondition((1...ColoredScenePacker.Capacity.substeps).contains(substeps), "substeps out of range") }
    }
    /// Solver iterations per substep. Starts at the scene's.
    var iterations: Int
    /// Gravity. Starts at the scene's.
    var gravity: SIMD3<Float> {
        get { gravityState.uniform }
        set { setRuntimeUniformGravity(newValue) }
    }
    var gravityState: SteelGravityState

    /// Replace gravity for all independent planes. A single vector broadcasts to every plane.
    public func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        try setRuntimeWorldGravity(vectors)
    }

    func writeGravity(world: Int) {
        let slot = Int(scene.constants["P_WORLD_GRAVITY"]!)
        let table = worldContents(buffers[.poses]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        table[slot] = SIMD4(gravityState.worldOverrides[world], 0)
    }
    /// Contacts are detected once per frame, from each body's motion at that moment. With a slack,
    /// they are detected again within the frame when a body leaves the path that motion gave it
    /// by more than this fraction of its bounding radius, so a contact the candidates missed is
    /// found while the bodies overlap by about that much at most; on scenes full of bouncing or
    /// pouring bodies that is most substeps. Nil: once per frame only, and such a contact is found
    /// at the next frame.
    public var detectionSlack: Float?
    /// Rebuild the collision candidates each substep. Use this when the application needs
    /// contacts for the current poses even after an unexpected impact or change in motion.
    /// Takes precedence over adaptive detection slack.
    public var detectsContactsEverySubstep = false
    /// Explicit collision detection cadence (`N_col`): run broad/narrow/coloring every `K` substeps.
    /// When `nil`, defaults to `1` if `detectsContactsEverySubstep` is true, else `substeps` (once per frame).
    public var collisionInterval: Int?
    /// Relinearization / `prepare` cadence (`N_prep`): freeze prepare across this many micro-steps of `dt`
    /// with linear gap advance, split free-body loads, and mean-velocity integration once per block.
    /// Explicit invalid values or unsupported features throw `SteelConfigurationError.unsupported`.
    public var prepareInterval: Int = 1
    /// Reason why `prepareInterval > 1` is unsupported on this scene, or `nil` if allowed.
    public var prepareIntervalFallbackReason: String? {
        Self.fallbackReason(
            scene: scene, contactGapGate: runtimeOptions.contactGapGate,
            detectionSlack: detectionSlack, globalContactWorlds: globalContactWorlds)
    }
    private static func fallbackReason(
        scene: ColoredPackedScene, contactGapGate: Float,
        detectionSlack: Float?, globalContactWorlds: Int
    ) -> String? {
        if (scene.constants["WIDE"] ?? 0) != 0 { return "wide sequenced solve" }
        if (scene.constants["COMPL"] ?? 0) != 0 { return "contactCompliance" }
        if (scene.constants["TORS"] ?? 0) != 0 { return "torsion friction" }
        if (scene.constants["ADHESION"] ?? 0) != 0 { return "contact adhesion" }
        if (scene.constants["NPIN"] ?? 0) != 0 { return "closure constraints" }
        if (scene.constants["NLOOP"] ?? 0) > 0 { return "loop joints" }
        if (scene.constants["NMIMIC"] ?? 0) > 0 { return "mimic joints" }
        if (scene.constants["FMODE"] ?? 0) != 0 { return "coupled friction mode" }
        if (scene.constants["PINCH_BLOCKS"] ?? 0) != 0 { return "pinchBlocks" }
        if (scene.constants["HAS_CABLE"] ?? 0) != 0 || (scene.constants["HAS_CABLE_DAHL"] ?? 0) != 0 { return "cables" }
        if contactGapGate.isFinite && contactGapGate < 1e20 { return "finite contactGapGate" }
        if (detectionSlack ?? 0) > 0 { return "adaptive detectionSlack" }
        if globalContactWorlds > 0 { return "globalContactWorlds" }
        return nil
    }
    /// Validates `prepareInterval` and `collisionInterval` against `frameSubsteps` (defaulting to `substeps`), guardrails, and each other.
    public func validateAmortizationIntervals(frameSubsteps: Int? = nil) throws {
        let targetSubsteps = frameSubsteps ?? substeps
        try Self.validateAmortizationIntervals(
            prepareInterval: prepareInterval, collisionInterval: collisionInterval,
            effectiveCollisionInterval: effectiveCollisionInterval(forSubsteps: targetSubsteps),
            substeps: targetSubsteps,
            fallbackReason: prepareIntervalFallbackReason)
    }
    private static func validateAmortizationIntervals(
        prepareInterval: Int, collisionInterval: Int?,
        effectiveCollisionInterval: Int, substeps: Int,
        fallbackReason: String?
    ) throws {
        if prepareInterval <= 0 || prepareInterval > substeps {
            throw SteelConfigurationError.unsupported(
                "prepareInterval (\(prepareInterval)) must be in 1...\(substeps)")
        }
        if let col = collisionInterval, col <= 0 || col > substeps {
            throw SteelConfigurationError.unsupported(
                "collisionInterval (\(col)) must be in 1...\(substeps)")
        }
        if prepareInterval > 1, let reason = fallbackReason {
            throw SteelConfigurationError.unsupported(
                "prepareInterval > 1 is unsupported with \(reason)")
        }
        if prepareInterval > effectiveCollisionInterval {
            throw SteelConfigurationError.unsupported(
                "prepareInterval (\(prepareInterval)) cannot exceed effectiveCollisionInterval (\(effectiveCollisionInterval))")
        }
    }
    /// Effective collision cadence (`N_col`) after applying `detectsContactsEverySubstep` and clamping to `[1, targetSubsteps]`.
    private func effectiveCollisionInterval(forSubsteps targetSubsteps: Int) -> Int {
        if globalContactWorlds > 0 || detectsContactsEverySubstep || (detectionSlack ?? 0) > 0 { return 1 }
        if let explicit = collisionInterval { return min(max(explicit, 1), targetSubsteps) }
        return targetSubsteps
    }
    /// Effective collision cadence (`N_col`) after applying `detectsContactsEverySubstep` and clamping to `[1, substeps]`.
    public var effectiveCollisionInterval: Int {
        effectiveCollisionInterval(forSubsteps: substeps)
    }
    /// Effective prepare cadence (`N_prep`) after applying safety guardrails and clamping to `effectiveCollisionInterval`.
    public var effectivePrepareInterval: Int {
        let requested = max(prepareInterval, 1)
        guard requested > 1 else { return 1 }
        if prepareIntervalFallbackReason != nil { return 1 }
        return min(requested, effectiveCollisionInterval)
    }
    /// Whether the iteration count can change: a scene that starts friction at a fixed iteration
    /// compiles that iteration into its kernels.
    var iterationsAreAdjustable: Bool { true }

    struct Dispatch {
        let stage: ColoredStage
        var strides: [UInt64]
        var pipeline: MTLComputePipelineState
        var bindings: [(index: Int, buffer: MTLBuffer)]
        /// Threadgroup counts, or nil where the host picks the count per frame.
        let groups: MTLSize?
        let threads: MTLSize
    }

    /// Independent buffer planes; topology and clocks are shared, mutable state is not.
    public let batchWorlds: Int
    let queue: MTLCommandQueue
    // Two device history generations, also inspected by the selective invalidation paths.
    var frictionHistory: MTLBuffer { buffers[.warmStart]! }
    var buffers: [ColoredBuffer: MTLBuffer] = [:]
    var observationTimeStep: Float = 0
    var observationWorlds: Set<Int> = []
    let jointResponse: MTLBuffer
    /// Every body's twist after the last substep, every body's twist at the last detection, and
    /// the path that twist gives each body's centre
    /// (`request_detection` in Solve.metal).
    let motion: MTLBuffer
    /// The rows of the closures between bodies, with the impulse each has accumulated and whether
    /// it has broken (Common.metal, ClosureRecord).
    let closureRows: MTLBuffer
    /// Threadgroups of the narrow phase in the frame being encoded.
    var narrowGroups = 1024
    /// The stages a substep encodes, in order, and the loop stages of a sequenced step by the
    /// stage they belong to.
    var dispatches: [Dispatch] = []
    var loopDispatches: [ColoredStage: Dispatch] = [:]
    /// Threadgroups of 256 threads an M5 runs at once: a loop dispatched over more only queues.
    private static let concurrentGroups = 32
    /// The parameter slot shared by the parts of a sequenced stage.
    private var sequencedParameterSlot = 0
    private var partSeconds: [String: (seconds: Double, dispatches: Int)]?
    private var partError: Error?
    /// A scene of thousands of bodies: the host sequences prepare and the solve (Prepare.metal,
    /// Solve.metal).
    private let sequencesSolve: Bool
    private let sweepSchedule:
        (contactsThenJoints: Bool, momentum: Bool, patches: Bool, torsion: Bool, velocityIterations: Int, colors: Int)
    /// The exact colors whose rows get a dispatch of their own in a sweep, and the threadgroups of
    /// each, for the frame being encoded. Any choice solves every row.
    private var colorDispatches = (colors: 16, groups: 8, unitGroups: 8)
    /// Threadgroups of the per-substep contact update in the frame being encoded.
    private var updateGroups = 16
    /// Coloring rounds dispatched over many threadgroups at a detection of the frame being encoded.
    private var coloringRounds = 32
    private var twistObservation: (pipeline: MTLComputePipelineState, scratch: MTLBuffer, output: MTLBuffer)?
    private let parameters: MTLBuffer
    // Each slot holds the viewer world parameters followed by the common unpicked parameters.
    let parameterStride = 2 * MemoryLayout<StepParameters>.stride
    /// Frames whose parameter blocks may be in use by the GPU at once.
    private static let framesInFlight = 3
    let inFlight = DispatchSemaphore(value: ColoredSolver.framesInFlight)
    var stateBridge: ColoredStateBridge?
    var substepCount = 0
    var prepBlockCount = 0
    var hadBodyWrenches = false
    private(set) var initialCoordinates: [Float] = []
    private(set) var initialRates: [Float] = []
    var phase: Double = 0
    var pick: (local: SIMD4<Float>, target: SIMD4<Float>)?
    /// Whether each world has its own model table: the first edit of one world separates them.
    var perWorldSceneFloats = false
    let initialPerWorldSceneFloats: [Data]?
    let initialPerWorldBuffers: [ColoredBuffer: [Data]]?
    let sparseContext: AnyObject?
    let sparseScratchBuffers: [AnyObject]
    var sparseScratchMapped = false
    let usesSharedMeshSDFBuffers: Bool
    /// The model tables last uploaded. Live edits write the uploaded tables in place and persist
    /// through any reset that loads the same tables.
    let meshSDFBuffers: [MTLBuffer]
    private let meshChunkScratch: MTLBuffer?
    private let meshChunkPipeline: MTLComputePipelineState?
    private let meshChunkMaxPairs: Int
    private let meshChunkCount: Int
    private static let meshChunkSlots = 240
    private static let meshChunkThreads = 256
    var uploadedMeshSDF: [ColoredPackedScene.MeshSDFBuffer] = []
    var uploadedModel: (floats: ColoredPackedScene.Contents?, words: ColoredPackedScene.Contents?)?
    let bodyTable: Int
    let keepWarm: GPUKeepWarm?

    /// - Parameter keepsGPUWarm: hold the GPU at its working clock between frames (see
    ///   `GPUKeepWarm`). Without it a frame paced at display rate takes about three times longer.
    public convenience init(
        scene: ColoredPackedScene, device: MTLDevice, keepsGPUWarm: Bool = true, batchWorlds: Int = 1
    ) throws {
        try self.init(
            scene: scene, device: device, keepsGPUWarm: keepsGPUWarm, batchWorlds: batchWorlds,
            sharedQueue: nil, sharedSparseContext: nil, sharedMeshSDFBuffers: nil,
            perWorldSceneFloats: nil, perWorldInitialBuffers: nil)
    }

    init(
        scene: ColoredPackedScene,
        device: MTLDevice,
        keepsGPUWarm: Bool = true,
        batchWorlds: Int = 1,
        sharedQueue: MTLCommandQueue? = nil,
        sharedSparseContext: AnyObject? = nil,
        sharedMeshSDFBuffers: [MTLBuffer]? = nil,
        perWorldSceneFloats: [Data]? = nil,
        perWorldInitialBuffers: [ColoredBuffer: [Data]]? = nil
    ) throws {
        precondition(MemoryLayout<StepParameters>.stride == 176, "StepParameters must match StepParams in Common.metal")
        var scene = scene
        // A smaller scan covers these articulations while leaving room for other worlds.
        if batchWorlds > 1, scene.constants["WIDE"] == 0,
            let articulations = scene.constants["NA"], articulations <= 256
        {
            scene.constants["PWG"] = 256
        }

        guard batchWorlds > 0 else {
            throw ColoredSolverError.scene("independent batching requires a positive world count")
        }
        let resolvedFloatPlanes = perWorldSceneFloats ?? scene.perWorldSceneFloats
        if let resolvedFloatPlanes, batchWorlds > 1 {
            guard resolvedFloatPlanes.count == batchWorlds else {
                throw ColoredSolverError.scene("per-world scene float count (\(resolvedFloatPlanes.count)) must match batchWorlds (\(batchWorlds))")
            }
        }
        let resolvedInitialBuffers = perWorldInitialBuffers ?? scene.perWorldInitialBuffers
        if let resolvedInitialBuffers, batchWorlds > 1 {
            for (key, planes) in resolvedInitialBuffers {
                guard planes.count == batchWorlds else {
                    throw ColoredSolverError.scene("per-world initial \(key.rawValue) count (\(planes.count)) must match batchWorlds (\(batchWorlds))")
                }
            }
        }
        self.batchWorlds = batchWorlds
        self.scene = scene
        self.initialPerWorldSceneFloats = batchWorlds > 1 ? resolvedFloatPlanes : nil
        self.initialPerWorldBuffers = batchWorlds > 1 ? resolvedInitialBuffers : nil
        self.perWorldSceneFloats = batchWorlds > 1 && resolvedFloatPlanes != nil
        hasFreeSpeedLimits = scene.constants["VLIM_FREE"] == 1
        if !scene.unsolvableGlobalArticulations.isEmpty {
            let ids = Array(scene.unsolvableGlobalArticulations.prefix(16))
            let warning = "Steel: global articulations \(ids) can contact responsive bodies outside world zero. " +
                "These cross-world contacts are dropped and reported by constraint status.\n"
            FileHandle.standardError.write(Data(warning.utf8))
        }
        runtimeOptions = scene.runtimeOptions
        if runtimeOptions.contactSurfaceNormalVelocity {
            throw SteelConfigurationError.unsupported("contact_surface_normal_velocity is not supported: steel-metal has no surface-velocity input buffer")
        }
        if runtimeOptions.scaleSaturatedDrives && Int(scene.constants["MASS_INTERVAL"] ?? 1) > 1 {
            throw SteelConfigurationError.unsupported("scaleSaturatedDrives (drive_mode=\"scaled\") requires massMatrixInterval == 1")
        }
        globalContactWorlds = Int(scene.constants["GLOBAL_CONTACT_WORLDS"] ?? 0)
        self.device = device
        substeps = scene.substeps
        prepareInterval = Int(scene.constants["PREP_INTERVAL"] ?? 1)
        frameDuration = 1 / scene.framesPerSecond
        iterations = scene.iterations
        gravityState = SteelGravityState(
            uniform: scene.gravity,
            usesAuthored: scene.constants["HAS_LOCAL_GRAVITY"] == 1)
        let initEffectiveCollision = globalContactWorlds > 0 ? 1 : substeps
        let initFallbackReason = Self.fallbackReason(
            scene: scene, contactGapGate: runtimeOptions.contactGapGate,
            detectionSlack: nil, globalContactWorlds: globalContactWorlds)
        try Self.validateAmortizationIntervals(
            prepareInterval: prepareInterval, collisionInterval: nil,
            effectiveCollisionInterval: initEffectiveCollision, substeps: substeps,
            fallbackReason: initFallbackReason)
        let resolvedQueue: MTLCommandQueue
        if let sharedQueue, sharedQueue.device.registryID == device.registryID {
            resolvedQueue = sharedQueue
        } else {
            guard let created = device.makeCommandQueue() else { throw ColoredSolverError.device("no command queue") }
            created.label = "steel colored step"
            resolvedQueue = created
        }
        self.queue = resolvedQueue
        keepWarm = keepsGPUWarm ? try GPUKeepWarm(device: device) : nil

        var localSparseContext: AnyObject? = nil
        var localSparseBuffers: [AnyObject] = []
        // Enable placement-sparse private scratch for batched colored solvers sharing a
        // MetalSparseContext (unless STEEL_SPARSE_COLORED=0), and keep single standalone
        // ColoredSolver instances on shared storage unless opted in via STEEL_SPARSE_COLORED=1
        // so diagnostic/test inspection of rawContacts stays readable on CPU.
        let sparseEnv = ProcessInfo.processInfo.environment["STEEL_SPARSE_COLORED"]
        let sparseEnabled = (sharedSparseContext != nil && sparseEnv != "0") || sparseEnv == "1"
        if sparseEnabled, #available(macOS 26.0, iOS 26.0, *), MetalSparseContext.isSupported(on: device) {
            if let existing = sharedSparseContext as? MetalSparseContext,
               existing.device.registryID == device.registryID
            {
                existing.attach(to: resolvedQueue)
                localSparseContext = existing
            } else if let created = try? MetalSparseContext(device: device) {
                created.attach(to: resolvedQueue)
                localSparseContext = created
            }
        }

        var strides: [ObjectIdentifier: UInt64] = [:]
        func makeBuffer(_ length: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard length <= Int.max - 255 else { throw ColoredSolverError.device("buffer size overflow") }
            let plane = (max(length, 1) + 255) / 256 * 256
            let (total, overflow) = plane.multipliedReportingOverflow(by: shared ? 1 : batchWorlds)
            guard !overflow, total <= device.maxBufferLength else {
                throw ColoredSolverError.device("batched buffer exceeds device limit: \(label)")
            }
            guard let buffer = device.makeBuffer(length: total, options: .storageModeShared) else {
                throw ColoredSolverError.device("no memory for \(label) (\(length) bytes)")
            }
            buffer.label = label
            memset(buffer.contents(), 0, total)
            strides[ObjectIdentifier(buffer)] = shared ? 0 : UInt64(plane)
            return buffer
        }
        func makeGPUOnlyScratchBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard length <= Int.max - 255 else { throw ColoredSolverError.device("buffer size overflow") }
            let plane = (max(length, 1) + 255) / 256 * 256
            let (total, overflow) = plane.multipliedReportingOverflow(by: batchWorlds)
            guard !overflow, total <= device.maxBufferLength else {
                throw ColoredSolverError.device("batched buffer exceeds device limit: \(label)")
            }
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext,
               total >= ctx.heaps.pageSizeBytes,
               let sparse = try? ctx.makeBuffer(capacity: total, label: "colored sparse \(label)")
            {
                localSparseBuffers.append(sparse)
                strides[ObjectIdentifier(sparse.mtlBuffer)] = UInt64(plane)
                return sparse.mtlBuffer
            }
            return try makeBuffer(length, label, shared: false)
        }
        let sparseColoredBufferKeys: Set<ColoredBuffer> = [.pairs, .rawContacts, .sortScratch]
        for buffer in ColoredBuffer.allCases {
            guard let contents = scene.buffers[buffer] else {
                throw ColoredSolverError.scene("the packed scene has no \(buffer.rawValue) buffer")
            }
            if sparseColoredBufferKeys.contains(buffer) && contents.initial == nil {
                buffers[buffer] = try makeGPUOnlyScratchBuffer(contents.size, buffer.rawValue)
            } else {
                let isShared = buffer == .sceneWords || (buffer == .sceneFloats && !self.perWorldSceneFloats)
                buffers[buffer] = try makeBuffer(contents.size, buffer.rawValue, shared: isShared)
            }
        }
        if let sharedMeshSDFBuffers, sharedMeshSDFBuffers.count == scene.meshSDFBuffers.count {
            meshSDFBuffers = sharedMeshSDFBuffers
            for buffer in sharedMeshSDFBuffers { strides[ObjectIdentifier(buffer)] = 0 }
            usesSharedMeshSDFBuffers = true
            uploadedMeshSDF = scene.meshSDFBuffers
        } else {
            meshSDFBuffers = try zip(scene.meshSDFBuffers, ["SDF shape headers", "SDF distance grids", "SDF samples"])
                .map { try makeBuffer($0.0.size, $0.1, shared: true) }
            usesSharedMeshSDFBuffers = false
        }
        func constant(_ name: String) throws -> Int {
            guard let value = scene.constants[name] else {
                throw ColoredSolverError.scene("the packed scene has no constant \(name)")
            }
            return Int(value)
        }
        jointResponse = try makeBuffer(max(try constant("ND") * constant("NDA"), 1) * 4, "joint response")
        let candidates = try makeGPUOnlyScratchBuffer((1 + 8 * (try constant("MAXC"))) * 16, "contact candidates")
        motion = try makeBuffer(max(5 * (try constant("NB")), 1) * 16, "body motion")
        closureRows = try makeBuffer(max(try constant("NPIN"), 1) * constant("PINR") * 16, "closure rows")
        // Per-body scratch for scenes too large for threadgroup memory (Common.metal, BODY_SCRATCH).
        let bodySlots = try constant("NBP"), linkSlots = try constant("NLP")
        let buckets = try constant("GRID_BUCKETS")
        let grid = try makeBuffer((2 * buckets + 1 + 24 * (try constant("NS"))) * 4, "broad-phase grid")
        sequencesSolve = scene.constants["WIDE"] == 1
        sweepSchedule = (
            contactsThenJoints: scene.constants["CTI"] == 1, momentum: scene.constants["NEST"] == 1,
            patches: scene.constants["PATCH"] == 1, torsion: scene.constants["TORS"] == 1,
            velocityIterations: try constant("VELITERS"), colors: try constant("NCOL")
        )
        let responses = try makeGPUOnlyScratchBuffer(try constant("MAXC") * constant("RSP") * 16, "link responses")
        let responseRecords = scene.constants["HAS_FREE_ARMATURE"] == 1 ? 6 : 3
        let bodyResponse = try makeBuffer(max(try constant("NB"), 1) * responseRecords * 16, "body responses")
        let jointRates = try makeBuffer(max(try constant("NDP"), 1) * 4, "joint rates")
        let momentum = try makeBuffer(8, "momentum")
        let solveScratch = try makeBuffer(2 * (try constant("NBP2")) * 16, "solve body scratch")
        let prepareScratch = try makeBuffer((bodySlots + linkSlots) * 4, "prepare body scratch")
        let colorScratch = try makeBuffer(bodySlots * (try constant("NCOLW")) * 4, "coloring masks")
        let coloringWork = try makeGPUOnlyScratchBuffer(try constant("MAXC") * 16, "coloring work")
        sparseContext = localSparseContext
        sparseScratchBuffers = localSparseBuffers
        // Two more words: the contacts a coloring round left uncolored, and whether the coloring is finished.
        let countScratch = try makeBuffer((bodySlots + 2) * 4, "coloring counts")
        parameters = try makeBuffer(
            parameterStride * ColoredScenePacker.Capacity.substeps * (Self.framesInFlight + 1), "step parameters", shared: true)

        bodyTable = try constant("SF_BODY")
        var shaderConstants = scene.constants
        if sequencesSolve && batchWorlds > 1 { shaderConstants["WIDE_BATCHED"] = 1 }
        let shaders = ColoredShaders(constants: shaderConstants)
        func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        let shapes = try constant("NS")
        if scene.constants["HAS_MESH_SDF"] == 1 {
            let meshShapeCount: Int = {
                guard let data = scene.buffers[.sceneFloats]?.initial,
                      let shapeBase = scene.constants["SF_SHAPE"] else { return 0 }
                let base = Int(shapeBase), stride = ColoredPackedScene.shapeStride
                return data.withUnsafeBytes { raw in
                    let records = raw.bindMemory(to: SIMD4<Float>.self)
                    var count = 0
                    for s in 0..<shapes where base + s * stride + 6 < records.count {
                        if UInt32(records[base + s * stride + 6].x) == 11 { count += 1 }
                    }
                    return count
                }
            }()
            let chunks = batchWorlds == 1 ? 64 : (batchWorlds <= 4 ? 16 : (batchWorlds <= 8 ? 8 : 1))
            if meshShapeCount >= 2 && chunks > 1 {
                let possiblePairs = max(1, shapes * (shapes - 1) / 2)
                meshChunkMaxPairs = min(possiblePairs, scene.capacity.pairs, chunks >= 64 ? 16 : 32)
                meshChunkCount = chunks
                let entries = 1 + meshChunkMaxPairs * meshChunkCount * Self.meshChunkSlots
                let scratch = try makeBuffer(entries * MemoryLayout<SIMD2<UInt32>>.stride, "mesh SDF chunk scratch")
                let planeStride = Int(strides[ObjectIdentifier(scratch)]!)
                for world in 0..<batchWorlds {
                    (scratch.contents() + world * planeStride).storeBytes(
                        of: SIMD2<UInt32>(UInt32(meshChunkMaxPairs), UInt32(meshChunkCount)),
                        as: SIMD2<UInt32>.self)
                }
                meshChunkScratch = scratch
            } else {
                meshChunkMaxPairs = 0
                meshChunkCount = 1
                let scratch = try makeBuffer(MemoryLayout<SIMD2<UInt32>>.stride, "mesh SDF chunk scratch")
                let planeStride = Int(strides[ObjectIdentifier(scratch)]!)
                for world in 0..<batchWorlds {
                    (scratch.contents() + world * planeStride).storeBytes(
                        of: SIMD2<UInt32>(0, 1), as: SIMD2<UInt32>.self)
                }
                meshChunkScratch = scratch
            }
        } else {
            meshChunkScratch = nil
            meshChunkMaxPairs = 0
            meshChunkCount = 1
        }
        let collision = try ColoredContactDetection(
            rawPoints: buffers[.rawContacts]!, counters: buffers[.counters]!, pointCapacity: constant("MAXC"),
            shapes: shapes, gridLevels: constant("GRID_LEVELS"), usesCellMasks: scene.constants["PAIR_CELL_MASKS"] == 1)
        let contacts = collision.manifolds.capacity
        // The sorted list is complete before reduction. Its old raw buffer can hold the
        // current keys and survivor flags.
        let reductionInputs: [(Int, ColoredBuffer)] = [
            (0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (14, .rawContacts),
        ]
        let solvePlan: [ColoredStagePlan] = [
            (
                .contactSortBlocks, [(6, .contacts), (13, .sortScratch)],
                size(contacts / (try constant("CSB"))), size(try constant("CSB") / 2)
            ),
            (
                .contactSortMerge, [(6, .contacts), (13, .sortScratch)],
                size(contacts / 1024), size(256)
            ),
            (.reductionKeys, reductionInputs, nil, size(64)),
            (.reductionWinners, reductionInputs, nil, size(64)),
            (
                .contactReduce,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(try constant("PWG"))
            ),
            (
                .contactReduceWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.wideThreads)
            ),
            (
                .contactRefresh,
                [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)],
                size(1), size(Code.refreshThreads)
            ),
            (
                .contactRefreshWide,
                [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)],
                nil, size(Code.wideThreads)
            ),
            (.contactUpdate, [(2, .poses), (6, .contacts)], nil, size(Code.wideThreads)),
            (
                .prepare,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(try constant("PWG"))
            ),
            (
                .prepareWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.wideThreads)
            ),
            (
                .solve,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule),
                    (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(Code.solveThreads)
            ),
            (
                .solveWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule),
                    (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.solveThreads)
            ),
        ]
        let stages = ColoredStage.stages(constants: scene.constants)
        // Every stage compiles at once: each library and pipeline builds in its own compiler process.
        // For meshSDFContacts with chunking enabled, compile the stage library once and build both
        // `narrow_phase` (Pass 2) and `mesh_sdf_chunks` (Pass 1) from that shared library.
        let plan = (collision.stages + solvePlan).filter { stages.compiled.contains($0.0) }
        let needsMeshChunks = meshChunkMaxPairs > 0 && meshChunkCount > 1
        let built = try concurrentMap(plan.count) { index -> (MTLComputePipelineState, MTLComputePipelineState?) in
            let stage = plan[index].0
            let threads = plan[index].3
            if stage.usesMeshSDF && needsMeshChunks {
                let lib = try shaders.library(stage, device: device)
                let pair = try concurrentMap(2) { which -> MTLComputePipelineState in
                    let kernelName = which == 0 ? stage.kernel : "mesh_sdf_chunks"
                    let maxThreads = which == 0 ? threads.width * threads.height : Self.meshChunkThreads
                    let label = which == 0 ? stage.rawValue : "meshSDFChunks"
                    return try Self.makePipeline(stage, kernel: kernelName, in: lib, maxThreads: maxThreads, label: label, device: device)
                }
                return (pair[0], pair[1])
            }
            return (try Self.makePipeline(stage, threads: threads, shaders: shaders, device: device), nil)
        }
        meshChunkPipeline = built.compactMap(\.1).first
        for (index, (stage, uses, groups, threads)) in plan.enumerated() {
            let pipeline = built[index].0
            if stage.usesMeshSDF, pipeline.threadExecutionWidth != 32 {
                throw ColoredSolverError.scene("mesh SDF collision requires a 32-lane SIMD group")
            }
            var bindings = uses.map { (index: $0.0, buffer: buffers[$0.1]!) }
            bindings += collision.bindings(for: stage, motion: motion, grid: grid)
            if stage.usesMeshSDF {
                bindings += meshSDFBuffers.enumerated().map { (index: 21 + $0.offset, buffer: $0.element) }
                if let meshChunkScratch { bindings.append((index: 24, buffer: meshChunkScratch)) }
            }
            if stage == .solve || stage == .solveWide {
                bindings += [
                    (index: 12, buffer: jointResponse), (index: 6, buffer: motion), (index: 17, buffer: bodyResponse),
                    (index: 18, buffer: responses),
                ]
                bindings.append((index: 14, buffer: solveScratch))
                // What a solve the host sequences keeps between its dispatches.
                if sequencesSolve { bindings += [(index: 5, buffer: momentum), (index: 13, buffer: jointRates)] }
            }
            // Prepare builds the closures' rows and the solve sweeps them.
            if stage == .prepare || stage == .prepareWide || stage == .solve || stage == .solveWide {
                bindings.append((index: 19, buffer: closureRows))
            }
            if stage == .contactUpdate { bindings.append((index: 12, buffer: candidates)) }
            if stage == .contactRefresh || stage == .contactRefreshWide {
                bindings += [
                    (index: 5, buffer: coloringWork),
                    (index: 12, buffer: candidates), (index: 13, buffer: colorScratch),
                    (index: 14, buffer: countScratch),
                ]
            }
            if stage == .prepare || stage == .prepareWide || stage == .contactReduce || stage == .contactReduceWide {
                bindings += [(index: 12, buffer: prepareScratch), (index: 13, buffer: responses)]
            }
            if stage == .contactReduce, scene.constants["REDUCE_RUNS"] == 1 {
                bindings.append((index: 14, buffer: buffers[.rawContacts]!))
            }
            var bindingStrides = [UInt64](repeating: 0, count: 27)
            for binding in bindings where binding.index < bindingStrides.count { bindingStrides[binding.index] = strides[ObjectIdentifier(binding.buffer)]! }
            let dispatch = Dispatch(
                stage: stage, strides: bindingStrides, pipeline: pipeline, bindings: bindings, groups: groups, threads: threads)
            if stages.encoded.contains(stage) { dispatches.append(dispatch) }
            if let owner = stages.encoded.first(where: { $0.loops == stage }) { loopDispatches[owner] = dispatch }
        }
        reset()
        // All independent planes start with the same packed model. Keep one copy
        // for validating an upload before it clears live state and contact history.
        var q = [Float](repeating: 0, count: jointCoordinateCount)
        var qd = [Float](repeating: 0, count: jointDofCount)
        readJointState(coordinates: &q, rates: &qd)
        initialCoordinates = q
        initialRates = qd
    }

    private static func makePipeline(_ stage: ColoredStage, kernel: String, in library: MTLLibrary,
                                     maxThreads: Int, label: String,
                                     device: MTLDevice) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: kernel) else {
            throw ColoredShaderError.missingKernel(stage)
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = fn
        descriptor.maxTotalThreadsPerThreadgroup = maxThreads
        descriptor.label = label
        do { return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil) }
        catch { throw ColoredShaderError.compile(stage: stage, message: "\(error)") }
    }

    private static func makePipeline(_ stage: ColoredStage, threads: MTLSize, shaders: ColoredShaders,
                                     device: MTLDevice) throws -> MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = try shaders.function(stage, device: device)
        descriptor.maxTotalThreadsPerThreadgroup = threads.width * threads.height
        descriptor.label = stage.rawValue
        do { return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil) }
        catch { throw ColoredShaderError.compile(stage: stage, message: "\(error)") }
    }

    /// The buffer holding body poses: for body b, its centre of mass at float4 index `2 b` and its
    /// orientation (x, y, z, w) at `2 b + 1`.
    var poses: MTLBuffer { buffers[.poses]! }

    func worldContents(_ buffer: MTLBuffer, _ world: Int) -> UnsafeMutableRawPointer {
        precondition((0..<batchWorlds).contains(world))
        return buffer.contents() + world * (buffer.length / batchWorlds)
    }
    /// Body flags in scene order, read after the last GPU step completes.
    public func bodyAwake(world: Int = 0) -> [Bool] {
        guard scene.constants["SLEEP"] == 1 else { return Array(repeating: true, count: scene.bodyCount) }
        let records = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let firstBody = bodyTable
        let firstSleep = Int(scene.constants["A_SLP"]!)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        return (0..<scene.bodyCount).map { body in
            let record = records[firstBody + body * 8]
            let articulation = Int(record.z)
            let node = articulation >= 0 ? scene.bodyCount + articulation : body
            return state[firstSleep + node * 4 + 1] == 0
        }
    }

    /// World-space angular and COM linear velocity of each body at its current configuration.
    public func bodyTwists(world: Int) throws -> [SteelBodyTwist] {
        guard (0..<batchWorlds).contains(world) else { throw ColoredSolverError.scene("body twist world is out of range") }
        waitUntilIdle()
        let twists = buffers[.twists]!, bytes = scene.bodyCount * 32
        var records = worldContents(twists, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let count = Int(scene.constants["NA"] ?? 0)
        if count > 0 {
            let art = buffers[.articulations]!, plane = art.length / batchWorlds
            if twistObservation == nil {
                let fn = try ColoredShaders(constants: scene.constants).function(.prepare, kernel: "read_articulated_twists", device: device)
                guard let scratch = device.makeBuffer(length: plane, options: .storageModeShared),
                      let output = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw ColoredSolverError.device("cannot allocate articulated twist observation")
                }
                twistObservation = (try device.makeLabeledPipeline(fn), scratch, output)
            }
            let query = twistObservation!
            let first = Int(scene.constants["A_Q"]!) * 4, end = (Int(scene.constants["A_QD"]!) + Int(scene.constants["ND"]!)) * 4
            (query.scratch.contents() + first).copyMemory(from: worldContents(art, world) + first, byteCount: end - first)
            query.output.contents().copyMemory(from: records, byteCount: bytes)
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw ColoredSolverError.device("cannot encode articulated twist observation")
            }
            encoder.setComputePipelineState(query.pipeline)
            let model = buffers[.sceneFloats]!
            encoder.setBuffer(model, offset: perWorldSceneFloats ? world * (model.length / batchWorlds) : 0, index: 0)
            encoder.setBuffer(buffers[.sceneWords]!, offset: 0, index: 1)
            encoder.setBuffer(query.scratch, offset: 0, index: 2)
            encoder.setBuffer(query.output, offset: 0, index: 3)
            var params = StepParameters()
            encoder.setBytes(&params, length: MemoryLayout<StepParameters>.stride, index: 4)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(count, query.pipeline.threadExecutionWidth), height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            records = query.output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        }
        return (0..<scene.bodyCount).map { b in
            scene.passthroughTwists[b] ?? SteelBodyTwist(linear: simd_make_float3(records[2 * b]),
                                                         angular: simd_make_float3(records[2 * b + 1]))
        }
    }

    public func bodyPoses(world: Int) -> [Float] {
        let p = worldContents(poses, world).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: p, count: scene.bodyCount * 8))
    }


    /// Body b's frame in the world, from its centre-of-mass pose: position and orientation
    /// (x, y, z, w). Reads the poses of the last completed frame.
    public func bodyFrame(_ body: Int, world: Int = 0) -> (position: SIMD3<Float>, orientation: SIMD4<Float>) {
        precondition((0..<scene.bodyCount).contains(body), "body index outside scene")
        let pose = worldContents(poses, world).bindMemory(to: SIMD4<Float>.self, capacity: scene.bodyCount * 2)
        let centre = pose[body * 2], q = pose[body * 2 + 1]
        return (SIMD3(centre.x, centre.y, centre.z) - Self.rotate(q, centreOfMass(body, world: world)), q)
    }

    /// A body's centre of mass in its own frame.
    func centreOfMass(_ body: Int, world: Int = 0) -> SIMD3<Float> {
        let records = sceneFloatRecords(world)
        let record = records[bodyTable + body * 8 + 1]
        return SIMD3(record.x, record.y, record.z)
    }

    private static func rotate(_ q: SIMD4<Float>, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let u = SIMD3(q.x, q.y, q.z)
        return v + 2 * simd_cross(u, simd_cross(u, v) + q.w * v)
    }

    public var jointCoordinateCount: Int { scene.jointLayout.coordinate.count }
    public var jointDofCount: Int { scene.jointLayout.dof.count }

    /// The joint coordinates and rates of the last finished frame, in the input's layout and the
    /// serial model's conventions (`ColoredPackedScene.FreeRoot`). Call with no frame in flight.
    public func readJointState(coordinates: inout [Float], rates: inout [Float], world: Int = 0) {
        readJointState(coordinates: &coordinates, rates: &rates, world: world, coordinateOffset: 0, rateOffset: 0)
    }

    func readJointState(coordinates: inout [Float], rates: inout [Float], world: Int, coordinateOffset: Int, rateOffset: Int) {
        let layout = scene.jointLayout
        precondition(coordinates.count >= coordinateOffset + jointCoordinateCount && rates.count >= rateOffset + jointDofCount)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstCoordinate = Int(scene.constants["A_Q"] ?? 0), firstRate = Int(scene.constants["A_QD"] ?? 0)
        for (index, packed) in layout.coordinate.enumerated() where packed >= 0 {
            coordinates[coordinateOffset + index] = state[firstCoordinate + packed]
        }
        for (index, packed) in layout.dof.enumerated() where packed >= 0 { rates[rateOffset + index] = state[firstRate + packed] }
        let twists = worldContents(buffers[.twists]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        for (i, value) in layout.closureCoordinates { coordinates[coordinateOffset + i] = value }
        for (i, value) in layout.closureRates { rates[rateOffset + i] = value }
        for cable in layout.extensibleCables {
            let qs = firstCoordinate + layout.coordinate[cable.coordinate]
            let ds = firstRate + layout.dof[cable.dof]
            let qJoint = simd_normalize(Quat(vector: SIMD4<Float>(
                state[qs + 3], state[qs + 4], state[qs + 5], state[qs + 6])))
            let qChild = Quat(vector: SIMD4<Float>(cable.childFrame.rotation))
            let lever = (qJoint * qChild.inverse).act(
                centreOfMass(cable.body, world: world) - SIMD3<Float>(cable.childFrame.position))
            let vOrigin = SIMD3<Float>(state[ds], state[ds + 1], state[ds + 2])
            let omega = SIMD3<Float>(state[ds + 3], state[ds + 4], state[ds + 5])
            let vCom = vOrigin + simd_cross(omega, lever)
            rates[rateOffset + cable.dof] = vCom.x
            rates[rateOffset + cable.dof + 1] = vCom.y
            rates[rateOffset + cable.dof + 2] = vCom.z
        }
        for root in layout.freeRoots {
            let frame = bodyFrame(root.body, world: world)
            func transform(_ pose: ColoredSceneInput.Pose) -> Transform {
                Transform(position: SIMD3<Float>(pose.position), rotation: Quat(vector: SIMD4<Float>(pose.rotation)))
            }
            let frames = (parent: transform(root.parentFrame), child: transform(root.childFrame))
            let toParent = frames.parent.rotation.inverse
            var linear = SIMD3<Float>(), angular = SIMD3<Float>()
            if root.floating {
                // The step keeps a base's rate at the body's origin; the convention is the centre of mass's.
                angular = SIMD3(
                    state[firstRate + layout.dof[root.dof] + 3], state[firstRate + layout.dof[root.dof] + 4],
                    state[firstRate + layout.dof[root.dof] + 5])
                let origin = SIMD3(
                    state[firstRate + layout.dof[root.dof]], state[firstRate + layout.dof[root.dof] + 1],
                    state[firstRate + layout.dof[root.dof] + 2])
                let arm = Self.rotate(frame.orientation, centreOfMass(root.body, world: world) - frames.child.position)
                angular = frames.parent.rotation.act(angular)
                linear = frames.parent.rotation.act(origin) + simd_cross(angular, arm)
            } else {
                // A free body's coordinates: the joint's transform, from the body's pose.
                let pose = simd_quatf(vector: frame.orientation)
                let child = frames.child.rotation
                let rotation = toParent * pose * child
                let position = toParent.act(
                    frame.position + pose.act(frames.child.position) - frames.parent.position)
                for k in 0..<3 { coordinates[coordinateOffset + root.coordinate + k] = position[k] }
                for k in 0..<4 { coordinates[coordinateOffset + root.coordinate + 3 + k] = rotation.vector[k] }
                linear = simd_make_float3(twists[root.body * 2])
                angular = simd_make_float3(twists[root.body * 2 + 1])
            }
            linear = toParent.act(linear)
            angular = toParent.act(angular)
            for k in 0..<3 {
                rates[rateOffset + root.dof + k] = linear[k]
                rates[rateOffset + root.dof + 3 + k] = angular[k]
            }
        }
    }

    /// Closures between bodies that have broken since the last reset.
    var brokenClosures: Int {
        let count = Int(scene.constants["NPIN"] ?? 0), records = Int(scene.constants["PINR"] ?? 0)

        // The last record of a closure's row holds whether it has broken (Common.metal, ClosureRecord).
        return (0..<batchWorlds).reduce(0) { total, world in
            let rows = worldContents(closureRows, world).assumingMemoryBound(to: SIMD4<Float>.self)
            return total + (0..<count).filter { rows[$0 * records + records - 1].x != 0 }.count
        }
    }

    /// Sets the drives' targets, one position and one velocity per dof in the input's layout. They
    /// hold until set again. Call with no frame in flight.
    public func setDriveTargets(positions: [Float], velocities: [Float], world: Int = 0) {
        setDriveTargets(positions: positions[...], velocities: velocities[...], world: world)
    }

    func setDriveTargets(positions: ArraySlice<Float>, velocities: ArraySlice<Float>, world: Int) {
        precondition(positions.count >= jointDofCount && velocities.count >= jointDofCount)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstPosition = Int(scene.constants["A_TGT"] ?? 0), firstVelocity = Int(scene.constants["A_TGTV"] ?? 0)
        for (index, packed) in scene.jointLayout.dof.enumerated() where packed >= 0 {
            state[firstPosition + packed] = positions[positions.startIndex + index]
            state[firstVelocity + packed] = velocities[velocities.startIndex + index]
        }
    }

    /// Applied forces in the public joint layout, held through the next advance.
    func setJointForces(_ forces: ArraySlice<Float>, bodyWrenches wrenches: [Float] = [], world: Int) {
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstJoint = Int(scene.constants["A_JF"] ?? 0)
        let firstBody = Int(scene.constants["A_BF"] ?? 0)
        for (index, packed) in scene.jointLayout.dof.enumerated() where packed >= 0 {
            state[firstJoint + packed] = forces[forces.startIndex + index]
        }
        // Standalone free-root joint forces share the body's world-frame wrench slot.
        // Rebuild the combined value from independent inputs on every control upload.
        if !wrenches.isEmpty || hadBodyWrenches {
            for body in 0..<bodiesPerWorld {
                let source = (world * bodiesPerWorld + body) * 6
                for k in 0..<3 {
                    state[firstBody + body * 8 + k] = wrenches.isEmpty ? 0 : wrenches[source + k]
                    state[firstBody + body * 8 + 4 + k] = wrenches.isEmpty ? 0 : wrenches[source + 3 + k]
                }
            }
        }
        for root in scene.jointLayout.freeRoots where !root.floating {
            let axes = simd_quatf(vector: SIMD4<Float>(root.parentFrame.rotation))
            let d = forces.startIndex + root.dof
            let force = axes.act(SIMD3(forces[d], forces[d + 1], forces[d + 2]))
            let torque = axes.act(SIMD3(forces[d + 3], forces[d + 4], forces[d + 5]))
            for k in 0..<3 {
                let source = (world * bodiesPerWorld + root.body) * 6
                state[firstBody + root.body * 8 + k] = force[k] + (wrenches.isEmpty ? 0 : wrenches[source + k])
                state[firstBody + root.body * 8 + 4 + k] = torque[k] + (wrenches.isEmpty ? 0 : wrenches[source + 3 + k])
            }
        }
    }

    /// Pulls a point of a body, given in the body's frame, toward a target with the mouse spring,
    /// until `releasePick`.
    func setPick(body: Int, localPoint: SIMD3<Float>, target: SIMD3<Float>) {
        pick = (SIMD4(localPoint - centreOfMass(body), Float(body)), SIMD4(target, 1))
    }
    func releasePick() { pick = nil }

    /// The stages a frame encodes, for profiling (`stepProfiled`).
    public var stages: [ColoredStage] { ColoredStage.stages(constants: scene.constants).encoded }

    /// Stops on capacity overflow. Use `checkCapacity()` to handle the error.
    public func requireCapacity() {
        do { try checkCapacity() } catch { fatalError(String(describing: error)) }
    }

    /// Sticky dropped cross-world contact flags in a combined scene. Local worlds come first,
    /// followed by the global slot. An empty array means the scene cannot form such a contact.
    public func crossWorldContactOverflow(batchWorld: Int = 0) -> [Bool] {
        waitUntilIdle()
        return readCrossWorldContactOverflow(batchWorld)
    }

    private func readCrossWorldContactOverflow(_ batchWorld: Int) -> [Bool] {
        guard globalContactWorlds > 0 else { return [] }
        let words = worldContents(buffers[.counters]!, batchWorld).assumingMemoryBound(to: UInt32.self)
        return (0...globalContactWorlds).map { words[16 + $0] != 0 }
    }

    var logicalWorlds: Int { Int(scene.constants["FAMILY_WORLDS"] ?? 1) }

    private func combinedFlags(_ read: (Int) -> (UnsafePointer<UInt32>, UnsafePointer<UInt32>?, UnsafePointer<UInt32>?)) -> [UInt32] {
        let n = logicalWorlds, globalSlot = batchWorlds * n
        var result = [UInt32](repeating: 0, count: globalSlot + 1)
        for batch in 0..<batchWorlds {
            let (stats, family, cross) = read(batch)
            let lostContacts = family == nil && readStatistics(stats).peaks(against: scene.capacity).contains { $0.peak > $0.capacity }
            for w in 0...n {
                let slot = w == n ? globalSlot : batch * n + w
                result[slot] |= family?[w] ?? 0
                if lostContacts || (cross?[w] ?? 0) != 0 { result[slot] |= 8 }
            }
        }
        return result
    }

    public func checkConstraintCapacity() throws {
        if constraintOverflow().contains(where: { $0 != 0 }) {
            throw ColoredSolverError.capacity("dropped contacts or constraint rows")
        }
    }

    public func constraintOverflow() -> [UInt32] {
        waitUntilIdle()
        return liveConstraintFlags()
    }

    private func liveConstraintFlags() -> [UInt32] {
        let family = Int(scene.constants["FAMILY_FLAGS"] ?? 0)
        return combinedFlags { batch in
            let counters = UnsafePointer(worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self))
            let stats = UnsafePointer(worldContents(buffers[.statistics]!, batch).assumingMemoryBound(to: UInt32.self))
            return (stats, family > 0 ? counters + family : nil, globalContactWorlds > 0 ? counters + 16 : nil)
        }
    }

    public func resetConstraintFlags(mask: [Bool]) {
        let n = logicalWorlds, globalSlot = batchWorlds * n
        guard mask.count == globalSlot || mask.count == globalSlot + 1 else { return }
        waitUntilIdle()
        let family = Int(scene.constants["FAMILY_FLAGS"] ?? 0)
        for batch in 0..<batchWorlds {
            let counters = worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self)
            for w in 0...n {
                let slot = w == n ? globalSlot : batch * n + w
                if slot < mask.count && mask[slot] {
                    if family > 0 { counters[family + w] = 0 }
                    if globalContactWorlds > 0 { counters[16 + w] = 0 }
                }
            }
        }
    }

    public func checkCapacity() throws {
        try checkCapacity(deferContactLoss: false)
    }

    func checkStepCapacity() throws {
        try checkCapacity(deferContactLoss: scene.runtimeOptions.constraintFamilies != nil)
    }

    private func checkCapacity(deferContactLoss: Bool) throws {
        if sweepSchedule.torsion && scene.runtimeOptions.constraintFamilies != nil,
           let w = liveConstraintFlags().firstIndex(where: { $0 != 0 }) {
            throw ColoredSolverError.capacity("world \(w): incomplete contact or constraint rows with articulated torsion; increase the contact or constraint row capacity")
        }
        for world in 0..<batchWorlds {
            if scene.constants["HAS_CURVED"] == 1 {
                let words = worldContents(buffers[.counters]!, world).assumingMemoryBound(to: UInt32.self)
                if words[Int(scene.constants["CURVED_QUERY_STATUS"]!)] != 0 {
                    throw ColoredSolverError.scene("world \(world): convex contact query failed to converge")
                }
            }
            if deferContactLoss { continue }
            if globalContactWorlds > 0 {
                let flags = readCrossWorldContactOverflow(world)
                if flags.last == true {
                    let local = (0..<globalContactWorlds).filter { flags[$0] }
                    throw ColoredSolverError.capacity("worlds \(local) and global: contact cannot be solved per world")
                }
            }
            for (name, peak, capacity, key) in statistics(world: world).peaks(against: scene.capacity) where peak > capacity {
                throw ColoredSolverError.capacity("world \(world), scene \(scene.name): \(peak) \(name), capacity \(capacity) (solver.\(key))")
            }
        }
    }

    /// Detected-contact indices in each color of the last completed propagation schedule.
    /// Dense self-contact rows have their own sweep. Reading the schedule synchronizes the GPU.
    public func propagationContactColors(world: Int = 0) -> [[Int]] {
        waitUntilIdle()
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let count = Int(s[observationConstant("S_META") + 1])
        let start = observationConstant("S_CSTART"), order = observationConstant("S_PORD")
        let contact = observationConstant("S_RCON")
        return (0..<count).map { color in
            (Int(s[start + color])..<Int(s[start + color + 1])).map { Int(s[contact + Int(s[order + $0])]) }
        }
    }

    /// For tests: the color that holds the tail in the last finished substep (its rows wait from
    /// the detection, and are solved one after another).
    func tailColor(world: Int = 0) -> Int {
        waitUntilIdle()
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        return Int(s[observationConstant("S_META") + 8])
    }

    /// For tests: the torsion rows of same-articulation contacts in the last finished substep, in
    /// the order the dense sweep meets them, as the dense slot of each row's contact.
    func denseTorsionContactSlots(world: Int = 0) -> [Int] {
        waitUntilIdle()
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let rows = min(Int(s[observationConstant("S_META") + 3]), observationConstant("MAXDENSE"))
        let first = observationConstant("A_DENSE"), stride = observationConstant("DPS")
        return (0..<rows).compactMap { i in
            let o = first + i * stride
            return art[o + 21] < -0.5 && Int(art[o]) < observationConstant("NA") ? Int(art[o + 23]) : nil
        }
    }

    /// For tests: whether the constraint family budgets dropped each contact of the last
    /// finished substep.
    func contactFamilyDrops(world: Int = 0) -> [Bool] {
        waitUntilIdle()
        guard let start = scene.constants["FAMILY_STATUS"], start > 0 else { return [] }
        let words = worldContents(buffers[.counters]!, world).assumingMemoryBound(to: UInt32.self)
        return (0..<statistics(world: world).contacts).map { words[Int(start) + $0] != 0 }
    }

    /// For tests: the two bodies (-1 for the world) of each contact of the last finished substep,
    /// and how many of its colors are exact (the batches and the tail follow them).
    func contactBodies(world: Int = 0) -> (pairs: [SIMD2<Int>], exactColors: Int) {
        waitUntilIdle()
        let c = worldContents(buffers[.contacts]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let pairs = (0..<statistics(world: world).contacts).map { contact in
            let key = c[contact * 5 + 2].x.bitPattern
            return SIMD2(Int(key & 65535) - 1, Int(key >> 16) - 1)
        }
        return (pairs, min(Int(s[observationConstant("S_META") + 7]), observationConstant("NCOL")))
    }

    public var statistics: ColoredStatistics { statistics(world: 0) }
    public func statistics(world: Int) -> ColoredStatistics {
        readStatistics(worldContents(buffers[.statistics]!, world).assumingMemoryBound(to: UInt32.self))
    }

    private func readStatistics(_ words: UnsafePointer<UInt32>) -> ColoredStatistics {
        ColoredStatistics(
            contacts: Int(words[5]), colors: Int(words[6]), sleepingNodes: Int(words[8]),
            peakDetectedContacts: Int(words[10]), peakPairs: Int(words[4]), peakBodyPairs: Int(words[9]),
            peakColors: Int(words[2]), peakDenseRows: Int(words[7]), peakLargeShapes: Int(words[12]))
    }

    /// Encodes one substep of the current frame into `encoder`.
    func encodeSubstep(
        _ substep: Int, parameterBuffer: MTLBuffer, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder
    ) {
        let sched = substepAmortization(substep)
        writeParameters(slot: slot, substep: substep, into: parameterBuffer)
        substepCount += 1
        encoder.pushDebugGroup("substep \(substep + 1) of \(substeps)")
        for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) {
            encode(dispatch, substep: substep, parameterBuffer: parameterBuffer, parameterSlot: slot, into: encoder)
        }
        encoder.popDebugGroup()
        if sched.prepLast { prepBlockCount += 1 }
    }

    /// Whether GPU-only contact/response scratch buffers are backed by Metal 4 placement sparse heaps.
    package var usesSparseScratch: Bool { !sparseScratchBuffers.isEmpty }

    /// Physical bytes currently mapped across this solver's placement sparse scratch buffers.
    package var sparseResidentBytes: Int {
        guard #available(macOS 26.0, iOS 26.0, *) else { return 0 }
        return sparseScratchBuffers.reduce(0) { sum, obj in
            sum + ((obj as? MetalSparseBuffer)?.residentBytes ?? 0)
        }
    }

    /// Virtual bytes reserved across this solver's placement sparse scratch buffers.
    package var sparseVirtualBytes: Int {
        guard #available(macOS 26.0, iOS 26.0, *) else { return 0 }
        return sparseScratchBuffers.reduce(0) { sum, obj in
            sum + ((obj as? MetalSparseBuffer)?.virtualLength ?? 0)
        }
    }

    /// Lazily maps sparse scratch pages on the shared `MetalSparseContext` without flushing
    /// the sparse queue event yet (so multi-queue orchestrators can flush once for all buckets).
    package func ensureSparseScratchPagesMapped() throws {
        guard #available(macOS 26.0, iOS 26.0, *),
              !sparseScratchBuffers.isEmpty,
              !sparseScratchMapped else { return }
        for obj in sparseScratchBuffers {
            if let sparse = obj as? MetalSparseBuffer {
                try sparse.map(until: sparse.virtualCapacity)
            }
        }
        sparseScratchMapped = true
    }

    /// Lazily maps sparse scratch pages before GPU work and synchronizes sparse queue mappings.
    package func ensureSparseScratchMapped(for commandBuffer: MTLCommandBuffer) throws {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContext as? MetalSparseContext,
              !sparseScratchBuffers.isEmpty else { return }
        try ensureSparseScratchPagesMapped()
        ctx.syncBeforeSubmit(to: commandBuffer)
    }

    /// Ensures active sparse placement heaps are resident on an external queue's compute encoder.
    package func useSparseHeaps(on encoder: MTLComputeCommandEncoder) {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContext as? MetalSparseContext,
              !sparseScratchBuffers.isEmpty else { return }
        ctx.useActiveHeaps(on: encoder)
    }

    /// Releases physical sparse scratch pages back to the shared heap pool when idle.
    package func releaseSparseScratch() {
        waitUntilIdle()
        guard #available(macOS 26.0, iOS 26.0, *), sparseScratchMapped else { return }
        for obj in sparseScratchBuffers {
            if let sparse = obj as? MetalSparseBuffer {
                sparse.unmapTail(downTo: 0)
            }
        }
        sparseScratchMapped = false
    }

    /// Encodes one full frame of this solver into a caller-supplied command buffer (and optional
    /// compute encoder), advancing frame clocks and observations without committing.
    package func encodeFrame(
        into commandBuffer: MTLCommandBuffer,
        encoder existingEncoder: MTLComputeCommandEncoder? = nil,
        useExternalQueueHeaps: Bool = false,
        syncSparseEvent: Bool = true
    ) throws {
        try validateAmortizationIntervals()
        try checkStepCapacity()
        if syncSparseEvent {
            try ensureSparseScratchMapped(for: commandBuffer)
        } else {
            try ensureSparseScratchPagesMapped()
        }
        let encoder: MTLComputeCommandEncoder
        let ownsEncoder: Bool
        if let existingEncoder {
            encoder = existingEncoder
            ownsEncoder = false
        } else {
            guard let created = commandBuffer.makeComputeCommandEncoder() else {
                throw ColoredSolverError.device("no compute command encoder")
            }
            created.label = "colored step"
            encoder = created
            ownsEncoder = true
        }
        if useExternalQueueHeaps {
            useSparseHeaps(on: encoder)
        }
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            encodeSubstep(substep, parameterBuffer: parameters, parameterSlot: slot, into: encoder)
        }
        if ownsEncoder {
            encoder.endEncoding()
        }
        recordObservationClock()
        frame += 1
        phase += frameDuration
        time += frameDuration
    }

    /// Encodes and commits one frame; returns without waiting for the GPU. Blocks only when the
    /// GPU is already `framesInFlight` frames behind.
    ///
    /// What a frame reports (a capacity overflow, a torsion material error) is thrown by the first
    /// `step()` or `checkCapacity()` after that frame has run, not by the step that encoded it.
    /// `advance(frames:substeps:dt:)` waits for each frame and checks it, so it throws on the
    /// frame itself.
    @discardableResult
    public func step() throws -> MTLCommandBuffer {
        try validateAmortizationIntervals()
        inFlight.wait()
        do { try checkStepCapacity() } catch {
            inFlight.signal()
            throw error
        }
        guard let commands = queue.makeCommandBuffer() else {
            inFlight.signal()
            throw ColoredSolverError.device("no command buffer")
        }
        do {
            try ensureSparseScratchMapped(for: commands)
        } catch {
            inFlight.signal()
            throw error
        }
        guard let encoder = commands.makeComputeCommandEncoder() else {
            inFlight.signal()
            throw ColoredSolverError.device("no command buffer")
        }
        commands.label = "steel frame \(frame)"
        encoder.label = "colored step"
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            encodeSubstep(substep, parameterBuffer: parameters, parameterSlot: slot, into: encoder)
        }
        encoder.endEncoding()
        commands.addCompletedHandler { [weak self] finished in
            guard let self else { return }
            self.keepWarm?.frameFinished(gpuSeconds: finished.gpuEndTime - finished.gpuStartTime)
            self.inFlight.signal()
        }
        keepWarm?.frameStarted()
        commands.commit()
        recordObservationClock()
        frame += 1
        phase += frameDuration
        time += frameDuration
        // A torsion error, like a capacity overflow, is read by the next step (or checkCapacity)
        // once the frame that raised it has run: the step never waits for the GPU here.
        return commands
    }

    /// Steps one frame with every dispatch in its own command buffer and returns the GPU seconds
    /// of each stage, summed over the substeps. The extra submissions inflate the times; use them
    /// to rank the stages, not as the frame's cost.
    /// A frame timed dispatch by dispatch within the sequenced stages (a scene of thousands of
    /// bodies): GPU seconds and dispatches by stage and part. The other stages are not in it.
    public func stepProfiledParts() throws -> [String: (seconds: Double, dispatches: Int)] {
        partSeconds = [:]
        defer {
            partSeconds = nil
            partError = nil
        }
        _ = try stepProfiled()
        return partSeconds!
    }

    public func stepProfiled() throws -> [ColoredStage: Double] {
        try validateAmortizationIntervals()
        waitUntilIdle()
        try checkStepCapacity()
        var seconds: [ColoredStage: Double] = [:]
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let sched = substepAmortization(substep)
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) {
                guard let commands = queue.makeCommandBuffer() else {
                    throw ColoredSolverError.device("no command buffer")
                }
                try ensureSparseScratchMapped(for: commands)
                guard let encoder = commands.makeComputeCommandEncoder() else {
                    throw ColoredSolverError.device("no command buffer")
                }
                encode(dispatch, substep: substep, parameterSlot: slot, into: encoder)
                encoder.endEncoding()
                if let partError { throw partError }
                commands.commit()
                commands.waitUntilCompleted()
                if let error = commands.error { throw error }
                seconds[dispatch.stage, default: 0] += commands.gpuEndTime - commands.gpuStartTime
            }
            if sched.prepLast { prepBlockCount += 1 }
        }
        recordObservationClock()
        frame += 1
        phase += frameDuration
        time += frameDuration
        try checkStepCapacity()
        return seconds
    }

    private func substepAmortization(_ substep: Int) -> (
        doCollision: Bool, doPrepare: Bool, prepFirst: Bool, prepLast: Bool, prepFrozen: Bool,
        blockLen: Int, colInterval: Int
    ) {
        let nCol = effectiveCollisionInterval
        let nPrep = effectivePrepareInterval
        let doCollision = (substep % nCol == 0) || globalContactWorlds > 0 || detectsContactsEverySubstep || (detectionSlack ?? 0) > 0
        let doPrepare = doCollision || (substep % nPrep == 0)
        let blockStart = max((substep / nCol) * nCol, (substep / nPrep) * nPrep)
        let nextBoundary = min(substeps, (substep / nCol + 1) * nCol, (substep / nPrep + 1) * nPrep)
        let blockLen = max(nextBoundary - blockStart, 1)
        let prepFirst = substep == blockStart
        let prepLast = substep == nextBoundary - 1
        let prepFrozen = !prepFirst
        return (doCollision, doPrepare, prepFirst, prepLast, prepFrozen, blockLen, nCol)
    }

    /// Per-frame or interval detection dispatches on `substep % N_col == 0`.
    /// Frozen-prepare micro-steps (`N_prep > 1`) skip contact refresh/update and prepare stages.
    private func runs(_ stage: ColoredStage, inSubstep substep: Int) -> Bool {
        let s = substepAmortization(substep)
        if stage.detectsContacts { return s.doCollision }
        if !s.doPrepare {
            switch stage {
            case .contactRefresh, .contactRefreshWide, .contactUpdate, .prepare, .prepareWide:
                return false
            case .solve, .solveWide:
                return true
            default:
                return false
            }
        }
        return true
    }

    /// Sizes the dispatches whose work the host cannot know while encoding, from the last frame
    /// that has finished. Every size does all the work; a good one does it fastest.
    ///
    /// - Narrow phase: one thread per ordinary pair and one SIMD group per mesh pair,
    ///   with a quarter to spare.
    /// - The loops over contacts (the contact update, the reduction, the coloring, the rows): two
    ///   threads per contact of the last substep, in at most 32 threadgroups, which is as many as
    ///   an M5 runs at once; more only queue.
    /// - A sequenced solve: a dispatch for each exact color of the last substep (one threadgroup
    ///   solves the batches, and any exact color beyond those), each with twice the threadgroups
    ///   that an even share of that substep's contacts would fill, and a thread per contact for
    ///   the unit loads.
    func chooseDispatchSizes() {
        let words = buffers[.statistics]!.contents().bindMemory(to: UInt32.self, capacity: 16)
        let lastPairs = (0..<batchWorlds).map {
            Int(worldContents(buffers[.statistics]!, $0).assumingMemoryBound(to: UInt32.self)[11])
        }.max() ?? 0
        let wanted = lastPairs == 0 ? 1024 : lastPairs + lastPairs / 4 + 32
        narrowGroups = min(max(wanted, 64), scene.capacity.pairs)
        var contacts = Int(words[5]), colors = Int(words[6]), exactColors = Int(words[13])
        if sequencesSolve && batchWorlds > 1 {
            for world in 1..<batchWorlds {
                let stats = worldContents(buffers[.statistics]!, world).assumingMemoryBound(to: UInt32.self)
                contacts = max(contacts, Int(stats[5]))
                colors = max(colors, Int(stats[6]))
                exactColors = max(exactColors, Int(stats[13]))
            }
        }
        let widest = Self.concurrentGroups, threads = Code.wideThreads
        if contacts > 0 { updateGroups = min(max(2 * contacts / threads, 1), widest) }
        if colors > 0 {
            coloringRounds = min(colors + 8, 72)
            colorDispatches = (
                exactColors, min(max(2 * contacts / colors / threads, 1), 2 * widest),
                min(max(contacts / threads, 1), widest)
            )
        }
    }

    /// The sweeps of a solve, as the kernels read them (`ColoredStepCode.Sweep`): the warm start,
    /// the position iterations (contact rows then joint rows, or both together), then the
    /// velocity iterations.
    private var sweeps: [UInt32] {
        typealias Sweep = Code.Sweep
        let momentum = sweepSchedule.momentum ? Sweep.momentum : 0
        func iteration(_ index: Int) -> UInt32 { UInt32(index) << Sweep.iterationShift }
        var list = [Sweep.valid]
        if sweepSchedule.contactsThenJoints {
            list += (0..<iterations).map {
                Sweep.valid | Sweep.rows | momentum | Sweep.contactRows << Sweep.phaseShift | iteration($0)
            }
            list += (0..<iterations).map {
                Sweep.valid | Sweep.rows | Sweep.jointRows << Sweep.phaseShift | iteration($0)
            }
        } else {
            list += (0..<iterations).map { Sweep.valid | Sweep.rows | momentum | iteration($0) }
        }
        list += (0..<sweepSchedule.velocityIterations).map {
            Sweep.valid | Sweep.rows | Sweep.velocity | iteration(iterations + $0)
        }
        return list
    }

    /// Encodes a stage of a substep: one dispatch, or on a scene of thousands of bodies the
    /// stage's sequence of them. Both pipelines of a sequenced stage read the same buffers, which
    /// are bound once.
    private func encode(
        _ dispatch: Dispatch, substep: Int, parameterBuffer: MTLBuffer? = nil, parameterSlot slot: Int,
        into encoder: MTLComputeCommandEncoder
    ) {
        let params = parameterBuffer ?? parameters
        for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
        encoder.setBuffer(params, offset: slot * parameterStride, index: 15)
        dispatch.strides.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 20) }
        sequencedParameterSlot = slot
        guard let loops = loopDispatches[dispatch.stage] else { return encodeWhole(dispatch, parameterSlot: slot, into: encoder) }
        switch dispatch.stage {
        case .contactReduce: encodeSequencedReduce(dispatch, loops, into: encoder)
        case .contactRefresh:
            encodeSequencedRefresh(dispatch, loops, detects: runs(.contactReduce, inSubstep: substep), into: encoder)
        case .prepare: encodeSequencedPrepare(dispatch, loops, into: encoder)
        default: encodeSequencedSolve(dispatch, loops, into: encoder)
        }
    }

    /// One dispatch of a sequenced stage: its step (`SolveStep` or `PrepareStep` in Common.metal)
    /// and its threadgroups.
    private func run<Step>(
        _ dispatch: Dispatch, _ step: Step, groups: Int, name: String, into encoder: MTLComputeCommandEncoder
    ) {
        // Timing the parts: each dispatch is its own command buffer, with the stage's buffers.
        if partSeconds != nil {
            guard partError == nil else { return }
            guard let commands = queue.makeCommandBuffer(), let own = commands.makeComputeCommandEncoder() else {
                partError = ColoredSolverError.device("could not encode profiling dispatch for \(dispatch.stage.rawValue) \(name)")
                return
            }
            for binding in dispatch.bindings { own.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            own.setBuffer(parameters, offset: sequencedParameterSlot * parameterStride, index: 15)
            dispatch.strides.withUnsafeBytes { own.setBytes($0.baseAddress!, length: $0.count, index: 20) }
            own.setComputePipelineState(dispatch.pipeline)
            withUnsafeBytes(of: step) { own.setBytes($0.baseAddress!, length: $0.count, index: 16) }
            own.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: batchWorlds), threadsPerThreadgroup: dispatch.threads)
            own.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                partError = error
                return
            }
            let key = "\(dispatch.stage.rawValue) \(name)"
            partSeconds![key, default: (0, 0)].seconds += commands.gpuEndTime - commands.gpuStartTime
            partSeconds![key]!.dispatches += 1
            return
        }
        encoder.setComputePipelineState(dispatch.pipeline)
        withUnsafeBytes(of: step) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 16) }
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: batchWorlds), threadsPerThreadgroup: dispatch.threads)
    }
    private func run(_ dispatch: Dispatch, part: UInt32, groups: Int = 1, into encoder: MTLComputeCommandEncoder) {
        run(dispatch, (part, UInt32(groups)), groups: groups, name: "part \(part)", into: encoder)
    }

    /// A detection's grouping: one threadgroup groups the contacts into units, the passes of the
    /// reduction each run over many, and one threadgroup gives the contacts kept their rows.
    private func encodeSequencedReduce(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        run(one, part: Code.ReducePart.group.rawValue, into: encoder)
        let policy = Int(scene.constants["CONTACT_REDUCTION"] ?? 2)
        for pass in 0..<Code.reducePasses {
            if policy != 2 && (3...5).contains(pass) || policy == 0 && pass == 2 { continue }
            run(loops, part: UInt32(pass), groups: updateGroups, into: encoder)
        }
        run(one, part: Code.ReducePart.rows.rawValue, into: encoder)
    }

    /// The refresh stage. One threadgroup does what every substep needs. In a substep that can
    /// detect, the candidates are stored and counted over many threadgroups, one threadgroup
    /// sizes the palette, the coloring's rounds run over many, one threadgroup colors what they
    /// left, and the colors are stored over many.
    private func encodeSequencedRefresh(
        _ one: Dispatch, _ loops: Dispatch, detects: Bool, into encoder: MTLComputeCommandEncoder
    ) {
        typealias Part = Code.RefreshPart
        run(one, part: Part.open.rawValue, into: encoder)
        guard detects else { return }
        run(loops, part: Part.store.rawValue, groups: updateGroups, into: encoder)
        run(loops, part: Part.count.rawValue, groups: updateGroups, into: encoder)
        run(one, part: Part.palette.rawValue, into: encoder)
        run(loops, part: Part.mark.rawValue, groups: updateGroups, into: encoder)
        for round in 0..<coloringRounds {
            run(loops, part: (round == 0 ? Part.firstReset : Part.reset).rawValue, groups: updateGroups, into: encoder)
            run(loops, part: Part.bid.rawValue, groups: updateGroups, into: encoder)
            run(loops, part: Part.color.rawValue, groups: updateGroups, into: encoder)
        }
        run(one, (Part.finish.rawValue, UInt32(coloringRounds)), groups: 1, name: "part \(Part.finish.rawValue)", into: encoder)
        run(loops, part: Part.storeColors.rawValue, groups: updateGroups, into: encoder)
    }

    /// A substep's prepare: the warm-start tables are cleared over many threadgroups, one
    /// threadgroup does what comes before the rows, the rows and then the units' torsion and
    /// patch rows are built over many, and one threadgroup does what comes after.
    private func encodeSequencedPrepare(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        typealias Part = Code.PreparePart
        run(loops, part: Part.clear.rawValue, groups: Self.concurrentGroups, into: encoder)
        run(one, part: Part.open.rawValue, into: encoder)
        run(loops, part: Part.rows.rawValue, groups: updateGroups, into: encoder)
        if sweepSchedule.patches {
            run(loops, part: Part.patches.rawValue, groups: colorDispatches.unitGroups, into: encoder)
        }
        if sweepSchedule.torsion {
            run(loops, part: Part.torsion.rawValue, groups: colorDispatches.unitGroups, into: encoder)
        }
        run(one, part: Part.close.rawValue, into: encoder)
    }

    /// A substep's solve: between two sweeps one threadgroup finishes the first and starts the
    /// second, the rows of each exact color of a sweep are a dispatch over many threadgroups, and
    /// so are the loops over bodies and rows that open and close the solve.
    private func encodeSequencedSolve(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        typealias Part = Code.SolvePart
        typealias Loop = Code.SolveLoop
        typealias Sweep = Code.Sweep
        let dispatched = UInt32(colorDispatches.colors)
        func part(_ part: Part, finishing previous: UInt32 = 0, starting next: UInt32 = 0) {
            run(one, (previous, next, dispatched, part.rawValue, UInt32(1)), groups: 1, name: "\(part)", into: encoder)
        }
        func loop(_ color: UInt32, of sweep: UInt32 = 0, groups: Int) {
            let name = color < dispatched ? "a color's rows" : "\(Loop(rawValue: color).map { "\($0)" } ?? "\(color)")"
            run(loops, (UInt32(0), sweep, dispatched, color, UInt32(groups)), groups: groups, name: name, into: encoder)
        }
        let bodyGroups = min(max(scene.bodyCount / 128, 1), 2 * Self.concurrentGroups), rowGroups = updateGroups
        part(.open)
        loop(Loop.beginBodies.rawValue, groups: bodyGroups)
        loop(Loop.beginSlots.rawValue, groups: rowGroups)
        var previous: UInt32 = 0
        for sweep in sweeps {
            part(.between, finishing: previous, starting: sweep)
            // Joint-phase sweeps have no contact rows.
            if (sweep >> Sweep.phaseShift) & 3 != Sweep.jointRows {
                if sweepSchedule.patches && sweep & Sweep.rows != 0 {
                    loop(Loop.unitLoads.rawValue, of: sweep, groups: colorDispatches.unitGroups)
                }
                for color in 0..<colorDispatches.colors {
                    loop(UInt32(color), of: sweep, groups: colorDispatches.groups)
                }
            }
            previous = sweep
        }
        part(.between, finishing: previous)
        loop(Loop.warmClaim.rawValue, groups: rowGroups)
        loop(Loop.warmStore.rawValue, groups: rowGroups)
        if sweepSchedule.patches || scene.constants["SLEEP"] == 1 { loop(Loop.startPoses.rawValue, groups: bodyGroups) }
        loop(Loop.integrate.rawValue, groups: bodyGroups)
        part(.joints)
        if sweepSchedule.patches { loop(Loop.anchors.rawValue, groups: rowGroups) }
        loop(Loop.motion.rawValue, groups: bodyGroups)
        part(.close)
    }

    /// A stage that is one dispatch, with its buffers bound.
    private func encodeWhole(_ dispatch: Dispatch, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(dispatch.pipeline)
        var groups = dispatch.groups
        // A threadgroup per candidate pair (the ordinary narrow phase and the mesh contacts pass).
        if dispatch.stage == .narrowPhase || dispatch.stage == .meshSDFContacts {
            if dispatch.stage == .meshSDFContacts, let chunkPipeline = meshChunkPipeline,
               meshChunkMaxPairs > 0 && meshChunkCount > 1 {
                encoder.setComputePipelineState(chunkPipeline)
                encoder.dispatchThreadgroups(
                    MTLSize(width: meshChunkMaxPairs, height: meshChunkCount, depth: batchWorlds),
                    threadsPerThreadgroup: MTLSize(width: Self.meshChunkThreads, height: 1, depth: 1))
                encoder.setComputePipelineState(dispatch.pipeline)
            }
            groups = MTLSize(width: narrowGroups, height: 1, depth: 1)
        }
        if dispatch.stage == .buildManifolds {
            // buildManifolds uses 64 threads per group and runs over pre-reduction manifold jobs
            // (bounded by broad-phase pairs), whereas updateGroups is sized for 256-thread groups.
            let manifoldGroups = min(max((narrowGroups + 63) / 64, 4 * updateGroups), 2 * Self.concurrentGroups)
            groups = MTLSize(width: manifoldGroups, height: 1, depth: 1)
        }
        if dispatch.stage == .reductionKeys || dispatch.stage == .reductionWinners {
            // 64 threads per group vs updateGroups' 256-thread sizing.
            groups = MTLSize(width: min(4 * updateGroups, 2 * Self.concurrentGroups), height: 1, depth: 1)
        }
        if dispatch.stage == .contactUpdate {
            // The kernel strides over the candidates by the threads it is dispatched with.
            var count = UInt32(updateGroups)
            encoder.setBytes(&count, length: 4, index: 16)
            groups = MTLSize(width: updateGroups, height: 1, depth: 1)
        }
        // The non-sequenced shaders take one parameter block. Bind the viewer
        // pull on plane zero and the unpicked block on the remaining planes.
        if pick != nil, batchWorlds > 1, dispatch.stage == .prepare || dispatch.stage == .solve {
            groups!.depth = 1
            encoder.dispatchThreadgroups(groups!, threadsPerThreadgroup: dispatch.threads)
            for binding in dispatch.bindings {
                encoder.setBufferOffset(Int(dispatch.strides[binding.index]), index: binding.index)
            }
            encoder.setBufferOffset(slot * parameterStride + MemoryLayout<StepParameters>.stride, index: 15)
            groups!.depth = batchWorlds - 1
        } else {
            groups!.depth = batchWorlds
        }
        encoder.dispatchThreadgroups(groups!, threadsPerThreadgroup: dispatch.threads)
    }

    /// Change all colliders of one rigid object between steps. Passing nil restores each
    /// collider's authored coefficient. Like step submission, call on the solver's owning thread.
    public func setContactFriction(_ value: Float?, for object: ContactObject) throws {
        guard batchWorlds == 1 else {
            throw ColoredSolverError.scene("per-object friction requires a single world because batched worlds share materials")
        }
        if let value, !value.isFinite || value < 0 {
            throw ColoredSolverError.scene("contact friction must be finite and nonnegative")
        }
        guard let entries = scene.frictionEntries[object] else {
            throw ColoredSolverError.scene("this object has no collision material")
        }
        waitUntilIdle()
        let buffer = buffers[.sceneFloats]!
        let records = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let base = Int(scene.constants["SF_SHAPE"]!)
        for entry in entries {
            records[base + entry.index * ColoredPackedScene.shapeStride].z = value ?? entry.original
        }
    }

    /// Waits for every committed frame to finish.
    public func waitUntilIdle() {
        for _ in 0..<Self.framesInFlight { inFlight.wait() }
        for _ in 0..<Self.framesInFlight { inFlight.signal() }
    }

    func writeParameters(slot: Int, substep: Int, into buffer: MTLBuffer? = nil) {
        let common = SteelCommonStepParameters(
            dt: Float(frameDuration / Double(substeps)),
            iterations: iterations,
            gravity: gravity,
            options: runtimeOptions,
            maxDepenetration: scene.settings.maxDepenetration,
            substeps: effectiveCollisionInterval)
        var block = StepParameters(common: common, gravityMode: gravityState.modeWord)
        let sched = substepAmortization(substep)
        let prepFlags: UInt32 = (sched.doCollision ? 1 : 0) | 2 | (sched.prepFirst ? 4 : 0) | (sched.prepLast ? 8 : 0) | (sched.prepFrozen ? 16 : 0)
        block.substep = UInt32(substep)
        block.substeps = UInt32(substeps)
        block.parity = UInt32(prepBlockCount % 2)
        block.colorStep = UInt32(truncatingIfNeeded: substepCount)
        block.amort = SIMD4<UInt32>(prepFlags, UInt32(sched.blockLen), UInt32(sched.colInterval), 0)
        block.phase = Float(phase)
        block.frameDt = Float(frameDuration)
        block.freeSpeedLimits = hasFreeSpeedLimits ? 1 : 0
        block.activeVelocityDrives = scene.constants["VEL_DRIVE_ACTIVE"] == 1 ? 1 : 0
        block.targetFrames = scene.settings.targetFrames
        block.drivenDofs = scene.settings.drivenDofs
        block.integralCount = scene.settings.integralCount
        block.detectionSlack = (globalContactWorlds > 0 || detectsContactsEverySubstep) ? -1 : max(detectionSlack ?? 0, 0)
        block.narrowGroups = UInt32(narrowGroups)
        let destination = (buffer ?? parameters).contents() + slot * parameterStride
        if batchWorlds > 1 {
            (destination + MemoryLayout<StepParameters>.stride).storeBytes(of: block, as: StepParameters.self)
        }
        if let pick {
            block.pickLocal = pick.local
            block.pickTarget = pick.target
        }
        destination.storeBytes(of: block, as: StepParameters.self)
    }
}

extension ColoredSolver: SteelRuntimeConfigurableSolver {
    var runtimeWorldCount: Int { batchWorlds }
    var runtimeIterations: Int {
        get { iterations }
        set { iterations = newValue }
    }
    func prepareForRuntimeChange() throws {
        waitUntilIdle()
    }
    func prepareForUniformGravityChange() {
        if scene.constants["SLEEP"] == 1 { waitUntilIdle() }
    }
    func makeLockedOptionError(_ message: String) -> Error {
        ColoredSolverError.scene(message)
    }
    func applyGravityChange(changedWorlds: [Int]) {
        if scene.constants["SLEEP"] == 1 && !changedWorlds.isEmpty {
            let start = Int(scene.constants["A_SLP"]!)
            let nodes = scene.bodyCount + Int(scene.constants["NA"]!)
            for world in changedWorlds {
                let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                for n in 0..<nodes {
                    art[start + n * 4] = 0
                    art[start + n * 4 + 1] = 0
                    art[start + n * 4 + 3] = 1
                }
            }
        }
        for world in gravityState.worldOverrides.indices {
            writeGravity(world: world)
        }
    }
}

public enum ColoredSolverError: Error, CustomStringConvertible {
    case device(String)
    case scene(String)
    case capacity(String)

    public var description: String {
        switch self {
        case .device(let what): return "colored solver: \(what)"
        case .scene(let what), .capacity(let what): return "colored solver: \(what)"
        }
    }
}

extension ColoredSolver {
    func observationConstant(_ name: String) -> Int { Int(scene.constants[name] ?? 0) }

    func recordObservationClock() {
        guard scene.constants["OBSERVE"] == 1 else { return }
        observationTimeStep = Float(frameDuration / Double(substeps))
        observationWorlds = Set(0..<batchWorlds)
    }

    func invalidateForceObservations(worlds: some Sequence<Int>) {
        observationWorlds.subtract(worlds)
    }

    /// Contact force on side A. Calls wait for the most recently submitted frame.
    /// Rows and witnesses come from that frame's last substep, before integration.
    public func contactForces() -> [SteelContactForce] {
        guard scene.constants["OBS_CONTACT"] == 1, observationTimeStep > 0 else { return [] }
        waitUntilIdle()
        var result: [SteelContactForce] = []
        for world in 0..<batchWorlds where observationWorlds.contains(world) {
            forEachContactForce(world: world) { ids, a, b, point, normal, force in
                let base = world * scene.bodyCount
                let (shapeA, shapeB, key) = contactIdentity(Int(ids.y), Int(ids.z), feature: ids.w,
                                                            sources: scene.contactShapeSources)
                result.append(SteelContactForce(
                    world: world, bodyA: a >= 0 ? base + a : -1,
                    bodyB: b >= 0 ? base + b : -1,
                    shapeA: shapeA, shapeB: shapeB, feature: key,
                    point: point, normal: normal, wrench: SteelSpatialForce(force: force)))
            }
        }
        return result
    }

    private func vector3(_ source: UnsafePointer<Float>, _ offset: Int) -> SIMD3<Float> {
        SIMD3(source[offset], source[offset + 1], source[offset + 2])
    }

    private func forEachContactForce(
        world: Int, _ action: (SIMD4<UInt32>, Int, Int, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) -> Void
    ) {
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let c = worldContents(buffers[.contacts]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let rows = worldContents(buffers[.rows]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let f = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let meta = observationConstant("S_META"), maxContacts = observationConstant("MAXC")
        let contactCount = min(Int(s[meta + 2]), maxContacts)
        let units = min(Int(s[meta]), observationConstant("MAXU"))
        let rowCount = min(Int(s[observationConstant("S_USTART") + units]), maxContacts)
        let stride = observationConstant("ROWS"), rowToContact = observationConstant("S_RCON")
        let dt = observationTimeStep

        func idsOf(_ contact: Int) -> (SIMD4<UInt32>, Int, Int) {
            let record = c[contact * 5 + 2]
            var ids = SIMD4(record.x.bitPattern, record.y.bitPattern, record.z.bitPattern, record.w.bitPattern)
            let a = Int(ids.x & 65535) - 1, b = Int(ids.x >> 16) - 1
            let shapeBase = observationConstant("SF_SHAPE")
            if Int(f[shapeBase + Int(ids.y) * 7].x) != a { (ids.y, ids.z) = (ids.z, ids.y) }
            return (ids, a, b)
        }

        for i in 0..<rowCount {
            let o = i * stride, contact = Int(s[rowToContact + i])
            guard contact < contactCount, rows[o + 1].w != 1e30 else { continue }
            let (ids, a, b) = idsOf(contact)
            let n = rows[o].steelXYZ, t1 = rows[o + 1].steelXYZ, t2 = rows[o + 2].steelXYZ
            let lambda = rows[o + 6]
            let force = -(n * lambda.x + t1 * lambda.y + t2 * lambda.z) / dt
            action(ids, a, b, c[contact * 5].steelXYZ, n, force)
        }
        let denseCount = min(Int(s[meta + 3]), observationConstant("MAXDENSE"))
        for i in 0..<denseCount {
            let o = observationConstant("A_DENSE") + i * observationConstant("DPS")
            let observed = art[o + observationConstant("DOBS")]
            guard observed >= 0, observed < Float(contactCount) else { continue }
            let contact = Int(observed)
            let (ids, a, b) = idsOf(contact)
            let n = vector3(art, o + 18), t1 = vector3(art, o + 12), t2 = vector3(art, o + 15)
            let l = vector3(art, o + 9)
            let point = c[contact * 5].steelXYZ
            action(ids, a, b, point, n, -(n * l.x + t1 * l.y + t2 * l.z) / dt)
        }
    }
}
