import Foundation
import Metal
import SteelCollision

/// A stage of the colored (single-world latency) step, in dispatch order.
///
/// A frame encodes all of its substeps into one compute pass, and every dispatch in it has a size
/// the host chose: nothing in a frame waits for the CPU. The detection stages run in a frame's
/// first substep; the later ones start at `contactRefresh`. `prepare` builds the rows; `solve`
/// runs the warm start, every sweep and the integration.
public enum ColoredStage: String, CaseIterable, Sendable {
    case shapePoses
    /// The broad phase's grid: counts the shapes of each cell, places the cells, lists the shapes.
    case gridCount
    case gridOffsets
    case gridFill
    case broadPhase
    case narrowPhase
    case meshSDFJobs
    case meshSDFGather
    case meshSDFProjectEnd
    case meshSDFGatherEnd
    case meshSDFContacts
    case buildManifolds
    case contactSortBlocks
    case contactSortMerge
    case reductionKeys
    case reductionWinners
    /// Groups the detected contacts into body pairs, reduces each pair's contacts and gives the
    /// ones kept their rows. On a scene of thousands of bodies, its first and last parts.
    case contactReduce
    /// One pass of the reduction, on a scene of thousands of bodies.
    case contactReduceWide
    /// After a detection: keeps the frame's contact candidates and colors them. On a scene of
    /// thousands of bodies, the parts of that which one threadgroup does.
    case contactRefresh
    /// One of the refresh stage's loops, on a scene of thousands of bodies.
    case contactRefreshWide
    /// Every substep: writes the kept candidates, with their gaps as they are now, as the contact list.
    case contactUpdate
    /// A substep's prepare. On a scene of thousands of bodies, its parts before and after the rows
    /// are built: `ColoredSolver` sequences it with `prepareWide`.
    case prepare
    /// The rows, or the units' torsion or patch rows, on a scene of thousands of bodies.
    case prepareWide
    /// The whole solve of a substep. On a scene of thousands of bodies, what runs between two
    /// sweeps: `ColoredSolver` sequences it with `solveWide`.
    case solve
    /// The rows of one exact color, or the unit loads, on a scene of thousands of bodies.
    case solveWide

    var usesMeshSDF: Bool { meshWorkPass != 0 || self == .meshSDFContacts }

    fileprivate var meshWorkPass: Int {
        switch self {
        case .meshSDFJobs: return 1
        case .meshSDFGather: return 2
        case .meshSDFProjectEnd: return 3
        case .meshSDFGatherEnd: return 4
        default: return 0
        }
    }

    /// The shader files that define the stage, in `Shaders/Colored`, in include order
    /// after the shared header.
    public var sourceFiles: [String] {
        switch self {
        case .shapePoses: return ["Shapes.metal"]
        case .gridCount, .gridOffsets, .gridFill, .broadPhase: return ["BroadPhase.metal"]
        case .narrowPhase, .buildManifolds: return ["NarrowPhase.metal"]
        case .meshSDFJobs, .meshSDFGather, .meshSDFProjectEnd, .meshSDFGatherEnd, .meshSDFContacts: return ["Articulation.metal", "FreeMotion.metal", "NarrowPhase.metal"]
        case .reductionKeys, .reductionWinners: return ["ReductionRuns.metal"]
        case .contactSortBlocks, .contactSortMerge: return ["ContactSort.metal"]
        case .contactRefresh, .contactRefreshWide, .contactUpdate: return ["ContactRefresh.metal"]
        case .contactReduce, .contactReduceWide: return ["Articulation.metal", "Prepare.metal"]
        case .prepare, .prepareWide: return ["Articulation.metal", "Prepare.metal"]
        case .solve, .solveWide: return ["Articulation.metal", "Solve.metal"]
        }
    }

    /// Whether the stage belongs to contact detection, which runs in a frame's first substep and
    /// in later ones only when the solve asks for it.
    public var detectsContacts: Bool {
        switch self {
        case .shapePoses, .gridCount, .gridOffsets, .gridFill, .broadPhase, .narrowPhase, .meshSDFJobs, .meshSDFGather, .meshSDFProjectEnd, .meshSDFGatherEnd, .meshSDFContacts, .contactSortBlocks,
            .buildManifolds, .contactSortMerge, .reductionKeys, .reductionWinners, .contactReduce, .contactReduceWide:
            return true
        case .contactRefresh, .contactRefreshWide, .contactUpdate, .prepare, .prepareWide, .solve, .solveWide:
            return false
        }
    }

    /// The stage of a sequenced step that runs this stage's loops over many threadgroups.
    public var loops: ColoredStage? {
        switch self {
        case .contactReduce: return .contactReduceWide
        case .contactRefresh: return .contactRefreshWide
        case .prepare: return .prepareWide
        case .solve: return .solveWide
        default: return nil
        }
    }

    /// The stages a scene with these constants is stepped with, and the ones the host encodes by
    /// name: a sequenced step's loop stages are dispatched as part of the stage they belong to.
    public static func stages(constants: [String: Double]) -> (compiled: [ColoredStage], encoded: [ColoredStage]) {
        let loops = allCases.compactMap(\.loops)
        let available = allCases.filter { stage in
            switch stage {
            case .gridFill: return constants["PAIR_CELL_MASKS"] != 1
            case .meshSDFJobs, .meshSDFGather, .meshSDFProjectEnd, .meshSDFGatherEnd: return constants["HAS_MESH_PAIR"] == 1
            case .meshSDFContacts: return constants["HAS_MESH_SDF"] == 1
            case .buildManifolds: return constants["PACK_MANIFOLDS"] == 1
            case .reductionKeys, .reductionWinners: return constants["REDUCE_RUNS"] == 1
            default: return true
            }
        }
        let encoded = available.filter { !loops.contains($0) }
        return (constants["WIDE"] == 1 ? available : encoded, encoded)
    }

    /// The kernel's name in the compiled library.
    public var kernel: String {
        switch self {
        case .shapePoses: return "shape_poses"
        case .gridCount: return "grid_count"
        case .gridOffsets: return "grid_offsets"
        case .gridFill: return "grid_fill"
        case .broadPhase: return "broad_phase"
        case .narrowPhase, .meshSDFJobs, .meshSDFGather, .meshSDFProjectEnd, .meshSDFGatherEnd, .meshSDFContacts, .buildManifolds: return "narrow_phase"
        case .reductionKeys: return "key_contact_runs"
        case .reductionWinners: return "certify_contact_runs"
        case .contactSortBlocks: return "contact_sort_blocks"
        case .contactSortMerge: return "contact_sort_merge"
        case .contactRefresh: return "contact_refresh"
        case .contactRefreshWide: return "refresh_wide"
        case .contactUpdate: return "contact_update"
        case .contactReduce: return "reduce_detected"
        case .contactReduceWide: return "reduce_wide"
        case .prepare: return "prepare"
        case .prepareWide: return "prepare_wide"
        case .solve: return "solve"
        case .solveWide: return "solve_wide"
        }
    }
}

/// The numbers the host and the kernels share: what a dispatch of a sequenced step tells its
/// kernel to do, how a sweep is written as a word, and the threadgroup sizes. They are defined
/// here only; the kernels get them as constants, under the names in `macros`.
enum ColoredStepCode {
    /// Threads of the solve's threadgroup, of the loops that run over many threadgroups, of the
    /// refresh stage's one threadgroup and of the grid's prefix sum.
    static let solveThreads = 256
    static let wideThreads = 256, refreshThreads = 1024, gridOffsetThreads = 1024
    /// Contact-order runs one refresh worker can keep in registers.
    static let refreshRunsPerThread = 2
    /// Passes of the body-pair reduction.
    static let reducePasses = 8

    /// What the one threadgroup of a sequenced solve does: finish a sweep and start the next,
    /// open the solve, integrate the joints, or close it.
    enum SolvePart: UInt32 { case between, open, joints, close }
    /// The solve's loops over many threadgroups. They share a field with the color a dispatch
    /// solves, so they are numbered above every color.
    enum SolveLoop: UInt32 {
        case beginBodies = 0xfffffff0, beginSlots, warmClaim, warmStore, startPoses, integrate, anchors, motion,
            unitLoads
    }
    enum PreparePart: UInt32 { case open, rows, torsion, patches, close, clear }
    /// The parts of a detection's grouping that one threadgroup does, before and after the passes.
    enum ReducePart: UInt32 { case group, rows }
    /// The refresh stage: the first three in one threadgroup, the rest loops over many.
    enum RefreshPart: UInt32 {
        case open, palette, finish, store, count, mark, firstReset, reset, bid, color, storeColors
    }
    /// A sweep as a word: never zero, whether it solves rows or applies the warm start, whether
    /// it belongs to the velocity pass, whether a momentum step precedes it, then its phase from
    /// bit 4 and its iteration from bit 8.
    enum Sweep {
        static let valid: UInt32 = 1, rows: UInt32 = 2, velocity: UInt32 = 4, momentum: UInt32 = 8
        static let phaseShift: UInt32 = 4, iterationShift: UInt32 = 8
        static let allRows: UInt32 = 0, contactRows: UInt32 = 1, jointRows: UInt32 = 2
    }

    static let macros: [String: UInt32] = [
        "solve_threads": UInt32(solveThreads), "wide_threads": UInt32(wideThreads),
        "refresh_threads": UInt32(refreshThreads), "refresh_runs_per_thread": UInt32(refreshRunsPerThread),
        "offset_threads": UInt32(gridOffsetThreads), "reduce_passes": UInt32(reducePasses),
        "part_open": SolvePart.open.rawValue, "part_joints": SolvePart.joints.rawValue,
        "part_close": SolvePart.close.rawValue,
        "wide_begin_bodies": SolveLoop.beginBodies.rawValue, "wide_begin_slots": SolveLoop.beginSlots.rawValue,
        "wide_warm_claim": SolveLoop.warmClaim.rawValue, "wide_warm_store": SolveLoop.warmStore.rawValue,
        "wide_start_poses": SolveLoop.startPoses.rawValue, "wide_integrate": SolveLoop.integrate.rawValue,
        "wide_anchors": SolveLoop.anchors.rawValue, "wide_motion": SolveLoop.motion.rawValue,
        "wide_unit_loads": SolveLoop.unitLoads.rawValue,
        "prepare_open": PreparePart.open.rawValue, "prepare_rows": PreparePart.rows.rawValue,
        "prepare_patches": PreparePart.patches.rawValue,
        "prepare_clear": PreparePart.clear.rawValue, "reduce_group": ReducePart.group.rawValue,
        "refresh_open": RefreshPart.open.rawValue, "refresh_palette": RefreshPart.palette.rawValue,
        "refresh_store": RefreshPart.store.rawValue,
        "refresh_count": RefreshPart.count.rawValue, "refresh_mark": RefreshPart.mark.rawValue,
        "refresh_first_reset": RefreshPart.firstReset.rawValue,
        "refresh_reset": RefreshPart.reset.rawValue, "refresh_bid": RefreshPart.bid.rawValue,
        "refresh_store_colors": RefreshPart.storeColors.rawValue,
        "sweep_rows": Sweep.rows, "sweep_velocity": Sweep.velocity, "sweep_momentum": Sweep.momentum,
        "sweep_phase_shift": Sweep.phaseShift, "sweep_iteration_shift": Sweep.iterationShift,
        "phase_all": Sweep.allRows, "phase_contacts": Sweep.contactRows, "phase_joints": Sweep.jointRows,
    ]
}

public enum ColoredShaderError: Error, CustomStringConvertible {
    case missingSource(String)
    case compile(stage: ColoredStage, message: String)
    case missingKernel(ColoredStage)

    public var description: String {
        switch self {
        case .missingSource(let path): return "cannot read colored shader source \(path)"
        case .compile(let stage, let message): return "colored stage \(stage.rawValue) does not compile: \(message)"
        case .missingKernel(let stage):
            return "colored stage \(stage.rawValue): kernel \(stage.kernel) is not in its library"
        }
    }
}

/// Compiles the colored step's kernels for one scene.
///
/// Sizes and table offsets differ per scene and reach the shaders as preprocessor constants, so a
/// scene's kernels are compiled once from the shared sources.
public struct ColoredShaders {
    /// Scene constants by name. Names starting with `F_` are floats; the rest are unsigned integers.
    public let constants: [String: Double]

    public init(constants: [String: Double]) {
        self.constants = constants
    }

    /// The source of a stage: the shared header followed by the stage's files.
    public func source(of stage: ColoredStage) throws -> String {
        var headers = ["Shared/ContactHistory", "Shared/ContactGeometry", "Shared/FrictionAnchorHistory"]
        if stage.sourceFiles.contains("Prepare.metal") {
            headers += ["Shared/SleepPolicy", "Shared/ContactReduction", "Shared/SupportPolygon"]
        }
        if stage.sourceFiles.contains("ReductionRuns.metal") { headers.append("Shared/ContactReduction") }
        if stage.sourceFiles.contains("Solve.metal") { headers += ["Shared/ContactCone", "Shared/GyroscopicVelocity"] }
        if stage.sourceFiles.contains("FreeMotion.metal") { headers.append("Shared/GyroscopicVelocity") }
        var files = ["Common.metal"]
        if stage.sourceFiles.contains("Prepare.metal") || stage.sourceFiles.contains("ReductionRuns.metal") {
            files.append("ReductionKey.metal")
        }
        var source = try headers.map(SteelShaderResources.source)
        let ordinary = stage == .narrowPhase || stage == .buildManifolds
        if stage.usesMeshSDF {
            source.append(try meshSDFQueryMetalSource())
        } else if ordinary && constants["HAS_CURVED"] == 1 {
            source.append(try convexQueryMetalSource())
        }
        source += try files.map(Self.read)
        // Ordinary pairs: the shared packed narrow phase, between the packed layout and the kernel.
        if ordinary { source.append(try packedNarrowPhaseMetalSource()) }
        source += try stage.sourceFiles.map(Self.read)
        return source.joined(separator: "\n")
    }

    public func function(_ stage: ColoredStage, device: MTLDevice) throws -> MTLFunction {
        try function(stage, kernel: stage.kernel, device: device)
    }

    func function(_ stage: ColoredStage, kernel: String, device: MTLDevice) throws -> MTLFunction {
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        // Fast math is always on for this backend.
        if #available(macOS 15, iOS 18, *) { options.mathMode = .fast } else { options.fastMathEnabled = true }
        options.preprocessorMacros = constants.reduce(into: [String: NSObject]()) { macros, constant in
            macros[constant.key] =
                (constant.key.hasPrefix("F_") ? "\(Float(constant.value))f" : "\(UInt32(constant.value))u") as NSString
        }.merging(ColoredStepCode.macros.mapValues { "\($0)u" as NSString }) { _, code in code }
        if stage.usesMeshSDF { options.preprocessorMacros?["HAS_CURVED"] = "0u" as NSString }
        options.preprocessorMacros?["MESH_SDF_PASS"] = (stage.usesMeshSDF ? "1u" : "0u") as NSString
        if stage.usesMeshSDF {
            // Standalone shader callers can compile the direct path without a work arena.
            if constants["MESH_WORK_CAPACITY"] == nil { options.preprocessorMacros?["MESH_WORK_CAPACITY"] = "0u" as NSString }
            if constants["MESH_WORK_TILES"] == nil { options.preprocessorMacros?["MESH_WORK_TILES"] = "16u" as NSString }
        }
        options.preprocessorMacros?["MESH_WORK_PASS"] = "\(stage.meshWorkPass)" as NSString
        options.preprocessorMacros?["BUILD_MANIFOLDS"] = (stage == .buildManifolds ? "1u" : "0u") as NSString
        // The packed narrow phase keeps the historical colored GJK contract (SupportMapping.metal).
        if !stage.usesMeshSDF {
            options.preprocessorMacros?["NPC_GJK_PROVEN_SEPARATION"] = "0" as NSString
            // Inlined as before: a called recovery routine rounds differently under fast math.
            options.preprocessorMacros?["NPC_COLD"] = "inline" as NSString
        }
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source(of: stage), options: options)
        } catch {
            throw ColoredShaderError.compile(stage: stage, message: "\(error)")
        }
        guard let function = library.makeFunction(name: kernel) else {
            throw ColoredShaderError.missingKernel(stage)
        }
        return function
    }

    private static func read(_ file: String) throws -> String {
        let url = try SteelShaderResources.shaderDirectory().appendingPathComponent("Colored/\(file)")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            throw ColoredShaderError.missingSource(url.path)
        }
        return text
    }
}
