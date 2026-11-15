import Foundation
import Metal

/// A stage of the colored (single-world latency) step, in dispatch order.
///
/// A frame encodes all of its substeps into one compute pass, and every dispatch in it has a size
/// the host chose: nothing in a frame waits for the CPU. The detection stages run in a frame's
/// first substep; the later ones start at `contactRefresh`. `prepare` reduces and colors the contacts and builds the rows; `solve` runs the warm
/// start, every sweep and the integration in one kernel.
public enum ColoredStage: String, CaseIterable, Sendable {
    case shapePoses
    /// The broad phase's grid: counts the shapes of each cell, places the cells, lists the shapes.
    case gridCount
    case gridOffsets
    case gridFill
    case broadPhase
    case narrowPhase
    case contactSortBlocks
    case contactSortMerge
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

    /// The shader files that define the stage, in the module's `Shaders` folder, in include order
    /// after the shared header.
    public var sourceFiles: [String] {
        switch self {
        case .shapePoses: return ["Shapes.metal"]
        case .gridCount, .gridOffsets, .gridFill, .broadPhase: return ["BroadPhase.metal"]
        case .narrowPhase: return ["NarrowPhase.metal"]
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
        case .shapePoses, .gridCount, .gridOffsets, .gridFill, .broadPhase, .narrowPhase, .contactSortBlocks, .contactSortMerge, .contactReduce, .contactReduceWide: return true
        case .contactRefresh, .contactRefreshWide, .contactUpdate, .prepare, .prepareWide, .solve, .solveWide: return false
        }
    }

    /// The stages a scene with these constants is stepped with.
    public static func stages(constants: [String: Double]) -> [ColoredStage] {
        allCases.filter { ![.solveWide, .prepareWide, .contactReduceWide, .contactRefreshWide].contains($0) || constants["WIDE"] == 1 }
    }

    /// The kernel's name in the compiled library.
    public var kernel: String {
        switch self {
        case .shapePoses: return "shape_poses"
        case .gridCount: return "grid_count"
        case .gridOffsets: return "grid_offsets"
        case .gridFill: return "grid_fill"
        case .broadPhase: return "broad_phase"
        case .narrowPhase: return "narrow_phase"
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

public enum ColoredShaderError: Error, CustomStringConvertible {
    case missingSource(String)
    case compile(stage: ColoredStage, message: String)
    case missingKernel(ColoredStage)

    public var description: String {
        switch self {
        case .missingSource(let file): return "colored shader source \(file) is not in the module's resources"
        case .compile(let stage, let message): return "colored stage \(stage.rawValue) does not compile: \(message)"
        case .missingKernel(let stage): return "colored stage \(stage.rawValue): kernel \(stage.kernel) is not in its library"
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
        try (["Common.metal"] + stage.sourceFiles).map(Self.read).joined(separator: "\n")
    }

    public func function(_ stage: ColoredStage, device: MTLDevice) throws -> MTLFunction {
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        // Fast math is always on for this backend.
        if #available(macOS 15, iOS 18, *) { options.mathMode = .fast } else { options.fastMathEnabled = true }
        options.preprocessorMacros = constants.reduce(into: [String: NSObject]()) { macros, constant in
            macros[constant.key] = (constant.key.hasPrefix("F_") ? "\(Float(constant.value))f" : "\(UInt32(constant.value))u") as NSString
        }
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source(of: stage), options: options)
        } catch {
            throw ColoredShaderError.compile(stage: stage, message: "\(error)")
        }
        guard let function = library.makeFunction(name: stage.kernel) else { throw ColoredShaderError.missingKernel(stage) }
        return function
    }

    private static func read(_ file: String) throws -> String {
        guard let url = Bundle.module.url(forResource: file, withExtension: nil, subdirectory: "Shaders") else {
            throw ColoredShaderError.missingSource(file)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}
