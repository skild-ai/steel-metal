import Foundation
import Metal

/// A stage of the colored (single-world latency) step, in dispatch order.
///
/// A substep is these stages run once each; a frame encodes all of its substeps into one compute
/// pass. Only the stages listed here are written so far: `prepare` (contact reduction, coloring and
/// row construction) and `solve` (warm start, sweeps and integration in one kernel) are still to
/// come, so the backend cannot step a scene yet.
public enum ColoredStage: String, CaseIterable, Sendable {
    case shapePoses
    case broadPhase
    case narrowPhaseArguments
    case narrowPhase
    case contactSortBlocks
    case contactSortMerge

    /// The shader file that defines the stage, in the module's `Shaders` folder.
    public var sourceFile: String {
        switch self {
        case .shapePoses: return "Shapes.metal"
        case .broadPhase, .narrowPhaseArguments: return "BroadPhase.metal"
        case .narrowPhase: return "NarrowPhase.metal"
        case .contactSortBlocks, .contactSortMerge: return "ContactSort.metal"
        }
    }

    /// The kernel's name in the compiled library.
    public var kernel: String {
        switch self {
        case .shapePoses: return "shape_poses"
        case .broadPhase: return "broad_phase"
        case .narrowPhaseArguments: return "narrow_phase_arguments"
        case .narrowPhase: return "narrow_phase"
        case .contactSortBlocks: return "contact_sort_blocks"
        case .contactSortMerge: return "contact_sort_merge"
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

    /// The source of a stage: the shared header followed by the stage's file.
    public func source(of stage: ColoredStage) throws -> String {
        try ["Common.metal", stage.sourceFile].map(Self.read).joined(separator: "\n")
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
