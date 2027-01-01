// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Mode selection for `SteelMetalSolver.compile(options:)` and `SteelResidentSolver.compile(options:)`.
public enum SteelCompilationMode: Sendable, Hashable {
    /// Let the profitability cost model choose between full-step, drop-in dynamics, or general fallback.
    case automatic
    /// Force contact-free 1-thread-per-world fused full-step compilation.
    case fullStep
    /// Force drop-in 1-thread-per-world dynamics stage compilation (`steel_dynamics` + mass factor).
    case dynamicsStage
    /// Disable compiled hooks and run the general solver path.
    case disabled
}

/// Options for compiling and differentially verifying specialized Metal kernels on `SteelMetalSolver`.
public struct SteelCompilationOptions: Sendable {
    public var mode: SteelCompilationMode
    public var verifyOnFirstBake: Bool
    public var verifyTolerance: Float
    public var verifySteps: Int
    public var cacheDirectory: URL?
    public var allowFallbackOnVerificationFailure: Bool
    /// Bitmask of physical parameters kept dynamic rather than baked as compile-time literals.
    public var dynamicParamMask: UInt32 {
        get { bakeConfig.dynamicMask.rawValue }
        set { bakeConfig.dynamicMask = SteelBakeDynamicMask(rawValue: newValue) }
    }
    /// Emit a rolled `for` loop for PGS sweeps inside compiled full-step Metal kernels.
    public var useLoopRolledPGS: Bool {
        get { bakeConfig.loopRolledPGS }
        set { bakeConfig.loopRolledPGS = newValue }
    }
    public var binaryCache: SteelMetalBinaryCache?
    /// Advanced symbolic-trace / codegen configuration (synchronized with `dynamicParamMask` and `useLoopRolledPGS`).
    public var bakeConfig: SteelBakeConfig
    /// Time step used for the differential verification gate.
    public var verifyDT: Float

    public init(
        mode: SteelCompilationMode = .automatic,
        verifyOnFirstBake: Bool = true,
        verifyTolerance: Float = 1e-3,
        verifySteps: Int = 1,
        cacheDirectory: URL? = nil,
        allowFallbackOnVerificationFailure: Bool = true,
        dynamicParamMask: UInt32 = 0,
        useLoopRolledPGS: Bool = true,
        binaryCache: SteelMetalBinaryCache? = nil
    ) {
        self.mode = mode
        self.verifyOnFirstBake = verifyOnFirstBake
        self.verifyTolerance = verifyTolerance
        self.verifySteps = verifySteps
        self.cacheDirectory = cacheDirectory
        self.allowFallbackOnVerificationFailure = allowFallbackOnVerificationFailure
        self.binaryCache = binaryCache
        self.bakeConfig = SteelBakeConfig(
            loopRolledPGS: useLoopRolledPGS,
            dynamicMask: SteelBakeDynamicMask(rawValue: dynamicParamMask))
        self.verifyDT = 1.0 / 240.0
    }
}

/// Diagnostic report returned by `SteelMetalSolver.compile(options:)` and `SteelResidentSolver.compile(options:)`.
public struct SteelCompilationReport: Sendable {
    public let strategy: SteelCompilationStrategy
    public let injected: Bool
    public let cacheHash: UInt64
    public let fromMemoryCache: Bool
    public let fromBinaryArchive: Bool
    public let traceSeconds: Double
    public let compileSeconds: Double
    public let stats: SteelTraceTapeStats?
    public let verificationPassed: Bool?
    public let verificationMaxError: Float?
    public let rationale: String

    public init(
        strategy: SteelCompilationStrategy,
        injected: Bool,
        cacheHash: UInt64,
        fromMemoryCache: Bool,
        fromBinaryArchive: Bool,
        traceSeconds: Double,
        compileSeconds: Double,
        stats: SteelTraceTapeStats?,
        verificationPassed: Bool?,
        verificationMaxError: Float?,
        rationale: String
    ) {
        self.strategy = strategy
        self.injected = injected
        self.cacheHash = cacheHash
        self.fromMemoryCache = fromMemoryCache
        self.fromBinaryArchive = fromBinaryArchive
        self.traceSeconds = traceSeconds
        self.compileSeconds = compileSeconds
        self.stats = stats
        self.verificationPassed = verificationPassed
        self.verificationMaxError = verificationMaxError
        self.rationale = rationale
    }
}

/// Errors thrown by `SteelMetalSolver.compile(options:)` / `SteelCPUSolver.compile(...)` when fallback is disabled.
public enum SteelCompilationError: Error, CustomStringConvertible {
    case unsupportedModel(String)
    case traceFailed(String)
    case verificationFailed(maxError: Float, tolerance: Float)

    public var description: String {
        switch self {
        case .unsupportedModel(let msg): return "SteelMetalCompiler unsupported model: \(msg)"
        case .traceFailed(let msg): return "SteelMetalCompiler trace failed: \(msg)"
        case .verificationFailed(let err, let tol):
            return "SteelMetalCompiler differential verification failed (maxError=\(err) > tol=\(tol))"
        }
    }
}
