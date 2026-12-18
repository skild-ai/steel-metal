// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
#if canImport(Darwin)
import Darwin
import Scene
#endif

/// The Metal shader sources were not found, or could not be read.
public enum SteelShaderResourceError: Error, CustomStringConvertible, Equatable {
    /// `STEEL_METAL_RESOURCES` is set but holds no shader directory.
    case invalidOverride(path: String)
    /// No candidate location holds the shaders; the searched paths are listed.
    case notFound(searched: [String])
    /// The directory exists but this source file is missing or unreadable.
    case unreadable(path: String)

    public var description: String {
        switch self {
        case .invalidOverride(let path):
            return "\(SteelShaderResources.environmentVariable)=\(path) does not contain "
                + "\(SteelShaderResources.bundleName)/Shaders or Shaders/"
        case .notFound(let searched):
            return "Metal shader sources not found; searched: " + searched.joined(separator: ", ")
                + ". Copy \(SteelShaderResources.bundleName) next to the library or set "
                + SteelShaderResources.environmentVariable
        case .unreadable(let path):
            return "cannot read Metal shader source \(path)"
        }
    }
}

/// Locates the Metal shader sources (`Shaders/*.metal`) that the solver
/// compiles at run time.
///
/// SwiftPM copies them into `steel-metal_Solver.bundle` next to the
/// built products. Its generated `Bundle.module` only looks next to the main
/// executable and at the absolute build path, and terminates the process when
/// neither exists; a library copied elsewhere (for example `libSteelC.dylib`
/// inside a Python wheel) would crash. The search order here is:
///
/// 1. `STEEL_METAL_RESOURCES`: the bundle itself or a directory containing
///    it (or containing `Shaders/` directly). If set, it must be valid: an
///    invalid value is an error, never skipped.
/// 2. Next to the binary image that contains this code (a dylib or an
///    executable): `<image dir>/steel-metal_Solver.bundle`.
/// 3. The main bundle's resources (an app that embeds the bundle).
/// 4. The source checkout this code was compiled from
///    (`Sources/SteelMetal/Shaders`), for tests and in-tree tools.
///
/// The first hit is cached for the life of the process.
public enum SteelShaderResources {
    public static let bundleName = "steel-metal_Solver.bundle"
    public static let environmentVariable = "STEEL_METAL_RESOURCES"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cached: URL?

    /// The directory holding the `.metal` sources, resolved once.
    public static func shaderDirectory() throws -> URL {
        lock.lock()
        defer { lock.unlock() }
        if let cached { return cached }
        let found = try locate()
        cached = found
        return found
    }

    /// The text of `Shaders/<name>.metal`.
    static func source(_ name: String) throws -> String {
        try sourceFile(name + ".metal")
    }

    /// The text of a shader source or header relative to `Shaders/`.
    static func sourceFile(_ relativePath: String) throws -> String {
        let url = try shaderDirectory().appendingPathComponent(relativePath)
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            throw SteelShaderResourceError.unreadable(path: url.path)
        }
        return text
    }

    /// Complete serial kernel source, also used by tests that append probe kernels.
    static func serialSource(overriding url: URL? = nil) throws -> String {
        let kernels = try url.map { try String(contentsOf: $0, encoding: .utf8) } ?? source("Serial/Solver")
        return try [
            source("Shared/ContactHistory"),
            source("Shared/ContactGeometry"),
            source("Shared/FrictionAnchorHistory"),
            source("Serial/FrictionFootprintDifferential"),
            source("Shared/SerialContactState"),
            source("Shared/SleepPolicy"),
            source("Shared/ContactReduction"),
            source("Shared/SupportPolygon"),
            source("Shared/ContactCone"),
            source("Shared/GyroscopicVelocity"),
            source("Shared/FreeRotation"),
            source("Shared/PinchBlockCore"),
            source("Shared/RodMaterial"),
            kernels,
            source("Serial/PinchBlocks"),
        ].joined(separator: "\n")
    }

    private static let libraryLock = NSLock()
    nonisolated(unsafe) private static var libraries: [String: MTLLibrary] = [:]
    nonisolated(unsafe) private static var backwardPipelines: [ObjectIdentifier: [String: MTLComputePipelineState]] = [:]

    static func backwardPipeline(
        _ name: String, in library: MTLLibrary, reportingSolverResiduals: Bool = false
    ) throws -> MTLComputePipelineState {
        let variant = reportingSolverResiduals ? name + ".residuals" : name
        let key = ObjectIdentifier(library as AnyObject)
        libraryLock.lock()
        if let pipeline = backwardPipelines[key]?[variant] {
            libraryLock.unlock()
            return pipeline
        }
        libraryLock.unlock()
        let function: MTLFunction
        if name == "steel_pull_constraint_solution" {
            var enabled = reportingSolverResiduals
            let constants = MTLFunctionConstantValues()
            constants.setConstantValue(&enabled, type: .bool, index: 1)
            function = try library.makeFunction(name: name, constantValues: constants)
        } else if let plain = library.makeFunction(name: name) {
            function = plain
        } else {
            throw SteelConfigurationError.unsupported("missing backward kernel \(name)")
        }
        let pipeline = try library.device.makeLabeledPipeline(function)
        libraryLock.lock()
        defer { libraryLock.unlock() }
        if let cached = backwardPipelines[key]?[variant] { return cached }
        backwardPipelines[key, default: [:]][variant] = pipeline
        return pipeline
    }

    /// `device.makeLibrary(source:options:)` through a process-wide cache keyed
    /// by device, source and compile options, so a second solver of the same
    /// configuration does not compile again. Libraries are immutable and may
    /// be shared by any number of solvers. Every library compiles with Metal
    /// 3.1 (`useMetal31`), whatever language `options` asks for.
    static func library(device: MTLDevice, source: String, options: MTLCompileOptions?) throws -> MTLLibrary {
        let options = options ?? MTLCompileOptions()
        options.useMetal31()
        var key = "\(device.registryID)"
        let macros = (options.preprocessorMacros ?? [:]).map { "\($0.key)=\($0.value)" }.sorted()
        key += "|\(options.fastMathEnabled)|\(options.languageVersion.rawValue)|" + macros.joined(separator: ",")
        if #available(macOS 15.0, iOS 18.0, *) { key += "|\(options.mathMode.rawValue)" }
        key += "|" + source
        libraryLock.lock()
        if let cached = libraries[key] {
            libraryLock.unlock()
            return cached
        }
        libraryLock.unlock()
        // Compile outside the lock; a concurrent duplicate compile is harmless.
        let library = try device.makeLibrary(source: source, options: options)
        libraryLock.lock()
        defer { libraryLock.unlock() }
        if let cached = libraries[key] { return cached }
        libraries[key] = library
        return library
    }

    private static func shaders(in root: URL) -> URL? {
        let candidates = [
            root.appendingPathComponent("Shaders"),
            root.appendingPathComponent("Contents/Resources/Shaders"),
        ]
        return candidates.first {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("Serial/Solver.metal").path)
        }
    }

    private static func locate() throws -> URL {
        if let value = ProcessInfo.processInfo.environment[environmentVariable], !value.isEmpty {
            let root = URL(fileURLWithPath: value)
            guard let found = shaders(in: root.appendingPathComponent(bundleName)) ?? shaders(in: root) else {
                throw SteelShaderResourceError.invalidOverride(path: value)
            }
            return found
        }
        var bundles: [URL] = []
        if let image = imageDirectory() { bundles.append(image.appendingPathComponent(bundleName)) }
        for root in [Bundle.main.resourceURL, Bundle.main.bundleURL].compactMap({ $0 }) {
            bundles.append(root.appendingPathComponent(bundleName))
        }
        for bundle in bundles {
            if let found = shaders(in: bundle) { return found }
        }
        // Sources/Solver/World/SteelShaderResources.swift -> Sources/Solver
        let checkout = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        if let found = shaders(in: checkout) { return found }
        throw SteelShaderResourceError.notFound(
            searched: bundles.map(\.path) + [checkout.appendingPathComponent("Shaders").path])
    }

    /// Directory of the Mach-O image (dylib or executable) this code is linked into.
    private static func imageDirectory() -> URL? {
        #if canImport(Darwin)
        var info = Dl_info()
        let symbol = unsafeBitCast(imageAnchor as @convention(c) () -> Void, to: UnsafeRawPointer.self)
        guard dladdr(symbol, &info) != 0, let name = info.dli_fname else { return nil }
        return URL(fileURLWithPath: String(cString: name)).resolvingSymlinksInPath().deletingLastPathComponent()
        #else
        return nil
        #endif
    }
}

/// A function whose address identifies the image that contains Solver.
private let imageAnchor: @convention(c) () -> Void = {}
