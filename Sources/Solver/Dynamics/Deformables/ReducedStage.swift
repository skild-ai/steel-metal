// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene

/// A constant world-space force or a spring attached to a material probe.
/// Springs target the probe's position in the initial configuration.
public struct SteelReducedPointLoad: Sendable {
    public var point: Int
    public var force: SIMD3<Float>
    public var stiffness: Float
    public var damping: Float

    public init(point: Int, force: SIMD3<Float> = .zero, stiffness: Float = 0, damping: Float = 0) {
        self.point = point
        self.force = force
        self.stiffness = stiffness
        self.damping = damping
    }
}

public struct SteelReducedSnapshot: Sendable {
    public let substeps: UInt32
    public let coordinates: [Float]
    public let translation: SIMD3<Float>
    public let rotation: simd_quatf
    public let points: [SIMD3<Float>]
    /// Three world-space derivative rows per material probe. Columns follow
    /// `coordinates`, then the three local rotation increments and three world
    /// translations when the asset has a free frame.
    public let pointJacobians: [Float]
}

/// Initial material coordinates and free-frame pose for a reduced body.
public struct SteelReducedInitialState: Sendable {
    public var coordinates: [Float]?
    public var translation: SIMD3<Float>
    public var rotation: simd_quatf

    public init(coordinates: [Float]? = nil, translation: SIMD3<Float> = .zero,
                rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)) {
        self.coordinates = coordinates
        self.translation = translation
        self.rotation = rotation
    }
}

/// One contactless deformable body slot in a resident world batch. The asset and
/// material controls are shared; provide one initial state to broadcast or one per world.
public struct SteelReducedBody: Sendable {
    public var asset: SteelReducedAsset
    public var initialStates: [SteelReducedInitialState]
    public var iterations: Int
    public var dampingTime, velocityDrag, regularization: Float
    public var pointLoads: [SteelReducedPointLoad]

    public init(asset: SteelReducedAsset, initialStates: [SteelReducedInitialState] = [.init()],
                iterations: Int = 3, dampingTime: Float = 0, velocityDrag: Float = 0,
                regularization: Float = 1e-6, pointLoads: [SteelReducedPointLoad] = []) {
        self.asset = asset
        self.initialStates = initialStates
        self.iterations = iterations
        self.dampingTime = dampingTime
        self.velocityDrag = velocityDrag
        self.regularization = regularization
        self.pointLoads = pointLoads
    }
}

/// A position-only Metal surface in world-major, then body-slot/probe order.
public struct SteelReducedPointBuffer {
    public let positions: MTLBuffer
    public let pointsPerWorld: Int
    /// One range per reduced body slot, relative to each world's first point.
    public let bodyRanges: [Range<Int>]
}

/// Owns the deformable state attached to the serial resident encoder.
final class ReducedStage {
    let points: SteelReducedPointBuffer
    let gravity: MTLBuffer
    let batches: [ReducedBodyBatch]

    #if compiler(>=6.2)
    @available(macOS 26.0, iOS 26.0, *)
    init(device: MTLDevice, worlds: Int, bodies: [SteelReducedBody], gravities: [SIMD3<Float>]) throws {
        guard device.supportsFamily(.metal4), device.supportsFamily(.apple7) else {
            throw SteelReducedError.unavailable("Metal 4 and an Apple GPU are required")
        }
        let library = try Self.shaderLibrary(device: device)
        let names = ["reducedEvaluateTreeAndMaps", "reducedEvaluateSample", "reducedEvaluatePositions",
                     "reducedAssembleProducts", "reducedFinishAssembly", "reducedInitialize", "reducedBegin",
                     "reducedPointLoads", "reducedFactorAndUpdate", "reducedCommit"]
        var pipelines: [String: MTLComputePipelineState] = [:]
        for name in names {
            guard let function = library.makeFunction(name: name) else {
                throw SteelReducedError.unavailable("missing GPU kernel \(name)")
            }
            let pipeline = try device.makeComputePipelineState(function: function)
            guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw SteelReducedError.unavailable("unsupported threadgroup dimensions for \(name)")
            }
            pipelines[name] = pipeline
        }
        var end = 0
        let ranges = bodies.map { body in
            let start = end
            end += body.asset.pointCount
            return start..<end
        }
        let display = SteelReducedPointBuffer(
            positions: try Self.buffer(device, "render positions", words: 4 * end, worlds: worlds),
            pointsPerWorld: end, bodyRanges: ranges)
        points = display
        gravity = try Self.buffer(device, "world gravity", words: 4, worlds: worlds, storage: .storageModeShared)
        Self.writeGravity(gravities, into: gravity)
        batches = try zip(bodies, ranges).enumerated().map { index, entry in
            try ReducedBodyBatch(device: device, worlds: worlds, slot: index, body: entry.0, range: entry.1,
                                 display: display, pipelines: pipelines)
        }
    }

    #else
    init(device: MTLDevice, worlds: Int, bodies: [SteelReducedBody], gravities: [SIMD3<Float>]) throws {
        throw SteelReducedError.unavailable("reduced dynamics requires the Metal 4 SDK")
    }
    #endif

    static func buffer(_ device: MTLDevice, _ label: String, words: Int, worlds: Int = 1,
                       storage: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
        let (total, overflow) = words.multipliedReportingOverflow(by: worlds)
        guard !overflow, total <= min(Int(UInt32.max), device.maxBufferLength / 4),
              let buffer = device.makeBuffer(length: max(16, total * 4), options: storage) else {
            throw SteelReducedError.unavailable("cannot allocate batched \(label)")
        }
        buffer.label = "Steel reduced \(label)"
        return buffer
    }

    static func writeGravity(_ values: [SIMD3<Float>], into buffer: MTLBuffer) {
        let destination = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for (world, value) in values.enumerated() { destination[world] = SIMD4(value, 0) }
    }

    var resetSegments: [SteelResidentSegment] { batches.flatMap(\.resetSegments) }

    var carriedSegments: [SteelResidentSegment] {
        let width = 4 * points.pointsPerWorld
        let display = SteelResidentSegment(name: "reduced render positions", buffer: points.positions,
                                            base: 0, stride: width, width: width)
        return batches.flatMap(\.carriedSegments) + (width == 0 ? [] : [display])
    }

    func failed(world: Int) -> Bool {
        batches.contains { $0.hasFailed(world: world) }
    }

    func encodeInitialize(_ encoder: MTLComputeCommandEncoder, mask: MTLBuffer) {
        for batch in batches { batch.encodeInitialize(encoder, mask: mask) }
    }

    func encodeBegin(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        for batch in batches { batch.encodeBegin(encoder, dt: dt, gravity: gravity) }
    }

    func encodeNewton(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        for batch in batches { batch.encodeNewton(encoder, dt: dt) }
    }

    func encodeCommit(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        for batch in batches { batch.encodeCommit(encoder, dt: dt) }
    }

    func validate(dt: Float) throws {
        guard (dt * dt).isNormal, batches.allSatisfy({ $0.valid(dt: dt) }) else {
            throw SteelReducedError.invalidInput("timestep is outside the reduced material or load range")
        }
    }

    #if compiler(>=6.2)
    @available(macOS 26.0, iOS 26.0, *)
    static func shaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        let source = try [
            "Deformables/Util.h",
            "Deformables/Deformation.metal",
            "Deformables/Evaluate.metal",
            "Deformables/Assemble.metal",
            "Deformables/Step.metal",
        ].map(SteelShaderResources.sourceFile).joined(separator: "\n")
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        options.preprocessorMacros = [
            "REDUCED_ON_CHIP_LIMIT": NSNumber(value: ReducedLimits.onChipCoordinates),
            "REDUCED_PANEL_COLUMNS": NSNumber(value: ReducedLimits.panelColumns),
        ]
        return try SteelShaderResources.library(device: device, source: source, options: options)
    }

    #endif
}
