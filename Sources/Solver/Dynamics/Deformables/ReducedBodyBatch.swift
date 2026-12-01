// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene

/// One asset and body slot shared by all worlds. Evaluator work identifies the
/// world instance, and the substep kernels address the same batch by grid y.
final class ReducedBodyBatch {
    private struct Parameters {
        var timeStep: Float = 0
        var dofs, internalDOFs, cubature, probes, loads, framed: UInt32
        var regularization, drag: Float
        var renderPointStride: UInt32
    }

    private struct PointLoad {
        var forceAndStiffness: SIMD4<Float>
        var point: UInt32
        var damping: Float
    }

    private struct Work {
        let buffer: MTLBuffer
        let groups: Int
    }

    private let asset: SteelReducedAsset
    private let worlds, slot, iterations, renderOffset: Int
    private let dampingTime, drag, maxPointDamping: Float
    private let parameters: Parameters
    private let pipelines: [String: MTLComputePipelineState]
    private let model, material, instances, state, initialState, scratch, inputs, history: MTLBuffer
    private let output, probeResults, system, pointHistory, masses, loads, dummy, productBlocks: MTLBuffer
    private let renderPoints: MTLBuffer
    let stepStatus: MTLBuffer
    /// Per world: the n-by-n factor (L below the diagonal and Lᵀ above),
    /// followed by the n diagonal equilibration scales.
    let factor: MTLBuffer
    private let front, placementOnly, cubatureAndLoads, observations, values, products, finish: Work

    private var stateWords: Int { 2 * asset.coordinateCount + 18 }
    private var pointWords: Int { asset.pointCount * (3 + 3 * asset.coordinateCount) }
    private var factorWords: Int { asset.coordinateCount * (asset.coordinateCount + 1) }

    init(device: MTLDevice, worlds: Int, slot: Int, body: SteelReducedBody, range: Range<Int>,
         display: SteelReducedPointBuffer, pipelines: [String: MTLComputePipelineState]) throws {
        let asset = body.asset
        let b = asset.header
        let n = b.dofs, p = b.cubature
        guard (1...64).contains(body.iterations), body.dampingTime.isFinite, body.dampingTime >= 0,
              body.velocityDrag.isFinite, body.velocityDrag >= 0,
              body.regularization.isFinite, body.regularization > 0,
              body.initialStates.count == 1 || body.initialStates.count == worlds,
              body.pointLoads.count <= Int(UInt32.max),
              body.pointLoads.allSatisfy({
                  (0..<b.listed).contains($0.point) && Self.finite($0.force)
                      && $0.stiffness.isFinite && $0.stiffness >= 0 && $0.damping.isFinite && $0.damping >= 0
              }) else {
            throw SteelReducedError.invalidInput("invalid material, loads, or world initial states in body \(slot)")
        }
        self.asset = asset
        self.worlds = worlds
        self.slot = slot
        self.iterations = body.iterations
        self.dampingTime = body.dampingTime
        self.drag = body.velocityDrag
        maxPointDamping = body.pointLoads.map(\.damping).max() ?? 0
        self.pipelines = pipelines
        self.renderPoints = display.positions
        renderOffset = range.isEmpty ? 0 : range.lowerBound * MemoryLayout<SIMD4<Float>>.stride
        parameters = Parameters(
            dofs: UInt32(n), internalDOFs: UInt32(b.internalDOFs), cubature: UInt32(p), probes: UInt32(b.listed),
            loads: UInt32(body.pointLoads.count), framed: UInt32(b.framed),
            regularization: body.regularization, drag: body.velocityDrag, renderPointStride: UInt32(display.pointsPerWorld))

        func buffer(_ label: String, _ words: Int, storage: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
            try ReducedStage.buffer(device, label, words: words, worlds: worlds, storage: storage)
        }
        func upload<T>(_ label: String, _ array: [T]) throws -> MTLBuffer {
            try array.withUnsafeBytes { bytes in
                let buffer = try ReducedStage.buffer(device, label, words: (bytes.count + 3) / 4, storage: .storageModeShared)
                if let base = bytes.baseAddress, !bytes.isEmpty {
                    buffer.contents().copyMemory(from: base, byteCount: bytes.count)
                }
                return buffer
            }
        }
        func work(_ label: String, _ entries: [UInt32]) throws -> Work {
            let list = (0..<worlds).flatMap { world in entries.map { SIMD2(UInt32(world), $0) } }
            return Work(buffer: try upload(label, list), groups: list.count)
        }

        let plan = try ReducedPlan(asset: asset, dampingTime: body.dampingTime,
                                   loadedPoints: Set(body.pointLoads.map(\.point)).sorted())
        let stateStride = 2 * n + 18, probeStride = b.listed * (3 + 3 * n)
        let systemStride = n * (n + 1), outputStride = 4 + 3 * p
        scratch = try buffer("scratch", plan.scratchWords)
        state = try buffer("state", stateStride)
        inputs = try buffer("inertia targets and forces", 7 * p)
        history = try buffer("cubature history", 12 * p)
        output = try buffer("cubature positions and energy", outputStride)
        probeResults = try buffer("probe evaluation", probeStride)
        system = try buffer("reduced Hessian and gradient", systemStride)
        factor = try buffer("reduced Cholesky factors and scales", systemStride)
        pointHistory = try buffer("support targets and history", 6 * b.listed)
        stepStatus = try buffer("step status", 4, storage: .storageModeShared)

        let tables = (0..<worlds).flatMap { world in
            plan.instanceWords(world: world, stateStride: stateStride, inputStride: 7 * p,
                               systemStride: systemStride, probeStride: probeStride, outputStride: outputStride)
        }
        instances = try upload("instance table", tables)
        model = try upload("material topology", asset.model)
        material = try upload("material scalars", asset.material)
        let initial = try (0..<worlds).flatMap { world in
            try Self.initialWords(body.initialStates[body.initialStates.count == 1 ? 0 : world], asset: asset)
        }
        initialState = try upload("initial reduced coordinates", initial)
        masses = try upload("quadrature masses", zip(asset.weights, asset.densities).map(*))
        loads = try upload("point loads", body.pointLoads.map {
            PointLoad(forceAndStiffness: SIMD4($0.force, $0.stiffness), point: UInt32($0.point), damping: $0.damping)
        })
        dummy = try upload("unused bindings", [UInt32](repeating: 0, count: 4))
        front = try work("map and tree work", plan.front)
        placementOnly = try work("tree values", plan.placementOnly)
        cubatureAndLoads = try work("cubature and loaded probe work", plan.cubatureAndLoadedPoints)
        observations = try work("observation work", plan.observationPoints)
        values = try work("position work", plan.values)
        let productWork = (0..<worlds).flatMap { world in
            plan.products.map { SIMD4(UInt32(world), $0.x, $0.y, $0.z) }
        }
        products = Work(buffer: try upload("Hessian product work", productWork), groups: productWork.count)
        productBlocks = try upload("Hessian block masks", plan.productBlocks)
        finish = try work("Hessian reduction work", plan.finish)
    }

    private static func finite(_ vector: SIMD3<Float>) -> Bool {
        vector.x.isFinite && vector.y.isFinite && vector.z.isFinite
    }

    private static func initialWords(_ initial: SteelReducedInitialState, asset: SteelReducedAsset) throws -> [Float] {
        let q = initial.coordinates ?? [Float](repeating: 0, count: asset.header.internalDOFs)
        guard q.count == asset.header.internalDOFs, q.allSatisfy(\.isFinite),
              finite(initial.translation * 1024), initial.rotation.length.isFinite, initial.rotation.length > 0 else {
            throw SteelReducedError.invalidInput("invalid reduced coordinates or initial pose")
        }
        let R = simd_float3x3(simd_normalize(initial.rotation))
        let t = initial.translation
        let high = SIMD3(round(t.x * 1024), round(t.y * 1024), round(t.z * 1024)) / 1024
        let low = t - high
        var words = q + [Float](repeating: 0, count: 2 * asset.coordinateCount - q.count)
        for row in 0..<3 { for column in 0..<3 { words.append(R[column][row]) } }
        words += [high.x, high.y, high.z, low.x, low.y, low.z, 0, 0, 0]
        return words
    }

    func valid(dt: Float) -> Bool {
        (dampingTime / dt).isFinite && (maxPointDamping / dt).isFinite && (drag * dt).isFinite
    }

    private var stateSegment: SteelResidentSegment { segment("coordinates and frame", state, stateWords) }

    var resetSegments: [SteelResidentSegment] {
        var template = stateSegment
        template.kind = .template
        template.source = initialState
        return [template] + carriedSegments.dropFirst()
    }

    var carriedSegments: [SteelResidentSegment] {
        [stateSegment, segment("cubature history", history, 12 * asset.cubatureCount),
         segment("support history", pointHistory, 6 * asset.pointCount),
         segment("Cholesky and scale", factor, factorWords), segment("step status", stepStatus, 4)]
            .filter { $0.width > 0 }
    }

    private func segment(_ name: String, _ buffer: MTLBuffer, _ width: Int) -> SteelResidentSegment {
        SteelResidentSegment(name: "reduced body \(slot) \(name)", buffer: buffer, base: 0, stride: width, width: width)
    }

    private func bind(_ encoder: MTLComputeCommandEncoder, _ name: String, buffers: [MTLBuffer], first: Int = 0) {
        encoder.setComputePipelineState(pipelines[name]!)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: first + index) }
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, groups: Int, threads: Int = 128, batched: Bool = false) {
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: batched ? worlds : 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    private func stepParameters(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        var step = parameters
        step.timeStep = dt
        encoder.setBytes(&step, length: MemoryLayout<Parameters>.stride, index: 0)
    }

    func encodeInitialize(_ encoder: MTLComputeCommandEncoder, mask: MTLBuffer) {
        evaluateValues(encoder)
        bind(encoder, "reducedInitialize", buffers: [output, probeResults, history, pointHistory, mask], first: 1)
        stepParameters(encoder, dt: 0)
        encoder.setBuffer(renderPoints, offset: renderOffset, index: 6)
        dispatch(encoder, groups: (max(asset.cubatureCount, asset.pointCount) + 127) / 128, batched: true)
    }

    func encodeBegin(_ encoder: MTLComputeCommandEncoder, dt: Float, gravity: MTLBuffer) {
        bind(encoder, "reducedBegin", buffers: [state, masses, history, inputs, stepStatus, gravity], first: 1)
        stepParameters(encoder, dt: dt)
        dispatch(encoder, groups: (max(asset.cubatureCount, asset.coordinateCount) + 127) / 128, batched: true)
    }

    func encodeNewton(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        let n = asset.coordinateCount
        for iteration in 0..<iterations {
            evaluateTreeAndMaps(encoder, work: front)
            evaluateSamples(encoder, work: cubatureAndLoads, dt: dt, captureStrain: iteration == 0)

            bind(encoder, "reducedAssembleProducts", buffers: [model, dummy, instances, dummy, scratch,
                                                               products.buffer, productBlocks])
            encoder.setBuffer(stepStatus, offset: 0, index: 11)
            dispatch(encoder, groups: products.groups)
            bind(encoder, "reducedFinishAssembly", buffers: [model, dummy, instances, dummy, scratch,
                                                              finish.buffer, system, output])
            encoder.setBuffer(stepStatus, offset: 0, index: 11)
            dispatch(encoder, groups: finish.groups, threads: 256)

            if parameters.loads > 0 {
                bind(encoder, "reducedPointLoads", buffers: [loads, probeResults, pointHistory, system, stepStatus], first: 1)
                stepParameters(encoder, dt: dt)
                dispatch(encoder, groups: (factorWords + 127) / 128, batched: true)
            }
            let columns = n <= ReducedLimits.onChipCoordinates ? n : ReducedLimits.panelColumns + 1
            let bytes = 4 * n * (columns + 2)
            bind(encoder, "reducedFactorAndUpdate", buffers: [system, output, state, stepStatus, factor], first: 1)
            stepParameters(encoder, dt: dt)
            encoder.setThreadgroupMemoryLength((bytes + 15) / 16 * 16, index: 0)
            dispatch(encoder, groups: 1, threads: 256, batched: true)
        }
    }

    func encodeCommit(_ encoder: MTLComputeCommandEncoder, dt: Float) {
        evaluateValues(encoder)
        bind(encoder, "reducedCommit", buffers: [state, output, probeResults, history, pointHistory, stepStatus], first: 1)
        stepParameters(encoder, dt: dt)
        encoder.setBuffer(renderPoints, offset: renderOffset, index: 7)
        dispatch(encoder, groups: 1, batched: true)
    }

    private func evaluateTreeAndMaps(_ encoder: MTLComputeCommandEncoder, work: Work) {
        bind(encoder, "reducedEvaluateTreeAndMaps", buffers: [model, material, instances, state, scratch, work.buffer])
        encoder.setBuffer(stepStatus, offset: 0, index: 11)
        dispatch(encoder, groups: work.groups, threads: 32)
    }

    private func evaluateSamples(_ encoder: MTLComputeCommandEncoder, work: Work, dt: Float, captureStrain: Bool) {
        bind(encoder, "reducedEvaluateSample", buffers: [model, material, instances, state, scratch,
                                                          work.buffer, inputs, probeResults])
        var mode: UInt32 = captureStrain ? 16 : 0
        var pairs = UInt32(asset.maxPairs)
        var timeStep = dt
        encoder.setBytes(&mode, length: 4, index: 8)
        encoder.setBuffer(output, offset: 0, index: 9)
        encoder.setBytes(&pairs, length: 4, index: 10)
        encoder.setBuffer(stepStatus, offset: 0, index: 11)
        encoder.setBytes(&timeStep, length: 4, index: 12)
        let bytes = 4 * (288 + 100 * asset.maxPairs)
        encoder.setThreadgroupMemoryLength((bytes + 15) / 16 * 16, index: 0)
        dispatch(encoder, groups: work.groups, threads: 32)
    }

    private func evaluateValues(_ encoder: MTLComputeCommandEncoder) {
        evaluateTreeAndMaps(encoder, work: placementOnly)
        bind(encoder, "reducedEvaluatePositions", buffers: [model, material, instances, state, scratch, values.buffer])
        encoder.setBuffer(probeResults, offset: 0, index: 7)
        encoder.setBuffer(output, offset: 0, index: 9)
        encoder.setBuffer(stepStatus, offset: 0, index: 11)
        dispatch(encoder, groups: values.groups, threads: 32)
    }

    func hasFailed(world: Int) -> Bool {
        stepStatus.contents().assumingMemoryBound(to: UInt32.self)[4 * world + 1] != 0
    }

    func makeReadback() throws -> MTLBuffer {
        try ReducedStage.buffer(state.device, "observation readback", words: stateWords + pointWords,
                               storage: .storageModeShared)
    }

    func encodeReadback(world: Int, to destination: MTLBuffer, into command: MTLCommandBuffer) throws {
        if observations.groups > 0 {
            guard let encoder = command.makeComputeCommandEncoder() else { throw SteelMetalRunError.commandEncoderUnavailable }
            evaluateTreeAndMaps(encoder, work: front)
            evaluateSamples(encoder, work: observations, dt: 1, captureStrain: false)
            encoder.endEncoding()
        }
        guard let blit = command.makeBlitCommandEncoder() else { throw SteelMetalRunError.commandEncoderUnavailable }
        blit.copy(from: state, sourceOffset: 4 * world * stateWords, to: destination,
                  destinationOffset: 0, size: 4 * stateWords)
        if pointWords > 0 {
            blit.copy(from: probeResults, sourceOffset: 4 * world * pointWords, to: destination,
                      destinationOffset: 4 * stateWords, size: 4 * pointWords)
        }
        blit.endEncoding()
    }

    func snapshot(world: Int, from buffer: MTLBuffer) -> SteelReducedSnapshot {
        let states = buffer.contents().assumingMemoryBound(to: Float.self)
        let coordinates = Array(UnsafeBufferPointer(start: states, count: asset.header.internalDOFs))
        let f = states + 2 * asset.coordinateCount
        let rotation = simd_quatf(simd_float3x3(columns: (
            SIMD3(f[0], f[3], f[6]), SIMD3(f[1], f[4], f[7]), SIMD3(f[2], f[5], f[8]))))
        let translation = SIMD3(f[9] + f[12], f[10] + f[13], f[11] + f[14])
        let width = 3 * asset.coordinateCount
        let poses = states + stateWords
        var points: [SIMD3<Float>] = [], jacobians: [Float] = []
        for point in 0..<asset.pointCount {
            let sample = poses + point * (3 + width)
            points.append(SIMD3(sample[0], sample[1], sample[2]))
            jacobians.append(contentsOf: UnsafeBufferPointer(start: sample + 3, count: width))
        }
        let substeps = stepStatus.contents().assumingMemoryBound(to: UInt32.self)[world * 4]
        return SteelReducedSnapshot(substeps: substeps, coordinates: coordinates, translation: translation,
                                    rotation: rotation, points: points, pointJacobians: jacobians)
    }
}
