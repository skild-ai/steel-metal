// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// Physical kinetic drift for supported articulation trees. Forces and impulses
/// act at the current pose; terminal velocity is transported along the solved
/// position path without injecting kinetic energy through a changing inertia.
/// Closed-loop and non-root free joints retain their existing integration.
final class SteelLinkedFlow {
    let activeArticulations: MTLBuffer
    let activeCount, responseWidth: Int
    let previousProjection: MTLBuffer
    let beginCorrectionPipeline: MTLComputePipelineState
    let warmAcceptancePipeline: MTLComputePipelineState
    let curvatureTargetPipeline: MTLComputePipelineState
    let pipeline: MTLComputePipelineState
    let predictionPipeline: MTLComputePipelineState
    let acceleration, stageCoordinates, stageVelocity: MTLBuffer
    let failed: MTLBuffer
    let suggested: MTLBuffer
    private let tangentLibrary: () throws -> MTLLibrary
    private var tangent, splitTangent: SteelLinkedFlowDifferential?

    func differential(for solver: SteelMetalSolver, separateClocks: Bool = false) throws -> SteelLinkedFlowDifferential {
        if let existing = separateClocks ? splitTangent : tangent { return existing }
        let library = try tangentLibrary()
        let response = try SteelLinkedFlowDifferential(solver: solver, library: library, separateClocks:separateClocks)
        if separateClocks { splitTangent = response } else { tangent = response }
        return response
    }

    let coordinates: MTLBuffer
    let centroidalTargets: MTLBuffer

    static func eligibility(_ model: SteelModel) -> [Bool] {
        let isolated = model.freeRotationFlows
        var owner = [Int](repeating: -1, count: model.bodyCount)
        for j in 0..<model.jointCount { owner[Int(model.jointChild[j])] = Int(model.jointArticulation[j]) }
        let closureOwners = Set((model.closureBodyA + model.closureBodyB).filter { $0 >= 0 }.map { owner[Int($0)] })
        let hasClosureRotors = model.closureArmature.contains { $0 > 0 }
        if model.kineticFlowsDisabled { return Array(repeating: false, count: model.articulationCount) }
        return (0..<model.articulationCount).map { art in
            guard !hasClosureRotors, !closureOwners.contains(art), !isolated[art], model.articulationDofCount[art] > 1
            else {
                return false
            }
            let joints = Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1])
            guard !joints.contains(where: model.jointIsPrescribed) else { return false }
            let ds = Int(model.articulationDofStart[art])
            let de = ds + Int(model.articulationDofCount[art])
            guard !model.jointFrictionLoadCoefficient[ds..<de].contains(where: { $0 > 0 }) else { return false }
            if model.jointType[joints.lowerBound] == SteelJointType.free.rawValue {
                guard model.centroidalTranslationFlows[art] else { return false }
            }
            guard
                !joints.contains(where: {
                    let type = SteelJointType(rawValue: model.jointType[$0])
                    return type == .d6 || (type == .free && model.jointParent[$0] >= 0)
                })
            else { return false }
            return joints.contains {
                model.jointType[$0] != SteelJointType.fixed.rawValue
                    && model.jointType[$0] != SteelJointType.prismatic.rawValue
            }
        }
    }

    init(_ gpu: SteelMetalSolver) throws {
        let model = gpu.model
        let eligible = Self.eligibility(model)
        let active = eligible.indices.filter { eligible[$0] }
        precondition(!active.isEmpty)
        activeCount = active.count
        let device = gpu.device
        func buffer(_ size: Int, _ name: String) throws -> MTLBuffer {
            guard let result = device.makeBuffer(length: max(size, 4), options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: size)
            }
            memset(result.contents(), 0, result.length)
            result.label = name
            return result
        }
        let entries = active.flatMap { [UInt32($0), UInt32(model.articulationWorld[$0])] }
        let activeBuffer = try buffer(entries.count * 4, "Steel kinetic articulation/world pairs")
        entries.withUnsafeBytes { bytes in
            activeBuffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        activeArticulations = activeBuffer
        let width = active.map { Int(model.articulationDofCount[$0]) }.max()!
        responseWidth = width
        let jointRanges = active.map {
            Int(model.articulationJointStart[$0])..<Int(model.articulationJointStart[$0 + 1])
        }
        let jointCount = jointRanges.map(\.count).max()!
        let coordinateCount = jointRanges.map {
            Int(model.jointQStart[$0.upperBound] - model.jointQStart[$0.lowerBound])
        }.max()!
        let jointWidth = jointRanges.flatMap { $0 }.map {
            Int(model.jointQdStart[$0 + 1] - model.jointQdStart[$0])
        }.max()!
        let centroidal = model.centroidalTranslationFlows
        let centroidalWidth =
            centroidal.indices.filter { centroidal[$0] }.map {
                Int(model.articulationJointStart[$0 + 1] - model.articulationJointStart[$0])
            }.max() ?? 1
        let parameters = [
            "STEEL_CENTROIDAL_JOINTS": centroidalWidth,
            "STEEL_HAS_BODY_DAMPING": gpu.hasBodyDamping ? 1 : 0,
            "STEEL_LINKED_FLOW_LIBRARY": 1, "STEEL_LINKED_DOFS": width,
            "STEEL_BLOCK_DOFS": gpu.rowBlockDofs, "STEEL_MAX_ROWS": gpu.maxRows,
            "STEEL_ABA_MAX_JOINTS": jointCount, "STEEL_ABA_MAX_JOINT_DOF": jointWidth,
            "STEEL_FLOW_COORDS": coordinateCount,
        ]
        func library(differentiating: Bool) throws -> MTLLibrary {
            let names = ["Shared/SerialContactState", "Serial/Solver"]
                + (differentiating ? ["Shared/GyroscopicVelocity","Shared/FreeRotation","Shared/KineticDifferential"] : [])
                + ["Serial/LinkedDynamics", "Serial/LinkedFlow"]
                + (differentiating ? ["Serial/LinkedFlowDifferential"] : [])
            let source = try names.map { try SteelShaderResources.source($0) }.joined(separator: "\n")
            var definitions = parameters
            definitions["STEEL_FLOW_DIFFERENTIAL"] = differentiating ? 1 : 0
            let options = MTLCompileOptions()
            options.languageVersion = .version3_1
            options.preprocessorMacros = definitions.mapValues { NSNumber(value: $0) }
            return try SteelShaderResources.library(device: device, source: source, options: options)
        }
        tangentLibrary = { try library(differentiating: true) }
        func makePipeline(_ library: MTLLibrary, predicting: Bool) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var predicting = predicting
            constants.setConstantValue(&predicting, type: .bool, index: 0)
            let function = try library.makeFunction(name: "steel_adaptive_flow", constantValues: constants)
            return try device.makeLabeledPipeline(
                function, variant: predicting ? "predict" : nil,
                maxTotalThreadsPerThreadgroup: 32)
        }
        let library = try library(differentiating: false)
        beginCorrectionPipeline = try device.makeLabeledPipeline(
            library.makeFunction(name: "steel_begin_contact_correction")!)
        warmAcceptancePipeline = try device.makeLabeledPipeline(library.makeFunction(name: "steel_accept_warm_start")!)
        curvatureTargetPipeline = try device.makeLabeledPipeline(
            library.makeFunction(name: "steel_update_curvature_targets")!)
        pipeline = try makePipeline(library, predicting: false)
        predictionPipeline = try makePipeline(library, predicting: true)
        previousProjection = try buffer(gpu.bRowLambda.length, "Steel previous projected curvature")
        acceleration = try buffer(gpu.bQd.length, "Steel kinetic acceleration")
        stageCoordinates = try buffer(gpu.bQ.length, "Steel kinetic stage coordinates")
        stageVelocity = try buffer(gpu.bQd.length, "Steel kinetic stage velocity/curvature")
        failed = try buffer(model.articulationCount * 4, "Steel kinetic failure")
        suggested = try buffer(model.articulationCount * 4, "Steel kinetic interval")
        coordinates = try buffer(gpu.bQ.length, "Steel kinetic coordinates")
        centroidalTargets = try buffer(model.articulationCount * 32, "Steel solved centroidal targets")
    }

    func reset() {
        memset(failed.contents(), 0, failed.length)
        memset(suggested.contents(), 0, suggested.length)
    }

    func encode(
        _ gpu: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder,
        _ parameters: SteelMetalSolver.Params, predictionVelocity: MTLBuffer? = nil
    ) {
        var parameters = parameters, tolerance: Float = 5e-4
        let predicting = parameters.velocityPass == 3
        let selected = predicting ? predictionPipeline : pipeline
        encoder.setComputePipelineState(selected)
        encoder.setBytes(&parameters, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (index, name) in [
            "topo", "dofParams", "jointXp", "jointXc", "jointAxis",
            "bodyMass", "bodyInertia", "bodyCom",
        ].enumerated() {
            encoder.setBuffer(gpu.bModel[name]!, offset: 0, index: index + 1)
        }
        for (index, value) in [
            gpu.bQd, coordinates, parameters.velocityPass == 3 ? (predictionVelocity ?? gpu.bQd) : gpu.bVOut,
            acceleration, stageCoordinates, stageVelocity, failed, suggested,
        ].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 9)
        }
        encoder.setBytes(&tolerance, length: 4, index: 17)
        for (index, value) in [
            gpu.bQ, gpu.bVSnap, activeArticulations,
            parameters.velocityPass == 3 ? (predictionVelocity ?? gpu.bQd) : gpu.bVHat,
            gpu.bRowCount, gpu.bRowBlockMeta,
        ].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 18)
        }
        for (index, value) in [gpu.bBodyComWorld, gpu.bJointS, centroidalTargets].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 24)
        }
        encoder.setBuffer(gpu.bRowType, offset: 0, index: 28)
        encoder.dispatchThreads(
            MTLSize(width: activeCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(32, selected.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    func beginContactCorrection(
        _ gpu: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder,
        _ parameters: SteelMetalSolver.Params
    ) {
        var parameters = parameters
        encoder.setComputePipelineState(beginCorrectionPipeline)
        encoder.setBytes(&parameters, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        encoder.setBuffer(gpu.bRowCount, offset: 0, index: 1)
        encoder.setBuffer(gpu.bRowType, offset: 0, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func acceptWarmStart(
        _ gpu: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder,
        _ parameters: SteelMetalSolver.Params, rhs: MTLBuffer? = nil,
        recorded: (MTLComputePipelineState, MTLBuffer)? = nil
    ) {
        var parameters = parameters
        encoder.setComputePipelineState(recorded?.0 ?? warmAcceptancePipeline)
        if let recorded { encoder.setBuffer(recorded.1, offset: 0, index: 13) }
        encoder.setBytes(&parameters, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [
            gpu.bRowBlockMeta, gpu.bRowCount, gpu.bRowJ, gpu.bRowLambda, gpu.bRowType,
            gpu.bRowMu, gpu.bVHat, gpu.bVOut, rhs ?? gpu.bRowRhsU, gpu.bRowDiag, gpu.bRowSolveAux, gpu.bRowY,
        ].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func updateCurvatureTargets(
        _ gpu: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder,
        _ parameters: SteelMetalSolver.Params, sign: Float
    ) {
        var parameters = parameters, sign = sign
        encoder.setComputePipelineState(curvatureTargetPipeline)
        encoder.setBytes(&parameters, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [gpu.bRowBlockMeta, gpu.bRowCount, gpu.bRowJ, stageVelocity, gpu.bRowRhs].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        encoder.setBytes(&sign, length: 4, index: 6)
        encoder.setBuffer(previousProjection, offset: 0, index: 7)
        encoder.setBuffer(gpu.bRowType, offset: 0, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func predict(
        _ gpu: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder,
        _ parameters: SteelMetalSolver.Params, velocity: MTLBuffer? = nil
    ) {
        var parameters = parameters
        parameters.velocityPass = 3  // Compute curvature without changing the force velocity.
        encode(gpu, encoder, parameters, predictionVelocity: velocity)
    }
}
