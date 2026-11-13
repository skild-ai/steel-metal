import Foundation
import Metal

/// Physical kinetic drift for supported articulation trees. Forces and impulses
/// act at the current pose; terminal velocity is transported along the solved
/// position path without injecting kinetic energy through a changing inertia.
/// Closed-loop and non-root free joints retain their existing integration.
final class FPGSLinkedFlow {
    let activeArticulations: MTLBuffer
    let activeCount: Int
    let previousProjection: MTLBuffer
    let beginCorrectionPipeline: MTLComputePipelineState
    let warmAcceptancePipeline: MTLComputePipelineState
    let curvatureTargetPipeline: MTLComputePipelineState
    let pipeline: MTLComputePipelineState
    let sharedPipeline: MTLComputePipelineState?
    let predictionPipeline: MTLComputePipelineState
    let sharedPredictionPipeline: MTLComputePipelineState?
    let acceleration, stageCoordinates, stageVelocity: MTLBuffer
    let failed: MTLBuffer
    let suggested: MTLBuffer
    let coordinates: MTLBuffer
    let centroidalTargets: MTLBuffer
    let jointLevels: MTLBuffer

    static func eligibility(_ model: FPGSModel) -> [Bool] {
        let isolated = model.freeRotationFlows
        var owner = [Int](repeating: -1, count: model.bodyCount)
        for j in 0..<model.jointCount { owner[Int(model.jointChild[j])] = Int(model.jointArticulation[j]) }
        let closureOwners = Set((model.closureBodyA + model.closureBodyB).filter { $0 >= 0 }.map { owner[Int($0)] })
        let hasClosureRotors = model.closureArmature.contains { $0 > 0 }
        if model.kineticFlowsDisabled { return Array(repeating: false, count: model.articulationCount) }
        return (0..<model.articulationCount).map { art in
            guard !hasClosureRotors, !closureOwners.contains(art), !isolated[art], model.articulationDofCount[art] > 1 else {
                return false
            }
            let joints = Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1])
            if model.jointType[joints.lowerBound] == FPGSJointType.free.rawValue {
                guard model.centroidalTranslationFlows[art] else { return false }
            }
            guard !joints.contains(where: {
                model.jointType[$0] == FPGSJointType.free.rawValue && model.jointParent[$0] >= 0
            }) else { return false }
            return joints.contains {
                model.jointType[$0] != FPGSJointType.fixed.rawValue
                    && model.jointType[$0] != FPGSJointType.prismatic.rawValue
            }
        }
    }

    init(_ gpu: FPGSMetalSolver) throws {
        let model = gpu.model
        let eligible = Self.eligibility(model)
        let active = eligible.indices.filter { eligible[$0] }
        precondition(!active.isEmpty)
        activeCount = active.count
        let device = gpu.device
        func buffer(_ size: Int, _ name: String) throws -> MTLBuffer {
            guard let result = device.makeBuffer(length: max(size, 4), options: .storageModeShared) else {
                throw FPGSMetalRunError.scratchAllocationFailed(name: name, bytes: size)
            }
            memset(result.contents(), 0, result.length)
            result.label = name
            return result
        }
        let entries = active.flatMap { [UInt32($0), UInt32(model.articulationWorld[$0])] }
        let activeBuffer = try buffer(entries.count * 4, "FPGS kinetic articulation/world pairs")
        entries.withUnsafeBytes { bytes in
            activeBuffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        activeArticulations = activeBuffer
        var levels = [Int32](repeating: 0, count: model.jointCount)
        for j in (0..<model.jointCount).reversed() {
            let parent = Int(model.jointAncestor[j])
            if parent >= 0 { levels[parent] = max(levels[parent], levels[j] + 1) }
        }
        let levelBuffer = try buffer(levels.count * 4, "FPGS kinetic tree levels")
        levels.withUnsafeBytes { bytes in
            levelBuffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        jointLevels = levelBuffer
        let width = active.map { Int(model.articulationDofCount[$0]) }.max()!
        let jointRanges = active.map { Int(model.articulationJointStart[$0])..<Int(model.articulationJointStart[$0 + 1]) }
        let jointCount = jointRanges.map(\.count).max()!
        let coordinateCount = jointRanges.map {
            Int(model.jointQStart[$0.upperBound] - model.jointQStart[$0.lowerBound])
        }.max()!
        let jointWidth = jointRanges.flatMap { $0 }.map {
            Int(model.jointQdStart[$0 + 1] - model.jointQdStart[$0])
        }.max()!
        var source = ""
        for name in ["fpgs", "fpgs_linked_dynamics", "fpgs_linked_flow"] {
            guard let url = Bundle.module.url(forResource: name, withExtension: "metal", subdirectory: "Shaders") else {
                throw NSError(domain: "FPGS", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing \(name).metal resource"])
            }
            source += try String(contentsOf: url, encoding: .utf8) + "\n"
        }
        let options = MTLCompileOptions()
        options.preprocessorMacros = [
            "FPGS_LINKED_FLOW_LIBRARY": 1, "FPGS_LINKED_DOFS": width,
            "FPGS_BLOCK_DOFS": gpu.rowBlockDofs, "FPGS_MAX_ROWS": gpu.maxRows,
            "FPGS_ABA_MAX_JOINTS": jointCount, "FPGS_ABA_MAX_JOINT_DOF": jointWidth,
            "FPGS_FLOW_COORDS": coordinateCount, "FPGS_FLOW_SHARED": 0,
        ].mapValues { NSNumber(value: $0) }
        func makePipeline(_ library: MTLLibrary, predicting: Bool) throws -> MTLComputePipelineState {
            let constants=MTLFunctionConstantValues()
            var predicting=predicting
            constants.setConstantValue(&predicting,type:.bool,index:0)
            let function=try library.makeFunction(name:"fpgs_adaptive_flow",constantValues:constants)
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = function
            descriptor.maxTotalThreadsPerThreadgroup = 32
            return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        }
        let library = try device.makeLibrary(source: source, options: options)
        beginCorrectionPipeline = try device.makeComputePipelineState(function: library.makeFunction(name:"fpgs_begin_contact_correction")!)
        warmAcceptancePipeline = try device.makeComputePipelineState(function: library.makeFunction(name:"fpgs_accept_warm_start")!)
        curvatureTargetPipeline = try device.makeComputePipelineState(function: library.makeFunction(name:"fpgs_update_curvature_targets")!)
        pipeline = try makePipeline(library,predicting:false)
        predictionPipeline = try makePipeline(library,predicting:true)
        options.preprocessorMacros!["FPGS_FLOW_SHARED"] = NSNumber(value: 1)
        // Both layouts execute the same equations. A large articulation must
        // remain supported when its shared workspace exceeds this GPU's limit.
        if let sharedLibrary = try? device.makeLibrary(source: source, options: options),
           let state = try? makePipeline(sharedLibrary,predicting:false),
           let prediction = try? makePipeline(sharedLibrary,predicting:true),
           state.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
           prediction.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength {
            sharedPipeline = state
            sharedPredictionPipeline = prediction
        } else {
            sharedPipeline = nil
            sharedPredictionPipeline = nil
        }
        previousProjection = try buffer(gpu.bRowLambda.length, "FPGS previous projected curvature")
        acceleration = try buffer(gpu.bQd.length, "FPGS kinetic acceleration")
        stageCoordinates = try buffer(gpu.bQ.length, "FPGS kinetic stage coordinates")
        stageVelocity = try buffer(gpu.bQd.length, "FPGS kinetic stage velocity/curvature")
        failed = try buffer(model.articulationCount * 4, "FPGS kinetic failure")
        suggested = try buffer(model.articulationCount * 4, "FPGS kinetic interval")
        coordinates = try buffer(gpu.bQ.length, "FPGS kinetic coordinates")
        centroidalTargets = try buffer(model.articulationCount * 32, "FPGS solved centroidal targets")
    }

    func reset() {
        memset(failed.contents(), 0, failed.length)
        memset(suggested.contents(), 0, suggested.length)
    }

    func encode(_ gpu: FPGSMetalSolver, _ encoder: MTLComputeCommandEncoder,
                _ parameters: FPGSMetalSolver.Params, predictionVelocity: MTLBuffer? = nil) {
        var parameters = parameters, tolerance: Float = 5e-4
        let predicting=parameters.velocityPass==3
        let shared = gpu.solveMode == .colored ? (predicting ? sharedPredictionPipeline : sharedPipeline) : nil
        let selected = shared ?? (predicting ? predictionPipeline : pipeline)
        encoder.setComputePipelineState(selected)
        encoder.setBytes(&parameters, length: MemoryLayout<FPGSMetalSolver.Params>.stride, index: 0)
        for (index, name) in ["topo", "dofParams", "jointXp", "jointXc", "jointAxis",
                              "bodyMass", "bodyInertia", "bodyCom"].enumerated() {
            encoder.setBuffer(gpu.bModel[name]!, offset: 0, index: index + 1)
        }
        for (index, value) in [gpu.bQd, coordinates, parameters.velocityPass == 3 ? (predictionVelocity ?? gpu.bQd) : gpu.bVOut, acceleration, stageCoordinates, stageVelocity, failed, suggested].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 9)
        }
        encoder.setBytes(&tolerance, length: 4, index: 17)
        for (index, value) in [gpu.bQ, gpu.bVSnap, activeArticulations, parameters.velocityPass == 3 ? (predictionVelocity ?? gpu.bQd) : gpu.bVHat,
                              gpu.bRowCount, gpu.bRowBlockMeta].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 18)
        }
        for (index, value) in [gpu.bBodyComWorld, gpu.bJointS, centroidalTargets, jointLevels].enumerated() {
            encoder.setBuffer(value, offset: 0, index: index + 24)
        }
        encoder.setBuffer(gpu.bRowType, offset: 0, index: 28)
        if shared != nil {
            encoder.dispatchThreadgroups(MTLSize(width: activeCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            encoder.dispatchThreads(MTLSize(width: activeCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(32, selected.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
    }

    func beginContactCorrection(_ gpu: FPGSMetalSolver, _ encoder: MTLComputeCommandEncoder,
                          _ parameters: FPGSMetalSolver.Params) {
        var parameters=parameters
        encoder.setComputePipelineState(beginCorrectionPipeline)
        encoder.setBytes(&parameters,length:MemoryLayout<FPGSMetalSolver.Params>.stride,index:0)
        encoder.setBuffer(gpu.bRowCount,offset:0,index:1)
        encoder.setBuffer(gpu.bRowType,offset:0,index:2)
        encoder.dispatchThreadgroups(MTLSize(width:gpu.model.worldCount,height:1,depth:1),
            threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
    }

    func acceptWarmStart(_ gpu: FPGSMetalSolver, _ encoder: MTLComputeCommandEncoder,
                      _ parameters: FPGSMetalSolver.Params, rhs: MTLBuffer? = nil) {
        var parameters = parameters
        encoder.setComputePipelineState(warmAcceptancePipeline)
        encoder.setBytes(&parameters,length:MemoryLayout<FPGSMetalSolver.Params>.stride,index:0)
        for (i,b) in [gpu.bRowBlockMeta,gpu.bRowCount,gpu.bRowJ,gpu.bRowLambda,gpu.bRowType,
                      gpu.bRowMu,gpu.bVHat,gpu.bVOut,rhs ?? gpu.bRowRhsU,gpu.bRowDiag,gpu.bRowSolveAux,gpu.bRowY].enumerated() {
            encoder.setBuffer(b,offset:0,index:i+1)
        }
        encoder.dispatchThreadgroups(MTLSize(width:gpu.model.worldCount,height:1,depth:1),
            threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
    }

    func updateCurvatureTargets(_ gpu: FPGSMetalSolver, _ encoder: MTLComputeCommandEncoder,
                      _ parameters: FPGSMetalSolver.Params, sign: Float) {
        var parameters = parameters, sign = sign
        encoder.setComputePipelineState(curvatureTargetPipeline)
        encoder.setBytes(&parameters,length:MemoryLayout<FPGSMetalSolver.Params>.stride,index:0)
        for (i,b) in [gpu.bRowBlockMeta,gpu.bRowCount,gpu.bRowJ,stageVelocity,gpu.bRowRhs].enumerated() {
            encoder.setBuffer(b,offset:0,index:i+1)
        }
        encoder.setBytes(&sign,length:4,index:6)
        encoder.setBuffer(previousProjection,offset:0,index:7)
        encoder.setBuffer(gpu.bRowType,offset:0,index:8)
        encoder.dispatchThreadgroups(MTLSize(width:gpu.model.worldCount,height:1,depth:1),
            threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
    }

    func predict(_ gpu: FPGSMetalSolver, _ encoder: MTLComputeCommandEncoder,
                 _ parameters: FPGSMetalSolver.Params, velocity: MTLBuffer? = nil) {
        var parameters = parameters
        parameters.velocityPass = 3 // Compute curvature without changing the force velocity.
        encode(gpu, encoder, parameters, predictionVelocity: velocity)
    }
}
