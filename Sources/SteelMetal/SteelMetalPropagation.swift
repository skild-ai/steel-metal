import Foundation
import Metal

/// Metal state of Newton's `articulated_contact_response="propagation"`
/// (see `SteelPropagation.swift` for the formulation and
/// `Shaders/steel_propagation.metal` for the kernels).
final class SteelMetalPropagation {
    let prepare: MTLComputePipelineState
    let solveSerial: MTLComputePipelineState
    let solveColored: MTLComputePipelineState
    let dofJoint, dofParent: MTLBuffer
    let slotBody, ySplit, diagSplit, flagsSplit, k01Split, lambdaStart: MTLBuffer
    let bodyVelocity, bodyList, worldMeta, units, levelStart: MTLBuffer
    let jointShare, bodyMark, artMark, tree: MTLBuffer
    /// Per world: the rows touching each articulation, in row order (prepare kernel).
    let rowsByArticulation: MTLBuffer
    /// Threads per world of the colored sweep.
    let coloredThreads: Int

    init(library: MTLLibrary, device: MTLDevice, model: SteelModel,
         maxRows: Int, rowStride: Int, blockDofs: Int, factorFloats: Int) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw NSError(domain: "Steel", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: "missing propagation kernel \(name)"])
            }
            return try device.makeLabeledPipeline(function)
        }
        prepare = try pipeline("steel_prop_prepare")
        solveSerial = try pipeline("steel_prop_solve_serial")
        solveColored = try pipeline("steel_prop_solve_colored")
        coloredThreads = min(256, solveColored.maxTotalThreadsPerThreadgroup) / 32 * 32
        func buffer(_ name: String, bytes: Int) throws -> MTLBuffer {
            let length = max(bytes, 16)
            guard length <= device.maxBufferLength,
                  let result = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: length)
            }
            memset(result.contents(), 0, length)
            result.label = "Steel propagation \(name)"
            return result
        }
        func ints(_ name: String, _ values: [Int32]) throws -> MTLBuffer {
            let result = try buffer(name, bytes: values.count * 4)
            values.withUnsafeBytes { result.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            return result
        }
        let rows = model.worldCount * maxRows
        dofJoint = try ints("DOF joints", model.dofJoint)
        dofParent = try ints("DOF parents", model.dofParentLocal)
        slotBody = try buffer("slot bodies", bytes: rows * 8)
        ySplit = try buffer("split responses", bytes: rows * rowStride * 4)
        diagSplit = try buffer("split diagonals", bytes: rows * 4)
        flagsSplit = try buffer("split flags", bytes: 2 * rows * 4)
        k01Split = try buffer("split tangent coupling", bytes: rows * 4)
        lambdaStart = try buffer("sweep start impulses", bytes: rows * 4)
        bodyVelocity = try buffer("body velocity copies", bytes: model.bodyCount * blockDofs * 4)
        bodyList = try buffer("body lists", bytes: 2 * rows * 16)
        worldMeta = try buffer("world metadata", bytes: model.worldCount * 16)
        units = try buffer("units", bytes: 2 * rows * 4)
        levelStart = try buffer("levels", bytes: model.worldCount * (maxRows + 2) * 4)
        jointShare = try buffer("joint sharing", bytes: model.jointCount * 4)
        bodyMark = try buffer("body marks", bytes: model.bodyCount * 4)
        artMark = try buffer("articulation marks", bytes: model.articulationCount * 4)
        tree = try buffer("tree factors", bytes: factorFloats * 4)
        let worldDofs = model.dofCount / max(model.worldCount, 1)
        rowsByArticulation = try buffer("rows by articulation",
            bytes: model.worldCount * (worldDofs + 1 + 2 * maxRows) * 4)
    }

    /// Classify the step's rows and form the split responses. Runs once per
    /// step, after the response kernel.
    func encodePrepare(_ gpu: SteelMetalSolver, _ enc: MTLComputeCommandEncoder,
                       bind: () -> Void) {
        let M = { (n: String) in gpu.bModel[n]! }
        enc.setComputePipelineState(prepare)
        bind()
        let buffers: [MTLBuffer] = [
            gpu.bRowCount, gpu.bRowType, gpu.bRowParent, gpu.bRowBlockMeta, gpu.bBodyRowJ,
            M("bodyJoint"), M("jointArticulation"), M("jointAncestor"), M("artLStart"), gpu.bL,
            dofJoint, dofParent, gpu.bRowJ, gpu.bRowY, gpu.bRowDiag,
            slotBody, ySplit, diagSplit, k01Split, bodyList, worldMeta, units, levelStart,
            jointShare, bodyMark, artMark, tree, M("artDofStart"), M("artDofCount"), rowsByArticulation]
        for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
        gpu.dispatch(enc, prepare, threads: gpu.model.worldCount)
    }

    /// One position or velocity pass of the propagation sweep.
    func encodeSolve(_ gpu: SteelMetalSolver, _ enc: MTLComputeCommandEncoder,
                     params: inout SteelMetalSolver.Params, rhs: MTLBuffer, colored: Bool) {
        let pipeline = colored ? solveColored : solveSerial
        enc.setComputePipelineState(pipeline)
        enc.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        let buffers: [MTLBuffer] = [
            gpu.bRowBlockMeta, gpu.bRowCount, gpu.bRowJ, gpu.bRowY, gpu.bRowDiag, rhs,
            gpu.bRowType, gpu.bRowParent, gpu.bRowMu, gpu.bRowLambda, gpu.bVOut,
            gpu.bPatchSupport, gpu.bRowSolveAux, gpu.bRowRest, gpu.bPatchFrictionAnchor,
            slotBody, ySplit, diagSplit, flagsSplit, k01Split, lambdaStart, bodyVelocity,
            bodyList, worldMeta, units, levelStart, rowsByArticulation, gpu.bModel["dofArticulation"]!]
        for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
        enc.dispatchThreadgroups(
            MTLSize(width: gpu.model.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: colored ? coloredThreads : 32, height: 1, depth: 1))
    }
}
