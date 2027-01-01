// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver
import simd

func steelMaxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    guard a.count == b.count else { return .infinity }
    var m: Float = 0
    for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if !d.isFinite { return .infinity }
        if d > m { m = d }
    }
    return m
}

/// Produce a deterministic non-trivial perturbed state with distinct per-world variations so
/// multi-world differential checks exercise cross-lane SIMD isolation as well as kinematics/drives.
func steelMakePerturbedState(model: SteelModel) -> SteelState {
    var st = SteelState(model: model)
    for j in 0..<model.jointCount {
        let jt = SteelJointType(rawValue: model.jointType[j]) ?? .revolute
        let art = Int(model.jointArticulation[j])
        let world = art >= 0 && art < model.articulationWorld.count ? Int(model.articulationWorld[art]) : 0
        let wScale: Float = 1.0 + 0.17 * Float(world % 5)
        let wSign: Float = (world % 2 == 0) ? 1.0 : -1.0
        let qs = Int(model.jointQStart[j])
        let ds = Int(model.jointQdStart[j])
        let de = Int(model.jointQdStart[j + 1])
        switch jt {
        case .revolute, .prismatic, .d6:
            for k in 0..<(de - ds) {
                let even = (j + k + world) % 2 == 0
                let s: Float = (even ? 1.0 : -1.0) * wSign * wScale
                st.q[qs + k] += (even ? 0.08 : 0.06) * s
                st.qd[ds + k] += (even ? 0.25 : 0.20) * s
                st.targetPos[ds + k] += (even ? 0.18 : 0.14) * s
                st.targetVel[ds + k] += (even ? 0.30 : 0.22) * s
                st.appliedTau[ds + k] = (even ? 0.15 : 0.10) * s
            }
        case .free:
            st.q[qs + 2] += 0.05 * wScale
            st.qd[ds + 0] += 0.15 * wSign * wScale
            st.qd[ds + 4] += 0.20 * wSign * wScale
        case .ball:
            st.qd[ds + 0] += 0.12 * wSign * wScale
            st.qd[ds + 1] -= 0.10 * wSign * wScale
            st.targetVel[ds + 0] += 0.15 * wSign * wScale
            st.targetVel[ds + 1] -= 0.12 * wSign * wScale
        case .fixed, .cable:
            break
        }
    }
    return st
}

private func readBufferFloats(_ buffer: MTLBuffer, count: Int) -> [Float]? {
    guard count >= 0 else { return nil }
    if count == 0 { return [] }
    let available = buffer.length / MemoryLayout<Float>.stride
    guard count <= available else { return nil }
    let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: ptr, count: count))
}

private func maxFactorDiff(
    refL: MTLBuffer,
    testL: MTLBuffer,
    artLStart: [Int],
    artDofCount: [Int32]
) -> Float {
    let refPtr = refL.contents().assumingMemoryBound(to: Float.self)
    let testPtr = testL.contents().assumingMemoryBound(to: Float.self)
    let refCap = refL.length / MemoryLayout<Float>.stride
    let testCap = testL.length / MemoryLayout<Float>.stride
    guard artLStart.count == artDofCount.count else { return .infinity }
    var worst: Float = 0
    for a in 0..<artDofCount.count {
        let base = artLStart[a]
        let n = Int(artDofCount[a])
        guard base >= 0, base + n * n <= refCap, base + n * n <= testCap else {
            return .infinity
        }
        for r in 0..<n {
            for c in 0...r {
                let idx = base + r * n + c
                let aVal = refPtr[idx]
                let bVal = testPtr[idx]
                if !aVal.isFinite || !bVal.isFinite { return .infinity }
                let scale = max(Float(1), max(abs(aVal), abs(bVal)))
                let d = abs(aVal - bVal) / scale
                if d > worst { worst = d }
            }
        }
    }
    return worst
}

/// Differentially verify a compiled full-step GPU kernel against `SteelCPUSolver` across `steps`
/// substeps on both default and perturbed initial states.
func steelVerifyCompiledFullStep(
    device: MTLDevice,
    queue: MTLCommandQueue,
    pipeline: MTLComputePipelineState,
    singleModel: SteelModel,
    cpuRef: SteelCPUSolver,
    dt: Float,
    steps: Int
) throws -> Float {
    let nq = singleModel.coordCount
    let nd = singleModel.dofCount
    let verifySteps = max(1, steps)
    let verifyDT: Float = (dt.isFinite && dt > 0) ? dt : (1.0 / 240.0)
    guard nq > 0, nd > 0 else { return .infinity }
    var worst: Float = 0

    let testStates: [SteelState] = [
        SteelState(model: singleModel),
        steelMakePerturbedState(model: singleModel),
    ]
    for st0 in testStates {
        guard st0.q.count == nq, st0.qd.count == nd else { return .infinity }
        cpuRef.resetHistory()
        var cpuState = st0
        for _ in 0..<verifySteps {
            try cpuRef.stepChecked(&cpuState, dt: verifyDT)
        }

        guard let bQ = device.makeBuffer(
                bytes: st0.q, length: nq * MemoryLayout<Float>.stride, options: .storageModeShared),
              let bQd = device.makeBuffer(
                bytes: st0.qd, length: nd * MemoryLayout<Float>.stride, options: .storageModeShared)
        else {
            return .infinity
        }
        var packedCtrl = [Float](repeating: 0, count: 3 * nd)
        for i in 0..<nd {
            packedCtrl[i] = st0.targetPos[i]
            packedCtrl[nd + i] = st0.targetVel[i]
            packedCtrl[2 * nd + i] = st0.appliedTau[i]
        }
        let lamStride = max(1, max(steelMaxFullStepRowsPerWorld(singleModel: singleModel, options: cpuRef.options), nd))
        var zeroLam = [Float](repeating: 0, count: lamStride)
        guard let bCtrl = device.makeBuffer(
                bytes: packedCtrl,
                length: packedCtrl.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
              let bPosLam = device.makeBuffer(
                bytes: &zeroLam,
                length: lamStride * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        else {
            return .infinity
        }

        // Dispatch one substep at a time when verifySteps > 1 so cross-dispatch drive warm-start
        // persistence through bPositionLambda is verified alongside substep dynamics/PGS parity.
        for _ in 0..<verifySteps {
            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                return .infinity
            }
            var params = SteelBakedStepParamsGPU(
                worldCount: 1,
                substeps: 1,
                ctrlPerWorld: 1,
                dt: verifyDT,
                gx: cpuRef.gravity.x,
                gy: cpuRef.gravity.y,
                gz: cpuRef.gravity.z,
                iterations: UInt32(cpuRef.options.iterations),
                lamStride: UInt32(lamStride))
            enc.setComputePipelineState(pipeline)
            enc.setBytes(&params, length: MemoryLayout<SteelBakedStepParamsGPU>.stride, index: 0)
            enc.setBuffer(bQ, offset: 0, index: 1)
            enc.setBuffer(bQd, offset: 0, index: 2)
            enc.setBuffer(bCtrl, offset: 0, index: 3)
            enc.setBuffer(bPosLam, offset: 0, index: 4)
            enc.dispatchThreads(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return .infinity }
        }

        let gpuQ = Array(UnsafeBufferPointer(
            start: bQ.contents().assumingMemoryBound(to: Float.self), count: nq))
        let gpuQd = Array(UnsafeBufferPointer(
            start: bQd.contents().assumingMemoryBound(to: Float.self), count: nd))
        worst = max(worst, steelMaxAbsDiff(gpuQ, cpuState.q), steelMaxAbsDiff(gpuQd, cpuState.qd))
    }
    return worst
}

/// Differentially verify any combination of compiled dynamics encoder, static-tree sparse
/// `steel_response`, and lane-tuned `steel_gs_solve` against an unspecialized `SteelMetalSolver`.
///
/// When `gsSolveSpec` is non-nil, verification runs on `max(1, 32 / gsSolveSpec.worldLanes)` worlds
/// with distinct per-world states to validate cross-lane `simd_shuffle_xor` isolation across worlds
/// sharing one SIMDgroup.
func steelVerifyCompiledDynamicsAndConstraints(
    solver: SteelMetalSolver,
    singleModel: SteelModel,
    dt: Float,
    steps: Int,
    encoder: (any SteelMetalDynamicsEncoder)?,
    sparseResponseHeader: String,
    gsSolveSpec: SteelMetalCompiledGsSolve?
) throws -> Float {
    guard encoder != nil || !sparseResponseHeader.isEmpty || gsSolveSpec != nil else {
        return .infinity
    }
    let verifySteps = max(1, steps)
    let verifyDT: Float = (dt.isFinite && dt > 0) ? dt : (1.0 / 240.0)
    let verifyWorlds = gsSolveSpec.map { max(1, 32 / max($0.worldLanes, 1)) } ?? 1

    let verifyModel: SteelModel
    if verifyWorlds == 1 {
        verifyModel = singleModel
    } else {
        guard let multi = steelExtractWorldPrefixModel(from: solver.model, worlds: verifyWorlds),
              multi.worldCount == verifyWorlds
        else {
            return .infinity
        }
        verifyModel = multi
    }

    let solverOptions = solver.options
    let verifyConfig = SteelSolverConfiguration(
        solveMode: solver.configuration.solveMode,
        articulatedContactResponse: solver.articulatedContactResponse)
    // Size the scratch verification solver so an intentionally tiny runtime `maxRowsPerWorld`
    // (tested for RowCapacityError during stepping) does not abort differential verification
    // inside `compile()`. The real solver retains its exact user-specified `capacity`.
    let minVerifyRows = max(
        solver.capacity.maxRowsPerWorld,
        max(steelMaxFullStepRowsPerWorld(singleModel: singleModel, options: solverOptions), 64))
    let verifyCapacity = (minVerifyRows == solver.capacity.maxRowsPerWorld)
        ? solver.capacity
        : SteelCapacity(
            maxRowsPerWorld: minVerifyRows,
            maxContactPairsPerWorld: max(solver.capacity.maxContactPairsPerWorld, 32),
            constraintFamilies: solver.capacity.constraintFamilies)
    let refMetal = try SteelMetalSolver(
        model: verifyModel,
        options: solverOptions,
        configuration: verifyConfig,
        capacity: verifyCapacity,
        device: solver.device,
        contactStorage: .compatible)
    let testMetal = try SteelMetalSolver(
        model: verifyModel,
        options: solverOptions,
        configuration: verifyConfig,
        capacity: verifyCapacity,
        device: solver.device,
        contactStorage: .compatible)
    refMetal.gravity = solver.gravity
    testMetal.gravity = solver.gravity

    let testProfile = testMetal.compilationProfile
    var testRespPso: MTLComputePipelineState? = nil
    var testGsSpec: SteelMetalCompiledGsSolve? = nil
    if !sparseResponseHeader.isEmpty || gsSolveSpec != nil {
        let lib: MTLLibrary
        do {
            guard let built = try testMetal.makeSpecializedConstraintLibrary(
                extraHeader: sparseResponseHeader,
                worldLanesOverride: gsSolveSpec?.worldLanes,
                deviceSolveLambdasOverride: gsSolveSpec.map { $0.cooperativeLambdaBytes == 0 }
            ) else {
                return .infinity
            }
            lib = built
        } catch {
            return .infinity
        }
        if !sparseResponseHeader.isEmpty {
            guard let fn = lib.makeFunction(name: "steel_response") else {
                return .infinity
            }
            do {
                testRespPso = try solver.device.makeComputePipelineState(function: fn)
            } catch {
                return .infinity
            }
        }
        if let gsSpec = gsSolveSpec {
            guard let fn = lib.makeFunction(name: "steel_gs_solve") else {
                return .infinity
            }
            let pso: MTLComputePipelineState
            do {
                pso = try solver.device.makeComputePipelineState(function: fn)
            } catch {
                return .infinity
            }
            let verifyLamBytes = (gsSpec.cooperativeLambdaBytes == 0)
                ? 0
                : verifyCapacity.maxRowsPerWorld * MemoryLayout<Float>.stride
            guard steelValidateGsSolvePipeline(
                pso,
                device: solver.device,
                maxWorldDofs: testProfile.maxWorldDofs,
                closureScratchBytes: testProfile.closureScratchBytes,
                worldLanes: gsSpec.worldLanes,
                cooperativeLambdaBytes: verifyLamBytes)
            else {
                return .infinity
            }
            testGsSpec = SteelMetalCompiledGsSolve(
                label: gsSpec.label,
                pipeline: pso,
                worldLanes: gsSpec.worldLanes,
                cooperativeLambdaBytes: verifyLamBytes)
        }
    }

    testMetal.specializationHooks = SteelMetalSpecializationHooks(
        dynamicsEncoder: encoder,
        responsePipeline: testRespPso,
        gsSolveSpecialization: testGsSpec,
        expectedModelRevision: testMetal.currentModelRevision,
        expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: solverOptions),
        expectedConstraintOptions: SteelMetalConstraintOptionsStamp(options: solverOptions))

    var worst: Float = 0
    for st0 in [SteelState(model: verifyModel), steelMakePerturbedState(model: verifyModel)] {
        refMetal.upload(st0, resetSolverHistory: true)
        testMetal.upload(st0, resetSolverHistory: true)
        try refMetal.run(steps: verifySteps, dt: verifyDT)
        try testMetal.run(steps: verifySteps, dt: verifyDT)
        if encoder != nil && !testMetal.lastStepUsedSpecializedDynamics {
            return .infinity
        }
        if testRespPso != nil && !testMetal.lastStepUsedSpecializedResponse {
            return .infinity
        }
        if testGsSpec != nil && !testMetal.lastStepUsedSpecializedGsSolve {
            return .infinity
        }

        var refOut = st0
        var testOut = st0
        refMetal.download(into: &refOut)
        testMetal.download(into: &testOut)

        let bodyQCount = verifyModel.bodyCount * 8
        let bodyComCount = verifyModel.bodyCount * 4
        let artOriginCount = verifyModel.articulationCount * 4
        let jointSCount = verifyModel.dofCount * 6
        let dofCount = verifyModel.dofCount
        let bodySpeedCount = verifyModel.bodyCount * (testProfile.predictsContacts ? 7 : 1)

        guard let refBodyQ = readBufferFloats(refMetal.bBodyQ, count: bodyQCount),
              let testBodyQ = readBufferFloats(testMetal.bBodyQ, count: bodyQCount),
              let refBodyCom = readBufferFloats(refMetal.bBodyComWorld, count: bodyComCount),
              let testBodyCom = readBufferFloats(testMetal.bBodyComWorld, count: bodyComCount),
              let refArtOrigin = readBufferFloats(refMetal.bArtOrigin, count: artOriginCount),
              let testArtOrigin = readBufferFloats(testMetal.bArtOrigin, count: artOriginCount),
              let refJointS = readBufferFloats(refMetal.bJointS, count: jointSCount),
              let testJointS = readBufferFloats(testMetal.bJointS, count: jointSCount),
              let refQdWork = readBufferFloats(refMetal.bQdWork, count: dofCount),
              let testQdWork = readBufferFloats(testMetal.bQdWork, count: dofCount),
              let refVHat = readBufferFloats(refMetal.bVHat, count: dofCount),
              let testVHat = readBufferFloats(testMetal.bVHat, count: dofCount),
              let refBodySpeed = readBufferFloats(refMetal.bBodySpeed, count: bodySpeedCount),
              let testBodySpeed = readBufferFloats(testMetal.bBodySpeed, count: bodySpeedCount)
        else {
            return .infinity
        }
        let lDiff = maxFactorDiff(
            refL: refMetal.bL,
            testL: testMetal.bL,
            artLStart: refMetal.artLStartHost,
            artDofCount: verifyModel.articulationDofCount)

        worst = max(
            worst,
            steelMaxAbsDiff(refOut.q, testOut.q),
            steelMaxAbsDiff(refOut.qd, testOut.qd),
            steelMaxAbsDiff(refBodyQ, testBodyQ),
            steelMaxAbsDiff(refBodyCom, testBodyCom),
            steelMaxAbsDiff(refArtOrigin, testArtOrigin),
            steelMaxAbsDiff(refJointS, testJointS),
            steelMaxAbsDiff(refQdWork, testQdWork),
            steelMaxAbsDiff(refVHat, testVHat),
            steelMaxAbsDiff(refBodySpeed, testBodySpeed),
            lDiff)
    }
    return worst
}
