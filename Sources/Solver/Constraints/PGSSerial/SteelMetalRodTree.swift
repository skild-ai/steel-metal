// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// O(N) Featherstone ABA rod-tree dynamics, body-twist response, and propagation solve
/// for cable/rod worlds on Metal (`Shaders/Serial/RodTree.metal`).
final class SteelMetalRodTree {
    static let collectThreadsPerTG = 128

    let fk: MTLComputePipelineState
    let prep: MTLComputePipelineState
    let dynamics: MTLComputePipelineState
    let chunksFwd: MTLComputePipelineState
    let collectContacts: MTLComputePipelineState
    let collectMimics: MTLComputePipelineState
    let response: MTLComputePipelineState
    let solve: MTLComputePipelineState
    let integrate: MTLComputePipelineState

    let device: MTLDevice
    let bRecords: MTLBuffer          // jointCount * 148 + totalChunks * 36 floats (B, L, W, Q, e; tail = chunkB)
    let bChunkMeta: MTLBuffer        // packed chunk metadata (worldChunkStart, artChunkRange, chunkDescs, jointChunk)
    let bAbaAccum: MTLBuffer         // bodyCount * 48 floats
    let bBodyTwists: MTLBuffer       // bodyCount * 6 floats (v0 during solve)
    let bJointTau: MTLBuffer         // dofCount floats
    let bJointMmat: MTLBuffer        // jointCount * 36 floats
    let bBodyRespSplit: MTLBuffer    // bodyCount * 36 floats
    let bBodyImpulses: MTLBuffer     // bodyCount * 6 floats (device fallback)
    let bBodyExtra: MTLBuffer        // bodyCount * 24 floats (p_extra, p_total, d_total/vExact, v0_fallback)
    let bArtDynState: MTLBuffer      // articulationCount * uint4 (skipped, lastDtBits, qHash, carriedOk)
    let bJointRotP: MTLBuffer        // jointCount * float4
    let bBodySelfInertia: MTLBuffer  // bodyCount * 2 float4 (m, Iw sym)
    let bBodyTopoFlags: MTLBuffer    // bodyCount * Int32 (bit0: needsBwdAccum, bit1: needsFwdSave)
    let bJointShare: MTLBuffer       // jointCount floats (weighted split share)
    let bBodyContactMark: MTLBuffer  // bodyCount uints (bit0=contact, bit1=closure/mimic, bits2..31=pen_q)
    let bBodySplit: MTLBuffer        // bodyCount float2s (x=prev activity, y=urgency weight w_b)
    let bArtTouched: MTLBuffer       // articulationCount ints
    let bArtMaxActiveJ: MTLBuffer    // articulationCount ints
    let bArtWorldStart: MTLBuffer    // (worldCount + 1) ints
    let bUnits: MTLBuffer            // worldCount * maxUnitsPerWorld * 112 bytes
    let bUnitResp: MTLBuffer         // worldCount * maxUnitsPerWorld * 144 bytes (precomputed y = R * J)
    let bUnitMomentum: MTLBuffer     // worldCount * maxUnitsPerWorld * 32 bytes (xPrev, yPrev float4)
    let bBodyUnitHead: MTLBuffer     // bodyCount ints (-1 = empty)
    let bUnitNext: MTLBuffer         // worldCount * maxUnitsPerWorld ints
    let bTwoBodyUnits: MTLBuffer     // worldCount * maxUnitsPerWorld ints
    let bWorldCounts: MTLBuffer      // worldCount int4s (x=twoBody, y=closureRows, z=warmCount, w=mimicRows)
    let bWorldBodyStart: MTLBuffer   // (worldCount + 1) ints
    let bClosureRows: MTLBuffer      // worldCount * maxClosureRowsPerWorld * 128 bytes
    let bWarmBank: MTLBuffer         // worldCount * maxUnitsPerWorld * 48 bytes (sparse-capable)
    let bMimicSpecs: MTLBuffer       // enabled RodMimicSpec entries packed by world (32 bytes each)
    let bMimicWorldStart: MTLBuffer  // (worldCount + 1) ints
    let bMimicRows: MTLBuffer        // worldCount * maxMimicsPerWorld * 272 bytes
    let worldCount: Int
    let maxUnitsPerWorld: UInt32
    let maxClosureRowsPerWorld: UInt32
    let maxMimicsPerWorld: UInt32
    let hasClosures: Bool
    let hasMimics: Bool
    let useChunks: Bool
    let totalChunks: Int
    let solveSimdsPerWorld: UInt32
    let solveTGBytes: Int
    let chunksFwdTGBytes: Int

    static func unsupportedRuntimeOptionReason(_ options: SteelOptions) -> String? {
        if options.velocityIterations > 0 {
            return "RodTree fast path does not support velocityIterations > 0"
        }
        return nil
    }

    static func isEligible(
        model: SteelModel,
        options: SteelOptions,
        response: SteelArticulatedContactResponse,
        observables: SteelObservables
    ) -> Bool {
        guard response == .propagation,
              model.jointType.contains(SteelJointType.cable.rawValue),
              observables.isEmpty,
              !model.hasContactTorsion,
              !model.hasContactAdhesion,
              model.kinematicRotations.isEmpty,
              unsupportedRuntimeOptionReason(options) == nil,
              model.groundRestitution == 0,
              !model.bodyRestitution.contains(where: { $0 > 0 }),
              !model.staticRestitution.contains(where: { $0 > 0 }),
              !SteelMetalSolver.hasFreeAngularMaterials(model: model, options: options),
              !model.jointFriction.contains(where: { $0 > 0 }),
              !model.jointFrictionLoadCoefficient.contains(where: { $0 > 0 }),
              !model.velocityLimit.contains(where: { $0 > 0 && $0.isFinite })
        else { return false }
        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints {
                guard mimic.enabled else { continue }
                guard mimic.offset.isFinite, mimic.scale.isFinite,
                      owners.indices.contains(mimic.followerDof),
                      owners.indices.contains(mimic.leaderDof),
                      mimic.followerDof != mimic.leaderDof
                else { return false }
                let jF = Int(owners[mimic.followerDof])
                let jL = Int(owners[mimic.leaderDof])
                let tF = model.jointType[jF]
                let tL = model.jointType[jL]
                let scalar1F = (tF == SteelJointType.revolute.rawValue || tF == SteelJointType.prismatic.rawValue)
                let scalar1L = (tL == SteelJointType.revolute.rawValue || tL == SteelJointType.prismatic.rawValue)
                guard scalar1F, scalar1L,
                      model.articulationWorld[Int(model.jointArticulation[jF])]
                          == model.articulationWorld[Int(model.jointArticulation[jL])]
                else { return false }
            }
        }
        for c in 0..<model.closureBodyA.count {
            let isCable = c < model.closureIsCable.count && model.closureIsCable[c] != 0
            let hinge = !isCable && c < model.closureHingeAxisA.count && model.closureHingeAxisA[c] != .zero
            let lockRot = c < model.closureLockRotation.count ? model.closureLockRotation[c] : 0
            let damp = c < model.closureDamping.count ? model.closureDamping[c] : 0
            let arm = c < model.closureArmature.count ? model.closureArmature[c] : 0
            let frac = c < model.closureFracture.count ? model.closureFracture[c] : .infinity
            guard !hinge,
                  (isCable || ((lockRot == 0 || lockRot == 1) && damp == 0 && arm == 0)),
                  (!frac.isFinite || frac < 0)
            else { return false }
        }
        for j in 0..<model.jointType.count {
            let t = model.jointType[j]
            guard t == SteelJointType.cable.rawValue
                    || t == SteelJointType.free.rawValue
                    || t == SteelJointType.fixed.rawValue
                    || t == SteelJointType.ball.rawValue
                    || t == SteelJointType.revolute.rawValue
                    || t == SteelJointType.prismatic.rawValue
                    || t == SteelJointType.d6.rawValue
            else { return false }
            if t == SteelJointType.ball.rawValue || t == SteelJointType.free.rawValue {
                let ds = Int(model.jointQdStart[j])
                let de = Int(model.jointQdStart[j + 1])
                for d in ds..<de {
                    if model.passiveDamping[d] > 0 || model.passiveStiffness[d] > 0
                        || model.targetKe[d] > 0 || model.targetKd[d] > 0 {
                        return false
                    }
                }
            }
        }
        return true
    }

    init(
        device: MTLDevice,
        library: MTLLibrary,
        model: SteelModel,
        maxUnitsPerWorld: Int,
        makeRowBuffer: (_ bytesPerRow: Int, _ label: String) throws -> MTLBuffer
    ) throws {
        self.device = device
        self.worldCount = model.worldCount
        func buf(_ bytes: Int) -> MTLBuffer {
            let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
            memset(b.contents(), 0, b.length)
            return b
        }
        self.maxUnitsPerWorld = UInt32(max(maxUnitsPerWorld, 1))
        self.hasClosures = !model.closureBodyA.isEmpty
        var maxClosPerWorld: Int = 0
        if hasClosures {
            for w in 0..<model.worldCount {
                let c = Int(model.closureWorldStart[w + 1] - model.closureWorldStart[w])
                maxClosPerWorld = max(maxClosPerWorld, c)
            }
        }
        self.maxClosureRowsPerWorld = UInt32(maxClosPerWorld * 6)
        let fStride = MemoryLayout<Float>.stride
        let iStride = MemoryLayout<Int32>.stride
        let v4Stride = MemoryLayout<SIMD4<Float>>.stride
        let unitStride = 7 * v4Stride     // RodContactUnit: 1 int4 + 6 float4 = 112 bytes
        let unitRespStride = 36 * fStride // RodUnitResp: 36 floats = 144 bytes
        let closRowStride = 8 * v4Stride  // RodClosureRow: 1 int4 + 7 float4 = 128 bytes
        let warmStride = 3 * v4Stride     // RodWarmEntry: 1 int4 + 2 float4 = 48 bytes

        // Inspect static model topology & joint types for compile-time specialization constants.
        var hasDc3 = false
        var hasDc1 = false
        var hasD6 = false
        var hasFixedOrKin = model.bodyMotionParameters.contains { $0.w != 0 }
        for j in 0..<model.jointCount {
            let t = model.jointType[j]
            let dc = Int(model.jointQdStart[j + 1] - model.jointQdStart[j])
            if dc == 0 || t == SteelJointType.fixed.rawValue { hasFixedOrKin = true }
            if t == SteelJointType.d6.rawValue { hasD6 = true }
            else if dc == 3 { hasDc3 = true }
            else if dc == 1 { hasDc1 = true }
        }

        // Build per-articulation DFS pre-order traversal so BFS-interleaved trees (e.g. Y-junction)
        // achieve contiguous branch chains for register-forwarded ABA sweeps and parallel chunking.
        var dfsOrder = [Int32](repeating: 0, count: max(model.jointCount, 1))
        var dfsPos = [Int32](repeating: 0, count: max(model.jointCount, 1))
        var hasDfsOrder = false
        for a in 0..<model.articulationCount {
            let jStart = Int(model.articulationJointStart[a])
            let jEnd = Int(model.articulationJointStart[a + 1])
            let nJ = jEnd - jStart
            if nJ <= 1 {
                for j in jStart..<jEnd {
                    dfsOrder[j] = Int32(j)
                    dfsPos[j] = Int32(j)
                }
                continue
            }
            var childrenOfBody: [Int: [Int]] = [:]
            var roots: [Int] = []
            var inArtBodies = Set<Int>()
            for j in jStart..<jEnd { inArtBodies.insert(Int(model.jointChild[j])) }
            for j in jStart..<jEnd {
                let p = Int(model.jointParent[j])
                if p >= 0 && inArtBodies.contains(p) {
                    childrenOfBody[p, default: []].append(j)
                } else {
                    roots.append(j)
                }
            }
            var stack: [Int] = roots.reversed()
            var outIdx = jStart
            while let j = stack.popLast() {
                dfsOrder[outIdx] = Int32(j)
                dfsPos[j] = Int32(outIdx)
                if j != outIdx { hasDfsOrder = true }
                outIdx += 1
                let child = Int(model.jointChild[j])
                if let kids = childrenOfBody[child] {
                    for k in kids.reversed() { stack.append(k) }
                }
            }
            if outIdx != jEnd {
                // Defensive fallback to original order if disconnected.
                for j in jStart..<jEnd {
                    dfsOrder[j] = Int32(j)
                    dfsPos[j] = Int32(j)
                }
            }
        }
        if hasDfsOrder {
            hasDfsOrder = (0..<model.jointCount).contains { Int(dfsOrder[$0]) != $0 }
        }

        // Static per-body topology flags for register-forwarded ABA sweeps (checked in DFS order).
        var topoFlags = [Int32](repeating: 0, count: max(model.bodyCount, 1))
        var hasBranches = false
        for a in 0..<model.articulationCount {
            let jStart = Int(model.articulationJointStart[a])
            let jEnd = Int(model.articulationJointStart[a + 1])
            for idx in jStart..<jEnd {
                let j = Int(dfsOrder[idx])
                let parent = Int(model.jointParent[j])
                if parent >= 0 {
                    let adjacent = (idx > jStart) && (parent == Int(model.jointChild[Int(dfsOrder[idx - 1])]))
                    if !adjacent {
                        topoFlags[parent] |= 3
                        hasBranches = true
                    }
                }
            }
        }

        var artWorldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        var worldBodyStart = [Int32](repeating: 0, count: model.worldCount + 1)
        for a in 0..<model.articulationCount {
            let w = Int(model.articulationWorld[a])
            artWorldStart[w + 1] += 1
            worldBodyStart[w + 1] += Int32(model.articulationJointStart[a + 1] - model.articulationJointStart[a])
        }
        var maxArtsPerWorld: Int32 = 0
        var maxBodiesPerWorld: Int32 = 0
        for w in 0..<model.worldCount {
            maxArtsPerWorld = max(maxArtsPerWorld, artWorldStart[w + 1])
            maxBodiesPerWorld = max(maxBodiesPerWorld, worldBodyStart[w + 1])
            artWorldStart[w + 1] += artWorldStart[w]
            worldBodyStart[w + 1] += worldBodyStart[w]
        }

        struct RodMimicSpecHost {
            var jointsAndCoords: SIMD4<Int32>
            var params: SIMD4<Float>
        }
        var mimicWorldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        var perWorldMimics = [[RodMimicSpecHost]](repeating: [], count: model.worldCount)
        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints where mimic.enabled {
                let jF = Int(owners[mimic.followerDof])
                let jL = Int(owners[mimic.leaderDof])
                let w = Int(model.articulationWorld[Int(model.jointArticulation[jF])])
                perWorldMimics[w].append(RodMimicSpecHost(
                    jointsAndCoords: SIMD4<Int32>(
                        Int32(jF), Int32(jL),
                        Int32(mimic.followerCoordinate), Int32(mimic.leaderCoordinate)),
                    params: SIMD4<Float>(mimic.offset, mimic.scale, 0, 0)))
            }
        }
        var flatMimics: [RodMimicSpecHost] = []
        var maxMimics = 0
        for w in 0..<model.worldCount {
            mimicWorldStart[w] = Int32(flatMimics.count)
            flatMimics.append(contentsOf: perWorldMimics[w])
            maxMimics = max(maxMimics, perWorldMimics[w].count)
        }
        mimicWorldStart[model.worldCount] = Int32(flatMimics.count)
        self.maxMimicsPerWorld = UInt32(maxMimics)
        self.hasMimics = maxMimics > 0

        // Build tree chunk decomposition for articulations with >= 12 joints (chains AND branched trees).
        var bodyChildCount = [Int32](repeating: 0, count: max(model.bodyCount, 1))
        for j in 0..<model.jointCount {
            let p = Int(model.jointParent[j])
            if p >= 0 { bodyChildCount[p] += 1 }
        }
        var worldChunkStart = [Int32](repeating: 0, count: model.worldCount + 1)
        var artChunkRange = [Int32](repeating: 0, count: max(model.articulationCount, 1) * 2)
        var chunkDescs: [Int32] = [] // 4 ints per chunk: art, jLo, jHi, (parentLocal & 0xFFFF) | (hasChild << 16)
        var jointChunk = [Int32](repeating: -1, count: max(model.jointCount, 1))
        var maxChunksPerWorld = 0
        var totalChunkCount = 0
        for w in 0..<model.worldCount {
            worldChunkStart[w] = Int32(totalChunkCount)
            let a0 = Int(artWorldStart[w]), a1 = Int(artWorldStart[w + 1])
            for a in a0..<a1 {
                let jStart = Int(model.articulationJointStart[a])
                let jEnd = Int(model.articulationJointStart[a + 1])
                let nJ = jEnd - jStart
                if nJ < 12 { continue }
                let targetLen = nJ <= 128 ? 4 : 8
                let c0 = totalChunkCount
                var localChunks: [(jLo: Int, jHi: Int, parentLocal: Int, hasChild: Bool)] = []
                var tailChunkOfBody: [Int: Int] = [:]
                var curLo = jStart
                for idx in jStart..<jEnd {
                    let startNew: Bool
                    if idx == curLo {
                        startNew = false
                    } else {
                        let prevChild = Int(model.jointChild[Int(dfsOrder[idx - 1])])
                        let p = Int(model.jointParent[Int(dfsOrder[idx])])
                        startNew = (p != prevChild) || (bodyChildCount[prevChild] > 1) || (idx - curLo >= targetLen)
                    }
                    if startNew {
                        let jHi = idx - 1
                        let pBody = Int(model.jointParent[Int(dfsOrder[curLo])])
                        let pLocal = pBody >= 0 ? (tailChunkOfBody[pBody] ?? -1) : -1
                        if pLocal >= 0 { localChunks[pLocal].hasChild = true }
                        let cIdx = localChunks.count
                        localChunks.append((jLo: curLo, jHi: jHi, parentLocal: pLocal, hasChild: false))
                        tailChunkOfBody[Int(model.jointChild[Int(dfsOrder[jHi])])] = cIdx
                        curLo = idx
                    }
                }
                let lastHi = jEnd - 1
                let lastPBody = Int(model.jointParent[Int(dfsOrder[curLo])])
                let lastPLocal = lastPBody >= 0 ? (tailChunkOfBody[lastPBody] ?? -1) : -1
                if lastPLocal >= 0 { localChunks[lastPLocal].hasChild = true }
                localChunks.append((jLo: curLo, jHi: lastHi, parentLocal: lastPLocal, hasChild: false))
                if localChunks.count >= 2 && localChunks.count <= 128 && nJ >= localChunks.count * 3 {
                    artChunkRange[a * 2 + 0] = Int32(c0)
                    artChunkRange[a * 2 + 1] = Int32(localChunks.count)
                    for (localIdx, ch) in localChunks.enumerated() {
                        let globalC = c0 + localIdx
                        let pf = (Int32(ch.parentLocal) & 0xFFFF) | (ch.hasChild ? 0x10000 : 0)
                        chunkDescs.append(Int32(a))
                        chunkDescs.append(Int32(ch.jLo))
                        chunkDescs.append(Int32(ch.jHi))
                        chunkDescs.append(pf)
                        for ii in ch.jLo...ch.jHi {
                            jointChunk[Int(dfsOrder[ii])] = Int32(globalC)
                        }
                    }
                    totalChunkCount += localChunks.count
                }
            }
            maxChunksPerWorld = max(maxChunksPerWorld, totalChunkCount - Int(worldChunkStart[w]))
        }
        worldChunkStart[model.worldCount] = Int32(totalChunkCount)

        // Threadgroup scratch budget (Apple GPU max 32 KB; reserve 512 B for static TG vars):
        //   Base: tgTwists(6) + tgImpulses(6) + tgVExact(6) = 18 floats/body (+6 if branches)
        //   Full: + tgPTotal(6) = 24 floats/body (+6 if branches) -> ZERO device RMW in PGS loop!
        //   Chunks: + 12 floats/chunk (tgChunkA + tgChunkB) when tree chunk-scan is enabled.
        let maxB = Int(max(maxBodiesPerWorld, 1))
        let baseFloats = hasBranches ? 24 : 18
        let fullFloats = hasBranches ? 30 : 24
        let tgLimit = device.maxThreadgroupMemoryLength - 512
        let chunkFloats = maxChunksPerWorld * 12
        let canUseChunks = totalChunkCount > 0 && maxChunksPerWorld <= 128
            && (((maxB * baseFloats + chunkFloats) * fStride + 15) / 16) * 16 <= tgLimit
        self.useChunks = canUseChunks
        self.totalChunks = canUseChunks ? totalChunkCount : 0
        self.chunksFwdTGBytes = max(((chunkFloats * fStride + 15) / 16) * 16, 16)

        // 1 SIMD group handles up to 32 arts/chunks; scale up to 4 SIMD groups for larger single worlds.
        let parallelWork = max(Int(maxArtsPerWorld), canUseChunks ? maxChunksPerWorld : 0)
        let neededSimds = max(1, min((parallelWork + 31) / 32, 4))
        self.solveSimdsPerWorld = UInt32(model.worldCount <= 64 ? neededSimds : 1)
        let solveMultiSimd = self.solveSimdsPerWorld > 1

        let chunkBytesPad = canUseChunks ? (((chunkFloats * fStride + 15) / 16) * 16) : 0
        let fullTGBytes = ((maxB * fullFloats * fStride + 15) / 16) * 16 + chunkBytesPad
        let baseTGBytes = ((maxB * baseFloats * fStride + 15) / 16) * 16 + chunkBytesPad
        let solveUseTG: Bool
        let solveTGPTotal: Bool
        if fullTGBytes <= tgLimit {
            solveUseTG = true
            solveTGPTotal = true
            self.solveTGBytes = max(fullTGBytes, 16)
        } else if baseTGBytes <= tgLimit {
            solveUseTG = true
            solveTGPTotal = false
            self.solveTGBytes = max(baseTGBytes, 16)
        } else {
            solveUseTG = false
            solveTGPTotal = false
            self.solveTGBytes = max(chunkBytesPad, 16)
        }

        // Pack chunk & DFS metadata into one static Int32 buffer:
        // [wOff, aOff, dOff, jOff, dfsOrderOff, dfsPosOff, ...arrays].
        var chunkMetaInts: [Int32] = [0, 0, 0, 0, 0, 0]
        if canUseChunks {
            chunkMetaInts[0] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: worldChunkStart)
            chunkMetaInts[1] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: artChunkRange)
            chunkMetaInts[2] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: chunkDescs)
            chunkMetaInts[3] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: jointChunk)
        } else {
            chunkMetaInts.append(contentsOf: [Int32](repeating: 0, count: 8))
        }
        if hasDfsOrder {
            chunkMetaInts[4] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: dfsOrder)
            chunkMetaInts[5] = Int32(chunkMetaInts.count)
            chunkMetaInts.append(contentsOf: dfsPos)
        }
        bChunkMeta = device.makeBuffer(
            bytes: chunkMetaInts,
            length: chunkMetaInts.count * iStride,
            options: .storageModeShared)!

        // Bind Metal function constants so the compiler dead-code-eliminates all unused paths!
        let fcv = MTLFunctionConstantValues()
        var bVal = hasDc3; fcv.setConstantValue(&bVal, type: .bool, index: 0)
        bVal = hasDc1; fcv.setConstantValue(&bVal, type: .bool, index: 1)
        bVal = hasD6; fcv.setConstantValue(&bVal, type: .bool, index: 2)
        bVal = hasFixedOrKin; fcv.setConstantValue(&bVal, type: .bool, index: 3)
        bVal = solveUseTG; fcv.setConstantValue(&bVal, type: .bool, index: 4)
        bVal = solveMultiSimd; fcv.setConstantValue(&bVal, type: .bool, index: 5)
        bVal = self.hasClosures; fcv.setConstantValue(&bVal, type: .bool, index: 6)
        bVal = self.hasMimics; fcv.setConstantValue(&bVal, type: .bool, index: 7)
        bVal = solveTGPTotal; fcv.setConstantValue(&bVal, type: .bool, index: 8)
        bVal = hasBranches; fcv.setConstantValue(&bVal, type: .bool, index: 9)
        bVal = canUseChunks; fcv.setConstantValue(&bVal, type: .bool, index: 10)
        bVal = hasDfsOrder; fcv.setConstantValue(&bVal, type: .bool, index: 11)
        bVal = (0..<model.articulationCount).contains { !model.articulationHoldsCable($0) }
        fcv.setConstantValue(&bVal, type: .bool, index: 12)

        func pipe(_ name: String, specialized: Bool = false) throws -> MTLComputePipelineState {
            let fn: MTLFunction?
            if specialized {
                fn = try library.makeFunction(name: name, constantValues: fcv)
            } else {
                fn = library.makeFunction(name: name)
            }
            guard let fn else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: 0)
            }
            return try device.makeLabeledPipeline(fn)
        }
        fk = try pipe("steel_rod_aba_fk", specialized: true)
        prep = try pipe("steel_rod_aba_prep", specialized: true)
        dynamics = try pipe("steel_rod_aba_dynamics", specialized: true)
        chunksFwd = try pipe("steel_rod_aba_chunks_fwd", specialized: true)
        collectContacts = try pipe("steel_rod_aba_collect_contacts", specialized: true)
        collectMimics = try pipe("steel_rod_aba_collect_mimics", specialized: true)
        response = try pipe("steel_rod_aba_response", specialized: true)
        solve = try pipe("steel_rod_aba_solve", specialized: true)
        integrate = try pipe("steel_rod_aba_integrate", specialized: true)

        bRecords = buf((model.jointCount * 148 + self.totalChunks * 36) * fStride)
        bAbaAccum = buf(model.bodyCount * 48 * fStride)
        bBodyTwists = buf(model.bodyCount * 2 * v4Stride)
        bJointTau = buf(model.dofCount * fStride)
        bJointMmat = buf(model.jointCount * 36 * fStride)
        bBodyRespSplit = buf(model.bodyCount * 36 * fStride)
        bBodyImpulses = buf(model.bodyCount * 2 * v4Stride)
        bBodyExtra = buf(model.bodyCount * 24 * fStride)
        bArtDynState = buf(model.articulationCount * v4Stride)
        bJointRotP = buf(model.jointCount * v4Stride)
        bBodySelfInertia = buf(model.bodyCount * 2 * v4Stride)
        bBodyTopoFlags = device.makeBuffer(
            bytes: topoFlags,
            length: topoFlags.count * iStride,
            options: .storageModeShared)!
        bJointShare = buf(model.jointCount * fStride)
        bBodyContactMark = buf(model.bodyCount * iStride)
        bBodySplit = buf(model.bodyCount * 2 * fStride)
        bArtTouched = buf(model.articulationCount * iStride)
        bArtMaxActiveJ = buf(model.articulationCount * iStride)
        bUnits = try makeRowBuffer(unitStride, "rodTree units")
        bUnitResp = try makeRowBuffer(unitRespStride, "rodTree unitResp")
        bUnitMomentum = try makeRowBuffer(2 * v4Stride, "rodTree unitMomentum")
        bBodyUnitHead = buf(model.bodyCount * iStride)
        bUnitNext = try makeRowBuffer(iStride, "rodTree unitNext")
        bTwoBodyUnits = try makeRowBuffer(iStride, "rodTree twoBodyUnits")
        bWorldCounts = buf(model.worldCount * 4 * iStride)
        bClosureRows = buf(model.worldCount * Int(self.maxClosureRowsPerWorld) * closRowStride)
        bWarmBank = try makeRowBuffer(warmStride, "rodTree warm")

        if flatMimics.isEmpty {
            bMimicSpecs = buf(MemoryLayout<RodMimicSpecHost>.stride)
        } else {
            bMimicSpecs = device.makeBuffer(
                bytes: flatMimics,
                length: flatMimics.count * MemoryLayout<RodMimicSpecHost>.stride,
                options: .storageModeShared)!
        }
        bMimicWorldStart = device.makeBuffer(
            bytes: mimicWorldStart,
            length: mimicWorldStart.count * iStride,
            options: .storageModeShared)!
        let mimicRowStride = 17 * v4Stride // RodMimicRow: 1 int4 + 16 float4 = 272 bytes
        bMimicRows = buf(model.worldCount * maxMimics * mimicRowStride)

        bArtWorldStart = device.makeBuffer(
            bytes: artWorldStart,
            length: artWorldStart.count * iStride,
            options: .storageModeShared)!
        bWorldBodyStart = device.makeBuffer(
            bytes: worldBodyStart,
            length: worldBodyStart.count * iStride,
            options: .storageModeShared)!
    }

    private func encodeDynamicsStages(
        encoder enc: MTLComputeCommandEncoder,
        solver: SteelMetalSolver,
        bindParams: () -> Void,
        mode: UInt32
    ) {
        let M = { (n: String) in solver.bModel[n]! }
        var modeVal = mode

        // 1a. Per-articulation FK, motion sweep, bias accel & sleep gate.
        enc.setComputePipelineState(fk)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(M("dofParams"), offset: 0, index: 2)
        enc.setBuffer(M("jointXp"), offset: 0, index: 3)
        enc.setBuffer(M("jointXc"), offset: 0, index: 4)
        enc.setBuffer(M("jointAxis"), offset: 0, index: 5)
        enc.setBuffer(M("bodyCom"), offset: 0, index: 6)
        enc.setBuffer(solver.bControls, offset: 0, index: 7)
        enc.setBuffer(solver.bQ, offset: 0, index: 8)
        enc.setBuffer(solver.bQd, offset: 0, index: 9)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 10)
        enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 11)
        enc.setBuffer(solver.bArtOrigin, offset: 0, index: 12)
        enc.setBuffer(solver.bJointS, offset: 0, index: 13)
        enc.setBuffer(solver.bQdWork, offset: 0, index: 14)
        enc.setBuffer(solver.bVHat, offset: 0, index: 15)
        enc.setBuffer(solver.bVOut, offset: 0, index: 16)
        enc.setBuffer(M("bodyRadius"), offset: 0, index: 17)
        enc.setBuffer(solver.bBodySpeed, offset: 0, index: 18)
        if let cs = solver.bCableState { enc.setBuffer(cs, offset: 0, index: 19) }
        enc.setBuffer(bRecords, offset: 0, index: 20)
        enc.setBuffer(bAbaAccum, offset: 0, index: 21)
        enc.setBuffer(bBodyTwists, offset: 0, index: 22)
        enc.setBuffer(bJointTau, offset: 0, index: 23)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 24)
        enc.setBuffer(bArtDynState, offset: 0, index: 25)
        enc.setBuffer(bJointRotP, offset: 0, index: 26)
        enc.setBuffer(bBodyTopoFlags, offset: 0, index: 27)
        enc.setBytes(&modeVal, length: MemoryLayout<UInt32>.stride, index: 28)
        enc.setBuffer(bChunkMeta, offset: 0, index: 29)
        enc.setBuffer(solver.bBodyActive, offset: 0, index: 30)
        let artCount = max(solver.model.articulationCount, 1)
        let artTG = min(max(((artCount + 31) / 32) * 32, 32), 64)
        enc.dispatchThreadgroups(
            MTLSize(width: (artCount + artTG - 1) / artTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: artTG, height: 1, depth: 1))

        // 1b. Parallel per-joint jointS, self-inertia, bias wrench & rod material linearization.
        enc.setComputePipelineState(prep)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(M("dofParams"), offset: 0, index: 2)
        enc.setBuffer(M("jointXc"), offset: 0, index: 3)
        enc.setBuffer(M("bodyMass"), offset: 0, index: 4)
        enc.setBuffer(M("bodyInertia"), offset: 0, index: 5)
        enc.setBuffer(M("bodyCom"), offset: 0, index: 6)
        enc.setBuffer(solver.bControls, offset: 0, index: 7)
        enc.setBuffer(solver.bQ, offset: 0, index: 8)
        enc.setBuffer(solver.bQdWork, offset: 0, index: 9)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 10)
        enc.setBuffer(M("worldGravity"), offset: 0, index: 11)
        if let cj = solver.bCableJoints { enc.setBuffer(cj, offset: 0, index: 12) }
        if let cs = solver.bCableState { enc.setBuffer(cs, offset: 0, index: 13) }
        enc.setBuffer(bAbaAccum, offset: 0, index: 14)
        enc.setBuffer(bBodyTwists, offset: 0, index: 15)
        enc.setBuffer(bJointTau, offset: 0, index: 16)
        enc.setBuffer(bJointMmat, offset: 0, index: 17)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 18)
        enc.setBuffer(bArtDynState, offset: 0, index: 19)
        enc.setBuffer(bJointRotP, offset: 0, index: 20)
        enc.setBuffer(bBodySelfInertia, offset: 0, index: 21)
        enc.setBuffer(bBodyTopoFlags, offset: 0, index: 22)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 23)
        enc.setBytes(&modeVal, length: MemoryLayout<UInt32>.stride, index: 24)
        enc.setBuffer(M("jointXp"), offset: 0, index: 25)
        enc.setBuffer(M("jointAxis"), offset: 0, index: 26)
        enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 27)
        enc.setBuffer(solver.bArtOrigin, offset: 0, index: 28)
        enc.setBuffer(solver.bJointS, offset: 0, index: 29)
        let jointCount = max(solver.model.jointCount, 1)
        let prepTG = min(max(((jointCount + 31) / 32) * 32, 32), 64)
        enc.dispatchThreadgroups(
            MTLSize(width: (jointCount + prepTG - 1) / prepTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: prepTG, height: 1, depth: 1))

        // 1c. Per-articulation zero-shuffle RodM6 Cholesky O(N) ABA factorization.
        enc.setComputePipelineState(dynamics)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(M("dofParams"), offset: 0, index: 2)
        enc.setBuffer(M("jointXc"), offset: 0, index: 3)
        enc.setBuffer(M("jointAxis"), offset: 0, index: 4)
        enc.setBuffer(M("bodyCom"), offset: 0, index: 5)
        enc.setBuffer(solver.bControls, offset: 0, index: 6)
        enc.setBuffer(solver.bQ, offset: 0, index: 7)
        enc.setBuffer(solver.bQdWork, offset: 0, index: 8)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 9)
        enc.setBuffer(solver.bVHat, offset: 0, index: 10)
        enc.setBuffer(solver.bVOut, offset: 0, index: 11)
        enc.setBuffer(bRecords, offset: 0, index: 12)
        enc.setBuffer(bAbaAccum, offset: 0, index: 13)
        enc.setBuffer(bBodyTwists, offset: 0, index: 14)
        enc.setBuffer(bJointTau, offset: 0, index: 15)
        enc.setBuffer(bJointMmat, offset: 0, index: 16)
        enc.setBuffer(bArtDynState, offset: 0, index: 17)
        enc.setBuffer(bJointRotP, offset: 0, index: 18)
        enc.setBuffer(bBodySelfInertia, offset: 0, index: 19)
        enc.setBuffer(bBodyTopoFlags, offset: 0, index: 20)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 21)
        enc.setBytes(&modeVal, length: MemoryLayout<UInt32>.stride, index: 22)
        enc.setBuffer(bChunkMeta, offset: 0, index: 23)
        enc.dispatchThreadgroups(
            MTLSize(width: (artCount + artTG - 1) / artTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: artTG, height: 1, depth: 1))

        // 1d. Parallel chunk transition products (chunkB) + tree chunk-scan forward vHat/bodyTwists.
        if useChunks {
            enc.setComputePipelineState(chunksFwd)
            bindParams()
            enc.setBuffer(M("topo"), offset: 0, index: 1)
            enc.setBuffer(solver.bQdWork, offset: 0, index: 2)
            enc.setBuffer(solver.bVHat, offset: 0, index: 3)
            enc.setBuffer(solver.bVOut, offset: 0, index: 4)
            enc.setBuffer(bRecords, offset: 0, index: 5)
            enc.setBuffer(bAbaAccum, offset: 0, index: 6)
            enc.setBuffer(bBodyTwists, offset: 0, index: 7)
            enc.setBuffer(bJointTau, offset: 0, index: 8)
            enc.setBuffer(bArtDynState, offset: 0, index: 9)
            enc.setBuffer(solver.bArtAsleep, offset: 0, index: 10)
            enc.setBuffer(bArtWorldStart, offset: 0, index: 11)
            enc.setBuffer(bChunkMeta, offset: 0, index: 12)
            enc.setBytes(&modeVal, length: MemoryLayout<UInt32>.stride, index: 13)
            enc.setThreadgroupMemoryLength(chunksFwdTGBytes, index: 0)
            let tgWidth = Int(solveSimdsPerWorld) * 32
            enc.dispatchThreadgroups(
                MTLSize(width: max(worldCount, 1), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        }
    }

    func encodeDynamics(
        encoder enc: MTLComputeCommandEncoder,
        solver: SteelMetalSolver,
        bindParams: () -> Void
    ) {
        encodeDynamicsStages(encoder: enc, solver: solver, bindParams: bindParams, mode: 0)
    }

    func resetWarmStart() {
        memset(bWorldCounts.contents(), 0, worldCount * MemoryLayout<SIMD4<Int32>>.stride)
        memset(bBodySplit.contents(), 0, bBodySplit.length)
        memset(bArtDynState.contents(), 0, bArtDynState.length)
    }

    func resetWarmStart(world: Int) {
        guard world >= 0 && world < worldCount else { return }
        let counts = bWorldCounts.contents().assumingMemoryBound(to: SIMD4<Int32>.self)
        counts[world].z = 0
        let bodyStart = bWorldBodyStart.contents().assumingMemoryBound(to: Int32.self)
        let b0 = Int(bodyStart[world]), b1 = Int(bodyStart[world + 1])
        let split = bBodySplit.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        for b in b0..<b1 { split[b] = .zero }
        let artStart = bArtWorldStart.contents().assumingMemoryBound(to: Int32.self)
        let a0 = Int(artStart[world]), a1 = Int(artStart[world + 1])
        let dynSt = bArtDynState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        for a in a0..<a1 { dynSt[a] = .zero }
    }

    func encodePrepareAndSolve(
        encoder enc: MTLComputeCommandEncoder,
        solver: SteelMetalSolver,
        pairBodyA: MTLBuffer,
        pairBodyB: MTLBuffer,
        worldPairStart: MTLBuffer,
        bindParams: () -> Void
    ) {
        let M = { (n: String) in solver.bModel[n]! }
        let warmFlag: UInt32 = solver.options.contactWarmStart ? 1 : 0
        let wCount = solver.model.worldCount

        // 0. If sleeping is enabled, replay dynamics ONLY for any articulation that skipped
        //    dynamics while asleep and was just woken by contacts/island-merge in encodeSleepUpdate!
        if solver.options.sleepEnabled {
            encodeDynamicsStages(encoder: enc, solver: solver, bindParams: bindParams, mode: 1)
        }

        // 1. Collect active contacts, loop closures, warmstart seeds & count jointShare (128 threads/world).
        enc.setComputePipelineState(collectContacts)
        bindParams()
        enc.setBuffer(solver.bStaged, offset: 0, index: 1)
        enc.setBuffer(worldPairStart, offset: 0, index: 2)
        enc.setBuffer(pairBodyA, offset: 0, index: 3)
        enc.setBuffer(pairBodyB, offset: 0, index: 4)
        enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 5)
        enc.setBuffer(M("bodyJoint"), offset: 0, index: 6)
        enc.setBuffer(M("topo"), offset: 0, index: 7)
        enc.setBuffer(bWorldBodyStart, offset: 0, index: 8)
        enc.setBuffer(bBodyTwists, offset: 0, index: 9)
        enc.setBuffer(bUnits, offset: 0, index: 10)
        enc.setBuffer(solver.bRowCount, offset: 0, index: 11)
        enc.setBuffer(bJointShare, offset: 0, index: 12)
        enc.setBuffer(bBodyContactMark, offset: 0, index: 13)
        enc.setBuffer(bArtTouched, offset: 0, index: 14)
        enc.setBuffer(bArtWorldStart, offset: 0, index: 15)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 16)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 17)
        var collectConfig = SIMD4<UInt32>(maxUnitsPerWorld, maxClosureRowsPerWorld, warmFlag, hasClosures ? 1 : 0)
        enc.setBytes(&collectConfig, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 18)
        enc.setBuffer(bBodyUnitHead, offset: 0, index: 19)
        enc.setBuffer(bUnitNext, offset: 0, index: 20)
        enc.setBuffer(bTwoBodyUnits, offset: 0, index: 21)
        enc.setBuffer(bWorldCounts, offset: 0, index: 22)
        enc.setBuffer(M("closures"), offset: 0, index: 23)
        enc.setBuffer(M("closureWorldStart"), offset: 0, index: 24)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 25)
        enc.setBuffer(bClosureRows, offset: 0, index: 26)
        enc.setBuffer(bWarmBank, offset: 0, index: 27)
        enc.setBuffer(bArtMaxActiveJ, offset: 0, index: 28)
        enc.setBuffer(bBodySplit, offset: 0, index: 29)
        enc.setBuffer(bChunkMeta, offset: 0, index: 30)
        enc.dispatchThreadgroups(
            MTLSize(width: max(wCount, 1), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.collectThreadsPerTG, height: 1, depth: 1))

        // 1b. Collect bilateral joint mimic rows & mark touched bodies/articulations.
        if hasMimics {
            enc.setComputePipelineState(collectMimics)
            bindParams()
            enc.setBuffer(M("topo"), offset: 0, index: 1)
            enc.setBuffer(M("jointXp"), offset: 0, index: 2)
            enc.setBuffer(M("jointAxis"), offset: 0, index: 3)
            enc.setBuffer(M("jointArticulation"), offset: 0, index: 4)
            enc.setBuffer(solver.bQ, offset: 0, index: 5)
            enc.setBuffer(solver.bBodyQ, offset: 0, index: 6)
            enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 7)
            enc.setBuffer(solver.bArtAsleep, offset: 0, index: 8)
            enc.setBuffer(bMimicSpecs, offset: 0, index: 9)
            enc.setBuffer(bMimicWorldStart, offset: 0, index: 10)
            enc.setBuffer(bMimicRows, offset: 0, index: 11)
            enc.setBuffer(bWorldCounts, offset: 0, index: 12)
            enc.setBuffer(bJointShare, offset: 0, index: 13)
            enc.setBuffer(bBodyContactMark, offset: 0, index: 14)
            enc.setBuffer(bArtTouched, offset: 0, index: 15)
            enc.setBuffer(bArtMaxActiveJ, offset: 0, index: 16)
            enc.setBuffer(M("bodyJoint"), offset: 0, index: 17)
            var mimicCap = maxMimicsPerWorld
            enc.setBytes(&mimicCap, length: MemoryLayout<UInt32>.stride, index: 18)
            enc.setBuffer(bBodySplit, offset: 0, index: 19)
            enc.setBuffer(bChunkMeta, offset: 0, index: 20)
            let wTG = min(max(wCount, 1), 64)
            enc.dispatchThreadgroups(
                MTLSize(width: (wCount + wTG - 1) / wTG, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: wTG, height: 1, depth: 1))
        }

        // 2. O(N) body split responses (parallel tree chunk-scan per world when chunked, else 1 thread/art).
        enc.setComputePipelineState(response)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(bRecords, offset: 0, index: 2)
        enc.setBuffer(bJointShare, offset: 0, index: 3)
        enc.setBuffer(bArtTouched, offset: 0, index: 4)
        enc.setBuffer(bBodyRespSplit, offset: 0, index: 5)
        enc.setBuffer(bArtMaxActiveJ, offset: 0, index: 6)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 7)
        enc.setBuffer(bBodySplit, offset: 0, index: 8)
        enc.setBuffer(bArtWorldStart, offset: 0, index: 9)
        enc.setBuffer(bWorldBodyStart, offset: 0, index: 10)
        enc.setBuffer(bChunkMeta, offset: 0, index: 11)
        if useChunks {
            let tgWidth = Int(solveSimdsPerWorld) * 32
            enc.dispatchThreadgroups(
                MTLSize(width: max(wCount, 1), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        } else {
            let artCount = max(solver.model.articulationCount, 1)
            let respTG = min(max(((artCount + 31) / 32) * 32, 32), 64)
            enc.dispatchThreadgroups(
                MTLSize(width: (artCount + respTG - 1) / respTG, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: respTG, height: 1, depth: 1))
        }

        // 3. Fused body-twist PGS + zero-shuffle RodV6 ABA tree propagation (1 TG/world).
        enc.setComputePipelineState(solve)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(bRecords, offset: 0, index: 2)
        enc.setBuffer(bBodyRespSplit, offset: 0, index: 3)
        enc.setBuffer(bArtWorldStart, offset: 0, index: 4)
        enc.setBuffer(bArtTouched, offset: 0, index: 5)
        enc.setBuffer(bUnits, offset: 0, index: 6)
        enc.setBuffer(solver.bRowCount, offset: 0, index: 7)
        enc.setBuffer(bBodyTwists, offset: 0, index: 8)
        enc.setBuffer(bBodyImpulses, offset: 0, index: 9)
        enc.setBuffer(bBodyExtra, offset: 0, index: 10)
        enc.setBuffer(solver.bVOut, offset: 0, index: 11)
        let solveFlags = solveSimdsPerWorld | (solver.options.pinchBlocks ? (1 << 16) : 0)
        var solveConfig = SIMD4<UInt32>(
            maxUnitsPerWorld, solveFlags, maxClosureRowsPerWorld, (warmFlag & 1) | (maxMimicsPerWorld << 1))
        enc.setBytes(&solveConfig, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 12)
        enc.setBuffer(bBodyUnitHead, offset: 0, index: 13)
        enc.setBuffer(bUnitNext, offset: 0, index: 14)
        enc.setBuffer(bTwoBodyUnits, offset: 0, index: 15)
        enc.setBuffer(bWorldCounts, offset: 0, index: 16)
        enc.setBuffer(bWorldBodyStart, offset: 0, index: 17)
        enc.setBuffer(bClosureRows, offset: 0, index: 18)
        enc.setBuffer(bWarmBank, offset: 0, index: 19)
        enc.setBuffer(bArtMaxActiveJ, offset: 0, index: 20)
        enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 21)
        enc.setBuffer(bMimicRows, offset: 0, index: 22)
        enc.setBuffer(bUnitResp, offset: 0, index: 23)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 24)
        enc.setBuffer(bBodyTopoFlags, offset: 0, index: 25)
        enc.setBuffer(bBodySplit, offset: 0, index: 26)
        enc.setBuffer(M("bodyJoint"), offset: 0, index: 27)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 28)
        enc.setBuffer(bUnitMomentum, offset: 0, index: 29)
        enc.setBuffer(bChunkMeta, offset: 0, index: 30)
        enc.setThreadgroupMemoryLength(solveTGBytes, index: 0)
        let tgWidth = Int(solveSimdsPerWorld) * 32
        enc.dispatchThreadgroups(
            MTLSize(width: max(wCount, 1), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    func encodeIntegrate(
        encoder enc: MTLComputeCommandEncoder,
        solver: SteelMetalSolver,
        bindParams: () -> Void
    ) {
        let M = { (n: String) in solver.bModel[n]! }
        enc.setComputePipelineState(integrate)
        bindParams()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(M("jointXp"), offset: 0, index: 2)
        enc.setBuffer(M("jointXc"), offset: 0, index: 3)
        enc.setBuffer(M("bodyCom"), offset: 0, index: 4)
        enc.setBuffer(M("dofParams"), offset: 0, index: 5)
        enc.setBuffer(M("artWorld"), offset: 0, index: 6)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 7)
        enc.setBuffer(solver.bBodyQ, offset: 0, index: 8)
        enc.setBuffer(solver.bBodyComWorld, offset: 0, index: 9)
        enc.setBuffer(solver.bVOut, offset: 0, index: 10)
        enc.setBuffer(bBodyTwists, offset: 0, index: 11)
        enc.setBuffer(bJointRotP, offset: 0, index: 12)
        enc.setBuffer(solver.bQ, offset: 0, index: 13)
        enc.setBuffer(solver.bQd, offset: 0, index: 14)
        enc.setBuffer(solver.bRowCount, offset: 0, index: 15)
        enc.setBuffer(solver.bRunDiagnostics, offset: 0, index: 16)
        enc.setBuffer(solver.bArtAsleep, offset: 0, index: 17)
        if let cj = solver.bCableJoints { enc.setBuffer(cj, offset: 0, index: 18) }
        if let cs = solver.bCableState { enc.setBuffer(cs, offset: 0, index: 19) }
        enc.setBuffer(solver.bBodyActive, offset: 0, index: 20)
        let jointCount = max(solver.model.jointCount, 1)
        let intTG = min(max(((jointCount + 31) / 32) * 32, 32), 64)
        enc.dispatchThreadgroups(
            MTLSize(width: (jointCount + intTG - 1) / intTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: intTG, height: 1, depth: 1))
    }
}
