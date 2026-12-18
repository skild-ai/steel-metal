// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

// Masked solver-history reset, Newton's `SolverSteel.reset(state, world_mask)`.
// The caller writes the state of the selected
// worlds (q, qd, controls) as before; this clears the history those worlds
// carry from step to step, and nothing of the other worlds:
// contact and closure warm-start impulses, friction-patch anchors (Steel's and
// Newton's persistent friction patches), built-in
// contact feature slots, external pair identities, row and position impulses,
// broken-closure state and sleep state.

/// Newton's mask layout: `world_count + 1` entries, the last one for global
/// (world -1) articulations, which Steel does not have; `world_count` entries
/// are accepted as well.
struct SteelWorldResetMask {
    let rawMask: [Bool]
    let selectedWorlds: Set<Int>
    let includesGlobal: Bool
    let worldCount: Int

    var isEmpty: Bool { selectedWorlds.isEmpty && !includesGlobal }
    var isAllLocalWorlds: Bool { selectedWorlds.count == worldCount }

    init(_ mask: [Bool]?, worldCount: Int, errorFactory: (String) -> Error = { SteelConfigurationError.unsupported($0) }) throws {
        let selection = mask ?? Array(repeating: true, count: worldCount + 1)
        guard selection.count == worldCount || selection.count == worldCount + 1 else {
            throw errorFactory(
                "world mask has \(selection.count) entries; expected \(worldCount + 1) (Newton layout) or \(worldCount)")
        }
        self.rawMask = selection
        self.worldCount = worldCount
        self.selectedWorlds = Set((0..<worldCount).filter { selection[$0] })
        self.includesGlobal = selection.count > worldCount && selection[worldCount]
    }

    struct SelectedPlane {
        let plane: Int
        let worlds: [Bool]
        let allSelected: Bool
    }

    /// Resolve which batch planes are touched by this mask in a batched solver (`batchWorlds * logicalWorlds`).
    func selectedPlanes(batchWorlds: Int, logicalWorlds: Int, hasGlobalBodies: Bool) -> [SelectedPlane] {
        var result: [SelectedPlane] = []
        result.reserveCapacity(batchWorlds)
        for batch in 0..<batchWorlds {
            let offset = batch * logicalWorlds
            let worlds = Array(rawMask[offset..<(offset + logicalWorlds)])
            guard worlds.contains(true) || (includesGlobal && hasGlobalBodies) else { continue }
            let allSelected = worlds.allSatisfy { $0 } && (includesGlobal || !hasGlobalBodies)
            result.append(SelectedPlane(plane: batch, worlds: worlds, allSelected: allSelected))
        }
        return result
    }
}

func steelResetWorlds(_ mask: [Bool], worldCount: Int) throws -> Set<Int> {
    try SteelWorldResetMask(mask, worldCount: worldCount).selectedWorlds
}

/// Shared masked history-reset orchestration across solver backends.
///
/// Each solver backend provides its world count, synchronization hook, and private buffer clearing;
/// mask validation and empty-selection handling live here once.
protocol SteelMaskedResettableSolver: AnyObject {
    var resetWorldCount: Int { get }
    func makeResetMaskError(_ message: String) -> Error
    func prepareForReset() throws
    func applyHistoryReset(_ mask: SteelWorldResetMask, explicitMask: Bool)
}

extension SteelMaskedResettableSolver {
    func makeResetMaskError(_ message: String) -> Error {
        SteelConfigurationError.unsupported(message)
    }
    func prepareForReset() throws {}

    func performHistoryReset(worldMask: [Bool]?) throws {
        let parsed = try SteelWorldResetMask(worldMask, worldCount: resetWorldCount, errorFactory: makeResetMaskError)
        guard worldMask == nil || !parsed.isEmpty else { return }
        try prepareForReset()
        applyHistoryReset(parsed, explicitMask: worldMask != nil)
    }
}

extension SteelModel {
    /// World of a collision pair, from whichever endpoint is a body.
    func pairWorld(_ a: Int32, _ b: Int32) -> Int {
        Int(bodyWorld[Int(a >= 0 ? a : b)])
    }
}

extension SteelCPUSolver: SteelMaskedResettableSolver {
    var resetWorldCount: Int { model.worldCount }

    /// Clear the solver history of the selected worlds only (Newton
    /// `reset(state, world_mask)`); write their state separately.
    public func resetHistory(worldMask: [Bool]) throws {
        try performHistoryReset(worldMask: worldMask)
    }

    func applyHistoryReset(_ mask: SteelWorldResetMask, explicitMask: Bool) {
        let worlds = mask.selectedWorlds
        guard !worlds.isEmpty else { return }
        invalidateMassMatrix(worlds: worlds)
        frictionPatchHistory = frictionPatchHistory.filter { !worlds.contains($0.key.world) }
        let rowsPerPair = SteelWarmLayout.rowsPerPair
        let contactsPerPair = SteelWarmLayout.contactsPerPair
        func clearPair(_ identity: Int) {
            for i in identity * rowsPerPair..<(identity + 1) * rowsPerPair { warmLambda[i] = 0 }
            patchFrictionAnchors[identity] = PatchFrictionAnchor()
            if !warmContactNormals.isEmpty {
                for i in identity * contactsPerPair..<(identity + 1) * contactsPerPair { warmContactNormals[i] = .zero }
            }
        }
        for p in pairBodyA.indices where worlds.contains(model.pairWorld(pairBodyA[p], pairBodyB[p])) {
            nativeFeatureSlots[p] = SteelContactFeatureSlots()
            clearPair(p)
        }
        for (key, identity) in externalPairIdentity where worlds.contains(Int(key.world)) {
            clearPair(identity)
            externalPairIdentity[key] = nil
            externalPairKeyByIdentity[identity] = nil
            externalFeatureSlots[identity] = SteelContactFeatureSlots()
        }
        let closureBase = contactPairWarmCapacity * rowsPerPair
        for w in worlds {
            constraintOverflow[w] = false
            for c in Int(model.closureWorldStart[w])..<Int(model.closureWorldStart[w + 1]) {
                closureBroken[c] = false
                for i in 0..<6 { warmLambda[closureBase + c * 6 + i] = 0 }
                if c < dahlClosureInitialized.count {
                    dahlClosureInitialized[c] = false
                    dahlClosureStrain[c] = .zero
                    dahlClosureStress[c] = .zero
                }
            }
            for i in 0..<capacity.maxRowsPerWorld {
                rows[w].lambda[i] = 0
                positionLambdaSnapshot[w][i] = 0
            }
        }
        for art in 0..<model.articulationCount where worlds.contains(Int(model.articulationWorld[art])) {
            if art < carriedValid.count {
                carriedValid[art] = false
            }
            if !dahlJointInitialized.isEmpty {
                for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) where j < dahlJointInitialized.count {
                    dahlJointInitialized[j] = false
                    dahlJointStrain[j] = .zero
                    dahlJointStress[j] = .zero
                }
            }
        }
        if mask.includesGlobal {
            constraintOverflow[model.worldCount] = false
        }
        if mask.isAllLocalWorlds { previousWarmDt = nil }
    }
}

extension SteelMetalSolver: SteelMaskedResettableSolver {
    var resetWorldCount: Int { model.worldCount }

    /// Clear the solver history of the selected worlds only (Newton
    /// `reset(state, world_mask)`); write and upload their state separately.
    /// Call between runs: it edits shared buffers on the host.
    public func resetHistory(worldMask: [Bool]) throws {
        try performHistoryReset(worldMask: worldMask)
    }

    func applyHistoryReset(_ mask: SteelWorldResetMask, explicitMask: Bool) {
        let worlds = mask.selectedWorlds
        guard !worlds.isEmpty else { return }
        invalidateObservations(worlds: worlds)
        clearBodyParentForces(worlds: worlds)
        invalidateMassMatrix(worlds: worlds)
        let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
        for w in worlds {
            rodTree?.resetWarmStart(world: w)
        }
        if contactStorage == .compatible {
            let starts = bModel["worldPairStart"]!.contents().assumingMemoryBound(to: Int32.self)
            for w in worlds {
                for p in Int(starts[w])..<Int(starts[w + 1]) { clearPairHistory(p) }
            }
        }
        var released: [Int32] = []
        for (key, identity) in externalPairIdentities where worlds.contains(Int(key.world)) {
            clearPairHistory(Int(identity), staged: false)
            externalPairIdentities[key] = nil
            externalPairKeyByIdentity[Int(identity)] = nil
            externalFeatureSlots[Int(identity)] = SteelContactFeatureSlots()
            if Int(identity) < externalReservedIdentities.count {
                externalReservedIdentities[Int(identity)] = false
            }
            released.append(identity)
        }
        if !released.isEmpty {
            let gone = Set(released)
            externalActiveIdentities.removeAll { gone.contains($0) }
        }
        let closures = bModel["closures"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let closureMeta = bModel["closures"]!.contents().assumingMemoryBound(to: SIMD4<Int32>.self)
        let rowLambda = bRowLambda.contents().assumingMemoryBound(to: Float.self)
        let positionLambda = bPositionLambda.contents().assumingMemoryBound(to: Float.self)
        let rows = capacity.maxRowsPerWorld
        let flags = constraintAccounting?.contents().assumingMemoryBound(to: UInt32.self)
        let diag = bRunDiagnostics.contents()
        let savedCompoundStride = capacity.maxContactPairsPerWorld * CompoundPatches.savedStride
        for w in worlds {
            if let saved = compoundPatches?.history, (w + 1) * savedCompoundStride <= saved.length {
                memset(saved.contents().advanced(by: w * savedCompoundStride), 0, savedCompoundStride)
            }
            (diag + w * 16).initializeMemory(as: UInt32.self, repeating: 0, count: 4)
            flags?[w] = 0
            let cw = closureRecordWords
            for c in Int(model.closureWorldStart[w])..<Int(model.closureWorldStart[w + 1]) {
                let base = Int(closureMeta[c * cw].w)
                for i in 0..<6 { warm[base + i] = 0 }
                closures[c * cw + 4].z = closures[c * cw + 5].w
                if hasCableClosures {
                    closures[c * cw + 12].w = 0
                    closures[c * cw + 14] = .zero
                    closures[c * cw + 15] = .zero
                }
            }
            for i in w * rows..<(w + 1) * rows {
                rowLambda[i] = 0
                positionLambda[i] = 0
            }
        }
        if mask.includesGlobal {
            flags?[model.worldCount] = 0
        }
        let arts = (0..<model.articulationCount).filter { worlds.contains(Int(model.articulationWorld[$0])) }
        let sleep = bSleepState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        let asleep = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        let quietPoses = bSleepQuietPose.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for art in arts {
            sleep[art] = .zero
            asleep[art] = 0
            for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                quietPoses[2 * Int(model.jointChild[j])] = .zero
            }
        }
        if let bCableState {
            let cableVecs = bCableState.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            let validBase = 2 * model.jointCount + 4 * model.bodyCount
            for art in arts {
                cableVecs[validBase + art] = .zero
                for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                    cableVecs[2 * j] = .zero
                    cableVecs[2 * j + 1] = .zero
                }
            }
        }
    }

    /// Clear one contact pair's warm impulses, friction anchor and patches, warm normals and, for a
    /// built-in pair, its staged contacts.
    func clearPairHistory(_ identity: Int, staged: Bool = true) {
        let rowsPerPair = SteelWarmLayout.rowsPerPair
        let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
        for i in identity * rowsPerPair..<(identity + 1) * rowsPerPair { warm[i] = 0 }
        // A cleared anchor must look like one at the start of a run: there the
        // shaders see `meta.x + 1 == stepIndex` with meta.x = 0, stepIndex = 1.
        let anchorBytes = Self.patchFrictionAnchorStride
        let anchor = bPatchFrictionAnchor.contents().advanced(by: identity * anchorBytes)
        memset(anchor, 0, anchorBytes)
        anchor.advanced(by: 64).assumingMemoryBound(to: UInt32.self).pointee = UInt32(truncatingIfNeeded: stepCounter)
        clearFrictionPatches(pair: identity)
        if let normals = bNewtonWarmNormals {
            let stride = Self.slotsPerPair * 16
            if (identity + 1) * stride <= normals.length {
                memset(normals.contents().advanced(by: identity * stride), 0, stride)
            }
        }
        if staged {
            let stagedBytes = bStaged.length / max(warmPairCapacity, 1)
            memset(bStaged.contents().advanced(by: identity * stagedBytes), 0, stagedBytes)
        }
    }
}
