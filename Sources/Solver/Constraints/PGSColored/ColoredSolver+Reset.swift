// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene

extension ColoredSolver: SteelMaskedResettableSolver {
    var resetWorldCount: Int { batchWorlds * logicalWorlds }

    func makeResetMaskError(_ message: String) -> Error {
        ColoredSolverError.scene(message)
    }

    func prepareForReset() throws {
        waitUntilIdle()
    }

    /// Restores the scene's initial state. Call with no frame in flight.
    public func reset() {
        reset(using: scene)
    }

    /// Load another initial state of the same packed layout without recompiling kernels. Live
    /// model edits persist when the packed model tables are the uploaded ones; other tables replace them.
    public func reset(initialStateOf packed: ColoredPackedScene) throws {
        try validateResetLayout(packed)
        reset(using: packed)
    }

    /// Clear carried impulses, anchors, sleep and cached factors without writing simulation state.
    /// A mask selects source worlds in batch order, followed by an optional global entry. History
    /// is kept per batch plane: selecting any world of a plane clears the history of that whole
    /// plane. A full reset restarts factor/color cadence and retains the simulation clock.
    public func resetHistory(worldMask: [Bool]? = nil) throws {
        try performHistoryReset(worldMask: worldMask)
    }

    /// Replace the selected source bodies and joint coordinates, preserving all other planes.
    public func resetState(from packed: ColoredPackedScene, worldMask: [Bool]) throws {
        try validateSameModel(packed)
        guard packed.bodyWorlds == scene.bodyWorlds, packed.shapeWorlds == scene.shapeWorlds else {
            throw ColoredSolverError.scene("masked state must use the same world ownership")
        }
        let parsed = try SteelWorldResetMask(worldMask, worldCount: resetWorldCount, errorFactory: makeResetMaskError)
        waitUntilIdle()
        applySelectedReset(parsed, source: packed, explicitMask: true)
    }

    /// Restore selected independent worlds atomically with respect to validation.
    /// World clocks and unselected contact histories retain their current values.
    public func reset(worlds: [Int: ColoredPackedScene]) throws {
        for (world, packed) in worlds {
            guard (0..<batchWorlds).contains(world) else { throw ColoredSolverError.scene("invalid world index") }
            try validateSameModel(packed)
        }
        waitUntilIdle()
        for (world, packed) in worlds { resetPlane(world, using: packed) }
        invalidateForceObservations(worlds: worlds.keys)
    }

    func applyHistoryReset(_ mask: SteelWorldResetMask, explicitMask: Bool) {
        applySelectedReset(mask, source: nil, explicitMask: explicitMask)
    }

    func reset(using packed: ColoredPackedScene) {
        waitUntilIdle()
        let model = (floats: packed.buffers[.sceneFloats], words: packed.buffers[.sceneWords])
        if uploadedModel.map({ $0.floats != model.floats || $0.words != model.words }) ?? true {
            for table in [ColoredBuffer.sceneFloats, .sceneWords] {
                let buffer = buffers[table]!
                memset(buffer.contents(), 0, buffer.length)
                if table == .sceneFloats,
                   perWorldSceneFloats,
                   let perWorld = initialPerWorldSceneFloats,
                   packed.buffers[.sceneFloats] == scene.buffers[.sceneFloats]
                {
                    let planeBytes = buffer.length / batchWorlds
                    for world in 0..<batchWorlds {
                        perWorld[world].withUnsafeBytes { bytes in
                            guard let base = bytes.baseAddress else { return }
                            (buffer.contents() + world * planeBytes).copyMemory(from: base, byteCount: min(bytes.count, planeBytes))
                        }
                    }
                } else {
                    packed.buffers[table]?.initial?.withUnsafeBytes { bytes in
                        guard let base = bytes.baseAddress else { return }
                        let planes = table == .sceneFloats && perWorldSceneFloats ? batchWorlds : 1
                        for world in 0..<planes {
                            (buffer.contents() + world * (buffer.length / planes)).copyMemory(from: base, byteCount: bytes.count)
                        }
                    }
                }
            }
            uploadedModel = model
        }
        if !usesSharedMeshSDFBuffers && uploadedMeshSDF != packed.meshSDFBuffers {
            for (buffer, contents) in zip(meshSDFBuffers, packed.meshSDFBuffers) {
                contents.copy(to: .init(start: buffer.contents(), count: buffer.length))
            }
            uploadedMeshSDF = packed.meshSDFBuffers
        }
        for world in 0..<batchWorlds { resetPlane(world, using: packed) }
        narrowGroups = 1024
        frame = 0
        observationTimeStep = 0
        observationWorlds.removeAll()
        time = 0
        lastAdvanceGPUSeconds = nil
        substepCount = 0
        prepBlockCount = 0
        phase = 0
        pick = nil
    }

    private func resetPlane(_ world: Int, using packed: ColoredPackedScene) {
        hadBodyWrenches = hadBodyWrenches || packed.hasInitialBodyWrenches
        for (key, contents) in packed.buffers where key != .sceneFloats && key != .sceneWords {
            let target = buffers[key]!
            if target.storageMode == .private { continue }
            let plane = worldContents(target, world)
            let planeBytes = target.length / batchWorlds
            memset(plane, 0, planeBytes)
            if let perWorld = initialPerWorldBuffers?[key],
               world < perWorld.count,
               packed.buffers[key] == scene.buffers[key]
            {
                perWorld[world].withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress {
                        plane.copyMemory(from: base, byteCount: min(bytes.count, planeBytes))
                    }
                }
            } else {
                contents.initial?.withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress { plane.copyMemory(from: base, byteCount: bytes.count) }
                }
            }
        }
        for buffer in [jointResponse, closureRows, motion] {
            memset(worldContents(buffer, world), 0, buffer.length / batchWorlds)
        }
        let bodies = scene.bodyCount, initialMotion = worldContents(motion, world)
        let twists = worldContents(buffers[.twists]!, world)
        for copy in 0..<2 { (initialMotion + copy * bodies * 32).copyMemory(from: twists, byteCount: bodies * 32) }
        let poses = worldContents(buffers[.poses]!, world)
        for body in 0..<bodies {
            (initialMotion + bodies * 64 + body * 16).copyMemory(from: poses + body * 32, byteCount: 16)
        }
        if !gravityState.worldOverrides.isEmpty { writeGravity(world: world) }
        worldContents(buffers[.counters]!, world).storeBytes(of: 1, toByteOffset: 12, as: UInt32.self)
    }

    private func validateResetLayout(_ packed: ColoredPackedScene) throws {
        let layoutIndependent = Set(["F_GRID_X", "F_GRID_Y", "F_GRID_Z", "PWG"])
        guard packed.constants.filter({ !layoutIndependent.contains($0.key) }) == scene.constants.filter({ !layoutIndependent.contains($0.key) }),
              packed.meshSDFBuffers.map(\.size) == scene.meshSDFBuffers.map(\.size),
              packed.buffers.allSatisfy({ scene.buffers[$0.key]?.size == $0.value.size })
        else { throw ColoredSolverError.scene("reset changed the packed scene layout") }
    }

    /// A per-world reset loads another initial state of the uploaded model; live edits persist.
    private func validateSameModel(_ packed: ColoredPackedScene) throws {
        try validateResetLayout(packed)
        guard let uploadedModel, packed.buffers[.sceneFloats] == uploadedModel.floats,
              packed.buffers[.sceneWords] == uploadedModel.words, packed.meshSDFBuffers == uploadedMeshSDF else {
            throw ColoredSolverError.scene("independent states must share the same model tables")
        }
    }

    private func applySelectedReset(_ mask: SteelWorldResetMask, source: ColoredPackedScene?, explicitMask: Bool) {
        let topology = scene.articulationState
        let bodyOwners = scene.bodyWorlds.isEmpty ? Array(repeating: 0, count: scene.bodyCount) : scene.bodyWorlds
        let selected = mask.selectedPlanes(
            batchWorlds: batchWorlds,
            logicalWorlds: logicalWorlds,
            hasGlobalBodies: scene.bodyWorlds.contains(-1))
        var planes: [Int] = []
        for entry in selected {
            planes.append(entry.plane)
            if let source {
                func isSelected(_ world: Int) -> Bool { world < 0 ? mask.includesGlobal : entry.worlds[world] }
                copyState(
                    from: source,
                    plane: entry.plane,
                    bodies: bodyOwners.indices.filter { isSelected(bodyOwners[$0]) },
                    articulations: topology.indices.filter { isSelected(topology[$0].world) },
                    all: entry.allSelected)
            }
            clearHistory(plane: entry.plane, fractures: source != nil)
        }
        if source != nil { invalidateForceObservations(worlds: planes) }
        resetConstraintFlags(mask: mask.rawMask)
        if !explicitMask {
            substepCount = 0
            prepBlockCount = 0
        }
    }

    /// Copy the selected bodies' poses and twists and their articulations' coordinates and rates.
    private func copyState(from source: ColoredPackedScene, plane: Int, bodies: [Int], articulations: [Int], all: Bool) {
        let poses = worldContents(buffers[.poses]!, plane).assumingMemoryBound(to: SIMD4<Float>.self)
        let twists = worldContents(buffers[.twists]!, plane).assumingMemoryBound(to: SIMD4<Float>.self)
        let art = worldContents(buffers[.articulations]!, plane).assumingMemoryBound(to: Float.self)
        func copySpatial(_ key: ColoredBuffer, _ target: UnsafeMutablePointer<SIMD4<Float>>) {
            guard let bytes = source.buffers[key]?.initial else {
                for b in bodies { target[2 * b] = .zero; target[2 * b + 1] = .zero }
                return
            }
            bytes.withUnsafeBytes { raw in
                let initial = raw.bindMemory(to: SIMD4<Float>.self)
                for b in bodies {
                    target[2 * b] = initial[2 * b]
                    target[2 * b + 1] = initial[2 * b + 1]
                }
            }
        }
        copySpatial(.poses, poses)
        copySpatial(.twists, twists)
        let topology = scene.articulationState
        let configuration = Int(scene.constants["A_Q"]!), rates = Int(scene.constants["A_QD"]!)
        var slices: [Range<Int>] = []
        if topology.isEmpty && all {
            // Prepacked single-world assets predate the host source-world ownership tables.
            slices.append(configuration..<(rates + Int(scene.constants["ND"] ?? 0)))
        } else {
            for a in articulations {
                let layout = topology[a]
                slices.append((configuration + layout.coordinates.lowerBound)..<(configuration + layout.coordinates.upperBound))
                slices.append((rates + layout.rates.lowerBound)..<(rates + layout.rates.upperBound))
            }
        }
        if let bytes = source.buffers[.articulations]?.initial {
            bytes.withUnsafeBytes { raw in
                let initial = raw.bindMemory(to: Float.self)
                for range in slices where !range.isEmpty {
                    (art + range.lowerBound).update(from: initial.baseAddress! + range.lowerBound, count: range.count)
                }
            }
        } else {
            for range in slices where !range.isEmpty { memset(art + range.lowerBound, 0, 4 * range.count) }
        }
    }

    /// Forget a plane's warm starts, anchors, closure impulses, sleep, previous poses and cached
    /// factors. `fractures` also clears the closures' broken state.
    private func clearHistory(plane: Int, fractures: Bool) {
        memset(worldContents(frictionHistory, plane), 0, buffers[.warmStart]!.length / batchWorlds)
        let sched = worldContents(buffers[.schedule]!, plane).assumingMemoryBound(to: UInt32.self)
        if let wwin = scene.constants["S_WWIN"], let wh = scene.constants["WH"] {
            memset(sched + Int(wwin), 0, Int(wh) * 4)
        }
        for key in ["S_WH_COUNT", "S_AH_COUNT", "S_PATCH_COUNT"] {
            if let offset = scene.constants[key] { memset(sched + Int(offset), 0, 8) }
        }
        // Closure rows carry warm-start impulses and, once fractured, the broken state.
        if let pins = scene.constants["NPIN"], pins > 0 {
            let rows = worldContents(closureRows, plane).assumingMemoryBound(to: SIMD4<Float>.self)
            for i in 0..<Int(pins) {
                let base = i * ColoredScenePacker.closureRecords
                rows[base + 39] = .zero
                rows[base + 40] = .zero
                if fractures { rows[base + 41] = .zero }
            }
        }
        let poses = worldContents(buffers[.poses]!, plane).assumingMemoryBound(to: SIMD4<Float>.self)
        let twists = worldContents(buffers[.twists]!, plane).assumingMemoryBound(to: SIMD4<Float>.self)
        let art = worldContents(buffers[.articulations]!, plane).assumingMemoryBound(to: Float.self)
        let past = worldContents(motion, plane).assumingMemoryBound(to: SIMD4<Float>.self)
        let lastPose = Int(scene.constants["P_PREV"]!), sleep = Int(scene.constants["A_SLP"]!)
        let bodies = scene.bodyCount, articulations = Int(scene.constants["NA"] ?? 0)
        memset(art + sleep, 0, 16 * (bodies + articulations))
        if let sleepPose = scene.constants["A_SLP_POSE"] {
            memset(art + Int(sleepPose), 0, 32 * max(bodies, 1))
        }
        for b in 0..<bodies {
            for axis in 0..<2 {
                poses[lastPose + 2 * b + axis] = poses[2 * b + axis]
                past[2 * b + axis] = twists[2 * b + axis]
                past[2 * bodies + 2 * b + axis] = twists[2 * b + axis]
            }
            past[4 * bodies + b] = poses[2 * b]
        }
        if let cache = scene.constants["A_MASS_DT"] { memset(art + Int(cache), 0, 4 * articulations) }
        if scene.constants["HAS_CABLE_DAHL"] == 1, let dahl = scene.constants["A_CABLE_DAHL"] {
            let links = max(Int(scene.constants["NL"] ?? 0), 1)
            memset(art + Int(dahl), 0, 4 * links * 8)
        }
        // Rebuild contact geometry before reusing any pre-reset witnesses.
        let counters = worldContents(buffers[.counters]!, plane).assumingMemoryBound(to: UInt32.self)
        counters[3] = 1
        let stats = worldContents(buffers[.statistics]!, plane).assumingMemoryBound(to: UInt32.self)
        for i in [2, 4, 7, 9, 10, 12] { stats[i] = 0 }
        if scene.constants["HAS_CURVED"] == 1 { counters[Int(scene.constants["CURVED_QUERY_STATUS"]!)] = 0 }
    }
}
