// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

extension SceneDescription {
    /// A local world's bodies, constraints, filters and visuals, in source order. Each projection
    /// retains shared static shapes and standalone prescribed global bodies. Its state arrays have
    /// that world's natural lengths, so scene compilation and simulation use ordinary local indices.
    public func localWorld(_ world: Int) throws -> SceneDescription {
        try validate()
        guard (0..<worldCount).contains(world) else { throw SceneDescriptionError("world", "local world index out of range") }
        let global = Set(bodies.indices.filter { bodies[$0].world < 0 })
        // Responsive globals are owned by local world zero. A separate model for another world
        // cannot compute the shared body's motion or report the coupled contact's overflow.
        if world != 0 && !global.isEmpty {
            let root = Set(joints.filter { $0.parent == nil && $0.kind == .free && !$0.isLoopClosure }.map(\.child))
            let interior = Set(joints.compactMap(\.parent))
            if let body = global.sorted().first(where: { bodies[$0].passthrough == nil && (!bodies[$0].kinematic || !root.contains($0) || interior.contains($0)) }) {
                throw SceneCompileError.unsupported(.init(.worlds, "bodies[\(body)]",
                    "independent local models can share only a standalone prescribed global free body"))
            }
        }
        let sourceBodies = bodies.indices.filter { bodies[$0].world == world || global.contains($0) }
        let body = Dictionary(uniqueKeysWithValues: sourceBodies.enumerated().map { ($1, $0) })
        let sourceJoints = joints.indices.filter { body[joints[$0].child] != nil }
        let joint = Dictionary(uniqueKeysWithValues: sourceJoints.enumerated().map { ($1, $0) })
        func localJoint(_ source: Int) throws -> Int {
            guard let local = joint[source] else { throw SceneDescriptionError("joints[\(source)]", "constraint spans local worlds") }
            return local
        }

        var local = self
        local.worldCount = 1
        if !worldGravities.isEmpty {
            guard worldGravities.count == worldCount else { throw SceneDescriptionError("worldGravities", "world count mismatch") }
            local.gravity = worldGravities[world]
            local.worldGravities = []
        }
        local.importedEqualities = importedEqualities.filter { $0.world == world || $0.world < 0 }.map {
            .init(hasProjection: $0.hasProjection, enabled: $0.enabled)
        }
        local.bodies = sourceBodies.map { index in
            var record = bodies[index]
            if record.world < 0 && !worldGravities.isEmpty { record.sourceGravity = gravity }
            record.world = 0
            return record
        }
        local.joints = try sourceJoints.map { source in
            var record = joints[source]
            if let parent = record.parent {
                guard let index = body[parent] else { throw SceneDescriptionError("joints[\(source)].parent", "tree or loop spans local worlds") }
                record.parent = index
            }
            record.child = body[record.child]!
            if var mimic = record.mimic {
                mimic.leader = try localJoint(mimic.leader)
                record.mimic = mimic
            }
            return record
        }
        local.mimicConstraints = try mimicConstraints.compactMap { source in
            guard let follower = joint[source.follower] else { return nil }
            var record = source
            record.follower = follower
            record.relationship.leader = try localJoint(source.relationship.leader)
            return record
        }
        let sourceShapes = shapes.indices.filter { index in
            let s = shapes[index]
            if let b = s.body { return body[b] != nil }
            return (s.world ?? -1) < 0 || s.world == world
        }
        let shape = Dictionary(uniqueKeysWithValues: sourceShapes.enumerated().map { ($1, $0) })
        local.shapes = sourceShapes.map { i in
            var record = shapes[i]
            record.body = record.body.flatMap { body[$0] }
            record.world = nil
            return record
        }
        local.excludedShapePairs = excludedShapePairs.compactMap { pair in
            guard let a = shape[pair.a], let b = shape[pair.b] else { return nil }
            return ShapePair(a, b)
        }
        local.visuals = visuals.compactMap { source in
            var record = source
            if let b = source.body {
                guard let index = body[b] else { return nil }
                record.body = index
            }
            return record
        }
        local.actuators = actuators.compactMap { source in
            guard let index = joint[source.joint] else { return nil }
            var record = source
            record.joint = index
            return record
        }
        return local
    }

    /// `count` copies of this single-world description as one multi-world description: world `w`
    /// holds copies of every body, joint and body shape (body `b` becomes `w * bodies.count + b`),
    /// static shapes are kept once and shared by every world, shape-pair exclusions are copied per
    /// world. Visuals and actuators stay world 0's (viewers draw one world and instance it;
    /// controllers address per-world dofs).
    /// The copies overlap in space; worlds never collide with each other.
    ///
    /// Throws `SceneDescriptionError` when `count < 1` or the description already has several
    /// worlds.
    public func replicated(worlds count: Int) throws -> SceneDescription {
        guard count >= 1 else {
            throw SceneDescriptionError("worldCount", "at least one world is needed, asked for \(count)")
        }
        guard worldCount == 1 else {
            throw SceneDescriptionError(
                "worldCount",
                "the description already has \(worldCount) worlds; only a single-world one can be replicated")
        }
        guard count > 1 else { return self }
        let nb = bodies.count, nj = joints.count
        var out = self
        out.worldCount = count
        if let uniform = worldGravities.first { out.gravity = uniform; out.worldGravities = [] }
        out.importedEqualities = (0..<count).flatMap { world in
            importedEqualities.map { ImportedEquality(hasProjection: $0.hasProjection, enabled: $0.enabled, world: world) }
        }
        out.bodies = (0..<count).flatMap { w in
            bodies.map { b in
                var c = b
                c.world = w
                return c
            }
        }
        out.joints = (0..<count).flatMap { w in
            joints.map { j in
                var c = j
                c.parent = j.parent.map { $0 + w * nb }
                c.child = j.child + w * nb
                c.mimic = j.mimic.map { m in
                    var n = m
                    n.leader += w * nj
                    return n
                }
                return c
            }
        }
        out.mimicConstraints = (0..<count).flatMap { w in
            mimicConstraints.map { m in
                var copy = m
                copy.follower += w * nj
                copy.relationship.leader += w * nj
                return copy
            }
        }
        var shapes: [Shape] = []
        var index = [[Int]](repeating: [], count: count)
        for w in 0..<count {
            for (s, shape) in self.shapes.enumerated() {
                if shape.body == nil {
                    if w == 0 {
                        index[0].append(shapes.count)
                        var c = shape
                        c.world = nil
                        shapes.append(c)
                    } else {
                        index[w].append(index[0][s])
                    }
                    continue
                }
                var c = shape
                c.body = shape.body.map { $0 + w * nb }
                index[w].append(shapes.count)
                shapes.append(c)
            }
        }
        out.shapes = shapes
        out.excludedShapePairs = Array(
            Set(
                (0..<count).flatMap { w in
                    excludedShapePairs.map { ShapePair(index[w][$0.a], index[w][$0.b]) }
                })
        ).sorted { ($0.a, $0.b) < ($1.a, $1.b) }
        return out
    }

    /// Extract an ordered list of local worlds (`selectedWorlds`, each in `0..<worldCount`, unique)
    /// into a self-contained multi-world `SceneDescription` with `worldCount == selectedWorlds.count`.
    ///
    /// - Shared static shapes (`body == nil, (world ?? -1) < 0`) are kept once (`world = nil`).
    /// - Standalone prescribed/kinematic global free bodies (`world < 0`) are mirrored into every
    ///   selected world so each world sees the same moving kinematic support with zero coupling.
    /// - Responsive global articulations (`world < 0`) are attached to world `0` when world `0` is
    ///   present in `selectedWorlds` (matching Newton's solve-world-0 ownership rule).
    public func subset(worlds selectedWorlds: [Int]) throws -> SceneDescription {
        try validate()
        guard !selectedWorlds.isEmpty else {
            throw SceneDescriptionError("worlds", "at least one world must be selected")
        }
        var seen = Set<Int>()
        for w in selectedWorlds {
            guard (0..<worldCount).contains(w) else {
                throw SceneDescriptionError("worlds", "world index \(w) out of range 0..<\(worldCount)")
            }
            guard seen.insert(w).inserted else {
                throw SceneDescriptionError("worlds", "duplicate world index \(w)")
            }
        }
        if selectedWorlds.count == 1 && !bodies.contains(where: { $0.world < 0 }) {
            return try localWorld(selectedWorlds[0])
        }
        if selectedWorlds.count == worldCount, selectedWorlds.elementsEqual(0..<worldCount),
           !bodies.contains(where: { $0.world < 0 })
        {
            return self
        }

        let globalBodies = Set(bodies.indices.filter { bodies[$0].world < 0 })
        let freeRoots = Set(joints.filter { $0.parent == nil && $0.kind == .free && !$0.isLoopClosure }.map(\.child))
        let interior = Set(joints.compactMap(\.parent))
        var mirroredGlobals = Set<Int>()
        var responsiveGlobals = Set<Int>()
        for b in globalBodies {
            let standalonePrescribed =
                bodies[b].passthrough != nil
                || (bodies[b].kinematic && freeRoots.contains(b) && !interior.contains(b))
            if standalonePrescribed {
                mirroredGlobals.insert(b)
            } else {
                responsiveGlobals.insert(b)
            }
        }
        // Any global body in the same tree as a responsive global stays responsive (attached to world 0).
        if !responsiveGlobals.isEmpty {
            var changed = true
            while changed {
                changed = false
                for j in joints where !j.isLoopClosure {
                    if let p = j.parent {
                        let pr = responsiveGlobals.contains(p), cr = responsiveGlobals.contains(j.child)
                        if pr != cr {
                            if globalBodies.contains(p) { responsiveGlobals.insert(p); mirroredGlobals.remove(p); changed = true }
                            if globalBodies.contains(j.child) { responsiveGlobals.insert(j.child); mirroredGlobals.remove(j.child); changed = true }
                        }
                    }
                }
            }
        }

        let newWorldOfSource: [Int: Int] = Dictionary(uniqueKeysWithValues: selectedWorlds.enumerated().map { ($1, $0) })
        let worldZeroSlot = newWorldOfSource[0]

        var out = self
        out.worldCount = selectedWorlds.count
        out.bodies = []
        out.joints = []
        out.mimicConstraints = []
        out.importedEqualities = []
        out.shapes = []
        out.excludedShapePairs = []
        out.visuals = []
        out.actuators = []

        if !worldGravities.isEmpty {
            guard worldGravities.count == worldCount else {
                throw SceneDescriptionError("worldGravities", "world count mismatch")
            }
            if selectedWorlds.count == 1 {
                out.gravity = worldGravities[selectedWorlds[0]]
                out.worldGravities = []
            } else {
                out.worldGravities = selectedWorlds.map { worldGravities[$0] }
            }
        }

        // Map source body/joint/shape -> destination indices per local world slot (and shared static shapes).
        var bodyMapPerSlot = [[Int: Int]](repeating: [:], count: selectedWorlds.count)
        var jointMapPerSlot = [[Int: Int]](repeating: [:], count: selectedWorlds.count)
        var shapeMapPerSlot = [[Int: Int]](repeating: [:], count: selectedWorlds.count)
        var sharedStaticShapeMap: [Int: Int] = [:]

        // 1. Bodies per selected world (in source order per world).
        for (slot, srcWorld) in selectedWorlds.enumerated() {
            for b in bodies.indices {
                let bw = bodies[b].world
                let include =
                    bw == srcWorld
                    || mirroredGlobals.contains(b)
                    || (srcWorld == 0 && responsiveGlobals.contains(b))
                guard include else { continue }
                var record = bodies[b]
                if bw < 0 && !worldGravities.isEmpty { record.sourceGravity = gravity }
                record.world = slot
                bodyMapPerSlot[slot][b] = out.bodies.count
                out.bodies.append(record)
            }
        }

        // 2. Joints per selected world.
        for (slot, _) in selectedWorlds.enumerated() {
            let bMap = bodyMapPerSlot[slot]
            for j in joints.indices {
                guard let childDst = bMap[joints[j].child] else { continue }
                var record = joints[j]
                if let parent = record.parent {
                    guard let parentDst = bMap[parent] else {
                        throw SceneDescriptionError("joints[\(j)].parent", "tree or loop spans local worlds")
                    }
                    record.parent = parentDst
                }
                record.child = childDst
                jointMapPerSlot[slot][j] = out.joints.count
                out.joints.append(record)
            }
            // Remap joint-owned mimics inside this slot.
            for j in joints.indices {
                guard let dstJ = jointMapPerSlot[slot][j], var mimic = out.joints[dstJ].mimic else { continue }
                guard let dstLeader = jointMapPerSlot[slot][mimic.leader] else {
                    throw SceneDescriptionError("joints[\(j)].mimic", "mimic constraint spans local worlds")
                }
                mimic.leader = dstLeader
                out.joints[dstJ].mimic = mimic
            }
            // Remap explicit mimic constraints.
            for m in mimicConstraints {
                guard let dstFollower = jointMapPerSlot[slot][m.follower] else { continue }
                guard let dstLeader = jointMapPerSlot[slot][m.relationship.leader] else {
                    throw SceneDescriptionError("mimicConstraints", "mimic constraint spans local worlds")
                }
                var copy = m
                copy.follower = dstFollower
                copy.relationship.leader = dstLeader
                out.mimicConstraints.append(copy)
            }
        }

        // 3. Imported equalities.
        for (slot, srcWorld) in selectedWorlds.enumerated() {
            for eq in importedEqualities where eq.world == srcWorld || (eq.world < 0 && (srcWorld == 0 || responsiveGlobals.isEmpty)) {
                out.importedEqualities.append(.init(hasProjection: eq.hasProjection, enabled: eq.enabled, world: slot))
            }
        }

        // 4. Shared static shapes once (`world = nil`), then per-world shapes.
        for (i, s) in shapes.enumerated() where s.body == nil && (s.world ?? -1) < 0 {
            var copy = s
            copy.world = nil
            sharedStaticShapeMap[i] = out.shapes.count
            out.shapes.append(copy)
        }
        for (slot, srcWorld) in selectedWorlds.enumerated() {
            let bMap = bodyMapPerSlot[slot]
            for (i, s) in shapes.enumerated() {
                if let b = s.body {
                    guard let dstBody = bMap[b] else { continue }
                    var copy = s
                    copy.body = dstBody
                    copy.world = nil
                    shapeMapPerSlot[slot][i] = out.shapes.count
                    out.shapes.append(copy)
                } else if s.world == srcWorld {
                    var copy = s
                    copy.world = slot
                    shapeMapPerSlot[slot][i] = out.shapes.count
                    out.shapes.append(copy)
                }
            }
        }

        // 5. Excluded shape pairs (preserving shared-static vs per-world and intra-world exclusions).
        var excluded = Set<ShapePair>()
        for pair in excludedShapePairs {
            let sa = sharedStaticShapeMap[pair.a]
            let sb = sharedStaticShapeMap[pair.b]
            if let sa, let sb {
                excluded.insert(ShapePair(sa, sb))
                continue
            }
            for slot in 0..<selectedWorlds.count {
                let da = sa ?? shapeMapPerSlot[slot][pair.a]
                let db = sb ?? shapeMapPerSlot[slot][pair.b]
                if let da, let db, da != db {
                    excluded.insert(ShapePair(da, db))
                }
            }
        }
        out.excludedShapePairs = excluded.sorted { ($0.a, $0.b) < ($1.a, $1.b) }

        // 6. Visuals & actuators (keep world-0 slot if present, else slot 0, matching replicated()).
        let refSlot = worldZeroSlot ?? 0
        let refBMap = bodyMapPerSlot[refSlot]
        let refJMap = jointMapPerSlot[refSlot]
        out.visuals = visuals.compactMap { v in
            var copy = v
            if let b = v.body {
                guard let dst = refBMap[b] else { return nil }
                copy.body = dst
            }
            return copy
        }
        out.actuators = actuators.compactMap { a in
            guard let dst = refJMap[a.joint] else { return nil }
            var copy = a
            copy.joint = dst
            return copy
        }
        return out
    }

    /// Combine several `SceneDescription`s (each having 1 or more worlds) into a single
    /// multi-world `SceneDescription` containing the union of all their worlds in order.
    ///
    /// Global static shapes (`body == nil, (world ?? -1) < 0`) authored on individual inputs become
    /// local static shapes of that input's worlds (unless passed explicitly in `sharedStaticShapes`),
    /// so combining scenes with different ground planes or static environments preserves each world's
    /// exact static geometry.
    public static func combining(
        _ scenes: [SceneDescription],
        name: String? = nil,
        sharedStaticShapes: [Shape] = []
    ) throws -> SceneDescription {
        guard let first = scenes.first else {
            throw SceneDescriptionError("scenes", "combining requires at least one scene")
        }
        var out = SceneDescription(name: name ?? first.name)
        out.gravity = first.gravity
        out.timing = first.timing
        out.solver = first.solver
        out.camera = first.camera
        out.worldCount = 0

        var perWorldGravities: [SIMD3<Double>] = []
        var gravitiesDiffer = false

        for s in sharedStaticShapes {
            var copy = s
            copy.body = nil
            copy.world = nil
            out.shapes.append(copy)
        }

        for (sceneIdx, rawScene) in scenes.enumerated() {
            try rawScene.validate()
            if rawScene.bodies.contains(where: { $0.world < 0 }) {
                throw SceneDescriptionError("scenes[\(sceneIdx)]", "combining does not support world < 0 moving bodies; use world-local bodies or sharedStaticShapes")
            }
            let worldBase = out.worldCount
            let bodyBase = out.bodies.count
            let jointBase = out.joints.count
            out.worldCount += rawScene.worldCount

            for lw in 0..<rawScene.worldCount {
                let g = rawScene.worldGravities.isEmpty ? rawScene.gravity : rawScene.worldGravities[lw]
                if g != out.gravity { gravitiesDiffer = true }
                perWorldGravities.append(g)
            }

            for b in rawScene.bodies {
                var copy = b
                copy.world = worldBase + b.world
                out.bodies.append(copy)
            }
            for j in rawScene.joints {
                var copy = j
                copy.parent = j.parent.map { $0 + bodyBase }
                copy.child = j.child + bodyBase
                copy.mimic = j.mimic.map { m in
                    var n = m
                    n.leader += jointBase
                    return n
                }
                out.joints.append(copy)
            }
            for m in rawScene.mimicConstraints {
                var copy = m
                copy.follower += jointBase
                copy.relationship.leader += jointBase
                out.mimicConstraints.append(copy)
            }
            for eq in rawScene.importedEqualities {
                let targetWorld = eq.world < 0 ? worldBase : worldBase + eq.world
                out.importedEqualities.append(.init(hasProjection: eq.hasProjection, enabled: eq.enabled, world: targetWorld))
            }

            // Map shapes of this scene: body shapes map 1:1; static shapes with `world == nil`
            // are scoped to each world of this scene so they do not leak into other combined scenes.
            var shapeMapPerLocalWorld = [[Int: Int]](repeating: [:], count: rawScene.worldCount)
            for (si, s) in rawScene.shapes.enumerated() {
                if let b = s.body {
                    let lw = rawScene.bodies[b].world
                    var copy = s
                    copy.body = b + bodyBase
                    copy.world = nil
                    let idx = out.shapes.count
                    out.shapes.append(copy)
                    shapeMapPerLocalWorld[lw][si] = idx
                } else if let sw = s.world, sw >= 0 {
                    var copy = s
                    copy.world = worldBase + sw
                    let idx = out.shapes.count
                    out.shapes.append(copy)
                    shapeMapPerLocalWorld[sw][si] = idx
                } else {
                    for lw in 0..<rawScene.worldCount {
                        var copy = s
                        copy.world = worldBase + lw
                        let idx = out.shapes.count
                        out.shapes.append(copy)
                        shapeMapPerLocalWorld[lw][si] = idx
                    }
                }
            }
            for pair in rawScene.excludedShapePairs {
                for lw in 0..<rawScene.worldCount {
                    if let a = shapeMapPerLocalWorld[lw][pair.a], let b = shapeMapPerLocalWorld[lw][pair.b], a != b {
                        out.excludedShapePairs.append(ShapePair(a, b))
                    }
                }
            }
            if sceneIdx == 0 {
                out.visuals = rawScene.visuals
            }
            for act in rawScene.actuators {
                var copy = act
                copy.joint += jointBase
                out.actuators.append(copy)
            }
        }

        if gravitiesDiffer {
            out.worldGravities = perWorldGravities
        }
        out.excludedShapePairs = Array(Set(out.excludedShapePairs)).sorted { ($0.a, $0.b) < ($1.a, $1.b) }
        return out
    }
}
