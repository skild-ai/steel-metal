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
}
