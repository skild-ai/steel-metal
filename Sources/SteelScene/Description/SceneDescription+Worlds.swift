extension SceneDescription {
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
