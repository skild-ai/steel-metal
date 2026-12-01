// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

extension ColoredSceneInput {
    /// `worlds` copies of the scene side by side, solved as one colored system: the batch form of
    /// the colored step. Copies stand on a square grid `spacing` apart in x and y and never touch
    /// each other (`replicas`), so every copy runs the scene it would run alone, and the colors,
    /// the dispatches and the stages are those of one scene, each that many times wider.
    ///
    /// `spacing` nil: the scene's extent in x and y plus two metres.
    public func replicated(worlds: Int, spacing: Double? = nil) throws -> ColoredSceneInput {
        guard worlds >= 1 else { throw ColoredSceneError.unsupported("\(worlds) worlds") }
        guard replicas == 1 else { throw ColoredSceneError.unsupported("replicating a scene of \(replicas) worlds") }
        guard worlds > 1 else { return self }
        guard control == nil else {
            throw ColoredSceneError.unsupported("\(worlds) worlds of a scene with a built-in controller")
        }
        var low = SIMD3<Double>(repeating: .infinity), high = -low
        for position in bodies.map(\.pose.position)
            + shapes.filter({ $0.body < 0 && $0.geometry != .plane }).map(\.pose.position)
        {
            low = simd_min(low, position)
            high = simd_max(high, position)
        }
        let extent = bodies.isEmpty ? 0 : max(high.x - low.x, high.y - low.y)
        let step = spacing ?? extent + 2
        let side = Int(Double(worlds).squareRoot().rounded(.up))
        let articulationCount = (joints.map(\.articulation).max() ?? -1) + 1

        var batch = self
        batch.replicas = worlds
        batch.name = "\(name) x\(worlds)"
        for (key, capacity) in [
            (\Options.maxPairs, options.maxPairs), (\.maxContacts, options.maxContacts),
            (\.maxBodyPairs, options.maxBodyPairs),
            (\.maxArticulationRows, options.maxArticulationRows ?? ColoredScenePacker.Capacity.articulationRows),
        ] {
            batch.options[keyPath: key] = capacity.map { $0 * worlds }
        }
        for world in 1..<worlds {
            let offset = SIMD3<Double>(Double(world % side) * step, Double(world / side) * step, 0)
            let firstBody = world * bodies.count, firstJoint = world * joints.count
            func body(_ index: Int) -> Int { index < 0 ? index : index + firstBody }
            for var copy in bodies {
                copy.pose.position += offset
                batch.bodies.append(copy)
            }
            for var copy in joints {
                // A joint rooted in the world carries the copy's place in its parent frame.
                if copy.parent < 0 { copy.parentFrame.position += offset }
                copy.parent = body(copy.parent)
                copy.child = body(copy.child)
                if copy.articulation >= 0 { copy.articulation += world * articulationCount }
                batch.joints.append(copy)
            }
            for var copy in mimics {
                copy.follower += firstJoint
                copy.leader += firstJoint
                batch.mimics.append(copy)
            }
            if let authoredLoopOrder {
                batch.authoredLoopOrder?.append(contentsOf: authoredLoopOrder.map { entry in
                    switch entry {
                    case .joint(let j): return .joint(j + firstJoint)
                    case .bodies(let c): return .bodies(c + world * closures.count)
                    }
                })
            }
            for var copy in closures {
                if copy.bodyA < 0 { copy.anchorA += offset }
                copy.bodyA = body(copy.bodyA)
                copy.bodyB = body(copy.bodyB)
                batch.closures.append(copy)
            }
            for var copy in shapes {
                if copy.body < 0 { copy.pose.position += offset }
                copy.body = body(copy.body)
                batch.shapes.append(copy)
            }
        }
        return batch
    }
}

extension ColoredScenePacker {
    /// Packs replicas into independent mutable buffer planes for both single-workgroup and
    /// sequenced solves. Callers can request one shared spatial coordinate system.
    public static func packReplicas(
        _ input: ColoredSceneInput, worlds: Int, spacing: Double? = nil, sharedLayout: Bool = false
    ) throws -> (scene: ColoredPackedScene, batchWorlds: Int) {
        if worlds > 1, !sharedLayout, spacing == nil, input.control == nil, input.replicas == 1 {
            let base = try pack(input)
            if base.constants["WIDE"] == 0 { return (base, worlds) }
        }
        return (try pack(input.replicated(worlds: worlds, spacing: spacing)), 1)
    }
}
