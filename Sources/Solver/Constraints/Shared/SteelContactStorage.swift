// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

/// Contact workspace policy fixed at solver construction.
public enum SteelContactStorage: Sendable {
    /// Retain the primitive all-pairs generator as well as external streams.
    /// Useful for small standalone fixtures; pair storage is quadratic in
    /// collidable bodies per world.
    case compatible
    /// Production collision comes from an external stream. Allocate only the
    /// configured pair capacity, avoiding all-pairs construction and storage.
    /// Calls to the built-in contact generator are rejected.
    case externalOnly
}

/// Shared deterministic pair enumeration prevents CPU/Metal fixture drift.
/// Bucket bodies once: scanning all replicas separately for each world made
/// even one-body environment construction quadratic in environment count.
func steelInternalPairs(
    model: SteelModel, response initialResponse: [Bool],
    storage: SteelContactStorage
)
    -> (a: [Int32], b: [Int32], worldStart: [Int32])
{
    var a: [Int32] = [], b: [Int32] = []
    var starts = [Int32](repeating: 0, count: model.worldCount + 1)
    guard storage == .compatible else { return (a, b, starts) }
    let response = initialResponse
    var worldBodies = [[Int]](repeating: [], count: model.worldCount)
    for body in 0..<model.bodyCount where model.bodyShape[body] != .none {
        worldBodies[Int(model.bodyWorld[body])].append(body)
    }
    let perWorld = max(model.bodyCount / max(model.worldCount, 1), 1)
    let globalExcl = model.collisionExcludedIsGlobal
    for world in 0..<model.worldCount {
        starts[world] = Int32(a.count)
        let bodies = worldBodies[world]
        if model.groundEnabled {
            for body in bodies where response[body] {
                a.append(Int32(body))
                b.append(-1)
            }
        }
        for body in bodies where response[body] {
            let local = UInt64(UInt32(globalExcl ? body : body % perWorld))
            for shape in model.staticShapes.indices
            where !model.collisionExcludedStatic.contains(
                local << 32 | UInt64(UInt32(shape)))
            {
                a.append(Int32(body))
                b.append(Int32(-2 - shape))
            }
        }
        for i in bodies.indices {
            for j in (i + 1)..<bodies.count {
                guard response[bodies[i]] || response[bodies[j]] else { continue }
                let li = UInt64(UInt32(globalExcl ? bodies[i] : bodies[i] % perWorld))
                let lj = UInt64(UInt32(globalExcl ? bodies[j] : bodies[j] % perWorld))
                let key = min(li, lj) << 32 | max(li, lj)
                guard !model.collisionExcluded.contains(key) else { continue }
                a.append(Int32(bodies[i]))
                b.append(Int32(bodies[j]))
            }
        }
    }
    starts[model.worldCount] = Int32(a.count)
    return (a, b, starts)
}
