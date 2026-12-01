// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// Body-local sphere BVHs for compound bodies, exposed to the grid broad
/// phase as bounded proxies (21_broadphase_hierarchy.metal). Ported from
/// avbd-metal's GPU solver.
///
/// A whole compound body (racks, rooms, decomposed meshes) can have thousands
/// of leaves; one proxy would serialize its child-pair search on one GPU
/// lane. Disjoint subtrees of at most `maxLeavesPerProxy` leaves give the grid
/// tighter bounds and spread that work without duplicating leaves or
/// changing collision predicates.
struct RigidBroadphaseHierarchy {
    /// `HIERARCHY_MAX_LEAVES` in the shader; a leaf ordinal fits in 4 bits.
    static let maxLeavesPerProxy = 16

    struct Proxy {
        var owner: Int
        var localCenter: F3
        var radius: Float
        var containsHull: Bool
        var group: Int32
        var sharedGeometry: Bool
        var root: UInt32
    }

    var proxies: [Proxy] = []
    var nodes: [ColliderBVHNodeGPU] = []
    /// `maxLeavesPerProxy` collider slots per proxy, `UInt32.max` padded.
    var leaves: [UInt32] = []

    private struct GroupKey: Hashable, Comparable {
        var body: Int
        var group: Int32
        var shared: Bool
        var plane: Int

        static func < (lhs: Self, rhs: Self) -> Bool {
            if lhs.body != rhs.body { return lhs.body < rhs.body }
            if lhs.plane != rhs.plane { return lhs.plane < rhs.plane }
            if lhs.group != rhs.group { return lhs.group < rhs.group }
            return !lhs.shared && rhs.shared
        }
    }

    /// nil when no body has more than one collider in one collision domain;
    /// the grid then pairs colliders directly.
    init?(scene: PhysicsScene, convex: ConvexGPUUpload, policy: CollisionPairPolicy) {
        func radius(collider index: Int) -> Float {
            let collider = scene.colliders[index]
            if convex.colliderAssetIDs[index] != UInt32.max {
                return convex.colliderRadii[index]
            }
            switch collider.shape {
            case .sphere: return collider.size.x * 0.5
            case .cylinder, .cone, .ellipsoid: return collider.shape.curvedBoundingRadius(size: collider.size)
            case .torus: return collider.size.x + collider.size.y
            case .capsule: return collider.size.x * 0.5 + collider.size.y
            case .box: return simd_length(collider.size * 0.5)
            }
        }

        var groups: [GroupKey: [Int]] = [:]
        for (index, collider) in scene.colliders.enumerated()
        where collider.collisionEnabled && policy.participates(index) {
            let key = GroupKey(
                body: collider.body, group: policy.groups[index],
                shared: policy.sharedGeometry[index], plane: collider.isInfinitePlane ? index : -1)
            groups[key, default: []].append(index)
        }
        guard groups.values.contains(where: { $0.count > 1 }) else { return nil }

        for key in groups.keys.sorted() {
            let colliders = groups[key]!.sorted()

            func build(_ leaves: [Int]) -> UInt32 {
                if leaves.count == 1 {
                    let collider = leaves[0]
                    var node = ColliderBVHNodeGPU()
                    node.centerRadius = SIMD4(
                        convex.colliderLocalPositions[collider],
                        radius(collider: collider))
                    let hull = convex.colliderAssetIDs[collider] != UInt32.max
                    let source = scene.colliders[collider]
                    var extent = F3(repeating: radius(collider: collider))
                    if hull {
                        extent = .zero
                        let range = convex.colliderRanges[collider]
                        for i in Int(range.x)..<Int(range.x + range.y) {
                            let v = convex.vertices[i]
                            extent = simd_max(extent, abs(source.localRotation.act(F3(v.x, v.y, v.z))))
                        }
                    } else if source.shape == .box {
                        let h = source.size * 0.5, q = source.localRotation
                        extent =
                            abs(q.act(F3(h.x, 0, 0))) + abs(q.act(F3(0, h.y, 0)))
                            + abs(q.act(F3(0, 0, h.z)))
                    }
                    // Pad the leaf box by a rounding allowance.
                    node.halfExtent = SIMD4(extent + F3(repeating: 1e-6), 0)
                    node.links = SIMD4(
                        UInt32.max, UInt32.max, UInt32(collider),
                        ColliderBVHNodeGPU.leaf | (hull || source.shape.isCurvedConvex ? ColliderBVHNodeGPU.hull : 0))
                    nodes.append(node)
                    return UInt32(nodes.count - 1)
                }

                var lo = F3(repeating: .infinity)
                var hi = F3(repeating: -.infinity)
                for collider in leaves {
                    let center = convex.colliderLocalPositions[collider]
                    lo = simd_min(lo, center)
                    hi = simd_max(hi, center)
                }
                let extent = hi - lo
                let axis =
                    extent.x >= extent.y && extent.x >= extent.z
                    ? 0
                    : (extent.y >= extent.z ? 1 : 2)
                let ordered = leaves.sorted {
                    let a = convex.colliderLocalPositions[$0][axis]
                    let b = convex.colliderLocalPositions[$1][axis]
                    return a == b ? $0 < $1 : a < b
                }
                let middle = ordered.count / 2
                let left = build(Array(ordered[..<middle]))
                let right = build(Array(ordered[middle...]))
                let leftNode = nodes[Int(left)]
                let rightNode = nodes[Int(right)]
                let leftCenter = F3(leftNode.centerRadius.x, leftNode.centerRadius.y, leftNode.centerRadius.z)
                let rightCenter = F3(rightNode.centerRadius.x, rightNode.centerRadius.y, rightNode.centerRadius.z)
                let leftRadius = leftNode.centerRadius.w
                let rightRadius = rightNode.centerRadius.w
                let boundsLo = simd_min(
                    leftCenter - F3(repeating: leftRadius),
                    rightCenter - F3(repeating: rightRadius))
                let boundsHi = simd_max(
                    leftCenter + F3(repeating: leftRadius),
                    rightCenter + F3(repeating: rightRadius))
                let center = (boundsLo + boundsHi) * 0.5
                let combinedRadius = max(
                    simd_length(leftCenter - center) + leftRadius,
                    simd_length(rightCenter - center) + rightRadius)
                var node = ColliderBVHNodeGPU()
                node.centerRadius = SIMD4(center, combinedRadius)
                let le = leftNode.halfExtent, re = rightNode.halfExtent
                node.halfExtent = SIMD4(
                    simd_max(
                        abs(leftCenter - center) + F3(le.x, le.y, le.z),
                        abs(rightCenter - center) + F3(re.x, re.y, re.z)), 0)
                node.links = SIMD4(
                    left, right, UInt32.max,
                    (leftNode.links.w | rightNode.links.w) & ColliderBVHNodeGPU.hull)
                nodes.append(node)
                return UInt32(nodes.count - 1)
            }

            func appendProxies(_ nodeIndex: UInt32, leafCount: Int) {
                let node = nodes[Int(nodeIndex)]
                if leafCount > Self.maxLeavesPerProxy {
                    let leftCount = leafCount / 2
                    appendProxies(node.links.x, leafCount: leftCount)
                    appendProxies(node.links.y, leafCount: leafCount - leftCount)
                    return
                }
                proxies.append(
                    Proxy(
                        owner: key.body,
                        localCenter: F3(node.centerRadius.x, node.centerRadius.y, node.centerRadius.z),
                        radius: node.centerRadius.w,
                        containsHull: (node.links.w & ColliderBVHNodeGPU.hull) != 0,
                        group: key.group, sharedGeometry: key.shared, root: nodeIndex))
                let leafBase = leaves.count
                func appendLeaves(_ index: UInt32) {
                    let leafNode = nodes[Int(index)]
                    if leafNode.links.w & ColliderBVHNodeGPU.leaf != 0 {
                        let ordinal = UInt32(leaves.count - leafBase)
                        nodes[Int(index)].links.w |= ordinal << ColliderBVHNodeGPU.ordinalShift
                        leaves.append(leafNode.links.z)
                    } else {
                        appendLeaves(leafNode.links.x)
                        appendLeaves(leafNode.links.y)
                    }
                }
                appendLeaves(nodeIndex)
                leaves.append(
                    contentsOf: repeatElement(
                        UInt32.max,
                        count: Self.maxLeavesPerProxy - leafCount))
            }

            appendProxies(build(colliders), leafCount: colliders.count)
        }
    }
}
