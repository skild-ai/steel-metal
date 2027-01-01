// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import SteelRefBase
import SteelRefCollision

/// Scene validation failures that make a collision scene unusable.
public enum CollisionSceneError: Error, Equatable, Sendable, CustomStringConvertible {
    case invalidCurvedDimensions(collider: Int)
    case invalidContactGap(collider: Int)
    case invalidColliderOwner(collider: Int, body: Int)
    case invalidAssetReference(collider: Int, asset: Int)
    case conflictingAssetSources(collider: Int)
    case invalidAssetGeometry(asset: String, reason: String)

    public var description: String {
        switch self {
        case let .invalidCurvedDimensions(collider): return "collider \(collider) has invalid curved dimensions"
        case let .invalidContactGap(collider): return "collider \(collider) surface margin and gap must be finite"
        case let .invalidColliderOwner(collider, body):
            return "collider \(collider) has invalid body owner \(body)"
        case let .invalidAssetReference(collider, asset):
            return "collider \(collider) references missing convex asset \(asset)"
        case let .conflictingAssetSources(collider):
            return "collider \(collider) supplies multiple collision geometry sources"
        case let .invalidAssetGeometry(asset, reason):
            return "convex asset \(asset) is invalid: \(reason)"
        }
    }
}

extension PhysicsScene {
    /// Validate the collision description of this scene: collider owners
    /// and convex-asset references.
    func validateCollisionGeometry() throws {
        for (index, collider) in colliders.enumerated() {
            if collider.shape.isCurvedConvex, !collider.shape.validCurvedSize(collider.size) {
                throw CollisionSceneError.invalidCurvedDimensions(collider: index)
            }
            if !collider.surfaceMargin.isFinite {
                throw CollisionSceneError.invalidContactGap(collider: index)
            }
            if let gap = collider.contactGap, !gap.isFinite {
                throw CollisionSceneError.invalidContactGap(collider: index)
            }
            guard bodies.indices.contains(collider.body) else {
                throw CollisionSceneError.invalidColliderOwner(collider: index, body: collider.body)
            }
            if collider.meshSDF != nil &&
                (collider.isInfinitePlane || collider.convexAssetID != nil || !collider.convexHullVertices.isEmpty) {
                throw CollisionSceneError.conflictingAssetSources(collider: index)
            }
            if let asset = collider.convexAssetID {
                guard collider.convexHullVertices.isEmpty else {
                    throw CollisionSceneError.conflictingAssetSources(collider: index)
                }
                guard convexAssets.indices.contains(asset) else {
                    throw CollisionSceneError.invalidAssetReference(collider: index, asset: asset)
                }
            }
        }
    }
}

// MARK: - SteelRef Collision ABI Marshaling Helpers

@inline(__always)
func toColVec3(_ v: F3) -> steel_ref_vec3 {
    steel_ref_vec3(x: v.x, y: v.y, z: v.z)
}

@inline(__always)
func fromColVec3(_ v: steel_ref_vec3) -> F3 {
    F3(v.x, v.y, v.z)
}

@inline(__always)
func toColQuat(_ q: Quat) -> steel_ref_quat {
    steel_ref_quat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
}

@inline(__always)
func toColTransform(position: F3, orientation: Quat) -> steel_ref_transform {
    steel_ref_transform(pos: toColVec3(position), rot: toColQuat(orientation))
}

func steelRefColErrorMessage(_ err: steel_ref_error) -> String {
    var msg = err.message
    return withUnsafeBytes(of: &msg) { raw in
        let len = raw.firstIndex(of: 0) ?? raw.count
        return String(decoding: raw.prefix(len), as: UTF8.self)
    }
}
