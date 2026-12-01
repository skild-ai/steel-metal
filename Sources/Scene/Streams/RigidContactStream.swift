// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

// Backend-neutral rigid contact stream.
//
// This is the seam between contact generation (broad phase + narrow phase,
// today implemented inside the AVBD GPU pipeline) and any rigid-body solver
// backend. The AVBD solver keeps its manifold-with-solver-state layout as a
// private detail; impulse-level backends (Steel) consume this flat
// stream instead. One emitter can serve both: the stream carries geometry
// and material only, never solver state.
//
// Conventions (chosen to match Newton's `Contacts` contract so golden-file
// and capture-replay parity tests transfer unchanged):
// - One entry per contact point. No manifold grouping; a manifold is a
//   contiguous run of entries with the same (shapeA, shapeB) pair.
// - `pointA`/`pointB` are witness points in EACH BODY'S LOCAL FRAME (not
//   world, not COM-relative). Static geometry (body -1) stores world-frame
//   points.
// - `normal` is in world frame and points FROM shape A TOWARD shape B.
//   Consumers that want the B→A convention (Steel row builder) negate.
// - The native producers use the center of a sphere or a point on a capsule's
//   axis as its support witness. Its thickness is the radius plus the signed
//   surface margin. Other shapes use a surface witness and their signed margin.
//   External producers may also supply surface witnesses with zero thickness.
// - For n = normal (A toward B), the two world surface points are
//   pA = X_A * pointA + thicknessA * n and pB = X_B * pointB - thicknessB * n.
//   Their signed separation is dot(n, pB - pA). During substeps, transform
//   the support points with the bodies and reapply the offsets along n.
// - Entries are sorted by (worldIndex, shapeA, shapeB, feature) with a
//   deterministic tie-break so replays and cross-backend runs are
//   bit-stable. `count` is written on device; entries past it are garbage.
// - Capacity overflow must drop whole trailing contacts (never partial
//   friction rows) and record the demand in `candidateCount` so a capacity
//   failure is observable rather than silent.

/// GPU-layout-stable contact record (64 bytes). Kept as flat scalars plus
/// padded float4-compatible vectors so Swift and MSL agree on the layout
/// without bridging headers; asserted in tests via MemoryLayout.
public struct RigidContactRecord: Equatable {
    // Four packed 16-byte fields are intentional. Three stored SIMD3 values
    // plus adjacent scalars have a 112-byte Swift stride because SIMD3 is
    // 16-byte aligned; that does not match the apparent MSL struct. Keeping
    // the physical storage as SIMD4 makes the promised 64-byte ABI real.
    public var metadata: SIMD4<Int32>
    public var pointAAndThickness: SIMD4<Float>
    public var pointBAndThickness: SIMD4<Float>
    public var normalAndFriction: SIMD4<Float>

    /// Collider indices into the receiving world's scene template; -1 for
    /// static geometry without a collider entry (analytic ground). A batched
    /// producer maps its global collider IDs to these replica-local indices.
    public var shapeA: Int32 {
        get { metadata.x }
        set { metadata.x = newValue }
    }
    public var shapeB: Int32 {
        get { metadata.y }
        set { metadata.y = newValue }
    }
    /// Batched-simulation world (environment replica) this contact belongs
    /// to. Contact generation guarantees both shapes share this world.
    public var worldIndex: Int32 {
        get { metadata.z }
        set { metadata.z = newValue }
    }
    /// Stable feature identifier within the shape pair.
    public var feature: Int32 {
        get { metadata.w }
        set { metadata.w = newValue }
    }
    /// Witness point on A in body A's local frame (world frame if static).
    public var pointA: SIMD3<Float> {
        get {
            SIMD3(
                pointAAndThickness.x, pointAAndThickness.y,
                pointAAndThickness.z)
        }
        set {
            pointAAndThickness.x = newValue.x
            pointAAndThickness.y = newValue.y
            pointAAndThickness.z = newValue.z
        }
    }
    public var thicknessA: Float {
        get { pointAAndThickness.w }
        set { pointAAndThickness.w = newValue }
    }
    /// Witness point on B in body B's local frame (world frame if static).
    public var pointB: SIMD3<Float> {
        get {
            SIMD3(
                pointBAndThickness.x, pointBAndThickness.y,
                pointBAndThickness.z)
        }
        set {
            pointBAndThickness.x = newValue.x
            pointBAndThickness.y = newValue.y
            pointBAndThickness.z = newValue.z
        }
    }
    public var thicknessB: Float {
        get { pointBAndThickness.w }
        set { pointBAndThickness.w = newValue }
    }
    /// World-frame unit normal, pointing from shape A toward shape B.
    public var normal: SIMD3<Float> {
        get {
            SIMD3(
                normalAndFriction.x, normalAndFriction.y,
                normalAndFriction.z)
        }
        set {
            normalAndFriction.x = newValue.x
            normalAndFriction.y = newValue.y
            normalAndFriction.z = newValue.z
        }
    }
    /// Combined sliding-friction coefficient for this pair, already merged
    /// with the scene's `frictionCombineMode`. Backends must not re-combine.
    /// Producers with separate static/dynamic materials export the dynamic
    /// value because this stream carries no persistent static-friction anchor.
    public var friction: Float {
        get { normalAndFriction.w }
        set { normalAndFriction.w = newValue }
    }

    public init(
        shapeA: Int32, shapeB: Int32, worldIndex: Int32,
        feature: Int32 = 0,
        pointA: SIMD3<Float>, thicknessA: Float,
        pointB: SIMD3<Float>, thicknessB: Float,
        normal: SIMD3<Float>, friction: Float
    ) {
        metadata = SIMD4(shapeA, shapeB, worldIndex, feature)
        pointAAndThickness = SIMD4(pointA, thicknessA)
        pointBAndThickness = SIMD4(pointB, thicknessB)
        normalAndFriction = SIMD4(normal, friction)
    }
}

/// Per-pair material data kept outside the hot 64-byte geometry record.
public struct RigidContactMaterial: Equatable {
    /// Combined restitution, merged with the scene's
    /// `restitutionCombineMode`. Zero for fully inelastic contact.
    public var restitution: Float
    /// Combined static-friction coefficient. A negative value means the
    /// producer has only one Coulomb coefficient, so consumers should reuse
    /// `record.friction`.
    public var staticFriction: Float

    public init(restitution: Float, staticFriction: Float = -1) {
        self.restitution = restitution
        self.staticFriction = staticFriction
    }
}

/// CPU-side view of a contact stream, used by the CPU reference solvers,
/// golden-file tests, and fixtures that hand-author contacts for parity
/// between backends. GPU backends bind the same layouts as raw buffers:
///   records:   [RigidContactRecord] (capacity entries)
///   materials: [RigidContactMaterial] (capacity entries, 8-byte stride)
///   count:     UInt32 (device-written; clamp to capacity when reading)
///   candidateCount: UInt32 (pre-clip demand, for overflow diagnostics)
public struct RigidContactStream {
    public var records: [RigidContactRecord]
    public var materials: [RigidContactMaterial]
    public var count: Int
    public var candidateCount: Int

    public init(capacity: Int) {
        records = Array(
            repeating: RigidContactRecord(
                shapeA: -1, shapeB: -1, worldIndex: 0,
                pointA: .zero, thicknessA: 0,
                pointB: .zero, thicknessB: 0,
                normal: SIMD3<Float>(0, 0, 1), friction: 0), count: capacity)
        materials = Array(
            repeating: RigidContactMaterial(restitution: 0),
            count: capacity)
        count = 0
        candidateCount = 0
    }

    /// Append one contact, tracking overflow demand like the GPU emitter.
    public mutating func append(
        _ record: RigidContactRecord,
        material: RigidContactMaterial
    ) {
        candidateCount += 1
        guard count < records.count else { return }
        records[count] = record
        materials[count] = material
        count += 1
    }
}
