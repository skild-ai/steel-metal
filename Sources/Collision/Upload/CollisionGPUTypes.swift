// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// Swift mirrors of the Metal struct layouts in Shaders/CollisionTypes.metal,
// BroadPhaseGrid.metal and BroadPhaseHierarchy.metal. All structs are
// float4/uint4-granular so the layouts match exactly; RigidContactGPUProducer
// checks the strides when it compiles the library.

/// Inline ordinary rows and the mesh query's capacity.
let collisionConvexMaxContacts = 8
let collisionSurfacePatchContacts = 16
/// The normal bins of the mesh contact reduction: Newton's icosahedron face normals
/// (contact_reduction.py, rotated so every coordinate axis has 14.1° of bin clearance). Newton
/// main defaults to its 12-bin dodecahedron for cost; the 20 bins hold a gripped mesh block about
/// 3.7x tighter at 8 iterations (testOpposedJawsHoldAFlatMeshUnderTransverseLoad). The Metal query
/// (`meshBinNormals`, `meshNormalBins`) is generated from this table.
let meshReductionNormals: [SIMD3<Float>] = [
    SIMD3(0.80103071, 0.29640806, -0.52008851), SIMD3(0.29640808, 0.80103070, -0.52008851),
    SIMD3(-0.29640806, 0.52008851, -0.80103071), SIMD3(-0.15816595, -0.15816596, -0.97466254),
    SIMD3(0.52008851, -0.29640808, -0.80103070), SIMD3(0.80103070, -0.52008851, 0.29640808),
    SIMD3(0.52008851, -0.80103071, -0.29640806), SIMD3(0.57735027, 0.57735027, 0.57735027),
    SIMD3(0.97466254, 0.15816595, 0.15816596), SIMD3(-0.52008851, 0.80103071, 0.29640806),
    SIMD3(0.15816596, 0.97466254, 0.15816595), SIMD3(-0.97466254, -0.15816595, -0.15816596),
    SIMD3(-0.80103070, 0.52008851, -0.29640808), SIMD3(-0.15816596, -0.97466254, -0.15816595),
    SIMD3(-0.57735027, -0.57735027, -0.57735027), SIMD3(0.15816595, 0.15816596, 0.97466254),
    SIMD3(-0.52008851, 0.29640808, 0.80103070), SIMD3(-0.80103071, -0.29640806, 0.52008851),
    SIMD3(-0.29640808, -0.80103070, 0.52008851), SIMD3(0.29640806, -0.52008851, 0.80103071),
]

/// A mesh pair keeps the winners of Newton's reduction slots (MeshContacts.metal): each normal
/// bin's six spatial extremes and deepest contact, and a hundred voxel cells.
let collisionMaxContacts = meshReductionNormals.count * (6 + 1) + 100

/// `meshReductionNormals` as the Metal constants the mesh query reads.
let meshReductionNormalsMetal: String = {
    let rows = meshReductionNormals.map { "float3(\($0.x)f, \($0.y)f, \($0.z)f)" }
    return "constant uint meshNormalBins = \(meshReductionNormals.count)u;\n"
        + "constant float3 meshBinNormals[\(meshReductionNormals.count)] = {\n    "
        + rows.joined(separator: ",\n    ") + "};\n"
}()

/// `CollisionParams` in CollisionTypes.metal.
struct CollisionParamsGPU {
    var dt: Float = 1.0 / 60.0
    var predictiveMax: Float = -1
    var defaultShapeGap: Float = 0.005
    var collisionMargin: Float = 0.01
    var queryMargin: Float = 0
    var cellSize: Float = 1
    var gridHashSize: UInt32 = 0
    var numHashed: UInt32 = 0
    var numGlobals: UInt32 = 0
    var maxPairs: UInt32 = 0
    var frictionCombineMode: UInt32 = 0
    var restitutionCombineMode: UInt32 = 0
    var newtonGroups: UInt32 = 0
    var numExcludedBodyPairs: UInt32 = 0
    var numExcludedShapePairs: UInt32 = 0
    var worldCount: UInt32 = 1
    var worldPairCapacity: UInt32 = 0
    /// 1: a world over `worldPairCapacity` is flagged in the per-world failure
    /// buffer instead of the batch header (failure isolation).
    var worldFailureMode: UInt32 = 0
    var contactOverflowRows: UInt32 = 0
    /// Scene gravity: the pair narrow phase rests a hull on a fixed support face it presses on.
    var gravityX: Float = 0, gravityY: Float = 0, gravityZ: Float = 0
    /// 1: replay cached manifolds for stationary non-mesh pairs.
    var stationaryReuse: UInt32 = 0
}

/// `BroadphaseItem` in BroadPhaseGrid.metal: a collider, or a
/// hierarchy proxy (a bounded subtree of one compound body's colliders).
struct BroadphaseItemGPU {
    static let supportMapped: UInt32 = 1
    static let sharedGeometry: UInt32 = 2
    static let infinitePlane: UInt32 = 4

    var localCenterRadius: SIMD4<Float> = .zero
    var owner: UInt32 = 0
    var cellKey: UInt32 = 0
    var group: Int32 = 0
    var world: Int32 = -1
    var flags: UInt32 = 0
    var node: UInt32 = 0
    var reserved: SIMD2<UInt32> = .zero
}

/// Collider kind in the low nibble of the per-collider shape type.
enum ColliderKindGPU {
    static let box: UInt32 = 0
    static let sphere: UInt32 = 1
    // 2 is unused (it was the torus); the other kinds keep their values, shared with CollisionTypes.metal.
    static let capsule: UInt32 = 3
    static let cylinder: UInt32 = 6, cone: UInt32 = 7, ellipsoid: UInt32 = 8
    static let hull: UInt32 = 4
    static let plane: UInt32 = 5
    static let meshSDF: UInt32 = 9
    /// `COLLIDER_WORLD_ROUND_ANCHOR`
    static let worldRoundAnchor: UInt32 = 0x20
}

/// Immutable, deduplicated convex support-map payload.
struct ConvexHullGPU {
    /// Maximum raw face width for a uniquely addressable face-side feature.
    static let maximumSourceFaceVertices = 1 << 14  // width of a face-side feature index

    /// Per-thread Sutherland-Hodgman workspace (`NPC_MAX_FACE_VERTICES`).
    /// Clipping a face can add vertices, so the workspace is twice the
    /// largest face; small scenes keep the 32-entry default and its register
    /// cost.
    static func clipWorkspaceVertices(largestSourceFace: Int) -> Int {
        precondition((0...maximumSourceFaceVertices).contains(largestSourceFace))
        if largestSourceFace <= 16 { return 32 }
        if largestSourceFace <= 32 { return 64 }
        // Quantize to powers of two so distinct face widths reuse compiled Metal pipelines.
        let required = max(128, 2 * largestSourceFace)
        var bucket = 128
        while bucket < required && bucket < 2 * maximumSourceFaceVertices {
            bucket <<= 1
        }
        return bucket
    }

    /// vertexStart, vertexCount, faceStart, faceCount
    var verticesFaces: SIMD4<UInt32> = .zero
    /// edgeStart, edgeCount, faceLoopStart, faceLoopCount
    var edgesLoops: SIMD4<UInt32> = .zero
    /// Centred local AABB minimum; w is the centred support radius.
    var boundsMinRadius: SIMD4<Float> = .zero
    /// Centred local AABB maximum; w is the positive hull volume.
    var boundsMaxVolume: SIMD4<Float> = .zero
}

/// One canonical polygon face of a cooked convex asset.
struct ConvexFaceGPU {
    /// Outward local plane: dot(normal, point) <= distance.
    var plane: SIMD4<Float> = .zero
    /// loopStart, loopCount, stable face index, reserved.
    var loop: SIMD4<UInt32> = .zero
}

/// One unique undirected hull edge and its adjacent polygon faces.
struct ConvexEdgeGPU {
    /// vertex0, vertex1, face0, face1.
    var endpointsFaces: SIMD4<UInt32> = .zero
}

/// One node of the body-local broad-phase hierarchy. Bounds are spheres (plus
/// a box half extent) so live rigid transforms need one rotation/translation.
/// links: left node, right node, leaf collider, flags (bit 0 leaf, bit 1
/// contains a hull, bits 2-5 leaf ordinal within its proxy).
struct ColliderBVHNodeGPU {
    static let leaf: UInt32 = 1
    static let hull: UInt32 = 2
    static let ordinalShift: UInt32 = 2

    var centerRadius: SIMD4<Float> = .zero
    var halfExtent: SIMD4<Float> = .zero
    var links: SIMD4<UInt32> = .zero
}

/// Four vector headers and two local anchor vectors per contact. The host
/// reads the exported records. The shader checks this stride when compiled.
func collisionManifoldStride(contactSlots: Int) -> Int {
    (4 + 2 * contactSlots) * MemoryLayout<SIMD4<Float>>.stride
}

/// Counter slots (`CTR_*` in CollisionTypes.metal).
enum CollisionCounters {
    static let pairs = 0
    static let pairCandidates = 1
    static let manifolds = 2
    static let overflowRows = 3
    static let total = 4
}

/// Failure bits of a batch header (`EXPORT_FAILURE_*` in
/// ContactExport.metal). Any nonzero value fails the batch closed.
public struct RigidContactBatchFailure: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }
    /// A support-mapped query found no certified witness. The shared pair narrow phase answers
    /// every pair (as Newton does), so the producer no longer raises it; the bit stays reserved.
    public static let geometry = RigidContactBatchFailure(rawValue: 1)
    /// A pair joined two different worlds.
    public static let crossWorld = RigidContactBatchFailure(rawValue: 2)
    /// A world demanded more pairs than `RigidContactGPUProducer.worldPairCapacity`.
    public static let worldCapacity = RigidContactBatchFailure(rawValue: 4)
    /// The broad phase found more candidate pairs than `RigidContactGPUProducer.pairCapacity`.
    public static let candidates = RigidContactBatchFailure(rawValue: 8)
    /// The producer exceeded its extra contact-row arena.
    public static let contactRows = RigidContactBatchFailure(rawValue: 16)
}
