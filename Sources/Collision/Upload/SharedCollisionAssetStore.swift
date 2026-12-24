// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene
import Utils

/// Read-only GPU geometry store shared across all collision producers and colored solvers in a
/// heterogeneous multi-bucket batch.
///
/// Deduplicates heavy immutable assets ONCE per `MTLDevice`:
/// - Cooked convex hulls and box hulls (`PairGeometryHullTable` buffers).
/// - `MeshSDF` sparse distance grids and triangle/edge/vertex BVH sample tables.
///
/// Usage:
/// 1. Register every bucket's `PhysicsScene` (or standalone `MeshSDF` list) via `register(scene:)`.
/// 2. Call `finalize()` once to allocate and upload the shared read-only `MTLBuffer`s.
/// 3. Pass the finalized store to each bucket's `RigidContactGPUProducer` (or `ColoredSolver`) so
///    every bucket binds the same underlying hull and MeshSDF data buffers while keeping only
///    its tiny per-collider index/header arrays.
public final class SharedCollisionAssetStore {
    /// Uploaded shared read-only hull tables bound directly by `RigidContactGPUProducer`.
    package struct SharedHullBuffers {
        let hulls: MTLBuffer
        let hullBounds: MTLBuffer
        let hullEdges: MTLBuffer
        let vertices: MTLBuffer
        let facePlanes: MTLBuffer
        let faces: MTLBuffer
        let faceVertices: MTLBuffer
        let edges: MTLBuffer
        let vertAdjRanges: MTLBuffer
        let vertAdjNeighbors: MTLBuffer
        let hasPortalHulls: Bool

        var totalBytes: Int {
            hulls.length + hullBounds.length + hullEdges.length + vertices.length
                + facePlanes.length + faces.length + faceVertices.length + edges.length
                + vertAdjRanges.length + vertAdjNeighbors.length
        }
    }

    /// Pre-encoded per-scene references into the shared store.
    package struct RegisteredScene {
        let convex: ConvexGPUUpload
        let pairShapes: [SIMD4<Float>]
        let pairColliderHulls: [UInt32]
        let meshSDFHeaders: [MeshSDFColliderGPU]
        let hasMeshSDF: Bool
    }

    public let device: MTLDevice

    private var hullTable = PairGeometryHullTable()
    private var meshUpload = MeshSDFUpload()
    private var meshHeaderByID: [ObjectIdentifier: MeshSDFColliderGPU] = [:]
    private var meshContentBuckets: [UInt64: [(field: MeshSDF, header: MeshSDFColliderGPU)]] = [:]
    private var distinctMeshCount = 0
    private var scenesByID: [Int: RegisteredScene] = [:]
    private var nextSceneTag = 0
    private var finalized = false

    package private(set) var hullBuffers: SharedHullBuffers?
    package private(set) var meshSDFDistancesBuffer: MTLBuffer?
    package private(set) var meshSDFSamplesBuffer: MTLBuffer?

    /// Number of distinct hulls (cooked convex + box hulls) deduplicated in this store.
    public var distinctHullCount: Int { hullTable.distinctHullCount }
    /// Number of distinct `MeshSDF` fields deduplicated in this store (pointer + content deduplicated).
    public var distinctMeshSDFCount: Int { distinctMeshCount }
    /// Total GPU bytes allocated for shared immutable hull + MeshSDF data buffers.
    public var sharedGeometryBytes: Int {
        (hullBuffers?.totalBytes ?? 0)
            + (meshSDFDistancesBuffer?.length ?? 0)
            + (meshSDFSamplesBuffer?.length ?? 0)
    }

    public init(device: MTLDevice) {
        self.device = device
    }

    /// Register all convex hulls, primitive box hulls, and `MeshSDF`s of `scene`.
    /// Returns a registration handle that can be passed to `RigidContactGPUProducer` after `finalize()`.
    @discardableResult
    public func register(scene: PhysicsScene) throws -> Int {
        precondition(!finalized, "SharedCollisionAssetStore cannot register scenes after finalize()")
        let convex = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
        var cookedIDMap: [UInt32] = []
        cookedIDMap.reserveCapacity(convex.hulls.count)
        for (index, header) in convex.hulls.enumerated() {
            let h = header.verticesFaces
            let faces = convex.faces[Int(h.z)..<Int(h.z + h.w)]
            let start = header.edgesLoops.z, count = header.edgesLoops.w
            let id = hullTable.internCookedHull(
                vertices: convex.records[index].centeredVertices,
                planes: faces.map(\.plane),
                faceStart: faces.map { $0.loop.x - start } + [count],
                faceVertices: Array(convex.faceVertexIndices[Int(start)..<Int(start + count)]))
            cookedIDMap.append(id)
        }
        let encoded = hullTable.encodeColliders(scene: scene, convex: convex, cookedIDMap: cookedIDMap)

        var meshHeaders: [MeshSDFColliderGPU] = []
        meshHeaders.reserveCapacity(scene.colliders.count)
        var hasMesh = false
        for collider in scene.colliders {
            if let field = collider.meshSDF {
                hasMesh = true
                let header = try internMeshSDF(field)
                meshHeaders.append(header)
            } else {
                meshHeaders.append(MeshSDFColliderGPU())
            }
        }

        let tag = nextSceneTag
        nextSceneTag += 1
        scenesByID[tag] = RegisteredScene(
            convex: convex,
            pairShapes: encoded.shapes,
            pairColliderHulls: encoded.colliderHulls,
            meshSDFHeaders: meshHeaders,
            hasMeshSDF: hasMesh)
        return tag
    }

    /// Register a standalone `MeshSDF` field (for example, from a `ColoredSceneInput`) and return its header.
    /// Deduplicates by both object identity (O(1) fast path) and exact content hash + `Equatable`
    /// so separately loaded scenes sharing identical meshes share one GPU distance grid & BVH table.
    package func internMeshSDF(_ field: MeshSDF) throws -> MeshSDFColliderGPU {
        precondition(!finalized, "SharedCollisionAssetStore cannot register MeshSDF after finalize()")
        let key = ObjectIdentifier(field)
        if let existing = meshHeaderByID[key] { return existing }
        let contentHash = Self.meshContentHash(field)
        if let candidates = meshContentBuckets[contentHash] {
            for candidate in candidates where Self.meshContentEqual(candidate.field, field) {
                meshHeaderByID[key] = candidate.header
                return candidate.header
            }
        }
        try meshUpload.append(field: field)
        let header = meshUpload.colliders[meshUpload.colliders.count - 1]
        meshHeaderByID[key] = header
        meshContentBuckets[contentHash, default: []].append((field, header))
        distinctMeshCount += 1
        return header
    }

    private static func meshContentHash(_ field: MeshSDF) -> UInt64 {
        var h: UInt64 = 1469598103934665603
        @inline(__always) func mix(_ word: UInt32) {
            h ^= UInt64(word)
            h &*= 1099511628211
        }
        @inline(__always) func mixF3(_ v: F3) {
            mix(v.x.bitPattern); mix(v.y.bitPattern); mix(v.z.bitPattern)
        }
        mixF3(field.center)
        mixF3(field.size)
        mixF3(field.origin)
        mixF3(field.cellSize)
        mix(UInt32(bitPattern: Int32(field.dimensions.x)))
        mix(UInt32(bitPattern: Int32(field.dimensions.y)))
        mix(UInt32(bitPattern: Int32(field.dimensions.z)))
        mix(UInt32(field.vertices.count))
        mix(UInt32(field.triangles.count))
        mix(UInt32(field.contactEdges.count))
        let grid = field.sparseGrid
        mix(UInt32(grid.coarseDistances.count))
        mix(UInt32(grid.brickTable.count))
        mix(UInt32(grid.brickDistances.count))
        // Strided sample across vertices, triangles, and distance grids for fast O(1)/O(sqrt N) discrimination;
        // exact `==` verifies full equality on hash match.
        let vStep = max(1, field.vertices.count / 64)
        for i in stride(from: 0, to: field.vertices.count, by: vStep) { mixF3(field.vertices[i]) }
        let tStep = max(1, field.triangles.count / 64)
        for i in stride(from: 0, to: field.triangles.count, by: tStep) {
            let t = field.triangles[i]
            mix(t.x); mix(t.y); mix(t.z)
        }
        let cStep = max(1, grid.coarseDistances.count / 64)
        for i in stride(from: 0, to: grid.coarseDistances.count, by: cStep) {
            mix(grid.coarseDistances[i].bitPattern)
        }
        let bStep = max(1, grid.brickDistances.count / 128)
        for i in stride(from: 0, to: grid.brickDistances.count, by: bStep) {
            mix(grid.brickDistances[i].bitPattern)
        }
        return h
    }

    private static func meshContentEqual(_ lhs: MeshSDF, _ rhs: MeshSDF) -> Bool {
        if lhs === rhs { return true }
        return lhs.center == rhs.center
            && lhs.size == rhs.size
            && lhs.origin == rhs.origin
            && lhs.cellSize == rhs.cellSize
            && lhs.dimensions == rhs.dimensions
            && lhs.vertices == rhs.vertices
            && lhs.triangles == rhs.triangles
            && lhs.contactEdges == rhs.contactEdges
            && lhs.sparseGrid == rhs.sparseGrid
    }

    /// Upload all deduplicated hull and MeshSDF data buffers to `device` once. Idempotent.
    public func finalize() throws {
        if finalized { return }
        hullTable.ensureNonEmpty()

        func makeArray<T>(_ values: [T], _ label: String) throws -> MTLBuffer {
            let byteCount = max(values.count * MemoryLayout<T>.stride, 16)
            BufferLedger.record("shared assets \(label)", bytes: byteCount)
            guard let buffer = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
                throw RigidContactGPUProducer.ProducerError.allocationFailed("shared \(label)")
            }
            buffer.label = "shared \(label)"
            memset(buffer.contents(), 0, byteCount)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress, !bytes.isEmpty {
                    buffer.contents().copyMemory(from: base, byteCount: bytes.count)
                }
            }
            return buffer
        }

        hullBuffers = SharedHullBuffers(
            hulls: try makeArray(hullTable.hulls, "pair hulls"),
            hullBounds: try makeArray(hullTable.hullBounds, "pair hull bounds"),
            hullEdges: try makeArray(hullTable.hullEdges, "pair hull edges"),
            vertices: try makeArray(hullTable.vertices, "pair hull vertices"),
            facePlanes: try makeArray(hullTable.facePlanes, "pair hull face planes"),
            faces: try makeArray(hullTable.faces, "pair hull faces"),
            faceVertices: try makeArray(hullTable.faceVertices, "pair hull face loops"),
            edges: try makeArray(hullTable.edges, "pair hull edge list"),
            vertAdjRanges: try makeArray(hullTable.vertAdjRanges, "pair hull vertex adjacency ranges"),
            vertAdjNeighbors: try makeArray(hullTable.vertAdjNeighbors, "pair hull vertex adjacency neighbors"),
            hasPortalHulls: hullTable.hasPortalHulls)

        if !meshHeaderByID.isEmpty {
            let gridBytes = max(meshUpload.distances.byteCount, 16)
            BufferLedger.record("shared assets mesh SDF distance grids", bytes: gridBytes)
            guard let grids = device.makeBuffer(length: gridBytes, options: .storageModeShared) else {
                throw RigidContactGPUProducer.ProducerError.allocationFailed("shared mesh SDF distance grids")
            }
            grids.label = "shared mesh SDF distance grids"
            memset(grids.contents(), 0, gridBytes)
            if meshUpload.distances.byteCount > 0 {
                meshUpload.distances.copy(to: .init(start: grids.contents(), count: grids.length))
            }
            meshSDFDistancesBuffer = grids
            meshSDFSamplesBuffer = try makeArray(meshUpload.samples, "mesh SDF vertices, edges and triangles")
        }
        finalized = true
    }

    package func registeredScene(_ tag: Int) -> RegisteredScene? {
        scenesByID[tag]
    }

    /// Build the 3-buffer MeshSDF binding `[perSceneHeaders, sharedDistances, sharedSamples]` for
    /// a list of optional `MeshSDF`s whose fields were already registered before `finalize()`.
    package func meshSDFBuffers(for fields: [MeshSDF?]) throws -> [MTLBuffer] {
        guard finalized, let distances = meshSDFDistancesBuffer, let samples = meshSDFSamplesBuffer else {
            return []
        }
        var headers: [MeshSDFColliderGPU] = []
        headers.reserveCapacity(fields.count)
        for field in fields {
            if let field {
                guard let h = meshHeaderByID[ObjectIdentifier(field)] else {
                    throw RigidContactGPUProducer.ProducerError.invalidEncoding(
                        "MeshSDF was not registered in SharedCollisionAssetStore before finalize()")
                }
                headers.append(h)
            } else {
                headers.append(MeshSDFColliderGPU())
            }
        }
        let bytes = max(headers.count * MemoryLayout<MeshSDFColliderGPU>.stride, 16)
        BufferLedger.record("shared assets mesh SDF headers", bytes: bytes)
        guard let headerBuf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw RigidContactGPUProducer.ProducerError.allocationFailed("mesh SDF collider headers")
        }
        headerBuf.label = "mesh SDF collider headers"
        memset(headerBuf.contents(), 0, bytes)
        headers.withUnsafeBytes { raw in
            if let base = raw.baseAddress, !raw.isEmpty {
                headerBuf.contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        return [headerBuf, distances, samples]
    }
}
