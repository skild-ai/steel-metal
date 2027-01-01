// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Darwin
import Foundation
import Metal
import Utils

private func meshContactLayoutDefines(capacity: Int) -> String {
    "#define MESH_MANIFOLD_CAPACITY \(capacity)\n"
}

/// Compiles the collision kernels (Shaders/*.metal, concatenated in the order
/// below; see Shaders/README.md) and caches one pipeline set per device and
/// configuration, so producers built for many scenes share them. Two
/// libraries: the broad phase, the mesh SDF kernel and the export; and
/// the shared pair narrow phase, compiled with the colored step's
/// support-mapping switches so both solvers compute the same contacts.
final class CollisionShaderLibrary {
    let pipelines: [String: MTLComputePipelineState]
    private let pairsLibrary: MTLLibrary
    private let differentialLock = NSLock()
    private var portalPipelines: (MTLComputePipelineState, MTLComputePipelineState)?

    func portalDifferentialPipelines() throws -> (MTLComputePipelineState, MTLComputePipelineState) {
        differentialLock.lock()
        defer { differentialLock.unlock() }
        if let portalPipelines { return portalPipelines }
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = pairsLibrary.makeFunction(name: name) else {
                throw RigidContactGPUProducer.ProducerError.kernelMissing(name)
            }
            return try pairsLibrary.device.makeLabeledPipeline(function)
        }
        let result = try (pipeline("index_portal_manifolds"), pipeline("record_portal_differentials"))
        portalPipelines = result
        return result
    }

    static let kernelNames: Set<String> = [
        "scan_blocks", "scan_block_sums", "scan_add_offsets", "scan_prepare_pairs",
        "bp_count", "bp_scatter", "bp_rank_cells", "bp_count_pairs", "bp_emit_pairs",
        "bp_plane_schedule", "bp_finalize_pairs", "bp_count_hierarchy_pairs", "bp_emit_hierarchy_pairs",
        "bp_finalize_hierarchy_pairs",
        "rigid_contact_export", "rigid_contact_export_header", "rigid_contact_flag_pairs",
        "rigid_contact_flag_extra_rows",
        "np_mark_stationary", "np_reuse_stationary", "np_clear_stationary_hash",
        "np_build_stationary_hash", "np_commit_stationary_cache",
    ]
    static let pairKernel = "np_collide_pairs"
    static let pairSoloKernel = "np_collide_pairs_solo"

    private struct BaseKey: Hashable {
        let device: UInt64
        let contactSlots: Int
        let predictive: Bool
        let meshSDF: Bool
    }
    private struct Key: Hashable {
        let base: BaseKey
        let customNarrowPhase: RigidContactCustomNarrowPhase?
    }
    private static let maxCustomCacheEntries = 32
    private static var baseCache: [BaseKey: [String: MTLComputePipelineState]] = [:]
    private static var cache: [Key: CollisionShaderLibrary] = [:]
    private static var customCacheOrder: [Key] = []
    private static let lock = NSLock()

    static func shared(device: MTLDevice, contactSlots: Int = collisionConvexMaxContacts, predictive: Bool = false,
                       meshSDF: Bool = false,
                       customNarrowPhase: RigidContactCustomNarrowPhase? = nil) throws -> CollisionShaderLibrary {
        let baseKey = BaseKey(device: device.registryID, contactSlots: contactSlots, predictive: predictive,
                              meshSDF: meshSDF)
        let key = Key(base: baseKey, customNarrowPhase: customNarrowPhase)
        lock.lock()
        let cached = cache[key]
        if cached != nil && key.customNarrowPhase != nil,
           let idx = customCacheOrder.firstIndex(of: key)
        {
            customCacheOrder.remove(at: idx)
            customCacheOrder.append(key)
        }
        let cachedBase = baseCache[baseKey]
        lock.unlock()
        if let cached { return cached }
        let library = try CollisionShaderLibrary(device: device, contactSlots: contactSlots, predictive: predictive,
                                                 meshSDF: meshSDF, customNarrowPhase: customNarrowPhase,
                                                 reusedBasePipelines: cachedBase)
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache[key] { return existing }
        if baseCache[baseKey] == nil {
            var baseOnly = library.pipelines
            baseOnly.removeValue(forKey: Self.pairKernel)
            baseOnly.removeValue(forKey: Self.pairSoloKernel)
            baseCache[baseKey] = baseOnly
        }
        cache[key] = library
        if key.customNarrowPhase != nil {
            customCacheOrder.append(key)
            while customCacheOrder.count > maxCustomCacheEntries {
                let evicted = customCacheOrder.removeFirst()
                cache.removeValue(forKey: evicted)
            }
        }
        return library
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let pipeline = pipelines[name] else {
            preconditionFailure("collision kernel \(name) is not in the compiled library")
        }
        return pipeline
    }

    private init(device: MTLDevice, contactSlots: Int, predictive: Bool, meshSDF: Bool,
                 customNarrowPhase: RigidContactCustomNarrowPhase?,
                 reusedBasePipelines: [String: MTLComputePipelineState]?) throws {
        var prefix = "#include <metal_stdlib>\nusing namespace metal;\n"
        prefix += meshContactLayoutDefines(capacity: contactSlots)
        if predictive { prefix += "#define NPC_PREDICT 1\n" }
        // Mesh triangles against convex shapes run the shared narrow phase, curved shapes included.
        if meshSDF { prefix += "#define NP_ENABLE_MESH_SDF 1\n#define NPC_TRIANGLE_SUPPORT 1\n" }
        let urls = try Self.sourceURLs()
        func text(_ files: [URL]) throws -> String {
            try files.map { url in
                // One include at the top is enough; each file keeps its own so it reads standalone.
                var body = (url.lastPathComponent == "MeshContacts.metal" ? meshReductionNormalsMetal : "")
                    + (try String(contentsOf: url, encoding: .utf8)
                        .replacingOccurrences(of: "#include <metal_stdlib>", with: "")
                        .replacingOccurrences(of: "using namespace metal;", with: "")) + "\n"
                if url.lastPathComponent == "PairNarrowPhase.metal", let custom = customNarrowPhase {
                    let marker = "// STEEL_CUSTOM_NARROWPHASE_INJECT"
                    guard body.contains(marker) else {
                        throw RigidContactGPUProducer.ProducerError.shaderCompile(
                            "PairNarrowPhase.metal is missing custom narrow-phase injection marker")
                    }
                    let safeID = custom.id
                        .replacingOccurrences(of: "\r", with: " ")
                        .replacingOccurrences(of: "\n", with: " ")
                    body = body.replacingOccurrences(
                        of: marker,
                        with: "\n// Custom narrow-phase specialization: \(safeID)\n\(custom.metalSource)\n")
                }
                return body
            }.joined()
        }
        // A shader bundle out of step with these Swift mirrors fails here,
        // at load time, rather than corrupting buffers.
        let layout = """
            static_assert(sizeof(CollisionParams) == \(MemoryLayout<CollisionParamsGPU>.stride), "CollisionParams layout");
            static_assert(sizeof(ContactManifold) == \(collisionManifoldStride(contactSlots: collisionConvexMaxContacts)), "ContactManifold layout");
            static_assert(MESH_MANIFOLD_CAPACITY == \(contactSlots), "contact slots per pair");
            static_assert(CTR_TOTAL == \(CollisionCounters.total), "counter layout");

            """
        let customDefine = customNarrowPhase != nil ? "#define STEEL_HAS_CUSTOM_NARROWPHASE 1\n" : ""
        // Keep the colored step's GJK contract (ColoredShaders.function) while allowing
        // cold recovery routines (NPC_COLD) to stay out-of-line so binaries stay compact.
        let pairs = prefix + customDefine + "#define HAS_CURVED 1u\n#define HAS_VERT_ADJ 1u\n#define NPC_GJK_PROVEN_SEPARATION 0\n"
            + (try text(Self.pairLibraryFiles.compactMap { name in urls.first { $0.lastPathComponent == name } }))
            + layout
        let options = MTLCompileOptions()
        options.useMetal31()
        if #available(macOS 15.0, iOS 18.0, *) {
            options.mathMode = .fast
        } else {
            options.fastMathEnabled = true
        }
        var pipelines: [String: MTLComputePipelineState]
        let pairLib: MTLLibrary
        if let reusedBasePipelines {
            do {
                pairLib = try device.makeLibrary(source: pairs, options: options)
            } catch {
                throw RigidContactGPUProducer.ProducerError.shaderCompile("\(error)")
            }
            pipelines = reusedBasePipelines
            let pairJobs = [Self.pairKernel, Self.pairSoloKernel]
            let built = try concurrentMap(pairJobs.count) { index -> MTLComputePipelineState in
                guard let function = pairLib.makeFunction(name: pairJobs[index]) else {
                    throw RigidContactGPUProducer.ProducerError.kernelMissing(pairJobs[index])
                }
                return try device.makeLabeledPipeline(function)
            }
            for (name, pipeline) in zip(pairJobs, built) { pipelines[name] = pipeline }
        } else {
            let base = prefix + (meshSDF ? "#define HAS_CURVED 1u\n" : "") + (try text(urls.filter {
                (meshSDF || !Self.meshSourceFiles.contains($0.lastPathComponent))
                    // The mesh query runs the shared narrow phase on mesh triangles.
                            && $0.lastPathComponent != "PortalDifferential.metal"
                            && (meshSDF ? $0.lastPathComponent != "PairNarrowPhase.metal"
                                : !Self.pairSourceFiles.contains($0.lastPathComponent))
                    // The mesh contacts use the support maps; otherwise they live in the pair library only.
                    && (meshSDF || $0.lastPathComponent != "SupportMapping.metal")
            })) + layout + """
                static_assert(sizeof(BroadphaseItem) == \(MemoryLayout<BroadphaseItemGPU>.stride), "BroadphaseItem layout");
                static_assert(sizeof(ColliderBVHNodeGPU) == \(MemoryLayout<ColliderBVHNodeGPU>.stride), "BVH node layout");
                #if NP_ENABLE_MESH_SDF
                static_assert(sizeof(MeshSDFCollider) == \(MemoryLayout<MeshSDFColliderGPU>.stride), "MeshSDFCollider layout");
                #endif
                static_assert(HIERARCHY_MAX_LEAVES == \(RigidBroadphaseHierarchy.maxLeavesPerProxy)u, "leaves per proxy");

                """
            // Both libraries compile at once, then every kernel's pipeline.
            let libraries: [MTLLibrary]
            do {
                libraries = try concurrentMap(2) { try device.makeLibrary(source: $0 == 0 ? base : pairs, options: options) }
            } catch {
                throw RigidContactGPUProducer.ProducerError.shaderCompile("\(error)")
            }
            pairLib = libraries[1]
            let kernels = (meshSDF ? Self.kernelNames.union(["np_collide_mesh_sdf"]) : Self.kernelNames).sorted()
            let jobs = kernels.map { (library: libraries[0], name: $0) }
                + [(library: libraries[1], name: Self.pairKernel), (library: libraries[1], name: Self.pairSoloKernel)]
            let built = try concurrentMap(jobs.count) { index -> MTLComputePipelineState in
                guard let function = jobs[index].library.makeFunction(name: jobs[index].name) else {
                    throw RigidContactGPUProducer.ProducerError.kernelMissing(jobs[index].name)
                }
                return try device.makeLabeledPipeline(function)
            }
            pipelines = [:]
            for (job, pipeline) in zip(jobs, built) { pipelines[job.name] = pipeline }
        }
        pairsLibrary = pairLib
        self.pipelines = pipelines
    }

    static let bundleName = "steel-metal_Collision.bundle"
    static let meshSourceFiles: Set<String> = ["MeshContacts.metal"]
    /// The pair narrow phase's own sources: its library, and the colored step's packed narrow phase.
    static let pairSourceFiles: Set<String> = [
        "PackedNarrowPhaseSupport.metal", "PortalRefinement.metal", "PackedNarrowPhase.metal", "PairNarrowPhase.metal",
    ]
    /// The pair library, in order.
    static let pairLibraryFiles = [
        "CollisionTypes.metal", "SupportMapping.metal", "ManifoldWriter.metal", "PackedNarrowPhaseSupport.metal",
        "PortalRefinement.metal", "PackedNarrowPhase.metal", "PairNarrowPhase.metal", "PortalGeometryRecord.metal",
        "PortalDifferential.metal",
    ]

    /// Explicit compilation order of the collision shader sources.
    static let orderedSourceFiles = [
        "Stream/CollisionTypes.metal",
        "BroadPhase/Scan.metal",
        "BroadPhase/BroadPhaseGrid.metal",
        "BroadPhase/BroadPhaseHierarchy.metal",
        "NarrowPhase/SupportMapping.metal",
        "Manifold/ManifoldWriter.metal",
        "NarrowPhase/PackedNarrowPhaseSupport.metal",
        "NarrowPhase/PortalRefinement.metal",
        "NarrowPhase/PackedNarrowPhase.metal",
        "NarrowPhase/MeshContacts.metal",
        "NarrowPhase/NarrowPhase.metal",
        "Stream/ContactExport.metal",
        "NarrowPhase/StationaryReuse.metal",
        "NarrowPhase/PairNarrowPhase.metal",
        "Stream/PortalGeometryRecord.metal",
        "NarrowPhase/PortalDifferential.metal",
    ]

    /// The collision shader sources. SwiftPM's generated `Bundle.module`
    /// terminates the process when the bundle is not next to the main
    /// executable or at the build path (a relocated libSteelC.dylib), so the
    /// search mirrors SteelMetal's `SteelShaderResources`:
    /// 1. `STEEL_METAL_RESOURCES`: a directory containing this bundle (or the
    ///    bundle itself). If set, it must hold it.
    /// 2. Next to the binary image that contains this code.
    /// 3. The main bundle's resources.
    /// 4. The source checkout (`Sources/SteelCollision/Shaders`).
    fileprivate static func sourceURLs() throws -> [URL] {
        let manager = FileManager.default
        func shaders(in root: URL) -> [URL]? {
            for directory in [
                root.appendingPathComponent("Shaders"), root.appendingPathComponent("Contents/Resources/Shaders"),
                root.appendingPathComponent("Contents/Resources"), root,
            ] {
                let urls = orderedSourceFiles.map { directory.appendingPathComponent($0) }
                if manager.fileExists(atPath: urls[0].path) {
                    return urls
                }
            }
            return nil
        }
        if let value = ProcessInfo.processInfo.environment["STEEL_METAL_RESOURCES"], !value.isEmpty {
            let root = URL(fileURLWithPath: value)
            guard let found = shaders(in: root.appendingPathComponent(bundleName)) ?? shaders(in: root) else {
                throw RigidContactGPUProducer.ProducerError.shaderCompile(
                    "STEEL_METAL_RESOURCES=\(value) does not contain \(bundleName)")
            }
            return found
        }
        var candidates: [URL] = []
        if let image = imageDirectory() { candidates.append(image.appendingPathComponent(bundleName)) }
        for root in [Bundle.main.resourceURL, Bundle.main.bundleURL].compactMap({ $0 }) {
            candidates.append(root.appendingPathComponent(bundleName))
        }
        // Sources/SteelCollision/Metal/CollisionShaderLibrary.swift -> Sources/SteelCollision
        candidates.append(URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent())
        for candidate in candidates {
            if let found = shaders(in: candidate) { return found }
        }
        throw RigidContactGPUProducer.ProducerError.shaderCompile(
            "collision shader sources not found; searched " + candidates.map(\.path).joined(separator: ", "))
    }

    /// Directory of the Mach-O image (dylib or executable) this code is linked into.
    private static func imageDirectory() -> URL? {
        var info = Dl_info()
        let symbol = unsafeBitCast(collisionImageAnchor as @convention(c) () -> Void, to: UnsafeRawPointer.self)
        guard dladdr(symbol, &info) != 0, let name = info.dli_fname else { return nil }
        return URL(fileURLWithPath: String(cString: name)).resolvingSymlinksInPath().deletingLastPathComponent()
    }
}

/// A function whose address identifies the image that contains Collision.
private let collisionImageAnchor: @convention(c) () -> Void = {}

/// The colored narrow phase uses the same exact support maps and MPR/GJK implementation,
/// with its packed hull vertex ranges. Stages without curved geometry do not load this source.
package func convexQueryMetalSource() throws -> String {
    let files = try CollisionShaderLibrary.sourceURLs().filter {
        ["CollisionTypes.metal", "SupportMapping.metal"].contains($0.lastPathComponent)
    }
    return try files.map { try String(contentsOf: $0, encoding: .utf8) }.joined(separator: "\n")
}

/// The packed-scene narrow phase: every pair's geometry, for solvers that keep shapes, hulls and
/// poses in packed scene tables and provide the layout and the pair kernel themselves.
package func packedNarrowPhaseMetalSource() throws -> String {
    let urls = try CollisionShaderLibrary.sourceURLs().filter {
        ["PortalRefinement.metal", "PackedNarrowPhase.metal"].contains($0.lastPathComponent)
    }
    return try urls.map { try String(contentsOf: $0, encoding: .utf8) }.joined(separator: "\n")
}

/// Shared collision and solver layout for the short-lived convex-witness differential.
package func portalGeometryRecordMetalSource() throws -> String {
    guard
        let url = try CollisionShaderLibrary.sourceURLs().first(where: {
            $0.lastPathComponent == "PortalGeometryRecord.metal"
        })
    else { throw CocoaError(.fileNoSuchFile) }
    return try String(contentsOf: url, encoding: .utf8)
}

/// The mesh pair query (MeshContacts.metal) with the support maps it uses,
/// and the layout of the immutable asset buffers. `consumer` (the solver's own helpers) comes
/// before the shared pair narrow phase, which the mesh query runs on mesh triangles.
package func meshSDFQueryMetalSource(consumer: String) throws -> String {
    let files = try CollisionShaderLibrary.sourceURLs().filter {
        ["CollisionTypes.metal", "SupportMapping.metal", "MeshContacts.metal"].contains($0.lastPathComponent)
    }
    let source = try files.map { url in
        let text = try String(contentsOf: url, encoding: .utf8)
        guard url.lastPathComponent == "MeshContacts.metal" else { return text }
        return consumer + "\n" + (try packedNarrowPhaseMetalSource()) + "\n" + meshReductionNormalsMetal + text
    }.joined(separator: "\n")
    return meshContactLayoutDefines(capacity: collisionMaxContacts) + source + "\nstatic_assert(sizeof(MeshSDFCollider) == \(MemoryLayout<MeshSDFColliderGPU>.stride), \"MeshSDFCollider layout\");\n"
}

