import Darwin
import Foundation
import Metal

private func meshContactLayoutDefines(capacity: Int) -> String {
    """
    #define MESH_MANIFOLD_CAPACITY \(capacity)
    #define MESH_SURFACE_PATCH_CAPACITY \(collisionSurfacePatchContacts)
    #define MESH_EDGE_NORMAL_BINS \(collisionMeshEdgeNormalBins)
    #define MESH_DIRECTION_SLOTS \(collisionMeshDirectionSlots)
    #define MESH_SPATIAL_SLOTS \(collisionMeshSpatialSlots)

    """
}

/// Compiles the collision kernels (Shaders/*.metal, concatenated in filename
/// order; see Shaders/README.md) and caches one pipeline set per device and
/// clip-workspace size, so producers built for many scenes share them.
final class CollisionShaderLibrary {
    let pipelines: [String: MTLComputePipelineState]

    static let kernelNames: Set<String> = [
        "scan_blocks", "scan_block_sums", "scan_add_offsets", "scan_prepare_pairs",
        "bp_count", "bp_scatter", "bp_rank_cells", "bp_count_pairs", "bp_emit_pairs",
        "bp_finalize_pairs", "bp_count_hierarchy_pairs", "bp_emit_hierarchy_pairs",
        "bp_finalize_hierarchy_pairs", "np_collide_analytic", "np_collide_convex",
        "rigid_contact_export", "rigid_contact_export_header", "rigid_contact_flag_pairs",
    ]

    private struct Key: Hashable {
        let device: UInt64
        let clipWorkspaceVertices: Int
        let wideEdgeIndices: Bool
        let contactSlots: Int
        let predictive: Bool
        let meshSDF: Bool
        let cooperativeConvex: Bool
    }
    private static var cache: [Key: CollisionShaderLibrary] = [:]
    private static let lock = NSLock()

    static func shared(device: MTLDevice, clipWorkspaceVertices: Int, wideEdgeIndices: Bool = false,
                       contactSlots: Int = collisionConvexMaxContacts, predictive: Bool = false,
                       meshSDF: Bool = false, cooperativeConvex: Bool = false) throws -> CollisionShaderLibrary {
        let key = Key(device: device.registryID, clipWorkspaceVertices: clipWorkspaceVertices,
                      wideEdgeIndices: wideEdgeIndices, contactSlots: contactSlots, predictive: predictive, meshSDF: meshSDF,
                      cooperativeConvex: cooperativeConvex)
        lock.lock()
        defer { lock.unlock() }
        if let library = cache[key] { return library }
        let library = try CollisionShaderLibrary(device: device, clipWorkspaceVertices: clipWorkspaceVertices,
            wideEdgeIndices: wideEdgeIndices, contactSlots: contactSlots, predictive: predictive, meshSDF: meshSDF,
            cooperativeConvex: cooperativeConvex)
        cache[key] = library
        return library
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let pipeline = pipelines[name] else {
            preconditionFailure("collision kernel \(name) is not in the compiled library")
        }
        return pipeline
    }

    private init(device: MTLDevice, clipWorkspaceVertices: Int, wideEdgeIndices: Bool,
                 contactSlots: Int, predictive: Bool, meshSDF: Bool, cooperativeConvex: Bool) throws {
        var source = "#include <metal_stdlib>\nusing namespace metal;\n"
        source += meshContactLayoutDefines(capacity: contactSlots)
        if wideEdgeIndices { source += "#define NPC_WIDE_EDGE_INDICES 1\n" }
        if predictive { source += "#define NPC_PREDICT 1\n" }
        if clipWorkspaceVertices != 32 {
            source += "#define NPC_MAX_FACE_VERTICES \(clipWorkspaceVertices)\n"
        }
        if meshSDF { source += "#define NP_ENABLE_MESH_SDF 1\n" }
        for url in try Self.sourceURLs()
        where (meshSDF || !Self.meshSourceFiles.contains(url.lastPathComponent))
            && !Self.packedSourceFiles.contains(url.lastPathComponent) {
            var text = try String(contentsOf: url, encoding: .utf8)
            // One include at the top is enough; each file keeps its own so it
            // reads standalone.
            text = text.replacingOccurrences(of: "#include <metal_stdlib>", with: "")
            text = text.replacingOccurrences(of: "using namespace metal;", with: "")
            source += text + "\n"
        }
        // A shader bundle out of step with these Swift mirrors fails here,
        // at load time, rather than corrupting buffers.
        source += """
            static_assert(sizeof(CollisionParams) == \(MemoryLayout<CollisionParamsGPU>.stride), "CollisionParams layout");
            static_assert(sizeof(BroadphaseItem) == \(MemoryLayout<BroadphaseItemGPU>.stride), "BroadphaseItem layout");
            static_assert(sizeof(ColliderBVHNodeGPU) == \(MemoryLayout<ColliderBVHNodeGPU>.stride), "BVH node layout");
            static_assert(sizeof(ConvexHullGPU) == \(MemoryLayout<ConvexHullGPU>.stride), "ConvexHullGPU layout");
            static_assert(sizeof(ConvexFaceGPU) == \(MemoryLayout<ConvexFaceGPU>.stride), "ConvexFaceGPU layout");
            static_assert(sizeof(ConvexEdgeGPU) == \(MemoryLayout<ConvexEdgeGPU>.stride), "ConvexEdgeGPU layout");
            #if NP_ENABLE_MESH_SDF
            static_assert(sizeof(MeshSDFCollider) == \(MemoryLayout<MeshSDFColliderGPU>.stride), "MeshSDFCollider layout");
            #endif
            static_assert(sizeof(ContactManifold) == \(collisionManifoldStride(contactSlots: collisionConvexMaxContacts)), "ContactManifold layout");
            static_assert(MESH_MANIFOLD_CAPACITY == \(contactSlots), "contact slots per pair");
            static_assert(CTR_TOTAL == \(CollisionCounters.total), "counter layout");
            static_assert(HIERARCHY_MAX_LEAVES == \(RigidBroadphaseHierarchy.maxLeavesPerProxy)u, "leaves per proxy");

            """
        let options = MTLCompileOptions()
        if #available(macOS 15.0, iOS 18.0, *) {
            options.mathMode = .fast
        } else {
            options.fastMathEnabled = true
        }
        let library: MTLLibrary
        do {
            // With a cooperative pass the scalar convex kernel leaves large pairs to it.
            library = try device.makeLibrary(
                source: (cooperativeConvex ? "#define NPC_SKIP_LARGE 1\n" : "") + source, options: options)
        } catch {
            throw RigidContactGPUProducer.ProducerError.shaderCompile("\(error)")
        }
        var pipelines: [String: MTLComputePipelineState] = [:]
        let kernels = meshSDF ? Self.kernelNames.union(["np_collide_mesh_sdf"]) : Self.kernelNames
        for name in kernels {
            guard let function = library.makeFunction(name: name) else {
                throw RigidContactGPUProducer.ProducerError.kernelMissing(name)
            }
            pipelines[name] = try device.makeLabeledPipeline(function)
        }
        if cooperativeConvex {
            // The same convex query compiled for one SIMD group per pair.
            let cooperative: MTLLibrary
            do {
                cooperative = try device.makeLibrary(
                    source: "#define NPC_SIMD 1\n#define NPC_COOPERATIVE_PASS 1\n" + source, options: options)
            } catch {
                throw RigidContactGPUProducer.ProducerError.shaderCompile("\(error)")
            }
            guard let function = cooperative.makeFunction(name: "np_collide_convex_wide") else {
                throw RigidContactGPUProducer.ProducerError.kernelMissing("np_collide_convex_wide")
            }
            pipelines["np_collide_convex_wide"] = try device.makeLabeledPipeline(function)
        }
        self.pipelines = pipelines
    }

    static let bundleName = "steel-metal_SteelCollision.bundle"
    static let meshSourceFiles: Set<String> = ["MeshSDF.metal", "MeshSDFTranslation.metal", "MeshSDFMotion.metal", "MeshNarrowPhaseWork.metal"]
    /// The packed-scene narrow phase is compiled by its consumers, after their packed layout.
    static let packedSourceFiles: Set<String> = ["PackedNarrowPhase.metal"]

    /// Explicit compilation order of the collision shader sources.
    static let orderedSourceFiles = [
        "CollisionTypes.metal",
        "Scan.metal",
        "BroadPhaseGrid.metal",
        "BroadPhaseHierarchy.metal",
        "BoxFeatures.metal",
        "SupportMapping.metal",
        "PolyhedralManifold.metal",
        "PolyhedralSeparation.metal",
        "RoundShapes.metal",
        "PairContacts.metal",
        "MeshSDF.metal",
        "MeshSDFTranslation.metal",
        "MeshSDFMotion.metal",
        "MeshNarrowPhaseWork.metal",
        "NarrowPhaseQuery.metal",
        "NarrowPhase.metal",
        "ContactExport.metal",
        "PackedNarrowPhase.metal",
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

/// A function whose address identifies the image that contains SteelCollision.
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
    guard let url = try CollisionShaderLibrary.sourceURLs().first(where: { $0.lastPathComponent == "PackedNarrowPhase.metal" })
    else { throw CocoaError(.fileNoSuchFile) }
    return try String(contentsOf: url, encoding: .utf8)
}

/// Shared SDF pair geometry and the layout of the immutable asset buffers.
package func meshSDFQueryMetalSource() throws -> String {
    let files = try CollisionShaderLibrary.sourceURLs().filter {
        ["CollisionTypes.metal", "MeshSDF.metal", "MeshSDFTranslation.metal", "MeshSDFMotion.metal", "MeshNarrowPhaseWork.metal"].contains($0.lastPathComponent)
    }
    let source = try files.map { try String(contentsOf: $0, encoding: .utf8) }.joined(separator: "\n")
    return meshContactLayoutDefines(capacity: collisionMaxContacts) + source + "\nstatic_assert(sizeof(MeshSDFCollider) == \(MemoryLayout<MeshSDFColliderGPU>.stride), \"MeshSDFCollider layout\");\n"
}

/// The ordinary narrow phase can read a consumer's body state without linking
/// the serial producer's broad phase, allocator or export kernel.
package func ordinaryNarrowPhaseMetalSource() throws -> String {
    let names: Set<String> = ["CollisionTypes.metal", "BoxFeatures.metal", "SupportMapping.metal",
        "PolyhedralManifold.metal", "PolyhedralSeparation.metal", "RoundShapes.metal", "PairContacts.metal",
        "NarrowPhaseQuery.metal"]
    return try CollisionShaderLibrary.sourceURLs().filter { names.contains($0.lastPathComponent) }
        .map { try String(contentsOf: $0, encoding: .utf8) }.joined(separator: "\n")
}
