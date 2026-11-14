import Foundation
import Metal

/// Compiles the collision kernels (Shaders/*.metal, concatenated in filename
/// order; see Shaders/README.md) and caches one pipeline set per device and
/// clip-workspace size, so producers built for many scenes share them.
final class CollisionShaderLibrary {
    let pipelines: [String: MTLComputePipelineState]

    static let kernelNames: Set<String> = [
        "scan_blocks", "scan_block_sums", "scan_add_offsets",
        "bp_count", "bp_scatter", "bp_rank_cells", "bp_count_pairs", "bp_emit_pairs",
        "bp_finalize_pairs", "bp_count_hierarchy_pairs", "bp_emit_hierarchy_pairs",
        "bp_finalize_hierarchy_pairs", "np_collide_analytic", "np_collide_convex",
        "rigid_contact_export", "rigid_contact_export_header",
    ]

    private struct Key: Hashable {
        let device: UInt64
        let clipWorkspaceVertices: Int
    }
    private static var cache: [Key: CollisionShaderLibrary] = [:]
    private static let lock = NSLock()

    static func shared(device: MTLDevice, clipWorkspaceVertices: Int) throws -> CollisionShaderLibrary {
        let key = Key(device: device.registryID, clipWorkspaceVertices: clipWorkspaceVertices)
        lock.lock()
        defer { lock.unlock() }
        if let library = cache[key] { return library }
        let library = try CollisionShaderLibrary(device: device, clipWorkspaceVertices: clipWorkspaceVertices)
        cache[key] = library
        return library
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let pipeline = pipelines[name] else {
            preconditionFailure("collision kernel \(name) is not in the compiled library")
        }
        return pipeline
    }

    private init(device: MTLDevice, clipWorkspaceVertices: Int) throws {
        var source = "#include <metal_stdlib>\nusing namespace metal;\n"
        if clipWorkspaceVertices != 32 {
            source += "#define NPC_MAX_FACE_VERTICES \(clipWorkspaceVertices)\n"
        }
        for url in try Self.sourceURLs() {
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
        static_assert(sizeof(ContactManifold) == \(MemoryLayout<ContactManifoldGPU>.stride), "ContactManifold layout");
        static_assert(MAX_CONTACTS == \(collisionMaxContacts), "contact slots per pair");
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
            library = try device.makeLibrary(source: source, options: options)
        } catch {
            throw RigidContactGPUProducer.ProducerError.shaderCompile("\(error)")
        }
        var pipelines: [String: MTLComputePipelineState] = [:]
        for name in Self.kernelNames {
            guard let function = library.makeFunction(name: name) else {
                throw RigidContactGPUProducer.ProducerError.kernelMissing(name)
            }
            pipelines[name] = try device.makeComputePipelineState(function: function)
        }
        self.pipelines = pipelines
    }

    private static func sourceURLs() throws -> [URL] {
        var urls = Bundle.module.urls(forResourcesWithExtension: "metal", subdirectory: "Shaders") ?? []
        if urls.isEmpty {
            urls = Bundle.module.urls(forResourcesWithExtension: "metal", subdirectory: nil) ?? []
        }
        guard !urls.isEmpty else {
            throw RigidContactGPUProducer.ProducerError.shaderCompile("no .metal resources in the SteelCollision bundle")
        }
        return urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}
