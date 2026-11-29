#if compiler(>=6.2)
import Foundation
import Metal
import MetalSimRenderer
import simd

/// Leaves the stage's camera and rigid fixtures in the pose scene and supplies
/// a GPU-backed mesh for the deformable specimens.
@MainActor
final class ReducedSurfaceScene: GPUSimRenderableScene {
    struct Publication {
        let event: MTLSharedEvent
        let value: UInt64
        let command: MTLCommandBuffer
    }

    private let base: GPUSimPoseScene
    private let vertexCount: Int
    private let neighborOffsets: MTLBuffer
    private let neighborPairs: MTLBuffer
    private let vertexColors: MTLBuffer
    private let normals: MTLComputePipelineState
    let surface: GPUSimSkinnedRenderSurface
    var positions: MTLBuffer
    var publications: [Publication] = []
    var revision: UInt64 = 0

    init(base: GPUSimPoseScene, triangles: [SIMD3<UInt32>], colors: [UInt32]) throws {
        self.base = base
        vertexCount = colors.count
        let device = base.renderDevice
        positions = try Self.makePositions(device: device, count: colors.count)

        var incident = [[SIMD2<UInt32>]](repeating: [], count: colors.count)
        var corners: [UInt32] = []
        for triangle in triangles {
            incident[Int(triangle.x)].append(SIMD2(triangle.y, triangle.z))
            incident[Int(triangle.y)].append(SIMD2(triangle.z, triangle.x))
            incident[Int(triangle.z)].append(SIMD2(triangle.x, triangle.y))
            corners += [triangle.x, triangle.y, triangle.z]
        }
        var offsets: [UInt32] = [0]
        var neighbors: [SIMD2<UInt32>] = []
        for pairs in incident {
            neighbors.append(contentsOf: pairs)
            offsets.append(UInt32(neighbors.count))
        }

        func upload<T>(_ values: [T]) throws -> MTLBuffer {
            try values.withUnsafeBytes { bytes in
                guard let start = bytes.baseAddress,
                      let buffer = device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared)
                else { throw ViewerError.rendering("cannot allocate reduced surface topology") }
                return buffer
            }
        }
        neighborOffsets = try upload(offsets)
        neighborPairs = try upload(neighbors)
        vertexColors = try upload(colors)
        guard let vertices = device.makeBuffer(
            length: colors.count * MemoryLayout<GPUSimSkinRenderVertex>.stride, options: .storageModePrivate)
        else { throw ViewerError.rendering("cannot allocate reduced surface vertices") }
        surface = GPUSimSkinnedRenderSurface(
            triangles: try upload(corners), triangleCount: triangles.count, vertices: vertices)
        let library = try device.makeLibrary(source: Self.normalShader, options: nil)
        guard let function = library.makeFunction(name: "updateReducedSurfaceNormals") else {
            throw ViewerError.rendering("cannot load reduced surface normal kernel")
        }
        normals = try device.makeComputePipelineState(function: function)
    }

    static func makePositions(device: MTLDevice, count: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(
            length: count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModePrivate)
        else { throw ViewerError.rendering("cannot allocate reduced surface positions") }
        return buffer
    }

    var renderDevice: MTLDevice { base.renderDevice }
    var renderBodyCount: Int { base.renderBodyCount }
    var renderRigidInstanceCount: Int { base.renderRigidInstanceCount }
    var renderInstanceBufferOptions: MTLResourceOptions { base.renderInstanceBufferOptions }
    var renderStateRevision: UInt64? { revision }
    var rendererStateIsValid: Bool { base.rendererStateIsValid }
    var renderCameraHint: GPUSimRenderCameraHint { base.renderCameraHint }
    var renderContentBounds: GPUSimContentBounds? { base.renderContentBounds }
    var softRenderSurface: GPUSimSoftRenderSurface? { nil }
    var skinnedRenderSurface: GPUSimSkinnedRenderSurface? { surface }
    var rigidMeshRenderSurface: GPUSimRigidMeshRenderSurface? { base.rigidMeshRenderSurface }
    var convexDebugRenderSurface: GPUSimConvexDebugRenderSurface? { nil }

    func encodeRenderInstances(
        _ command: MTLCommandBuffer, instances: MTLBuffer, colorMode: GPUSimRenderColorMode,
        appearanceOverrides: MTLBuffer?
    ) throws {
        for publication in publications {
            command.encodeWaitForEvent(publication.event, value: publication.value)
        }
        try base.encodeRenderInstances(
            command, instances: instances, colorMode: colorMode, appearanceOverrides: appearanceOverrides)
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw ViewerError.rendering("cannot encode reduced surface normals")
        }
        encoder.label = "Reduced surface normals"
        encoder.setComputePipelineState(normals)
        for (index, buffer) in [positions, neighborOffsets, neighborPairs, vertexColors, surface.vertices].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index)
        }
        encoder.dispatchThreads(
            MTLSize(width: vertexCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normals.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private static let normalShader = """
        #include <metal_stdlib>
        using namespace metal;

        struct RenderVertex {
            float4 position;
            float4 normal;
        };

        kernel void updateReducedSurfaceNormals(
            device const float4* positions [[buffer(0)]],
            device const uint* neighborOffsets [[buffer(1)]],
            device const uint2* neighborPairs [[buffer(2)]],
            device const uint* colors [[buffer(3)]],
            device RenderVertex* vertices [[buffer(4)]],
            uint vertexIndex [[thread_position_in_grid]]) {
            float3 position = positions[vertexIndex].xyz;
            float3 areaNormal = 0;
            for (uint entry = neighborOffsets[vertexIndex]; entry < neighborOffsets[vertexIndex + 1]; ++entry) {
                uint2 pair = neighborPairs[entry];
                areaNormal += cross(positions[pair.x].xyz - position, positions[pair.y].xyz - position);
            }
            float squaredLength = dot(areaNormal, areaNormal);
            float3 normal = squaredLength > 1e-20f ? areaNormal * rsqrt(squaredLength) : float3(0, 0, 1);
            vertices[vertexIndex].position = float4(position, 1);
            vertices[vertexIndex].normal = float4(normal, as_type<float>(colors[vertexIndex]));
        }
        """
}
#endif
