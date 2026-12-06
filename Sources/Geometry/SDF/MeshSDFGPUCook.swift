// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Utils

/// Cooks a `MeshSDF` distance grid on the GPU: one thread per voxel finds the nearest triangle
/// through the cooking hierarchy (`TriangleMeshCookingQueries`) and signs it by the same rule as
/// the CPU cook (`TriangleMeshDistanceField.signedDistance`): the angle-weighted pseudonormal of
/// the closest feature for a closed manifold, otherwise the hierarchy's winding number with the
/// exact winding number near its threshold. The nearest triangle is the minimum of (distance,
/// triangle index), as on the CPU, so traversal order does not change it.
enum MeshSDFGPUCook {
    private struct Pipeline: @unchecked Sendable {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let state: MTLComputePipelineState
    }

    private static let pipeline: Pipeline? = {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
        let options = MTLCompileOptions()
        options.useMetal31()
        if #available(macOS 15.0, *) {
            options.mathMode = .safe
        } else {
            options.fastMathEnabled = false
        }
        guard let library = try? device.makeLibrary(source: source, options: options),
              let function = library.makeFunction(name: "mesh_sdf_cook"),
              let state = try? device.makeComputePipelineState(function: function) else { return nil }
        return Pipeline(device: device, queue: queue, state: state)
    }()

    /// The grid `origin + voxel * (x, y, z)`, x fastest, or nil without a usable GPU.
    static func distances(field: TriangleMeshDistanceField, queries: TriangleMeshCookingQueries,
                          origin: F3, cell: F3, dims: SIMD3<Int>) -> [Float]? {
        guard let pipeline, !field.triangles.isEmpty else { return nil }
        let device = pipeline.device
        let flat = queries.flatNodes
        let nodeCount = flat.lower.count
        func pack(_ v: F3, _ w: Float) -> SIMD4<Float> { SIMD4(v, w) }
        var nodeA = [SIMD4<Float>](), nodeB = [SIMD4<Float>](), nodeC = [SIMD4<Float>](), nodeD = [SIMD4<Float>]()
        nodeA.reserveCapacity(nodeCount); nodeB.reserveCapacity(nodeCount)
        nodeC.reserveCapacity(nodeCount); nodeD.reserveCapacity(nodeCount)
        for i in 0..<nodeCount {
            nodeA.append(pack(flat.lower[i], Float(bitPattern: UInt32(bitPattern: flat.left[i]))))
            nodeB.append(pack(flat.upper[i], Float(bitPattern: UInt32(bitPattern: flat.right[i]))))
            nodeC.append(pack(flat.centroid[i], flat.radius[i]))
            nodeD.append(pack(flat.areaVector[i], Float(bitPattern: flat.leafStart[i] | (flat.leafCount[i] << 28))))
        }
        guard flat.leafTriangles.count < 1 << 28, flat.leafCount.allSatisfy({ $0 < 16 }) else { return nil }
        let vertices = field.vertices.map { SIMD4<Float>($0, 0) }
        let triangles = field.triangles.map { SIMD4<UInt32>(UInt32($0.x), UInt32($0.y), UInt32($0.z), 0) }
        let faceNormals = field.faceNormals.map { SIMD4<Float>($0, 0) }
        let vertexNormals = field.vertexNormals.map { SIMD4<Float>($0, 0) }
        var edgeNormals = [SIMD4<Float>]()
        edgeNormals.reserveCapacity(3 * field.triangles.count)
        for (t, tri) in field.triangles.enumerated() {
            for (a, b) in [(tri.x, tri.y), (tri.y, tri.z), (tri.z, tri.x)] {
                let key = UInt64(min(a, b)) << 32 | UInt64(max(a, b))
                edgeNormals.append(SIMD4(field.edgeNormals[key] ?? field.faceNormals[t], 0))
            }
        }
        // At least 16 bytes for every binding, filled with only the array's own bytes.
        func buffer<T>(_ array: [T]) -> MTLBuffer? {
            array.withUnsafeBytes { bytes in
                guard let buffer = device.makeBuffer(length: max(bytes.count, 16), options: .storageModeShared) else { return nil }
                if let base = bytes.baseAddress, bytes.count > 0 { buffer.contents().copyMemory(from: base, byteCount: bytes.count) }
                return buffer
            }
        }
        let count = dims.x * dims.y * dims.z
        guard let a = buffer(nodeA), let b = buffer(nodeB), let c = buffer(nodeC), let d = buffer(nodeD),
              let leaves = buffer(flat.leafTriangles.isEmpty ? [UInt32(0)] : flat.leafTriangles),
              let v = buffer(vertices), let t = buffer(triangles), let fn = buffer(faceNormals),
              let vn = buffer(vertexNormals), let en = buffer(edgeNormals),
              let out = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModeShared)
        else { return nil }
        struct Params {
            var originVoxel: SIMD4<Float>
            var cell: SIMD4<Float>  // per-axis cell size
            var dims: SIMD4<UInt32>  // x, y, z, sign method (0 pseudonormal, 1 winding)
            var counts: SIMD4<UInt32>  // root, nodes, triangles, first voxel
        }
        let chunk = 1 << 20
        let width = pipeline.state.threadExecutionWidth
        var first = 0
        while first < count {
            let n = min(chunk, count - first)
            var params = Params(
                originVoxel: SIMD4(origin, cell.max()), cell: SIMD4(cell, 0),
                dims: SIMD4(UInt32(dims.x), UInt32(dims.y), UInt32(dims.z), field.signMethod == .windingNumber ? 1 : 0),
                counts: SIMD4(UInt32(flat.root), UInt32(nodeCount), UInt32(field.triangles.count), UInt32(first)))
            guard let commands = pipeline.queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(pipeline.state)
            for (i, buffer) in [a, b, c, d, leaves, v, t, fn, vn, en, out].enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 11)
            encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(4 * width, 256), height: 1, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if commands.error != nil { return nil }
            first += n
        }
        let pointer = out.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct Params { float4 originVoxel; float4 cell; uint4 dims; uint4 counts; };

    // TriangleMeshDistanceField.closest: the closest point and its feature
    // (0, 1, 2 vertices; 3 edge ab, 4 edge bc, 5 edge ca; 6 face).
    inline float3 closest(float3 p, float3 a, float3 b, float3 c, thread uint& feature) {
        const float3 ab = b - a, ac = c - a, ap = p - a;
        const float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) { feature = 0; return a; }
        const float3 bp = p - b;
        const float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) { feature = 1; return b; }
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) { feature = 3; return a + ab * (d1 / (d1 - d3)); }
        const float3 cp = p - c;
        const float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) { feature = 2; return c; }
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) { feature = 5; return a + ac * (d2 / (d2 - d6)); }
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
            feature = 4;
            return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        }
        feature = 6;
        const float denom = 1 / (va + vb + vc);
        return a + ab * (vb * denom) + ac * (vc * denom);
    }

    inline float solid_angle(float3 p, float3 a, float3 b, float3 c) {
        a -= p; b -= p; c -= p;
        const float la = length(a), lb = length(b), lc = length(c);
        return atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
    }

    kernel void mesh_sdf_cook(device const float4* nodeA [[buffer(0)]],    // lower, left
                              device const float4* nodeB [[buffer(1)]],    // upper, right
                              device const float4* nodeC [[buffer(2)]],    // centroid, radius
                              device const float4* nodeD [[buffer(3)]],    // area vector, leaf start | count << 28
                              device const uint* leafTriangles [[buffer(4)]],
                              device const float4* vertices [[buffer(5)]],
                              device const uint4* triangles [[buffer(6)]],
                              device const float4* faceNormals [[buffer(7)]],
                              device const float4* vertexNormals [[buffer(8)]],
                              device const float4* edgeNormals [[buffer(9)]],
                              device float* out [[buffer(10)]],
                              constant Params& params [[buffer(11)]],
                              uint tid [[thread_position_in_grid]]) {
        const uint index = params.counts.w + tid;
        const uint3 dims = params.dims.xyz;
        if (index >= dims.x * dims.y * dims.z) return;
        const uint x = index % dims.x, y = (index / dims.x) % dims.y, z = index / (dims.x * dims.y);
        const float3 p = params.originVoxel.xyz + params.cell.xyz * float3(float(x), float(y), float(z));
        const uint root = params.counts.x, nodes = params.counts.y, triangleCount = params.counts.z;

        // Nearest triangle: the minimum of (squared distance, triangle index).
        float best = INFINITY;
        uint bestTriangle = UINT_MAX, bestFeature = 6;
        float3 bestPoint = float3(0);
        uint stack[64];
        uint top = 0;
        stack[top++] = root;
        for (uint guard = 0; top > 0 && guard < 4u * nodes + 4u; ++guard) {
            const uint n = stack[--top];
            const float4 lo = nodeA[n], hi = nodeB[n];
            const float3 outside = max(float3(0), max(lo.xyz - p, p - hi.xyz));
            if (length_squared(outside) > best) continue;
            const int left = as_type<int>(lo.w), right = as_type<int>(hi.w);
            if (left < 0) {
                const uint packed = as_type<uint>(nodeD[n].w), start = packed & 0x0fffffffu, count = packed >> 28;
                for (uint k = 0; k < count; ++k) {
                    const uint t = leafTriangles[start + k];
                    const uint4 tri = triangles[t];
                    uint feature;
                    const float3 q = closest(p, vertices[tri.x].xyz, vertices[tri.y].xyz, vertices[tri.z].xyz, feature);
                    const float d = length_squared(q - p);
                    if (d < best || (d == best && t < bestTriangle)) {
                        best = d; bestTriangle = t; bestPoint = q; bestFeature = feature;
                    }
                }
                continue;
            }
            const float3 ol = max(float3(0), max(nodeA[left].xyz - p, p - nodeB[left].xyz));
            const float3 orr = max(float3(0), max(nodeA[right].xyz - p, p - nodeB[right].xyz));
            const float a = length_squared(ol), b = length_squared(orr);
            if (top + 2u > 64u) continue;
            // Push the farther child first so the nearer one is searched first.
            if (a <= b) { stack[top++] = uint(right); stack[top++] = uint(left); }
            else { stack[top++] = uint(left); stack[top++] = uint(right); }
        }
        if (bestTriangle == UINT_MAX) { out[index] = INFINITY; return; }
        const float distance = sqrt(best);
        bool inside;
        if (params.dims.w == 0u) {
            const uint4 tri = triangles[bestTriangle];
            float3 normal;
            switch (bestFeature) {
                case 0: normal = vertexNormals[tri.x].xyz; break;
                case 1: normal = vertexNormals[tri.y].xyz; break;
                case 2: normal = vertexNormals[tri.z].xyz; break;
                case 3: normal = edgeNormals[3u * bestTriangle].xyz; break;
                case 4: normal = edgeNormals[3u * bestTriangle + 1u].xyz; break;
                case 5: normal = edgeNormals[3u * bestTriangle + 2u].xyz; break;
                default: normal = faceNormals[bestTriangle].xyz; break;
            }
            inside = dot(p - bestPoint, normal) < 0;
        } else {
            // Hierarchy winding number: far nodes by their area vector (dipole), near ones exactly.
            float w = 0;
            top = 0;
            stack[top++] = root;
            for (uint guard = 0; top > 0 && guard < 4u * nodes + 4u; ++guard) {
                const uint n = stack[--top];
                const float4 cr = nodeC[n];
                const float3 delta = cr.xyz - p;
                const float r2 = length_squared(delta);
                if (r2 > 16 * cr.w * cr.w) {
                    w += dot(nodeD[n].xyz, delta) / (4 * M_PI_F * r2 * sqrt(r2));
                    continue;
                }
                const int left = as_type<int>(nodeA[n].w), right = as_type<int>(nodeB[n].w);
                if (left >= 0) {
                    if (top + 2u > 64u) continue;
                    stack[top++] = uint(right); stack[top++] = uint(left);
                    continue;
                }
                const uint packed = as_type<uint>(nodeD[n].w), start = packed & 0x0fffffffu, count = packed >> 28;
                float leaf = 0;
                for (uint k = 0; k < count; ++k) {
                    const uint4 tri = triangles[leafTriangles[start + k]];
                    leaf += solid_angle(p, vertices[tri.x].xyz, vertices[tri.y].xyz, vertices[tri.z].xyz);
                }
                w += leaf / (2 * M_PI_F);
            }
            if (abs(w - 0.5f) <= 0.08f) {
                // Near the threshold: the exact winding number over every triangle.
                float total = 0;
                for (uint t = 0; t < triangleCount; ++t) {
                    const uint4 tri = triangles[t];
                    total += solid_angle(p, vertices[tri.x].xyz, vertices[tri.y].xyz, vertices[tri.z].xyz);
                }
                w = total / (2 * M_PI_F);
            }
            inside = w > 0.5f;
        }
        out[index] = inside ? -distance : distance;
    }
    """
}
