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
        let denseState: MTLComputePipelineState
        let selectBricksState: MTLComputePipelineState
        let bricksState: MTLComputePipelineState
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
              let denseFn = library.makeFunction(name: "mesh_sdf_cook"),
              let selectFn = library.makeFunction(name: "mesh_sdf_select_bricks"),
              let bricksFn = library.makeFunction(name: "mesh_sdf_cook_bricks"),
              let denseState = try? device.makeComputePipelineState(function: denseFn),
              let selectBricksState = try? device.makeComputePipelineState(function: selectFn),
              let bricksState = try? device.makeComputePipelineState(function: bricksFn) else { return nil }
        return Pipeline(
            device: device, queue: queue, denseState: denseState,
            selectBricksState: selectBricksState, bricksState: bricksState)
    }()

    private struct UploadedHierarchy {
        let buffers: [MTLBuffer]  // [nodeA, nodeB, nodeC, nodeD, leaves, v, t, fn, vn, en]
        let root: UInt32
        let nodeCount: UInt32
        let triangleCount: UInt32
        let signMethod: UInt32
    }

    private struct Params {
        var originVoxel: SIMD4<Float>
        var cell: SIMD4<Float>     // per-axis cell size
        var dims: SIMD4<UInt32>    // x, y, z (or brickCount for bricks), sign method (0 pseudonormal, 1 winding)
        var counts: SIMD4<UInt32>  // root, nodes, triangles, first voxel
    }

    private static func uploadHierarchy(
        device: MTLDevice,
        field: TriangleMeshDistanceField,
        queries: TriangleMeshCookingQueries
    ) -> UploadedHierarchy? {
        guard !field.triangles.isEmpty else { return nil }
        let flat = queries.flatNodes
        let nodeCount = flat.lower.count
        guard flat.leafTriangles.count < 1 << 28, flat.leafCount.allSatisfy({ $0 < 16 }) else { return nil }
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
        func makeBuffer<T>(_ array: [T]) -> MTLBuffer? {
            array.withUnsafeBytes { bytes in
                guard let buffer = device.makeBuffer(length: max(bytes.count, 16), options: .storageModeShared) else { return nil }
                if let base = bytes.baseAddress, bytes.count > 0 { buffer.contents().copyMemory(from: base, byteCount: bytes.count) }
                return buffer
            }
        }
        guard let a = makeBuffer(nodeA), let b = makeBuffer(nodeB), let c = makeBuffer(nodeC), let d = makeBuffer(nodeD),
              let leaves = makeBuffer(flat.leafTriangles.isEmpty ? [UInt32(0)] : flat.leafTriangles),
              let v = makeBuffer(vertices), let t = makeBuffer(triangles), let fn = makeBuffer(faceNormals),
              let vn = makeBuffer(vertexNormals), let en = makeBuffer(edgeNormals)
        else { return nil }
        return UploadedHierarchy(
            buffers: [a, b, c, d, leaves, v, t, fn, vn, en],
            root: UInt32(flat.root),
            nodeCount: UInt32(nodeCount),
            triangleCount: UInt32(field.triangles.count),
            signMethod: field.signMethod == .windingNumber ? 1 : 0)
    }

    private static func cookDense(
        pipeline: Pipeline,
        hierarchy: UploadedHierarchy,
        origin: F3,
        cell: F3,
        dims: SIMD3<Int>
    ) -> [Float]? {
        let count = dims.x * dims.y * dims.z
        guard let out = pipeline.device.makeBuffer(length: max(count * MemoryLayout<Float>.stride, 16),
                                                   options: .storageModeShared) else { return nil }
        let chunk = 1 << 20
        let width = pipeline.denseState.threadExecutionWidth
        var first = 0
        while first < count {
            let n = min(chunk, count - first)
            var params = Params(
                originVoxel: SIMD4(origin, cell.max()), cell: SIMD4(cell, 0),
                dims: SIMD4(UInt32(dims.x), UInt32(dims.y), UInt32(dims.z), hierarchy.signMethod),
                counts: SIMD4(hierarchy.root, hierarchy.nodeCount, hierarchy.triangleCount, UInt32(first)))
            guard let commands = pipeline.queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(pipeline.denseState)
            for (i, buffer) in hierarchy.buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
            encoder.setBuffer(out, offset: 0, index: 10)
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

    /// The grid `origin + voxel * (x, y, z)`, x fastest, or nil without a usable GPU.
    static func distances(field: TriangleMeshDistanceField, queries: TriangleMeshCookingQueries,
                          origin: F3, cell: F3, dims: SIMD3<Int>) -> [Float]? {
        guard let pipeline,
              let hierarchy = uploadHierarchy(device: pipeline.device, field: field, queries: queries) else { return nil }
        return cookDense(pipeline: pipeline, hierarchy: hierarchy, origin: origin, cell: cell, dims: dims)
    }

    /// Three-stage sparse GPU cook sharing one BVH upload:
    /// 1) cooks the 2× coarse grid (`mesh_sdf_cook`),
    /// 2) selects active narrow-band bricks on GPU using coarse center + BVH AABB culling (`mesh_sdf_select_bricks`),
    /// 3) cooks only active `8×8×8` Float32 bricks (`mesh_sdf_cook_bricks`), storing the coarse trilinear value
    ///    at any fine node touching a cell in an empty brick so active/empty brick faces stay continuous.
    static func sparseGrid(
        field: TriangleMeshDistanceField,
        queries: TriangleMeshCookingQueries,
        origin: F3,
        cell: F3,
        dims: SIMD3<Int>,
        band: Float,
        interiorBand: Float? = nil
    ) -> MeshSDF.SparseGrid? {
        guard let pipeline,
              let hierarchy = uploadHierarchy(device: pipeline.device, field: field, queries: queries) else { return nil }
        let brickDims = MeshSDF.SparseGrid.brickDimensions(for: dims)
        let coarseDims = MeshSDF.SparseGrid.coarseDimensions(for: brickDims)
        let coarseCell = cell * Float(MeshSDF.SparseGrid.coarseStride)
        guard let coarseDistances = cookDense(
            pipeline: pipeline, hierarchy: hierarchy, origin: origin, cell: coarseCell, dims: coarseDims) else { return nil }

        // Stage 2: GPU brick selection using coarse corners + BVH AABB distance.
        let brickCount = brickDims.x * brickDims.y * brickDims.z
        let innerBand = interiorBand ?? band
        guard let coarseBuf = coarseDistances.withUnsafeBytes({ bytes -> MTLBuffer? in
                  guard let buf = pipeline.device.makeBuffer(length: max(bytes.count, 16), options: .storageModeShared) else { return nil }
                  if let base = bytes.baseAddress, bytes.count > 0 { buf.contents().copyMemory(from: base, byteCount: bytes.count) }
                  return buf
              }),
              let flagsBuf = pipeline.device.makeBuffer(length: max(brickCount * MemoryLayout<UInt32>.stride, 16),
                                                        options: .storageModeShared) else { return nil }
        struct SelectParams {
            var originBand: SIMD4<Float>      // xyz = origin, w = band
            var cellInterior: SIMD4<Float>    // xyz = fine cell, w = interiorBand
            var brickDims: SIMD4<UInt32>      // xyz = brickDims, w = root
            var counts: SIMD4<UInt32>         // x = nodes, y = coarseDims.x, z = coarseDims.y, w = brickCount
        }
        var selectParams = SelectParams(
            originBand: SIMD4(origin, band),
            cellInterior: SIMD4(cell, innerBand),
            brickDims: SIMD4(UInt32(brickDims.x), UInt32(brickDims.y), UInt32(brickDims.z), hierarchy.root),
            counts: SIMD4(hierarchy.nodeCount, UInt32(coarseDims.x), UInt32(coarseDims.y), UInt32(brickCount)))
        guard let selectCmd = pipeline.queue.makeCommandBuffer(),
              let selectEnc = selectCmd.makeComputeCommandEncoder() else { return nil }
        selectEnc.setComputePipelineState(pipeline.selectBricksState)
        for (i, buffer) in hierarchy.buffers.enumerated() { selectEnc.setBuffer(buffer, offset: 0, index: i) }
        selectEnc.setBuffer(coarseBuf, offset: 0, index: 10)
        selectEnc.setBuffer(flagsBuf, offset: 0, index: 11)
        selectEnc.setBytes(&selectParams, length: MemoryLayout<SelectParams>.stride, index: 12)
        let selectWidth = pipeline.selectBricksState.threadExecutionWidth
        selectEnc.dispatchThreads(MTLSize(width: brickCount, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: min(4 * selectWidth, 256), height: 1, depth: 1))
        selectEnc.endEncoding()
        selectCmd.commit()
        selectCmd.waitUntilCompleted()
        if selectCmd.error != nil { return nil }

        let flagsPtr = flagsBuf.contents().bindMemory(to: UInt32.self, capacity: brickCount)
        var table = [UInt32](repeating: MeshSDF.SparseGrid.emptyBrick, count: brickCount)
        var activeBricks: [SIMD4<UInt32>] = []
        for bz in 0..<brickDims.z {
            for by in 0..<brickDims.y {
                for bx in 0..<brickDims.x {
                    let flat = bx + brickDims.x * (by + brickDims.y * bz)
                    if flagsPtr[flat] != 0 {
                        table[flat] = UInt32(activeBricks.count)
                        activeBricks.append(SIMD4<UInt32>(UInt32(bx), UInt32(by), UInt32(bz), 0))
                    }
                }
            }
        }
        let totalSamples = activeBricks.count * MeshSDF.SparseGrid.brickSampleCount
        guard totalSamples > 0 else {
            return MeshSDF.SparseGrid(
                brickDimensions: brickDims, coarseDimensions: coarseDims,
                coarseDistances: coarseDistances, brickTable: table, brickDistances: [])
        }
        guard let coordsBuffer = activeBricks.withUnsafeBytes({ bytes -> MTLBuffer? in
                  guard let buf = pipeline.device.makeBuffer(length: max(bytes.count, 16), options: .storageModeShared) else { return nil }
                  if let base = bytes.baseAddress, bytes.count > 0 { buf.contents().copyMemory(from: base, byteCount: bytes.count) }
                  return buf
              }),
              let out = pipeline.device.makeBuffer(length: totalSamples * MemoryLayout<Float>.stride,
                                                   options: .storageModeShared) else { return nil }
        var brickGrid = SIMD4<UInt32>(
            UInt32(brickDims.x), UInt32(brickDims.y), UInt32(brickDims.z), UInt32(coarseDims.x))
        var coarseY = UInt32(coarseDims.y)
        let chunk = 1 << 20
        let width = pipeline.bricksState.threadExecutionWidth
        var first = 0
        while first < totalSamples {
            let n = min(chunk, totalSamples - first)
            var params = Params(
                originVoxel: SIMD4(origin, cell.max()), cell: SIMD4(cell, 0),
                dims: SIMD4(UInt32(activeBricks.count), 0, 0, hierarchy.signMethod),
                counts: SIMD4(hierarchy.root, hierarchy.nodeCount, hierarchy.triangleCount, UInt32(first)))
            guard let commands = pipeline.queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder() else { return nil }
            encoder.setComputePipelineState(pipeline.bricksState)
            for (i, buffer) in hierarchy.buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
            encoder.setBuffer(out, offset: 0, index: 10)
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 11)
            encoder.setBuffer(coordsBuffer, offset: 0, index: 12)
            encoder.setBuffer(coarseBuf, offset: 0, index: 13)
            encoder.setBuffer(flagsBuf, offset: 0, index: 14)
            encoder.setBytes(&brickGrid, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 15)
            encoder.setBytes(&coarseY, length: MemoryLayout<UInt32>.stride, index: 16)
            encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(4 * width, 256), height: 1, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if commands.error != nil { return nil }
            first += n
        }
        let pointer = out.contents().bindMemory(to: Float.self, capacity: totalSamples)
        let brickDistances = Array(UnsafeBufferPointer(start: pointer, count: totalSamples))
        return MeshSDF.SparseGrid(
            brickDimensions: brickDims,
            coarseDimensions: coarseDims,
            coarseDistances: coarseDistances,
            brickTable: table,
            brickDistances: brickDistances)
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

    inline float evaluate_sdf(float3 p,
                              device const float4* nodeA,
                              device const float4* nodeB,
                              device const float4* nodeC,
                              device const float4* nodeD,
                              device const uint* leafTriangles,
                              device const float4* vertices,
                              device const uint4* triangles,
                              device const float4* faceNormals,
                              device const float4* vertexNormals,
                              device const float4* edgeNormals,
                              constant Params& params) {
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
        if (bestTriangle == UINT_MAX) return INFINITY;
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
        return inside ? -distance : distance;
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
        out[index] = evaluate_sdf(p, nodeA, nodeB, nodeC, nodeD, leafTriangles, vertices, triangles,
                                  faceNormals, vertexNormals, edgeNormals, params);
    }

    inline float sample_coarse_node(device const float* coarseDistances, uint cxDim, uint cyDim,
                                    uint gx, uint gy, uint gz) {
        const uint cx = gx >> 1u, cy = gy >> 1u, cz = gz >> 1u;
        const float fx = float(gx & 1u) * 0.5f, fy = float(gy & 1u) * 0.5f, fz = float(gz & 1u) * 0.5f;
        const uint strideY = cxDim, strideZ = cxDim * cyDim;
        const uint base = cx + strideY * cy + strideZ * cz;
        const float d000 = coarseDistances[base];
        const float d100 = coarseDistances[base + 1u];
        const float d010 = coarseDistances[base + strideY];
        const float d110 = coarseDistances[base + strideY + 1u];
        const float d001 = coarseDistances[base + strideZ];
        const float d101 = coarseDistances[base + strideZ + 1u];
        const float d011 = coarseDistances[base + strideZ + strideY];
        const float d111 = coarseDistances[base + strideZ + strideY + 1u];
        const float z0 = mix(mix(d000, d100, fx), mix(d010, d110, fx), fy);
        const float z1 = mix(mix(d001, d101, fx), mix(d011, d111, fx), fy);
        return mix(z0, z1, fz);
    }

    kernel void mesh_sdf_cook_bricks(device const float4* nodeA [[buffer(0)]],
                                     device const float4* nodeB [[buffer(1)]],
                                     device const float4* nodeC [[buffer(2)]],
                                     device const float4* nodeD [[buffer(3)]],
                                     device const uint* leafTriangles [[buffer(4)]],
                                     device const float4* vertices [[buffer(5)]],
                                     device const uint4* triangles [[buffer(6)]],
                                     device const float4* faceNormals [[buffer(7)]],
                                     device const float4* vertexNormals [[buffer(8)]],
                                     device const float4* edgeNormals [[buffer(9)]],
                                     device float* out [[buffer(10)]],
                                     constant Params& params [[buffer(11)]],
                                     device const uint4* activeBricks [[buffer(12)]],
                                     device const float* coarseDistances [[buffer(13)]],
                                     device const uint* brickFlags [[buffer(14)]],
                                     constant uint4& brickGrid [[buffer(15)]],
                                     constant uint& coarseY [[buffer(16)]],
                                     uint tid [[thread_position_in_grid]]) {
        const uint index = params.counts.w + tid;
        const uint total = params.dims.x * 512u;
        if (index >= total) return;
        const uint brickIdx = index >> 9u;
        const uint local = index & 511u;
        const uint lx = local & 7u, ly = (local >> 3u) & 7u, lz = local >> 6u;
        const uint3 bi = activeBricks[brickIdx].xyz;
        const uint gx = bi.x * 8u + lx, gy = bi.y * 8u + ly, gz = bi.z * 8u + lz;
        // Any fine node touching a cell in an empty brick stores the 2x coarse trilinear value
        // so active/empty brick faces, edges, and corners are C0-continuous.
        const uint x0 = (lx == 0u && bi.x > 0u) ? (bi.x - 1u) : bi.x;
        const uint y0 = (ly == 0u && bi.y > 0u) ? (bi.y - 1u) : bi.y;
        const uint z0 = (lz == 0u && bi.z > 0u) ? (bi.z - 1u) : bi.z;
        bool touchesEmpty = false;
        for (uint nz = z0; nz <= bi.z && !touchesEmpty; ++nz)
            for (uint ny = y0; ny <= bi.y && !touchesEmpty; ++ny)
                for (uint nx = x0; nx <= bi.x && !touchesEmpty; ++nx)
                    if (brickFlags[nx + brickGrid.x * (ny + brickGrid.y * nz)] == 0u)
                        touchesEmpty = true;
        if (touchesEmpty) {
            out[index] = sample_coarse_node(coarseDistances, brickGrid.w, coarseY, gx, gy, gz);
            return;
        }
        const float3 p = params.originVoxel.xyz + params.cell.xyz * float3(float(gx), float(gy), float(gz));
        out[index] = evaluate_sdf(p, nodeA, nodeB, nodeC, nodeD, leafTriangles, vertices, triangles,
                                  faceNormals, vertexNormals, edgeNormals, params);
    }

    struct SelectParams { float4 originBand; float4 cellInterior; uint4 brickDims; uint4 counts; };

    inline float box_distance_squared(float3 aLo, float3 aHi, float3 bLo, float3 bHi) {
        const float3 gap = max(float3(0), max(aLo - bHi, bLo - aHi));
        return length_squared(gap);
    }

    kernel void mesh_sdf_select_bricks(device const float4* nodeA [[buffer(0)]],
                                       device const float4* nodeB [[buffer(1)]],
                                       device const float4* nodeC [[buffer(2)]],
                                       device const float4* nodeD [[buffer(3)]],
                                       device const uint* leafTriangles [[buffer(4)]],
                                       device const float4* vertices [[buffer(5)]],
                                       device const uint4* triangles [[buffer(6)]],
                                       device const float4* faceNormals [[buffer(7)]],
                                       device const float4* vertexNormals [[buffer(8)]],
                                       device const float4* edgeNormals [[buffer(9)]],
                                       device const float* coarseDistances [[buffer(10)]],
                                       device uint* flags [[buffer(11)]],
                                       constant SelectParams& sp [[buffer(12)]],
                                       uint tid [[thread_position_in_grid]]) {
        if (tid >= sp.counts.w) return;
        const uint3 bd = sp.brickDims.xyz;
        const uint bx = tid % bd.x, by = (tid / bd.x) % bd.y, bz = tid / (bd.x * bd.y);
        const uint cy = sp.counts.y, cz = cy * sp.counts.z;
        const float dCenter = coarseDistances[(4u * bx + 2u) + cy * (4u * by + 2u) + cz * (4u * bz + 2u)];
        const float3 brickExtent = sp.cellInterior.xyz * 8.0f;
        const float cellDiag = length(sp.cellInterior.xyz);
        const float halfDiag = 0.5f * length(brickExtent);
        const float band = sp.originBand.w + cellDiag;
        const float interiorBand = sp.cellInterior.w + cellDiag;
        if (dCenter > band + halfDiag || dCenter < -(interiorBand + halfDiag)) {
            flags[tid] = 0u;
            return;
        }
        const float3 brickLo = sp.originBand.xyz + brickExtent * float3(float(bx), float(by), float(bz));
        const float3 brickHi = brickLo + brickExtent;
        const float band2 = band * band;
        uint stack[64];
        uint top = 0;
        stack[top++] = sp.brickDims.w;
        const uint nodes = sp.counts.x;
        for (uint guard = 0; top > 0 && guard < 4u * nodes + 4u; ++guard) {
            const uint n = stack[--top];
            const float4 lo = nodeA[n], hi = nodeB[n];
            if (box_distance_squared(lo.xyz, hi.xyz, brickLo, brickHi) > band2) continue;
            const int left = as_type<int>(lo.w), right = as_type<int>(hi.w);
            if (left < 0) {
                const uint packed = as_type<uint>(nodeD[n].w), start = packed & 0x0fffffffu, count = packed >> 28;
                for (uint k = 0; k < count; ++k) {
                    const uint4 tri = triangles[leafTriangles[start + k]];
                    const float3 a = vertices[tri.x].xyz, b = vertices[tri.y].xyz, c = vertices[tri.z].xyz;
                    const float3 tLo = min(a, min(b, c)), tHi = max(a, max(b, c));
                    if (box_distance_squared(tLo, tHi, brickLo, brickHi) <= band2) {
                        flags[tid] = 1u;
                        return;
                    }
                }
                continue;
            }
            if (top + 2u <= 64u) {
                stack[top++] = uint(right);
                stack[top++] = uint(left);
            }
        }
        flags[tid] = 0u;
    }
    """
}
