// rowprobe: the serial Gauss-Seidel row loop of one world, in several GPU layouts, at batch sizes.
//
//   swift Tools/gpu-probe/rowprobe.swift [rows] [dofs] [support] [iterations]
//
// A world has `dofs` velocities and `rows` rows. A row touches `support` of the dofs (spread
// over the world, as an ancestor chain is) or, in the dense layouts, a contiguous block of
// `width` dofs. Per iteration a row computes J.v, a clamped impulse step from it, and adds
// Y*delta to v: the work of a scalar contact row. Every layout does the same arithmetic on the
// same numbers; the probe checks the final velocities agree, and prints row visits a second.
import Foundation
import Metal

let arguments = CommandLine.arguments.dropFirst().compactMap { Int($0) }
let rows = arguments.count > 0 ? arguments[0] : 212
let dofs = arguments.count > 1 ? arguments[1] : 47
let support = arguments.count > 2 ? arguments[2] : 12
let iterations = arguments.count > 3 ? arguments[3] : 8
let width = min(35, dofs)  // the dense layout's block: the G1 articulation's dofs, or every dof

let source = """
#include <metal_stdlib>
using namespace metal;
#define R \(rows)
#define D \(dofs)
#define S \(support)
#define W \(width)
#define ITER \(iterations)

// Dense rows of one block of W dofs from offset base[row]; values in device memory. A SIMD group a
// world; lane d holds dof d of the block. This is the layout of steel_gs_solve today.
kernel void dense_simd(device const float* J [[buffer(0)]], device const float* Y [[buffer(1)]],
                       device const int* base [[buffer(2)]], device const float4* meta [[buffer(3)]],
                       device float* vOut [[buffer(4)]], constant uint& worlds [[buffer(5)]],
                       threadgroup float* sv [[threadgroup(0)]],
                       uint world [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                       uint lanes [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint w = group * lanes + world;
    if (w >= worlds) return;
    threadgroup float* v = sv + world * D;
    for (uint d = lane; d < D; d += 32) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float lambda[1];
    for (uint it = 0; it < ITER; it++) {
        for (uint r = 0; r < R; r++) {
            uint row = w * R + r;
            int b = base[row];
            float partial = 0;
            for (uint d = lane; d < W; d += 32) partial += J[row * W + d] * v[b + d];
            float jv = simd_sum(partial);
            float4 m = meta[row];  // rhs, inverse diagonal, lambda, 0
            float next = max(m.z - (jv + m.x) * m.y, 0.0f);
            float delta = next - m.z;
            for (uint d = lane; d < W; d += 32) v[b + d] += Y[row * W + d] * delta;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            (void)lambda;
        }
    }
    for (uint d = lane; d < D; d += 32) vOut[w * D + d] = v[d];
}

// The real kernel's shape: dense rows, and a row's scalars in separate arrays (type, block start
// and width, diagonal, rhs, mu, lambda) read one after another, lambda written back.
kernel void dense_simd_scattered(device const float* J [[buffer(0)]], device const float* Y [[buffer(1)]],
                                 device const int* base [[buffer(2)]], device const float4* meta [[buffer(3)]],
                                 device float* vOut [[buffer(4)]], constant uint& worlds [[buffer(5)]],
                                 device const int* rowType [[buffer(6)]], device const int2* block [[buffer(7)]],
                                 device const float* diag [[buffer(8)]], device const float* rhs [[buffer(9)]],
                                 device const float* mu [[buffer(10)]], device float* lambda [[buffer(11)]],
                                 threadgroup float* sv [[threadgroup(0)]],
                                 uint world [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                                 uint lanes [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint w = group * lanes + world;
    if (w >= worlds) return;
    threadgroup float* v = sv + world * D;
    for (uint d = lane; d < D; d += 32) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        for (uint r = 0; r < R; r++) {
            uint row = w * R + r;
            if (rowType[row] < 0) continue;
            int b = block[row].x, width = block[row].y;
            float partial = 0;
            for (int d = int(lane); d < width; d += 32) partial += J[row * W + d] * v[b + d];
            float jv = simd_sum(partial);
            float old = lambda[row];
            float next = max(old - (jv + rhs[row]) * diag[row], -mu[row]);
            float delta = next - old;
            if (lane == 0) lambda[row] = next;
            for (int d = int(lane); d < width; d += 32) v[b + d] += Y[row * W + d] * delta;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint d = lane; d < D; d += 32) vOut[w * D + d] = v[d];
}

// Factor coordinates: a row's response is the row itself (Z = J L^-T), so one float an entry.
kernel void factor_split16(device const uchar* index [[buffer(0)]], device const float* Z [[buffer(1)]],
                           device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                           constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                           uint simd [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                           uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 16;
    uint slot = lane / H, sub = lane % H;
    uint w = (group * simds + simd) * (32 / H) + slot;
    bool live = w < worlds;
    threadgroup float* v = sv + (simd * (32 / H) + slot) * D;
    if (live)
        for (uint d = sub; d < D; d += H) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        uint row = w * R;
        bool on = live && sub < S;
        uchar k = on ? index[row * S + sub] : 0;
        float z = on ? Z[row * S + sub] : 0;
        float4 m = live ? meta[row] : float4(0);
        for (uint r = 0; r < R; r++) {
            uint nextRow = w * R + min(r + 1, uint(R - 1));
            uchar k2 = on ? index[nextRow * S + sub] : 0;
            float z2 = on ? Z[nextRow * S + sub] : 0;
            float4 m2 = live ? meta[nextRow] : float4(0);
            float partial = on ? z * v[k] : 0.0f;
            for (uint o = H / 2; o > 0; o /= 2) partial += simd_shuffle_xor(partial, ushort(o));
            float next = max(m.z - (partial + m.x) * m.y, 0.0f);
            if (on) v[k] += 0.1f * z * (next - m.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            k = k2;
            z = z2;
            m = m2;
        }
    }
    if (live)
        for (uint d = sub; d < D; d += H) vOut[w * D + d] = v[d];
}

// Sparse rows: S (index, J, Y) entries each; values in device memory. A SIMD group a world.
kernel void sparse_simd(device const ushort* index [[buffer(0)]], device const float2* JY [[buffer(1)]],
                        device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                        constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                        uint world [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                        uint lanes [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint w = group * lanes + world;
    if (w >= worlds) return;
    threadgroup float* v = sv + world * D;
    for (uint d = lane; d < D; d += 32) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        for (uint r = 0; r < R; r++) {
            uint row = w * R + r;
            float2 jy = 0;
            ushort k = 0;
            if (lane < S) {
                k = index[row * S + lane];
                jy = JY[row * S + lane];
            }
            float jv = simd_sum(lane < S ? jy.x * v[k] : 0.0f);
            float4 m = meta[row];
            float next = max(m.z - (jv + m.x) * m.y, 0.0f);
            if (lane < S) v[k] += jy.y * (next - m.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint d = lane; d < D; d += 32) vOut[w * D + d] = v[d];
}

// Sparse rows with the next row's entries loaded while this one is solved.
kernel void sparse_simd_prefetch(device const ushort* index [[buffer(0)]], device const float2* JY [[buffer(1)]],
                                 device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                                 constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                                 uint world [[simdgroup_index_in_threadgroup]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lanes [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint w = group * lanes + world;
    if (w >= worlds) return;
    threadgroup float* v = sv + world * D;
    for (uint d = lane; d < D; d += 32) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        uint row = w * R;
        ushort k = lane < S ? index[row * S + lane] : 0;
        float2 jy = lane < S ? JY[row * S + lane] : float2(0);
        float4 m = meta[row];
        for (uint r = 0; r < R; r++) {
            uint nextRow = w * R + min(r + 1, uint(R - 1));
            ushort k2 = lane < S ? index[nextRow * S + lane] : 0;
            float2 jy2 = lane < S ? JY[nextRow * S + lane] : float2(0);
            float4 m2 = meta[nextRow];
            float jv = simd_sum(lane < S ? jy.x * v[k] : 0.0f);
            float next = max(m.z - (jv + m.x) * m.y, 0.0f);
            if (lane < S) v[k] += jy.y * (next - m.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            k = k2;
            jy = jy2;
            m = m2;
        }
    }
    for (uint d = lane; d < D; d += 32) vOut[w * D + d] = v[d];
}

// Sparse rows, 32 / H worlds a SIMD group (H lanes a world, H >= S), prefetched.
template <uint H>
inline void sparse_split(device const ushort* index, device const float2* JY, device const float4* meta,
                         device float* vOut, uint worlds, threadgroup float* sv, uint simd, uint group, uint simds,
                         uint lane) {
    uint slot = lane / H, sub = lane % H;
    uint w = (group * simds + simd) * (32 / H) + slot;
    bool live = w < worlds;
    threadgroup float* v = sv + (simd * (32 / H) + slot) * D;
    if (live)
        for (uint d = sub; d < D; d += H) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        uint row = w * R;
        bool on = live && sub < S;
        ushort k = on ? index[row * S + sub] : 0;
        float2 jy = on ? JY[row * S + sub] : float2(0);
        float4 m = live ? meta[row] : float4(0);
        for (uint r = 0; r < R; r++) {
            uint nextRow = w * R + min(r + 1, uint(R - 1));
            ushort k2 = on ? index[nextRow * S + sub] : 0;
            float2 jy2 = on ? JY[nextRow * S + sub] : float2(0);
            float4 m2 = live ? meta[nextRow] : float4(0);
            float partial = on ? jy.x * v[k] : 0.0f;
            for (uint o = H / 2; o > 0; o /= 2) partial += simd_shuffle_xor(partial, ushort(o));
            float next = max(m.z - (partial + m.x) * m.y, 0.0f);
            if (on) v[k] += jy.y * (next - m.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            k = k2;
            jy = jy2;
            m = m2;
        }
    }
    if (live)
        for (uint d = sub; d < D; d += H) vOut[w * D + d] = v[d];
}
kernel void sparse_split16(device const ushort* index [[buffer(0)]], device const float2* JY [[buffer(1)]],
                           device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                           constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                           uint simd [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                           uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    sparse_split<16>(index, JY, meta, vOut, worlds, sv, simd, group, simds, lane);
}
kernel void sparse_split8(device const ushort* index [[buffer(0)]], device const float2* JY [[buffer(1)]],
                          device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                          constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                          uint simd [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                          uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    sparse_split<8>(index, JY, meta, vOut, worlds, sv, simd, group, simds, lane);
}

// Compressed sparse rows (8-bit index, half J and Y), H lanes a world, prefetched.
kernel void half_split16(device const uchar* index [[buffer(0)]], device const half2* JY [[buffer(1)]],
                         device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                         constant uint& worlds [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                         uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 16;
    uint slot = lane / H, sub = lane % H;
    uint w = (group * simds + simd) * (32 / H) + slot;
    bool live = w < worlds;
    threadgroup float* v = sv + (simd * (32 / H) + slot) * D;
    if (live)
        for (uint d = sub; d < D; d += H) v[d] = vOut[w * D + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < ITER; it++) {
        uint row = w * R;
        bool on = live && sub < S;
        uchar k = on ? index[row * S + sub] : 0;
        float2 jy = on ? float2(JY[row * S + sub]) : float2(0);
        float4 m = live ? meta[row] : float4(0);
        for (uint r = 0; r < R; r++) {
            uint nextRow = w * R + min(r + 1, uint(R - 1));
            uchar k2 = on ? index[nextRow * S + sub] : 0;
            float2 jy2 = on ? float2(JY[nextRow * S + sub]) : float2(0);
            float4 m2 = live ? meta[nextRow] : float4(0);
            float partial = on ? jy.x * v[k] : 0.0f;
            for (uint o = H / 2; o > 0; o /= 2) partial += simd_shuffle_xor(partial, ushort(o));
            float next = max(m.z - (partial + m.x) * m.y, 0.0f);
            if (on) v[k] += jy.y * (next - m.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            k = k2;
            jy = jy2;
            m = m2;
        }
    }
    if (live)
        for (uint d = sub; d < D; d += H) vOut[w * D + d] = v[d];
}

// Compressed sparse rows held in threadgroup memory for every iteration: 16 lanes a world, two
// worlds a SIMD group, one SIMD group a threadgroup. Loads once, sweeps on chip.
kernel void half_onchip(device const uchar* index [[buffer(0)]], device const half2* JY [[buffer(1)]],
                        device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                        constant uint& worlds [[buffer(5)]], threadgroup uchar* raw [[threadgroup(0)]],
                        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 16;
    uint slot = lane / H, sub = lane % H;
    uint w = group * 2 + slot;
    bool live = w < worlds;
    // Per world: v[D] floats, meta R float4, JY R*S half2, index R*S bytes.
    constexpr uint bytes = (D * 4 + R * 16 + R * S * 4 + R * S + 15) / 16 * 16;
    threadgroup uchar* mine = raw + slot * bytes;
    threadgroup float* v = (threadgroup float*)mine;
    threadgroup float4* m = (threadgroup float4*)(mine + ((D * 4 + 15) / 16) * 16);
    threadgroup half2* jyAll = (threadgroup half2*)((threadgroup uchar*)m + R * 16);
    threadgroup uchar* idx = (threadgroup uchar*)jyAll + R * S * 4;
    if (live) {
        for (uint d = sub; d < D; d += H) v[d] = vOut[w * D + d];
        for (uint i = sub; i < R; i += H) m[i] = meta[w * R + i];
        for (uint i = sub; i < R * S; i += H) {
            jyAll[i] = JY[w * R * S + i];
            idx[i] = index[w * R * S + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool on = live && sub < S;
    for (uint it = 0; it < ITER; it++) {
        for (uint r = 0; r < R; r++) {
            uchar k = on ? idx[r * S + sub] : 0;
            float2 jy = on ? float2(jyAll[r * S + sub]) : float2(0);
            float partial = on ? jy.x * v[k] : 0.0f;
            for (uint o = H / 2; o > 0; o /= 2) partial += simd_shuffle_xor(partial, ushort(o));
            float4 mm = m[r];
            float next = max(mm.z - (partial + mm.x) * mm.y, 0.0f);
            if (on) v[k] += jy.y * (next - mm.z);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (live)
        for (uint d = sub; d < D; d += H) vOut[w * D + d] = v[d];
}

// Sparse rows, one world a lane, velocity in private storage.
kernel void sparse_lane(device const ushort* index [[buffer(0)]], device const float2* JY [[buffer(1)]],
                        device const float4* meta [[buffer(3)]], device float* vOut [[buffer(4)]],
                        constant uint& worlds [[buffer(5)]], uint w [[thread_position_in_grid]]) {
    if (w >= worlds) return;
    float v[D];
    for (uint d = 0; d < D; d++) v[d] = vOut[w * D + d];
    for (uint it = 0; it < ITER; it++) {
        for (uint r = 0; r < R; r++) {
            uint row = w * R + r;
            float jv = 0;
            for (uint e = 0; e < S; e++) jv += JY[row * S + e].x * v[index[row * S + e]];
            float4 m = meta[row];
            float delta = max(m.z - (jv + m.x) * m.y, 0.0f) - m.z;
            for (uint e = 0; e < S; e++) v[index[row * S + e]] += JY[row * S + e].y * delta;
        }
    }
    for (uint d = 0; d < D; d++) vOut[w * D + d] = v[d];
}
"""

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
let library = try device.makeLibrary(source: source, options: nil)
let queue = device.makeCommandQueue()!
func pipeline(_ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}

struct Batch {
    let worlds: Int
    let dense, sparse, compressed, scattered, factor: [MTLBuffer]
}
func makeBatch(worlds: Int) -> Batch {
    var generator = SystemRandomNumberGenerator()
    // The same rows for the sparse and dense layouts: a row's support is `support` dofs inside its
    // block, so the dense layout does the same arithmetic plus zeros.
    let rowCount = worlds * rows
    var blockBase = [Int32](repeating: 0, count: rowCount)
    var index = [UInt16](repeating: 0, count: rowCount * support)
    var jy = [SIMD2<Float>](repeating: .zero, count: rowCount * support)
    var dense = [Float](repeating: 0, count: rowCount * width), denseY = dense
    var meta = [SIMD4<Float>](repeating: .zero, count: rowCount)
    for row in 0..<rowCount {
        let base = Int.random(in: 0...(dofs - width), using: &generator)
        blockBase[row] = Int32(base)
        let picks = Array((0..<width).shuffled(using: &generator).prefix(support)).sorted()
        for (e, p) in picks.enumerated() {
            let j = Float.random(in: -1...1, using: &generator), y = Float.random(in: -0.1...0.1, using: &generator)
            index[row * support + e] = UInt16(base + p)
            jy[row * support + e] = SIMD2(j, y)
            dense[row * width + p] = j
            denseY[row * width + p] = y
        }
        meta[row] = SIMD4(Float.random(in: -1...1, using: &generator), 0.5, 0, 0)
    }
    func buffer<T>(_ values: [T]) -> MTLBuffer {
        values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 16), options: .storageModeShared)! }
    }
    let metaBuffer = buffer(meta)
    return Batch(
        worlds: worlds, dense: [buffer(dense), buffer(denseY), buffer(blockBase), metaBuffer],
        sparse: [buffer(index), buffer(jy), buffer([Int32(0)]), metaBuffer],
        compressed: [
            buffer(index.map { UInt8($0) }), buffer(jy.map { SIMD2<Float16>(Float16($0.x), Float16($0.y)) }),
            buffer([Int32(0)]), metaBuffer,
        ],
        scattered: [
            buffer(dense), buffer(denseY), buffer(blockBase), metaBuffer, buffer([Float](repeating: 0, count: 1)),
            buffer([Float](repeating: 0, count: 1)), buffer([Int32](repeating: 1, count: rowCount)),
            buffer(blockBase.map { SIMD2<Int32>($0, Int32(width)) }), buffer([Float](repeating: 0.5, count: rowCount)),
            buffer(meta.map { $0.x }), buffer([Float](repeating: 0, count: rowCount)),
            buffer([Float](repeating: 0, count: rowCount)),
        ],
        factor: [buffer(index.map { UInt8($0) }), buffer(jy.map { $0.x }), buffer([Int32(0)]), metaBuffer])
}

func run(_ name: String, batch: Batch, worldsPerGroup: Int, sharedPerWorld: Bool, lanesPerWorld: Int) -> (Double, [Float]) {
    let worlds = batch.worlds
    let v = device.makeBuffer(length: worlds * dofs * 4, options: .storageModeShared)!
    var count = UInt32(worlds)
    let state = pipeline(name)
    let threads = worldsPerGroup * lanesPerWorld
    let groups = (worlds + worldsPerGroup - 1) / worldsPerGroup
    var snapshot: [Float] = []
    let buffers =
        name == "dense_simd" ? batch.dense : name.hasPrefix("half") ? batch.compressed
        : name == "dense_simd_scattered" ? batch.scattered : name.hasPrefix("factor") ? batch.factor : batch.sparse
    // A sample is `repeats` sweeps back to back in one command buffer (the velocities are reset
    // before the first only, so a sample does the work of `repeats` runs); the median of 7 samples
    // after 2 discarded is reported. Small batches run more sweeps a sample to stay above ~20 ms.
    let repeats = max(1, 20_000_000 / max(worlds * rows * iterations, 1))
    var times: [Double] = []
    var first = true
    for sample in 0..<9 {
        let start = v.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(worlds * dofs) { start[i] = 0.1 }
        let commands = queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(state)
        for (i, b) in buffers.enumerated() where i != 4 && i != 5 { encoder.setBuffer(b, offset: 0, index: i) }
        encoder.setBuffer(v, offset: 0, index: 4)
        encoder.setBytes(&count, length: 4, index: 5)
        if name == "half_onchip" {
            let bytes = (dofs * 4 + rows * 16 + rows * support * 4 + rows * support + 15) / 16 * 16
            encoder.setThreadgroupMemoryLength(2 * bytes + 64, index: 0)
        } else if sharedPerWorld {
            encoder.setThreadgroupMemoryLength(((worldsPerGroup * dofs * 4) + 15) / 16 * 16, index: 0)
        }
        for _ in 0..<(first ? 1 : repeats) {
            encoder.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { fatalError("\(name): \(error)") }
        if first {
            first = false
            snapshot = Array(
                UnsafeBufferPointer(start: v.contents().assumingMemoryBound(to: Float.self), count: min(worlds * dofs, 64)))
        } else if sample >= 2 {
            times.append((commands.gpuEndTime - commands.gpuStartTime) / Double(repeats))
        }
    }
    let best = times.sorted()[times.count / 2]
    return (best, snapshot)
}

print("\(device.name): rows \(rows), dofs \(dofs), support \(support) of a \(width)-dof block, \(iterations) iterations")
print("row visits a second (millions), and a world's sweep time")
let layouts: [(String, Int, Bool, Int)] = [
    ("dense_simd", 4, true, 32), ("dense_simd_scattered", 4, true, 32), ("factor_split16", 8, true, 16), ("sparse_simd", 4, true, 32), ("sparse_simd_prefetch", 4, true, 32),
    ("sparse_split16", 8, true, 16), ("sparse_split8", 16, true, 8), ("sparse_lane", 64, false, 1),
    ("half_split16", 8, true, 16), ("half_onchip", 2, true, 16),
]
for worlds in [1024, 4096, 16384] where worlds * rows * max(support, 8) < 300_000_000 {
    let batch = makeBatch(worlds: worlds)
    var reference: [Float]?
    var line = String(format: "%6d worlds", worlds)
    for (name, perGroup, shared, lanes) in layouts {
        if name == "sparse_split8" && support > 8 { continue }
        if (name.hasSuffix("split16") || name == "half_onchip") && support > 16 { continue }
        let (seconds, values) = run(name, batch: batch, worldsPerGroup: perGroup, sharedPerWorld: shared, lanesPerWorld: lanes)
        let visits = Double(worlds * rows * iterations) / seconds / 1e6
        var agree: String
        if name == "dense_simd_scattered" || name.hasPrefix("factor") {
            agree = ""
        } else if let reference {
            let error = zip(reference, values).map { abs($0 - $1) }.max() ?? 0
            agree = error < (name.hasPrefix("half") ? 5e-2 : 1e-3) ? "" : String(format: " (off by %.1e)", error)
        } else {
            reference = values
            agree = ""
        }
        line += String(format: "  %@ %7.0f%@", name, visits, agree)
    }
    print(line)
}
