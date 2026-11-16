// calibrate: what this GPU charges for the pieces of a dependent row step, and how many SIMD groups
// it keeps resident, measured rather than assumed.
//
//   swift Tools/gpu-probe/calibrate.swift
//
// Every kernel runs one dependent chain a lane (a lane is a "world"). Each also counts how many SIMD
// groups are executing at once (an atomic incremented when a group starts and decremented when it
// ends; the maximum is kept), so residency is read off the hardware, not inferred from timing knees.
//
// - alu_dep / alu_indep: a dependent chain of FMAs, and 8 independent ones; at full load the latter
//   gives the clock (FMAs a second / (cores x 128 lanes)).
// - dev_chase: pointer chasing through device memory of a given size (L1-, cache- or DRAM-sized).
// - tg_chase: the same in threadgroup memory.
// - row: the serial solve's row step as steel_gs_solve's world-minor lane layout does it: eight
//   (value, dof) entries loaded, the velocity gathered from threadgroup memory (dof-major), the
//   impulse read, clamped and written back, the velocity scattered. `row_private` keeps the
//   velocity in a private array instead.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let cores = 10
let dofs = 47, rows = 48, entries = 8

let source = """
#include <metal_stdlib>
using namespace metal;
#define DOFS \(dofs)
#define ROWS \(rows)
#define K \(entries)

struct Counter { atomic_uint active; atomic_uint peak; };
inline void enter(device Counter* c) {
    if (simd_is_first()) {
        uint now = atomic_fetch_add_explicit(&c->active, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&c->peak, now, memory_order_relaxed);
    }
}
inline void leave(device Counter* c) {
    if (simd_is_first())
        atomic_fetch_sub_explicit(&c->active, 1u, memory_order_relaxed);
}

kernel void alu_dep(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], device Counter* c [[buffer(2)]],
                    uint t [[thread_position_in_grid]]) {
    enter(c);
    float x = float(t) * 1e-7f;
    for (uint i = 0; i < n; i++) {
#pragma unroll
        for (int j = 0; j < 16; j++) x = fma(x, 0.9999f, 1e-7f);
    }
    out[t] = x;
    leave(c);
}

kernel void alu_indep(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], device Counter* c [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
    enter(c);
    float x0 = t, x1 = t + 1, x2 = t + 2, x3 = t + 3, x4 = t + 4, x5 = t + 5, x6 = t + 6, x7 = t + 7;
    for (uint i = 0; i < n; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            x0 = fma(x0, 0.9999f, 1e-7f); x1 = fma(x1, 0.9999f, 1e-7f); x2 = fma(x2, 0.9999f, 1e-7f);
            x3 = fma(x3, 0.9999f, 1e-7f); x4 = fma(x4, 0.9999f, 1e-7f); x5 = fma(x5, 0.9999f, 1e-7f);
            x6 = fma(x6, 0.9999f, 1e-7f); x7 = fma(x7, 0.9999f, 1e-7f);
        }
    }
    out[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
    leave(c);
}

kernel void dev_chase(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]], device Counter* c [[buffer(3)]], constant uint& mask [[buffer(4)]],
                      uint t [[thread_position_in_grid]]) {
    enter(c);
    uint i = (t * 2654435761u) & mask;
    for (uint s = 0; s < n; s++) i = next[i];
    out[t] = i;
    leave(c);
}

kernel void tg_chase(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                     constant uint& n [[buffer(2)]], device Counter* c [[buffer(3)]],
                     threadgroup uint* table [[threadgroup(0)]], uint t [[thread_position_in_grid]],
                     uint local [[thread_position_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    enter(c);
    for (uint k = local; k < 2048; k += width) table[k] = next[k] & 2047u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = (t * 2654435761u) & 2047u;
    for (uint s = 0; s < n; s++) i = table[i];
    out[t] = i;
    leave(c);
}

// entry k of row r of world w: ((k * ROWS + r) * worlds + w); lambda: r * worlds + w.
kernel void row(device const float2* rowEntries [[buffer(0)]], device float* lambda [[buffer(1)]],
                constant uint& n [[buffer(2)]], device Counter* c [[buffer(3)]], constant uint& worlds [[buffer(4)]],
                device float* out [[buffer(5)]], threadgroup float* sv [[threadgroup(0)]],
                uint w [[thread_position_in_grid]], uint local [[thread_position_in_threadgroup]],
                uint width [[threads_per_threadgroup]]) {
    enter(c);
    threadgroup float* v = sv + local;  // dof d at v[d * width]
    for (int d = 0; d < DOFS; d++) v[d * width] = 0.01f * float(d);
    for (uint s = 0; s < n; s++) {
        uint r = s % ROWS;
        float2 e[K];
#pragma unroll
        for (int k = 0; k < K; k++) e[k] = rowEntries[(uint(k) * ROWS + r) * worlds + w];
        float dot = 0;
#pragma unroll
        for (int k = 0; k < K; k++) dot += e[k].x * v[as_type<uint>(e[k].y) * width];
        float old = lambda[r * worlds + w];
        float neu = max(old - (dot + 0.01f) * 0.5f, 0.0f);
        lambda[r * worlds + w] = neu;
        float dl = neu - old;
#pragma unroll
        for (int k = 0; k < K; k++) v[as_type<uint>(e[k].y) * width] += e[k].x * dl;
    }
    out[w] = v[0];
    leave(c);
}

kernel void row_private(device const float2* rowEntries [[buffer(0)]], device float* lambda [[buffer(1)]],
                        constant uint& n [[buffer(2)]], device Counter* c [[buffer(3)]], constant uint& worlds [[buffer(4)]],
                        device float* out [[buffer(5)]], uint w [[thread_position_in_grid]]) {
    enter(c);
    float v[DOFS];
    for (int d = 0; d < DOFS; d++) v[d] = 0.01f * float(d);
    for (uint s = 0; s < n; s++) {
        uint r = s % ROWS;
        float2 e[K];
#pragma unroll
        for (int k = 0; k < K; k++) e[k] = rowEntries[(uint(k) * ROWS + r) * worlds + w];
        float dot = 0;
#pragma unroll
        for (int k = 0; k < K; k++) dot += e[k].x * v[as_type<uint>(e[k].y)];
        float old = lambda[r * worlds + w];
        float neu = max(old - (dot + 0.01f) * 0.5f, 0.0f);
        lambda[r * worlds + w] = neu;
        float dl = neu - old;
#pragma unroll
        for (int k = 0; k < K; k++) v[as_type<uint>(e[k].y)] += e[k].x * dl;
    }
    out[w] = v[0];
    leave(c);
}
"""

let library = try device.makeLibrary(source: source, options: nil)
func pipeline(_ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
let queue = device.makeCommandQueue()!
let counter = device.makeBuffer(length: 8, options: .storageModeShared)!
func buffer<T>(_ values: [T]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 16), options: .storageModeShared)! }
}

/// Median GPU seconds of 5 runs (after 2 discarded) and the peak count of resident SIMD groups.
func time(_ p: MTLComputePipelineState, threads: Int, width: Int, tgBytes: Int = 0,
          bind: (MTLComputeCommandEncoder) -> Void) -> (Double, Int) {
    var samples: [Double] = []
    var peak = 0
    for run in 0..<7 {
        memset(counter.contents(), 0, 8)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        bind(enc)
        if tgBytes > 0 { enc.setThreadgroupMemoryLength(tgBytes, index: 0) }
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if run >= 2 { samples.append(cb.gpuEndTime - cb.gpuStartTime) }
        peak = max(peak, Int(counter.contents().load(fromByteOffset: 4, as: UInt32.self)))
    }
    samples.sort()
    return (samples[samples.count / 2], peak)
}

func fmt(_ x: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", x) }

let out = device.makeBuffer(length: 4 * 1 << 22, options: .storageModePrivate)!

// 1. Clock from peak FMA throughput at full load.
let indep = pipeline("alu_indep"), dep = pipeline("alu_dep")
var n: UInt32 = 4096
let fullLoad = 1 << 20
let (tIndep, _) = time(indep, threads: fullLoad, width: 256) { e in
    e.setBuffer(out, offset: 0, index: 0); e.setBytes(&n, length: 4, index: 1); e.setBuffer(counter, offset: 0, index: 2)
}
let fmaPerSecond = Double(fullLoad) * Double(n) * 16 / tIndep
let clock = fmaPerSecond / Double(cores * 128)
print("clock      \(fmt(fmaPerSecond / 1e12, 2)) TFMA/s at full load -> \(fmt(clock / 1e9, 2)) GHz (10 cores x 128 lanes)")

func cycles(_ seconds: Double) -> String { fmt(seconds * clock, 0) }

// 2. Dependent FMA latency: one chain a lane, few lanes (latency) and full load (throughput).
for threads in [32, 1 << 20] {
    let (t, peak) = time(dep, threads: threads, width: 32) { e in
        e.setBuffer(out, offset: 0, index: 0); e.setBytes(&n, length: 4, index: 1); e.setBuffer(counter, offset: 0, index: 2)
    }
    let perStep = t / Double(n * 16)
    print("alu_dep    \(threads) lanes: \(fmt(perStep * 1e9, 2)) ns a dependent FMA (\(cycles(perStep)) cycles at the full-load clock), peak \(peak) SIMD groups")
}

// 3. Device memory latency by footprint.
let chase = pipeline("dev_chase")
for (label, words) in [("16 KB", 4096), ("4 MB", 1 << 20), ("256 MB", 1 << 26)] {
    // A random cycle through `words` entries, so no hardware prefetch helps.
    var order = Array(0..<words)
    var rng = SystemRandomNumberGenerator()
    order.shuffle(using: &rng)
    var next = [UInt32](repeating: 0, count: words)
    for i in 0..<words { next[order[i]] = UInt32(order[(i + 1) % words]) }
    let table = buffer(next)
    var mask = UInt32(words - 1)
    var steps: UInt32 = 512
    for threads in [32, 32 * 1024] {
        let (t, peak) = time(chase, threads: threads, width: 32) { e in
            e.setBuffer(table, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
            e.setBytes(&steps, length: 4, index: 2); e.setBuffer(counter, offset: 0, index: 3)
            e.setBytes(&mask, length: 4, index: 4)
        }
        let perStep = t / Double(steps)
        print("dev_chase  \(label) \(threads) lanes: \(fmt(perStep * 1e9)) ns a dependent load (\(cycles(perStep)) cycles), peak \(peak) SIMD groups")
    }
}

// 4. Threadgroup memory latency.
do {
    let next = (0..<2048).map { UInt32(($0 * 997 + 1) % 2048) }
    let table = buffer(next)
    var steps: UInt32 = 4096
    let tg = pipeline("tg_chase")
    for threads in [32, 32 * 1024] {
        let (t, peak) = time(tg, threads: threads, width: 32, tgBytes: 8192) { e in
            e.setBuffer(table, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
            e.setBytes(&steps, length: 4, index: 2); e.setBuffer(counter, offset: 0, index: 3)
        }
        let perStep = t / Double(steps)
        print("tg_chase   \(threads) lanes: \(fmt(perStep * 1e9, 2)) ns a dependent load (\(cycles(perStep)) cycles), peak \(peak) SIMD groups")
    }

}

// 5. The row step, at the solve's sizes: 768 steps a world (48 rows x 8 iterations x 2 passes).
let rowP = pipeline("row"), rowPriv = pipeline("row_private")
print("row kernel: maxTotalThreadsPerThreadgroup \(rowP.maxTotalThreadsPerThreadgroup) (tg velocity), \(rowPriv.maxTotalThreadsPerThreadgroup) (private velocity)")
for worlds in [32, 256, 1024, 4096, 16384, 65536] {
    var values = [SIMD2<Float>](repeating: .zero, count: entries * rows * worlds)
    for i in 0..<values.count {
        let dof = UInt32((i * 7 + i / 13) % dofs)
        values[i] = SIMD2(Float(i % 5) * 0.01, Float(bitPattern: dof))
    }
    let rowsBuffer = buffer(values)
    let lambda = device.makeBuffer(length: 4 * rows * worlds, options: .storageModePrivate)!
    var w32 = UInt32(worlds)
    var steps: UInt32 = 768
    var line = "row        \(worlds) worlds:"
    for width in [32, 64, 128] {
        let (t, peak) = time(rowP, threads: worlds, width: width, tgBytes: width * dofs * 4) { e in
            e.setBuffer(rowsBuffer, offset: 0, index: 0); e.setBuffer(lambda, offset: 0, index: 1)
            e.setBytes(&steps, length: 4, index: 2); e.setBuffer(counter, offset: 0, index: 3)
            e.setBytes(&w32, length: 4, index: 4); e.setBuffer(out, offset: 0, index: 5)
        }
        // Time a step takes a resident lane: total time x resident lanes / (worlds x steps).
        let resident = min(worlds, peak * 32)
        let perStep = t * Double(resident) / (Double(worlds) * Double(steps))
        line += "  tg\(width): \(fmt(t * 1e3, 2)) ms, peak \(peak) SG, \(fmt(perStep * 1e9)) ns/step"
    }
    let (t, peak) = time(rowPriv, threads: worlds, width: 64) { e in
        e.setBuffer(rowsBuffer, offset: 0, index: 0); e.setBuffer(lambda, offset: 0, index: 1)
        e.setBytes(&steps, length: 4, index: 2); e.setBuffer(counter, offset: 0, index: 3)
        e.setBytes(&w32, length: 4, index: 4); e.setBuffer(out, offset: 0, index: 5)
    }
    let resident = min(worlds, peak * 32)
    line += "  private: \(fmt(t * 1e3, 2)) ms, peak \(peak) SG, \(fmt(t * Double(resident) / (Double(worlds) * Double(steps)) * 1e9)) ns/step"
    print(line)
}
