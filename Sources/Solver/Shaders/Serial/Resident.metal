// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Per-world state operations of the resident loop (SteelResidentSolver):
// masked history reset, world-to-world copies (branching, snapshots) and
// validated state writes. Only the resident loop uses this file; it never
// takes part in a solve.
//
// A segment is one per-world region of a solver buffer, in 32-bit words:
// world w owns words [base + w * stride, base + w * stride + width).
#include <metal_stdlib>
using namespace metal;

struct ResidentSegment {
    device uint* target;
    device uint* source;
    const device uint* offsets; // null when uniform; otherwise CSR offsets[0..worlds] scaled by offsetScale
    uint targetBase, targetStride, sourceBase, sourceStride;
    uint width, kind, record, field, aux, pad;
    uint offsetScale, reserved;
};

// Plain words: copied, or cleared to zero.
constant uint SEGMENT_RAW = 0;
// Friction anchors: records of `record` words whose word `field` is the step
// that last saw the anchor. Clearing stamps it with the current step (a fresh
// anchor at the start of a run reads as seen at step 0 when the first step is
// 1); copying across steps shifts it by the step difference.
constant uint SEGMENT_ANCHOR = 1;
// One word (`field`) of each `record`-word record; the rest is per-world
// topology that must not be copied (closure broken flags).
constant uint SEGMENT_FIELD = 2;
// Clearing re-arms closures: word `field` := word `aux` of each record.
constant uint SEGMENT_REARM = 3;
// Clearing copies the source (a per-world reset template) over the target.
constant uint SEGMENT_TEMPLATE = 4;

struct ClearHeader {
    uint worlds, segments, stamp, pad;
};

// Clear the history of every world whose mask entry is nonzero (and restore
// its template segments). Grid: (world, segment).
kernel void resident_clear_worlds(constant ClearHeader& h [[buffer(0)]],
                                  constant ResidentSegment* segments [[buffer(1)]],
                                  const device uint* mask [[buffer(2)]],
                                  uint2 id [[thread_position_in_grid]]) {
    uint world = id.x, s = id.y;
    if (world >= h.worlds || s >= h.segments || mask[world] == 0)
        return;
    ResidentSegment g = segments[s];
    uint targetOffset = world * g.targetStride;
    uint sourceOffset = world * g.sourceStride;
    uint width = g.width;
    if (g.offsets != nullptr) {
        uint w0 = g.offsets[world] * g.offsetScale;
        uint w1 = g.offsets[world + 1] * g.offsetScale;
        targetOffset = w0;
        sourceOffset = w0;
        width = w1 - w0;
    }
    device uint* target = g.target + g.targetBase + targetOffset;
    const device uint* source = g.source + g.sourceBase + sourceOffset;
    uint targetStep = (g.pad & 0x80000000u) != 0u ? (g.pad & 0x0fffffffu) : 0u;
    for (uint i = 0; i < width; ++i) {
        uint word = g.record > 0 ? i % g.record : i;
        uint idx = targetStep > 0 ? (i / g.record) * targetStep + word : i;
        switch (g.kind) {
        case SEGMENT_ANCHOR:
            target[idx] = word == g.field ? h.stamp : 0u;
            break;
        case SEGMENT_FIELD:
            if (word == g.field)
                target[idx] = 0u;
            break;
        case SEGMENT_REARM:
            if (word == g.field)
                target[idx] = target[idx - g.field + g.aux];
            break;
        case SEGMENT_TEMPLATE:
            target[idx] = source[idx];
            break;
        default:
            target[idx] = 0u;
            break;
        }
    }
}

// Runs after resident_clear_worlds: a consumed mask entry is zeroed, so a
// mask written later (on the GPU) applies at the next reset point.
kernel void resident_consume_mask(constant ClearHeader& h [[buffer(0)]],
                                  device uint* mask [[buffer(2)]],
                                  uint world [[thread_position_in_grid]]) {
    if (world < h.worlds)
        mask[world] = 0;
}

struct CopyHeader {
    uint rows, segments;
    int delta;    // target step minus source step (anchor stamps)
    uint guarded; // nonzero: skip everything if *abort != 0
};

// Row r copies world sourceWorld[r] of each segment's source into world
// targetWorld[r] of its target. Grid: (row, segment).
kernel void resident_copy_worlds(constant CopyHeader& h [[buffer(0)]],
                                 constant ResidentSegment* segments [[buffer(1)]],
                                 const device uint* sourceWorld [[buffer(2)]],
                                 const device uint* targetWorld [[buffer(3)]],
                                 const device uint* abort [[buffer(4)]],
                                 uint2 id [[thread_position_in_grid]]) {
    uint row = id.x, s = id.y;
    if (row >= h.rows || s >= h.segments)
        return;
    if (h.guarded != 0 && abort[0] != 0)
        return;
    ResidentSegment g = segments[s];
    uint tw = targetWorld[row];
    uint sw = sourceWorld[row];
    uint targetOffset = tw * g.targetStride;
    uint sourceOffset = sw * g.sourceStride;
    uint width = g.width;
    if (g.offsets != nullptr) {
        if ((g.pad & 0x20000000u) != 0u) {
            uint t0 = g.offsets[tw] * g.offsetScale;
            uint t1 = g.offsets[tw + 1] * g.offsetScale;
            targetOffset = t0;
            width = t1 - t0;
        }
        if ((g.pad & 0x10000000u) != 0u) {
            uint s0 = g.offsets[sw] * g.offsetScale;
            uint s1 = g.offsets[sw + 1] * g.offsetScale;
            sourceOffset = s0;
            width = min(width, s1 - s0);
        }
    }
    device uint* target = g.target + g.targetBase + targetOffset;
    const device uint* source = g.source + g.sourceBase + sourceOffset;
    uint targetStep = (g.pad & 0x80000000u) != 0u ? (g.pad & 0x0fffffffu) : 0u;
    uint sourceStep = (g.pad & 0x40000000u) != 0u ? (g.pad & 0x0fffffffu) : 0u;
    for (uint i = 0; i < width; ++i) {
        uint word = g.record > 0 ? i % g.record : i;
        uint tIdx = targetStep > 0 ? (i / g.record) * targetStep + word : i;
        uint sIdx = sourceStep > 0 ? (i / g.record) * sourceStep + word : i;
        uint value = source[sIdx];
        switch (g.kind) {
        case SEGMENT_ANCHOR:
            target[tIdx] = word == g.field ? value + uint(h.delta) : value;
            break;
        case SEGMENT_FIELD:
            if (word == g.field)
                target[tIdx] = value;
            break;
        default:
            target[tIdx] = value;
            break;
        }
    }
}

// Bit test rather than isfinite: the library may be compiled with fast math.
inline bool resident_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

struct ValidateHeader {
    uint rows, coords, dofs, quaternions; // quaternions: entries in quaternionStart
    uint hasVelocity, pad0, pad1, pad2;
};

// Check rows of a state write before anything is written: finite q and qd,
// unit quaternions (squared-norm tolerance 1e-3, as SteelState.validateInput).
// error[0]: bit 0 non-finite, bit 1 quaternion; error[1]: first bad row.
kernel void resident_validate_rows(constant ValidateHeader& h [[buffer(0)]],
                                   const device float* q [[buffer(1)]],
                                   const device float* qd [[buffer(2)]],
                                   const device uint* quaternionStart [[buffer(3)]],
                                   device atomic_uint* error [[buffer(4)]],
                                   uint row [[thread_position_in_grid]]) {
    if (row >= h.rows)
        return;
    uint bits = 0;
    for (uint i = 0; i < h.coords; ++i)
        if (!resident_finite(q[row * h.coords + i]))
            bits |= 1u;
    if (h.hasVelocity != 0)
        for (uint i = 0; i < h.dofs; ++i)
            if (!resident_finite(qd[row * h.dofs + i]))
                bits |= 1u;
    for (uint k = 0; k < h.quaternions && bits == 0; ++k) {
        const device float* x = q + row * h.coords + quaternionStart[k];
        float squared = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        if (fabs(squared - 1.0f) > 1e-3f)
            bits |= 2u;
    }
    if (bits != 0) {
        atomic_fetch_or_explicit(error, bits, memory_order_relaxed);
        atomic_fetch_min_explicit(error + 1, row, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Per-world contact failure isolation (external producer).
//
// Between the producer's query and the solver's contact preparation, a world
// whose contacts are incomplete (flagged by the producer, or more accepted
// pairs than the solver's per-world pair capacity) has its pairs dropped for
// that substep and is reported as failed; the other worlds are untouched.
// Acceptance mirrors the preparation exactly (contact_world_scatter /
// prep_accepts), so a surviving world never exceeds the capacity there.
// Pairs the preparation would reject as malformed are left for it to report.
// ---------------------------------------------------------------------------

struct ContactGuardParams {
    uint worlds, capacity, sourceCapacity, shapes, bodiesPerWorld, producerFailures, pad0, pad1;
};

// Diagnostic bits per world (diagnostics[w * 2]); word 1 is the peak demand.
constant uint CONTACT_PRODUCER_FAILURE = 1;
constant uint CONTACT_PAIR_CAPACITY = 2;

kernel void resident_contact_count(constant ContactGuardParams& p [[buffer(0)]],
                                   const device uint* header [[buffer(1)]],
                                   const device uint* contactCounts [[buffer(2)]],
                                   const device int* worlds [[buffer(3)]],
                                   const device int2* shapes [[buffer(4)]],
                                   const device int* bodyMap [[buffer(5)]],
                                   const device uint* responds [[buffer(6)]],
                                   device atomic_uint* counts [[buffer(7)]],
                                   uint source [[thread_position_in_grid]]) {
    if (source >= min(header[0], p.sourceCapacity) || contactCounts[source] == 0 || contactCounts[source] > 8)
        return;
    int w = worlds[source];
    if (w < 0 || uint(w) >= p.worlds)
        return;
    int2 key = shapes[source];
    if ((key.x >= 0 && uint(key.x) >= p.shapes) || (key.y >= 0 && uint(key.y) >= p.shapes))
        return;
    int a = key.x >= 0 ? bodyMap[key.x] : -1, b = key.y >= 0 ? bodyMap[key.y] : -1;
    if (a == (-2147483647 - 1) || b == (-2147483647 - 1) || (a < 0 && b < 0))
        return;
    if (!((a >= 0 && responds[uint(w) * p.bodiesPerWorld + uint(a)])
          || (b >= 0 && responds[uint(w) * p.bodiesPerWorld + uint(b)])))
        return;
    atomic_fetch_add_explicit(counts + w, 1u, memory_order_relaxed);
}

// One thread per world: decide this substep's failures, record them for the
// run and zero the counters for the next substep.
kernel void resident_contact_flag(constant ContactGuardParams& p [[buffer(0)]],
                                  device uint* counts [[buffer(1)]],
                                  const device uint* producerFailures [[buffer(2)]],
                                  device uint* stepFailed [[buffer(3)]],
                                  device uint* diagnostics [[buffer(4)]],
                                  uint w [[thread_position_in_grid]]) {
    if (w >= p.worlds)
        return;
    uint demand = counts[w];
    uint bits = (p.producerFailures != 0 && producerFailures[w] != 0 ? CONTACT_PRODUCER_FAILURE : 0u)
                | (demand > p.capacity ? CONTACT_PAIR_CAPACITY : 0u);
    stepFailed[w] = bits;
    diagnostics[w * 2] |= bits;
    diagnostics[w * 2 + 1] = max(diagnostics[w * 2 + 1], demand);
    counts[w] = 0;
}

kernel void resident_contact_isolate(constant ContactGuardParams& p [[buffer(0)]],
                                     const device uint* header [[buffer(1)]],
                                     device uint* contactCounts [[buffer(2)]],
                                     const device int* worlds [[buffer(3)]],
                                     const device uint* stepFailed [[buffer(4)]],
                                     uint source [[thread_position_in_grid]]) {
    if (source >= min(header[0], p.sourceCapacity))
        return;
    int w = worlds[source];
    if (w >= 0 && uint(w) < p.worlds && stepFailed[w] != 0)
        contactCounts[source] = 0;
}
