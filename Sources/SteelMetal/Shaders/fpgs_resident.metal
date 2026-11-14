// Per-world state operations of the resident loop (FPGSResidentSolver):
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
    uint targetBase, targetStride, sourceBase, sourceStride;
    uint width, kind, record, field, aux, pad;
};

// Plain words: copied, or cleared to zero.
constant uint SEGMENT_RAW = 0;
// Friction anchors: records of `record` words whose word `field` is the step
// that last saw the anchor. Clearing stamps it with the current step (a fresh
// anchor at the start of a run reads as seen at step 0 when the first step is
// 1); copying across steps shifts it by the step difference.
constant uint SEGMENT_ANCHOR = 1;
// Colored-schedule identity colors: -1 is empty, else (step << 8 | color).
constant uint SEGMENT_COLOR = 2;
// One word (`field`) of each `record`-word record; the rest is per-world
// topology that must not be copied (closure broken flags).
constant uint SEGMENT_FIELD = 3;
// Clearing re-arms closures: word `field` := word `aux` of each record.
constant uint SEGMENT_REARM = 4;
// Clearing copies the source (a per-world reset template) over the target.
constant uint SEGMENT_TEMPLATE = 5;

struct ClearHeader { uint worlds, segments, stamp, pad; };

// Clear the history of every world whose mask entry is nonzero (and restore
// its template segments). Grid: (world, segment).
kernel void resident_clear_worlds(constant ClearHeader& h [[buffer(0)]],
    constant ResidentSegment* segments [[buffer(1)]],
    const device uint* mask [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]) {
    uint world = id.x, s = id.y;
    if (world >= h.worlds || s >= h.segments || mask[world] == 0) return;
    ResidentSegment g = segments[s];
    device uint* target = g.target + g.targetBase + world * g.targetStride;
    const device uint* source = g.source + g.sourceBase + world * g.sourceStride;
    for (uint i = 0; i < g.width; ++i) {
        uint word = g.record > 0 ? i % g.record : i;
        switch (g.kind) {
        case SEGMENT_ANCHOR: target[i] = word == g.field ? h.stamp : 0u; break;
        case SEGMENT_COLOR: target[i] = 0xFFFFFFFFu; break;
        case SEGMENT_FIELD: if (word == g.field) target[i] = 0u; break;
        case SEGMENT_REARM: if (word == g.field) target[i] = target[i - g.field + g.aux]; break;
        case SEGMENT_TEMPLATE: target[i] = source[i]; break;
        default: target[i] = 0u; break;
        }
    }
}

// Runs after resident_clear_worlds: a consumed mask entry is zeroed, so a
// mask written later (on the GPU) applies at the next reset point.
kernel void resident_consume_mask(constant ClearHeader& h [[buffer(0)]],
    device uint* mask [[buffer(2)]], uint world [[thread_position_in_grid]]) {
    if (world < h.worlds) mask[world] = 0;
}

struct CopyHeader {
    uint rows, segments;
    int delta;     // target step minus source step (anchor and color stamps)
    uint guarded;  // nonzero: skip everything if *abort != 0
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
    if (row >= h.rows || s >= h.segments) return;
    if (h.guarded != 0 && abort[0] != 0) return;
    ResidentSegment g = segments[s];
    device uint* target = g.target + g.targetBase + targetWorld[row] * g.targetStride;
    const device uint* source = g.source + g.sourceBase + sourceWorld[row] * g.sourceStride;
    for (uint i = 0; i < g.width; ++i) {
        uint word = g.record > 0 ? i % g.record : i;
        uint value = source[i];
        switch (g.kind) {
        case SEGMENT_ANCHOR:
            target[i] = word == g.field ? value + uint(h.delta) : value;
            break;
        case SEGMENT_COLOR:
            if (int(value) >= 0) {
                uint stamp = ((value >> 8) + uint(h.delta)) & 0xFFFFFFu;
                value = (stamp << 8) | (value & 0xFFu);
            }
            target[i] = value;
            break;
        case SEGMENT_FIELD:
            if (word == g.field) target[i] = value;
            break;
        default: target[i] = value; break;
        }
    }
}

// Bit test rather than isfinite: the library may be compiled with fast math.
inline bool resident_finite(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }

struct ValidateHeader {
    uint rows, coords, dofs, quaternions;  // quaternions: entries in quaternionStart
    uint hasVelocity, pad0, pad1, pad2;
};

// Check rows of a state write before anything is written: finite q and qd,
// unit quaternions (squared-norm tolerance 1e-3, as FPGSState.validateInput).
// error[0]: bit 0 non-finite, bit 1 quaternion; error[1]: first bad row.
kernel void resident_validate_rows(constant ValidateHeader& h [[buffer(0)]],
    const device float* q [[buffer(1)]], const device float* qd [[buffer(2)]],
    const device uint* quaternionStart [[buffer(3)]],
    device atomic_uint* error [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row >= h.rows) return;
    uint bits = 0;
    for (uint i = 0; i < h.coords; ++i) if (!resident_finite(q[row * h.coords + i])) bits |= 1u;
    if (h.hasVelocity != 0)
        for (uint i = 0; i < h.dofs; ++i) if (!resident_finite(qd[row * h.dofs + i])) bits |= 1u;
    for (uint k = 0; k < h.quaternions && bits == 0; ++k) {
        const device float* x = q + row * h.coords + quaternionStart[k];
        float squared = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        if (fabs(squared - 1.0f) > 1e-3f) bits |= 2u;
    }
    if (bits != 0) {
        atomic_fetch_or_explicit(error, bits, memory_order_relaxed);
        atomic_fetch_min_explicit(error + 1, row, memory_order_relaxed);
    }
}
