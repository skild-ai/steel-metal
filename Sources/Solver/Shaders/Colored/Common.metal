// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef CONTACT_REDUCTION
#define CONTACT_REDUCTION 2
#endif


// Shared by every kernel of the colored step: the per-substep parameters, quaternion helpers and
// the body table.
//
// A scene is packed into two static tables, `scene_f` (float4 records) and `scene_u` (words), and
// the dynamic buffers the kernels pass along: poses, twists, pairs, contacts, rows, the warm-start
// tables and the articulation state. The packer supplies every size and table offset as a
// preprocessor constant (NS shapes, NB bodies, SF_BODY the body table's offset, and so on), so one
// source serves every scene.
#include <metal_stdlib>
using namespace metal;

constant uint geometry_mesh_sdf = 11u;  // ColoredSceneInput.Geometry.meshSDF

// Independent worlds occupy aligned buffer planes. Strides are bytes, indexed by
// the kernel's buffer binding. Immutable scene tables use zero stride. Each
// dispatch's z dimension is the world; the existing x/y indices remain local.
template <typename T>
inline device T* batch_plane(device T* base, ulong byte_stride, uint world) {
    return reinterpret_cast<device T*>(reinterpret_cast<device uchar*>(base) + byte_stride * ulong(world));
}
template <typename T>
inline const device T* batch_const_plane(const device T* base, ulong byte_stride, uint world) {
    return reinterpret_cast<const device T*>(reinterpret_cast<const device uchar*>(base) + byte_stride * ulong(world));
}

#if FAMILY_STATUS
enum : uint { family_dofs = FAMILY_STATUS + MAXC, family_loops = family_dofs + ND,
              family_mimics = family_loops + NLOOP, family_pins = family_mimics + NMIMIC,
              family_drive = 4u, family_friction = 8u };

// Lost entries in an upstream contact or reduction buffer have no world identity.
inline void flag_global_contact_loss(device atomic_uint* counters) {
    for (uint w = 0; w <= FAMILY_WORLDS; ++w)
        atomic_fetch_or_explicit(counters + FAMILY_FLAGS + w, 8u, memory_order_relaxed);
}
#endif

// One block per substep. The host writes it; kernels only read it.
struct StepParams {
    float dt;
    uint substep;
    uint parity;
    uint iterations;
    float phase;
    float frame_dt;
    float beta;
    float max_depenetration;
    float4 gravity;
    uint substeps; // substeps in the frame
    float warm_scale;
    uint path_frames;
    uint driven;
    uint integral_count;
    float regularization;
    float detection_slack; // negative: always detect; zero: once per frame; positive: adaptive slack
    uint narrow_groups;    // threadgroups the narrow phase is dispatched with
    float4 pick_local;     // grab point in the body's centre-of-mass frame, w = body index
    float4 pick_target;    // world target, w = 1 while dragging
    uint color_step;       // absolute substep within this episode
    float relaxation, restitution_speed, speculative_scale, contact_gap, _pad0;
    uint active_velocity_drives;
    uint free_speed_limits;
    float convergence_epsilon;
};

static inline float3 world_gravity(constant StepParams& params, const device float4* poses,
                                   const device float4* scene, int body) {
#if HAS_LOCAL_GRAVITY
    if (params.gravity.w < 0) { return body >= 0 ? scene[SF_LOCAL_GRAVITY + uint(body)].xyz : params.gravity.xyz; }
#endif
    return params.gravity.w > 0 ? poses[P_WORLD_GRAVITY].xyz : params.gravity.xyz;
}

static inline uint load(device atomic_uint* word) {
    return atomic_load_explicit(word, memory_order_relaxed);
}
static inline void store(device atomic_uint* word, uint value) {
    atomic_store_explicit(word, value, memory_order_relaxed);
}
static inline uint fetch_add(device atomic_uint* word, uint value) {
    return atomic_fetch_add_explicit(word, value, memory_order_relaxed);
}

static inline float3 rotate(float4 q, float3 v) {
    const float3 u = q.xyz;
    const float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}
static inline float4 conjugate(float4 q) {
    return float4(-q.xyz, q.w);
}
static inline float3 rotate_inverse(float4 q, float3 v) {
    return rotate(conjugate(q), v);
}
static inline float4 multiply(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
static inline float4 axis_angle(float3 axis, float angle) {
    return float4(axis * sin(0.5f * angle), cos(0.5f * angle));
}
static inline float3x3 rotation_matrix(float4 q) {
    return float3x3(rotate(q, float3(1, 0, 0)), rotate(q, float3(0, 1, 0)), rotate(q, float3(0, 0, 1)));
}
static inline uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Two generations of per-body-pair directories. A nonzero entry is the first
// contact record + 1. One owner prepares all contacts in a body pair. Records in
// that range are contiguous, including contacts that were frozen or denied rows.
constant uint AK = 10u * WH;
constant uint AV = AK + 2u * AH;
inline uint patch_record(uint generation, uint row) { return AV + (generation * AVCOUNT + row) * AVN; }
enum : uint { patch_valid = 1u, patch_used = 2u, patch_present = 4u, patch_flags = 7u, patch_row_shift = 3u, patch_multi = 1u << 31 };
inline uint patch_owner(float4 metadata) { return as_type<uint>(metadata.x) & ~patch_multi; }
// A substep hashes its contacts and its pairs into as many slots as its contacts need, not as many
// as the scene has room for, and clears only those: a generation's slot count is stored with it.
constant uint HISTORY_IDENTITIES = AV + 2u * AVCOUNT * AVN;
constant uint HISTORY_SLOTS = HISTORY_IDENTITIES + 6u * (MAXC + MAXDENSE);
inline uint history_slots_for(uint contacts) {
    uint slots = 64u;
    while (slots < 2u * contacts) slots *= 2u;
    return slots;
}
inline uint history_slots(device atomic_uint* warm, uint generation, uint capacity) {
    // A generation nothing has written yet has no slots; one empty slot reads the same.
    return clamp(atomic_load_explicit(warm + HISTORY_SLOTS + generation, memory_order_relaxed), 1u, capacity);
}
// One generation of the contacts' impulses, as a table of its own (its generation 0).
inline ContactHistoryTable contact_history(device atomic_uint* warm, uint generation) {
    const uint rows = MAXC + MAXDENSE;
    return ContactHistoryTable{warm + generation * WH, warm + HISTORY_IDENTITIES + 3u * generation * rows,
                               history_slots(warm, generation, WH), rows};
}

// The body table: eight float4 per body.
//   0: inverse mass, kind (1 free, 2 articulation link, 3 immovable link), articulation, link
//   1: centre of mass in the body frame, mass
//   2-4: inertia rows, with w = bounding radius, angular damping, linear speed cap
//   5-7: inverse inertia rows, with w = angular speed cap, depenetration cap, flags (bit 0 kinematic)
// Per-body scratch (twists and link impulses in the solve, color masks and counters in the
// coloring, the links contacts reach in prepare) lives in threadgroup memory while the scene fits
// Metal's limit there, and in device memory when the packer sets BIG.
#if BIG
#define BODY_SCRATCH device
#else
#define BODY_SCRATCH threadgroup
#endif
// What a solve keeps for its whole length, apart from the per-body scratch: in device memory when
// the host sequences the solve over several dispatches (WIDE, Solve.metal).
#if WIDE
#define SOLVE_SCRATCH device
#else
#define SOLVE_SCRATCH threadgroup
#endif

// One step of a solve the host sequences (Solve.metal), on scenes too large for one threadgroup.
// The parts and loops a step names (part_*, wide_*, prepare_*, refresh_*, reduce_*), the bits of a
// sweep's word (sweep_*, phase_*) and the threadgroup sizes (*_threads) are compiled in as
// constants from ColoredStepCode in ColoredStage.swift, which describes them.
struct SolveStep {
    uint previous;   // the sweep to finish; 0 at the start of the solve
    uint next;       // the sweep to start, or whose color is solved; 0 at the end of the solve
    uint dispatched; // the exact colors of a sweep whose rows the host dispatches
    uint color;      // solve_wide: the color, or one of the wide_* loops; solve: one of the part_*
    uint groups;     // solve_wide: the threadgroups dispatched
};
// One step of a prepare, a detection's grouping or a refresh the host sequences.
struct PrepareStep {
    uint part;   // one of the prepare_*, reduce_* or refresh_* parts, or a reduction pass
    uint groups; // the threadgroups dispatched
};
// A closure between two independently solved bodies (pin, hinge or weld) is a row of PINR records in the solver's `pins`
// buffer, built each substep by Prepare.metal (build_closure) and solved by Solve.metal:
//   0, 1     each body's arm, from its centre of mass to the held point, in the world; in 1.w
//            the row's directions (3 for a pin, 5 for a hinge, 6 for a weld)
//   2, 3     the bias that closes the linear and the angular error; 3.w is nonzero when the
//            angular rows resist relative rotation, which they do in the velocity pass as well
//   4..12    the inverse of the row's 6 x 6 response, row by row
//   13, 14   each direction's softness
//   15..26   what body a's twist takes from a unit impulse along each direction (linear, angular)
//   27..38   the same for body b
//   39, 40   the accumulated impulse, linear and angular
//   41       x: nonzero once the closure has broken
// Its static part is four records in scene_f at SF_PIN: (body a, body b, flags, breaking load),
// each anchor from its body's centre of mass, and a weld's rest rotation, or for a pin the inertia
// and the damping of its bodies' relative rotation.
enum ClosureRecord : uint {
    pin_bias = 2,
    pin_inverse = 4,
    pin_soft = 13,
    pin_answer_a = 15,
    pin_answer_b = 27,
    pin_impulse = 39,
    pin_state = 41,
};
enum ClosureFlag : uint { pin_weld = 1, pin_breaks_by_force = 2, pin_resists_rotation = 4, pin_hinge = 8, pin_disabled = 16 };

#if PIN_HINGES
// Columns 0 and 1 oppose angular motion across the hinge; column 2 is free.
static inline float3x3 pin_hinge_basis(float3 axis, float4 rotation) {
    const float3 helper = fabs(axis.z) > 0.9f ? float3(1, 0, 0) : float3(0, 0, 1);
    const float3 t1 = normalize(cross(axis, helper));
    return float3x3(rotate(rotation, t1), rotate(rotation, cross(axis, t1)), rotate(rotation, axis));
}
#endif

static inline uint sweep_mode(uint sweep) {
    return (sweep & sweep_rows) != 0u ? 1u : 0u;
}
static inline uint sweep_phase(uint sweep) {
    return (sweep >> sweep_phase_shift) & 3u;
}

// A row's record in `rows` (Prepare.metal, build_row) holds what every sweep reads. How a body's
// twist answers the row's impulses is kept out of it. A free body's answer is its inverse mass
// and world inverse inertia applied to the row's direction, which the solve works out from a
// table of three records per body (Solve.metal, begin). Only an articulation link's answer,
// which goes through its whole tree, is stored, in `responses`: RSP records per row, four (a's
// linear and angular change, then b's) for each of the directions below.
enum ResponseBase : uint {
    response_normal = 0,
    response_tangent1 = 4,
    response_tangent2 = 8,
    response_spin = 12,
    response_roll1 = 16,
    response_roll2 = 20,
};
// The bias of a row that does nothing: the row of a contact candidate that is not within its gap
// in this substep (Prepare.metal, build_row). It keeps its place among the rows for the frame.
constant float inert_bias = 1e30f;
// Where the angular friction of a row starts when the scene has it (ANG): the coefficients,
// the inverse rolling matrix, the impulses.
constant uint row_angular = 7u;

enum BodyKind : uint { body_free = 1, body_link = 2, body_immovable = 3 };

// Contact colors (ContactRefresh.metal colors them, Prepare.metal lays out their rows). The colors
// below the palette are exact: no two of their rows share a moving body. The batches follow them
// for the contacts that find no exact color free. A contact that was not within its gap when the
// colors were chosen has tail_color: its rows are solved one after another by one thread, in row
// order, after every other color.
constant uint tail_color = NCOL - 1u;

// Displacement of world point x under a body's pose change this substep: the SE(3) logarithm
// evaluated at x (zero at a fixed pivot, and no chord error when rolling).
static inline float3 anchor_motion(const device float4* poses, int body, float3 x) {
    if (body < 0) {
        return float3(0);
    }
    const float3 p0 = poses[P_PREV + uint(body) * 2u].xyz, p1 = poses[P_BODY + uint(body) * 2u].xyz;
    const float4 q0 = poses[P_PREV + uint(body) * 2u + 1u], q1 = poses[P_BODY + uint(body) * 2u + 1u];
    return friction_anchor::motion(p0, q0, p1, q1, x);
}

struct Bodies {
    const device float4* scene_f;

    uint record(int body) const { return SF_BODY + uint(body) * 8u; }
    float inverse_mass(int body) const { return scene_f[record(body)].x; }
    uint kind(int body) const { return uint(scene_f[record(body)].y); }
    int articulation(int body) const { return int(scene_f[record(body)].z); }
    int link(int body) const { return int(scene_f[record(body)].w); }
    float3 centre_local(int body) const { return scene_f[record(body) + 1].xyz; }
    float mass(int body) const { return scene_f[record(body) + 1].w; }
    float radius(int body) const { return body < 0 ? 1e30f : scene_f[record(body) + 2].w; }
    float patch_radius(int body) const {
        return body < 0 ? 1e30f : scene_f[SF_PATCH_RADIUS + (NS + uint(body)) / 4u][(NS + uint(body)) % 4u];
    }
    uint flags(int body) const { return body < 0 ? 0u : uint(scene_f[record(body) + 7].w); }
    // Angular damping, linear speed cap, angular speed cap, depenetration speed cap (< 0: none).
    float4 limits(int body) const {
        const uint o = record(body);
        return float4(scene_f[o + 3].w, scene_f[o + 4].w, scene_f[o + 5].w, scene_f[o + 6].w);
    }
    float linear_damping(uint body) const {
        return scene_f[SF_LINEAR_DAMPING + body / 4u][body % 4u];
    }
    float depenetration_cap(int a, int b) const {
        float cap = 1e20f;
        if (a >= 0) {
            const float l = limits(a).w;
            if (l > 0) {
                cap = min(cap, l);
            }
        }
        if (b >= 0) {
            const float l = limits(b).w;
            if (l > 0) {
                cap = min(cap, l);
            }
        }
        return cap;
    }
    float3x3 inertia(int body) const {
        const uint o = record(body);
        return transpose(float3x3(scene_f[o + 2].xyz, scene_f[o + 3].xyz, scene_f[o + 4].xyz));
    }
    float3x3 inverse_inertia(int body) const {
        const uint o = record(body);
        return transpose(float3x3(scene_f[o + 5].xyz, scene_f[o + 6].xyz, scene_f[o + 7].xyz));
    }
    bool same_articulation(int a, int b) const {
        return a >= 0 && b >= 0 && kind(a) == body_link && kind(b) == body_link && articulation(a) == articulation(b);
    }
    bool dense_contact(int a, int b) const { return same_articulation(a, b); }
    // No contact can move it: world geometry, an immovable link or a kinematic body.
    bool is_fixed(int body) const { return body < 0 || kind(body) == body_immovable || (flags(body) & 1u) != 0u; }
    // The body two contacts conflict on: rows of one color may not share one. A side nothing
    // moves (the world, an immovable body, a kinematic free body, whose inverse mass and inertia
    // are zero) takes no velocity change from a row, so it conflicts with nothing. A link always
    // conflicts: its impulses move its articulation.
    int contact_conflict_body(int body) const {
        if (body < 0 || kind(body) == body_immovable || (kind(body) == body_free && (flags(body) & 1u) != 0u)) {
            return -1;
        }
        return body;
    }
};

// Net impulse is stored in the row and force history. The shifted cone uses
// net normal plus the pull budget as its non-negative Coulomb load.
inline float row_adhesive_pull(const device float4* rows, uint offset) {
#if ADHESION
    return rows[offset + ADHO].x;
#else
    return 0.0f;
#endif
}

inline float dense_adhesive_pull(const device float* art, uint offset) {
#if ADHESION
    return art[offset + DADH];
#else
    return 0.0f;
#endif
}
