/*
 * steel.h: C ABI of steel-metal, the Steel (FeatherPGS) rigid-body solver on Metal.
 *
 * Conventions
 * - Every function that can fail returns a steel_status. STEEL_OK is zero.
 *   On failure, steel_last_error_message() describes the error. The message is
 *   thread-local and stays valid until the next failing call on the same thread.
 * - Handles are opaque. steel_*_destroy accepts NULL.
 * - Structs passed in carry `struct_size`; fill it with sizeof(the struct), or
 *   call the matching *_init function, which sets defaults and the size.
 * - No call is thread-safe on the same handle. Different sims may be driven from
 *   different threads.
 * - Floats are IEEE binary32. Quaternions are (x, y, z, w). Units are SI.
 * - World selections are either masks (uint8 per world, nonzero = selected;
 *   `worlds` entries, or `worlds + 1` in Newton's layout, whose last entry
 *   selects global entities, of which steel-metal has none) or index lists
 *   (uint32, in range, no duplicates). Each function says which.
 *
 * Memory model
 * - Every buffer returned by steel_sim_get_buffer is the solver's own
 *   shared-storage MTLBuffer memory (no copies). Its CPU address and its
 *   MTLBuffer are stable for the sim's lifetime. Views are world-major and
 *   C-contiguous; byte_offset locates element 0 inside mtl_buffer.
 * - Outputs (JOINT_Q, JOINT_QD, BODY_POSITION, BODY_ROTATION) are written only by steel_sim_step,
 *   steel_sim_reset, steel_sim_set_state, steel_sim_write_state (current
 *   state), steel_sim_branch and steel_sim_restore, and are stable otherwise.
 *   The body poses are always the forward kinematics of JOINT_Q. Do not write
 *   outputs directly: the state functions validate, clear history and
 *   refresh poses.
 * - Inputs (TARGET_POS, TARGET_VEL, JOINT_TORQUE) are read by steel_sim_step on
 *   the GPU. The caller may write them at any time while no call is executing;
 *   the sim never writes them, except when copying a bound device input into
 *   them (steel_sim_bind_device_input). Resets and state writes leave them alone.
 * - No GPU work is in flight when a steel_* call returns, except after
 *   steel_sim_step_async: then the GPU owns every buffer of the sim until
 *   steel_sim_synchronize, which every other steel_sim_* call except
 *   steel_sim_get_buffer, steel_sim_get_info and steel_sim_bind_device_input
 *   performs first.
 *
 * Version 2 (from 1): steel_sim_desc gained contact_response, options_preset
 * and failure_policy; steel_link_desc gained a collision shape, friction and
 * restitution; BODY_POSITION and BODY_ROTATION were added; steel_sim_reset applies immediately;
 * the colored solve mode requires the propagation contact response.
 */
#ifndef STEEL_H
#define STEEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STEEL_ABI_VERSION 2u

typedef int32_t steel_status;
enum {
    STEEL_OK = 0,
    STEEL_ERROR_INVALID_ARGUMENT = 1, /* bad handle, shape, value, topology or configuration */
    STEEL_ERROR_UNSUPPORTED = 2,      /* valid request beyond what this build supports */
    STEEL_ERROR_CAPACITY = 3,         /* constraint rows exceeded the per-world capacity */
    STEEL_ERROR_NON_FINITE = 4,       /* the step produced non-finite state */
    STEEL_ERROR_METAL = 5,            /* device, allocation, shader or command failure */
    STEEL_ERROR_SIM_FAILED = 6,       /* failed worlds must be restored before stepping */
    STEEL_ERROR_INTERNAL = 7
};

/* Library version, e.g. "0.2.0". Static storage. */
const char *steel_version_string(void);
/* STEEL_ABI_VERSION the library was built with. */
uint32_t steel_abi_version(void);
/* Message for the last failing call on this thread, or "" if none. */
const char *steel_last_error_message(void);
/* Directory holding the Metal shader sources this library compiles, searched
   in order: $STEEL_METAL_RESOURCES (must be valid if set),
   steel-metal_SteelMetal.bundle next to this library, the main bundle, the
   source checkout it was built from. *out has static storage. Fails with
   STEEL_ERROR_METAL, listing the searched paths. */
steel_status steel_shader_directory(const char **out);

typedef struct steel_model steel_model;
typedef struct steel_sim steel_sim;
typedef struct steel_snapshot steel_snapshot;

/* ---------------------------------------------------------------- model --- */

typedef int32_t steel_joint_type;
enum {
    STEEL_JOINT_PRISMATIC = 0,
    STEEL_JOINT_REVOLUTE = 1,
    STEEL_JOINT_FIXED = 2,
    STEEL_JOINT_FREE = 3, /* articulation roots only */
    STEEL_JOINT_BALL = 4
};

/* Collision shape of a link, centered on the link's body frame. */
typedef int32_t steel_shape_type;
enum {
    STEEL_SHAPE_NONE = 0,
    STEEL_SHAPE_SPHERE = 1,  /* shape_size[0] = radius */
    STEEL_SHAPE_BOX = 2,     /* shape_size = half extents */
    STEEL_SHAPE_CAPSULE = 3  /* shape_size[0] = radius, [1] = half length along local z, caps excluded */
};

typedef struct steel_transform {
    float position[3];
    float rotation[4]; /* x, y, z, w; normalized on use */
} steel_transform;

/* One body plus the joint that attaches it to its parent. */
typedef struct steel_link_desc {
    uint32_t struct_size;
    steel_joint_type joint_type;
    int32_t parent;                /* link index in this articulation, -1 = world */
    steel_transform parent_anchor; /* joint frame in the parent body frame */
    steel_transform child_anchor;  /* joint frame in this body's frame */
    float axis[3];                 /* joint frame axis (revolute, prismatic) */
    float mass;                    /* kg, > 0 */
    float inertia[3];              /* principal, about the COM, body frame */
    float com[3];                  /* COM offset in the body frame */
    float gravity_scale;
    float armature;
    float target_ke, target_kd;    /* implicit PD drive gains, 0 = undriven */
    float passive_stiffness, passive_damping;
    float effort_limit;            /* INFINITY = unbounded drive */
    float limit_lower, limit_upper;/* -INFINITY / INFINITY = unlimited */
    float velocity_limit;          /* INFINITY = unlimited */
    steel_shape_type shape_type;   /* a link never collides with its parent */
    float shape_size[3];
    float friction;                /* Coulomb coefficient, >= 0 */
    float restitution;             /* in [0, 1] */
} steel_link_desc;

/* Defaults: revolute about z, parent -1, identity anchors, unit mass and
   inertia, no drive, no limits, gravity scale 1, no shape, friction 0.8,
   restitution 0. */
void steel_link_desc_init(steel_link_desc *desc);

steel_status steel_model_create(steel_model **out);
void steel_model_destroy(steel_model *model);
steel_status steel_model_set_gravity(steel_model *model, const float gravity[3]);
/* The analytic ground plane z = 0 of every world. Off by default. */
steel_status steel_model_set_ground(steel_model *model, int32_t enabled, float friction,
                                    float restitution);
/* Starts a new articulation (a joint tree). Links are added to the last one. */
steel_status steel_model_begin_articulation(steel_model *model);
/* Links must be added parents first; the first link's parent is -1.
   *out_link receives the link index within the articulation. */
steel_status steel_model_add_link(steel_model *model, const steel_link_desc *desc,
                                  int32_t *out_link);

/* ------------------------------------------------------------------ sim --- */

/* Newton SolverSteel(solve_mode=...): serial (one SIMD group per world:
   throughput) or colored (independent contacts in parallel: latency). */
typedef int32_t steel_solve_mode;
enum { STEEL_SOLVE_SERIAL = 0, STEEL_SOLVE_COLORED = 1 };

/* Newton SolverSteel(articulated_contact_response=...). Colored requires
   propagation, as in Newton (whose ValueError is STEEL_ERROR_INVALID_ARGUMENT). */
typedef int32_t steel_contact_response;
enum { STEEL_RESPONSE_IMMEDIATE = 0, STEEL_RESPONSE_PROPAGATION = 1 };

/* Solver option set: steel-metal's defaults, or FPGSOptions.newtonSteel
   (Newton's equations; Documentation/Modes.md). The desc's iterations and
   velocity_iterations apply on top of either. */
typedef int32_t steel_options_preset;
enum { STEEL_PRESET_DEFAULT = 0, STEEL_PRESET_NEWTON = 1 };

/* What a step does when a world fails (row capacity overflow or non-finite
   state). Worlds never share state, so under no policy does a failed world
   disturb another.
   STRICT:     the step returns CAPACITY or NON_FINITE; later steps return
               SIM_FAILED until every failed world is restored (reset,
               set_state, write_state of the current state, branch, restore).
   ISOLATE:    the step succeeds; failed worlds are flagged (world status)
               and keep stepping on their own until restored.
   AUTO_RESET: the step succeeds after resetting the failed worlds to their
               reset state; the world status reports them for that step. */
typedef int32_t steel_failure_policy;
enum { STEEL_FAILURE_STRICT = 0, STEEL_FAILURE_ISOLATE = 1, STEEL_FAILURE_AUTO_RESET = 2 };

typedef struct steel_sim_desc {
    uint32_t struct_size;
    uint32_t worlds;                     /* independent replicas of the model */
    float dt;                            /* seconds per solver substep */
    steel_solve_mode solve_mode;
    uint32_t iterations;                 /* position iterations */
    uint32_t velocity_iterations;
    uint32_t max_rows_per_world;         /* constraint row capacity */
    uint32_t max_contact_pairs_per_world;/* external contact producers only */
    steel_contact_response contact_response;
    steel_options_preset options_preset;
    steel_failure_policy failure_policy;
    /* Per-world model parameters (domain randomization), each NULL for the
       model's own values. Arrays are world-major. */
    const float *link_mass_scale;   /* [worlds * links_per_world], > 0: scales mass and inertia */
    const float *link_friction;     /* [worlds * links_per_world], >= 0: replaces the link's friction */
    const float *drive_gain_scale;  /* [worlds * dofs_per_world], >= 0: scales target_ke and target_kd */
} steel_sim_desc;

/* Defaults: 1 world, dt 1/240, serial + immediate, default options, 12
   iterations, 0 velocity iterations, 64 rows, 16 contact pairs per world,
   strict failures, no per-world parameters. */
void steel_sim_desc_init(steel_sim_desc *desc);

/* Copies the model; the model handle may be destroyed afterwards. Compiles
   Metal shaders (cached per process), so the first sim takes a moment.
   Contacts come from the solver's built-in narrow phase: the ground plane
   and the link shapes. */
steel_status steel_sim_create(const steel_model *model, const steel_sim_desc *desc,
                              steel_sim **out);
void steel_sim_destroy(steel_sim *sim);

typedef struct steel_sim_info {
    uint32_t struct_size;
    uint32_t worlds;
    uint32_t coords_per_world;  /* joint_q width */
    uint32_t dofs_per_world;    /* joint_qd and control width */
    uint32_t links_per_world;
    float dt;
    double time;                /* simulated seconds since create/set_state */
    uint64_t substep_count;     /* substeps since create/set_state */
} steel_sim_info;

steel_status steel_sim_get_info(const steel_sim *sim, steel_sim_info *out);

typedef int32_t steel_buffer_id;
enum {
    STEEL_BUFFER_JOINT_Q = 0,      /* output [worlds, coords_per_world] */
    STEEL_BUFFER_JOINT_QD = 1,     /* output [worlds, dofs_per_world] */
    STEEL_BUFFER_TARGET_POS = 2,   /* input  [worlds, dofs_per_world] drive position target */
    STEEL_BUFFER_TARGET_VEL = 3,   /* input  [worlds, dofs_per_world] drive velocity target */
    STEEL_BUFFER_JOINT_TORQUE = 4, /* input  [worlds, dofs_per_world] joint force/torque */
    /* output [worlds, links_per_world, 4]: each link's body origin in the world
       frame (x, y, z, 0), from forward kinematics of joint_q. Links are in
       model order (articulation by articulation, parents first). */
    STEEL_BUFFER_BODY_POSITION = 5,
    /* output [worlds, links_per_world, 4]: each link's orientation, a unit
       quaternion (x, y, z, w). Same layout as the renderer's pose buffers. */
    STEEL_BUFFER_BODY_ROTATION = 6,
    STEEL_BUFFER_COUNT = 7
};

typedef int32_t steel_dtype;
enum { STEEL_DTYPE_FLOAT32 = 0 };

#define STEEL_MAX_DIMS 4

typedef struct steel_buffer {
    void *data;                       /* CPU address of element 0 (includes byte_offset) */
    uint64_t byte_length;             /* bytes covered by the view */
    void *mtl_buffer;                 /* id<MTLBuffer>, unretained, valid for the sim's lifetime */
    uint64_t byte_offset;             /* offset of element 0 in mtl_buffer */
    steel_dtype dtype;
    int32_t ndim;
    int64_t shape[STEEL_MAX_DIMS];
    int64_t strides[STEEL_MAX_DIMS];  /* in elements, C-contiguous */
    int32_t writable;                 /* 1 for inputs, 0 for outputs */
} steel_buffer;

steel_status steel_sim_get_buffer(steel_sim *sim, steel_buffer_id id, steel_buffer *out);

/* Use a caller-owned device buffer as the source of one input for the next
   steel_sim_step only. That step copies [byte_offset, byte_offset + byte_length)
   of `mtl_buffer` (an id<MTLBuffer> on the sim's device) into the sim's input
   buffer on the GPU, inside the step's command buffer, then the binding is
   dropped. byte_length must equal the input buffer's byte length. The library
   retains the MTLBuffer until the binding is consumed or the sim is destroyed.
   The caller must finish all writes to that memory before calling step.
   A NULL mtl_buffer drops a pending binding for `id`. */
steel_status steel_sim_bind_device_input(steel_sim *sim, steel_buffer_id id, void *mtl_buffer,
                                         uint64_t byte_offset, uint64_t byte_length);

/* Advance every world by `substeps` solver substeps of dt, with inputs held
   constant, in one GPU submission. Blocks until the GPU has finished. World
   failures follow the failure policy; outputs show the state the step
   produced, failed worlds included. */
steel_status steel_sim_step(steel_sim *sim, uint32_t substeps);

/* steel_sim_step without waiting: the step is committed to the GPU and the
   call returns at once (pipelined submission; at most two steps are queued,
   a third waits for the oldest). Until steel_sim_synchronize the caller must
   not read outputs or write inputs: queued steps read the inputs when they
   execute. Per-step inputs therefore go through steel_sim_bind_device_input,
   whose copy is part of the step. Time and substep count advance at once;
   world failures are reported by the synchronization. */
steel_status steel_sim_step_async(steel_sim *sim, uint32_t substeps);

/* Wait for queued steps and report their outcome as steel_sim_step would
   (CAPACITY / NON_FINITE under the strict policy). Returns at once with
   STEEL_OK when nothing is queued. */
steel_status steel_sim_synchronize(steel_sim *sim);

/* Restore the masked worlds (mask; NULL = every world) to their reset state
   now, without advancing physics: joint_q and joint_qd from their reset
   templates, all solver history cleared, failure flags dropped. Outputs show
   the reset state when this returns. Time keeps counting. */
steel_status steel_sim_reset(steel_sim *sim, const uint8_t *mask, uint64_t count);

/* Newton's SolverSteel.reset(state, world_mask): clear the solver history of
   the masked worlds (mask; NULL = every world) and leave their state alone. */
steel_status steel_sim_reset_history(steel_sim *sim, const uint8_t *mask, uint64_t count);

/* Replace the state of every world, make it every world's reset template,
   and clear all solver history, failures, time and substep count. q has
   worlds*coords_per_world floats, qd worlds*dofs_per_world; qd may be NULL
   for zero velocity. */
steel_status steel_sim_set_state(steel_sim *sim, const float *q, uint64_t q_count,
                                 const float *qd, uint64_t qd_count);

/* Floats from the host, or from a Metal buffer on the sim's device. */
typedef struct steel_source {
    const float *host;       /* host floats, or NULL to read mtl_buffer */
    void *mtl_buffer;        /* id<MTLBuffer> when host is NULL; read on the GPU */
    uint64_t byte_offset;    /* into mtl_buffer, a multiple of 4 */
    uint64_t count;          /* floats */
} steel_source;

typedef int32_t steel_state_slot;
enum {
    STEEL_STATE_CURRENT = 0, /* the live state; also clears those worlds' history and failure */
    STEEL_STATE_RESET = 1    /* the per-world reset templates that steel_sim_reset restores */
};

/* Write q (and qd; NULL = zero velocity) of the listed worlds (index list;
   NULL = every world in order). Rows are compact: row i belongs to worlds[i],
   so q->count = world_count * coords_per_world. Rows are validated on the GPU
   first (finite, unit quaternions for free and ball joints); a rejected write
   changes nothing. Time and substep count are not changed. */
steel_status steel_sim_write_state(steel_sim *sim, steel_state_slot slot, const uint32_t *worlds,
                                   uint64_t world_count, const steel_source *q,
                                   const steel_source *qd);

/* Copy the complete state of world `source` (joint_q, joint_qd and all solver
   history: warm starts, friction anchors, staged contacts, row impulses,
   closure fracture, integrator step control, mass factor) to the listed
   worlds on the GPU. Under identical inputs they then step bitwise as the
   source does. A target equal to the source is ignored. Inputs and reset
   templates are not copied; a failed source makes its targets failed. */
steel_status steel_sim_branch(steel_sim *sim, uint32_t source, const uint32_t *targets,
                              uint64_t count);

/* Capture the complete state (what branch copies) of the listed worlds
   (NULL = every world) into GPU memory owned by the returned handle. */
steel_status steel_sim_snapshot(steel_sim *sim, const uint32_t *worlds, uint64_t count,
                                steel_snapshot **out);
/* Write a snapshot back: row i into worlds[i] (NULL = the worlds it was taken
   from). A one-world snapshot may be restored into any number of worlds.
   A restored world replays bitwise what followed the capture. The snapshot
   must come from this sim. Time keeps counting. */
steel_status steel_sim_restore(steel_sim *sim, const steel_snapshot *snapshot,
                               const uint32_t *worlds, uint64_t count);
/* Number of worlds held by a snapshot (0 for NULL). */
uint64_t steel_snapshot_world_count(const steel_snapshot *snapshot);
void steel_snapshot_destroy(steel_snapshot *snapshot);

/* Per-world status bits. */
enum {
    STEEL_WORLD_FAILED = 1,          /* failed and not restored since */
    STEEL_WORLD_LAST_CAPACITY = 2,   /* rows overflowed during the last step */
    STEEL_WORLD_LAST_NON_FINITE = 4  /* state became non-finite during the last step */
};
/* out receives one status byte per world; count must equal worlds. */
steel_status steel_sim_get_world_status(const steel_sim *sim, uint8_t *out, uint64_t count);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_H */
