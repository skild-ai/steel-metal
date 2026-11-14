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
 *
 * Memory model
 * - Every buffer returned by steel_sim_get_buffer is a shared-storage MTLBuffer
 *   owned by the sim. Its CPU address and its MTLBuffer are stable for the sim's
 *   lifetime. Buffers are laid out world-major and C-contiguous: [worlds, n].
 * - Output buffers (JOINT_Q, JOINT_QD, BODY_POSITION, BODY_ROTATION) are
 *   rewritten by steel_sim_step, steel_sim_reset and steel_sim_set_state, and
 *   are otherwise left alone.
 * - Input buffers (TARGET_POS, TARGET_VEL, JOINT_TORQUE) are read by
 *   steel_sim_step on the GPU. The caller may write them at any time while no
 *   step is executing; the sim never writes them, except when copying a bound
 *   device input into them (steel_sim_bind_device_input).
 * - No GPU work is in flight when a steel_* call returns.
 */
#ifndef STEEL_H
#define STEEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STEEL_ABI_VERSION 1u

typedef int32_t steel_status;
enum {
    STEEL_OK = 0,
    STEEL_ERROR_INVALID_ARGUMENT = 1, /* bad handle, shape, value or topology */
    STEEL_ERROR_UNSUPPORTED = 2,      /* valid model beyond a Metal kernel limit */
    STEEL_ERROR_CAPACITY = 3,         /* constraint rows exceeded the per-world capacity */
    STEEL_ERROR_NON_FINITE = 4,       /* the step produced non-finite state */
    STEEL_ERROR_METAL = 5,            /* device, allocation, shader or command failure */
    STEEL_ERROR_SIM_FAILED = 6,       /* an earlier step failed; call steel_sim_set_state */
    STEEL_ERROR_INTERNAL = 7
};

/* Library version, e.g. "0.1.0". Static storage. */
const char *steel_version_string(void);
/* STEEL_ABI_VERSION the library was built with. */
uint32_t steel_abi_version(void);
/* Message for the last failing call on this thread, or "" if none. */
const char *steel_last_error_message(void);

typedef struct steel_model steel_model;
typedef struct steel_sim steel_sim;

/* ---------------------------------------------------------------- model --- */

typedef int32_t steel_joint_type;
enum {
    STEEL_JOINT_PRISMATIC = 0,
    STEEL_JOINT_REVOLUTE = 1,
    STEEL_JOINT_FIXED = 2,
    STEEL_JOINT_FREE = 3, /* articulation roots only */
    STEEL_JOINT_BALL = 4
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
} steel_link_desc;

/* Defaults: revolute about z, parent -1, identity anchors, unit mass and
   inertia, no drive, no limits, gravity scale 1. */
void steel_link_desc_init(steel_link_desc *desc);

steel_status steel_model_create(steel_model **out);
void steel_model_destroy(steel_model *model);
steel_status steel_model_set_gravity(steel_model *model, const float gravity[3]);
/* Starts a new articulation (a joint tree). Links are added to the last one. */
steel_status steel_model_begin_articulation(steel_model *model);
/* Links must be added parents first; the first link's parent is -1.
   *out_link receives the link index within the articulation. */
steel_status steel_model_add_link(steel_model *model, const steel_link_desc *desc,
                                  int32_t *out_link);

/* ------------------------------------------------------------------ sim --- */

typedef int32_t steel_solve_mode;
enum { STEEL_SOLVE_SERIAL = 0, STEEL_SOLVE_COLORED = 1 };

typedef struct steel_sim_desc {
    uint32_t struct_size;
    uint32_t worlds;                     /* independent replicas of the model */
    float dt;                            /* seconds per solver substep */
    steel_solve_mode solve_mode;
    uint32_t iterations;                 /* position iterations */
    uint32_t velocity_iterations;
    uint32_t max_rows_per_world;         /* constraint row capacity */
    uint32_t max_contact_pairs_per_world;
} steel_sim_desc;

/* Defaults: 1 world, dt 1/240, serial, 12 iterations, 0 velocity iterations,
   64 rows, 16 contact pairs per world. */
void steel_sim_desc_init(steel_sim_desc *desc);

/* Copies the model; the model handle may be destroyed afterwards. Compiles
   Metal shaders, so this takes a moment. */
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
       frame (x, y, z, unused), from forward kinematics of joint_q. Links are in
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
   constant, in one GPU submission. Applies pending resets first. Blocks until
   the GPU has finished. Output buffers are updated on success and on
   CAPACITY/NON_FINITE failure (they then show the failed state). After such a
   failure the sim refuses to step (STEEL_ERROR_SIM_FAILED) until set_state. */
steel_status steel_sim_step(steel_sim *sim, uint32_t substeps);

/* Restore the masked worlds to the reset state: joint_q and joint_qd from
   create or the last set_state, with all solver history (warm starts, contact
   and limit impulses) cleared. mask has `count` == worlds bytes, nonzero =
   reset; NULL resets every world. Output buffers show the reset state when
   this returns. Inputs (controls) are caller-owned and are not modified. */
steel_status steel_sim_reset(steel_sim *sim, const uint8_t *mask, uint64_t count);

/* Replace the state of every world and make it the new reset state. Clears
   all solver history, any pending reset, the failed flag, time and substep
   count. q has worlds*coords_per_world floats, qd worlds*dofs_per_world; qd
   may be NULL for zero velocity. */
steel_status steel_sim_set_state(steel_sim *sim, const float *q, uint64_t q_count,
                                 const float *qd, uint64_t qd_count);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_H */
