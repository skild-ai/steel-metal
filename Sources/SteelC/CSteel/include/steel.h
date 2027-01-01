// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/*
 * steel.h: C ABI of steel-metal, the Steel (Steel) rigid-body solver on Metal.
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
 *   refresh poses. The BODY_PARENT_F observable is written by steel_sim_step;
 *   steel_sim_branch and steel_sim_restore copy it with the state, and the
 *   other state functions above (and steel_sim_reset_history) zero it for the
 *   worlds they change.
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
 * the colored solve mode initially required propagation.
 *
 * Version 3 (from 2): steel_link_desc gained name and joint_name;
 * steel_sim_desc gained contacts (the contact pipeline); steel_sim_info gained
 * shapes_per_world and contact_pipeline; collision shapes beyond one centred
 * primitive per link (steel_shape_desc, steel_model_add_shape: several shapes
 * per link with local poses, convex hulls, per-shape material and
 * collision group; steel_model_filter_shape_pair); name and layout queries
 * (steel_model_get_link_info, steel_sim_get_link_info); steel_model_load
 * (asset import, STEEL_ERROR_NOT_AVAILABLE in this build); STEEL_ERROR_NOT_AVAILABLE;
 * STEEL_WORLD_LAST_CONTACTS; contact pair overflow is a per-world failure
 * (STEEL_ERROR_CAPACITY under the strict policy).
 *
 * Version 4 (from 3): steel_model_load imports URDF (.urdf), MJCF (.xml, .mjcf)
 * and USD text (.usda) through SteelAssets into SteelScene's description,
 * compiled by SceneCompiler when a sim is created; steel_load_options gained
 * `lenient`; STEEL_ERROR_ASSET and STEEL_ERROR_UNSUPPORTED_FEATURE;
 * steel_last_error_element; steel_model_get_import_report.
 *
 * Version 5 (from 4): steel_sim_desc lost solve_mode and STEEL_SOLVE_SERIAL /
 * STEEL_SOLVE_COLORED: every sim sweeps each world's rows in order (Newton's
 * solve_mode="serial"); the colored schedule was removed.
 *
 * Version 6 (from 5): STEEL_SHAPE_TORUS (4) was removed, as Newton has no
 * torus; shape type 4 is unused and rejected.
 *
 * Version 7 (from 6): STEEL_PRESET_NEWTON (1) was removed. STEEL_PRESET_DEFAULT
 * is now Newton SolverSteel's defaults (semi-implicit Euler), and steel-metal's
 * kinetic-flow integrator was removed; preset 1 is unused and rejected.
 * steel_sim_desc gained mass_matrix_relative_load (NaN inherits the preset's
 * 0, which factors the mass matrix unloaded, as Newton does). The define stayed
 * at 2 through versions 3 to 6, so 7 is the first value a loader can tell
 * apart from version 2.
 *
 * Version 8 (from 7): the backward API uses implicit endpoint pullbacks.
 *
 * Version 9 (from 8): steel_sim_desc gained pinch_blocks; steel_sim_step_encoded
 * was added for device-encoded rollouts on both serial and colored solvers.
 *
 * Version 10 (from 9): steel_link_desc gained cable_rest_rotation, dahl_eps_max
 * and dahl_tau for native cable joints and Dahl hysteresis.
 *
 * Version 12 (from 10; coordinated with ABI 11 for contact_hertz):
 * simplified contact friction settings. steel_friction_law
 * replaces STEEL_FRICTION_MATERIAL / STEEL_FRICTION_FIXED_NORMAL with
 * STEEL_FRICTION_PATCH (1, default) and STEEL_FRICTION_POINT (2); removed
 * friction_anchor_beta, contact_friction_position_iterations,
 * contact_friction_gap_max, free_rigid_torsional_friction and
 * free_rigid_rolling_friction from steel_sim_desc.
 *
 * Version 13 (from 12): replaced contact_regularization with contact_hertz
 * and contact_damping_ratio in steel_sim_desc (184 bytes on 64-bit Apple platforms),
 * and added heterogeneous multi-world batching support: steel_bucket_info,
 * steel_sim_create_heterogeneous, steel_sim_is_homogeneous, steel_sim_world_offsets,
 * steel_sim_bucket_count, steel_sim_bucket_info, steel_sim_bucket_buffer, and
 * steel_sim_set_bucket_inputs.
 *
 * Version 14 (from 13): added selectable execution backends (steel_backend:
 * STEEL_BACKEND_AUTO, STEEL_BACKEND_METAL, STEEL_BACKEND_CPU) via steel_sim_desc.backend
 * and steel_sim_get_backend; added one-call kernel auto-compilation API
 * (steel_compile_mode, steel_compile_strategy, steel_compile_cache_tier,
 * steel_compile_options, steel_compile_options_init, steel_compile_report,
 * steel_sim_compile, steel_sim_clear_compiled, steel_sim_last_step_used_compiled).
 * Recompile C clients and check steel_abi_version() before initializing any descriptors.
 */
#ifndef STEEL_H
#define STEEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* See the version history above. */
#define STEEL_ABI_VERSION 14u

typedef int32_t steel_status;
enum {
    STEEL_OK = 0,
    STEEL_ERROR_INVALID_ARGUMENT = 1, /* bad handle, shape, value, topology or configuration */
    STEEL_ERROR_UNSUPPORTED = 2,      /* valid request beyond what this build supports */
    STEEL_ERROR_CAPACITY = 3,         /* constraint rows exceeded the per-world capacity */
    STEEL_ERROR_NON_FINITE = 4,       /* the step produced non-finite state */
    STEEL_ERROR_METAL = 5,            /* device, allocation, shader or command failure */
    STEEL_ERROR_SIM_FAILED = 6,       /* failed worlds must be restored before stepping */
    STEEL_ERROR_INTERNAL = 7,
    STEEL_ERROR_NOT_AVAILABLE = 8, /* a component this build does not include (e.g. an importer for a file type) */
    STEEL_ERROR_ASSET = 9,         /* an asset file is unreadable, malformed or inconsistent */
    STEEL_ERROR_UNSUPPORTED_FEATURE = 10, /* the model uses a feature the solver cannot represent */
    STEEL_ERROR_ROW_CAPACITY = 11         /* constraint rows exceeded max_rows_per_world */
};

/* Library version, e.g. "0.2.0". Static storage. */
const char* steel_version_string(void);
/* STEEL_ABI_VERSION the library was built with. */
uint32_t steel_abi_version(void);
/* Message for the last failing call on this thread, or "" if none. */
const char* steel_last_error_message(void);
/* The model element the last error names (STEEL_ERROR_ASSET: a file element
   such as "robot/joint[@name='elbow']" or "file.urdf:12"; STEEL_ERROR_UNSUPPORTED_FEATURE:
   a description path such as "joints[3] (elbow).mimic"), or "" if none. */
const char* steel_last_error_element(void);
/* Directory holding the Metal shader sources this library compiles, searched
   in order: $STEEL_METAL_RESOURCES (must be valid if set),
   steel-metal_Solver.bundle next to this library, the main bundle, the
   source checkout it was built from. *out has static storage. Fails with
   STEEL_ERROR_METAL, listing the searched paths. */
steel_status steel_shader_directory(const char** out);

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
    STEEL_JOINT_BALL = 4, STEEL_JOINT_D6 = 5, STEEL_JOINT_CABLE = 6
};

/* Collision shape types. Sizes are in the shape's own frame. */
typedef int32_t steel_shape_type;
enum {
    STEEL_SHAPE_CYLINDER = 6,    /* end radius, half-height along local Z, barrel radius (0 for flat sides) */
    STEEL_SHAPE_CONE = 7,        /* base radius, half-height along local Z, unused */
    STEEL_SHAPE_ELLIPSOID = 8,   /* local semi-axes */
    STEEL_SHAPE_PLANE = 9,       /* Local XY plane. size[0:2] are half extents, both zero for an infinite plane. */
    STEEL_SHAPE_NONE = 0,
    STEEL_SHAPE_SPHERE = 1,     /* size[0] = radius */
    STEEL_SHAPE_BOX = 2,        /* size = half extents */
    STEEL_SHAPE_CAPSULE = 3,    /* size[0] = radius, [1] = half length along local z, caps excluded */
    /* 4 is unused (it was the torus); the other values keep their numbers. */
    STEEL_SHAPE_CONVEX_HULL = 5 /* the convex hull of `vertices` (at least four points, shape frame).
                                   steel_model_add_shape only */
};

typedef struct steel_transform {
    float position[3];
    float rotation[4]; /* x, y, z, w; normalized on use */
} steel_transform;

/* One body plus the joint that attaches it to its parent. */
/* A D6 translates along the first linear axes, then rotates around its angular axes. */
typedef struct steel_dof_desc {
    float axis[3];
    float armature, target_ke, target_kd, effort_limit;
    float lower, upper, velocity_limit, passive_stiffness, passive_damping;
    float spring_reference, friction, friction_load_coefficient;
    int32_t clamp_explicit_drive_effort;
} steel_dof_desc;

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
    float target_ke, target_kd; /* implicit PD drive gains, 0 = undriven */
    float passive_stiffness, passive_damping;
    float effort_limit;             /* INFINITY = unbounded drive */
    float limit_lower, limit_upper; /* -INFINITY / INFINITY = unlimited */
    float velocity_limit;           /* INFINITY = unlimited */
    steel_shape_type shape_type;    /* one primitive centred on the body frame (SPHERE, BOX,
                                      CAPSULE, CYLINDER, CONE, ELLIPSOID), or NONE; more with steel_model_add_shape.
                                      A link never collides with its parent. */
    float shape_size[3];
    float friction;         /* Coulomb coefficient, >= 0 */
    float restitution;      /* in [0, 1] */
    const char* name;       /* link (body) name, NULL or "" = none; copied. Unique when set */
    const char* joint_name; /* name of the joint to the parent, NULL or "" = none; copied */
    uint32_t d6_linear, d6_angular; /* 0..3 each */
    steel_dof_desc d6_axes[6];
    float adhesion; /* tensile force, N */
    float gap;      /* NaN = solver default; finite search gap [m] */
    float surface_margin; /* outward physical surface offset [m] */
    float torsion_radius; /* Newton steel:min_torsional_patch_radius [m] */
    float torsional_friction, rolling_friction; /* [m] */
    int32_t contact_dimension; /* 0 = automatic, else 3, 4 or 6 */
    float angular_damping, linear_damping, max_linear_speed, max_angular_speed, max_depenetration_speed;
    float spring_reference, joint_friction, joint_friction_load_coefficient;
    int32_t clamp_explicit_drive_effort;
    int32_t kinematic; /* standalone free joint, prescribed pose and twist */
    float cable_rest_rotation[4]; /* xyzw structural rest rotation for STEEL_JOINT_CABLE */
    float dahl_eps_max, dahl_tau; /* optional Dahl hysteresis parameters for STEEL_JOINT_CABLE */
} steel_link_desc;

/* Defaults: revolute about z, parent -1, identity anchors, unit mass and
   inertia, no drive, no limits, gravity scale 1, no shape, friction 0.8,
   restitution 0, no names. */
void steel_link_desc_init(steel_link_desc* desc);

/* One collision shape on a link, placed by `pose` in the link's body frame. */
typedef struct steel_shape_desc {
    uint32_t struct_size;
    steel_shape_type type; /* any collision shape type except NONE */
    float size[3];         /* as steel_shape_type; unused for CONVEX_HULL */
    steel_transform pose;  /* shape frame in the link's body frame */
    float friction;        /* >= 0 */
    float restitution;     /* in [0, 1] */
    /* 0 collides with every shape; two shapes with nonzero groups collide
       only when the groups are equal (SteelCore's rule). */
    uint32_t collision_group;
    const float* vertices; /* CONVEX_HULL: vertex_count * 3 floats, copied */
    uint32_t vertex_count;
    float adhesion; /* tensile force, N */
    float gap;      /* NaN = solver default; finite search gap [m] */
    float surface_margin; /* outward physical surface offset [m] */
    float torsion_radius; /* Newton steel:min_torsional_patch_radius [m] */
    float torsional_friction, rolling_friction; /* [m] */
    int32_t contact_dimension; /* 0 = automatic, else 3, 4 or 6 */
} steel_shape_desc;

/* Defaults: sphere of radius 0.05 at the identity pose, friction 0.8,
   restitution 0, group 0, no vertices, default contact material. */
void steel_shape_desc_init(steel_shape_desc* desc);

/* Analytic ground plane z = 0 of every world. */
typedef struct steel_ground_desc {
    uint32_t struct_size;
    int32_t enabled;
    float friction;
    float restitution;
    float adhesion;
    float gap;            /* NaN = solver default; finite search gap [m] */
    float surface_margin; /* outward physical surface offset [m] */
    float torsion_radius; /* Newton steel:min_torsional_patch_radius [m] */
    float torsional_friction, rolling_friction; /* [m] */
    int32_t contact_dimension; /* 0 = automatic, else 3, 4 or 6 */
} steel_ground_desc;
void steel_ground_desc_init(steel_ground_desc* desc);

steel_status steel_model_create(steel_model** out);
void steel_model_destroy(steel_model* model);
steel_status steel_model_set_gravity(steel_model* model, const float gravity[3]);
/* Standalone or articulated FREE root. First three diagonals are translational, last three angular,
   in the joint parent-anchor axes. Replaces the link descriptor's scalar armature for this joint. */
steel_status steel_model_set_free_armature(steel_model* model, int32_t link, const float diagonal[6]);
/* Configure the analytic ground plane z = 0 of every world. Off by default. */
steel_status steel_model_set_ground(steel_model* model, const steel_ground_desc* desc);
/* Starts a new articulation (a joint tree). Links are added to the last one. */
steel_status steel_model_begin_articulation(steel_model* model);
/* Model-wide body indices. A parent of -1 anchors a closure to the world.
   Closure axes are the Z axes of the two joint frames. */
steel_status steel_model_add_closure(steel_model* model, steel_joint_type kind, int32_t parent, int32_t child,
                                      const steel_transform* parent_frame, const steel_transform* child_frame, uint32_t enabled);
steel_status steel_model_add_mimic(steel_model* model, int32_t follower, int32_t leader, float offset, float scale, uint32_t enabled);
/* Links must be added parents first; the first link's parent is -1.
   *out_link receives the link index within the articulation. */
steel_status steel_model_add_link(steel_model* model, const steel_link_desc* desc, int32_t* out_link);
/* Add a collision shape to `link` (a model-wide link index: links are counted
   across articulations in the order they were added). *out_shape receives
   the model-wide shape index. Shapes are numbered in the order they were
   added; a link's own shape_type is added with the link.
   A model whose shapes go beyond one centred sphere, box or capsule per link
   (several shapes, a pose, a hull, a nonzero group) or that has
   shape-pair filters needs the collision pipeline (steel_sim_desc.contacts). */
steel_status steel_model_add_shape(steel_model* model, int32_t link, const steel_shape_desc* desc, int32_t* out_shape);

/* Change the position iteration count at the next step boundary.
   Other solver settings are fixed at construction. */
steel_status steel_sim_set_iterations(steel_sim* sim, uint32_t iterations);

/* Shapes `a` and `b` (model-wide shape indices) never collide. */
steel_status steel_model_filter_shape_pair(steel_model* model, int32_t a, int32_t b);
/* Number of links (model-wide) and shapes added so far. */
uint32_t steel_model_link_count(const steel_model* model);
uint32_t steel_model_shape_count(const steel_model* model);

/* Asset import options. */
typedef struct steel_load_options {
    uint32_t struct_size;
    int32_t fixed_base; /* URDF: nonzero welds the root link to the world (else a free joint);
                            MJCF: nonzero welds the first body (else as authored); USD: no effect */
    float scale;        /* uniform length scale applied to the asset, > 0 (masses kept) */
    int32_t lenient;    /* nonzero: approximate what the solver cannot represent exactly
                            (listed in the import report) instead of failing */
} steel_load_options;
/* Defaults: floating base, scale 1, strict. */
void steel_load_options_init(steel_load_options* options);
/* Load a robot or scene description into a new model, by extension: URDF
   (.urdf), MJCF (.xml, .mjcf), USD text (.usda; the UsdPhysics subset, see
   Documentation/Assets.md). Link, joint and actuator names are kept; links are
   numbered in the solver's body order. The model is complete: adding links,
   shapes or filters to it fails. Errors: STEEL_ERROR_ASSET (unreadable or
   malformed file, missing mesh, unknown joint type; steel_last_error_element
   names the element), STEEL_ERROR_UNSUPPORTED_FEATURE (strict mode: a feature
   the solver cannot represent; the element is the description path),
   STEEL_ERROR_NOT_AVAILABLE (no importer for the extension). */
steel_status steel_model_load(const char* path, const steel_load_options* options, steel_model** out);
/* Select one authored world from a heterogeneous Newton scene folder, retaining its shared scenery. */
steel_status steel_model_load_world(const char* path, const steel_load_options* options, uint32_t world, steel_model** out);
/* What the import did not carry or approximated, one entry per line:
   kind TAB element TAB attribute TAB reason, kind being "ignored",
   "converted" or "approximated" (lenient compilation). "" for models not
   loaded from a file. *out lives as long as the model. */
/* A scene folder may request colored execution. Other model sources default to serial. */
uint32_t steel_model_prefers_colored(const steel_model* model);
steel_status steel_model_get_import_report(const steel_model* model, const char** out);

/* ------------------------------------------------------------------ sim --- */

/* Articulated response. Explicit IMMEDIATE supports either schedule and direct closures.
   AUTO normally uses propagation for colored, except when a scene has loop closures
   and the options request a direct solve, the closure eigenbasis or closure warm starting. */
typedef int32_t steel_contact_response;
enum { STEEL_RESPONSE_IMMEDIATE = 0, STEEL_RESPONSE_PROPAGATION = 1, STEEL_RESPONSE_SCENE = 2, STEEL_RESPONSE_AUTO = 3 };

/* Solver option set: SteelOptions' defaults (Newton SolverSteel's; see
   Documentation/Modes.md) or an imported scene's solver block. The desc's
   iterations and velocity_iterations apply on top of either. Value 1 is unused. */
typedef int32_t steel_options_preset;
enum { STEEL_PRESET_DEFAULT = 0, STEEL_PRESET_SCENE = 2 };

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

/* Where contacts come from.
   AUTO:     the built-in narrow phase when the model fits it (at most one
             centred sphere, box or capsule per link, group 0, no filters),
             the collision pipeline otherwise.
   BUILT_IN: the solver's analytic narrow phase; a model beyond it fails
             with STEEL_ERROR_UNSUPPORTED naming the shape.
   PIPELINE: SteelCollision's Metal producer inside the resident loop:
             every shape type, several shapes per link, groups, filters.
             Contact pairs per world are bounded by
             max_contact_pairs_per_world; a world over it fails alone
             (STEEL_WORLD_LAST_CONTACTS), under the failure policy. */
typedef int32_t steel_contacts;
enum { STEEL_CONTACTS_AUTO = 0, STEEL_CONTACTS_BUILT_IN = 1, STEEL_CONTACTS_PIPELINE = 2,
       STEEL_CONTACTS_COLORED = 3 /* packed colored propagation only */ };

typedef int32_t steel_friction_law;
enum { STEEL_FRICTION_PRESET = 0, STEEL_FRICTION_PATCH = 1, STEEL_FRICTION_POINT = 2,
       STEEL_FRICTION_BISECTION = 3, STEEL_FRICTION_BISECTION_DE_SAXCE = 4, STEEL_FRICTION_COULOMB_NEWTON = 5 };

typedef int32_t steel_solve_mode;
enum { STEEL_SOLVE_SERIAL = 0, STEEL_SOLVE_COLORED = 1 };

typedef int32_t steel_backend;
enum {
    STEEL_BACKEND_AUTO  = 0, /* Metal GPU when available, else CPU reference */
    STEEL_BACKEND_METAL = 1, /* Metal GPU (serial, batched, or colored) */
    STEEL_BACKEND_CPU   = 2  /* C/C++20 SteelRef CPU reference solver */
};

typedef struct steel_sim_desc {
    uint32_t struct_size;
    uint32_t worlds;     /* independent replicas of the model */
    float dt;            /* seconds per solver substep */
    uint32_t iterations; /* position iterations */
    uint32_t velocity_iterations;
    uint32_t max_rows_per_world;          /* constraint row capacity (0 = auto-size from model) */
    uint32_t max_contact_pairs_per_world; /* collision pipeline only (0 = auto-size from model) */
    /* Per-world constraint family budgets. All zero disables family caps; when any is nonzero,
       zero articulation/free_body default to 32/512 and zero propagation inherits their sum. */
    uint32_t articulation_constraint_max;
    uint32_t free_body_constraint_max;
    uint32_t propagation_constraint_max;
    steel_solve_mode solve_mode;
    steel_contact_response contact_response;
    steel_options_preset options_preset;
    steel_failure_policy failure_policy;
    steel_contacts contacts; /* contact pipeline, see steel_contacts */
    /* Per-world model parameters (domain randomization), each NULL for the
       model's own values. Arrays are world-major. */
    const float* link_mass_scale;  /* [worlds * links_per_world], > 0: scales mass and inertia */
    const float* link_friction;    /* [worlds * links_per_world], >= 0: replaces the link's friction */
    const float* drive_gain_scale; /* [worlds * dofs_per_world], >= 0: scales target_ke and target_kd */
    steel_friction_law friction_law;
    /* Booleans accept -1 to inherit the preset, 0 or 1 to override it.
       Float overrides use NaN to inherit the preset.
       Nesterov momentum supports both immediate schedules and colored propagation. */
    int32_t nesterov;
    int32_t sleeping;
    uint32_t sleep_steps; /* 0 inherits the preset. A positive count overrides its quiet time. */
    float sleep_linear_speed, sleep_angular_speed;
    float sleep_quiet_time;       /* seconds, NaN inherits. Mutually exclusive with positive sleep_steps. */
    float contact_hertz;          /* NaN inherits; otherwise finite, >= 0 (0 disables) */
    float contact_damping_ratio;  /* NaN inherits; otherwise finite, >= 0 */
    int32_t contact_warmstart;
    float contact_warmstart_decay; /* NaN inherits */
    int32_t contact_compliance;
    float contact_gap_gate, joint_limit_activation_gap; /* NaN inherits */
    int32_t fuse_joint_velocity_limits;                 /* -1 inherits */
    int32_t update_mass_matrix_interval; /* -1 inherits, otherwise at least 1 */
    int32_t body_pair_reduction;         /* -1 inherits, 0 disables, 1 enables */
    float body_pair_cell_size;           /* NaN inherits; positive cell width in metres */
    float speculative_contact_gap_max;   /* NaN inherits; nonnegative prediction distance in metres */
    uint32_t observables;                /* STEEL_OBSERVE_* mask, default zero */
    /* Serial pipeline manifold budget across all worlds. Zero selects automatic sizing.
       Exceeding the aggregate budget fails the batch. The per-world solver limit is independent. */
    uint32_t collision_pair_budget;
    /* Relative diagonal load of the factored mass matrix, H + load * diag(H). NaN inherits the
       preset's 0, which factors H itself, as Newton does. Finite, >= 0. */
    float mass_matrix_relative_load;
    int32_t pinch_blocks; /* -1 inherits, 0 disables, 1 enables */
    steel_backend backend; /* STEEL_BACKEND_AUTO (default), METAL, or CPU */
} steel_sim_desc;

/* Defaults: 1 world, dt 1/240, serial solve mode, auto contact response, default options,
   12 iterations, 0 velocity iterations, 64 rows, 16 contact pairs per world, strict failures,
   automatic contacts, no per-world parameters, all solver overrides inherited from preset. */
void steel_sim_desc_init(steel_sim_desc* desc);

/* Copies the model; the model handle may be destroyed afterwards. Compiles
   Metal shaders (cached per process), so the first sim takes a moment.
   Contacts come from the pipeline desc->contacts selects (the ground plane
   and the link shapes). link_friction replaces the friction of every shape
   of a link. Colored propagation requires automatic contacts, default serial
   capacities and strict failures. Colored immediate uses the same contacts,
   capacities and failure policies as serial immediate. */
steel_status steel_sim_create(const steel_model* model, const steel_sim_desc* desc, steel_sim** out);
/* As steel_sim_create, with an independent override for iterative loop and cable
   closure warm starting. -1 inherits the preset (the default is off), 0 lets
   contact_warmstart reuse raw closure rows, 1 transports
   physical loads with or without contact warm starts. Models with closures
   require immediate response when enabled. Direct solves have no iterative seed.
   The original entry point inherits the preset and keeps its ABI 10 descriptor. */
steel_status steel_sim_create_with_closure_warmstart(const steel_model* model, const steel_sim_desc* desc,
                                                   int32_t closure_warmstart, steel_sim** out);
/* Fails with STEEL_ERROR_CAPACITY if any world or the global entry has lost contacts or rows since
   it was last reset. Call after the steps have completed (it synchronizes). */
steel_status steel_sim_check_constraint_capacity(steel_sim* sim);
/* flags: one uint per world plus a final global entry, kept until the world is reset. */
steel_status steel_sim_constraint_overflow(steel_sim* sim, uint32_t* flags, uint32_t count);
void steel_sim_destroy(steel_sim* sim);

typedef struct steel_sim_info {
    uint32_t struct_size;
    uint32_t worlds;
    uint32_t coords_per_world; /* joint_q width */
    uint32_t dofs_per_world;   /* joint_qd and control width */
    uint32_t links_per_world;
    float dt;
    double time;                     /* simulated seconds since create/set_state */
    uint64_t substep_count;          /* substeps since create/set_state */
    uint32_t shapes_per_world;       /* collision shapes of the links */
    steel_contacts contact_pipeline; /* BUILT_IN, PIPELINE or COLORED */
    steel_contact_response contact_response; /* resolved IMMEDIATE or PROPAGATION */
} steel_sim_info;

steel_status steel_sim_get_info(const steel_sim* sim, steel_sim_info* out);

/* Names and layout of one link (model-wide index) and its joint. Name
   pointers belong to the model or sim and live as long as it does; ""
   when unnamed. Coordinate and dof ranges are within one world's rows of
   JOINT_Q and JOINT_QD / the inputs. */
typedef struct steel_link_info {
    uint32_t struct_size;
    const char* name;
    const char* joint_name;
    steel_joint_type joint_type;
    int32_t parent; /* model-wide link index, -1 = world */
    uint32_t articulation;
    uint32_t coord_start, coord_count;
    uint32_t dof_start, dof_count;
    uint32_t shape_count; /* collision shapes on this link */
    int32_t driven;       /* nonzero when target_ke or target_kd is nonzero */
    float limit_lower, limit_upper;
    float effort_limit;
} steel_link_info;

steel_status steel_model_get_link_info(const steel_model* model, uint32_t link, steel_link_info* out);
/* Maximum substeps between serial collision refreshes. */
steel_status steel_sim_set_contact_refresh_substeps(steel_sim* sim, uint32_t substeps);
steel_status steel_sim_get_link_info(const steel_sim* sim, uint32_t link, steel_link_info* out);

typedef int32_t steel_buffer_id;
enum {
    /* Floating root: JOINT_Q stores the body origin and orientation. JOINT_QD
       stores that body's COM velocity (m/s) then angular velocity (rad/s),
       both in world axes. The linear velocity differs from the origin velocity
       by omega cross the world-space vector from the origin to the COM. */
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
       quaternion (x, y, z, w), in the frame the link was authored in, as
       Newton's body_q: whatever the link's inertia tensor, and after
       steel_sim_set_body_mass_properties edits, the same pose reads the same
       in every world. Same layout as the renderer's pose buffers. */
    STEEL_BUFFER_BODY_ROTATION = 6,
    /* input [worlds, links_per_world, 6]: world force xyz [N] and torque xyz
       about the body centre of mass [N m]. Held until overwritten. */
    STEEL_BUFFER_BODY_WRENCH = 7,
    /* output [worlds, links_per_world, 6], only with STEEL_OBSERVE_BODY_PARENT_F:
       Newton's body_parent_f of the last substep, the wrench each link receives
       from its parent (or the world) through its joint. World force xyz [N],
       then torque xyz about the link's centre of mass [N m]. It is the inverse
       dynamics of the solved motion less gravity, BODY_WRENCH (except on
       kinematic links, as in Newton) and the solved contact forces on the
       link's subtree; drives, limits and joint torques act through the
       motion. A sleeping link keeps its last value. Resets and state writes
       zero it; branch and restore copy it with the state. */
    STEEL_BUFFER_BODY_PARENT_F = 8,
    STEEL_BUFFER_COUNT = 9
};

typedef int32_t steel_dtype;
enum { STEEL_DTYPE_FLOAT32 = 0 };

#define STEEL_MAX_DIMS 4

typedef struct steel_buffer {
    void* data;           /* CPU address of element 0 (includes byte_offset) */
    uint64_t byte_length; /* bytes covered by the view */
    void* mtl_buffer;     /* id<MTLBuffer>, unretained, valid for the sim's lifetime */
    uint64_t byte_offset; /* offset of element 0 in mtl_buffer */
    steel_dtype dtype;
    int32_t ndim;
    int64_t shape[STEEL_MAX_DIMS];
    int64_t strides[STEEL_MAX_DIMS]; /* in elements, C-contiguous */
    int32_t writable;                /* 1 for inputs, 0 for outputs */
} steel_buffer;

steel_status steel_sim_get_buffer(steel_sim* sim, steel_buffer_id id, steel_buffer* out);

/* Use a caller-owned device buffer as the source of one input for the next
   steel_sim_step only. That step copies [byte_offset, byte_offset + byte_length)
   of `mtl_buffer` (an id<MTLBuffer> on the sim's device) into the sim's input
   buffer on the GPU, inside the step's command buffer, then the binding is
   dropped. byte_length must equal the input buffer's byte length. The library
   retains the MTLBuffer until the binding is consumed or the sim is destroyed.
   The caller must finish all writes to that memory before calling step.
   A NULL mtl_buffer drops a pending binding for `id`. */
steel_status steel_sim_bind_device_input(
    steel_sim* sim, steel_buffer_id id, void* mtl_buffer, uint64_t byte_offset, uint64_t byte_length);

/* Advance every world by `substeps` solver substeps of dt, with inputs held
   constant, in one GPU submission. Blocks until the GPU has finished. World
   failures follow the failure policy; outputs show the state the step
   produced, failed worlds included. */
steel_status steel_sim_step(steel_sim* sim, uint32_t substeps);

/* Encode device-resident controls and observations on the solver's Metal
   command buffer (supported for both serial and colored solve modes).
   before runs at every substep, after each interval and only at that boundary.
   The zero-based index is relative to this call. End each encoder before
   returning. Do not commit, retain the command, or reenter the sim. Return 0
   on success; a nonzero result discards the unsubmitted command. Buffer views
   and context must remain valid until this synchronous call returns. */
typedef int32_t (*steel_metal_step_encoder)(void* context, void* command_buffer, uint32_t substep);
steel_status steel_sim_step_encoded(steel_sim* sim, uint32_t substeps, uint32_t interval,
                                    steel_metal_step_encoder before, steel_metal_step_encoder after, void* context);

/* steel_sim_step without waiting: the step is committed to the GPU and the
   call returns at once (pipelined submission; at most two steps are queued,
   a third waits for the oldest). Until steel_sim_synchronize the caller must
   not read outputs or write inputs: queued steps read the inputs when they
   execute. Per-step inputs therefore go through steel_sim_bind_device_input,
   whose copy is part of the step. Time and substep count advance at once;
   world failures are reported by the synchronization.
   Only supported on the Metal backend; returns STEEL_ERROR_UNSUPPORTED on CPU. */
steel_status steel_sim_step_async(steel_sim* sim, uint32_t substeps);

/* Wait for queued steps and report their outcome as steel_sim_step would
   (CAPACITY / NON_FINITE under the strict policy). Returns at once with
   STEEL_OK when nothing is queued. */
steel_status steel_sim_synchronize(steel_sim* sim);

/* Runtime gravity in m/s². Supply one xyz vector to broadcast, or one xyz
   vector per local world. Pending steps complete before the update. */
steel_status steel_sim_set_world_gravity(steel_sim* sim, const float* gravity_xyz, uint32_t vector_count);
/* Update one collider. link=-1 selects static colliders. slot selects among that link's
 * collision shapes. world=-1 updates all replicas. A shared static material updates globally. */
steel_status steel_sim_update_shape_material(steel_sim* sim, int32_t world, int32_t link, uint32_t slot,
                                             const float* friction, const float* restitution);
/* Change a joint's parent or child attachment transform. Null keeps the old value. */
steel_status steel_sim_update_link_frames(steel_sim* sim, int32_t world, uint32_t link, const steel_transform* parent,
                                          const steel_transform* child);
/* Each optional pointer supplies one new value for this joint DOF, in every world (-1)
 * or the selected world. Unspecified parameters retain their values. A nonpositive or
 * infinite effort removes the drive bound. */
steel_status steel_sim_update_joint_dof(steel_sim* sim, int32_t world, uint32_t dof, const float* armature,
                                        const float* stiffness, const float* damping, const float* effort,
                                        const float* friction);
/* Replace one link's mass and principal moments about its COM in its compiled principal axes.
 * world = -1 applies the edit to every independent replica. Keeps live state and time. */
steel_status steel_sim_set_body_inertia(steel_sim* sim, int32_t world, uint32_t link,
                                        float mass, const float principal_inertia[3]);
/* Replace one link's mass [kg] (> 0), centre of mass [m] in its link frame, and inertia [kg m²]: a
 * symmetric positive-definite 3x3 tensor about the COM in its link frame, row-major. NULL keeps the
 * current value; at least one is required. The link frame is the one the model was authored in
 * (steel_link_desc, or the file a model was loaded from). Like loading a model with these values, a
 * tensor turns the link's compiled body frame onto its principal axes: when they change, the link's
 * joint frames and COM follow (STEEL_BUFFER_BODY_ROTATION still reports the link frame), and the link
 * may carry a sphere, a capsule turned about its axis or no shape (UNSUPPORTED otherwise, and with
 * loop closures). world = -1 edits every replica. Keeps live state (joint_q, joint_qd; a free root's
 * linear velocity is its COM's) and time; clears the edited worlds' contact warm starts. With
 * update_mass_matrix_interval > 1 the edited worlds refresh their mass factor at the next step and
 * the others keep their schedule. The colored solver accepts a tensor with the link's current
 * principal axes and keeps the COM. */
steel_status steel_sim_set_body_mass_properties(steel_sim* sim, int32_t world, uint32_t link, const float* mass,
                                                const float com[3], const float inertia[9]);
steel_status steel_sim_set_gravity_at_world(steel_sim* sim, uint32_t world, const float gravity_xyz[3]);

/* Restore the masked worlds (mask; NULL = every world) to their reset state
   now, without advancing physics: joint_q and joint_qd from their reset
   templates, all solver history cleared, failure flags dropped. Outputs show
   the reset state when this returns. Time keeps counting. */
steel_status steel_sim_reset(steel_sim* sim, const uint8_t* mask, uint64_t count);

/* Newton's SolverSteel.reset(state, world_mask): clear the solver history of
   the masked worlds (mask; NULL = every world) and leave their state alone. */
steel_status steel_sim_reset_history(steel_sim* sim, const uint8_t* mask, uint64_t count);

/* Replace the state of every world, make it every world's reset template,
   and clear all solver history, failures, time and substep count. q has
   worlds*coords_per_world floats, qd worlds*dofs_per_world; qd may be NULL
   for zero velocity. */
steel_status steel_sim_set_state(steel_sim* sim, const float* q, uint64_t q_count, const float* qd, uint64_t qd_count);

/* Floats from the host, or from a Metal buffer on the sim's device. */
typedef struct steel_source {
    const float* host;    /* host floats, or NULL to read mtl_buffer */
    void* mtl_buffer;     /* id<MTLBuffer> when host is NULL; read on the GPU */
    uint64_t byte_offset; /* into mtl_buffer, a multiple of 4 */
    uint64_t count;       /* floats */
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
steel_status steel_sim_write_state(steel_sim* sim,
                                   steel_state_slot slot,
                                   const uint32_t* worlds,
                                   uint64_t world_count,
                                   const steel_source* q,
                                   const steel_source* qd);

/* Copy the complete state of world `source` (joint_q, joint_qd and all solver
   history: warm starts, friction anchors, staged contacts, row impulses,
   closure fracture, mass factor) to the listed
   worlds on the GPU. Under identical inputs they then step bitwise as the
   source does. A target equal to the source is ignored. Inputs and reset
   templates are not copied; a failed source makes its targets failed. */
steel_status steel_sim_branch(steel_sim* sim, uint32_t source, const uint32_t* targets, uint64_t count);

/* Capture the complete state (what branch copies) of the listed worlds
   (NULL = every world) into GPU memory owned by the returned handle. */
steel_status steel_sim_snapshot(steel_sim* sim, const uint32_t* worlds, uint64_t count, steel_snapshot** out);
/* Write a snapshot back: row i into worlds[i] (NULL = the worlds it was taken
   from). A one-world snapshot may be restored into any number of worlds.
   A restored world replays bitwise what followed the capture. The snapshot
   must come from this sim. Time keeps counting. */
steel_status steel_sim_restore(steel_sim* sim, const steel_snapshot* snapshot, const uint32_t* worlds, uint64_t count);
/* Number of worlds held by a snapshot (0 for NULL). */
uint64_t steel_snapshot_world_count(const steel_snapshot* snapshot);
void steel_snapshot_destroy(steel_snapshot* snapshot);

/* One reusable implicit endpoint tape per physics substep. */
typedef struct steel_backward_tape steel_backward_tape;
steel_status steel_backward_create(steel_sim* sim, steel_backward_tape** out);
/* HELD_INTERVAL preserves the hard contact cadence across a held control. */
enum { STEEL_BACKWARD_HELD_INTERVAL = 1 };
steel_status steel_backward_record_steps(steel_backward_tape* const* tapes, uint32_t count, int32_t flags, double* gpu_seconds);
steel_status steel_backward_step(steel_backward_tape* tape, uint32_t substeps, double* gpu_seconds);
/* Hard endpoints in chronological order. Seeds [2,worlds,dofs] hold pose tangent and velocity.
 * Output [count,5,worlds,dofs] holds pose tangent, velocity, position target, velocity target and joint torque.
 * gpu_seconds, if provided, receives one duration per step. */
steel_status steel_backward_apply_endpoint_sequence(steel_backward_tape* const* tapes, uint32_t count,
    const float* seeds, uint64_t total_dofs, float* output, double* gpu_seconds);
/* As above, also returns max residuals over executed passes, in [count,worlds,4] order:
 * projected normal and tangential speed (m/s), angular friction speed (rad/s),
 * and relative L2 residual of the equilibrated active adjoint system for the supplied seed.
 * A [count,worlds,5] buffer additionally receives 1 if any pass needed the roundoff allowance. */
steel_status steel_backward_apply_endpoint_sequence_with_residuals(steel_backward_tape* const* tapes,
    uint32_t count, const float* seeds, uint64_t total_dofs, float* output, double* gpu_seconds,
    float* residuals, uint64_t residual_float_count);
/* Same VJP with caller-synchronized Metal seeds; release the result with steel_backward_release_buffer. */
steel_status steel_backward_apply_endpoint_sequence_metal(steel_backward_tape* const* tapes, uint32_t count,
    void* seeds, uint64_t byte_offset, uint64_t total_dofs, void** result);
/* A cursor consumes unchanged intervals in reverse order, retaining contact impulse and anchor history.
 * Inputs contain the full incoming state cotangent at the interval end. Same output layout as above. */
typedef struct steel_backward_cursor steel_backward_cursor;
steel_status steel_backward_cursor_create(steel_backward_tape* const* tapes, uint32_t count, steel_backward_cursor** cursor);
/* Synchronous host buffers. Seeds [2,worlds,dofs], output [count,5,worlds,dofs]. */
steel_status steel_backward_cursor_apply_host(steel_backward_cursor* cursor, uint32_t start, uint32_t count,
    const float* seeds, uint64_t total_dofs, float* output);
steel_status steel_backward_cursor_apply_metal(steel_backward_cursor* cursor, uint32_t start, uint32_t count,
    void* seeds, uint64_t byte_offset, uint64_t total_dofs, void** result);
void steel_backward_cursor_destroy(steel_backward_cursor* cursor);
steel_status steel_backward_set_implicit_regularization(steel_backward_tape* tape, float regularization);
/* Retained read-only Metal buffers, valid until tape reuse. Release with steel_backward_release_buffer. */
enum { STEEL_BACKWARD_ROOT_QUATERNIONS, STEEL_BACKWARD_EXECUTED_RESPONSE };
steel_status steel_backward_recorded_buffer(steel_backward_tape* tape, uint32_t index, void** buffer);
void steel_backward_release_buffer(void* buffer);
void steel_backward_destroy(steel_backward_tape* tape);
steel_status steel_sim_serial_gpu_time(steel_sim* sim, double* seconds);

/* Per-world status bits. */
enum {
    STEEL_WORLD_FAILED = 1,          /* failed and not restored since */
    STEEL_WORLD_LAST_CAPACITY = 2,   /* rows overflowed during the last step */
    STEEL_WORLD_LAST_NON_FINITE = 4, /* state became non-finite during the last step */
    STEEL_WORLD_LAST_CONTACTS = 8    /* contacts were incomplete during the last step (more
                                        pairs than max_contact_pairs_per_world); its pairs
                                        were dropped in that substep */
};
/* out receives one status byte per world; count must equal worlds. */
enum {
    STEEL_OBSERVE_CONTACT_FORCE = 1u,
    /* Publishes STEEL_BUFFER_BODY_PARENT_F. Requires serial or colored immediate
       and a model without loop closures. steel_sim_create fails with
       STEEL_ERROR_UNSUPPORTED otherwise. */
    STEEL_OBSERVE_BODY_PARENT_F = 2u
};
typedef struct steel_contact_force {
    int32_t world, body_a, body_b, shape_a, shape_b;
    uint32_t feature;
    float point[3], normal[3], force[3], torque[3];
} steel_contact_force;

/* Snapshots of the last completed substep, in world axes. Query contact count with out=NULL. */
/* Write one wrench per supplied (world, shape_a, shape_b, feature) key, preserving input slots.
 * Each wrench is float force xyz followed by three zeros. Dropped, missing and unused slots are zero. */
steel_status steel_sim_get_indexed_contact_forces(steel_sim* sim, const int32_t* keys_xyzw,
                                                  uint64_t count, float* wrench);
steel_status steel_sim_get_contact_forces(steel_sim* sim, steel_contact_force* out, uint64_t capacity, uint64_t* count);
steel_status steel_sim_get_body_awake(steel_sim* sim, uint8_t* out, uint64_t count);

/* Runtime articulation/body activation (Newton PR #6127).
 * active holds one byte per articulation (nonzero = active, 0 = inactive). */
steel_status steel_sim_set_articulation_activity(steel_sim* sim, const uint8_t* active, uint64_t count);
steel_status steel_sim_set_body_active(steel_sim* sim, uint32_t body, uint8_t active);

steel_status steel_sim_get_world_status(const steel_sim* sim, uint8_t* out, uint64_t count);

typedef struct steel_memory_usage {
    uint64_t allocated_bytes;       /* Live Metal device.currentAllocatedSize */
    uint64_t recommended_max_bytes; /* Metal device.recommendedMaxWorkingSetSize */
    uint64_t sparse_resident_bytes; /* Physically mapped bytes across sparse buffers */
    uint64_t sparse_virtual_bytes;  /* Virtual address space reserved across sparse buffers */
    uint32_t mapped_rows_per_world; /* Currently mapped row capacity per world */
    uint32_t max_rows_per_world;    /* Virtual row capacity ceiling per world */
} steel_memory_usage;

steel_status steel_sim_memory_usage(const steel_sim* sim, steel_memory_usage* out);

/* ------------------------------------------------ heterogeneous batching --- */

typedef struct steel_bucket_info {
    uint32_t struct_size;
    uint32_t bucket_index;
    uint32_t world_count;
    uint32_t is_pure_homogeneous;
    uint32_t coords_per_world; /* 0 when heterogeneous CSR bucket */
    uint32_t dofs_per_world;   /* 0 when heterogeneous CSR bucket */
    uint32_t links_per_world;  /* 0 when heterogeneous CSR bucket */
    uint32_t total_coords;
    uint32_t total_dofs;
    uint32_t total_links;
} steel_bucket_info;

/* Create a heterogeneous multi-world simulation by combining `num_models` model handles,
   each replicated `counts[i]` times (`counts == NULL` means 1 copy of each model).
   Worlds are automatically partitioned into pure homogeneous buckets and size/capability-tiered
   heterogeneous CSR buckets sharing one Metal command queue, placement sparse heap pool, and
   deduplicated collision assets. `desc->worlds` is ignored and replaced by sum(counts). */
steel_status steel_sim_create_heterogeneous(
    const steel_model* const* models,
    const uint32_t* counts,
    uint32_t num_models,
    const steel_sim_desc* desc,
    steel_sim** out);

/* Nonzero when every world shares uniform coords/dofs/links widths (rectangular buffers). */
uint32_t steel_sim_is_homogeneous(const steel_sim* sim);

/* Per-world CSR offsets in original user world order (length `worlds + 1`).
   Any output pointer may be NULL to skip it. Works for both homogeneous and heterogeneous sims. */
steel_status steel_sim_world_offsets(
    const steel_sim* sim,
    uint32_t* coord_start,
    uint32_t* dof_start,
    uint32_t* body_start,
    uint32_t count);

/* Number of execution buckets (1 for homogeneous sims, >= 1 for heterogeneous batched sims). */
uint32_t steel_sim_bucket_count(const steel_sim* sim);

/* Metadata and optional original user world IDs (length `out->world_count`) of bucket `bucket_idx`. */
steel_status steel_sim_bucket_info(
    const steel_sim* sim,
    uint32_t bucket_idx,
    steel_bucket_info* out,
    uint32_t* world_ids,
    uint32_t world_ids_capacity);

/* Zero-copy Metal buffer view for a specific execution bucket: rectangular `[W_k, width]` for
   pure homogeneous buckets, ragged CSR `[total]` for heterogeneous CSR buckets. */
steel_status steel_sim_bucket_buffer(
    steel_sim* sim,
    uint32_t bucket_idx,
    steel_buffer_id id,
    steel_buffer* out);

/* Select whether per-bucket input views (enabled != 0) or unified input views (enabled == 0,
   default) supply controls when bucket and unified buffers are separate. When enabled != 0,
   stepping skips unified control scatter so writes to per-bucket control buffers are preserved;
   when enabled == 0, non-aliased per-bucket input views are read-only. */
steel_status steel_sim_set_bucket_inputs(steel_sim* sim, uint8_t enabled);

/* ----------------------------------------------------------- compilation --- */

typedef int32_t steel_compile_mode;
enum {
    STEEL_COMPILE_MODE_AUTO           = 0,
    STEEL_COMPILE_MODE_FULL_STEP      = 1,
    STEEL_COMPILE_MODE_DYNAMICS_STAGE = 2,
    STEEL_COMPILE_MODE_DISABLED       = 3
};

typedef int32_t steel_compile_strategy;
enum {
    STEEL_COMPILE_STRATEGY_FALLBACK_GENERAL = 0,
    STEEL_COMPILE_STRATEGY_FULL_STEP        = 1,
    STEEL_COMPILE_STRATEGY_DYNAMICS_STAGE   = 2,
    STEEL_COMPILE_STRATEGY_STAGED_DYNAMICS  = 3,
    STEEL_COMPILE_STRATEGY_CPU_BAKED        = 4
};

typedef int32_t steel_compile_cache_tier;
enum {
    STEEL_COMPILE_CACHE_NONE    = 0,
    STEEL_COMPILE_CACHE_MEMORY  = 1,
    STEEL_COMPILE_CACHE_ARCHIVE = 2,
    STEEL_COMPILE_CACHE_COLD    = 3
};

typedef struct steel_compile_options {
    uint32_t struct_size;
    steel_compile_mode mode;
    int32_t verify;             /* nonzero: run differential verification gate (default 1) */
    float verify_tolerance;     /* max abs error tolerance (default 2e-3f) */
    uint32_t verify_steps;      /* verification steps (default 2) */
    int32_t allow_fallback;     /* nonzero: fall back to general backend on verification failure/ineligibility (default 1) */
    int32_t loop_rolled_pgs;    /* nonzero: roll PGS loop in Metal full-step (default 1) */
    int32_t schedule_live_range;/* nonzero: live-range register scheduler (default 1) */
    const char* cache_dir;      /* optional UTF-8 directory path for persistent MTLBinaryArchive cache; NULL = default */
} steel_compile_options;
void steel_compile_options_init(steel_compile_options* options);

typedef struct steel_compile_report {
    uint32_t struct_size;
    steel_compile_strategy strategy;
    steel_compile_cache_tier cache_tier;
    steel_backend backend;
    uint32_t dofs_per_world;
    uint32_t world_count;
    double compile_ms;
    int32_t verification_passed;
    float max_error;
    int32_t injected;
    int32_t rolled_pgs;
} steel_compile_report;

/* Trace, compile, verify, and inject specialized solver kernels for `sim`.
   `options` may be NULL to use defaults from steel_compile_options_init.
   `out_report` may be NULL if the caller does not need diagnostic details. */
steel_status steel_sim_compile(steel_sim* sim, const steel_compile_options* options, steel_compile_report* out_report);

/* Remove any compiled kernel hooks and revert `sim` to the general solver. */
steel_status steel_sim_clear_compiled(steel_sim* sim);

/* Query the resolved active execution backend (STEEL_BACKEND_METAL or STEEL_BACKEND_CPU). */
steel_status steel_sim_get_backend(const steel_sim* sim, steel_backend* out_backend);

/* Query whether the most recent step executed a compiled/specialized kernel (nonzero = yes). */
steel_status steel_sim_last_step_used_compiled(const steel_sim* sim, int32_t* out_used);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_H */
