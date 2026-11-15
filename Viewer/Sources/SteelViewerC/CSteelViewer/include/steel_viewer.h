/*
 * steel_viewer.h: C ABI of the steel-metal viewer, for watching a simulation that another
 * runtime (Python) steps. libSteelViewerC.dylib, built from the Viewer package.
 *
 * The viewer runs in the caller's process and reads the simulator's body-pose buffers in place:
 * the MTLBuffers of libSteelC's STEEL_BUFFER_BODY_POSITION / BODY_ROTATION outputs (float4
 * positions, float4 (x, y, z, w) rotations, world-major), on the same Metal device. Nothing is
 * copied per frame. It needs to know only what each body looks like (steel_viewer_shape).
 *
 * Conventions follow steel.h: every fallible call returns a status, STEEL_VIEWER_OK is zero, and
 * steel_viewer_last_error_message() describes the last failure. Structs carry struct_size; fill it
 * with the matching *_init function. Right-handed, z up, metres, quaternions (x, y, z, w).
 *
 * Threads: macOS requires windows and their event loop on the main thread. Every function here
 * must be called on the process's main thread (Python's main thread); they fail otherwise.
 */
#ifndef STEEL_VIEWER_H
#define STEEL_VIEWER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STEEL_VIEWER_ABI_VERSION 1u

typedef int32_t steel_viewer_status;
enum {
    STEEL_VIEWER_OK = 0,
    STEEL_VIEWER_ERROR_INVALID_ARGUMENT = 1, /* bad description, buffer, thread or handle */
    STEEL_VIEWER_ERROR_RENDERING = 2,        /* Metal or the renderer failed */
    STEEL_VIEWER_ERROR_CALLBACK = 3          /* the step callback reported an error */
};

uint32_t steel_viewer_abi_version(void);
/* Message for the last failing call, or "" if none. Valid until the next failing call. */
const char* steel_viewer_last_error_message(void);

typedef int32_t steel_viewer_shape_kind;
enum {
    STEEL_VIEWER_BOX = 0,        /* size: full extents x, y, z */
    STEEL_VIEWER_SPHERE = 1,     /* size[0]: radius */
    STEEL_VIEWER_CAPSULE = 2,    /* size[0]: length between the cap centres (local z), size[1]: radius */
    STEEL_VIEWER_INERTIA_BOX = 3 /* size: principal inertia about the COM, mass: the body's mass;
                                      drawn as the box with that mass and inertia */
};

/* One shape attached to a body, in that body's frame. */
typedef struct steel_viewer_shape {
    uint32_t struct_size;
    int32_t body; /* per-world body index, 0 ..< bodies_per_world */
    steel_viewer_shape_kind kind;
    float size[3];
    float mass;        /* STEEL_VIEWER_INERTIA_BOX only */
    float position[3]; /* shape frame in the body frame */
    float rotation[4]; /* x, y, z, w */
    float color[3];    /* sRGB in 0...1 */
} steel_viewer_shape;

/* Defaults: body 0, a 0.1 m box, identity frame, grey. */
void steel_viewer_shape_init(steel_viewer_shape* shape);

typedef struct steel_viewer_desc {
    uint32_t struct_size;
    uint32_t worlds;
    uint32_t bodies_per_world;
    /* id<MTLBuffer>s holding worlds * bodies_per_world float4 entries each, from byte offset 0.
       They must stay alive and on one device while the viewer exists. */
    void* body_positions;
    void* body_rotations;
    const steel_viewer_shape* shapes;
    uint32_t shape_count;
    int32_t has_camera; /* nonzero: look from camera_eye at camera_target */
    float camera_eye[3];
    float camera_target[3];
    int32_t shows_ground; /* nonzero: draw the ground plane z = 0 */
    float world_spacing;  /* grid spacing of batched worlds, m; 0 = fitted */
} steel_viewer_desc;

/* Defaults: 1 world, no shapes, fitted camera, ground shown. */
void steel_viewer_desc_init(steel_viewer_desc* desc);

typedef struct steel_viewer steel_viewer;

/* Called on the main thread before a frame is drawn, to advance the simulation once (for example
   one Sim.step). Return 1 to continue, 0 when finished (the window closes), or -1 on error
   (the run stops with STEEL_VIEWER_ERROR_CALLBACK). Write the simulated time to *time. */
typedef int32_t (*steel_viewer_step_fn)(void* user, double* time);

steel_viewer_status steel_viewer_create(const steel_viewer_desc* desc, steel_viewer** out);
void steel_viewer_destroy(steel_viewer* viewer);

/* Opens a window and runs the event loop until the window is closed or `step` returns 0.
   While playing, `step` runs once per drawn frame; the window's controls pause, single-step and
   move the camera. Blocks. */
steel_viewer_status
steel_viewer_run(steel_viewer* viewer, const char* title, steel_viewer_step_fn step, void* user, int32_t start_paused);

/* Headless: calls `step` `frames` times, then renders the result to a PNG at `path`. */
steel_viewer_status steel_viewer_render_png(steel_viewer* viewer,
                                            const char* path,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t frames,
                                            steel_viewer_step_fn step,
                                            void* user);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_VIEWER_H */
