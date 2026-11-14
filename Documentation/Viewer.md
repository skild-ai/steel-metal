# Viewer

`Viewer/` is a nested Swift package, and the one place where steel-metal's simulation meets
metal-sim-renderer (a separate repository, library `MetalSimRenderer`). The root package stays
simulation-only: nothing in it imports the renderer.

```bash
swift run -c release --package-path Viewer steel-viewer demo robotdrop
```

The renderer is found as a sibling checkout (`../../metal-sim-renderer` from `Viewer/`). This
becomes a URL dependency once the renderer has a remote. In a git worktree whose folder is not a
sibling of the renderer, or is not named `steel-metal`, set `METAL_SIM_RENDERER_PATH` and
`STEEL_METAL_PATH` (absolute paths; SwiftPM names a path dependency after its folder, and a root
folder named `viewer` would collide with this package's name).

## steel-viewer

```bash
steel-viewer list                       # the demo catalogue
steel-viewer demo <name> [options]      # a demo from SteelDemos, with its default controller
steel-viewer urdf <file> [options]      # a URDF robot (SteelAssets)
steel-viewer mjcf <file> [options]      # a MuJoCo MJCF model
steel-viewer usd <file.usda> [options]  # the UsdPhysics subset of a USDA layer
steel-viewer scene <folder> [options]   # a Newton scene folder (scene.json + scene.bin), optional interop
```

File commands come from a loader registry (`ContentLoaders`): `urdf`, `mjcf` and `usd` are built
into `SteelViewer`; `scene` lives in the `SteelViewerNewton` target, which the executable registers
at start-up, so `SteelViewer` itself does not depend on the Newton interop
(Documentation/Assets.md, "Newton scene folders").

| Option | Meaning |
| --- | --- |
| `--backend <b>`, `--mode <m>` | `cpu` or `metal-<mode>` for every `FPGSGPUSolveMode` (generated from the enum, like `steel-demo`); default `metal-serial` |
| `--paused` | Open paused |
| `--no-controller` | Do not run the demo's default controller, or a scene's baked-target playback |
| `--worlds <n>` | Batched copies in one model, drawn on a grid (presentation offsets only): demos through `FPGSSceneCompiler`, files through `SceneDescription.replicated(worlds:)` |
| `--fixed`, `--floating` | Files: weld the root to the world or put it on a free joint (URDF: fixed by default; MJCF: as authored) |
| `--scale`, `--dt`, `--substeps`, `--iterations`, `--velocity-iterations`, `--param key=value` | Demos: as in `steel-demo` |
| `--headless --frames <n> --output <path> [--size WxH]` | No window: simulate `n` frames, write the last one to `path.png`, or every frame (`frame_0000.png` is the initial state) to a directory |

Loaded files keep their own timing and solver settings. They are compiled leniently: what the
solver cannot represent exactly is approximated and printed as a note, after the importer's report
of what it ignored or converted (Documentation/Assets.md). Scenes whose geometry needs it take
their contacts from SteelCollision's producer, fresh every substep.

Window: left drag on a body pulls it with the mouse spring (below), left drag elsewhere orbits,
right or shift drag pans, scroll or pinch zooms. Space plays and
pauses, the right arrow steps one frame, R resets the simulation, C resets the camera, and a
segmented control sets the speed (0.1x to 4x real time). The HUD shows the scene, backend and
worlds, simulated time and frame, wall-clock ms per solver step, GPU ms per step on Metal, and the
real-time factor of stepping alone (how much faster than real time the solver could run).

## Structure

```
Viewer/
  SteelViewerRender   drawing, no solver: VisualScene, RenderScene (-> GPUSimPoseScene), Player,
                      ExternalPlayer, ViewerStage (GPUSimRendererSource), OrbitCamera, the window
                      (AppKit + SwiftUI), HeadlessCapture
  SteelViewer         SimulationSession, SimulationContent (demos, scene descriptions, imported
                      assets), ContentLoaders, the mapping of PhysicsScene and SceneDescription to
                      VisualScene, SessionPlayer, ViewerArguments; re-exports SteelViewerRender
  SteelViewerNewton   `steel-viewer scene`: Newton scene folders through SteelNewtonScene
  Examples/ArmPushBox `arm-push-box`: a URDF arm scripted by joint name pushing a box
  steel-viewer        the command line (thin)
  SteelViewerC        libSteelViewerC.dylib, the C ABI of the Python hook (steel_viewer.h)
```

- **`SimulationSession`** is the testable core: content (model, initial state, options, capacity,
  frame timing, control period, controller, visuals) + a `DemoSolver` backend + a clock. `step`
  advances whole frames, running the controller every `controlSubsteps` substeps; on a row-capacity
  overflow it rebuilds the solver with more rows from the pre-step state and retries, like the
  headless runner. It never draws. Demos are compiled through `DemoSetup` and stepped through
  `DemoSolver`, the same types `DemoRunner` uses.
- **`VisualScene`** says what to draw, in solver body order and body frames, without the renderer.
  From a `PhysicsScene`: every rendered collider (static ones in the world), rigid meshes, a body's
  own shape when it has neither; the demos' ground slab becomes the renderer's ground plane;
  convex-hull colliders are drawn as their analytic shape. From a `SceneDescription` (imported
  files and scene folders alike): its visuals (meshes, shapes, colors), and for bodies without
  visuals their visible collision shapes in their colors; bodies with neither as their inertia box;
  a z = 0 plane as the ground, other planes as 2.4 m tiles; the description's camera as the view.
  Visuals are moved into the solver's principal-axis body frames, so the renderer gets solver poses
  as is.
- **`RenderScene`** builds the `GPUSimPoseScene`: primitives and meshes per body, world-fixed meshes
  on one identity "anchor" body (the renderer attaches meshes to bodies only), batched worlds on a
  centred grid through `worldOffsets`, and a camera that frames every world.
- **Players** advance the simulation between frames: `SessionPlayer` paces a session in real time
  (at most 8 frames per draw; a slow solver falls behind instead of stalling the display),
  `ExternalPlayer` calls an external step function once per frame (the Python hook).
  `ViewerStage` is the renderer's `GPUSimRendererSource`: before every frame, window or headless,
  it lets the player advance.

### Where poses come from

The session's poses are CPU arrays: after each frame the session downloads `q`/`qd` and runs
forward kinematics on the CPU (`FPGSCPUSolver.worldPoses`), and `RenderScene` copies them into the
pose scene (`setPoses(packedPositions:packedRotations:)`). `FPGSMetalSolver` keeps its body
transforms in an internal, interleaved buffer and has no public pose publication, so a zero-copy
path is not possible for demos and scene folders today (see the requests below).

The Python hook is zero-copy: the C ABI now publishes body poses into shared `float4` buffers on
the GPU (`STEEL_BUFFER_BODY_POSITION` / `BODY_ROTATION`), and the viewer binds them
(`bindPoseBuffers`) and only marks them changed after each step.

## Mouse spring

Dragging a body pulls the grabbed point towards the pointer, which moves in the plane through the
grab point facing the camera. Picking casts the pointer's ray against the body-attached shapes of
every world (boxes and spheres exactly, capsules as swept spheres, tori and meshes by their
bounding spheres). The spring is `FPGSCPUSolver.applyPointSpring`: a damped point spring at the
grab point mapped to joint-space forces (J^T f), re-evaluated before every solver substep while a
body is held, from the host state. Its gains are avbd-metal's explicit-spring stability bounds for
the grabbed body's mass m and the substep dt: k = min(50 max(1, m), 0.2 m / dt^2),
c = min(8 max(1, m), 0.5 m / dt). The forces are added to `appliedTau` on top of the
controller's and removed again before the next substep.

It works on every backend: on Metal the session downloads the state each substep while dragging,
computes the forces on the CPU and uploads them with `uploadControls`, which is what avbd-metal's
app did. That costs one command buffer per substep while a body is held. steel-webgpu instead
applies the pull as an impulse sized by the grab point's effective mass inside the solve; a GPU
version needs the solver change listed below. Which bodies may be dragged follows the scene
format's `mouse_drag` (`false`: none; absent or `true`: free bodies and articulations without
drives; `"all"`: everything); demos allow every dynamic body. The Python hook has no mouse spring.

## The Python hook

```python
import steel_metal as sm
from steel_metal import viewer

sim = sm.Sim(sm.pendulum_chain(4), worlds=16, dt=1/240, substeps=4)
viewer.show(sim)                               # sim.step() every frame until the window closes

def control():                                 # any loop body: numpy, MLX, a planner
    sim.step(joint_torque=-2.0 * sim.joint_qd.numpy())
    return sim.time < 10.0                     # False closes the window
viewer.Viewer(sim).run(control)

viewer.Viewer(sim).render_png("frame.png", frames=120)   # headless, for scripts and CI
```

Build it with `swift build -c release --package-path Viewer --product SteelViewerC` (next to
`swift build -c release --product SteelC` for the simulator). `Viewer(sim, shapes=None, camera=None,
ground=None, spacing=0)`: shapes are `viewer.Shape(link, "box" | "sphere" | "capsule", size,
pose, color)`. By default the links' collision shapes are drawn (`viewer.collision_shapes(sim)`:
spheres, boxes and capsules exactly, a torus as a ring of 16 spheres, a convex hull as its
bounding box), or, for a model without shapes, every link as the box with its mass and inertia.
The ground plane is drawn when the model has one.

### Mechanism, and why

Two designs were possible: (a) the viewer in the Python process, as a second dylib with a C ABI
that receives the scene description and the simulator's pose buffers and runs a blocking loop on
the main thread; (b) a separate `steel-viewer` process fed over shared memory or a socket.

This is (a), for these reasons:

- **Zero copy.** In one process the viewer reads the simulator's own `MTLBuffer`s on the GPU. A
  second process cannot share an `MTLBuffer`; it would need IOSurface-backed shared memory and a
  copy kernel, or a socket and a copy per frame, plus a protocol for the scene description.
- **Synchronization for free.** The step callback runs on the main thread between draws, and
  `Sim.step` returns only after the GPU has finished, so the renderer never reads a buffer the
  solver is writing. Two processes would need a frame handshake.
- **One code path.** The hook reuses the window, players, stage and pose scene of `steel-viewer`;
  only `ExternalPlayer` and a thin C layer are specific to it.
- **Lifetime is simple.** The viewer holds the `Sim`; there is no child process to start, find,
  version-match or clean up.

The cost of (a) is that `run` owns the main thread and blocks, as macOS requires for windows: the
Python loop moves into the step callback (or the script renders headless). Jupyter kernels and
background threads cannot open the window; (b) would allow that and remains possible later on top
of the same `ExternalPlayer`. To keep the process tidy, the hook links only `SteelViewerRender`
(no solver), so the solver's Swift modules are not loaded twice next to `libSteelC`.

Errors: an exception in the step callback stops the loop, closes the window and is re-raised by
`run` / `render_png`; invalid shapes or buffers raise `InvalidArgumentError`.

## Tests

`swift test --package-path Viewer` (headless; needs a Metal device; the scene-folder tests are in
`SteelViewerNewtonTests`): sessions step, reset, run
controllers and baked targets, reject bad content; demo and scene-folder mappings have the expected
shapes, anchors and grid; picking and the mouse spring (holds against gravity and lets go on
every backend; drag policies); headless renders of `pyramid`, `robotdrop` and the `floating_base` scene
folder are not blank and change between frame 0 and a later frame; URDF and MJCF loaders replicate
worlds, draw visuals and mesh feet and step; the scripted arm moves the box; a red probe sphere's pixels are
centred within 2.5 px of where the camera projects the solver's pose; the command line, HUD text,
camera gestures and the external player. The window itself is not unit tested. Python:
`tests/test_viewer.py` renders a live `Sim` headless and checks callback stops and errors.

## Requests to other components

For the solver (`SteelMetal`):

1. A public, persistent body-pose publication for `FPGSMetalSolver`: write each body's world
   pose into caller-provided `float4` position and rotation buffers at the end of `run` (the
   resident solver's `FPGSDeviceMotionPublication` already does exactly this; it is internal).
   The viewer would then bind them and stop copying poses through the CPU.
2. `FPGSResidentSolver.readDeviceState` re-reports the diagnostics of the last failed run, because
   it validates `bRunDiagnostics` without clearing them first; after a failure plus `upload`, an
   observation-only command throws the old error. The C layer works around it (reset-state poses
   come from CPU forward kinematics). Clearing the diagnostics at the start of `readDeviceState`
   would fix it.
3. A GPU mouse spring: an optional per-world point-spring record (body, local anchor, target,
   stiffness, damping, or steel-webgpu's effective-mass impulse) that `FPGSMetalSolver.run` applies
   at every substep inside its command buffer. The viewer's CPU path then would not need a
   command buffer per substep while dragging.
4. The planner capabilities in Documentation/Control.md (per-world state writes, copying a world
   with its solver history, snapshot and restore).

For the renderer (`MetalSimRenderer`): world-fixed meshes (`Mesh.body == nil`), so the viewer
would not need an anchor body; and a public `rendererWillDrawFrame`-style hook that does not
require adopting `GPUSimRendererSource` would be a convenience, not a need.
