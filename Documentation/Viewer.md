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
steel-viewer gallery <directory>        # the scene folders a directory's index.json lists, as cards
```

File commands come from a loader registry (`ContentLoaders`): `urdf`, `mjcf` and `usd` are built
into `SteelViewer`; `scene` lives in the `SteelViewerNewton` target, which the executable registers
at start-up, so `SteelViewer` itself does not depend on the Newton interop
(Documentation/Assets.md, "Newton scene folders").

| Option | Meaning |
| --- | --- |
| `--mode <m>` | `serial` (default) or `colored`. `colored` is the colored step (Documentation/Colored.md): one world, on Metal, for files and scene folders (`steel-viewer scene <folder> --mode colored`, `steel-viewer urdf <file> --mode colored`); demos have no scene description and run serial only |
| `--backend <b>` | `cpu` or `metal`; default `metal`. What runs the serial solver. It packs the folder itself, so the limits of the model-based solvers do not apply there |
| `--paused` | Open paused |
| `--no-controller` | Do not run the demo's default controller, or a scene's baked-target playback |
| `--worlds <n>` | Batched copies in one model, drawn on a grid (presentation offsets only): demos through `SteelSceneCompiler`, files through `SceneDescription.replicated(worlds:)` |
| `--fixed`, `--floating` | Files: weld the root to the world or put it on a free joint (URDF: fixed by default; MJCF: as authored) |
| `--scale`, `--dt`, `--substeps`, `--iterations`, `--velocity-iterations`, `--param key=value` | Demos: as in `steel-demo` |
| `--headless --frames <n> --output <path> [--size WxH]` | No window: simulate `n` frames, write the last one to `path.png`, or every frame (`frame_0000.png` is the initial state) to a directory |
| `--quit-after <s>` | Close the window after `s` seconds (for `xctrace record --launch`) |
| `--capture-gputrace <path.gputrace> [--capture-frames <n>]` | After 3 s, capture the next `n` drawn frames (default 1) of the window, renderer and simulation command buffers alike, into a GPU trace document for Xcode (see Diagnostics) |

Loaded files keep their own timing and solver settings. They are compiled leniently: what the
solver cannot represent exactly is approximated and printed as a note, after the importer's report
of what it ignored or converted (Documentation/Assets.md). Scenes whose geometry needs it take
their contacts from SteelCollision's producer, fresh every substep.

Window: the mouse works as in the WebGPU viewer. A left press on a body the mouse spring may pull
grabs it, whatever the modifiers, and dragging pulls it (below); the pointer is an open hand over
such a body and a closed hand while pulling. Otherwise the camera follows three.js's
`OrbitControls` as the WebGPU viewer sets it up (`OrbitCamera`): left drag orbits (a drag across
the view's height turns a full circle; the camera stays at least 0.03 rad above the floor), right
drag pans (the point under the pointer follows it), middle drag dollies, and shift, control or
command swaps orbit and pan. Scrolling dollies by 5% per 100 pixels (`WheelEvent.deltaY`: trackpad
points, or 16 per wheel line); a pinch dollies as Chrome's control-wheel does (-100 ln(1 + m)
pixels, times 10). The HUD says "Drag an object to pull it; scroll while dragging to change depth."
whenever some body can be pulled. Space plays and pauses, the right arrow steps one frame, R resets
the simulation, C resets the camera, S shows the settings panel, and a segmented control sets the
speed (0.1x to 4x real time).

Scene folders are seen through the WebGPU viewer's 40 degree lens, from the scene's camera or,
when it has none, from the WebGPU viewer's `DEFAULT_CAMERA` (eye (1.25, -1.6, 1.25), target
(0.1, 0.05, 0.15)); other content keeps the renderer's 50 degree lens and, without a camera of
its own, a view fitted to its bounds. The scene's first upward-facing static plane is drawn as the
renderer's ground: the same 1 m checker (sRGB 237, 237, 240 and 158, 168, 184) the WebGPU viewer
draws on every plane. The renderer's ground lies at z = 0, so a floor at another height (most
tabletop scenes put it at -0.75 or -0.8 m) is shown by drawing everything, camera included,
lowered by that height (`RenderScene.floorOffset`); the simulation, picking and the spring keep the
scene's own frame. Visual meshes with a texture (`visuals[].mesh.texture`, with UVs) show it, as
the WebGPU viewer's `bodyMaterial` does: the image (sRGB, mipmapped, repeating) times the visual's
color, roughness 0.45. The renderer takes its textures when it is made (`SceneTextures`, the
material library), so rebuilds from the settings panel reuse the stage's; an image that cannot be
loaded, or UVs that do not match the mesh, fail the load.

The HUD shows the work per frame, never an interval that includes waiting for the display:

```
box_turn  ·  metal
solver: metal, immediate response, producer contacts in the resident loop
t 2.00 s  ·  frame 120
sim 2.4 ms (4 substeps)  ·  render 2.8 ms  ·  total 5.2 ms  ·  behind real time
render: Fast raster, 100%, edge AA, shadow map; off: GTAO, contact shadows
3 notes from loading (see Settings)
```

`sim` is the wall-clock time to step one frame (all its substeps), `render` the renderer's time for
one drawn frame (CPU encoding plus GPU execution), `total` their sum. "behind real time" appears
while playing when the simulation advances more than 5% slower than the requested speed (measured
over half-second windows). Notes from loading (approximations, ignored elements) are counted here
and listed in the settings panel.

Nothing is substituted silently. The `solver:` and `render:` lines name the path actually running,
including the automatic choices: where contacts come from (the built-in narrow phase, the
producer inside the resident loop, or the producer fed from the host every substep for scenes the
resident loop does not take) and which render passes are on. Things the session does on its own
are listed under them: a row-capacity overflow rebuilds the solver with more rows from the frame's
start state (history cleared) and says so. A settings change that cannot be applied is refused
with the reason, and the previous settings stay; one that rebuilds the solver (including an
iteration change on the resident loop, which fixes its options at creation) says so in the panel.
Headless capture differs from the window on purpose and is documented: it steps on the calling
thread, takes poses from forward kinematics of the host state, and draws at the renderer's reference
quality (GTAO and contact shadows on), so its images are unchanged.

### Scene gallery

```bash
steel-viewer gallery ../steel-webgpu/assets/scenes
```

The WebGPU viewer's gallery in the Metal viewer: the scenes of `<directory>/index.json` (the file
the WebGPU gallery and scene picker read, written by steel-webgpu's `tools/scenes.py` with curated
titles, categories and short descriptions) as cards, grouped by category in index order, with the
same colours, spacing and monospaced type (`galleryStyles.ts`). A card shows the scene's initial
state, its title, and its short description (the full one on hover). Folders the index does not list
are not shown; the gallery takes no options.

Clicking a card opens the scene on the colored step in the same window, with its own settings
and baked targets; the folder is read, packed and compiled off the main thread while "Loading
scene..." shows. Menu (first in the control bar) brings the cards back with the scene paused and its
card outlined; Close, Escape or the scene's own card return to it, playing again if it was. Picking
another card stops the open scene.

Thumbnails are rendered, not shipped (the WebGPU gallery renders its previews live too): each is
`steel-viewer scene <folder> --mode colored --headless --frames 0 --size 720x450`, run as a
child process one scene at a time, cards that came into view first, and paused while a scene is
open. They are cached in `~/Library/Caches/steel-viewer/thumbnails/<directory>-<hash>/` and used
while newer than the scene's `scene.json` and `scene.bin`; delete that folder to render them again
(for example after a renderer change). A separate process keeps the window responsive and confines
a scene that stops its process (the colored step stops on a capacity overflow) to its own card.
Nothing is substituted: a thumbnail that cannot be rendered shows the reason on its card, and a
scene that cannot be opened shows the reason above the cards.

### Settings panel

The panel (S, or the slider button) edits a `SimulationSettings` value that the session applies
between two frames (`SimulationSession.apply`); it is testable without a window.

| Setting | Effect |
| --- | --- |
| Substeps per frame (multiples of the control period), iterations, velocity iterations | from the next frame |
| Backend (CPU, Metal), articulated contact response (immediate, propagation), options preset (as loaded, Newton `SolverSteel`), gravity scale | rebuild the solver from the current state: positions and velocities kept, warm starts cleared |
| Worlds, demo contact source (automatic, built-in, producer), collision shapes instead of visuals | rebuild the scene: the simulation starts over |
| Resolution (50, 75, 100% of the backing pixels), edge antialiasing (off: 4x MSAA), ground, GTAO, contact shadows | the next drawn frame |

Refused changes (for example propagation with loop closures) are shown in red and leave the
previous settings in effect.

## Structure

```
Viewer/
  SteelViewerRender   drawing, no solver: VisualScene, RenderScene (-> GPUSimPoseScene), Player,
                      ExternalPlayer, ViewerStage (GPUSimRendererSource), OrbitCamera, the window
                      (AppKit + SwiftUI), HeadlessCapture
  SteelViewer         SimulationSession, SimulationContent (demos, scene descriptions, imported
                      assets), ContentLoaders, the mapping of PhysicsScene and SceneDescription to
                      VisualScene, SessionPlayer, ViewerArguments, the scene gallery (SceneIndex,
                      SceneGallery, SceneGalleryView, GalleryThumbnails); re-exports SteelViewerRender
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
  the first upward-facing static plane as the ground at its height, other planes as 2.4 m tiles;
  textured visuals with their images; the description's camera as the view.
  Visuals are moved into the solver's principal-axis body frames, so the renderer gets solver poses
  as is.
- **`RenderScene`** builds the `GPUSimPoseScene`: primitives and meshes per body, world-fixed meshes
  on one identity "anchor" body (the renderer attaches meshes to bodies only), batched worlds on a
  centred grid through `worldOffsets`, and a camera that frames every world.
- **Players** advance the simulation and keep the pose scene current: `ConcurrentSessionPlayer`
  (the window) runs the session on a thread of its own, `SessionPlayer` (headless capture, tests)
  steps it inside the draw callback, at most 8 frames per draw, and `ExternalPlayer` calls an
  external step function once per frame (the Python hook). `ViewerStage` is the renderer's
  `GPUSimRendererSource`: before every frame, window or headless, it lets the player advance.

### Threading model

In the window the simulation does not run on the main thread. A `SimulationRunner` owns the
session on a dedicated thread: it steps one frame whenever wall-clock time times the speed owes
one (when the solver is slower, it steps back to back, drops lag beyond 0.1 s and reports the
real-time factor it achieves), runs the controller and the mouse spring there on the state they
step from, and after each frame publishes the body poses into a free slot of a three-slot
`PoseRing`. The main thread only draws: before each frame it takes the latest completed slot,
binds it to the pose scene (which snapshots it when the frame is encoded, so neither side ever
waits for the other), and sends commands (play, pause, single step, reset, speed, grab and drag,
settings) that the runner carries out in order between frames; pause stops the clock, a single
step advances exactly one frame, and reset returns to the initial state before anything else
runs. Headless capture keeps the synchronous `SessionPlayer`, so its images are unchanged, and the
Python hook keeps `ExternalPlayer` on the main thread.

### Where poses come from

In the window, the session writes poses straight into the ring's shared buffers: the resident
solver's own pose buffers (fresh after every run), `SteelBodyPosePublisher` for the Metal solver
(one small command after the frame), or forward kinematics on the CPU backend
(`DemoSolver.publishPoses(into:)`). There is no state download for the poses and no CPU forward
kinematics on Metal. The host still copies `q`/`qd` (about 0.01 ms) once per frame, because
row-capacity regrowth restarts from the state before the failing frame; controllers and the mouse
spring read the same host state. Headless capture and tests draw poses from forward kinematics of
the host state, as before.

The renderer's pose scene snapshots the bound buffers into a frame-owned ring when it encodes a
frame (metal-sim-renderer), so frames pipeline: the draw call does not wait for the GPU, and the
simulation may rewrite a slot as soon as the frame that showed it has been encoded.

The Python hook is zero-copy: the C ABI publishes body poses into shared `float4` buffers on the
GPU (`STEEL_BUFFER_BODY_POSITION` / `BODY_ROTATION`), and the viewer binds them
(`bindPoseBuffers`) and only marks them changed after each step.

### Rendering budget

Fast rendering (the default) stays under 3 ms per frame, CPU encoding plus GPU, at the window's
default size (2560x1600 backing pixels) on an M5. Measured per pass with Metal System Trace on the
live window (GPU ms per frame, the solver running concurrently):

| Scene | Pose instances | Shadow map | Main PBR pass | Edge AA | Frame | Before (old defaults) |
| --- | --- | --- | --- | --- | --- | --- |
| box_turn | 0.00 | 0.67 | 1.69 | 0.58 | 2.8 | 5.3 |
| hand_stairs | 0.00 | 0.14 | 2.25 | 0.49 | 2.8 | 8.4 |
| toaster | 0.00 | 0.44 | 0.75 | 0.28 | 1.4 | 2.8 |
| jenga | 0.00 | 0.44 | 1.31 | 0.79 | 2.4 | |
| robotdrop | 0.01 | 0.08 | 1.13 | 0.32 | 1.5 | 5.5 |

CPU encoding is 0.1 to 0.3 ms per frame. GTAO (about 5.6 ms: its depth, back faces, AO, spatial and
visibility passes) and contact shadows (0.75 ms plus the 0.13 ms surface prepass either needs) are
off by default and can be switched on in the settings panel. The view draws at MTKView's default
60 frames per second.

### Diagnostics

- `STEEL_VIEWER_PROFILE=<seconds>`: the window measures itself for that long after a two-second
  warm-up, closes, and prints per drawn frame the display interval (mean and percentiles), the
  achieved real-time factor, solver stepping, pose transfer, the renderer's draw call, drawable
  acquisition and the frame's GPU time.
- `STEEL_VIEWER_RENDER=ao=1,contact=1,aa=0,scale=0.5,ground=0` overrides the render quality at
  start.
- Metal System Trace of the live window:
  `xcrun xctrace record --template 'Metal System Trace' --launch -- steel-viewer demo robotdrop --quit-after 8`.
  It shows every command buffer and encoder with its GPU interval; GPU performance counters are
  not available on this machine (the template reports the counter profile as unsupported).
- `--capture-gputrace frame.gputrace` writes one steady-state frame (renderer and simulation
  command buffers on the device) for Xcode's GPU debugger: open the file in Xcode, choose
  Performance for per-pass and per-shader cost. The renderer's command buffer is labelled
  "GPU Sim render frame" and wraps its passes in a "Frame N: WxH" debug group; every pass is
  labelled.

## Mouse spring

Dragging a body pulls the grabbed point towards the pointer, which moves in the plane through the
grab point facing the camera (`PointerPull`, after the WebGPU viewer's `DragPull`); scrolling or
pinching while pulling moves that plane towards the camera or away from it by 0.5 mm per wheel
pixel, and the camera does not move until the button is released. Picking casts the pointer's ray
against the body-attached shapes of every world, on the poses on screen: boxes, spheres, capsules
and meshes (triangle by triangle) exactly, tori by sphere tracing. Bodies that may not be pulled,
and world-fixed geometry, neither count nor hide a pullable body behind them, as in the WebGPU
viewer. While a body is held the view draws the WebGPU viewer's drag marks over the scene: a
one-pixel amber (#ffd54f) line from the grab point, where the body is drawn, to the target, and a
dot of 6 mm radius at the target. Headless captures (`HeadlessCapture.image()`, and every PNG it
writes) carry the same marks. The spring is `SteelCPUSolver.applyPointSpring`: a damped point spring at the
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
shapes, anchors and grid; picking (meshes and tori exactly, unpullable bodies skipped), the pull
(drag plane facing the camera, wheel depth) and the mouse spring (holds against gravity and lets go
on every backend; drag policies); on the colored step, a pull through the pointer moves the body
and the captured image carries the drag line and dot; scene folders open with the WebGPU camera; headless renders of `pyramid`, `robotdrop` and the `floating_base` scene
folder are not blank and change between frame 0 and a later frame; URDF and MJCF loaders replicate
worlds, draw visuals and mesh feet and step; the scripted arm moves the box; a red probe sphere's pixels are
centred within 2.5 px of where the camera projects the solver's pose; the command line, HUD text,
camera gestures as OrbitControls makes them (rates, limits, button and modifier mapping, wheel and
pinch deltas, panning that follows the pointer) and the external player; the concurrent player (a single step is exactly one frame,
a paused scene does not drift, reset, playing follows the wall clock, settings apply between frames
and bad ones are refused, solver-published poses match forward kinematics on every backend); a
visible collision shape of a body with visuals is drawn. The window itself (event delivery, cursors, the marks view over the Metal view) is not unit tested. Python:
`tests/test_viewer.py` renders a live `Sim` headless and checks callback stops and errors.

## Requests to other components

For the solver (`SteelMetal`):

1. A frame-shaped run for `SteelMetalSolver`, as the resident solver has: one non-blocking submit
   per frame that also encodes the body-pose publication into caller buffers
   (`SteelBodyPosePublisher` today needs a command and a wait of its own after `run`), with
   completion reported by a handler instead of a wait. The viewer's runner is built for that shape
   (one call per frame, poses published to GPU buffers, a completion), and would then not wait on
   the GPU twice per frame for the non-resident solver. Labels on the solver's command buffers
   would make GPU traces readable (they show as "Command Buffer N").
2. `SteelResidentSolver.readDeviceState` re-reports the diagnostics of the last failed run, because
   it validates `bRunDiagnostics` without clearing them first; after a failure plus `upload`, an
   observation-only command throws the old error. The C layer works around it (reset-state poses
   come from CPU forward kinematics). Clearing the diagnostics at the start of `readDeviceState`
   would fix it.
3. A GPU mouse spring: an optional per-world point-spring record (body, local anchor, target,
   stiffness, damping, or steel-webgpu's effective-mass impulse) that `SteelMetalSolver.run` applies
   at every substep inside its command buffer. The viewer's CPU path then would not need a
   command buffer per substep while dragging.
4. The planner capabilities in Documentation/Control.md (per-world state writes, copying a world
   with its solver history, snapshot and restore).

For the renderer (`MetalSimRenderer`): world-fixed meshes (`Mesh.body == nil`), so the viewer
would not need an anchor body; and a public `rendererWillDrawFrame`-style hook that does not
require adopting `GPUSimRendererSource` would be a convenience, not a need. Frame pipelining (a
pose snapshot ring instead of finishing every frame inside the draw call) is done.
