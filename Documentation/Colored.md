# The colored step

`ColoredSolver` solves contacts of the same exact color in parallel within a world.
It can also step independent replicas together. Each replica owns its poses, contacts and
joint state. The code lives in `Sources/SteelMetal/Colored` and `Sources/SteelMetal/Shaders/Colored`.
See [Colored Metal throughput](ColoredThroughput.md) for replica selection and shared settings.

`ColoredScenePacker` packs the bodies, joints, collision shapes and solver settings in a
`ColoredSceneInput`. Inputs can come from an imported scene description, an exported Newton
scene folder (`scene.json` and `scene.bin`), or a compiled `SteelModel` with its initial state.

```bash
swift run -c release --package-path Viewer steel-viewer scene <folder> --mode colored
swift run -c release --package-path Viewer steel-viewer urdf <file> --mode colored
swift run -c release steel-bench --mode colored <folder>... [--pace 60] [--profile 20]
```

`steel-bench --mode colored` prints the simulation's GPU time per frame (median, 99th percentile, worst, frames
over 5 ms). `--pace HZ` submits one frame per display
interval, as a viewer does; without it frames run back to back.

## What a frame is

A frame is one command buffer with one compute pass holding every substep. `ColoredSolver.step()`
returns as soon as it is committed. Every dispatch in a frame has a size the host chose before
encoding, so nothing in a frame waits for the CPU: there are no indirect dispatches and no
read-backs.

The diagram follows one substep of the colored solver. Lava Fall playback takes the fresh
detection branch on all four substeps of a frame.

```mermaid
flowchart TD
    start["Current body poses and velocities"] --> detect{"Fresh detection this substep?"}
    detect -->|Yes| bounds["Update shape poses and swept bounds"]
    bounds --> broad{"Broad phase selected at scene packing"}
    broad -->|Pair bit table fits| cells["Reuse pair bits unless swept cell bounds or levels change"]
    broad -->|Larger table| grid["Rebuild hierarchical grid buckets"]
    cells --> pairs["Filter pairs and test current relative swept boxes"]
    grid --> pairs
    pairs --> narrow["Search for contacts at current poses"]
    narrow --> raw["Build contact patches and emit raw points"]
    raw --> reduce["Sort points and reduce by body pair"]
    reduce --> refresh["Store local witnesses and build the color schedule"]
    detect -->|No| saved["Use witnesses and colors from the last detection"]
    refresh --> update["Update contact points and gaps from the witnesses"]
    saved --> update
    update --> prepare["Prepare constraint rows"]
    prepare --> solve["Solve by color and integrate to the next substep"]
```

For small convex hulls the narrow phase skips the edge search when geometry proves an edge
cannot change the winning face or reject the pair. Otherwise it tests the edges. When enough
pairs can exist to fill a SIMD group, independent patches are queued so each lane can build
one. A full queue sends the job back to the detecting lane. For spatial-extremes reduction
on the single-threadgroup solve, short sorted body-pair runs can be evaluated in parallel.
If any run exceeds one SIMD group's width, the grouped reducer handles that detection.
Both paths use the same scores, tie rules and survivor order.

| Stage | Kernel | Runs |
|---|---|---|
| shape poses | `shape_poses` | at a detection |
| broad phase | `grid_count`, `grid_offsets`, `broad_phase`, with `grid_fill` before `broad_phase` on the bucket path | at a detection |
| narrow phase | `narrow_phase`, with a second dispatch to build queued patches when enabled | at a detection |
| contact sort | `contact_sort_blocks`, `contact_sort_merge` | at a detection |
| contact reduction | `reduce_detected`, preceded by `key_contact_runs` and `certify_contact_runs` when enabled | at a detection |
| contact refresh | `contact_refresh` | every substep |
| contact update | `contact_update` | every substep |
| prepare | `prepare`, and `prepare_wide` from 2400 bodies | every substep |
| solve | `solve`, and `solve_wide` from 2400 bodies | every substep |

By default the detection stages are encoded for a frame's first substep. The narrow phase needs one
threadgroup per pair the broad phase finds, which the host cannot know while encoding: it dispatches
as many as the last finished detection found, with a quarter to spare, and each threadgroup strides
over the pairs, so every pair is examined whatever that number is.

## Large scenes

On most scenes one threadgroup prepares a substep and one solves it, each in one dispatch, with
barriers between their steps. From 2400 bodies (`ColoredScenePacker.Capacity.wideSolveBodies`), or
when `wide_solve` in the scene's `solver` block says so, one threadgroup is too few threads, and
the host sequences both stages:

- **Prepare**: the half of the warm-start tables the substep writes is cleared over many
  threadgroups, one threadgroup does what comes before the rows, then the rows and the units'
  torsion and patch rows are each a dispatch over many threadgroups, then one threadgroup builds
  the rows of shared bodies and of articulations.
- **Solve**: the rows of each exact color of a sweep are a dispatch over many threadgroups (as
  many colors as the last finished frame had; one threadgroup solves any beyond those), and so
  are the unit loads and the loops over bodies and rows that open and close the solve (the
  response table, the slot table, the warm-start store, integration, friction anchors). Between
  two sweeps one threadgroup does the rest: the batches, joint and articulation rows, propagation.

A detection is sequenced the same way: one threadgroup groups the contacts into body pairs, the
eight passes of the reduction and the loops of the coloring (storing the candidates, counting the
touching contacts, each round's bids) run over many, and one threadgroup sizes the palette and
colors whatever the dispatched rounds left.

The host does not know how many colors a substep has, how many rows each holds or how many rounds
a coloring takes while it encodes, so it sizes those dispatches from the last finished frame; every
size does all the work, and one threadgroup finishes what got no dispatch. Loops over contacts get
at most 32 threadgroups of 256 threads, which is as many as an M5 runs at once: more only queue.
A color's rows and the loops over bodies get up to 64, since a short loop leaves threads idle. Both forms share
the kernels' code and do the same arithmetic in the same order: the contacts, their colors and the
rows are the same. The poses can still differ in a float's last bit, because the kernels are
compiled with fast math and the compiler rounds the same expression differently in the two forms'
kernels. Fourteen of the 42 WebGPU scenes differ that way from their first frames and the others
are equal bit for bit (`ColoredSolverTests` checks three of those); compiled without fast math
the five of those that were tried are equal for 60 frames.

The sequenced form issues thousands of small dispatches a frame, which cost 5 to 9 ms however
small the scene, and it gains nothing from sleeping bodies below about 2000, because a sleeping
row saves no dispatch. The one-dispatch form is faster below the threshold and the sequenced one
above. Simulation time per frame on an M5, at the scenes' own settings (4 substeps of 12 iterations
for dominoes, of 16 for the pile), one dispatch / sequenced:

| Bodies | Dominoes, awake | Dominoes, 77% asleep | Bodies | Pile (`lava_fall` tiled), awake |
|---|---|---|---|---|
| 480 | 3.5 / 6.0 ms | 2.8 / 5.5 ms | 201 | 4.5 / 12.4 ms |
| 960 | 6.0 / 9.1 ms | 4.1 / 6.4 ms | 804 | 5.6 / 9.3 ms |
| 1920 | 10.6 / 8.3 ms | 7.2 / 9.1 ms | 1809 | 12.4 / 14.0 ms |
| 4320 | 27.8 / 12.6 ms | 15.2 / 11.3 ms | 5025 | 31.6 / 20.0 ms |
| 10080 (53000 contacts) | 58.2 / 32.2 ms | 35.3 / 25.6 ms | 9849 | 61.7 / 37.2 ms |

At 2 substeps of 4 iterations 10080 awake dominoes take 7.5 ms sequenced. At the scene's own
settings the time is the sweeps: 52 a frame over 24 colors, each color's
dispatch bound by the memory its rows read.

## Broad phase

The spatial grid has twelve levels. Each level doubles the cell size. A shape uses the lowest
level where its swept box covers at most two cells on each axis. A shape too large for the top
level, such as a plane, is tested against every other shape.

When a pair bit table fits the existing bucket and entry storage, each bit records whether two
shapes can share a cell at their coarser level. A change to either shape's integer bounds or
level invalidates that pair's bit. The table can carry across frame boundaries. Larger scenes
count and sort shapes into grid buckets at each detection and enumerate partners in the same
or coarser levels. Both paths apply collision filters and the relative swept-box test at the
current substep before sending a pair to the narrow phase.

## Contacts once per frame

Detection finds candidates: contacts within their shapes' gaps, or closing fast enough at the
contact point to get there before the next detection (plus half a frame of free fall, for a pair
that starts closing from rest). For the broad phase a shape's box is grown by what the body's
rotation can add in a frame, and one box of each pair is swept along the two bodies' relative
travel, so bodies that move together (a poured stream) do not pair up. The body-pair reduction then
marks the candidates it keeps.

The refresh stage stores each candidate with its two witness points, one in each body's frame. Every
substep it moves the witnesses with the bodies, takes the gap along the detection's normal, and
writes each contact's point and gap in place: the contact list is the detection's sorted contacts,
in the same places for the whole frame. Prepare builds a working
row for a contact that is within its gap in that substep and an inert one, which the solve skips,
for one that is not. The refreshed rows use the detection's contact points and normals.

Because the list keeps its shape, the contacts are grouped into body pairs, reduced and given
their rows once, at the detection. A pair that is asleep keeps its rows, inert and out of the
sweep; the rows' order by color is laid out at the detection and again in a substep where a body
falls asleep or wakes. The other substeps rebuild the rows' numbers in place.

A contact that the candidates missed, because a body changed course after the detection, is found
at the next frame. `ColoredSolver.detectionSlack` (`--detection-slack X`) tightens that: detection
runs again within the frame when a body has left the path its motion at detection gave it by more
than that fraction of its bounding radius. The detection stages are then encoded for every substep
and return at once unless the solve asked for them. On scenes full of bouncing or pouring bodies
the solve asks in most substeps, so the slack is off unless set.

`ColoredSolver.detectsContactsEverySubstep` (bench `--contacts-every-substep`) rebuilds the
candidate set and normals on every substep. Colored playback of exported scene folders uses
this setting for thin geometry and contacts that change rapidly within a frame.

## Colors and batches

Two rows that touch the same body cannot be solved in the same color, so a sweep is as long as the
most rows any body carries. The palette has two parts:

- **Exact colors**, as many as all but the outlier bodies need (at most one body in fifty, and at
  least one, may be an outlier). Rows in an exact color conflict with nothing there: Gauss-Seidel.
- **Eight batches** for the contacts that find no exact color free. In a batch a body may carry
  several rows. Each solves against its own share of the body (with m rows of the body in the batch
  the row sees the body's response m times larger), and the body takes the mean of the changes when
  the batch ends, through a fixed-point sum that does not depend on the order of the additions.

Batches are used only when they shorten the sweep; a scene whose bodies all carry similar numbers of
rows is colored exactly. Contacts are colored once, at detection, in parallel rounds: every
uncolored contact bids a priority on its two bodies, and the one that holds the highest bid on both
takes the lowest color neither body holds. Touching contacts bid highest, so they get the low
colors. There is no serial tail, and the colors do not depend on thread scheduling.
The ordered colorings (every order under run-to-run determinism, and
the native order with articulated torsion) color each substep in prepare with the same rounds, the priority being a contact's place in the
order: the result is the one-contact-at-a-time greedy coloring in that order. A pile of 256 boxes
takes up to 166 rounds; after 256 the contacts still waiting take batches.

A step repeats exactly: the same scene stepped twice gives the same poses bit for bit. That takes
every loop that reads what another thread wrote to wait for it. Missing waits show only sometimes,
and mostly beside other GPU work such as the keep-warm kernel, so repeatability is checked over
several runs with that kernel on.

## Rows

A contact's row record holds what every sweep reads: the normal and tangents, the arms, the
friction block, the impulses, and the blocks the scene's options add. How the two bodies answer the
row's impulses is not stored for free bodies: the solve works it out from a table of each body's
inverse mass and world inverse inertia, written at the start of the solve. Only an articulation
link's answer, which goes through its whole tree, is stored, in a buffer of its own. A plain
contact's record is 112 bytes, 176 with friction patches; it was 368 with the answers in it, and
at thousands of bodies a sweep's time is the memory its rows read.

## Articulations

Joint limit, drive, friction and velocity-limit rows apply their impulses through a table of each
dof's response (a column of the inverse joint-space inertia), built once per substep. Contacts on
links respond immediately and are propagated through the tree once per sweep. Torsional and rolling
friction on articulated contacts is a 5 x 5 block per contact, minimized over its cone from the
block's spectrum, which prepare stores with the row.

## Limits

- **Bodies.** Up to 65534 (a body index is 16 bits of a pair key). Per-body scratch is in
  threadgroup memory while it fits Metal's 32 KB there, about 490 bodies, and in device memory past
  that. Time grows with the scene: 480 awake dominoes take about 3.5 ms a frame, 1920 about 8 ms
  and 10080 about 32 ms on an M5 at the scene's own settings (see Large scenes).
- **Capacities.** Sized from the scene, and each can be set in the `solver` block of `scene.json`:

  | Key | Holds | When not set |
  |---|---|---|
  | `max_pairs` | broad-phase pairs | every pair of shapes (exact) up to 4 million, then 512 per shape |
  | `max_contacts` | detected contacts | 32 per shape, at least 8192 |
  | `max_body_pairs` | body pairs in contact | 16 per body, at least 2048 |
  | `max_articulation_rows` | contact and limit rows inside articulations | 512 |

  Nothing is dropped: a frame that needs more than a capacity stops the process with the count,
  the capacity and the key to set. `steel-bench --mode colored --profile N` prints each peak next to its
  capacity.
- **Size limits.** A frame holds up to 32 substeps. A packed scene holds up to 65,534 bodies
  because contact pair keys use 16-bit body indices. Workers stride across independent
  articulations. The one-threadgroup solve holds about 7,800 joint DOFs in threadgroup memory.
  The packer sequences larger solves across threadgroups.
- **Content.** Scene folders, and whatever imports to a scene description (URDF, MJCF, USD), in
  one world. The colored demo path packs the compiled solver model and reports unsupported model features. From a description the step takes initial joint velocities of
  free roots only, and no cable joints.
- **Color order.** Newton input is colored in contact order: `propagation_color_order` is accepted
  only at `contact`, and `longest_first` and `rotating` are refused. Input that is not from Newton
  keeps Steel's native colored order.
- **Settings while running.** Substeps, iterations and gravity can change. Live model edits
  (shape friction and restitution, joint DOF gains, link frames, body mass and principal moments)
  persist through resets; a reset with different model tables of the same layout replaces them. The velocity iteration
  count, and the iteration at which friction starts when the scene sets one, are compiled into the
  kernels; changing them is refused with the reason.

## Pacing

A frame submitted once per display interval runs three to four times slower than the same frame
submitted back to back, because the GPU drops to a low-power state within a fraction of a
millisecond of idling and needs tens of milliseconds of sustained work to come back. `GPUKeepWarm`
prevents it: between frames one thread resubmits a trivial kernel as soon as the last one finishes
(measured on an M5, a gap of 0.1 ms holds every scene at its back-to-back speed and 0.2 ms does
not), and a short burst of full-width work brings the clock up when the simulation starts or a
frame comes back much slower than the recent best. It costs one busy CPU thread and one GPU
threadgroup between frames while simulating, and parks a quarter of a second after the last frame.
`steel-bench --mode colored --no-keep-warm` shows the difference.

## Packing

The independent packing test loads all 46 scenes from the public WebGPU implementation at
`066488d6752472e4efab89bbd7416d9d69a192f5`. Its JavaScript solver builds the initial state on the CPU.
The recorder saves the GPU buffer sizes, initial writes, kernel constants and first uniform from
that solver. It requires Node.js 18 or later. [WebGPU reference revision](https://github.com/skild-ai/steel-webgpu/tree/066488d6752472e4efab89bbd7416d9d69a192f5)

From the Steel Metal repository, set `WEBGPU` to a clean checkout of that revision and run

```sh
packing=$(mktemp -d)
node Tools/reference/capture_colored_packing.mjs "$WEBGPU" "$packing"
STEEL_COLORED_SCENES="$WEBGPU/assets/scenes" STEEL_COLORED_REFERENCE="$packing" \
    swift test --filter ColoredScenePackerTests
```

The test compares the initial poses and twists, body and shape properties, hull topology and
collision filters, articulation coordinates, velocities, drives, baked targets, closures,
and shared solver options at each packer's table offsets. It also checks timestep and gravity,
row and warm-start capacity, alignment and empty scratch. Tangible representation differences
include the native scalar-DOF effort clamp in a WebGPU padding lane and a one-binary32-ULP
radius difference on some cylinders reconstructed from hulls. The row-drive limit gate follows
the pinned Newton rule. [Packing tests](../Tests/SteelNewtonSceneTests/ColoredScenePackerTests.swift)

Native warm-start storage and optional body damping change the table offsets. The packing tests compare each field at its format’s offset across all 46 reference scenes.

## Copies of a scene (batches)

`ColoredSceneInput.replicated(worlds:spacing:)` lays copies of a scene on a square grid and the
step solves them as one system: the colors, the stages and the dispatches are one scene's, each
that many times wider. Shapes of different copies never meet (the collision filter is one copy's,
`NSC` shapes), every copy follows the baked joint targets on its own dofs (`NCOPY`, `NQC`, `NDC`),
and capacities set in the scene's `solver` block scale with the copies. A scene with a built-in
controller is refused. A copy matches the single scene bit for bit until contact order starts to
matter (in `cup_unpacking`, until the pieces land), and statistically after. Throughput against
the serial solver: Documentation/Modes.md, Batch throughput.

Solver history is kept per batch plane. A masked reset or history reset that selects any local
world of a combined plane clears the history of that whole plane: warm starts, friction anchors,
sleep, closure impulses and mass factors.

