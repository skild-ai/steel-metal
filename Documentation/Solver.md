# Steel backend

Steel solves rigid bodies and articulation trees on CPU or Metal. Use
`SteelSceneCompiler` to compile a `Scene`, or build an `SteelModel` directly.
`SteelCPUSolver` provides the inspectable reference implementation;
`SteelMetalSolver` is the GPU execution path.

## GPU execution

The Metal solve is serial (Newton's `solve_mode="serial"`): one SIMD group per
world walks the world's rows in order, prioritizing throughput across
independent worlds. Narrow articulated batches automatically pack independent
worlds into SIMD lanes, one lane per world. Rows update the original
generalized velocity blocks directly. The latency path (contacts of one world
solved concurrently) is the colored step, for scene folders
(Documentation/Colored.md).

### Metal collision and constraint stages

Broad and narrow phase produce a bounded device batch of contact geometry.
The general collision producer emits shape-pair records with two witnesses.
The packed colored collision plan emits raw points with reduction tags and
angular friction. Both describe their native storage and live counts through
`SteelMetalManifolds`. Solver-specific stages consume the native records
directly. The serial primitive kernel can write into serial staging directly.

The model chooses a contact reduction policy. Both Metal schedules support
all witnesses, compact support polygons for compound contacts, and spatial
extremes grouped by material, direction, position and activation gap.
The legacy serial reduction switch selects compact support polygons.
Imported colored scene folders retain their spatial-extremes default.
The serial model bridge carries its explicit policy into the colored solve.

```mermaid
flowchart TD
    A["Geometry, poses, filters"] --> B["Broad and narrow phase"]
    B --> C["Native manifolds and world-local shape and feature identities"]
    C --> D["Contact reduction using the model policy"]
    C --> E["Island motion, support and wake observations"]
    E --> F["Shared sleep decision"]
    D --> G["Constraint preparation"]
    F --> G
    H["Previous contact impulses"] --> G
    G --> I["Serial ordered sweeps"]
    G --> J["Conflict-free colored sweeps"]
    I --> K["Store impulses by contact identity"]
    J --> K
```

The diagram shows data dependencies. Serial staging retains both surface
witnesses. Colored staging retains the midpoint, signed gap and source shape
pair. The compact reducer runs the same witness selection on both views. The
spatial reducer shares its grouping, extrema scores and tie rule across the
serial and cooperative implementations. Compliant colored contacts keep all
witnesses.

Contact history matches a feature within its source shape pair and world.
Serial indexes a pair first and assigns its features stable slots. Colored
probes a table of rows from the previous substep and verifies the full
identity before reading its impulse. Its world-space friction impulse is
projected onto the new contact tangents. Serial point and patch histories use
the row coordinates of their respective friction models.

Both schedules gather island support and wake vetoes. Serial observes each
link's center-of-mass and angular speeds, fixed-base support, authored drives,
passive stiffness, applied force, closures and explicit wake holds. Colored
also observes viewer picks. Serial counts quiet substeps and colored counts
elapsed quiet time. Sleeping and prescribed rotation trigger fresh serial
collision each substep. Colored can detect on every substep, on the first
substep of each frame, or when motion triggers a new detection. Between
detections it updates the retained witnesses. See the [colored substep
diagram](Colored.md#what-a-frame-is) for the detection and reuse paths.

See the [shader scheduling notes](../Sources/SteelMetal/Shaders/README.md)
for storage invariants.

Finite-effort implicit drives warm-start their saved position-pass impulses,
clamped to the current timestep's effort bounds. Their compiled row prefix is
stable across contact changes. Full and per-world resets clear this history.

## Passive joint material

Direct `SteelJoint` construction supports optional `passiveStiffness` and
`passiveDamping` on revolute, prismatic and ball joints. Defaults are zero.
These forces are independent of motor commands and motor effort limits.
A ball joint keeps its anchors coincident while resisting relative rotation;
it does not introduce axial stretch. For example:

```swift
SteelJoint(type: .ball, parent: parent, child: child,
          parentAnchor: parentFrame, childAnchor: childFrame,
          passiveStiffness: 0.2, passiveDamping: 0.1)
```

Rotational stiffness uses N m/rad and damping N m s/rad. Slider values use
N/m and N s/m. Scalar springs rest at coordinate zero (revolute displacement
is not wrapped). Ball springs rest at identity in the authored joint frames,
using the shortest rotation vector `e` and torque `-k*e-c*relativeOmega`.
Both quaternion signs describe the same spring away from the principal-log
cut at 180 degrees. Ball gains are isotropic: separate bending/twist material
constants are not yet supported. Parameters are per joint; changing link
length requires corresponding material discretization rather than copying
the same gains to arbitrarily many links.

CPU and both Metal modes add `h*c+h*h*k` to the joint-space mass diagonal
and the corresponding material force to the predictor. This is backward Euler
for scalar/collinear motion and a linearized implicit ball update with a
positive isotropic tangent; it is not a fully converged nonlinear spring solve.
The force-free kinetic drift remains separate. Models without material omit
its GPU arithmetic at compilation. No extra constraint rows or dispatches
are introduced.

`SteelPassiveJointTests` checks analytic decay, stiff springs, quaternion sign
invariance, internal angular-momentum conservation, and a loaded ball-link
rope. Scene authors can set `SceneJoint.passiveDamping` on ball joints;
Chain links use 1e-4 N m s/rad and the Wrecking Ball suspension uses 0.02.
Both Steel and AVBD implement this shared scene property. Other demo defaults
are unchanged. Finite angular spring stiffness in `SteelSceneCompiler` and
springs on loop closures remain unsupported.

Articulation cuts preserve the authored damping. The existing three angular
closure rows solve `(a+h*c)*relativeOmega + lambda = a*rotorTarget`, where
`a` is physical rotor inertia and `c` the damping coefficient. Thus a pure
damper has zero target and resistance `1/(h*c)` in impulse space; it does not
invent rotor inertia or lock orientation. The physical kinetic metric still
uses only `a`. Tree joints retain the direct implicit mass augmentation.

## Articulated integration

Metal applies adaptive kinetic integration to supported anchored and floating
articulation trees, including drives and joint limits. Forces and contact
impulses act at the current pose. The position path integrates
`qdot = N(q)u`, `M(q) udot = -C(q,u)` with embedded Heun/SSPRK3. Physical
joint armatures participate in that equation; numerical factor loading does
not. Forces are evaluated directly to avoid subtracting large kinetic terms.
Uniform gravity and translational drag use the exact free-translation response
when the floating root has no translational armature and body gravity scales
are one. This prevents numerical mass loading from exciting internal
joints during free fall.

Position correction and terminal physical velocity remain separate. Terminal
velocity is transported along the position path using the kinetic metric's
connection, including the bilinear response between position and terminal
velocities. This preserves kinetic energy under position-only correction
without a velocity clamp or artificial damping. Floating trees also preserve
the solved center-of-mass trajectory and linear momentum.

A predicted mean position velocity adjusts contact targets for trajectory
curvature. After the position solve, at most two curvature corrections each
use at most two sweeps. Worlds stop this extra work when the change in
projected normal displacement fits the numerical budget: 100 micrometers or
2.5% of the contact margin, whichever is smaller, with a 1-micrometer floor.
This controls linearization error; it does not guarantee the final geometric
gap. Completed-pose penetration is qualified independently. Contact prediction
uses one acceleration sample for small curvature, otherwise two: the second
at one third of the step preserves the constant and linear acceleration terms
in the displacement integral. Angular coordinates also include the first
rotation commutator. The prediction is recomputed after the impulse changes,
avoiding a second complete trajectory in each correction. Physical integration
retains its embedded error control; contact prediction has local truncation
error and is qualified at the task's timestep and physical error limits.

Saved impulses initialize the position solve only when they improve its current
quadratic objective relative to zero impulses. The terminal solve instead
compares with the already-applied actuator impulses held fixed: rejecting stale
contact recovery must not remove motor work. Its comparison includes the
motor/contact cross term. Explicit regularization and authored compliance are
included where they participate in the solve. Geometric curvature updates do
not alter actuator or velocity-limit targets; a velocity-only motor keeps its
implicit damping equation. This changes initialization and position prediction,
not the contact law, restitution targets or actuator effort bounds.

Selection is per articulation. Loop-coupled trees, non-root free joints and
unsupported floating-root armatures retain the existing integration. Models
without eligible trees allocate no adaptive workspace. Both angular motion
and internal radial slider travel participate in the cheap-motion check.
Each articulation's flow uses private per-thread scratch. No public tuning flag
is required. Exhausting the bounded
integration budget reports a failed step instead of silently clamping speed.
The CPU reference retains its existing integrator.

`SteelIterationBudget` reports configured work and conservative maximum work.
Conditional impact completion can use the position iteration budget in the
terminal pass; the maximum also includes the bounded contact corrections.
Caller-selected contact substeps remain unchanged.

Maintained tests compare a fast 12-link chain with an independent Double
trajectory, check floating and controlled energy/momentum, exercise radial
sliders and metric transport analytically, and verify heavy-payload free fall.
`Tools/run_steel_scene_gate.py --case pendulum` checks a twenty-link pendulum
with a 100:1 payload for twenty seconds in both GPU modes, including independent
completed-pose overlap. The articulated grasp test checks lift, hold, placement,
slip, penetration, tracking and actuator effort. These tests do not qualify
arbitrary high-speed collisions, every closed mechanism or all scene sizes.

## Contact model and limitations

Contacts are rigid by default (`contactRegularization = 0`). Positive legacy
regularization remains an explicit option. Ordinary active position contacts use
`Jv + rhs + gamma * a * lambda = 0`, with `a = max(diag - cfm, 0)`.
The configured contact regularization remains at convergence; it is not
purely numerical stabilization. Hard-target and terminal normal rows omit
that term. Coplanar contacts can form patch wrenches with normal force,
two-axis friction, support-polygon tipping moments and torsion; other
contacts retain point rows. Actual witness rebounds and nonuniform speculative
targets retain point rows. Equal-gap plastic arrivals keep a coupled patch when
every witness has the same landing displacement and zero terminal normal speed.
The routing evaluates the impact equation at each witness, including prescribed
surface motion, so a rotating edge's event cannot be inferred from the center.
Normal force and the two tipping moments solve together over the actual
support polygon, after the tangent update has applied its torque.
For hard, penetrating planar patches, an affine gap field retains each witness
target in the same three coordinates: `gap(x,y) = z + y*rx - x*ry`. This keeps a
slightly tilted pad in the coupled solve without forcing the pressure center
to the geometric center. The fit must satisfy the existing witness tolerance.
The extension excludes unequal targets with mixed signs, recovery caps,
restitution, compliance or non-affine gaps; those retain point rows.
A reduced normal load also reduces the admissible tangent impulse.
Patch tangential friction and spin solve together in three coordinates. At the
current normal force and pressure center, their admissible wrenches are sums
of circular Coulomb forces at the support vertices. Sliding and twisting share
one pressure budget. The response matrix includes articulation coupling; a
bounded convex-hull solve also handles singular responses without adding
physical softness. Pressure changes trigger a friction repair only when the
previous wrench is no longer certified feasible. Point contacts retain their
two-axis friction solve. Disabling friction also disables spin friction.
The `patchfriction` scene compares translation, spin and their combination.
With distinct static and kinetic coefficients, incoming surface-relative slip
uses kinetic friction until stopping. A straight slip trajectory that reaches
rest within the step divides the pressure budget at that event, then holds or
restarts according to the remaining force. Curved slip retains the implicit
kinetic update; this is not general event integration. Valid positional
stiction anchors retain
their recovery state. The `stickslip` incline compares resting, barely sliding
and faster sliding pads with the same material. Material selection uses the
unrelaxed physical load; solver relaxation controls the numerical update.
The material threshold uses a relative impulse tolerance, so small objects do
not receive an extra absolute static-friction allowance.
Incoming slip with distinct static/kinetic coefficients uses this material solve
rather than the direct tree's static certificate.
Point/patch representation changes transfer the full force and torque history.
Transfer to points uses a nonnegative pressure distribution and respects each
witness's circular friction bound; degenerate support cannot retain an
unavailable spin couple. Disabling friction discards tangent and spin history.

Planar area contacts retain a relative material frame even when their normal
constraints use individual witness rows. Position-pass friction corrects both
translation and torsional drift through the existing per-witness Coulomb disks;
there is no additional twist-force allowance. The frame persists only while
all loaded witnesses are sticking, and is recaptured after partial slip.
Reset clears it. Lines, nonplanar contacts, restitution and prescribed rotating
surfaces retain their existing velocity friction law. A tilted plane remains
eligible even when its individual normal gaps differ. Compact wrench patches
retain their existing anchor policy.

The CPU reference classifies patch geometry before rounding external witnesses
to world-space Float positions. This avoids spurious splitting at the grouping
boundary. The grouping tolerance, normal targets and impact equations remain
unchanged.

Native box–ground contacts retain vertices on downward-facing faces. Upper
vertices inside a generous speculative margin no longer break a flat support
manifold; retained vertices preserve the plane-normal constraints.

With zero contact regularization, anchored trees of sticking rigid-body
patches can use a direct solve. This includes welded rigid assemblies and
has no small-body-count ceiling. Every accepted component must satisfy its
support polygon, a combined friction-wrench certificate, and a scaled velocity
residual. Other contacts retain PGS. Batch layouts without equal contiguous
articulation windows also retain PGS. Contact targets and authored compliance
are unchanged; this is an automatic solver choice, not a new tuning parameter.

Floating articulation trees with no translational root armature evolve their
assembly COM in linear momentum coordinates. This prevents offset geometry
and angular drag from creating translation. When constraints leave the force
prediction unchanged, COM displacement uses the analytic momentum average;
constraint corrections retain their solved displacement. Internal joints and
angular motion keep their existing integration methods.

Qualification covers the maintained fast-tree, loaded support/sliding,
moving-contact and articulated grasp fixtures in both GPU modes. It includes
long-horizon energy/momentum and completed-pose contact checks, not just finite
state. This is a bounded workload qualification, not a guarantee for arbitrary
mechanisms. Larger articulation compilation, strongly coupled closed loops,
high-speed demolition contacts and broader material transitions still need
work. The CPU reference has separate integration limits.

## Validation and local development

In this repository, run `swift test -c release --filter SteelMetalTests` for the
standard release regression suite, and the same command with `STEEL_HEAVY=1` for
opt-in long-horizon tests (see the README). The `make` targets, the `Tools/`
scripts, the `Development` test target and the AVBD comparisons named in this
section stay in `avbd-metal`; tests that need demo scenes or AVBD contact
producers are set aside in `Tests/Quarantine` (see its README). The separate
`make test-steel-scenes` gate retains difficult scene counterexamples,
including known closed-loop failures. Panda manipulation qualification lives
in `Development/Tests/AVBDTests/SteelManipulationTests.swift`. Floating-tree
batch/submission regression lives in `SteelCentroidalH1Tests` in the same target.
Integration changes must pass release kernels both with and without Metal
shader validation; instrumentation can change optimizer behavior.

The same scene gate includes `grasp-120-12`, `grasp-120-16`, `grasp-240-12` and
`grasp-240-16`: ten-second holds plus lift, placement and release on Metal. Select cases with `Tools/run_steel_scene_gate.py --case ... --output ...`.
It verifies the full horizon and unchanged slip, penetration, tracking and
effort gates. `--max-load` sets the per-case GPU utilization threshold.

Performance runs use `Tools/run_steel_perf.py` to record GPU load before
measurement. Choose an explicit output location outside Git and compare
throughput or latency at comparable physical error. Physical checks run with
Metal API and shader validation enabled.

Two opt-in benchmarks compare the actual GPU paths with AVBD:

- `SteelBackendLatencyTests.testMatchedFrameLatency` measures completed demo
  frames without rendering. Set `STEEL_BACKEND_LATENCY_OUTPUT` to a JSON path,
  `STEEL_BACKEND_LATENCY_BACKEND=avbd|serial`, and select
  `STEEL_BACKEND_LATENCY_SCENE` / `STEEL_BACKEND_LATENCY_SCALE`. Defaults are
  RobotDrop, scale 2, 180 frames, four substeps and three configured passes.
  AVBD gets three iterations; Steel gets two position and one velocity pass.
  Output includes Steel's maximum conditional work and continuous end-of-frame
  collision-pose publication. `STEEL_BACKEND_LATENCY_FRAME_PUBLICATION=teleport`
  reproduces the old publication cost; `none` isolates the substep loop.
  Anchor separation is a descriptive diagnostic, not a valid error metric for every joint type.
- `SteelPandaScriptedResidentTests.testContactIntensiveResidentThroughput` in
  the Development test target executes the same GPU-controlled Panda push
  trajectory with `STEEL_PANDA_BACKEND=serial|avbd`. Set
  `STEEL_PANDA_SCRIPTED_OUTPUT`, `STEEL_PANDA_PERF_GUARDED=1`,
  `STEEL_PANDA_PERF_WORLDS=1024` or `4096`, and `STEEL_PANDA_ITERATIONS=10`.
  This assigns Steel ten position plus one velocity pass and AVBD eleven
  iterations. Without an override, Steel uses the task's authored full-pass
  allowance: five position plus one velocity pass, at most fourteen including
  conditional work, against the scene's fifteen-pass allowance. Compare this
  task-default schedule separately from equal configured pass counts.
  Each action has five fresh-collision physics steps. Timing
  includes scripted controls and sampled diagnostics, and excludes policy
  inference, observations, rewards and resets.

Run each benchmark under `Tools/run_steel_perf.py` with `STEEL_HEAVY=1` and
`STEEL_PERF_MAX_GPU_LOAD` set to the chosen threshold. Use a release build,
remove `MTL_DEBUG_LAYER` and `MTL_SHADER_VALIDATION` for native timing, and
alternate backend order to expose machine-load drift. A skipped test is not
measurement evidence. Configured passes make work budgets visible; they do
not imply identical numerical work or physical accuracy. Panda penetration
samples currently use backend-specific contact diagnostics, so a matched
physical-error claim requires separate completed-pose qualification.

Keep exploratory solvers, research notes, trial traces and local recovery
bundles in the ignored top-level `Research/` directory. They are not SwiftPM
targets or shipped resources. Maintained source, regression tests, test
fixtures, and user/architecture documentation belong in Git; generated
qualification and benchmark outputs do not.
