# Steel Metal scheduling metadata

`steel.metal` is specialized for row capacity and articulation block width by
`SteelMetalSolver`. The serial world solve uses bounded threadgroup storage;
colored solving keeps generalized velocities in device buffers and can exceed that
world-size limit.

External contact slots pack the persistent feature slot in bits 0–7, the
host color in bits 8–15, and a pair-group flag in bit 24. The flag is set only
for externally colored patch mode. Geometry still decides whether to emit
wrench rows or all point witnesses on the GPU.

`rowBlockMeta` has eight integers per row. Fields
0–3 describe response blocks; 4 is the warm impulse identity. Field 6 holds
support-hull size on tipping rows. On a grouped point **normal root**, field 6
instead holds the negative, exclusive, world-local end row of that pair.
Every newly emitted contact layout clears field 6 before writing its meaning.
Field 7 holds a host color, or -2 on point roots owned by an earlier pair
root. Precolored count/scatter skip negative colors.

Every external contact pair owns one parallel unit and processes its constituent contacts
in order. Each contact retains its original rows, warm identities, friction
update and six-impulse scratch limit. Pairs exceeding the 64 colored waves
use the serial overflow kernel, which honors the same group boundary.
Warm accumulation visits each individual contact. Independent rigid worlds
sum generalized responses in row order; linked host-colored worlds retain
parallel atomic additions. It must not reinterpret pair boundaries and double-count
witnesses. Built-in coloring does not use the external pair-group flag.

Floating-tree COM integration uses root flag bit 2 (value 4), independently
of the isolated-body angular flow in bit 1. Models without eligible trees
compile out the feature. Fused dynamics stores one `float4` of convective
linear momentum rate per articulation; the existing integration dispatch
uses subtree first moments in bounded thread-local storage to recover root
translation and velocity at the new configuration. No new dispatch or
world-size routing rule is introduced. Constraint-stage poses remain intact
for collision history and impulse diagnostics.

Linked kinetic integration selects supported trees, including floating roots,
controls and limits, from immutable topology (root flag bit3). Forces use the
current pose. Position and physical terminal velocities follow separate clocks;
the kinetic ABA transports terminal velocity along the positional path using
a bilinear response with the same inertia factors. Uniform free translation
bypasses relative diagonal loading when root translational armature is zero
and body gravity scales are one.

`rowCount` has four per-world slices: emitted rows, demanded rows, active impacts
and active contact corrections. A correction world stops extra sweeps when its
projected normal displacement change fits the numerical budget. At most two
corrections with two sweeps each execute. `previousProjection` stores the old
row projection while recomputing curvature. `positionPhase` distinguishes the
initial serial warm application, an already-applied seed, and correction
sweeps; warm impulses must never be applied twice. Position and terminal warm
seeds are scored separately using the current solve objective. The position
baseline is zero; the terminal baseline retains frozen drive impulses, including
their contact cross term. A rejected terminal contact seed must not erase motor
work. Curvature updates exclude drive and velocity-limit rows. Authored compliance
and explicitly configured contact regularization participate in the comparison.

Full and per-world resets clear the adaptive interval and failure status;
a plain state upload preserves solver history unless explicitly reset.
`steel_linked_dynamics` and `steel_linked_flow` compile with the common prelude of
`steel.metal`, using private scratch for serial throughput and one cooperative
SIMD group per colored articulation when shared workspace fits. Both execute
the same physical equations. Kinetic ABA includes authored armature, not the
numerical diagonal loading retained in force/contact response factors.

Patch normal force and tipping moments share a three-coordinate cone solve.
An initial scalar normal update supplies the tangent load; the coupled support
solve follows friction so it includes its tipping torque. Normal completion
checks the coupled tangential/spin wrench against its new pressure budget.
A feasible wrench needs no residual or response work. Otherwise its repair
uses the physical friction residual, without an interim tangent-only clamp.
The response kernel caches the three symmetric cross terms in existing moment
auxiliary slots: first tipping stores normal/first, second stores normal/second,
and spin stores first/second. The second tipping thread exclusively writes the
spin auxiliary entry; the spin thread leaves it untouched. This reads complete
Jacobians with the current thread's response and needs no extra
dispatch or per-world dense matrix. The auxiliary buffer has a second plane:
the first and second tangent slots store their respective spin cross terms.
Each response thread reads complete sibling Jacobians with its own local
response, without racing another thread's response write. All schedules use
the same coefficients. The three-coordinate friction solve admits circular
witness cones with the current normal force and pressure center; its bounded
support search uses at most eight vertices and four active hull points.

`pairWrench` is zero for points, one for equal-gap patches and two for a
certified affine hard-patch gap. Only the last case stores angular gap slopes
in the two tipping rows' `rowPhi`; their position RHS uses `beta*phi/dt` and
their velocity RHS remains unbiased. The existing support cone preserves
every certified witness inequality. Unequal targets with compliance, impacts
or non-affine gaps retain points. No extra row, buffer or dispatch is required.

The warm-seed dispatch also reads drive impulses from `bPositionLambda` and
clamps them using the current `bRowRest` effort bounds. Compiled joint limits
and drives form a stable prefix before variable contact/closure rows. Both
full history resets and resident per-world resets clear this snapshot.

The second tangent's first-plane auxiliary slot records incoming slip, computed
from pre-predictor velocity and physical surface motion. Its metadata field 6
identifies a geometrically retained positional stiction anchor, whose recovery
must not be mistaken for new kinetic slip. Point, packed and cooperative solves
read the same classification. Spare second-plane slots store incoming slip:
normal/normal+1 for points, normal/normal+3/normal+4 for patches. The latter
leave normal+1/+2 tangent/spin cross terms intact. A local straight-ray stopping
event divides the pressure budget between kinetic motion and the remaining
static or restarted phase. No extra dispatch or history buffer is needed.

The local normal solve is outlined in packed-world libraries and inlined in
cooperative libraries. This follows paired code-generation measurements; it
does not change equations or introduce a runtime dispatch. The patch-friction
wrapper is outlined in both mappings to reduce the colored row loop's live
working data; it uses the same local mathematics and iteration budget.

Hard sticking contact trees have an optional pipeline selected automatically
from model layout. It operates on six-DOF rigid response owners, including
welded assemblies. A workgroup per world marks full-patch participants,
classifies their incident rows and finds dynamic connected components without
merging them through a common static boundary. Eligible components have one
anchor, no cycle or incompatible row, and no unchecked cross-component contact.
The direct solve propagates relative twists down the tree and required
`L L^T (v - vHat)` reactions upward. Support, combined friction and numerical
witness-displacement checks precede publication. Accepted rows bypass PGS.

Graph and candidate buffers are linear in articulations and row capacity.
An edge owns slot `floor(normalRow / 3)`; complete row families do not overlap.
Negative edge codes encode separated three-row point families, while `INT_MIN`
marks unused slots. Parallel preparation precedes deterministic adjacency
construction. `parent[worldBoundary]` records a completed topology for reuse
in the terminal pass of the same substep; forces, targets, and inactive-contact
validity are rechecked. Position assembly rebuilds it next substep. This cache
does not substitute for geometric history or carry stale rows across frames.
Layouts without equal contiguous articulation windows compile out this path.
