# Serial backward support and validation

The default serial pullback uses the current articulated state and a scene-derived contact manifold. The configured hard solver supplies every forward trajectory. A separate detector can expand the candidate gap without changing the collision thickness, hard rows or warm-start history. The backward solve combines one normal and two Coulomb tangent impulses per witness, with off-diagonal coupling between witnesses and between articulations. A world with active rolling, spin or torsion rows uses the extended hard-row derivative to include its angular impulse budget.

The coupled contact solve starts from the recorded hard impulses where available. It uses at most 24 iterations and takes the implicit derivative at the lowest-residual iterate. A difficult world can select a damped derivative, reported through the tape's diagnostics.

## Backward support matrix

| Quantity | Supported behavior and limits |
|---|---|
| Rigid articulation and drives | Fixed, revolute, prismatic, ball, ordered D6 and floating-root joints in Newton semi-implicit trees. Tests cover ball and D6 pendulums, multiple floating roots, a branched four-leg tree, scalar motor saturation and position stops. Kinetic-flow scalar trees with constant mass support prismatic chains and single-axis rotors. |
| Isolated anisotropic floating body | The tape uses the continuous gyroscopic differential. Short signed tests cover a moderately spinning rectangular box in air and in contact. The separate nonlinear Cayley microsteps in the hard gyroscopic solve are approximated at larger rates. |
| Two moving endpoints | A single generalized contact Jacobian includes both endpoints. Tests exercise oblique rails in separate articulations and between siblings. Box, capsule, cylinder, cone, ellipsoid and convex-hull contacts have signed tests in selected directions. |
| Touchdown and near misses | A smooth normal response uses the signed gap and incident velocity inside the query band. Tests cover approach and separation, a remote sphere, and opposite sides of a box edge with no user-authored probe. A scalar frictionless test differentiates the positive root of the barrier equation independently. |
| Friction, redundant supports and normal regularization | The two tangent impulses share a Coulomb disk conditional on the normal impulse. All simultaneous supports interact through the articulated mass. The captured hard normal regularizer respects the forward hard-target flag. Tests cover sticking, sliding, two-support load transfer, batched contact systems with different numbers of rows and friction edits in individual worlds. |
| Angular friction | When rolling, spin or patch torsion is active, the selected hard-row derivative covers the whole world to preserve shared load and friction budgets. Tests cover both rotation signs and stick/slide. In such a world the extended-row derivative has no pre-contact response for an absent row. |
| Persistent anchors | Fresh anchors have zero displacement derivative. A retained anchor differentiates both current material motion and the two body-local points at its recorded birth. The sequence VJP accumulates those contributions at the birth state. Tested before and after anchor creation at two perturbation widths, with a warmed simulator, partial-world reset and native/MLX agreement. Feature reassignment, hard two-sample patch resampling and normal transport at a changing contact frame are approximate. |
| Geometry | The backward collision query supplies surface witnesses. The pose derivative includes articulated witness velocity and material levers on the captured feature. General derivatives of moving normals, changing closest points, mesh feature switches and changes of candidate membership are incomplete. |
| Impulse losses | Per-link hard impulses are apportioned to authored sites, with a local sphere/plane or sphere/box derivative for the readout. State losses use the coupled scene derivative. |
| Optional contact finite differences | A dedicated hard-Steel scratch batch measures a configurable world-space gap direction and three incoming velocity directions per support. Raw columns support one or two links on stationary geometry. The MLX replacement supports two equally sampled links and subtracts the corresponding analytic columns once. |
| Other solver features | Nonlinear kinetic-flow integration, non-root free joints, active floating-root velocity limits, prescription, passive material and joint friction, closure/mimic sensitivities, restitution, adhesion, changed regularization parameters and a separate impact-velocity pass lack complete derivatives. The tape approximates a converged response. Short PGS solves can have different local slopes. |
| Backend and size | Serial Metal with matching articulation, body, joint and DOF topology across batched worlds. Each world's dense contact solve uses quadratic preparation storage in its candidate count and a device-capacity check. The tape releases temporary solver storage after recording. Forward-only simulators allocate row observations when first needed. |

For scenes with a bounded contact workspace, the native tape queries and sorts candidates, builds sites, and carries anchor history within each hard step's Metal command. This includes the first step and changes of candidate band. Larger scenes use exact-sized host packing. When grouped tapes provide the next band, that path can prefetch its candidate query. State and material edits invalidate affected anchor history and discard prefetched results. Tape instances share compiled pipelines and own their recorded buffers. The state VJP uses one Metal thread per world for its dense contractions.

See the [Python API](PythonAPI.md#serial-backward-proxy) for tape usage and contact solve diagnostics.

## Regression tests

The tests construct their own scenes and run against the serial Metal solver. They check hard-forward parity, compare derivatives with closed-form responses and signed perturbations, and exercise retained anchors, batch recording, and NumPy and MLX agreement. The finite-difference suite also compares scratch-batch results with independently perturbed Steel worlds.

The commands below run the suite on Apple silicon with NumPy, pytest, and MLX installed.

```sh
swift build -c release --product SteelC -j 1
swift test -c release -j 1 --filter 'SteelBackwardProxyTests|ContactHostRecordsTests'
export STEEL_METAL_LIB="$PWD/.build/release/libSteelC.dylib"
export STEEL_METAL_RESOURCES="$PWD/.build/release"
export PYTHONPATH="$PWD/python"
python -m pytest -q python/tests/test_backward_proxy.py \
  python/tests/test_contact_fd.py python/tests/test_scene_contact_blocks.py \
  python/tests/test_live_contact_history.py
```
