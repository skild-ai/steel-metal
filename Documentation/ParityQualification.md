# Newton Steel rigid-body qualification on Apple Metal

This report compares the public rigid-body solver with pinned Newton Steel `8e248b6` and measures the cost of the PR against Steel Metal `main` at `4728251` on an Apple M5. The functional audit covers **53 feature groups and all 59 keyword-only solver options**. The detailed table names the supported execution paths, upstream source and tests for each row. [Full feature comparison](NewtonFeatureParity.md)

## Functional results

| Area | What ran | Result or limit |
| --- | --- | --- |
| Joints and drives | Articulated free roots, hinge, slider, ball, fixed, distance, multi-axis D6, finite drives, limits, mimic, passive properties and loop closures | Both Metal solvers drove a four-bar through 720 substeps. Its closed anchor drifted at most 0.059 mm and its passive rocker moved 0.579 rad. Releasing the closure allowed a 0.913 m gap and left the rocker stationary. |
| Manipulation | Finite-effort arm and fingers, Python-authored two-joint arm pushing a free box, 287-body cup lift and placement | A 240 Hz moving arm lifted its payload 0.250 m, held it for 3 s with 0.00019 mm maximum slip, and reached 0.292 mm maximum penetration after a completed step. Peak palm tracking error was 7.64 mm. Active pushing moved the box about 0.576 m. The parked control moved it less than 0.000001 m. |
| Contacts and materials | Primitive, convex and compound shapes, predictive distance including angular speed, warm start and matching, friction laws, rolling, spin, adhesion, restitution and per-shape materials | Both Metal backends kept a 1 kg body supported at about 10 N when one world's material changed. The expected contact partition changed only in the edited world. Conditioning, finite iteration count and different contact witnesses can change trajectories. |
| Forces, updates and state | Per-world gravity, COM forces/torques, inertia tensors, prescribed motion, joint/material edits, masked resets and solver observations | Serial and colored each released one gravity-loaded latch while its neighbour held within 3 cm. Re-engaging the latch and resetting preserved the edited constraint. Nonorthogonal D6 axes and both finite-effort drive modes were compared with the pinned Newton CPU. A 4 N wrench and the equivalent joint force on a 2 kg free body gave the same analytical acceleration on both backends. Maximum sampled velocity error was 0.000025 m/s. Full-tensor and rotated-frame updates were checked against pinned Newton CPU. |
| Terrain | Native sampled heightfield with transformed leaves, collision filtering and contact reduction | On a 7 × 7 ridged field, reduction retained equilibrium and shortened the substep on both solvers. See the measured table below. |
| Solvers, batching and stability | Serial immediate, serial propagation, colored propagation, per-world reset and sleep/wake, heterogeneous local scenes, factor reuse and row budgets | Tests include a 300-DOF chain and 273 independent colored trees. Different local topologies can share a colored solve. Serial callers construct separate models for heterogeneous topologies. Native Metal buffer and threadgroup limits apply. |
| Excluded by agreement | Positive-stiffness hydroelastic contacts, signed-distance-field contacts, triangle-mesh contacts, cross-solver coupling | The comparison covers ordinary rigid contacts, forces and wrenches on both solvers. |

**Convex geometry.** With the default full support hulls, 37 of 46 corpus scenes compiled strictly. Setting an explicit 256-vertex budget gave 34, and 64 vertices gave 27 on the same compiler. Exact import recovered the hand-on-stairs, toy piano and G1 scenes. The largest ordinary authored convex envelope had 5,583 vertices and a 132-sided face. A separate 139-sided prism preserved the same support load on CPU and Metal. On the small train geometry, the old and expanded hull paths ran at 2.556 and 2.555 ms per frame across four interleaved pairs and produced identical state bytes. [Convex support and collision](Collision.md)

The cylinder-cap and wheel regressions exercise the ordinary convex collision path in both shape orders. Serial Newton rotates body-fixed material witnesses between collision queries. Round contacts retain their center or centerline and signed radius so that spin preserves radial support. A heavy asymmetric free body also uses the energy-preserving angular predictor with a live external torque. In the dense falling-body scene, the tracked body ended inside the pot at (0.230, −0.034, 0.071) m after 480 substeps with detection every fourth substep. With detection every substep, it ended at (0.178, 0.154, 0.071) m. The final frames carried 252 and 703 contacts, respectively. Both used the original producer capacity. The train also traveled along its track at both cadences (0.202 m and 0.047 m). An independent floor-edge capture recovered a support normal with vertical component 0.83036 from a 5.055 mm separation. The seven timed stock comparisons use fresh contacts every substep. These cadence results help interpret trajectory differences in dense contact.

The colored pile is an independent long-horizon check. The solver retains contacts at the distinct penetrating vertices of a nearly planar shape resting against a verified face. A 20 µm deviation from flatness produced four contacts in both shape orders, matching the pinned Newton CPU. Across all 201 bodies, mean motion between frames 900 and 910 fell from 8.36 to 2.33 mm/s, below the existing 5 mm/s settling limit.

On the eight-box conveyor, the Newton preset transported the belt at +1.036 m/s forward and −1.116 m/s in reverse, with −0.0006 m/s measured when parked. The worst gap across all 52 original hinge endpoints and all 720 substeps was 2.43 mm. The native preset comparison appears below.

### Large constraint sets

The native 2,400-substep bridge uses 41 trees, 70 closures and 68 rotors. Its legal row reservation (16,254) needs 65,016 bytes just for impulses. This device supports 32,768 bytes per Metal threadgroup. On `main`, none of the 414 active first-step rows acquired an impulse. The solver now uses device memory for oversized reservations and keeps smaller row caches on chip. The unchanged physical test gave these measurements.

| Bridge measure | Main | PR |
| --- | ---: | ---: |
| Peak angular speed | 70.42 rad/s | 11.58 rad/s |
| Final closure gap | 46.804 m | 0.01467 m |
| Peak closure gap | 46.804 m | 0.03087 m |

At step 60, the corrected Metal gap was 0.008984 m against 0.008987 m on CPU. A second run reducing only the reservation to 2,048 rows gave the same sampled impulses and gaps. The dedicated regression checks active impulses at a large legal capacity. [Bridge audit and structural regression](../Tests/SteelMetalTests/SteelClosureArmatureTests.swift)

**Editing a sleeping support.** Two independent worlds settled a 0.1 m sphere on a stationary prescribed box. Lowering the support by 50 mm gave the sphere a vertical speed of −0.05 m/s on the next 5 ms step and a final center height of 150 mm. Increasing its surface margin by 25 mm gave +1.00 m/s and a final height of 225 mm. Both Metal paths and the pinned Newton CPU reproduced both outcomes. Before the fix, both Metal solvers left the sphere asleep at 200 mm after the margin edit. The unchanged Metal replica stayed asleep with bit-identical coordinates and velocities. Newton briefly woke the unedited sphere, whose position stayed fixed. A mixed broadcast also verified that repeating the same margin leaves an already-updated replica asleep. In a combined colored scene, an authored local support woke its own world and a shared standalone support woke both. A jointed global support excludes contact with a responsive body in a nonzero local world. Only the eligible sphere woke and rose to 225 mm. The excluded sphere stayed asleep at 200 mm. A live geometry change still clears warm impulses across that combined batch. The independent-replica check compared complete state in the unedited replica. Expanding a second platform by 75 mm woke the sphere on both Metal solvers even though only the original platform had a contact before the edit. [Public support-edit regression](../python/tests/test_solver_parity.py)

## Accuracy against Newton

| Scene and quantity | Serial Metal | Colored Metal |
| --- | ---: | ---: |
| Welded four-bar, 250 substeps, max body position error | 0.0164 mm | 0.0166 mm |
| Same weld, max parent force error across four links | 0.0442 N | 0.0454 N |
| Same weld, max parent torque error | 0.00302 N·m | 0.00308 N·m |
| Driven four-bar, 720 substeps, max body position error | 0.0325 mm | 0.000137 mm |
| Same trajectory, max joint angle error | 0.000287 rad | 0.000000417 rad |
| Same trajectory, max joint speed error | 0.0438 rad/s | 0.0000593 rad/s |
| Damped hinge, 1,200 substeps at 240 Hz, max angle error | 0.0000000596 rad | 0.0000000596 rad |
| Same hinge, max angular speed error | 0.000000387 rad/s | 0.000000432 rad/s |

The weld loads peak at 10.37 N and 0.435 N·m in Newton. The four-bar drops freely under gravity. At 1 ms resolution the pinned CPU crank stayed within 0.350° of its analytic solution throughout the quarter-second run. The comparison measured all four links at each step. [Repeat the weld comparison](../Conformance/check_weld_four_bar.py)

The driven four-bar, hinge and floating-base landing use reference motion from the pinned Newton CPU implementation. The 120-step colored landing had maximum position error 0.000691 mm, orientation error 0.00000546 rad and joint speed error 0.000224 rad/s. Published body twist errors were at most 0.0000525 m/s and 0.000276 rad/s. A fresh Newton CUDA run is still needed for direct evidence on GPU-specific solver schedules. [Golden methodology](../Conformance/README.md)

The serial floating-base landing now matches the refreshed Newton trajectory through 120 steps to 0.0113 mm on CPU and 0.0112 mm on Metal. The four-world scene matches through 240 steps to 0.0108 mm on both. Both reference trajectories reproduced bit for bit in independent pinned CPU reruns.

**Four strict one-step comparisons** are the CPU and serial Metal versions of two single-step tests. Each starts a passive or driven chain at Newton's recorded state and checks its next joint speed against a 0.00001 rad/s tolerance. Across 240 independently initialized steps, maximum passive-chain joint-speed errors were 0.0000203 rad/s on CPU and 0.0000315 rad/s on Metal. Driven-chain maximums were 0.0000591 and 0.0000525 rad/s respectively. Separate regression checks bound those residuals and enforce the original tolerances for the other metrics. On CPU, substituting the two mass matrices into the same solve isolated the leading difference to FP32 inertia accumulation about the center of mass versus the articulation origin. The Metal residuals were measured independently. A matrix-entry difference of 0.0000000298 is amplified in these mechanisms. An experimental CPU implementation matched the target on both chains by changing the arithmetic order. In 24 paired full-step timings, it cost 6.48% on the passive chain and 3.97% on the driven chain. The production solver retains its conditioned factorization. The original tolerances remain part of the tests. [Experiment and results](Conformance.md#the-two-remaining-one-step-chain-comparisons)

### Native gallery mechanisms

The [native gallery](Viewer.md#scene-gallery) includes the [Skild shelf models and controls](https://github.com/skild-ai/steel/tree/a8471c460ba7e36b1c4bb6e63eacd28e282b6e5a/examples/shelf). The measurements below used the solver selected by each card. The gripper and delta references are the shelf’s independent exact-constraint integrations. The floating four-bar and DR Legs comparisons used the same model and preset on pinned Newton CPU `8e248b6`.

| Scene and solver | Observed behavior |
| --- | --- |
| Basic mimic joint, serial Metal | Over seven seconds the nut traveled 0.89535 m peak to peak and stayed within 0.000000066 m of the displacement implied by the screw angle. |
| Joint motors, serial Metal | At 0.5 s the 10 N·m arm reached 0.849 rad with row drives and 0.228 rad with augmented drives. The geometry, target, torque caps and step budget were identical. |
| Parallelogram gripper and delta robot, colored Metal | Over the first four seconds the maximum jaw position error was 0.589 mm and the maximum platform position error was 0.554 mm against the published references. |
| Loop fourbar, serial Metal | During four seconds of landing and settling the largest hinge gap was 0.546 mm, versus 0.200 mm on pinned Newton. The final base heights differed (0.005 m and 0.044 m respectively). |
| DR Legs, serial Metal | With the shelf’s default stance, the pelvis settled at 0.27728 m after four seconds, versus 0.27727 m on pinned Newton. The largest closing-hinge separation was 0.089 mm, versus 0.085 mm. |

Two additional DR Legs runs exposed trajectory gaps. In the default stance the colored Metal route tipped over, reaching a pelvis height of 0.048 m at four seconds. With the optional 100 Hz servo animation, serial Metal reached 0.048 m at one second while pinned Newton remained at 0.240 m. The gallery card uses the verified serial stance.

## Performance against committed main

Median wall milliseconds per frame with matching authored inputs. The change column is the geometric mean of the three paired PR/main ratios. The range shows the smallest and largest individual changes.

| Stock scene | Frames | Substeps × iterations | Main ms | PR ms | Paired change | Three-pair range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cup lift and placement | 901 | 2 × 8 | 3.139 | 3.067 | -2.2% | -2.5% to -1.9% |
| Fork and drawer | 841 | 4 × 8 | 5.364 | 5.468 | +2.0% | +1.9% to +2.1% |
| Closed linkages | 360 | 4 × 12 | 1.029 | 1.002 | -1.7% | -5.6% to +3.3% |
| Loaded joint friction | 360 | 4 × 12 | 0.868 | 0.838 | -5.1% | -12.5% to +1.1% |
| Torsional contact | 360 | 4 × 12 | 2.283 | 2.388 | +4.6% | +4.6% to +4.7% |
| Mass-ratio stack | 360 | 8 × 16 | 5.057 | 5.074 | +0.3% | +0.3% to +0.4% |
| Falling-body pile | 240 | 4 × 16 | 7.354 | 7.659 | +4.1% | +4.1% to +4.2% |

Both builds lifted and placed the cup in all four runs. Final target error was 4.56 mm on main and 4.29 mm on the PR. The separate moving-grasp fixture above measures tangential payload drift relative to the hand from 2.2 through 4.9 simulated seconds.

A second four-run cup capture reproduced all 901 tracked poses on each build bit for bit. During lift, carry and lowering, median GPU frame time changed from 3.20 to 3.24 ms, 3.07 to 3.14 ms and 3.07 to 3.16 ms, respectively. After placement, the corresponding times were 2.59 to 2.28 ms. During motion, timing each dispatch separately gave PR-minus-main changes of -0.068 to -0.031 ms for contact refresh, +0.059 to +0.076 ms for contact preparation and +0.010 to +0.028 ms for the solve. Across the full path, the last substep averaged 1,161 scheduled rows on main and 1,139 on the PR. Each build generated its own physical contacts. The separately dispatched stages have additional measurement overhead.

The preceding PR implementation took 3.336 ms/frame for the full cup task against 3.172 ms on main (+5.15% paired). During cup transport, contact refresh and preparation were its largest measured increases. Storing short contact-coloring runs in registers saved 5.87% on the complete cup task in a reversed pair of comparisons using the factored shader. The two-GPU-route regression compares all scheduled contact IDs at 2,048 and 2,049 contacts. Caching each contact's signed gap in its existing row removed six indirect reads during patch construction. On top of the initial register implementation it saved another 1.68% across two full-cup pairs. Each change preserved the tracked and final poses byte for byte. The main comparison above measures the combined production changes directly.

In the 841-frame drawer task, the fork rose 0.371 m on main and 0.370 m on the PR. All 1,676 sampled fork vertices ended over the intended pad on both builds. Minimum side clearance was 34.6 mm on main and 35.1 mm on the PR. The lowest fork point was within 0.001 mm of the pad surface, and the final world positions differed by 12.96 mm.

The 61-frame lift window beginning at frame 445 took **7.366 → 7.400 ms/frame** (+0.7% paired). The fork travelled 0.417 m and moved on all 60 observed transitions. The last substep of each measured frame averaged 184.2 contacts, 25.10 scheduled rows and 19.23 colors on main. On the PR it averaged 191.0 contacts, 24.33 rows and 18.18 colors. Following Newton’s geometry-scaled tolerance for merging neighboring clipped vertices cut the active-window time by 8.8% against the preceding PR implementation. New regression cases check when a narrow clipped feature should produce one, two or four distinct witnesses. Both the fork and the cup completed their motions with the new rule.

A separate replay fed main’s and the final PR’s solve kernels the same prepared buffers at ten active substeps. The PR kernel used 1.15% less GPU time across these substeps, with seven interleaved timed pairs per substep. Every outgoing body twist agreed bit for bit. The largest pose-component difference was 1.2e-07. The earlier optimization to skip synchronization for empty constraint colors had reduced the lift window by 1.76% and preserved the full cup and drawer pose and tracking bytes. End-to-end wall time includes collision detection, preparation and scheduling on each build’s own trajectory. The table above gives end-to-end application time.

The pushing-arm comparison uses a world count each version supports and identical targets and settings for each pair. Each row is a median of per-run mean wall times. Comparisons between solver modes would also change the world count.

| Arm solver, worlds | Drive | Main ms/frame | PR ms/frame | Paired change |
| --- | ---: | ---: | ---: | ---: |
| serial, 2 | parked | 1.469 | 1.384 | -5.9% |
| serial, 2 | pushing | 1.979 | 1.879 | -5.1% |
| colored, 1 | parked | 1.028 | 1.007 | -0.7% |
| colored, 1 | pushing | 1.242 | 1.271 | -1.2% |

Additional within-PR controls use two worlds per solve. A closure changes the rocker trajectory, and damping changes energy decay. These times include the resulting physical work.

| Enabled feature | Mode | Off ms/frame | On ms/frame | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Closure | serial | 0.341 | 0.475 | +37.9% |
| Closure | colored | 1.253 | 0.709 | -27.0% |
| Damper | serial | 0.352 | 0.345 | -0.3% |
| Damper | colored | 0.548 | 0.554 | -5.8% |

After 5 simulated seconds the colored slider retained 99.39% of its initial mechanical energy with damping off and 0.0055% with damping on. Both runs matched the same discrete spring equation with the corresponding damping coefficient. Across both modes the largest sampled position error was 0.45 µm.

For a 4 N load on each of 512 independent 2 kg bodies over eight substeps per frame, median batch times were **0.589 ms** for generalized effort on main, **0.609 ms** for the same input on the PR and **0.613 ms** for the PR's equivalent COM wrench. Each run checked the analytical speed across every world.

The secondary G1 throughput case used 4,096 worlds, two substeps, eight iterations, the same 64-vertex collision hull budget, contact detection every substep and sleeping disabled. Median frame time was **30.76 → 31.87 ms** (+3.7% paired).

### Sampled heightfield and contact reduction

The same two worlds, 72 noncoplanar terrain triangles, 1 kg box, gravity, timestep (5 ms) and 16 iterations ran for 4.5 simulated seconds with contact detection every substep. The timer measures wall time per synchronized substep across both worlds. Results are medians of three interleaved runs. The native heightfield was introduced in this PR, so the comparison switches reduction off and on within the PR.

| Solver | Contacts per settled world, off → on | Wall ms/substep, off → on | Change |
| --- | ---: | ---: | ---: |
| Serial with the collision pipeline | 48 → 10 | 2.020 → 0.922 | -54.3% |
| Colored | 46 → 13 | 0.756 → 0.715 | -5.5% |

All 24 world trajectories stayed finite without a capacity overflow. The settled support ranged from 9.99923 to 10.00036 N against 10 N gravity. Maximum horizontal displacement in the settled samples was 0.124 mm.

## Verification and reproduction

| Suite | Collected | Passed | Skipped | Unexpected failures |
| --- | ---: | ---: | ---: | ---: |
| Swift root | 790 | 777 | 13 | 0 |
| Python | 352 | 352 | 0 | 0 |
| Viewer | 62 | 62 | 0 | 0 |

The external stock corpus at `066488d` loaded 46/46 scenes and compiled 37 strictly. All 46 produced a model with lenient import. After 120 frames, 40/46 CPU runs and 43/46 serial Metal runs completed with finite coordinates and rates. The corpus includes authored colored configurations and CPU-unsupported friction laws. The colored cup and drawer task results above use their dedicated runtime. The independent WebGPU capture at the same revision also matched shared initial state, geometry and joint tables for all 46 scenes. A separate corruption test checks that a displaced field or changed physical input fails the comparison. Raw per-scene outcomes are in the evidence bundle.

Of the nine remaining strict serial imports, six specify the colored solver, two request the WebGPU-specific general angular-friction option (drawer and dumbbells), and one requests hydroelastic compliance. The dedicated colored runner accepts the first two groups. The nine cases do not introduce another missing Newton rigid constraint law.

**CPU corpus exceptions** — `compliance`, `cup_unpacking`, `plate_rack`, `rods`, `toaster`, `torsion`.

**Metal corpus exceptions** — `compliance`, `cup_unpacking`, `toaster`.

The hydroelastic compliance scene needs per-contact material arrays. Cup and toaster request combinations rejected by the serial articulated-torsion path. The upstream Newton torsion helper itself requires fixed-normal friction with warm starting disabled. The CPU oracle also rejects the articulated torsion requested by plate rack and torsion, and the coupled friction law in rods. The authored colored cup completed lift and placement. [Pinned Newton torsion restrictions](https://github.com/skild-ai/newton/blob/8e248b653e8f5ca92eb6c2109cb8614181c9757f/newton/_src/solvers/steel/contact_torsion.py#L91-L94)

All 16 public workload/feature/mode combinations passed their physical checks in two independent worlds. The full Python run also exercises NumPy/MLX bindings, model updates and the headless viewer. The Swift suites include the long bridge, moving grasp, Newton conveyor, sustained load, wide articulation, and all 37 supported native CPU demos. A tight 45-box pile peaked at 2,784 rows over 1,200 steps. A density-based initial reservation provides 3,660 rows for that scene; the earlier per-body estimate provided 2,700. A 20-link passive pendulum completed 4,800 steps over 20 seconds. Measured maximum penetration was 8.18 mm against a 10 mm limit. The three separately enabled native accuracy checks in the final section retain their original failures on main and the PR.

The root test count includes opt-in diagnostics for reference refinement, trace and fixture export, benchmarking and the three native acceptance checks discussed below. The separate native run enabled those three and reproduced their failures. The table credits load-deferred benchmark tests only when they subsequently ran and passed. The four strict chain assertions are expected failures and appear separately from unexpected failures in XCTest.

Run the suites from the repository root on a Mac with Metal. Point `STEEL_COLORED_SCENES` and `STEEL_WEBGPU_SCENES` at the pinned stock scene directory, and `STEEL_COLORED_REFERENCE` at the independent WebGPU capture for the packing comparisons. Use the project’s Python environment with the release C library and MLX installed. The raw logs include the separately enabled native checks and any load-deferred benchmarks that were rerun. [Python environment](../python/README.md) · [Reference fixtures](../Conformance/README.md)

```sh
export STEEL_HEAVY=1 STEEL_BENCH_NESTEROV=1 STEEL_TREE_LONG=1 STEEL_NATIVE_CONTACT=1
Tools/gpu_lock.sh swift test -c release -Xswiftc -enable-testing
Tools/gpu_lock.sh python/.venv/bin/python -m pytest -q python/tests
Tools/gpu_lock.sh swift test --package-path Viewer -c release -Xswiftc -enable-testing
```

The main comparison used matching optimized release builds, scene files from steel-webgpu `066488d`, the same machine and the repository's exclusive GPU lock. Each stock scene starts from its authored state with its own step, iteration and frame budget. The two builds alternate order each round. Each number uses three timed runs per build after one discarded trial. Timers exclude pose file readback. Task success, tracked motion and final poses were recorded alongside timing. Higher elapsed time means slower.

For the four public feature pairs, run both values of `--feature` and both values of `--mode`. The existing A/B runner accepts `--colored-folder` and alternates the two optimized executables. For the active drawer window, use `drawer_fork --contacts-every-substep --warmup 445 --frames 61`. Supply each checkout’s own release binary and Metal resources. [Workload definitions](../Conformance/functional_workloads.py) · [Paired benchmark command](Performance.md#benchmarking)

```sh
Tools/gpu_lock.sh python Conformance/functional_workloads.py arm-push --mode serial --worlds 2 --feature on
Tools/gpu_lock.sh python Conformance/functional_workloads.py four-bar --mode colored --worlds 2 --feature off
Tools/gpu_lock.sh .build/release/steel-bench --mode colored "$STEEL_COLORED_SCENES/cup_unpacking" --contacts-every-substep --warmup 0 --frames 901 --task
```

## Remaining limits and priorities

1. **Application throughput.** The cup and drawer tests check placement at the authored contact cadence. Phase timings identify which parts of pickup and transport changed. The stock torsion and falling-body pile provide separate measurements for angular contact response and dense stacking. In the torsion test, the 1 cm fingertip patch held the bar level on both builds. With zero radius it swung 51.73° on main and 51.40° on the PR. The middle and late windows spent an additional 0.062 and 0.150 ms in the solve. Late active rows rose from 19.5 to 21.6. In the pile, the largest middle-window increase was 0.134 ms in narrow phase. Late in the run, narrow phase, contact refresh and solve added 0.061, 0.059 and 0.053 ms respectively. Each solver followed its own trajectory. The tracked toy finished inside the pot on both versions. The performance tables give end-to-end cost at the authored settings. Drawer contact counts, active colors and sleeping state change with the physical trajectory. The timed lift and the final rest are both part of the qualification. A shortcut that skipped zero warm starts changed the resulting trajectory and was discarded.
2. **Independent GPU references.** The Newton reference ran on Warp CPU. A pinned Newton CUDA trace is still needed for GPU-specific friction laws, momentum, solve ordering and sleep/wake under combined loads. The four historical teacher-forced residuals remain separately visible above.
3. **Stacking and less regular scenes.** At the original budget the CPU solver held 30/40 seeds on the PR and 27/40 on committed main, including 5/5 and 4/5 of the standard seeds respectively. Eight improved and five regressed on the expanded set. The first five on serial Metal held 4/5 on each build. Seed 385 fell at substep 301 on main and 328 on the PR. That survey measures sensitivity to initial conditions, and the strict-assembly pass counts in the scene corpus measure a different property. Assess a new fixture by its actual motions and loads.
4. **Public interfaces and geometry limits.** The serial path uses separate model allocations for different topologies. The combined colored solver can handle different local trees. The serial built-in collision path fixes shape geometry at construction. For live collider pose, donor geometry, gap and margin editing, use the serial external collision pipeline or native colored. Terrain donors must preserve the triangle count. Raw face-side feature IDs use 14 bits. The largest tested face had 139 sides. The colored Python interface has a narrower set of device-bound controls and asynchronous state operations than native Swift. See the feature table for the supported combinations. [Detailed source and test comparison](NewtonFeatureParity.md)

5. **Three native-preset stress checks reproduce failures on committed main.** These optional tests exercise Steel Metal’s own integrator and friction law. In the reverse conveyor test with relative closure compliance 0.02, both main and the PR reached about 32.15 mm at step 119 against a 20 mm limit. At the identical timestep and two iterations the Newton preset stayed within 2.43 mm. Holding the native options fixed except for setting relative compliance to zero brought its worst reverse gap to 5.28 mm. The strict separating-impact test overshot its position tolerance at 60 Hz and 120 Hz, by measured position errors of 0.916 and 0.104 mm against a 0.003 mm tolerance. Terminal speeds passed. In a separate point-friction test, a 20-body chain under sliding load reached only 0.00108 m/s on serial Metal against 0.02708 m/s analytically. Static holding passed. Main and the PR failed the same assertions in the impact and friction tests. All three original checks and limits remain executable.
