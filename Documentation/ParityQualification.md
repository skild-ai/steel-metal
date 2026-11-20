# Newton Steel rigid-body qualification on Apple Metal

The [feature comparison](NewtonFeatureParity.md) lists joints, drives, contacts and solver options by execution path. The reference is Newton Steel `8e248b6` on Warp CPU. CUDA-specific behavior still needs a matched GPU reference.

## Accuracy against Newton

| Fixture | Maximum error on serial Metal | Maximum error on colored Metal |
| --- | ---: | ---: |
| Welded four-bar, body position over 250 substeps | 0.0164 mm | 0.0166 mm |
| Driven four-bar, body position over 720 substeps | 0.0325 mm | 0.000137 mm |
| Damped hinge, joint angle over 1,200 substeps | 5.96 × 10⁻⁸ rad | 5.96 × 10⁻⁸ rad |

Four strict one-step chain checks exceed the original joint-speed tolerance of 0.00001 rad/s. Three opt-in native-preset checks also exceed their limits for reverse conveyor closure, separating impact position and sliding speed under load. [Conformance results](Conformance.md)

## Workload coverage

- **Manipulation.** A moving grasp held its payload for three seconds. The cup and drawer fixtures check lift and placement. The pushing-arm control checks that the box moves when the arm is driven and stays at rest when parked.
- **Articulations and contacts.** Tests cover a 300-DOF chain, a bridge with 70 closures, a reversing conveyor and a settling 201-body pile. The ten-cube tower held for 600 steps on 30 of 40 CPU seeds and four of five serial Metal seeds.
- **Terrain.** Both Metal solvers sustained a 1 kg load on a ridged heightfield with contact reduction enabled and disabled.
- **Scene import.** The stock corpus at `066488d` loaded all 46 scenes and compiled 37 in strict serial mode. The independent WebGPU packing checks cover all 46. [Import coverage](Assets.md) · [Packing checks](Colored.md)

## Native gallery mechanisms

Open the [native gallery](Viewer.md#scene-gallery) to run the [Skild joint and drive examples](https://github.com/skild-ai/steel/tree/a8471c460ba7e36b1c4bb6e63eacd28e282b6e5a/examples/shelf). The four-bar and DR Legs use pinned Newton CPU references. The gripper and delta robot use the published linkage references.

| Scene and solver | Observed behavior |
| --- | --- |
| Basic mimic joint, serial Metal | Over seven seconds the nut traveled 0.89535 m peak to peak and stayed within 0.000000066 m of the displacement implied by the screw angle. |
| Joint motors, serial Metal | At 0.5 s the 10 N·m arm reached 0.849 rad with row drives and 0.228 rad with augmented drives. The geometry, target, torque caps and step budget were identical. |
| Parallelogram gripper and delta robot, colored Metal | Over the first four seconds the maximum jaw position error was 0.589 mm and the maximum platform position error was 0.554 mm against the published references. |
| Loop fourbar, serial Metal | During four seconds of landing and settling the largest hinge gap was 0.546 mm, versus 0.200 mm on pinned Newton. The final base heights differed (0.005 m and 0.044 m respectively). |
| DR Legs, serial Metal | With the shelf’s default stance, the pelvis settled at 0.27728 m after four seconds, versus 0.27727 m on pinned Newton. The largest closing-hinge separation was 0.089 mm, versus 0.085 mm. |

DR Legs uses serial Metal for the default stance. Colored Metal tips over in that stance, and the optional animated gait falls early on serial Metal.

## Reproduce

Run the [Swift conformance tests](Conformance.md#running) and [Python tests](../python/README.md). The [functional workloads](../Conformance/functional_workloads.py) accept `--feature on` and `--feature off` for matched runs. See the [benchmark commands](Performance.md#benchmarking) for release timing.
