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

## Reproduce

Run the [Swift conformance tests](Conformance.md#running) and [Python tests](../python/README.md). The [functional workloads](../Conformance/functional_workloads.py) accept `--feature on` and `--feature off` for matched runs. See the [benchmark commands](Performance.md#benchmarking) for release timing.
