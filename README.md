# steel-metal

The Steel rigid-body solver on Metal, for reinforcement-learning training and simulation
engineering on Apple silicon. Simulation only.

Status: just imported. See [PLAN.md](PLAN.md) for what is here, where it came from and what is next.

## Run a demo

```bash
swift run -c release --package-path Viewer steel-viewer demo robotdrop
swift run -c release --package-path Viewer steel-viewer list
swift run -c release --package-path Viewer steel-viewer urdf Tests/SteelAssetsTests/Fixtures/two_link_arm.urdf --worlds 4
swift run -c release --package-path Viewer steel-viewer mjcf Tests/SteelAssetsTests/Fixtures/hopper.xml
swift run -c release --package-path Viewer arm-push-box     # a URDF arm scripted by joint name
swift run -c release --package-path Viewer steel-viewer scene Conformance/golden/floating_base
swift run -c release --package-path Viewer steel-viewer demo armsweep --worlds 16 --backend metal-serial
swift run -c release --package-path Viewer steel-viewer demo pyramid --headless --frames 90 --output pyramid.png
```

The viewer is the nested package `Viewer/` ([Documentation/Viewer.md](Documentation/Viewer.md));
it needs the `metal-sim-renderer` repository checked out next to this one (a path dependency until
the renderer has a remote URL). Demos meant to be actuated run their default controller
([Documentation/Control.md](Documentation/Control.md)); `swift run -c release steel-demo run <name>`
runs the same demos headless without the renderer ([Documentation/Demos.md](Documentation/Demos.md)).
From Python, `steel_metal.viewer` shows a live `Sim` while your loop steps it.

Robots and scenes come in as a `SceneDescription` (SteelScene): written in Swift, or imported from
URDF, MJCF or USDA (SteelAssets), or converted from a Newton scene folder (the optional
SteelSceneIO + SteelNewtonScene interop). See [Documentation/Assets.md](Documentation/Assets.md).

## Build and test

Modules: `SteelCore` (math, scene description, contact stream types), `SteelControl`
(controllers: set-points, keyframes, baked-target playback, closures) and `SteelMetal` (the FPGS
solver, CPU reference and Metal kernels).

```bash
swift build                     # library targets
swift build --build-tests       # also compiles the test targets

swift test --filter SteelCoreTests                     # core tests, debug build, a few seconds
swift test --filter SteelControlTests                  # controllers, a few seconds
swift test --package-path Viewer                       # viewer, headless (needs a Metal device)
swift test -c release --filter SteelMetalTests         # solver fast tier, about 7 minutes
FPGS_HEAVY=1 swift test -c release --filter SteelMetalTests   # adds the heavy tier
```

Run the solver tests in release: the solver is 15 to 20 times slower at `-Onone` and the gates
were calibrated on optimised floating point. The fast tier is the default; `FPGS_HEAVY=1` adds
long-horizon gauntlets, stack stress, jitter and throughput tests, and throughput tests also
check GPU load first (`FPGS_PERF_MAX_GPU_LOAD`, default 20%). A few other tests are opt-in
through their own environment variables and report a skip message naming them.

Tests that need the demo scenes or the AVBD contact producers from `avbd-metal` are set aside in
[Tests/Quarantine](Tests/Quarantine/README.md), which is not part of any target.
