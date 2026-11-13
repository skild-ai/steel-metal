# steel-metal

The Steel rigid-body solver on Metal, for reinforcement-learning training and simulation
engineering on Apple silicon. Simulation only.

Status: just imported. See [PLAN.md](PLAN.md) for what is here, where it came from and what is next.

## Build and test

Modules: `SteelCore` (math, scene description, contact stream types) and `SteelMetal` (the FPGS
solver, CPU reference and Metal kernels).

```bash
swift build                     # library targets
swift build --build-tests       # also compiles the test targets

swift test --filter SteelCoreTests                     # core tests, debug build, a few seconds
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
