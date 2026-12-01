# Benchmarking

Build the release benchmark and run it on a Newton scene folder. This example uses a fixture from the checkout.

```sh
swift build -c release --product steel-bench
Tools/gpu_lock.sh .build/release/steel-bench --mode colored Tests/AssetsTests/Fixtures/d6 --warmup 10 --frames 60
```

Report wall time per completed frame for latency and world-frames per second for throughput. Record the chip, scene, world count, substeps, iterations, contact detection cadence and submission mode. A frame includes all its substeps and the completion wait for a synchronous run.

When comparing builds, keep the inputs and settings identical, warm both, interleave rounds and discard the first round. Check that neither run overflowed and that any task-specific success condition still holds. Use uninstrumented runs for timing and separate profiled runs to attribute GPU cost. [A/B runner](../Tools/ab_bench.py) · [Serial benchmark options](../Tools/steel-bench/main.swift) · [Colored benchmark options](../Tools/steel-bench/ColoredBench.swift)
