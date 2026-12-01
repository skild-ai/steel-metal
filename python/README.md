# steel_metal

Python bindings for the Steel rigid-body solver on Metal. See the [quick start](../README.md#quick-start) to install the bindings and run your first simulation. The [Python API guide](../Documentation/PythonAPI.md) covers controls, buffer lifetime, rollout branching and gradients.

## Development

Run these commands from the repository root with the quick-start virtual environment active.

```sh
python -m pip install -e './python[test]'
Tools/gpu_lock.sh python -m pytest -q python/tests
```

The bindings load `libSteelC.dylib` through ctypes. To use a specific build, set `STEEL_METAL_LIB` to its absolute path. To run outside the checkout, use `python python/stage_native.py` after building the release library. It stages the library together with the solver and collision shader bundles. [Staging options](stage_native.py) · [C header](../Sources/SteelC/CSteel/include/steel.h)
