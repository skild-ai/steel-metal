"""Evaluate a recorded serial pullback on MLX's own Metal stream."""

import ctypes
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

from . import _dlpack, _native
from .errors import UnsupportedModelError


class _RecordedBuffer:
    def __init__(self, tape, index, shape):
        self.shape = shape
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_proxy_recorded_buffer(
                tape._handle, index, ctypes.byref(self.ptr)
            )
        )

    def __dlpack_device__(self):
        return _dlpack.KDL_METAL, 0

    def __dlpack__(self, *, stream=None, max_version=None, **kwargs):
        return _dlpack.export_capsule(
            data=self.ptr.value,
            device=self.__dlpack_device__(),
            shape=self.shape,
            owner=self,
            versioned=max_version is not None and max_version[0] >= 1,
            read_only=True,
        )

    def __del__(self):
        if self.ptr:
            _native.lib.steel_proxy_release_buffer(self.ptr)


@lru_cache(maxsize=32)
def kernel(
    n,
    corrected=False,
    free_motion=False,
    contact_rows=False,
    contact_geometry=False,
    support_fd=False,
):
    shader = (
        Path(_native.shader_directory()) / "Serial/BackwardProxy.metal"
    ).read_text()
    inputs = ["mass", "jac", "samples", "gains", "seeds", "normal", "vectors", "params"]
    name = f"steel_vjp_{n}"
    extra_args = []
    if corrected:
        name += "_contact"
        inputs.append("delta")
        extra_args.append("(device const float4*)delta")
    elif free_motion:
        # The optional contact correction precedes the free-motion buffers in proxy_vjp.
        extra_args.append("nullptr")
    if free_motion:
        name += "_free"
        inputs.extend(["columns", "effective", "active"])
        extra_args.extend(["columns", "effective", "(device const float4*)active"])
    if contact_rows:
        name += "_rows"
        inputs.append("rows")
        extra_args.append("(device const float2*)rows")
    if contact_geometry:
        name += "_geo"
        inputs.append("geometry")
        extra_args.append("geometry")

    if support_fd:
        name += "_support_fd"
        inputs.append("supportDifference")
        extra_args.append("supportDifference")

    tail = "".join(f", {arg}" for arg in extra_args)
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=f"#define PROXY_DOFS {n}\n"
        + ("#define PROXY_CONTACT_FD 1\n" if support_fd else "")
        + shader,
        source=f"""
        Config c = {{}};
        c.worlds = uint(params[4]);
        c.probes = uint(params[5]);
        {"c.maxRows = (rows_shape[1] - 1) / (N + 1);" if contact_rows else ""}
        c.duration = params[0];
        c.dt = params[1];
        c.band = params[2];
        c.friction = params[3];
        proxy_vjp(c, mass, (device const float4*)jac, (device const Sample*)samples,
                  (device const float2*)gains, seeds, normal, vectors, out,
                  thread_position_in_grid.x{tail});
        """,
    )


class MLXRecording:
    """Views of one completed interval. Evaluate all dependent MLX work before recording over the tape."""

    def __init__(self, tape):
        if not hasattr(_native.lib, "steel_proxy_recorded_buffer"):
            raise UnsupportedModelError(
                "MLX recordings require an updated serial SteelC library"
            )
        if tape._interval <= 0:
            raise ValueError("expected a recorded interval")
        self.w, self.n, self.p = tape._sim.worlds, tape._sim.dofs_per_world, tape._count
        w, n, p = self.w, self.n, self.p
        shapes = [(w, n, n), (w, p, n, 4), (w, p, 16), (w, n, 2)]
        if tape.free_motion:
            shapes.extend([(w, 2 * n, n), (w, n, n), (w, n, 4)])
        indices = list(range(len(shapes)))
        if tape.contact_rows:
            query = getattr(_native.lib, "steel_proxy_get_contact_row_capacity", None)
            capacity = ctypes.c_uint32(n)
            if query is not None:
                _native.check(query(tape._handle, ctypes.byref(capacity)))
            rows = capacity.value
            indices.append(11 if query is not None else 7)
            shapes.append((w, rows * (n + 1) + 1, 2))
            if tape.contact_geometry:
                indices.append(12 if query is not None else 8)
                shapes.append((w, rows, n))
        self.buffers = [
            mx.zeros(shape)
            if 0 in shape
            else mx.from_dlpack(_RecordedBuffer(tape, i, shape), copy=False)
            for i, shape in zip(indices, shapes, strict=True)
        ]
        self._has_support_modes = tape.support_modes
        dt = tape._sim.dt
        self.params = mx.array(
            [dt * tape._interval, dt, tape._band, tape._friction, w, p]
        )

    @property
    def contact(self):
        """Per-probe normal impulse, total world impulse xyz, and final substep impulse magnitude."""
        sample = self.buffers[2]
        return sample[..., 8], sample[..., 12:15], sample[..., 15]

    @staticmethod
    def grouped_root(tape):
        """Borrow the free root XYZW quaternion at the end of a grouped physics step."""
        return mx.from_dlpack(
            _RecordedBuffer(tape, 9, (tape._sim.worlds, 4)), copy=False
        )

    @staticmethod
    def support_modes(tape):
        """Borrow the analytic contact-only velocity columns, in left/right gap, vx, vy, vz order."""
        return mx.from_dlpack(
            _RecordedBuffer(tape, 10, (tape._sim.worlds, 8, tape._sim.dofs_per_world)),
            copy=False,
        )

    def backward(
        self,
        pose_seed,
        velocity_seed,
        normal_seed,
        impulse_seed,
        contact_delta=None,
        *,
        support_difference=None,
    ):
        if support_difference is not None and not self._has_support_modes:
            raise ValueError(
                "support_difference requires a recording with support_modes=True"
            )
        return recorded_vjp(
            self.buffers
            if support_difference is None
            else [*self.buffers, support_difference],
            self.params,
            pose_seed,
            velocity_seed,
            normal_seed,
            impulse_seed,
            contact_delta,
        )


def recorded_vjp(
    buffers,
    params,
    pose_seed,
    velocity_seed,
    normal_seed,
    impulse_seed,
    contact_delta=None,
):
    """Apply the recorded VJP, optionally adding a per-probe impulse Jacobian (velocity xyz, gap)."""
    w, p, n, _ = buffers[1].shape
    seeds = mx.stack((pose_seed, velocity_seed))
    if (
        seeds.shape != (2, w, n)
        or normal_seed.shape != (w, p)
        or impulse_seed.shape != (w, p, 3)
    ):
        raise ValueError("invalid MLX proxy cotangent shapes")
    inputs = [seeds, normal_seed, impulse_seed]
    if any(x.dtype != mx.float32 for x in inputs):
        raise ValueError("MLX proxy cotangents must be float32")

    # MLX declares inputs shorter than eight elements in Metal's constant address space.
    # The shared native kernel takes device pointers, including for single-world recordings.
    def device_array(a):
        if a.size == 0:
            return mx.zeros(8, dtype=a.dtype)
        if a.size < 8:
            # Repeat complete worlds so row-capacity metadata stays valid.
            return mx.concatenate([a] * ((8 + a.size - 1) // a.size), axis=0)
        return a

    arrays = [device_array(a) for a in [*buffers[:4], *inputs]]
    arguments = [*arrays, params]
    if contact_delta is not None:
        if contact_delta.shape != (w, p, 3, 4) or contact_delta.dtype != mx.float32:
            raise ValueError(
                "expected a float32 contact correction of shape (worlds, probes, 3, 4)"
            )
        arguments.append(contact_delta)
    free_motion = len(buffers) >= 7
    contact_rows = len(buffers) >= 8
    if free_motion:
        arguments.extend(device_array(a) for a in buffers[4:])
    # Keep the legacy cache key, including for callers that pin the historical shader.
    if len(buffers) == 10:
        if (
            contact_delta is not None
            or p < 2
            or p % 2
            or buffers[-1].shape != (w, 8, n)
            or buffers[-1].dtype != mx.float32
        ):
            raise ValueError(
                "expected two equally sampled supports and eight finite-difference contact columns"
            )
        compiled = kernel(n, False, True, True, True, True)
    elif len(buffers) == 9:
        compiled = kernel(n, contact_delta is not None, free_motion, True, True)
    elif contact_rows:
        compiled = kernel(n, contact_delta is not None, free_motion, True)
    else:
        compiled = kernel(n, contact_delta is not None, free_motion)
    return compiled(
        inputs=arguments,
        output_shapes=[(5, w, n)],
        output_dtypes=[mx.float32],
        grid=(w, 1, 1),
        threadgroup=(32, 1, 1),
    )[0]
