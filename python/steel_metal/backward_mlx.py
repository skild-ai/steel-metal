# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a recorded serial pullback on MLX's own Metal stream."""

import ctypes
from threading import Lock

import mlx.core as mx
import numpy as np

from . import _dlpack, _native
from ._native import BackwardBuffer


class _RecordedBuffer:
    def __init__(self, tape, index, shape):
        self.shape = shape
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_backward_recorded_buffer(
                tape._handle, index, ctypes.byref(self.ptr)
            )
        )

    @classmethod
    def owned(cls, pointer, shape):
        buffer = cls.__new__(cls)
        buffer.ptr, buffer.shape = pointer, shape
        return buffer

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
            _native.lib.steel_backward_release_buffer(self.ptr)


def _endpoint_seeds(worlds, dofs, pose_seed, velocity_seed):
    seeds = mx.stack([pose_seed, velocity_seed], stream=mx.gpu)
    if seeds.shape != (2, worlds, dofs) or seeds.dtype != mx.float32:
        raise ValueError("expected float32 tangent seeds shaped (worlds, DOFs)")
    return seeds


def _metal_endpoint_vjp(seeds, count, apply, *interval):
    _, worlds, dofs = seeds.shape
    seeds = mx.contiguous(seeds, stream=mx.gpu)
    mx.eval(seeds)
    pointer, offset, _, _ = _dlpack.metal_span(seeds)
    out = ctypes.c_void_p()
    _native.check(apply(*interval, pointer, offset, worlds * dofs, ctypes.byref(out)))
    return mx.from_dlpack(_RecordedBuffer.owned(out, (count, 5, worlds, dofs)), copy=False)


class EndpointReverseCursor:
    """Reverse recorded endpoint tapes once, in order from the last physics substep.

    Each apply consumes the interval [start, start + count). Add the local loss
    and policy feedback to its incoming state gradient. The cursor carries the
    separate impulse and friction-anchor gradients between calls. Create a new
    cursor for each traversal and close it after the final pullback.
    """

    def __init__(self, tapes):
        self._lock = Lock()
        self._handle = ctypes.c_void_p()
        steps = [step for tape in tapes for step in tape.substeps]
        if not steps or any(t._sim is not steps[0]._sim or not t._interval or not t._handle for t in steps):
            raise ValueError("expected completed tapes from one simulator")
        self._worlds, self._dofs = steps[0]._sim.worlds, steps[0]._sim.dofs_per_world
        self._count = len(steps)
        handles = (ctypes.c_void_p * len(steps))(*(t._handle for t in steps))
        _native.check(_native.lib.steel_backward_cursor_create(handles, len(steps), ctypes.byref(self._handle)))

    def apply(self, start, count, pose_seed, velocity_seed):
        """Return per-substep (pose, velocity, position target, velocity target, torque) gradients."""
        seeds = _endpoint_seeds(self._worlds, self._dofs, pose_seed, velocity_seed)
        with self._lock:
            if not self._handle or start < 0 or count <= 0 or start + count > self._count:
                raise ValueError("expected an open cursor and a nonempty interval within the recording")
            return _metal_endpoint_vjp(
                seeds, count, _native.lib.steel_backward_cursor_apply_metal, self._handle, start, count,
            )

    def apply_host(self, start, count, seeds):
        """Consume (2, worlds, DOFs) NumPy seeds and return synchronized NumPy gradients."""
        if (
            not isinstance(seeds, np.ndarray)
            or seeds.shape != (2, self._worlds, self._dofs)
            or seeds.dtype != np.float32
        ):
            raise ValueError("expected float32 pose and velocity seeds shaped (2, worlds, DOFs)")
        with self._lock:
            if not self._handle or start < 0 or count <= 0 or start + count > self._count:
                raise ValueError("expected an open cursor and a nonempty interval within the recording")
            seeds = np.ascontiguousarray(seeds)
            out = np.empty((count, 5, self._worlds, self._dofs), dtype=np.float32)
            _native.check(_native.lib.steel_backward_cursor_apply_host(
                self._handle, start, count, seeds.ctypes.data, self._worlds * self._dofs, out.ctypes.data))
            return out

    def close(self):
        with self._lock:
            if self._handle:
                _native.lib.steel_backward_cursor_destroy(self._handle)
                self._handle = None

    def __del__(self):
        self.close()


class MLXRecording:
    """Views of one completed interval. Evaluate all dependent MLX work before recording over the tape."""

    def __init__(self, tape, *, _single=False):
        if tape._interval <= 0:
            raise ValueError("expected a recorded interval")
        steps = tape.substeps
        tape = steps[0]
        self.w, self.n = tape._sim.worlds, tape._sim.dofs_per_world
        self._executed_response = self._executed_version = None
        self._sequence_key = self._sequence_response = None
        self._following = (
            [] if _single else [MLXRecording(t, _single=True) for t in steps[1:]]
        )
        self._sim = tape._sim
        self._tape = tape

    @property
    def executed_response(self):
        """Materialize full endpoint columns only if an MLX graph requests them."""
        version = self._tape._response_version
        if version != self._executed_version:
            shape = (self.w, 2, self.n, 5, self.n)
            self._executed_response = mx.from_dlpack(
                _RecordedBuffer(self._tape, BackwardBuffer.EXECUTED_RESPONSE, shape), copy=False)
            self._executed_version = version
        return self._executed_response

    @staticmethod
    def _physics_records(recordings):
        records = [step for r in recordings for step in (r, *r._following)]
        if not records or any(r._sim is not records[0]._sim or not r._tape._interval for r in records):
            raise ValueError("expected scene contact recordings from one simulation")
        return records

    @staticmethod
    def _apply_endpoint_seeds(records, seeds):
        handles = (ctypes.c_void_p * len(records))(*(r._tape._handle for r in records))
        return _metal_endpoint_vjp(
            seeds, len(records), _native.lib.steel_backward_apply_endpoint_sequence_metal, handles, len(records),
        )

    def apply(self, pose_seed, velocity_seed):
        """Apply one endpoint seed immediately, with controls summed over this interval."""
        steps = self.apply_sequence([self], pose_seed, velocity_seed)
        if len(steps) == 1:
            return steps[0]
        return mx.concatenate([steps[0][:2], mx.sum(steps[:, 2:], axis=0)])

    @staticmethod
    def apply_sequence(recordings, pose_seed, velocity_seed):
        """Apply one GPU adjoint to a contiguous endpoint recording. Return gradients per substep."""
        records = MLXRecording._physics_records(recordings)
        seeds = _endpoint_seeds(records[0].w, records[0].n, pose_seed, velocity_seed)
        return MLXRecording._apply_endpoint_seeds(records, seeds)

    @staticmethod
    def _sequence_columns(records):
        # Worlds are independent, so one basis direction serves every world.
        # The resulting constant operator also works under grad, compile and vmap.
        first = records[0]
        key = tuple((r._tape, r._tape._response_version) for r in records)
        if first._sequence_key != key:
            basis = mx.eye(2 * first.n).reshape(2 * first.n, 2, 1, first.n)
            columns = [MLXRecording._apply_endpoint_seeds(
                records, mx.broadcast_to(axis, (2, first.w, first.n))) for axis in basis]
            first._sequence_response = mx.stack(columns)
            first._sequence_key = key
        return first._sequence_response

    @staticmethod
    def backward_sequence(recordings, pose_seed, velocity_seed):
        """Materialize a linear MLX graph and return gradients per physics step."""
        records = MLXRecording._physics_records(recordings)
        first = records[0]
        seeds = _endpoint_seeds(first.w, first.n, pose_seed, velocity_seed)
        if len(records) == 1:
            return [mx.einsum("swi,wsicj->cwj", seeds, first.executed_response)]
        columns = MLXRecording._sequence_columns(records)
        by_world = seeds.transpose(1, 0, 2).reshape(first.w, 2 * first.n)
        gradients = mx.einsum("wi,itcwj->tcwj", by_world, columns)
        return [gradients[i] for i in range(len(records))]

    @staticmethod
    def grouped_root(tape):
        """Borrow the free-root XYZW quaternions in link order at the end of a grouped step.

        Shape is (worlds, roots, 4), with the root axis omitted for one root.
        """
        roots = sum(link.joint == "free" and link.parent < 0 for link in tape._sim.links)
        if not roots:
            raise ValueError("the simulation has no free roots")
        shape = (tape._sim.worlds, 4) if roots == 1 else (tape._sim.worlds, roots, 4)
        return mx.from_dlpack(
            _RecordedBuffer(tape, BackwardBuffer.ROOT_QUATERNIONS, shape), copy=False
        )

    def backward(self, pose_seed, velocity_seed):
        """Return the MLX pullback with control gradients summed over the interval."""
        grads = self.backward_sequence([self], pose_seed, velocity_seed)
        if len(grads) == 1:
            return grads[0]
        return mx.concatenate([grads[0][:2], sum(g[2:] for g in grads)])
