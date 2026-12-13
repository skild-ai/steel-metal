# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""One reusable tangent-space VJP for a serial Metal control step."""

import ctypes

import numpy as np

from . import _native as native
from .errors import InvalidArgumentError, UnsupportedModelError


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class BackwardTape:
    def __init__(self, sim, *, implicit_regularization=0.0):
        sim._check_open()
        if sim.solve_mode != "serial":
            raise UnsupportedModelError("the backward tape requires the serial solver")
        self._sim = sim
        self._subtapes = []
        self._interval = 0
        self._response_version = 0
        self._handle = ctypes.c_void_p()
        native.check(native.lib.steel_backward_create(sim._handle, ctypes.byref(self._handle)))
        self._implicit_regularization = 0.0
        if implicit_regularization != 0.0:
            self.implicit_regularization = implicit_regularization
        self.backward_gpu_seconds = 0.0

    def close(self):
        for child in getattr(self, "_subtapes", ()):
            child.close()
        self._subtapes = []
        self._interval = 0
        if getattr(self, "_handle", None):
            native.lib.steel_backward_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    @property
    def implicit_regularization(self):
        """Backward-only contact/friction Tikhonov regularization (zero disables explicit damping)."""
        return self._implicit_regularization

    @implicit_regularization.setter
    def implicit_regularization(self, value):
        val = float(value)
        if not np.isfinite(val) or val < 0.0:
            raise InvalidArgumentError("implicit_regularization must be finite and nonnegative")
        if not self._handle:
            raise InvalidArgumentError("closed backward tape")
        native.check(native.lib.steel_backward_set_implicit_regularization(self._handle, val))
        if val != self._implicit_regularization:
            self._response_version += 1
        for child in self._subtapes:
            child.implicit_regularization = val
        self._implicit_regularization = val

    @property
    def method(self):
        """State pullback selected by the native solver for this tape."""
        return "implicit_endpoint"

    def step(self, substeps=None, **inputs):
        """Advance the normal serial simulation and replace the recorded interval.
        Returns the GPU duration of the instrumented forward command in seconds.
        """
        self._sim._check_open()
        if not self._handle:
            raise InvalidArgumentError("closed backward tape")
        n = self._sim.substeps if substeps is None else substeps
        if not isinstance(n, (int, np.integer)) or not 1 <= n <= 0xFFFFFFFF:
            raise InvalidArgumentError("substeps must be a positive uint32")
        self._interval = 0
        self._response_version += 1
        if n > 1:
            while len(self._subtapes) < n:
                self._subtapes.append(
                    BackwardTape(self._sim, implicit_regularization=self.implicit_regularization)
                )
            sequence = self._subtapes[:n]
            elapsed = self._record_steps(sequence, True, inputs)
            self._interval = int(n)
            return elapsed
        keep = self._sim.set_inputs(**inputs)
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_backward_step(self._handle, int(n), ctypes.byref(elapsed))
        )
        self._interval = int(n)
        self._sim._pending.clear()
        del keep
        return elapsed.value

    @staticmethod
    def step_sequence(tapes, **inputs):
        """Record one physics substep on each of a sequence of distinct tapes."""
        return BackwardTape._record_steps(tapes, False, inputs)

    @staticmethod
    def _record_steps(tapes, held_interval, inputs):
        tapes = list(tapes)
        if not tapes:
            raise InvalidArgumentError("expected a nonempty sequence of tapes")
        sim = tapes[0]._sim
        if any(t._sim is not sim or not t._handle for t in tapes) or len(
            set(tapes)
        ) != len(tapes):
            raise InvalidArgumentError(
                "expected distinct open tapes from one simulator"
            )
        sim._check_open()
        retained = sim.set_inputs(**inputs)
        handles = (ctypes.c_void_p * len(tapes))(*(t._handle for t in tapes))
        elapsed = ctypes.c_double()
        for t in tapes:
            t._interval = 0
            t._response_version += 1
        flags = native.BackwardRecordFlag(0)
        if held_interval:
            flags |= native.BackwardRecordFlag.HELD_INTERVAL
        native.check(
            native.lib.steel_backward_record_steps(
                handles, len(tapes), flags, ctypes.byref(elapsed)
            )
        )
        for t in tapes:
            t._interval = 1
        sim._pending.clear()
        del retained
        return elapsed.value

    @property
    def substeps(self):
        """Individual physics tapes in chronological order for a held control interval."""
        return (
            tuple(self._subtapes[: self._interval]) if self._interval > 1 else (self,)
        )

    @staticmethod
    def backward_sequence(tapes, grad_q, grad_qd, *, return_solver_residuals=False):
        """Differentiate a contiguous rollout, treating anchors predating the rollout as given.

        Returns each substep's input cotangents in forward order. The first entry
        contains the initial state gradient. Sum control cotangents across the
        substeps over which a control was held. Optional residuals include
        per-world contact and adjoint residuals in chronological order.
        """
        steps = [step for tape in tapes for step in tape.substeps]
        if not steps or any(t._sim is not steps[0]._sim or not t._handle or not t._interval for t in steps):
            raise InvalidArgumentError("expected completed endpoint tapes from one simulation")
        shape = (steps[0]._sim.worlds, steps[0]._sim.dofs_per_world)
        q, v = (np.ascontiguousarray(seed, dtype=np.float32) for seed in (grad_q, grad_qd))
        if q.shape != shape or v.shape != shape:
            raise InvalidArgumentError(f"expected a pair of tangent seeds shaped {shape}")
        handles = (ctypes.c_void_p * len(steps))(*(s._handle for s in steps))
        stacked = np.ascontiguousarray(np.stack([q, v]))
        output = np.empty((len(steps), 5, *shape), dtype=np.float32)
        elapsed = (ctypes.c_double * len(steps))()
        args = (handles, len(steps), _ptr(stacked), q.size, _ptr(output), elapsed)
        if return_solver_residuals:
            apply = native.lib.steel_backward_apply_endpoint_sequence_with_residuals
            values = np.empty((len(steps), shape[0], 5), dtype=np.float32)
            native.check(apply(*args, _ptr(values), values.size))
        else:
            native.check(native.lib.steel_backward_apply_endpoint_sequence(*args))
        for step, seconds in zip(steps, elapsed):
            step.backward_gpu_seconds = seconds
        names = ("q_tangent", "qd", "target_pos", "target_vel", "joint_torque")
        gradients = [dict(zip(names, step)) for step in output]
        if return_solver_residuals:
            fields = ("normal_m_s", "tangent_m_s", "angular_rad_s", "adjoint_relative")
            report = dict(zip(fields, np.moveaxis(values[..., :4], -1, 0)))
            report["roundoff_accepted"] = values[..., 4].astype(bool)
            return gradients, report
        return gradients

    def backward(self, grad_q, grad_qd, *, return_solver_residuals=False):
        """Optionally return (gradients, residuals) for a hard endpoint tape.

        Residual arrays are shaped (substeps, worlds) and use the supplied loss seed.
        """
        gradients = BackwardTape.backward_sequence(
            [self], grad_q, grad_qd,
            return_solver_residuals=return_solver_residuals,
        )
        if return_solver_residuals:
            gradients, residuals = gradients
        self.backward_gpu_seconds = sum(
            t.backward_gpu_seconds for t in self.substeps
        )
        result = gradients[0].copy()
        for key in ("joint_torque", "target_pos", "target_vel"):
            result[key] = sum(g[key] for g in gradients)
        return (result, residuals) if return_solver_residuals else result
