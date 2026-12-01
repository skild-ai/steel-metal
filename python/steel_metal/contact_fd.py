# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Contact-only signed differences in a dedicated batch of serial Steel worlds."""

import ctypes

import mlx.core as mx
import numpy as np

from . import _native
from .errors import UnsupportedModelError
from .backward_mlx import _RecordedBuffer


class _SolvedVelocity(_RecordedBuffer):
    def __init__(self, sim):
        self.shape = (sim.worlds, sim.dofs_per_world)
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_fd_velocity(sim._handle, ctypes.byref(self.ptr))
        )


class ContactProbeBatch:
    """Probe one gap and three incident-velocity components on each support.

    The scratch simulator has (1 + 8 * len(supports)) * base worlds in lane-major
    order. Replicate nominal initial states and controls across the lanes. Steel
    copies nominal history into each lane before solving every physics substep.
    Each gap direction is a world-space vector, defaulting to +z for each support.
    """

    def __init__(self, sim, base, supports, *, gap=0.0001, speed=0.02, gap_directions=None):
        if not hasattr(_native.lib, "steel_fd_configure"):
            raise UnsupportedModelError(
                "contact differences require a probe-enabled SteelC build"
            )
        sim._check_open()
        feet = [sim.link_index(link) for link in supports]
        if len(feet) not in (1, 2) or len(set(feet)) != len(feet):
            raise ValueError("expected one or two distinct support links")
        self.lanes = 1 + 8 * len(feet)
        if base < 1 or sim.worlds != base * self.lanes:
            raise ValueError(
                "scratch world count must equal base times the number of lanes"
            )
        self.supports = tuple(feet)
        self.base = base
        self.sim = sim
        args = (sim._handle, base, feet[0], feet[1] if len(feet) == 2 else -1, gap, speed)
        self.gap_directions = None
        if gap_directions is None:
            _native.check(_native.lib.steel_fd_configure(*args))
        else:
            configure = getattr(_native.lib, "steel_fd_configure_directions", None)
            if configure is None:
                raise UnsupportedModelError("custom gap directions require an updated SteelC library")
            axes = np.asarray(gap_directions, dtype=np.float32)
            if axes.shape != (len(feet), 3) or not np.isfinite(axes).all():
                raise ValueError("expected one finite xyz gap direction per support")
            norm = np.linalg.norm(axes.astype(np.float64), axis=1, keepdims=True)
            if np.any(norm == 0):
                raise ValueError("gap directions must be nonzero")
            axes = np.ascontiguousarray(axes / norm, dtype=np.float32)
            _native.check(configure(*args, axes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
            self.gap_directions = mx.array(axes)
        self.velocity = mx.from_dlpack(_SolvedVelocity(sim), copy=False)
        self.widths = mx.array([gap, speed, speed, speed] * len(feet))[:, None, None]

    def columns(self, *, subtract=None):
        """Materialize this substep's derivatives, optionally removing the analytic columns."""
        velocity = self.velocity.reshape(self.lanes, self.base, -1)
        columns = ((velocity[2::2] - velocity[1::2]) / (2 * self.widths)).transpose(
            1, 0, 2
        )
        if subtract is not None:
            if subtract.shape != columns.shape:
                raise ValueError(
                    "analytic and measured contact columns must have the same shape"
                )
            columns = columns - subtract
        # The next native physics step reuses the underlying velocity buffer.
        mx.eval(columns)
        return columns

    def correction(self, tape):
        """Return measured minus analytic columns for the matching nominal substep."""
        if not tape.support_modes or tape._interval != 1:
            raise ValueError(
                "expected a one-substep nominal recording with finite_difference=True"
            )
        if (
            tape._support_links != self.supports
            or tape._sim.worlds != self.base
            or tape._sim.dofs_per_world != self.sim.dofs_per_world
            or tape._sim.dt != self.sim.dt
        ):
            raise ValueError(
                "the nominal tape and scratch batch must use matching supports, world layout and dt"
            )
        from .backward_mlx import MLXRecording

        difference = self.columns(subtract=MLXRecording.support_modes(tape, self.gap_directions))
        if self.gap_directions is None:
            return difference
        w, _, n = difference.shape
        per_support = difference.reshape(w, 2, 4, n)
        gap = per_support[:, :, :1] * self.gap_directions[None, :, :, None]
        return mx.concatenate((gap, per_support[:, :, 1:]), axis=2).reshape(w, 12, n)
