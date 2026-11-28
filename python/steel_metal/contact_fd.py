"""Contact-only signed differences in a dedicated batch of serial Steel worlds."""

import ctypes
from operator import index

import mlx.core as mx

from . import _native
from .errors import UnsupportedModelError
from .proxy_mlx import _RecordedBuffer


class _SolvedVelocity(_RecordedBuffer):
    def __init__(self, sim):
        self.shape = (sim.worlds, sim.dofs_per_world)
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_fd_velocity(sim._handle, ctypes.byref(self.ptr))
        )


class _ProbeSteps(_RecordedBuffer):
    def __init__(self, batch, steps):
        self.shape = (
            steps,
            batch.base,
            len(batch.supports) * 4,
            batch.sim.dofs_per_world,
        )
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_fd_step(batch.sim._handle, steps, ctypes.byref(self.ptr))
        )


class ContactProbeBatch:
    """Probe one gap and three incident-velocity components on each support.

    The scratch simulator has (1 + 8 * len(supports)) * base worlds in lane-major
    order. Replicate nominal initial states and controls across the lanes. Steel
    copies nominal history into each lane before solving every physics substep.
    """

    def __init__(self, sim, base, supports, *, gap=0.0001, speed=0.02):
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
        _native.check(
            _native.lib.steel_fd_configure(
                sim._handle,
                base,
                feet[0],
                feet[1] if len(feet) == 2 else -1,
                gap,
                speed,
            )
        )
        self.velocity = mx.from_dlpack(_SolvedVelocity(sim), copy=False)
        self.widths = mx.array([gap, speed, speed, speed] * len(feet))[:, None, None]

    def record(self, substeps=None, **inputs):
        """Advance a held control in one submission and return all substeps' raw columns.

        The returned float32 Metal array owns its data across later recordings.
        Its axes are (substep, nominal world, support mode, generalized velocity).
        """
        self.sim._check_open()
        if not hasattr(_native.lib, "steel_fd_step"):
            raise UnsupportedModelError(
                "grouped contact differences require an updated SteelC library"
            )
        count = index(self.sim.substeps if substeps is None else substeps)
        if not 1 <= count <= 0xFFFFFFFF:
            raise ValueError("substeps must be a positive uint32")
        keep = self.sim.set_inputs(**inputs)
        columns = _ProbeSteps(self, count)
        self.sim._pending.clear()
        del keep
        return mx.from_dlpack(columns, copy=False)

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
                "expected a one-substep nominal recording with support_modes=True"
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
        from .proxy_mlx import MLXRecording

        return self.columns(subtract=MLXRecording.support_modes(tape))
