"""Exceptions raised by steel_metal. Each maps one C status code."""


class SteelError(RuntimeError):
    """Base class for every error reported by the simulator."""

    status = -1


class InvalidArgumentError(SteelError, ValueError):
    """A bad shape, dtype, value, handle or model topology."""

    status = 1


class UnsupportedModelError(SteelError):
    """A valid model beyond a Metal kernel limit (DOFs or joints per articulation)."""

    status = 2


class CapacityError(SteelError):
    """A world exceeded max_rows_per_world (constraint rows) or, with the
    collision pipeline, max_contact_pairs_per_world (contact pairs). Under
    on_failure="raise" those worlds are failed until restored."""

    status = 3


class NonFiniteStateError(SteelError, FloatingPointError):
    """A step produced NaN or infinite state. The sim is failed until set_state."""

    status = 4


class MetalError(SteelError):
    """Metal device, allocation, shader compilation or command failure."""

    status = 5


class SimFailedError(SteelError):
    """An earlier step failed; restore a state with Sim.set_state before stepping."""

    status = 6


class NotAvailableError(SteelError):
    """A component this build of the library does not include, such as an
    asset importer for ``steel_metal.load``."""

    status = 8


_BY_STATUS = {cls.status: cls for cls in (InvalidArgumentError, UnsupportedModelError, CapacityError,
                                          NonFiniteStateError, MetalError, SimFailedError, NotAvailableError)}


def raise_for_status(status: int, message: str) -> None:
    raise _BY_STATUS.get(status, SteelError)(message or f"steel status {status}")
