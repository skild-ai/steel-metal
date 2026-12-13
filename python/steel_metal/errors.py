# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by steel_metal. Each maps one C status code."""


class SteelError(RuntimeError):
    """Base class for every error reported by the simulator. ``element`` names the
    model element the error is about, or is "" when there is none."""

    status = -1
    element = ""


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


class RowCapacityError(CapacityError):
    """A world exceeded max_rows_per_world (constraint rows). Raise
    ``max_rows_per_world`` to at least the demanded row count named in the message."""

    status = 11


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


class AssetError(SteelError, ValueError):
    """An asset file (URDF, MJCF, USDA, or a mesh it references) is unreadable,
    malformed or inconsistent. ``element`` names the file element, for example
    ``robot/joint[@name='elbow']`` or ``arm.urdf:12``."""

    status = 9


class UnsupportedFeatureError(UnsupportedModelError):
    """The model uses a feature the solver cannot represent (strict loading).
    ``element`` is the description path, for example ``joints[3] (elbow).mimic``;
    ``load(..., lenient=True)`` approximates instead and lists it in
    ``import_report``."""

    status = 10


_BY_STATUS = {cls.status: cls for cls in (InvalidArgumentError, UnsupportedModelError, CapacityError,
                                          RowCapacityError, NonFiniteStateError, MetalError, SimFailedError,
                                          NotAvailableError, AssetError, UnsupportedFeatureError)}


def raise_for_status(status: int, message: str, element: str = "") -> None:
    message = message or f"steel status {status}"
    if status == CapacityError.status and "row capacity exceeded" in message:
        message += " (in Python: Sim(..., max_rows_per_world=N))"
    error = _BY_STATUS.get(status, SteelError)(message)
    error.element = element
    raise error
