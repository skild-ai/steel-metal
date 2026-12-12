# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by steel_metal. Each maps one C status code."""

import re
from typing import Optional


_ROW_CAPACITY_WORLDS_RE = re.compile(r"row capacity exceeded in (\d+) of (\d+) worlds")
_ROW_CAPACITY_DEMAND_RE = re.compile(r"largest demand is (\d+) rows")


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


class RowCapacityError(CapacityError):
    """A world exceeded ``max_rows_per_world`` (per-world constraint row budget).

    Subclass of :class:`CapacityError` so callers catching ``CapacityError`` continue
    to work, while callers distinguishing row-budget configuration errors from
    contact-pair/collision-budget overflows or numeric ``NonFiniteStateError`` can
    catch ``RowCapacityError`` directly.
    """

    status = 11

    def __init__(
        self,
        message: str,
        *,
        largest_demand: Optional[int] = None,
        affected_worlds: Optional[int] = None,
        total_worlds: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.largest_demand = largest_demand
        self.affected_worlds = affected_worlds
        self.total_worlds = total_worlds


_BY_STATUS = {cls.status: cls for cls in (InvalidArgumentError, UnsupportedModelError, CapacityError,
                                          NonFiniteStateError, MetalError, SimFailedError, NotAvailableError,
                                          AssetError, UnsupportedFeatureError, RowCapacityError)}


def raise_for_status(status: int, message: str, element: str = "") -> None:
    message = message or f"steel status {status}"
    if status == RowCapacityError.status or (status == CapacityError.status and "row capacity exceeded" in message):
        worlds_match = _ROW_CAPACITY_WORLDS_RE.search(message)
        demand_match = _ROW_CAPACITY_DEMAND_RE.search(message)
        affected_worlds = int(worlds_match.group(1)) if worlds_match else None
        total_worlds = int(worlds_match.group(2)) if worlds_match else None
        largest_demand = int(demand_match.group(1)) if demand_match else None
        hint_n = str(largest_demand) if largest_demand is not None else "N"
        if "max_rows_per_world=" not in message:
            message += f" (in Python: Sim(..., max_rows_per_world={hint_n}))"
        error: SteelError = RowCapacityError(
            message,
            largest_demand=largest_demand,
            affected_worlds=affected_worlds,
            total_worlds=total_worlds,
        )
        error.element = element
        raise error
    error = _BY_STATUS.get(status, SteelError)(message)
    error.element = element
    raise error
