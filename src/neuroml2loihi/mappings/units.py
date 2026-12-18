"""NeuroML quantity parsing.

NeuroML attributes carry their units in the string (``"250.0pF"``,
``"1.5 ms"``, ``"20.68nA"``). PyNN-exported components use bare numbers in
PyNN's own unit system instead (mV, ms, nA, nF, Hz). This module converts both
to SI floats. It has no Lava dependency, so the parsers can use it.
"""

from __future__ import annotations

import math
import re
from typing import Any

__all__ = ["parse_quantity", "PYNN_UNITS", "SI_PREFIX"]

#: SI prefix multipliers accepted in NeuroML unit strings.
SI_PREFIX: dict[str, float] = {
    "": 1.0,
    "G": 1e9,
    "M": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}

#: Base units, longest first so ``"Hz"`` is not read as an ``"H"`` prefix.
_BASE_UNITS: tuple[str, ...] = ("ohm", "Hz", "per_s", "V", "A", "F", "S", "s")

#: Multipliers for PyNN's bare-number attribute convention, by dimension.
PYNN_UNITS: dict[str, float] = {
    "time": 1e-3,  # ms
    "voltage": 1e-3,  # mV
    "current": 1e-9,  # nA
    "capacitance": 1e-9,  # nF
    "rate": 1.0,  # Hz
    "conductance": 1e-6,  # uS
}

_QUANTITY_RE = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z_µ]*)\s*")

# Unit spellings that are not "<prefix><base>".
_SPECIAL_UNITS: dict[str, float] = {
    "per_ms": 1e3,
    "hour": 3600.0,
    "min": 60.0,
}


def parse_quantity(value: Any, bare_unit: float | None = None) -> float:
    """Convert a NeuroML quantity to an SI float.

    Args:
        value: A number, or a string such as ``"250.0pF"``, ``"-50 mV"`` or
            ``"10000.0Hz"``.
        bare_unit: Multiplier applied when ``value`` carries no unit (for
            PyNN attributes, e.g. ``PYNN_UNITS["time"]``). ``None`` returns
            bare numbers unchanged.

    Returns:
        The quantity in SI units (V, A, F, S, s, Hz).

    Raises:
        ValueError: If the string is not a number with a recognised unit.
    """
    if isinstance(value, bool):
        raise ValueError(f"Cannot parse quantity {value!r}")
    if isinstance(value, int | float):
        number = float(value)
        return number * bare_unit if bare_unit is not None else number

    match = _QUANTITY_RE.fullmatch(str(value))
    if not match:
        raise ValueError(f"Cannot parse quantity {value!r}")
    number = float(match.group(1))
    unit = match.group(2)
    if not math.isfinite(number):
        raise ValueError(f"Quantity {value!r} is not finite")
    if not unit:
        return number * bare_unit if bare_unit is not None else number
    if unit in _SPECIAL_UNITS:
        return number * _SPECIAL_UNITS[unit]
    for base in _BASE_UNITS:
        if unit.endswith(base):
            prefix = unit[: -len(base)]
            if prefix in SI_PREFIX:
                return number * SI_PREFIX[prefix]
    raise ValueError(f"Unsupported unit {unit!r} in {value!r}")
