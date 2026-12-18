"""JSON writing for run artifacts that may hold large numpy arrays.

``json.dump(obj, f, indent=2)`` cannot take an ndarray, and with ``indent`` it
uses the pure-Python encoder, one call per number: the N1575 x 12k-step voltage
(18.9M values) had to become nested lists first (~0.6 GB) and was then encoded
value by value, twice (``states.json``, ``results.json``).

:func:`dump_json` writes the same JSON. Dicts/lists that contain an ndarray are
written item by item; an ndarray is written one row per line, each row through
the C encoder. Everything else goes through ``json.dumps(indent=2)`` unchanged.
"""

from __future__ import annotations

import json
from typing import IO, Any

import numpy as np

_INDENT = 2


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _has_array(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return obj.size > 0
    if isinstance(obj, dict):
        return any(_has_array(v) for v in obj.values())
    if isinstance(obj, list | tuple):
        return any(isinstance(v, np.ndarray | dict | list | tuple) and _has_array(v) for v in obj)
    return False


def _write(obj: Any, f: IO[str], level: int) -> None:
    pad = " " * (_INDENT * level)
    inner = " " * (_INDENT * (level + 1))
    if isinstance(obj, np.ndarray) and obj.ndim >= 2 and obj.size > 0:
        f.write("[")
        for i, row in enumerate(obj):
            f.write(("," if i else "") + "\n" + inner)
            f.write(json.dumps(row.tolist(), separators=(", ", ": ")))
        f.write("\n" + pad + "]")
    elif isinstance(obj, np.ndarray):
        f.write(json.dumps(obj.tolist()))
    elif isinstance(obj, dict) and _has_array(obj):
        f.write("{")
        for i, (k, v) in enumerate(obj.items()):
            f.write(("," if i else "") + "\n" + inner + json.dumps(str(k)) + ": ")
            _write(v, f, level + 1)
        f.write("\n" + pad + "}")
    elif isinstance(obj, list | tuple) and _has_array(obj):
        f.write("[")
        for i, v in enumerate(obj):
            f.write(("," if i else "") + "\n" + inner)
            _write(v, f, level + 1)
        f.write("\n" + pad + "]")
    else:
        text = json.dumps(obj, indent=_INDENT, default=_default)
        f.write(text.replace("\n", "\n" + pad) if level else text)


def dump_json(obj: Any, f: IO[str]) -> None:
    """``json.dump(obj, f, indent=2)`` that also streams numpy arrays (see module doc)."""
    _write(obj, f, 0)
