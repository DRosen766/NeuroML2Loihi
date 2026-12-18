"""Columnar connection tables: the scalable form of an IR's connectivity.

``NMLParser(path)`` stores connections as one table per projection
(``NMLParser(path, edges=True)`` stores one networkx edge per connection
instead)::

    graph.graph["projection_nodes"] = ["E_net[0]", "E_net[1]", ...]
    graph.graph["projections"] = [
        {
            "id": "E_net__TO__E_net",
            "synapse": "syn__E_net__TO__E_net",
            "pre_population": "E_net",
            "post_population": "E_net",
            "size": 9_998_436,
            "pre": int32[size],    # index into graph.graph["projection_nodes"]
            "post": int32[size],
            "weight": float | float64[size] | None,  # signed; NaN / None = no per-connection weight
            "delay": float | float64[size] | None,   # seconds; NaN / None = no delay attribute
        },
        ...
    ]

``weight`` and ``delay`` are a scalar when every connection of the projection
carries the same value (the common case for generated networks) and ``None``
when no connection carries one. A table costs 8 B per connection plus 8 B per
non-uniform weight or delay, versus about 840 B per networkx edge.

Graphs may carry tables, networkx edges, or both; consumers
(:class:`~neuroml2loihi.networks.Network`) read both.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from typing import Any

import numpy as np

__all__ = [
    "ConnectionBuffer",
    "connection_count",
    "iter_projection_tables",
    "table_values",
]


class ConnectionBuffer:
    """Append-only typed buffers for the connections of one projection."""

    __slots__ = ("pre", "post", "weight", "delay", "kind", "ids")

    def __init__(self, keep_ids: bool) -> None:
        self.pre = array("i")
        self.post = array("i")
        self.weight = array("d")
        self.delay = array("d")
        #: Element kind, giving the order the DOM parser listed connections in:
        #: 0 namespaced <connection>, 1 plain <connection>, 2 namespaced
        #: <connectionWD>, 3 plain <connectionWD>.
        self.kind = array("b")
        self.ids: list[str | None] | None = [] if keep_ids else None

    def __len__(self) -> int:
        return len(self.pre)

    def order(self) -> np.ndarray:
        """Stable permutation into the DOM parser's connection order."""
        kind = np.frombuffer(self.kind, dtype=np.int8)
        return np.argsort(kind, kind="stable")


def table_values(value: Any, size: int) -> np.ndarray | None:
    """Expand a table's ``weight`` / ``delay`` field to a float64 array (or ``None``)."""
    if value is None:
        return None
    if np.isscalar(value):
        return np.full(size, float(value))
    return np.asarray(value, dtype=np.float64)


def compress_values(values: np.ndarray) -> float | np.ndarray | None:
    """Store a column as ``None`` (all missing), a scalar (uniform) or an array."""
    if values.size == 0:
        return None
    missing = np.isnan(values)
    if missing.all():
        return None
    if not missing.any() and np.all(values == values[0]):
        return float(values[0])
    return values


def iter_projection_tables(graph: Any) -> Iterator[dict[str, Any]]:
    """Yield the connection tables stored on ``graph`` (none for edge-only graphs)."""
    yield from graph.graph.get("projections") or []


def connection_count(graph: Any) -> int:
    """Number of connections: table rows plus networkx edges."""
    return sum(int(t["size"]) for t in iter_projection_tables(graph)) + graph.number_of_edges()
