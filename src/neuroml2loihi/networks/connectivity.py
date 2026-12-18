"""Graph connectivity as flat arrays (no Lava dependency).

:class:`~neuroml2loihi.networks.Network` reads connections through this
module:

1. :func:`gather_connections` collects every connection of an IR graph,
   from the projection tables (``graph.graph["projections"]``, see
   :mod:`neuroml2loihi.ir.connections`) and from any networkx edges, into one
   :class:`Connections` record of flat arrays;
2. the network applies the synapse mappings to those arrays (vectorised per
   synapse component);
3. :func:`merge_parallel` (derived mappings) or :func:`last_wins_dense`
   (paper-v1 mappings) turns them into one synapse per (pre, post) pair.
"""

from __future__ import annotations

import logging
import re
from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from neuroml2loihi.exceptions import CompileError
from neuroml2loihi.ir.connections import iter_projection_tables, table_values

logger = logging.getLogger(__name__)

__all__ = [
    "Connections",
    "DelayConflictError",
    "gather_connections",
    "last_wins_dense",
    "merge_parallel",
    "parse_weight_value",
    "synapse_weight",
]

_NUMBER = re.compile(r"([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")


@dataclass
class Connections:
    """Every connection of a graph, one array entry per connection.

    Attributes:
        pre: Pre-synaptic neuron index (network order).
        post: Post-synaptic neuron index.
        syn: Index into :attr:`synapses`.
        weight: NML connection weight; NaN means "use the synapse's weight".
        delay: Connection delay in seconds; NaN means no delay attribute.
        synapses: Synapse component ids, in order of first use.
        first_target: For each synapse, the first post-synaptic node id that
            uses it (the cell its mapping function is called with).
    """

    pre: np.ndarray
    post: np.ndarray
    syn: np.ndarray
    weight: np.ndarray
    delay: np.ndarray
    synapses: list[str]
    first_target: list[str]

    def __len__(self) -> int:
        return int(self.pre.size)

    def weights_or(self, fallback: np.ndarray) -> np.ndarray:
        """Connection weights, with ``fallback[syn]`` where a connection has none."""
        return np.where(np.isnan(self.weight), fallback[self.syn], self.weight)


class DelayConflictError(ValueError):
    """Parallel connections between one (pre, post) pair have different delays."""

    def __init__(self, pre: int, post: int, delays: tuple[int, int], pairs: int) -> None:
        super().__init__(
            f"parallel connections {pre} -> {post} have different delays "
            f"({delays[0]} and {delays[1]} steps; {pairs} pair(s) affected)"
        )
        self.pre, self.post, self.delays, self.pairs = pre, post, delays, pairs


def parse_weight_value(value: Any) -> float | None:
    """Parse a weight given as a number or a string such as ``"0.5"`` / ``"2e-3 nS"``."""
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER.match(value)
        if match:
            return float(match.group(1))
    return None


def synapse_weight(synapse_def: Mapping[str, Any], edge_data: Mapping[str, Any] | None) -> float:
    """Weight of one connection: per-connection weight, else the synapse's, else 1.0."""
    if edge_data is not None and "weight" in edge_data:
        parsed = parse_weight_value(edge_data["weight"])
        if parsed is not None:
            return parsed
        logger.warning(
            f"Could not parse per-connection weight '{edge_data['weight']}', "
            "falling back to synapse-level weight"
        )
    attributes = synapse_def.get("attributes", {})
    if "weight" in attributes:
        parsed = parse_weight_value(attributes["weight"])
        if parsed is not None:
            return parsed
    return 1.0


class _SynapseCodes:
    """Assigns integer codes to synapse ids in order of first use."""

    def __init__(self) -> None:
        self.codes: dict[str, int] = {}
        self.synapses: list[str] = []
        self.first_target: list[str] = []

    def __call__(self, synapse: str, target: str) -> int:
        code = self.codes.get(synapse)
        if code is None:
            code = self.codes[synapse] = len(self.synapses)
            self.synapses.append(synapse)
            self.first_target.append(target)
        return code


def _table_chunks(
    graph: Any, node_to_idx: Mapping[str, int], codes: _SynapseCodes
) -> list[tuple[np.ndarray, ...]]:
    tables = list(iter_projection_tables(graph))
    if not tables:
        return []
    node_ids = graph.graph.get("projection_nodes") or []
    remap = np.fromiter(
        (node_to_idx.get(n, -1) for n in node_ids), dtype=np.int64, count=len(node_ids)
    )
    chunks = []
    for table in tables:
        size = int(table["size"])
        if size == 0 or not table.get("synapse"):
            continue
        raw_pre, raw_post = np.asarray(table["pre"]), np.asarray(table["post"])
        pre, post = remap[raw_pre], remap[raw_post]
        for idx, raw, role in ((pre, raw_pre, "source"), (post, raw_post, "target")):
            bad = np.flatnonzero(idx < 0)
            if bad.size:
                name = node_ids[int(raw[bad[0]])]
                raise CompileError(f"Edge {role} '{name}' not found in processes")
        code = codes(table["synapse"], node_ids[int(raw_post[0])])
        weight = table_values(table.get("weight"), size)
        delay = table_values(table.get("delay"), size)
        chunks.append(
            (
                pre,
                post,
                np.full(size, code, dtype=np.int64),
                np.full(size, np.nan) if weight is None else weight,
                np.full(size, np.nan) if delay is None else delay,
            )
        )
    return chunks


def _edge_chunk(
    graph: Any, node_to_idx: Mapping[str, int], codes: _SynapseCodes
) -> tuple[np.ndarray, ...] | None:
    if not graph.number_of_edges():
        return None
    pre, post, syn = array("q"), array("q"), array("q")
    weight, delay = array("d"), array("d")
    for source, target, edge_data in graph.edges(data=True):
        src = node_to_idx.get(source)
        if src is None:
            raise CompileError(f"Edge source '{source}' not found in processes")
        tgt = node_to_idx.get(target)
        if tgt is None:
            raise CompileError(f"Edge target '{target}' not found in processes")
        synapse = edge_data.get("synapse")
        if not synapse:
            continue
        w = np.nan
        if "weight" in edge_data:
            parsed = parse_weight_value(edge_data["weight"])
            if parsed is None:
                logger.warning(
                    f"Could not parse per-connection weight '{edge_data['weight']}', "
                    "falling back to synapse-level weight"
                )
            else:
                w = parsed
        pre.append(src)
        post.append(tgt)
        syn.append(codes(synapse, target))
        weight.append(w)
        delay.append(float(edge_data["delay"]) if "delay" in edge_data else np.nan)
    return tuple(
        np.frombuffer(a, dtype=t) if len(a) else np.zeros(0, dtype=t)
        for a, t in (
            (pre, np.int64),
            (post, np.int64),
            (syn, np.int64),
            (weight, np.float64),
            (delay, np.float64),
        )
    )


def gather_connections(graph: Any, node_to_idx: Mapping[str, int]) -> Connections:
    """Collect every connection of ``graph`` as flat arrays.

    Projection tables come first, then networkx edges, each in stored order.
    Connections without a synapse are skipped.

    Args:
        graph: IR graph (``nx.MultiDiGraph``) with tables and/or edges.
        node_to_idx: Neuron index of every node id.

    Raises:
        CompileError: If a connection references a node that is not in
            ``node_to_idx``.
    """
    codes = _SynapseCodes()
    chunks = _table_chunks(graph, node_to_idx, codes)
    edge_chunk = _edge_chunk(graph, node_to_idx, codes)
    if edge_chunk is not None:
        chunks.append(edge_chunk)
    if chunks:
        # Field by field, dropping each field's chunks once joined: at 15.6M
        # connections a joined field is ~125 MB, so this caps the extra copy.
        fields = [list(c) for c in zip(*chunks, strict=True)]
        del chunks, edge_chunk
        joined = []
        for i in range(len(fields)):
            joined.append(np.concatenate(fields[i]))
            fields[i] = []
        pre, post, syn, weight, delay = joined
    else:
        pre = post = syn = np.zeros(0, dtype=np.int64)
        weight = delay = np.zeros(0)
    return Connections(pre, post, syn, weight, delay, codes.synapses, codes.first_target)


def merge_parallel(
    pre: np.ndarray,
    post: np.ndarray,
    weights: np.ndarray,
    delay_steps: np.ndarray | None,
    num_nodes: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix | None]:
    """Merge parallel connections into one synapse per (pre, post) pair.

    NEURON sums parallel connections, so their weights are added (in
    connection order). They must share one delay, since a Lava synapse has
    one; connections whose synapse does not use delays (``delay_steps == -1``)
    do not constrain it.

    Returns:
        ``(weights, delays)`` as ``[pre, post]`` CSR matrices with the same
        sparsity pattern (``delays`` is ``None`` without ``delay_steps``).
        Pairs whose weights cancel keep an explicit zero entry.

    Raises:
        DelayConflictError: If parallel connections have different delays.
    """
    shape = (num_nodes, num_nodes)
    if pre.size == 0:
        empty = sp.csr_matrix(shape, dtype=np.float64)
        return empty, (sp.csr_matrix(shape, dtype=int) if delay_steps is not None else None)
    # Memory-lean at 15.6M connections (Brunel N12500): one sort, group starts
    # from the sorted keys (np.unique would sort again), CSR built directly
    # from the row-major pair order (no COO round trip), temporaries dropped.
    keys = pre.astype(np.int64) * num_nodes
    keys += post
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    is_start = np.empty(keys.size, dtype=bool)
    is_start[0] = True
    np.not_equal(keys[1:], keys[:-1], out=is_start[1:])
    starts = np.flatnonzero(is_start)
    del is_start
    rows, cols = np.divmod(keys[starts], num_nodes)
    del keys
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=num_nodes), out=indptr[1:])
    merged = sp.csr_matrix(
        (np.add.reduceat(weights[order], starts), cols, indptr), shape=shape
    )
    if delay_steps is None:
        return merged, None
    d = delay_steps[order]
    del order
    d_max = np.maximum.reduceat(d, starts)
    sentinel = np.iinfo(np.int64).max
    d_min = np.minimum.reduceat(np.where(d >= 0, d, sentinel), starts)
    conflict = np.flatnonzero((d_min != sentinel) & (d_min != d_max))
    if conflict.size:
        i = int(conflict[0])
        raise DelayConflictError(
            int(rows[i]), int(cols[i]), (int(d_min[i]), int(d_max[i])), int(conflict.size)
        )
    delays = sp.csr_matrix(
        (np.maximum(d_max, 0).astype(int), cols, indptr.copy()), shape=shape
    )
    return merged, delays


def last_wins_dense(
    pre: np.ndarray, post: np.ndarray, weights: np.ndarray, num_nodes: int
) -> np.ndarray:
    """Dense ``[pre, post]`` float32 matrix where the last parallel connection wins.

    This is the paper-v1 (pre-analytic-mapping) adjacency, kept bit-identical on purpose.
    """
    matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    if pre.size == 0:
        return matrix
    keys = pre * num_nodes + post
    _, last_rev = np.unique(keys[::-1], return_index=True)
    last = keys.size - 1 - last_rev
    matrix[pre[last], post[last]] = weights[last]
    return matrix
