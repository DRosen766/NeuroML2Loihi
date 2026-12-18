"""Connectivity arrays: gathering tables and edges, merging parallel connections (no Lava)."""

import networkx as nx
import numpy as np
import pytest

from neuroml2loihi.exceptions import CompileError
from neuroml2loihi.networks.connectivity import (
    DelayConflictError,
    gather_connections,
    last_wins_dense,
    merge_parallel,
    parse_weight_value,
    synapse_weight,
)

NODES = ["A[0]", "A[1]", "B[0]"]
IDX = {n: i for i, n in enumerate(NODES)}


def _graph(tables=(), edges=()):
    graph = nx.MultiDiGraph()
    for n in NODES:
        graph.add_node(n)
    if tables:
        graph.graph["projection_nodes"] = list(NODES)
        graph.graph["projections"] = list(tables)
    for u, v, data in edges:
        graph.add_edge(u, v, **data)
    return graph


def _table(synapse, pre, post, weight=None, delay=None):
    return {
        "id": synapse,
        "synapse": synapse,
        "size": len(pre),
        "pre": np.asarray(pre, dtype=np.int32),
        "post": np.asarray(post, dtype=np.int32),
        "weight": weight,
        "delay": delay,
    }


class TestGather:
    def test_tables_then_edges_in_order(self):
        graph = _graph(
            tables=[_table("s1", [0, 1], [2, 2], weight=0.5, delay=1e-3)],
            edges=[("A[0]", "A[1]", {"synapse": "s2", "weight": "0.25", "delay": 2e-3})],
        )
        conns = gather_connections(graph, IDX)
        assert conns.synapses == ["s1", "s2"]
        assert conns.first_target == ["B[0]", "A[1]"]
        np.testing.assert_array_equal(conns.pre, [0, 1, 0])
        np.testing.assert_array_equal(conns.post, [2, 2, 1])
        np.testing.assert_array_equal(conns.syn, [0, 0, 1])
        np.testing.assert_allclose(conns.weight, [0.5, 0.5, 0.25])
        np.testing.assert_allclose(conns.delay, [1e-3, 1e-3, 2e-3])

    def test_missing_weight_and_delay_are_nan_and_fall_back(self):
        graph = _graph(tables=[_table("s1", [0], [1])], edges=[("A[1]", "B[0]", {"synapse": "s1"})])
        conns = gather_connections(graph, IDX)
        assert np.isnan(conns.weight).all()
        assert np.isnan(conns.delay).all()
        np.testing.assert_allclose(conns.weights_or(np.array([3.0])), [3.0, 3.0])

    def test_edges_without_synapse_are_skipped(self):
        conns = gather_connections(_graph(edges=[("A[0]", "A[1]", {})]), IDX)
        assert len(conns) == 0
        assert conns.synapses == []

    @pytest.mark.parametrize("role", ["source", "target"])
    def test_unknown_node_raises(self, role):
        idx = {n: i for i, n in enumerate(NODES[:2])}  # B[0] is not a neuron
        pre, post = ([2], [0]) if role == "source" else ([0], [2])
        with pytest.raises(CompileError, match=f"Edge {role} 'B\\[0\\]' not found"):
            gather_connections(_graph(tables=[_table("s1", pre, post)]), idx)


class TestMergeParallel:
    def test_parallel_weights_are_summed(self):
        weights, delays = merge_parallel(
            np.array([0, 0, 1]),
            np.array([2, 2, 2]),
            np.array([0.5, 0.25, 1.0]),
            np.array([3, 3, 4]),
            3,
        )
        assert weights.nnz == 2
        assert weights[0, 2] == pytest.approx(0.75)
        assert delays[0, 2] == 3
        np.testing.assert_array_equal(delays.indices, weights.indices)

    def test_conflicting_delays_raise(self):
        with pytest.raises(DelayConflictError) as info:
            merge_parallel(np.array([0, 0]), np.array([1, 1]), np.ones(2), np.array([3, 5]), 2)
        assert (info.value.pre, info.value.post, info.value.delays) == (0, 1, (3, 5))

    def test_delay_free_connections_do_not_constrain(self):
        _, delays = merge_parallel(
            np.array([0, 0]), np.array([1, 1]), np.ones(2), np.array([-1, 5]), 2
        )
        assert delays[0, 1] == 5

    def test_cancelled_weights_keep_an_explicit_entry(self):
        weights, _ = merge_parallel(
            np.array([0, 0]), np.array([1, 1]), np.array([1.0, -1.0]), None, 2
        )
        assert weights.nnz == 1
        assert weights[0, 1] == 0

    def test_empty(self):
        weights, delays = merge_parallel(
            np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0, int), 4
        )
        assert weights.shape == (4, 4)
        assert weights.nnz == 0
        assert delays.nnz == 0


def test_last_wins_dense_keeps_the_last_parallel_connection():
    matrix = last_wins_dense(np.array([0, 0, 1]), np.array([1, 1, 0]), np.array([1.0, 2.0, 3.0]), 2)
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix, [[0.0, 2.0], [3.0, 0.0]])


@pytest.mark.parametrize(
    ("value", "expected"), [(0.5, 0.5), (2, 2.0), ("0.3", 0.3), ("2e-3 nS", 2e-3), ("x", None)]
)
def test_parse_weight_value(value, expected):
    assert parse_weight_value(value) == expected


def test_synapse_weight_precedence():
    syn = {"attributes": {"weight": "0.7"}}
    assert synapse_weight(syn, {"weight": 0.2}) == 0.2
    assert synapse_weight(syn, None) == 0.7
    assert synapse_weight(syn, {"weight": "bad"}) == 0.7
    assert synapse_weight({"attributes": {}}, None) == 1.0


def test_merge_parallel_matches_coo_reference():
    """The direct-CSR merge equals summing parallel connections through COO."""
    import scipy.sparse as sp

    from neuroml2loihi.networks.connectivity import merge_parallel

    rng = np.random.default_rng(3)
    n, k = 40, 3000
    pre, post = rng.integers(0, n, k), rng.integers(0, n, k)
    w = rng.normal(size=k)
    pair = pre * n + post
    d = (pair % 7).astype(np.int64)  # one delay per pair: no conflicts
    d[rng.random(k) < 0.2] = -1  # connections that do not constrain the delay
    weights, delays = merge_parallel(pre, post, w, d, n)
    ref = sp.coo_matrix((w, (pre, post)), shape=(n, n)).tocsr()
    np.testing.assert_allclose(weights.toarray(), ref.toarray())
    assert weights.nnz == np.unique(pair).size
    assert weights.has_sorted_indices or weights.copy().has_sorted_indices
    for p in np.unique(pair):
        i, j = divmod(int(p), n)
        dd = d[pair == p]
        assert delays[i, j] == max(int(dd.max()), 0)
    np.testing.assert_array_equal(weights.indices, delays.indices)
    np.testing.assert_array_equal(weights.indptr, delays.indptr)
