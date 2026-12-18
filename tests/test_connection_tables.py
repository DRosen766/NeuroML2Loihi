"""Projection tables (the default IR form) assemble exactly like networkx edges.

Every model shipped with the repository is parsed twice, with
``NMLParser(path)`` (tables) and ``NMLParser(path, edges=True)``, and the two
graphs must give identical networks: nodes, inputs, recurrent weights and
delays, input rows, Lava process weights and the mapping record. Both the
derived mappings and the paper-v1 static mappings are covered.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("lava.proc.lif.process", reason="Lava is required for Network assembly")

from neuroml2loihi.ir.config import Configuration  # noqa: E402
from neuroml2loihi.ir.connections import connection_count  # noqa: E402
from neuroml2loihi.networks.network import Network  # noqa: E402
from neuroml2loihi.parsers.nml import NMLParser  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(
    p
    for p in [*(ROOT / "examples").rglob("*.nml"), *(ROOT / "tests" / "fixtures").rglob("*.nml")]
    if p.stat().st_size < 5_000_000
)


def _dense(matrix):
    if matrix is None:
        return None
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _assembled(graph):
    config = Configuration(simulation_time=0.01, timestep=2.5e-5)
    config.set_parameter("seed", 3)
    net = Network(graph, config, backend="sim")
    rec = net.recurrent_dense
    inp = net.input_process if hasattr(net.input_process, "weights") else None
    return {
        "nodes": net._node_list,
        "adjacency": _dense(net._adjacency_matrix),
        "delays": _dense(net._recurrent_delays),
        "input_rows": [list(r) for r in net.input_rows],
        "input_weights": list(net._input_weights_volts),
        "recurrent_weights": None if rec is None else _dense(rec.weights.init),
        "input_process_weights": None if inp is None else _dense(inp.weights.init),
        "mapping_record": net.mapping_record,
    }


def _assert_same(tables, edges):
    assert tables.keys() == edges.keys()
    for key, value in tables.items():
        other = edges[key]
        if isinstance(value, np.ndarray) or isinstance(other, np.ndarray):
            assert value is not None, key
            assert other is not None, key
            np.testing.assert_array_equal(value, other, err_msg=key)
        else:
            assert value == other, key


def test_models_are_found():
    assert len(MODELS) >= 5


@pytest.mark.parametrize("model", MODELS, ids=lambda p: p.name)
def test_tables_parse_like_edges(model):
    tables = NMLParser(model).parse()
    edges = NMLParser(model, edges=True).parse()
    assert tables.number_of_edges() == 0
    assert list(tables.nodes(data=True)) == list(edges.nodes(data=True))
    assert tables.graph.get("inputs") == edges.graph.get("inputs")
    assert connection_count(tables) == edges.number_of_edges()


@pytest.mark.parametrize("model", MODELS, ids=lambda p: p.name)
def test_tables_assemble_like_edges_derived(model):
    _assert_same(
        _assembled(NMLParser(model).parse()), _assembled(NMLParser(model, edges=True).parse())
    )


@pytest.mark.parametrize("model", MODELS, ids=lambda p: p.name)
def test_tables_assemble_like_edges_paper_v1(model, legacy_mappings):
    _assert_same(
        _assembled(NMLParser(model).parse()), _assembled(NMLParser(model, edges=True).parse())
    )
