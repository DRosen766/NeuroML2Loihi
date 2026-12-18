"""Derived-mode network assembly: built-in mappings end to end into Lava processes."""

import json

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("lava.proc.lif.process", reason="Lava is required for Network assembly")

from test_nml_parser_sources import BRUNEL_MINI  # noqa: E402

from neuroml2loihi.ir.config import Configuration  # noqa: E402
from neuroml2loihi.mappings import MappingError  # noqa: E402
from neuroml2loihi.mappings.quantize import SIM_DEFAULT_SCALE  # noqa: E402
from neuroml2loihi.networks.network import Network  # noqa: E402
from neuroml2loihi.parsers.nml import NMLParser  # noqa: E402

DT = 2.5e-5


@pytest.fixture
def mini(tmp_path):
    """The mini network as parsed by default (projection tables)."""
    return _parse_mini(tmp_path, edges=False)


@pytest.fixture
def mini_edges(tmp_path):
    """The mini network with networkx edges, for tests that edit edges."""
    return _parse_mini(tmp_path, edges=True)


def _parse_mini(tmp_path, edges):
    path = tmp_path / "mini.net.nml"
    path.write_text(BRUNEL_MINI)
    graph = NMLParser(path, edges=edges).parse()
    config = Configuration(simulation_time=0.01, timestep=DT)
    config.set_parameter("seed", 7)
    return graph, config


def test_brunel_mini_processes_and_params(mini):
    graph, config = mini
    net = Network(graph, config, backend="sim")
    assert net.mode == "derived"
    assert type(net.neuron_process).__name__ == "LIFRefractory"
    assert type(net.recurrent_dense).__name__ == "DelaySparse"
    assert type(net.input_process).__name__ == "Sparse"
    params = net.mapping_record["neuron"]["params"]
    assert params["du"] == pytest.approx(1 - np.exp(-0.25))
    assert params["refractory_period"] == 80
    # Round-to-nearest applied to a weight-resolving scale
    assert net.mapping_record["v_scale_units_per_volt"] >= SIM_DEFAULT_SCALE


def test_recurrent_weights_and_derived_delays(mini):
    graph, config = mini
    net = Network(graph, config, backend="sim")
    idx = net._node_to_idx
    scale = net.mapping_record["synapses"]["syn_EE"]["weight_scale_volts"]
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    w = net.recurrent_dense.weights.init  # (post, pre)
    assert w[idx["E[1]"], idx["E[0]"]] == round(0.0011 * scale * v_scale)
    assert w[idx["E[0]"], idx["E[1]"]] < 0  # inhibitory, sign from the connection
    delays = net.recurrent_dense.delays.init
    assert delays[idx["E[1]"], idx["E[0]"]] == 60 + 1  # round(1.5 ms / dt) + derived offset


def test_inputs_rows_lags_and_weights(mini):
    graph, config = mini
    net = Network(graph, config, backend="sim")
    sources = [e["input_id"] for e in net.input_entries]
    assert sources == ["X[0]", "X[1]", "S[0]"]
    s_row = net.input_rows[sources.index("S[0]")]
    # spike times 1.0 / 2.5 ms -> steps 40 / 100, + max(1, round(0.05 ms / dt)) = 2
    assert s_row.tolist() == [42, 102]
    # Poisson rows: Bernoulli(100 Hz * dt), deterministic for a seed
    again = Network(graph, config, backend="sim")
    assert [r.tolist() for r in again.input_rows] == [r.tolist() for r in net.input_rows]
    # Input weights come from the projection, not 1.0 x input_scale
    w_in = net.input_process.weights.init
    scale = net.mapping_record["synapses"]["syn_X"]["weight_scale_volts"]
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    col = sources.index("S[0]")
    assert w_in[net._node_to_idx["E[1]"], col] == round(0.5 * scale * v_scale)
    rec = net.mapping_record["inputs"]
    assert rec["sa"]["spikes"] == 2
    assert rec["sa"]["collisions"] == 0


def test_synapses_are_stored_sparse(mini):
    import scipy.sparse as sp

    graph, config = mini
    net = Network(graph, config, backend="sim")
    # 3 recurrent connections -> 3 stored synapses, not N x N
    assert sp.issparse(net._adjacency_matrix)
    assert net._adjacency_matrix.nnz == 3
    w = net.recurrent_dense.weights.init
    assert sp.issparse(w)
    assert w.nnz == 3
    delays = net.recurrent_dense.delays.init
    assert sp.issparse(delays)
    assert (delays != 0).nnz == 3
    assert np.array_equal(delays.indices, w.indices)
    # one stored synapse per external input
    w_in = net.input_process.weights.init
    assert sp.issparse(w_in)
    assert w_in.nnz == len(net.input_rows)


def test_parallel_connections_sum_into_one_synapse(mini_edges):
    graph, config = mini_edges
    edge = next(d for _, _, d in graph.edges(data=True) if d["synapse"] == "syn_EE")
    single = Network(graph, config, backend="sim")._adjacency_matrix
    graph.add_edge("E[0]", "E[1]", **dict(edge))
    net = Network(graph, config, backend="sim")
    idx = net._node_to_idx
    assert net._adjacency_matrix.nnz == 3
    assert net._adjacency_matrix[idx["E[0]"], idx["E[1]"]] == pytest.approx(
        2 * single[idx["E[0]"], idx["E[1]"]]
    )


def test_parallel_connections_with_different_delays_raise(mini_edges):
    graph, config = mini_edges
    edge = next(d for _, _, d in graph.edges(data=True) if d["synapse"] == "syn_EE")
    graph.add_edge("E[0]", "E[1]", **{**edge, "delay": 3e-3})
    with pytest.raises(MappingError, match="parallel connections E\\[0\\] -> E\\[1\\]"):
        Network(graph, config, backend="sim")


def test_hardware_backend_keeps_synapses_sparse(mini):
    import scipy.sparse as sp

    graph, config = mini
    net = Network(graph, config, backend="hw")
    w = net.recurrent_dense.weights.init
    assert sp.issparse(w)
    assert w.nnz == 3
    assert np.max(np.abs(w.data)) <= 127


def test_dense_synapse_class_receives_arrays(mini):
    import scipy.sparse as sp
    from lava.proc.dense.process import DelayDense

    graph, config = mini
    net = Network(graph, config, backend="sim")
    net._synapse_process_class = DelayDense
    w = sp.csr_matrix(np.array([[0, 5], [7, 0]], dtype=np.int32))
    d = sp.csr_matrix(np.array([[0, 3], [2, 0]])).astype(int)
    proc = net._build_synapse_process(w, None, "recurrent", DelayDense, delays=d)
    assert isinstance(proc.weights.init, np.ndarray)
    np.testing.assert_array_equal(proc.weights.init, w.toarray())
    np.testing.assert_array_equal(proc.delays.init, d.toarray())


def test_mapping_record_is_json_serialisable(mini):
    graph, config = mini
    net = Network(graph, config, backend="sim")
    json.dumps(net.mapping_record)
    json.dumps(net.quantization)


def test_conflicting_current_time_constants_raise(mini):
    graph, config = mini
    graph.graph["components"]["syn_X"]["attributes"]["tau_syn"] = "5.0"
    with pytest.raises(MappingError, match="one current state per neuron"):
        Network(graph, config, backend="sim")


def _two_cell_graph(attrs_a, attrs_b):
    graph = nx.MultiDiGraph()
    graph.graph["components"] = {
        "a": {"type": "iafCell", "attributes": attrs_a},
        "b": {"type": "iafCell", "attributes": attrs_b},
    }
    graph.add_node("A[0]", component="a")
    graph.add_node("B[0]", component="b")
    return graph


C302_CELL = {
    "leakReversal": "-50mV",
    "thresh": "-30mV",
    "reset": "-50mV",
    "C": "3pF",
    "leakConductance": "0.1nS",
}


def test_scalar_param_differing_across_cells_raises():
    graph = _two_cell_graph(C302_CELL, {**C302_CELL, "C": "6pF"})
    config = Configuration(simulation_time=0.01, timestep=2e-5)
    with pytest.raises(MappingError, match="'dv' differs across cells"):
        Network(graph, config, backend="sim")


def test_per_cell_initial_voltage_is_an_array():
    graph = _two_cell_graph(C302_CELL, C302_CELL)
    config = Configuration(simulation_time=0.01, timestep=2e-5)
    net = Network(graph, config, backend="sim", instances={"A[0]": {"v_init": -0.04}})
    v = np.asarray(net.neuron_process.v.init)
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    assert v[net._node_to_idx["A[0]"]] == pytest.approx(0.01 * v_scale)
    assert v[net._node_to_idx["B[0]"]] == 0.0


def test_c302_plm_whole_run_pulse_becomes_bias():
    graph = NMLParser("examples/input_files/c302_A_PLM.net.nml").parse()
    config = Configuration(simulation_time=0.3, timestep=2e-5)
    net = Network(graph, config, backend="sim")
    assert net.input_rows == []
    assert net.mapping_record["inputs"]["offset_current"]["mode"] == "bias"
    bias = np.asarray(net.neuron_process.bias_mant.init)
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    expected = 5e-12 * 0.03 * (1 - np.exp(-2e-5 / 0.03)) / 3e-12 * v_scale
    for node in ("PLML[0]", "PLMR[0]"):
        assert bias[net._node_to_idx[node]] == pytest.approx(expected, rel=1e-12)


def test_hardware_backend_produces_integer_registers():
    graph = NMLParser("examples/input_files/c302_A_PLM.net.nml").parse()
    config = Configuration(simulation_time=0.3, timestep=2e-5)
    net = Network(graph, config, backend="hw")
    params = net._processes[net._node_list[0]]["custom_params"]
    for key in ("du", "dv", "vth", "bias_exp"):
        value = np.asarray(params[key])
        assert np.issubdtype(value.dtype, np.integer), key
    assert params["dv"] == 3
    assert params["vth"] == 131071
    assert any("dv" in w for w in net.quantization["warnings"])


def test_paper_v1_mappings_restore_legacy_assembly(legacy_mappings):
    graph = NMLParser("examples/input_files/c302_A_PLM.net.nml").parse()
    config = Configuration(simulation_time=0.3, timestep=2e-5)
    net = Network(graph, config, backend="sim")
    assert net.mode == "legacy"
    assert net._processes[net._node_list[0]]["custom_params"] == {"du": 0, "dv": 0}
    # v1 inputs: one spike per step for the pulse, weight 1.0. v1 truncates
    # int(0.3 / 2e-5) = 14999 steps; kept bit-identical on purpose.
    assert len(net.input_rows) == 2
    assert len(net.input_rows[0]) == 14999
    assert np.max(net.input_process.weights.init) == 1


def test_recurrent_delays_default_to_per_synapse(mini):
    import scipy.sparse as sp

    graph, config = mini
    net = Network(graph, config, backend="sim")
    assert sp.issparse(net.recurrent_dense.delays.init)
    assert net.mapping_record["recurrent_delays"] == {"mode": "per_synapse", "max_steps": 61}


@pytest.mark.parametrize("flag", [True, "true"])
def test_scalar_delays_opt_in_passes_one_int(mini, flag):
    graph, config = mini
    config.set_parameter("scalar_delays", flag)
    net = Network(graph, config, backend="sim")
    assert net.recurrent_dense.delays.init == 61  # round(1.5 ms / dt) + 1, every synapse
    assert net.mapping_record["recurrent_delays"] == {"mode": "scalar", "steps": 61}


def test_scalar_delays_falls_back_to_csr_when_delays_differ(mini_edges):
    import scipy.sparse as sp

    graph, config = mini_edges
    edge = next(d for _, _, d in graph.edges(data=True) if d["synapse"] == "syn_inh_IE")
    edge["delay"] = 2.0e-3
    config.set_parameter("scalar_delays", True)
    net = Network(graph, config, backend="sim")
    assert sp.issparse(net.recurrent_dense.delays.init)
    assert net.mapping_record["recurrent_delays"]["mode"] == "per_synapse"


def test_projection_tables_assemble_identically_to_edges(mini, mini_edges):
    from_tables = Network(*mini, backend="sim")
    from_edges = Network(*mini_edges, backend="sim")
    assert from_tables._node_list == from_edges._node_list
    assert (from_tables._adjacency_matrix != from_edges._adjacency_matrix).nnz == 0
    assert (from_tables._recurrent_delays != from_edges._recurrent_delays).nnz == 0
    assert [r.tolist() for r in from_tables.input_rows] == [
        r.tolist() for r in from_edges.input_rows
    ]
    assert from_tables.mapping_record == from_edges.mapping_record


def test_tables_and_extra_edges_are_combined(mini):
    graph, config = mini
    base = Network(graph, config, backend="sim")._adjacency_matrix
    table = next(t for t in graph.graph["projections"] if t["id"] == "E_E")
    graph.add_edge("E[0]", "E[1]", synapse="syn_EE", weight=table["weight"], delay=table["delay"])
    net = Network(graph, config, backend="sim")
    idx = net._node_to_idx
    assert net._adjacency_matrix[idx["E[0]"], idx["E[1]"]] == pytest.approx(
        2 * base[idx["E[0]"], idx["E[1]"]]
    )
