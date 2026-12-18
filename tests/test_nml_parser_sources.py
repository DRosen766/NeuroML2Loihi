"""Parser support for registry tags, spike sources, size-only populations and delays."""

import pytest

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.parsers.nml import NMLParser

# A PyNN-style Brunel fragment: size-only spike-source population, bracket cell
# references, per-connection delays and an already-negative inhibitory weight.
BRUNEL_MINI = """<?xml version="1.0"?>
<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="mini">
    <IF_curr_exp id="cellE" cm="0.001" i_offset="0.0" tau_syn_E="0.1" tau_syn_I="0.1"
        v_init="0.0" tau_m="20.0" tau_refrac="2.0" v_reset="0.0" v_rest="0.0" v_thresh="20.0"/>
    <expCurrSynapse id="syn_EE" tau_syn="0.1"/>
    <expCurrSynapse id="syn_inh_IE" tau_syn="0.1"/>
    <expCurrSynapse id="syn_X" tau_syn="0.1"/>
    <SpikeSourcePoisson id="poisson" start="0.0ms" duration="1000ms" rate="100.0Hz"/>
    <spikeArray id="sa">
        <spike id="0" time="2.5 ms"/>
        <spike id="1" time="1.0ms"/>
    </spikeArray>
    <network id="net">
        <population id="E" component="cellE" size="2" type="populationList">
            <instance id="0"><location x="0" y="0" z="0"/></instance>
            <instance id="1"><location x="1" y="0" z="0"/></instance>
        </population>
        <population id="X" component="poisson" size="2"/>
        <population id="S" component="sa" size="1"/>
        <projection id="E_E" presynapticPopulation="E" postsynapticPopulation="E" synapse="syn_EE">
            <connectionWD id="0" preCellId="E[0]" postCellId="E[1]" weight="0.0011" delay="1.5ms"/>
        </projection>
        <projection id="E_inh" presynapticPopulation="E" postsynapticPopulation="E"
                    synapse="syn_inh_IE">
            <connectionWD id="0" preCellId="E[1]" postCellId="E[0]" weight="-0.0045" delay="1.5ms"/>
            <connectionWD id="1" preCellId="E[1]" postCellId="E[1]" weight="0.002" delay="1.5ms"/>
        </projection>
        <projection id="X_E" presynapticPopulation="X" postsynapticPopulation="E" synapse="syn_X">
            <connectionWD id="0" preCellId="../X/0/poisson" postCellId="../E/0/cellE"
                weight="0.0011" delay="0.025ms"/>
            <connectionWD id="1" preCellId="../X/1/poisson" postCellId="../E/1/cellE"
                weight="0.0011" delay="0.025ms"/>
        </projection>
        <projection id="S_E" presynapticPopulation="S" postsynapticPopulation="E" synapse="syn_X">
            <connectionWD id="0" preCellId="S[0]" postCellId="E[1]" weight="0.5" delay="0.05ms"/>
        </projection>
    </network>
</neuroml>
"""


@pytest.fixture
def mini_graph(tmp_path):
    """The mini network with networkx edges (``edges=True``)."""
    path = tmp_path / "mini.net.nml"
    path.write_text(BRUNEL_MINI)
    return NMLParser(path, edges=True).parse()


def test_registry_tags_are_accepted(mini_graph):
    types = {c["type"] for c in mini_graph.graph["components"].values()}
    assert types == {"IF_curr_exp", "expCurrSynapse", "SpikeSourcePoisson", "spikeArray"}


def test_spike_sources_become_inputs_not_nodes(mini_graph):
    assert sorted(mini_graph.nodes) == ["E[0]", "E[1]"]
    inputs = mini_graph.graph["inputs"]
    by_source = {inp["input_id"]: inp for inp in inputs}
    assert set(by_source) == {"X[0]", "X[1]", "S[0]"}
    x0 = by_source["X[0]"]
    assert x0["target"] == "E[0]"
    assert x0["component_type"] == "SpikeSourcePoisson"
    assert x0["synapse"] == "syn_X"
    assert x0["weight"] == pytest.approx(0.0011)
    assert x0["delay"] == pytest.approx(25e-6)
    assert by_source["S[0]"]["delay"] == pytest.approx(50e-6)


def test_size_only_population_gets_implicit_instances(mini_graph):
    targets = sorted(inp["target"] for inp in mini_graph.graph["inputs"] if inp["id"] == "X_E")
    assert targets == ["E[0]", "E[1]"]


def test_bracket_cell_references_and_delays(mini_graph):
    edge = mini_graph.get_edge_data("E[0]", "E[1]", 0)
    assert edge["delay"] == pytest.approx(1.5e-3)
    assert edge["weight"] == pytest.approx(0.0011)


def test_inhibitory_name_rule_only_negates_positive_weights(mini_graph):
    # Already negative (PyNN export): kept as is, not flipped back to positive.
    assert mini_graph.get_edge_data("E[1]", "E[0]", 0)["weight"] == pytest.approx(-0.0045)
    # Positive weight on an 'inh' synapse: negated (c302 convention).
    assert mini_graph.get_edge_data("E[1]", "E[1]", 0)["weight"] == pytest.approx(-0.002)


def test_spike_array_times_parsed_sorted_in_seconds(mini_graph):
    attrs = mini_graph.graph["components"]["sa"]["attributes"]
    assert attrs["_spike_times"] == pytest.approx([1.0e-3, 2.5e-3])


def test_unregistered_tag_error_lists_registry(tmp_path):
    path = tmp_path / "bad.net.nml"
    path.write_text(
        '<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="b">'
        '<izhikevich2007Cell id="iz"/></neuroml>'
    )
    with pytest.raises(ParseError, match="Unsupported component type 'izhikevich2007Cell'"):
        NMLParser(path).parse()


def test_registering_a_mapping_function_makes_a_tag_parseable(tmp_path):
    from neuroml2loihi.mappings import register_mapping_function

    register_mapping_function("izhikevich2007Cell", lambda component, ctx: None)
    path = tmp_path / "ok.net.nml"
    path.write_text(
        '<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="b">'
        '<izhikevich2007Cell id="iz"/></neuroml>'
    )
    graph = NMLParser(path).parse()
    assert graph.graph["components"]["iz"]["type"] == "izhikevich2007Cell"


def test_streaming_reports_malformed_xml_and_bad_delays(tmp_path):
    broken = tmp_path / "broken.net.nml"
    broken.write_text(BRUNEL_MINI[:-40])
    with pytest.raises(ParseError, match="Failed to parse XML"):
        NMLParser(broken).parse()
    bad_delay = tmp_path / "delay.net.nml"
    bad_delay.write_text(BRUNEL_MINI.replace('delay="1.5ms"/>', 'delay="soon"/>', 1))
    with pytest.raises(ParseError, match="Projection 'E_E': bad delay 'soon'"):
        NMLParser(bad_delay).parse()


def test_connection_elements_are_not_kept_in_the_tree(tmp_path):
    path = tmp_path / "mini.net.nml"
    path.write_text(BRUNEL_MINI)
    parser = NMLParser(path)
    root = parser._stream_xml()
    projections = [e for e in root.iter() if e.tag.endswith("projection")]
    assert len(projections) == 4
    assert all(len(p) == 0 for p in projections)  # every <connectionWD> was streamed out
    assert sum(len(b) for b in parser._conn_blocks.values()) == 6


# ---------------------------------------------------------------------------
# Projection tables (the default IR form)
# ---------------------------------------------------------------------------


@pytest.fixture
def mini_tables(tmp_path):
    path = tmp_path / "mini.net.nml"
    path.write_text(BRUNEL_MINI)
    return NMLParser(path).parse()


def test_table_mode_stores_no_edges_and_same_nodes_and_inputs(mini_graph, mini_tables):
    assert mini_tables.number_of_edges() == 0
    assert list(mini_tables.nodes(data=True)) == list(mini_graph.nodes(data=True))
    assert mini_tables.graph["inputs"] == mini_graph.graph["inputs"]
    assert mini_tables.graph["components"] == mini_graph.graph["components"]


def test_table_rows_match_edges(mini_graph, mini_tables):
    from neuroml2loihi.ir.connections import connection_count, table_values

    nodes = mini_tables.graph["projection_nodes"]
    rows = []
    for t in mini_tables.graph["projections"]:
        w = table_values(t["weight"], t["size"])
        d = table_values(t["delay"], t["size"])
        for j in range(t["size"]):
            rows.append(
                (nodes[t["pre"][j]], nodes[t["post"][j]], t["synapse"], t["id"], w[j], d[j])
            )
    edges = [
        (u, v, e["synapse"], e["projection"], e["weight"], e["delay"])
        for u, v, e in mini_graph.edges(data=True)
    ]
    assert sorted(rows) == sorted(edges)
    assert connection_count(mini_tables) == mini_graph.number_of_edges() == 3


def test_uniform_columns_are_stored_as_scalars(mini_tables):
    by_id = {t["id"]: t for t in mini_tables.graph["projections"]}
    e_e = by_id["E_E"]
    assert e_e["weight"] == pytest.approx(0.0011)  # one connection: uniform
    assert e_e["delay"] == pytest.approx(1.5e-3)
    assert e_e["pre_population"] == "E"
    inh = by_id["E_inh"]
    assert inh["delay"] == pytest.approx(1.5e-3)  # same delay -> scalar
    assert list(inh["weight"]) == pytest.approx([-0.0045, -0.002])  # differs -> array
    # spike-source projections become inputs, not tables
    assert set(by_id) == {"E_E", "E_inh"}


def test_table_mode_rejects_connections_to_unknown_cells(tmp_path):
    path = tmp_path / "bad.net.nml"
    unknown = BRUNEL_MINI.replace(
        'postCellId="E[1]" weight="0.0011"', 'postCellId="E[7]" weight="0.0011"'
    )
    path.write_text(unknown)
    with pytest.raises(ParseError, match="unknown cell 'E\\[7\\]'"):
        NMLParser(path).parse()
