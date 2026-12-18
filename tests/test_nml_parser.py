"""Tests for NMLParser implementation."""

import tempfile
from pathlib import Path

import networkx as nx
import pytest

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.parsers.nml import NMLParser


class TestNMLParserBasic:
    """Test basic NMLParser functionality."""

    def test_nmlparser_can_be_instantiated(self):
        """Test that NMLParser can be instantiated with valid file."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        assert parser.file_path == fixture_path

    def test_nmlparser_raises_on_nonexistent_file(self):
        """Test that NMLParser raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            NMLParser("/tmp/nonexistent_file.nml")

    def test_parse_returns_multidigraph(self):
        """Test that parse() returns a networkx.MultiDiGraph."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()
        assert isinstance(graph, nx.MultiDiGraph)

    def test_parse_invalid_xml_raises_parse_error(self):
        """Test that invalid XML raises ParseError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write("<invalid><xml>")
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            with pytest.raises(ParseError, match="Failed to parse XML"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestNMLParserComponentDefinitions:
    """Test parsing of component definitions."""

    def test_parse_components_from_fixture(self):
        """Test that component definitions are parsed correctly."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        components = graph.graph["components"]
        assert "test_neuron_cell" in components
        assert "test_exc_syn" in components
        assert "test_stim" in components

    def test_parse_iafcell_component(self):
        """Test that iafCell components are parsed with correct attributes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        components = graph.graph["components"]
        cell = components["test_neuron_cell"]
        assert cell["type"] == "iafCell"
        assert cell["attributes"]["leakReversal"] == "-50mV"
        assert cell["attributes"]["thresh"] == "-30mV"
        assert cell["attributes"]["reset"] == "-50mV"

    def test_parse_exptwosynapse_component(self):
        """Test that expTwoSynapse components are parsed correctly."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        components = graph.graph["components"]
        synapse = components["test_exc_syn"]
        assert synapse["type"] == "expTwoSynapse"
        assert synapse["attributes"]["gbase"] == "0.01nS"
        assert synapse["attributes"]["erev"] == "0mV"

    def test_parse_pulsegenerator_component(self):
        """Test that pulseGenerator components are parsed correctly."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        components = graph.graph["components"]
        stim = components["test_stim"]
        assert stim["type"] == "pulseGenerator"
        assert stim["attributes"]["delay"] == "50 ms"
        assert stim["attributes"]["duration"] == "100 ms"
        assert stim["attributes"]["amplitude"] == "5pA"

    def test_unsupported_component_raises_parse_error(self):
        """Test that unsupported component types raise ParseError."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <unsupportedComponent id="bad_comp"/>
            <network id="test_net">
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            with pytest.raises(ParseError, match="Unsupported component type"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestNMLParserPopulations:
    """Test parsing of network populations."""

    def test_parse_populations(self):
        """Test that populations are parsed and added as nodes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        # Check nodes exist
        assert "neuron_A[0]" in graph.nodes
        assert "neuron_B[0]" in graph.nodes
        assert graph.number_of_nodes() == 2

    def test_population_node_attributes(self):
        """Test that population nodes have correct attributes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        node_a = graph.nodes["neuron_A[0]"]
        assert node_a["population"] == "neuron_A"
        assert node_a["instance_id"] == "0"
        assert node_a["component"] == "test_neuron_cell"
        assert node_a["properties"]["type"] == "interneuron"

    def test_population_locations(self):
        """Test that population instance locations are parsed."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        node_a = graph.nodes["neuron_A[0]"]
        node_b = graph.nodes["neuron_B[0]"]

        assert node_a["location"]["x"] == 0.0
        assert node_a["location"]["y"] == 0.0
        assert node_a["location"]["z"] == 0.0

        assert node_b["location"]["x"] == 10.0
        assert node_b["location"]["y"] == 0.0
        assert node_b["location"]["z"] == 0.0

    def test_population_without_component_raises_error(self):
        """Test that population without component attribute raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <network id="test_net">
                <population id="pop1" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            with pytest.raises(ParseError, match="missing 'component' attribute"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestNMLParserProjections:
    """Test parsing of network projections (connections)."""

    def test_parse_projections(self):
        """Test that projections are parsed and added as edges."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path, edges=True)
        graph = parser.parse()

        # Check edge exists
        assert graph.number_of_edges() >= 1
        assert graph.has_edge("neuron_A[0]", "neuron_B[0]")

    def test_projection_edge_attributes(self):
        """Test that projection edges have correct attributes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path, edges=True)
        graph = parser.parse()

        # Get edge data
        edges = list(graph.edges(data=True))
        assert len(edges) >= 1

        # Check first edge attributes
        source, target, data = edges[0]
        assert source == "neuron_A[0]"
        assert target == "neuron_B[0]"
        assert data["projection"] == "conn_A_to_B"
        assert data["synapse"] == "test_exc_syn"
        assert data["synapse_type"] == "expTwoSynapse"

    def test_projection_with_unknown_population_raises_error(self):
        """Test that projection referencing unknown population raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="unknown_pop" synapse="syn">
                    <connection id="0" preCellId="../pop1/0/cell"
                               postCellId="../unknown_pop/0/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            with pytest.raises(ParseError, match="unknown.*postsynaptic population"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_multiple_connections_without_ids(self):
        """Test that multiple connections without id attributes are all parsed."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="3" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                    <instance id="1"><location x="20" y="0" z="0"/></instance>
                    <instance id="2"><location x="30" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                    <connection preCellId="../pop1/0/cell" postCellId="../pop2/0/cell"/>
                    <connection preCellId="../pop1/0/cell" postCellId="../pop2/1/cell"/>
                    <connection preCellId="../pop1/0/cell" postCellId="../pop2/2/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Should have exactly 3 edges (one per connection)
            assert (
                graph.number_of_edges() == 3
            ), f"Expected 3 edges but got {graph.number_of_edges()}"

            # Verify each target is reached
            assert graph.has_edge("pop1[0]", "pop2[0]")
            assert graph.has_edge("pop1[0]", "pop2[1]")
            assert graph.has_edge("pop1[0]", "pop2[2]")
        finally:
            Path(temp_file).unlink()

    def test_multiple_connections_single_projection(self):
        """Test that multiple connections in a single projection are all parsed."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="2" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                    <instance id="1"><location x="10" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="2" type="populationList">
                    <instance id="0"><location x="20" y="0" z="0"/></instance>
                    <instance id="1"><location x="30" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                    <connection id="0" preCellId="../pop1/0/cell" postCellId="../pop2/0/cell"/>
                    <connection id="1" preCellId="../pop1/0/cell" postCellId="../pop2/1/cell"/>
                    <connection id="2" preCellId="../pop1/1/cell" postCellId="../pop2/0/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Should have exactly 3 edges
            assert (
                graph.number_of_edges() == 3
            ), f"Expected 3 edges but got {graph.number_of_edges()}"
        finally:
            Path(temp_file).unlink()

    def test_multiple_projections_with_connections(self):
        """Test that multiple projections each with connections are all parsed.

        This includes testing parallel edges (multiple connections between same nodes)
        which is valid in a MultiDiGraph.
        """
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                </population>
                <population id="pop3" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="20" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                    <!-- Two parallel connections between same neurons -->
                    <connection id="0" preCellId="../pop1/0/cell" postCellId="../pop2/0/cell"/>
                    <connection id="1" preCellId="../pop1/0/cell" postCellId="../pop2/0/cell"/>
                </projection>
                <projection id="proj2" presynapticPopulation="pop2"
                           postsynapticPopulation="pop3" synapse="syn">
                    <connection id="0" preCellId="../pop2/0/cell" postCellId="../pop3/0/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Should have exactly 3 edges (2 parallel edges from proj1 + 1 from proj2)
            # MultiDiGraph allows multiple edges between the same pair of nodes
            assert (
                graph.number_of_edges() == 3
            ), f"Expected 3 edges but got {graph.number_of_edges()}"
        finally:
            Path(temp_file).unlink()

    def test_empty_projection_parses_without_error(self):
        """Test that projection with no connections parses without error."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            graph = parser.parse()

            # Should have 0 edges since projection has no connections
            assert graph.number_of_edges() == 0
        finally:
            Path(temp_file).unlink()

    def test_connection_wd_elements_parsed(self):
        """Test that connectionWD elements are parsed with weight attribute."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="2" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                    <instance id="1"><location x="20" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                    <connectionWD id="0" preCellId="../pop1/0/cell"
                                 postCellId="../pop2/0/cell" weight="0.5" delay="2ms"/>
                    <connectionWD id="1" preCellId="../pop1/0/cell"
                                 postCellId="../pop2/1/cell" weight="0.8" delay="3ms"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Should have 2 edges from connectionWD elements
            assert (
                graph.number_of_edges() == 2
            ), f"Expected 2 edges but got {graph.number_of_edges()}"

            # Verify edges exist
            assert graph.has_edge("pop1[0]", "pop2[0]")
            assert graph.has_edge("pop1[0]", "pop2[1]")

            # Verify weight attributes are captured
            edge_data_0 = graph.get_edge_data("pop1[0]", "pop2[0]", 0)
            assert edge_data_0 is not None
            assert "weight" in edge_data_0
            assert edge_data_0["weight"] == 0.5

            edge_data_1 = graph.get_edge_data("pop1[0]", "pop2[1]", 0)
            assert edge_data_1 is not None
            assert "weight" in edge_data_1
            assert edge_data_1["weight"] == 0.8

        finally:
            Path(temp_file).unlink()

    def test_mixed_connection_and_connection_wd(self):
        """Test that both connection and connectionWD elements can coexist."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="3" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                    <instance id="1"><location x="20" y="0" z="0"/></instance>
                    <instance id="2"><location x="30" y="0" z="0"/></instance>
                </population>
                <projection id="proj1" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="syn">
                    <connection id="0" preCellId="../pop1/0/cell"
                               postCellId="../pop2/0/cell"/>
                    <connectionWD id="1" preCellId="../pop1/0/cell"
                                 postCellId="../pop2/1/cell" weight="0.75" delay="1ms"/>
                    <connection id="2" preCellId="../pop1/0/cell"
                               postCellId="../pop2/2/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Should have 3 edges (2 connection + 1 connectionWD)
            assert (
                graph.number_of_edges() == 3
            ), f"Expected 3 edges but got {graph.number_of_edges()}"

            # Verify all edges exist
            assert graph.has_edge("pop1[0]", "pop2[0]")
            assert graph.has_edge("pop1[0]", "pop2[1]")
            assert graph.has_edge("pop1[0]", "pop2[2]")

            # Verify weight attribute only on connectionWD
            edge_data_0 = graph.get_edge_data("pop1[0]", "pop2[0]", 0)
            assert "weight" not in edge_data_0  # regular connection has no weight

            edge_data_1 = graph.get_edge_data("pop1[0]", "pop2[1]", 0)
            assert "weight" in edge_data_1  # connectionWD has weight
            assert edge_data_1["weight"] == 0.75

            edge_data_2 = graph.get_edge_data("pop1[0]", "pop2[2]", 0)
            assert "weight" not in edge_data_2  # regular connection has no weight

        finally:
            Path(temp_file).unlink()

    def test_inhibitory_connection_wd_has_negative_weight(self):
        """connectionWD with an inhibitory synapse name ('inh') gets a negative weight."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="neuron_to_neuron_inh_syn" gbase="0.01nS" erev="-70mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                </population>
                <projection id="proj_inh" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="neuron_to_neuron_inh_syn">
                    <connectionWD id="0" preCellId="../pop1/0/cell"
                                 postCellId="../pop2/0/cell" weight="1.0" delay="0ms"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            edge_data = graph.get_edge_data("pop1[0]", "pop2[0]", 0)
            assert edge_data is not None
            assert "weight" in edge_data
            assert edge_data["weight"] == -1.0
        finally:
            Path(temp_file).unlink()

    def test_excitatory_connection_wd_has_positive_weight(self):
        """Test that connectionWD with excitatory synapse name (no 'inh') keeps positive weight."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="neuron_to_neuron_exc_syn" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                </population>
                <projection id="proj_exc" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="neuron_to_neuron_exc_syn">
                    <connectionWD id="0" preCellId="../pop1/0/cell"
                                 postCellId="../pop2/0/cell" weight="1.0" delay="0ms"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            edge_data = graph.get_edge_data("pop1[0]", "pop2[0]", 0)
            assert edge_data is not None
            assert "weight" in edge_data
            assert edge_data["weight"] == 1.0
        finally:
            Path(temp_file).unlink()

    def test_plain_connection_unaffected_by_synapse_type(self):
        """Test that plain connection elements have no weight regardless of synapse name."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="neuron_to_neuron_inh_syn" gbase="0.01nS" erev="-70mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <population id="pop2" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="10" y="0" z="0"/></instance>
                </population>
                <projection id="proj_inh" presynapticPopulation="pop1"
                           postsynapticPopulation="pop2" synapse="neuron_to_neuron_inh_syn">
                    <connection id="0" preCellId="../pop1/0/cell"
                               postCellId="../pop2/0/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            edge_data = graph.get_edge_data("pop1[0]", "pop2[0]", 0)
            assert edge_data is not None
            assert "weight" not in edge_data
        finally:
            Path(temp_file).unlink()


class TestNMLParserInputLists:
    """Test parsing of input lists (stimulation)."""

    def test_parse_input_lists(self):
        """Test that input lists are parsed correctly."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        # Check inputs are stored in graph
        assert "inputs" in graph.graph
        inputs = graph.graph["inputs"]
        assert len(inputs) >= 1

    def test_input_list_attributes(self):
        """Test that input list attributes are correct."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        inputs = graph.graph["inputs"]
        input_item = inputs[0]
        assert input_item["target"] == "neuron_A[0]"
        assert input_item["component"] == "test_stim"
        assert input_item["component_type"] == "pulseGenerator"

    def test_input_added_to_node_metadata(self):
        """Test that inputs are added to target node metadata."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        node_a = graph.nodes["neuron_A[0]"]
        assert "inputs" in node_a
        assert len(node_a["inputs"]) >= 1
        assert node_a["inputs"][0]["component"] == "test_stim"

    def test_input_with_unknown_population_raises_error(self):
        """Test that input list referencing unknown population raises ParseError."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <pulseGenerator id="stim" delay="50 ms" duration="100 ms" amplitude="5pA"/>
            <network id="test_net">
                <population id="pop1" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                </population>
                <inputList id="input1" population="unknown_pop" component="stim">
                    <input id="0" target="../unknown_pop/0/cell"
                           destination="synapses"/>
                </inputList>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            with pytest.raises(ParseError, match="unknown population"):
                parser.parse()
        finally:
            Path(temp_file).unlink()


class TestNMLParserNetworkMetadata:
    """Test parsing of network-level metadata."""

    def test_network_id_stored(self):
        """Test that network ID is stored in graph attributes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        assert graph.graph["network_id"] == "minimal_test_network"

    def test_document_id_stored(self):
        """Test that document ID is stored in graph attributes."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        assert graph.graph["id"] == "minimal_test_network"


class TestNMLParserIntegration:
    """Integration tests for complete network parsing."""

    def test_parse_complete_minimal_network(self):
        """Test parsing a complete minimal network."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path, edges=True)
        graph = parser.parse()

        # Verify structure
        assert graph.number_of_nodes() == 2
        assert graph.number_of_edges() >= 1

        # Verify components
        assert len(graph.graph["components"]) == 3

        # Verify connectivity
        assert graph.has_edge("neuron_A[0]", "neuron_B[0]")

        # Verify inputs
        assert "inputs" in graph.graph
        assert len(graph.graph["inputs"]) >= 1

    def test_graph_is_directed(self):
        """Test that returned graph is directed."""
        fixture_path = Path(__file__).parent / "fixtures" / "minimal_network.net.nml"
        parser = NMLParser(fixture_path)
        graph = parser.parse()

        assert graph.is_directed()
        assert isinstance(graph, nx.MultiDiGraph)

    def test_empty_network_parses_without_error(self):
        """Test that empty network (no populations) parses without error."""
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="empty">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <network id="empty_net">
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            parser = NMLParser(temp_file)
            graph = parser.parse()
            assert graph.number_of_nodes() == 0
            assert graph.number_of_edges() == 0
        finally:
            Path(temp_file).unlink()

    def test_edge_count_validation_end_to_end(self):
        """End-to-end test: parse → verify edge count matches connection definitions.

        This test validates that the edge count in the parsed graph exactly matches
        the number of connection elements defined in the source NML file.
        """
        xml_content = """<?xml version="1.0"?>
        <neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="e2e_test">
            <iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV"
                     C="3pF" leakConductance="0.1nS"/>
            <expTwoSynapse id="syn1" gbase="0.01nS" erev="0mV"
                          tauDecay="10ms" tauRise="3ms"/>
            <expTwoSynapse id="syn2" gbase="0.02nS" erev="0mV"
                          tauDecay="5ms" tauRise="2ms"/>
            <network id="e2e_net">
                <population id="layer1" component="cell" size="2" type="populationList">
                    <instance id="0"><location x="0" y="0" z="0"/></instance>
                    <instance id="1"><location x="10" y="0" z="0"/></instance>
                </population>
                <population id="layer2" component="cell" size="3" type="populationList">
                    <instance id="0"><location x="20" y="0" z="0"/></instance>
                    <instance id="1"><location x="30" y="0" z="0"/></instance>
                    <instance id="2"><location x="40" y="0" z="0"/></instance>
                </population>
                <population id="layer3" component="cell" size="1" type="populationList">
                    <instance id="0"><location x="50" y="0" z="0"/></instance>
                </population>

                <!-- Projection 1: layer1 -> layer2 with 4 connections -->
                <projection id="proj1" presynapticPopulation="layer1"
                           postsynapticPopulation="layer2" synapse="syn1">
                    <connection id="0" preCellId="../layer1/0/cell" postCellId="../layer2/0/cell"/>
                    <connection id="1" preCellId="../layer1/0/cell" postCellId="../layer2/1/cell"/>
                    <connection id="2" preCellId="../layer1/1/cell" postCellId="../layer2/1/cell"/>
                    <connection id="3" preCellId="../layer1/1/cell" postCellId="../layer2/2/cell"/>
                </projection>

                <!-- Projection 2: layer2 -> layer3 with 2 connections (some without IDs) -->
                <projection id="proj2" presynapticPopulation="layer2"
                           postsynapticPopulation="layer3" synapse="syn2">
                    <connection preCellId="../layer2/0/cell" postCellId="../layer3/0/cell"/>
                    <connection preCellId="../layer2/2/cell" postCellId="../layer3/0/cell"/>
                </projection>
            </network>
        </neuroml>
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False) as f:
            f.write(xml_content)
            temp_file = f.name

        try:
            # Parse the network
            parser = NMLParser(temp_file, edges=True)
            graph = parser.parse()

            # Verify node count (2 + 3 + 1 = 6 neurons)
            assert (
                graph.number_of_nodes() == 6
            ), f"Expected 6 nodes but got {graph.number_of_nodes()}"

            # Verify edge count (4 + 2 = 6 connections total)
            expected_edges = 6
            actual_edges = graph.number_of_edges()
            assert (
                actual_edges == expected_edges
            ), f"Expected {expected_edges} edges but got {actual_edges}"

            # Verify specific connections exist
            # From proj1
            assert graph.has_edge(
                "layer1[0]", "layer2[0]"
            ), "Missing edge: layer1[0] -> layer2[0]"
            assert graph.has_edge(
                "layer1[0]", "layer2[1]"
            ), "Missing edge: layer1[0] -> layer2[1]"
            assert graph.has_edge(
                "layer1[1]", "layer2[1]"
            ), "Missing edge: layer1[1] -> layer2[1]"
            assert graph.has_edge(
                "layer1[1]", "layer2[2]"
            ), "Missing edge: layer1[1] -> layer2[2]"

            # From proj2 (connections without IDs)
            assert graph.has_edge(
                "layer2[0]", "layer3[0]"
            ), "Missing edge: layer2[0] -> layer3[0]"
            assert graph.has_edge(
                "layer2[2]", "layer3[0]"
            ), "Missing edge: layer2[2] -> layer3[0]"

            # Verify edge metadata
            edges_proj1 = [
                e for e in graph.edges(data=True) if e[2]["projection"] == "proj1"
            ]
            assert (
                len(edges_proj1) == 4
            ), f"Expected 4 edges from proj1 but got {len(edges_proj1)}"

            edges_proj2 = [
                e for e in graph.edges(data=True) if e[2]["projection"] == "proj2"
            ]
            assert (
                len(edges_proj2) == 2
            ), f"Expected 2 edges from proj2 but got {len(edges_proj2)}"

        finally:
            Path(temp_file).unlink()
