"""Tests for the Network class."""

import networkx as nx
import numpy as np
import pytest

# Skip all tests in this module if Lava is not installed
# Network class requires Lava for process mappings
pytest.importorskip(
    "lava.proc.lif.process",
    reason="Lava is required for Network tests but must be installed from source"
)

from neuroml2loihi.exceptions import CompileError, ParseError
from neuroml2loihi.ir.config import Configuration
from neuroml2loihi.networks.network import Network

# These suites test assembly structure with attribute-less components and a
# bare Configuration(), which only the static (v1) mappings accept. The
# derived built-ins are covered in test_builtins.py / test_network_derived.py.
pytestmark = pytest.mark.usefixtures("legacy_mappings")


class TestNetworkConstruction:
    """Test suite for Network class construction."""

    def test_network_can_be_instantiated(self):
        """Test that Network can be instantiated with valid inputs."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        network = Network(graph, config)

        assert isinstance(network, Network)
        assert network.graph is graph
        assert network.config is config
        assert network.input_process is None

    def test_network_requires_digraph(self):
        """Test that Network raises ParseError if graph is not DiGraph."""
        config = Configuration()

        with pytest.raises(ParseError) as exc_info:
            Network("not a graph", config)

        assert "must be a networkx.DiGraph" in str(exc_info.value)

    def test_network_requires_configuration(self):
        """Test that Network raises ParseError if config is not Configuration."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}

        with pytest.raises(ParseError) as exc_info:
            Network(graph, "not a config")

        assert "must be a Configuration" in str(exc_info.value)

    def test_network_accepts_empty_graph(self):
        """Test that Network accepts an empty graph."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        network = Network(graph, config)

        assert network.graph.number_of_nodes() == 0
        assert network.graph.number_of_edges() == 0


class TestNetworkAssemblyBasic:
    """Test suite for basic Network assembly functionality."""

    def test_assemble_requires_components_attribute(self):
        """Test that assembly raises CompileError if graph missing components."""
        graph = nx.DiGraph()  # No components attribute
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "missing 'components' attribute" in str(exc_info.value)

    def test_assemble_empty_network(self):
        """Test that assembly works with empty network."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        network = Network(graph, config)

        assert len(network._processes) == 0


class TestNetworkAssemblySingleNeuron:
    """Test suite for Network assembly with single neuron."""

    def test_assemble_single_neuron(self):
        """Test assembling a network with a single neuron."""
        # Create minimal graph with one neuron
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {"thresh": "-30mV"}}
        }
        graph.add_node(
            "neuron_A[0]", component="test_cell", population="neuron_A", instance_id="0"
        )

        config = Configuration()
        network = Network(graph, config)

        processes = network._processes
        assert len(processes) == 1
        assert "neuron_A[0]" in processes
        # process_class should be the LIF class (when Lava is installed)
        process_class = processes["neuron_A[0]"]["process_class"]
        assert process_class.__name__ == "LIF"
        assert processes["neuron_A[0]"]["component_type"] == "iafCell"

    def test_assemble_node_without_component_raises_error(self):
        """Test that node without component attribute raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        graph.add_node("neuron_A[0]")  # Missing component attribute

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "missing 'component' attribute" in str(exc_info.value)

    def test_assemble_node_with_unknown_component_raises_error(self):
        """Test that node with unknown component raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        graph.add_node("neuron_A[0]", component="unknown_cell")

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "unknown component" in str(exc_info.value)

    def test_assemble_component_without_type_raises_error(self):
        """Test that component without type raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"attributes": {"thresh": "-30mV"}}  # Missing type
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "missing 'type' attribute" in str(exc_info.value)

    def test_assemble_unmapped_neuron_type_raises_error(self):
        """Test that unmapped NeuroML tag raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "unsupportedNeuronType", "attributes": {}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "has no mapping" in str(exc_info.value)
        assert "unsupportedNeuronType" in str(exc_info.value)


class TestNetworkAssemblyTwoNeurons:
    """Test suite for Network assembly with two connected neurons."""

    def test_assemble_two_neurons_with_connection(self):
        """Test assembling a network with two connected neurons."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {"thresh": "-30mV"}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"gbase": "0.01nS"}},
        }

        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge(
            "neuron_A[0]",
            "neuron_B[0]",
            synapse="test_syn",
            synapse_type="expTwoSynapse",
        )

        config = Configuration()
        network = Network(graph, config)

        processes = network._processes
        assert len(processes) == 2
        assert "neuron_A[0]" in processes
        assert "neuron_B[0]" in processes

    def test_assemble_edge_with_invalid_source_raises_error(self):
        """Test that edge with invalid source raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {}},
        }

        graph.add_node("neuron_B[0]", component="test_cell")
        # Add edge with non-existent source
        graph.add_edge(
            "neuron_A[0]", "neuron_B[0]", synapse="test_syn"
        )  # neuron_A not added as proper node

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        # neuron_A[0] exists in graph but has no component attribute
        assert "missing 'component' attribute" in str(exc_info.value)

    def test_assemble_edge_with_unmapped_synapse_raises_error(self):
        """Test that edge with unmapped synapse type raises CompileError."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "unsupportedSynapseType", "attributes": {}},
        }

        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")

        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "has no mapping" in str(exc_info.value)


class TestNetworkInputProcess:
    """Test suite for Network.input_process creation."""

    def test_input_process_created_from_graph_inputs(self):
        """Test that input_process is created from graph inputs."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]

        config = Configuration()
        network = Network(graph, config)

        assert network.input_process is not None
        # When Lava is not installed, input_process is a dict with metadata
        if isinstance(network.input_process, dict):
            assert network.input_process["process_class"] == "Dense"
            assert "neuron_A[0]" in network.input_process["target_neurons"]
        # When Lava is installed, input_process is a Dense instance
        else:
            assert hasattr(network.input_process, "a_out")

    def test_input_process_none_without_inputs(self):
        """Test that input_process is None when no inputs specified."""
        graph = nx.DiGraph()
        graph.graph["components"] = {"test_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()
        network = Network(graph, config)

        assert network.input_process is None


class TestNetworkIntegration:
    """Integration tests using realistic fixtures."""

    def test_assemble_minimal_network_fixture(self):
        """Test assembly with minimal network from fixtures."""
        # This test uses the NMLParser to create a realistic graph
        from pathlib import Path

        from neuroml2loihi.parsers.lems import LEMSParser
        from neuroml2loihi.parsers.nml import NMLParser

        fixtures_dir = Path(__file__).parent / "fixtures"
        nml_file = fixtures_dir / "minimal_network.net.nml"
        lems_file = fixtures_dir / "minimal_experiment.lems.xml"

        # Parse files
        nml_parser = NMLParser(nml_file)
        graph = nml_parser.parse()

        lems_parser = LEMSParser(lems_file)
        config = lems_parser.parse()

        # Create and assemble network
        network = Network(graph, config)

        processes = network._processes

        # Minimal network has 2 neurons
        assert len(processes) == 2
        assert "neuron_A[0]" in processes
        assert "neuron_B[0]" in processes

        # Both should map to LIF process
        assert processes["neuron_A[0]"]["process_class"].__name__ == "LIF"
        assert processes["neuron_B[0]"]["process_class"].__name__ == "LIF"

        # Should have input process (from inputList)
        assert network.input_process is not None


class TestLavaProcessInstantiation:
    """Test suite for Lava process instantiation (when Lava is available)."""

    def test_network_creates_neuron_process(self):
        """Test that Network creates a vectorized neuron process."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {"thresh": "-30mV"}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")

        config = Configuration()
        network = Network(graph, config)

        # Should have created neuron process with shape (2,)
        assert network.neuron_process is not None
        # Check if it's an actual Lava process (will be None if Lava not installed)
        if network.neuron_process is not None:
            assert hasattr(network.neuron_process, "s_out")
            assert hasattr(network.neuron_process, "a_in")

    def test_network_creates_recurrent_dense(self):
        """Test that Network creates Dense process for recurrent connections."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.5"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")

        config = Configuration()
        network = Network(graph, config)

        # Should have created recurrent Dense process
        assert network.recurrent_dense is not None
        if network.recurrent_dense is not None:
            assert hasattr(network.recurrent_dense, "s_in")
            assert hasattr(network.recurrent_dense, "a_out")

    def test_network_extracts_weights_from_synapses(self):
        """Test that Network extracts actual weights from synapse attributes."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.75"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")

        config = Configuration()
        network = Network(graph, config)

        # Check that adjacency matrix has the correct weight
        assert network._adjacency_matrix is not None
        assert network._adjacency_matrix[0, 1] == 0.75

    def test_network_with_multiple_connections(self):
        """Test network with multiple neurons and connections."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "1.0"}},
        }

        # Create 3 neurons
        for i in range(3):
            graph.add_node(f"neuron[{i}]", component="test_cell")

        # Create connections: 0->1, 1->2, 2->0 (cyclic)
        graph.add_edge("neuron[0]", "neuron[1]", synapse="test_syn")
        graph.add_edge("neuron[1]", "neuron[2]", synapse="test_syn")
        graph.add_edge("neuron[2]", "neuron[0]", synapse="test_syn")

        config = Configuration()
        network = Network(graph, config)

        # Should have 3 neurons
        assert len(network._node_list) == 3

        # Should have neuron process with shape (3,)
        assert network.neuron_process is not None

        # Should have recurrent Dense
        assert network.recurrent_dense is not None

        # Should have 3 connections in adjacency matrix
        assert np.count_nonzero(network._adjacency_matrix) == 3

    def test_network_with_input_process_creates_dense(self):
        """Test input process creation behavior (Dense with Lava, dict without)."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]

        config = Configuration()
        network = Network(graph, config)

        # Input process should always be created when inputs are present
        assert network.input_process is not None

        # Behavior depends on whether Lava is available:
        # - With Lava: input_process is a Dense instance with a_out attribute
        # - Without Lava: input_process is a dict with metadata
        if network.neuron_process is not None:
            # Lava is available - should be a Dense process
            assert hasattr(network.input_process, "a_out")
            assert not isinstance(network.input_process, dict)
        else:
            # Lava not available - should be metadata dict
            assert isinstance(network.input_process, dict)
            assert network.input_process["process_class"] == "Dense"

    def test_network_node_ordering_consistency(self):
        """Test that node ordering is consistent and frozen."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}}
        }

        # Add nodes in specific order
        for name in ["C", "A", "B"]:
            graph.add_node(f"neuron_{name}", component="test_cell")

        config = Configuration()
        network = Network(graph, config)

        # Node list should be frozen (order preserved from _processes.keys())
        assert len(network._node_list) == 3

        # Verify mapping is consistent
        for node_id in network._node_list:
            idx = network._node_to_idx[node_id]
            assert network._node_list[idx] == node_id

    def test_network_without_connections_skips_dense(self):
        """Test that Dense is not created when there are no connections."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        # No edges added

        config = Configuration()
        network = Network(graph, config)

        # Should have LIF but no recurrent Dense
        if network.neuron_process is not None:
            assert network.recurrent_dense is None

    def test_per_connection_weights_produce_non_uniform_adjacency_matrix(self):
        """Non-uniform connectionWD weights must produce a non-uniform adjacency matrix.

        Regression test for: weights from .nml not parsed; matrix defaults to 1.0.
        """
        graph = nx.MultiDiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {
                "type": "expTwoSynapse",
                "attributes": {},  # No weight at synapse-component level
            },
        }
        graph.add_node("n[0]", component="test_cell")
        graph.add_node("n[1]", component="test_cell")
        graph.add_node("n[2]", component="test_cell")

        # Two connections with distinct per-connection weights (connectionWD style)
        graph.add_edge("n[0]", "n[1]", synapse="test_syn", weight="0.3")
        graph.add_edge("n[0]", "n[2]", synapse="test_syn", weight="0.7")

        config = Configuration()
        network = Network(graph, config)

        assert network._adjacency_matrix is not None

        # Find indices
        idx0 = network._node_to_idx["n[0]"]
        idx1 = network._node_to_idx["n[1]"]
        idx2 = network._node_to_idx["n[2]"]

        assert network._adjacency_matrix[idx0, idx1] == pytest.approx(0.3)
        assert network._adjacency_matrix[idx0, idx2] == pytest.approx(0.7)
        # Verify the weights are actually different (non-uniform)
        assert network._adjacency_matrix[idx0, idx1] != network._adjacency_matrix[idx0, idx2]

    def test_synapse_process_class_set_from_mapping(self):
        """Test that _synapse_process_class is resolved from the mapping."""
        from lava.proc.dense.process import Dense

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.5"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")

        config = Configuration()
        network = Network(graph, config)

        # expTwoSynapse maps to Dense, so _synapse_process_class must be Dense
        assert network._synapse_process_class is Dense
        # recurrent_dense should be instantiated from the mapped class
        assert isinstance(network.recurrent_dense, Dense)

    def test_incompatible_synapse_process_raises_compile_error(self):
        """Test that a mapped synapse process lacking required ports raises CompileError."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class IncompatibleSynapse:
            """A synapse-like class that lacks the required s_in and a_out ports."""

            def __init__(self, weights):
                pass

        # Build a fake mapping that uses IncompatibleSynapse for expTwoSynapse
        original_mapping = m.get_mapping()
        fake_mapping = dict(original_mapping)
        fake_mapping["expTwoSynapse"] = IncompatibleSynapse

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.5"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")

        config = Configuration()

        with patch.object(m, "_NEUROPROCMAPPING", fake_mapping):
            with pytest.raises(CompileError) as exc_info:
                Network(graph, config)

        assert "incompatible" in str(exc_info.value)
        assert "s_in" in str(exc_info.value)
        assert "a_out" in str(exc_info.value)


class TestMappingInitialization:
    """Test suite for automatic mapping initialization in Network."""

    def test_network_initialization_initializes_mapping(self):
        """Test that Network constructor automatically initializes mapping."""
        from neuroml2loihi.mappings import (
            get_process_for_tag,
            list_available_tags,
        )

        # Create a minimal network
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()

        # Create network - this should initialize the mapping
        network = Network(graph, config)

        # Verify network was created successfully
        assert network is not None

        # Verify mapping functions work without explicit get_mapping() call
        # These should not raise RuntimeError
        process = get_process_for_tag("iafCell")
        assert hasattr(process, "__name__")

        tags = list_available_tags()
        assert isinstance(tags, list)
        assert len(tags) > 0

    def test_mapping_functions_work_after_network_creation(self):
        """Test that all mapping functions work after Network creation."""
        from neuroml2loihi.mappings import (
            get_process_for_tag,
            list_available_tags,
            register_mapping,
        )

        # Create a minimal network
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()
        Network(graph, config)  # Initialize mapping

        # Test get_process_for_tag
        lif_process = get_process_for_tag("iafCell")
        assert lif_process.__name__ == "LIF"

        # Test list_available_tags
        tags = list_available_tags()
        assert "iafCell" in tags
        assert "expTwoSynapse" in tags

        # Test register_mapping
        from neuroml2loihi.mappings import NEUROPROCMAPPING
        original_value = NEUROPROCMAPPING.get("test_network_tag")

        try:
            register_mapping("test_network_tag", "TestProcess")
            assert get_process_for_tag("test_network_tag") == "TestProcess"
        finally:
            # Cleanup
            if original_value is None:
                NEUROPROCMAPPING.pop("test_network_tag", None)
            else:
                NEUROPROCMAPPING["test_network_tag"] = original_value


class TestWeightScaleFactors:
    """Test suite for recurrent and input weight scale factors."""

    def _make_recurrent_graph(self):
        """Create a simple two-neuron graph with a recurrent connection."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.5"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")
        return graph

    def _make_input_graph(self):
        """Create a graph with one neuron and an external input."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]
        return graph

    def test_default_no_scaling_recurrent(self):
        """Default config (no scale factor) leaves recurrent weights unchanged."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config)

        assert network.recurrent_dense is not None
        dense_weights = network.recurrent_dense.weights.init
        # Weight in graph is 0.5; unscaled Dense weights should contain 0.5
        assert float(np.max(np.abs(dense_weights))) == pytest.approx(0.5)

    def test_recurrent_scale_factor_multiplies_weights(self):
        """recurrent_weight_scale_factor=2.0 should double recurrent weights."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config, recurrent_weight_scale_factor=2.0)

        assert network.recurrent_dense is not None
        dense_weights = network.recurrent_dense.weights.init
        # Original weight 0.5 multiplied by 2.0 → 1.0
        assert float(np.max(np.abs(dense_weights))) == pytest.approx(1.0)

    def test_input_scale_factor_multiplies_weights(self):
        """input_weight_scale_factor=4.0 should quadruple input weights."""
        graph = self._make_input_graph()
        config = Configuration()
        network = Network(graph, config, input_weight_scale_factor=4.0)

        assert network.input_process is not None
        assert hasattr(network.input_process, "weights")
        dense_weights = network.input_process.weights.init
        # Original identity weight is 1.0 multiplied by 4.0 → 4.0
        assert float(np.max(np.abs(dense_weights))) == pytest.approx(4.0)

    def test_both_scale_factors_applied_independently(self):
        """Both scale factors are applied to their respective pathways."""
        # Build a graph that has both recurrent connections and external inputs
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "1.0"}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]

        config = Configuration()
        network = Network(
            graph,
            config,
            recurrent_weight_scale_factor=5.0,
            input_weight_scale_factor=2.0,
        )

        # Recurrent weights: 1.0 * 5.0 = 5.0
        assert network.recurrent_dense is not None
        rec_weights = network.recurrent_dense.weights.init
        assert float(np.max(np.abs(rec_weights))) == pytest.approx(5.0)

        # Input weights: 1.0 * 2.0 = 2.0
        assert network.input_process is not None
        inp_weights = network.input_process.weights.init
        assert float(np.max(np.abs(inp_weights))) == pytest.approx(2.0)

    def test_invalid_recurrent_scale_factor_non_numeric(self):
        """Non-numeric recurrent_weight_scale_factor raises CompileError."""
        graph = self._make_recurrent_graph()
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, recurrent_weight_scale_factor="bad")

        assert "recurrent_weight_scale_factor" in str(exc_info.value)
        assert "numeric" in str(exc_info.value)

    def test_recurrent_scale_factor_zero_zeros_weights(self):
        """recurrent_weight_scale_factor=0 is allowed and zeros recurrent weights.

        Active-scaling experiments set this to 0 to disable
        connectome propagation while keeping the synapse topology, so only
        input-driven neurons spike.
        """
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config, recurrent_weight_scale_factor=0)

        assert network.recurrent_dense is not None
        dense_weights = network.recurrent_dense.weights.init
        # Original weight 0.5 * 0 = 0 across the recurrent matrix.
        assert float(np.max(np.abs(dense_weights))) == pytest.approx(0.0)

    def test_invalid_recurrent_scale_factor_negative(self):
        """Negative recurrent_weight_scale_factor raises CompileError."""
        graph = self._make_recurrent_graph()
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, recurrent_weight_scale_factor=-1.0)

        assert "recurrent_weight_scale_factor" in str(exc_info.value)
        assert ">= 0" in str(exc_info.value)

    def test_invalid_input_scale_factor_non_numeric(self):
        """Non-numeric input_weight_scale_factor raises CompileError."""
        graph = self._make_input_graph()
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, input_weight_scale_factor="bad")

        assert "input_weight_scale_factor" in str(exc_info.value)
        assert "numeric" in str(exc_info.value)

    def test_invalid_input_scale_factor_zero(self):
        """Zero input_weight_scale_factor raises CompileError."""
        graph = self._make_input_graph()
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, input_weight_scale_factor=0)

        assert "input_weight_scale_factor" in str(exc_info.value)
        assert "> 0" in str(exc_info.value)


class TestWeightExpParameters:
    """Test suite for recurrent_weight_exp and input_weight_exp parameters."""

    def _make_recurrent_graph(self):
        """Create a simple two-neuron graph with a recurrent connection."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "0.5"}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")
        return graph

    def _make_input_graph(self):
        """Create a graph with one neuron and an external input."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]
        return graph

    def test_recurrent_weight_exp_none_by_default(self):
        """recurrent_weight_exp defaults to None."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config)
        assert network.recurrent_weight_exp is None

    def test_input_weight_exp_none_by_default(self):
        """input_weight_exp defaults to None."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config)
        assert network.input_weight_exp is None

    def test_recurrent_weight_exp_stored(self):
        """recurrent_weight_exp is stored as an instance attribute."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        network = Network(graph, config, recurrent_weight_exp=6)
        assert network.recurrent_weight_exp == 6

    def test_input_weight_exp_stored(self):
        """input_weight_exp is stored as an instance attribute."""
        graph = self._make_input_graph()
        config = Configuration()
        network = Network(graph, config, input_weight_exp=3)
        assert network.input_weight_exp == 3

    def test_invalid_recurrent_weight_exp_non_integer(self):
        """Non-integer recurrent_weight_exp raises CompileError."""
        graph = self._make_recurrent_graph()
        config = Configuration()
        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, recurrent_weight_exp=1.5)
        assert "recurrent_weight_exp" in str(exc_info.value)
        assert "integer" in str(exc_info.value)

    def test_invalid_input_weight_exp_non_integer(self):
        """Non-integer input_weight_exp raises CompileError."""
        graph = self._make_input_graph()
        config = Configuration()
        with pytest.raises(CompileError) as exc_info:
            Network(graph, config, input_weight_exp="bad")
        assert "input_weight_exp" in str(exc_info.value)
        assert "integer" in str(exc_info.value)

    def test_network_with_weight_exp_creates_processes(self):
        """Network with both weight_exp params assembles without errors."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": "expTwoSynapse", "attributes": {"weight": "1.0"}},
            "test_stim": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="test_cell")
        graph.add_node("neuron_B[0]", component="test_cell")
        graph.add_edge("neuron_A[0]", "neuron_B[0]", synapse="test_syn")
        graph.graph["inputs"] = [
            {
                "id": "stim1",
                "target": "neuron_A[0]",
                "component": "test_stim",
                "component_type": "pulseGenerator",
            }
        ]

        config = Configuration()
        network = Network(
            graph,
            config,
            recurrent_weight_exp=6,
            input_weight_exp=3,
        )

        assert network.recurrent_weight_exp == 6
        assert network.input_weight_exp == 3
        assert network.neuron_process is not None
        assert network.recurrent_dense is not None
        assert network.input_process is not None
