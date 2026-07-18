"""Tests for the Network class that don't require Lava installation."""

import networkx as nx
import pytest

from neuroml2loihi.exceptions import CompileError, ParseError
from neuroml2loihi.ir.config import Configuration


class TestNetworkValidation:
    """Test suite for Network class input validation."""

    def test_network_requires_digraph(self):
        """Test that Network raises ParseError if graph is not DiGraph."""
        from neuroml2loihi.networks.network import Network

        config = Configuration()

        with pytest.raises(ParseError) as exc_info:
            Network("not a graph", config)

        assert "must be a networkx.DiGraph" in str(exc_info.value)

    def test_network_requires_configuration(self):
        """Test that Network raises ParseError if config is not Configuration."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {}

        with pytest.raises(ParseError) as exc_info:
            Network(graph, "not a config")

        assert "must be a Configuration" in str(exc_info.value)

    def test_network_requires_components_attribute(self):
        """Test that assembly raises CompileError if graph missing components."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()  # No components attribute
        config = Configuration()

        with pytest.raises(CompileError) as exc_info:
            Network(graph, config)

        assert "missing 'components' attribute" in str(exc_info.value)


class TestNetworkBasicAssembly:
    """Test suite for Network basic assembly without Lava."""

    def test_network_accepts_empty_graph(self):
        """Test that Network accepts an empty graph."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            assert network.graph.number_of_nodes() == 0
            assert network.graph.number_of_edges() == 0
            assert network._processes == {}
            assert network._adjacency_matrix is None
            assert network.input_process is None
        except ImportError:
            # If Lava import fails during _create_lava_processes, that's expected
            pytest.skip("Lava not installed - cannot complete assembly")


class TestNetworkNodeMapping:
    """Test suite for node to process mapping validation."""

    def test_node_missing_component_raises_error(self):
        """Test that node without component attribute raises CompileError."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        graph.add_node("neuron_A[0]")  # Missing component attribute

        config = Configuration()

        # Should raise CompileError (or ImportError if Lava not installed)
        with pytest.raises((CompileError, ImportError)) as exc_info:
            Network(graph, config)

        # If we got CompileError, verify it's about missing component
        if isinstance(exc_info.value, CompileError):
            assert "missing 'component' attribute" in str(exc_info.value)

    def test_node_with_unknown_component_raises_error(self):
        """Test that node with unknown component raises CompileError."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        graph.add_node("neuron_A[0]", component="unknown_cell")

        config = Configuration()

        # Should raise CompileError (or ImportError if Lava not installed)
        with pytest.raises((CompileError, ImportError)) as exc_info:
            Network(graph, config)

        # If we got CompileError, verify it's about unknown component
        if isinstance(exc_info.value, CompileError):
            assert "unknown component" in str(exc_info.value)

    def test_component_without_type_raises_error(self):
        """Test that component without type raises CompileError."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"attributes": {"thresh": "-30mV"}}  # Missing type
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()

        # Should raise CompileError (or ImportError if Lava not installed)
        with pytest.raises((CompileError, ImportError)) as exc_info:
            Network(graph, config)

        # If we got CompileError, verify it's about missing type
        if isinstance(exc_info.value, CompileError):
            assert "missing 'type' attribute" in str(exc_info.value)

    def test_unmapped_neuron_type_raises_error(self):
        """Test that unmapped NeuroML tag raises error."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "unsupportedNeuronType", "attributes": {}}
        }
        graph.add_node("neuron_A[0]", component="test_cell")

        config = Configuration()

        # Should raise CompileError, RuntimeError, or ImportError depending on state
        with pytest.raises((CompileError, RuntimeError, ImportError)):
            Network(graph, config)


class TestNetworkEdgeValidation:
    """Test suite for edge validation in network assembly."""

    def test_edge_with_invalid_source_raises_error(self):
        """Test that edge with invalid source raises CompileError."""
        from neuroml2loihi.networks.network import Network

        graph = nx.DiGraph()
        graph.graph["components"] = {}

        graph.add_node("neuron_B[0]", component="test_cell")
        # Add edge with non-existent source
        graph.add_edge(
            "neuron_A[0]", "neuron_B[0]", synapse="test_syn"
        )  # neuron_A not added as proper node

        config = Configuration()

        # Should raise CompileError, RuntimeError, or ImportError depending on state
        with pytest.raises((CompileError, RuntimeError, ImportError)):
            Network(graph, config)

    def test_edge_with_unmapped_synapse_raises_error(self):
        """Test that edge with unmapped synapse type raises error."""
        # Skip this test as it requires Lava mappings to be initialized
        pytest.skip("Requires Lava mappings - tested in test_network.py")


class TestNetworkInputProcess:
    """Test suite for Network.input_process creation."""

    def test_input_process_none_without_inputs(self):
        """Test that input_process is None when no inputs specified."""
        # Skip this test as it requires Lava mappings to be initialized
        pytest.skip("Requires Lava mappings - tested in test_network.py")


class TestNetworkWeightExtraction:
    """Test suite for weight extraction from synapse definitions."""

    def test_extract_weight_from_synapse_with_weight_attribute(self):
        """Test that weights are correctly extracted from synapse attributes."""
        from neuroml2loihi.networks.network import Network

        # Create a simple synapse definition
        synapse_def = {"type": "expTwoSynapse", "attributes": {"weight": "0.75"}}

        # Create a dummy network to access the method
        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            # Test the weight extraction method directly
            weight = network._extract_weight_from_synapse(synapse_def)
            assert weight == 0.75
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_extract_weight_with_unit_string(self):
        """Test that weights with units are parsed correctly."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {"type": "expTwoSynapse", "attributes": {"weight": "0.5nS"}}

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def)
            assert weight == 0.5
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_extract_weight_defaults_to_one(self):
        """Test that weight defaults to 1.0 if not found."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {
            "type": "expTwoSynapse",
            "attributes": {},  # No weight attribute
        }

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def)
            assert weight == 1.0
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_extract_weight_with_numeric_value(self):
        """Test that numeric weight values are handled correctly."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {"type": "expTwoSynapse", "attributes": {"weight": 2.5}}

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def)
            assert weight == 2.5
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_per_connection_weight_overrides_synapse_weight(self):
        """Test that per-connection weight (connectionWD) overrides synapse weight."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {"type": "expTwoSynapse", "attributes": {"weight": "1.0"}}
        edge_data = {"weight": "0.3"}

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def, edge_data)
            assert weight == 0.3
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_per_connection_weight_string_with_units(self):
        """Test that per-connection weight strings with units are parsed correctly."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {"type": "expTwoSynapse", "attributes": {}}
        edge_data = {"weight": "0.8nS"}

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def, edge_data)
            assert weight == 0.8
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")

    def test_synapse_weight_used_when_no_edge_weight(self):
        """Test that synapse-level weight is used when edge has no weight."""
        from neuroml2loihi.networks.network import Network

        synapse_def = {"type": "expTwoSynapse", "attributes": {"weight": "0.6"}}
        edge_data = {}  # No per-connection weight

        graph = nx.DiGraph()
        graph.graph["components"] = {}
        config = Configuration()

        try:
            network = Network(graph, config)
            weight = network._extract_weight_from_synapse(synapse_def, edge_data)
            assert weight == 0.6
        except ImportError:
            pytest.skip("Lava not installed - cannot instantiate Network")


class TestMappingFunctionsWithoutLava:
    """Test suite for mapping functions when Lava is not available."""

    def test_get_process_for_tag_raises_runtime_error_without_lava(self):
        """Test that get_process_for_tag raises RuntimeError when Lava not installed."""
        from neuroml2loihi.mappings import get_process_for_tag

        # Should raise RuntimeError (not ImportError) when Lava is not installed
        with pytest.raises(RuntimeError) as exc_info:
            get_process_for_tag("iafCell")

        assert "Mapping not initialized" in str(exc_info.value)

    def test_neuroprocmapping_proxy_pop_without_lava(self):
        """Test that NEUROPROCMAPPING.pop raises ImportError without Lava."""
        from neuroml2loihi.mappings import NEUROPROCMAPPING

        # Should raise ImportError when trying to access mapping without Lava
        with pytest.raises((KeyError, ImportError)) as _:
            NEUROPROCMAPPING.pop("nonexistent_key", None)

    def test_list_available_tags_raises_runtime_error_without_lava(self):
        """Test that list_available_tags raises RuntimeError when Lava not installed."""
        from neuroml2loihi.mappings import list_available_tags

        # Should raise RuntimeError (converted from ImportError)
        with pytest.raises((RuntimeError, ImportError)):
            list_available_tags()

    def test_register_mapping_raises_runtime_error_without_lava(self):
        """Test that register_mapping raises RuntimeError when Lava not installed."""
        from neuroml2loihi.mappings import register_mapping

        # Should raise RuntimeError (converted from ImportError)
        with pytest.raises((RuntimeError, ImportError)):
            register_mapping("test_tag", "TestProcess")

    def test_get_mapping_raises_import_error_without_lava(self):
        """Test that get_mapping raises ImportError when Lava not installed."""
        from neuroml2loihi.mappings import get_mapping

        # Should raise ImportError when Lava is not available
        with pytest.raises(ImportError) as exc_info:
            get_mapping()

        assert "Lava is required" in str(exc_info.value)

    def test_is_hardware_capable_returns_false_without_lava(self):
        """Test that is_hardware_capable returns False when Lava not installed."""
        from neuroml2loihi.mappings import is_hardware_capable

        # Should return False when Lava hardware packages are not available
        result = is_hardware_capable()
        assert isinstance(result, bool)
        assert result is False

    def test_neuroprocmapping_proxy_methods_raise_errors_without_lava(self):
        """Test that various NEUROPROCMAPPING proxy methods raise errors
        without Lava."""
        from neuroml2loihi.mappings import NEUROPROCMAPPING

        # Test __getitem__
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING["iafCell"]

        # Test __setitem__
        with pytest.raises(ImportError):
            NEUROPROCMAPPING["test"] = "value"

        # Test __delitem__
        with pytest.raises(ImportError):
            del NEUROPROCMAPPING["test"]

        # Test __contains__
        with pytest.raises(ImportError):
            _ = "iafCell" in NEUROPROCMAPPING

        # Test __iter__
        with pytest.raises(ImportError):
            _ = iter(NEUROPROCMAPPING)

        # Test __len__
        with pytest.raises(ImportError):
            _ = len(NEUROPROCMAPPING)

        # Test keys()
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING.keys()

        # Test values()
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING.values()

        # Test items()
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING.items()

        # Test get()
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING.get("iafCell")

        # Test update()
        with pytest.raises(ImportError):
            NEUROPROCMAPPING.update({"test": "value"})

        # Test copy()
        with pytest.raises(ImportError):
            _ = NEUROPROCMAPPING.copy()


class TestMappingParamsSupport:
    """Tests for per-mapping params stored in NEUROPROCMAPPING (no Lava required)."""

    def test_get_params_for_tag_raises_runtime_error_without_lava(self):
        """get_params_for_tag raises RuntimeError when Lava not installed."""
        from neuroml2loihi.mappings import get_params_for_tag

        with pytest.raises(RuntimeError) as exc_info:
            get_params_for_tag("iafCell")

        assert "Mapping not initialized" in str(exc_info.value)

    def test_get_params_for_tag_exported_in_all(self):
        """get_params_for_tag is exported in __all__."""
        import neuroml2loihi.mappings as m

        assert "get_params_for_tag" in m.__all__

    def test_get_process_for_tag_dict_entry_returns_class(self):
        """get_process_for_tag extracts the class from a dict-format entry."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping = {"iafCell": {"process": FakeProcess, "params": {"x": 1}}}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            result = m.get_process_for_tag("iafCell")

        assert result is FakeProcess

    def test_get_params_for_tag_dict_entry_returns_params(self):
        """get_params_for_tag returns the params dict from a dict-format entry."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping = {"iafCell": {"process": FakeProcess, "params": {"x": 1}}}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            result = m.get_params_for_tag("iafCell")

        assert result == {"x": 1}

    def test_get_params_for_tag_class_entry_returns_empty_dict(self):
        """get_params_for_tag returns {} for a plain-class entry."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping = {"iafCell": FakeProcess}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            result = m.get_params_for_tag("iafCell")

        assert result == {}

    def test_get_params_for_tag_missing_tag_raises_key_error(self):
        """get_params_for_tag raises KeyError for an unknown tag."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        fake_mapping = {}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            with pytest.raises(KeyError) as exc_info:
                m.get_params_for_tag("unknown_tag")

        assert "unknown_tag" in str(exc_info.value)

    def test_get_process_for_tag_dict_entry_no_params_still_works(self):
        """get_process_for_tag handles dict entry that has no 'params' key."""
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping = {"iafCell": {"process": FakeProcess}}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            process = m.get_process_for_tag("iafCell")
            params = m.get_params_for_tag("iafCell")

        assert process is FakeProcess
        assert params == {}

    def test_register_mapping_with_params_stores_dict_format(self):
        """register_mapping with params stores a dict-format entry."""
        from typing import Any
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping: dict[str, Any] = {}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            m.register_mapping("myTag", FakeProcess, params={"threshold": 0.45})

        assert fake_mapping["myTag"] == {
            "process": FakeProcess,
            "params": {"threshold": 0.45},
        }

    def test_register_mapping_without_params_stores_plain_class(self):
        """register_mapping without params stores the process directly."""
        from typing import Any
        from unittest.mock import patch

        import neuroml2loihi.mappings as m

        class FakeProcess:
            pass

        fake_mapping: dict[str, Any] = {}
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
        ):
            m.register_mapping("myTag", FakeProcess)

        assert fake_mapping["myTag"] is FakeProcess

    def test_register_mapping_invalid_params_raises_type_error(self):
        """register_mapping raises TypeError when params is not a dict."""
        import neuroml2loihi.mappings as m

        with pytest.raises(TypeError) as exc_info:
            m.register_mapping("myTag", object, params="not_a_dict")

        assert "params must be a dict" in str(exc_info.value)

    def test_register_mapping_invalid_params_list_raises_type_error(self):
        """register_mapping raises TypeError when params is a list."""
        import neuroml2loihi.mappings as m

        with pytest.raises(TypeError) as exc_info:
            m.register_mapping("myTag", object, params=[1, 2, 3])

        assert "params must be a dict" in str(exc_info.value)

    def test_register_mapping_params_validated_before_lava_check(self):
        """TypeError from invalid params is raised before Lava is checked."""
        import neuroml2loihi.mappings as m

        # Even without Lava installed, invalid params should raise TypeError
        # (not RuntimeError/ImportError about missing Lava)
        with pytest.raises(TypeError):
            m.register_mapping("myTag", object, params=42)


class TestSynapseMappingDrivenProcessCreation:
    """Test that synapse process is selected from mapping, not hardcoded Dense."""

    def _make_graph_with_synapse(self, synapse_type: str = "customSynapse"):
        """Build a two-node graph with one synaptic connection."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
            "test_syn": {"type": synapse_type, "attributes": {"weight": "0.5"}},
        }
        graph.add_node("n[0]", component="test_cell")
        graph.add_node("n[1]", component="test_cell")
        graph.add_edge("n[0]", "n[1]", synapse="test_syn")
        return graph

    def test_mapped_synapse_process_used_not_hardcoded_dense(self):
        """Mapped synapse process class is instantiated; hardcoded Dense is not used."""
        import sys
        from unittest.mock import MagicMock, patch

        import neuroml2loihi.mappings as m
        from neuroml2loihi.networks.network import Network

        synapse_instances: list = []
        dense_instances: list = []

        class FakeNeuron:
            s_out = MagicMock()
            a_in = MagicMock()

            def __init__(self, shape, **kwargs):
                pass

        class FakeSynapse:
            s_in = MagicMock()
            a_out = MagicMock()

            def __init__(self, weights):
                synapse_instances.append(self)

        class FakeDense:
            s_in = MagicMock()
            a_out = MagicMock()

            def __init__(self, weights):
                dense_instances.append(self)

        fake_mapping = {
            "iafCell": FakeNeuron,
            "customSynapse": FakeSynapse,
        }
        mock_dense_module = MagicMock()
        mock_dense_module.Dense = FakeDense

        graph = self._make_graph_with_synapse("customSynapse")
        config = Configuration()

        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
            patch.dict(sys.modules, {"lava.proc.dense.process": mock_dense_module}),
        ):
            network = Network(graph, config)

        # FakeSynapse was instantiated for the recurrent connection
        assert len(synapse_instances) == 1
        assert isinstance(network.recurrent_dense, FakeSynapse)
        # FakeDense was NOT called for the recurrent connection
        assert len(dense_instances) == 0

    def test_synapse_process_class_stored_on_instance(self):
        """_synapse_process_class is set from the mapping during assembly."""
        import sys
        from unittest.mock import MagicMock, patch

        import neuroml2loihi.mappings as m
        from neuroml2loihi.networks.network import Network

        class FakeNeuron:
            s_out = MagicMock()
            a_in = MagicMock()

            def __init__(self, shape, **kwargs):
                pass

        class FakeSynapse:
            s_in = MagicMock()
            a_out = MagicMock()

            def __init__(self, weights):
                pass

        fake_mapping = {
            "iafCell": FakeNeuron,
            "customSynapse": FakeSynapse,
        }
        mock_dense_module = MagicMock()

        graph = self._make_graph_with_synapse("customSynapse")
        config = Configuration()

        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
            patch.dict(sys.modules, {"lava.proc.dense.process": mock_dense_module}),
        ):
            network = Network(graph, config)

        assert network._synapse_process_class is FakeSynapse

    def test_incompatible_synapse_process_raises_compile_error(self):
        """A mapped synapse process lacking s_in/a_out ports raises CompileError."""
        import sys
        from unittest.mock import MagicMock, patch

        import neuroml2loihi.mappings as m
        from neuroml2loihi.networks.network import Network

        class FakeNeuron:
            s_out = MagicMock()
            a_in = MagicMock()

            def __init__(self, shape, **kwargs):
                pass

        class IncompatibleSynapse:
            """Synapse-like class that lacks s_in and a_out."""

            def __init__(self, weights):
                pass

        fake_mapping = {
            "iafCell": FakeNeuron,
            "customSynapse": IncompatibleSynapse,
        }
        mock_dense_module = MagicMock()

        graph = self._make_graph_with_synapse("customSynapse")
        config = Configuration()

        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
            patch.dict(sys.modules, {"lava.proc.dense.process": mock_dense_module}),
        ):
            with pytest.raises(CompileError) as exc_info:
                Network(graph, config)

        assert "incompatible" in str(exc_info.value)
        assert "s_in" in str(exc_info.value)
        assert "a_out" in str(exc_info.value)


class TestWeightScaleFactorValidationNoLava:
    """Test scale factor validation - runs without Lava by mocking imports."""

    def _make_mocked_network(self, config, has_connection: bool = True, **scale_kwargs):
        """Create a Network using mocked Lava and mapping internals."""
        import sys
        from unittest.mock import MagicMock, patch

        import neuroml2loihi.mappings as m
        from neuroml2loihi.networks.network import Network

        class FakeNeuron:
            s_out = MagicMock()
            a_in = MagicMock()

            def __init__(self, shape, **kwargs):
                pass

        class FakeSynapse:
            s_in = MagicMock()
            a_out = MagicMock()
            weights = MagicMock()

            def __init__(self, weights):
                self.weights = MagicMock()
                self.weights.init = weights

        class FakeDense:
            s_in = MagicMock()
            a_out = MagicMock()
            weights = MagicMock()

            def __init__(self, weights):
                self.weights = MagicMock()
                self.weights.init = weights

        fake_mapping = {"iafCell": FakeNeuron, "expTwoSynapse": FakeSynapse}
        mock_dense_module = MagicMock()
        mock_dense_module.Dense = FakeDense

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("n[0]", component="test_cell")
        if has_connection:
            graph.graph["components"]["test_syn"] = {
                "type": "expTwoSynapse",
                "attributes": {"weight": "1.0"},
            }
            graph.add_node("n[1]", component="test_cell")
            graph.add_edge("n[0]", "n[1]", synapse="test_syn")

        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
            patch.dict(sys.modules, {"lava.proc.dense.process": mock_dense_module}),
        ):
            return Network(graph, config, **scale_kwargs)

    def _expect_compile_error(self, message_fragments: list[str], **scale_kwargs):
        """Assert that building a Network raises CompileError with given messages."""
        import sys
        from unittest.mock import MagicMock, patch

        import neuroml2loihi.mappings as m
        from neuroml2loihi.networks.network import Network

        class FakeNeuron:
            s_out = MagicMock()
            a_in = MagicMock()

            def __init__(self, shape, **kwargs):
                pass

        fake_mapping = {"iafCell": FakeNeuron}
        mock_dense_module = MagicMock()

        graph = nx.DiGraph()
        graph.graph["components"] = {
            "test_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("n[0]", component="test_cell")

        config = Configuration()
        with (
            patch.object(m, "_NEUROPROCMAPPING", fake_mapping),
            patch.object(m, "_ensure_mapping_initialized", lambda: None),
            patch.dict(sys.modules, {"lava.proc.dense.process": mock_dense_module}),
        ):
            with pytest.raises(CompileError) as exc_info:
                Network(graph, config, **scale_kwargs)

        error_msg = str(exc_info.value)
        for fragment in message_fragments:
            assert fragment in error_msg

    def test_default_scale_factors_no_scaling(self):
        """With no scale factors set, weights are unchanged (factor defaults to 1.0)."""
        config = Configuration()
        network = self._make_mocked_network(config, has_connection=True)
        # Recurrent weights should remain at their original values
        assert network.recurrent_dense is not None
        rec_weights = network.recurrent_dense.weights.init
        # Weight was 1.0; divided by 1.0 → still 1.0
        import numpy as np
        assert float(np.max(np.abs(rec_weights))) == pytest.approx(1.0)

    def test_invalid_recurrent_scale_non_numeric(self):
        """Non-numeric recurrent_weight_scale_factor raises CompileError."""
        self._expect_compile_error(
            ["recurrent_weight_scale_factor", "numeric"],
            recurrent_weight_scale_factor="bad_value",
        )

    def test_recurrent_scale_zero_allowed_zeros_weights(self):
        """recurrent_weight_scale_factor=0 is allowed and zeros recurrent weights.

        Used by the active-scaling experiments (issue #236) to disable
        connectome propagation — synapse topology is preserved but every
        recurrent weight becomes 0, so only input-driven neurons can spike.
        """
        import numpy as np

        config = Configuration()
        network = self._make_mocked_network(
            config, has_connection=True, recurrent_weight_scale_factor=0
        )
        assert network.recurrent_dense is not None
        rec_weights = network.recurrent_dense.weights.init
        # Original weight 1.0 * 0 = 0 across the whole recurrent matrix.
        assert float(np.max(np.abs(rec_weights))) == pytest.approx(0.0)

    def test_invalid_recurrent_scale_negative(self):
        """Negative recurrent_weight_scale_factor raises CompileError."""
        self._expect_compile_error(
            ["recurrent_weight_scale_factor", ">= 0"],
            recurrent_weight_scale_factor=-2.0,
        )

    def test_invalid_input_scale_non_numeric(self):
        """Non-numeric input_weight_scale_factor raises CompileError."""
        self._expect_compile_error(
            ["input_weight_scale_factor", "numeric"],
            input_weight_scale_factor=[1, 2],
        )

    def test_invalid_input_scale_zero(self):
        """Zero input_weight_scale_factor raises CompileError."""
        self._expect_compile_error(
            ["input_weight_scale_factor", "> 0"],
            input_weight_scale_factor=0,
        )

    def test_recurrent_scale_factor_multiplies_weights(self):
        """recurrent_weight_scale_factor=4.0 multiplies recurrent weights by 4."""
        import numpy as np

        config = Configuration()
        network = self._make_mocked_network(
            config, has_connection=True, recurrent_weight_scale_factor=4.0
        )
        assert network.recurrent_dense is not None
        rec_weights = network.recurrent_dense.weights.init
        # Original weight 1.0 * 4.0 = 4.0
        assert float(np.max(np.abs(rec_weights))) == pytest.approx(4.0)
