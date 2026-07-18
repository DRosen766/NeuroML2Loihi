"""Tests for Experiment class Lava integration methods."""

import networkx as nx
import numpy as np
import pytest

# Skip all tests in this module if Lava is not installed
pytest.importorskip(
    "lava.proc.lif.process",
    reason="Lava is required for Experiment Lava integration tests",
)

from unittest.mock import Mock

from neuroml2loihi.backends import HardwareBackend, SimulatorBackend
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.ir import Configuration
from neuroml2loihi.networks import Network


class TestExperimentParseTime:
    """Tests for Experiment._parse_time() method."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create minimal network for experiment
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        self.experiment = Experiment(network=network, backend=backend, config=config)

    def test_parse_time_milliseconds(self):
        """Test parsing time in milliseconds."""
        result = self.experiment._parse_time("50ms")
        assert result == pytest.approx(0.05)

    def test_parse_time_seconds(self):
        """Test parsing time in seconds."""
        result = self.experiment._parse_time("2s")
        assert result == pytest.approx(2.0)

    def test_parse_time_microseconds(self):
        """Test parsing time in microseconds."""
        result = self.experiment._parse_time("100us")
        assert result == pytest.approx(0.0001)

    def test_parse_time_nanoseconds(self):
        """Test parsing time in nanoseconds."""
        result = self.experiment._parse_time("500ns")
        assert result == pytest.approx(0.0000005)

    def test_parse_time_with_spaces(self):
        """Test parsing time string with spaces."""
        result = self.experiment._parse_time("  50 ms  ")
        assert result == pytest.approx(0.05)

    def test_parse_time_float_value(self):
        """Test parsing time with decimal values."""
        result = self.experiment._parse_time("2.5ms")
        assert result == pytest.approx(0.0025)

    def test_parse_time_integer_input(self):
        """Test parsing integer input (already in seconds)."""
        result = self.experiment._parse_time(5)
        assert result == pytest.approx(5.0)

    def test_parse_time_float_input(self):
        """Test parsing float input (already in seconds)."""
        result = self.experiment._parse_time(3.14)
        assert result == pytest.approx(3.14)

    def test_parse_time_no_unit_defaults_to_seconds(self):
        """Test parsing time without unit defaults to seconds."""
        result = self.experiment._parse_time("10")
        assert result == pytest.approx(10.0)

    def test_parse_time_invalid_string_returns_zero(self):
        """Test parsing invalid time string returns 0.0."""
        result = self.experiment._parse_time("invalid")
        assert result == 0.0

    def test_parse_time_unknown_unit_uses_value_as_seconds(self):
        """Test parsing time with unknown unit treats value as seconds."""
        result = self.experiment._parse_time("5xyz")
        assert result == pytest.approx(5.0)


class TestExperimentCreateInputProcesses:
    """Tests for Experiment._create_input_processes() method."""

    def test_create_input_processes_no_inputs_in_graph(self):
        """Test _create_input_processes returns None when no inputs in graph."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_empty_input_list(self):
        """Test _create_input_processes returns None when inputList is empty."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.graph["inputs"] = []
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_pulse_generator(self):
        """Test _create_input_processes with PulseGenerator input."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
            "pulse_gen": {
                "type": "pulseGenerator",
                "attributes": {"delay": "10ms", "duration": "5ms"},
            },
        }
        graph.graph["inputs"] = [{"target": "neuron_0", "component": "pulse_gen"}]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.02, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()

        assert result is not None
        assert "neuron_0" in result
        spike_times = result["neuron_0"]
        # Delay is 10ms = 10 steps, duration is 5ms = 5 steps
        assert len(spike_times) == 5
        assert spike_times[0] == 10
        assert spike_times[-1] == 14

    def test_create_input_processes_missing_target(self):
        """Test _create_input_processes handles missing target gracefully."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
            "pulse_gen": {"type": "pulseGenerator", "attributes": {}},
        }
        graph.graph["inputs"] = [
            {"component": "pulse_gen"}  # Missing target
        ]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_missing_component(self):
        """Test _create_input_processes handles missing component gracefully."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.graph["inputs"] = [
            {"target": "neuron_0"}  # Missing component
        ]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_unknown_component(self):
        """Test _create_input_processes handles unknown component."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.graph["inputs"] = [
            {"target": "neuron_0", "component": "unknown_component"}
        ]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_unsupported_type(self):
        """Test _create_input_processes handles unsupported input type."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
            "unknown_input": {"type": "unknownInputType", "attributes": {}},
        }
        graph.graph["inputs"] = [{"target": "neuron_0", "component": "unknown_input"}]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        assert result is None

    def test_create_input_processes_default_delay_duration(self):
        """Test _create_input_processes with default delay/duration."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
            "pulse_gen": {
                "type": "pulseGenerator",
                "attributes": {},  # No delay or duration specified
            },
        }
        graph.graph["inputs"] = [{"target": "neuron_0", "component": "pulse_gen"}]
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        result = experiment._create_input_processes()
        # Default delay and duration are 0, so no spikes should be generated
        # The method returns None when no spike data is created
        assert result is None


class TestExperimentSetupRecording:
    """Tests for Experiment._setup_recording() method."""

    def test_setup_recording_simulator_creates_monitors(self):
        """Test _setup_recording creates monitors for simulator backend."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_recorder, voltage_recorder = experiment._setup_recording()

        # Verify monitors were created
        assert spike_recorder is not None
        assert voltage_recorder is not None

    def test_setup_recording_hardware_creates_receivers(self):
        """Test _setup_recording creates probe lists for hardware backend."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_probes, voltage_probes = experiment._setup_recording()

        # Verify probe lists were created
        assert spike_probes is not None
        assert voltage_probes is not None
        # Hardware backend should create one probe per neuron
        assert isinstance(spike_probes, list)
        assert len(spike_probes) == 2  # 2 neurons
        # Each probe should be a tuple (neuron_idx, StateProbe)
        assert isinstance(spike_probes[0], tuple)
        assert len(spike_probes[0]) == 2

    def test_setup_simulator_recording_creates_monitors(self):
        """Test _setup_simulator_recording creates Monitor processes."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_monitor, voltage_monitor = experiment._setup_simulator_recording()

        # Verify monitors were created
        assert spike_monitor is not None
        assert voltage_monitor is not None
        # Check they are Monitor instances
        from lava.proc.monitor.process import Monitor

        assert isinstance(spike_monitor, Monitor)
        assert isinstance(voltage_monitor, Monitor)

    def test_setup_hardware_recording_creates_probes(self):
        """Test _setup_hardware_recording creates StateProbe list with Dense connections."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_probes, voltage_probes = experiment._setup_hardware_recording()

        # Verify probe lists were created
        assert spike_probes is not None
        assert voltage_probes is not None
        # Check that spike_probes is a list of tuples
        assert isinstance(spike_probes, list)
        assert len(spike_probes) == 2  # One probe per neuron
        # Each element should be (neuron_idx, StateProbe)
        from lava.magma.core.model.spike_probe import StateProbe

        for neuron_idx, probe in spike_probes:
            assert isinstance(neuron_idx, int)
            assert isinstance(probe, StateProbe)
        # Voltage probes should be empty list for hardware
        assert isinstance(voltage_probes, list)
        assert len(voltage_probes) == 0

    def test_setup_hardware_recording_with_specific_neurons(self):
        """Test _setup_hardware_recording only records specified neurons."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        # Add 4 neurons
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")
        graph.add_node("neuron_2", component="lif_cell")
        graph.add_node("neuron_3", component="lif_cell")

        # Only record from neuron_1 and neuron_3
        config = Configuration(
            simulation_time=0.1, timestep=0.001, output_neurons=["neuron_1", "neuron_3"]
        )
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_probes, voltage_probes = experiment._setup_hardware_recording()

        # Verify only 2 probes were created (not 4)
        assert len(spike_probes) == 2

        # Verify the probes are for the correct neurons
        actual_recorded_indices = [neuron_idx for neuron_idx, _ in spike_probes]
        expected_indices = [
            network._node_to_idx["neuron_1"],
            network._node_to_idx["neuron_3"],
        ]
        assert set(actual_recorded_indices) == set(expected_indices)

    def test_setup_hardware_recording_with_empty_output_neurons(self):
        """Test _setup_hardware_recording records all neurons when output_neurons is empty."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        # Empty output_neurons list - should record all
        config = Configuration(simulation_time=0.1, timestep=0.001, output_neurons=[])
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        spike_probes, voltage_probes = experiment._setup_hardware_recording()

        # Should record from all 2 neurons
        assert len(spike_probes) == 2


class TestExperimentCollectResults:
    """Tests for Experiment._collect_results() method."""

    def test_collect_results_structure(self):
        """Test _collect_results returns proper structure."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")
        graph.add_edge("neuron_0", "neuron_1")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create mock monitors
        spike_monitor = Mock()
        voltage_monitor = Mock()

        # Mock get_data to return empty arrays
        spike_monitor.get_data.return_value = {}
        voltage_monitor.get_data.return_value = {}

        results = experiment._collect_results(spike_monitor, voltage_monitor)

        # Verify structure
        assert "metadata" in results
        assert "spikes" in results
        assert "states" in results

        # Verify metadata
        assert "timestamp" in results["metadata"]
        assert results["metadata"]["backend"] == "SimulatorBackend"
        assert "config" in results["metadata"]
        assert "network_info" in results["metadata"]
        assert results["metadata"]["network_info"]["num_nodes"] == 2
        assert results["metadata"]["network_info"]["num_edges"] == 1

        # Verify spikes structure
        assert "neuron_ids" in results["spikes"]
        assert "timestamps" in results["spikes"]

        # Verify states structure
        assert "voltage" in results["states"]
        assert "current" in results["states"]

    def test_extract_spike_data_from_monitor(self):
        """Test _extract_spike_data handles Monitor data format."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create mock monitor with spike data
        spike_monitor = Mock()
        spike_array = np.array([[1, 0, 1, 0, 0]])  # 1 neuron, spikes at t=0 and t=2
        spike_monitor.get_data.return_value = {"s_out": spike_array}

        result = experiment._extract_spike_data(spike_monitor)

        assert "neuron_ids" in result
        assert "timestamps" in result
        assert len(result["neuron_ids"]) == 2
        assert result["neuron_ids"] == [0, 0]
        assert result["timestamps"][0] == pytest.approx(0.0)
        assert result["timestamps"][1] == pytest.approx(0.002)

    def test_extract_spike_data_from_hardware_probes(self):
        """Test _extract_spike_data handles hardware probe list format."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create mock probe list (hardware format)
        probe_0 = Mock()
        probe_0.get_data.return_value = np.array([1, 0, 1, 0, 0])  # spikes at t=0, t=2

        probe_1 = Mock()
        probe_1.get_data.return_value = np.array([0, 1, 0, 1, 0])  # spikes at t=1, t=3

        spike_probes = [(0, probe_0), (1, probe_1)]

        result = experiment._extract_spike_data(spike_probes)

        assert "neuron_ids" in result
        assert "timestamps" in result
        assert len(result["neuron_ids"]) == 4  # 2 spikes per neuron
        # Check neuron 0 spikes
        assert 0 in result["neuron_ids"]
        # Check neuron 1 spikes
        assert 1 in result["neuron_ids"]

    def test_extract_voltage_data_from_monitor(self):
        """Test _extract_voltage_data handles Monitor data format."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create mock monitor with voltage data
        voltage_monitor = Mock()
        voltage_array = np.array([[0.0, 1.0, 2.0, 3.0]])  # 1 neuron, 4 timesteps
        voltage_monitor.get_data.return_value = {"v": voltage_array}

        result = experiment._extract_voltage_data(voltage_monitor)

        assert "voltage" in result
        assert "current" in result
        assert len(result["voltage"]) == 1
        assert result["voltage"][0] == pytest.approx([0.0, 1.0, 2.0, 3.0])

    def test_extract_voltage_data_from_hardware_probe_divides_by_64(self):
        """Hardware voltage probe data must be divided by 2**6 before storage."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=0.004, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Simulate raw hardware probe: 2 neurons × 4 timesteps, scaled by 2**6.
        # Use non-multiples of 64 so that an incorrect (or missing) division
        # would produce clearly wrong values and be caught by the assertion.
        # time_series is accessed directly (not via get_data) in the hardware path.
        raw_values = np.array([[65.0, 130.0, 195.0, 260.0],
                                [33.0,  67.0,  97.0, 130.0]])  # shape (2, 4)
        probe = Mock()
        probe.time_series = raw_values

        result = experiment._extract_voltage_data([probe])

        assert "voltage" in result
        voltage = np.asarray(result["voltage"])
        # After division by 2**6 the values should be exactly raw / 64.
        expected = raw_values / 64.0
        assert voltage == pytest.approx(expected)

    def test_collect_results_handles_monitor_errors(self):
        """Test _collect_results handles monitor errors gracefully."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create mock monitors that raise errors
        spike_monitor = Mock()
        voltage_monitor = Mock()

        spike_monitor.get_data.side_effect = Exception("Spike monitor error")
        voltage_monitor.get_data.side_effect = Exception("Voltage monitor error")

        results = experiment._collect_results(spike_monitor, voltage_monitor)

        # Verify it still returns valid structure with empty data
        assert results["spikes"]["neuron_ids"] == []
        assert results["spikes"]["timestamps"] == []
        assert results["states"]["voltage"] == []
        assert results["states"]["current"] == []


class TestExperimentConnectInputProcesses:
    """Tests for Experiment._connect_input_processes() method."""

    def test_connect_input_processes_with_valid_targets(self):
        """Test _connect_input_processes with valid input targets."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=0.02, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create input spike data
        input_spike_data = {"neuron_0": [5, 6, 7, 8, 9], "neuron_1": [10, 11, 12]}

        # This should not raise an error
        experiment._connect_input_processes(input_spike_data)

        # Verify _input_source was created
        assert experiment._input_source is not None

    def test_connect_input_processes_with_invalid_targets(self):
        """Test _connect_input_processes with invalid targets."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.02, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Create input spike data with invalid target
        input_spike_data = {"invalid_neuron": [5, 6, 7]}

        # This should not raise an error (just log warning)
        experiment._connect_input_processes(input_spike_data)


class TestExperimentExecuteLava:
    """Tests for Experiment._execute_lava() method."""

    def test_execute_lava_with_hardware_backend_creates_probes(self):
        """Test _execute_lava with hardware backend creates StateProbe list."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Test that setup_recording creates probe lists (not raising NotImplementedError)
        spike_probes, voltage_probes = experiment._setup_recording()
        assert spike_probes is not None
        assert isinstance(spike_probes, list)
        assert len(spike_probes) == 1  # One neuron
