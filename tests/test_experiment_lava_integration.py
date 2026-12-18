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

# These suites use attribute-less components, which only the static
# (v1) mappings accept; derived assembly is covered elsewhere.
pytestmark = pytest.mark.usefixtures("legacy_mappings")


class TestExperimentParseTime:
    """Tests for Experiment._parse_time() method."""

    @pytest.fixture(autouse=True)
    def _setup(self, legacy_mappings):
        """Set up test fixtures (after the legacy mappings are registered)."""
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
        # One row per input, in input order (no longer keyed by target)
        assert len(result) == 1
        spike_times = result[0]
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


def _spike_output_file(*names):
    """A spike OutputFileSpec recording ``names`` (in that column order)."""
    from neuroml2loihi.ir.config import OutputFileSpec

    return OutputFileSpec(
        id="spikes",
        file_name="t.spikes",
        columns=[{"id": n, "quantity": f"{n}/v"} for n in names],
    )


def _recording_experiment(backend_cls, num_neurons, spike_columns, simulation_time=0.1):
    """Experiment over ``num_neurons`` attribute-less cells recording ``spike_columns``."""
    graph = nx.DiGraph()
    graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
    for i in range(num_neurons):
        graph.add_node(f"neuron_{i}", component="lif_cell")
    output_files = [_spike_output_file(*spike_columns)] if spike_columns is not None else []
    config = Configuration(
        simulation_time=simulation_time, timestep=0.001, output_files=output_files
    )
    network = Network(graph=graph, config=config)
    return Experiment(network=network, backend=backend_cls(config), config=config)


def _requires_lava_loihi():
    pytest.importorskip(
        "lava.utils.loihi2_state_probes",
        reason="StateProbe needs lava-loihi",
    )


class TestExperimentSetupRecording:
    """Tests for the batched spike recorder setup."""

    def test_simulator_builds_one_batched_recorder(self):
        """All recorded neurons share one Monitor; columns follow OutputFile order."""
        from lava.proc.monitor.process import Monitor

        from neuroml2loihi.experiments.experiment import SpikeColumn

        experiment = _recording_experiment(
            SimulatorBackend, 4, ["neuron_3", "neuron_1", "neuron_3"]
        )
        idx = experiment.network._node_to_idx

        spike_recorders, voltage_monitor = experiment._setup_recording()

        assert [i for i, _ in spike_recorders] == [idx["neuron_3"], idx["neuron_1"]]
        columns = [c for _, c in spike_recorders]
        assert all(isinstance(c, SpikeColumn) for c in columns)
        assert [(c.column, c.width) for c in columns] == [(0, 2), (1, 2)]
        assert columns[0].recorder is columns[1].recorder
        assert isinstance(columns[0].recorder, Monitor)
        assert isinstance(voltage_monitor, Monitor)

    def test_selector_routes_each_neuron_to_its_column(self):
        """The Sparse selector is k x N with row j <- neuron indices[j]."""
        from lava.proc.sparse.process import Sparse

        experiment = _recording_experiment(SimulatorBackend, 4, ["neuron_2", "neuron_0"])
        idx = experiment.network._node_to_idx

        experiment._setup_recording()

        synapses = [
            port.process
            for port in experiment.network.neuron_process.s_out.out_connections
            if isinstance(port.process, Sparse)
        ]
        assert len(synapses) == 1
        selector = synapses[0].weights.init.toarray()
        expected = np.zeros((2, 4))
        expected[0, idx["neuron_2"]] = 1
        expected[1, idx["neuron_0"]] = 1
        np.testing.assert_array_equal(selector, expected)

    def test_no_spike_output_file_creates_no_recorders(self):
        experiment = _recording_experiment(SimulatorBackend, 2, None)
        spike_recorders, _ = experiment._setup_recording()
        assert spike_recorders == []

    def test_unresolved_columns_create_no_recorders(self):
        experiment = _recording_experiment(SimulatorBackend, 2, ["missing"])
        spike_recorders, _ = experiment._setup_recording()
        assert spike_recorders == []

    def test_hardware_builds_one_shared_state_probe(self):
        """Hardware: one StateProbe shared by every entry, passed to callbacks once."""
        _requires_lava_loihi()
        from lava.utils.loihi2_state_probes import StateProbe

        from neuroml2loihi.experiments.experiment import spike_probe_objects

        experiment = _recording_experiment(HardwareBackend, 4, ["neuron_1", "neuron_3"])
        idx = experiment.network._node_to_idx

        spike_probes, voltage_probes = experiment._setup_recording()

        assert [i for i, _ in spike_probes] == [idx["neuron_1"], idx["neuron_3"]]
        probes = spike_probe_objects(spike_probes)
        assert len(probes) == 1
        assert isinstance(probes[0], StateProbe)
        assert isinstance(voltage_probes, list)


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
        """_extract_spike_data reads a time-major Monitor payload per column."""
        from neuroml2loihi.experiments.experiment import SpikeColumn

        experiment = _recording_experiment(SimulatorBackend, 2, None, simulation_time=0.005)

        spike_monitor = Mock(spec=["get_data"])
        # (num_steps, width): column 0 spikes at t=0, t=2; column 1 at t=1.
        raster = np.array([[1, 0], [0, 1], [1, 0], [0, 0], [0, 0]])
        spike_monitor.get_data.return_value = {"Receiver": {"payload": raster}}
        entries = [(1, SpikeColumn(spike_monitor, 0, 2)), (0, SpikeColumn(spike_monitor, 1, 2))]

        result = experiment._extract_spike_data(entries)

        pairs = sorted(zip(result["neuron_ids"], result["timestamps"], strict=True))
        assert pairs == [(0, pytest.approx(0.001)), (1, 0.0), (1, pytest.approx(0.002))]

    def test_extract_spike_data_from_hardware_probes(self):
        """_extract_spike_data reads a compartment-major StateProbe payload per column."""
        from neuroml2loihi.experiments.experiment import SpikeColumn

        experiment = _recording_experiment(SimulatorBackend, 2, None, simulation_time=0.005)

        probe = Mock(spec=["time_series"])
        # Column 0's 5 steps, then column 1's.
        probe.time_series = np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 0])
        entries = [(0, SpikeColumn(probe, 0, 2)), (1, SpikeColumn(probe, 1, 2))]

        result = experiment._extract_spike_data(entries)

        assert result["neuron_ids"] == [0, 0, 1, 1]
        assert result["timestamps"] == pytest.approx([0.0, 0.002, 0.001, 0.003])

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
        """Hardware recording setup returns (idx, SpikeColumn) entries."""
        _requires_lava_loihi()
        experiment = _recording_experiment(HardwareBackend, 1, ["neuron_0"], 0.01)

        spike_probes, voltage_probes = experiment._setup_recording()
        assert isinstance(spike_probes, list)
        assert len(spike_probes) == 1  # One neuron
