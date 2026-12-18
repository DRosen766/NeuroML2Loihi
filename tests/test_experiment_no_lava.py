"""Tests for Experiment class methods without Lava installed.

These tests use mocking to test Experiment methods without requiring Lava installation.
They are isolated from other tests and won't interfere with Lava-dependent tests.
"""

import json
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pytest


# Helper to create mock objects only for this test file
def mock_lava_modules(monkeypatch):
    """Mock Lava modules for testing without installation."""
    mock_lava = MagicMock()
    monkeypatch.setitem(__import__("sys").modules, "lava", mock_lava)
    monkeypatch.setitem(__import__("sys").modules, "lava.magma", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.magma.core", MagicMock())
    monkeypatch.setitem(
        __import__("sys").modules, "lava.magma.core.run_configs", MagicMock()
    )
    monkeypatch.setitem(
        __import__("sys").modules, "lava.magma.core.run_conditions", MagicMock()
    )
    monkeypatch.setitem(__import__("sys").modules, "lava.proc", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.lif", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.lif.process", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.dense", MagicMock())
    monkeypatch.setitem(
        __import__("sys").modules, "lava.proc.dense.process", MagicMock()
    )
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.monitor", MagicMock())
    monkeypatch.setitem(
        __import__("sys").modules, "lava.proc.monitor.process", MagicMock()
    )
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.io", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.io.source", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.io.sink", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.io.adapter", MagicMock())
    monkeypatch.setitem(__import__("sys").modules, "lava.proc.spiker", MagicMock())
    monkeypatch.setitem(
        __import__("sys").modules, "lava.proc.spiker.process", MagicMock()
    )


@pytest.fixture(autouse=True)
def setup_mocks(monkeypatch):
    """Automatically mock Lava for all tests in this file."""
    mock_lava_modules(monkeypatch)
    # Force reimport of modules that depend on Lava
    import sys

    modules_to_reload = [
        "neuroml2loihi.backends.hardware",
        "neuroml2loihi.backends.simulator",
        "neuroml2loihi.backends",
        "neuroml2loihi.experiments.experiment",
        "neuroml2loihi.experiments",
    ]
    for mod in modules_to_reload:
        if mod in sys.modules:
            del sys.modules[mod]


class MockNetwork:
    """Mock network for testing."""

    def __init__(self, graph, config):
        self.graph = graph
        self.config = config
        self.input_process = None
        self.neuron_process = MagicMock()
        self.recurrent_dense = None
        self._node_list = list(graph.nodes())
        self._node_to_idx = {node: idx for idx, node in enumerate(self._node_list)}


class MockBackend:
    """Mock backend for testing."""

    def __init__(self, config):
        self.config = config
        self.backend_params = {}

    @property
    def backend(self):
        return MagicMock


def create_experiment(graph, config, power_metrics=None, memory_metrics=None):
    """Create experiment with mocked network and backend."""
    from neuroml2loihi.experiments.experiment import Experiment

    network = MockNetwork(graph=graph, config=config)
    backend = MockBackend(config)
    return Experiment(
        network=network,
        backend=backend,
        config=config,
        power_metrics=power_metrics,
        memory_metrics=memory_metrics,
    )


class TestExperimentParseTime:
    """Tests for _parse_time method."""

    def test_parse_time_milliseconds(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._parse_time("50ms") == pytest.approx(0.05)

    def test_parse_time_seconds(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._parse_time("2s") == pytest.approx(2.0)

    def test_parse_time_microseconds(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._parse_time("100us") == pytest.approx(0.0001)

    def test_parse_time_integer_input(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._parse_time(5) == pytest.approx(5.0)

    def test_parse_time_invalid_returns_zero(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._parse_time("invalid") == 0.0


class TestExperimentCreateInputProcesses:
    """Tests for _create_input_processes method."""

    def test_no_inputs_returns_none(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp._create_input_processes() is None

    def test_returns_network_input_rows(self):
        """Input rows are computed by the network; the experiment just uses them."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.02, timestep=0.001)
        exp = create_experiment(graph, config)
        exp.network.input_rows = [[10, 11, 12], [3]]

        assert exp._create_input_processes() == [[10, 11, 12], [3]]

    def test_two_inputs_on_one_target_stay_two_rows(self):
        """Regression: rows are per input, not per target (no collapsing)."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.02, timestep=0.001)
        exp = create_experiment(graph, config)
        rows = [[1, 2], [5]]

        raster = exp._build_spike_raster(rows, num_inputs=2, num_steps=20)

        assert raster.shape == (2, 20)
        assert raster[0].nonzero()[0].tolist() == [1, 2]
        assert raster[1].nonzero()[0].tolist() == [5]


class TestExperimentInit:
    """Tests for __init__ method."""

    def test_init_stores_attributes(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        assert exp.network is not None
        assert exp.backend is not None
        assert exp.config is config
        assert exp._results is None
        assert exp._input_source is None


class TestExperimentSaveArtifacts:
    """Tests for save_artifacts method."""

    def test_raises_error_without_results(self):
        from neuroml2loihi.exceptions import ArtifactError
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        with pytest.raises(ArtifactError, match="No results to save"):
            exp.save_artifacts()

    def test_creates_output_files(self, tmp_path):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        # Manually set results
        exp._results = {
            "metadata": {
                "timestamp": "2024-01-01T00:00:00",
                "backend": "Mock",
                "config": config.to_dict(),
                "network_info": {"num_nodes": 1, "num_edges": 0},
            },
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
        }

        output_dir = tmp_path / "test"
        exp.save_artifacts(output_dir=output_dir)

        assert (output_dir / "metadata.json").exists()
        assert (output_dir / "spikes.json").exists()
        assert (output_dir / "states.json").exists()
        assert (output_dir / "results.json").exists()

    def test_creates_timestamped_directory_if_none_provided(
        self, tmp_path, monkeypatch
    ):
        from neuroml2loihi.ir import Configuration

        # Change to tmp_path so the auto-created "runs" directory is there
        monkeypatch.chdir(tmp_path)

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        # Manually set results
        exp._results = {
            "metadata": {
                "timestamp": "2024-01-01T00:00:00",
                "backend": "Mock",
                "config": config.to_dict(),
                "network_info": {"num_nodes": 1, "num_edges": 0},
            },
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
        }

        exp.save_artifacts()

        # Check that runs directory was created
        assert (tmp_path / "runs").exists()


class TestExperimentCollectResults:
    """Tests for _collect_results method."""

    def test_collect_results_with_mock_monitors(self):
        import numpy as np

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        graph.add_node("n1", component="lif")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        exp = create_experiment(graph, config)

        # Create mock monitors
        spike_monitor = MagicMock()
        voltage_monitor = MagicMock()

        # Mock spike data - 2D array (neurons x timesteps)
        spike_monitor.get_data.return_value = {
            "s_out": np.array([[1, 0, 1], [0, 1, 0]])
        }

        # Mock voltage data
        voltage_monitor.get_data.return_value = {
            "v": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        }

        results = exp._collect_results(spike_monitor, voltage_monitor)

        assert "metadata" in results
        assert "spikes" in results
        assert "states" in results
        assert results["metadata"]["backend"] == "MockBackend"


class TestExperimentExtractSpikeData:
    """Tests for _extract_spike_data method."""

    def test_extract_spike_data_from_monitor_recorder_list(self):
        """Simulator: (idx, SpikeColumn) entries over one Monitor, whose
        get_data() returns nested {process: {var: ndarray}}."""
        import numpy as np

        from neuroml2loihi.experiments.experiment import SpikeColumn
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.005, timestep=0.001)
        exp = create_experiment(graph, config)

        monitor = MagicMock(spec=["get_data"])
        monitor.get_data.return_value = {
            "Receiver_proc": {"payload": np.array([[1], [0], [1], [0], [0]])}
        }

        result = exp._extract_spike_data([(0, SpikeColumn(monitor, 0, 1))])

        assert result["neuron_ids"] == [0, 0]
        assert result["timestamps"] == pytest.approx([0.0, 0.002])

    def test_extract_spike_data_from_probe_list(self):
        """Hardware: (idx, SpikeColumn) entries over one compartment-major StateProbe."""
        import numpy as np

        from neuroml2loihi.experiments.experiment import SpikeColumn
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        graph.add_node("n1", component="lif")
        config = Configuration(simulation_time=0.003, timestep=0.001)
        exp = create_experiment(graph, config)

        probe = MagicMock(spec=["time_series"])
        # Column 0 (n0) steps, then column 1 (n1) steps.
        probe.time_series = np.array([1, 0, 1, 0, 1, 0])
        spike_probes = [(0, SpikeColumn(probe, 0, 2)), (1, SpikeColumn(probe, 1, 2))]

        result = exp._extract_spike_data(spike_probes)

        pairs = sorted(zip(result["neuron_ids"], result["timestamps"], strict=True))
        assert pairs == [(0, 0.0), (0, 0.002), (1, 0.001)]

    def test_extract_spike_data_handles_errors(self):
        """A recorder that raises during data read yields an empty result."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        bad_recorder = MagicMock(spec=["get_data"])
        bad_recorder.get_data.side_effect = Exception("Error")

        from neuroml2loihi.experiments.experiment import SpikeColumn

        result = exp._extract_spike_data([(0, SpikeColumn(bad_recorder, 0, 1))])

        assert result["neuron_ids"] == []
        assert result["timestamps"] == []


class TestExperimentExtractVoltageData:
    """Tests for _extract_voltage_data method."""

    def test_extract_voltage_data_from_dict(self):
        import numpy as np

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        # Lava's Monitor.get_data() nests per-process: {proc_name: {var: array}}.
        voltage_recorder = MagicMock()
        voltage_recorder.get_data.return_value = {
            "neuron_process": {"v": np.array([[0.1, 0.2, 0.3]])}
        }

        result = exp._extract_voltage_data(voltage_recorder)

        assert "voltage" in result
        assert "current" in result
        assert result["voltage"] == [[0.1, 0.2, 0.3]]

    def test_extract_voltage_data_from_empty_list(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        voltage_probes = []  # Empty list for hardware

        result = exp._extract_voltage_data(voltage_probes)

        assert result["voltage"] == []
        assert result["current"] == []

    def test_extract_voltage_data_handles_errors(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        voltage_recorder = MagicMock()
        voltage_recorder.get_data.side_effect = Exception("Error")

        result = exp._extract_voltage_data(voltage_recorder)

        assert result["voltage"] == []
        assert result["current"] == []


class TestExperimentConnectInputProcesses:
    """Tests for _connect_input_processes method."""

    def test_connect_input_processes_with_valid_targets(self):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        graph.add_node("n1", component="lif")
        config = Configuration(simulation_time=0.02, timestep=0.001)
        exp = create_experiment(graph, config)

        # Create input spike data
        input_spike_data = {"n0": [5, 6, 7], "n1": [10, 11]}

        # Valid targets take the simulator-input path, which builds and stores
        # an input source (SourceRingBuffer) on the experiment.
        exp._connect_input_processes(input_spike_data)

        assert exp._input_source is not None

    def test_connect_input_processes_without_rows(self, caplog):
        import logging

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.02, timestep=0.001)
        exp = create_experiment(graph, config)

        # No input rows: nothing to connect (no exception), logged as a warning.
        with caplog.at_level(logging.WARNING):
            exp._connect_input_processes([])

        assert "No valid input targets found in network" in caplog.text


class TestExperimentDataFiltering:
    """Tests for the simulator voltage-extraction contract.

    By design (see ``_extract_voltage_data``), extraction over-records: it
    returns traces for *all* neurons regardless of ``config.output_neurons``.
    Per-``OutputFile`` neuron selection is applied downstream at the ``.dat``
    write step, not at extraction time.
    """

    def test_extract_voltage_data_returns_all_neurons_ignoring_output_neurons(self):
        """Extraction returns every neuron's trace even when output_neurons is set."""
        import numpy as np

        from neuroml2loihi.ir import Configuration

        # Create network with 4 neurons
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        for i in range(4):
            graph.add_node(f"neuron_{i}[0]", component="lif")

        # output_neurons is intentionally a strict subset; extraction must ignore it.
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_neurons=["neuron_0", "neuron_3"],
        )
        exp = create_experiment(graph, config)

        # Lava Monitor nests per process: {proc_name: {var: (rows, cols)}}.
        voltage_array = np.random.rand(4, 10)
        voltage_monitor = MagicMock()
        voltage_monitor.get_data.return_value = {"neuron_process": {"v": voltage_array}}

        result = exp._extract_voltage_data(voltage_monitor)

        # All 4 rows are returned unfiltered, in monitor order.
        assert result["voltage"] == voltage_array.tolist()

    def test_extract_voltage_data_all_neurons_without_output_neurons(self):
        """Extraction returns all neurons when output_neurons is not specified."""
        import numpy as np

        from neuroml2loihi.ir import Configuration

        # Create network with 3 neurons
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        for i in range(3):
            graph.add_node(f"n{i}", component="lif")

        # No output_neurons specified
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        voltage_array = np.random.rand(3, 10)
        voltage_monitor = MagicMock()
        voltage_monitor.get_data.return_value = {"neuron_process": {"v": voltage_array}}

        result = exp._extract_voltage_data(voltage_monitor)

        # Should include all neurons
        assert result["voltage"] == voltage_array.tolist()


class TestExperimentGenerateDatFiles:
    """Tests for _generate_dat_files method."""

    def test_generate_dat_files_with_output_columns(self, tmp_path):
        """Test .dat file generation with configured output_columns."""

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="lif")
        graph.add_node("neuron_B[0]", component="lif")

        output_columns = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_neurons=["neuron_A", "neuron_B"],
            output_file="test.v.dat",
            output_columns=output_columns,
        )
        exp = create_experiment(graph, config)

        # Mock results with voltage data
        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {
                "voltage": [
                    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # neuron_A
                    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],  # neuron_B
                ],
                "current": [],
            },
        }

        # Generate .dat file
        exp._generate_dat_files(tmp_path)

        # Check that .dat file was created
        dat_file = tmp_path / "test.v.dat"
        assert dat_file.exists()

        # Verify .dat file content
        with open(dat_file) as f:
            lines = f.readlines()

        # Should have 10 timesteps
        assert len(lines) == 10

        # Row 0 is the state after the first update, at t = dt
        first_line = lines[0].strip().split("\t")
        assert len(first_line) == 3  # time + 2 neurons
        assert first_line[0] == "1.000000E-03"
        assert first_line[1] == "0.0"  # neuron_A voltage, row 0
        assert first_line[2] == "0.0"  # neuron_B voltage, row 0

        # Row 1 is at t = 2 dt
        second_line = lines[1].strip().split("\t")
        assert second_line[0] == "2.000000E-03"  # Time in scientific notation
        assert second_line[1] == "0.1"  # neuron_A voltage, row 1
        assert second_line[2] == "0.2"  # neuron_B voltage, row 1

    def test_generate_dat_files_skips_when_no_output_columns(self, tmp_path):
        """Test .dat file generation is skipped when no output_columns."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif")

        # No output_columns configured
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
        )
        exp = create_experiment(graph, config)

        # Mock results
        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [[0.0] * 10], "current": []},
        }

        # Generate .dat files
        exp._generate_dat_files(tmp_path)

        # Should not create any .dat files
        dat_files = list(tmp_path.glob("*.dat"))
        assert len(dat_files) == 0

    def test_generate_dat_files_skips_when_no_output_file(self, tmp_path):
        """Test .dat file generation is skipped when no output_file."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif")

        # output_columns but no output_file
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_columns=[{"id": "n0_v", "quantity": "neuron_0/0/cell/v"}],
        )
        exp = create_experiment(graph, config)

        # Mock results
        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [[0.0] * 10], "current": []},
        }

        # Generate .dat files
        exp._generate_dat_files(tmp_path)

        # Should not create any .dat files
        dat_files = list(tmp_path.glob("*.dat"))
        assert len(dat_files) == 0

    def test_generate_dat_files_handles_missing_neuron(self, tmp_path):
        """Test .dat file generation handles neurons not found in network."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="lif")

        # Configure with a neuron that doesn't exist
        output_columns = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {
                "id": "neuron_X_v",
                "quantity": "neuron_X/0/test_neuron_cell/v",
            },  # doesn't exist
        ]
        config = Configuration(
            simulation_time=0.005,
            timestep=0.001,
            output_file="test.v.dat",
            output_columns=output_columns,
        )
        exp = create_experiment(graph, config)

        # Mock results with only neuron_A
        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {
                "voltage": [[0.0, 0.1, 0.2, 0.3, 0.4]],  # only neuron_A
                "current": [],
            },
        }

        # Generate .dat file
        exp._generate_dat_files(tmp_path)

        # Check that .dat file was created
        dat_file = tmp_path / "test.v.dat"
        assert dat_file.exists()

        # Verify .dat file content
        with open(dat_file) as f:
            lines = f.readlines()

        # Should have 5 timesteps
        assert len(lines) == 5

        # Check first line - should have zeros for missing neuron
        first_line = lines[0].strip().split("\t")
        assert len(first_line) == 3  # time + 2 neurons
        assert first_line[0] == "1.000000E-03"  # row 0 at t = dt
        assert first_line[1] == "0.0"  # neuron_A voltage
        assert first_line[2] == "0.0"  # neuron_X voltage (zeros because missing)

    def test_generate_spike_dat_file(self, tmp_path):
        """Spike .dat is generated when an <OutputFile id='spikes'> spec exists."""
        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="lif")
        graph.add_node("neuron_B[0]", component="lif")

        voltage_cols = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        spike_cols = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_files=[
                OutputFileSpec(id="neurons_v", file_name="test.v.dat", columns=voltage_cols),
                OutputFileSpec(id="spikes", file_name="test.spikes.dat", columns=spike_cols),
            ],
        )
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {
                "neuron_ids": [0, 1, 0, 1],
                "timestamps": [0.002, 0.003, 0.005, 0.007],
            },
            "states": {
                "voltage": [
                    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
                ],
                "current": [],
            },
        }

        exp._generate_dat_files(tmp_path)

        assert (tmp_path / "test.v.dat").exists()
        spike_file = tmp_path / "test.spikes.dat"
        assert spike_file.exists()

        with open(spike_file) as f:
            lines = f.readlines()

        assert len(lines) == 10
        assert len(lines[0].strip().split("\t")) == 3  # time + 2 neurons

        # A spike at t sits on row round(t / dt) - 1, whose time stamp is t.
        line_1 = lines[1].strip().split("\t")
        assert line_1[0] == "2.000000E-03"
        assert line_1[1] == "1"
        assert line_1[2] == "0"

        line_2 = lines[2].strip().split("\t")
        assert line_2[0] == "3.000000E-03"
        assert line_2[1] == "0"
        assert line_2[2] == "1"

        line_4 = lines[4].strip().split("\t")
        assert line_4[0] == "5.000000E-03"
        assert line_4[1] == "1"
        assert line_4[2] == "0"

        line_6 = lines[6].strip().split("\t")
        assert line_6[0] == "7.000000E-03"
        assert line_6[2] == "1"

    def test_generate_dat_files_handles_time_major_voltage(self, tmp_path):
        """Regression test: time-major voltage data is transposed to neuron-major."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="lif")
        graph.add_node("neuron_B[0]", component="lif")

        output_columns = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_neurons=["neuron_A", "neuron_B"],
            output_file="test.v.dat",
            output_columns=output_columns,
        )
        exp = create_experiment(graph, config)

        # Supply voltage data in time-major format: [timestep][neuron]
        # 10 timesteps, 2 neurons: neuron_A values 0.0..0.9, neuron_B values 0.0..1.8
        time_major_voltage = [
            [0.0 * i, 0.2 * i] for i in range(10)
        ]  # [[n_A_t0, n_B_t0], [n_A_t1, n_B_t1], ...]
        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": time_major_voltage, "current": []},
        }

        exp._generate_dat_files(tmp_path)

        dat_file = tmp_path / "test.v.dat"
        assert dat_file.exists()

        with open(dat_file) as f:
            lines = f.readlines()

        assert len(lines) == 10

        # Verify neuron_A column (idx 1) and neuron_B column (idx 2) are correct
        for i, line in enumerate(lines):
            parts = line.strip().split("\t")
            assert len(parts) == 3
            assert float(parts[1]) == pytest.approx(0.0 * i)  # neuron_A
            assert float(parts[2]) == pytest.approx(0.2 * i)  # neuron_B

    def test_generate_metadata_files(self, tmp_path):
        """Per-OutputFile sidecar metadata files describe each column mapping."""
        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_A[0]", component="lif")
        graph.add_node("neuron_B[0]", component="lif")

        voltage_cols = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        spike_cols = list(voltage_cols)
        config = Configuration(
            simulation_time=0.01,
            timestep=0.001,
            output_files=[
                OutputFileSpec(id="neurons_v", file_name="test.v.dat", columns=voltage_cols),
                OutputFileSpec(id="spikes", file_name="test.spikes.dat", columns=spike_cols),
            ],
        )
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [0], "timestamps": [0.002]},
            "states": {"voltage": [[0.0] * 10, [0.0] * 10], "current": []},
        }

        exp._generate_dat_files(tmp_path)

        voltage_meta = tmp_path / "test.v.columns.txt"
        assert voltage_meta.exists()
        v_content = voltage_meta.read_text()
        assert "Column mapping for voltage data file" in v_content
        assert "test.v.dat" in v_content
        assert "Column 0: Time (seconds)" in v_content
        assert "neuron=neuron_A" in v_content
        assert "neuron=neuron_B" in v_content

        spike_meta = tmp_path / "test.spikes.columns.txt"
        assert spike_meta.exists()
        s_content = spike_meta.read_text()
        assert "Column mapping for spike data file" in s_content
        assert "test.spikes.dat" in s_content
        assert "neuron=neuron_A" in s_content
        assert "0 (no spike) or 1 (spike occurred)" in s_content


class TestResolveSpecColumns:
    """Tests for the new column resolver helper used by recorder setup and .dat writers."""

    def test_resolves_columns_with_startswith_match(self):
        """quantity='Pop0[0]/v' matches network node 'Pop0[0]' exactly."""
        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("Pop0[0]", component="lif")
        graph.add_node("Pop0[1]", component="lif")

        spec = OutputFileSpec(
            id="neurons_v",
            file_name="out.dat",
            columns=[{"id": "v0", "quantity": "Pop0[0]/v"}],
        )
        config = Configuration(
            simulation_time=0.01, timestep=0.001, output_files=[spec]
        )
        exp = create_experiment(graph, config)

        resolved = exp._resolve_spec_columns(spec)
        assert resolved[0][1] == "Pop0[0]"
        assert resolved[0][2] == 0

    def test_unresolved_columns_warn(self, caplog):
        """A column whose neuron name is not in the network logs a warning and
        resolves to ``None``."""
        import logging

        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("RealNeuron[0]", component="lif")

        spec = OutputFileSpec(
            id="neurons_v",
            file_name="out.dat",
            columns=[
                {"id": "n0", "quantity": "totally_wrong_name/0/cell/v"},
                {"id": "n1", "quantity": "also_wrong/0/cell/v"},
            ],
        )
        config = Configuration(
            simulation_time=0.01, timestep=0.001, output_files=[spec]
        )
        exp = create_experiment(graph, config)

        with caplog.at_level(logging.WARNING):
            resolved = exp._resolve_spec_columns(spec)

        assert all(idx is None for _, _, idx in resolved)
        assert any("not found in network" in msg for msg in caplog.messages)

    def test_partial_resolution_no_global_warning(self, caplog):
        """When some columns resolve, the per-column warning still fires for
        unresolved ones but the resolver does not synthesize a 'all-zero' warning."""
        import logging

        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("Pop0[0]", component="lif")

        spec = OutputFileSpec(
            id="neurons_v",
            file_name="out.dat",
            columns=[
                {"id": "v0", "quantity": "Pop0[0]/v"},
                {"id": "v_bad", "quantity": "nonexistent/0/cell/v"},
            ],
        )
        config = Configuration(
            simulation_time=0.01, timestep=0.001, output_files=[spec]
        )
        exp = create_experiment(graph, config)

        with caplog.at_level(logging.WARNING):
            resolved = exp._resolve_spec_columns(spec)

        assert resolved[0][2] == 0
        assert resolved[1][2] is None


class TestGenerateVoltageDatFileAllZerosWarning:
    """Tests for the guard in _generate_voltage_dat_file that warns on all-zero output."""

    def test_warns_when_every_column_would_be_zeros(self, tmp_path, caplog):
        """Emit a clear warning when every voltage column would contain only zeros."""
        import logging

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("RealNeuron[0]", component="lif")

        # Quantity that doesn't match any network node
        output_columns = [
            {"id": "n0", "quantity": "wrong/0/cell/v"},
        ]
        config = Configuration(
            simulation_time=0.005,
            timestep=0.001,
            output_columns=output_columns,
            output_file="out.dat",
        )
        exp = create_experiment(graph, config)
        exp._results = {
            "metadata": {"backend": "HardwareBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {
                "voltage": [[1.0, 2.0, 3.0, 4.0, 5.0]],  # Non-zero data exists
                "current": [],
            },
        }

        with caplog.at_level(logging.WARNING):
            exp._generate_dat_files(tmp_path)

        # The .dat file should still be created (with zeros)
        assert (tmp_path / "out.dat").exists()
        # A clear warning must mention that EVERY column was written as zeros.
        assert any(
            "EVERY" in msg and "zeros" in msg.lower() for msg in caplog.messages
        )


class TestExperimentPowerMetrics:
    """Tests for power metrics collection and .dat file generation."""

    def test_power_metrics_default_is_empty_list(self):
        """Test that power_metrics defaults to an empty list when not provided."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)
        assert exp.power_metrics == []

    def test_power_metrics_passed_to_experiment(self):
        """Test that power_metrics is stored on the Experiment instance.

        When any ``*_power`` metric is requested, ``time_stamp`` is auto-inserted
        at the front because the energy integration needs a time axis.
        """
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["total_power", "vdd_power"])
        assert exp.power_metrics == ["time_stamp", "total_power", "vdd_power"]

    def test_power_metrics_no_timestamp_insert_without_power(self):
        """time_stamp is NOT auto-inserted when no ``*_power`` metric is requested."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["num_alloc_chips"])
        assert exp.power_metrics == ["num_alloc_chips"]

    def test_power_metrics_timestamp_not_duplicated(self):
        """An explicitly-provided time_stamp is not inserted a second time."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(
            graph, config, power_metrics=["time_stamp", "total_power"]
        )
        assert exp.power_metrics.count("time_stamp") == 1
        assert exp.power_metrics == ["time_stamp", "total_power"]

    def test_power_metrics_not_in_config(self):
        """Test that Configuration does not hold power_metrics."""
        from neuroml2loihi.ir import Configuration

        config = Configuration(simulation_time=0.01, timestep=0.001)
        assert not hasattr(config, "power_metrics")

    def test_collect_power_data_returns_requested_metrics(self):
        """Test _collect_power_data returns data for each requested metric."""
        import numpy as np

        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["total_power", "vdd_power"])

        # Attach a mock power logger
        mock_logger = MagicMock()
        mock_logger.total_power = np.array([0.5, 0.6, 0.55])
        mock_logger.vdd_power = np.array([0.3, 0.31, 0.32])
        exp._power_logger = mock_logger

        result = exp._collect_power_data()

        assert "total_power" in result
        assert "vdd_power" in result
        assert result["total_power"] == [0.5, 0.6, 0.55]
        assert result["vdd_power"] == [0.3, 0.31, 0.32]

    def test_collect_power_data_handles_scalar_metrics(self):
        """Test _collect_power_data handles scalar (non-array) metrics."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["num_alloc_chips"])

        mock_logger = MagicMock()
        mock_logger.num_alloc_chips = 2
        exp._power_logger = mock_logger

        result = exp._collect_power_data()

        assert "num_alloc_chips" in result
        assert result["num_alloc_chips"] == 2

    def test_collect_power_data_skips_missing_attribute(self):
        """Test _collect_power_data skips metrics not on the profiler."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["total_power"])

        # Logger without the requested attribute
        mock_logger = MagicMock(spec=[])  # no attributes
        exp._power_logger = mock_logger

        result = exp._collect_power_data()

        assert "total_power" not in result

    def test_generate_power_dat_file_creates_file(self, tmp_path):
        """Test _generate_power_dat_file creates power.dat with correct content."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["total_power", "vdd_power"])

        # Manually inject results with power data
        exp._results = {
            "metadata": {},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            "power": {
                "total_power": [0.5, 0.6],
                "vdd_power": [0.3, 0.31],
            },
        }

        exp._generate_power_dat_file(tmp_path)

        power_file = tmp_path / "power.dat"
        assert power_file.exists()

        lines = power_file.read_text().splitlines()
        # Two header comment lines + 2 data rows
        data_lines = [ln for ln in lines if not ln.startswith("#")]
        assert len(data_lines) == 2
        # First data row: total_power=0.5  vdd_power=0.3
        cols = data_lines[0].split("\t")
        assert cols[0] == "0.5"
        assert cols[1] == "0.3"

    def test_generate_power_dat_file_no_power_data(self, tmp_path):
        """Test _generate_power_dat_file does nothing when power data is absent."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            # No "power" key
        }

        exp._generate_power_dat_file(tmp_path)

        power_file = tmp_path / "power.dat"
        assert not power_file.exists()

    def test_save_artifacts_creates_power_dat_when_power_present(self, tmp_path):
        """Test save_artifacts creates power.dat when power data is in results."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config, power_metrics=["total_power"])

        exp._results = {
            "metadata": {"backend": "HardwareBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            "power": {"total_power": [0.5, 0.6]},
        }

        exp.save_artifacts(output_dir=tmp_path)

        assert (tmp_path / "power.dat").exists()

    def test_save_artifacts_no_power_dat_without_power_data(self, tmp_path):
        """Test save_artifacts does not create power.dat when no power data."""
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
        }

        exp.save_artifacts(output_dir=tmp_path)

        assert not (tmp_path / "power.dat").exists()


def _single_lif_graph_config():
    """Build a trivial one-neuron graph + config for memory tests."""
    from neuroml2loihi.ir import Configuration

    graph = nx.DiGraph()
    graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
    graph.add_node("n0", component="lif")
    config = Configuration(simulation_time=0.01, timestep=0.001)
    return graph, config


class TestExperimentMemoryMetrics:
    """Tests for memory-utilisation collection, summary, and .dat generation."""

    def test_memory_metrics_default_is_empty_list(self):
        """memory_metrics defaults to an empty list when not provided."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config)
        assert exp.memory_metrics == []

    def test_memory_metrics_passed_to_experiment(self):
        """memory_metrics is stored on the Experiment instance."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config, memory_metrics=["total_mpds", "core_idx"])
        assert exp.memory_metrics == ["total_mpds", "core_idx"]

    def test_memory_metrics_not_in_config(self):
        """Configuration does not hold memory_metrics."""
        _, config = _single_lif_graph_config()
        assert not hasattr(config, "memory_metrics")

    def test_collect_memory_data_returns_requested_metrics(self):
        """_collect_memory_data returns per-core data for each metric."""
        import numpy as np

        graph, config = _single_lif_graph_config()
        exp = create_experiment(
            graph, config, memory_metrics=["total_mpds", "core_idx"]
        )

        mock_logger = MagicMock()
        mock_logger.total_mpds = np.array([0.1, 0.25, 0.5])
        mock_logger.core_idx = np.array([0, 1, 2])
        exp._memory_logger = mock_logger

        result = exp._collect_memory_data()

        assert result["total_mpds"] == [0.1, 0.25, 0.5]
        assert result["core_idx"] == [0, 1, 2]

    def test_collect_memory_data_skips_missing_attribute(self):
        """_collect_memory_data skips metrics not on the profiler."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config, memory_metrics=["total_mpds"])

        exp._memory_logger = MagicMock(spec=[])  # no attributes
        result = exp._collect_memory_data()

        assert "total_mpds" not in result

    def test_summarize_memory_computes_stats(self):
        """_summarize_memory emits mean/max/min per *_mpds metric + num_cores."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config, memory_metrics=["total_mpds"])

        summary = exp._summarize_memory(
            {
                "total_mpds": [0.2, 0.4, 0.6],
                "core_idx": [0, 1, 2],  # index metric ignored
            }
        )

        assert summary["num_cores"] == 3
        assert summary["total_mpds_mean"] == pytest.approx(0.4)
        assert summary["total_mpds_max"] == pytest.approx(0.6)
        assert summary["total_mpds_min"] == pytest.approx(0.2)
        # Index metrics are not summarised
        assert not any(k.startswith("core_idx") for k in summary)

    def test_summarize_memory_empty_without_mpds(self):
        """_summarize_memory returns {} when no *_mpds arrays are present."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config, memory_metrics=["core_idx"])

        assert exp._summarize_memory({"core_idx": [0, 1, 2]}) == {}

    def test_generate_memory_dat_file_creates_file(self, tmp_path):
        """_generate_memory_dat_file writes one row per core with an index col."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(
            graph, config, memory_metrics=["core_idx", "total_mpds"]
        )

        exp._results = {
            "metadata": {},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            "memory": {
                "core_idx": [0, 1],
                "total_mpds": [0.1, 0.2],
            },
        }

        exp._generate_memory_dat_file(tmp_path)

        memory_file = tmp_path / "memory.dat"
        assert memory_file.exists()

        data_lines = [
            ln for ln in memory_file.read_text().splitlines() if not ln.startswith("#")
        ]
        assert len(data_lines) == 2
        # First data row: index=0  core_idx=0  total_mpds=0.1
        cols = data_lines[0].split("\t")
        assert cols[0] == "0"
        assert cols[1] == "0"
        assert cols[2] == "0.1"

    def test_generate_memory_dat_file_no_memory_data(self, tmp_path):
        """_generate_memory_dat_file does nothing when memory data is absent."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
        }

        exp._generate_memory_dat_file(tmp_path)

        assert not (tmp_path / "memory.dat").exists()

    def test_save_artifacts_creates_memory_artifacts(self, tmp_path):
        """save_artifacts writes memory.dat + memory.json when memory present."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config, memory_metrics=["total_mpds"])

        exp._results = {
            "metadata": {"backend": "HardwareBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            "memory": {"total_mpds": [0.1, 0.2]},
            "memory_summary": {"num_cores": 2, "total_mpds_mean": 0.15},
        }

        exp.save_artifacts(output_dir=tmp_path)

        assert (tmp_path / "memory.dat").exists()
        assert (tmp_path / "memory.json").exists()

    def test_save_artifacts_no_memory_artifacts_without_data(self, tmp_path):
        """save_artifacts skips memory artifacts when no memory data."""
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config)

        exp._results = {
            "metadata": {"backend": "SimulatorBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
        }

        exp.save_artifacts(output_dir=tmp_path)

        assert not (tmp_path / "memory.dat").exists()
        assert not (tmp_path / "memory.json").exists()


class TestExperimentComputeEnergy:
    """_compute_energy: mean power x run time."""

    @staticmethod
    def _exp():
        graph, config = _single_lif_graph_config()
        return create_experiment(graph, config)

    def test_time_stamp_is_milliseconds(self):
        """Without the execution-time probe, run time is the sample span in ms."""
        energy = self._exp()._compute_energy(
            {
                "time_stamp": [0.0, 1000.0, 2000.0],  # ms -> 0, 1, 2 s
                "total_power": [2.0, 2.0, 2.0],  # constant 2 W
            }
        )

        assert energy["duration_s"] == pytest.approx(2.0)
        assert energy["duration_source"] == "power_time_stamp"
        assert energy["power_window_s"] == pytest.approx(2.0)
        assert energy["total_energy_j"] == pytest.approx(4.0)  # 2 W * 2 s
        assert energy["total_mean_w"] == pytest.approx(2.0)

    def test_lava_us_over_1000_series_gives_seconds(self):
        """Regression: the power snip stamps in us, lava divides by 1000.

        Brunel N25 (12,000 steps): samples 3.68 s apart on the board read as
        3680 after lava's division. N2L used to read them as us (3.68 ms) and
        got energies ~1000x too small.
        """
        us = np.linspace(0.0, 3.68e6, 50)  # what the snip records
        energy = self._exp()._compute_energy(
            {"time_stamp": (us / 1000).tolist(), "total_power": [0.584] * 50}
        )

        assert energy["duration_s"] == pytest.approx(3.68)
        assert energy["total_energy_j"] == pytest.approx(0.584 * 3.68)

    def test_execution_time_is_the_run_time(self):
        """With the probe, energy = mean power x chip execution time, as in lava's API."""
        energy = self._exp()._compute_energy(
            {"time_stamp": [0.0, 3660.0], "total_power": [0.5, 0.7]},
            execution_time_s=3.68,
        )

        assert energy["duration_s"] == pytest.approx(3.68)
        assert energy["duration_source"] == "execution_time"
        assert energy["power_window_s"] == pytest.approx(3.66)
        assert energy["total_mean_w"] == pytest.approx(0.6)  # trapezoid mean
        assert energy["total_energy_j"] == pytest.approx(0.6 * 3.68)

    def test_mean_power_is_weighted_by_sample_spacing(self):
        """Every *_power series gets its own time-weighted mean and energy."""
        energy = self._exp()._compute_energy(
            {
                "time_stamp": [0.0, 1000.0, 3000.0],  # uneven: 1 s then 2 s
                "total_power": [1.0, 1.0, 4.0],  # (1*1 + 2.5*2) / 3 = 2 W
                "vdd_power": [0.0, 2.0, 2.0],  # (1*1 + 2*2) / 3 = 5/3 W
            }
        )

        assert energy["total_mean_w"] == pytest.approx(2.0)
        assert energy["total_energy_j"] == pytest.approx(6.0)
        assert energy["vdd_mean_w"] == pytest.approx(5 / 3)
        assert energy["vdd_energy_j"] == pytest.approx(5.0)

    def test_static_power_scalars(self):
        energy = self._exp()._compute_energy(
            {"total_power": [0.6, 0.6], "static_total_power": 0.58}, execution_time_s=2.0
        )

        assert energy["static_total_mean_w"] == pytest.approx(0.58)
        assert energy["static_total_energy_j"] == pytest.approx(1.16)

    def test_plain_mean_without_usable_time_stamp(self):
        """Execution time alone is enough; samples are then averaged plainly."""
        exp = self._exp()
        for power_data in (
            {"total_power": [1.0, 3.0]},
            {"time_stamp": [5.0, 5.0], "total_power": [1.0, 3.0]},
        ):
            energy = exp._compute_energy(power_data, execution_time_s=2.0)
            assert energy["total_mean_w"] == pytest.approx(2.0)
            assert energy["total_energy_j"] == pytest.approx(4.0)
            assert "power_window_s" not in energy

    def test_empty_without_run_time_or_rails(self):
        exp = self._exp()
        assert exp._compute_energy({"time_stamp": [0.0], "total_power": [1.0]}) == {}
        assert exp._compute_energy({"total_power": [1.0, 2.0]}) == {}
        assert exp._compute_energy({"time_stamp": [5.0, 5.0], "total_power": [1.0, 2.0]}) == {}
        assert exp._compute_energy({"time_stamp": [0.0, 1.0]}, execution_time_s=1.0) == {}

    def test_skips_length_mismatched_rail(self):
        energy = self._exp()._compute_energy(
            {
                "time_stamp": [0.0, 1000.0, 2000.0],
                "total_power": [1.0, 1.0, 1.0],  # matches -> kept
                "vdd_power": [1.0, 1.0],  # wrong length -> skipped
            }
        )

        assert "total_energy_j" in energy
        assert "vdd_energy_j" not in energy
        assert energy["duration_s"] == pytest.approx(2.0)


class TestExecutionTime:
    """Loihi2ExecutionTime probe settings and summary."""

    def test_probe_bins_cover_the_run(self):
        from neuroml2loihi.experiments.experiment import Experiment

        assert Experiment._execution_time_probe_args(12000) == {
            "t_start": 1,
            "t_end": 12000,
            "buffer_size": 128,
            "bin_size": 94,
        }
        assert Experiment._execution_time_probe_args(50)["bin_size"] == 1

    def test_summary_converts_us_per_step_to_seconds(self):
        from types import SimpleNamespace

        from neuroml2loihi.experiments.experiment import Experiment

        per_step = np.array([300.0, 300.0, 200.0, 200.0, 100.0])  # us, bins of 2
        probe = SimpleNamespace(
            execution_time_per_step=per_step,
            spiking_time_per_step=per_step * 0.9,
            management_time_per_step=per_step * 0.1,
            host_time_per_step=np.zeros(5),
            learning_time_per_step=np.zeros(5),
            pre_lrn_time_per_step=np.zeros(5),
            bin_size=2,
        )
        out = Experiment._execution_time_summary(probe)

        assert out["steps"] == 5
        assert out["total_s"] == pytest.approx(1.1e-3)
        assert out["steps_per_s"] == pytest.approx(5 / 1.1e-3)
        assert out["mean_us_per_step"] == pytest.approx(220.0)
        assert out["spiking_s"] == pytest.approx(0.99e-3)
        assert out["management_s"] == pytest.approx(0.11e-3)
        assert out["bin_size"] == 2
        assert out["us_per_step_by_bin"] == [300.0, 200.0, 100.0]
        json.dumps(out)  # plain types only

    def test_chip_counts_are_optional(self):
        from types import SimpleNamespace

        from neuroml2loihi.experiments.experiment import Experiment

        both = SimpleNamespace(num_alloc_chips=np.array([1]), num_available_chips=1)
        assert Experiment._chip_counts(both) == {"num_alloc_chips": 1, "num_available_chips": 1}
        assert Experiment._chip_counts(SimpleNamespace()) == {}

    def test_execution_time_json_is_saved(self, tmp_path):
        graph, config = _single_lif_graph_config()
        exp = create_experiment(graph, config)
        exp._results = {
            "metadata": {"backend": "HardwareBackend"},
            "spikes": {"neuron_ids": [], "timestamps": []},
            "states": {"voltage": [], "current": []},
            "energy": {"duration_s": 2.0, "duration_source": "execution_time"},
            "execution_time": {"steps": 5, "total_s": 2.0},
        }
        exp.save_artifacts(output_dir=tmp_path)

        assert json.loads((tmp_path / "execution_time.json").read_text())["total_s"] == 2.0
        energy = json.loads((tmp_path / "energy.json").read_text())
        assert energy["duration_source"] == "execution_time"


class TestRecordVoltageSwitch:
    """config.parameters["record_voltage"] turns the full-v recording off."""

    @staticmethod
    def _experiment(record_voltage, monkeypatch):
        import sys

        from neuroml2loihi.ir import Configuration

        for name in (
            "lava.proc.dense.process",
            "lava.proc.monitor.process",
            "lava.proc.receiver.process",
            "lava.utils.loihi2_state_probes",
        ):
            monkeypatch.setitem(sys.modules, name, MagicMock())
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("n0", component="lif")
        config = Configuration(simulation_time=0.01, timestep=0.001)
        if record_voltage is not None:
            config.set_parameter("record_voltage", record_voltage)
        return create_experiment(graph, config)

    @pytest.mark.parametrize("value", [None, True, "true"])
    def test_voltage_is_recorded_by_default_and_when_on(self, value, monkeypatch):
        exp = self._experiment(value, monkeypatch)
        _, voltage = exp._setup_simulator_recording()
        assert voltage is not None
        _, probes = exp._setup_hardware_recording()
        assert len(probes) == 1

    @pytest.mark.parametrize("value", [False, "false", "off"])
    def test_no_voltage_recorder_when_off(self, value, monkeypatch):
        exp = self._experiment(value, monkeypatch)
        _, voltage = exp._setup_simulator_recording()
        assert voltage is None
        _, probes = exp._setup_hardware_recording()
        assert probes == []
        assert exp._extract_voltage_data(voltage) == {"voltage": [], "current": []}

    def test_voltage_dat_files_are_skipped_when_off(self, monkeypatch, tmp_path, caplog):
        from neuroml2loihi.ir import OutputFileSpec

        exp = self._experiment(False, monkeypatch)
        exp.config.output_files = [
            OutputFileSpec(id="v", file_name="v.dat", columns=[{"id": "c", "quantity": "n0/v"}])
        ]
        exp._results = {"spikes": {}, "states": {"voltage": [], "current": []}}
        with caplog.at_level("INFO"):
            exp._generate_dat_files(tmp_path)
        assert not (tmp_path / "v.dat").exists()
        assert "record_voltage = false" in caplog.text


class TestBatchedSpikeRecorder:
    """Batched spike recorder read-out: one recorder, one column per neuron."""

    @staticmethod
    def _experiment(num_steps=4):
        from neuroml2loihi.ir import Configuration

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        for n in ("n0", "n1", "n2"):
            graph.add_node(n, component="lif")
        config = Configuration(simulation_time=num_steps * 0.001, timestep=0.001)
        return create_experiment(graph, config)

    # Recorded neurons 2 and 0 (columns 0 and 1); 4 steps.
    # Neuron 2 spikes at steps 1 and 3, neuron 0 at step 2.
    RASTER = [[0, 0], [1, 0], [0, 1], [1, 0]]  # (num_steps, width)

    def _check(self, exp, recorder):
        from neuroml2loihi.experiments.experiment import SpikeColumn

        entries = [(2, SpikeColumn(recorder, 0, 2)), (0, SpikeColumn(recorder, 1, 2))]
        result = exp._extract_spike_data(entries)
        pairs = sorted(zip(result["neuron_ids"], result["timestamps"], strict=True))
        assert pairs == [(0, 0.002), (2, 0.001), (2, 0.003)]

    def test_simulator_monitor_time_major(self):
        import numpy as np

        monitor = MagicMock(spec=["get_data"])
        monitor.get_data.return_value = {"Receiver": {"payload": np.array(self.RASTER)}}
        self._check(self._experiment(), monitor)

    def test_hardware_probe_flat_is_compartment_major(self):
        import numpy as np

        probe = MagicMock(spec=["time_series"])
        # StateProbe concatenates one probe per compartment: column 0's steps, then column 1's.
        probe.time_series = np.array(self.RASTER).T.reshape(-1)
        self._check(self._experiment(), probe)

    def test_hardware_probe_2d_compartment_major(self):
        import numpy as np

        probe = MagicMock(spec=["time_series"])
        probe.time_series = np.array(self.RASTER).T
        self._check(self._experiment(), probe)

    def test_payload_is_read_once(self):
        import numpy as np

        monitor = MagicMock(spec=["get_data"])
        monitor.get_data.return_value = {"Receiver": {"payload": np.array(self.RASTER)}}
        self._check(self._experiment(), monitor)
        assert monitor.get_data.call_count == 1

    def test_wrong_size_raises(self):
        import numpy as np

        from neuroml2loihi.exceptions import RunError
        from neuroml2loihi.experiments.experiment import SpikeColumn

        probe = MagicMock(spec=["time_series"])
        probe.time_series = np.zeros(5)
        with pytest.raises(RunError, match="Batched spike recorder returned shape"):
            self._experiment()._batched_spike_matrix(SpikeColumn(probe, 0, 2))

    def test_probe_objects_are_deduplicated(self):
        from neuroml2loihi.experiments.experiment import SpikeColumn, spike_probe_objects

        shared, other = object(), object()
        entries = [
            (2, SpikeColumn(shared, 0, 2)),
            (0, SpikeColumn(shared, 1, 2)),
            (1, SpikeColumn(other, 0, 1)),
        ]
        assert spike_probe_objects(entries) == [shared, other]

    def test_spike_indices_are_unique_in_column_order(self):
        from neuroml2loihi.ir.config import OutputFileSpec

        exp = self._experiment()
        exp.config.output_files = [
            OutputFileSpec(
                id="spikes",
                file_name="t.spikes",
                columns=[
                    {"id": "a", "quantity": "n2/v"},
                    {"id": "b", "quantity": "n0/v"},
                    {"id": "c", "quantity": "n2/v"},
                    {"id": "d", "quantity": "missing/v"},
                ],
            )
        ]
        idx = exp.network._node_to_idx
        assert exp._spike_indices() == [idx["n2"], idx["n0"]]


class TestOutputTimeConvention:
    """Output rows are at t = (r + 1) * dt."""

    def test_sample_time_and_row_are_inverse(self):
        from neuroml2loihi.experiments.experiment import sample_row, sample_time

        dt = 2.5e-5
        for row in (0, 1, 599, 11999):
            assert sample_row(sample_time(row, dt), dt) == row
        assert sample_time(0, dt) == dt
        # NEURON-style float noise rounds to the nearest row, not down.
        assert sample_row(2.9999999999999997e-04, 1e-4) == 2

    def test_spike_on_last_step_is_written(self, tmp_path):
        """A spike at t = N * dt lands on the last row (it was dropped before)."""
        from neuroml2loihi.ir import Configuration, OutputFileSpec

        graph = nx.DiGraph()
        graph.graph["components"] = {"lif": {"type": "iafCell", "attributes": {}}}
        graph.add_node("A[0]", component="lif")
        cols = [{"id": "A", "quantity": "A/0/lif/v"}]
        config = Configuration(
            simulation_time=0.005,
            timestep=0.001,
            output_files=[OutputFileSpec(id="spikes", file_name="s.dat", columns=cols)],
        )
        exp = create_experiment(graph, config)
        exp._results = {
            "metadata": {},
            "spikes": {"neuron_ids": [0, 0], "timestamps": [0.001, 0.005]},
            "states": {"voltage": [], "current": []},
        }
        exp._generate_dat_files(tmp_path)

        rows = [line.split("\t") for line in (tmp_path / "s.dat").read_text().splitlines()]
        assert len(rows) == 5
        assert [r[0] for r in rows] == [f"{(i + 1) * 0.001:.6E}" for i in range(5)]
        assert [r[1] for r in rows] == ["1", "0", "0", "0", "1"]


def test_build_spike_raster_vectorised_matches_loop():
    """Arrays, lists, empty rows and out-of-range steps give the old loop's raster."""
    import numpy as np

    from neuroml2loihi.experiments.experiment import Experiment

    rng = np.random.default_rng(0)
    num_steps = 50
    rows = [
        rng.integers(-5, num_steps + 5, rng.integers(0, 30)).astype(np.int32) for _ in range(40)
    ]
    rows[3] = []
    rows[7] = [1, 1, 2]
    expected = np.zeros((len(rows), num_steps), dtype=np.int32)
    for i, r in enumerate(rows):
        for t in r:
            if 0 <= t < num_steps:
                expected[i, t] = 1
    exp = Experiment.__new__(Experiment)
    got = exp._build_spike_raster(rows, len(rows), num_steps)
    np.testing.assert_array_equal(got, expected)
    assert got.dtype == np.int32
    # Fewer rows than inputs, and every row empty.
    assert exp._build_spike_raster([[]], 3, num_steps).sum() == 0
