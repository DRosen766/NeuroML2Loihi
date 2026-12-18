"""Tests for Experiment class."""

import json

import networkx as nx
import pytest

# Skip all tests in this module if Lava is not installed
# Experiment class requires Network which depends on Lava for process mappings
pytest.importorskip(
    "lava.proc.lif.process",
    reason="Lava is required for Experiment tests but must be installed from source",
)

from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.exceptions import ArtifactError
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.ir import Configuration
from neuroml2loihi.networks import Network

# These suites use attribute-less components, which only the static
# (v1) mappings accept; derived assembly is covered elsewhere.
pytestmark = pytest.mark.usefixtures("legacy_mappings")

# Try to import backends - will fail if Lava is not installed
try:
    from neuroml2loihi.backends import HardwareBackend, SimulatorBackend

    BACKENDS_AVAILABLE = True
except ImportError:
    BACKENDS_AVAILABLE = False
    SimulatorBackend = None
    HardwareBackend = None


@pytest.mark.skipif(not BACKENDS_AVAILABLE, reason="Lava not installed")
class TestExperimentConstructor:
    """Tests for Experiment constructor."""

    def test_experiment_init(self):
        """Test Experiment can be initialized with valid parameters."""
        # Create network with proper graph and config
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)

        experiment = Experiment(network=network, backend=backend, config=config)

        assert experiment.network is network
        assert experiment.backend is backend
        assert experiment.config is config
        assert experiment._results is None

    def test_experiment_init_with_hardware_backend(self):
        """Test Experiment can be initialized with HardwareBackend."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = HardwareBackend(config)

        experiment = Experiment(network=network, backend=backend, config=config)

        assert isinstance(experiment.backend, HardwareBackend)


@pytest.mark.skipif(not BACKENDS_AVAILABLE, reason="Lava not installed")
class TestExperimentExecute:
    """Tests for Experiment.execute() method."""

    def test_execute_returns_results_dict(self):
        """Test execute returns a dictionary with results."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")
        graph.add_edge("neuron_0", "neuron_1", weight=0.5)

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        results = experiment.execute()

        assert isinstance(results, dict)
        assert "metadata" in results
        assert "spikes" in results
        assert "states" in results

    def test_execute_stores_results_internally(self):
        """Test execute stores results in _results attribute."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        results = experiment.execute()

        assert experiment._results is not None
        assert experiment._results == results

    def test_execute_metadata_includes_backend_info(self):
        """Test execute metadata includes backend information."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        results = experiment.execute()

        assert results["metadata"]["backend"] == "SimulatorBackend"
        assert "timestamp" in results["metadata"]
        assert "config" in results["metadata"]

    def test_execute_metadata_includes_network_info(self):
        """Test execute metadata includes network structure information."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.add_node("neuron_1", component="lif_cell")
        graph.add_edge("neuron_0", "neuron_1")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        results = experiment.execute()

        assert results["metadata"]["network_info"]["num_nodes"] == 2
        assert results["metadata"]["network_info"]["num_edges"] == 1


@pytest.mark.skipif(not BACKENDS_AVAILABLE, reason="Lava not installed")
class TestExperimentSaveArtifacts:
    """Tests for Experiment.save_artifacts() method."""

    def test_save_artifacts_raises_error_without_execute(self):
        """Test save_artifacts raises ArtifactError if execute not called."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        with pytest.raises(ArtifactError, match="No results to save"):
            experiment.save_artifacts()

    def test_save_artifacts_creates_output_directory(self, tmp_path):
        """Test save_artifacts creates output directory."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        output_dir = tmp_path / "test_run"
        experiment.save_artifacts(output_dir=output_dir)

        assert output_dir.exists()
        assert output_dir.is_dir()

    def test_save_artifacts_saves_all_files(self, tmp_path):
        """Test save_artifacts saves all required artifact files."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        output_dir = tmp_path / "test_run"
        experiment.save_artifacts(output_dir=output_dir)

        assert (output_dir / "metadata.json").exists()
        assert (output_dir / "spikes.json").exists()
        assert (output_dir / "states.json").exists()
        assert (output_dir / "results.json").exists()

    def test_save_artifacts_content_is_valid_json(self, tmp_path):
        """Test save_artifacts saves valid JSON files."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        output_dir = tmp_path / "test_run"
        experiment.save_artifacts(output_dir=output_dir)

        # Verify each file can be loaded as JSON
        with open(output_dir / "metadata.json") as f:
            metadata = json.load(f)
            assert "backend" in metadata

        with open(output_dir / "spikes.json") as f:
            spikes = json.load(f)
            assert "neuron_ids" in spikes

        with open(output_dir / "states.json") as f:
            states = json.load(f)
            assert "voltage" in states

        with open(output_dir / "results.json") as f:
            results = json.load(f)
            assert "metadata" in results
            assert "spikes" in results
            assert "states" in results

    def test_save_artifacts_generates_dat_file(self, tmp_path):
        """Test save_artifacts generates .dat file when output_columns are configured."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="lif_cell")
        graph.add_node("neuron_B[0]", component="lif_cell")

        # Configure with output_columns to trigger .dat file generation
        output_columns = [
            {"id": "neuron_A_v", "quantity": "neuron_A/0/test_neuron_cell/v"},
            {"id": "neuron_B_v", "quantity": "neuron_B/0/test_neuron_cell/v"},
        ]
        config = Configuration(
            simulation_time=0.01,  # 10ms
            timestep=0.001,  # 1ms -> 10 timesteps
            output_neurons=["neuron_A", "neuron_B"],
            output_file="test.v.dat",
            output_columns=output_columns,
        )
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        output_dir = tmp_path / "test_run"
        experiment.save_artifacts(output_dir=output_dir)

        # Check that .dat file was created
        dat_file = output_dir / "test.v.dat"
        assert dat_file.exists()

        # Verify .dat file format
        with open(dat_file) as f:
            lines = f.readlines()

        # Should have 10 timesteps
        assert len(lines) == 10

        # Each line should be tab-separated with time + 2 neuron columns
        first_line = lines[0].strip().split("\t")
        assert len(first_line) == 3  # time + 2 neurons

        # Row 0 is the state after the first update, at t = dt
        assert first_line[0] == "1.000000E-03"

        # Check second line has time in scientific notation
        second_line = lines[1].strip().split("\t")
        assert second_line[0] == "2.000000E-03"  # 0.002 in scientific notation

    def test_save_artifacts_skips_dat_when_no_output_columns(self, tmp_path):
        """Test save_artifacts skips .dat file when output_columns not configured."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        # No output_columns configured
        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        output_dir = tmp_path / "test_run"
        experiment.save_artifacts(output_dir=output_dir)

        # Should not create any .dat files
        dat_files = list(output_dir.glob("*.dat"))
        assert len(dat_files) == 0

    def test_save_artifacts_voltage_dat_handles_time_major_states(self, tmp_path):
        """Regression test: time-major voltage data is transposed before column extraction."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_A[0]", component="lif_cell")
        graph.add_node("neuron_B[0]", component="lif_cell")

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
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        experiment.execute()

        # Override results with time-major voltage data: [timestep][neuron]
        experiment._results["states"]["voltage"] = [
            [0.0 * i, 0.2 * i] for i in range(10)
        ]

        output_dir = tmp_path / "test_run"
        experiment._generate_dat_files(output_dir)

        dat_file = output_dir / "test.v.dat"
        assert dat_file.exists()

        with open(dat_file) as f:
            lines = f.readlines()

        assert len(lines) == 10
        for i, line in enumerate(lines):
            parts = line.strip().split("\t")
            assert len(parts) == 3
            assert float(parts[1]) == pytest.approx(0.0 * i)  # neuron_A
            assert float(parts[2]) == pytest.approx(0.2 * i)  # neuron_B


class TestExperimentEndToEnd:
    """End-to-end tests for complete Experiment workflow."""

    def test_full_pipeline_with_stub_backend(self, tmp_path):
        """Test complete pipeline: create network, execute, save artifacts."""
        # Create graph with proper structure
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("input", component="lif_cell")
        graph.add_node("hidden", component="lif_cell")
        graph.add_node("output", component="lif_cell")
        graph.add_edge("input", "hidden", weight=1.0)
        graph.add_edge("hidden", "output", weight=0.5)

        # Create configuration
        config = Configuration(
            simulation_time=1.0,
            timestep=0.001,
            output_neurons=["output"],
        )

        # Create network (assembles automatically)
        network = Network(graph=graph, config=config)

        # Create backend and experiment
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Execute experiment
        results = experiment.execute()

        # Verify results structure
        assert "metadata" in results
        assert results["metadata"]["network_info"]["num_nodes"] == 3
        assert results["metadata"]["network_info"]["num_edges"] == 2

        # Save artifacts
        output_dir = tmp_path / "full_pipeline_test"
        experiment.save_artifacts(output_dir=output_dir)

        # Verify artifacts exist
        assert (output_dir / "metadata.json").exists()
        assert (output_dir / "spikes.json").exists()
        assert (output_dir / "states.json").exists()
        assert (output_dir / "results.json").exists()

        # Verify artifacts can be loaded
        with open(output_dir / "results.json") as f:
            loaded_results = json.load(f)
            assert loaded_results["metadata"]["backend"] == "SimulatorBackend"
            assert loaded_results["metadata"]["network_info"]["num_nodes"] == 3

    @pytest.mark.skipif(not BACKENDS_AVAILABLE, reason="Lava not installed")
    def test_multiple_experiments_with_different_backends(self, tmp_path):
        """Test running experiments with different backends."""
        # Create shared network
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=1.0, timestep=0.001)
        network = Network(graph=graph, config=config)

        # Run with simulator backend
        sim_backend = SimulatorBackend(config)
        sim_experiment = Experiment(network=network, backend=sim_backend, config=config)
        sim_results = sim_experiment.execute()
        sim_experiment.save_artifacts(output_dir=tmp_path / "sim_run")

        # Run with hardware backend
        hw_backend = HardwareBackend(config)
        hw_experiment = Experiment(network=network, backend=hw_backend, config=config)
        hw_results = hw_experiment.execute()
        hw_experiment.save_artifacts(output_dir=tmp_path / "hw_run")

        # Verify both runs succeeded
        assert sim_results["metadata"]["backend"] == "SimulatorBackend"
        assert hw_results["metadata"]["backend"] == "HardwareBackend"
        assert (tmp_path / "sim_run" / "results.json").exists()
        assert (tmp_path / "hw_run" / "results.json").exists()
