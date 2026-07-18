"""Tests for hardware-aware input generation in Experiment class."""

import networkx as nx
import numpy as np
import pytest

# Skip all tests in this module if Lava is not installed
# Check for multiple required modules to ensure all dependencies are available
pytest.importorskip("lava.proc", reason="Lava is required for hardware input tests")
pytest.importorskip("lava.proc.dense.process", reason="Lava Dense process is required")
pytest.importorskip(
    "lava.proc.spiker.process", reason="Lava Spiker process is required"
)
pytest.importorskip("lava.proc.io.adapter", reason="Lava PyToNxAdapter is required")

from unittest.mock import Mock, patch

from neuroml2loihi.backends import HardwareBackend, SimulatorBackend
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.ir import Configuration
from neuroml2loihi.networks import Network


class TestBuildSpikeRaster:
    """Tests for Experiment._build_spike_raster() method."""

    def setup_method(self):
        """Set up test fixtures."""
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        config = Configuration(simulation_time=0.1, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        self.experiment = Experiment(network=network, backend=backend, config=config)

    def test_build_spike_raster_basic(self):
        """Test building spike raster from input spike data."""
        input_spike_data = {
            "neuron_0": [5, 10, 15],
            "neuron_1": [7, 14],
        }
        num_inputs = 2
        num_steps = 20

        raster = self.experiment._build_spike_raster(
            input_spike_data, num_inputs, num_steps
        )

        assert raster.shape == (num_inputs, num_steps)
        assert raster.dtype == np.int32

        # Check spike times for first neuron
        assert raster[0, 5] == 1
        assert raster[0, 10] == 1
        assert raster[0, 15] == 1
        assert raster[0, 0] == 0

        # Check spike times for second neuron
        assert raster[1, 7] == 1
        assert raster[1, 14] == 1
        assert raster[1, 0] == 0

    def test_build_spike_raster_empty_input(self):
        """Test building spike raster with no spike times."""
        input_spike_data = {
            "neuron_0": [],
        }
        num_inputs = 1
        num_steps = 10

        raster = self.experiment._build_spike_raster(
            input_spike_data, num_inputs, num_steps
        )

        assert raster.shape == (num_inputs, num_steps)
        assert np.all(raster == 0)

    def test_build_spike_raster_clips_out_of_bounds(self):
        """Test that spike times outside [0, num_steps) are ignored."""
        input_spike_data = {
            "neuron_0": [-1, 5, 100],  # -1 and 100 should be ignored
        }
        num_inputs = 1
        num_steps = 10

        raster = self.experiment._build_spike_raster(
            input_spike_data, num_inputs, num_steps
        )

        assert raster[0, 5] == 1
        assert np.sum(raster) == 1  # Only one spike should be recorded


class TestConnectHardwareInput:
    """Tests for Experiment._connect_hardware_input() method."""

    @patch("lava.proc.dense.process.Dense")
    @patch("lava.proc.io.adapter.PyToNxAdapter")
    @patch("lava.proc.io.source.RingBuffer")
    def test_connect_hardware_input_creates_ringbuffer_adapter(
        self, mock_ringbuffer, mock_adapter, mock_dense
    ):
        """Test hardware input creates RingBuffer + PyToNxAdapter + Dense."""
        # Create mock instances
        mock_rb_instance = Mock()
        mock_rb_instance.s_out = Mock()
        mock_ringbuffer.return_value = mock_rb_instance

        mock_adapter_instance = Mock()
        mock_adapter_instance.inp = Mock()
        mock_adapter_instance.out = Mock()
        mock_adapter.return_value = mock_adapter_instance

        mock_dense_instance = Mock()
        mock_dense_instance.s_in = Mock()
        mock_dense_instance.a_out = Mock()
        mock_dense.return_value = mock_dense_instance

        # Set up network
        graph = nx.DiGraph()
        graph.graph["components"] = {
            "lif_cell": {"type": "iafCell", "attributes": {}},
        }
        graph.add_node("neuron_0", component="lif_cell")
        graph.graph["inputs"] = [{"target": "neuron_0", "component": "pulse_gen"}]

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Mock neuron process
        network.neuron_process = Mock()
        network.neuron_process.a_in = Mock()
        network.recurrent_dense = Mock()
        network.recurrent_dense.a_out = Mock()

        # Call method
        input_spike_data = {"neuron_0": [5, 10]}
        experiment._connect_hardware_input(input_spike_data, num_inputs=1, num_steps=10)

        # Verify RingBuffer was created
        mock_ringbuffer.assert_called_once()
        call_args = mock_ringbuffer.call_args
        assert "data" in call_args.kwargs
        assert call_args.kwargs["data"].shape == (1, 10)

        # Verify PyToNxAdapter was created with correct shape
        mock_adapter.assert_called_once_with(shape=(1,))

        # Verify Dense was created
        mock_dense.assert_called_once()

        # Verify connections were made
        mock_rb_instance.s_out.connect.assert_called_once()
        mock_adapter_instance.out.connect.assert_called_once()

    @patch("lava.proc.dense.process.Dense")
    @patch("lava.proc.io.adapter.PyToNxAdapter")
    @patch("lava.proc.io.source.RingBuffer")
    def test_connect_hardware_input_stores_references(
        self, mock_ringbuffer, mock_adapter, mock_dense
    ):
        """Test hardware input stores references to created processes."""
        # Create mock instances
        mock_rb_instance = Mock()
        mock_rb_instance.s_out = Mock()
        mock_ringbuffer.return_value = mock_rb_instance

        mock_adapter_instance = Mock()
        mock_adapter_instance.inp = Mock()
        mock_adapter_instance.out = Mock()
        mock_adapter.return_value = mock_adapter_instance

        mock_dense_instance = Mock()
        mock_dense_instance.s_in = Mock()
        mock_dense.return_value = mock_dense_instance

        # Set up experiment
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        network.neuron_process = Mock()
        network.neuron_process.a_in = Mock()
        network.recurrent_dense = Mock()
        network.recurrent_dense.a_out = Mock()

        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Call method
        input_spike_data = {"neuron_0": [5]}
        experiment._connect_hardware_input(input_spike_data, num_inputs=1, num_steps=10)

        # Verify references are stored
        assert experiment._input_source == mock_rb_instance
        assert experiment._input_adapter == mock_adapter_instance
        assert experiment._input_dense == mock_dense_instance


class TestConnectSimulatorInput:
    """Tests for Experiment._connect_simulator_input() method."""

    @patch("lava.proc.io.source.RingBuffer")
    def test_connect_simulator_input_creates_ring_buffer(self, mock_ring_buffer):
        """Test simulator input creates SourceRingBuffer."""
        # Create mock instances
        mock_rb_instance = Mock()
        mock_rb_instance.s_out = Mock()
        mock_ring_buffer.return_value = mock_rb_instance

        # Set up experiment
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        network.input_process = Mock()
        network.input_process.s_in = Mock()

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Call method
        input_spike_data = {"neuron_0": [5, 10]}
        experiment._connect_simulator_input(
            input_spike_data, num_inputs=1, num_steps=10
        )

        # Verify RingBuffer was created
        mock_ring_buffer.assert_called_once()

        # Verify connection was made
        mock_rb_instance.s_out.connect.assert_called_once()

    @patch("lava.proc.io.source.RingBuffer")
    def test_connect_simulator_input_stores_reference(self, mock_ring_buffer):
        """Test simulator input stores reference to SourceRingBuffer."""
        mock_rb_instance = Mock()
        mock_rb_instance.s_out = Mock()
        mock_ring_buffer.return_value = mock_rb_instance

        # Set up experiment
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        network.input_process = Mock()
        network.input_process.s_in = Mock()

        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Call method
        input_spike_data = {"neuron_0": [5]}
        experiment._connect_simulator_input(
            input_spike_data, num_inputs=1, num_steps=10
        )

        # Verify reference is stored
        assert experiment._input_source == mock_rb_instance


class TestConnectInputProcessesBackendDispatch:
    """Tests for Experiment._connect_input_processes() backend dispatch."""

    @patch.object(Experiment, "_connect_hardware_input")
    @patch.object(Experiment, "_connect_simulator_input")
    def test_connect_input_processes_dispatches_to_hardware(
        self, mock_sim_input, mock_hw_input
    ):
        """Test _connect_input_processes dispatches to hardware path for HardwareBackend."""
        # Set up experiment with hardware backend
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = HardwareBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Call method
        input_spike_data = {"neuron_0": [5, 10]}
        experiment._connect_input_processes(input_spike_data)

        # Verify hardware path was called
        mock_hw_input.assert_called_once()
        mock_sim_input.assert_not_called()

    @patch.object(Experiment, "_connect_hardware_input")
    @patch.object(Experiment, "_connect_simulator_input")
    def test_connect_input_processes_dispatches_to_simulator(
        self, mock_sim_input, mock_hw_input
    ):
        """Test _connect_input_processes dispatches to simulator path for SimulatorBackend."""
        # Set up experiment with simulator backend
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Call method
        input_spike_data = {"neuron_0": [5, 10]}
        experiment._connect_input_processes(input_spike_data)

        # Verify simulator path was called
        mock_sim_input.assert_called_once()
        mock_hw_input.assert_not_called()

    def test_connect_input_processes_warns_on_no_valid_targets(self):
        """Test _connect_input_processes warns when no valid targets found."""
        graph = nx.DiGraph()
        graph.graph["components"] = {"lif_cell": {"type": "iafCell", "attributes": {}}}
        graph.add_node("neuron_0", component="lif_cell")

        config = Configuration(simulation_time=0.01, timestep=0.001)
        network = Network(graph=graph, config=config)
        backend = SimulatorBackend(config)
        experiment = Experiment(network=network, backend=backend, config=config)

        # Input with non-existent target
        input_spike_data = {"invalid_neuron": [5, 10]}

        # Should log warning and return without creating processes
        with patch("neuroml2loihi.experiments.experiment.logger") as mock_logger:
            experiment._connect_input_processes(input_spike_data)
            mock_logger.warning.assert_called_with(
                "No valid input targets found in network"
            )
