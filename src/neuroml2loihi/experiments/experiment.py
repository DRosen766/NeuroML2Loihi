"""Experiment class for orchestrating network execution."""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from neuroml2loihi.backends.base import Backend
from neuroml2loihi.exceptions import ArtifactError, RunError
from neuroml2loihi.ir.config import Configuration, OutputFileSpec
from neuroml2loihi.networks.network import Network

logger = logging.getLogger(__name__)

#: ``np.trapz`` was renamed to ``np.trapezoid`` in NumPy 2.0 (the old name was
#: removed). Resolve whichever exists so we support numpy>=1.23 and numpy>=2.0.
_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


class Experiment:
    """Orchestrates execution of neural network models on specified backends.

    The Experiment class ties together a Network, Backend, and Configuration
    to run experiments and persist artifacts to disk in a standardized format.
    """

    #: Neuron parameters that must be integer-valued on hardware.
    HARDWARE_INTEGER_NEURON_PARAMS: frozenset[str] = frozenset(
        {"vth", "du", "dv", "bias_mant", "bias_exp", "refractory_period"}
    )

    def __init__(
        self,
        network: Network,
        backend: Backend,
        config: Configuration,
        power_metrics: list[str] | None = None,
        memory_metrics: list[str] | None = None,
    ) -> None:
        """Initialize experiment with network, backend, and configuration.

        Args:
            network: The assembled network to execute.
            backend: The backend (Simulator or Hardware) to run on.
            config: Runtime configuration and simulation settings.
            power_metrics: List of power metric names to collect during hardware
                execution (e.g. ``["total_power", "vdd_power"]``).  Only valid
                when using ``HardwareBackend``.  Supported values:
                ``time_stamp``, ``vdd_power``, ``vddm_power``, ``vddio_power``,
                ``total_power``, ``static_vdd_power``, ``static_vddm_power``,
                ``static_vddio_power``, ``static_total_power``,
                ``num_alloc_chips``, ``num_available_chips``.
            memory_metrics: List of memory-utilisation metric names to collect
                during hardware execution (e.g. ``["total_mpds"]``).  Only valid
                when using ``HardwareBackend``.  Supported values:
                ``chip_idx``, ``core_idx``, ``small_mpds``, ``large_mpds``,
                ``total_mpds``.
        """
        self.network = network
        self.backend = backend
        self.config = config
        self.power_metrics: list[str] = (
            list(power_metrics) if power_metrics is not None else []
        )
        self.memory_metrics: list[str] = (
            list(memory_metrics) if memory_metrics is not None else []
        )
        # Auto-include time_stamp whenever any *_power metric is requested;
        # the energy calculation needs it to integrate power over time.
        if (
            any(m.endswith("_power") for m in self.power_metrics)
            and "time_stamp" not in self.power_metrics
        ):
            self.power_metrics.insert(0, "time_stamp")
        self._results: dict[str, Any] | None = None
        self._input_source: Any | None = None  # Lava input source (SourceRingBuffer)
        self._input_adapter: Any | None = None  # PyToNxAdapter (hardware only)
        self._power_logger: Any | None = None  # Loihi2Power profiler (hardware only)
        self._memory_logger: Any | None = None  # Loihi2Memory profiler (hardware only)

        seed = config.get_parameter("seed") if hasattr(config, "get_parameter") else None
        if seed is not None:
            np.random.seed(int(seed))
            logger.info(f"Applied np.random.seed({int(seed)}) from config")

        logger.info(f"Initialized Experiment with {type(backend).__name__} backend")

    def execute(self) -> dict[str, Any]:
        """Run experiment with provided configurations.

        Returns:
            Dictionary containing run results including:
                - metadata: experiment metadata (timestamps, config, etc.)
                - spikes: spike train data from monitors/receivers
                - states: state traces from monitors

        Raises:
            RunError: If execution fails.
        """
        logger.info("Starting experiment execution")

        try:
            # Execute with Lava integration
            results = self._execute_lava()
            self._results = results
            self._log_results_summary(results)

            logger.info("Experiment execution completed successfully")
            return results

        except Exception as e:
            raise RunError(f"Experiment execution failed: {e}") from e

    def _log_results_summary(self, results: dict[str, Any]) -> None:
        """Log compact diagnostics for spikes and voltages in run results."""
        spikes = results.get("spikes", {}) if isinstance(results, dict) else {}
        states = results.get("states", {}) if isinstance(results, dict) else {}

        neuron_ids = spikes.get("neuron_ids", []) if isinstance(spikes, dict) else []
        timestamps = spikes.get("timestamps", []) if isinstance(spikes, dict) else []
        if neuron_ids and timestamps:
            unique_neurons = len(set(neuron_ids))
            logger.info(
                "Spike summary: events=%d active_neurons=%d first_t=%.6gs last_t=%.6gs",
                len(neuron_ids),
                unique_neurons,
                float(np.min(timestamps)),
                float(np.max(timestamps)),
            )
        else:
            logger.info("Spike summary: no spike events recorded")

        voltage = states.get("voltage", []) if isinstance(states, dict) else []
        voltage_array = np.asarray(voltage, dtype=float)
        if voltage_array.ndim == 2 and voltage_array.size > 0:
            logger.info(
                "Voltage summary: shape=%s min=%.6g max=%.6g mean=%.6g std=%.6g",
                voltage_array.shape,
                float(np.min(voltage_array)),
                float(np.max(voltage_array)),
                float(np.mean(voltage_array)),
                float(np.std(voltage_array)),
            )
        else:
            logger.info("Voltage summary: no voltage traces recorded")

    def _execute_lava(self) -> dict[str, Any]:
        """Execute network using Lava framework.

        Creates input processes, connects them to the network, sets up recording
        mechanisms, compiles and runs the network on the specified backend.

        Returns:
            Dictionary containing execution results with spike and state data.

        Raises:
            RunError: If Lava execution fails.
        """
        # Import Lava components
        from lava.magma.core.run_conditions import RunSteps

        # Step 1: Create input processes based on .nml inputList
        input_spike_data = self._create_input_processes()

        # Step 2: Connect input processes to Network's input_process
        if input_spike_data and self.network.input_process is not None:
            self._connect_input_processes(input_spike_data)

        # Step 3: Set up recording mechanisms
        spike_recorder, voltage_recorder = self._setup_recording()

        # Step 4: Compile and execute
        try:
            # Get backend configuration
            # For hardware backend, pass callback functions for StateProbes
            from neuroml2loihi.backends.hardware import HardwareBackend

            if isinstance(self.backend, HardwareBackend):
                self._validate_hardware_integer_neuron_params()

                # Hardware backend: pass StateProbe objects as callbacks
                probe_objects = [probe for _, probe in spike_recorder]
                voltage_probe_objects = (
                    voltage_recorder if isinstance(voltage_recorder, list) else []
                )
                callback_fxs = probe_objects + voltage_probe_objects

                # Add hardware profilers (power / memory) if requested. Both are
                # NxSdkCallbackFx instances appended to the probe callbacks so a
                # run can profile energy and memory utilisation simultaneously.
                if self.power_metrics or self.memory_metrics:
                    from lava.utils import loihi2_profiler

                if self.power_metrics:
                    num_steps = self.config.num_steps
                    self._power_logger = loihi2_profiler.Loihi2Power(
                        num_steps=num_steps
                    )
                    callback_fxs = callback_fxs + [self._power_logger]
                    logger.info(
                        "Running hw with energy profiling for metrics: "
                        f"{self.power_metrics}"
                    )

                if self.memory_metrics:
                    self._memory_logger = loihi2_profiler.Loihi2Memory()
                    callback_fxs = callback_fxs + [self._memory_logger]
                    logger.info(
                        "Running hw with memory profiling for metrics: "
                        f"{self.memory_metrics}"
                    )

                run_config = self.backend.backend(callback_fxs=callback_fxs)
                logger.debug(
                    f"Hardware backend: configured with {len(callback_fxs)} probe callbacks"
                )
            else:
                # Simulator backend: no callbacks needed
                run_config = self.backend.backend()

            # Calculate number of timesteps
            num_steps = self.config.num_steps
            logger.info(
                f"Running for {num_steps} steps "
                f"({self.config.simulation_time}s @ {self.config.timestep}s/step)"
            )

            # Run the network
            self.network.neuron_process.run(
                condition=RunSteps(num_steps=num_steps), run_cfg=run_config
            )
            logger.debug(
                f"Network execution completed on {type(self.backend).__name__}"
            )

            # Step 5: Collect results
            results = self._collect_results(spike_recorder, voltage_recorder)

            # Stop all processes
            self.network.neuron_process.stop()
            logger.debug("Stopped all Lava processes")

            return results

        except Exception as e:
            # Ensure processes are stopped even on error
            try:
                if self.network.neuron_process is not None:
                    self.network.neuron_process.stop()
            except Exception:
                pass
            raise RunError(f"Lava execution failed: {e}") from e

    def _validate_hardware_integer_neuron_params(self) -> None:
        """Validate integer-only neuron parameters before hardware execution.

        Raises:
            RunError: If an integer-only parameter has a fractional value.
        """
        if not self.network._node_list:
            return

        first_node = self.network._node_list[0]
        process_info = self.network._processes.get(first_node, {})
        params = process_info.get("custom_params", {}) or {}

        invalid_params: list[tuple[str, Any]] = []
        for name in self.HARDWARE_INTEGER_NEURON_PARAMS:
            if name not in params:
                continue
            value = params[name]
            if isinstance(value, (int, np.integer)):
                continue
            if isinstance(value, (float, np.floating)) and float(value).is_integer():
                continue
            invalid_params.append((name, value))

        if invalid_params:
            details = ", ".join(f"{k}={v}" for k, v in invalid_params)
            raise RunError(
                "Hardware backend requires integer-valued neuron parameters; "
                f"found non-integer values: {details}. "
                "For LIF decay constants, convert fractions to Loihi fixed-point "
                "integers (value * 2**12)."
            )

    def _create_input_processes(self) -> dict[str, Any] | None:
        """Create input processes from NeuroML inputList.

        Parses the graph's inputList to create spike patterns for input neurons.
        For PulseGenerator inputs, creates spike trains based on timing parameters.

        Returns:
            Dictionary mapping input target neurons to spike data, or None if no inputs.
        """
        if "inputs" not in self.network.graph.graph:
            logger.info("No inputs in graph, skipping input process creation")
            return None

        inputs = self.network.graph.graph.get("inputs", [])
        if not inputs:
            logger.info("Empty inputList, skipping input process creation")
            return None

        components = self.network.graph.graph.get("components", {})
        input_spike_data = {}

        # Calculate total timesteps
        num_steps = self.config.num_steps

        for inp in inputs:
            target = inp.get("target")
            component_id = inp.get("component")

            if not target or not component_id:
                logger.warning(f"Input missing target or component: {inp}")
                continue

            # Get component definition
            if component_id not in components:
                logger.warning(f"Input component '{component_id}' not found")
                continue

            component_def = components[component_id]
            component_type = component_def.get("type")

            # Create spike pattern based on component type
            if component_type == "pulseGenerator":
                # Extract timing parameters
                attrs = component_def.get("attributes", {})
                delay = self._parse_time(attrs.get("delay", "0ms"))
                duration = self._parse_time(attrs.get("duration", "0ms"))
                # LEMS may override the NML's hardcoded pulse duration so the
                # stimulus fires for the full simulation length (used by the
                # recording-length benchmarks where the NML's 300 ms default
                # would otherwise leave the network unstimulated past 300 ms).
                duration_override = self.config.parameters.get(
                    "input_duration_seconds"
                )
                if duration_override is not None:
                    duration = float(duration_override)

                # Convert to timesteps
                delay_steps = int(delay / self.config.timestep)
                duration_steps = int(duration / self.config.timestep)

                # Create spike pattern: spikes during pulse duration
                spike_times = []
                for t in range(
                    delay_steps, min(delay_steps + duration_steps, num_steps)
                ):
                    spike_times.append(t)

                input_spike_data[target] = spike_times
                logger.debug(
                    f"Created input for {target}: {len(spike_times)} spikes "
                    f"from step {delay_steps} to {delay_steps + duration_steps}"
                )
            else:
                logger.warning(
                    f"Unsupported input component type '{component_type}' for {target}"
                )

        if input_spike_data:
            logger.info(
                f"Created input spike patterns for {len(input_spike_data)} targets"
            )
        return input_spike_data if input_spike_data else None

    def _parse_time(self, time_str: str) -> float:
        """Parse time string with units to seconds.

        Args:
            time_str: Time string like "50ms", "1s", "100us"

        Returns:
            Time value in seconds.
        """
        if isinstance(time_str, (int, float)):  # NOQA: UP038
            return float(time_str)

        time_str = time_str.strip()
        # Extract numeric value and unit
        match = re.match(r"([+-]?[0-9]*\.?[0-9]+)\s*([a-zA-Z]+)?", time_str)
        if not match:
            logger.warning(f"Could not parse time '{time_str}', using 0.0")
            return 0.0

        value = float(match.group(1))
        unit = match.group(2) if match.group(2) else "s"

        # Convert to seconds
        unit_map = {
            "s": 1.0,
            "ms": 1e-3,
            "us": 1e-6,
            "ns": 1e-9,
        }

        multiplier = unit_map.get(unit.lower(), 1.0)
        return value * multiplier

    def _connect_input_processes(self, input_spike_data: dict[str, Any]) -> None:
        """Connect input spike sources to Network's input_process.

        Creates backend-specific input processes:
        - Hardware: SourceRingBuffer + PyToNxAdapter + Dense
        - Simulator: SourceRingBuffer + Dense

        Args:
            input_spike_data: Dictionary mapping target neurons to spike times.
        """
        from neuroml2loihi.backends.hardware import HardwareBackend

        # Get target neuron indices
        target_indices = []
        for target in input_spike_data.keys():
            if target in self.network._node_to_idx:
                target_indices.append(self.network._node_to_idx[target])

        if not target_indices:
            logger.warning("No valid input targets found in network")
            return

        num_steps = self.config.num_steps
        num_inputs = len(input_spike_data)

        # Check backend type and create appropriate input processes
        if isinstance(self.backend, HardwareBackend):
            # Hardware backend: use RingBuffer + PyToNxAdapter pattern
            self._connect_hardware_input(input_spike_data, num_inputs, num_steps)
        else:
            # Simulator backend: use SourceRingBuffer pattern
            self._connect_simulator_input(input_spike_data, num_inputs, num_steps)

    def _build_spike_raster(
        self, input_spike_data: dict[str, Any], num_inputs: int, num_steps: int
    ) -> np.ndarray:
        """Build spike raster array from input spike data.

        Args:
            input_spike_data: Dictionary mapping target neurons to spike times.
            num_inputs: Number of input neurons.
            num_steps: Number of timesteps.

        Returns:
            Spike raster array of shape (num_inputs, num_steps) with dtype int32.
        """
        spike_pattern = np.zeros((num_inputs, num_steps), dtype=np.int32)

        for i, (target, spike_times) in enumerate(input_spike_data.items()):  # NOQA: B007
            for t in spike_times:
                if 0 <= t < num_steps:
                    spike_pattern[i, t] = 1

        return spike_pattern

    def _get_input_weights(self, num_inputs: int) -> np.ndarray:
        """Get input weight matrix from network or create default identity matrix.

        Args:
            num_inputs: Number of input neurons.

        Returns:
            Weight matrix for input connections.
        """
        def _to_int_weights(raw_weights: Any) -> np.ndarray:
            # Lava Dense stores data in `weights.init`; tests often use ndarrays.
            candidate = getattr(raw_weights, "init", raw_weights)
            return np.rint(np.asarray(candidate)).astype(np.int32)

        if self.network.input_process is not None:
            # Try to extract weights from existing input_process
            # Note: input_process should be a Dense process with weights
            if hasattr(self.network.input_process, "weights"):
                # Public attribute
                return _to_int_weights(self.network.input_process.weights)
            elif hasattr(self.network.input_process, "_weights"):
                # Private attribute (fallback for compatibility)
                logger.debug("Using private _weights attribute from input_process")
                return _to_int_weights(self.network.input_process._weights)
            else:
                logger.warning(
                    "input_process has no weights attribute, using identity matrix"
                )
                return np.eye(num_inputs, dtype=np.int32)
        else:
            # Default to identity matrix if no input_process
            logger.debug("No input_process found, using identity weights")
            return np.eye(num_inputs, dtype=np.int32)

    def _connect_hardware_input(
        self, input_spike_data: dict[str, Any], num_inputs: int, num_steps: int
    ) -> None:
        """Connect input for hardware backend using RingBuffer + PyToNxAdapter.

        Args:
            input_spike_data: Dictionary mapping target neurons to spike times.
            num_inputs: Number of input neurons.
            num_steps: Number of timesteps.
        """
        from lava.proc.embedded_io.spike import PyToNxAdapter
        from lava.proc.io.source import RingBuffer as SourceRingBuffer

        # Build spike raster
        spike_pattern = self._build_spike_raster(
            input_spike_data, num_inputs, num_steps
        )
        logger.debug(f"Hardware input spikes shape: {spike_pattern.shape}")

        # Create RingBuffer source (emits spikes from the time raster)
        inp = SourceRingBuffer(data=spike_pattern)

        # Create PyToNxAdapter for hardware compatibility
        py2nx = PyToNxAdapter(shape=(num_inputs,))

        # Connect: RingBuffer -> PyToNxAdapter
        inp.s_out.connect(py2nx.inp)

        # Store reference to input source
        self._input_source = inp
        self._input_adapter = py2nx

        # Connect to network's input process
        if self.network.input_process is not None:
            py2nx.out.connect(self.network.input_process.s_in)
            logger.info(
                f"Connected {num_inputs} hardware input sources via PyToNxAdapter"
            )
        else:
            logger.warning("Network has no input_process to connect input to")

    def _connect_simulator_input(
        self, input_spike_data: dict[str, Any], num_inputs: int, num_steps: int
    ) -> None:
        """Connect input for simulator backend using SourceRingBuffer.

        Args:
            input_spike_data: Dictionary mapping target neurons to spike times.
            num_inputs: Number of input neurons.
            num_steps: Number of timesteps.
        """
        from lava.proc.io.source import RingBuffer as SourceRingBuffer

        # Build spike raster from pulse timing data
        spike_pattern = self._build_spike_raster(
            input_spike_data, num_inputs, num_steps
        )
        logger.debug(f"Simulator input spikes shape: {spike_pattern.shape}")

        # Create RingBuffer source
        inp = SourceRingBuffer(data=spike_pattern)

        # Store reference to input source
        self._input_source = inp

        # Connect directly to network's input Dense process
        if self.network.input_process is not None:
            inp.s_out.connect(self.network.input_process.s_in)
            logger.info(
                f"Connected {num_inputs} simulator input sources via SourceRingBuffer"
            )
        else:
            logger.warning("Network has no input_process to connect to")

    def _setup_recording(self) -> tuple[Any, Any]:
        """Set up recording mechanisms for spikes and states.

        Creates Monitor processes for simulator backend.
        For hardware backend, creates Receiver processes with Dense connections
        following the hardware-compatible Dense->Receiver pattern.

        Returns:
            Tuple of (spike_recorder, voltage_recorder) processes.
            For simulator: both are Monitor processes
            For hardware: both are Receiver processes connected via Dense
        """
        from neuroml2loihi.backends.hardware import HardwareBackend

        if isinstance(self.backend, HardwareBackend):
            # Hardware backend: use Dense->Receiver pattern
            return self._setup_hardware_recording()
        else:
            # Simulator backend: use Monitor processes
            return self._setup_simulator_recording()

    def _resolve_quantity(self, quantity: str) -> tuple[str, int | None]:
        """Resolve a LEMS OutputColumn ``quantity`` path to a network neuron index.

        The neuron name is the first ``/``-separated segment of the quantity.
        Resolution tries an exact match in ``network._node_to_idx`` first, then
        falls back to a ``startswith`` match (so a column with ``quantity="Pop/0/.../v"``
        resolves to ``"Pop[0]"`` etc.).

        Returns:
            Tuple ``(neuron_name, neuron_idx_or_None)``. ``neuron_idx`` is ``None``
            if the name cannot be resolved against the assembled network.
        """
        neuron_name = quantity.split("/")[0]
        node_to_idx = self.network._node_to_idx
        if neuron_name in node_to_idx:
            return neuron_name, node_to_idx[neuron_name]
        for node_name, idx in node_to_idx.items():
            if node_name.startswith(neuron_name):
                return neuron_name, idx
        return neuron_name, None

    def _resolve_spec_columns(
        self, spec: OutputFileSpec
    ) -> list[tuple[dict[str, str], str, int | None]]:
        """Resolve every column of an OutputFileSpec to a network neuron index.

        Returns a list parallel to ``spec.columns`` of
        ``(column_dict, neuron_name, neuron_idx_or_None)`` tuples preserving
        column order. Logs a warning per unresolved column.
        """
        resolved: list[tuple[dict[str, str], str, int | None]] = []
        for col in spec.columns:
            quantity = col.get("quantity", "")
            name, idx = self._resolve_quantity(quantity)
            if idx is None:
                logger.warning(
                    "OutputFile id=%r column id=%r quantity=%r: neuron %r not "
                    "found in network",
                    spec.id,
                    col.get("id", ""),
                    quantity,
                    name,
                )
            resolved.append((col, name, idx))
        return resolved

    def _setup_simulator_recording(self) -> tuple[Any, Any]:
        """Set up recording for the simulator backend.

        Spikes: per-neuron Dense → Receiver → Monitor chain, one per unique
        neuron in ``config.spike_output_file()``. If no spike OutputFile is
        configured, no spike recorders are created.
        Voltage: a single Monitor over the full ``neuron_process.v`` Var
        (over-recording here is intentional — the .dat write step filters
        columns via ``voltage_output_files()``).

        Returns:
            ``(spike_recorders, voltage_monitor)`` where ``spike_recorders`` is
            a list of ``(neuron_idx, Monitor)`` tuples (possibly empty).
        """
        from lava.proc.dense.process import Dense
        from lava.proc.monitor.process import Monitor
        from lava.proc.receiver.process import Receiver

        num_steps = self.config.num_steps
        num_neurons = len(self.network._node_list)

        spike_recorders = self._build_per_neuron_spike_recorders(
            num_neurons=num_neurons,
            make_recorder=lambda receiver: self._monitor_receiver_payload(
                Monitor(), receiver, num_steps
            ),
            dense_cls=Dense,
            receiver_cls=Receiver,
        )

        voltage_monitor = Monitor()
        voltage_monitor.probe(target=self.network.neuron_process.v, num_steps=num_steps)
        logger.debug("Connected voltage monitor to neuron.v (full process state)")

        return spike_recorders, voltage_monitor

    @staticmethod
    def _monitor_receiver_payload(monitor: Any, receiver: Any, num_steps: int) -> Any:
        """Probe a Receiver's payload Var with a Monitor and return the Monitor."""
        monitor.probe(target=receiver.payload, num_steps=num_steps)
        return monitor

    def _setup_hardware_recording(self) -> tuple[Any, Any]:
        """Set up recording for the hardware backend.

        Spikes: per-neuron Dense → Receiver → StateProbe chain, one per unique
        neuron in ``config.spike_output_file()``. If no spike OutputFile is
        configured, no spike probes are created.
        Voltage: a single StateProbe over the full ``neuron_process.v`` Var
        (over-recording here is intentional — the .dat write step filters
        columns via ``voltage_output_files()``).

        Returns:
            ``(spike_probes, voltage_probes)`` where ``spike_probes`` is a list
            of ``(neuron_idx, StateProbe)`` tuples (possibly empty) and
            ``voltage_probes`` is a list with at most one StateProbe over ``v``.
        """
        from lava.proc.dense.process import Dense
        from lava.proc.receiver.process import Receiver
        from lava.utils.loihi2_state_probes import StateProbe

        num_neurons = len(self.network._node_list)

        spike_probes = self._build_per_neuron_spike_recorders(
            num_neurons=num_neurons,
            make_recorder=lambda receiver: StateProbe(receiver.payload),
            dense_cls=Dense,
            receiver_cls=Receiver,
        )

        voltage_probes: list[Any] = []
        try:
            voltage_probes.append(StateProbe(self.network.neuron_process.v))
            logger.info("Hardware voltage StateProbe attached to neuron.v (full process state)")
        except Exception as e:
            logger.warning(
                "Hardware voltage probe setup failed; continuing with spikes only: %s",
                e,
            )

        return spike_probes, voltage_probes

    def _build_per_neuron_spike_recorders(
        self,
        *,
        num_neurons: int,
        make_recorder: Any,
        dense_cls: Any,
        receiver_cls: Any,
    ) -> list[tuple[int, Any]]:
        """Build per-neuron spike recorders driven by ``config.spike_output_file()``.

        For each unique resolved neuron index, creates a ``Dense`` (1-hot row) →
        ``Receiver`` chain on ``neuron_process.s_out`` and attaches a recorder
        (Monitor for sim, StateProbe for hardware) via ``make_recorder``.

        Args:
            num_neurons: Total neuron count (Dense weight-matrix dim).
            make_recorder: Callable ``(receiver) -> recorder`` that builds the
                backend-appropriate recorder over ``receiver.payload``.
            dense_cls: Lava ``Dense`` class.
            receiver_cls: Lava ``Receiver`` class.

        Returns:
            List of ``(neuron_idx, recorder)`` tuples in spike OutputFile column
            order. Empty list if no spike OutputFile is configured or if no
            column resolves to a network neuron.
        """
        spike_spec = self.config.spike_output_file()
        if spike_spec is None:
            logger.info(
                "No <OutputFile id='spikes'> in LEMS config — no spike recorders created"
            )
            return []

        recorders: list[tuple[int, Any]] = []
        seen_indices: set[int] = set()
        for _col, name, idx in self._resolve_spec_columns(spike_spec):
            if idx is None:
                continue
            if idx in seen_indices:
                continue
            seen_indices.add(idx)

            receiver = receiver_cls(shape=(num_neurons,))
            weights = np.zeros((num_neurons, num_neurons), dtype=np.int32)
            weights[idx][idx] = 1
            recv_dense = dense_cls(weights=weights)
            recv_dense.a_out.connect(receiver.a_in)
            self.network.neuron_process.s_out.connect(recv_dense.s_in)

            recorder = make_recorder(receiver)
            recorders.append((idx, recorder))
            logger.debug(
                "Created spike recorder for neuron %r (idx=%d)", name, idx
            )

        logger.info(
            "Spike recorder setup complete: %d recorders for OutputFile id=%r",
            len(recorders),
            spike_spec.id,
        )
        return recorders

    def _collect_results(
        self, spike_recorder: Any, voltage_recorder: Any
    ) -> dict[str, Any]:
        """Collect results from recorders and format into standardized structure.

        Handles both Monitor processes (simulator backend) and Receiver processes
        (hardware backend), providing a unified interface for result collection.

        Args:
            spike_recorder: Monitor or Receiver attached to spike output.
            voltage_recorder: Monitor or Receiver attached to voltage state.

        Returns:
            Dictionary containing metadata, spikes, and states.
        """
        # Get basic metadata
        metadata = {
            "timestamp": datetime.now().isoformat(),
            "backend": type(self.backend).__name__,
            "config": self.config.to_dict(),
            "network_info": {
                "num_nodes": (
                    self.network.graph.number_of_nodes()
                    if isinstance(self.network.graph, nx.DiGraph)
                    else 0
                ),
                "num_edges": (
                    self.network.graph.number_of_edges()
                    if isinstance(self.network.graph, nx.DiGraph)
                    else 0
                ),
            },
        }

        # Determine recorder type and extract data accordingly
        recorder_type = type(spike_recorder).__name__
        logger.debug(f"Collecting results from {recorder_type} recorders")

        # Extract spike data
        spikes = self._extract_spike_data(spike_recorder)

        # Extract voltage data
        states = self._extract_voltage_data(voltage_recorder)

        results = {
            "metadata": metadata,
            "spikes": spikes,
            "states": states,
        }

        # Collect power data if power logger is active (hardware only)
        if self._power_logger is not None:
            power_data = self._collect_power_data()
            if power_data:
                results["power"] = power_data
                logger.info(
                    f"Collected power data for metrics: {list(power_data.keys())}"
                )
                energy = self._compute_energy(power_data)
                if energy:
                    results["energy"] = energy
                    logger.info(
                        "Computed energy over %.6f s: %s",
                        energy.get("duration_s", float("nan")),
                        {k: v for k, v in energy.items() if k.endswith("_j")},
                    )

        # Collect memory utilisation data if memory logger is active (hardware only)
        if self._memory_logger is not None:
            memory_data = self._collect_memory_data()
            if memory_data:
                results["memory"] = memory_data
                logger.info(
                    f"Collected memory data for metrics: {list(memory_data.keys())}"
                )
                summary = self._summarize_memory(memory_data)
                if summary:
                    results["memory_summary"] = summary
                    logger.info(
                        "Memory utilisation across %d cores: "
                        "total_mpds mean=%.4f max=%.4f",
                        summary.get("num_cores", 0),
                        summary.get("total_mpds_mean", float("nan")),
                        summary.get("total_mpds_max", float("nan")),
                    )

        return results

    @staticmethod
    def _collect_profiler_metrics(
        metrics: list[str], profiler: Any, kind: str
    ) -> dict[str, Any]:
        """Read a list of metrics off a profiler into a JSON-serialisable dict.

        Args:
            metrics: Metric names to read.
            profiler: Profiler object exposing each metric as an attribute.
            kind: Label ("power"/"memory") used in log messages.

        Returns:
            Dictionary mapping metric name to its value; numpy arrays are
            converted to plain Python lists via ``tolist()``. Metrics missing
            from the profiler are skipped with a warning.
        """
        collected: dict[str, Any] = {}
        for metric in metrics:
            try:
                value = getattr(profiler, metric)
                collected[metric] = (
                    value.tolist() if hasattr(value, "tolist") else value
                )
                logger.debug("Collected %s metric '%s'", kind, metric)
            except AttributeError:
                logger.warning(
                    "%s metric '%s' not available from profiler, skipping",
                    kind.capitalize(),
                    metric,
                )
        return collected

    def _collect_power_data(self) -> dict[str, Any]:
        """Collect power measurement data from the Loihi2Power profiler.

        Reads each metric listed in ``config.power_metrics`` from the profiler
        and converts numpy arrays to plain Python lists for JSON serialisation.

        Returns:
            Dictionary mapping metric name to its recorded value (list or scalar).
        """
        return self._collect_profiler_metrics(
            self.power_metrics, self._power_logger, "power"
        )

    #: Loihi2Power emits ``time_stamp`` in microseconds; convert to seconds
    #: before integrating so energies come out in joules.
    POWER_TIMESTAMP_TO_SECONDS: float = 1e-6

    def _compute_energy(self, power_data: dict[str, Any]) -> dict[str, float]:
        """Integrate each ``*_power`` series against ``time_stamp`` to get energy.

        Uses the trapezoidal rule (``np.trapezoid``/``np.trapz``) so unevenly-spaced samples
        from the Loihi2 profiler are handled correctly. ``time_stamp`` from
        the profiler is in microseconds and is rescaled to seconds via
        ``POWER_TIMESTAMP_TO_SECONDS`` before integration; ``*_power`` is
        in watts, so the integral has units of joules.

        For each power metric ``X_power`` in ``power_data``, emits
        ``X_energy_j`` (integral) and ``X_mean_w`` (time-weighted mean
        ``= energy / duration``). Also emits ``duration_s``, the span of
        the timestamp axis. Returns an empty dict if no integration is
        possible (missing/short ``time_stamp``, no ``*_power`` metrics).

        Args:
            power_data: Dict from ``_collect_power_data`` — must include a
                ``time_stamp`` array and at least one ``*_power`` array of
                matching length to produce any output.

        Returns:
            Dict of scalar energy/mean-power values, JSON-serialisable.
        """
        ts = power_data.get("time_stamp")
        if not isinstance(ts, list) or len(ts) < 2:
            logger.debug("Skipping energy calc: time_stamp missing or too short")
            return {}
        try:
            t = np.asarray(ts, dtype=float) * self.POWER_TIMESTAMP_TO_SECONDS
        except (TypeError, ValueError):
            logger.warning("Skipping energy calc: time_stamp not numeric")
            return {}
        duration = float(t[-1] - t[0])
        if duration <= 0:
            logger.warning("Skipping energy calc: non-positive duration %.6g", duration)
            return {}

        energy: dict[str, float] = {"duration_s": duration}
        for metric, value in power_data.items():
            if not metric.endswith("_power") or not isinstance(value, list):
                continue
            if len(value) != len(t):
                logger.warning(
                    "Skipping energy for '%s': length %d != time_stamp length %d",
                    metric,
                    len(value),
                    len(t),
                )
                continue
            try:
                p = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                logger.warning("Skipping energy for '%s': non-numeric samples", metric)
                continue
            joules = float(_trapezoid(p, t))
            base = metric[: -len("_power")]
            energy[f"{base}_energy_j"] = joules
            energy[f"{base}_mean_w"] = joules / duration
        return energy

    def _collect_memory_data(self) -> dict[str, Any]:
        """Collect memory-utilisation data from the Loihi2Memory profiler.

        Reads each metric listed in ``config.memory_metrics`` from the profiler
        and converts numpy arrays to plain Python lists for JSON serialisation.
        Each ``*_mpds`` metric is a per-core array aligned with ``chip_idx`` /
        ``core_idx``.

        Returns:
            Dictionary mapping metric name to its recorded per-core value list.
        """
        return self._collect_profiler_metrics(
            self.memory_metrics, self._memory_logger, "memory"
        )

    def _summarize_memory(self, memory_data: dict[str, Any]) -> dict[str, float]:
        """Reduce per-core memory-utilisation arrays to scalar summary stats.

        For each ``*_mpds`` metric (SRAM utilisation ratio per core), emits
        ``X_mpds_mean``, ``X_mpds_max`` and ``X_mpds_min`` across all cores.
        Also emits ``num_cores``, the number of cores reported. Index metrics
        (``chip_idx`` / ``core_idx``) are ignored. Returns an empty dict when no
        ``*_mpds`` arrays are present.

        Args:
            memory_data: Dict from ``_collect_memory_data``.

        Returns:
            Dict of scalar utilisation statistics, JSON-serialisable.
        """
        summary: dict[str, float] = {}
        num_cores = 0
        for metric, value in memory_data.items():
            if metric.endswith("_mpds") and isinstance(value, list):
                num_cores = max(num_cores, len(value))
        if not num_cores:
            return {}
        summary["num_cores"] = num_cores
        for metric, value in memory_data.items():
            if not metric.endswith("_mpds") or not isinstance(value, list) or not value:
                continue
            try:
                arr = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                logger.warning(
                    "Skipping memory summary for '%s': non-numeric samples", metric
                )
                continue
            summary[f"{metric}_mean"] = float(np.mean(arr))
            summary[f"{metric}_max"] = float(np.max(arr))
            summary[f"{metric}_min"] = float(np.min(arr))
        return summary

    def _extract_spike_data(self, spike_recorder: Any) -> dict[str, Any]:
        """Extract spike data from a per-neuron recorder list.

        Both backends now expose spike data as a list of ``(neuron_idx, recorder)``
        tuples — hardware uses ``StateProbe`` (read via ``.time_series``) and
        the simulator uses ``Monitor`` (read via ``.get_data()``). This method
        dispatches on the recorder's available attribute.

        Args:
            spike_recorder: List of ``(neuron_idx, recorder)`` tuples.

        Returns:
            Dictionary with ``neuron_ids`` and ``timestamps`` lists.
        """
        try:
            if not isinstance(spike_recorder, list):
                logger.warning(
                    "Spike recorder is not a list (got %s); returning empty",
                    type(spike_recorder).__name__,
                )
                return {"neuron_ids": [], "timestamps": []}

            neuron_ids: list[int] = []
            timestamps: list[float] = []
            for neuron_idx, recorder in spike_recorder:
                spike_train = self._read_spike_recorder_payload(recorder)
                if spike_train is None or spike_train.size == 0:
                    continue
                spike_times = np.where(spike_train.flatten() > 0)[0]
                for t in spike_times:
                    neuron_ids.append(int(neuron_idx))
                    timestamps.append(float(t * self.config.timestep))

            logger.debug(
                "Collected %d spike events from %d per-neuron recorders",
                len(neuron_ids),
                len(spike_recorder),
            )
            return {"neuron_ids": neuron_ids, "timestamps": timestamps}

        except Exception as e:
            logger.warning(f"Failed to collect spike data: {e}")
            return {"neuron_ids": [], "timestamps": []}

    @staticmethod
    def _read_spike_recorder_payload(recorder: Any) -> np.ndarray | None:
        """Return a flat 1D numpy array of recorded values for one neuron.

        Dispatches on the recorder type:
        - StateProbe (hardware): ``recorder.time_series`` is an ndarray.
        - Monitor (simulator): ``recorder.get_data()`` returns a nested dict
          ``{process_name: {var_name: ndarray}}``; we take the first array.
        """
        if hasattr(recorder, "time_series"):
            # StateProbe.time_series is an ndarray; reshape on it returns a
            # flat 1D view. Calling reshape directly preserves compatibility
            # with mocked StateProbe instances in tests.
            return recorder.time_series.reshape(-1)
        if hasattr(recorder, "get_data"):
            data = recorder.get_data()
            if isinstance(data, dict):
                for proc_value in data.values():
                    if isinstance(proc_value, dict):
                        for arr in proc_value.values():
                            return np.asarray(arr).reshape(-1)
                    else:
                        return np.asarray(proc_value).reshape(-1)
            elif isinstance(data, np.ndarray):
                return data.reshape(-1)
        return None

    def _extract_voltage_data(self, voltage_recorder: Any) -> dict[str, Any]:
        """Extract voltage data from Monitor or hardware probe list.

        Voltage is extracted for *all* neurons in the network; per-``OutputFile``
        neuron selection is applied later at the ``.dat`` write step
        (``_generate_dat_files``), not here. Over-recording at this stage is
        intentional so a single run can satisfy any subset of recording specs.

        Args:
            voltage_recorder: Monitor with voltage data (simulator), or hardware
                StateProbe list.

        Returns:
            Dictionary with voltage and current traces.
        """
        try:
            # Hardware backend: voltage recorder is a StateProbe list.
            if isinstance(voltage_recorder, list):
                if len(voltage_recorder) == 0:
                    logger.debug("Voltage recording not available (hardware backend)")
                    return {"voltage": [], "current": []}

                probe = voltage_recorder[0]
                probe_data = np.squeeze(np.asarray(probe.time_series))
                if probe_data.size == 0:
                    return {"voltage": [], "current": []}

                num_neurons = len(self.network._node_list)

                # Normalize to a numeric 2D matrix.
                if probe_data.ndim == 0:
                    # Single scalar value: wrap in shape (1,1) for uniform downstream handling.
                    numeric = np.array([[float(probe_data)]], dtype=float)
                elif probe_data.ndim == 1:
                    # StateProbe.post_run_callback concatenates per-neuron probe arrays
                    # along axis 0, producing a flat (N*T,) array where each neuron's
                    # T timesteps appear consecutively.  Reshape to (N, T) so downstream
                    # code can index by neuron_idx correctly.
                    if num_neurons > 0 and probe_data.size % num_neurons == 0:
                        T_inferred = probe_data.size // num_neurons
                        numeric = probe_data.astype(float, copy=False).reshape(
                            num_neurons, T_inferred
                        )
                        logger.debug(
                            "Reshaped 1D probe data %d → (%d neurons, %d steps)",
                            probe_data.size,
                            num_neurons,
                            T_inferred,
                        )
                    else:
                        numeric = probe_data.astype(float, copy=False).reshape(1, -1)
                elif probe_data.ndim == 2:
                    numeric = probe_data.astype(float, copy=False)
                else:
                    # Flatten higher-dimensional probe payloads conservatively.
                    numeric = probe_data.reshape(probe_data.shape[0], -1).astype(float)

                # Loihi hardware stores voltage with an internal 2^6 scaling factor;
                # divide here so downstream consumers operate on correctly-scaled values.
                numeric = numeric / (2**6)

                # Normalize to list with shape [num_neurons][num_timesteps]
                if numeric.ndim == 2:
                    # Lava probes can be either (timesteps, neurons) or
                    # (neurons, timesteps); normalize to neurons-first.
                    if num_neurons and numeric.shape[1] == num_neurons:
                        voltage_list = numeric.T.tolist()
                    elif num_neurons and numeric.shape[0] == num_neurons:
                        voltage_list = numeric.tolist()
                    else:
                        # Fall back to timesteps-first interpretation.
                        voltage_list = numeric.T.tolist()
                else:
                    voltage_list = []

                logger.info(
                    "Hardware voltage probe: raw shape=%s, orientation='%s', "
                    "result shape=[%d][%d], min=%.4g max=%.4g",
                    probe_data.shape,
                    (
                        "timesteps-first→transposed"
                        if num_neurons and numeric.shape[1] == num_neurons
                        else (
                            "neurons-first"
                            if num_neurons and numeric.shape[0] == num_neurons
                            else "fallback-transposed"
                        )
                    ),
                    len(voltage_list),
                    len(voltage_list[0]) if voltage_list else 0,
                    float(np.min(np.asarray(voltage_list))) if voltage_list else 0.0,
                    float(np.max(np.asarray(voltage_list))) if voltage_list else 0.0,
                )
                return {"voltage": voltage_list, "current": []}

            # Otherwise, it's a Monitor (simulator backend)
            voltage_data = voltage_recorder.get_data()

            # Handle both Monitor and Receiver data formats
            if isinstance(voltage_data, dict):
                # Monitor returns dict with variable name as key
                voltage_array = None

                # Try to find voltage data by common keys
                for key in voltage_data.keys():
                    if "v" in voltage_data[key]:
                        voltage_array = voltage_data[key]["v"]
                        break
                if voltage_array is None:
                    voltage_array = np.array([])
            else:
                # Direct array data
                voltage_array = voltage_data

            # Convert to list format for JSON serialization
            # Expected shape: (num_timesteps, num_neurons)
            if isinstance(voltage_array, np.ndarray) and len(voltage_array.shape) == 2:
                voltage_list = voltage_array.tolist()
                logger.debug(
                    "Collected voltage traces for %d timestep(s)",
                    len(voltage_list),
                )
            else:
                voltage_list = []

            return {
                "voltage": voltage_list,
                "current": [],  # Current monitoring can be added later
            }

        except Exception as e:
            logger.warning(f"Failed to collect voltage data: {e}")
            return {"voltage": [], "current": []}

    def save_artifacts(self, output_dir: str | Path | None = None) -> None:
        """Persist run results to disk in standardized format.

        Args:
            output_dir: Directory to save artifacts. If None, uses 'runs/'
                       in the current working directory with a timestamp.

        Raises:
            ArtifactError: If no results to save or saving fails.
        """
        if self._results is None:
            raise ArtifactError(
                "No results to save. Call execute() before save_artifacts()."
            )

        try:
            # Determine output directory
            if output_dir is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.output_dir = Path("runs") / f"run_{timestamp}"
            else:
                self.output_dir = Path(output_dir)

            # Create output directory
            self.output_dir.mkdir(parents=True, exist_ok=True)

            # Save metadata
            metadata_path = self.output_dir / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(self._results["metadata"], f, indent=2)

            # Save spikes
            spikes_path = self.output_dir / "spikes.json"
            with open(spikes_path, "w") as f:
                json.dump(self._results["spikes"], f, indent=2)

            # Save states
            states_path = self.output_dir / "states.json"
            with open(states_path, "w") as f:
                json.dump(self._results["states"], f, indent=2)

            # Save full results
            results_path = self.output_dir / "results.json"
            with open(results_path, "w") as f:
                json.dump(self._results, f, indent=2)

            # Generate .dat files if configured
            self._generate_dat_files(self.output_dir)

            # Generate power .dat file if power data was collected
            if self._results.get("power"):
                self._generate_power_dat_file(self.output_dir)

            # Persist scalar energy summary (joules + mean watts per rail)
            # alongside the raw power samples for easy downstream queries.
            if self._results.get("energy"):
                energy_path = self.output_dir / "energy.json"
                with open(energy_path, "w") as f:
                    json.dump(self._results["energy"], f, indent=2)

            # Generate memory .dat file if memory data was collected
            if self._results.get("memory"):
                self._generate_memory_dat_file(self.output_dir)

            # Persist scalar memory-utilisation summary (mean/max/min per rail)
            # alongside the raw per-core samples for easy downstream queries.
            if self._results.get("memory_summary"):
                memory_path = self.output_dir / "memory.json"
                with open(memory_path, "w") as f:
                    json.dump(self._results["memory_summary"], f, indent=2)

            logger.info(f"Artifacts saved to {self.output_dir}")

        except Exception as e:
            raise ArtifactError(f"Failed to save artifacts: {e}") from e

    def _generate_dat_files(self, output_dir: Path) -> None:
        """Generate one .dat file per <OutputFile> in ``config.output_files``.

        The OutputFile with ``id == "spikes"`` is written as a binary spike
        train (one column per OutputColumn, in spec order) sourced from the
        per-neuron spike recorders. All other OutputFiles are voltage column
        specs: their .dat files contain columns sliced from the always-full
        voltage recording, in the order the columns appear in the spec.

        Args:
            output_dir: Directory to save .dat files.
        """
        if not self.config.output_files:
            logger.debug("No output_files configured, skipping .dat file generation")
            return

        try:
            num_steps = self.config.num_steps
            for spec in self.config.output_files:
                resolved = self._resolve_spec_columns(spec)
                if not resolved:
                    logger.warning(
                        "OutputFile id=%r has no columns; skipping .dat generation",
                        spec.id,
                    )
                    continue

                if spec.id == "spikes":
                    self._generate_spike_dat_file_for_spec(
                        output_dir, num_steps, spec, resolved
                    )
                else:
                    self._generate_voltage_dat_file_for_spec(
                        output_dir, num_steps, spec, resolved
                    )

                self._generate_metadata_file_for_spec(output_dir, spec, resolved)
        except Exception as e:
            logger.warning(f"Failed to generate .dat files: {e}")

    def _generate_voltage_dat_file_for_spec(
        self,
        output_dir: Path,
        num_steps: int,
        spec: OutputFileSpec,
        resolved: list[tuple[dict[str, str], str, int | None]],
    ) -> None:
        """Generate a voltage .dat file for one OutputFileSpec.

        Voltage is recorded for the entire neuron process; this method slices
        out the columns named in ``spec`` (in spec column order) and writes
        them tab-separated to ``output_dir/spec.file_name``.
        """
        dat_file_path = output_dir / spec.file_name

        voltage_data = self._results.get("states", {}).get("voltage", [])
        if not voltage_data:
            logger.warning(
                "No voltage data available for .dat file '%s'", dat_file_path.name
            )
            return

        # Normalize voltage data orientation to [neuron_idx][timestep]
        voltage_array_raw = np.asarray(voltage_data, dtype=float)
        if voltage_array_raw.ndim != 2:
            logger.warning(
                "Voltage data has unexpected shape %s; skipping voltage .dat generation",
                voltage_array_raw.shape,
            )
            return

        num_known_neurons = len(self.network._node_list)
        # Priority order for detecting neuron-first orientation:
        # 1. Neuron count match on first axis (hardware StateProbe returns neurons-first)
        # 2. Neuron count match on second axis → transpose to neurons-first
        # 3. Timestep count match on first axis → transpose (axis0=steps means axis1=neurons)
        # 4. Timestep count match on second axis → already neurons-first
        # 5. Ambiguous shape → keep as-is and assume first axis is neurons
        if num_known_neurons and voltage_array_raw.shape[0] == num_known_neurons:
            orientation = "neurons-first (shape[0]==N)"
            voltage_array = voltage_array_raw
        elif num_known_neurons and voltage_array_raw.shape[1] == num_known_neurons:
            orientation = "timesteps-first→transposed (shape[1]==N)"
            voltage_array = voltage_array_raw.T
        elif voltage_array_raw.shape[0] == num_steps:
            orientation = "timesteps-first→transposed (shape[0]==steps)"
            voltage_array = voltage_array_raw.T
        elif voltage_array_raw.shape[1] == num_steps:
            orientation = "neurons-first (shape[1]==steps)"
            voltage_array = voltage_array_raw
        else:
            # Fallback: assume first axis is neurons if shape is ambiguous.
            orientation = "fallback-neurons-first"
            voltage_array = voltage_array_raw

        logger.info(
            "Voltage dat generation: raw_shape=%s num_known_neurons=%d "
            "num_steps=%d orientation='%s' final_shape=%s "
            "value_range=[%.4g, %.4g]",
            voltage_array_raw.shape,
            num_known_neurons,
            num_steps,
            orientation,
            voltage_array.shape,
            float(np.min(voltage_array)),
            float(np.max(voltage_array)),
        )

        # Build one column per OutputColumn entry, in spec order. Multiple
        # columns may map to the same neuron index (e.g. a column for v and
        # another for u); slicing is by index, so duplicates are fine.
        column_data: list[list[float]] = []
        zero_columns: list[str] = []
        for col, neuron_name, neuron_idx in resolved:
            if neuron_idx is not None and neuron_idx < voltage_array.shape[0]:
                trace = voltage_array[neuron_idx].tolist()
                column_data.append(trace)
                if len(trace) < num_steps:
                    logger.warning(
                        "Column id=%r neuron=%r voltage trace has %d samples but "
                        "num_steps=%d; .dat will have %d trailing zeros.",
                        col.get("id", ""),
                        neuron_name,
                        len(trace),
                        num_steps,
                        num_steps - len(trace),
                    )
                if len(trace) > 0 and all(v == 0.0 for v in trace):
                    logger.warning(
                        "Column id=%r neuron=%r voltage trace is all zeros.",
                        col.get("id", ""),
                        neuron_name,
                    )
            else:
                column_data.append([0.0] * num_steps)
                zero_columns.append(neuron_name)
                if neuron_idx is None:
                    logger.warning(
                        "Column id=%r quantity=%r: neuron %r unresolved; "
                        "writing zeros.",
                        col.get("id", ""),
                        col.get("quantity", ""),
                        neuron_name,
                    )
                else:
                    logger.warning(
                        "Column id=%r neuron=%r idx=%d out of range for voltage "
                        "array shape %s; writing zeros.",
                        col.get("id", ""),
                        neuron_name,
                        neuron_idx,
                        voltage_array.shape,
                    )

        if zero_columns and len(zero_columns) == len(resolved):
            logger.warning(
                "EVERY column in voltage .dat '%s' is being written as zeros. "
                "Check that LEMS OutputColumn quantity paths match network node "
                "IDs (known IDs sample: %s)",
                dat_file_path.name,
                list(self.network._node_to_idx.keys())[:10],
            )

        self._write_dat_file(dat_file_path, num_steps, column_data)
        logger.info("Generated voltage .dat file: %s", dat_file_path)

    def _generate_spike_dat_file_for_spec(
        self,
        output_dir: Path,
        num_steps: int,
        spec: OutputFileSpec,
        resolved: list[tuple[dict[str, str], str, int | None]],
    ) -> None:
        """Generate the spike .dat file for the spike OutputFileSpec.

        One column per OutputColumn (spec order); each cell is 1 if the neuron
        spiked at that timestep, 0 otherwise. Spike data is sourced from
        ``_results["spikes"]`` (which is populated by ``_extract_spike_data``
        from the per-neuron spike recorders).
        """
        spike_file_path = output_dir / spec.file_name

        spike_data = self._results.get("spikes", {})
        neuron_ids = spike_data.get("neuron_ids", [])
        timestamps = spike_data.get("timestamps", [])

        # Bucket spike events by neuron index.
        spike_matrix: dict[int, list[int]] = {}
        for _col, _name, neuron_idx in resolved:
            if neuron_idx is not None and neuron_idx not in spike_matrix:
                spike_matrix[neuron_idx] = [0] * num_steps

        for neuron_id, timestamp in zip(neuron_ids, timestamps, strict=False):
            if neuron_id in spike_matrix:
                timestep = int(timestamp / self.config.timestep)
                if 0 <= timestep < num_steps:
                    spike_matrix[neuron_id][timestep] = 1

        column_data: list[list[int]] = []
        for col, neuron_name, neuron_idx in resolved:
            if neuron_idx is not None:
                column_data.append(spike_matrix[neuron_idx])
            else:
                column_data.append([0] * num_steps)
                logger.warning(
                    "Spike column id=%r neuron=%r unresolved; writing zeros.",
                    col.get("id", ""),
                    neuron_name,
                )

        self._write_dat_file(spike_file_path, num_steps, column_data)
        logger.info("Generated spike .dat file: %s", spike_file_path)

    def _write_dat_file(
        self, file_path: Path, num_steps: int, column_data: list[list]
    ) -> None:
        """Write data to .dat file in tab-separated format.

        Args:
            file_path: Path to output file.
            num_steps: Number of timesteps.
            column_data: List of data columns, each a list of values per timestep.
        """
        with open(file_path, "w") as f:
            for timestep in range(num_steps):
                time_value = timestep * self.config.timestep

                # Format time in scientific notation (E format) with higher
                # precision to preserve timestep fidelity in exported .dat files.
                if time_value == 0.0:
                    time_str = "0.0"
                else:
                    time_str = f"{time_value:.6E}"

                # Get values for this timestep from each column
                values = [time_str]
                for col_trace in column_data:
                    if timestep < len(col_trace):
                        values.append(str(col_trace[timestep]))
                    else:
                        values.append("0.0")

                # Write tab-separated row
                f.write("\t".join(values) + "\n")

    def _generate_metadata_file_for_spec(
        self,
        output_dir: Path,
        spec: OutputFileSpec,
        resolved: list[tuple[dict[str, str], str, int | None]],
    ) -> None:
        """Write a sidecar ``<file>.columns.txt`` describing column→neuron mapping.

        Args:
            output_dir: Directory to save the metadata file.
            spec: The OutputFileSpec being described.
            resolved: Per-column resolution from ``_resolve_spec_columns``.
        """
        file_name = spec.file_name
        if file_name.endswith(".dat"):
            meta_name = file_name[: -len(".dat")] + ".columns.txt"
        else:
            meta_name = file_name + ".columns.txt"
        meta_path = output_dir / meta_name

        is_spike_file = spec.id == "spikes"
        kind = "spike events" if is_spike_file else "voltage (V)"
        header = "spike data file" if is_spike_file else "voltage data file"

        with open(meta_path, "w") as f:
            f.write(f"Column mapping for {header}\n")
            f.write("=" * 50 + "\n")
            f.write(f"File: {file_name}\n")
            f.write(f"OutputFile id: {spec.id}\n")
            f.write("Format: Tab-separated values\n")
            if is_spike_file:
                f.write("Values: 0 (no spike) or 1 (spike occurred)\n")
            f.write("\nColumn 0: Time (seconds)\n")
            for idx, (col, neuron_name, _) in enumerate(resolved):
                col_id = col.get("id", "")
                f.write(
                    f"Column {idx + 1}: id={col_id} neuron={neuron_name} - {kind}\n"
                )

        logger.info("Generated metadata file: %s", meta_path)

    @staticmethod
    def _resolve_dat_cell(value: Any, row_idx: int, repeat_last: bool) -> Any:
        """Resolve a metric's cell value for one row of a .dat file.

        Scalar metrics repeat their single value on every row. For array-valued
        metrics, ``row_idx`` past the end is filled by repeating the last element
        (power) or with an empty string (memory), selected by ``repeat_last``.

        Args:
            value: The metric value (list or scalar).
            row_idx: Zero-based row index being written.
            repeat_last: If True, overflow rows repeat the final list element
                (and an empty list yields ``"0"``); if False they are blank.

        Returns:
            The cell value for this row.
        """
        if isinstance(value, list):
            if not value:
                return "0" if repeat_last else ""
            if row_idx < len(value):
                return value[row_idx]
            return value[-1] if repeat_last else ""
        return value

    def _write_metric_dat_file(
        self,
        file_path: Path,
        data: dict[str, Any],
        header_lines: list[str],
        *,
        prepend_index: bool,
        min_rows: int,
        repeat_last: bool,
    ) -> None:
        """Write a tab-separated .dat file from a profiler-metric dict.

        Rows correspond to samples (power) or cores (memory); columns are the
        metrics in ``data`` order. See :meth:`_resolve_dat_cell` for how each
        cell is resolved.

        Args:
            file_path: Output file path.
            data: Metric name → value (list or scalar).
            header_lines: Comment lines written verbatim at the top of the file.
            prepend_index: If True, prepend the row index as the first column.
            min_rows: Row-count floor (power writes at least one row).
            repeat_last: Overflow behaviour passed to :meth:`_resolve_dat_cell`.
        """
        num_rows = min_rows
        for value in data.values():
            if isinstance(value, list) and len(value) > num_rows:
                num_rows = len(value)

        metrics = list(data.keys())
        with open(file_path, "w") as f:
            for line in header_lines:
                f.write(line + "\n")
            for row_idx in range(num_rows):
                row_values = [str(row_idx)] if prepend_index else []
                for metric in metrics:
                    cell = self._resolve_dat_cell(data[metric], row_idx, repeat_last)
                    row_values.append(str(cell))
                f.write("\t".join(row_values) + "\n")

    def _generate_power_dat_file(self, output_dir: Path) -> None:
        """Generate a tab-separated power measurements .dat file.

        Each row corresponds to one power-measurement sample; columns are the
        requested power metrics in the order they appear in
        ``config.power_metrics``. For time-series metrics each array element is a
        separate row; scalar metrics repeat their value on every row.

        Args:
            output_dir: Directory to save the power data file.
        """
        power_data = self._results.get("power", {})
        if not power_data:
            return

        power_file_path = output_dir / "power.dat"
        try:
            self._write_metric_dat_file(
                power_file_path,
                power_data,
                [
                    "# Power measurements from Loihi2 hardware profiler",
                    "# Columns: " + "\t".join(power_data.keys()),
                ],
                prepend_index=False,
                min_rows=1,
                repeat_last=True,
            )
            logger.info(f"Generated power .dat file: {power_file_path}")
        except Exception as e:
            logger.warning(f"Failed to generate power .dat file: {e}")

    def _generate_memory_dat_file(self, output_dir: Path) -> None:
        """Generate a tab-separated memory-utilisation .dat file.

        Each row corresponds to one neurocore. The first column is an index
        (core number) and subsequent columns contain the requested memory
        metrics in the order they appear in ``config.memory_metrics`` — all of
        which are per-core arrays of equal length (``chip_idx``, ``core_idx``,
        ``*_mpds`` utilisation ratios).

        Args:
            output_dir: Directory to save the memory data file.
        """
        memory_data = self._results.get("memory", {})
        if not memory_data:
            return

        memory_file_path = output_dir / "memory.dat"
        try:
            self._write_metric_dat_file(
                memory_file_path,
                memory_data,
                [
                    "# Memory utilisation from Loihi2 hardware profiler",
                    "# Columns: index\t" + "\t".join(memory_data.keys()),
                ],
                prepend_index=True,
                min_rows=0,
                repeat_last=False,
            )
            logger.info(f"Generated memory .dat file: {memory_file_path}")
        except Exception as e:
            logger.warning(f"Failed to generate memory .dat file: {e}")
