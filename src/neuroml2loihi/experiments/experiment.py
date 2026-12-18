"""Experiment class for orchestrating network execution."""

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from neuroml2loihi.backends.base import Backend
from neuroml2loihi.exceptions import ArtifactError, CompileError, RunError
from neuroml2loihi.experiments.json_io import dump_json
from neuroml2loihi.experiments.spike_logger import LoggerGroup, VoltageLog
from neuroml2loihi.ir.config import Configuration, OutputFileSpec
from neuroml2loihi.ir.connections import connection_count
from neuroml2loihi.networks.network import Network

logger = logging.getLogger(__name__)

#: Output time convention. Lava records each process's state *after*
#: every step, so recorded row ``r`` is the state after update ``r + 1``, at
#: ``t = (r + 1) * dt`` (Lava step ``T`` is NEURON time ``T * dt``). Output rows
#: therefore run ``dt .. N * dt``; NEURON's own output adds the initial state at
#: ``t = 0``. Recorded in ``metadata.json`` as ``time_convention``.
TIME_CONVENTION = "end_of_step"


def sample_time(row: int, dt: float) -> float:
    """Simulation time of recorded row ``row``: ``(row + 1) * dt`` (see :data:`TIME_CONVENTION`)."""
    return (row + 1) * dt


def sample_row(time_s: float, dt: float) -> int:
    """Recorded row of a time on the step grid (inverse of :func:`sample_time`)."""
    return int(round(time_s / dt)) - 1

#: ``np.trapz`` was renamed to ``np.trapezoid`` in NumPy 2.0 (the old name was
#: removed). Resolve whichever exists so we support numpy>=1.23 and numpy>=2.0.
_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


@dataclass(frozen=True)
class SpikeColumn:
    """One recorded neuron's column of the batched spike recorder.

    Attributes:
        recorder: The shared Monitor (sim) or StateProbe (hw) over
            ``Receiver(shape=(width,)).payload``.
        column: This neuron's position in the Receiver.
        width: Number of neurons the Receiver records.
    """

    recorder: Any
    column: int
    width: int


def spike_probe_objects(spike_recorders: list[tuple[int, SpikeColumn]]) -> list[Any]:
    """Distinct recorder objects behind ``(neuron_idx, SpikeColumn)`` entries, in order.

    All entries share one recorder; hardware run configs need each StateProbe
    exactly once in ``callback_fxs``. Recorders that are not run callbacks (the
    embedded-CPU spike logger's :class:`LoggerGroup` handles) are skipped.
    """
    seen: dict[int, Any] = {}
    for _, column in spike_recorders:
        if isinstance(column.recorder, LoggerGroup):  # not a run callback
            continue
        seen.setdefault(id(column.recorder), column.recorder)
    return list(seen.values())


def voltage_probe_objects(voltage_recorder: Any) -> list[Any]:
    """Run callbacks among the hardware voltage recorders (StateProbes).

    The combined logger's :class:`~neuroml2loihi.experiments.spike_logger.VoltageLog`
    handle is not a run callback and is skipped.
    """
    if not isinstance(voltage_recorder, list):
        return []
    return [r for r in voltage_recorder if not isinstance(r, VoltageLog)]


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
                ``num_alloc_chips``, ``num_available_chips``. Also attaches
                lava's ``Loihi2ExecutionTime`` probe: energy is mean power x
                on-chip execution time.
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
        self._input_source: Any | None = None  # Lava input source process
        self._input_adapter: Any | None = None  # input injector / PyToNxAdapter (hardware only)
        self._power_logger: Any | None = None  # Loihi2Power profiler (hardware only)
        self._time_logger: Any | None = None  # Loihi2ExecutionTime (with power)
        self._memory_logger: Any | None = None  # Loihi2Memory profiler (hardware only)
        # Batched spike recorder payloads, read once per recorder.
        self._spike_matrix_cache: dict[int, np.ndarray] = {}
        # Embedded-CPU spike logger: event files and their recorder handles.
        self._spike_logger_dir: str | None = None
        self._spike_logger_groups: list[Any] = []
        self._spike_logger_direct: bool | None = None
        #: Hardware spike recorder actually built ("logger" / "receiver"), for results.
        self._spike_recorder_used: str | None = None
        self._voltage_log: Any | None = None  # VoltageLog of the combined logger
        self._voltage_recorder_used: str | None = None
        self._logger_channel_packets: list[int] = []  # LMT -> host channel need per logger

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

        from neuroml2loihi.backends.hardware import HardwareBackend

        if isinstance(self.backend, HardwareBackend):
            self._validate_hardware_neuron_model()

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

            self._validate_network_backend()
            if isinstance(self.backend, HardwareBackend):
                self._validate_hardware_integer_neuron_params()

                # Hardware backend: pass StateProbe objects as callbacks
                probe_objects = spike_probe_objects(spike_recorder)
                callback_fxs = probe_objects + voltage_probe_objects(voltage_recorder)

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
                    # On-chip execution time, the run time energy is computed
                    # over: the power samples' time_stamp is not run time.
                    self._time_logger = loihi2_profiler.Loihi2ExecutionTime(
                        **self._execution_time_probe_args(num_steps)
                    )
                    callback_fxs = callback_fxs + [self._time_logger]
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
            run_kwargs: dict[str, Any] = {}
            compile_config = self._logger_compile_config()
            if compile_config is not None:
                run_kwargs["compile_config"] = compile_config
                logger.info("Lava compile_config %s", compile_config)
            if isinstance(self.backend, HardwareBackend):
                # The synapse processes hold their own copies; Lava forks its
                # workers from this process, so free the build matrices first.
                self.network.release_build_data()
            self.network.neuron_process.run(
                condition=RunSteps(num_steps=num_steps), run_cfg=run_config, **run_kwargs
            )
            logger.debug(
                f"Network execution completed on {type(self.backend).__name__}"
            )

            # Step 5: Collect results
            results = self._collect_results(spike_recorder, voltage_recorder)

            # Stop all processes
            self.network.neuron_process.stop()
            logger.debug("Stopped all Lava processes")
            self._cleanup_spike_logger()

            return results

        except Exception as e:
            # Ensure processes are stopped even on error
            try:
                if self.network.neuron_process is not None:
                    self.network.neuron_process.stop()
            except Exception:
                pass
            self._cleanup_spike_logger()
            raise RunError(f"Lava execution failed: {e}") from e

    def _validate_hardware_neuron_model(self) -> None:
        """Fail before building a hardware run whose neuron process has no Loihi 2 model.

        lava-loihi 0.7.0 implements ``LIFRefractory`` only on the CPU. Without a
        Loihi 2 model Lava silently selects the CPU one and compilation fails
        later, when it is wired to neurocore synapses. A model added with
        :func:`~neuroml2loihi.backends.hardware.register_hw_proc_models` is used.

        Raises:
            CompileError: For a ``LIFRefractory`` network with no Loihi 2 model.
        """
        from neuroml2loihi.backends.hardware import has_hw_proc_model

        proc = getattr(self.network, "neuron_process", None)
        if proc is None:
            return
        cls = type(proc)
        if cls.__name__ == "LIFRefractory" and cls.__module__ == "lava.proc.lif.process":
            if not has_hw_proc_model(cls):
                raise CompileError(
                    "LIFRefractory (iafRefCell, IF_curr_exp, IF_curr_alpha) has no Loihi 2 "
                    "process model in lava-loihi: run it on the simulator backend, or "
                    "register a Loihi 2 model with "
                    "neuroml2loihi.backends.register_hw_proc_models({LIFRefractory: Model})."
                )

    def _logger_compile_config(self) -> dict[str, Any] | None:
        """Lava ``compile_config`` with LMT -> host channels deep enough for the whole run.

        ``None`` without embedded-CPU loggers. The depth is the largest need of
        any logger (``config.parameters["logger_channel_packets"]`` overrides
        it) and goes only to the LMT -> host channels
        (:func:`~neuroml2loihi.backends.spike_logger.processes.install_lmt_out_channel_depth`),
        not ``pypy_channel_size``, which would size every Python channel too.
        """
        if not self._logger_channel_packets:
            return None
        from neuroml2loihi.experiments.spike_logger import LMT_OUT_CHANNEL_KEY

        override = self.config.get_parameter("logger_channel_packets", None)
        size = int(override) if override is not None else max(self._logger_channel_packets)
        try:
            from neuroml2loihi.backends.spike_logger.processes import (
                install_lmt_out_channel_depth,
            )

            install_lmt_out_channel_depth()
        except ImportError:  # no lava-loihi (compile-only / tests): nothing to size
            pass
        return {LMT_OUT_CHANNEL_KEY: size, "channel_slack": 16}

    def _cleanup_spike_logger(self) -> None:
        """Remove the spike logger's event files, if any."""
        if self._spike_logger_dir is not None:
            import shutil

            shutil.rmtree(self._spike_logger_dir, ignore_errors=True)
            self._spike_logger_dir = None

    def _validate_network_backend(self) -> None:
        """Check the network was converted for the backend it runs on (derived mode).

        Raises:
            RunError: If a derived network was quantized for the other backend.
        """
        from neuroml2loihi.backends.hardware import HardwareBackend

        if getattr(self.network, "mode", None) != "derived":
            return
        expected = "hw" if isinstance(self.backend, HardwareBackend) else "sim"
        actual = getattr(self.network, "backend", None)
        if isinstance(actual, str) and actual != expected:
            raise RunError(
                f"Network parameters were converted for backend '{actual}' but the "
                f"experiment runs on {type(self.backend).__name__}; build the network "
                f"with Network(..., backend='{expected}')"
            )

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
            if isinstance(value, np.ndarray):
                if np.issubdtype(value.dtype, np.integer) or np.all(np.mod(value, 1) == 0):
                    continue
                invalid_params.append((name, value))
                continue
            if isinstance(value, int | np.integer):
                continue
            if isinstance(value, float | np.floating) and float(value).is_integer():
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

    def _create_input_processes(self) -> list[list[int]] | None:
        """Return the external input spike rows computed by the network.

        Every input mapping (pulse generators, spike arrays, Poisson sources,
        replayed spike files) is resolved during network assembly; see
        :meth:`Network._create_input_process`. Row ``i`` drives column ``i``
        of the network's input process.

        Returns:
            List of per-input step lists (in input order), or None if there
            are no spiking inputs.
        """
        rows = list(getattr(self.network, "input_rows", []) or [])
        if not rows:
            logger.info("No spiking external inputs")
            return None
        total = sum(len(r) for r in rows)
        logger.info(f"Using {len(rows)} external input rows ({total} spikes)")
        return rows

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

    def _connect_input_processes(self, input_spike_data: Any) -> None:
        """Connect input spike sources to Network's input_process.

        Creates backend-specific input processes:
        - Hardware: SourceRingBuffer + PyToNxAdapter + Dense
        - Simulator: SourceRingBuffer + Dense

        Args:
            input_spike_data: Per-input step lists (row ``i`` drives input
                column ``i``), or a legacy ``{target: steps}`` dict.
        """
        from neuroml2loihi.backends.hardware import HardwareBackend

        rows = self._as_rows(input_spike_data)
        if not rows:
            logger.warning("No valid input targets found in network")
            return

        num_steps = self.config.num_steps
        num_inputs = len(rows)

        # Check backend type and create appropriate input processes
        if isinstance(self.backend, HardwareBackend):
            # Hardware backend: use RingBuffer + PyToNxAdapter pattern
            self._connect_hardware_input(input_spike_data, num_inputs, num_steps)
        else:
            # Simulator backend: use SourceRingBuffer pattern
            self._connect_simulator_input(input_spike_data, num_inputs, num_steps)

    @staticmethod
    def _as_rows(input_spike_data: Any) -> list[Any]:
        """Normalise input data to a list of per-input step sequences (rows are not copied)."""
        if input_spike_data is None:
            return []
        if isinstance(input_spike_data, dict):
            return list(input_spike_data.values())
        return list(input_spike_data)

    def _build_spike_raster(
        self, input_spike_data: Any, num_inputs: int, num_steps: int
    ) -> np.ndarray:
        """Build the RingBuffer raster from per-input step lists.

        Args:
            input_spike_data: Per-input step lists in input-column order (or a
                legacy ``{target: steps}`` dict, in insertion order).
            num_inputs: Number of input columns.
            num_steps: Number of timesteps.

        Returns:
            Spike raster array of shape (num_inputs, num_steps) with dtype int32.
        """
        spike_pattern = np.zeros((num_inputs, num_steps), dtype=np.int32)
        # One numpy scatter per row: no Python loop over spikes (37.5M input
        # spikes at Brunel N12500) and no full-size temporary index arrays.
        for i, row in enumerate(self._as_rows(input_spike_data)[:num_inputs]):
            steps = np.asarray(row, dtype=np.int64).ravel()
            if steps.size:
                spike_pattern[i, steps[(steps >= 0) & (steps < num_steps)]] = 1
        return spike_pattern

    def _connect_hardware_input(
        self, input_spike_data: Any, num_inputs: int, num_steps: int
    ) -> None:
        """Connect hardware input: step-grouped source -> embedded-CPU injector -> input synapses.

        ``config.parameters["hw_input"]``: ``"packed"`` (default) sends each
        step's spikes as a bitmask to ``PackedSpikeInjector`` on an embedded
        CPU; ``"adapter"`` sends one word per input to lava's ``PyToNxAdapter``
        (27 host -> LMT packets per step at N3425: 7.4 steps/s).

        The source holds the input events grouped by step instead of a dense
        ``inputs x steps`` raster (Lava's ``RingBuffer``): 150 MB instead of
        ~1.8 GB of rasters at Brunel N12500 (37.5M spikes, 12,500 inputs,
        12,000 steps). It emits the same vector per step.

        Args:
            input_spike_data: Per-input step lists in input-column order (or a
                legacy ``{target: steps}`` dict, in insertion order).
            num_inputs: Number of input neurons.
            num_steps: Number of timesteps.
        """
        from neuroml2loihi.inputs.sparse_events import events_by_step

        mode = self.config.get_parameter("hw_input", "packed")
        if mode not in ("packed", "adapter"):
            raise ValueError(f"hw_input must be 'packed' or 'adapter', got {mode!r}")
        ptr, idx = events_by_step(self._as_rows(input_spike_data), num_inputs, num_steps)
        logger.info(
            f"Hardware input ({mode}): {num_inputs} inputs, {idx.size} events over {num_steps} "
            f"steps (sparse source, {(ptr.nbytes + idx.nbytes) / 2**20:.0f} MB)"
        )
        if mode == "packed":
            # Bitmask of ceil(n/32) words per step -> embedded injector: 32x fewer
            # words on the host -> LMT channel than PyToNxAdapter's one per input.
            from neuroml2loihi.backends.input_injector.processes import PackedSpikeInjector
            from neuroml2loihi.inputs.sparse_source import PackedSpikeSource

            batch = self._input_batch(num_inputs)
            inp = PackedSpikeSource(ptr=ptr, idx=idx, num_inputs=num_inputs, batch=batch)
            py2nx = PackedSpikeInjector(n=num_inputs, batch=batch)
        else:
            from lava.proc.embedded_io.spike import PyToNxAdapter

            from neuroml2loihi.inputs.sparse_source import SparseSpikeSource

            inp = SparseSpikeSource(ptr=ptr, idx=idx, num_inputs=num_inputs)
            py2nx = PyToNxAdapter(shape=(num_inputs,))
        del ptr, idx
        inp.s_out.connect(py2nx.inp)

        # Store reference to input source
        self._input_source = inp
        self._input_adapter = py2nx

        # Connect to network's input process
        if self.network.input_process is not None:
            py2nx.out.connect(self.network.input_process.s_in)
            logger.info(
                f"Connected {num_inputs} hardware input sources via {type(py2nx).__name__}"
            )
        else:
            logger.warning("Network has no input_process to connect input to")

    def _input_batch(self, num_inputs: int) -> int:
        """Steps of packed input per host -> embedded-CPU message.

        ``config.parameters["hw_input_batch"]``; default: as many steps as fit
        the injector's buffer (``MAX_PACKED_WORDS``), at most
        ``config.parameters["hw_input_max_batch"]`` (default: no extra cap).
        The board delivers ~46 host messages/s whatever their size (Brunel
        no-recording sweep, 1-38 words/step), so steps/s ~ 46 x batch.
        """
        from neuroml2loihi.inputs.sparse_source import MAX_PACKED_WORDS, packed_words

        words = packed_words(num_inputs)
        batch = self.config.get_parameter("hw_input_batch", None)
        if batch is None:
            cap = self.config.get_parameter("hw_input_max_batch", None)
            batch = MAX_PACKED_WORDS // words
            if cap:
                batch = min(batch, int(cap))
            batch = max(1, batch)
        logger.info("Packed input: %d words/step, %d steps per host message", words, int(batch))
        return int(batch)

    def _connect_simulator_input(
        self, input_spike_data: Any, num_inputs: int, num_steps: int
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

        Spikes go through one batched ``Sparse`` → ``Receiver`` chain on both
        backends (see :meth:`_build_spike_recorders`), read by a ``Monitor`` on
        the simulator and a ``StateProbe`` on hardware.

        Returns:
            Tuple ``(spike_recorders, voltage_recorder)``. ``spike_recorders`` is a
            list of ``(neuron_idx, SpikeColumn)`` entries. ``voltage_recorder`` is
            a ``Monitor`` (or ``None``) on the simulator and a list of at most one
            ``StateProbe`` on hardware.
        """
        from neuroml2loihi.backends.hardware import HardwareBackend

        if isinstance(self.backend, HardwareBackend):
            return self._setup_hardware_recording()
        if self._spike_recorder_kind() == "logger":
            logger.info("spike_recorder=logger is hardware-only; the simulator uses the Receiver")
        # "auto" means the Receiver on the simulator; nothing to report.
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
        parts = quantity.split("/")
        neuron_name = parts[0]
        node_to_idx = self.network._node_to_idx
        # "Pop/<i>/<component>/v" addresses instance i of a multi-instance
        # population (previously every column resolved to the first node).
        if len(parts) >= 2 and parts[1].isdigit():
            indexed = f"{parts[0]}[{parts[1]}]"
            if indexed in node_to_idx:
                return indexed, node_to_idx[indexed]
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

        Spikes: one ``Sparse`` → ``Receiver`` → ``Monitor`` chain for every
        neuron in ``config.spike_output_file()`` (:meth:`_build_spike_recorders`).
        If no spike OutputFile is configured, no spike recorders are created.
        Voltage: a single Monitor over the full ``neuron_process.v`` Var
        (over-recording here is intentional — the .dat write step filters
        columns via ``voltage_output_files()``), unless
        ``config.parameters["record_voltage"]`` is false.

        Returns:
            ``(spike_recorders, voltage_monitor)`` where ``spike_recorders`` is
            a list of ``(neuron_idx, SpikeColumn)`` entries (possibly empty) and
            ``voltage_monitor`` is ``None`` when voltage recording is off.
        """
        from lava.proc.monitor.process import Monitor
        from lava.proc.receiver.process import Receiver

        num_steps = self.config.num_steps

        spike_recorders = self._build_spike_recorders(
            make_recorder=lambda receiver: self._monitor_receiver_payload(
                Monitor(), receiver, num_steps
            ),
            receiver_cls=Receiver,
        )

        if not self._record_voltage():
            return spike_recorders, None
        voltage_monitor = Monitor()
        voltage_monitor.probe(target=self.network.neuron_process.v, num_steps=num_steps)
        logger.debug("Connected voltage monitor to neuron.v (full process state)")

        return spike_recorders, voltage_monitor

    def _record_voltage(self) -> bool:
        """Whether to record ``neuron_process.v`` (``config.parameters["record_voltage"]``).

        The voltage recording covers every neuron for every step
        (``num_steps x num_neurons`` values), so large runs that only need
        spikes can turn it off. Voltage ``.dat`` files are then skipped.
        """
        record = self.config.get_flag("record_voltage", True)
        if not record:
            logger.info("Voltage recording disabled (record_voltage = false)")
        return record

    @staticmethod
    def _monitor_receiver_payload(monitor: Any, receiver: Any, num_steps: int) -> Any:
        """Probe a Receiver's payload Var with a Monitor and return the Monitor."""
        monitor.probe(target=receiver.payload, num_steps=num_steps)
        return monitor

    def _setup_hardware_recording(self) -> tuple[Any, Any]:
        """Set up recording for the hardware backend.

        Spikes (``config.parameters["spike_recorder"]``, :meth:`_spike_recorder_kind`):
        embedded-CPU spike loggers (:meth:`_build_logger_spike_recorders`) or one
        ``Sparse`` → ``Receiver`` → ``StateProbe`` chain
        (:meth:`_build_spike_recorders`) for every neuron in
        ``config.spike_output_file()``; none if no spike OutputFile is configured.

        Voltage (:meth:`_voltage_recorder_kind`), unless
        ``config.parameters["record_voltage"]`` is false: the first spike logger
        as a ``CombinedLogger`` that also sends every neuron's ``v``, or a single
        StateProbe over ``neuron_process.v``. Both cover the full process state
        (the .dat write step filters columns via ``voltage_output_files()``).

        Returns:
            ``(spike_recorders, voltage_recorders)``: a list of ``(neuron_idx,
            SpikeColumn)`` entries (possibly empty) and a list with at most one
            voltage recorder (a ``StateProbe`` or a ``VoltageLog``).

        Raises:
            RunError: If ``spike_recorder=logger`` or ``voltage_recorder=logger``
                was asked for and does not fit.
        """
        from lava.proc.receiver.process import Receiver
        from lava.utils.loihi2_state_probes import StateProbe

        kind = self._spike_recorder_kind()
        vkind = self._voltage_recorder_kind()
        want_vlog = self._record_voltage() and vkind in ("auto", "logger")
        spike_probes: list[tuple[int, SpikeColumn]] | None = None
        if kind in ("auto", "logger"):
            # With voltage first (first logger = CombinedLogger); if only that does
            # not fit and voltage may fall back, spikes alone.
            attempts = [True, False] if want_vlog and vkind == "auto" else [want_vlog]
            error: RunError | None = None
            for with_voltage in attempts:
                try:
                    spike_probes = self._build_logger_spike_recorders(with_voltage=with_voltage)
                    self._spike_recorder_used = "logger"
                    break
                except RunError as e:
                    # Planning fails before any process is created, so retrying is clean.
                    error = e
                    logger.warning("Embedded-CPU logger does not fit: %s", e)
            if spike_probes is None:
                if kind == "logger":
                    assert error is not None
                    raise error
                logger.warning("Recording spikes with the Receiver")
        if spike_probes is None:
            spike_probes = self._build_spike_recorders(
                make_recorder=lambda receiver: StateProbe(receiver.payload),
                receiver_cls=Receiver,
            )
            self._spike_recorder_used = "receiver"

        voltage_probes: list[Any] = []
        if not self._record_voltage():
            return spike_probes, voltage_probes
        if self._voltage_log is not None:
            self._voltage_recorder_used = "logger"
            logger.info("Voltage recorded by the combined embedded-CPU logger (every neuron)")
            return spike_probes, [self._voltage_log]
        if vkind == "logger":
            raise RunError(
                "voltage_recorder=logger: needs the combined logger (spike logger on, "
                f"<= MAX_V_WORDS neurons); spike recorder used: {self._spike_recorder_used}. "
                "Use voltage_recorder=auto or probe"
            )
        try:
            self._voltage_recorder_used = "probe"
            voltage_probes.append(StateProbe(self.network.neuron_process.v))
            logger.info("Hardware voltage StateProbe attached to neuron.v (full process state)")
        except Exception as e:
            logger.warning(
                "Hardware voltage probe setup failed; continuing with spikes only: %s",
                e,
            )

        return spike_probes, voltage_probes

    #: Values of ``config.parameters["spike_recorder"]``.
    SPIKE_RECORDERS = ("auto", "receiver", "logger")
    #: Values of ``config.parameters["voltage_recorder"]``.
    VOLTAGE_RECORDERS = ("auto", "logger", "probe")

    def _voltage_recorder_kind(self) -> str:
        """Hardware voltage recorder: ``"auto"`` (default), ``"logger"`` or ``"probe"``.

        ``config.parameters["voltage_recorder"]``. ``logger``: the first spike
        logger becomes a ``CombinedLogger`` that also sends every neuron's ``v``
        each step (needs the spike logger and <= ``MAX_V_WORDS`` neurons);
        ``probe``: one StateProbe over ``v`` (one board-host register read per
        neuron per step, ~180 ms/step at N1575); ``auto``: the logger when it
        fits, else the probe.

        Raises:
            ValueError: For an unknown value.
        """
        value = self.config.get_parameter("voltage_recorder", "auto")
        kind = value.lower() if isinstance(value, str) else "auto"
        if kind not in self.VOLTAGE_RECORDERS:
            raise ValueError(
                f"voltage_recorder must be one of {self.VOLTAGE_RECORDERS}, got {kind!r}"
            )
        return kind

    def _spike_recorder_kind(self) -> str:
        """Hardware spike recorder: ``"auto"``, ``"receiver"`` or ``"logger"``.

        ``config.parameters["spike_recorder"]``. ``logger``: embedded-CPU
        spike-counter loggers (<= 1,736 neurons with inputs); ``receiver``: the
        batched ``Sparse`` → ``Receiver`` → ``StateProbe`` chain. ``auto`` tries
        the logger, then the Receiver; ``logger`` raises instead of falling
        back. The logger is hardware-only; the simulator always uses the
        Receiver path.

        Raises:
            ValueError: For an unknown value.
        """
        value = self.config.get_parameter("spike_recorder", "auto")
        kind = value.lower() if isinstance(value, str) else "auto"
        if kind not in self.SPIKE_RECORDERS:
            raise ValueError(
                f"spike_recorder must be one of {self.SPIKE_RECORDERS}, got {kind!r}"
            )
        return kind

    def _build_logger_spike_recorders(
        self, with_voltage: bool = False
    ) -> list[tuple[int, SpikeColumn]]:
        """Record ``config.spike_output_file()`` with embedded-CPU spike loggers.

        Splits the recorded neurons into groups of at most
        :data:`~neuroml2loihi.experiments.spike_logger.COUNTERS_PER_LOGGER`, one
        ``SpikeLogger`` (C, embedded core) + ``EventSink`` (Python) per group. A
        single logger over every neuron reads ``neuron_process.s_out`` directly;
        otherwise each group goes through a ``Sparse`` selector and a relay LIF
        (one extra step, matching the Receiver path's lag).

        ``with_voltage``: the first group's logger is a ``CombinedLogger`` that
        also reads every neuron's ``v`` (sets ``self._voltage_log``).

        Config parameters: ``spike_logger_flush`` (steps between flushes,
        default sized for 2% firing per neuron-step), ``spike_logger_capacity``
        (events per batch, <= 512), ``spike_logger_relay`` (force the relay path).

        Returns:
            ``(neuron_idx, SpikeColumn)`` entries whose recorder is a
            :class:`~neuroml2loihi.experiments.spike_logger.LoggerGroup`.

        Raises:
            RunError: If the groups need more embedded cores than are free, or
                ``with_voltage`` and the voltage does not fit (no recorded
                spikes, or more than ``MAX_V_WORDS`` neurons).
        """
        spike_spec = self.config.spike_output_file()
        if spike_spec is None and with_voltage:
            raise RunError("the combined voltage logger needs a spike OutputFile to ride on")
        if spike_spec is None:
            logger.info("No <OutputFile id='spikes'> in LEMS config — no spike loggers created")
            return []
        indices = self._spike_indices()
        if not indices:
            if with_voltage:
                raise RunError("the combined voltage logger needs recorded spikes to ride on")
            logger.warning(
                "Spike OutputFile id=%r has no column that resolves to a network "
                "neuron — no spike loggers created",
                spike_spec.id,
            )
            return []

        import tempfile

        import scipy.sparse as sp

        from neuroml2loihi.experiments.spike_logger import (
            MAX_CAPACITY,
            MAX_V_WORDS,
            LoggerGroup,
            VoltageLog,
            channel_packets_for_run,
            combined_message_words,
            default_flush_interval,
            message_size,
            plan_logger_groups,
        )

        num_neurons = len(self.network._node_list)
        num_steps = int(self.config.num_steps)
        try:
            plan = plan_logger_groups(
                indices,
                num_neurons,
                embedded_cores_in_use=1 if self._input_adapter is not None else 0,
                force_relay=self.config.get_flag("spike_logger_relay", False),
            )
        except ValueError as e:
            raise RunError(str(e)) from e
        if with_voltage and num_neurons > MAX_V_WORDS:
            raise RunError(
                f"the combined voltage logger reads at most {MAX_V_WORDS} neurons, "
                f"the network has {num_neurons}"
            )
        # Lava processes only once nothing can fail any more.
        from neuroml2loihi.backends.spike_logger.processes import (
            CombinedLogger,
            CombinedSink,
            EventSink,
            SpikeLogger,
            relay_population,
        )

        capacity = int(self.config.get_parameter("spike_logger_capacity", MAX_CAPACITY))
        flush_param = self.config.get_parameter("spike_logger_flush", None)

        self._spike_logger_dir = tempfile.mkdtemp(prefix="n2l_spike_logger_")
        self._spike_logger_direct = plan.direct
        entries: list[tuple[int, SpikeColumn]] = []
        for g, group in enumerate(plan.groups):
            width = len(group)
            flush = int(flush_param) if flush_param is not None else default_flush_interval(
                width, capacity
            )
            if plan.direct:
                source, step_offset = self.network.neuron_process.s_out, 0
            else:
                selector = sp.csr_matrix(
                    (np.ones(width, dtype=int), (np.arange(width), np.asarray(group))),
                    shape=(width, num_neurons),
                )
                sparse, relay = relay_population(selector)
                self.network.neuron_process.s_out.connect(sparse.s_in)
                source, step_offset = relay.s_out, -1
            if with_voltage and g == 0:
                path = Path(self._spike_logger_dir) / f"group{g}.bits"
                v_path = Path(self._spike_logger_dir) / "voltage.i32"
                spike_logger = CombinedLogger(shape=(width,), n_v=num_neurons)
                sink = CombinedSink(
                    n_v=num_neurons, width=width, v_path=str(v_path), s_path=str(path)
                )
                spike_logger.ref.connect_var(self.network.neuron_process.v)
                self._voltage_log = VoltageLog(path=v_path, n=num_neurons, sink=sink)
                self._logger_channel_packets.append(
                    channel_packets_for_run(
                        num_steps, 1, combined_message_words(num_neurons, width)
                    )
                )
                handle = LoggerGroup(path=path, width=width, step_offset=step_offset, bits=True)
            else:
                path = Path(self._spike_logger_dir) / f"group{g}.i32"
                spike_logger = SpikeLogger(
                    shape=(width,), capacity=capacity, flush_interval=flush, num_steps=num_steps
                )
                sink = EventSink(
                    capacity=capacity, flush_interval=flush, num_steps=num_steps, path=str(path)
                )
                self._logger_channel_packets.append(
                    channel_packets_for_run(num_steps, flush, message_size(capacity))
                )
                handle = LoggerGroup(path=path, width=width, step_offset=step_offset)
            source.connect(spike_logger.inp)
            spike_logger.out.connect(sink.inp)
            self._spike_logger_groups.append(handle)
            entries += [(idx, SpikeColumn(handle, j, width)) for j, idx in enumerate(group)]
            logger.info(
                "Spike logger %d: %d neurons, %s, %s",
                g,
                width,
                "direct" if plan.direct else "Sparse + relay LIF",
                f"+ every neuron's v ({num_neurons}), one message per step"
                if with_voltage and g == 0
                else f"flush every {flush} steps, capacity {capacity}",
            )
        return entries

    def _spike_logger_summary(self) -> dict[str, Any]:
        """Totals over the spike loggers, after their matrices were read."""
        groups = self._spike_logger_groups
        return {
            "kind": "logger",
            "loggers": len(groups),
            "direct": self._spike_logger_direct,
            "events": int(sum(g.events for g in groups)),
            "overflow_batches": int(sum(len(g.overflow_steps) for g in groups)),
        }

    def _spike_indices(self) -> list[int]:
        """Unique resolved neuron indices of ``config.spike_output_file()``, in column order."""
        spec = self.config.spike_output_file()
        if spec is None:
            return []
        indices: list[int] = []
        seen: set[int] = set()
        for _col, _name, idx in self._resolve_spec_columns(spec):
            if idx is not None and idx not in seen:
                seen.add(idx)
                indices.append(idx)
        return indices

    def _build_spike_recorders(
        self,
        *,
        make_recorder: Any,
        receiver_cls: Any,
    ) -> list[tuple[int, SpikeColumn]]:
        """Build the batched spike recorder for ``config.spike_output_file()``.

        For the k recorded neurons, builds one ``Sparse`` selector (``k x N``,
        a single 1 per row: row j takes neuron ``indices[j]``) on
        ``neuron_process.s_out``, feeding one ``Receiver(shape=(k,))`` with one
        recorder over its payload. This stores k synapses and uses a single
        Receiver, instead of one ``Dense(N x N)`` → ``Receiver(N)`` chain per
        neuron that each took a neurocore of its own on Loihi 2.

        The chain adds a one-step recorder lag (the synapse, then the
        Receiver): a spike on update n is recorded at step n + 1.

        Args:
            make_recorder: Callable ``(receiver) -> recorder`` that builds the
                backend-appropriate recorder (Monitor on sim, StateProbe on hw)
                over ``receiver.payload``.
            receiver_cls: Lava ``Receiver`` class.

        Returns:
            ``(neuron_idx, SpikeColumn)`` entries in spike OutputFile column
            order, all sharing one recorder. Empty if no spike OutputFile is
            configured or no column resolves to a network neuron.
        """
        spike_spec = self.config.spike_output_file()
        if spike_spec is None:
            logger.info(
                "No <OutputFile id='spikes'> in LEMS config — no spike recorders created"
            )
            return []
        indices = self._spike_indices()
        if not indices:
            logger.warning(
                "Spike OutputFile id=%r has no column that resolves to a network "
                "neuron — no spike recorders created",
                spike_spec.id,
            )
            return []

        import scipy.sparse as sp
        from lava.proc.sparse.process import Sparse

        num_neurons = len(self.network._node_list)
        width = len(indices)
        selector = sp.csr_matrix(
            (np.ones(width, dtype=int), (np.arange(width), np.asarray(indices))),
            shape=(width, num_neurons),
        )
        synapse = Sparse(weights=selector)
        receiver = receiver_cls(shape=(width,))
        self.network.neuron_process.s_out.connect(synapse.s_in)
        synapse.a_out.connect(receiver.a_in)
        recorder = make_recorder(receiver)

        logger.info(
            "Spike recorder setup complete: 1 batched recorder for %d neurons "
            "(OutputFile id=%r)",
            width,
            spike_spec.id,
        )
        return [(idx, SpikeColumn(recorder, j, width)) for j, idx in enumerate(indices)]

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
            "mapping_mode": (
                self.network.mode if isinstance(getattr(self.network, "mode", None), str) else None
            ),
            # Replayed spike files: path + sha256 + quantization stats
            "input_files": (
                list(self.network.input_files)
                if isinstance(getattr(self.network, "input_files", None), list)
                else []
            ),
            "config": self.config.to_dict(),
            # Row r of every output is at t = (r + 1) * dt.
            "time_convention": TIME_CONVENTION,
            "network_info": {
                "num_nodes": (
                    self.network.graph.number_of_nodes()
                    if isinstance(self.network.graph, nx.DiGraph)
                    else 0
                ),
                # Connections, whether stored as projection tables or edges.
                "num_edges": (
                    connection_count(self.network.graph)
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
        if self._voltage_log is not None:
            self._voltage_log.read_counters()  # sink Vars: only while the runtime is up
        states = self._extract_voltage_data(voltage_recorder)

        results = {
            "metadata": metadata,
            "spikes": spikes,
            "states": states,
        }
        if self._spike_logger_groups:  # embedded-CPU spike logger
            results["spike_recorder"] = self._spike_logger_summary()
            logger.info("Spike logger summary: %s", results["spike_recorder"])
        elif self._spike_recorder_used == "receiver":
            results["spike_recorder"] = {"kind": "receiver"}
        if self._voltage_log is not None:
            results["voltage_recorder"] = {
                "kind": "logger",
                "steps_received": self._voltage_log.steps_received,
                "seq_errors": self._voltage_log.seq_errors,
            }
            logger.info("Voltage logger summary: %s", results["voltage_recorder"])
        elif self._voltage_recorder_used == "probe":
            results["voltage_recorder"] = {"kind": "probe"}

        execution_time: dict[str, Any] | None = None
        if self._time_logger is not None:
            try:
                execution_time = self._execution_time_summary(self._time_logger)
                results["execution_time"] = execution_time
                logger.info(
                    "On-chip execution time: %.6g s over %d steps (%.4g steps/s)",
                    execution_time["total_s"],
                    execution_time["steps"],
                    execution_time["steps_per_s"] or float("nan"),
                )
            except Exception as e:  # profiler data missing: keep the run's results
                logger.warning("Execution-time probe gave no data: %s", e)

        # Collect power data if power logger is active (hardware only)
        if self._power_logger is not None:
            power_data = self._collect_power_data()
            if power_data:
                results["power"] = power_data
                logger.info(
                    f"Collected power data for metrics: {list(power_data.keys())}"
                )
                energy = self._compute_energy(
                    power_data,
                    execution_time_s=(execution_time or {}).get("total_s"),
                )
                if energy:
                    energy.update(self._chip_counts(self._power_logger))
                    results["energy"] = energy
                    logger.info(
                        "Computed energy over %.6f s (%s): %s",
                        energy.get("duration_s", float("nan")),
                        energy.get("duration_source"),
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

    #: Execution-time probe bins: lava's default buffer. Each bin averages
    #: ``ceil(num_steps / bins)`` steps, so the whole run is covered.
    EXECUTION_TIME_BINS: int = 128

    @classmethod
    def _execution_time_probe_args(cls, num_steps: int) -> dict[str, int]:
        """``Loihi2ExecutionTime`` arguments covering steps ``1 .. num_steps``."""
        bins = cls.EXECUTION_TIME_BINS
        return {
            "t_start": 1,
            "t_end": int(num_steps),
            "buffer_size": bins,
            "bin_size": max(1, -(-int(num_steps) // bins)),
        }

    @staticmethod
    def _execution_time_summary(probe: Any) -> dict[str, Any]:
        """Totals of lava's ``Loihi2ExecutionTime`` probe.

        The probe reports per-step times in microseconds, one value per step,
        with steps in the same bin sharing their bin's mean. The window runs
        from the start of step 1 to the end of the last step: neurocore
        compute, barrier sync and embedded-CPU code inside a step, including an
        injector waiting for host input. Compile, load, channel pre-fill and
        readback are outside it.

        Only ``total_s`` is solid: in practice nearly all of the time shows as
        spiking, so the per-phase split is not meaningful.

        Returns:
            ``steps``, ``total_s``, ``steps_per_s``, ``mean_us_per_step``, the
            seconds of each phase (``<phase>_s``), ``bin_size`` and the
            per-step time (us) of each bin, ``us_per_step_by_bin``.
        """
        phases = {
            "spiking": probe.spiking_time_per_step,
            "management": probe.management_time_per_step,
            "host": probe.host_time_per_step,
            "learning": probe.learning_time_per_step,
            "pre_learning_mgmt": probe.pre_lrn_time_per_step,
        }
        total = np.asarray(probe.execution_time_per_step, dtype=float).reshape(-1)
        steps = int(total.size)
        total_s = float(total.sum()) * 1e-6
        out: dict[str, Any] = {
            "steps": steps,
            "total_s": total_s,
            "steps_per_s": steps / total_s if total_s > 0 else None,
            "mean_us_per_step": float(total.mean()) if steps else None,
        }
        for name, v in phases.items():
            out[f"{name}_s"] = float(np.asarray(v, dtype=float).sum()) * 1e-6
        bin_size = max(1, int(probe.bin_size))
        out["bin_size"] = bin_size
        out["us_per_step_by_bin"] = [float(x) for x in total[::bin_size]]
        return out

    @staticmethod
    def _chip_counts(power_logger: Any) -> dict[str, int]:
        """``num_alloc_chips`` / ``num_available_chips`` from ``Loihi2Power``, when it has them."""
        counts: dict[str, int] = {}
        for name in ("num_alloc_chips", "num_available_chips"):
            try:
                counts[name] = int(np.asarray(getattr(power_logger, name)).reshape(-1)[0])
            except Exception:  # noqa: BLE001 - optional metadata
                logger.debug("Power profiler has no %s", name)
        return counts

    #: ``Loihi2Power.time_stamp`` is in **milliseconds**: the power snip stamps
    #: samples in microseconds and lava's reader divides every field by 1000
    #: (meant for mW -> W), so the stamps arrive as ms.
    POWER_TIMESTAMP_TO_SECONDS: float = 1e-3

    def _compute_energy(
        self, power_data: dict[str, Any], execution_time_s: float | None = None
    ) -> dict[str, Any]:
        """Energy per power rail: mean power x run time.

        Mean power: each ``X_power`` series averaged over the power samples,
        weighted by their spacing (trapezoid over ``time_stamp``; the stamps'
        unit cancels), or a plain mean when the stamps cannot be used. Scalar
        ``static_*_power`` metrics are their own mean.

        Run time (``duration_s``): the on-chip execution time when the
        execution-time probe ran (``duration_source = "execution_time"``),
        as lava's ``Loihi2Profiler.energy`` does; otherwise the span of the
        power samples, ``time_stamp`` in ms (``"power_time_stamp"``). The
        sample span covers roughly the same window but is not run time.

        Emits ``X_mean_w`` and ``X_energy_j = X_mean_w * duration_s`` per rail,
        and ``power_window_s``, the span of the power samples, when known.

        Args:
            power_data: Dict from ``_collect_power_data``.
            execution_time_s: On-chip execution time of the run, in seconds.

        Returns:
            JSON-serialisable scalars; empty if there is no rail or no run time.
        """
        t: np.ndarray | None = None
        ts = power_data.get("time_stamp")
        if isinstance(ts, list) and len(ts) >= 2:
            try:
                t = np.asarray(ts, dtype=float) * self.POWER_TIMESTAMP_TO_SECONDS
            except (TypeError, ValueError):
                logger.warning("Power time_stamp is not numeric; using plain means")
        window = float(t[-1] - t[0]) if t is not None else None
        if window is not None and window <= 0:
            logger.warning("Power time_stamp span is %.6g s; using plain means", window)
            t, window = None, None

        if execution_time_s is not None and execution_time_s > 0:
            duration, source = float(execution_time_s), "execution_time"
        elif window is not None:
            duration, source = window, "power_time_stamp"
        else:
            logger.debug("Skipping energy calc: no execution time and no usable time_stamp")
            return {}

        means: dict[str, float] = {}
        for metric, value in power_data.items():
            if not metric.endswith("_power"):
                continue
            base = metric[: -len("_power")]
            if isinstance(value, int | float) and not isinstance(value, bool):
                means[base] = float(value)  # static power: one value
                continue
            if not isinstance(value, list) or not value:
                continue
            try:
                p = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                logger.warning("Skipping energy for '%s': non-numeric samples", metric)
                continue
            if t is not None and len(p) == len(t):
                means[base] = float(_trapezoid(p, t)) / window
            elif t is not None:
                logger.warning(
                    "Skipping energy for '%s': length %d != time_stamp length %d",
                    metric,
                    len(p),
                    len(t),
                )
            else:
                means[base] = float(p.mean())
        if not means:
            return {}

        energy: dict[str, Any] = {"duration_s": duration, "duration_source": source}
        if window is not None:
            energy["power_window_s"] = window
        for base, mean_w in means.items():
            energy[f"{base}_energy_j"] = mean_w * duration
            energy[f"{base}_mean_w"] = mean_w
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
        """Extract spike data from the batched spike recorder.

        Both backends expose spike data as a list of ``(neuron_idx, SpikeColumn)``
        entries over one shared recorder — a ``StateProbe`` on hardware (read via
        ``.time_series``) or a ``Monitor`` on the simulator (read via
        ``.get_data()``). See :meth:`_batched_spike_matrix`.

        Args:
            spike_recorder: List of ``(neuron_idx, SpikeColumn)`` entries.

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
            for neuron_idx, column in spike_recorder:
                spike_train = self._spike_train_for_neuron(column)
                if spike_train.size == 0:
                    continue
                # The recorder chain lags one step (see _build_spike_recorders),
                # so index t holds the spike of update t, at time t * dt: already
                # on the end-of-step convention (TIME_CONVENTION).
                spike_times = np.where(spike_train > 0)[0]
                for t in spike_times:
                    neuron_ids.append(int(neuron_idx))
                    timestamps.append(float(t * self.config.timestep))

            logger.debug(
                "Collected %d spike events from %d recorded neurons",
                len(neuron_ids),
                len(spike_recorder),
            )
            return {"neuron_ids": neuron_ids, "timestamps": timestamps}

        except Exception as e:
            logger.warning(f"Failed to collect spike data: {e}")
            return {"neuron_ids": [], "timestamps": []}

    def _spike_train_for_neuron(self, column: SpikeColumn) -> np.ndarray:
        """Return one recorded neuron's per-step spike train (``(num_steps,)``)."""
        return self._batched_spike_matrix(column)[:, column.column]

    def _batched_spike_matrix(self, column: SpikeColumn) -> np.ndarray:
        """``(num_steps, width)`` payload of a batched recorder, read once and cached.

        - Simulator ``Monitor``: time-major, ``(num_steps, width)``.
        - Hardware ``StateProbe``: compartment-major — one probe per Receiver
          compartment, concatenated in column order — so a flat array (or a 2-D
          ``(width, num_steps)`` one) is read as ``(width, num_steps)`` and
          transposed. Confirmed on the board for a single-core Receiver.

        Raises:
            RunError: If the payload does not hold ``num_steps x width`` values.
        """
        key = id(column.recorder)
        cached = self._spike_matrix_cache.get(key)
        if cached is not None:
            return cached
        width = column.width
        num_steps = int(self.config.num_steps)
        if isinstance(column.recorder, LoggerGroup):  # embedded-CPU spike logger
            matrix = column.recorder.matrix(num_steps)
            self._spike_matrix_cache[key] = matrix
            return matrix
        hardware = hasattr(column.recorder, "time_series")
        if hardware:
            raw = column.recorder.time_series
        else:
            raw = self._read_monitor_payload(column.recorder)
        arr = np.asarray(raw) if raw is not None else np.empty(0)
        if arr.size != width * num_steps:
            raise RunError(
                f"Batched spike recorder returned shape {arr.shape}; expected "
                f"{num_steps} steps x {width} neurons"
            )
        if hardware:
            matrix = arr.reshape(width, num_steps).T
        else:
            matrix = arr.reshape(num_steps, width)
        self._spike_matrix_cache[key] = matrix
        return matrix

    @staticmethod
    def _read_monitor_payload(monitor: Any) -> np.ndarray | None:
        """Return a simulator ``Monitor``'s recorded array, unflattened.

        ``Monitor.get_data()`` returns a nested dict
        ``{process_name: {var_name: ndarray}}`` (or a bare array); the first
        array is returned, or ``None`` if there is none.
        """
        data = monitor.get_data()
        if isinstance(data, dict):
            for proc_value in data.values():
                if isinstance(proc_value, dict):
                    for arr in proc_value.values():
                        return np.asarray(arr)
                else:
                    return np.asarray(proc_value)
        elif isinstance(data, np.ndarray):
            return data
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
        if voltage_recorder is None:  # record_voltage = false (simulator)
            return {"voltage": [], "current": []}
        try:
            # Hardware backend: voltage recorder is a StateProbe list.
            if isinstance(voltage_recorder, list):
                if len(voltage_recorder) == 0:
                    logger.debug("Voltage recording not available (hardware backend)")
                    return {"voltage": [], "current": []}

                probe = voltage_recorder[0]
                if isinstance(probe, VoltageLog):  # combined embedded-CPU logger: (steps, n)
                    v = probe.matrix()
                    num_steps = int(self.config.num_steps)
                    if len(v) != num_steps:
                        logger.warning(
                            "Voltage logger returned %d of %d steps", len(v), num_steps
                        )
                    # Same register values as the StateProbe, so the same 2^6
                    # scaling. float32 is exact: registers are <= 24 bits.
                    voltage = np.ascontiguousarray(v.T.astype(np.float32) / 2**6)
                    logger.info(
                        "Voltage logger: [%d][%d], min=%.4g max=%.4g",
                        *voltage.shape,
                        float(voltage.min()) if voltage.size else 0.0,
                        float(voltage.max()) if voltage.size else 0.0,
                    )
                    return {"voltage": voltage, "current": []}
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

            # Save how every NML component became Lava state
            mapping_record = getattr(self.network, "mapping_record", None)
            if isinstance(mapping_record, dict) and mapping_record:
                with open(self.output_dir / "mapping.json", "w") as f:
                    json.dump(mapping_record, f, indent=2)
            quantization = getattr(self.network, "quantization", None)
            if isinstance(quantization, dict) and quantization:
                with open(self.output_dir / "quantization.json", "w") as f:
                    json.dump(quantization, f, indent=2)

            # Save spikes
            spikes_path = self.output_dir / "spikes.json"
            with open(spikes_path, "w") as f:
                json.dump(self._results["spikes"], f, indent=2)

            # Save states
            states_path = self.output_dir / "states.json"
            with open(states_path, "w") as f:
                dump_json(self._results["states"], f)

            # Save full results
            results_path = self.output_dir / "results.json"
            with open(results_path, "w") as f:
                dump_json(self._results, f)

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

            # On-chip execution time: run time of the energy above.
            if self._results.get("execution_time"):
                with open(self.output_dir / "execution_time.json", "w") as f:
                    json.dump(self._results["execution_time"], f, indent=2)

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
        batched spike recorder. All other OutputFiles are voltage column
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
        if len(voltage_data) == 0:
            if not self.config.get_flag("record_voltage", True):
                logger.info(
                    "Skipping voltage .dat file '%s': record_voltage = false",
                    dat_file_path.name,
                )
            else:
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
        from the batched spike recorder).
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
                row = sample_row(timestamp, self.config.timestep)
                if 0 <= row < num_steps:
                    spike_matrix[neuron_id][row] = 1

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
                # Row r is the state after update r + 1 (TIME_CONVENTION).
                time_value = sample_time(timestep, self.config.timestep)

                # Format time in scientific notation (E format) with higher
                # precision to preserve timestep fidelity in exported .dat files.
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
                    "# time_stamp in ms (Loihi2Power divides the us stamps by 1000); power in W",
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
