"""Voltage signal comparison utilities using Elephant signal processing.

This module provides tools for comparing voltage traces from Experiment runs
against reference voltage data from .dat files. It uses the Elephant library
to compute cross-correlation functions between analog signals.

It also provides a conversion utility to detect spikes from voltage traces
via sharp-drop detection and write the result as a spike ``.dat`` file.
"""

import logging
from pathlib import Path
from typing import Any

import neo
import numpy as np
import quantities as pq

from neuroml2loihi.exceptions import ArtifactError

logger = logging.getLogger(__name__)


def time_aligned_slices(
    times_a: np.ndarray, times_b: np.ndarray
) -> tuple[slice, slice]:
    """Slices that pair two sampled series by time stamp, not by index.

    NEURON's output starts with the initial state at ``t = 0``; N2L's starts at
    ``t = dt`` (the state after the first update). Pairing by index would
    compare each N2L sample with the NEURON sample one step earlier. Both
    series must share one step ``dt``; the first sample of each fixes the
    offset between them.

    Args:
        times_a: Sample times of series A (seconds, ascending, uniform step).
        times_b: Sample times of series B, on the same step.

    Returns:
        ``(slice_a, slice_b)`` selecting the overlapping samples, equal length.

    Raises:
        ValueError: If a series has fewer than two samples, the steps differ, or
            the series do not overlap.
    """
    times_a = np.asarray(times_a, dtype=float)
    times_b = np.asarray(times_b, dtype=float)
    if times_a.size < 2 or times_b.size < 2:
        raise ValueError("time alignment needs at least two samples per series")
    dt = float(times_a[1] - times_a[0])
    dt_b = float(times_b[1] - times_b[0])
    if not np.isclose(dt, dt_b, rtol=1e-6, atol=0.0):
        raise ValueError(f"sample steps differ: {dt} vs {dt_b}")
    offset = int(round((times_b[0] - times_a[0]) / dt))  # B starts `offset` steps later
    start_a, start_b = max(offset, 0), max(-offset, 0)
    n = min(times_a.size - start_a, times_b.size - start_b)
    if n <= 0:
        raise ValueError("series do not overlap in time")
    return slice(start_a, start_a + n), slice(start_b, start_b + n)


def _parse_voltage_dat_rows(voltage_dat_file_path: Path) -> np.ndarray:
    """Parse tab-separated voltage rows with tolerant trailing-empty handling.

    Accepts lines with trailing tab delimiters (common in some simulator outputs),
    while still rejecting malformed rows with missing values in the middle.
    """
    rows: list[list[float]] = []
    expected_columns: int | None = None

    with voltage_dat_file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue

            tokens = [token.strip() for token in raw_line.rstrip("\n\r").split("\t")]

            while tokens and tokens[-1] == "":
                tokens.pop()

            if not tokens:
                continue

            if "" in tokens:
                raise ArtifactError(
                    "Failed to parse voltage .dat file: "
                    f"empty value at line {line_number}"
                )

            if expected_columns is None:
                expected_columns = len(tokens)
            elif len(tokens) != expected_columns:
                raise ArtifactError(
                    "Failed to parse voltage .dat file: "
                    f"inconsistent column count at line {line_number} "
                    f"(expected {expected_columns}, got {len(tokens)})"
                )

            try:
                row = [float(token) for token in tokens]
            except ValueError as e:
                raise ArtifactError(
                    "Failed to parse voltage .dat file: "
                    f"non-numeric value at line {line_number}"
                ) from e

            rows.append(row)

    if not rows:
        raise ArtifactError("Failed to parse voltage .dat file: file is empty")

    return np.asarray(rows, dtype=float)


def parse_voltage_dat_file(
    voltage_dat_file_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse a voltage .dat file and extract time and voltage arrays.

    The .dat file format is expected to be tab-separated with:
    - First column: time (in seconds)
    - Subsequent columns: voltage values (in mV) for each neuron

    Args:
        voltage_dat_file_path: Path to the voltage .dat file.

    Returns:
        Tuple of (times, voltages) where:
            - times: 1D numpy array of time values (in seconds)
            - voltages: 2D numpy array of shape (n_timesteps, n_neurons)

    Raises:
        ArtifactError: If file cannot be read or has invalid format.
    """
    voltage_dat_file_path = Path(voltage_dat_file_path)

    if not voltage_dat_file_path.exists():
        raise ArtifactError(f"Voltage .dat file not found: {voltage_dat_file_path}")

    try:
        data = _parse_voltage_dat_rows(voltage_dat_file_path)

        if data.shape[1] < 2:
            raise ArtifactError(
                f"Invalid .dat file format: expected at least 2 columns "
                f"(time + neurons), got {data.shape[1]} columns"
            )

        times = data[:, 0]
        voltages = data[:, 1:]

        if len(times) < 2:
            raise ArtifactError(
                "Voltage .dat file must contain at least 2 timesteps to infer "
                "sampling rate"
            )

        logger.info(
            f"Parsed {voltages.shape[1]} neuron(s) across {len(times)} timesteps "
            f"from {voltage_dat_file_path.name}"
        )

        return times, voltages

    except ArtifactError:
        raise
    except OSError as e:
        raise ArtifactError(f"Failed to parse voltage .dat file: {e}") from e


def convert_to_neo_analog_signal(
    voltages: np.ndarray,
    times: np.ndarray,
    units: str = "mV",
    time_units: str = "s",
) -> neo.AnalogSignal:
    """Convert voltage arrays to a Neo AnalogSignal.

    Args:
        voltages: 2D array of shape (n_timesteps, n_neurons) with voltage values.
        times: 1D array of time values.
        units: Units for voltage values (default: 'mV').
        time_units: Units for time values (default: 's').

    Returns:
        neo.AnalogSignal with shape (n_timesteps, n_neurons).

    Raises:
        ArtifactError: If conversion fails or inputs are invalid.
    """
    try:
        if voltages.ndim != 2:
            raise ArtifactError(
                f"Expected 2D voltage array (n_timesteps, n_neurons), "
                f"got shape {voltages.shape}"
            )

        if len(times) != voltages.shape[0]:
            raise ArtifactError(
                f"Time array length ({len(times)}) does not match voltage array "
                f"timesteps ({voltages.shape[0]})"
            )
        # Infer sampling period from time array
        dt = np.diff(times)
        if not np.allclose(dt, dt[0], atol=1e-3):
            raise ArtifactError(
                "Time values are not uniformly spaced; cannot infer a single "
                "sampling rate for Neo AnalogSignal"
            )

        time_unit_obj = getattr(pq, time_units)
        sampling_period = float(dt[0]) * time_unit_obj
        t_start = float(times[0]) * time_unit_obj
        voltage_unit_obj = getattr(pq, units)

        signal = neo.AnalogSignal(
            voltages * voltage_unit_obj,
            t_start=t_start,
            sampling_period=sampling_period,
        )

        logger.debug(
            f"Created AnalogSignal: shape={signal.shape}, "
            f"t_start={signal.t_start}, sampling_rate={signal.sampling_rate}"
        )

        return signal

    except ArtifactError:
        raise
    except Exception as e:
        raise ArtifactError(
            f"Failed to convert voltage data to Neo AnalogSignal: {e}"
        ) from e


def extract_experiment_voltage_signal(
    experiment_results: dict[str, Any],
    timestep: float,
    units: str = "mV",
    layout: str = "neurons_first",
) -> neo.AnalogSignal:
    """Extract voltage traces from Experiment results as a Neo AnalogSignal.

    Args:
        experiment_results: Results dictionary from Experiment.execute().
        timestep: Simulation timestep in seconds.
        units: Voltage units to assign (default: 'mV').
        layout: Memory layout of the voltage data stored under
            ``results["states"]["voltage"]``.

            * ``'neurons_first'`` *(default)*: outer dimension is neurons,
              inner dimension is timesteps — shape ``(n_neurons, n_timesteps)``.
              This matches the format produced by the filtered recording path in
              :class:`~neuroml2loihi.experiments.Experiment`.
            * ``'timesteps_first'``: outer dimension is timesteps, inner
              dimension is neurons — shape ``(n_timesteps, n_neurons)``.

    Returns:
        neo.AnalogSignal with shape (n_timesteps, n_neurons).

    Raises:
        ArtifactError: If voltage data cannot be extracted or the layout is
            invalid.
    """
    try:
        states = experiment_results.get("states", {})
        if not states:
            raise ArtifactError("No state data found in experiment results")

        voltage_data = states.get("voltage")
        if voltage_data is None:
            raise ArtifactError("No voltage data found in experiment results['states']")

        voltages = np.asarray(voltage_data, dtype=float)

        # Normalise to 2D
        if voltages.ndim == 1:
            # Single neuron stored as flat list of timesteps
            voltages = voltages[:, np.newaxis]
        elif voltages.ndim == 2:
            if layout == "neurons_first":
                # (n_neurons, n_timesteps) → transpose to (n_timesteps, n_neurons)
                voltages = voltages.T
            elif layout == "timesteps_first":
                pass  # already (n_timesteps, n_neurons)
            else:
                raise ArtifactError(
                    f"Invalid layout '{layout}'. Expected 'neurons_first' or "
                    "'timesteps_first'."
                )
        else:
            raise ArtifactError(
                f"Expected 1D or 2D voltage array, got shape {voltages.shape}"
            )

        n_timesteps = voltages.shape[0]
        # Row r is the state after update r + 1, at (r + 1) * dt.
        times = (np.arange(n_timesteps) + 1) * timestep

        signal = convert_to_neo_analog_signal(
            voltages, times, units=units, time_units="s"
        )

        logger.info(f"Extracted voltage signal from experiment: shape={signal.shape}")

        return signal

    except ArtifactError:
        raise
    except Exception as e:
        raise ArtifactError(f"Failed to extract experiment voltage signal: {e}") from e


def convert_voltage_dat_to_spike_dat(
    voltage_dat_file_path: str | Path,
    output_spike_dat_path: str | Path,
    threshold: float = 20.0,
    refractory_period: float = 0.002,
) -> dict:
    """Convert a voltage ``.dat`` file to a spike ``.dat`` file via sharp-drop detection.

    .. note::
        This is a **heuristic** utility.  In practice, recorded voltage traces may
        not fully exceed the configured threshold or fully return to the resting
        potential.  To account for this, the function internally applies a **90%
        scaling factor** to *threshold* when evaluating whether a voltage drop
        constitutes a spike (``effective_threshold = threshold * 0.9``).  This
        means a drop of at least 90 % of *threshold* will trigger a detection.
        A warning is emitted every time this function is called to make this
        behaviour explicit.

    For each neuron, a spike is detected at the first timestep where the voltage
    drop from the previous timestep meets the effective threshold.  Subsequent
    detections within *refractory_period* seconds are suppressed to prevent
    duplicate events in sustained downward trends.

    The output spike ``.dat`` file uses the same tab-separated format consumed by
    :func:`~neuroml2loihi.comparison.spike_comparison.parse_spike_dat_file`:

    - **Column 1**: time (in seconds, copied from the voltage file)
    - **Columns 2+**: binary spike indicators (``1`` = spike, ``0`` = no spike)

    Args:
        voltage_dat_file_path: Path to the source voltage ``.dat`` file.
            Must be a tab-separated file with time in the first column and
            voltage values (in mV) in subsequent columns.
        output_spike_dat_path: Destination path for the generated spike
            ``.dat`` file.  Parent directories must already exist.
        threshold: Configured voltage *drop* (in mV) used as the basis for
            spike detection.  Must be a positive number.  Internally scaled
            to ``threshold * 0.9`` (90%) before comparison.
            Default: ``20.0`` mV.
        refractory_period: Minimum time (in seconds) that must elapse after a
            detected spike before another spike can be detected on the same
            neuron.  Must be non-negative.  Default: ``0.002`` s (2 ms).

    Returns:
        Dictionary with detection metadata:

        - ``n_neurons`` (int): number of neuron channels processed.
        - ``n_timesteps`` (int): number of timesteps in the input file.
        - ``n_spikes`` (int): total number of spikes detected across all neurons.
        - ``spikes_per_neuron`` (dict[int, int]): per-neuron spike counts.
        - ``threshold_mv`` (float): the threshold value used (mV).
        - ``refractory_period_s`` (float): the refractory period used (s).

    Raises:
        ArtifactError: If the voltage ``.dat`` file cannot be read, has an
            invalid format, or if detection parameters are invalid.
    """
    # --- Validate detection parameters ---
    if threshold <= 0:
        raise ArtifactError(
            f"threshold must be a positive number (got {threshold}). "
            "It represents the minimum voltage drop in mV required to detect a spike."
        )
    if refractory_period < 0:
        raise ArtifactError(
            f"refractory_period must be non-negative (got {refractory_period})."
        )

    logger.warning(
        "Voltage-to-spike conversion uses a heuristic threshold (90% scaling) "
        "and is not an exact science."
    )

    # Apply 90% scaling to the configured threshold to account for traces that
    # do not fully exceed the nominal threshold in practice.
    effective_threshold = threshold * 0.9

    # --- Parse the voltage file ---
    times, voltages = parse_voltage_dat_file(voltage_dat_file_path)

    n_timesteps, n_neurons = voltages.shape

    # parse_voltage_dat_file guarantees n_timesteps >= 2, so times[1] is safe.
    # Time step is uniform by construction (enforced by parse_voltage_dat_file).
    dt = float(times[1] - times[0])

    # Compute per-timestep voltage drops for all neurons at once.
    # drops[t, n] = voltages[t-1, n] - voltages[t, n]  (positive when falling)
    # Row 0 has no predecessor → no drop possible, so initialise to 0.
    drops = np.zeros_like(voltages)
    drops[1:] = voltages[:-1] - voltages[1:]

    # Refractory period expressed as a number of timesteps (ceiling to be safe).
    refractory_steps = int(np.ceil(refractory_period / dt)) if dt > 0 else 0

    # --- Detect spikes ---
    spike_indicators = np.zeros((n_timesteps, n_neurons), dtype=int)
    spikes_per_neuron: dict[int, int] = {}

    for neuron_idx in range(n_neurons):
        last_spike_step = -refractory_steps - 1  # before the start
        neuron_spikes = 0
        for t in range(n_timesteps):
            if drops[t, neuron_idx] >= effective_threshold:
                if (t - last_spike_step) > refractory_steps:
                    spike_indicators[t, neuron_idx] = 1
                    last_spike_step = t
                    neuron_spikes += 1
        spikes_per_neuron[neuron_idx] = neuron_spikes

    # --- Write output spike .dat file ---
    output_spike_dat_path = Path(output_spike_dat_path)
    try:
        with open(output_spike_dat_path, "w") as fout:
            for t in range(n_timesteps):
                cols = [f"{times[t]:.6g}"] + [
                    str(spike_indicators[t, n]) for n in range(n_neurons)
                ]
                fout.write("\t".join(cols) + "\n")
    except OSError as e:
        raise ArtifactError(
            f"Failed to write spike .dat file to {output_spike_dat_path}: {e}"
        ) from e

    total_spikes = int(spike_indicators.sum())

    logger.info(
        f"Converted voltage .dat → spike .dat: {n_neurons} neuron(s), "
        f"{total_spikes} spike(s) detected "
        f"(threshold={threshold} mV, refractory_period={refractory_period} s). "
        f"Output: {output_spike_dat_path}"
    )

    return {
        "n_neurons": n_neurons,
        "n_timesteps": n_timesteps,
        "n_spikes": total_spikes,
        "spikes_per_neuron": spikes_per_neuron,
        "threshold_mv": threshold,
        "refractory_period_s": refractory_period,
    }
