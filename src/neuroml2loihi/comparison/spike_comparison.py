"""Spike train parsing and Neo-conversion utilities.

This module provides tools for loading spike trains from reference spike ``.dat``
files and from Experiment runs, and converting them into Neo :class:`SpikeTrain`
objects for downstream analysis. The Victor-Purpura and Van Rossum dissimilarity
metrics themselves are implemented in :mod:`neuroml2loihi.comparison.torch_spike_metrics`.
"""

import logging
from pathlib import Path
from typing import Any

import neo
import numpy as np
import quantities as pq

from neuroml2loihi.exceptions import ArtifactError

logger = logging.getLogger(__name__)


def parse_spike_dat_file(dat_file_path: str | Path) -> dict[int, list[float]]:
    """Parse a spike .dat file and extract spike times for each neuron.

    The .dat file format is expected to be tab-separated with:
    - First column: time (in seconds)
    - Subsequent columns: binary spike indicators (0 or 1) for each neuron

    Args:
        dat_file_path: Path to the spike .dat file.

    Returns:
        Dictionary mapping neuron index to list of spike times (in seconds).

    Raises:
        ArtifactError: If file cannot be read or has invalid format.
    """
    dat_file_path = Path(dat_file_path)

    if not dat_file_path.exists():
        raise ArtifactError(f"Spike .dat file not found: {dat_file_path}")

    try:
        # Read the .dat file
        data = np.loadtxt(dat_file_path, delimiter="\t", ndmin=2)

        if data.shape[1] < 2:
            raise ArtifactError(
                f"Invalid .dat file format: expected at least 2 columns "
                f"(time + neurons), got {data.shape[1]} columns"
            )

        # Extract time column and spike columns
        times = data[:, 0]
        spike_indicators = data[:, 1:]

        # Extract spike times for each neuron
        spike_times = {}
        num_neurons = spike_indicators.shape[1]

        for neuron_idx in range(num_neurons):
            # Find timesteps where this neuron spiked (indicator == 1)
            spike_mask = spike_indicators[:, neuron_idx] == 1
            neuron_spike_times = times[spike_mask]
            spike_times[neuron_idx] = neuron_spike_times.tolist()

        logger.info(
            f"Parsed {num_neurons} neurons from {dat_file_path.name}, "
            f"found {sum(len(st) for st in spike_times.values())} total spikes"
        )

        return spike_times

    except (OSError, ValueError) as e:
        raise ArtifactError(f"Failed to parse spike .dat file: {e}") from e


def convert_to_neo_spike_trains(
    spike_times_dict: dict[int, list[float]],
    t_start: float = 0.0,
    t_stop: float | None = None,
    units: str = "s",
) -> list[neo.SpikeTrain]:
    """Convert spike times dictionary to Neo SpikeTrain objects.

    Args:
        spike_times_dict: Dictionary mapping neuron index to spike times.
        t_start: Start time of the recording period.
        t_stop: End time of the recording period. If None, uses the maximum spike time.
        units: Time units (default: 's' for seconds).

    Returns:
        List of Neo SpikeTrain objects, one per neuron (ordered by neuron index).

    Raises:
        ArtifactError: If conversion fails.
    """
    try:
        if not spike_times_dict:
            raise ArtifactError("Cannot convert empty spike times dictionary")

        # Determine t_stop if not provided
        if t_stop is None:
            all_spike_times = [
                time for times in spike_times_dict.values() for time in times
            ]
            if all_spike_times:
                t_stop = max(all_spike_times)
            else:
                t_stop = t_start + 1.0  # Default 1 second if no spikes

        # Ensure t_stop > t_start
        if t_stop <= t_start:
            t_stop = t_start + 1.0

        # Convert units string to pq.Quantity
        unit_obj = getattr(pq, units)

        # Create SpikeTrain for each neuron (sorted by index)
        spike_trains = []
        for neuron_idx in sorted(spike_times_dict.keys()):
            spike_times = spike_times_dict[neuron_idx]

            # Create SpikeTrain with explicit units
            spike_train = neo.SpikeTrain(
                times=spike_times * unit_obj,
                t_start=t_start * unit_obj,
                t_stop=t_stop * unit_obj,
            )
            spike_trains.append(spike_train)

        logger.debug(
            f"Converted {len(spike_trains)} neurons to Neo SpikeTrain objects "
            f"(t_start={t_start}, t_stop={t_stop}, units={units})"
        )

        return spike_trains

    except Exception as e:
        raise ArtifactError(f"Failed to convert to Neo spike trains: {e}") from e


def extract_experiment_spike_trains(
    experiment_results: dict[str, Any],
    timestep: float,
    simulation_time: float,
    units: str = "s",
) -> list[neo.SpikeTrain]:
    """Extract spike trains from Experiment results.

    Args:
        experiment_results: Results dictionary from Experiment.execute().
        timestep: Simulation timestep in seconds.
        simulation_time: Total simulation time in seconds.
        units: Time units for output (default: 's' for seconds).

    Returns:
        List of Neo SpikeTrain objects, one per neuron (ordered by neuron ID).

    Raises:
        ArtifactError: If spike data cannot be extracted.
    """
    try:
        spike_data = experiment_results.get("spikes", {})
        if not spike_data:
            raise ArtifactError("No spike data found in experiment results")

        neuron_ids = spike_data.get("neuron_ids", [])
        timestamps = spike_data.get("timestamps", [])

        if not neuron_ids or not timestamps:
            # No spikes recorded - return empty spike trains for all neurons
            logger.warning("No spikes recorded in experiment results")
            return []

        # Group spikes by neuron ID
        spike_times_dict = {}
        for neuron_id, timestamp in zip(neuron_ids, timestamps, strict=False):
            if neuron_id not in spike_times_dict:
                spike_times_dict[neuron_id] = []
            spike_times_dict[neuron_id].append(timestamp)

        # Convert to Neo spike trains
        spike_trains = convert_to_neo_spike_trains(
            spike_times_dict,
            t_start=0.0,
            t_stop=simulation_time,
            units=units,
        )

        logger.info(
            f"Extracted {len(spike_trains)} spike trains from experiment results"
        )

        return spike_trains

    except Exception as e:
        raise ArtifactError(f"Failed to extract experiment spike trains: {e}") from e
