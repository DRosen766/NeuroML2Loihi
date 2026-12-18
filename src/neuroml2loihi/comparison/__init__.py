"""Comparison tools for analyzing outputs across runs and backends."""

from neuroml2loihi.comparison.comparison import Comparison
from neuroml2loihi.comparison.spike_comparison import (
    convert_to_neo_spike_trains,
    extract_experiment_spike_trains,
    parse_spike_dat_file,
)
from neuroml2loihi.comparison.voltage_comparison import (
    convert_to_neo_analog_signal,
    convert_voltage_dat_to_spike_dat,
    extract_experiment_voltage_signal,
    parse_voltage_dat_file,
    time_aligned_slices,
)

__all__ = [
    "Comparison",
    "parse_spike_dat_file",
    "convert_to_neo_spike_trains",
    "extract_experiment_spike_trains",
    "parse_voltage_dat_file",
    "convert_to_neo_analog_signal",
    "extract_experiment_voltage_signal",
    "convert_voltage_dat_to_spike_dat",
    "time_aligned_slices",
]
