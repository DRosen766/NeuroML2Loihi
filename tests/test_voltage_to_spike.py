"""Tests for voltage .dat → spike .dat conversion via sharp-drop detection."""

import math

import numpy as np
import pytest

from neuroml2loihi.comparison import convert_voltage_dat_to_spike_dat
from neuroml2loihi.comparison.spike_comparison import parse_spike_dat_file
from neuroml2loihi.exceptions import ArtifactError

_VOLTAGE_COMPARISON_LOGGER = "neuroml2loihi.comparison.voltage_comparison"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def write_voltage_dat(path, times, voltages):
    """Write a tab-separated voltage .dat file."""
    with open(path, "w") as f:
        for t, row in zip(times, voltages, strict=True):
            cols = "\t".join([str(t)] + [str(v) for v in row])
            f.write(cols + "\n")


def make_spike_trace(
    n_steps: int,
    spike_steps: list[int],
    resting: float = -65.0,
    peak: float = 30.0,
    trough: float = -80.0,
) -> list[float]:
    """
    Build a single-neuron voltage trace with idealized action-potential waveforms.

    At each listed *spike_steps* index the voltage rises to *peak* (index-1),
    then drops sharply to *trough* (index), before recovering to *resting*.
    This guarantees a large downward step at the specified timestep.
    """
    v = [resting] * n_steps
    for s in spike_steps:
        if s > 0 and s < n_steps:
            v[s - 1] = peak  # rising phase
            v[s] = trough     # falling phase — large drop from peak → trough
    return v


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


class TestParameterValidation:
    """Ensure invalid detection parameters are rejected immediately."""

    def test_zero_threshold_raises(self, tmp_path):
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001], [[-65.0], [-64.0]])
        with pytest.raises(ArtifactError, match="threshold must be a positive number"):
            convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat", threshold=0.0)

    def test_negative_threshold_raises(self, tmp_path):
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001], [[-65.0], [-64.0]])
        with pytest.raises(ArtifactError, match="threshold must be a positive number"):
            convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat", threshold=-5.0)

    def test_negative_refractory_raises(self, tmp_path):
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001], [[-65.0], [-64.0]])
        with pytest.raises(ArtifactError, match="refractory_period must be non-negative"):
            convert_voltage_dat_to_spike_dat(
                dat, tmp_path / "out.dat", refractory_period=-0.001
            )

    def test_nonexistent_voltage_file_raises(self, tmp_path):
        with pytest.raises(ArtifactError, match="not found"):
            convert_voltage_dat_to_spike_dat(
                tmp_path / "missing.dat", tmp_path / "out.dat"
            )

    def test_malformed_voltage_file_raises(self, tmp_path):
        dat = tmp_path / "bad.dat"
        with open(dat, "w") as f:
            f.write("0.0\tabc\n0.001\t-64.0\n")
        with pytest.raises(ArtifactError):
            convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat")

    def test_single_column_voltage_file_raises(self, tmp_path):
        dat = tmp_path / "one_col.dat"
        with open(dat, "w") as f:
            f.write("0.0\n0.001\n0.002\n")
        with pytest.raises(ArtifactError, match="expected at least 2 columns"):
            convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat")

    def test_unwritable_output_raises(self, tmp_path):
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001], [[-65.0], [-64.0]])
        bad_out = tmp_path / "nonexistent_dir" / "out.dat"
        with pytest.raises(ArtifactError, match="Failed to write spike"):
            convert_voltage_dat_to_spike_dat(dat, bad_out)


# ---------------------------------------------------------------------------
# Sharp-drop detection behaviour
# ---------------------------------------------------------------------------


class TestSharpDropDetection:
    """Unit tests covering the detection logic across representative traces."""

    def test_single_spike_detected(self, tmp_path):
        """A single large voltage drop is detected as one spike."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        # Drop of 110 mV at step 5 (30 → -80): exceeds default 20 mV threshold
        trace = make_spike_trace(n, spike_steps=[5])
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 1
        assert meta["spikes_per_neuron"][0] == 1

    def test_no_spike_when_drop_below_threshold(self, tmp_path):
        """Gradual decline does not produce spike detections."""
        dt = 0.001
        times = [i * dt for i in range(5)]
        # Small decreases of 1 mV each step — below default 20 mV threshold
        trace = [-65.0, -66.0, -67.0, -68.0, -69.0]
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 0

    def test_multiple_spikes_single_neuron(self, tmp_path):
        """Multiple well-separated spikes are all detected."""
        dt = 0.001
        n = 30
        times = [i * dt for i in range(n)]
        trace = make_spike_trace(n, spike_steps=[5, 15, 25])
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat",
            threshold=20.0, refractory_period=0.002
        )

        assert meta["n_spikes"] == 3
        assert meta["spikes_per_neuron"][0] == 3

    def test_multiple_neurons(self, tmp_path):
        """Each neuron's spikes are detected independently."""
        dt = 0.001
        n = 20
        times = [i * dt for i in range(n)]
        trace0 = make_spike_trace(n, spike_steps=[5])
        trace1 = make_spike_trace(n, spike_steps=[10, 15])
        voltages = [[trace0[t], trace1[t]] for t in range(n)]
        write_voltage_dat(tmp_path / "v.dat", times, voltages)

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_neurons"] == 2
        assert meta["spikes_per_neuron"][0] == 1
        assert meta["spikes_per_neuron"][1] == 2
        assert meta["n_spikes"] == 3

    def test_refractory_window_suppresses_duplicate(self, tmp_path):
        """Two large drops within the refractory period count as one spike."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        # Two consecutive large drops at steps 3 and 4 (< 2 ms apart)
        trace = [-65.0] * n
        trace[2] = 30.0    # peak before step 3
        trace[3] = -80.0   # large drop → spike detected
        trace[4] = 30.0    # another peak
        trace[5] = -80.0   # large drop — but within refractory window
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat",
            threshold=20.0, refractory_period=0.004  # 4 ms window
        )

        assert meta["n_spikes"] == 1

    def test_refractory_zero_allows_every_detection(self, tmp_path):
        """With refractory_period=0, every qualifying drop produces a spike."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        trace = [-65.0] * n
        trace[2] = 30.0
        trace[3] = -80.0
        trace[4] = 30.0
        trace[5] = -80.0
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat",
            threshold=20.0, refractory_period=0.0
        )

        assert meta["n_spikes"] == 2

    def test_custom_threshold(self, tmp_path):
        """A custom threshold controls what counts as a spike."""
        dt = 0.001
        times = [i * dt for i in range(5)]
        # Drop of exactly 10 mV at step 2
        trace = [-65.0, -65.0, -75.0, -65.0, -65.0]
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        # With threshold=15 mV → no spike
        meta_no = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out_no.dat", threshold=15.0
        )
        assert meta_no["n_spikes"] == 0

        # With threshold=10 mV → spike detected
        meta_yes = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out_yes.dat", threshold=10.0
        )
        assert meta_yes["n_spikes"] == 1

    def test_drop_below_effective_threshold_no_spike(self, tmp_path):
        """A drop below 90% of threshold is NOT detected as a spike."""
        times = [0.0, 0.001, 0.002]
        # Drop of 17.9 mV at step 2 (< 90% of threshold=20.0, i.e. < 18.0 mV)
        trace = [-65.0, 30.0, 12.1]  # drop = 30 - 12.1 = 17.9 mV
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 0

    def test_drop_above_nominal_threshold_detected(self, tmp_path):
        """A drop above the full nominal threshold is still detected."""
        times = [0.0, 0.001, 0.002]
        # Drop of 21 mV at step 2 (> threshold=20.0)
        trace = [-65.0, 30.0, 9.0]  # drop = 30 - 9 = 21.0 mV
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 1


# ---------------------------------------------------------------------------
# Warning log
# ---------------------------------------------------------------------------


class TestWarningLog:
    """Verify the heuristic warning is emitted on every call."""

    def test_warning_emitted(self, tmp_path, caplog):
        """A warning is logged indicating the heuristic nature of the conversion."""
        import logging

        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001], [[-65.0], [-64.0]])

        with caplog.at_level(logging.WARNING, logger=_VOLTAGE_COMPARISON_LOGGER):
            convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat")

        assert any(
            "heuristic" in record.message and "90%" in record.message
            for record in caplog.records
        ), f"Expected heuristic warning not found in log records: {caplog.records}"

    def test_no_spike_at_first_timestep(self, tmp_path):
        """No spike can be detected at timestep 0 (no predecessor)."""
        times = [0.0, 0.001]
        # Even if the first value is very low, no prior value exists
        trace = [-80.0, 30.0]  # rising — positive change, not a drop
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 0

    def test_flat_trace_no_spikes(self, tmp_path):
        """A completely flat voltage trace produces no spikes."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        trace = [-65.0] * n
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 0

    def test_exactly_at_threshold_triggers(self, tmp_path):
        """A drop exactly equal to 90% of the threshold (effective threshold) is detected."""
        times = [0.0, 0.001, 0.002]
        # Drop of exactly 18 mV at step 2 (= 90% of threshold=20.0)
        trace = [-65.0, 30.0, 12.0]  # drop = 30 - 12 = 18.0 mV
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        expected_drop = trace[1] - trace[2]  # should be 18.0
        assert math.isclose(expected_drop, 18.0)

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        assert meta["n_spikes"] == 1


# ---------------------------------------------------------------------------
# Metadata accuracy
# ---------------------------------------------------------------------------


class TestMetadataAccuracy:
    """Verify that the returned metadata dict is accurate."""

    def test_metadata_fields_present(self, tmp_path):
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, [0.0, 0.001, 0.002], [[-65.0], [-64.0], [-63.0]])
        meta = convert_voltage_dat_to_spike_dat(dat, tmp_path / "out.dat")

        assert "n_neurons" in meta
        assert "n_timesteps" in meta
        assert "n_spikes" in meta
        assert "spikes_per_neuron" in meta
        assert "threshold_mv" in meta
        assert "refractory_period_s" in meta

    def test_metadata_values(self, tmp_path):
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        trace0 = make_spike_trace(n, spike_steps=[3])
        trace1 = make_spike_trace(n, spike_steps=[7])
        voltages = [[trace0[t], trace1[t]] for t in range(n)]
        dat = tmp_path / "v.dat"
        write_voltage_dat(dat, times, voltages)

        meta = convert_voltage_dat_to_spike_dat(
            dat, tmp_path / "out.dat", threshold=20.0, refractory_period=0.002
        )

        assert meta["n_neurons"] == 2
        assert meta["n_timesteps"] == n
        assert meta["n_spikes"] == 2
        assert meta["spikes_per_neuron"] == {0: 1, 1: 1}
        assert meta["threshold_mv"] == 20.0
        assert meta["refractory_period_s"] == 0.002


# ---------------------------------------------------------------------------
# Output file format
# ---------------------------------------------------------------------------


class TestOutputFileFormat:
    """Verify the generated spike .dat file matches the expected format."""

    def test_output_has_correct_shape(self, tmp_path):
        """Output file has one row per timestep and correct column count."""
        dt = 0.001
        n, n_neurons = 8, 3
        times = [i * dt for i in range(n)]
        voltages = [[-65.0, -65.0, -65.0]] * n
        write_voltage_dat(tmp_path / "v.dat", times, voltages)

        convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        out = np.loadtxt(tmp_path / "out.dat", delimiter="\t", ndmin=2)
        assert out.shape == (n, n_neurons + 1)  # time col + n_neurons

    def test_time_column_preserved(self, tmp_path):
        """Time values in the output file match the input voltage file."""
        dt = 0.001
        times = [i * dt for i in range(5)]
        write_voltage_dat(tmp_path / "v.dat", times, [[-65.0]] * 5)

        convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat"
        )

        out = np.loadtxt(tmp_path / "out.dat", delimiter="\t", ndmin=2)
        assert out[:, 0] == pytest.approx(times)

    def test_spike_indicators_are_binary(self, tmp_path):
        """All spike indicator values are either 0 or 1."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        trace = make_spike_trace(n, spike_steps=[4])
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        out = np.loadtxt(tmp_path / "out.dat", delimiter="\t", ndmin=2)
        indicators = out[:, 1:]
        assert np.all((indicators == 0) | (indicators == 1))

    def test_spike_time_is_correct(self, tmp_path):
        """The spike indicator is 1 at the correct timestep."""
        dt = 0.001
        n = 10
        times = [i * dt for i in range(n)]
        spike_step = 6
        trace = make_spike_trace(n, spike_steps=[spike_step])
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "out.dat", threshold=20.0
        )

        out = np.loadtxt(tmp_path / "out.dat", delimiter="\t", ndmin=2)
        assert out[spike_step, 1] == 1
        # All other rows should be 0
        mask = np.ones(n, dtype=bool)
        mask[spike_step] = False
        assert np.all(out[mask, 1] == 0)


# ---------------------------------------------------------------------------
# Integration: generated spike .dat consumed by parse_spike_dat_file
# ---------------------------------------------------------------------------


class TestIntegrationWithSpikePipeline:
    """Generated spike .dat files must be consumable by parse_spike_dat_file."""

    def test_round_trip_single_neuron(self, tmp_path):
        """Spike times parsed from output match detected spikes."""
        dt = 0.001
        n = 20
        times = [i * dt for i in range(n)]
        spike_steps = [5, 14]
        trace = make_spike_trace(n, spike_steps=spike_steps)
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "spikes.dat",
            threshold=20.0, refractory_period=0.002
        )

        spike_times = parse_spike_dat_file(tmp_path / "spikes.dat")

        assert 0 in spike_times
        assert len(spike_times[0]) == meta["n_spikes"]
        for s in spike_steps:
            assert any(
                abs(times[s] - t) < 1e-9 for t in spike_times[0]
            ), f"Expected spike at t={times[s]} not found in {spike_times[0]}"

    def test_round_trip_multi_neuron(self, tmp_path):
        """Multi-neuron conversion → parse round-trip is consistent."""
        dt = 0.001
        n = 30
        times = [i * dt for i in range(n)]
        trace0 = make_spike_trace(n, spike_steps=[5, 20])
        trace1 = make_spike_trace(n, spike_steps=[10])
        voltages = [[trace0[t], trace1[t]] for t in range(n)]
        write_voltage_dat(tmp_path / "v.dat", times, voltages)

        meta = convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "spikes.dat",
            threshold=20.0, refractory_period=0.002
        )

        spike_times = parse_spike_dat_file(tmp_path / "spikes.dat")

        assert len(spike_times[0]) == meta["spikes_per_neuron"][0]
        assert len(spike_times[1]) == meta["spikes_per_neuron"][1]

    def test_output_compatible_with_neo_conversion(self, tmp_path):
        """Spike times from output file can be converted to Neo SpikeTrain."""
        import neo

        from neuroml2loihi.comparison.spike_comparison import (
            convert_to_neo_spike_trains,
        )

        dt = 0.001
        n = 15
        times = [i * dt for i in range(n)]
        trace = make_spike_trace(n, spike_steps=[5])
        write_voltage_dat(tmp_path / "v.dat", times, [[v] for v in trace])

        convert_voltage_dat_to_spike_dat(
            tmp_path / "v.dat", tmp_path / "spikes.dat", threshold=20.0
        )

        spike_times = parse_spike_dat_file(tmp_path / "spikes.dat")
        spike_trains = convert_to_neo_spike_trains(
            spike_times, t_start=0.0, t_stop=times[-1] + dt
        )

        assert len(spike_trains) == 1
        assert isinstance(spike_trains[0], neo.SpikeTrain)
        assert len(spike_trains[0]) == 1

    def test_public_api_import(self):
        """convert_voltage_dat_to_spike_dat is importable from the package root."""
        from neuroml2loihi.comparison import convert_voltage_dat_to_spike_dat as fn
        assert callable(fn)
