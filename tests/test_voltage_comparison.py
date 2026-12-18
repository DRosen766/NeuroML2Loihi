"""Tests for voltage comparison functionality."""

import neo
import numpy as np
import pytest
import quantities as pq

from neuroml2loihi.comparison import Comparison
from neuroml2loihi.comparison.voltage_comparison import (
    convert_to_neo_analog_signal,
    extract_experiment_voltage_signal,
    parse_voltage_dat_file,
)
from neuroml2loihi.exceptions import ArtifactError

# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------


def write_voltage_dat(path, times, voltages):
    """Write a voltage .dat file (tab-separated, time first)."""
    with open(path, "w") as f:
        for t, row in zip(times, voltages, strict=False):
            cols = "\t".join([str(t)] + [str(v) for v in row])
            f.write(cols + "\n")


# ---------------------------------------------------------------------------
# parse_voltage_dat_file
# ---------------------------------------------------------------------------


class TestParseVoltageDatFile:
    """Tests for parse_voltage_dat_file function."""

    def test_parse_valid_dat_file(self, tmp_path):
        """Parse a valid voltage .dat file with 2 neurons."""
        dat_file = tmp_path / "test_voltage.dat"
        times = [0.0, 0.001, 0.002, 0.003]
        voltages = [[-65.0, -70.0], [-64.5, -69.5], [-63.0, -68.0], [-62.0, -67.0]]
        write_voltage_dat(dat_file, times, voltages)

        parsed_times, parsed_voltages = parse_voltage_dat_file(dat_file)

        assert parsed_times.shape == (4,)
        assert parsed_voltages.shape == (4, 2)
        assert parsed_times == pytest.approx(times)
        assert parsed_voltages[:, 0] == pytest.approx([-65.0, -64.5, -63.0, -62.0])
        assert parsed_voltages[:, 1] == pytest.approx([-70.0, -69.5, -68.0, -67.0])

    def test_parse_single_neuron(self, tmp_path):
        """Parse a .dat file with a single voltage column."""
        dat_file = tmp_path / "single_neuron.dat"
        times = [0.0, 0.001, 0.002]
        voltages = [[-65.0], [-64.0], [-63.0]]
        write_voltage_dat(dat_file, times, voltages)

        parsed_times, parsed_voltages = parse_voltage_dat_file(dat_file)

        assert parsed_times.shape == (3,)
        assert parsed_voltages.shape == (3, 1)

    def test_parse_nonexistent_file(self):
        """Parsing a non-existent file raises ArtifactError."""
        with pytest.raises(ArtifactError, match="not found"):
            parse_voltage_dat_file("nonexistent_voltage.dat")

    def test_parse_too_few_columns(self, tmp_path):
        """A .dat file with only a time column raises ArtifactError."""
        dat_file = tmp_path / "bad_format.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\n0.001\n0.002\n")

        with pytest.raises(ArtifactError, match="expected at least 2 columns"):
            parse_voltage_dat_file(dat_file)

    def test_parse_only_one_timestep(self, tmp_path):
        """A .dat file with a single row raises ArtifactError (need ≥2 rows)."""
        dat_file = tmp_path / "one_row.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t-65.0\n")

        with pytest.raises(ArtifactError, match="at least 2 timesteps"):
            parse_voltage_dat_file(dat_file)

    def test_parse_malformed_data(self, tmp_path):
        """A .dat file with non-numeric data raises ArtifactError."""
        dat_file = tmp_path / "malformed.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t-65.0\n0.001\tabc\n")

        with pytest.raises(ArtifactError, match="Failed to parse"):
            parse_voltage_dat_file(dat_file)

    def test_parse_trailing_tab_columns(self, tmp_path):
        """Rows with trailing tab delimiters parse successfully (trailing empty tokens stripped)."""
        dat_file = tmp_path / "trailing_tab.dat"
        with open(dat_file, "w") as f:
            # Each row ends with a trailing tab (as produced by some simulators)
            f.write("0.0\t-65.0\t-70.0\t\n")
            f.write("0.001\t-64.5\t-69.5\t\n")
            f.write("0.002\t-63.0\t-68.0\t\n")

        parsed_times, parsed_voltages = parse_voltage_dat_file(dat_file)

        assert parsed_times.shape == (3,)
        assert parsed_voltages.shape == (3, 2)
        assert parsed_times == pytest.approx([0.0, 0.001, 0.002])
        assert parsed_voltages[:, 0] == pytest.approx([-65.0, -64.5, -63.0])
        assert parsed_voltages[:, 1] == pytest.approx([-70.0, -69.5, -68.0])

    def test_parse_internal_empty_field_raises(self, tmp_path):
        """A .dat file with an internal empty tab field raises ArtifactError."""
        dat_file = tmp_path / "internal_empty.dat"
        with open(dat_file, "w") as f:
            # Row has an empty field between two tabs (not trailing)
            f.write("0.0\t-65.0\t-70.0\n")
            f.write("0.001\t\t-69.5\n")

        with pytest.raises(ArtifactError, match="Failed to parse"):
            parse_voltage_dat_file(dat_file)


# ---------------------------------------------------------------------------
# convert_to_neo_analog_signal
# ---------------------------------------------------------------------------


class TestConvertToNeoAnalogSignal:
    """Tests for convert_to_neo_analog_signal function."""

    def test_basic_conversion(self):
        """Convert a simple 2D voltage array to an AnalogSignal."""
        times = np.array([0.0, 0.001, 0.002, 0.003])
        voltages = np.array(
            [[-65.0, -70.0], [-64.5, -69.5], [-63.0, -68.0], [-62.0, -67.0]]
        )

        signal = convert_to_neo_analog_signal(voltages, times, units="mV")

        assert isinstance(signal, neo.AnalogSignal)
        assert signal.shape == (4, 2)
        assert signal.t_start == 0.0 * pq.s
        assert signal.sampling_rate.rescale(pq.Hz).magnitude == pytest.approx(1000.0)
        assert signal.units == pq.mV

    def test_non_zero_t_start(self):
        """t_start is correctly set from the first time value."""
        times = np.array([0.5, 0.501, 0.502])
        voltages = np.ones((3, 1))

        signal = convert_to_neo_analog_signal(voltages, times, units="mV")

        assert signal.t_start.rescale(pq.s).magnitude == pytest.approx(0.5)

    def test_non_uniform_times_raises(self):
        """Non-uniformly spaced times raise ArtifactError."""
        times = np.array([0.0, 0.001, 0.005])  # gap of 0.004 is clearly non-uniform
        voltages = np.ones((3, 2))

        with pytest.raises(ArtifactError, match="uniformly spaced"):
            convert_to_neo_analog_signal(voltages, times)

    def test_mismatched_lengths_raises(self):
        """Mismatched time and voltage length raises ArtifactError."""
        times = np.array([0.0, 0.001])
        voltages = np.ones((3, 2))  # 3 rows but only 2 times

        with pytest.raises(ArtifactError, match="does not match"):
            convert_to_neo_analog_signal(voltages, times)

    def test_wrong_ndim_raises(self):
        """1D voltage array without reshaping raises ArtifactError."""
        times = np.array([0.0, 0.001])
        voltages = np.array([-65.0, -64.0])  # 1D

        with pytest.raises(ArtifactError, match="Expected 2D"):
            convert_to_neo_analog_signal(voltages, times)


# ---------------------------------------------------------------------------
# extract_experiment_voltage_signal
# ---------------------------------------------------------------------------


class TestExtractExperimentVoltageSignal:
    """Tests for extract_experiment_voltage_signal function."""

    def test_basic_extraction_neurons_first(self):
        """Extract a voltage signal from experiment results (neurons_first layout)."""
        results = {
            "states": {
                "voltage": [
                    [-65.0, -64.5, -63.0],  # neuron 0 over 3 timesteps
                    [-70.0, -69.5, -68.0],  # neuron 1
                ]
            }
        }

        signal = extract_experiment_voltage_signal(
            results, timestep=0.001, layout="neurons_first"
        )

        assert isinstance(signal, neo.AnalogSignal)
        # After transposing neurons_first → (3 timesteps, 2 neurons)
        assert signal.shape == (3, 2)

    def test_basic_extraction_timesteps_first(self):
        """Extract a voltage signal with explicit timesteps_first layout."""
        # Each row is a timestep; columns are neurons
        results = {
            "states": {
                "voltage": [
                    [-65.0, -70.0],  # t=0
                    [-64.5, -69.5],  # t=1
                    [-63.0, -68.0],  # t=2
                ]
            }
        }

        signal = extract_experiment_voltage_signal(
            results, timestep=0.001, layout="timesteps_first"
        )

        assert signal.shape == (3, 2)

    def test_invalid_layout_raises(self):
        """Unknown layout string raises ArtifactError."""
        results = {"states": {"voltage": [[-65.0, -64.5], [-70.0, -69.5]]}}

        with pytest.raises(ArtifactError, match="Invalid layout"):
            extract_experiment_voltage_signal(
                results, timestep=0.001, layout="bad_layout"
            )

    def test_no_states_raises(self):
        """Missing 'states' key raises ArtifactError."""
        results = {"metadata": {}}

        with pytest.raises(ArtifactError, match="No state data"):
            extract_experiment_voltage_signal(results, timestep=0.001)

    def test_no_voltage_raises(self):
        """Missing 'voltage' within states raises ArtifactError."""
        results = {"states": {"current": []}}

        with pytest.raises(ArtifactError, match="No voltage data"):
            extract_experiment_voltage_signal(results, timestep=0.001)

    def test_single_neuron_1d(self):
        """A 1D voltage list is treated as a single neuron."""
        results = {"states": {"voltage": [-65.0, -64.5, -63.0]}}

        signal = extract_experiment_voltage_signal(results, timestep=0.001)

        assert signal.shape[1] == 1
        assert signal.shape[0] == 3


# ---------------------------------------------------------------------------
# Comparison class — voltage mode
# ---------------------------------------------------------------------------


class TestComparisonVoltageMode:
    """Tests for Comparison class initialized with voltage .dat file."""

    @pytest.fixture
    def mock_experiment(self):
        """Mock experiment object with voltage and spike results."""

        class MockConfig:
            simulation_time = 0.003
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = {
                "states": {
                    "voltage": [
                        [-65.0, -64.5, -63.0],
                        [-70.0, -69.5, -68.0],
                    ]
                },
                "spikes": {
                    "neuron_ids": [0, 1],
                    "timestamps": [0.001, 0.002],
                },
            }

        return MockExperiment()

    @pytest.fixture
    def reference_voltage_dat(self, tmp_path):
        """Reference voltage .dat file with 2 neurons and 3 timesteps.

        NEURON-style: the initial state at t = 0 plus one sample per step
        (N + 1 rows), so it overlaps the experiment's t = dt .. 3 dt.
        """
        dat_file = tmp_path / "reference_voltage.dat"
        times = [0.0, 0.001, 0.002, 0.003]
        voltages = [[-66.0, -71.0], [-65.0, -70.0], [-64.0, -69.0], [-63.0, -68.0]]
        write_voltage_dat(dat_file, times, voltages)
        return dat_file

    def test_comparison_init_voltage_mode(self, mock_experiment, reference_voltage_dat):
        """Comparison initializes correctly in voltage mode."""
        comp = Comparison(
            experiment=mock_experiment,
            voltage_dat_file_path=reference_voltage_dat,
        )

        assert comp._mode == "experiment_voltage_dat"
        assert comp.voltage_dat_file_path == reference_voltage_dat
        assert isinstance(comp._reference_voltage_signal, neo.AnalogSignal)
        assert isinstance(comp._experiment_voltage_signal, neo.AnalogSignal)
        assert comp._reference_spike_trains is None
        assert comp._experiment_spike_trains is None

    def test_comparison_invalid_experiment(self, reference_voltage_dat):
        """Non-experiment object raises ArtifactError."""
        with pytest.raises(ArtifactError, match="_results"):
            Comparison(
                experiment="not an experiment",
                voltage_dat_file_path=reference_voltage_dat,
            )

    def test_both_dat_paths_enables_combined_mode(
        self, tmp_path, mock_experiment, reference_voltage_dat
    ):
        """Providing both dat_file_path and voltage_dat_file_path initialises combined mode."""
        spike_dat = tmp_path / "ref.spikes.dat"
        with open(spike_dat, "w") as f:
            f.write("0.0\t0\t0\n")
            f.write("0.001\t1\t0\n")
            f.write("0.002\t0\t1\n")

        comp = Comparison(
            experiment=mock_experiment,
            spike_dat_file_path=spike_dat,
            voltage_dat_file_path=reference_voltage_dat,
        )

        assert comp._mode == "experiment_both"
        assert comp._reference_spike_trains is not None
        assert comp._experiment_spike_trains is not None
        assert comp._reference_voltage_signal is not None
        assert comp._experiment_voltage_signal is not None

    def test_comparison_no_results(self, reference_voltage_dat):
        """Experiment with no results raises ArtifactError."""

        class MockConfig:
            simulation_time = 0.003
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = None

        with pytest.raises(ArtifactError, match="no results"):
            Comparison(
                experiment=MockExperiment(),
                voltage_dat_file_path=reference_voltage_dat,
            )

    def test_cross_correlation_function_returns_signal(
        self, mock_experiment, reference_voltage_dat
    ):
        """cross_correlation_function returns a Neo AnalogSignal."""
        comp = Comparison(
            experiment=mock_experiment,
            voltage_dat_file_path=reference_voltage_dat,
        )

        result = comp.cross_correlation_function()

        assert isinstance(result, neo.AnalogSignal)
        # Default pairs: diagonal [[0, 2], [1, 3]] for 2 ref + 2 exp neurons = 2 pairs
        assert result.shape[1] == 2

    def test_cross_correlation_custom_pairs(
        self, mock_experiment, reference_voltage_dat
    ):
        """cross_correlation_function accepts explicit channel_pairs."""
        comp = Comparison(
            experiment=mock_experiment,
            voltage_dat_file_path=reference_voltage_dat,
        )

        # ref channels 0,1; exp channels 2,3 — pick just one pair
        result = comp.cross_correlation_function(channel_pairs=[[0, 2]])

        assert result.shape[1] == 1

    def test_cross_correlation_no_voltage_data_raises(self, tmp_path):
        """Calling cross_correlation_function without voltage data raises ArtifactError."""
        dat_file = tmp_path / "ref.spikes.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\n0.001\t1\t0\n0.002\t0\t1\n")

        class MockConfig:
            simulation_time = 0.003
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = {
                "spikes": {
                    "neuron_ids": [0, 1],
                    "timestamps": [0.001, 0.002],
                }
            }

        comp = Comparison(experiment=MockExperiment(), spike_dat_file_path=dat_file)
        with pytest.raises(ArtifactError, match="voltage_dat_file_path"):
            comp.cross_correlation_function()

    def test_cross_correlation_with_n_lags(
        self, mock_experiment, reference_voltage_dat
    ):
        """cross_correlation_function respects n_lags parameter."""
        comp = Comparison(
            experiment=mock_experiment,
            voltage_dat_file_path=reference_voltage_dat,
        )

        result = comp.cross_correlation_function(n_lags=1)

        # With n_lags=1 the output has 2*1+1 = 3 samples
        assert result.shape[0] == 3


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


class TestVoltageComparisonIntegration:
    """End-to-end integration test for voltage comparison workflow."""

    def test_end_to_end_voltage_comparison(self, tmp_path):
        """Full workflow: parse .dat → AnalogSignal → cross-correlation."""
        from elephant.signal_processing import cross_correlation_function

        # Create a reference voltage .dat file
        dat_file = tmp_path / "reference_voltage.dat"
        dt = 0.001
        n_steps = 50
        times = np.arange(n_steps) * dt
        rng = np.random.default_rng(0)
        voltages = rng.normal(-65.0, 5.0, size=(n_steps, 2))
        write_voltage_dat(dat_file, times.tolist(), voltages.tolist())

        # Parse
        parsed_times, parsed_voltages = parse_voltage_dat_file(dat_file)
        assert parsed_voltages.shape == (n_steps, 2)

        # Convert
        signal = convert_to_neo_analog_signal(parsed_voltages, parsed_times, units="mV")
        assert isinstance(signal, neo.AnalogSignal)
        assert signal.shape == (n_steps, 2)

        # Verify cross-correlation via Elephant directly
        ccf = cross_correlation_function(signal, channel_pairs=[[0, 1]])
        assert isinstance(ccf, neo.AnalogSignal)


# ---------------------------------------------------------------------------
# Time alignment
# ---------------------------------------------------------------------------


class TestTimeAlignedSlices:
    """Pairing NEURON (t = 0 ..) and N2L (t = dt ..) samples by time stamp."""

    def test_neuron_starts_one_step_earlier(self):
        from neuroml2loihi.comparison import time_aligned_slices

        neuron = np.arange(5) * 0.1  # 0.0 .. 0.4: initial state + 4 steps
        n2l = (np.arange(4) + 1) * 0.1  # 0.1 .. 0.4
        a, b = time_aligned_slices(neuron, n2l)
        np.testing.assert_allclose(neuron[a], n2l[b])
        assert (a, b) == (slice(1, 5), slice(0, 4))

    def test_either_order_and_equal_grids(self):
        from neuroml2loihi.comparison import time_aligned_slices

        early = np.arange(5) * 0.1
        late = (np.arange(4) + 1) * 0.1
        a, b = time_aligned_slices(late, early)
        np.testing.assert_allclose(late[a], early[b])
        assert time_aligned_slices(early, early) == (slice(0, 5), slice(0, 5))

    def test_float_noise_in_time_stamps(self):
        from neuroml2loihi.comparison import time_aligned_slices

        neuron = np.arange(4) * 2.5e-5 + 1e-19
        n2l = (np.arange(3) + 1) * 2.5e-5
        a, b = time_aligned_slices(neuron, n2l)
        assert (a, b) == (slice(1, 4), slice(0, 3))

    def test_rejects_different_steps_and_no_overlap(self):
        from neuroml2loihi.comparison import time_aligned_slices

        with pytest.raises(ValueError, match="steps differ"):
            time_aligned_slices(np.arange(3) * 0.1, np.arange(3) * 0.2)
        with pytest.raises(ValueError, match="do not overlap"):
            time_aligned_slices(np.arange(3) * 0.1, np.arange(3) * 0.1 + 1.0)
