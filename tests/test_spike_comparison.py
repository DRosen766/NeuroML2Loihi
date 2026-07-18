"""Tests for spike comparison functionality."""

import neo
import numpy as np
import pytest
import quantities as pq
import torch

from neuroml2loihi.comparison import Comparison
from neuroml2loihi.comparison.spike_comparison import (
    convert_to_neo_spike_trains,
    extract_experiment_spike_trains,
    parse_spike_dat_file,
)
from neuroml2loihi.comparison.torch_spike_metrics import (
    van_rossum_distance_matrix,
    vp_distance_matrix,
)
from neuroml2loihi.exceptions import ArtifactError


class TestParseSpikeDataFile:
    """Tests for parse_spike_dat_file function."""

    def test_parse_valid_dat_file(self, tmp_path):
        """Test parsing a valid spike .dat file."""
        # Create a test .dat file
        dat_file = tmp_path / "test_spikes.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\t1\n")
            f.write("0.001\t1\t0\t0\n")
            f.write("0.002\t0\t1\t0\n")
            f.write("0.003\t1\t1\t1\n")

        spike_times = parse_spike_dat_file(dat_file)

        # Verify structure
        assert isinstance(spike_times, dict)
        assert len(spike_times) == 3  # 3 neurons

        # Verify spike times for each neuron
        assert 0 in spike_times
        assert 1 in spike_times
        assert 2 in spike_times

        # Neuron 0 spikes at 0.001 and 0.003
        assert len(spike_times[0]) == 2
        assert spike_times[0] == pytest.approx([0.001, 0.003])

        # Neuron 1 spikes at 0.002 and 0.003
        assert len(spike_times[1]) == 2
        assert spike_times[1] == pytest.approx([0.002, 0.003])

        # Neuron 2 spikes at 0.0 and 0.003
        assert len(spike_times[2]) == 2
        assert spike_times[2] == pytest.approx([0.0, 0.003])

    def test_parse_dat_file_no_spikes(self, tmp_path):
        """Test parsing a .dat file with no spikes."""
        dat_file = tmp_path / "test_no_spikes.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\n")
            f.write("0.001\t0\t0\n")
            f.write("0.002\t0\t0\n")

        spike_times = parse_spike_dat_file(dat_file)

        assert len(spike_times) == 2
        assert len(spike_times[0]) == 0
        assert len(spike_times[1]) == 0

    def test_parse_dat_file_single_row(self, tmp_path):
        """Test parsing a .dat file with single row."""
        dat_file = tmp_path / "test_single.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t1\t0\t1\n")

        spike_times = parse_spike_dat_file(dat_file)

        assert len(spike_times) == 3
        assert spike_times[0] == pytest.approx([0.0])
        assert spike_times[1] == []
        assert spike_times[2] == pytest.approx([0.0])

    def test_parse_nonexistent_file(self):
        """Test parsing a nonexistent file raises error."""
        with pytest.raises(ArtifactError, match="not found"):
            parse_spike_dat_file("nonexistent.dat")

    def test_parse_invalid_format(self, tmp_path):
        """Test parsing a file with invalid format raises error."""
        dat_file = tmp_path / "invalid.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\n")  # Only one column

        with pytest.raises(ArtifactError, match="expected at least 2 columns"):
            parse_spike_dat_file(dat_file)

    def test_parse_malformed_data(self, tmp_path):
        """Test parsing malformed data raises error."""
        dat_file = tmp_path / "malformed.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t1\tabc\n")  # Invalid numeric value

        with pytest.raises(ArtifactError, match="Failed to parse"):
            parse_spike_dat_file(dat_file)


class TestConvertToNeoSpikeTrains:
    """Tests for convert_to_neo_spike_trains function."""

    def test_convert_basic(self):
        """Test basic conversion to Neo spike trains."""
        spike_times_dict = {
            0: [0.001, 0.003, 0.005],
            1: [0.002, 0.004],
            2: [0.001],
        }

        spike_trains = convert_to_neo_spike_trains(
            spike_times_dict, t_start=0.0, t_stop=0.01, units="s"
        )

        assert len(spike_trains) == 3
        assert all(isinstance(st, neo.SpikeTrain) for st in spike_trains)

        # Check first neuron
        assert len(spike_trains[0]) == 3
        assert spike_trains[0].t_start == 0.0 * pq.s
        assert spike_trains[0].t_stop == 0.01 * pq.s

        # Check second neuron
        assert len(spike_trains[1]) == 2

        # Check third neuron
        assert len(spike_trains[2]) == 1

    def test_convert_with_auto_tstop(self):
        """Test conversion with automatic t_stop determination."""
        spike_times_dict = {
            0: [0.001, 0.003, 0.005],
            1: [0.002],
        }

        spike_trains = convert_to_neo_spike_trains(spike_times_dict, t_start=0.0)

        assert len(spike_trains) == 2
        assert spike_trains[0].t_stop == 0.005 * pq.s  # Max spike time

    def test_convert_empty_dict_raises_error(self):
        """Test that empty dictionary raises error."""
        with pytest.raises(ArtifactError, match="empty spike times"):
            convert_to_neo_spike_trains({})

    def test_convert_no_spikes(self):
        """Test conversion with neurons but no spikes."""
        spike_times_dict = {
            0: [],
            1: [],
        }

        spike_trains = convert_to_neo_spike_trains(
            spike_times_dict, t_start=0.0, t_stop=0.01
        )

        assert len(spike_trains) == 2
        assert len(spike_trains[0]) == 0
        assert len(spike_trains[1]) == 0

    def test_convert_maintains_order(self):
        """Test that neuron order is preserved (sorted by index)."""
        spike_times_dict = {
            2: [0.001],
            0: [0.002],
            1: [0.003],
        }

        spike_trains = convert_to_neo_spike_trains(
            spike_times_dict, t_start=0.0, t_stop=0.01
        )

        # Should be ordered 0, 1, 2
        assert len(spike_trains[0]) == 1
        assert spike_trains[0][0] == pytest.approx(0.002 * pq.s)
        assert spike_trains[1][0] == pytest.approx(0.003 * pq.s)
        assert spike_trains[2][0] == pytest.approx(0.001 * pq.s)


class TestExtractExperimentSpikeTrains:
    """Tests for extract_experiment_spike_trains function."""

    def test_extract_basic(self):
        """Test basic extraction from experiment results."""
        results = {
            "spikes": {
                "neuron_ids": [0, 1, 0, 2, 1],
                "timestamps": [0.001, 0.002, 0.003, 0.004, 0.005],
            }
        }

        spike_trains = extract_experiment_spike_trains(
            results, timestep=0.001, simulation_time=0.01
        )

        assert len(spike_trains) == 3

        # Neuron 0 has 2 spikes
        assert len(spike_trains[0]) == 2
        assert spike_trains[0][0] == pytest.approx(0.001 * pq.s)
        assert spike_trains[0][1] == pytest.approx(0.003 * pq.s)

        # Neuron 1 has 2 spikes
        assert len(spike_trains[1]) == 2

        # Neuron 2 has 1 spike
        assert len(spike_trains[2]) == 1

    def test_extract_no_spike_data(self):
        """Test extraction when no spike data is present."""
        results = {"metadata": {}}  # No spikes key

        with pytest.raises(ArtifactError, match="No spike data found"):
            extract_experiment_spike_trains(
                results, timestep=0.001, simulation_time=0.01
            )

    def test_extract_empty_spikes(self):
        """Test extraction with empty spike lists."""
        results = {"spikes": {"neuron_ids": [], "timestamps": []}}

        spike_trains = extract_experiment_spike_trains(
            results, timestep=0.001, simulation_time=0.01
        )

        assert len(spike_trains) == 0


class TestComparison:
    """Tests for Comparison class with experiment + dat file."""

    @pytest.fixture
    def mock_experiment(self, tmp_path):
        """Create a mock experiment with results."""

        class MockConfig:
            simulation_time = 0.01
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = {
                "spikes": {
                    "neuron_ids": [0, 1, 0, 1],
                    "timestamps": [0.001, 0.002, 0.005, 0.006],
                }
            }

        return MockExperiment()

    @pytest.fixture
    def reference_dat_file(self, tmp_path):
        """Create a reference .dat file."""
        dat_file = tmp_path / "reference.spikes.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\n")
            f.write("0.001\t1\t0\n")
            f.write("0.002\t0\t1\n")
            f.write("0.005\t1\t0\n")
            f.write("0.006\t0\t1\n")
        return dat_file

    def test_comparison_init(self, mock_experiment, reference_dat_file):
        """Test Comparison initialization with experiment + dat file."""
        comparison = Comparison(
            experiment=mock_experiment, spike_dat_file_path=reference_dat_file
        )

        assert comparison.experiment is mock_experiment
        assert comparison.spike_dat_file_path == reference_dat_file
        assert len(comparison._reference_spike_trains) == 2
        assert len(comparison._experiment_spike_trains) == 2

    def test_comparison_invalid_experiment(self, reference_dat_file):
        """Test initialization with invalid experiment type."""
        with pytest.raises(ArtifactError, match="_results"):
            Comparison(
                experiment="not an experiment", spike_dat_file_path=reference_dat_file
            )

    def test_comparison_no_results(self, reference_dat_file):
        """Test initialization with experiment that has no results."""

        class MockConfig:
            simulation_time = 0.01
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = None

        with pytest.raises(ArtifactError, match="no results"):
            Comparison(
                experiment=MockExperiment(), spike_dat_file_path=reference_dat_file
            )

    def test_victor_purpura_distance(self, mock_experiment, reference_dat_file):
        """Test Victor-Purpura distance computation."""
        comparison = Comparison(
            experiment=mock_experiment, spike_dat_file_path=reference_dat_file
        )
        result = comparison.victor_purpura_distance(cost=1.0)

        assert "pairwise_distances" in result
        assert "mean_distance" in result
        assert "min_distance" in result
        assert "max_distance" in result
        assert "cost_parameter" in result

        assert result["cost_parameter"] == 1.0
        assert isinstance(result["mean_distance"], float)
        assert result["pairwise_distances"].shape == (2, 2)

    def test_van_rossum_distance(self, mock_experiment, reference_dat_file):
        """Test Van Rossum distance computation."""
        comparison = Comparison(
            experiment=mock_experiment, spike_dat_file_path=reference_dat_file
        )
        result = comparison.van_rossum_distance(tau=0.01)

        assert "pairwise_distances" in result
        assert "mean_distance" in result
        assert "min_distance" in result
        assert "max_distance" in result
        assert "tau_parameter" in result

        assert result["tau_parameter"] == 0.01
        assert isinstance(result["mean_distance"], float)
        assert result["pairwise_distances"].shape == (2, 2)


class TestSpikeComparisonIntegration:
    """Integration tests for spike comparison workflow."""

    def test_end_to_end_comparison(self, tmp_path):
        """Test complete workflow from .dat file to distance computation."""
        # Create reference .dat file
        dat_file = tmp_path / "reference.spikes.dat"
        with open(dat_file, "w") as f:
            # Simple spike pattern
            f.write("0.000\t1\t0\n")
            f.write("0.001\t0\t1\n")
            f.write("0.002\t1\t0\n")
            f.write("0.003\t0\t1\n")

        # Parse the file
        spike_times = parse_spike_dat_file(dat_file)
        assert len(spike_times) == 2

        # Convert to Neo spike trains
        spike_trains = convert_to_neo_spike_trains(
            spike_times, t_start=0.0, t_stop=0.004, units="s"
        )
        assert len(spike_trains) == 2
        assert all(isinstance(st, neo.SpikeTrain) for st in spike_trains)

        # Verify we can compute distances between them
        from elephant.spike_train_dissimilarity import victor_purpura_distance

        distances = victor_purpura_distance(spike_trains, cost_factor=1.0 * pq.Hz)
        assert distances.shape == (2, 2)
        assert np.allclose(
            distances, distances.T
        )  # Distance matrix should be symmetric

# ---------------------------------------------------------------------------
# Tests for PyTorch-based spike metrics
# ---------------------------------------------------------------------------


def _make_train(times) -> np.ndarray:
    """Build a plain float64 spike-time array (seconds) for torch metric tests."""
    return np.array(times, dtype=np.float64)


def _make_neo_train(times, t_stop=0.1) -> neo.SpikeTrain:
    """Build a neo.SpikeTrain for Elephant-comparison tests."""
    return neo.SpikeTrain(
        np.array(times) * pq.s, t_start=0.0 * pq.s, t_stop=t_stop * pq.s
    )


class TestTorchSpikeMetrics:
    """Tests for vp_distance_matrix and van_rossum_distance_matrix."""

    # ------------------------------------------------------------------
    # Identical trains → distance 0
    # ------------------------------------------------------------------

    def test_vp_identical_trains_zero(self):
        """VP distance between identical trains is 0 within numerical precision."""
        st = _make_train([0.001, 0.003, 0.005])
        result = vp_distance_matrix([st], [st], cost=1.0)
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-9)

    def test_vr_identical_trains_zero(self):
        """VR distance between identical trains is 0 within numerical precision."""
        st = _make_train([0.001, 0.003, 0.005])
        result = van_rossum_distance_matrix([st], [st], tau=0.01)
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-9)

    # ------------------------------------------------------------------
    # Empty train vs N-spike train
    # ------------------------------------------------------------------

    def test_vp_empty_vs_n_spikes(self):
        """VP distance from empty to n-spike train equals n (pure insertions)."""
        empty = _make_train([])
        st = _make_train([0.001, 0.003, 0.005])
        result = vp_distance_matrix([empty], [st], cost=1.0)
        assert result[0, 0] == pytest.approx(3.0, abs=1e-9)

    def test_vr_empty_vs_single_spike_is_one(self):
        """Elephant normalisation: D_VR(empty, single-spike) == 1."""
        empty = _make_train([])
        single = _make_train([0.05])
        result = van_rossum_distance_matrix([empty], [single], tau=0.01)
        assert result[0, 0] == pytest.approx(1.0, abs=1e-9)

    def test_vr_empty_vs_empty_is_zero(self):
        """Both trains empty → distance 0."""
        empty = _make_train([])
        result = van_rossum_distance_matrix([empty], [empty], tau=0.01)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-9)

    # ------------------------------------------------------------------
    # Results match Elephant within tolerance
    # ------------------------------------------------------------------

    def test_vp_matches_elephant(self):
        """VP distance matches Elephant implementation within 1e-6."""
        from elephant.spike_train_dissimilarity import victor_purpura_distance

        times_a = [0.001, 0.003, 0.005]
        times_b = [0.002, 0.004]
        times_c = [0.001, 0.005]

        # Elephant needs neo.SpikeTrain objects
        neo_a, neo_b, neo_c = (
            _make_neo_train(t) for t in [times_a, times_b, times_c]
        )
        el = victor_purpura_distance(
            [neo_a, neo_b, neo_c], cost_factor=1.0 * pq.Hz
        )

        # Our torch functions take plain np.ndarray
        arr_a, arr_b, arr_c = (
            _make_train(t) for t in [times_a, times_b, times_c]
        )
        th = vp_distance_matrix([arr_a, arr_b, arr_c], [arr_a, arr_b, arr_c], cost=1.0)

        # Compare the cross block (which is the full matrix in this square case)
        assert np.allclose(th, el, atol=1e-6), f"VP mismatch:\n{th}\nvs\n{el}"

    def test_vr_matches_elephant(self):
        """VR distance matches Elephant implementation within 1e-6."""
        from elephant.spike_train_dissimilarity import van_rossum_distance

        times_a = [0.001, 0.003, 0.005]
        times_b = [0.002, 0.004]
        times_c = [0.001, 0.005]

        neo_a, neo_b, neo_c = (
            _make_neo_train(t) for t in [times_a, times_b, times_c]
        )
        el = van_rossum_distance([neo_a, neo_b, neo_c], time_constant=0.01 * pq.s)

        arr_a, arr_b, arr_c = (
            _make_train(t) for t in [times_a, times_b, times_c]
        )
        th = van_rossum_distance_matrix(
            [arr_a, arr_b, arr_c], [arr_a, arr_b, arr_c], tau=0.01
        )

        assert np.allclose(th, el, atol=1e-6), f"VR mismatch:\n{th}\nvs\n{el}"

    # ------------------------------------------------------------------
    # Asymmetric (cross) matrices
    # ------------------------------------------------------------------

    def test_vp_cross_matrix_shape(self):
        """VP cross matrix has correct shape (N_a, N_b)."""
        trains_a = [_make_train([0.001]), _make_train([0.002, 0.004])]
        trains_b = [_make_train([0.001, 0.003]), _make_train([]), _make_train([0.002])]
        result = vp_distance_matrix(trains_a, trains_b, cost=1.0)
        assert result.shape == (2, 3)

    def test_vr_cross_matrix_shape(self):
        """VR cross matrix has correct shape (N_a, N_b)."""
        trains_a = [_make_train([0.001]), _make_train([0.002, 0.004])]
        trains_b = [_make_train([0.001, 0.003]), _make_train([]), _make_train([0.002])]
        result = van_rossum_distance_matrix(trains_a, trains_b, tau=0.01)
        assert result.shape == (2, 3)

    # ------------------------------------------------------------------
    # CPU vs GPU parity (GPU tests skipped when unavailable)
    # ------------------------------------------------------------------

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA not available"
    )
    def test_vp_cpu_cuda_parity(self):
        """VP distances are equal on CPU and CUDA within float64 tolerance."""
        st_a = _make_train([0.001, 0.003, 0.005])
        st_b = _make_train([0.002, 0.004])

        cpu_result = vp_distance_matrix(
            [st_a, st_b], [st_a, st_b], cost=1.0, device=torch.device("cpu")
        )
        gpu_result = vp_distance_matrix(
            [st_a, st_b], [st_a, st_b], cost=1.0, device=torch.device("cuda")
        )
        assert np.allclose(cpu_result, gpu_result, atol=1e-9)

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA not available"
    )
    def test_vr_cpu_cuda_parity(self):
        """VR distances are equal on CPU and CUDA within float64 tolerance."""
        st_a = _make_train([0.001, 0.003, 0.005])
        st_b = _make_train([0.002, 0.004])

        cpu_result = van_rossum_distance_matrix(
            [st_a, st_b], [st_a, st_b], tau=0.01, device=torch.device("cpu")
        )
        gpu_result = van_rossum_distance_matrix(
            [st_a, st_b], [st_a, st_b], tau=0.01, device=torch.device("cuda")
        )
        assert np.allclose(cpu_result, gpu_result, atol=1e-9)

    # ------------------------------------------------------------------
    # Comparison class integration with torch backend
    # ------------------------------------------------------------------

    def test_comparison_vp_uses_torch(self, tmp_path):
        """Comparison.victor_purpura_distance uses torch and returns correct shape."""

        class MockConfig:
            simulation_time = 0.01
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = {
                "spikes": {
                    "neuron_ids": [0, 1, 0, 1],
                    "timestamps": [0.001, 0.002, 0.005, 0.006],
                }
            }

        dat_file = tmp_path / "ref.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\n")
            f.write("0.001\t1\t0\n")
            f.write("0.002\t0\t1\n")
            f.write("0.005\t1\t0\n")
            f.write("0.006\t0\t1\n")

        comp = Comparison(
            experiment=MockExperiment(), spike_dat_file_path=dat_file
        )
        result = comp.victor_purpura_distance(cost=1.0)
        assert result["pairwise_distances"].shape == (2, 2)
        assert result["pairwise_distances"][0, 0] == pytest.approx(0.0, abs=1e-6)

    def test_comparison_vr_uses_torch(self, tmp_path):
        """Comparison.van_rossum_distance uses torch and returns correct shape."""

        class MockConfig:
            simulation_time = 0.01
            timestep = 0.001

        class MockExperiment:
            config = MockConfig()
            _results = {
                "spikes": {
                    "neuron_ids": [0, 1, 0, 1],
                    "timestamps": [0.001, 0.002, 0.005, 0.006],
                }
            }

        dat_file = tmp_path / "ref.dat"
        with open(dat_file, "w") as f:
            f.write("0.0\t0\t0\n")
            f.write("0.001\t1\t0\n")
            f.write("0.002\t0\t1\n")
            f.write("0.005\t1\t0\n")
            f.write("0.006\t0\t1\n")

        comp = Comparison(
            experiment=MockExperiment(), spike_dat_file_path=dat_file
        )
        result = comp.van_rossum_distance(tau=0.01)
        assert result["pairwise_distances"].shape == (2, 2)
        assert result["pairwise_distances"][0, 0] == pytest.approx(0.0, abs=1e-6)
