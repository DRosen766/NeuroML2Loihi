"""Tests for the Plotter analysis module."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")  # Non-interactive backend for tests

from neuroml2loihi.analysis import Plotter
from neuroml2loihi.exceptions import ArtifactError


def create_mock_experiment(neuron_ids, timestamps):
    """Return a minimal mock experiment with spike results."""

    class MockExperiment:
        _results = {
            "spikes": {
                "neuron_ids": neuron_ids,
                "timestamps": timestamps,
            }
        }
        output_dir = Path("tests/mock_output")
        output_dir.mkdir(parents=True, exist_ok=True)

    return MockExperiment()


def create_mock_experiment_with_network(neuron_ids, timestamps, node_list):
    """Return a mock experiment with spike results and network node names."""

    class MockNetwork:
        pass

    class MockExperiment:
        _results = {
            "spikes": {
                "neuron_ids": neuron_ids,
                "timestamps": timestamps,
            }
        }
        output_dir = Path("tests/mock_output")
        output_dir.mkdir(parents=True, exist_ok=True)

    exp = MockExperiment()
    net = MockNetwork()
    net._node_list = node_list
    exp.network = net

    return exp


def create_mock_experiment_with_voltage(voltage, node_list, timestep=0.001, vth=None):
    """Return a mock experiment with voltage state data and network node names."""

    class MockConfig:
        pass

    class MockNetwork:
        pass

    class MockExperiment:
        _results = {
            "states": {
                "voltage": voltage,
            }
        }
        output_dir = Path("tests/mock_output")
        output_dir.mkdir(parents=True, exist_ok=True)

    exp = MockExperiment()
    cfg = MockConfig()
    cfg.timestep = timestep
    cfg.parameters = {"target": "mock_target"}
    exp.config = cfg

    net = MockNetwork()
    net._node_list = node_list
    # Build _processes with optional vth in custom_params
    net._processes = {
        name: {
            "process_class": None,
            "component_type": "iafCell",
            "component_id": name,
            "attributes": {},
            "custom_params": {"vth": vth} if vth is not None else {},
        }
        for name in node_list
    }
    exp.network = net

    return exp


@pytest.fixture
def experiment():
    """Mock experiment with spikes from 3 neurons."""
    return create_mock_experiment(
        neuron_ids=[0, 1, 0, 2, 1, 0],
        timestamps=[0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
    )


@pytest.fixture
def empty_experiment():
    """Mock experiment where no neuron fired."""
    return create_mock_experiment(neuron_ids=[], timestamps=[])


class TestPlotterInit:
    """Tests for Plotter initialisation."""

    def test_init_valid_experiment(self, experiment):
        plotter = Plotter(experiment)
        assert plotter.experiment is experiment

    def test_init_no_results_attribute(self):
        """Object without _results raises ArtifactError."""

        class NotAnExperiment:
            pass

        with pytest.raises(ArtifactError, match="_results"):
            Plotter(NotAnExperiment())

    def test_init_results_is_none(self):
        """Experiment with _results=None raises ArtifactError."""

        class MockExperiment:
            _results = None

        with pytest.raises(ArtifactError, match="no results"):
            Plotter(MockExperiment())


class TestPlotRaster:
    """Tests for Plotter.plot_raster."""

    def test_returns_figure(self, experiment):
        """plot_raster returns a matplotlib Figure."""
        plotter = Plotter(experiment)
        fig = plotter.plot_raster()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_saves_png(self, experiment, tmp_path):
        """plot_raster saves a PNG when output_file is supplied."""
        out = tmp_path / "raster.png"
        plotter = Plotter(experiment)
        fig = plotter.plot_raster(output_file=out)
        assert out.exists()
        assert out.stat().st_size > 0
        plt.close(fig)

    def test_empty_spikes(self, empty_experiment):
        """plot_raster succeeds even when there are no spikes."""
        plotter = Plotter(empty_experiment)
        fig = plotter.plot_raster()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_missing_spikes_key(self):
        """plot_raster raises ArtifactError when 'spikes' key is absent."""

        class MockExperiment:
            _results = {"metadata": {}}

        plotter = Plotter(MockExperiment())
        with pytest.raises(ArtifactError, match="No spike data found"):
            plotter.plot_raster()

    def test_mismatched_lengths(self):
        """plot_raster raises ArtifactError on neuron_ids/timestamps length mismatch."""

        class MockExperiment:
            _results = {"spikes": {"neuron_ids": [0, 1], "timestamps": [0.001]}}

        plotter = Plotter(MockExperiment())
        with pytest.raises(ArtifactError, match="malformed"):
            plotter.plot_raster()

    def test_figure_has_correct_title(self, experiment):
        """The raster plot title includes the neuron count."""
        plotter = Plotter(experiment)
        fig = plotter.plot_raster()
        ax = fig.axes[0]
        # 3 unique neurons fired (ids 0, 1, 2)
        assert "3 neurons" in ax.get_title()
        plt.close(fig)

    def test_accepts_string_output_path(self, experiment, tmp_path):
        """plot_raster accepts a plain string for output_file."""
        out = str(tmp_path / "raster.png")
        plotter = Plotter(experiment)
        fig = plotter.plot_raster(output_file=out)
        assert Path(out).exists()
        plt.close(fig)


class TestPlotRasterNetworkAware:
    """Tests network-aware raster behavior."""

    def test_with_network_includes_silent_neurons(self, tmp_path):
        """When node_list is present, raster includes silent neurons as rows."""
        exp = create_mock_experiment_with_network(
            neuron_ids=[0, 2],
            timestamps=[0.001, 0.002],
            node_list=["N0[0]", "N1[0]", "N2[0]", "N3[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_raster(output_file=tmp_path / "raster.png")
        ax = fig.axes[0]
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert labels == sorted(["N0[0]", "N1[0]", "N2[0]", "N3[0]"], key=str.lower)
        assert "4 neurons" in ax.get_title()
        plt.close(fig)


class TestPlotVoltageHeatmapFiltering:
    """Tests for neuron-name filtering in plot_voltage_heatmap."""

    @pytest.fixture
    def voltage_experiment(self):
        # Shape is (timesteps, neurons) to exercise orientation normalization.
        voltage = [
            [0.0, 1.0, 2.0],
            [0.1, 1.1, 2.1],
            [0.2, 1.2, 2.2],
            [0.3, 1.3, 2.3],
        ]
        node_list = ["PLML[0]", "PLMR[0]", "AVAL[0]"]
        return create_mock_experiment_with_voltage(voltage=voltage, node_list=node_list)

    def test_plots_all_neurons_when_no_filter(self, voltage_experiment, tmp_path):
        plotter = Plotter(voltage_experiment)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_all.png")
        ax = fig.axes[0]
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert len(labels) == 3
        assert set(labels) == {"PLML[0]", "PLMR[0]", "AVAL[0]"}
        plt.close(fig)

    def test_filters_by_full_neuron_name(self, voltage_experiment, tmp_path):
        plotter = Plotter(voltage_experiment)
        fig = plotter.plot_voltage_heatmap(
            output_file=tmp_path / "voltage_filtered_full.png",
            neuron_names_to_plot=["PLML[0]"],
        )
        ax = fig.axes[0]
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert labels == ["PLML[0]"]
        plt.close(fig)

    def test_filters_by_base_neuron_name(self, voltage_experiment, tmp_path):
        plotter = Plotter(voltage_experiment)
        fig = plotter.plot_voltage_heatmap(
            output_file=tmp_path / "voltage_filtered_base.png",
            neuron_names_to_plot=["PLMR"],
        )
        ax = fig.axes[0]
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert labels == ["PLMR[0]"]
        plt.close(fig)

    def test_raises_for_invalid_filter_type(self, voltage_experiment):
        plotter = Plotter(voltage_experiment)
        with pytest.raises(ArtifactError, match="list of strings"):
            plotter.plot_voltage_heatmap(neuron_names_to_plot="PLML")

    def test_raises_when_no_requested_neurons_match(self, voltage_experiment):
        plotter = Plotter(voltage_experiment)
        with pytest.raises(ArtifactError, match="None of the requested"):
            plotter.plot_voltage_heatmap(neuron_names_to_plot=["DOES_NOT_EXIST"])

    def test_negative_values_are_clipped_to_zero(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[-1.0, 0.5], [-2.0, 1.0]],
            node_list=["N0[0]", "N1[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_clipped.png")

        image = fig.axes[0].images[0]
        plotted = image.get_array()

        assert float(np.min(plotted)) == 0.0
        assert image.norm.vmin == 0
        plt.close(fig)

    def test_color_scale_falls_back_to_data_max_when_no_vth(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_scale.png")

        image = fig.axes[0].images[0]
        assert image.norm.vmax == pytest.approx(7.0)
        plt.close(fig)

    def test_explicit_vth_kwarg_sets_vmax(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(
            output_file=tmp_path / "voltage_vth.png", vth=100.0
        )

        image = fig.axes[0].images[0]
        assert image.norm.vmax == pytest.approx(100.0)
        plt.close(fig)

    def test_network_vth_sets_vmax(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
            vth=50.0,
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_netvth.png")

        image = fig.axes[0].images[0]
        assert image.norm.vmax == pytest.approx(50.0)
        plt.close(fig)

    def test_explicit_vth_overrides_network_vth(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
            vth=50.0,
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(
            output_file=tmp_path / "voltage_override.png", vth=200.0
        )

        image = fig.axes[0].images[0]
        assert image.norm.vmax == pytest.approx(200.0)
        plt.close(fig)

    def test_colorbar_label_includes_vth_when_set(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
            vth=131.0,
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(
            output_file=tmp_path / "voltage_label.png"
        )

        colorbar_ax = fig.axes[1]
        label = colorbar_ax.get_ylabel()
        assert "131.0" in label
        plt.close(fig)

    def test_colorbar_label_plain_voltage_when_no_vth(self, tmp_path):
        exp = create_mock_experiment_with_voltage(
            voltage=[[0.0, 5.0], [1.0, 7.0]],
            node_list=["N0[0]", "N1[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_nolabel.png")

        colorbar_ax = fig.axes[1]
        label = colorbar_ax.get_ylabel()
        assert label == "Voltage"
        plt.close(fig)

    def test_heatmap_uses_pre_normalized_hw_voltage_without_scaling(self, tmp_path):
        """Heatmap operates on already-normalized values (no 2**6 adjustment at plot level)."""
        # Simulate data that has already been divided by 2**6 (as _extract_voltage_data now does).
        # If vmax were multiplied by 2**6 in the plotter, the observed vmax would be 64× too large.
        normalized_voltage = [[0.0, 1.0], [0.5, 2.0]]  # already divided by 2**6
        exp = create_mock_experiment_with_voltage(
            voltage=normalized_voltage,
            node_list=["N0[0]", "N1[0]"],
        )
        plotter = Plotter(exp)
        fig = plotter.plot_voltage_heatmap(output_file=tmp_path / "voltage_hw_norm.png")

        image = fig.axes[0].images[0]
        # vmax should reflect the observed data maximum (2.0), not 2.0 * 64 = 128.
        assert image.norm.vmax == pytest.approx(2.0)
        plt.close(fig)
