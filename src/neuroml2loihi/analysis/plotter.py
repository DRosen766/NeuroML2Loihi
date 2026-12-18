"""Plotter for visualizing neural dynamics from run artifacts."""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from neuroml2loihi.exceptions import ArtifactError

logger = logging.getLogger(__name__)

#: Shared figure-styling defaults so raster and heatmap plots stay consistent.
_FIGURE_WIDTH_IN: float = 12.0
#: Resolution for saved figures (publication-quality).
_SAVE_DPI: int = 300
#: Font size for per-neuron y-axis tick labels (small so many labels fit).
_NEURON_LABEL_FONTSIZE: int = 5
#: Perceptually-uniform, colour-blind-friendly colormap for voltage heatmaps.
#: (``jet`` is intentionally avoided — it is not perceptually uniform.)
_HEATMAP_CMAP: str = "viridis"


class Plotter:
    """Visualization tool for neural dynamics from an executed Experiment.

    Reads standardized results directly from an ``Experiment`` object and
    generates plots such as:
    - Spike raster plots
    - Membrane voltage heatmaps
    - Firing rate summaries
    """

    def __init__(self, experiment: Any) -> None:
        """Initialize plotter for a completed experiment.

        Args:
            experiment: An executed ``Experiment`` object whose ``_results``
                attribute contains spike and state data.

        Raises:
            ArtifactError: If the experiment has no results or is missing
                the expected ``_results`` attribute.
        """
        if not hasattr(experiment, "_results"):
            raise ArtifactError("Experiment object must have '_results' attribute")
        if experiment._results is None:
            raise ArtifactError(
                "Experiment has no results. Call experiment.execute() first."
            )
        self.experiment = experiment
        logger.info(f"Initialized Plotter for experiment: {type(experiment).__name__}")

    def plot_raster(self, output_file: str | Path | None = None) -> Any:
        """Generate spike raster plot.

        Reads spike data directly from the experiment's results and produces a
        raster plot with one row per neuron. When network size information is
        available, silent neurons are included as empty rows so the full network
        is visualized.

        Args:
            output_file: Optional path to save the plot as a PNG. If None,
                the plot is displayed interactively.

        Returns:
            matplotlib.figure.Figure: The generated figure.

        Raises:
            ArtifactError: If spike data is missing or malformed.
        """
        logger.info("Generating raster plot")

        spikes_data = self.experiment._results.get("spikes")
        if spikes_data is None:
            raise ArtifactError(
                "No spike data found in experiment results. "
                "Ensure the experiment was executed with spike recording enabled."
            )

        neuron_ids = spikes_data.get("neuron_ids", [])
        timestamps = spikes_data.get("timestamps", [])

        if len(neuron_ids) != len(timestamps):
            raise ArtifactError(
                f"Spike data is malformed: neuron_ids length ({len(neuron_ids)}) "
                f"does not match timestamps length ({len(timestamps)})"
            )

        # Build per-neuron spike time lists keyed by neuron id
        spikes_by_neuron: dict[int, list[float]] = {}
        for nid, ts in zip(neuron_ids, timestamps, strict=False):
            key = int(nid)
            spikes_by_neuron.setdefault(key, []).append(ts)

        network = getattr(self.experiment, "network", None)
        node_list: list[str] = getattr(network, "_node_list", []) if network else []

        if node_list:
            neuron_ids_to_plot = list(range(len(node_list)))
        else:
            neuron_ids_to_plot = sorted(spikes_by_neuron.keys())

        neuron_names = []
        spike_times_list = []
        for neuron_id in neuron_ids_to_plot:
            neuron_name = node_list[neuron_id] if node_list else str(neuron_id)
            neuron_names.append(neuron_name)
            spike_times_list.append(np.asarray(spikes_by_neuron.get(neuron_id, [])))

        # Sort neurons alphabetically for consistent y-axis ordering.
        sorted_rows = sorted(
            zip(neuron_names, spike_times_list, strict=False),
            key=lambda row: row[0].lower(),
        )
        if sorted_rows:
            neuron_names, spike_times_list = map(list, zip(*sorted_rows, strict=False))
        else:
            neuron_names, spike_times_list = [], []

        active_neurons = sum(1 for spikes in spike_times_list if len(spikes) > 0)
        logger.info(
            "Raster summary: total_neurons=%d active_neurons=%d",
            len(neuron_names),
            active_neurons,
        )

        fig_height = max(16, len(neuron_names) * 0.08)
        fig, ax = plt.subplots(figsize=(_FIGURE_WIDTH_IN, fig_height))

        for i, (_, spike_times) in enumerate(
            zip(neuron_names, spike_times_list, strict=False)
        ):
            ax.scatter(
                spike_times, [i] * len(spike_times), marker="|", s=100, c="black"
            )

        # Make every neuron row visible, even if it has no spikes.
        num_neurons = len(neuron_names)
        if num_neurons:
            if timestamps:
                t_min = float(min(timestamps))
                t_max = float(max(timestamps))
                if t_min == t_max:
                    t_max = t_min + 1.0
            else:
                config = getattr(self.experiment, "config", None)
                t_min = 0.0
                t_max = float(getattr(config, "simulation_time", 1.0))

            ax.hlines(
                y=range(num_neurons),
                xmin=t_min,
                xmax=t_max,
                colors="gray",
                linewidth=0.2,
                alpha=0.08,
            )
            ax.set_ylim(-0.5, num_neurons - 0.5)
            ax.invert_yaxis()

        if neuron_names:
            ax.set_yticks(range(len(neuron_names)))
            ax.set_yticklabels(neuron_names, fontsize=_NEURON_LABEL_FONTSIZE)

        ax.set_xlabel("Time Step")
        ax.set_ylabel("Neuron")
        ax.set_title(f"Spike Raster Plot ({len(neuron_names)} neurons)")
        ax.grid(True, alpha=0.3, axis="x")

        plt.tight_layout()

        output_file = Path(output_file) if output_file else Path("raster_plot.png")
        plt.savefig(
            self.experiment.output_dir / output_file, dpi=_SAVE_DPI, bbox_inches="tight"
        )
        logger.info(
            f"Raster plot saved as '{output_file}' ({len(neuron_names)} neurons)"
        )
        return fig

    def _resolve_vth(self) -> float | None:
        """Resolve the voltage threshold from the experiment's network.

        Looks up ``vth`` in ``experiment.network._processes`` (custom_params)
        for the first neuron, which stores the params forwarded to the Lava
        process constructor.  Returns ``None`` when the value cannot be found.

        Returns:
            The ``vth`` value as a float, or ``None`` if not available.
        """
        network = getattr(self.experiment, "network", None)
        if network is None:
            return None

        processes = getattr(network, "_processes", {})
        node_list = getattr(network, "_node_list", [])

        # Try to get vth from the first neuron's custom_params
        for node_id in node_list:
            process_info = processes.get(node_id, {})
            custom_params = process_info.get("custom_params", {})
            if "vth" in custom_params:
                try:
                    return float(custom_params["vth"])
                except (TypeError, ValueError):
                    logger.debug(
                        "Could not convert vth=%r for node '%s' to float; skipping",
                        custom_params["vth"],
                        node_id,
                    )

        return None

    def plot_voltage_heatmap(
        self,
        output_file: str | Path | None = None,
        neuron_names_to_plot: list[str] | None = None,
        vth: float | None = None,
    ) -> Any:
        """Generate a membrane-voltage heatmap for neurons.

        Visualizes ``experiment._results['states']['voltage']`` with neurons on the
        y-axis and time on the x-axis. Handles both common storage layouts:
        ``(n_neurons, n_timesteps)`` and ``(n_timesteps, n_neurons)``.

        The colormap ceiling (``vmax``) is resolved in the following priority order:

        1. Explicit ``vth`` kwarg if provided.
        2. ``vth`` read from ``experiment.network`` neuron params.
        3. Maximum observed voltage value (current behaviour), with a warning.

        Args:
            output_file: Optional path to save the plot as a PNG. If None,
                defaults to ``voltage_heatmap.png``.
            neuron_names_to_plot: Optional list of neuron names to include.
                If None, all neurons are plotted. Names can be either full node
                names (e.g. ``PLML[0]``) or base names (e.g. ``PLML``).
            vth: Optional voltage threshold to use as the colormap ceiling.
                When provided, overrides any value extracted from the network.
                Useful for post-hoc plotting from saved artifacts where the
                network object is unavailable.

        Returns:
            matplotlib.figure.Figure: The generated figure.

        Raises:
            ArtifactError: If voltage data is missing or malformed.
        """
        logger.info("Generating voltage heatmap")

        states_data = self.experiment._results.get("states")
        if states_data is None:
            raise ArtifactError(
                "No state data found in experiment results. "
                "Ensure the experiment was executed with voltage recording enabled."
            )

        voltage_data = states_data.get("voltage")
        if voltage_data is None:
            raise ArtifactError(
                "No voltage data found in experiment results['states']."
            )

        voltages = np.asarray(voltage_data, dtype=float)
        if voltages.ndim != 2:
            raise ArtifactError(
                f"Voltage data is malformed: expected 2D array, got shape {voltages.shape}"
            )

        config = getattr(self.experiment, "config", None)
        network = getattr(self.experiment, "network", None)
        node_list: list[str] = getattr(network, "_node_list", []) if network else []
        num_known_neurons = len(node_list)

        # Normalize to neurons-first shape: (n_neurons, n_timesteps)
        if num_known_neurons:
            if (
                voltages.shape[0] == num_known_neurons
                and voltages.shape[1] != num_known_neurons
            ):
                voltage_by_neuron = voltages
            elif (
                voltages.shape[1] == num_known_neurons
                and voltages.shape[0] != num_known_neurons
            ):
                voltage_by_neuron = voltages.T
            else:
                expected_steps = 0
                if config is not None:
                    simulation_time = getattr(config, "simulation_time", None)
                    timestep = getattr(config, "timestep", None)
                    if simulation_time is not None and timestep:
                        expected_steps = int(round(simulation_time / timestep))

                first_dim_delta = abs(voltages.shape[0] - expected_steps)
                second_dim_delta = abs(voltages.shape[1] - expected_steps)
                voltage_by_neuron = (
                    voltages if second_dim_delta < first_dim_delta else voltages.T
                )
        else:
            voltage_by_neuron = (
                voltages if voltages.shape[0] <= voltages.shape[1] else voltages.T
            )

        n_neurons, n_timesteps = voltage_by_neuron.shape

        if node_list and len(node_list) == n_neurons:
            neuron_names = node_list
        else:
            neuron_names = [str(i) for i in range(n_neurons)]

        sort_idx = sorted(range(n_neurons), key=lambda i: neuron_names[i].lower())
        neuron_names_sorted = [neuron_names[i] for i in sort_idx]
        voltage_sorted = voltage_by_neuron[sort_idx, :]

        if neuron_names_to_plot is not None:
            if not isinstance(neuron_names_to_plot, list) or not all(
                isinstance(name, str) for name in neuron_names_to_plot
            ):
                raise ArtifactError(
                    "neuron_names_to_plot must be a list of strings when provided"
                )

            requested_names = {
                name.strip().lower()
                for name in neuron_names_to_plot
                if isinstance(name, str) and name.strip()
            }
            if not requested_names:
                raise ArtifactError(
                    "neuron_names_to_plot was provided but contains no valid names"
                )

            selected_indices = []
            for idx, neuron_name in enumerate(neuron_names_sorted):
                normalized_name = neuron_name.lower()
                base_name = neuron_name.split("[", 1)[0].lower()
                if normalized_name in requested_names or base_name in requested_names:
                    selected_indices.append(idx)

            if not selected_indices:
                raise ArtifactError(
                    "None of the requested neuron_names_to_plot matched available neurons"
                )

            neuron_names_sorted = [neuron_names_sorted[i] for i in selected_indices]
            voltage_sorted = voltage_sorted[selected_indices, :]
            n_neurons = len(neuron_names_sorted)

        timestep_seconds = float(getattr(config, "timestep", 1.0)) if config else 1.0
        # Row r is the state after update r + 1, at (r + 1) * dt.
        time_ms = (np.arange(n_timesteps, dtype=float) + 1) * timestep_seconds * 1000.0

        fig_height = max(16, n_neurons * 0.08)
        fig, ax = plt.subplots(figsize=(_FIGURE_WIDTH_IN, fig_height))

        x_max = float(time_ms[-1]) if n_timesteps > 1 else float(time_ms[0] + 1.0)
        voltage_clipped = np.maximum(voltage_sorted, 0.0)

        # Resolve vmax: explicit kwarg → network vth → observed max (with warning)
        if vth is not None:
            vmax = float(vth)
            colorbar_label = f"Voltage (vth = {vmax})"
        else:
            network_vth = self._resolve_vth()
            if network_vth is not None:
                vmax = network_vth
                colorbar_label = f"Voltage (vth = {vmax})"
            else:
                vmax = float(np.max(voltage_clipped)) if voltage_clipped.size > 0 else 1.0
                logger.warning(
                    "vth not available from experiment network; "
                    "falling back to observed voltage maximum for colormap scale. "
                    "Heatmaps generated this way are not comparable across runs."
                )
                colorbar_label = "Voltage"

        if vmax <= 0:
            vmax = 1.0
        image = ax.imshow(
            voltage_clipped,
            aspect="auto",
            origin="lower",
            cmap=_HEATMAP_CMAP,
            interpolation="nearest",
            vmin=0,
            vmax=vmax,
            extent=[float(time_ms[0]), x_max, -0.5, n_neurons - 0.5],
        )

        ax.set_yticks(range(n_neurons))
        ax.set_yticklabels(neuron_names_sorted, fontsize=_NEURON_LABEL_FONTSIZE)
        ax.invert_yaxis()

        target_name = ""
        if config is not None:
            params = getattr(config, "parameters", {})
            if isinstance(params, dict):
                target_name = params.get("target", "")

        if target_name:
            ax.set_title(
                f"Membrane potentials of {n_neurons} neuron(s) ({target_name})"
            )
        else:
            ax.set_title(f"Membrane potentials of {n_neurons} neuron(s)")

        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Neuron")

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(colorbar_label)

        plt.tight_layout()

        output_file = Path(output_file) if output_file else Path("voltage_heatmap.png")
        plt.savefig(
            self.experiment.output_dir / output_file, dpi=_SAVE_DPI, bbox_inches="tight"
        )
        logger.info(
            f"Voltage heatmap saved as '{output_file}' ({n_neurons} neurons, "
            f"{n_timesteps} timesteps)"
        )
        return fig
