"""Comparison class for evaluating outputs across runs and backends."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from neuroml2loihi.exceptions import ArtifactError

if TYPE_CHECKING:
    import neo

logger = logging.getLogger(__name__)


class Comparison:
    """Tool for comparing outputs from multiple runs.

    Enables quantitative comparison of neural dynamics across:
    - Different backends (simulator vs. hardware)
    - Different configurations
    - Reference simulators (when available)

    Provides metrics such as spike train distances, correlation coefficients,
    and regression checks for CI/testing.

    A single ``Comparison`` object can perform both spike and voltage comparisons
    simultaneously when both ``spike_dat_file_path`` and ``voltage_dat_file_path``
    are supplied alongside ``experiment``.
    """

    def __init__(
        self,
        run_dirs: list[str | Path] | None = None,
        experiment: Any | None = None,
        spike_dat_file_path: str | Path | None = None,
        voltage_dat_file_path: str | Path | None = None,
    ) -> None:
        """Initialize comparison with run directories or experiment + .dat file(s).

        Args:
            run_dirs: List of run directories to compare (for cross-run comparison).
            experiment: Experiment object with executed results (for .dat comparison).
            spike_dat_file_path: Path to reference spike .dat file (for spike comparison).
            voltage_dat_file_path: Path to reference voltage .dat file (for voltage
                comparison). May be combined with ``spike_dat_file_path`` on the same
                ``Comparison`` object to enable both spike and voltage analysis.

        Raises:
            FileNotFoundError: If any run directory doesn't exist.
            ValueError: If invalid combination of arguments provided.
            ArtifactError: If experiment/dat_file setup fails.
        """
        # Handle run directories comparison mode
        if run_dirs is not None:
            self.run_dirs = [Path(d) for d in run_dirs]
            for run_dir in self.run_dirs:
                if not run_dir.exists():
                    raise FileNotFoundError(f"Run directory not found: {run_dir}")
            logger.info(f"Initialized Comparison with {len(run_dirs)} runs")
            self._mode = "run_dirs"
            self.experiment = None
            self.spike_dat_file_path = None
            self.voltage_dat_file_path = None
            self._reference_spike_trains = None
            self._experiment_spike_trains = None
            self._reference_voltage_signal = None
            self._experiment_voltage_signal = None

        # Handle experiment comparison mode (spike and/or voltage)
        elif experiment is not None and (
            spike_dat_file_path is not None or voltage_dat_file_path is not None
        ):
            self._init_experiment_comparison(
                experiment, spike_dat_file_path, voltage_dat_file_path
            )

        else:
            raise ValueError(
                "Must provide either run_dirs OR experiment with at least one of "
                "(spike_dat_file_path, voltage_dat_file_path)"
            )

    def _init_experiment_comparison(
        self,
        experiment: Any,
        spike_dat_file_path: str | Path | None,
        voltage_dat_file_path: str | Path | None,
    ) -> None:
        """Initialize experiment comparison mode (spike and/or voltage).

        Args:
            experiment: Experiment object with executed results.
            spike_dat_file_path: Optional path to reference spike .dat file.
            voltage_dat_file_path: Optional path to reference voltage .dat file.

        Raises:
            ArtifactError: If setup fails.
        """
        # Validate experiment attributes
        if not hasattr(experiment, "_results"):
            raise ArtifactError("Experiment object must have '_results' attribute")

        if not hasattr(experiment, "config"):
            raise ArtifactError("Experiment object must have 'config' attribute")

        if experiment._results is None:
            raise ArtifactError(
                "Experiment has no results. Call experiment.execute() first."
            )

        self.experiment = experiment
        self.run_dirs = []

        # Initialise all data attributes to None; populate below as appropriate
        self._reference_spike_trains = None
        self._experiment_spike_trains = None
        self._reference_voltage_signal = None
        self._experiment_voltage_signal = None

        # --- Spike comparison setup ---
        if spike_dat_file_path is not None:
            from neuroml2loihi.comparison.spike_comparison import (
                parse_spike_dat_file,
            )

            self.spike_dat_file_path = Path(spike_dat_file_path)

            # Parse reference spike times directly to sorted list of np.ndarray.
            # No neo wrapping is needed: the torch metrics work with raw float64
            # arrays of spike times in seconds.
            reference_spike_times = parse_spike_dat_file(self.spike_dat_file_path)
            self._reference_spike_trains = [
                np.array(reference_spike_times[k], dtype=np.float64)
                for k in sorted(reference_spike_times.keys())
            ]

            # Extract experiment spike times directly from results dict.
            spike_data = experiment._results.get("spikes", {})
            if not spike_data:
                raise ArtifactError("No spike data found in experiment results")

            neuron_ids = spike_data.get("neuron_ids", [])
            timestamps = spike_data.get("timestamps", [])

            if not neuron_ids or not timestamps:
                logger.warning("No spikes recorded in experiment results")
                self._experiment_spike_trains = []
            else:
                spike_times_by_neuron: dict[int, list[float]] = {}
                for nid, t in zip(neuron_ids, timestamps, strict=False):
                    spike_times_by_neuron.setdefault(nid, []).append(t)
                self._experiment_spike_trains = [
                    np.array(
                        sorted(spike_times_by_neuron[k]), dtype=np.float64
                    )
                    for k in sorted(spike_times_by_neuron.keys())
                ]

            if len(self._reference_spike_trains) != len(
                self._experiment_spike_trains
            ):
                logger.warning(
                    f"Spike neuron count mismatch: reference has "
                    f"{len(self._reference_spike_trains)} neurons, experiment has "
                    f"{len(self._experiment_spike_trains)} neurons"
                )

            logger.info(
                f"Spike comparison ready: "
                f"{len(self._reference_spike_trains)} reference neurons, "
                f"{len(self._experiment_spike_trains)} experiment neurons"
            )
        else:
            self.spike_dat_file_path = None

        # --- Voltage comparison setup ---
        if voltage_dat_file_path is not None:
            from neuroml2loihi.comparison.voltage_comparison import (
                convert_to_neo_analog_signal,
                extract_experiment_voltage_signal,
                parse_voltage_dat_file,
            )

            self.voltage_dat_file_path = Path(voltage_dat_file_path)

            times, voltages = parse_voltage_dat_file(self.voltage_dat_file_path)
            self._reference_voltage_signal = convert_to_neo_analog_signal(
                voltages, times, units="mV", time_units="s"
            )

            self._experiment_voltage_signal = extract_experiment_voltage_signal(
                experiment._results,
                timestep=experiment.config.timestep,
                units="mV",
            )

            ref_neurons = self._reference_voltage_signal.shape[1]
            exp_neurons = self._experiment_voltage_signal.shape[1]
            if ref_neurons != exp_neurons:
                logger.warning(
                    f"Voltage neuron count mismatch: reference has {ref_neurons} "
                    f"neurons, experiment has {exp_neurons} neurons"
                )

            logger.info(
                f"Voltage comparison ready: {ref_neurons} reference neurons, "
                f"{exp_neurons} experiment neurons"
            )
        else:
            self.voltage_dat_file_path = None

        # Set mode string for informational purposes
        if (
            self.spike_dat_file_path is not None
            and self.voltage_dat_file_path is not None
        ):
            self._mode = "experiment_both"
        elif self.spike_dat_file_path is not None:
            self._mode = "experiment_spike_dat"
        else:
            self._mode = "experiment_voltage_dat"

    def victor_purpura_distance(
        self, cost: float = 1.0, device: torch.device | None = None
    ) -> dict[str, Any]:
        """Compute Victor-Purpura distance between experiment and reference spikes.

        The Victor-Purpura distance measures the cost of transforming one spike
        train into another through insertions, deletions, and time shifts of
        spikes.

        Uses a pure PyTorch DP implementation (anti-diagonal iteration) that
        runs on CPU, CUDA, or MPS without any worker processes or thread pools.
        Only the needed cross-distance block (n_exp x n_ref) is computed.

        References:
            Victor & Purpura, J Neurophysiol 76(2):1310-1326, 1996.

        Args:
            cost: Cost factor ``q`` in Hz for spike shifts.  Higher values
                  penalize timing differences more heavily.
            device: PyTorch device for computation (e.g. ``torch.device("cuda")``).
                    Defaults to CPU.

        Returns:
            Dictionary containing:
                - 'pairwise_distances': 2-D array (n_exp x n_ref) of distances
                - 'mean_distance': average distance
                - 'min_distance': minimum distance
                - 'max_distance': maximum distance
                - 'cost_parameter': the ``cost`` value used

        Raises:
            ArtifactError: If computation fails or no spike data is available.
        """
        if (
            self._reference_spike_trains is None
            or self._experiment_spike_trains is None
        ):
            raise ArtifactError(
                "victor_purpura_distance requires spike data. "
                "Initialize with spike_dat_file_path to enable spike comparison."
            )

        try:
            from neuroml2loihi.comparison.torch_spike_metrics import (
                vp_distance_matrix,
            )

            cross_distances = vp_distance_matrix(
                self._experiment_spike_trains,
                self._reference_spike_trains,
                cost=cost,
                device=device,
            )

            result = {
                "pairwise_distances": cross_distances,
                "mean_distance": float(np.mean(cross_distances)),
                "min_distance": float(np.min(cross_distances)),
                "max_distance": float(np.max(cross_distances)),
                "cost_parameter": cost,
            }

            logger.info(
                f"Victor-Purpura distance (cost={cost}): "
                f"mean={result['mean_distance']:.4f}, "
                f"min={result['min_distance']:.4f}, "
                f"max={result['max_distance']:.4f}"
            )

            return result

        except ArtifactError:
            raise
        except Exception as e:
            raise ArtifactError(
                f"Victor-Purpura distance computation failed: {e}"
            ) from e

    def van_rossum_distance(
        self, tau: float = 0.01, device: torch.device | None = None
    ) -> dict[str, Any]:
        """Compute Van Rossum distance between experiment and reference spikes.

        Uses the analytic formula:

            D_VR(A, B) = sqrt(K(A,A) + K(B,B) - 2 * K(A,B))

        where K(X, Y) = sum_{p in X, q in Y} exp(-abs(t_p - t_q) / tau).

        The implementation is fully vectorised in PyTorch and supports CPU,
        CUDA, and MPS devices.  No worker processes are spawned.

        References:
            van Rossum, Neural Comput 13(4):751-763, 2001.
            Elephant ``van_rossum_distance``: https://elephant.readthedocs.io/

        Args:
            tau: Exponential time constant in seconds.
            device: PyTorch device for computation.  Defaults to CPU.

        Returns:
            Dictionary containing:
                - 'pairwise_distances': 2-D array (n_exp x n_ref) of distances
                - 'mean_distance': average distance
                - 'min_distance': minimum distance
                - 'max_distance': maximum distance
                - 'tau_parameter': the ``tau`` value used

        Raises:
            ArtifactError: If computation fails or no spike data is available.
        """
        if (
            self._reference_spike_trains is None
            or self._experiment_spike_trains is None
        ):
            raise ArtifactError(
                "van_rossum_distance requires spike data. "
                "Initialize with spike_dat_file_path to enable spike comparison."
            )

        try:
            from neuroml2loihi.comparison.torch_spike_metrics import (
                van_rossum_distance_matrix,
            )

            cross_distances = van_rossum_distance_matrix(
                self._experiment_spike_trains,
                self._reference_spike_trains,
                tau=tau,
                device=device,
            )

            result = {
                "pairwise_distances": cross_distances,
                "mean_distance": float(np.mean(cross_distances)),
                "min_distance": float(np.min(cross_distances)),
                "max_distance": float(np.max(cross_distances)),
                "tau_parameter": tau,
            }

            logger.info(
                f"Van Rossum distance (tau={tau}s): "
                f"mean={result['mean_distance']:.4f}, "
                f"min={result['min_distance']:.4f}, "
                f"max={result['max_distance']:.4f}"
            )

            return result

        except ArtifactError:
            raise
        except Exception as e:
            raise ArtifactError(f"Van Rossum distance computation failed: {e}") from e

    def cross_correlation_function(
        self,
        channel_pairs: list[list[int]] | None = None,
        n_lags: int | None = None,
        scaleopt: str = "unbiased",
    ) -> neo.AnalogSignal:
        """Compute pairwise cross-correlation between experiment and reference voltages.

        Uses :func:`elephant.signal_processing.cross_correlation_function` on a
        combined signal that concatenates the reference and experiment voltage channels.
        By default, all pairs that compare one reference channel against one experiment
        channel are computed.

        Args:
            channel_pairs: List of ``[ch_i, ch_j]`` index pairs to compute
                cross-correlation for.  Indices refer to channels in the combined
                signal (reference channels first, then experiment channels).  If
                ``None``, every reference–experiment pair is used automatically.
            n_lags: Number of lag steps for the cross-correlation.  If ``None``,
                the length of the signal determines the output length.
            scaleopt: Normalisation option passed to Elephant (``'none'``,
                ``'biased'``, ``'unbiased'``, ``'normalized'``, or ``'coeff'``).
                Default: ``'unbiased'``.

        Returns:
            neo.AnalogSignal of shape ``(2*n_lags+1, n_pairs)`` containing the
            cross-correlation function for each requested channel pair.

        Raises:
            ArtifactError: If computation fails or no voltage data is available.
        """
        if (
            self._reference_voltage_signal is None
            or self._experiment_voltage_signal is None
        ):
            raise ArtifactError(
                "cross_correlation_function requires voltage data. "
                "Initialize with voltage_dat_file_path to enable voltage comparison."
            )

        try:
            import neo as _neo
            from elephant.signal_processing import (
                cross_correlation_function as _ccf,
            )

            ref_sig = self._reference_voltage_signal
            exp_sig = self._experiment_voltage_signal

            n_ref = ref_sig.shape[1]
            n_exp = exp_sig.shape[1]

            # Pair samples by time stamp, then keep the overlap: the
            # reference starts at t = 0, the experiment at t = dt.
            from neuroml2loihi.comparison.voltage_comparison import (
                time_aligned_slices,
            )

            ref_slice, exp_slice = time_aligned_slices(
                ref_sig.times.rescale("s").magnitude,
                exp_sig.times.rescale("s").magnitude,
            )
            ref_sig = ref_sig[ref_slice]
            exp_sig = exp_sig[exp_slice]

            # Build combined signal: (n_samples, n_ref + n_exp)
            import quantities as _pq

            combined_data = np.concatenate(
                [ref_sig.magnitude, exp_sig.magnitude], axis=1
            )
            combined_signal = _neo.AnalogSignal(
                combined_data * _pq.mV,
                t_start=ref_sig.t_start,
                sampling_rate=ref_sig.sampling_rate,
            )

            # Default channel pairs: each reference channel vs each experiment channel
            if channel_pairs is None:
                channel_pairs = [[i, n_ref + i] for i in range(min(n_ref, n_exp))]

            channel_pairs_arr = np.asarray(channel_pairs, dtype=int)

            result = _ccf(
                combined_signal,
                channel_pairs=channel_pairs_arr,
                n_lags=n_lags,
                scaleopt=scaleopt,
            )

            logger.info(
                f"Cross-correlation computed for {len(channel_pairs)} channel pair(s), "
                f"output shape={result.shape}"
            )

            return result

        except ArtifactError:
            raise
        except Exception as e:
            raise ArtifactError(
                f"Cross-correlation function computation failed: {e}"
            ) from e
