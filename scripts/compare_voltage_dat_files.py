"""Compare two voltage .dat files and generate side-by-side plots."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neuroml2loihi.comparison import parse_voltage_dat_file, time_aligned_slices

logger = logging.getLogger(__name__)


@dataclass
class ComparisonData:
    times_a: np.ndarray
    voltages_a: np.ndarray
    times_b: np.ndarray
    voltages_b: np.ndarray


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run voltage comparison and create side-by-side plots for two "
            "voltage .dat files."
        )
    )
    parser.add_argument("voltage_dat_a", type=Path, help="Path to first voltage .dat")
    parser.add_argument("voltage_dat_b", type=Path, help="Path to second voltage .dat")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for plots and summary (default: runs/voltage_compare_<timestamp>)",
    )
    parser.add_argument(
        "--max-traces",
        type=int,
        default=6,
        help="Number of neuron traces to include in side-by-side trace plot",
    )
    parser.add_argument(
        "--scale-b",
        type=float,
        default=1.0,
        help="Multiply all voltages in the second file by this factor",
    )
    parser.add_argument(
        "--shift-b",
        type=float,
        default=0.0,
        help="Add this absolute shift (mV) to all voltages in the second file",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=None,
        help="Optional max value for heatmap color scale (auto if omitted)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity",
    )
    return parser.parse_args()


def _load_and_align(
    path_a: Path,
    path_b: Path,
    scale_b: float = 1.0,
    shift_b: float = 0.0,
) -> ComparisonData:
    times_a, voltages_a = parse_voltage_dat_file(path_a)
    times_b, voltages_b = parse_voltage_dat_file(path_b)
    voltages_b = (voltages_b * scale_b) + shift_b

    # Pair rows by time stamp, not index: NEURON starts at t = 0,
    # N2L at t = dt.
    slice_a, slice_b = time_aligned_slices(times_a, times_b)
    n_samples = slice_a.stop - slice_a.start
    n_neurons = min(voltages_a.shape[1], voltages_b.shape[1])

    if n_samples == 0 or n_neurons == 0:
        raise ValueError("No overlapping samples or neurons available for comparison")

    if n_samples != len(times_a) or n_samples != len(times_b):
        logger.warning(
            "Timepoint mismatch: file A has %d, file B has %d. Comparing the %d "
            "samples that share a time stamp.",
            len(times_a),
            len(times_b),
            n_samples,
        )

    if voltages_a.shape[1] != voltages_b.shape[1]:
        logger.warning(
            "Neuron count mismatch: file A has %d, file B has %d. Truncating to %d.",
            voltages_a.shape[1],
            voltages_b.shape[1],
            n_neurons,
        )

    logger.info(
        "Applied transform to voltage file B: scaled by %s, shifted by %s mV",
        scale_b,
        shift_b,
    )

    return ComparisonData(
        times_a=times_a[slice_a],
        voltages_a=voltages_a[slice_a, :n_neurons],
        times_b=times_b[slice_b],
        voltages_b=voltages_b[slice_b, :n_neurons],
    )


def _compute_metrics(aligned: ComparisonData) -> dict[str, np.ndarray | float]:
    diff = aligned.voltages_a - aligned.voltages_b
    rmse_per_neuron = np.sqrt(np.mean(diff**2, axis=0))
    mae_per_neuron = np.mean(np.abs(diff), axis=0)

    corr_per_neuron = np.zeros(aligned.voltages_a.shape[1], dtype=float)
    for neuron_idx in range(aligned.voltages_a.shape[1]):
        a = aligned.voltages_a[:, neuron_idx]
        b = aligned.voltages_b[:, neuron_idx]
        if np.std(a) == 0 or np.std(b) == 0:
            corr_per_neuron[neuron_idx] = np.nan
        else:
            corr_per_neuron[neuron_idx] = np.corrcoef(a, b)[0, 1]

    return {
        "rmse_per_neuron": rmse_per_neuron,
        "mae_per_neuron": mae_per_neuron,
        "corr_per_neuron": corr_per_neuron,
        "rmse_mean": float(np.nanmean(rmse_per_neuron)),
        "mae_mean": float(np.nanmean(mae_per_neuron)),
        "corr_mean": float(np.nanmean(corr_per_neuron)),
    }


def _plot_heatmaps(
    aligned: ComparisonData,
    output_dir: Path,
    vmax_override: float | None = None,
) -> None:
    vmin = float(min(np.min(aligned.voltages_a), np.min(aligned.voltages_b)))
    vmax_auto = float(max(np.max(aligned.voltages_a), np.max(aligned.voltages_b)))
    vmax = float(vmax_override) if vmax_override is not None else vmax_auto

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    extent_a = [aligned.times_a[0], aligned.times_a[-1], 0, aligned.voltages_a.shape[1]]
    extent_b = [aligned.times_b[0], aligned.times_b[-1], 0, aligned.voltages_b.shape[1]]

    im_a = axes[0].imshow(
        aligned.voltages_a.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=extent_a,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title("Voltage A")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Neuron index")

    axes[1].imshow(
        aligned.voltages_b.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=extent_b,
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Voltage B")
    axes[1].set_xlabel("Time (s)")

    fig.colorbar(im_a, ax=axes, label="Voltage (mV)")
    fig.tight_layout()
    fig.savefig(output_dir / "side_by_side_voltage_heatmaps.png", dpi=150)
    plt.close(fig)


def _plot_traces(aligned: ComparisonData, output_dir: Path, max_traces: int) -> None:
    n_traces = min(max_traces, aligned.voltages_a.shape[1])
    fig, axes = plt.subplots(n_traces, 2, figsize=(14, max(3, n_traces * 2.2)))

    if n_traces == 1:
        axes = np.array([axes])

    for row, neuron_idx in enumerate(range(n_traces)):
        axes[row, 0].plot(aligned.times_a, aligned.voltages_a[:, neuron_idx], linewidth=1)
        axes[row, 0].set_title(f"A - Neuron {neuron_idx}")
        axes[row, 0].set_ylabel("mV")

        axes[row, 1].plot(aligned.times_b, aligned.voltages_b[:, neuron_idx], linewidth=1)
        axes[row, 1].set_title(f"B - Neuron {neuron_idx}")

        if row == n_traces - 1:
            axes[row, 0].set_xlabel("Time (s)")
            axes[row, 1].set_xlabel("Time (s)")

    fig.tight_layout()
    fig.savefig(output_dir / "side_by_side_voltage_traces.png", dpi=150)
    plt.close(fig)


def _write_summary(
    metrics: dict[str, np.ndarray | float],
    output_dir: Path,
    scale_b: float,
    shift_b: float,
) -> None:
    rmse = metrics["rmse_per_neuron"]
    mae = metrics["mae_per_neuron"]
    corr = metrics["corr_per_neuron"]

    summary_path = output_dir / "comparison_summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("Voltage .dat comparison summary\n")
        handle.write("===============================\n")
        handle.write(f"Voltage B scale factor: {scale_b:.6f}\n")
        handle.write(f"Voltage B absolute shift (mV): {shift_b:.6f}\n\n")
        handle.write(f"Mean RMSE: {metrics['rmse_mean']:.6f}\n")
        handle.write(f"Mean MAE: {metrics['mae_mean']:.6f}\n")
        handle.write(f"Mean Pearson correlation: {metrics['corr_mean']:.6f}\n\n")
        handle.write("Per-neuron metrics\n")
        handle.write("neuron_idx\trmse\tmae\tpearson_corr\n")

        for idx in range(len(rmse)):
            handle.write(f"{idx}\t{rmse[idx]:.6f}\t{mae[idx]:.6f}\t{corr[idx]:.6f}\n")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"voltage_compare_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = _load_and_align(
        args.voltage_dat_a.expanduser(),
        args.voltage_dat_b.expanduser(),
        scale_b=args.scale_b,
        shift_b=args.shift_b,
    )
    metrics = _compute_metrics(aligned)

    _plot_heatmaps(aligned, output_dir, vmax_override=args.vmax)
    _plot_traces(aligned, output_dir, max_traces=args.max_traces)
    _write_summary(metrics, output_dir, scale_b=args.scale_b, shift_b=args.shift_b)

    print(f"Saved comparison outputs to: {output_dir}")
    print(
        f"Applied to voltage B: value = value * {args.scale_b:.6f} + {args.shift_b:.6f}"
    )
    print(f"Mean RMSE: {metrics['rmse_mean']:.6f}")
    print(f"Mean MAE: {metrics['mae_mean']:.6f}")
    print(f"Mean Pearson correlation: {metrics['corr_mean']:.6f}")


if __name__ == "__main__":
    main()
