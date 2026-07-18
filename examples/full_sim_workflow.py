"""Full simulator workflow example.

This script runs the parse -> assemble -> execute -> save -> compare flow for a
single parameter set. Inline constants are exposed as CLI flags.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lava.proc.dense.process import Dense
from lava.proc.lif.process import LIF
from lava.utils.weightutils import SignMode

from neuroml2loihi.analysis import Plotter
from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.comparison import Comparison, convert_voltage_dat_to_spike_dat
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.mappings import get_mapping, register_mapping
from neuroml2loihi.networks import Network
from neuroml2loihi.parsers import LEMSParser, NMLParser

logger = logging.getLogger(__name__)


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run full simulator workflow example")
    parser.add_argument(
        "--nml-file",
        type=Path,
        default=Path("examples/input_files/c302_A_PLM.net.nml"),
        help="Path to NeuroML network file",
    )
    parser.add_argument(
        "--lems-file",
        type=Path,
        default=Path("examples/input_files/LEMS_c302_A_PLM.xml"),
        help="Path to LEMS configuration file",
    )
    parser.add_argument(
        "--reference-voltage-file",
        type=Path,
        default=None,
        help="Reference voltage .dat file for cross-correlation comparison",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output run directory (default: auto-generated from params)",
    )
    parser.add_argument("--vth", type=float, default=2_000_000.0, help="LIF vth")
    parser.add_argument("--du", type=float, default=0.001, help="LIF du")
    parser.add_argument("--dv", type=float, default=0.0005, help="LIF dv")
    parser.add_argument(
        "--recurrent-scale",
        type=float,
        default=158.49,
        help="Recurrent weight scale factor",
    )
    parser.add_argument(
        "--input-scale",
        type=float,
        default=2.857,
        help="Input weight scale factor",
    )
    parser.add_argument(
        "--conversion-threshold",
        type=float,
        default=18.0,
        help="Threshold for voltage->spike conversion",
    )
    parser.add_argument(
        "--refractory-period",
        type=float,
        default=0.0,
        help="Refractory period for voltage->spike conversion",
    )
    parser.add_argument(
        "--focus-neurons",
        nargs="*",
        default=["AVAL", "AVAR", "AVBL", "AVBR", "PLML", "PLMR"],
        help="Optional neuron names for focused voltage heatmap",
    )
    parser.add_argument(
        "--skip-voltage-conversion",
        action="store_true",
        default=False,
        help="Skip the voltage .dat -> spike .dat conversion step",
    )
    return parser


def _extract_model_type(nml_file: Path) -> str:
    """Extract the model type from the NML filename.

    For example, ``c302_A_Full.net.nml`` yields ``Full``.
    Falls back to the full base name if no underscore is found.
    """
    # Strip compound extensions (e.g. .net.nml) by splitting on the first dot
    name = nml_file.expanduser().name
    base = name.split(".")[0]
    parts = base.split("_")
    return parts[-1] if len(parts) > 1 else base


def _build_default_output_path(
    config,
    nml_file: Path,
    vth: float,
    du: float,
    dv: float,
    recurrent_scale: float,
    input_scale: float,
) -> Path:
    model_type = _extract_model_type(nml_file)
    run_name = (
        f"sim_{model_type}_{config.simulation_time}s_{config.timestep * 1000}ms_step_"
        f"{vth}Vth_DU{du}_DV{dv}_"
        f"recScale{int(recurrent_scale)}_inputScale{int(input_scale)}"
    )
    return Path("runs") / run_name


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _create_parser().parse_args()

    graph = NMLParser(args.nml_file.expanduser()).parse()
    config = LEMSParser(args.lems_file.expanduser()).parse()

    get_mapping()
    register_mapping("iafCell", LIF, params={"vth": args.vth, "du": args.du, "dv": args.dv})
    register_mapping("expTwoSynapse", Dense, params={"sign_mode": SignMode.MIXED})

    network = Network(
        graph=graph,
        config=config,
        recurrent_weight_scale_factor=args.recurrent_scale,
        input_weight_scale_factor=args.input_scale,
    )

    experiment = Experiment(network=network, backend=SimulatorBackend(config), config=config)
    experiment.execute()

    output_path = args.output_path or _build_default_output_path(
        config,
        nml_file=args.nml_file,
        vth=args.vth,
        du=args.du,
        dv=args.dv,
        recurrent_scale=args.recurrent_scale,
        input_scale=args.input_scale,
    )
    experiment.save_artifacts(output_path)
    logger.info("Workflow complete. Results saved to %s", output_path)

    if not args.skip_voltage_conversion:
        nml_base = Path(args.nml_file.expanduser().stem).stem
        voltage_dat = output_path / Path(config.output_file).name
        convert_voltage_dat_to_spike_dat(
            voltage_dat,
            output_path / f"{nml_base}_converted_from_voltage.spikes.dat",
            threshold=args.conversion_threshold,
            refractory_period=args.refractory_period,
        )

    if args.reference_voltage_file is not None:
        reference_voltage_file = args.reference_voltage_file.expanduser()
        if reference_voltage_file.exists():
            comparison = Comparison(
                experiment=experiment,
                voltage_dat_file_path=reference_voltage_file,
            )
            voltage_result = comparison.cross_correlation_function()

            plt.figure(figsize=(12, 6))
            for pair_idx in range(len(voltage_result[0])):
                plt.plot(voltage_result[:, pair_idx], label=f"Pair {pair_idx}")
            plt.xlabel("Time")
            plt.ylabel("Cross-correlation")
            plt.title("Voltage Cross-correlation Function - All Pairs")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "voltage_cross_correlation_all_pairs.png")
            plt.close()

            for pair_idx in range(len(voltage_result[0])):
                logger.info(
                    "Voltage cross-correlation pair %d mean=%.4f min=%.4f max=%.4f",
                    pair_idx,
                    float(np.mean(voltage_result[pair_idx, :])),
                    float(np.min(voltage_result[pair_idx, :])),
                    float(np.max(voltage_result[pair_idx, :])),
                )
        else:
            logger.warning("Reference voltage file not found: %s", reference_voltage_file)

    plotter = Plotter(experiment=experiment)
    plotter.plot_raster()
    plotter.plot_voltage_heatmap()
    if args.focus_neurons:
        plotter.plot_voltage_heatmap(
            neuron_names_to_plot=args.focus_neurons,
            output_file="voltage_heatmap_focused.png",
        )


if __name__ == "__main__":
    main()
