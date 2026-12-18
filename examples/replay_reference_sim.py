"""Replay a NEURON reference run's recorded inputs through N2L (simulator).

N2L sees exactly the Poisson trains NEURON recorded, so any difference from the
reference comes from the simulator or substrate, not from different random
draws. Every parameter is derived from the run's own NML.

Examples::

    # Everything from a reference run directory (*.net.nml, LEMS_*.xml,
    # <pop>.input_spikes, v_init.json)
    python examples/replay_reference_sim.py \\
        --reference-dir ~/Downloads/PyNN_Brunel2000_N25/PyNN_Brunel2000exp_N25

    # Explicit files
    python examples/replay_reference_sim.py --nml net.nml --lems LEMS.xml \\
        --input-spikes expoisson=expoisson.input_spikes \\
        --input-spikes inpoisson=inpoisson.input_spikes

Outputs, next to N2L's own artifacts (``metadata.json`` lists every input
file with its sha256, and ``mapping.json`` holds the derived parameters):

* ``<pop>_v.dat``: time (s) and one voltage column (V) per cell, in NEURON
  time ``(m + 1) * dt``;
* ``<pop>.spikes``: TIME_ID spike times (s) and cell index.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.ir.config import OutputFileSpec
from neuroml2loihi.networks import Network
from neuroml2loihi.parsers import LEMSParser, NMLParser
from neuroml2loihi.reference import load_reference_run

logger = logging.getLogger("replay_reference_sim")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-dir", type=Path, help="NEURON reference run directory")
    parser.add_argument("--nml", type=Path, help="network file (default: from --reference-dir)")
    parser.add_argument("--lems", type=Path, help="LEMS file (default: from --reference-dir)")
    parser.add_argument(
        "--input-spikes",
        action="append",
        default=[],
        metavar="POP=FILE",
        help="TIME_ID spike file for a spike-source population (repeatable; "
        "overrides files found in --reference-dir)",
    )
    parser.add_argument(
        "--allow-missing-inputs",
        action="store_true",
        help="regenerate inputs of populations without a recorded file "
        "(statistical comparison only)",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/replay_reference_sim"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()

    instances: dict[str, dict[str, float]] = {}
    if args.reference_dir:
        run = load_reference_run(
            args.reference_dir,
            nml=args.nml,
            lems=args.lems,
            allow_missing_inputs=args.allow_missing_inputs or bool(args.input_spikes),
        )
        graph, config, instances = run.build()
    else:
        if not (args.nml and args.lems):
            raise SystemExit("give --reference-dir, or both --nml and --lems")
        graph = NMLParser(args.nml).parse()
        config = LEMSParser(args.lems).parse()

    files = dict(config.parameters.get("input_spike_files") or {})
    for item in args.input_spikes:
        pop, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--input-spikes expects POP=FILE, got {item!r}")
        files[pop] = str(Path(path).expanduser())
    if files:
        config.set_parameter("input_spike_files", files)

    # Record every cell's spikes (N2L records the OutputFile with id "spikes").
    config.output_files = [spec for spec in config.output_files if spec.id != "spikes"] + [
        OutputFileSpec(
            id="spikes",
            file_name="n2l.spikes",
            columns=[
                {"id": n, "quantity": f"{n.split('[')[0]}/{n.split('[')[1][:-1]}/cell/v"}
                for n in graph.nodes
            ],
        )
    ]

    network = Network(graph, config, backend="sim", instances=instances)
    experiment = Experiment(network, SimulatorBackend(config), config)
    results = experiment.execute()
    experiment.save_artifacts(args.output)
    _write_reference_layout(network, config, results, args.output)
    for record in network.input_files:
        logger.info(
            "replayed %s: %d spikes, %d sources, sha256 %s…",
            Path(record["path"]).name,
            record["spikes"],
            record["sources"],
            record["sha256"][:12],
        )
    logger.info("Results in %s", args.output)


def _write_reference_layout(network, config, results, out: Path) -> None:
    """Write ``<pop>_v.dat`` / ``<pop>.spikes`` in the jNeuroML/NEURON layout."""
    v_scale = network.mapping_record["v_scale_units_per_volt"]
    rest = {}
    for node in network._node_list:
        attrs = network.graph.graph["components"][network.graph.nodes[node]["component"]]
        rest_mv = attrs["attributes"].get("v_rest")
        rest[node] = float(rest_mv) * 1e-3 if rest_mv is not None else 0.0
    volts = np.asarray(results["states"]["voltage"], float) / v_scale
    t = (np.arange(volts.shape[0]) + 1) * config.timestep
    ids = np.asarray(results["spikes"]["neuron_ids"], int)
    times = np.asarray(results["spikes"]["timestamps"], float)

    pops: dict[str, list[tuple[int, str]]] = {}
    for node in network._node_list:
        pop, idx = node.split("[")
        pops.setdefault(pop, []).append((int(idx[:-1]), node))
    for pop, cells in pops.items():
        cells.sort()
        cols = [volts[:, network._node_to_idx[n]] + rest[n] for _, n in cells]
        np.savetxt(out / f"{pop}_v.dat", np.column_stack([t, *cols]), fmt="%.6e", delimiter="\t")
        rows = [(ts, k) for k, node in cells for ts in times[ids == network._node_to_idx[node]]]
        rows.sort()
        with open(out / f"{pop}.spikes", "w") as f:
            for ts, k in rows:
                f.write(f"{ts:.9g}\t{k}\n")


if __name__ == "__main__":
    main()
