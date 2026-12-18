"""Brunel2000exp_N25 driven by NEURON's recorded Poisson inputs vs NEURON (backend test).

Fixture: the first 20 ms of the NEURON CPU reference run (``tests/fixtures/brunel_exp_n25``).
Full 300 ms run, measured 2026-11-24: E 128/128 spikes (98 % within 0.1 ms),
I 30/30 (100 %), first-20 ms voltage RMSE 0.010-0.016 mV.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lava.proc.lif.process")

from neuroml2loihi.backends import SimulatorBackend  # noqa: E402
from neuroml2loihi.experiments import Experiment  # noqa: E402
from neuroml2loihi.inputs import load_time_id  # noqa: E402
from neuroml2loihi.ir.config import OutputFileSpec  # noqa: E402
from neuroml2loihi.networks import Network  # noqa: E402
from neuroml2loihi.reference import load_reference_run  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "brunel_exp_n25"


def _run_replay(tmp_path_factory, edges=False, record_voltage=True):
    run = load_reference_run(FIXTURE)
    graph, config, instances = run.build(edges=edges)
    config.set_parameter("record_voltage", record_voltage)
    config.output_files = [
        OutputFileSpec(
            id="spikes",
            file_name="n2l.spikes",
            columns=[
                {"id": n, "quantity": f"{n.split('[')[0]}/{n.split('[')[1][:-1]}/c/v"}
                for n in graph.nodes
            ],
        )
    ]
    net = Network(graph, config, backend="sim", instances=instances)
    exp = Experiment(net, SimulatorBackend(config), config)
    results = exp.execute()
    out = tmp_path_factory.mktemp("replay")
    exp.save_artifacts(out)
    return run, net, config, results, out


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    return _run_replay(tmp_path_factory)


def test_every_recorded_input_spike_is_replayed(replay):
    run, net, config, _, _ = replay
    for record in net.input_files:
        trains = load_time_id(record["path"])
        assert record["spikes"] == sum(t.size for t in trains.values())
        assert record["collisions"] == 0
        assert record["off_grid"] == 0
    total_rows = sum(len(r) for r in net.input_rows)
    total_file = sum(r["spikes"] - r["dropped"] for r in net.input_files)
    assert total_rows == total_file


def test_voltage_matches_neuron_first_20ms(replay):
    run, net, config, results, _ = replay
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    volts = np.asarray(results["states"]["voltage"], float) / v_scale
    dt = config.timestep
    t_n2l = (np.arange(volts.shape[0]) + 1) * dt
    for pop, fname in (("E_net", "E_net_v.dat"), ("I_net", "I_net_v.dat")):
        ref = np.loadtxt(FIXTURE / fname)
        mask = t_n2l <= ref[-1, 0]
        for i in range(ref.shape[1] - 1):
            j = net._node_to_idx[f"{pop}[{i}]"]
            v_ref = np.interp(t_n2l[mask], ref[:, 0], ref[:, 1 + i])
            rmse_mv = np.sqrt(np.mean((volts[mask, j] - v_ref) ** 2)) * 1e3
            # one step later gives 0.027-0.032 mV: this catches timing regressions
            assert rmse_mv < 0.025, f"{pop}[{i}] RMSE {rmse_mv:.4f} mV"


def test_spikes_match_neuron(replay):
    _, net, _, results, _ = replay
    ids = np.asarray(results["spikes"]["neuron_ids"])
    times = np.asarray(results["spikes"]["timestamps"])
    for pop, fname in (("E_net", "E_net.spikes"), ("I_net", "I_net.spikes")):
        path = FIXTURE / fname
        ref = np.atleast_2d(np.loadtxt(path)) if path.stat().st_size else np.zeros((0, 2))
        cells = [n for n in net._node_list if n.startswith(f"{pop}[")]
        n2l_count = sum(int(np.sum(ids == net._node_to_idx[c])) for c in cells)
        assert n2l_count == len(ref)
        offsets = []
        for t0, cell in ref:
            mine = times[ids == net._node_to_idx[f"{pop}[{int(cell)}]"]]
            assert mine.size
            offsets.append(np.min(np.abs(mine - t0)))
        offsets = np.asarray(offsets)
        if offsets.size:
            assert np.all(offsets <= 0.5e-3 + 1e-9)
            # 7 of 8 E spikes in the 20 ms fixture (98 % over the full 300 ms run)
            assert np.mean(offsets <= 0.1e-3 + 1e-9) >= 0.85


def test_metadata_records_input_file_hashes(replay):
    run, _, _, _, out = replay
    meta = json.loads((out / "metadata.json").read_text())
    files = {f["population"]: f for f in meta["input_files"]}
    assert set(files) == {"expoisson", "inpoisson"}
    for pop, path in run.input_spike_files.items():
        assert files[pop]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert files[pop]["format"] == "TIME_ID"
        assert files[pop]["rule"].startswith("rint")
    assert meta["config"]["parameters"]["input_spike_files"]["expoisson"].endswith(
        "expoisson.input_spikes"
    )
    mapping = json.loads((out / "mapping.json").read_text())
    assert mapping["mode"] == "derived"


def test_edge_graph_and_spike_only_runs_reproduce_the_replay(replay, tmp_path_factory):
    """Parsing with edges=True or turning voltage off must not change any spike."""
    _, _, _, results, _ = replay
    for kwargs in ({"edges": True}, {"record_voltage": False}):
        _, _, _, other, out = _run_replay(tmp_path_factory, **kwargs)
        assert other["spikes"] == results["spikes"], kwargs
        if not kwargs.get("record_voltage", True):
            assert other["states"]["voltage"] == []
            assert (out / "n2l.spikes").exists()
        else:
            assert other["states"]["voltage"] == results["states"]["voltage"]
