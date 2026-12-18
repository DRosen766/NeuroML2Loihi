"""Regression: simulator spike timestamps must be step * dt, not (step * N + idx) * dt.

Runs a real Lava simulation (backend test; enable with --run-backend-tests).
"""

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("lava.proc.lif.process")

from neuroml2loihi.backends import SimulatorBackend  # noqa: E402
from neuroml2loihi.experiments import Experiment  # noqa: E402
from neuroml2loihi.ir.config import Configuration, OutputFileSpec  # noqa: E402
from neuroml2loihi.networks import Network  # noqa: E402

DT = 1e-4
STEPS = 2000
CELL = {
    "leakReversal": "-50mV",
    "thresh": "-30mV",
    "reset": "-50mV",
    "C": "3pF",
    "leakConductance": "0.1nS",
}


def _reference_spike_steps(bias, dv, vth, steps):
    """Float reference of Lava's LIF update with u = 0 and a constant bias."""
    v, out = 0.0, []
    for n in range(steps):
        v = v * (1 - dv) + bias
        if v > vth:
            out.append(n)
            v = 0.0
    return out


def test_spike_timestamps_are_per_neuron_steps():
    graph = nx.MultiDiGraph()
    graph.graph["components"] = {
        "cell": {"type": "iafCell", "attributes": CELL},
        "stim": {
            "type": "pulseGenerator",
            "attributes": {"delay": "0ms", "duration": "1s", "amplitude": "40pA"},
        },
    }
    graph.add_node("A[0]", component="cell")
    graph.add_node("B[0]", component="cell")
    graph.graph["inputs"] = [{"id": "s", "input_id": "0", "target": "B[0]", "component": "stim"}]
    config = Configuration(
        simulation_time=STEPS * DT,
        timestep=DT,
        output_files=[
            OutputFileSpec(
                id="spikes",
                file_name="t.spikes",
                columns=[
                    {"id": "A", "quantity": "A/0/cell/v"},
                    {"id": "B", "quantity": "B/0/cell/v"},
                ],
            )
        ],
    )
    net = Network(graph, config, backend="sim")
    idx_b = net._node_to_idx["B[0]"]
    results = Experiment(net, SimulatorBackend(config), config).execute()

    ids = results["spikes"]["neuron_ids"]
    times = np.asarray(results["spikes"]["timestamps"])
    assert ids
    assert set(ids) == {idx_b}
    assert times.max() < STEPS * DT  # the old bug produced times up to N x the run

    phys = net.mapping_record["neuron"]["physical"]
    ref = _reference_spike_steps(
        float(np.asarray(phys["bias"])[idx_b]), phys["dv"], phys["vth"], STEPS
    )
    steps = np.rint(times / DT).astype(int)
    # The recorder chain (neuron.s_out -> Dense -> Receiver) adds one step, so
    # a spike on update n is recorded at index n + 1; the last one may fall
    # past the end of the run.
    expected = [n + 1 for n in ref if n + 1 < STEPS]
    np.testing.assert_array_equal(steps, expected)


def test_dat_rows_put_spike_on_its_reset_row(tmp_path):
    """Spike and voltage .dat share one time grid: row r at (r + 1) * dt.

    Lava resets ``v`` within the step it spikes, so the spike .dat row of each
    spike must be the voltage .dat row where ``v`` drops, and the time stamps
    must equal the analytic update times.
    """
    import json

    graph = nx.MultiDiGraph()
    graph.graph["components"] = {
        "cell": {"type": "iafCell", "attributes": CELL},
        "stim": {
            "type": "pulseGenerator",
            "attributes": {"delay": "0ms", "duration": "1s", "amplitude": "40pA"},
        },
    }
    graph.add_node("B[0]", component="cell")
    graph.graph["inputs"] = [{"id": "s", "input_id": "0", "target": "B[0]", "component": "stim"}]
    columns = [{"id": "B", "quantity": "B/0/cell/v"}]
    config = Configuration(
        simulation_time=STEPS * DT,
        timestep=DT,
        output_files=[
            OutputFileSpec(id="v", file_name="t.v.dat", columns=columns),
            OutputFileSpec(id="spikes", file_name="t.spikes", columns=columns),
        ],
    )
    net = Network(graph, config, backend="sim")
    exp = Experiment(net, SimulatorBackend(config), config)
    exp.execute()
    exp.save_artifacts(tmp_path)

    v = np.loadtxt(tmp_path / "t.v.dat", ndmin=2)
    s = np.loadtxt(tmp_path / "t.spikes", ndmin=2)
    assert v.shape[0] == s.shape[0] == STEPS
    np.testing.assert_allclose(v[:, 0], (np.arange(STEPS) + 1) * DT, rtol=1e-6)
    np.testing.assert_allclose(s[:, 0], v[:, 0])

    phys = net.mapping_record["neuron"]["physical"]
    ref = _reference_spike_steps(float(np.asarray(phys["bias"])[0]), phys["dv"], phys["vth"], STEPS)
    spike_rows = np.flatnonzero(s[:, 1] > 0)
    # Loop index n of the reference is update n + 1, i.e. row n; the recorder
    # chain's one-step lag drops a spike on the final update.
    np.testing.assert_array_equal(spike_rows, [n for n in ref if n + 1 < STEPS])
    reset_rows = np.flatnonzero(np.diff(v[:, 1]) < 0) + 1
    np.testing.assert_array_equal(spike_rows, reset_rows[: spike_rows.size])

    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["time_convention"] == "end_of_step"


def test_network_quantized_for_other_backend_is_rejected():
    from neuroml2loihi.exceptions import RunError

    graph = nx.MultiDiGraph()
    graph.graph["components"] = {"cell": {"type": "iafCell", "attributes": CELL}}
    graph.add_node("A[0]", component="cell")
    config = Configuration(simulation_time=10 * DT, timestep=DT)
    net = Network(graph, config, backend="hw")
    with pytest.raises(RunError, match="converted for backend 'hw'"):
        Experiment(net, SimulatorBackend(config), config).execute()
