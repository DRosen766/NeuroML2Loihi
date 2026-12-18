"""Single-cell regression of the built-in mappings against NEURON.

Each fixture in ``tests/fixtures/single_cell/<name>/`` is one cell driven
through one synapse type by a fixed ``spikeArray``, with NEURON's voltage
trace and spike times (regenerate with ``scripts/make_single_cell_fixtures.py``).
This module runs the same NML/LEMS through N2L on the Lava simulator.

Time alignment: Lava's voltage monitor index ``m`` is the state after update
``m + 1``, i.e. NEURON time ``(m + 1) * dt``; recorded N2L spike timestamps
are directly comparable with NEURON's.

Tolerances are set from measured values (2026-11-24) and document each
approximation:

* ``expcurr``: native CUBA match. Same spike count and steps within 1 step
  (first spike on the same step); subthreshold RMSE 0.12 mV. The remaining
  error is in the rising edge: NEURON delivers each event's charge a fraction
  of a step earlier. (The whole-step delay offsets are derived, see the
  built-ins; this residual is within a step and has not been traced further.)
* ``alphacurr``: alpha delivered as a charge-matched exponential, so charge
  arrives about tau early. Spikes come 0.1 ms early.
* ``exptwo``: conductance synapse as a current at V_ref = (E_L + thresh)/2;
  PSP peak 4.6 % low over the first 20 ms. Near threshold the current
  over-drives (NEURON's driving force shrinks), so N2L crosses threshold
  at 32 ms where NEURON stays subthreshold.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lava.proc.lif.process")

from neuroml2loihi.backends import SimulatorBackend  # noqa: E402
from neuroml2loihi.experiments import Experiment  # noqa: E402
from neuroml2loihi.networks import Network  # noqa: E402
from neuroml2loihi.parsers import LEMSParser, NMLParser  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "single_cell"
REST = {"expcurr": 0.0, "alphacurr": 0.0, "exptwo": -0.05}


def _run(name):
    d = FIXTURES / name
    graph = NMLParser(d / f"{name}.net.nml").parse()
    config = LEMSParser(d / f"LEMS_{name}.xml").parse()
    net = Network(graph, config, backend="sim")
    res = Experiment(net, SimulatorBackend(config), config).execute()
    v_scale = net.mapping_record["v_scale_units_per_volt"]
    v_n2l = np.asarray(res["states"]["voltage"], float)[:, 0] / v_scale + REST[name]
    dt = config.timestep
    ref = np.loadtxt(d / f"{name}.v.dat")
    v_nrn = np.interp((np.arange(v_n2l.size) + 1) * dt, ref[:, 0], ref[:, 1])
    spikes_file = d / f"{name}.spikes"
    nrn_spikes = (
        np.atleast_2d(np.loadtxt(spikes_file))[:, 0] if spikes_file.stat().st_size else np.zeros(0)
    )
    return dt, v_n2l, v_nrn, np.asarray(res["spikes"]["timestamps"]), nrn_spikes


def _rmse_mv(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) * 1e3)


def test_exp_curr_synapse_matches_neuron():
    dt, v, ref, spikes, nrn_spikes = _run("expcurr")
    pre = int(5.95e-3 / dt)  # before the first spike
    assert _rmse_mv(v[:pre], ref[:pre]) < 0.2
    assert abs(v[:pre].max() - ref[:pre].max()) < 0.2e-3
    assert len(spikes) == len(nrn_spikes) == 2
    np.testing.assert_allclose(spikes, nrn_spikes, atol=1.01 * dt)
    assert spikes[0] == pytest.approx(nrn_spikes[0], abs=1e-9)


def test_alpha_curr_synapse_spikes_early_by_its_charge_shift():
    dt, v, ref, spikes, nrn_spikes = _run("alphacurr")
    assert len(spikes) == len(nrn_spikes) == 2
    lead = nrn_spikes - spikes
    assert np.all(lead >= 0)  # charge arrives ~tau early: never late
    assert np.all(lead <= 0.15e-3)
    pre = int(5.7e-3 / dt)
    assert _rmse_mv(v[:pre], ref[:pre]) < 1.2


def test_exp_two_synapse_current_approximation():
    dt, v, ref, spikes, nrn_spikes = _run("exptwo")
    first = int(20e-3 / dt)
    assert _rmse_mv(v[:first], ref[:first]) < 1.0
    rest = REST["exptwo"]
    peak_ratio = (v[:first].max() - rest) / (ref[:first].max() - rest)
    assert peak_ratio == pytest.approx(0.954, abs=0.02)
    # Documented divergence near threshold (see module docstring).
    assert len(nrn_spikes) == 0
