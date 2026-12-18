#!/usr/bin/env python
"""Generate the single-cell NEURON reference fixtures for the mapping regression tests.

Each fixture is one cell driven through one synapse type by a fixed
``spikeArray``. It is simulated with jNeuroML's NEURON export
(``pynml LEMS.xml -neuron``), and the NML, the LEMS and NEURON's voltage
trace and spike times are written to ``tests/fixtures/single_cell/<name>/``.
The gated tests in ``tests/test_single_cell_reference.py`` run the same
files through N2L and compare the results.

Requirements: pyNeuroML (``pynml``) and NEURON with ``nrnivmodl``. Set
``NEURON_HOME`` if jNeuroML cannot find NEURON. For an Anaconda install,
that is the prefix that contains ``bin/nrniv``.

Usage::

    python scripts/make_single_cell_fixtures.py [--out tests/fixtures/single_cell]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SPIKES_MS = (5.0, 5.5, 6.0, 12.0, 20.0, 20.4)

PYNN_CELL = (
    '<{tag} id="cell" cm="0.001" i_offset="0.0" tau_syn_E="{tau}" tau_syn_I="{tau}" '
    'v_init="0.0" tau_m="20.0" tau_refrac="2.0" v_reset="0.0" v_rest="0.0" v_thresh="20.0"/>'
)
IAF_CELL = (
    '<iafCell id="cell" leakReversal="-50mV" thresh="-30mV" reset="-50mV" '
    'C="3pF" leakConductance="0.1nS"/>'
)

FIXTURES = {
    # PyNN current-based cell + native CUBA synapse (charge-exact mapping)
    "expcurr": {
        "cell": PYNN_CELL.format(tag="IF_curr_exp", tau="0.1"),
        "synapse": '<expCurrSynapse id="syn" tau_syn="0.1"/>',
        "weight": "0.1",
        "delay": "0.025ms",
        "step": "0.025ms",
        "length": "30ms",
    },
    # Alpha current mapped to a charge-matched exponential (~tau early)
    "alphacurr": {
        "cell": PYNN_CELL.format(tag="IF_curr_alpha", tau="0.1"),
        "synapse": '<alphaCurrSynapse id="syn" tau_syn="0.1"/>',
        "weight": "0.04",
        "delay": "0.025ms",
        "step": "0.025ms",
        "length": "30ms",
    },
    # c302-style conductance synapse onto iafCell (current-based at V_ref)
    "exptwo": {
        "cell": IAF_CELL,
        "synapse": (
            '<expTwoSynapse id="syn" gbase="0.01nS" erev="0mV" tauDecay="10ms" tauRise="3ms"/>'
        ),
        "weight": "3.0",
        "delay": "0ms",
        "step": "0.02ms",
        "length": "60ms",
    },
}

NML = """<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="{name}">
    {cell}
    {synapse}
    <spikeArray id="sa">
{spikes}
    </spikeArray>
    <network id="{name}">
        <population id="pop" component="cell" size="1" type="populationList">
            <instance id="0"><location x="0" y="0" z="0"/></instance>
        </population>
        <population id="src" component="sa" size="1" type="populationList">
            <instance id="0"><location x="0" y="0" z="0"/></instance>
        </population>
        <projection id="src_pop" presynapticPopulation="src" postsynapticPopulation="pop"
                    synapse="syn">
            <connectionWD id="0" preCellId="../src/0/sa" postCellId="../pop/0/cell"
                          weight="{weight}" delay="{delay}"/>
        </projection>
    </network>
</neuroml>
"""

LEMS = """<Lems>
    <Target component="sim"/>
    <Include file="Cells.xml"/>
    <Include file="Networks.xml"/>
    <Include file="Simulation.xml"/>
    <Include file="PyNN.xml"/>
    <Include file="{name}.net.nml"/>
    <Simulation id="sim" length="{length}" step="{step}" target="{name}" seed="0">
        <OutputFile id="v" fileName="{name}.v.dat">
            <OutputColumn id="v" quantity="pop/0/cell/v"/>
        </OutputFile>
        <OutputFile id="spikes" fileName="{name}.n2l.spikes">
            <OutputColumn id="pop_v" quantity="pop/0/cell/v"/>
        </OutputFile>
        <EventOutputFile id="events" fileName="{name}.spikes" format="TIME_ID">
            <EventSelection id="0" select="pop/0/cell" eventPort="spike"/>
        </EventOutputFile>
    </Simulation>
</Lems>
"""


def write_model(directory: Path, name: str, spec: dict[str, str]) -> None:
    spikes = "\n".join(f'        <spike id="{i}" time="{t}ms"/>' for i, t in enumerate(SPIKES_MS))
    (directory / f"{name}.net.nml").write_text(NML.format(name=name, spikes=spikes, **spec))
    (directory / f"LEMS_{name}.xml").write_text(
        LEMS.format(name=name, step=spec["step"], length=spec["length"])
    )


def run_neuron(directory: Path, name: str) -> None:
    env = dict(os.environ)
    if "NEURON_HOME" not in env and shutil.which("nrniv"):
        env["NEURON_HOME"] = str(Path(shutil.which("nrniv")).resolve().parents[1])
    subprocess.run(
        ["pynml", f"LEMS_{name}.xml", "-neuron", "-run", "-nogui"],
        cwd=directory,
        env=env,
        check=True,
        capture_output=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "tests/fixtures/single_cell")
    parser.add_argument("--only", nargs="*", choices=sorted(FIXTURES))
    args = parser.parse_args()

    for name in args.only or FIXTURES:
        target = args.out / name
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            write_model(work, name, FIXTURES[name])
            run_neuron(work, name)
            for fname in (f"{name}.net.nml", f"LEMS_{name}.xml", f"{name}.v.dat", f"{name}.spikes"):
                shutil.copy(work / fname, target / fname)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
