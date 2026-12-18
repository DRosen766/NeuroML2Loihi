# NeuroML2Loihi

A toolchain that takes a neuroscience model described in
[**NeuroML**](https://neuroml.org) — with a [**LEMS**](https://lems.github.io/LEMS/)
experiment defining the simulation — parses them into a unified intermediate
representation (a NetworkX graph plus a `Configuration`), and compiles that
representation into executable **Loihi 2** runs — on either the Loihi 2 simulator
or real hardware — so the same biological model runs reproducibly across backends.

NeuroML and LEMS are open, community-developed standards from the
[NeuroML project](https://neuroml.org); this toolchain only consumes them, it does
not define them.

```{toctree}
:maxdepth: 2
:caption: Guide

00_overview
01_architecture
02_ir
03_parsers
04_experiments
05_backends
06_comparison
07_shared_inputs
08_scalable_ir
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```

## Quick start

Install the package (Lava must be installed separately from source — see the
[README](https://github.com/DRosen766/NeuroML2Loihi)):

```bash
pip install -e ".[dev]"
```

Parse a model, assemble a network, and run it on the simulator:

```python
from neuroml2loihi.parsers import NMLParser, LEMSParser
from neuroml2loihi.networks import Network
from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.experiments import Experiment

graph = NMLParser("model.nml").parse()
config = LEMSParser("experiment.lems.xml").parse()

network = Network(graph, config)
backend = SimulatorBackend(config)

experiment = Experiment(network=network, backend=backend, config=config)
experiment.execute()
experiment.save_artifacts("runs/my_run")
```

## Indices

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
