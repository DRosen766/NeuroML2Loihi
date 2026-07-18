# Backends

The `backends` module encapsulates the platform-specific configuration needed to execute a network on the Loihi 2 simulator or hardware. Each backend exposes a `backend` property that references the appropriate Lava configuration class.

**Note:** The backends module requires Intel's Lava framework. Without Lava installed, it cannot be imported and raises an `ImportError` — the backend classes directly reference Lava configuration classes.

## Backend Classes

| Class | Purpose | `backend` property returns |
| --- | --- | --- |
| `Backend` | Base class defining the interface | — |
| `SimulatorBackend` | Software simulation, no hardware required | `Loihi2SimCfg` class |
| `HardwareBackend` | Execution on physical Loihi 2 hardware | `Loihi2HwCfg` class |

All backends take a `Configuration` and expose `config` plus `backend_params` (a dict of any extra keyword arguments passed at construction). The returned Lava classes live in `lava.magma.core.run_configs` and can be instantiated as needed:

```python
from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.ir.config import Configuration

config = Configuration(simulation_time=1.0, timestep=0.001)
backend = SimulatorBackend(config)

BackendClass = backend.backend  # Loihi2SimCfg class
lava_config = BackendClass()    # instantiate when needed
```

## Usage with Experiment

Backends are typically passed to an `Experiment` alongside a `Network`:

```python
from neuroml2loihi.networks import Network
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.parsers import NMLParser, LEMSParser

graph = NMLParser("model.nml").parse()
config = LEMSParser("simulation.xml").parse()

network = Network(graph=graph, config=config)
backend = SimulatorBackend(config)

experiment = Experiment(network=network, backend=backend, config=config)
results = experiment.execute()
```

## See Also

- [Architecture](./01_architecture.md) — Overall system architecture
- [Experiments](./04_experiments.md) — Running experiments with backends
- [Configuration](./02_ir.md) — Configuration settings
