# Experiment

The `Experiment` class runs an assembled network on a backend and persists the results as artifacts.

## Overview

An `Experiment` ties together three things:

- **Network** — the assembled neural network structure
- **Backend** — the execution target (`SimulatorBackend` or `HardwareBackend`)
- **Configuration** — runtime and simulation settings

It exposes two methods: `execute()` to run, and `save_artifacts()` to write results to disk.

## Usage

```python
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.networks import Network
from neuroml2loihi.backends import SimulatorBackend
from neuroml2loihi.parsers import NMLParser, LEMSParser

graph = NMLParser("model.nml").parse()
config = LEMSParser("simulation.xml").parse()

# Assembly happens automatically in the Network constructor
network = Network(graph=graph, config=config)
backend = SimulatorBackend(config)

experiment = Experiment(network=network, backend=backend, config=config)
results = experiment.execute()
experiment.save_artifacts(output_dir="runs/my_experiment")
```

To compare backends, reuse the same `network` and swap the backend:

```python
from neuroml2loihi.backends import HardwareBackend

hw_experiment = Experiment(network, HardwareBackend(config), config)
hw_experiment.execute()
hw_experiment.save_artifacts("runs/hardware_run")
```

### Results Structure

`execute()` returns a dictionary:

```python
{
    "metadata": {
        "timestamp": "2024-01-15T10:30:00.000000",
        "backend": "SimulatorBackend",
        "config": {"simulation_time": 1.0, "timestep": 0.001},
        "network_info": {"num_nodes": 10, "num_edges": 15},
    },
    "spikes": {
        "neuron_ids": [...],    # Neuron IDs that spiked
        "timestamps": [...],    # Spike timestamps
    },
    "states": {
        "voltage": [...],       # Voltage traces
        "current": [...],       # Current traces
    },
}
```

### Artifacts

`save_artifacts()` writes a standardized directory:

```
runs/my_experiment/
├── metadata.json   # Experiment metadata
├── spikes.json     # Spike train data
├── states.json     # State traces
└── results.json    # Complete results
```

With no `output_dir`, a timestamped directory (e.g. `runs/run_20240115_103000/`) is created automatically.

## LEMS-Specified Recording

The LEMS file's `<OutputFile>` elements decide what gets recorded. Each is parsed into an `OutputFileSpec` on the `Configuration` (see `config.output_files`), and its `id` attribute sets the semantics:

- `<OutputFile id="spikes" ...>` — **the spike spec.** Spike recorders are created *only* for the neurons listed in its `<OutputColumn>` entries. Column order sets the `.dat` column order. If absent, no spikes are recorded.
- Any other `<OutputFile id="..." ...>` — **a voltage column spec.** Voltage is always recorded for every neuron; these specs only select which columns are written (and in what order) to their `.dat` file.

```xml
<!-- Voltage column spec: writes these 2 neurons to neurons_v.dat. -->
<OutputFile id="neurons_v" fileName="neurons_v.dat">
    <OutputColumn id="neuron_A_v" quantity="neuron_A/0/cell/v"/>
    <OutputColumn id="neuron_B_v" quantity="neuron_B/0/cell/v"/>
</OutputFile>

<!-- Spike spec: spike recorders created ONLY for these neurons. -->
<OutputFile id="spikes" fileName="neurons.spikes.dat">
    <OutputColumn id="neuron_A_v" quantity="neuron_A/0/cell/v"/>
</OutputFile>
```

On both backends, voltage uses one recorder over the full `neuron_process.v` (a `Monitor` on the simulator, a `StateProbe` on hardware), while spikes use one per-neuron recorder chain per unique neuron in the spike spec. `.dat` writing iterates `config.output_files`, producing columns in spec order; duplicates and unresolved names are written as zeros with a per-column warning.

### Hardware Voltage Scaling

Loihi 2 stores neuron voltages with an internal scaling factor of **2⁶ (64×)**. Hardware probe data is divided by `2**6` before it is returned, so all downstream consumers (including `plot_voltage_heatmap`) see correctly-scaled voltages with no caller-side adjustment.

For the full `Experiment` constructor, `execute()`, and `save_artifacts()`
signatures, see the {doc}`API Reference <api>`.

## Integration with Analysis

Saved artifacts feed the analysis and comparison tools:

```python
from neuroml2loihi.analysis import Plotter
from neuroml2loihi.comparison import Comparison

experiment.execute()
experiment.save_artifacts("runs/my_run")

# Plotter takes the executed Experiment object
plotter = Plotter(experiment)
plotter.plot_raster()
plotter.plot_voltage_heatmap()

# Comparison scores an executed experiment against a reference .dat file
comparison = Comparison(experiment=experiment, spike_dat_file_path="reference_spikes.dat")
result = comparison.victor_purpura_distance()
```

See [Output Comparison](06_comparison.md) for the full comparison API.

## See Also

- [Architecture](./01_architecture.md) - Network assembly overview
- [Backends](./05_backends.md) - Backend execution
- [Configuration](./02_ir.md) - Configuration settings
- [API Reference](./api.rst) - `analysis.plotter` and full API
- [Output Comparison](./06_comparison.md) - Cross-backend spike & voltage comparison
