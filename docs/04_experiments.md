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
        "network_info": {"num_nodes": 10, "num_edges": 15},  # num_edges counts connections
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

`num_edges` counts connections, whether they are stored as projection tables or as
edges (`connection_count(graph)`).

### Recording large runs

Recording is the main memory cost of large runs:

- **Voltage** is recorded for every neuron on every step (`num_steps × num_neurons`
  values; about 1.2 GB for Brunel N12500 over 0.3 s). Turn it off with
  `config.set_parameter("record_voltage", False)`, or the string `"false"`. No voltage
  `Monitor` / `StateProbe` is attached, `states["voltage"]` is empty and voltage `.dat`
  files are skipped. Spikes are unaffected.
- **Spikes** are recorded only for the neurons listed in `<OutputFile id="spikes">`.
  Leave that file out to record no spikes. All recorded neurons share one chain: a
  `Sparse` selector (`k × N`, one stored synapse per recorded neuron) → one
  `Receiver(shape=(k,))` → one `Monitor` / `StateProbe`. Its cost grows with `k`, not
  `N²`; on Loihi 2 the Receiver packs onto a few neurocores instead of one per neuron.

### Loihi 2 input and recording

On the hardware backend, external input and recording go through the Loihi 2
embedded CPUs where they can. Each is chosen with a `config.set_parameter(...)`:

| Parameter | Values (default first) | Effect |
|---|---|---|
| `hw_input` | `packed`, `adapter` | `packed`: each step's input spikes travel host → embedded CPU as a bitmask (`ceil(n/32)` words) and a C injector sends them to the input axons. `adapter`: Lava's `PyToNxAdapter`, one word per input per step. Both read a step-grouped sparse source, not a dense `inputs × steps` raster. |
| `hw_input_batch` | auto | Steps of packed input per host message. The default is as many as fit the injector buffer (3,456 words); `hw_input_max_batch` caps it. |
| `spike_recorder` | `auto`, `logger`, `receiver` | `logger`: C spike loggers on the embedded CPUs read the LMT spike counters (at most 1,736 recorded neurons with input). `receiver`: the `Sparse` → `Receiver` → `StateProbe` chain above. `auto` tries the logger first, then the Receiver. On the simulator the Receiver is always used. |
| `voltage_recorder` | `auto`, `logger`, `probe` | `logger`: the first spike logger also sends every neuron's `v` each step (at most 2,048 neurons). `probe`: one `StateProbe` over `v`. `auto` uses the logger when it fits, else the probe. |
| `spike_logger_flush`, `spike_logger_capacity`, `spike_logger_relay`, `logger_channel_packets` | | Logger tuning: steps between flushes, events per message, always read spikes through a relay, and LMT → host channel depth. |

`results["spike_recorder"]` and `results["voltage_recorder"]` record which recorder ran,
plus the logger's event, overflow and sequence counters.

Lava selects the hardware models through `N2LLoihi2HwCfg`, the run config that
`HardwareBackend` returns. lava-loihi has no Loihi 2 model for `LIFRefractory`
(`iafRefCell`, `IF_curr_exp`, `IF_curr_alpha`), so a hardware run of such a network
fails before compiling unless a model is registered:

```python
from neuroml2loihi.backends import register_hw_proc_models

register_hw_proc_models({LIFRefractory: MyLoihi2LIFRefractoryModel})
```

### Power, energy and chip time

Passing `power_metrics` (e.g. `["total_power", "vdd_power"]`) to a hardware
`Experiment` attaches two Lava probes: `Loihi2Power` for the rails, and
`Loihi2ExecutionTime` for the on-chip run time.

- **`execution_time.json`** holds the chip time of steps `1 … num_steps`:
  `total_s`, `steps_per_s`, `mean_us_per_step`, the seconds of each phase, and
  `us_per_step_by_bin`.
  - The window includes neurocore compute, barrier sync, and embedded-CPU code
    inside a step, such as the input injector waiting for host input.
  - It excludes compile, load, channel pre-fill before step 1, and readback.
  - The probe has 128 bins of `ceil(num_steps / 128)` steps, so per-step values
    are bin averages.
  - Only the total is reliable: in practice nearly all of the time shows up as
    spiking, so the per-phase split is not meaningful.
- **`energy.json`** gives each rail's `X_mean_w` and `X_energy_j = X_mean_w × duration_s`.
  - `X_mean_w` is weighted by the spacing between power samples.
  - `duration_s` is the chip time (`duration_source: "execution_time"`). This is
    how Lava's `Loihi2Profiler.energy` computes energy.
  - If the execution-time probe gave no data, `duration_s` falls back to the span
    of the power samples (`"power_time_stamp"`).
  - `power_window_s` is that span, and `num_alloc_chips` / `num_available_chips`
    come from the power probe.
- **`power.dat`** holds the raw samples. `time_stamp` is in **ms**: the power snip
  stamps in µs and Lava's reader divides every field by 1000. Before 2.0.0, N2L read
  the stamps as µs, so energies in older runs are about 1000× too small. Their mean
  watts are correct.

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

On both backends, voltage uses one recorder over the full `neuron_process.v` (a `Monitor` on the simulator, a `StateProbe` on hardware), while spikes use one batched `Sparse` → `Receiver` → recorder chain over the unique neurons of the spike spec. Each spike is recorded one step after the neuron fires (the synapse, then the Receiver). `.dat` writing iterates `config.output_files`, producing columns in spec order; duplicates and unresolved names are written as zeros with a per-column warning.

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
