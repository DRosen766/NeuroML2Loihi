# Shared spike-file input

To compare N2L with NEURON CPU and CoreNEURON GPU, all three must see **identical** stochastic input. Otherwise a difference can come from independent random draws rather than from the simulator or substrate. Using "the same seed" is not enough: each stack has its own RNG (NEURON uses Random123 streams keyed by gid).

N2L therefore replays the Poisson trains NEURON recorded, instead of drawing its own.

## Input format

The supported format is `TIME_ID`, the format written by jNeuroML / NEURON `EventOutputFile format="TIME_ID"`, for example `<pop>.input_spikes` from a `-recordInputs` run. Each line is one spike:

```
2.5e-05	3
2.5e-05	5
9.999999999999999e-05	0
```

The first column is the spike time in seconds and the second is the source index `k` within the spike-source population. There is no header, and `#` lines are ignored. Source `k` of population `POP` drives the graph input `POP[k]`. The parser turns each outgoing connection of a `spikeArray` / `SpikeSourcePoisson` population into an input that carries the connection's weight, synapse and delay.

## Quantization rule

A spike at time `t` is placed at RingBuffer index

```
rint(t / dt) + max(1, rint(delay / dt)) + synapse input lag
```

- **Round to nearest, never floor.** NEURON writes `t/1000` with `%s`, which produces values like `9.999999999999999e-05`; floor would put these on-grid times one step early.
- **Delay.** `delay` is the input connection's `connectionWD` delay.
- **Synapse lag.** The lag comes from the synapse's mapping and is 0 for the built-in current synapses. The convention was fitted against NEURON; see `src/neuroml2loihi/mappings/README.md`.

Spikes that land on the same step of the same source are merged, because the RingBuffer carries one spike per step. Times off the `dt` grid and spikes past the end of the run are counted. All three counts are logged and recorded.

## Running

From a reference run directory, which holds the run's own `*.net.nml`, `LEMS_*.xml`, `<pop>.input_spikes` and `v_init.json`:

```bash
python examples/replay_reference_sim.py --reference-dir path/to/PyNN_Brunel2000exp_N25
```

From the API:

```python
from neuroml2loihi.reference import load_reference_run

run = load_reference_run("path/to/reference_run")
graph, config, instances = run.build()   # reference dt/length/seed, input_spike_files set
network = Network(graph, config, backend="sim", instances=instances)
```

`config.set_parameter("input_spike_files", {"expoisson": "expoisson.input_spikes"})` does the same for any network.

```{important}
Always use the reference run's **own** `*.net.nml`. The benchmark pipeline redraws connectivity and weights per network seed, so a shared copy of the model is a different network.
```

## Provenance

`metadata.json` records every replayed file:

```json
"input_files": [
  {"population": "expoisson", "path": ".../expoisson.input_spikes",
   "sha256": "1cee083b81a3...", "format": "TIME_ID",
   "rule": "rint(t / dt) + max(1, rint(delay / dt)) + synapse input lag",
   "spikes": 59739, "sources": 20, "sources_with_spikes": 20,
   "collisions": 0, "off_grid": 0, "dropped": 11, "lag_steps": 1}
]
```

## Validation

The Brunel2000exp_N25 NEURON CPU reference (seed 0, 300 ms, dt 0.025 ms) was replayed on the N2L simulator:

| | NEURON | N2L |
|---|---|---|
| E spikes | 128 | 128 (98 % within 0.1 ms, 100 % within 0.5 ms) |
| I spikes | 30 | 30 (100 % within 0.1 ms) |
| Voltage RMSE, first 20 ms | — | 0.010–0.016 mV |

The first 20 ms of this run are the fixture for `tests/test_brunel_replay.py`.

## Not covered here

- **RNG alignment:** the seed/RNG inventory and alignment between NEURON CPU and CoreNEURON GPU is not covered here.
- **Other formats:** `spikeArray` components in the NML are already supported through their mapping. The `neuron<TAB>time` "times" format is not supported.
