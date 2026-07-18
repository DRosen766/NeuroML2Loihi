# Architecture

```{figure} diagrams/architecture.svg
:alt: NeuroML2Loihi dataflow — NeuroML parsed into a network and configuration, mapped to Lava primitives, executed on a Loihi 2 backend, and compared against the OpenWorm/c302 NEURON reference
:width: 100%
:align: center

The NeuroML2Loihi framework: a NeuroML model and its configuration are parsed into a
network graph, mapped to Lava primitives, executed on a Loihi 2 (or simulator)
backend, and the recorded outputs are compared against the OpenWorm/c302 NEURON
reference.
```

The tool separates concerns into a few high-level packages:

- **Parsers** — an abstract `Parser(file)` contract with two implementations: `NMLParser`
  turns a NeuroML file into a `networkx.MultiDiGraph` (neurons, synapses, connectivity),
  and `LEMSParser` turns a LEMS file into a `Configuration` (runtime + simulation settings).
- **Networks** — the `Network` class binds a parsed graph and `Configuration`, using
  `Mapping` for NeuroML-tag-to-process lookups, and assembles them into interconnected
  Loihi processes.
- **Backends** — `Backend` and its `Hardware`/`Simulator` subclasses select where a run
  executes: physical Loihi 2 or the Loihi 2 simulator.
- **Experiment** — ties a `Network`, `Backend`, and `Configuration` together, executes the
  run, and persists artifacts to disk.
- **Analysis & Comparison** — `Plotter` renders rasters, voltage traces, and firing-rate
  summaries; `Comparison` scores spike-distance and state-correlation metrics across two runs.
