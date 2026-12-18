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
  turns a NeuroML file into a `networkx.MultiDiGraph` (neurons as nodes, connectivity as
  per-projection tables, or edges with `edges=True`),
  and `LEMSParser` turns a LEMS file into a `Configuration` (runtime + simulation settings).
- **Mappings** — one registry of mapping functions, one per NeuroML tag, that derive
  Lava parameters analytically from each component's attributes and the run's `dt`
  (`neuroml2loihi.mappings.builtins`), followed by a fixed-point conversion for the
  simulator or Loihi 2 (`neuroml2loihi.mappings.quantize`). Every run records the
  derivation in `mapping.json`. See `src/neuroml2loihi/mappings/README.md`.
- **Networks** — the `Network` class binds a parsed graph and `Configuration`, calls the
  mapping function of every cell, synapse and input component, and assembles the results
  into interconnected Loihi processes.
- **Backends** — `Backend` and its `Hardware`/`Simulator` subclasses select where a run
  executes: physical Loihi 2 or the Loihi 2 simulator.
- **Experiment** — ties a `Network`, `Backend`, and `Configuration` together, executes the
  run, and persists artifacts to disk.
- **Analysis & Comparison** — `Plotter` renders rasters, voltage traces, and firing-rate
  summaries; `Comparison` scores spike-distance and state-correlation metrics across two runs.
