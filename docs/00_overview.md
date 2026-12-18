# Overview

**NeuroML2Loihi** is an open-source toolchain for deploying [**NeuroML**](https://neuroml.org)-described neural models on, on Intel's **Loihi 2** neuromorphic processor The purpose of this tool is to leverage the advantages of Neuromorphic hardware for Computational Neuroscience applications.  The event-driven, in-memory compute architectures of neuromorphic devices naturally lend themselves to neural simulation.  This tool enables the exploitation of these synergies while maintaining already-established Neuroscience field primitives.

## The pipeline

A model flows through five stages, from a biological description to a scored
cross-backend comparison:

```{figure} diagrams/architecture.svg
:alt: NeuroML2Loihi dataflow — NeuroML parsed into a network and configuration, mapped to Lava primitives, executed on a Loihi 2 backend, and compared against the OpenWorm/c302 NEURON reference
:width: 100%
:align: center

The NeuroML2Loihi framework: a NeuroML model and its configuration are parsed into a
network graph, mapped to Lava primitives, executed on a Loihi 2 Hardware (or simulator)
backend.
```

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 8 22 70

   * - #
     - Stage
     - What happens
   * - 1
     - **Parse**
     - :doc:`Parsers <03_parsers>` read the NeuroML structure into a ``networkx.MultiDiGraph`` (connections as per-projection tables) and the LEMS experiment into a :doc:`Configuration <02_ir>`.
   * - 2
     - **Assemble**
     - The :doc:`Network <01_architecture>` layer binds model structure to Loihi processes, using tag-to-process mappings.
   * - 3
     - **Execute**
     - An :doc:`Experiment <04_experiments>` runs the network on a :doc:`backend <05_backends>` and records spikes and membrane voltages.
   * - 4
     - **Persist**
     - Results are written to disk as timestamped run artifacts (``.dat`` files + metadata).
   * - 5
     - **Compare**
     - The comparison module scores :doc:`spike-train and voltage <06_comparison>` fidelity between runs.
```

## What it does

:::{admonition} Highlights
:class: tip

- **One model, many backends** — the same NeuroML model runs on the Loihi 2
  simulator or physical hardware, reproducibly.
- **Modular parsers** — a NeuroML parser for network structure and a LEMS parser
  for runtime configuration, over a shared intermediate representation.
- **Faithful recording** — per-run capture of spikes, membrane variables, and
  firing rates, driven by the LEMS `OutputFile` specs.
- **Quantitative comparison** — Victor–Purpura and Van Rossum spike-distance
  metrics plus voltage cross-correlation, to measure equivalence across targets.
- **Benchmark-ready** — designed to compare Loihi against a conventional simulator
  (e.g. NEURON) on accuracy, performance, and energy.
:::


:::{note}
[NeuroML](https://neuroml.org) and [LEMS](https://lems.github.io/LEMS/) are open
model-description standards developed by the NeuroML community — see
[Gleeson et al. 2010](https://doi.org/10.1371/journal.pcbi.1000815) (NeuroML) and
[Cannon et al. 2014](https://doi.org/10.3389/fninf.2014.00079) (LEMS).
NeuroML2Loihi consumes these formats; it does not define them.
:::

:::{seealso}
- **New here?** Start with the [Quick start](index.md#quick-start).
- **Want the internals?** Read {doc}`01_architecture`, then {doc}`02_ir`.
- **Benchmarking?** Jump to {doc}`06_comparison`.
:::
