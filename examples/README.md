# Examples

This directory contains example scripts and reference files demonstrating usage of the NeuroML2Loihi toolchain.

## Available Examples

### full_sim_workflow.py / full_hw_workflow.py

Complete parse → assemble → execute → save → compare scripts that run a real
NeuroML/LEMS model on the simulator (`full_sim_workflow.py`) or Loihi 2 hardware
(`full_hw_workflow.py`) backend.

### run_hardware_example.py

Demonstrates hardware-aware input generation (RingBuffer + PyToNxAdapter) on a
small synthetic recurrent network, and can run and compare the simulator and
hardware backends.

**Usage:**
```bash
python examples/run_hardware_example.py --backend simulator
python examples/run_hardware_example.py --backend hardware
python examples/run_hardware_example.py --backend both --neurons 20
```

### parse_nml_example.ipynb

Interactive Jupyter notebook demonstrating how to use the NMLParser to parse NeuroML2 network files and explore the resulting graph structure.

**Usage:**
```bash
jupyter notebook examples/parse_nml_example.ipynb
```

**What it demonstrates:**
- Loading and parsing NeuroML network definitions
- Exploring network topology and structure
- Examining neuron populations and their properties
- Analyzing synaptic connectivity patterns
- Understanding input stimulation configurations

## Test Fixtures

The `tests/fixtures/` directory contains minimal NeuroML files used for testing:
- `minimal_network.net.nml` - A simple 2-neuron network demonstrating the c302 subset

## Structure

Each example should include:
- A NeuroML (`.nml`) file defining the neural network structure
- A LEMS (`.xml`) file defining the simulation parameters and experiment (when applicable)
- A README or docstring explaining what the example demonstrates
- Expected outputs or validation criteria

## Usage

Run an example end-to-end with the runnable workflow scripts:

```bash
python examples/full_sim_workflow.py --nml-file example.nml --lems-file example.xml
```

See [`full_sim_workflow.py`](full_sim_workflow.py) (simulator) and
[`full_hw_workflow.py`](full_hw_workflow.py) (hardware) for the full
parse → assemble → execute → save → compare flow.

## Future Examples

Planned examples include:
- Single neuron models (LIF, AdEx, etc.)
- Simple networks (E-I balance, feedforward, recurrent)
- Benchmark models for validation against reference simulators
- Demonstrations of Loihi-specific optimizations
- Full c302 C. elegans network parsing and execution
