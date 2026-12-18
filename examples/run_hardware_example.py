#!/usr/bin/env python3
"""Example script demonstrating hardware-aware input generation.

This script shows how to:
1. Create a simple neural network with NeuroML/LEMS
2. Run it on both simulator and hardware backends
3. Use hardware-compatible input generation (RingBuffer + PyToNxAdapter)
4. Compare outputs across backends

Usage:
    python examples/run_hardware_example.py --backend simulator
    python examples/run_hardware_example.py --backend hardware
"""

import argparse
import logging
import sys

import networkx as nx
import numpy as np

from neuroml2loihi.backends import HardwareBackend, SimulatorBackend
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.ir import Configuration
from neuroml2loihi.networks import Network

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Network parameters
CONNECTIVITY_PROBABILITY = 0.2  # 20% connection probability for sparse network
MIN_WEIGHT = 0.1  # Minimum synaptic weight
MAX_WEIGHT = 1.0  # Maximum synaptic weight


def create_simple_network(num_neurons: int = 10) -> nx.DiGraph:
    """Create a simple recurrent network graph.

    Args:
        num_neurons: Number of neurons in the network.

    Returns:
        NetworkX directed graph representing the network.
    """
    graph = nx.DiGraph()

    # Define component types
    graph.graph["components"] = {
        "lif_cell": {
            "type": "iafCell",
            # NeuroML iafCell: tau_m = C / leakConductance = 1 nF / 50 nS = 20 ms
            "attributes": {
                "leakReversal": "-65mV",
                "thresh": "-50mV",
                "reset": "-65mV",
                "C": "1nF",
                "leakConductance": "50nS",
            },
        },
        "excitatory": {
            "type": "expTwoSynapse",
            "attributes": {"gbase": "1nS", "erev": "0mV", "tauRise": "1ms", "tauDecay": "5ms"},
        },
        "pulse_input": {
            "type": "pulseGenerator",
            "attributes": {"delay": "10ms", "duration": "50ms", "amplitude": "1nA"},
        },
    }

    # Add neurons
    for i in range(num_neurons):
        graph.add_node(f"neuron_{i}", component="lif_cell")

    # Add recurrent connections (sparse random)
    for i in range(num_neurons):
        for j in range(num_neurons):
            if i != j and np.random.rand() < CONNECTIVITY_PROBABILITY:
                weight = np.random.uniform(MIN_WEIGHT, MAX_WEIGHT)
                graph.add_edge(
                    f"neuron_{i}", f"neuron_{j}", weight=weight, synapse="excitatory"
                )

    # Add input list (external inputs to first 3 neurons)
    graph.graph["inputs"] = [
        {"target": "neuron_0", "component": "pulse_input"},
        {"target": "neuron_1", "component": "pulse_input"},
        {"target": "neuron_2", "component": "pulse_input"},
    ]

    logger.info(
        f"Created network with {num_neurons} neurons, "
        f"{graph.number_of_edges()} synapses, "
        f"{len(graph.graph['inputs'])} inputs"
    )

    return graph


def run_experiment(backend_type: str, num_neurons: int = 10) -> dict:
    """Run an experiment on the specified backend.

    Args:
        backend_type: Either "simulator" or "hardware".
        num_neurons: Number of neurons in the network.

    Returns:
        Dictionary containing experiment results.
    """
    logger.info(f"Setting up {backend_type} experiment...")

    # Create network graph
    graph = create_simple_network(num_neurons)

    # Create configuration
    config = Configuration(
        simulation_time=0.1,  # 100ms
        timestep=0.001,  # 1ms
    )

    # Create network (assembly happens automatically). Derived parameters are
    # converted for the backend the experiment will run on.
    network = Network(
        graph=graph, config=config, backend="hw" if backend_type == "hardware" else "sim"
    )

    # Create backend
    if backend_type == "hardware":
        backend = HardwareBackend(config)
        logger.info("Using HardwareBackend with RingBuffer + PyToNxAdapter input")
    else:
        backend = SimulatorBackend(config)
        logger.info("Using SimulatorBackend with Spiker input")

    # Create and run experiment
    experiment = Experiment(network=network, backend=backend, config=config)

    logger.info("Executing experiment...")
    results = experiment.execute()

    # Save artifacts
    output_dir = f"runs/{backend_type}_run"
    experiment.save_artifacts(output_dir)
    logger.info(f"Artifacts saved to {output_dir}")

    # Print summary
    num_spikes = len(results["spikes"]["neuron_ids"])
    logger.info(f"Recorded {num_spikes} spike events")

    return results


def compare_results(sim_results: dict, hw_results: dict) -> None:
    """Compare results from simulator and hardware runs.

    Args:
        sim_results: Results from simulator backend.
        hw_results: Results from hardware backend.
    """
    logger.info("Comparing results...")

    sim_spikes = len(sim_results["spikes"]["neuron_ids"])
    hw_spikes = len(hw_results["spikes"]["neuron_ids"])

    logger.info(f"Simulator: {sim_spikes} spikes")
    logger.info(f"Hardware: {hw_spikes} spikes")

    if sim_spikes > 0 and hw_spikes > 0:
        spike_diff = abs(sim_spikes - hw_spikes)
        spike_diff_pct = (spike_diff / max(sim_spikes, hw_spikes)) * 100
        logger.info(f"Spike count difference: {spike_diff} ({spike_diff_pct:.1f}%)")
    else:
        logger.warning("Insufficient spike data for comparison")


def main():
    """Main entry point for the example script."""
    parser = argparse.ArgumentParser(
        description="Run hardware-aware input generation example"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["simulator", "hardware", "both"],
        default="simulator",
        help="Backend to use: simulator, hardware, or both",
    )
    parser.add_argument(
        "--neurons",
        type=int,
        default=10,
        help="Number of neurons in the network (default: 10)",
    )

    args = parser.parse_args()

    try:
        if args.backend == "both":
            # Run on both backends and compare
            logger.info("Running on both simulator and hardware backends...")
            sim_results = run_experiment("simulator", args.neurons)
            hw_results = run_experiment("hardware", args.neurons)
            compare_results(sim_results, hw_results)
        else:
            # Run on single backend
            run_experiment(args.backend, args.neurons)

        logger.info("Example completed successfully!")

    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Lava must be installed to run this example.")
        logger.error("See: https://github.com/lava-nc/lava")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error running example: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
