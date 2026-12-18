"""Full hardware workflow example."""

import logging
from pathlib import Path

from neuroml2loihi.analysis import Plotter
from neuroml2loihi.backends.hardware import HardwareBackend
from neuroml2loihi.experiments import Experiment
from neuroml2loihi.mappings import get_mapping
from neuroml2loihi.networks import Network
from neuroml2loihi.parsers import LEMSParser, NMLParser

logging.basicConfig(level=logging.DEBUG)


# Parse network and configuration
nml_parser = NMLParser(Path("examples/input_files/c302_A_PLM.net.nml").expanduser())
graph = nml_parser.parse()

lems_parser = LEMSParser(Path("examples/input_files/LEMS_c302_A_PLM.xml").expanduser())
config = lems_parser.parse()

# Build network: every parameter is derived from the NML and quantized for
# Loihi 2 (see quantization.json in the run directory). To reproduce the
# paper-v1 hand-tuned constants instead, call
# neuroml2loihi.mappings.use_paper_v1_mappings("hw") before building.
get_mapping()
network = Network(graph=graph, config=config, backend="hw")

# Create and run experiment
backend = HardwareBackend(config)
experiment = Experiment(network=network, backend=backend, config=config)
experiment.execute()

# Save results
experiment.save_artifacts("runs/full_workflow_example_hw")

plotter = Plotter(experiment=experiment)
plotter.plot_raster()
plotter.plot_voltage_heatmap()
print("Workflow complete. Results saved to runs/full_workflow_example_hw/")
