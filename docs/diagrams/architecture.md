```mermaid
flowchart LR

%% =========================
%% Top-level packages/modules
%% =========================

subgraph PARSERS["Parsers"]
  ParserBase["<b>abstract class Parser</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + file: str | Path
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + parse(): Any
    Parse input file into structured representation"]
  NMLParser["<b>class NMLParser(Parser)</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + parse(): networkx.Graph
    Converts .nml file to NetworkX graph representation
    containing neurons, synapses, connectivity"]
  LEMSParser["<b>class LEMSParser(Parser)</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + parse(): Configuration
    Converts .xml LEMS file to Configuration object
    with runtime parameters and simulation settings"]

  ParserBase --> NMLParser
  ParserBase --> LEMSParser
end

subgraph NETWORKS["Networks"]
  Network["<b>class Network</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + graph: networkx.DiGraph
  + config: Configuration
  ━━━━━━━━━━━━━━━━━━
  <b>Properties</b>
  + graph: networkx.DiGraph<br/>  Parsed NeuroML as directed graph
  + config: Configuration<br/>  Parsed LEMS configuration (identifies input nodes)
  + input_process: lava.proc.Dense<br/> Dense lava processes for connecting input Lava processes such as RingBuffers or Spikers to the neural network.  These processes will be connected to neurons in the network via adjacency matrices within _assemble.
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + _assemble(): None<br/>private function for converting the provided graph into a set of interconnected loihi processes"]
end

subgraph BACKENDS["Backends"]
    Backend["<b>abstract class Backend</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + config: Configuration"]
      Hardware["<b>class Hardware(Backend)</b>"]
      Simulator["<b>class Simulator(Backend)</b>"]
      
    Hardware["<b>class Hardware(Backend)</b>"]
    Simulator["<b>class Simulator(Backend)</b>"]
    
    Backend --> Hardware
    Backend --> Simulator
end

subgraph ANALYSIS["Analysis & Visualization"]
  Plotter["<b>class Plotter</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + artifacts_path: str | Path
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + plot_raster(): Figure
    Generate spike raster plot
  + plot_traces(): Figure
    Generate membrane potential traces
  + plot_firing_rates(): Figure
    Generate firing rate summary"]
end

subgraph COMPARISONS["Comparison"]
  Compare["<b>class Comparison</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + artifacts1: str | Path
  + artifacts2: str | Path
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + victor_purpura_distance(): Dict[str, Any]
    Compare spike trains via Victor-Purpura distance
  + van_rossum_distance(): Dict[str, Any]
    Compare spike trains via Van Rossum distance
  + compute_state_correlation(): float
    Correlate state traces across runs
  + generate_report(): Dict[str, Any]
    Generate comparison metrics report"]
end

subgraph EXPERIMENTS["Experiment"]
  Experiment["<b>class Experiment</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Constructor</b>
  + network: Network
  + backend: Backend
  + config: Configuration
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + execute(): Dict[str, Any]
    Run experiment with provided configurations
  + save_artifacts(): None
    Persist run results to disk"]
end

subgraph CONFIGURATIONS["Configuration"]
  Configuration["<b>class Configuration</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Properties</b>
  + simulation_time: float
    Simulation time in seconds
  + timestep: float
    Integration timestep in seconds
  + input_neurons: list[str]
    Neuron names that receive input
  + output_neurons: list[str]
    Neuron names to record
  + output_file: str | None
    Output file path for recordings
  + parameters: dict[str, Any]
    Additional configuration parameters
  ━━━━━━━━━━━━━━━━━━
  <b>Methods</b>
  + validate(): None
    Validate configuration consistency
  + to_dict(): dict
    Serialize to dictionary
  + from_dict(data): Configuration
    Create from dictionary"]
end

subgraph MAPPINGS["Mapping"]
  Mapping["<b>Mapping</b>
  ━━━━━━━━━━━━━━━━━━
  <b>Module Variables</b>
  + NEUROPROCMAPPING: Dict[str, Any]
    Auto-selected mapping based on environment
  ━━━━━━━━━━━━━━━━━━
  <b>Functions</b>
  + get_mapping(): Dict
    Get active NeuroML-to-process mapping
  + get_process_for_tag(tag): Any
    Retrieve process class for NeuroML tag
  + is_hardware_capable(): bool
    Check if Lava hardware packages available
  + list_available_tags(): list
    List all supported NeuroML tags
  + register_mapping(tag, process): None
    Register/override custom mappings"]
end

%% =========================
%% Data / control flow
%% =========================

NMLParser -->|parses input files and creates graphs| NETWORKS
LEMSParser -->|parses input files| CONFIGURATIONS
CONFIGURATIONS -->|identifies input nodes| NETWORKS

MAPPINGS -->|provides process mappings| NETWORKS

CONFIGURATIONS -->|provides simulation params| EXPERIMENTS
NETWORKS -->|provides network structure| EXPERIMENTS
BACKENDS -->|executes network| EXPERIMENTS
EXPERIMENTS -->|produces artifacts| ANALYSIS

EXPERIMENTS -->|produces artifacts| COMPARISONS




```
