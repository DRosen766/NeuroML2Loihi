# Parsers

The parser layer converts [NeuroML](https://neuroml.org) and
[LEMS](https://lems.github.io/LEMS/) input files into structured representations the
rest of the pipeline consumes. Both are external, community-defined standards (see
the [NeuroML documentation](https://docs.neuroml.org/)); the parsers below implement
readers for a subset of them, not the formats themselves.

## NMLParser

Reads a NeuroML (`.nml`) file into a `networkx.MultiDiGraph` representing the network:
neurons as nodes, connections as per-projection tables (see {doc}`02_ir`).

### Supported NeuroML Subset

Supports the [c302](https://github.com/openworm/c302) subset (the OpenWorm
*C. elegans* connectome model):
- **Component definitions**: `iafCell`, `expTwoSynapse`, `pulseGenerator`
- **Network elements**: `population`, `projection` (with `connection`), `inputList`

### Usage

```python
from neuroml2loihi.parsers.nml import NMLParser

parser = NMLParser("model.net.nml")
graph = parser.parse()                                # connections as projection tables
edge_graph = NMLParser("model.net.nml", edges=True).parse()  # one networkx edge each
```

Neurons become nodes. Synaptic connections become per-projection tables in
`graph.graph["projections"]`, or edges with `edges=True` for graph tooling.

**Streaming.** The file is read with `xml.etree.ElementTree.iterparse`. Each
`<connection>` / `<connectionWD>` is converted to compact typed buffers as it is
read and is never kept in the XML tree, so parsing never builds a DOM of every
connection (that DOM was 10.9 GB for the 2 GB Brunel N12500 file). Brunel N12500
parses in about 50 s with a 0.81 GB peak.

**Errors.** Malformed XML raises `ParseError("Failed to parse XML file: ...")`, an
unreadable file raises `ParseError("Error reading NeuroML file: ...")`, and a
connection with an unparsable delay raises
`ParseError("Projection '<id>': bad delay '<value>'")`. In the default table mode,
a connection to a cell that no population defines also raises `ParseError`.

## LEMSParser

Reads a LEMS (`.xml`) experiment file into a `Configuration` object holding runtime parameters and experiment settings.

### Supported LEMS Elements

- **Simulation element**: Runtime parameters
  - `id` - Simulation identifier
  - `length` - Simulation duration (with units: ms, s)
  - `step` - Integration timestep (with units: ms, s)
  - `target` - Target network to simulate
  - `seed` - Random seed (optional)

- **OutputFile/OutputColumn**: Recording specifications for neurons

### Usage

```python
from neuroml2loihi.parsers.lems import LEMSParser

parser = LEMSParser("experiment.lems.xml")
config = parser.parse()

# Configuration contains:
# - simulation_time: Total simulation time in seconds
# - timestep: Integration timestep in seconds
# - output_neurons: List of neuron names to record
# - output_file: Output file path for recordings
# - parameters: Dictionary of additional parameters (simulation_id, target, seed)
```

### Time Units

Time values are converted to seconds:
- `ms`, `msec`, `millisecond`, `milliseconds` → divide by 1,000
- `s`, `sec`, `second`, `seconds` → no conversion
- `us`, `usec`, `microsecond`, `microseconds` → divide by 1,000,000
- No unit → treated as seconds

### Example LEMS File

```xml
<?xml version="1.0" encoding="UTF-8"?>
<Lems>
    <Target component="Sim_network"/>
    
    <Simulation id="Sim_network" 
                length="100ms" 
                step="0.1ms" 
                target="my_network"
                seed="42">
        
        <OutputFile id="voltages" fileName="voltages.dat">
            <OutputColumn id="neuron_0_v" 
                          quantity="my_network/neurons/0/cell/v"/>
            <OutputColumn id="neuron_1_v" 
                          quantity="my_network/neurons/1/cell/v"/>
        </OutputFile>
    </Simulation>
</Lems>
```

Produces a Configuration with:
- `simulation_time = 0.1` (100ms in seconds)
- `timestep = 0.0001` (0.1ms in seconds)
- `output_neurons = ["my_network"]` (derived as the first `/`-separated segment of each `OutputColumn` quantity, deduplicated)
- `output_file = "voltages.dat"`
- `parameters["simulation_id"] = "Sim_network"`
- `parameters["target"] = "my_network"`
- `parameters["seed"] = 42`
