# Mappings Module

The Mappings module provides a simple dictionary mapping NeuroML component tags to their corresponding Lava process implementations. It automatically selects between simulator and hardware mappings based on the execution environment.

## Requirements

**Lava must be installed from source.** This module requires Lava to be installed, but Lava is not available via pip and must be installed from source. 

To install Lava, follow the instructions at: https://github.com/lava-nc/lava

If Lava is not installed, importing this module will raise an `ImportError` with instructions.

## Features

- **Auto-detection**: Automatically uses hardware mappings if Lava hardware packages are available, otherwise uses simulator mappings
- **Lava integration**: Maps NeuroML tags to Lava process classes (`lava.proc.lif.process.LIF`, `lava.proc.dense.process.Dense`)
- **Simple dictionary**: Direct access using standard Python dictionary operations
- **Easy customization**: Override or add mappings using native dict operations like `NEUROPROCMAPPING["key"] = value`

## Usage

### Accessing the Mapping

```python
from neuroml2loihi.mappings import NEUROPROCMAPPING

# Access a mapping
lif_process = NEUROPROCMAPPING["iafCell"]

# Check if a tag exists
if "iafCell" in NEUROPROCMAPPING:
    print("iafCell is supported")

# List all tags
tags = list(NEUROPROCMAPPING.keys())
print(f"Supported tags: {tags}")
```

### Adding Custom Mappings

```python
from neuroml2loihi.mappings import NEUROPROCMAPPING

class CustomLIF:
    """Custom LIF implementation"""
    pass

# Add or override a mapping
NEUROPROCMAPPING["iafCell"] = CustomLIF
```

### Batch Updates

```python
from neuroml2loihi.mappings import NEUROPROCMAPPING

# Define multiple custom mappings
custom_mappings = {
    "iafCell": CustomLIF,
    "expTwoSynapse": CustomSynapse
}

# Update multiple mappings at once
NEUROPROCMAPPING.update(custom_mappings)
```

## Supported NeuroML Tags

The following NeuroML component tags are currently supported:

- `iafCell` - Integrate-and-fire neuron (maps to `lava.proc.lif.process.LIF`)
- `expTwoSynapse` - Exponential two-synapse model (maps to `lava.proc.dense.process.Dense`)

## Example

See `examples/custom_mapping_example.ipynb` for a complete interactive example demonstrating:
- Accessing default mappings
- Adding new custom mappings
- Overriding existing mappings
- Batch updates using dict operations

Open the notebook:
```bash
jupyter notebook examples/custom_mapping_example.ipynb
```

## Implementation Details

The module automatically detects hardware capability on import:

### Hardware vs Simulator Selection
- If `lava.magma.compiler.subcompilers.nc.ncproc_compiler` can be imported, hardware mappings are used
- Otherwise, simulator mappings are used as a fallback
- Currently, both hardware and simulator mappings use the same Lava process classes

### Checking Hardware Availability
Use the provided helper function to check hardware capability:

```python
from neuroml2loihi.mappings import is_hardware_capable

if is_hardware_capable():
    print("Hardware backend available")
else:
    print("Using simulator backend")
```
