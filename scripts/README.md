# Utility Scripts

This directory contains utility scripts that support the NeuroML2Loihi toolchain.
Runnable end-to-end workflow demos live in [`../examples/`](../examples/) (see, for
example, `examples/run_hardware_example.py` for hardware-aware input generation).

## Available Scripts

### compare_voltage_dat_files.py

Compares two voltage `.dat` files directly and generates side-by-side plots.

**Features:**
- Loads and aligns two voltage traces (truncates to overlapping samples/neurons)
- Supports a universal transform on file B: ``scaled = original * scale + shift``
- Computes per-neuron and mean metrics (RMSE, MAE, Pearson correlation)
- Saves side-by-side heatmaps and per-neuron trace plots
- Writes a text summary with per-neuron statistics

**Usage:**

```bash
python scripts/compare_voltage_dat_files.py \
	path/to/first.voltage.dat \
	path/to/second.voltage.dat

# Optional output location and number of plotted neuron traces
python scripts/compare_voltage_dat_files.py \
	path/to/first.voltage.dat \
	path/to/second.voltage.dat \
	--output-dir runs/my_voltage_compare \
	--max-traces 8

# Apply universal scaling and absolute shift to voltage file B
python scripts/compare_voltage_dat_files.py \
	path/to/first.voltage.dat \
	path/to/second.voltage.dat \
	--scale-b 1.15 \
	--shift-b -3.0
```

**Output:**
- `side_by_side_voltage_heatmaps.png`
- `side_by_side_voltage_traces.png`
- `comparison_summary.txt`

## Adding New Scripts

When adding new example scripts:

1. Add a descriptive docstring explaining what the script demonstrates
2. Use argparse for command-line arguments
3. Include proper error handling and logging
4. Save results to the `runs/` directory
5. Update this README with usage instructions
