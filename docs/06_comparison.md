# Output Comparison

Quantitatively compares outputs from `Experiment` runs against reference data. A single
`Comparison` class covers two signal types:

- **Spike trains** — scored with PyTorch implementations of the Victor-Purpura and Van
  Rossum dissimilarity metrics (following
  [Elephant](https://elephant.readthedocs.io/en/latest/index.html)'s normalization
  conventions). Spike `.dat` files are parsed into [Neo](https://neo.readthedocs.io/)
  spike trains, then scored pairwise.
- **Voltage traces** — compared pairwise via cross-correlation using
  [Elephant](https://elephant.readthedocs.io/) signal processing. Voltage `.dat` files
  are parsed into [Neo](https://neo.readthedocs.io/) `AnalogSignal` objects.

Spike and voltage comparison can be enabled independently or together on the same
`Comparison` object. A voltage trace can also be converted into a spike train for
downstream spike scoring (see [Voltage-to-Spike Conversion](#voltage-to-spike-conversion)).

## Usage

### Basic Comparison Workflow

```python
from neuroml2loihi.comparison import Comparison

# After executing an experiment
experiment = Experiment(network, backend, config)
results = experiment.execute()

# Spike-only comparison against a reference .dat file
comparison = Comparison(experiment=experiment, spike_dat_file_path="reference_spikes.dat")

# Compute Victor-Purpura distance
vp_result = comparison.victor_purpura_distance(cost=1.0)
print(f"VP distance: {vp_result['mean_distance']:.4f}")

# Compute Van Rossum distance
vr_result = comparison.van_rossum_distance(tau=0.01)
print(f"VR distance: {vr_result['mean_distance']:.4f}")

# Voltage-only comparison
comparison = Comparison(
    experiment=experiment,
    voltage_dat_file_path="reference_voltage.dat",
)

# Compute cross-correlation for default diagonal channel pairs
ccf = comparison.cross_correlation_function()
# ccf is a neo.AnalogSignal with shape (2*n_lags+1, min(n_ref, n_exp))

# Compute with explicit lag range and normalisation
ccf = comparison.cross_correlation_function(n_lags=50, scaleopt="coeff")

# Combined spike + voltage comparison in one object
comparison = Comparison(
    experiment=experiment,
    spike_dat_file_path="reference_spikes.dat",
    voltage_dat_file_path="reference_voltage.dat",
)
vp = comparison.victor_purpura_distance()
ccf = comparison.cross_correlation_function()
```


## `.dat` File Formats

### Spike `.dat` Format

The spike `.dat` file format is tab-separated with:

- **Column 1**: Time (in seconds)
- **Columns 2+**: Binary spike indicators (0 or 1) for each neuron

Example:

```
0.000	0	0	1
0.001	1	0	0
0.002	0	1	0
0.003	1	1	1
```

This represents 3 neurons over 4 timesteps, where:

- Neuron 0 spikes at t=0.001 and t=0.003
- Neuron 1 spikes at t=0.002 and t=0.003
- Neuron 2 spikes at t=0.000 and t=0.003

### Voltage `.dat` Format

The voltage `.dat` file format is tab-separated with:

- **Column 1**: Time (in seconds)
- **Columns 2+**: Voltage values (in mV) for each neuron

Example:

```
0.000	-65.0	-70.0
0.001	-64.5	-69.5
0.002	-63.0	-68.0
0.003	-62.0	-67.0
```

This represents 2 neurons sampled at 1 kHz over 4 timesteps.

> **Note:** At least 2 timesteps are required so that the sampling period can be
> inferred automatically.  The time axis must be uniformly spaced within a tolerance
> of 1 ms (absolute). Floating-point rounding in typical simulation output files is
> handled automatically.

## Dissimilarity Metrics

### Victor-Purpura Distance

The Victor-Purpura distance measures the cost of transforming one spike train into another through:

- Insertions and deletions of spikes (cost = 1)
- Time shifts of spikes (cost = q × time_shift)

**Parameters:**

- `cost` (float): Cost parameter for spike time shifts (q). Higher values penalize timing differences more heavily.
  - Default: 1.0
  - Range: q = 0 (only counts spike number) to q → ∞ (requires exact timing)

**Returns:**
Dictionary with:

- `pairwise_distances`: 2D array of distances between all neuron pairs
- `mean_distance`: Average distance across all comparisons
- `min_distance`: Minimum distance
- `max_distance`: Maximum distance
- `cost_parameter`: The cost value used

### Van Rossum Distance

The Van Rossum distance convolves spike trains with an exponential kernel and computes the Euclidean distance between the resulting functions. It's sensitive to both spike timing and rate.

**Parameters:**

- `tau` (float): Time constant for the exponential kernel (in seconds).
  - Smaller values emphasize precise spike timing
  - Larger values consider broader temporal patterns
  - Default: 0.01 seconds

**Returns:**
Dictionary with:

- `pairwise_distances`: 2D array of distances between all neuron pairs
- `mean_distance`: Average distance across all comparisons
- `min_distance`: Minimum distance
- `max_distance`: Maximum distance
- `tau_parameter`: The tau value used

### Cross-Correlation Function

Computes pairwise cross-correlation functions between all reference–experiment
channel pairs using `elephant.signal_processing.cross_correlation_function`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `channel_pairs` | `list[list[int]] \| None` | `None` | Explicit pairs `[ch_i, ch_j]` to compute. Indices run over the concatenated signal (reference channels first, then experiment channels). If `None`, diagonal pairs `[[i, n_ref+i] for i in range(min(n_ref, n_exp))]` are used, matching each reference channel to the corresponding experiment channel by index. |
| `n_lags` | `int \| None` | `None` | Number of lag steps. Output length is `2*n_lags+1`. If `None`, uses the signal length. |
| `scaleopt` | `str` | `'unbiased'` | Normalisation: `'none'`, `'biased'`, `'unbiased'`, `'normalized'`/`'coeff'`. |

**Returns:**

`neo.AnalogSignal` of shape `(2*n_lags+1, n_pairs)` where each column is the
cross-correlation function for one channel pair.

## Voltage-to-Spike Conversion

### Overview

The `convert_voltage_dat_to_spike_dat` function converts a voltage `.dat` file
into a spike `.dat` file by detecting sharp drops in voltage — the characteristic
signature of an action potential's falling phase.

> **Heuristic notice:** This is a heuristic utility, not an exact conversion method.
> In practice, recorded voltage traces may not fully exceed the configured threshold.
> To account for this, the function internally applies a **90% scaling factor** to
> `threshold` when evaluating crossings (i.e. `effective_threshold = threshold * 0.9`).
> A warning is emitted on each call to make this explicit.

### Usage

```python
from neuroml2loihi.comparison import convert_voltage_dat_to_spike_dat

metadata = convert_voltage_dat_to_spike_dat(
    "voltage.dat",
    "spikes_from_voltage.dat",
    threshold=20.0,        # mV — minimum drop to count as a spike (default)
    refractory_period=0.002,  # s  — minimum inter-spike interval (default)
)

print(f"Detected {metadata['n_spikes']} spikes across {metadata['n_neurons']} neuron(s)")
print(f"Per-neuron counts: {metadata['spikes_per_neuron']}")
```

The generated `spikes_from_voltage.dat` file is fully compatible with
`parse_spike_dat_file` and all downstream spike comparison tooling.

### Detection Algorithm

1. For each neuron channel, compute the voltage drop between consecutive timesteps:
   `drop[t] = voltage[t-1] − voltage[t]` (positive when voltage is falling).
2. Compute the effective threshold: `effective_threshold = threshold * 0.9` (90% scaling).
3. At timestep `t`, if `drop[t] ≥ effective_threshold`, register a spike event.
4. After detecting a spike, suppress further detections on that channel for
   `refractory_period` seconds (counting from the detected timestep).

No spike can be detected at the very first timestep (no prior sample exists).

### Detection Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `threshold` | `float` | `20.0` | Configured voltage drop (in mV) used as the basis for spike detection. Must be positive. Internally scaled to 90% (`threshold * 0.9`) before comparing against drops. |
| `refractory_period` | `float` | `0.002` | Minimum time in seconds between two spike detections on the same neuron. Set to `0.0` to disable. Must be non-negative. |

### Returned Metadata

| Key | Type | Description |
|-----|------|-------------|
| `n_neurons` | `int` | Number of neuron channels in the input file. |
| `n_timesteps` | `int` | Number of timesteps in the input file. |
| `n_spikes` | `int` | Total spikes detected across all neurons. |
| `spikes_per_neuron` | `dict[int, int]` | Per-neuron spike count, keyed by zero-based neuron index. |
| `threshold_mv` | `float` | The threshold value used (mV). |
| `refractory_period_s` | `float` | The refractory period used (s). |

## API Reference

Full signatures, parameters, and return types for the `Comparison` class and the
`parse_*` / `convert_*` / `extract_*` utility functions are auto-generated from the
docstrings in {doc}`the API reference <api>` — see the **Comparison** section
(`neuroml2loihi.comparison`).

## Error Handling

All functions raise `ArtifactError` for:

- Missing or malformed `.dat` files
- Invalid spike data formats
- Non-uniform voltage time axes
- Missing experiment results (spike or voltage)
- Conversion failures

## Dependencies

- `torch` — PyTorch implementation of the Victor-Purpura and Van Rossum spike-distance metrics
- `elephant>=1.0.0` — Signal processing (voltage cross-correlation metric)
- `neo>=0.13.0` — Neurophysiology data structures
- `quantities>=0.15.0` — Unit handling

These are automatically installed as project dependencies (see `pyproject.toml`).

## Examples

See:

- `tests/test_spike_comparison.py` — Comprehensive spike comparison test cases with working examples
- `tests/test_voltage_comparison.py` — Comprehensive unit and integration tests for voltage signal comparison
- `tests/test_voltage_to_spike.py` — Unit and integration tests for voltage-to-spike conversion

## References

- Victor, J. D., & Purpura, K. P. (1996). Nature and precision of temporal coding in visual cortex: a metric-space analysis. *Journal of Neurophysiology*, 76(2), 1310-1326.
- Van Rossum, M. C. (2001). A novel spike distance. *Neural computation*, 13(4), 751-763.
- Denker M, Yegenoglu A, Grün S (2018) Collaborative HPC-enabled workflows on the HBP Collaboratory using the Elephant framework. Neuroinformatics 2018, P19. doi:10.12751/incf.ni2018.0019
- Elephant documentation: <https://elephant.readthedocs.io/en/latest/reference/_toctree/signal_processing/elephant.signal_processing.cross_correlation_function.html>
- Neo documentation: <https://neo.readthedocs.io/>
