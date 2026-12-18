# Scalable IR: what each layer needs

This page follows a network's connections from the `.net.nml` file to Loihi 2 synaptic memory. For each interface it records what data crosses it, how large that data is and in what form. It then asks which data must be listed one connection at a time ("enumerated") and which can be consolidated into per-projection values, aggregates or arrays.

All sizes are for the largest target network, **Brunel2000 N12500**. Each figure is marked **measured** (run on a 36 GB laptop, Python 3.10, lava-nc + lava-loihi 0.7.0) or **estimated** (computed from the data layout).

**Current state:** the parser streams the file and stores projection tables by default; `Network` builds sparse `DelaySparse` / `Sparse` processes. Brunel N12500 parses and assembles with a **1.65 GB** peak (previously 25.9 GB, and the dense `N × N` matrices did not fit). The remaining large costs are recording (L4) and the input spike lists (L3).

## Notation

| Symbol | Meaning | N12500 |
|---|---|---|
| `N` | neurons | 12,500 |
| `E` | connections in the file (`<connection>` / `<connectionWD>`) | 15,622,209 recurrent (+12,500 to inputs) |
| `P` | connected (pre, post) pairs after merging parallel connections, `P ≤ E` | 15,622,209 (no parallels) |
| `K` | projections | 4 recurrent + 2 input |
| `S` | synapse components | 6 |
| `I` | external inputs (spike-source connections) | 12,500 |
| `T` | simulation steps (0.3 s at dt = 25 µs) | 12,000 |
| `X` | input spikes over the run | 37,503,904 |
| `R` | recorded neurons | up to `N` |
| `D` | maximum delay in steps | 61 |

**In Brunel, every projection has a single weight and a single delay.** For example, E→E has `w = 0.0011244 nA` and `delay = 1.5 ms`, and the inputs share `w = 0.0011244 nA` and `delay = 25 µs`. So the only data that differs between connections is the (pre, post) pair.

## Summary

| Layer | Must enumerate per connection? | Where it stands now |
|---|---|---|
| L0 `.net.nml` file | yes: the format lists every connection | 1.96 GB |
| L1 XML DOM | **no**: it can be streamed | **streamed now**: connections never enter the tree (was 10.9 GB **measured**) |
| L2 IR | only (pre, post); weight and delay per projection | projection tables (default), **0.21 GB measured** (`edges=True`: about 13 GB, about 840 B per edge) |
| L3 `Network` assembly | consolidates E → P per-pair arrays | vectorised over tables: **5.1 s, +1.3 GB measured**, mostly the 37.5M input spike ints (was N² dense) |
| L4 Lava process arguments | P synapses, plus I input synapses | about 0.3 GB of CSR **estimated** |
| L4 recorders and input raster | **no** | voltage: `record_voltage = false` turns it off; spikes: one batched `Sparse` → `Receiver((R,))` recorder, `R` stored entries (was per-neuron N×N `Dense`, `R·4N²` B, **7.8 TB** at R = N) |
| L5 Lava CPU runtime | P (sparse matvec) | DelaySparse: 0.67 GB vs DelayDense 2.81 GB at N1215 **measured** |
| L6 Loihi compiler (`lava-loihi`) | P (Python dicts per synapse) | order of GBs on the host **estimated** |
| L7 chip synaptic memory | P (inherent) | about 26 bit/synapse, about 51 MB **estimated** |

Per-connection enumeration is required in only three places: the file format (L0), the synapse table handed to Lava (L4), and the compiler and chip (L6–L7). At every other layer the connection list can be streamed, stored as columns, or reduced to per-projection values.

---

## L0 → L1: file → XML parser

| | |
|---|---|
| **Data** | Every `<connection>` element: `preCellId`, `postCellId`, `weight`, `delay` (text), the projection's `synapse`, `<population size>`, and spike-source components |
| **Cardinality** | `E` elements |
| **Before** | `ET.parse(path).getroot()` built the whole DOM. It stayed alive until `parse()` returned, so it overlapped with the IR being built. 10.9 GB at N12500 (5.3× the file) **measured** |
| **Needed** | One element at a time |
| **Done** | `ET.iterparse`. Each `<connection>` is appended to typed per-projection buffers and removed from the tree as it is read. Output is unchanged: edge mode is identical to the DOM parser on all 55 model files in the repository (nodes, edges with keys and attributes, graph attributes) |

## L1 → L2: parser → IR graph

| | |
|---|---|
| **Data per edge** | `projection`, `connection_id`, `synapse`, `synapse_type`, `synapse_attrs`, `weight` (float, sign applied), `delay` (float, s) |
| **Data per node** | `component`, `population`, `instance`, `location`, `properties` |
| **Graph-level** | `components` (one dict per component), `inputs` (one dict per input, `I` entries), `id`, `network_id`, `properties` |
| **Cardinality** | `E` edges, `N` nodes, `I` input dicts |
| **Before** | A networkx edge with a 7-key dict: about 840 B per edge. At N12500 the IR was about 13 GB **measured** (0.9 KB per edge in the sweep) |
| **Downstream use** | Only `Network` reads edges (`networks/network.py`), and only `source`, `target`, `synapse`, `weight` and `delay`. `projection`, `connection_id`, `synapse_type` and `synapse_attrs` have no consumer outside the parser: they are per-projection constants copied onto every edge |
| **Needed per connection** | `pre` index, `post` index. Weight and delay only when they differ within a projection |
| **Done (default; `edges=True` keeps edges)** | One columnar table per projection in `graph.graph["projections"]`: `pre` / `post` int32, `weight` / `delay` as a scalar when uniform and a float64 array otherwise. That is 8 B per connection for Brunel. N12500 parses in **50 s at under 1 GB peak, leaving a 0.21 GB IR** (before: 254 s, 24.1 GB) **measured** |

The spike-source conversion (`_convert_spike_source_populations`) also builds one dict per input connection: 12,500 dicts at N12500. Each copies `component_attrs`, which is shared per component. That is small at this size, but it is a per-input record that could be a column as well.

## L2 → L3: IR → `Network` assembly

`Network._assemble` runs four stages. These are the inputs and outputs of each:

### `_map_nodes_to_processes`
- **In:** each node's `component`.
- **Mapping calls:** one per *cell component*, not per node. `ProcessSpec.physical` holds scalars, except `v` and `bias`, which may be per-cell arrays.
- **Out:** `N`-length arrays for `v` and `bias` only.
- **Enumerates connections?** No.

### `_build_adjacency_matrix`
- **Mapping calls:** one per *synapse component*: `SynapseSpec.weight_scale`, `recurrent_delay_offset`, `use_connection_delays`, plus `du` imposed on the neuron. The cell used is the first post-synaptic cell.
- **Per-connection input:** `(pre, post, w_nml, delay_s)`.
- **Per-connection work:**
  - `w = w_nml · weight_scale`
  - `d = round(delay/dt) + offset`
- **Out:** CSR `weights[pre, post]` (volts) and CSR `delays[pre, post]` (steps), with the same sparsity pattern.
  - Parallel connections are summed. Their delays must agree, otherwise `MappingError`.
  - P = 15.6M pairs: about 187 MB each (12 B per entry) **estimated**.
- **Before:** dense `N×N` float64 weights, int64 delays and a bool mask, plus transposed and cast copies in `_create_lava_processes`. About 10 GB at N12500 **estimated** from the dtypes.
- **After (sparse, edges):** `Network()` added about 0.9 GB over the parsed graph and took 29.5 s at N12500 **measured**.
  - At N1215, assembly costs +68 MB / 0.42 s against +141 MB / 1.47 s for the dense version **measured**.
- **Per-connection Python work:** only for networkx edges. Table rows are handled with numpy (`neuroml2loihi.networks.connectivity`): `w = w_k · weight_scale_k`, `d = rint(delay_k/dt) + offset_k`, then one `coo → csr`. N12500 assembly drops from 29.5 s to 5.1 s **measured**.
  - Tables and edges produce identical processes (`tests/test_connection_tables.py`, derived and paper-v1 mappings), and the N25 replay is bit-identical in both modes.

### `_create_input_process`
- **Mapping calls:** one handler call per *input*, `I`. Spike-source synapse specs are resolved per synapse component.
- **Out per input:**
  - `steps: list[int]` (RingBuffer indices)
  - a weight in volts (the input's connection weight × `weight_scale`)
  - or a bias contribution
- **Cardinality:**
  - `X` Python ints in `input_rows`: 37.5M at N12500, about 1.3 GB **estimated** (36 B per int object plus the pointer)
  - `I` weights
- **Consolidate:**
  - **Steps:** store them as one `int32[X]` array plus `int64[I+1]` offsets (CSR by input), 150 MB.
  - **Generate in-network:** for Poisson inputs, the train is fully determined by `(seed + index, p, start, stop)`. Passing only those parameters to a generator process would remove `X` from the host entirely. Replay (`input_spike_files`) still needs the spikes.
  - **Weights:** per-projection scalars in Brunel.

### `_create_lava_processes`
- **`plan_fixed_point`**
  - **In:** all weight matrices.
  - **Needed:** only `min |w|` and `max |w|` over nonzero weights, plus `vth`. Two aggregates, not the matrices.
- **`FixedPoint.weights`** is elementwise over stored values. It now works on CSR `.data` (P values), not on `N×N`.
- **Neuron parameters:** scalars or `N` arrays.

## L3 → L4: `Network` → Lava process constructors

| Process | Argument | Shape / form | N12500 |
|---|---|---|---|
| `LIFRefractory` | `du`, `dv`, `vth`, `refractory_period`, `v`, `bias_mant`, `bias_exp` | scalars or `(N,)` | under 1 MB |
| `DelaySparse` (recurrent) | `weights` | CSR `(post, pre)`, int32, `P` stored | 125 MB **est.** |
| | `delays` | CSR, same pattern, platform int, `P` stored | 187 MB **est.** |
| | `max_delay`, `weight_exp` | scalars | — |
| | internal `a_buff` | `(N, D+1)` | 6 MB |
| `Sparse` (input) | `weights` | CSR `(N, I)`, `I` stored | under 1 MB (was dense `N×I`: 0.6–1.25 GB) |
| `RingBuffer` (input source) | `data` | dense `int32 (I, T)` | **600 MB est.**: one int per input per step, 25% ones here |
| Spike recorder (`experiment.py:_build_spike_recorders`) | one `Sparse` selector CSR `(R, N)` with one 1 per row, one `Receiver((R,))` and one `Monitor` / `StateProbe` for all recorded neurons | `R` stored entries | under 1 MB. Was one `Dense(int32 (N, N))` + `Receiver((N,))` per recorded neuron: 7.8 TB at R = N **est.** |
| Voltage `Monitor` | the whole `neuron.v` over `T` | `(T, N)` float64 | 1.2 GB **est.**; none with `record_voltage = false` |

**Consolidation at this interface**
- **DelaySparse delays (opt-in).** `config.parameters["scalar_delays"] = True` passes a single `int` when every synapse has the same delay; Brunel uses 61 steps everywhere.
  - On the CPU simulator this is bit-identical but slower: Lava expands the `int` back into a per-synapse matrix by CSR item assignment. Brunel N1215 over 400 steps took 112 s and 1.41 GB, against 14 s and 0.67 GB with the CSR **measured**. So the per-synapse CSR stays the default.
  - It is intended for Loihi, where `NcModelDelaySparse` has a scalar branch. This has not been measured on the chip.
  - With mixed delays, one `DelaySparse` per projection (`K` processes) could each carry a scalar delay. The trade-off is that their outputs must be summed into `neuron.a_in`.
- **DelaySparse weights.** The chip and the Lava models store a weight per synapse, so the CSR keeps `P` values even when a projection has one weight. Only the index arrays are information here. Per-projection processes would allow `num_weight_bits = 1` with `weight_exp` carrying the magnitude, which saves synaptic memory on the chip.
- **Spike recorders.** **Done:** the `R` per-neuron chains are replaced by **one** `Sparse` selector (`R` stored entries), one `Receiver((R,))` and one probe. The cost went from `R·N²` to `R`.
- **RingBuffer.** The raster is dense in time. Options: bit-pack it (19 MB at 1 bit per entry), stream it in chunks, or generate Poisson input on the device (see L3).
- **Voltage Monitor.** **Done:** `record_voltage = false` turns it off. Still open: record only the columns in `voltage_output_files()`.

## L4 → L5: Lava CPU simulator (`Loihi2SimCfg`)

- **DelayDense:**
  - **Weights:** an `N×N` weight matrix and an `N×N` delay matrix in each process model.
  - **Per step:** rebuilds a `(D+1)·N × N` stack, which is 2·62·N²·8 B of transient memory.
- **DelaySparse:** memory grows with `P`, not `N²` (measured below).
- **Measured at N1215, 400 steps, whole Lava process tree (RSS):**
  - DelayDense + Dense input: **2.81 GB peak, 96 s**
  - DelaySparse + Sparse input: **0.67 GB peak, 14 s**
- **N12500:** a 40-step run completes with a 5.3 GB peak across all Lava processes **measured**; see the measurement section below.

The CPU process models live in `lava-nc`, not in `lava_loihi-0.7.0`, so this layer was checked by measurement, not by reading the source.

## L4 → L6: Loihi compile (`lava-loihi` 0.7.0)

- **`NcModelDelaySparse.allocate`** (`src/lava/proc/sparse/ncmodel.py:267`):
  1. `find(weights)` produces `(dst, src, wgt)` arrays of `P` entries.
  2. It sets `delays[dst, src] = 0` and then rewrites the stored delays. These are scipy fancy-index assignments into a CSR matrix with `P` entries.
  3. It allocates `ax_in`, `P` synapses, and `N` dendritic accumulators with `delay_bits = max_delay.bit_length()`. The limit is 6 bits, so delays above 63 steps raise.
- **`NcModelDelayDense.allocate`**, the old path (`src/lava/proc/dense/ncmodels.py:248`):
  - `net.syn.allocate(shape=weights.shape)`: **every one of the N² entries is a synapse**, zeros included. That is 156M at N12500, against 15.6M with DelaySparse.
- **Partitioner** (`src/lava/magma/compiler/subcompilers/nc/partitionable.py:682-805`):
  - It builds three Python dicts with one entry per synapse: `syn_to_syn_fmt_dict`, `synapse_idx_to_core_dict` and `_syn_to_cx_id_map`.
  - It then loops over synapses in Python (`for si in syn_indices`, `for syn_index in syn_indices`) to group them by input axon and core.
  - Host memory is of order 100 B per synapse per dict, so **several GB at P = 15.6M, estimated** (about 10× more under DelayDense).
  - This is enumeration inside the vendor compiler. It can't be consolidated from N2L, but it now scales with `P`, not `N²`.
- **Synapse encoding** (`calcSynEntryLength`, `partitionable.py:908`):
  - Each synapse is `idxBits (12) + wgtBits (≤8) + dlyBits (6)`, packed into 64-bit words per (input axon, core) entry with a 4–8-bit prefix.

## L6 → L7: chip

| Resource | Scales with | N12500 |
|---|---|---|
| Synaptic memory | `P` × about 26 bit | about 51 MB **est.** (DelayDense: N² × 26 bit, about 508 MB) |
| Dendritic accumulators (delay ring buffer) | `N × (D+1)` | 775k slots |
| Neuron state | `N` | — |
| Axon routing | pre neuron × destination cores | depends on placement |

Synapses on the chip are inherently enumerated. For random connectivity at p = 0.1, the sparse format with a 12-bit index (about 2.6 bit per *possible* synapse) beats the dense format (about 14 bit per possible synapse).

## IR shape

Networkx keeps the nodes and metadata; connections are columnar per-projection tables (implemented, the default; see {doc}`02_ir`). The `inputs_table` below is still a proposal: inputs remain per-input dicts plus spike lists, which NEURON replay needs:

```text
graph.graph["projections"] = [
  {"id": "E_net__TO__E_net", "synapse": "syn__E_net__TO__E_net",
   "pre": int32[E_k], "post": int32[E_k],          # always enumerated
   "weight": float | float32[E_k],                  # scalar when uniform
   "delay": float | float32[E_k]},                  # scalar when uniform
  ...
]
graph.graph["inputs_table"] = {"target": int32[I], "component": ..., "weight": float | float32[I],
                               "delay": float | float32[I], "steps": (int32[X], int64[I+1]) | generator params}
```

- **Parser:** streams (`iterparse`) into these arrays. Measured at N12500: under 1 GB peak and a 0.21 GB IR, against 24.1 GB.
- **`Network`:** builds the CSR per projection without a Python per-edge loop. The two outputs that must be enumerated are the `P`-entry CSR passed to `DelaySparse`, and the `I`-entry input `Sparse`.
- **Compatibility:** `NMLParser(path, edges=True)` produces networkx edges for graph tooling.

## Measurements (2026-11-25, 36 GB laptop, Python 3.10, lava-nc + lava-loihi 0.7.0)

| | Before (DOM + edges + DelayDense/Dense) | After |
|---|---|---|
| N25 replay fixture, `v` and spikes | baseline | **bit-identical** (800 × 25 voltages, 9 spikes) |
| N1215 `Network()` | +141 MB, 1.47 s | +68 MB, 0.42 s |
| N1215 CPU sim, 400 steps, process-tree peak | 2.81 GB, 96 s | 0.67 GB, 14 s |
| N12500 parse | 254 s, 24.1 GB peak | **50 s, under 1 GB peak, 0.21 GB IR** |
| N12500 `Network()` | does not fit (about 10 GB of dense matrices on top of the parse, est.) | **5.1 s**; parse + assembly peak **1.65 GB** |
| N12500 CPU sim, 40 steps, no spike recorders, `record_voltage = false` | does not fit | **completes**: 145 s including compile and startup, 5.3 GB peak across all Lava processes |

The parser memory sweep (400 Brunel networks, N = 25…1215) and the probes that produced these numbers live in the experiments worktree (`scripts/profile_parser_memory.py`, `scripts/profile_parser_large.py`).

## Open follow-ups

- **Input spikes:** store `input_rows` as a CSR-by-input `int32` array instead of Python lists, about 150 MB instead of 1.3 GB at N12500 (L3).
- **Voltage columns:** record only the neurons named in `voltage_output_files()`.
- **Vendor compiler:** the lava-loihi partitioner builds per-synapse Python dicts (L6). Measure it on the Loihi host at N12500.
