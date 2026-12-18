# Changelog

All notable changes to `neuroml-loihi` are listed here. Versions follow
[Semantic Versioning](https://semver.org/).

## 2.0.0

### Breaking changes

- **Analytic NeuroML → Lava mappings are the default.** Each built-in tag now
  derives every Lava parameter from the component's own NML/LEMS attributes:
  `iafCell`, `iafRefCell`, `IF_curr_exp`, `IF_curr_alpha`, `expTwoSynapse`,
  `expCurrSynapse`, `alphaCurrSynapse`, `pulseGenerator`, `spikeArray` and
  `SpikeSourcePoisson`. The derivations are in `mapping.json` and
  `mappings/README.md`. `use_paper_v1_mappings()` restores the v1 static mappings.
- **The parser stores connections as projection tables by default.**
  `NMLParser(path)` keeps one columnar table per projection in
  `graph.graph["projections"]`, and the graph has no networkx edges. Use
  `NMLParser(path, edges=True)` for the previous edge graph.
- **Output timestamps follow the end-of-step convention.** Row `r` of every
  output is at `t = (r + 1) · dt`, and `metadata.json` records `time_convention`.
  Comparisons pair NEURON and Loihi samples by time.
- **Spikes are recorded through one batched chain.** All recorded neurons share
  one `Sparse` selector → `Receiver` → `Monitor`/`StateProbe` chain, which replaces
  the per-neuron recorders.
- **`HardwareBackend.backend` returns `N2LLoihi2HwCfg`,** a `Loihi2HwCfg`
  subclass that adds N2L's hardware process models.

### Added

- **Mapping API** (`neuroml2loihi.mappings.api`): register a mapping function
  per NeuroML tag. Errors name the component and attribute.
- **Spike-file replay:** a `TIME_ID` spike-file reader (chunked, bounded memory),
  round-to-nearest quantization, sha256 provenance in `metadata.json`,
  `neuroml2loihi.reference.load_reference_run()` and
  `examples/replay_reference_sim.py`.
- **Scalable connectivity:** a streaming parser, sparse weights and delays
  (`DelaySparse`, `Sparse`), and `record_voltage = false` for spike-only runs.
  The Brunel2000 N12500 network (15.6M connections) now fits through the pipeline.
- **Loihi 2 input and recording on the embedded CPUs:**
  - `hw_input = packed` (default): one bitmask per step, sent to a C injector.
  - `spike_recorder = logger`: C spike loggers.
  - `voltage_recorder = logger`: a combined spike + voltage logger.
  - Each falls back to the previous path when it does not fit.
- **`register_hw_proc_models()`** adds user process models to hardware runs. A
  `LIFRefractory` network with no Loihi 2 model now fails before compiling.
- **On-chip execution time:** profiled hardware runs also attach
  `Loihi2ExecutionTime` and write `execution_time.json`.

### Fixed

- **Energy totals were about 1000× too small.** `Loihi2Power.time_stamp` is in
  ms, but it was read as µs. Energy is now mean power × on-chip execution time,
  as in Lava's `Loihi2Profiler`. `energy.json` records `duration_source`, the
  power-sample window and the chip counts. Mean watts from earlier runs were
  correct; their joules need ×~1000.
- **Delay offsets are derived, not fitted.** A recurrent delay is
  `round(delay / dt) + 1` steps (NEURON's `D + 2` latency equals Lava
  `DelaySparse`'s `k + 1`), and inputs have no extra lag.
- **Simulator spike timestamps:** the recorder payload was flattened, giving
  timestamps of `step · N + idx`; columns are now selected per neuron.
- **Host memory at large N:** input spikes stay numpy arrays end to end, the
  network is parsed once, and build matrices are freed before a hardware run.

## 1.0.0

Initial public release.
