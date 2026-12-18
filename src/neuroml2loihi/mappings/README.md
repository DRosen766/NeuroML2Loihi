# Mappings: NeuroML components → Lava processes

Every NeuroML component tag maps to a **mapping function**. The function derives Lava parameters from the component's own attributes and the run's `dt`. Nothing is hand-tuned per model.

All built-ins live in one place, [`builtins.py`](builtins.py), and read the same parsed NML/LEMS surface. The fixed-point conversion to simulator floats or Loihi 2 registers is a separate step ([`quantize.py`](quantize.py)), so a mapping function only ever deals with physical units.

| Module | Contents | Needs Lava |
|---|---|---|
| `api.py` | `Component`, `MappingContext`, `ProcessSpec`, `SynapseSpec`, `InputSpec`, `InputDrive`, `MappingError` | no |
| `builtins.py` | every built-in mapping, plus shared helpers (`exp_decay`, `charge_to_weight`, `quantize_steps`) | no |
| `quantize.py` | `plan_fixed_point`, which builds a `FixedPoint` (sim / hw) and a `QuantizationReport` | no |
| `units.py` | `parse_quantity` (`"250pF"` → `2.5e-10`), plus the PyNN bare-number units | no |
| `__init__.py` | the registry: `register_mapping_function`, `register_mapping` (static), `reset_mappings`, `use_paper_v1_mappings` | only for assembly |

## Built-in mappings

Lava's CUBA LIF update (floating point) is the target of every derivation:

```
u[n] = (1 - du) u[n-1] + a_in[n]
v[n] = (1 - dv) v[n-1] + u[n] + bias        spike if v > vth, then v = 0
```

`v` is stored relative to rest. A constant current `I` adds `I · gain` per step, where `gain = τ_m · dv / C` is the exact zero-order-hold gain. A synaptic kernel that delivers charge `Q` maps to the weight `du · Q · gain / dt`; this is charge matching.

| Tag | Process | Derivation |
|---|---|---|
| `iafCell` | `LIF` | `dv = 1 − exp(−dt·g/C)`, `vth = thresh − E_L`; requires `reset = E_L` |
| `iafRefCell` | `LIFRefractory` | as `iafCell`, plus `refractory_period = max(1, round(refract/dt))` |
| `IF_curr_exp`, `IF_curr_alpha` | `LIFRefractory` | `dv = 1 − exp(−dt/τ_m)`, `vth = v_thresh − v_rest`, `bias = i_offset·τ_m·dv/cm`, `refractory = round(τ_ref/dt)`, per-cell `v_init`; requires `τ_syn_E = τ_syn_I` and `v_reset = v_rest` |
| `expTwoSynapse` | `Dense` | Current-based at `V_ref`, using one exponential with `τ = τ_rise + τ_decay` (same centroid) and the same charge. Weight `w·gbase·f_peak·(τ_d − τ_r)·\|erev − V_ref\|` × charge gain. The sign comes from the connection weight. |
| `expCurrSynapse` | `DelaySparse` | `du = 1 − exp(−dt/τ)`, charge-exact `w·τ`. Recurrent delay `round(D/dt) + 1`. |
| `alphaCurrSynapse` | `DelaySparse` | An exponential carrying the alpha's charge `e·w·τ`, so charge arrives about τ early. Same delays as `expCurrSynapse`. |
| `pulseGenerator` | input | A pulse that is on for the whole run becomes an exact `bias = I·gain`. Otherwise one spike per step of weight `du·I·gain`. |
| `spikeArray` | input | Steps are `round(t/dt) + max(1, round(delay/dt))` plus the synapse's input lag. |
| `SpikeSourcePoisson` | input | Bernoulli(`rate·dt`) per step, seeded with LEMS `seed` + input index. This is **not** the NEURON realization; replay recorded spike files instead. |

Notes:

- **`expTwoSynapse` driving force.** `V_ref` is set by `config.parameters["conductance_driving_reference"]`:
  - `"mid"` (default) is `(E_L + thresh)/2`, the mean driving force over a uniform subthreshold voltage.
  - `"rest"` uses `E_L`.
  - `"threshold"` uses `thresh`.

  On `c302_A_Full` at the paper's 5 pA, `"mid"` and `"threshold"` both reproduce NEURON A (PLML/PLMR only, 19 spikes each in 300 ms). `"rest"` overestimates excitation near threshold and the network runs away. `gbase = 0` (c302 gap-junction placeholders) gives zero weight, as it does in NEURON.
- **Quantization rule.** Times are rounded to the nearest step everywhere, never floored. NEURON writes event times with float noise (`9.999999999999999e-05`), so floor would put on-grid spikes one step early. Spikes that collide on one step of one source are merged and counted.
- **Delay offsets are derived.** The `+1` recurrent offset and the input lag of 0 follow from each simulator's update order. With `D = round(delay/dt)`, NEURON's spike-to-voltage latency is `D + 2`: the event affects `v` one step after delivery, and the jNeuroML synapse mod sets its current in the DERIVATIVE block, so `nrn_cur` reads the previous step's current. Lava's `DelaySparse(k)` gives `k + 1`, so `k = D + 1`. For inputs, `RingBuffer` and the input synapse each add one step, which already matches NEURON's `D_in + 2`. The offsets belong to the reference pipeline: against an ExpSyn-style mod that sets its current in `BREAKPOINT`, the recurrent offset would be 0. The earlier empirical check (first-20 ms voltage RMSE 0.012–0.017 mV with `+1`, against 0.027–0.032 mV with `+0`) agrees.
- **Delta currents.** A neuron with no synapse that sets `du` gets `du = 1`.
- **Sparse synapses.** The recurrent `DelaySparse` and the input `Sparse` store one synapse per connected (pre, post) pair (parallel connections are summed), never `N × N`.
- **Scalar delays (opt-in, hardware).** By default `DelaySparse` gets a per-synapse delay matrix. `config.parameters["scalar_delays"] = True` passes a single integer when every synapse has the same delay. This is meant for Loihi, where `NcModelDelaySparse` has a scalar branch. On the CPU simulator it is bit-identical but slower, because Lava expands the integer back into a per-synapse matrix: Brunel N1215 over 400 steps took 112 s and 1.41 GB, against 14 s and 0.67 GB. The choice is recorded in `mapping.json` under `recurrent_delays`.

## Fixed-point conversion

| | Simulator (`backend="sim"`, default) | Loihi 2 (`backend="hw"`) |
|---|---|---|
| `du`, `dv` | fractions | `round(4096·du) − 1`, `round(4096·dv)` (12 bit) |
| voltage scale | ≥ 10⁴ units/mV, raised until the smallest weight keeps ≥ 1000 units | largest scale with `vth ≤ 131071` (17 bit, compared after `<< 6`) |
| weights | `int32` after rounding | 8-bit mantissa (`\|m\| ≤ 127`), one `weight_exp` per synapse process |
| bias | float | 13-bit mantissa, 3-bit exponent |

Each run saves `mapping.json` (every derived value and its formula) and, on hardware, `quantization.json` (effective τ and error for every converted quantity). Large errors are logged as warnings, not hidden. For example, c302 at dt = 0.02 ms gives `dv = 2.73 → 3` on hardware, an effective τ_m 9 % short.

The network's `backend` must match the experiment's backend. `Experiment` raises a `RunError` if it doesn't. Hardware runs need `Network(..., backend="hw")`.

## Usage

```python
import math
from neuroml2loihi.mappings import ProcessSpec, register_mapping_function

@register_mapping_function("iafRefCell")
def map_iaf_ref_cell(component, ctx):
    tau_m = component.q("C") / component.q("leakConductance")
    return ProcessSpec(
        process="lava.proc.lif.process:LIFRefractory",
        physical={
            "dv": 1 - math.exp(-ctx.dt / tau_m),
            "vth": component.q("thresh") - component.q("leakReversal"),
            "refractory_period": round(component.q("refract") / ctx.dt),
        },
    )
```

- Register before parsing. The parser accepts exactly the registered tags.
- A cell mapping returns a `ProcessSpec`, a synapse mapping a `SynapseSpec` (with `weight_scale` and any neuron parameters such as `du`), and an input mapping an `InputSpec`.
- `MappingError` names the component and attribute when something cannot be represented. Examples: `v_reset ≠ v_rest`, synapses that impose different `du` on the same neurons, or a scalar parameter that differs across cells. Only `v` and `bias` may vary per cell.

### Static mappings (before the analytic mappings)

`register_mapping(tag, process, params={...})` still works. A network whose cells use a static mapping is assembled exactly as before: static neuron params, raw NML weights, and inputs at weight 1.0 × `input_weight_scale_factor`.

To reproduce the paper-v1 hand-tuned runs bit for bit, call this before building the network:

```python
from neuroml2loihi.mappings import use_paper_v1_mappings
use_paper_v1_mappings("hw")   # iafCell -> LIF(vth=131071, du=49, dv=8); "sim" -> du=0, dv=0
```

`reset_mappings()` restores the built-ins.

## Requirements

Lava must be installed from source to assemble and run networks: https://github.com/lava-nc/lava. The registry, the built-in derivations and the quantization code import without it.
