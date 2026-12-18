"""Built-in analytic NeuroML -> Lava mappings.

Every built-in tag lives in this one module. They all read the same parsed
NML/LEMS surface (component attributes plus the run's ``dt``); none is specific
to one model family. Each function returns physical quantities (SI units), and
:mod:`neuroml2loihi.mappings.quantize` converts them to Lava state units for
the chosen backend.

Lava's CUBA LIF update (floating point), which every derivation targets::

    u[n] = (1 - du) * u[n-1] + a_in[n]
    v[n] = (1 - dv) * v[n-1] + u[n] + bias          (spike if v > vth, then v = 0)

``v`` is stored relative to the cell's resting/leak potential. ``u`` is the
voltage added to ``v`` per step, so a current ``I`` held constant contributes
``u = I * gain`` with the exact zero-order-hold gain ``gain = tau_m * dv / C``
(volts per ampere per step).

=====================  ===============  ===============================================
Tag                    Lava process     Derivation
=====================  ===============  ===============================================
iafCell                LIF              dv = 1 - exp(-dt g/C), vth = thresh - E_L
iafRefCell             LIFRefractory    as iafCell, refractory = round(refract/dt)
IF_curr_exp/_alpha     LIFRefractory    dv = 1 - exp(-dt/tau_m), vth = v_thresh - v_rest,
                                        bias = i_offset * gain, refractory = round(t_ref/dt)
expTwoSynapse          Dense            current-based at V_ref = (E_L + thresh)/2, one
                                        exponential, tau = tau_rise + tau_decay (same
                                        centroid), charge-matched: w gbase abs(erev - V_ref) Q
expCurrSynapse         DelaySparse      du = 1 - exp(-dt/tau), charge-exact w * tau
alphaCurrSynapse       DelaySparse      exponential with the alpha's charge e * w * tau
pulseGenerator         input            bias (if on for the whole run) or 1 spike/step
spikeArray             input            spike times -> steps (round to nearest)
SpikeSourcePoisson     input            Bernoulli(rate * dt) per step, seeded
=====================  ===============  ===============================================

**Charge matching.** A synaptic current kernel that delivers total charge
``Q`` maps to ``w_lava = du * Q * gain / dt``: Lava's ``u`` after one spike sums
to ``w_lava / du`` over all later steps, and that must equal ``Q / dt * gain``.

**Timing (derived from update order).** For the delay-carrying synapses,
recurrent connections use ``DelaySparse(delays = round(delay/dt) + 1)`` and an
external input spike recorded at NEURON step ``n`` is placed at RingBuffer index
``n + max(1, round(delay_in/dt))``. Both offsets follow from how each simulator
orders its updates. Latency is counted from the presynaptic spike to the first
postsynaptic voltage change, with ``D = round(delay/dt)``:

- NEURON (the reference pipeline) gives ``D + 2``: an event delivered at step
  ``t`` first affects ``v`` at ``t + 1``, and the jNeuroML synapse mod sets its
  current in the DERIVATIVE block, so ``nrn_cur`` reads the previous step's
  current (one more step).
- Lava ``DelaySparse`` with delay ``k`` gives ``k + 1`` (delay 0 delivers on the
  next step).

Equal latencies give ``k = D + 1`` (:data:`DELAY_SYNAPSE_RECURRENT_OFFSET`).
For inputs, ``RingBuffer`` sends index ``i`` at step ``i + 1`` and the input
synapse adds one step, so the voltage changes at ``i + 2``; with
``i = n + D_in`` that is NEURON's ``D_in + 2``, hence an input lag of 0
(:data:`DELAY_SYNAPSE_INPUT_LAG`). The offsets do not depend on ``tau_m``,
``tau_syn`` or the threshold. They belong to the reference pipeline: against a
mod that computes its current in ``BREAKPOINT`` (ExpSyn-style) the recurrent
offset would be 0. See the paper supplement (delay paragraph, Table S2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from neuroml2loihi.mappings.api import (
    Component,
    InputDrive,
    InputSpec,
    MappingContext,
    MappingError,
    ProcessSpec,
    SynapseSpec,
)
from neuroml2loihi.mappings.units import PYNN_UNITS

__all__ = [
    "BUILTIN_MAPPINGS",
    "BUILTIN_TAGS",
    "SPIKE_SOURCE_TAGS",
    "cell_membrane",
    "charge_to_weight",
    "exp_decay",
    "quantize_steps",
]

LIF = "lava.proc.lif.process:LIF"
LIF_REFRACTORY = "lava.proc.lif.process:LIFRefractory"
DENSE = "lava.proc.dense.process:Dense"
DELAY_DENSE = "lava.proc.dense.process:DelayDense"
#: Sparse, delay-carrying synapses: only existing connections are stored, in
#: host memory and in Loihi synaptic memory (``DelayDense`` stores all N x N).
DELAY_SPARSE = "lava.proc.sparse.process:DelaySparse"

#: Spike-source tags: populations of these components become external inputs.
SPIKE_SOURCE_TAGS: tuple[str, ...] = ("spikeArray", "SpikeSourcePoisson")

#: Steps from a presynaptic spike to the first postsynaptic voltage change in
#: the NEURON reference, beyond ``round(delay/dt)``: one for the fixed-step
#: event order, one for the jNeuroML synapse mod's previous-step current.
NEURON_SPIKE_TO_V_LATENCY = 2
#: Steps Lava's ``DelaySparse`` adds beyond its delay ``k`` (delay 0 delivers
#: on the next step).
LAVA_DELAY_SPARSE_LATENCY = 1
#: Recurrent delay offset for the delay-carrying synapses: ``k = D + 1`` makes
#: Lava's ``k + 1`` equal NEURON's ``D + 2`` (see the module docstring).
DELAY_SYNAPSE_RECURRENT_OFFSET = NEURON_SPIKE_TO_V_LATENCY - LAVA_DELAY_SPARSE_LATENCY
#: Input lag for the delay-carrying synapses: ``RingBuffer`` (+1) and the input
#: synapse (+1) already give NEURON's ``D_in + 2``.
DELAY_SYNAPSE_INPUT_LAG = 0

#: Tolerance used when two voltages must be equal (1 nV).
_V_TOL = 1e-9

_MS = PYNN_UNITS["time"]
_MV = PYNN_UNITS["voltage"]
_NA = PYNN_UNITS["current"]
_NF = PYNN_UNITS["capacitance"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def exp_decay(dt: float, tau: float) -> float:
    """Exact per-step decay fraction ``1 - exp(-dt/tau)`` (0 < result <= 1)."""
    if tau <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def quantize_steps(
    times_s: Any, dt: float, lag_steps: int = 0, num_steps: int | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """Convert spike times to sorted RingBuffer step indices (int32 array).

    The rule is round-to-nearest (``rint(t / dt)``) plus ``lag_steps``.
    Spikes that land on the same step are merged (the RingBuffer carries one
    bit per step) and counted as collisions; times further than 1e-6 steps
    from the grid are counted as off-grid; indices outside ``[0, num_steps)``
    are dropped.

    Returns:
        ``(steps, stats)`` with ``stats`` keys ``spikes``, ``collisions``,
        ``off_grid`` and ``dropped``.
    """
    times = np.asarray(times_s, dtype=float).ravel()
    exact = times / dt
    rounded = np.rint(exact)
    off_grid = int(np.count_nonzero(np.abs(exact - rounded) > 1e-6))
    steps = rounded.astype(np.int64) + int(lag_steps)
    in_range = steps >= 0
    if num_steps is not None:
        in_range &= steps < num_steps
    kept = steps[in_range]
    unique = np.unique(kept)
    stats = {
        "spikes": int(times.size),
        "collisions": int(kept.size - unique.size),
        "off_grid": off_grid,
        "dropped": int(times.size - kept.size),
    }
    return unique.astype(np.int32), stats


def cell_membrane(cell: Component) -> dict[str, float]:
    """Membrane constants of any built-in cell type.

    Returns:
        Dict with ``C`` (F), ``tau_m`` (s) and ``E_rest`` (V).

    Raises:
        MappingError: If the cell type has no built-in membrane description.
    """
    if cell.tag in ("iafCell", "iafRefCell"):
        c = cell.q("C")
        g = cell.q("leakConductance")
        if c <= 0 or g <= 0:
            raise MappingError("C and leakConductance must be > 0", cell)
        return {"C": c, "tau_m": c / g, "E_rest": cell.q("leakReversal")}
    if cell.tag in ("IF_curr_exp", "IF_curr_alpha"):
        c = cell.q("cm", bare_unit=_NF)
        tau_m = cell.q("tau_m", bare_unit=_MS)
        if c <= 0 or tau_m <= 0:
            raise MappingError("cm and tau_m must be > 0", cell)
        return {"C": c, "tau_m": tau_m, "E_rest": cell.q("v_rest", bare_unit=_MV)}
    raise MappingError(
        "has no built-in membrane description; register a mapping function "
        "for its synapses/inputs that does not need one",
        cell,
    )


def current_gain(cell: Component, ctx: MappingContext) -> float:
    """Volts added to ``v`` per step per ampere of constant current (exact ZOH)."""
    m = cell_membrane(cell)
    return m["tau_m"] * exp_decay(ctx.dt, m["tau_m"]) / m["C"]


def charge_to_weight(charge: float, du: float, cell: Component, ctx: MappingContext) -> float:
    """Lava ``u`` increment (volts) for a kernel delivering ``charge`` coulombs."""
    return du * charge * current_gain(cell, ctx) / ctx.dt


def _initial_v(cell_node_ids: tuple[str, ...], ctx: MappingContext, default: float, rest: float):
    """Initial ``v`` (relative to rest): per cell from ``ctx.instances`` if given."""
    values = [
        float(ctx.instances.get(node, {}).get("v_init", default)) - rest for node in cell_node_ids
    ]
    if values and any(abs(x - values[0]) > _V_TOL for x in values):
        return np.asarray(values, dtype=float)
    return values[0] if values else default - rest


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


def map_iaf_cell(component: Component, ctx: MappingContext) -> ProcessSpec:
    """``iafCell`` -> ``LIF`` (``iafRefCell`` -> ``LIFRefractory``)."""
    m = cell_membrane(component)
    reset = component.q("reset")
    if abs(reset - m["E_rest"]) > _V_TOL:
        raise MappingError(
            "reset != leakReversal is not supported: Lava LIF resets v to its " "resting value",
            component,
            "reset",
        )
    physical: dict[str, Any] = {
        "dv": exp_decay(ctx.dt, m["tau_m"]),
        "vth": component.q("thresh") - m["E_rest"],
        "v": _initial_v(ctx.node_ids, ctx, reset, m["E_rest"]),
    }
    derivation = {
        "dv": "1 - exp(-dt * leakConductance / C)",
        "vth": "thresh - leakReversal",
        "v": "v_init (per cell, default reset) - leakReversal",
    }
    process = LIF
    if component.tag == "iafRefCell":
        process = LIF_REFRACTORY
        physical["refractory_period"] = max(1, ctx.steps(component.q("refract")))
        derivation["refractory_period"] = "max(1, round(refract / dt))"
    return ProcessSpec(process=process, physical=physical, derivation=derivation)


def map_if_curr(component: Component, ctx: MappingContext) -> ProcessSpec:
    """PyNN ``IF_curr_exp`` / ``IF_curr_alpha`` -> ``LIFRefractory``.

    PyNN attributes are bare numbers in mV, ms, nA and nF.
    """
    m = cell_membrane(component)
    tau_e = component.q("tau_syn_E", bare_unit=_MS)
    tau_i = component.q("tau_syn_I", bare_unit=_MS)
    if abs(tau_e - tau_i) > 1e-12:
        raise MappingError(
            "tau_syn_E != tau_syn_I is not supported: CUBA LIF has a single "
            "current state per neuron",
            component,
            "tau_syn_I",
        )
    v_reset = component.q("v_reset", bare_unit=_MV)
    if abs(v_reset - m["E_rest"]) > _V_TOL:
        raise MappingError(
            "v_reset != v_rest is not supported: Lava LIF resets v to its resting value",
            component,
            "v_reset",
        )
    dv = exp_decay(ctx.dt, m["tau_m"])
    i_offset = component.q("i_offset", default=0.0, bare_unit=_NA)
    v_init = component.q("v_init", default=m["E_rest"], bare_unit=_MV)
    return ProcessSpec(
        process=LIF_REFRACTORY,
        physical={
            "dv": dv,
            "vth": component.q("v_thresh", bare_unit=_MV) - m["E_rest"],
            "bias": i_offset * m["tau_m"] * dv / m["C"],
            "refractory_period": max(1, ctx.steps(component.q("tau_refrac", bare_unit=_MS))),
            "v": _initial_v(ctx.node_ids, ctx, v_init, m["E_rest"]),
        },
        derivation={
            "dv": "1 - exp(-dt / tau_m)",
            "vth": "v_thresh - v_rest",
            "bias": "i_offset * tau_m * dv / cm  (exact steady state)",
            "refractory_period": "max(1, round(tau_refrac / dt))",
            "v": "v_init (per cell) - v_rest",
        },
    )


# ---------------------------------------------------------------------------
# Synapses
# ---------------------------------------------------------------------------


def exp_two_peak_factor(tau_rise: float, tau_decay: float) -> float:
    """NeuroML ``expTwoSynapse`` normalisation (peak conductance = gbase)."""
    if tau_rise <= 0 or abs(tau_decay - tau_rise) < 1e-15:
        return 1.0
    t_peak = (tau_rise * tau_decay / (tau_decay - tau_rise)) * math.log(tau_decay / tau_rise)
    return 1.0 / (math.exp(-t_peak / tau_decay) - math.exp(-t_peak / tau_rise))


#: Membrane voltage at which a conductance synapse's driving force is evaluated.
DRIVING_REFERENCES = ("rest", "mid", "threshold")
DEFAULT_DRIVING_REFERENCE = "mid"


def _driving_reference(cell: Component, membrane: dict[str, float], ctx: MappingContext) -> float:
    """Reference voltage for the current-based approximation of a conductance synapse.

    Selected with ``options["conductance_driving_reference"]``:

    * ``"mid"`` (default): ``(E_L + threshold) / 2``, the mean driving force
      ``erev - V`` for a membrane voltage uniformly distributed over the
      subthreshold range. Excitation is weakened and inhibition strengthened
      relative to rest, as in the conductance model near threshold.
    * ``"rest"``: ``E_L``. Overestimates excitation near threshold; on
      c302_A_Full at 5 pA this drives the network into runaway (PLMR, DVA,
      AVAL, PVCL firing), whereas NEURON's conductance model stays PLM-only.
    * ``"threshold"``: the spike threshold (weakest excitation).

    ``"mid"`` and ``"threshold"`` both reproduce NEURON A on c302_A_Full at
    the paper's 5 pA (PLML/PLMR only, 19 spikes each in 300 ms).
    """
    ref = str(ctx.options.get("conductance_driving_reference", DEFAULT_DRIVING_REFERENCE))
    if ref not in DRIVING_REFERENCES:
        raise MappingError(
            f"conductance_driving_reference must be one of {DRIVING_REFERENCES}, got {ref!r}"
        )
    rest = membrane["E_rest"]
    if ref == "rest":
        return rest
    if cell.tag in ("iafCell", "iafRefCell"):
        thresh = cell.q("thresh")
    else:
        thresh = cell.q("v_thresh", bare_unit=_MV)
    return thresh if ref == "threshold" else 0.5 * (rest + thresh)


def map_exp_two_synapse(component: Component, ctx: MappingContext) -> SynapseSpec:
    """``expTwoSynapse`` (conductance-based) -> current-based ``Dense``.

    The conductance ``g(t) = gbase * w * f * (exp(-t/tau_d) - exp(-t/tau_r))``
    is evaluated at a fixed membrane voltage ``V_ref`` (midway between rest
    and threshold by default; see :func:`_driving_reference`), so the current is
    ``g(t) * |erev - V_ref|`` with its sign taken from the connection weight
    (the parser negates inhibitory synapses). It is replaced by one exponential
    with the same centroid (``tau = tau_rise + tau_decay``) and the same charge.
    ``gbase = 0`` (c302 gap-junction placeholders) gives zero weight.
    """
    cell = ctx.require_cell(component)
    m = cell_membrane(cell)
    tau_r = component.q("tauRise", default=0.0)
    tau_d = component.q("tauDecay")
    tau = tau_r + tau_d
    du = exp_decay(ctx.dt, tau)
    gbase = component.q("gbase")
    v_ref = _driving_reference(cell, m, ctx)
    driving = abs(component.q("erev") - v_ref)
    charge_per_weight = gbase * exp_two_peak_factor(tau_r, tau_d) * (tau_d - tau_r) * driving
    return SynapseSpec(
        process=DENSE,
        weight_scale=charge_to_weight(charge_per_weight, du, cell, ctx),
        neuron_params={"du": du},
        derivation={
            "du": "1 - exp(-dt / (tauRise + tauDecay))",
            "weight_scale": "du * gbase * f_peak * (tauDecay - tauRise) * |erev - V_ref| "
            "* tau_m * dv / (C * dt)",
            "V_ref": str(
                ctx.options.get("conductance_driving_reference", DEFAULT_DRIVING_REFERENCE)
            ),
        },
    )


def _delay_synapse(component: Component, ctx: MappingContext, charge_factor: float, name: str):
    cell = ctx.require_cell(component)
    tau = component.q("tau_syn", bare_unit=_MS)
    du = exp_decay(ctx.dt, tau)
    # Connection weights are in nA (PyNN convention).
    weight_scale = charge_to_weight(charge_factor * tau * _NA, du, cell, ctx)
    return SynapseSpec(
        process=DELAY_SPARSE,
        weight_scale=weight_scale,
        neuron_params={"du": du},
        use_connection_delays=True,
        recurrent_delay_offset=DELAY_SYNAPSE_RECURRENT_OFFSET,
        input_lag_steps=DELAY_SYNAPSE_INPUT_LAG,
        recurrent_only=True,
        derivation={
            "du": "1 - exp(-dt / tau_syn)",
            "weight_scale": f"du * {name} * tau_syn * tau_m * dv / (cm * dt)  per nA",
            "delays": "round(delay / dt) + 1  (derived: NEURON D+2 = Lava k+1)",
        },
    )


def map_exp_curr_synapse(component: Component, ctx: MappingContext) -> SynapseSpec:
    """``expCurrSynapse`` -> ``DelaySparse``: native CUBA match, charge-exact."""
    return _delay_synapse(component, ctx, 1.0, "1")


def map_alpha_curr_synapse(component: Component, ctx: MappingContext) -> SynapseSpec:
    """``alphaCurrSynapse`` -> ``DelaySparse`` as a charge-matched exponential.

    The alpha kernel ``w * (t/tau) * exp(1 - t/tau)`` carries charge
    ``e * w * tau``; it is delivered with the exponential's shape instead, so
    charge arrives about ``tau`` early (median spike -0.24 ms on Brunel N25).
    """
    return _delay_synapse(component, ctx, math.e, "e")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _pulse_handler(entry: Any, component: Component, ctx: MappingContext) -> InputDrive:
    cell = ctx.require_cell(component)
    amplitude = component.q("amplitude")
    delay = component.q("delay", default=0.0)
    duration = component.q("duration", default=0.0)
    override = ctx.options.get("input_duration_seconds")
    if override is not None:
        duration = float(override)
    start = ctx.steps(delay)
    stop = min(ctx.steps(delay + duration), ctx.num_steps)
    current = amplitude * current_gain(cell, ctx)
    if start <= 0 and stop >= ctx.num_steps:
        # On for the whole run: an exact constant bias.
        return InputDrive(bias=current, stats={"mode": "bias"})
    du = float(ctx.neuron.get("du", 1.0))
    steps = list(range(max(start, 0), max(stop, 0)))
    return InputDrive(steps=steps, weight=du * current, stats={"mode": "spikes"})


def map_pulse_generator(component: Component, ctx: MappingContext) -> InputSpec:
    """``pulseGenerator`` -> constant bias, or one spike per step.

    A pulse covering the whole run becomes ``bias = I * tau_m * dv / C``
    (exact). Otherwise each step in ``[round(delay/dt), round((delay+duration)/dt))``
    carries one spike of weight ``du * I * tau_m * dv / C``, whose steady state
    through the neuron's current filter equals the same per-step voltage
    increment (onset is smoothed by the current time constant).
    """
    return InputSpec(
        handler=_pulse_handler,
        derivation={
            "bias": "amplitude * tau_m * dv / C  (whole-run pulse)",
            "weight": "du * amplitude * tau_m * dv / C per step  (windowed pulse)",
        },
    )


def _spike_array_handler(entry: Any, component: Component, ctx: MappingContext) -> InputDrive:
    times = component.extra.get("_spike_times", [])
    steps, stats = quantize_steps(times, ctx.dt, int(entry.get("_lag_steps", 0)), ctx.num_steps)
    return InputDrive(steps=steps, stats=stats)


def map_spike_array(component: Component, ctx: MappingContext) -> InputSpec:
    """``spikeArray`` -> RingBuffer steps ``round(t/dt) + input lag``."""
    return InputSpec(
        handler=_spike_array_handler,
        derivation={"steps": "round(t / dt) + max(1, round(delay/dt)) + synapse input lag"},
    )


def _poisson_handler(entry: Any, component: Component, ctx: MappingContext) -> InputDrive:
    rate = component.q("rate")
    p = rate * ctx.dt
    if p > 1.0:
        raise MappingError(
            f"rate {component.raw('rate')} gives p = {p:.3g} > 1 spike per step at "
            f"dt = {ctx.dt:g} s; use a smaller dt or replay a recorded spike file",
            component,
            "rate",
        )
    start = ctx.steps(component.q("start", default=0.0))
    stop = min(
        ctx.steps(component.q("start", default=0.0) + component.q("duration", default=1e9)),
        ctx.num_steps,
    )
    seed = int(ctx.options.get("seed", 0) or 0) + int(entry.get("_index", 0))
    rng = np.random.default_rng(seed)
    draws = np.flatnonzero(rng.random(ctx.num_steps) < p)
    draws = draws[(draws >= start) & (draws < stop)]
    steps, stats = quantize_steps(
        draws * ctx.dt, ctx.dt, int(entry.get("_lag_steps", 0)), ctx.num_steps
    )
    stats["seed"] = seed
    return InputDrive(steps=steps, stats=stats)


def map_spike_source_poisson(component: Component, ctx: MappingContext) -> InputSpec:
    """``SpikeSourcePoisson`` -> Bernoulli(rate * dt) per step, seed = LEMS seed + input index.

    At most one spike per step, as in NEURON's ``WATCH (t > tnextUsed)``. This
    is **not** the NEURON realization: for spike-for-spike comparisons, replay
    the recorded trains instead.
    """
    return InputSpec(
        handler=_poisson_handler,
        derivation={"steps": "Bernoulli(rate * dt) per step, seed = seed + input index"},
    )


#: Built-in mapping functions, keyed by NeuroML tag. One registry for every tag.
BUILTIN_MAPPINGS: dict[str, Any] = {
    "iafCell": map_iaf_cell,
    "iafRefCell": map_iaf_cell,
    "IF_curr_exp": map_if_curr,
    "IF_curr_alpha": map_if_curr,
    "expTwoSynapse": map_exp_two_synapse,
    "expCurrSynapse": map_exp_curr_synapse,
    "alphaCurrSynapse": map_alpha_curr_synapse,
    "pulseGenerator": map_pulse_generator,
    "spikeArray": map_spike_array,
    "SpikeSourcePoisson": map_spike_source_poisson,
}

#: Tags the parser accepts without Lava installed.
BUILTIN_TAGS: tuple[str, ...] = tuple(BUILTIN_MAPPINGS)
