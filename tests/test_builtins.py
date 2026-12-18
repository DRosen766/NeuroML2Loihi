"""Derived values of every built-in mapping, checked against hand-computed numbers.

No Lava required: mapping functions return physical (SI) values and process
import strings.
"""

import math

import numpy as np
import pytest

from neuroml2loihi.mappings import BUILTIN_TAGS, get_mapping_function
from neuroml2loihi.mappings.api import (
    Component,
    InputSpec,
    MappingContext,
    MappingError,
    ProcessSpec,
    SynapseSpec,
)
from neuroml2loihi.mappings.builtins import exp_two_peak_factor, quantize_steps

# --- c302 "A" components (examples/input_files/c302_A_*.net.nml), dt = 0.02 ms ---
C302_DT = 2e-5
IAF = Component(
    id="generic_neuron_iaf_cell",
    tag="iafCell",
    attributes={
        "leakReversal": "-50mV",
        "thresh": "-30mV",
        "reset": "-50mV",
        "C": "3pF",
        "leakConductance": "0.1nS",
    },
)
EXC = Component(
    id="neuron_to_neuron_exc_syn",
    tag="expTwoSynapse",
    attributes={"gbase": "0.01nS", "erev": "0mV", "tauDecay": "10ms", "tauRise": "3ms"},
)
INH = Component(
    id="neuron_to_neuron_inh_syn",
    tag="expTwoSynapse",
    attributes={"gbase": "0.01nS", "erev": "-80mV", "tauDecay": "10ms", "tauRise": "3ms"},
)
ELEC = Component(
    id="neuron_to_neuron_elec_syn",
    tag="expTwoSynapse",
    attributes={"gbase": "0nS", "erev": "0mV", "tauDecay": "10ms", "tauRise": "3ms"},
)
PULSE = Component(
    id="offset_current",
    tag="pulseGenerator",
    attributes={"delay": "0 ms", "duration": "300 ms", "amplitude": "5pA"},
)

# --- PyNN Brunel2000 N25 components, dt = 0.025 ms ---
BRUNEL_DT = 2.5e-5
IF_CURR = {
    "cm": "0.001",
    "i_offset": "0.0",
    "tau_syn_E": "0.1",
    "tau_syn_I": "0.1",
    "v_init": "0.0",
    "tau_m": "20.0",
    "tau_refrac": "2.0",
    "v_reset": "0.0",
    "v_rest": "0.0",
    "v_thresh": "20.0",
}
IF_EXP = Component(id="IF_curr_exp_E_net", tag="IF_curr_exp", attributes=IF_CURR)
EXP_CURR = Component(id="syn_EE", tag="expCurrSynapse", attributes={"tau_syn": "0.1"})
ALPHA_CURR = Component(id="syn_EE", tag="alphaCurrSynapse", attributes={"tau_syn": "0.1"})


def ctx(dt, **kw):
    kw.setdefault("num_steps", 15000)
    return MappingContext(dt=dt, **kw)


def call(component, context):
    return get_mapping_function(component.tag)(component, context)


def test_every_builtin_tag_has_a_mapping_function():
    expected = {
        "iafCell",
        "iafRefCell",
        "IF_curr_exp",
        "IF_curr_alpha",
        "expTwoSynapse",
        "expCurrSynapse",
        "alphaCurrSynapse",
        "pulseGenerator",
        "spikeArray",
        "SpikeSourcePoisson",
    }
    assert set(BUILTIN_TAGS) == expected
    for tag in expected:
        assert callable(get_mapping_function(tag))


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


class TestIafCell:
    def test_c302_values(self):
        spec = call(IAF, ctx(C302_DT, node_ids=("PLML[0]",)))
        assert isinstance(spec, ProcessSpec)
        assert spec.process == "lava.proc.lif.process:LIF"
        tau_m = 3e-12 / 0.1e-9  # 30 ms
        assert spec.physical["dv"] == pytest.approx(1 - math.exp(-C302_DT / tau_m), rel=1e-12)
        assert spec.physical["dv"] == pytest.approx(6.66444494e-4, rel=1e-8)
        assert spec.physical["vth"] == pytest.approx(0.020)
        assert spec.physical["v"] == pytest.approx(0.0)
        assert "refractory_period" not in spec.physical

    def test_reset_must_equal_leak_reversal(self):
        bad = Component(id="c", tag="iafCell", attributes={**IAF.attributes, "reset": "-60mV"})
        with pytest.raises(MappingError, match=r"\[iafCell 'c', attribute 'reset'\]"):
            call(bad, ctx(C302_DT))

    def test_missing_attribute_names_component_and_attribute(self):
        bad = Component(id="c", tag="iafCell", attributes={"thresh": "-30mV"})
        match = r"\[iafCell 'c', attribute 'C'\] required attribute"
        with pytest.raises(MappingError, match=match):
            call(bad, ctx(C302_DT))

    def test_iaf_ref_cell_adds_refractory(self):
        ref = Component(id="r", tag="iafRefCell", attributes={**IAF.attributes, "refract": "2ms"})
        spec = call(ref, ctx(C302_DT))
        assert spec.process == "lava.proc.lif.process:LIFRefractory"
        assert spec.physical["refractory_period"] == 100

    def test_per_cell_v_init_from_instances(self):
        context = ctx(
            C302_DT,
            node_ids=("A[0]", "B[0]"),
            instances={"A[0]": {"v_init": -0.045}, "B[0]": {"v_init": -0.05}},
        )
        spec = call(IAF, context)
        np.testing.assert_allclose(spec.physical["v"], [0.005, 0.0], atol=1e-15)


class TestIfCurr:
    def test_brunel_values(self):
        spec = call(IF_EXP, ctx(BRUNEL_DT, node_ids=("E_net[0]",)))
        assert spec.process == "lava.proc.lif.process:LIFRefractory"
        assert spec.physical["dv"] == pytest.approx(1 - math.exp(-0.025 / 20.0), rel=1e-12)
        assert spec.physical["vth"] == pytest.approx(0.020)
        assert spec.physical["refractory_period"] == 80  # 2 ms / 0.025 ms
        assert spec.physical["bias"] == 0.0
        assert spec.physical["v"] == 0.0

    def test_i_offset_bias_is_exact_steady_state(self):
        comp = Component(id="c", tag="IF_curr_exp", attributes={**IF_CURR, "i_offset": "0.5"})
        spec = call(comp, ctx(BRUNEL_DT))
        dv = spec.physical["dv"]
        # Steady state bias / dv must equal i_offset * R = 0.5 nA * 20 ms / 1 pF ... in volts
        r_m = 20e-3 / 1e-12
        assert spec.physical["bias"] / dv == pytest.approx(0.5e-9 * r_m, rel=1e-12)

    @pytest.mark.parametrize(
        ("attr", "value", "match"),
        [("tau_syn_I", "5.0", "tau_syn_E != tau_syn_I"), ("v_reset", "-5.0", "v_reset != v_rest")],
    )
    def test_unsupported_dynamics_raise(self, attr, value, match):
        comp = Component(id="c", tag="IF_curr_alpha", attributes={**IF_CURR, attr: value})
        with pytest.raises(MappingError, match=match):
            call(comp, ctx(BRUNEL_DT))


# ---------------------------------------------------------------------------
# Synapses
# ---------------------------------------------------------------------------


class TestExpTwoSynapse:
    def _expected_scale(self, erev, v_ref):
        tau_r, tau_d = 3e-3, 10e-3
        du = 1 - math.exp(-C302_DT / (tau_r + tau_d))
        t_peak = (tau_r * tau_d / (tau_d - tau_r)) * math.log(tau_d / tau_r)
        f = 1 / (math.exp(-t_peak / tau_d) - math.exp(-t_peak / tau_r))
        charge = 0.01e-9 * f * (tau_d - tau_r) * abs(erev - v_ref)
        tau_m = 0.03
        gain = tau_m * (1 - math.exp(-C302_DT / tau_m)) / 3e-12
        return du, du * charge * gain / C302_DT

    def test_peak_factor(self):
        # Peak of exp(-t/10) - exp(-t/3) is 0.41784 at t = 5.16 ms, so f = 1 / 0.41784
        assert exp_two_peak_factor(3e-3, 10e-3) == pytest.approx(2.39328, rel=1e-5)

    REST = {"conductance_driving_reference": "rest"}

    def test_excitatory_charge_matched_at_rest(self):
        spec = call(EXC, ctx(C302_DT, cell=IAF, options=self.REST))
        assert isinstance(spec, SynapseSpec)
        du, scale = self._expected_scale(0.0, -0.05)
        assert spec.neuron_params["du"] == pytest.approx(du, rel=1e-12)
        assert spec.weight_scale == pytest.approx(scale, rel=1e-12)
        # Total voltage injected per unit weight (no leak) ~= Q / C = 2.79 mV
        assert spec.weight_scale / du == pytest.approx(2.79e-3, rel=2e-3)
        assert spec.use_connection_delays is False

    def test_default_reference_is_midway_between_rest_and_threshold(self):
        exc = call(EXC, ctx(C302_DT, cell=IAF))
        inh = call(INH, ctx(C302_DT, cell=IAF))
        # V_ref = -40 mV: excitation |0 - (-40)| = 40 mV, inhibition |-80 - (-40)| = 40 mV
        assert exc.weight_scale == pytest.approx(self._expected_scale(0.0, -0.04)[1], rel=1e-12)
        assert inh.weight_scale == pytest.approx(self._expected_scale(-0.08, -0.04)[1], rel=1e-12)
        assert exc.derivation["V_ref"] == "mid"

    def test_inhibitory_magnitude_uses_its_own_driving_force(self):
        spec = call(INH, ctx(C302_DT, cell=IAF, options=self.REST))
        _, scale = self._expected_scale(-0.08, -0.05)
        assert spec.weight_scale == pytest.approx(scale, rel=1e-12)
        assert spec.weight_scale > 0  # the sign comes from the connection weight

    def test_zero_gbase_gives_zero_weight(self):
        assert call(ELEC, ctx(C302_DT, cell=IAF)).weight_scale == 0.0

    @pytest.mark.parametrize(
        ("ref", "v_ref"), [("rest", -0.05), ("mid", -0.04), ("threshold", -0.03)]
    )
    def test_driving_reference_option(self, ref, v_ref):
        context = ctx(C302_DT, cell=IAF, options={"conductance_driving_reference": ref})
        exc = call(EXC, context)
        inh = call(INH, context)
        assert exc.weight_scale == pytest.approx(self._expected_scale(0.0, v_ref)[1], rel=1e-12)
        assert inh.weight_scale == pytest.approx(self._expected_scale(-0.08, v_ref)[1], rel=1e-12)

    def test_invalid_driving_reference(self):
        context = ctx(C302_DT, cell=IAF, options={"conductance_driving_reference": "peak"})
        with pytest.raises(MappingError, match="conductance_driving_reference"):
            call(EXC, context)

    def test_needs_post_synaptic_cell(self):
        with pytest.raises(MappingError, match="post-synaptic cell"):
            call(EXC, ctx(C302_DT))


class TestCurrentSynapses:
    def test_exp_curr_is_charge_exact(self):
        spec = call(EXP_CURR, ctx(BRUNEL_DT, cell=IF_EXP))
        du = 1 - math.exp(-0.25)
        assert spec.neuron_params["du"] == pytest.approx(du, rel=1e-12)
        # Lava sum of u = w_lava / du must equal w * tau_syn / cm (per nA)
        tau_m, dt = 20e-3, BRUNEL_DT
        zoh = tau_m * (1 - math.exp(-dt / tau_m)) / dt
        assert spec.weight_scale / du == pytest.approx(1e-9 * 0.1e-3 / 1e-12 * zoh, rel=1e-12)
        # Worked value: 0.0011244 nA -> 248.5 Lava units at 10^4 units/mV
        assert 0.0011243766844 * spec.weight_scale * 1e7 == pytest.approx(248.5, abs=0.2)
        assert spec.process == "lava.proc.sparse.process:DelaySparse"
        assert spec.use_connection_delays
        assert spec.recurrent_only
        assert spec.recurrent_delay_offset == 1
        assert spec.input_lag_steps == 0

    def test_alpha_curr_carries_e_times_the_charge(self):
        exp = call(EXP_CURR, ctx(BRUNEL_DT, cell=IF_EXP))
        alpha = call(ALPHA_CURR, ctx(BRUNEL_DT, cell=IF_EXP))
        assert alpha.weight_scale == pytest.approx(math.e * exp.weight_scale, rel=1e-12)
        assert alpha.neuron_params == exp.neuron_params


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class TestPulseGenerator:
    def test_whole_run_pulse_is_exact_bias(self):
        spec = call(PULSE, ctx(C302_DT))
        assert isinstance(spec, InputSpec)
        drive = spec.handler({}, PULSE, ctx(C302_DT, num_steps=15000, cell=IAF))
        assert drive.steps is None
        tau_m = 0.03
        expected = 5e-12 * tau_m * (1 - math.exp(-C302_DT / tau_m)) / 3e-12
        assert drive.bias == pytest.approx(expected, rel=1e-12)
        assert drive.bias == pytest.approx(3.33222e-5, rel=1e-5)

    def test_windowed_pulse_spikes_every_step(self):
        pulse = Component(
            id="p",
            tag="pulseGenerator",
            attributes={"delay": "10ms", "duration": "5ms", "amplitude": "5pA"},
        )
        context = ctx(1e-3, num_steps=20, cell=IAF, neuron={"du": 0.5})
        drive = call(pulse, context).handler({}, pulse, context)
        assert drive.steps == list(range(10, 15))
        tau_m = 0.03
        gain = tau_m * (1 - math.exp(-1e-3 / tau_m)) / 3e-12
        assert drive.weight == pytest.approx(0.5 * 5e-12 * gain, rel=1e-12)

    def test_duration_override(self):
        pulse = Component(
            id="p",
            tag="pulseGenerator",
            attributes={"delay": "2ms", "duration": "1ms", "amplitude": "1pA"},
        )
        context = ctx(1e-3, num_steps=20, cell=IAF, options={"input_duration_seconds": 0.004})
        assert call(pulse, context).handler({}, pulse, context).steps == [2, 3, 4, 5]


class TestSpikeArray:
    def test_neuron_float_noise_rounds_to_nearest(self):
        comp = Component(
            id="s",
            tag="spikeArray",
            attributes={},
            extra={"_spike_times": [9.999999999999999e-05, 0.00012499999999999998]},
        )
        context = ctx(BRUNEL_DT, num_steps=100)
        drive = call(comp, context).handler({"_lag_steps": 1}, comp, context)
        # floor would give 3 and 4; round-to-nearest gives 4 and 5, plus 1 lag
        assert list(drive.steps) == [5, 6]
        assert drive.weight is None  # taken from the projection's synapse
        assert drive.stats["off_grid"] == 0


def test_quantize_steps_stats():
    dt = 1e-3
    times = [0.0, 0.0004, 0.0011, 0.0101, 0.05]
    steps, stats = quantize_steps(times, dt, lag_steps=0, num_steps=20)
    # 0.0 and 0.0004 collide on step 0; 0.05 (step 50) is out of range
    assert steps.tolist() == [0, 1, 10]
    assert steps.dtype == np.int32
    assert stats == {"spikes": 5, "collisions": 1, "off_grid": 3, "dropped": 1}


class TestSpikeSourcePoisson:
    COMP = Component(
        id="p",
        tag="SpikeSourcePoisson",
        attributes={"start": "0.0ms", "duration": "10000000000.0ms", "rate": "10000.0Hz"},
    )

    def test_rate_and_determinism(self):
        context = ctx(BRUNEL_DT, num_steps=40000, options={"seed": 3})
        handler = call(self.COMP, context).handler
        a = handler({"_index": 2}, self.COMP, context)
        b = handler({"_index": 2}, self.COMP, context)
        c = handler({"_index": 3}, self.COMP, context)
        assert list(a.steps) == list(b.steps)
        assert list(a.steps) != list(c.steps)
        assert a.stats["seed"] == 5
        assert len(a.steps) / 40000 == pytest.approx(0.25, abs=0.01)

    def test_rate_above_one_per_step_raises(self):
        context = ctx(2e-4, num_steps=10)  # p = 2 spikes per step
        with pytest.raises(MappingError, match="> 1 spike per step"):
            call(self.COMP, context).handler({}, self.COMP, context)
