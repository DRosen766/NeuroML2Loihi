"""Tests for the mapping-function API and registry (no Lava required)."""

import pytest

import neuroml2loihi.mappings as m
from neuroml2loihi.mappings.api import (
    Component,
    MappingContext,
    MappingError,
    ProcessSpec,
    resolve_process,
)


def test_register_mapping_function_direct_and_decorator():
    def fn(component, ctx):
        return ProcessSpec(process="x:y")

    assert m.register_mapping_function("myCell", fn) is fn
    assert m.get_mapping_function("myCell") is fn

    @m.register_mapping_function("myOtherCell", process="pkg:Proc")
    def other(component, ctx):
        return ProcessSpec(process="pkg:Proc")

    assert m.get_mapping_function("myOtherCell") is other
    assert m.get_entry("myOtherCell")["process"] == "pkg:Proc"
    assert {"myCell", "myOtherCell"} <= set(m.registered_tags())


def test_user_function_overrides_builtin_and_reset_restores():
    builtin = m.get_mapping_function("iafCell")

    def mine(component, ctx):
        return ProcessSpec(process="x:y")

    m.register_mapping_function("iafCell", mine)
    assert m.get_mapping_function("iafCell") is mine
    m.reset_mappings()
    assert m.get_mapping_function("iafCell") is builtin


def test_register_mapping_function_rejects_non_callables():
    with pytest.raises(TypeError):
        m.register_mapping_function("bad", 42)


def test_registered_tags_needs_no_lava_and_lists_builtins():
    assert set(m.BUILTIN_TAGS) <= set(m.registered_tags())


def test_process_spec_rejects_unknown_physical_params():
    with pytest.raises(MappingError, match="Unknown physical neuron parameter"):
        ProcessSpec(process="x:y", physical={"tau": 1.0})


class TestComponent:
    def test_from_definition_splits_parser_extras(self):
        comp = Component.from_definition(
            "s", {"type": "spikeArray", "attributes": {"id": "s", "_spike_times": [0.1]}}
        )
        assert comp.tag == "spikeArray"
        assert comp.attributes == {"id": "s"}
        assert comp.extra == {"_spike_times": [0.1]}

    def test_q_parses_units_and_defaults(self):
        comp = Component(id="c", tag="iafCell", attributes={"C": "3pF"})
        assert comp.q("C") == pytest.approx(3e-12)
        assert comp.q("refract", default=0.0) == 0.0
        with pytest.raises(MappingError, match=r"\[iafCell 'c', attribute 'thresh'\]"):
            comp.q("thresh")

    def test_q_bad_unit_names_attribute(self):
        comp = Component(id="c", tag="iafCell", attributes={"C": "3 parsecs"})
        with pytest.raises(MappingError, match="attribute 'C'"):
            comp.q("C")


class TestMappingContext:
    def test_steps_rounds_to_nearest(self):
        ctx = MappingContext(dt=2.5e-5)
        assert ctx.steps(9.999999999999999e-05) == 4
        assert ctx.steps(1.5e-3) == 60
        assert ctx.dt == 2.5e-5
        assert not ctx.is_hardware
        assert MappingContext(dt=1e-3, backend="hw").is_hardware

    def test_require_cell(self):
        comp = Component(id="s", tag="expTwoSynapse", attributes={})
        with pytest.raises(MappingError, match="post-synaptic cell"):
            MappingContext(dt=1e-3).require_cell(comp)


def test_resolve_process():
    import collections

    assert resolve_process("collections:OrderedDict") is collections.OrderedDict
    assert resolve_process(dict) is dict
    with pytest.raises(MappingError):
        resolve_process("no_colon")
    with pytest.raises(ImportError):
        resolve_process("not_a_module_xyz:Thing")


def test_mapping_error_is_a_compile_error():
    from neuroml2loihi.exceptions import CompileError

    assert issubclass(MappingError, CompileError)
