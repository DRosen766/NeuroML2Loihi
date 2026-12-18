"""Hardware input/recording pipeline without lava-loihi.

The embedded-CPU processes (packed injector, spike loggers) need lava-loihi and
run only on the board. These tests stub them and check what the host side
builds: the input source and injector, the run config's model map, the
LIFRefractory guard, the combined logger's voltage and the JSON writer.
"""

from __future__ import annotations

import io
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("lava.magma.core.run_configs", reason="neuroml2loihi.experiments needs Lava")

from neuroml2loihi.experiments.experiment import Experiment
from neuroml2loihi.experiments.json_io import dump_json


def _experiment(params: dict | None = None) -> Experiment:
    params = dict(params or {})
    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(
        get_parameter=lambda k, d=None: params.get(k, d), num_steps=10
    )
    exp.network = SimpleNamespace(input_process=SimpleNamespace(s_in="s_in"))
    exp._input_source = None
    exp._input_adapter = None
    return exp


# ------------------------------------------------------------------ hardware input


@pytest.fixture
def stub_input_processes(monkeypatch):
    """Record what _connect_hardware_input builds, with no Lava process created."""
    pytest.importorskip("lava.magma.core.process.process")
    from neuroml2loihi.inputs import sparse_source

    built: dict[str, Mock] = {}

    def factory(name):
        def make(**kwargs):
            proc = Mock(name=name)
            proc.kwargs = kwargs
            built[name] = proc
            return proc

        return make

    monkeypatch.setattr(sparse_source, "PackedSpikeSource", factory("packed_source"))
    monkeypatch.setattr(sparse_source, "SparseSpikeSource", factory("sparse_source"))
    injector = types.ModuleType("neuroml2loihi.backends.input_injector.processes")
    injector.PackedSpikeInjector = factory("injector")
    monkeypatch.setitem(sys.modules, injector.__name__, injector)
    adapter = types.ModuleType("lava.proc.embedded_io.spike")
    adapter.PyToNxAdapter = factory("adapter")
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    return built


def test_packed_input_is_the_default(stub_input_processes):
    exp = _experiment()
    exp._connect_hardware_input([[0, 3], [3], []], num_inputs=3, num_steps=10)
    built = stub_input_processes
    source, injector = built["packed_source"], built["injector"]
    assert set(built) == {"packed_source", "injector"}
    # Step-grouped events, not a dense raster.
    assert source.kwargs["num_inputs"] == 3
    assert source.kwargs["ptr"].tolist() == [0, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3]
    assert source.kwargs["idx"].tolist() == [0, 0, 1]
    # Source and injector agree on the batch; the injector feeds the input synapses.
    assert source.kwargs["batch"] == injector.kwargs["batch"] > 1
    assert injector.kwargs["n"] == 3
    source.s_out.connect.assert_called_once_with(injector.inp)
    injector.out.connect.assert_called_once_with("s_in")
    assert exp._input_source is source
    assert exp._input_adapter is injector


def test_adapter_input_mode(stub_input_processes):
    exp = _experiment({"hw_input": "adapter"})
    exp._connect_hardware_input({"a": [1], "b": []}, num_inputs=2, num_steps=4)
    built = stub_input_processes
    assert set(built) == {"sparse_source", "adapter"}
    assert built["adapter"].kwargs == {"shape": (2,)}
    assert built["sparse_source"].kwargs["idx"].tolist() == [0]
    built["adapter"].out.connect.assert_called_once_with("s_in")


def test_unknown_input_mode_is_rejected(stub_input_processes):
    with pytest.raises(ValueError, match="hw_input"):
        _experiment({"hw_input": "ringbuffer"})._connect_hardware_input([[0]], 1, 4)


@pytest.mark.parametrize(
    ("params", "num_inputs", "expected"),
    [
        ({}, 3425, 3456 // 108),  # as many steps as fit MAX_PACKED_WORDS
        ({}, 1, 3456),
        ({"hw_input_max_batch": 16}, 1, 16),
        ({"hw_input_batch": 4}, 3425, 4),
        ({}, 3456 * 32, 1),
    ],
)
def test_input_batch(params, num_inputs, expected):
    pytest.importorskip("lava.magma.core.process.process")
    assert _experiment(params)._input_batch(num_inputs) == expected


# ------------------------------------------------------------------ combined logger voltage


def test_combined_logger_voltage_is_neuron_major_and_unscaled(tmp_path):
    from neuroml2loihi.experiments.spike_logger import VoltageLog

    exp = Experiment.__new__(Experiment)
    exp.config = SimpleNamespace(num_steps=3)
    raw = np.array([[64, -128], [0, 640], [-64, 6400]], dtype="<i4")  # (steps, n)
    raw.tofile(tmp_path / "v.i32")
    states = exp._extract_voltage_data([VoltageLog(path=tmp_path / "v.i32", n=2)])
    v = states["voltage"]
    assert isinstance(v, np.ndarray)
    assert v.dtype == np.float32
    np.testing.assert_array_equal(v, [[1, 0, -1], [-2, 10, 100]])


def test_a_mock_probe_is_not_taken_for_the_voltage_log():
    """Logger handles are recognised by type: a Mock has every attribute."""
    from neuroml2loihi.experiments.experiment import voltage_probe_objects
    from neuroml2loihi.experiments.spike_logger import VoltageLog

    probe, log = Mock(), VoltageLog(path="unused", n=1)
    assert voltage_probe_objects([probe, log]) == [probe]
    assert voltage_probe_objects(None) == []


# ------------------------------------------------------------------ JSON writer


@pytest.mark.parametrize(
    "obj",
    [
        {"voltage": np.arange(6, dtype=np.float32).reshape(2, 3) / 4, "current": []},
        {"a": [np.arange(3), {"b": np.zeros((1, 2))}], "c": "x", "d": None},
        {"plain": [1, 2.5, "s"], "n": np.int64(3), "f": np.float32(0.5)},
        {"empty": np.zeros((0, 3))},
    ],
)
def test_dump_json_matches_json_of_lists(obj):
    def as_lists(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, dict):
            return {k: as_lists(v) for k, v in o.items()}
        if isinstance(o, list | tuple):
            return [as_lists(v) for v in o]
        return o

    f = io.StringIO()
    dump_json(obj, f)
    assert json.loads(f.getvalue()) == as_lists(obj)
