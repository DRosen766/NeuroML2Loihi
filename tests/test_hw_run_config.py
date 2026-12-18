"""Hardware run config and neuron-model guard. Needs Lava, not lava-loihi."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("lava.magma.core.run_configs", reason="neuroml2loihi.experiments needs Lava")

import neuroml2loihi.backends  # noqa: F401 - marks this file as a backend test


@pytest.fixture
def hardware(monkeypatch):
    """The live hardware module with an empty registry.

    Imported per test: other suites drop neuroml2loihi modules from sys.modules,
    so a module-level import can be a stale copy the experiment does not use.
    """
    import importlib

    module = importlib.import_module("neuroml2loihi.backends.hardware")
    monkeypatch.setattr(module, "_REGISTERED_HW_PROC_MODELS", {})
    return module


def _experiment_cls():
    from neuroml2loihi.experiments.experiment import Experiment

    return Experiment


# ------------------------------------------------------------------ run config


def test_run_config_merges_builtin_registered_and_caller_models(monkeypatch, hardware):
    pytest.importorskip("lava.magma.core.run_configs")
    monkeypatch.setattr(
        hardware, "builtin_hw_proc_models", lambda: {"A": "builtin", "B": "builtin"}
    )
    hardware.register_hw_proc_models({"B": "registered", "C": "registered"})
    cfg = hardware.N2LLoihi2HwCfg(exception_proc_model_map={"C": "caller"})
    assert cfg.exception_proc_model_map == {"A": "builtin", "B": "registered", "C": "caller"}
    assert hardware.HardwareBackend.__new__(hardware.HardwareBackend).backend is (
        hardware.N2LLoihi2HwCfg
    )


# ------------------------------------------------------------------ LIFRefractory guard


def _lif_refractory_experiment():
    pytest.importorskip("lava.proc.lif.process")
    from lava.proc.lif.process import LIFRefractory

    exp = _experiment_cls().__new__(_experiment_cls())
    exp.network = SimpleNamespace(neuron_process=LIFRefractory(shape=(1,)))
    return exp, LIFRefractory


def test_lif_refractory_without_hw_model_fails_fast(monkeypatch, hardware):
    exp, _ = _lif_refractory_experiment()
    monkeypatch.setitem(sys.modules, "lava.proc.lif.ncmodels", None)  # import -> ImportError
    from neuroml2loihi.exceptions import CompileError

    with pytest.raises(CompileError, match="register_hw_proc_models"):
        exp._validate_hardware_neuron_model()


def test_lif_refractory_with_registered_model_passes(monkeypatch, hardware):
    exp, lif_refractory = _lif_refractory_experiment()
    hardware.register_hw_proc_models({lif_refractory: object})
    exp._validate_hardware_neuron_model()


def test_lava_loihi_ncmodel_counts_as_a_hw_model(monkeypatch, hardware):
    _, lif_refractory = _lif_refractory_experiment()
    ncmodels = types.ModuleType("lava.proc.lif.ncmodels")
    ncmodels.NcModelLIFRefractory = type("M", (), {"implements_process": lif_refractory})
    monkeypatch.setitem(sys.modules, "lava.proc.lif.ncmodels", ncmodels)
    assert hardware.has_hw_proc_model(lif_refractory)
    ncmodels.NcModelLIFRefractory.implements_process = object
    assert not hardware.has_hw_proc_model(lif_refractory)


def test_other_neuron_processes_are_not_checked(hardware):
    exp = _experiment_cls().__new__(_experiment_cls())
    exp.network = SimpleNamespace(neuron_process=SimpleNamespace())
    exp._validate_hardware_neuron_model()
    exp.network = SimpleNamespace(neuron_process=None)
    exp._validate_hardware_neuron_model()
