"""Loihi 2 hardware backend."""

import logging
from collections.abc import Mapping
from typing import Any

from lava.magma.core.run_configs import Loihi2HwCfg

from neuroml2loihi.backends.base import Backend
from neuroml2loihi.ir.config import Configuration

logger = logging.getLogger(__name__)

#: Process -> ProcessModel overrides added with :func:`register_hw_proc_models`.
_REGISTERED_HW_PROC_MODELS: dict[Any, Any] = {}


def register_hw_proc_models(models: Mapping[Any, Any]) -> None:
    """Register Loihi 2 process models for processes lava-loihi does not implement.

    Every hardware run config (:class:`N2LLoihi2HwCfg`) passes them to Lava as
    ``exception_proc_model_map``, so a user-supplied model is selected for its
    process, e.g. a Loihi 2 model for ``LIFRefractory``, which lava-loihi 0.7.0
    implements only on the CPU. Later registrations replace earlier ones for the
    same process.

    Args:
        models: ``{ProcessClass: ProcessModelClass}``.
    """
    _REGISTERED_HW_PROC_MODELS.update(models)


def registered_hw_proc_models() -> dict[Any, Any]:
    """A copy of the process models added with :func:`register_hw_proc_models`."""
    return dict(_REGISTERED_HW_PROC_MODELS)


def builtin_hw_proc_models() -> dict[Any, Any]:
    """N2L's own hardware process models: input injector, sparse sources, spike loggers.

    Imported on use: they need lava-loihi.
    """
    from neuroml2loihi.backends.input_injector.processes import (
        HW_PROC_MODELS as INJECTOR_MODELS,
    )
    from neuroml2loihi.backends.spike_logger.processes import (
        HW_PROC_MODELS as SPIKE_LOGGER_MODELS,
    )
    from neuroml2loihi.inputs.sparse_source import HW_PROC_MODELS as INPUT_MODELS

    return {**INPUT_MODELS, **INJECTOR_MODELS, **SPIKE_LOGGER_MODELS}


def has_hw_proc_model(process_class: type) -> bool:
    """Whether a Loihi 2 model exists for ``process_class`` (registered or in lava-loihi).

    lava-loihi's neuron models live in ``<process module>.ncmodels`` (e.g.
    ``lava.proc.lif.ncmodels``); a class there that ``@implements`` the process
    counts, as does one added with :func:`register_hw_proc_models`.
    """
    if process_class in _REGISTERED_HW_PROC_MODELS:
        return True
    import importlib

    module = process_class.__module__.rsplit(".", 1)[0] + ".ncmodels"
    try:
        ncmodels = importlib.import_module(module)
    except ImportError:
        return False
    return any(
        getattr(obj, "implements_process", None) is process_class for obj in vars(ncmodels).values()
    )


class N2LLoihi2HwCfg(Loihi2HwCfg):
    """``Loihi2HwCfg`` that also selects N2L's hardware process models.

    Adds :func:`builtin_hw_proc_models` (embedded-CPU input injector and spike
    loggers, sparse input sources) and :func:`registered_hw_proc_models` to
    ``exception_proc_model_map``. Entries passed by the caller take precedence,
    then registered ones.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["exception_proc_model_map"] = {
            **builtin_hw_proc_models(),
            **registered_hw_proc_models(),
            **(kwargs.get("exception_proc_model_map") or {}),
        }
        super().__init__(*args, **kwargs)


class HardwareBackend(Backend):
    """Backend for executing networks on Loihi 2 hardware.

    Requires access to physical Loihi 2 hardware.
    May be feature-flagged or optional depending on availability.
    """

    def __init__(self, config: Configuration, **kwargs: Any) -> None:
        """Initialize hardware backend.

        Args:
            config: Simulation configuration.
            kwargs: Additional hardware-specific parameters.
        """
        super().__init__(config, **kwargs)
        logger.debug("HardwareBackend initialized")

    @property
    def backend(self) -> type[Loihi2HwCfg]:
        """Get the Lava hardware run-config class.

        Returns:
            :class:`N2LLoihi2HwCfg`, a ``Loihi2HwCfg`` subclass that adds the N2L
            hardware process models.
        """
        return N2LLoihi2HwCfg
