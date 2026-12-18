"""NeuroML component -> Lava process mappings.

One registry maps every NeuroML component tag to either

* a **mapping function** ``(Component, MappingContext) -> spec`` that derives
  Lava parameters from the component's own attributes (all built-ins, see
  :mod:`neuroml2loihi.mappings.builtins`), registered with
  :func:`register_mapping_function`; or
* a **static entry** (a process class, optionally with fixed constructor
  ``params``), registered with :func:`register_mapping`. This is the v1
  behaviour and is kept for backward compatibility; a network whose cells use
  a static entry is assembled exactly as before (raw NML weights, input
  weight 1.0 x ``input_weight_scale_factor``).

The paper-v1 hand-tuned constants (sim ``du=0, dv=0``; hardware ``du=49,
dv=8, vth=131071``) are no longer the default. Restore them with
:func:`use_paper_v1_mappings`.

Lava must be installed from source to *assemble* networks; the registry
itself and the built-in derivations import without Lava.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neuroml2loihi.mappings.api import (
    Component,
    InputDrive,
    InputSpec,
    MappingContext,
    MappingError,
    ProcessSpec,
    SynapseSpec,
    resolve_process,
)
from neuroml2loihi.mappings.builtins import BUILTIN_MAPPINGS, BUILTIN_TAGS, SPIKE_SOURCE_TAGS
from neuroml2loihi.mappings.units import parse_quantity

# Sentinel distinguishing "no default given" from an explicit default of None.
_MISSING = object()

# Lazy-loaded Lava process classes
_LIF = None
_Dense = None
_LAVA_IMPORT_ERROR = None
_HARDWARE_AVAILABLE = None

#: Default process for each built-in tag (``None`` for input components).
_BUILTIN_PROCESS: dict[str, str | None] = {
    "iafCell": "lava.proc.lif.process:LIF",
    "iafRefCell": "lava.proc.lif.process:LIFRefractory",
    "IF_curr_exp": "lava.proc.lif.process:LIFRefractory",
    "IF_curr_alpha": "lava.proc.lif.process:LIFRefractory",
    "expTwoSynapse": "lava.proc.dense.process:Dense",
    "expCurrSynapse": "lava.proc.sparse.process:DelaySparse",
    "alphaCurrSynapse": "lava.proc.sparse.process:DelaySparse",
    "pulseGenerator": None,
    "spikeArray": None,
    "SpikeSourcePoisson": None,
}


def _builtin_registry() -> dict[str, Any]:
    return {
        tag: {"process": _BUILTIN_PROCESS.get(tag), "function": fn, "builtin": True}
        for tag, fn in BUILTIN_MAPPINGS.items()
    }


# The registry. Values are a process class/identifier (static), a dict
# ``{"process": cls, "params": {...}}`` (static with params), or a dict
# ``{"process": cls_or_import_string, "function": fn}`` (mapping function).
_NEUROPROCMAPPING: dict[str, Any] = _builtin_registry()


def _ensure_lava_imported() -> None:
    """Ensure Lava process classes are importable.

    Raises:
        ImportError: If Lava is not installed.
    """
    global _LIF, _Dense, _LAVA_IMPORT_ERROR

    if _LIF is not None and _Dense is not None:
        return
    if _LAVA_IMPORT_ERROR is not None:
        raise _LAVA_IMPORT_ERROR
    try:
        from lava.proc.dense.process import Dense
        from lava.proc.lif.process import LIF

        _LIF = LIF
        _Dense = Dense
    except ImportError as e:
        _LAVA_IMPORT_ERROR = ImportError(
            "Lava is required but not installed. "
            "Lava must be installed from source. "
            "See https://github.com/lava-nc/lava for installation instructions."
        )
        raise _LAVA_IMPORT_ERROR from e


def _ensure_mapping_initialized() -> None:
    """Ensure Lava is available before the mapping is used for assembly.

    Raises:
        ImportError: If Lava is not installed.
    """
    global _HARDWARE_AVAILABLE
    _ensure_lava_imported()
    if _HARDWARE_AVAILABLE is None:
        try:
            import lava.magma.compiler.subcompilers.nc.ncproc_compiler  # noqa: F401

            _HARDWARE_AVAILABLE = True
        except ImportError:
            _HARDWARE_AVAILABLE = False


class _MappingProxy(dict):
    """Dict-like view of the registry that requires Lava (legacy interface)."""

    def __getitem__(self, key):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING[key]

    def __setitem__(self, key, value):
        _ensure_mapping_initialized()
        _NEUROPROCMAPPING[key] = value

    def __delitem__(self, key):
        _ensure_mapping_initialized()
        del _NEUROPROCMAPPING[key]

    def __contains__(self, key):
        _ensure_mapping_initialized()
        return key in _NEUROPROCMAPPING

    def __iter__(self):
        _ensure_mapping_initialized()
        return iter(_NEUROPROCMAPPING)

    def __len__(self):
        _ensure_mapping_initialized()
        return len(_NEUROPROCMAPPING)

    def keys(self):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.keys()

    def values(self):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.values()

    def items(self):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.items()

    def get(self, key, default=None):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.get(key, default)

    def update(self, *args, **kwargs):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.update(*args, **kwargs)

    def pop(self, key, default=_MISSING):
        _ensure_mapping_initialized()
        if default is _MISSING:
            return _NEUROPROCMAPPING.pop(key)
        return _NEUROPROCMAPPING.pop(key, default)

    def copy(self):
        _ensure_mapping_initialized()
        return _NEUROPROCMAPPING.copy()


NEUROPROCMAPPING = _MappingProxy()


def _require_initialized() -> None:
    try:
        _ensure_mapping_initialized()
    except ImportError as e:
        raise RuntimeError(
            "Mapping not initialized. Call get_mapping() first to initialize."
        ) from e


def get_mapping() -> dict[str, Any]:
    """Return a copy of the registry.

    Raises:
        ImportError: If Lava is not installed.
    """
    _ensure_mapping_initialized()
    return _NEUROPROCMAPPING.copy()


def get_process_for_tag(tag: str) -> Any:
    """Return the Lava process class for a NeuroML tag.

    For mapping-function entries this is the default process the function
    returns; the function may still choose another process per component.

    Raises:
        KeyError: If the tag is not registered.
        RuntimeError: If Lava is not installed.
    """
    _require_initialized()
    if tag not in _NEUROPROCMAPPING:
        raise KeyError(f"NeuroML tag '{tag}' not found in NEUROPROCMAPPING")
    entry = _NEUROPROCMAPPING[tag]
    if isinstance(entry, dict):
        process = entry.get("process")
        if "function" in entry and isinstance(process, str):
            return resolve_process(process)
        return process
    return entry


def get_params_for_tag(tag: str) -> dict[str, Any]:
    """Return the static constructor ``params`` of a tag (``{}`` otherwise).

    Raises:
        KeyError: If the tag is not registered.
        RuntimeError: If Lava is not installed.
    """
    _require_initialized()
    if tag not in _NEUROPROCMAPPING:
        raise KeyError(f"NeuroML tag '{tag}' not found in NEUROPROCMAPPING")
    entry = _NEUROPROCMAPPING[tag]
    if isinstance(entry, dict):
        return dict(entry.get("params", {}))
    return {}


def get_mapping_function(tag: str) -> Callable[..., Any] | None:
    """Return the mapping function registered for a tag, or ``None`` (static/unknown).

    Does not require Lava.
    """
    entry = _NEUROPROCMAPPING.get(tag)
    if isinstance(entry, dict):
        return entry.get("function")
    return None


def get_entry(tag: str) -> Any:
    """Return the raw registry entry for a tag (``None`` if unknown). No Lava needed."""
    return _NEUROPROCMAPPING.get(tag)


def registered_tags() -> list[str]:
    """Tags currently in the registry. Does not require Lava (used by the parser)."""
    return list(_NEUROPROCMAPPING)


def is_hardware_capable() -> bool:
    """Return True if the Lava Loihi 2 hardware compiler is importable."""
    if _HARDWARE_AVAILABLE is None:
        try:
            import lava.magma.compiler.subcompilers.nc.ncproc_compiler  # noqa: F401

            return True
        except ImportError:
            return False
    return _HARDWARE_AVAILABLE


def list_available_tags() -> list[str]:
    """List all registered NeuroML tags.

    Raises:
        ImportError: If Lava is not installed.
    """
    _ensure_mapping_initialized()
    return list(_NEUROPROCMAPPING.keys())


def register_mapping(tag: str, process: Any, params: dict[str, Any] | None = None) -> None:
    """Register a static mapping (the v1 interface).

    The process is instantiated with ``params`` unchanged for every component
    of the tag; NML attributes are ignored. Overrides any built-in.

    Raises:
        TypeError: If params is provided but is not a dict.
        ImportError: If Lava is not installed.
    """
    if params is not None and not isinstance(params, dict):
        raise TypeError(f"params must be a dict, got {type(params).__name__}")
    _ensure_mapping_initialized()
    if params is not None:
        _NEUROPROCMAPPING[tag] = {"process": process, "params": params}
    else:
        _NEUROPROCMAPPING[tag] = process


def register_mapping_function(
    tag: str, function: Callable[..., Any] | None = None, process: Any = None
):
    """Register a mapping function for a NeuroML tag (overrides any built-in).

    Usable directly or as a decorator::

        register_mapping_function("myCell", my_fn)

        @register_mapping_function("myCell")
        def my_fn(component, ctx): ...

    Args:
        tag: NeuroML element name.
        function: ``(Component, MappingContext) -> ProcessSpec | SynapseSpec | InputSpec``.
        process: Optional default process (reported by
            :func:`get_process_for_tag`).

    Does not require Lava.
    """

    def _register(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(fn):
            raise TypeError(f"mapping function must be callable, got {type(fn).__name__}")
        _NEUROPROCMAPPING[tag] = {"process": process, "function": fn}
        return fn

    if function is not None:
        return _register(function)
    return _register


def reset_mappings() -> None:
    """Restore the registry to the built-in mapping functions only."""
    _NEUROPROCMAPPING.clear()
    _NEUROPROCMAPPING.update(_builtin_registry())


#: Paper-v1 hand-tuned constants (static mappings).
PAPER_V1_CONSTANTS: dict[str, dict[str, Any]] = {
    "sim": {"du": 0, "dv": 0},
    "hw": {"vth": 131071, "du": 49, "dv": 8},
}


def use_paper_v1_mappings(backend: str | None = None) -> None:
    """Register the paper-v1 static mappings.

    ``iafCell`` -> ``LIF`` with the v1 constants and ``expTwoSynapse`` -> ``Dense``.

    Networks assembled afterwards reproduce the v1 runs bit for bit: static
    neuron constants, raw NML weights, and one input spike per step at weight
    ``1.0 x input_weight_scale_factor``.

    Args:
        backend: ``"sim"`` or ``"hw"``; defaults to ``"hw"`` when the Loihi 2
            compiler is importable, matching the v1 auto-selection.
    """
    _ensure_mapping_initialized()
    if backend is None:
        backend = "hw" if is_hardware_capable() else "sim"
    from lava.proc.dense.process import Dense
    from lava.proc.lif.process import LIF

    register_mapping("iafCell", LIF, params=dict(PAPER_V1_CONSTANTS[backend]))
    register_mapping("expTwoSynapse", Dense)


__all__ = [
    "BUILTIN_TAGS",
    "Component",
    "InputDrive",
    "InputSpec",
    "MappingContext",
    "MappingError",
    "NEUROPROCMAPPING",
    "PAPER_V1_CONSTANTS",
    "ProcessSpec",
    "SPIKE_SOURCE_TAGS",
    "SynapseSpec",
    "get_entry",
    "get_mapping",
    "get_mapping_function",
    "get_params_for_tag",
    "get_process_for_tag",
    "is_hardware_capable",
    "list_available_tags",
    "parse_quantity",
    "register_mapping",
    "register_mapping_function",
    "registered_tags",
    "reset_mappings",
    "resolve_process",
    "use_paper_v1_mappings",
]
