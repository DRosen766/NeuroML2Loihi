"""Mapping module for NeuroML-to-process conversions.

Provides a simple dictionary mapping NeuroML component tags to their
corresponding Lava process implementations.

Note: Lava must be installed from source. See README.md for installation instructions.
"""

from typing import Any

# Sentinel distinguishing "no default given" from an explicit default of None.
_MISSING = object()

# Lazy-loaded Lava process classes
_LIF = None
_Dense = None
_LAVA_IMPORT_ERROR = None

# Lazy-loaded mapping
_NEUROPROCMAPPING = None
_HARDWARE_AVAILABLE = None


def _ensure_lava_imported():
    """Ensure Lava process classes are imported.

    Raises:
        ImportError: If Lava is not installed.
    """
    global _LIF, _Dense, _LAVA_IMPORT_ERROR

    if _LIF is not None and _Dense is not None:
        return  # Already imported

    if _LAVA_IMPORT_ERROR is not None:
        raise _LAVA_IMPORT_ERROR  # Re-raise cached error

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


def _ensure_mapping_initialized():
    """Ensure NEUROPROCMAPPING is initialized.

    Raises:
        ImportError: If Lava is not installed.
    """
    global _NEUROPROCMAPPING, _HARDWARE_AVAILABLE

    if _NEUROPROCMAPPING is not None:
        return  # Already initialized

    _ensure_lava_imported()

    # Simulator-specific process mappings
    # "iafCell" uses the extended dict format to demonstrate per-mapping params:
    # du=0 and dv=0 set the current and voltage decay constants to zero, which
    # disables decay entirely (the state persists fully between timesteps).
    _simulator_mapping: dict[str, Any] = {
        "iafCell": {
            "process": _LIF,
            "params": {
                "du": 0,  # zero decay constant: no current decay
                "dv": 0,  # zero decay constant: no voltage decay
            },
        },
        "expTwoSynapse": _Dense,
    }

    # Hardware-specific process mappings
    _hardware_mapping: dict[str, Any] = {
        "iafCell": {
            "process": _LIF,
            "params": {
                # Loihi's internal voltage threshold corresponding to 1.0 in floating-point.
                "vth": 131071,
                # Current/voltage decay constants tuned so the hardware
                # neuron's dynamics match the reference simulation. These
                # values were selected empirically; the earlier defaults
                # (du=50, dv=10) produced a mismatched operating point.
                "du": 49,  # tuned current decay
                "dv": 8,  # tuned voltage decay
            },
        },
        "expTwoSynapse": _Dense,
    }

    # Check if hardware packages are available
    _HARDWARE_AVAILABLE = False
    try:
        import lava.magma.compiler.subcompilers.nc.ncproc_compiler  # noqa: F401

        _HARDWARE_AVAILABLE = True
        # Use hardware mapping if available
        _NEUROPROCMAPPING = _hardware_mapping.copy()
    except ImportError:
        # Use simulator mapping as fallback
        _NEUROPROCMAPPING = _simulator_mapping.copy()


# Property to lazily initialize NEUROPROCMAPPING
class _MappingProxy(dict):
    """Proxy class for lazy NEUROPROCMAPPING initialization."""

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


def get_mapping() -> dict[str, Any]:
    """Get the active NeuroML-to-process mapping.

    Returns:
        Dictionary mapping NeuroML tags to Lava process classes.

    Raises:
        ImportError: If Lava is not installed.
    """
    _ensure_mapping_initialized()
    return _NEUROPROCMAPPING.copy()


def get_process_for_tag(tag: str) -> Any:
    """Retrieve Lava process class for a NeuroML tag.

    Supports both the plain-class format and the extended dict format
    ``{"process": cls, "params": {...}}``.

    Args:
        tag: NeuroML component tag (e.g., "iafCell").

    Returns:
        Lava process class for the tag.

    Raises:
        KeyError: If tag is not found in the mapping.
        ImportError: If Lava is not installed.
    """
    try:
        _ensure_mapping_initialized()
    except ImportError as e:
        raise RuntimeError(
            "Mapping not initialized. Call get_mapping() first to initialize."
        ) from e
    if tag not in _NEUROPROCMAPPING:
        raise KeyError(f"NeuroML tag '{tag}' not found in NEUROPROCMAPPING")
    entry = _NEUROPROCMAPPING[tag]
    if isinstance(entry, dict):
        return entry["process"]
    return entry


def get_params_for_tag(tag: str) -> dict[str, Any]:
    """Retrieve initialization parameters for a NeuroML tag.

    Returns the ``params`` dict stored in the mapping entry when the entry
    uses the extended dict format ``{"process": cls, "params": {...}}``.
    Returns an empty dict for plain-class entries.

    Args:
        tag: NeuroML component tag (e.g., "iafCell").

    Returns:
        Dict of keyword arguments to forward to the process constructor.

    Raises:
        KeyError: If tag is not found in the mapping.
        ImportError: If Lava is not installed.
    """
    try:
        _ensure_mapping_initialized()
    except ImportError as e:
        raise RuntimeError(
            "Mapping not initialized. Call get_mapping() first to initialize."
        ) from e
    if tag not in _NEUROPROCMAPPING:
        raise KeyError(f"NeuroML tag '{tag}' not found in NEUROPROCMAPPING")
    entry = _NEUROPROCMAPPING[tag]
    if isinstance(entry, dict):
        return dict(entry.get("params", {}))
    return {}


def is_hardware_capable() -> bool:
    """Check if Lava hardware packages are available.

    Returns:
        True if hardware packages are available, False otherwise.
    """
    if _HARDWARE_AVAILABLE is None:
        # Check hardware capability without initializing full mapping
        try:
            import lava.magma.compiler.subcompilers.nc.ncproc_compiler  # noqa: F401

            return True
        except ImportError:
            return False
    return _HARDWARE_AVAILABLE


def list_available_tags() -> list[str]:
    """List all supported NeuroML tags.

    Returns:
        List of supported NeuroML component tags.

    Raises:
        ImportError: If Lava is not installed.
    """
    _ensure_mapping_initialized()
    return list(_NEUROPROCMAPPING.keys())


def register_mapping(
    tag: str, process: Any, params: dict[str, Any] | None = None
) -> None:
    """Register or override a custom mapping.

    Args:
        tag: NeuroML component tag.
        process: Process class or identifier to map to.
        params: Optional dictionary of keyword arguments forwarded to the
            process constructor during network initialization.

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


__all__ = [
    "NEUROPROCMAPPING",
    "get_mapping",
    "get_params_for_tag",
    "get_process_for_tag",
    "is_hardware_capable",
    "list_available_tags",
    "register_mapping",
]
