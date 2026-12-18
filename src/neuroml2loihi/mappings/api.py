"""User-definable NeuroML component -> Lava process mapping API.

A *mapping function* is registered per NeuroML component tag and called once
per component during network assembly::

    from neuroml2loihi.mappings import (
        MappingContext, ProcessSpec, register_mapping_function,
    )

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

Mapping functions return one of three spec types:

* :class:`ProcessSpec` for cells,
* :class:`SynapseSpec` for synapses,
* :class:`InputSpec` for stimulus components (pulse generators, spike
  sources).

Values in ``physical`` dicts are in SI units (volts, fractions per step,
steps). The network's fixed-point stage converts them to Lava state units for
the selected backend (see :mod:`neuroml2loihi.mappings.quantize`), so a mapping
function never has to know about Loihi bit widths. Values in ``params`` are
passed to the Lava process constructor unchanged.

This module has no Lava dependency.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from neuroml2loihi.exceptions import CompileError
from neuroml2loihi.mappings.units import parse_quantity

__all__ = [
    "Component",
    "InputDrive",
    "InputSpec",
    "MappingContext",
    "MappingError",
    "ProcessSpec",
    "SynapseSpec",
    "PHYSICAL_NEURON_PARAMS",
    "resolve_process",
]

_MISSING = object()

#: Neuron parameters a mapping function may return in ``ProcessSpec.physical``.
#:
#: * ``du``, ``dv``: decay fraction per step (0..1) of current and voltage.
#: * ``vth``: threshold relative to rest, in volts.
#: * ``v``: initial voltage relative to rest, in volts (scalar or per cell).
#: * ``bias``: voltage added to ``v`` every step, in volts.
#: * ``refractory_period``: steps.
PHYSICAL_NEURON_PARAMS: frozenset[str] = frozenset(
    {"du", "dv", "vth", "v", "bias", "refractory_period"}
)


class MappingError(CompileError):
    """A NeuroML component cannot be represented by its mapping.

    The message always names the component (and attribute, where relevant).
    """

    def __init__(
        self, message: str, component: Component | None = None, attribute: str | None = None
    ) -> None:
        where = ""
        if component is not None:
            where = f"[{component.tag} '{component.id}'"
            if attribute is not None:
                where += f", attribute '{attribute}'"
            where += "] "
        super().__init__(where + message)
        self.component = component
        self.attribute = attribute


@dataclass(frozen=True)
class Component:
    """A NeuroML component definition as seen by a mapping function.

    Attributes:
        id: Component id (e.g. ``"generic_neuron_iaf_cell"``).
        tag: NeuroML element name (e.g. ``"iafCell"``).
        attributes: Raw attribute strings, exactly as written in the NML.
        extra: Parser-derived data that is not an XML attribute (for example
            ``spikeArray`` spike times under ``"_spike_times"``).
    """

    id: str
    tag: str
    attributes: Mapping[str, Any]
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_definition(cls, component_id: str, definition: Mapping[str, Any]) -> Component:
        """Build from a parser component dict ``{"type": ..., "attributes": ...}``."""
        attrs = dict(definition.get("attributes", {}))
        extra = {k: attrs.pop(k) for k in list(attrs) if k.startswith("_")}
        return cls(id=component_id, tag=str(definition.get("type")), attributes=attrs, extra=extra)

    def has(self, name: str) -> bool:
        """Return True if the attribute is present."""
        return name in self.attributes

    def raw(self, name: str, default: Any = _MISSING) -> Any:
        """Return the raw attribute string."""
        if name in self.attributes:
            return self.attributes[name]
        if default is _MISSING:
            raise MappingError("required attribute is missing", self, name)
        return default

    def q(self, name: str, default: Any = _MISSING, bare_unit: float | None = None) -> float:
        """Return an attribute as an SI float.

        Args:
            name: Attribute name.
            default: Value (already SI) returned when the attribute is absent.
                Without a default, a missing attribute raises
                :class:`MappingError`.
            bare_unit: Multiplier for unitless values (PyNN attributes); see
                :data:`neuroml2loihi.mappings.units.PYNN_UNITS`.
        """
        if name not in self.attributes:
            if default is _MISSING:
                raise MappingError("required attribute is missing", self, name)
            return default
        try:
            return parse_quantity(self.attributes[name], bare_unit=bare_unit)
        except ValueError as e:
            raise MappingError(str(e), self, name) from e


@dataclass
class MappingContext:
    """Run-level information passed to every mapping function.

    Attributes:
        dt: Simulation step in seconds.
        backend: ``"sim"`` (floating-point simulator) or ``"hw"`` (Loihi 2).
        num_steps: Number of simulation steps.
        graph: The parsed network graph (read-only by convention).
        options: Free-form run options (``config.parameters``), e.g. ``seed``
            or ``input_duration_seconds``.
        instances: Per-node values, ``{node_id: {"v_init": volts}}``.
        cell: For synapse and input mappings: the post-synaptic cell
            component (all post-synaptic cells share one process).
        node_ids: Node ids that use the component being mapped, in network
            order (cells only).
        fan_in: Number of incoming recurrent connections per node id.
        neuron: For input mappings: the resolved physical parameters of the
            neuron process (``du``, ``dv``, ...), so an input can be expressed
            exactly in terms of the neuron's own dynamics.
    """

    dt: float
    backend: str = "sim"
    num_steps: int = 0
    graph: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)
    instances: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    cell: Component | None = None
    node_ids: tuple[str, ...] = ()
    fan_in: Mapping[str, int] = field(default_factory=dict)
    neuron: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def q(value: Any, bare_unit: float | None = None) -> float:
        """Parse a quantity string to SI (see :func:`parse_quantity`)."""
        return parse_quantity(value, bare_unit=bare_unit)

    @property
    def is_hardware(self) -> bool:
        """True when mapping for the Loihi 2 backend."""
        return self.backend == "hw"

    def steps(self, seconds: float) -> int:
        """Convert a duration to a whole number of steps (round to nearest).

        This is the single quantization rule used everywhere in N2L: NEURON
        writes event times with float noise (``9.999999999999999e-05``), so
        truncation would put on-grid times one step early.
        """
        return int(round(seconds / self.dt))

    def require_cell(self, component: Component) -> Component:
        """Return the post-synaptic cell or raise a MappingError."""
        if self.cell is None:
            raise MappingError(
                "needs the post-synaptic cell's parameters, but none was found "
                "(is the synapse used by a projection onto a mapped cell?)",
                component,
            )
        return self.cell


@dataclass
class ProcessSpec:
    """Mapping result for a cell component.

    Attributes:
        process: Lava process class, or an import string
            ``"package.module:ClassName"`` resolved at assembly time.
        physical: Neuron parameters in SI units (see
            :data:`PHYSICAL_NEURON_PARAMS`). Values may be per-cell arrays
            only for ``v`` and ``bias``.
        params: Raw Lava constructor keyword arguments, passed unchanged.
        derivation: Human-readable formula for each derived value, recorded
            in ``mapping.json``.
    """

    process: Any
    physical: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    derivation: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.physical) - PHYSICAL_NEURON_PARAMS
        if unknown:
            raise MappingError(
                f"Unknown physical neuron parameter(s) {sorted(unknown)}; "
                f"allowed: {sorted(PHYSICAL_NEURON_PARAMS)}"
            )


@dataclass
class SynapseSpec:
    """Mapping result for a synapse component.

    Attributes:
        process: Lava synapse process class or import string (``Dense``,
            ``DelaySparse``, ``DelayDense``, ...). Sparse classes
            (``lava.proc.sparse``) receive ``scipy.sparse`` CSR matrices;
            dense classes receive arrays.
        weight_scale: Volts of post-synaptic current state (``u``) added per
            unit of NML connection weight per spike. The connection weight is
            multiplied by this value.
        neuron_params: Physical neuron parameters this synapse imposes on its
            post-synaptic cells, typically ``{"du": ...}`` because the CUBA
            current lives on the neuron.
        use_connection_delays: Build a delay-capable process from the
            per-connection ``delay`` values.
        recurrent_delay_offset: Steps added to ``round(delay / dt)`` for
            recurrent connections (derived from NEURON's and Lava's update
            order; see built-ins).
        input_lag_steps: Steps added to an external input's spike index.
        recurrent_only: Do not reuse this process type for external inputs;
            inputs get a plain ``Dense`` so they keep their own one-step
            delivery delay.
        params: Raw Lava constructor keyword arguments.
        derivation: Formula strings recorded in ``mapping.json``.
    """

    process: Any
    weight_scale: float = 1.0
    neuron_params: dict[str, Any] = field(default_factory=dict)
    use_connection_delays: bool = False
    recurrent_delay_offset: int = 0
    input_lag_steps: int = 0
    recurrent_only: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    derivation: dict[str, str] = field(default_factory=dict)


@dataclass
class InputDrive:
    """One external input after mapping.

    Attributes:
        steps: Step indices (0-based RingBuffer indices) at which this input
            emits a spike. ``None`` when the input is expressed as a bias.
        weight: Volts of ``u`` added per spike. ``None`` means "use the
            input's connection weight times its synapse's ``weight_scale``"
            (spike sources reached through a projection).
        bias: Volts added to the target's ``v`` every step, or ``None``.
        stats: Quantization statistics (collisions, off-grid times, ...).
    """

    steps: Any = None  # step indices (list or int array), or None
    weight: float | None = None
    bias: float | None = None
    stats: dict[str, Any] = field(default_factory=dict)


#: Signature of an input handler: ``(input_entry, component, ctx) -> InputDrive``.
InputHandler = Callable[[Mapping[str, Any], Component, MappingContext], InputDrive]


@dataclass
class InputSpec:
    """Mapping result for a stimulus component.

    Attributes:
        handler: Called once per input that uses the component, with the
            parser's input entry (``target``, ``weight``, ``synapse``,
            ``delay``, ...), the component and the context (``ctx.cell`` is the
            target's cell).
        derivation: Formula strings recorded in ``mapping.json``.
    """

    handler: InputHandler
    derivation: dict[str, str] = field(default_factory=dict)


def resolve_process(process: Any) -> Any:
    """Resolve a process class given as ``"module:ClassName"``.

    Classes (and other callables) are returned unchanged.
    """
    if not isinstance(process, str):
        return process
    module_name, sep, attr = process.partition(":")
    if not sep or not attr:
        raise MappingError(f"Process import string must look like 'pkg.mod:Class', got {process!r}")
    try:
        module = importlib.import_module(module_name)
        return getattr(module, attr)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Cannot import Lava process {process!r}: {e}") from e
