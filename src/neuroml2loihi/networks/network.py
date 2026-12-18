"""Network class for orchestrating model assembly and execution."""

from __future__ import annotations

import logging
import re
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp

import neuroml2loihi.mappings as _mappings
from neuroml2loihi.exceptions import CompileError, ParseError
from neuroml2loihi.ir.config import Configuration
from neuroml2loihi.ir.connections import connection_count
from neuroml2loihi.mappings import (
    get_entry,
    get_mapping_function,
    get_params_for_tag,
    get_process_for_tag,
)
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
from neuroml2loihi.mappings.builtins import quantize_steps
from neuroml2loihi.mappings.quantize import FixedPoint, plan_fixed_point
from neuroml2loihi.networks.connectivity import (
    DelayConflictError,
    gather_connections,
    last_wins_dense,
    merge_parallel,
    parse_weight_value,
    synapse_weight,
)

logger = logging.getLogger(__name__)

#: Relative tolerance when several synapses impose the same neuron parameter.
_PARAM_RTOL = 1e-9


class Network:
    """Central orchestration class for network assembly and execution.

    Converts the parsed NeuroML graph and LEMS configuration into
    interconnected Lava processes that can be executed on simulator or
    hardware backends.

    Two assembly modes exist:

    * **derived** (default): every component is mapped by its registered
      mapping function (see :mod:`neuroml2loihi.mappings.builtins`); neuron
      parameters, weights, delays and inputs are derived from the NML and
      converted to Lava units by :mod:`neuroml2loihi.mappings.quantize`.
      The result is recorded in :attr:`mapping_record`.
    * **legacy**: the cells' tag has a *static* mapping
      (:func:`~neuroml2loihi.mappings.register_mapping`, e.g.
      :func:`~neuroml2loihi.mappings.use_paper_v1_mappings`). The network is
      assembled exactly as in v1: static neuron params, raw NML weights
      and one input spike per step at weight ``1.0``.

    Connections are read from the graph's projection tables and/or networkx
    edges (see :mod:`neuroml2loihi.networks.connectivity`). In derived mode
    the recurrent weights and delays are CSR matrices with one entry per
    connected (pre, post) pair, passed to a sparse synapse process
    (``DelaySparse`` for the built-in current synapses); legacy mode keeps a
    dense float32 matrix.
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        config: Configuration,
        recurrent_weight_scale_factor: float = 1.0,
        input_weight_scale_factor: float = 1.0,
        recurrent_weight_exp: int | None = None,
        input_weight_exp: int | None = None,
        backend: str | None = None,
        instances: dict[str, dict[str, float]] | None = None,
    ) -> None:
        """Initialize network with parsed graph and configuration.

        Args:
            graph: Parsed NeuroML as directed graph (from NMLParser).
            config: Parsed LEMS configuration (from LEMSParser).
            recurrent_weight_scale_factor: Gain applied to recurrent weights
                (0 disables recurrent propagation but keeps the topology).
            input_weight_scale_factor: Gain applied to input weights (> 0).
            recurrent_weight_exp: Optional ``weight_exp`` for the recurrent
                synapse process. In derived mode on hardware it is chosen
                automatically when ``None``.
            input_weight_exp: Optional ``weight_exp`` for the input process.
            backend: ``"sim"`` (default) or ``"hw"``, selecting the
                fixed-point conversion of derived parameters. It must match
                the backend the experiment runs on (checked by
                :class:`~neuroml2loihi.experiments.Experiment`): hardware runs
                need ``backend="hw"``.
            instances: Optional per-node values, ``{node_id: {"v_init": volts}}``
                (e.g. randomised initial voltages from a reference run).

        Raises:
            ParseError: If graph or config is malformed.
            CompileError: If assembly fails or a scale factor is invalid.
            MappingError: If a component cannot be represented by its mapping.
            ImportError: If Lava is not installed.
        """
        if not isinstance(graph, nx.DiGraph):
            raise ParseError(
                f"graph must be a networkx.DiGraph, got {type(graph).__name__}"
            )
        if not isinstance(config, Configuration):
            raise ParseError(
                f"config must be a Configuration, got {type(config).__name__}"
            )
        if backend is not None and backend not in ("sim", "hw"):
            raise CompileError(f"backend must be 'sim' or 'hw', got {backend!r}")

        self.graph: nx.DiGraph = graph
        self.config: Configuration = config
        self.backend: str | None = backend
        self.instances: dict[str, dict[str, float]] = dict(instances or {})
        self.input_process: Any | None = None
        self._processes: dict[str, Any] = {}
        #: Recurrent weights ``[pre, post]`` in volts of ``u``: a CSR matrix
        #: in derived mode (one entry per connected pair), a dense array in
        #: legacy mode.
        self._adjacency_matrix: sp.csr_matrix | np.ndarray | None = None

        # ``recurrent_weight_scale_factor`` may be 0 to disable recurrent
        # propagation while keeping the synapse topology intact.
        self.recurrent_weight_scale_factor: float = self._validate_scale_factor(
            "recurrent_weight_scale_factor",
            recurrent_weight_scale_factor,
            allow_zero=True,
        )
        self.input_weight_scale_factor: float = self._validate_scale_factor(
            "input_weight_scale_factor", input_weight_scale_factor
        )
        self.recurrent_weight_exp: int | None = self._validate_weight_exp(
            "recurrent_weight_exp", recurrent_weight_exp
        )
        self.input_weight_exp: int | None = self._validate_weight_exp(
            "input_weight_exp", input_weight_exp
        )

        self.neuron_process: Any | None = None
        self.recurrent_dense: Any | None = None
        self._synapse_process_class: Any | None = None
        self._node_list: list[str] = []
        self._node_to_idx: dict[str, int] = {}

        #: ``"derived"`` or ``"legacy"`` (set during assembly).
        self.mode: str = "derived"
        #: Spike rows of the external input process, aligned with its columns.
        self.input_rows: list[np.ndarray] = []  # int32 step indices per input
        #: Graph input entries (``graph.graph["inputs"]`` order) that feed
        #: ``input_rows``, one per row.
        self.input_entries: list[dict[str, Any]] = []
        #: How every component became Lava state (saved as ``mapping.json``).
        self.mapping_record: dict[str, Any] = {}
        #: Fixed-point conversion report (saved as ``quantization.json``).
        self.quantization: dict[str, Any] | None = None
        #: Provenance of replayed spike files (``config.parameters
        #: ["input_spike_files"]``), saved in ``metadata.json``.
        self.input_files: list[dict[str, Any]] = []

        # Derived-mode intermediate state
        self._neuron_spec: ProcessSpec | None = None
        self._neuron_physical: dict[str, Any] = {}
        self._synapse_specs: dict[str, SynapseSpec] = {}
        #: Recurrent delays in steps, CSR with the same pattern as
        #: ``_adjacency_matrix`` (``None`` when no synapse uses delays).
        self._recurrent_delays: sp.csr_matrix | None = None
        self._input_weights_volts: list[float] = []
        self._input_bias: np.ndarray | None = None
        self._fixed_point: FixedPoint | None = None
        self._delay_record: dict[str, Any] = {"mode": "none"}
        self._input_record: dict[str, Any] = {"process": None}

        logger.info(
            f"Initialized Network with {graph.number_of_nodes()} nodes "
            f"and {connection_count(graph)} connections"
        )

        self._assemble()

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    def _assemble(self) -> None:
        """Convert the graph into interconnected Lava processes.

        Raises:
            CompileError: If assembly fails (e.g., unmapped tags, invalid graph).
            ImportError: If Lava is not installed.
        """
        logger.info("Starting network assembly")

        if "components" not in self.graph.graph:
            raise CompileError("Graph missing 'components' attribute")

        # Looked up on the module so tests can patch it.
        _mappings._ensure_mapping_initialized()
        if self.backend is None:
            # Never infer "hw" from an importable Loihi compiler: integer
            # registers on the floating-point simulator diverge (v1 did this).
            self.backend = "sim"

        self._map_nodes_to_processes()
        self._build_adjacency_matrix()
        self._create_input_process()
        self._create_lava_processes()

        logger.info(
            f"Assembly complete ({self.mode} mode, {self.backend}): "
            f"{len(self._processes)} processes, "
            f"input_process={'created' if self.input_process else 'none'}"
        )

    @property
    def _dt(self) -> float:
        return float(self.config.timestep)

    def _context(self, **kwargs: Any) -> MappingContext:
        base: dict[str, Any] = {
            "dt": self._dt,
            "backend": self.backend or "sim",
            "num_steps": int(self.config.num_steps),
            "graph": self.graph,
            "options": dict(self.config.parameters),
            "instances": self.instances,
        }
        base.update(kwargs)
        return MappingContext(**base)

    def _component(self, component_id: str) -> Component:
        return Component.from_definition(component_id, self.graph.graph["components"][component_id])

    def _map_nodes_to_processes(self) -> None:
        """Map each node to its Lava process and derive the neuron parameters.

        Raises:
            CompileError: If a node references an unknown component or has
                an unmapped component type.
            MappingError: If the component cannot be represented.
        """
        components = self.graph.graph["components"]

        node_components: dict[str, list[str]] = {}
        for node_id, node_data in self.graph.nodes(data=True):
            component_id = node_data.get("component")
            if not component_id:
                raise CompileError(f"Node '{node_id}' missing 'component' attribute")
            if component_id not in components:
                raise CompileError(
                    f"Node '{node_id}' references unknown component '{component_id}'"
                )
            component_type = components[component_id].get("type")
            if not component_type:
                raise CompileError(f"Component '{component_id}' missing 'type' attribute")
            if get_entry(component_type) is None:
                raise CompileError(
                    f"NeuroML tag '{component_type}' has no mapping to Loihi process. "
                    f"Node '{node_id}' cannot be assembled."
                )
            node_components.setdefault(component_id, []).append(node_id)

        if not node_components:
            return

        tags = {components[c]["type"] for c in node_components}
        static_tags = {t for t in tags if get_mapping_function(t) is None}
        if static_tags and static_tags != tags:
            raise CompileError(
                f"Cannot mix static mappings {sorted(static_tags)} with mapping "
                f"functions {sorted(tags - static_tags)} in one neuron process"
            )
        self.mode = "legacy" if static_tags else "derived"

        if self.mode == "legacy":
            for component_id, nodes in node_components.items():
                tag = components[component_id]["type"]
                process_class = get_process_for_tag(tag)
                params = get_params_for_tag(tag)
                for node_id in nodes:
                    self._processes[node_id] = {
                        "process_class": process_class,
                        "component_type": tag,
                        "component_id": component_id,
                        "attributes": components[component_id].get("attributes", {}),
                        "custom_params": params,
                    }
            self._node_list = list(self._processes)
            self._node_to_idx = {n: i for i, n in enumerate(self._node_list)}
            self.mapping_record = {
                "mode": "legacy",
                "backend": self.backend,
                "neuron": {
                    "process": getattr(process_class, "__name__", str(process_class)),
                    "params": _jsonable(params),
                },
            }
            return

        if self.config.timestep is None or float(self.config.timestep) <= 0:
            raise CompileError(
                "Derived mappings need the simulation step: set Configuration.timestep "
                "(LEMS <Simulation step=...>), or register static mappings "
                "(neuroml2loihi.mappings.use_paper_v1_mappings())"
            )
        if self.config.simulation_time is None:
            raise CompileError("Derived mappings need Configuration.simulation_time")

        # Derived mode: freeze node order first so per-cell arrays line up.
        for node_id, node_data in self.graph.nodes(data=True):
            self._processes[node_id] = {"component_id": node_data["component"]}
        self._node_list = list(self._processes)
        self._node_to_idx = {n: i for i, n in enumerate(self._node_list)}

        specs: dict[str, ProcessSpec] = {}
        for component_id, nodes in node_components.items():
            component = self._component(component_id)
            fn = get_mapping_function(component.tag)
            spec = fn(component, self._context(node_ids=tuple(nodes)))
            if not isinstance(spec, ProcessSpec):
                raise MappingError(
                    f"is used by population nodes but its mapping returned "
                    f"{type(spec).__name__}, not ProcessSpec",
                    component,
                )
            specs[component_id] = spec

        self._neuron_spec, self._neuron_physical = self._merge_cell_specs(specs, node_components)
        process_class = resolve_process(self._neuron_spec.process)
        for node_id in self._node_list:
            component_id = self._processes[node_id]["component_id"]
            self._processes[node_id] = {
                "process_class": process_class,
                "component_type": components[component_id]["type"],
                "component_id": component_id,
                "attributes": components[component_id].get("attributes", {}),
                "custom_params": {},  # filled after fixed-point conversion
            }

    def _merge_cell_specs(
        self, specs: dict[str, ProcessSpec], node_components: dict[str, list[str]]
    ) -> tuple[ProcessSpec, dict[str, Any]]:
        """Combine per-component cell specs into one vectorised neuron process."""
        first_id = next(iter(specs))
        first = specs[first_id]
        process = resolve_process(first.process)
        n = len(self._node_list)
        physical: dict[str, Any] = {}

        for component_id, spec in specs.items():
            if resolve_process(spec.process) is not process:
                raise MappingError(
                    f"maps to {spec.process!r} but component '{first_id}' maps to "
                    f"{first.process!r}; all cells must share one Lava process",
                    self._component(component_id),
                )
            if spec.params != first.params:
                raise MappingError(
                    f"static params {spec.params} differ from '{first_id}' {first.params}",
                    self._component(component_id),
                )

        keys = set().union(*(s.physical for s in specs.values()))
        for key in keys:
            values = np.zeros(n, dtype=float)
            for component_id, spec in specs.items():
                if key not in spec.physical:
                    raise MappingError(
                        f"does not define '{key}' but '{first_id}' does",
                        self._component(component_id),
                    )
                idx = [self._node_to_idx[node] for node in node_components[component_id]]
                values[idx] = np.broadcast_to(
                    np.asarray(spec.physical[key], dtype=float), (len(idx),)
                )
            if np.allclose(values, values[0], rtol=_PARAM_RTOL, atol=0.0):
                physical[key] = float(values[0])
            elif key in ("v", "bias"):
                physical[key] = values
            else:
                raise MappingError(
                    f"neuron parameter '{key}' differs across cells "
                    f"({values.min():.6g}..{values.max():.6g}) but is a single value "
                    f"on {getattr(process, '__name__', process)}"
                )
        derivation: dict[str, str] = {}
        for spec in specs.values():
            derivation.update(spec.derivation)
        merged = ProcessSpec(
            process=process, physical={}, params=dict(first.params), derivation=derivation
        )
        return merged, physical

    def _post_cell(self, node_id: str) -> Component:
        return self._component(self.graph.nodes[node_id]["component"])

    def _synapse_spec(self, synapse_id: str, post_node: str) -> SynapseSpec:
        """Map a synapse component (cached; the first post-synaptic cell is used)."""
        if synapse_id in self._synapse_specs:
            return self._synapse_specs[synapse_id]
        components = self.graph.graph["components"]
        if synapse_id not in components:
            raise CompileError(f"Synapse '{synapse_id}' not found in components")
        component = self._component(synapse_id)
        fn = get_mapping_function(component.tag)
        if fn is None:
            if get_entry(component.tag) is None:
                raise CompileError(
                    f"Synapse type '{component.tag}' has no mapping to Loihi process"
                )
            raise MappingError(
                "has a static mapping, which cannot be combined with derived cells: "
                "register a mapping function that returns a SynapseSpec (weight_scale)",
                component,
            )
        spec = fn(component, self._context(cell=self._post_cell(post_node)))
        if not isinstance(spec, SynapseSpec):
            raise MappingError(
                f"is used by a projection but its mapping returned {type(spec).__name__}, "
                "not SynapseSpec",
                component,
            )
        self._synapse_specs[synapse_id] = spec
        return spec

    def _impose_neuron_params(self, spec: SynapseSpec, synapse_id: str) -> None:
        for key, value in spec.neuron_params.items():
            if key in ("v", "bias"):
                raise MappingError(f"synapse may not set neuron parameter '{key}'")
            current = self._neuron_physical.get(key)
            if current is None:
                self._neuron_physical[key] = float(value)
                self._neuron_physical.setdefault("_set_by", {})[key] = synapse_id
            elif not np.isclose(current, float(value), rtol=_PARAM_RTOL, atol=0.0):
                other = self._neuron_physical.get("_set_by", {}).get(key, "a cell mapping")
                raise MappingError(
                    f"imposes {key}={float(value):.9g} on its post-synaptic cells, but "
                    f"'{other}' imposes {current:.9g}; one current state per neuron "
                    "cannot represent both",
                    self._component(synapse_id),
                )

    def release_build_data(self) -> None:
        """Drop host-side matrices only needed to build the Lava processes.

        Called before a hardware ``run()``: the recurrent weight/delay matrices
        (CSR, ~16 B per connection) have been copied into the synapse
        processes, and Lava forks its workers from this process.
        """
        self._adjacency_matrix = None
        self._recurrent_delays = None

    def _build_adjacency_matrix(self) -> None:
        """Build the recurrent weight (and delay) matrices.

        Raises:
            CompileError: If edges reference invalid nodes or have unmapped
                synapse types.
        """
        num_nodes = len(self._processes)
        if num_nodes == 0:
            logger.info("No nodes to connect, skipping adjacency matrix")
            return
        if self.mode == "legacy":
            self._build_adjacency_matrix_legacy()
            return

        conns = gather_connections(self.graph, self._node_to_idx)
        components = self.graph.graph["components"]
        dt = self._dt
        specs: dict[str, SynapseSpec] = {}
        process_class = None
        uses_delays = False
        n_syn = len(conns.synapses)
        scale = np.zeros(n_syn)
        fallback = np.zeros(n_syn)
        delay_offset = np.zeros(n_syn, dtype=np.int64)
        delayed = np.zeros(n_syn, dtype=bool)
        # Synapse components in order of first use; each is mapped once (the
        # spec is cached by _synapse_spec and imposes the same parameters
        # every time).
        pairs = zip(conns.synapses, conns.first_target, strict=True)
        for code, (synapse, first_target) in enumerate(pairs):
            spec = self._synapse_spec(synapse, first_target)
            self._impose_neuron_params(spec, synapse)
            cls = resolve_process(spec.process)
            if process_class is None:
                process_class = cls
            elif cls is not process_class:
                raise MappingError(
                    f"maps to {getattr(cls, '__name__', cls)} but another projection maps "
                    f"to {getattr(process_class, '__name__', process_class)}; one "
                    "recurrent synapse process per network is supported",
                    self._component(synapse),
                )
            specs[synapse] = spec
            scale[code] = spec.weight_scale
            fallback[code] = synapse_weight(components[synapse], None)
            delay_offset[code] = spec.recurrent_delay_offset
            delayed[code] = spec.use_connection_delays
            uses_delays |= bool(spec.use_connection_delays)

        syn = conns.syn
        # Per-connection weight (connectionWD) wins over the synapse-level one.
        # In place where possible: these are 15.6M-entry arrays at Brunel N12500.
        w_volts = conns.weights_or(fallback)
        w_volts *= scale[syn]
        delay_steps = None
        if uses_delays:
            steps = np.nan_to_num(conns.delay, nan=0.0)
            steps /= dt
            np.rint(steps, out=steps)
            np.maximum(steps, 0, out=steps)
            delay_steps = steps.astype(np.int64)
            del steps
            delay_steps += delay_offset[syn]
            delay_steps[~delayed[syn]] = -1

        try:
            weights, delays = merge_parallel(conns.pre, conns.post, w_volts, delay_steps, num_nodes)
        except DelayConflictError as e:
            source, target = self._node_list[e.pre], self._node_list[e.post]
            only = next(iter(specs)) if len(specs) == 1 else None
            raise MappingError(
                f"parallel connections {source} -> {target} have different delays "
                f"({e.delays[0]} and {e.delays[1]} steps; {e.pairs} pair(s) affected)",
                self._component(only) if only else None,
            ) from e
        self._adjacency_matrix = weights
        self._recurrent_delays = delays
        self._synapse_process_class = process_class
        logger.info(
            f"Created weight matrix: {weights.shape}, {len(conns)} connections -> "
            f"{weights.nnz} connected pairs"
        )

    def _build_adjacency_matrix_legacy(self) -> None:
        """v1 adjacency: raw NML weights, last parallel connection wins."""
        components = self.graph.graph["components"]
        num_nodes = len(self._node_list)
        conns = gather_connections(self.graph, self._node_to_idx)
        known = np.zeros(len(conns.synapses), dtype=bool)
        fallback = np.zeros(len(conns.synapses))
        for code, synapse in enumerate(conns.synapses):
            if synapse not in components:
                continue
            synapse_def = components[synapse]
            synapse_type = synapse_def.get("type")
            try:
                synapse_process = get_process_for_tag(synapse_type)
            except KeyError as e:
                raise CompileError(
                    f"Synapse type '{synapse_type}' has no mapping to Loihi process"
                ) from e
            if self._synapse_process_class is None:
                self._synapse_process_class = synapse_process
            elif self._synapse_process_class is not synapse_process:
                logger.warning(
                    "Multiple synapse process classes encountered; using '%s'",
                    getattr(self._synapse_process_class, "__name__", "?"),
                )
            known[code] = True
            fallback[code] = synapse_weight(synapse_def, None)

        keep = known[conns.syn]
        self._adjacency_matrix = last_wins_dense(
            conns.pre[keep], conns.post[keep], conns.weights_or(fallback)[keep], num_nodes
        )

        logger.info(
            f"Created adjacency matrix: {self._adjacency_matrix.shape}, "
            f"{np.count_nonzero(self._adjacency_matrix)} connections"
        )

    @staticmethod
    def _extract_weight_from_synapse(
        synapse_def: dict[str, Any],
        edge_data: dict[str, Any] | None = None,
    ) -> float:
        """Weight of one connection (see :func:`~.connectivity.synapse_weight`)."""
        return synapse_weight(synapse_def, edge_data)

    @staticmethod
    def _parse_weight_value(value: Any) -> float | None:
        """Parse a weight value (see :func:`~.connectivity.parse_weight_value`)."""
        return parse_weight_value(value)

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    def _create_input_process(self) -> None:
        """Map external inputs (``graph.graph["inputs"]``) to spike rows / bias.

        One row per input entry that produces spikes, in ``inputs`` order;
        the Lava input Sparse process is built from these in
        :meth:`_create_lava_processes`.
        """
        spike_files = self.config.parameters.get("input_spike_files")
        if spike_files:
            if self.mode == "legacy":
                raise CompileError(
                    "input_spike_files needs derived mappings (input weights from the "
                    "projection); it cannot be combined with static mappings"
                )
            from neuroml2loihi.inputs import attach_spike_files

            self.input_files = attach_spike_files(self.graph, dict(spike_files))

        inputs = list(self.graph.graph.get("inputs") or [])
        if not inputs or not self._node_list:
            logger.info("No inputs in graph, no input process created")
            return
        if self.mode == "legacy":
            self._create_input_process_legacy(inputs)
            return

        # Synapses of spike-source inputs impose neuron parameters (du) too;
        # resolve them all before any input handler reads ctx.neuron.
        for inp in inputs:
            if inp.get("synapse") and inp.get("target") in self._node_to_idx:
                spec = self._synapse_spec(inp["synapse"], inp["target"])
                self._impose_neuron_params(spec, inp["synapse"])
        self._finalize_neuron_defaults()
        n = len(self._node_list)
        bias = np.zeros(n, dtype=float)
        has_bias = False
        records: dict[str, Any] = {}

        for index, inp in enumerate(inputs):
            target = inp.get("target")
            if target not in self._node_to_idx:
                logger.warning("Input %r targets unknown node %r; skipped", inp.get("id"), target)
                continue
            component_id = inp.get("component")
            components = self.graph.graph["components"]
            if component_id not in components:
                raise CompileError(f"Input component '{component_id}' not found")
            component = self._component(component_id)

            synapse_spec = None
            if inp.get("synapse"):
                synapse_spec = self._synapse_spec(inp["synapse"], target)
            lag = 0
            if "delay" in inp:
                lag = max(1, int(round(float(inp["delay"]) / self._dt)))
            if synapse_spec is not None:
                lag += synapse_spec.input_lag_steps
            entry = dict(inp, _index=index, _lag_steps=lag)

            ctx = self._context(cell=self._post_cell(target), neuron=dict(self._neuron_physical))
            if inp.get("spike_times") is not None:
                steps, stats = quantize_steps(
                    inp["spike_times"], self._dt, lag, int(self.config.num_steps)
                )
                drive = InputDrive(steps=steps, stats={**stats, "mode": "replay"})
                for record in self.input_files:
                    if record["path"] == inp.get("spike_file"):
                        for key in ("collisions", "off_grid", "dropped"):
                            record[key] = record.get(key, 0) + stats[key]
                        record["lag_steps"] = lag
            else:
                fn = get_mapping_function(component.tag)
                if fn is None:
                    raise CompileError(
                        f"Input component type '{component.tag}' has no mapping function"
                    )
                spec = fn(component, ctx)
                if not isinstance(spec, InputSpec):
                    raise MappingError(
                        f"is used as an input but its mapping returned {type(spec).__name__}, "
                        "not InputSpec",
                        component,
                    )
                drive = spec.handler(entry, component, ctx)

            if drive.bias is not None:
                bias[self._node_to_idx[target]] += float(drive.bias)
                has_bias = True
            if drive.steps is not None:
                weight = drive.weight
                if weight is None:
                    if synapse_spec is None:
                        raise MappingError(
                            "produces spikes without a weight and the input has no synapse",
                            component,
                        )
                    weight = float(inp.get("weight", 1.0)) * synapse_spec.weight_scale
                self.input_rows.append(np.asarray(drive.steps, dtype=np.int32))
                self.input_entries.append(inp)
                self._input_weights_volts.append(float(weight))
            rec = records.setdefault(component_id, {"tag": component.tag, "inputs": 0})
            rec["inputs"] += 1
            for key, value in drive.stats.items():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    rec[key] = rec.get(key, 0) + value
                else:
                    rec[key] = value

        if has_bias:
            self._input_bias = bias
        self.mapping_record.setdefault("inputs", {}).update(records)
        collisions = sum(r.get("collisions", 0) for r in records.values())
        if collisions:
            logger.warning(
                "%d input spike(s) collided on the same step of the same source and "
                "were merged (the RingBuffer carries one spike per step)",
                collisions,
            )
        off_grid = sum(r.get("off_grid", 0) for r in records.values())
        if off_grid:
            logger.warning(
                "%d input spike time(s) were not on the %g s grid and were rounded "
                "to the nearest step",
                off_grid,
                self._dt,
            )
        if self.input_rows:
            self.input_process = {
                "process_class": "Sparse",
                "target_neurons": [e["target"] for e in self.input_entries],
                "description": "External inputs (derived mapping)",
            }

    def _create_input_process_legacy(self, inputs: list[dict[str, Any]]) -> None:
        """v1 inputs: pulseGenerator -> one spike per step, weight 1.0."""
        components = self.graph.graph.get("components", {})
        try:
            num_steps: int | None = int(self.config.num_steps)
            dt = self._dt
        except (TypeError, ValueError):
            # Structure-only assembly (no simulation length): keep the input
            # columns, without spike rows.
            num_steps = None
            dt = 0.0
        for inp in inputs:
            target = inp.get("target")
            if not target or not inp.get("component"):
                logger.warning(f"Input missing target or component: {inp}")
                continue
            if target not in self._node_to_idx:
                logger.warning("Input %r targets unknown node %r; skipped", inp.get("id"), target)
                continue
            component_def = components.get(inp.get("component"), {})
            if component_def.get("type") != "pulseGenerator":
                logger.warning(
                    "Unsupported input component type '%s' for %s (legacy mode)",
                    component_def.get("type"),
                    target,
                )
                continue
            attrs = component_def.get("attributes", {})
            delay = _parse_time(attrs.get("delay", "0ms"))
            duration = _parse_time(attrs.get("duration", "0ms"))
            override = self.config.parameters.get("input_duration_seconds")
            if override is not None:
                duration = float(override)
            if num_steps is None:
                self.input_rows.append(np.zeros(0, dtype=np.int32))
            else:
                delay_steps = int(delay / dt)
                duration_steps = int(duration / dt)
                self.input_rows.append(
                    np.arange(
                        delay_steps, min(delay_steps + duration_steps, num_steps), dtype=np.int32
                    )
                )
            self.input_entries.append(inp)
        if self.input_entries:
            self.input_process = {
                "process_class": "Dense",
                "target_neurons": [e["target"] for e in self.input_entries],
                "description": "Input process from NeuroML inputList",
            }

    def _finalize_neuron_defaults(self) -> None:
        """Neurons without a current-filter time constant get delta currents."""
        if self.mode == "derived" and "du" not in self._neuron_physical:
            self._neuron_physical["du"] = 1.0

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_scale_factor(param_name: str, value: float, allow_zero: bool = False) -> float:
        """Validate a weight scale factor value.

        Raises:
            CompileError: If the value is not numeric, is negative, or is 0
                when ``allow_zero`` is False.
        """
        if not isinstance(value, int | float):
            raise CompileError(f"'{param_name}' must be numeric, got {type(value).__name__}")
        if allow_zero:
            if value < 0:
                raise CompileError(f"'{param_name}' must be >= 0, got {value}")
        elif value <= 0:
            raise CompileError(f"'{param_name}' must be > 0, got {value}")
        return float(value)

    @staticmethod
    def _validate_weight_exp(param_name: str, value: int | None) -> int | None:
        """Validate a weight exponent value (``None`` = backend default).

        Raises:
            CompileError: If the value is provided but is not an integer.
        """
        if value is None:
            return None
        if not isinstance(value, int):
            raise CompileError(
                f"'{param_name}' must be an integer or None, got {type(value).__name__}"
            )
        return value

    @staticmethod
    def _quantize_weights_to_int(weights: np.ndarray, context: str) -> np.ndarray:
        """Round and cast a weight matrix to int32 (legacy mode)."""
        rounded = np.rint(weights)
        if np.any(rounded != weights):
            logger.debug(
                "%s weights contained non-integer values; applying round-to-nearest int32",
                context,
            )
        return rounded.astype(np.int32)

    def _recurrent_delay_argument(self) -> int | sp.csr_matrix | None:
        """Delays for the recurrent synapse process, in Lava (post, pre) layout.

        By default this is a CSR matrix with the weights' sparsity pattern.
        With ``config.parameters["scalar_delays"] = True`` and a sparse delay
        process whose synapses all share one delay, it is a single ``int``
        (``DelaySparse(delays: spmatrix | int)``).

        The scalar form is opt-in and meant for the Loihi backend, where
        ``NcModelDelaySparse`` has a dedicated scalar branch. On the CPU
        simulator it is bit-identical but slower: Lava expands the ``int``
        back into a per-synapse matrix by CSR item assignment (Brunel N1215,
        400 steps: 112 s and 1.41 GB vs 14 s and 0.67 GB with the CSR).
        The choice is recorded in ``mapping_record["recurrent_delays"]``.
        """
        delays = self._recurrent_delays
        if delays is None:
            self._delay_record = {"mode": "none"}
            return None
        # Lava's delay processes require the platform int dtype exactly.
        per_synapse = delays.T.tocsr().astype(int)
        uniform = per_synapse.nnz and per_synapse.data.min() == per_synapse.data.max()
        wanted = self.config.get_flag("scalar_delays", False)
        if wanted and uniform and self._accepts_sparse(self._synapse_process_class):
            steps = int(per_synapse.data[0])
            self._delay_record = {"mode": "scalar", "steps": steps}
            return steps
        if wanted:
            logger.info(
                "scalar_delays requested but %s; using per-synapse delays",
                "delays differ" if not uniform else "the synapse process is not sparse",
            )
        self._delay_record = {
            "mode": "per_synapse",
            "max_steps": int(per_synapse.max()) if per_synapse.nnz else 0,
        }
        return per_synapse

    def _build_input_process(self, weights: sp.spmatrix, kwargs: dict[str, Any]) -> Any:
        """Input synapse process: ``Sparse``, or a zero-delay ``DelaySparse`` on Loihi.

        Every synapse process feeding a neuron core configures its dendritic
        accumulators (``dend_acc_cfg.num_delay_bits``), and lava-loihi 0.7.0
        supports one such configuration per core (``NcProcCompiler.
        _get_optimization_strategies`` reads ``da_cfg.delayBits`` as a scalar).
        A ``Sparse`` input (0 delay bits) next to a recurrent ``DelaySparse``
        (e.g. 6 bits for 61 steps) fails to compile. On hardware the input is
        therefore a ``DelaySparse`` with all-zero delays and the recurrent
        ``max_delay``: same delay bits, same timing as ``Sparse``.
        """
        from lava.proc.sparse.process import DelaySparse, Sparse

        max_delay = self._delay_record.get("max_steps", self._delay_record.get("steps", 0))
        if self.backend != "hw" or not max_delay:
            self._input_record = {"process": "Sparse"}
            return Sparse(**kwargs)
        # The NcModel keeps one delay per non-zero weight (scipy ``find``), so
        # the delay pattern must not include stored zero weights.
        weights = sp.csr_matrix(weights, copy=True)
        weights.eliminate_zeros()
        kwargs = {**kwargs, "weights": weights}
        zero_delays = sp.csr_matrix(
            (np.zeros(weights.nnz, dtype=int), weights.indices, weights.indptr),
            shape=weights.shape,
        )
        self._input_record = {
            "process": "DelaySparse",
            "delays": 0,
            "max_delay": int(max_delay),
            "reason": "match the recurrent dendritic-accumulator delay bits on Loihi 2",
        }
        return DelaySparse(delays=zero_delays, max_delay=int(max_delay), **kwargs)

    @staticmethod
    def _accepts_sparse(cls: Any) -> bool:
        """True for Lava sparse connection processes (``lava.proc.sparse``)."""
        try:
            from lava.proc.sparse.process import Sparse
        except ImportError:  # pragma: no cover - Lava without sparse procs
            return False
        return isinstance(cls, type) and issubclass(cls, Sparse)

    def _build_synapse_process(
        self,
        weights: np.ndarray | sp.spmatrix,
        weight_exp: int | None,
        context: str,
        dense_cls: type,
        delays: int | np.ndarray | sp.spmatrix | None = None,
    ) -> Any:
        """Instantiate the mapped synapse process for a weight matrix.

        Uses the synapse process class resolved from the mapping, falling back
        to ``dense_cls``, and passes ``weight_exp`` / ``delays`` when given.
        Sparse matrices are passed unchanged to sparse processes and expanded
        to arrays for any other class (``Dense``, ``DelayDense``, custom).
        """
        synapse_cls = self._synapse_process_class or dense_cls
        if not self._accepts_sparse(synapse_cls):
            if sp.issparse(weights):
                weights = weights.toarray()
            if delays is not None and sp.issparse(delays):
                delays = delays.toarray()
        kwargs: dict[str, Any] = {"weights": weights}
        if weight_exp is not None:
            kwargs["weight_exp"] = weight_exp
        if delays is not None:
            kwargs["delays"] = delays
            if isinstance(delays, int):
                kwargs["max_delay"] = delays
            elif sp.issparse(delays):
                kwargs["max_delay"] = int(delays.max()) if delays.nnz else 0
            else:
                kwargs["max_delay"] = int(np.max(delays)) if delays.size else 0
        return synapse_cls(**kwargs)

    # ------------------------------------------------------------------
    # Lava processes
    # ------------------------------------------------------------------

    def _create_lava_processes(self) -> None:
        """Create and connect the Lava process instances.

        A single vectorised neuron process, one recurrent synapse process
        (``neuron.s_out -> synapse -> neuron.a_in``) and one input Sparse
        process for external inputs.

        Raises:
            ImportError: If Lava is not installed.
            CompileError: If network construction fails.
        """
        if len(self._processes) == 0:
            logger.info("No processes to instantiate")
            return
        if self.mode == "legacy":
            self._create_lava_processes_legacy()
            return

        from lava.proc.dense.process import Dense

        self._finalize_neuron_defaults()
        physical = {k: v for k, v in self._neuron_physical.items() if not k.startswith("_")}
        if self._input_bias is not None:
            physical["bias"] = np.asarray(physical.get("bias", 0.0), dtype=float) + self._input_bias

        # Lava connection weights are (post, pre). Both matrices stay sparse:
        # one stored entry per connected pair / per input.
        recurrent_volts = None
        adjacency = self._adjacency_matrix
        if adjacency is not None and adjacency.nnz and np.any(adjacency.data):
            recurrent_volts = (adjacency.T * self.recurrent_weight_scale_factor).tocsr()
        input_volts = None
        if self.input_rows:
            n = len(self._node_list)
            num_inputs = len(self.input_rows)
            rows = np.fromiter(
                (self._node_to_idx[e["target"]] for e in self.input_entries),
                dtype=np.int64,
                count=num_inputs,
            )
            values = np.asarray(self._input_weights_volts, dtype=np.float64)
            input_volts = sp.csr_matrix(
                (values * self.input_weight_scale_factor, (rows, np.arange(num_inputs))),
                shape=(n, num_inputs),
            )

        fp = plan_fixed_point(
            self.backend or "sim",
            physical.get("vth"),
            [w for w in (recurrent_volts, input_volts) if w is not None],
        )
        self._fixed_point = fp
        neuron_params = dict(self._neuron_spec.params) if self._neuron_spec else {}
        neuron_params.update(fp.neuron_params(physical, self._dt))
        for node_id in self._node_list:
            self._processes[node_id]["custom_params"] = neuron_params

        neuron_cls = resolve_process(self._neuron_spec.process)
        num_neurons = len(self._node_list)
        self.neuron_process = neuron_cls(shape=(num_neurons,), **neuron_params)
        logger.info(
            "Neuron process: %s du=%s dv=%s vth=%s (v_scale=%.6g units/V, %s)",
            neuron_cls.__name__,
            neuron_params.get("du"),
            neuron_params.get("dv"),
            neuron_params.get("vth"),
            fp.v_scale,
            self.backend,
        )

        if recurrent_volts is not None:
            weights_int, weight_exp = fp.weights(
                recurrent_volts, "recurrent", self.recurrent_weight_exp
            )
            delays = self._recurrent_delay_argument()
            self.recurrent_dense = self._build_synapse_process(
                weights_int, weight_exp, "recurrent", Dense, delays=delays
            )
            rec = self.recurrent_dense
            if not (hasattr(rec, "s_in") and hasattr(rec, "a_out")):
                raise CompileError(
                    f"Mapped synapse process '{type(self.recurrent_dense).__name__}' is "
                    "incompatible: requires 's_in' and 'a_out' ports."
                )
            self.neuron_process.s_out.connect(self.recurrent_dense.s_in)
            self.recurrent_dense.a_out.connect(self.neuron_process.a_in)
        else:
            logger.info("No non-zero recurrent weights, skipping recurrent synapse process")

        if input_volts is not None:
            in_int, in_exp = fp.weights(input_volts, "input", self.input_weight_exp)
            kwargs: dict[str, Any] = {"weights": in_int}
            if in_exp is not None:
                kwargs["weight_exp"] = in_exp
            # External inputs never need synaptic delays: theirs are already
            # folded into the spike rows (see _create_input_process). Each
            # input drives one neuron, so a Dense would store
            # num_neurons x num_inputs synapses.
            self.input_process = self._build_input_process(in_int, kwargs)
            self.input_process.a_out.connect(self.neuron_process.a_in)

        self.quantization = fp.report.to_dict()
        self.mapping_record.update(
            {
                "mode": "derived",
                "backend": self.backend,
                "dt_s": self._dt,
                "v_scale_units_per_volt": fp.v_scale,
                "neuron": {
                    "process": neuron_cls.__name__,
                    "components": sorted(
                        {p["component_id"] for p in self._processes.values()}
                    ),
                    "physical": _jsonable(physical),
                    "params": _jsonable(neuron_params),
                    "derivation": dict(self._neuron_spec.derivation),
                },
                "synapses": {
                    syn_id: {
                        "process": getattr(
                            resolve_process(spec.process), "__name__", str(spec.process)
                        ),
                        "weight_scale_volts": spec.weight_scale,
                        "neuron_params": _jsonable(spec.neuron_params),
                        "use_connection_delays": spec.use_connection_delays,
                        "recurrent_delay_offset": spec.recurrent_delay_offset,
                        "input_lag_steps": spec.input_lag_steps,
                        "derivation": dict(spec.derivation),
                    }
                    for syn_id, spec in self._synapse_specs.items()
                },
                "scale_factors": {
                    "recurrent": self.recurrent_weight_scale_factor,
                    "input": self.input_weight_scale_factor,
                },
                "recurrent_delays": dict(self._delay_record),
                "input_synapses": dict(self._input_record),
            }
        )

    def _create_lava_processes_legacy(self) -> None:
        """v1 process creation (static params, raw weights)."""
        from lava.proc.dense.process import Dense

        recurrent_scale = self.recurrent_weight_scale_factor
        input_scale = self.input_weight_scale_factor
        num_neurons = len(self._node_list)
        first_process_info = self._processes[self._node_list[0]]
        neuron_process_class = first_process_info["process_class"]
        neuron_params = dict(first_process_info.get("custom_params", {}))

        self.neuron_process = neuron_process_class(shape=(num_neurons,), **neuron_params)
        logger.info(
            "Neuron process params: class=%s vth=%s du=%s dv=%s",
            getattr(neuron_process_class, "__name__", neuron_process_class),
            neuron_params.get("vth"),
            neuron_params.get("du"),
            neuron_params.get("dv"),
        )

        if self._adjacency_matrix is not None and np.any(self._adjacency_matrix):
            weights_float = self._adjacency_matrix.T.astype(np.float64) * recurrent_scale
            weights_int = self._quantize_weights_to_int(weights_float, context="Recurrent")
            recurrent_process = self._build_synapse_process(
                weights_int, self.recurrent_weight_exp, "recurrent", Dense
            )
            if not (hasattr(recurrent_process, "s_in") and hasattr(recurrent_process, "a_out")):
                raise CompileError(
                    f"Mapped synapse process '{type(recurrent_process).__name__}' is "
                    "incompatible: requires 's_in' and 'a_out' ports."
                )
            self.recurrent_dense = recurrent_process
            self.neuron_process.s_out.connect(self.recurrent_dense.s_in)
            self.recurrent_dense.a_out.connect(self.neuron_process.a_in)
        else:
            logger.info("No connections in adjacency matrix, skipping recurrent Dense")

        if self.input_process and isinstance(self.input_process, dict):
            target_neurons = self.input_process.get("target_neurons", [])
            if target_neurons:
                num_inputs = len(target_neurons)
                input_weights_float = np.zeros((num_neurons, num_inputs), dtype=np.float64)
                for i, target in enumerate(target_neurons):
                    if target in self._node_to_idx:
                        input_weights_float[self._node_to_idx[target], i] = 1.0
                input_weights = self._quantize_weights_to_int(
                    input_weights_float * input_scale, context="Input"
                )
                input_dense = self._build_synapse_process(
                    input_weights, self.input_weight_exp, "input", Dense
                )
                self.input_process = input_dense
                input_dense.a_out.connect(self.neuron_process.a_in)


def _parse_time(value: Any) -> float:
    """Parse a NeuroML time (``"50ms"``, ``"1 s"``) to seconds (legacy helper)."""
    if isinstance(value, int | float):
        return float(value)
    match = re.match(r"\s*([+-]?[0-9]*\.?[0-9]+)\s*([a-zA-Z]+)?", str(value))
    if not match:
        logger.warning(f"Could not parse time '{value}', using 0.0")
        return 0.0
    unit = (match.group(2) or "s").lower()
    return float(match.group(1)) * {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}.get(unit, 1.0)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return getattr(value, "__name__", str(value))
