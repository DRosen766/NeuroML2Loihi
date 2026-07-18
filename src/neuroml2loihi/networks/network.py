"""Network class for orchestrating model assembly and execution."""

import logging
import re
from typing import Any

import networkx as nx
import numpy as np

from neuroml2loihi.exceptions import CompileError, ParseError
from neuroml2loihi.ir.config import Configuration
from neuroml2loihi.mappings import (
    _ensure_mapping_initialized,
    get_params_for_tag,
    get_process_for_tag,
)

logger = logging.getLogger(__name__)


class Network:
    """Central orchestration class for network assembly and execution.

    Converts parsed NeuroML graph and LEMS configuration into
    interconnected Loihi processes that can be executed on
    simulator or hardware backends.
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        config: Configuration,
        recurrent_weight_scale_factor: float = 1.0,
        input_weight_scale_factor: float = 1.0,
        recurrent_weight_exp: int | None = None,
        input_weight_exp: int | None = None,
    ) -> None:
        """Initialize network with parsed graph and configuration.

        Args:
            graph: Parsed NeuroML as directed graph (from NMLParser).
            config: Parsed LEMS configuration (from LEMSParser).
            recurrent_weight_scale_factor: Optional scale factor applied to
                recurrent Dense weights (weights are multiplied by this value).
                Must be a positive number. Defaults to 1.0 (no scaling).
            input_weight_scale_factor: Optional scale factor applied to input
                Dense weights (weights are multiplied by this value). Must be a
                positive number. Defaults to 1.0 (no scaling).
            recurrent_weight_exp: Optional bit-shift exponent passed as
                ``weight_exp`` to the recurrent synapse process constructor.
                Controls the weight bit-shift on Loihi hardware. When ``None``
                (default), ``weight_exp`` is not passed and Loihi uses its
                default.
            input_weight_exp: Optional bit-shift exponent passed as
                ``weight_exp`` to the input synapse process constructor.
                When ``None`` (default), ``weight_exp`` is not passed and
                Loihi uses its default.

        Raises:
            ParseError: If graph or config is malformed.
            CompileError: If assembly fails or a scale factor is invalid.
            ImportError: If Lava is not installed.
        """
        # Validate inputs
        if not isinstance(graph, nx.DiGraph):
            raise ParseError(
                f"graph must be a networkx.DiGraph, got {type(graph).__name__}"
            )
        if not isinstance(config, Configuration):
            raise ParseError(
                f"config must be a Configuration, got {type(config).__name__}"
            )

        self.graph: nx.DiGraph = graph
        self.config: Configuration = config
        self.input_process: Any | None = None
        self._processes: dict[str, Any] = {}
        self._adjacency_matrix: np.ndarray | None = None

        # Validate and store scale factors
        # ``recurrent_weight_scale_factor`` may be 0 to disable recurrent
        # propagation while keeping the synapse topology intact (used by the
        # active-scaling experiments so only the input-driven neurons spike;
        # see issue #236). ``input_weight_scale_factor`` must stay > 0 — a
        # zero input scale would leave the network with no drive at all.
        self.recurrent_weight_scale_factor: float = self._validate_scale_factor(
            "recurrent_weight_scale_factor",
            recurrent_weight_scale_factor,
            allow_zero=True,
        )
        self.input_weight_scale_factor: float = self._validate_scale_factor(
            "input_weight_scale_factor", input_weight_scale_factor
        )

        # Validate and store weight exponents (None = use Loihi default)
        self.recurrent_weight_exp: int | None = self._validate_weight_exp(
            "recurrent_weight_exp", recurrent_weight_exp
        )
        self.input_weight_exp: int | None = self._validate_weight_exp(
            "input_weight_exp", input_weight_exp
        )

        # Lava process instances (when Lava is available)
        # Vectorized neuron process (type determined by graph components)
        self.neuron_process: Any | None = None
        # Synapse process for recurrent connections (type determined from mapping)
        self.recurrent_dense: Any | None = None
        # Synapse process class resolved from mapping during adjacency matrix build
        self._synapse_process_class: Any | None = None
        self._node_list: list[str] = []  # Ordered list of node IDs
        self._node_to_idx: dict[str, int] = {}  # Node ID to index mapping

        logger.info(
            f"Initialized Network with {graph.number_of_nodes()} nodes "
            f"and {graph.number_of_edges()} edges"
        )

        # Assemble network immediately upon construction
        self._assemble()

    def _assemble(self) -> None:
        """Convert graph into interconnected Loihi processes.

        This method orchestrates the assembly process by calling helper
        methods for each step.

        Raises:
            CompileError: If assembly fails (e.g., unmapped tags, invalid graph).
            ImportError: If Lava is not installed.
        """
        logger.info("Starting network assembly")

        # Validate graph has required attributes
        if "components" not in self.graph.graph:
            raise CompileError("Graph missing 'components' attribute")

        # Initialize mapping before attempting to map nodes to processes
        _ensure_mapping_initialized()

        # Step 1: Map nodes to processes
        self._map_nodes_to_processes()

        # Step 2: Build adjacency matrix for connections
        self._build_adjacency_matrix()

        # Step 3: Create input process for external inputs
        self._create_input_process()

        # Step 4: Instantiate and connect Lava processes
        self._create_lava_processes()

        logger.info(
            f"Assembly complete: {len(self._processes)} processes, "
            f"input_process={'created' if self.input_process else 'none'}"
        )

    def _map_nodes_to_processes(self) -> None:
        """Map each node in the graph to its corresponding Loihi process.

        Raises:
            CompileError: If a node references an unknown component or has
                         an unmapped component type.
        """
        components = self.graph.graph["components"]

        for node_id, node_data in self.graph.nodes(data=True):
            component_id = node_data.get("component")
            if not component_id:
                raise CompileError(f"Node '{node_id}' missing 'component' attribute")

            # Get component definition
            if component_id not in components:
                raise CompileError(
                    f"Node '{node_id}' references unknown component '{component_id}'"
                )

            component_def = components[component_id]
            component_type = component_def.get("type")

            if not component_type:
                raise CompileError(
                    f"Component '{component_id}' missing 'type' attribute"
                )

            # Map NeuroML tag to Loihi process
            try:
                process_class = get_process_for_tag(component_type)
                custom_params = get_params_for_tag(component_type)
                logger.debug(
                    f"Mapped node '{node_id}' (type={component_type}) "
                    f"to process '{process_class}'"
                    + (f" with params {custom_params}" if custom_params else "")
                )
                # Store process class (placeholder for actual instantiation)
                self._processes[node_id] = {
                    "process_class": process_class,
                    "component_type": component_type,
                    "component_id": component_id,
                    "attributes": component_def.get("attributes", {}),
                    "custom_params": custom_params,
                }
            except KeyError as e:
                raise CompileError(
                    f"NeuroML tag '{component_type}' has no mapping to Loihi process. "
                    f"Node '{node_id}' cannot be assembled."
                ) from e

    def _build_adjacency_matrix(self) -> None:
        """Build adjacency matrix for network connections.

        Creates an adjacency matrix representing connections between neurons
        with actual synaptic weights extracted from synapse properties.
        Also establishes the node ordering for vectorized processing.

        Raises:
            CompileError: If edges reference invalid nodes or have unmapped
                         synapse types.
        """
        components = self.graph.graph["components"]
        num_nodes = len(self._processes)

        if num_nodes == 0:
            logger.info("No nodes to connect, skipping adjacency matrix")
            return

        # Create ordered list of node IDs (freeze ordering for consistency)
        self._node_list = list(self._processes.keys())
        self._node_to_idx = {
            node_id: idx for idx, node_id in enumerate(self._node_list)
        }

        # Initialize adjacency matrix with zeros
        self._adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)

        # Populate adjacency matrix with actual weights
        for source, target, edge_data in self.graph.edges(data=True):
            if source not in self._processes:
                raise CompileError(f"Edge source '{source}' not found in processes")
            if target not in self._processes:
                raise CompileError(f"Edge target '{target}' not found in processes")

            # Map synapse type to process
            synapse = edge_data.get("synapse")
            if synapse and synapse in components:
                synapse_def = components[synapse]
                synapse_type = synapse_def.get("type")
                try:
                    synapse_process = get_process_for_tag(synapse_type)
                    logger.debug(
                        f"Mapped synapse '{synapse}' (type={synapse_type}) "
                        f"to process '{synapse_process}'"
                    )

                    # Track synapse process class for use in _create_lava_processes.
                    # If multiple edges reference different synapse types, the first
                    # resolved class is used and a warning is logged. This matches the
                    # current vectorized architecture where a single synapse process
                    # handles all recurrent connections.
                    if self._synapse_process_class is None:
                        self._synapse_process_class = synapse_process
                    elif self._synapse_process_class is not synapse_process:
                        logger.warning(
                            f"Multiple synapse process classes encountered; "
                            f"using '{self._synapse_process_class.__name__}'"
                        )

                    # Extract weight: per-connection weight (connectionWD) takes
                    # priority over synapse component-level weight
                    weight = self._extract_weight_from_synapse(synapse_def, edge_data)

                    src_idx = self._node_to_idx[source]
                    tgt_idx = self._node_to_idx[target]
                    self._adjacency_matrix[src_idx, tgt_idx] = weight

                    logger.debug(f"Connection: {source} -> {target}, weight={weight}")

                except KeyError as e:
                    raise CompileError(
                        f"Synapse type '{synapse_type}' has no mapping to Loihi process"
                    ) from e

        logger.info(
            f"Created adjacency matrix: {self._adjacency_matrix.shape}, "
            f"{np.count_nonzero(self._adjacency_matrix)} connections"
        )

    def _extract_weight_from_synapse(
        self,
        synapse_def: dict[str, Any],
        edge_data: dict[str, Any] | None = None,
    ) -> float:
        """Extract synaptic weight from edge data or synapse definition.

        Per-connection weight (from ``connectionWD`` elements stored in
        ``edge_data["weight"]``) takes priority over the synapse component-level
        weight attribute.

        Args:
            synapse_def: Synapse component definition containing attributes.
            edge_data: Optional edge attributes (may contain a per-connection
                       ``weight`` key from ``connectionWD`` elements).

        Returns:
            Synaptic weight value (default 1.0 if not found).
        """
        # Per-connection weight from connectionWD takes priority
        if edge_data is not None and "weight" in edge_data:
            value = edge_data["weight"]
            logger.debug(f"Found per-connection weight '{value}' in edge data")
            parsed = self._parse_weight_value(value)
            if parsed is not None:
                return parsed
            logger.warning(
                f"Could not parse per-connection weight '{value}', "
                "falling back to synapse-level weight"
            )

        attributes = synapse_def.get("attributes", {})

        # Try to get weight attribute
        if "weight" in attributes:
            value = attributes["weight"]
            logger.debug(f"Found weight attribute '{value}' in synapse definition")
            parsed = self._parse_weight_value(value)
            if parsed is not None:
                return parsed

        # Default weight if not found
        logger.debug("No weight found in synapse attributes, using default 1.0")
        return 1.0

    def _parse_weight_value(self, value: Any) -> float | None:
        """Parse a weight value from a string or numeric type.

        Args:
            value: Weight value, either numeric or a string such as ``"0.5"``
                   or ``"0.5nS"``.

        Returns:
            Parsed float, or ``None`` if parsing failed.
        """
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                match = re.match(r"([+-]?[0-9]*\.?[0-9]+)", value)
                if match:
                    return float(match.group(1))
            except (ValueError, AttributeError):
                pass
        return None

    def _create_input_process(self) -> None:
        """Create input process for external stimulation.

        Identifies input neurons from the graph's inputList and stores
        metadata for creating a Dense process to connect external inputs
        (RingBuffers/Spikers) to the network.

        Note:
            Input neurons are identified from the NeuroML inputList in the
            graph, not from the Configuration object. The actual Dense process
            instantiation happens in _create_lava_processes() when Lava is available.
        """
        # Get input neurons from graph's inputList
        if "inputs" in self.graph.graph:
            inputs = self.graph.graph["inputs"]
            if inputs:
                input_targets = [inp["target"] for inp in inputs]
                logger.info(
                    f"Creating input process for {len(input_targets)} "
                    f"neurons from inputList"
                )
                # Store metadata for actual Dense process instantiation
                self.input_process = {
                    "process_class": "Dense",
                    "target_neurons": input_targets,
                    "description": "Input process from NeuroML inputList",
                }
            else:
                logger.info("No inputs found in graph inputList")
        else:
            logger.info("No inputList in graph, no input process created")

    @staticmethod
    def _validate_scale_factor(
        param_name: str, value: float, allow_zero: bool = False
    ) -> float:
        """Validate a weight scale factor value.

        Args:
            param_name: Parameter name (used in error messages).
            value: Scale factor value to validate.
            allow_zero: When True, a value of exactly 0 is accepted (used to
                disable recurrent propagation while preserving the synapse
                topology). Negative values are still rejected.

        Returns:
            Scale factor as a float.

        Raises:
            CompileError: If the value is not numeric, is negative, or is 0
                when ``allow_zero`` is False.
        """
        if not isinstance(value, (int, float)):
            raise CompileError(
                f"'{param_name}' must be numeric, "
                f"got {type(value).__name__}"
            )
        if allow_zero:
            if value < 0:
                raise CompileError(
                    f"'{param_name}' must be >= 0, got {value}"
                )
        elif value <= 0:
            raise CompileError(
                f"'{param_name}' must be > 0, got {value}"
            )
        return float(value)

    @staticmethod
    def _validate_weight_exp(param_name: str, value: int | None) -> int | None:
        """Validate a weight exponent value.

        Args:
            param_name: Parameter name (used in error messages).
            value: Weight exponent value to validate, or ``None`` to use
                   Loihi's default.

        Returns:
            The exponent as an ``int``, or ``None`` if not set.

        Raises:
            CompileError: If the value is provided but is not an integer.
        """
        if value is None:
            return None
        if not isinstance(value, int):
            raise CompileError(
                f"'{param_name}' must be an integer or None, "
                f"got {type(value).__name__}"
            )
        return value

    @staticmethod
    def _quantize_weights_to_int(weights: np.ndarray, context: str) -> np.ndarray:
        """Round and cast weight matrix to int32 for Loihi-compatible routing.

        Args:
            weights: Weight matrix to quantize.
            context: Short context label used for debug logging.

        Returns:
            Quantized weight matrix with dtype int32.
        """
        rounded = np.rint(weights)
        if np.any(rounded != weights):
            logger.debug(
                "%s weights contained non-integer values; applying round-to-nearest int32",
                context,
            )
        return rounded.astype(np.int32)

    def _build_synapse_process(
        self,
        weights: np.ndarray,
        weight_exp: int | None,
        context: str,
        dense_cls: type,
    ) -> Any:
        """Instantiate the mapped synapse process for a weight matrix.

        Selects the synapse process class resolved from the mapping, falling back
        to ``dense_cls`` when the graph has no typed synapse components, and passes
        through the Loihi ``weight_exp`` when one is configured.

        Args:
            weights: Quantized int weight matrix for the Dense-like process.
            weight_exp: Optional Loihi ``weight_exp`` to pass through, or ``None``.
            context: Short label ("recurrent"/"input") used in log messages.
            dense_cls: Dense process class to fall back to.

        Returns:
            The instantiated synapse process.
        """
        if self._synapse_process_class is not None:
            synapse_cls = self._synapse_process_class
        else:
            synapse_cls = dense_cls
            logger.debug(
                "No synapse process class resolved from mapping; "
                "falling back to Dense for %s connections",
                context,
            )
        kwargs: dict[str, Any] = {"weights": weights}
        if weight_exp is not None:
            kwargs["weight_exp"] = weight_exp
            logger.debug(
                "Passing %s weight_exp=%s to %s",
                context,
                weight_exp,
                synapse_cls.__name__,
            )
        return synapse_cls(**kwargs)

    def _create_lava_processes(self) -> None:
        """Create and connect actual Lava process instances.

        Creates a vectorized recurrent network structure:
        - Single vectorized neuron process for all neurons
        - Dense process for recurrent connections
        - Dense process for external inputs (if present)

        The network structure is recurrent: neuron output → Dense → neuron input

        Raises:
            ImportError: If Lava is not installed.
            CompileError: If network construction fails.
        """
        if len(self._processes) == 0:
            logger.info("No processes to instantiate")
            return

        # Read validated weight scale factors stored on instance
        recurrent_scale = self.recurrent_weight_scale_factor
        input_scale = self.input_weight_scale_factor

        # Import Dense process from Lava
        from lava.proc.dense.process import Dense

        num_neurons = len(self._node_list)
        logger.info(f"Creating vectorized Lava network with {num_neurons} neurons")

        # Determine neuron process type from the first neuron in the graph
        # Since we assume all neurons are of the same type, we can pick any one
        first_node_id = self._node_list[0]
        first_process_info = self._processes[first_node_id]
        neuron_process_class = first_process_info["process_class"]
        neuron_custom_params = first_process_info.get("custom_params", {})

        # Create single vectorized neuron process for all neurons
        neuron_params = dict(neuron_custom_params)

        self.neuron_process = neuron_process_class(
            shape=(num_neurons,), **neuron_params
        )
        logger.info(
            "Neuron process params: class=%s vth=%s du=%s dv=%s",
            neuron_process_class.__name__,
            neuron_params.get("vth"),
            neuron_params.get("du"),
            neuron_params.get("dv"),
        )
        logger.debug(
            f"Created {neuron_process_class.__name__} process with shape "
            f"({num_neurons},)"
            + (f" and params {neuron_params}" if neuron_params else "")
        )

        # Create Dense process for recurrent connections if we have a weight matrix
        if self._adjacency_matrix is not None and np.any(self._adjacency_matrix):
            # Transpose weight matrix for Lava (rows=post-synaptic, cols=pre-synaptic)
            # Apply recurrent scale factor (multiply by factor; default 1.0 = no scaling)
            weights_float = self._adjacency_matrix.T.astype(np.float64) * recurrent_scale
            weights_int = self._quantize_weights_to_int(weights_float, context="Recurrent")
            if recurrent_scale != 1.0:
                logger.debug(f"Applied recurrent_weight_scale_factor={recurrent_scale}")

            recurrent_process = self._build_synapse_process(
                weights_int, self.recurrent_weight_exp, "recurrent", Dense
            )
            synapse_cls = type(recurrent_process)

            # Validate that the synapse process has the required ports
            if not (hasattr(recurrent_process, "s_in") and hasattr(recurrent_process, "a_out")):
                raise CompileError(
                    f"Mapped synapse process '{synapse_cls.__name__}' is incompatible: "
                    f"requires 's_in' and 'a_out' ports."
                )

            self.recurrent_dense = recurrent_process
            logger.debug(
                f"Created recurrent {synapse_cls.__name__} process with weights shape "
                f"{weights_int.shape}"
            )

            # Connect neuron output to synapse input (recurrent loop)
            self.neuron_process.s_out.connect(self.recurrent_dense.s_in)
            logger.debug(f"Connected neuron.s_out -> {synapse_cls.__name__}.s_in")

            # Connect synapse output back to neuron input (completing recurrent loop)
            self.recurrent_dense.a_out.connect(self.neuron_process.a_in)
            logger.debug(f"Connected {synapse_cls.__name__}.a_out -> neuron.a_in (recurrent loop)")
        else:
            logger.info("No connections in adjacency matrix, skipping recurrent Dense")

        # Create input Dense process if we have external inputs
        if self.input_process and isinstance(self.input_process, dict):
            target_neurons = self.input_process.get("target_neurons", [])
            if target_neurons:
                # Create identity-like weight matrix for input connections
                # Maps external inputs to specific target neurons
                num_inputs = len(target_neurons)
                input_weights_float = np.zeros((num_neurons, num_inputs), dtype=np.float64)
                logger.debug(
                    f"{input_weights_float.shape} input weight matrix for external inputs"
                )
                for i, target in enumerate(target_neurons):
                    if target in self._node_to_idx:
                        target_idx = self._node_to_idx[target]
                        input_weights_float[target_idx, i] = 1.0

                # Apply input scale factor (multiply by factor; default 1.0 = no scaling)
                # then quantize to int32 for Loihi hardware compatibility.
                input_weights = self._quantize_weights_to_int(
                    input_weights_float * input_scale,
                    context="Input",
                )
                if input_scale != 1.0:
                    logger.debug(f"Applied input_weight_scale_factor={input_scale}")

                # Replace dict with actual synapse process
                input_dense = self._build_synapse_process(
                    input_weights, self.input_weight_exp, "input", Dense
                )
                input_synapse_cls = type(input_dense)
                self.input_process = input_dense
                logger.debug(
                    f"Created input {input_synapse_cls.__name__} process with weights shape "
                    f"{input_weights.shape}"
                )

                # Connect input Dense to neuron process
                input_dense.a_out.connect(self.neuron_process.a_in)
                logger.debug("Connected input_Dense.a_out -> neuron.a_in")

        # Determine input_process type for logging
        input_type = "metadata"
        if not isinstance(self.input_process, dict):
            input_type = "Dense"

        logger.info(
            f"Lava process instantiation complete: "
            f"neuron_process={self.neuron_process is not None}, "
            f"recurrent_Dense={self.recurrent_dense is not None}, "
            f"input_process={input_type}"
        )
