"""NeuroML parser for converting .nml files to graph IR."""

import logging
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.ir.connections import ConnectionBuffer, compress_values, connection_count
from neuroml2loihi.mappings import SPIKE_SOURCE_TAGS, registered_tags
from neuroml2loihi.mappings.units import parse_quantity
from neuroml2loihi.parsers.base import Parser

logger = logging.getLogger(__name__)

# NeuroML 2 namespace
NEUROML_NS = "http://www.neuroml.org/schema/neuroml2"

#: Connection elements that are streamed into typed buffers instead of being
#: kept in the XML tree.
_CONNECTION_TAGS = ("connection", "connectionWD")
#: Distinct delay strings cached by the streaming reader (memory bound).
_DELAY_CACHE_MAX = 100_000


class NMLParser(Parser):
    """Parser for NeuroML (.nml) files.

    Converts NeuroML model structure into a networkx.MultiDiGraph representation
    containing neurons, synapses, connectivity, and metadata.

    Supported elements:

    - Component definitions: every tag in the mapping registry
      (:func:`neuroml2loihi.mappings.registered_tags`), i.e. the built-ins plus
      anything registered with ``register_mapping_function`` /
      ``register_mapping`` before parsing.
    - Network elements: population (``<instance>`` lists or ``size`` only),
      projection (``connection`` / ``connectionWD`` with weight and delay),
      inputList.

    Populations of spike-source components (``spikeArray``,
    ``SpikeSourcePoisson``) are not neurons: each of their outgoing
    connections becomes an entry of ``graph.graph["inputs"]`` carrying the
    connection's ``weight``, ``synapse`` and ``delay``.

    Any unsupported element raises ParseError.

    The file is read as a stream: ``<connection>`` / ``<connectionWD>``
    elements are converted to compact typed buffers as they are read and never
    kept in the XML tree, so parsing never holds a DOM of every connection.

    Args:
        file_path: Path to the ``.nml`` / ``.net.nml`` file.
        edges: ``False`` (default) stores one columnar table per projection
            in ``graph.graph["projections"]`` (see
            :mod:`neuroml2loihi.ir.connections`): 8-24 B per connection. ``True``
            stores each connection as a networkx edge (about 840 B each), for
            graph tooling (``graph.edges()``, ``get_edge_data``, algorithms).
    """

    def __init__(self, file_path: str | Path, edges: bool = False) -> None:
        super().__init__(file_path)
        self.edges = bool(edges)
        self._conn_blocks: dict[int, ConnectionBuffer] = {}
        self._node_codes: dict[str, int] = {}
        self._node_keys: list[str] = []
        self._tables: list[dict[str, Any]] = []

    def parse(self) -> nx.MultiDiGraph:
        """Parse NeuroML file into graph representation.

        Returns:
            A networkx.MultiDiGraph representing the network structure:
            - Nodes represent neurons/cells (with component metadata)
            - Edges represent synaptic connections (with synapse metadata)
            - Graph attributes contain component definitions and network metadata

        Raises:
            ParseError: If NeuroML parsing fails or contains unsupported elements.
        """
        logger.info(f"Parsing NeuroML file: {self.file_path}")

        root = self._stream_xml()

        # Create graph to store network
        graph = nx.MultiDiGraph()

        # Store component definitions as graph attributes
        components = self._parse_component_definitions(root)
        graph.graph["components"] = components
        graph.graph["id"] = root.get("id", "unknown")

        # Parse network structure
        network = self._find_network_element(root)
        if network is not None:
            self._parse_network(network, graph, components)

        logger.info(
            f"Parsed network with {graph.number_of_nodes()} nodes "
            f"and {connection_count(graph)} connections "
            f"({'networkx edges' if self.edges else 'projection tables'})"
        )
        # The buffers are only needed during parsing.
        self._conn_blocks, self._node_codes, self._node_keys, self._tables = {}, {}, [], []
        return graph

    # ------------------------------------------------------------------
    # Streaming XML
    # ------------------------------------------------------------------

    def _stream_xml(self) -> ET.Element:
        """Read the file into an XML tree without its connection elements.

        Every ``<connection>`` / ``<connectionWD>`` that is a direct child of a
        ``<projection>`` is appended to that projection's
        :class:`ConnectionBuffer` and removed from the tree; everything else is
        kept, so the rest of the parser works on the tree as before.

        Raises:
            ParseError: If the file cannot be read, is not valid XML, or a
                connection has a malformed delay.
        """
        self._conn_blocks, self._node_codes, self._node_keys = {}, {}, []
        delay_cache: dict[str, float] = {}
        stack: list[ET.Element] = []
        root: ET.Element | None = None
        try:
            for event, elem in ET.iterparse(str(self.file_path), events=("start", "end")):
                if event == "start":
                    if root is None:
                        root = elem
                    stack.append(elem)
                    continue
                stack.pop()
                tag = elem.tag
                local = tag.rsplit("}", 1)[-1]
                if local not in _CONNECTION_TAGS or not stack:
                    continue
                parent = stack[-1]
                if parent.tag.rsplit("}", 1)[-1] != "projection":
                    continue
                self._buffer_connection(parent, elem, local, local != tag, delay_cache)
                # Drop the processed connection(s) from the tree.
                del parent[:]
        except ET.ParseError as e:
            raise ParseError(f"Failed to parse XML file: {e}") from e
        except OSError as e:
            raise ParseError(f"Error reading NeuroML file: {e}") from e
        if root is None:
            raise ParseError("Failed to parse XML file: no root element")
        return root

    def _node_code(self, node_id: str) -> int:
        code = self._node_codes.get(node_id)
        if code is None:
            code = len(self._node_keys)
            self._node_codes[node_id] = code
            self._node_keys.append(node_id)
        return code

    def _buffer_connection(
        self,
        projection: ET.Element,
        conn: ET.Element,
        local_tag: str,
        namespaced: bool,
        delay_cache: dict[str, float],
    ) -> None:
        """Append one connection element to its projection's buffer."""
        block = self._conn_blocks.get(id(projection))
        if block is None:
            block = ConnectionBuffer(keep_ids=self.edges)
            self._conn_blocks[id(projection)] = block
        block.pre.append(
            self._node_code(
                self._extract_node_id_from_path(
                    conn.get("preCellId"), projection.get("presynapticPopulation")
                )
            )
        )
        block.post.append(
            self._node_code(
                self._extract_node_id_from_path(
                    conn.get("postCellId"), projection.get("postsynapticPopulation")
                )
            )
        )
        weight = conn.get("weight")
        block.weight.append(math.nan if weight is None else float(weight))
        delay = conn.get("delay")
        if delay is None:
            block.delay.append(math.nan)
        else:
            value = delay_cache.get(delay)
            if value is None:
                try:
                    value = parse_quantity(delay)
                except ValueError as e:
                    raise ParseError(
                        f"Projection '{projection.get('id')}': bad delay {delay!r}"
                    ) from e
                if len(delay_cache) < _DELAY_CACHE_MAX:
                    delay_cache[delay] = value
            block.delay.append(value)
        block.kind.append((0 if local_tag == "connection" else 2) + (0 if namespaced else 1))
        if block.ids is not None:
            block.ids.append(conn.get("id"))

    def _parse_component_definitions(self, root: ET.Element) -> dict:
        """Parse component definitions (cells, synapses, inputs).

        Args:
            root: Root element of NeuroML document.

        Returns:
            Dictionary mapping component IDs to their attributes.

        Raises:
            ParseError: If unsupported component type is encountered.
        """
        components = {}

        # Every tag in the mapping registry (built-ins + user registrations).
        supported_types = registered_tags()

        for child in root:
            tag = self._strip_namespace(child.tag)

            # Skip network and notes elements
            if tag in ["network", "notes"]:
                continue

            if tag in supported_types:
                component_id = child.get("id")
                if component_id:
                    attributes = dict(child.attrib)
                    if tag == "spikeArray":
                        attributes["_spike_times"] = self._parse_spike_times(child)
                    components[component_id] = {
                        "type": tag,
                        "attributes": attributes,
                    }
                    logger.debug(f"Found component: {component_id} ({tag})")
                else:
                    # Warn about component without ID
                    logger.warning(
                        f"Component of type '{tag}' found without 'id' attribute, "
                        "skipping"
                    )
            else:
                # Raise error for unsupported elements at root level
                raise ParseError(
                    f"Unsupported component type '{tag}'. Supported (mapping "
                    f"registry): {sorted(supported_types)}. Register a mapping "
                    "function for it before parsing."
                )

        return components

    def _parse_spike_times(self, element: ET.Element) -> list[float]:
        """Return the sorted ``<spike time=...>`` values of a spikeArray, in seconds."""
        times = []
        for spike in element:
            if self._strip_namespace(spike.tag) != "spike":
                continue
            try:
                times.append(parse_quantity(spike.get("time")))
            except ValueError as e:
                raise ParseError(
                    f"spikeArray '{element.get('id')}': bad spike time {spike.get('time')!r}"
                ) from e
        return sorted(times)

    def _find_network_element(self, root: ET.Element) -> ET.Element | None:
        """Find the network element in the NeuroML document.

        Args:
            root: Root element of NeuroML document.

        Returns:
            Network element or None if not found.
        """
        for child in root:
            if self._strip_namespace(child.tag) == "network":
                return child
        return None

    def _parse_network(
        self, network: ET.Element, graph: nx.MultiDiGraph, components: dict
    ) -> None:
        """Parse network structure into graph.

        Args:
            network: Network XML element.
            graph: NetworkX graph to populate.
            components: Component definitions dictionary.

        Raises:
            ParseError: If network parsing fails.
        """
        network_id = network.get("id", "unknown")
        graph.graph["network_id"] = network_id

        # Parse network properties (handle both namespaced and non-namespaced)
        properties = {}
        seen_props = set()  # Track seen properties by tag to avoid duplicates

        for prop in self._findall_both_namespaces(network, "property", prefix=".//"):
            tag = prop.get("tag")
            value = prop.get("value")
            if tag and value and tag not in seen_props:
                properties[tag] = value
                seen_props.add(tag)

        graph.graph["properties"] = properties

        # Parse populations (neurons/cells)
        populations = self._parse_populations(network, components)

        # Add population nodes to graph
        for pop_id, pop_data in populations.items():
            for instance in pop_data["instances"]:
                node_id = f"{pop_id}[{instance['id']}]"
                graph.add_node(
                    node_id,
                    population=pop_id,
                    instance_id=instance["id"],
                    component=pop_data["component"],
                    location=instance.get("location"),
                    properties=pop_data.get("properties", {}),
                )

        # Parse projections (connections)
        self._parse_projections(network, graph, populations, components)

        # Parse input lists (stimulation)
        self._parse_input_lists(network, graph, populations, components)

        # Spike-source populations become external inputs
        if self.edges:
            self._convert_spike_source_populations(graph, components)
        else:
            self._convert_spike_source_tables(graph, components)

    @staticmethod
    def _spike_source_nodes(graph: nx.MultiDiGraph, components: dict) -> list[str]:
        """Nodes whose component is a spike source (``spikeArray``, ...), in graph order."""
        return [
            n
            for n, d in graph.nodes(data=True)
            if components.get(d.get("component"), {}).get("type") in SPIKE_SOURCE_TAGS
        ]

    @staticmethod
    def _spike_input_entry(
        graph: nx.MultiDiGraph,
        components: dict,
        projection: str | None,
        source: str,
        target: str,
        synapse: str | None,
        weight: Any,
        delay: float | None,
    ) -> dict[str, Any]:
        """The ``graph.graph["inputs"]`` entry for one spike-source connection."""
        comp_id = graph.nodes[source]["component"]
        entry = {
            "id": projection,
            "input_id": source,
            "target": target,
            "component": comp_id,
            "component_type": components[comp_id]["type"],
            "component_attrs": components[comp_id]["attributes"],
            "destination": "synapses",
            "weight": weight,
            "synapse": synapse,
        }
        if delay is not None:
            entry["delay"] = delay
        return entry

    def _convert_spike_source_populations(
        self, graph: nx.MultiDiGraph, components: dict
    ) -> None:
        """Turn spike-source population nodes into ``graph.graph["inputs"]`` entries.

        Each outgoing connection of a spike-source node becomes one input
        (``input_id`` is the source node id, e.g. ``"expoisson[3]"``), and the
        source nodes are removed so they are not mapped to neurons.
        """
        source_nodes = self._spike_source_nodes(graph, components)
        if not source_nodes:
            return
        inputs = list(graph.graph.get("inputs", []))
        converted = 0
        for src, tgt, data in list(graph.out_edges(source_nodes, data=True)):
            if tgt in source_nodes:
                raise ParseError(f"Spike source '{src}' projects onto spike source '{tgt}'")
            inputs.append(
                self._spike_input_entry(
                    graph,
                    components,
                    data.get("projection"),
                    src,
                    tgt,
                    data.get("synapse"),
                    data.get("weight", 1.0),
                    data.get("delay"),
                )
            )
            converted += 1
        incoming = list(graph.in_edges(source_nodes))
        if incoming:
            raise ParseError(
                f"Spike-source population receives connections (e.g. {incoming[0]}); "
                "spike sources cannot have inputs"
            )
        graph.remove_nodes_from(source_nodes)
        graph.graph["inputs"] = inputs
        logger.info(
            "Converted %d spike-source node(s) into %d external input(s)",
            len(source_nodes),
            converted,
        )

    def _convert_spike_source_tables(self, graph: nx.MultiDiGraph, components: dict) -> None:
        """Table-mode counterpart of :meth:`_convert_spike_source_populations`.

        Rows whose pre-synaptic cell is a spike source become
        ``graph.graph["inputs"]`` entries, identical to edge mode and in the
        same order. The remaining rows become ``graph.graph["projections"]``,
        whose ``pre`` / ``post`` index ``graph.graph["projection_nodes"]``.

        Raises:
            ParseError: If a connection references an unknown cell, a spike
                source projects onto a spike source, or a spike source
                receives connections.
        """
        keys = self._node_keys
        source_nodes = self._spike_source_nodes(graph, components)
        source_pos = {n: i for i, n in enumerate(source_nodes)}
        is_source = np.fromiter((k in source_pos for k in keys), dtype=bool, count=len(keys))
        exists = np.fromiter((k in graph for k in keys), dtype=bool, count=len(keys))

        # (source position, first insertion of the (source, target) pair,
        # insertion index, entry): the order graph.out_edges(source_nodes)
        # gives in edge mode.
        source_rows: list[tuple[int, int, int, dict[str, Any]]] = []
        first_pair: dict[tuple[int, int], int] = {}
        kept: list[tuple[dict[str, Any], np.ndarray]] = []
        offset = 0
        for table in self._tables:
            from_source = self._check_table_rows(table, is_source, exists)
            pre, post = table["pre_codes"], table["post_codes"]
            for j in np.flatnonzero(from_source):
                weight, delay = table["weight"][j], table["delay"][j]
                entry = self._spike_input_entry(
                    graph,
                    components,
                    table["id"],
                    keys[pre[j]],
                    keys[post[j]],
                    table["synapse"],
                    1.0 if math.isnan(weight) else float(weight),
                    None if math.isnan(delay) else float(delay),
                )
                rank = first_pair.setdefault((int(pre[j]), int(post[j])), offset + int(j))
                source_rows.append((source_pos[keys[pre[j]]], rank, offset + int(j), entry))
            if not from_source.all():
                kept.append((table, ~from_source))
            offset += int(pre.size)

        if source_nodes:
            inputs = list(graph.graph.get("inputs", []))
            inputs.extend(entry for *_, entry in sorted(source_rows, key=lambda r: r[:3]))
            graph.remove_nodes_from(source_nodes)
            graph.graph["inputs"] = inputs
            logger.info(
                "Converted %d spike-source node(s) into %d external input(s)",
                len(source_nodes),
                len(source_rows),
            )
        self._store_tables(graph, kept)

    def _check_table_rows(
        self, table: dict[str, Any], is_source: np.ndarray, exists: np.ndarray
    ) -> np.ndarray:
        """Validate one buffered table; return the mask of rows from spike sources."""
        keys = self._node_keys
        pre, post = table["pre_codes"], table["post_codes"]
        missing = ~(exists[pre] & exists[post])
        if missing.any():
            j = int(np.flatnonzero(missing)[0])
            cell = keys[pre[j]] if not exists[pre[j]] else keys[post[j]]
            raise ParseError(
                f"Projection '{table['id']}' connects unknown cell '{cell}' "
                f"({int(missing.sum())} connection(s) affected)"
            )
        from_source = is_source[pre]
        both = from_source & is_source[post]
        if both.any():
            j = int(np.flatnonzero(both)[0])
            raise ParseError(
                f"Spike source '{keys[pre[j]]}' projects onto spike source '{keys[post[j]]}'"
            )
        into_source = is_source[post] & ~from_source
        if into_source.any():
            j = int(np.flatnonzero(into_source)[0])
            raise ParseError(
                "Spike-source population receives connections "
                f"(e.g. {(keys[pre[j]], keys[post[j]])}); spike sources cannot have inputs"
            )
        return from_source

    def _store_tables(
        self, graph: nx.MultiDiGraph, kept: list[tuple[dict[str, Any], np.ndarray]]
    ) -> None:
        """Write the final projection tables, indexing the graph's node list."""
        node_ids = list(graph.nodes)
        position = {n: i for i, n in enumerate(node_ids)}
        code_to_pos = np.fromiter(
            (position.get(k, -1) for k in self._node_keys),
            dtype=np.int32,
            count=len(self._node_keys),
        )
        projections = []
        for table, mask in kept:
            pre = code_to_pos[table["pre_codes"][mask]]
            post = code_to_pos[table["post_codes"][mask]]
            projections.append(
                {
                    "id": table["id"],
                    "synapse": table["synapse"],
                    "pre_population": table["pre_population"],
                    "post_population": table["post_population"],
                    "size": int(pre.size),
                    "pre": pre,
                    "post": post,
                    "weight": compress_values(table["weight"][mask]),
                    "delay": compress_values(table["delay"][mask]),
                }
            )
        graph.graph["projection_nodes"] = node_ids
        graph.graph["projections"] = projections

    def _findall_both_namespaces(
        self, element: ET.Element, tag: str, prefix: str = ""
    ) -> list[ET.Element]:
        """Return all *tag* children of *element*, with and without namespace.

        NeuroML documents may or may not declare the default NeuroML 2 namespace,
        so every element type must be searched both ways. Namespaced matches are
        listed first, followed by non-namespaced matches; callers deduplicate as
        appropriate for their element type.

        Args:
            element: XML element to search under.
            tag: Local element name (without namespace), e.g. ``"population"``.
            prefix: Optional XPath prefix such as ``".//"`` for a descendant
                search. Defaults to ``""`` (direct children only).

        Returns:
            List of matching elements.
        """
        return element.findall(f"{prefix}{{{NEUROML_NS}}}{tag}") + element.findall(
            f"{prefix}{tag}"
        )

    def _parse_populations(self, network: ET.Element, components: dict) -> dict:
        """Parse population elements.

        Args:
            network: Network XML element.
            components: Component definitions dictionary.

        Returns:
            Dictionary mapping population IDs to population data.

        Raises:
            ParseError: If population parsing fails.
        """
        populations = {}

        all_pops = self._findall_both_namespaces(network, "population")

        # Remove duplicates based on population id
        seen_pop_ids = set()

        for pop in all_pops:
            pop_id = pop.get("id")

            # Skip if we've already processed this population
            if pop_id in seen_pop_ids:
                continue

            component = pop.get("component")
            size = pop.get("size")
            pop_type = pop.get("type")

            if not pop_id:
                raise ParseError("Population missing 'id' attribute")
            if not component:
                raise ParseError(f"Population '{pop_id}' missing 'component' attribute")

            seen_pop_ids.add(pop_id)

            # Verify component exists
            if component not in components:
                raise ParseError(
                    f"Population '{pop_id}' references unknown component '{component}'"
                )

            # Parse properties (avoid duplicates)
            properties = {}
            seen_prop_tags = set()

            for prop in self._findall_both_namespaces(pop, "property"):
                tag = prop.get("tag")
                value = prop.get("value")
                if tag and value and tag not in seen_prop_tags:
                    properties[tag] = value
                    seen_prop_tags.add(tag)

            # Parse instances (avoid duplicates by instance id)
            instances = []
            seen_inst_ids = set()

            for instance in self._findall_both_namespaces(pop, "instance"):
                inst_id = instance.get("id")
                if inst_id in seen_inst_ids:
                    continue
                seen_inst_ids.add(inst_id)

                # Parse location (try namespaced then non-namespaced)
                location = None
                loc_elem = instance.find(f"{{{NEUROML_NS}}}location")
                if loc_elem is None:
                    loc_elem = instance.find("location")

                if loc_elem is not None:
                    location = {
                        "x": float(loc_elem.get("x", 0)),
                        "y": float(loc_elem.get("y", 0)),
                        "z": float(loc_elem.get("z", 0)),
                    }

                instances.append({"id": inst_id, "location": location})

            # Populations given only as size="N" have implicit instances 0..N-1
            if not instances and size is not None:
                try:
                    count = int(size)
                except ValueError as e:
                    raise ParseError(f"Population '{pop_id}' has invalid size {size!r}") from e
                instances = [{"id": str(i), "location": None} for i in range(count)]

            populations[pop_id] = {
                "component": component,
                "size": size,
                "type": pop_type,
                "properties": properties,
                "instances": instances,
            }

            logger.debug(f"Parsed population: {pop_id} ({len(instances)} instances)")

        return populations

    def _parse_projections(
        self,
        network: ET.Element,
        graph: nx.MultiDiGraph,
        populations: dict,
        components: dict,
    ) -> None:
        """Parse projection elements (synaptic connections).

        Args:
            network: Network XML element.
            graph: NetworkX graph to add edges to.
            populations: Dictionary of populations.
            components: Component definitions dictionary.

        Raises:
            ParseError: If projection parsing fails.
        """
        all_projections = self._findall_both_namespaces(network, "projection")
        seen_proj_objects = set()

        initial_edge_count = graph.number_of_edges()
        proj_count = 0

        for proj in all_projections:
            proj_id = proj.get("id")

            # Use object identity for deduplication
            if id(proj) in seen_proj_objects:
                logger.debug(f"Skipping duplicate projection element: '{proj_id}'")
                continue
            seen_proj_objects.add(id(proj))

            pre_pop = proj.get("presynapticPopulation")
            post_pop = proj.get("postsynapticPopulation")
            synapse = proj.get("synapse")

            if not all([proj_id, pre_pop, post_pop, synapse]):
                raise ParseError(f"Projection '{proj_id}' missing required attributes")

            proj_count += 1

            # Verify populations exist
            if pre_pop not in populations:
                raise ParseError(
                    f"Projection '{proj_id}' references unknown "
                    f"presynaptic population '{pre_pop}'"
                )
            if post_pop not in populations:
                raise ParseError(
                    f"Projection '{proj_id}' references unknown "
                    f"postsynaptic population '{post_pop}'"
                )

            # Verify synapse component exists
            if synapse not in components:
                raise ParseError(
                    f"Projection '{proj_id}' references unknown synapse '{synapse}'"
                )

            # Connections were streamed into typed buffers (see _stream_xml),
            # in document order; replay them in the order the DOM parser used
            # (namespaced <connection>, <connection>, namespaced
            # <connectionWD>, <connectionWD>).
            block = self._conn_blocks.get(id(proj))
            conn_count = self._emit_connections(
                graph, proj_id, synapse, components, block, pre_pop, post_pop
            )
            logger.debug(f"Projection '{proj_id}': created {conn_count} connection(s)")

        total_edges_added = graph.number_of_edges() - initial_edge_count
        total_rows = sum(len(t["pre_codes"]) for t in self._tables)
        logger.info(
            f"Parsed {proj_count} projection(s), "
            f"added {total_edges_added} edge(s) and {total_rows} table row(s)"
        )

    def _emit_connections(
        self,
        graph: nx.MultiDiGraph,
        proj_id: str,
        synapse: str,
        components: dict,
        block: ConnectionBuffer | None,
        pre_pop: str | None = None,
        post_pop: str | None = None,
    ) -> int:
        """Turn a projection's buffered connections into edges or a table.

        Returns:
            The number of connections.
        """
        if block is None or len(block) == 0:
            return 0
        order = block.order()
        pre = np.frombuffer(block.pre, dtype=np.int32)[order]
        post = np.frombuffer(block.post, dtype=np.int32)[order]
        weight = np.frombuffer(block.weight, dtype=np.float64)[order]
        delay = np.frombuffer(block.delay, dtype=np.float64)[order]
        # Inhibitory synapses (id contains "inh") get a negative weight.
        # Weights that are already negative (PyNN exports) are kept as they are.
        if "inh" in synapse.lower():
            weight = np.where(weight > 0, -weight, weight)
        if self.edges:
            ids = [block.ids[k] for k in order] if block.ids else [None] * pre.size
            self._add_edges(graph, proj_id, synapse, components, pre, post, weight, delay, ids)
        else:
            self._tables.append(
                {
                    "id": proj_id,
                    "synapse": synapse,
                    "pre_population": pre_pop,
                    "post_population": post_pop,
                    "pre_codes": pre,
                    "post_codes": post,
                    "weight": weight,
                    "delay": delay,
                }
            )
        return int(pre.size)

    def _add_edges(
        self,
        graph: nx.MultiDiGraph,
        proj_id: str,
        synapse: str,
        components: dict,
        pre: np.ndarray,
        post: np.ndarray,
        weight: np.ndarray,
        delay: np.ndarray,
        connection_ids: list[str | None],
    ) -> None:
        """Add one networkx edge per connection (``edges=True``)."""
        keys = self._node_keys
        synapse_type = components[synapse]["type"]
        synapse_attrs = components[synapse]["attributes"]
        for j in range(pre.size):
            edge_attrs = {
                "projection": proj_id,
                "connection_id": connection_ids[j],
                "synapse": synapse,
                "synapse_type": synapse_type,
                "synapse_attrs": synapse_attrs,
            }
            if not math.isnan(weight[j]):
                edge_attrs["weight"] = float(weight[j])
            if not math.isnan(delay[j]):
                edge_attrs["delay"] = float(delay[j])
            # Node ids come from one shared string per node.
            graph.add_edge(keys[pre[j]], keys[post[j]], **edge_attrs)

    def _parse_input_lists(
        self,
        network: ET.Element,
        graph: nx.MultiDiGraph,
        populations: dict,
        components: dict,
    ) -> None:
        """Parse inputList elements (stimulation).

        Args:
            network: Network XML element.
            graph: NetworkX graph to add input metadata to.
            populations: Dictionary of populations.
            components: Component definitions dictionary.

        Raises:
            ParseError: If input list parsing fails.
        """
        inputs = []

        all_input_lists = self._findall_both_namespaces(network, "inputList")
        seen_list_ids = set()

        for input_list in all_input_lists:
            list_id = input_list.get("id")

            # Skip if we've already processed this input list
            if list_id in seen_list_ids:
                continue

            population = input_list.get("population")
            component = input_list.get("component")

            if not all([list_id, population, component]):
                raise ParseError(f"InputList '{list_id}' missing required attributes")

            seen_list_ids.add(list_id)

            # Verify population exists
            if population not in populations:
                raise ParseError(
                    f"InputList '{list_id}' references unknown population "
                    f"'{population}'"
                )

            # Verify input component exists
            if component not in components:
                raise ParseError(
                    f"InputList '{list_id}' references unknown component '{component}'"
                )

            # Parse individual inputs (avoid duplicates)
            all_inputs = self._findall_both_namespaces(input_list, "input")
            seen_inp_ids = set()

            for inp in all_inputs:
                inp_id = inp.get("id")

                # Create unique key for deduplication
                inp_key = f"{list_id}_{inp_id}"
                if inp_key in seen_inp_ids:
                    continue
                seen_inp_ids.add(inp_key)

                target_path = inp.get("target")
                destination = inp.get("destination")

                # Extract node ID from target path
                node_id = self._extract_node_id_from_path(target_path, population)

                inputs.append(
                    {
                        "id": list_id,
                        "input_id": inp_id,
                        "target": node_id,
                        "component": component,
                        "component_type": components[component]["type"],
                        "component_attrs": components[component]["attributes"],
                        "destination": destination,
                    }
                )

                # Add input metadata to node
                if node_id in graph.nodes:
                    if "inputs" not in graph.nodes[node_id]:
                        graph.nodes[node_id]["inputs"] = []
                    graph.nodes[node_id]["inputs"].append(
                        {
                            "component": component,
                            "component_type": components[component]["type"],
                            "attributes": components[component]["attributes"],
                        }
                    )

        # Store inputs as graph attribute
        graph.graph["inputs"] = inputs

    def _extract_node_id_from_path(self, cell_path: str, expected_pop: str) -> str:
        """Extract node ID from NeuroML cell path.

        Args:
            cell_path: Cell path like "../ADAL/0/generic_neuron_iaf_cell"
            expected_pop: Expected population ID

        Returns:
            Node ID in format "population[instance]"
        """
        # Short form: "population[instance]"
        bracket = re.fullmatch(r"\s*([^/\[\]]+)\[(\d+)\]\s*", cell_path or "")
        if bracket:
            return f"{bracket.group(1)}[{bracket.group(2)}]"

        # Path format: ../population/instance/component
        parts = cell_path.split("/")

        # Find population and instance
        if len(parts) >= 3:
            population = parts[-3]
            instance = parts[-2]
            return f"{population}[{instance}]"
        else:
            # Fallback - log warning about unexpected path format
            logger.warning(
                f"Unexpected cell path format '{cell_path}', "
                f"using fallback '{expected_pop}[0]'"
            )
            return f"{expected_pop}[0]"

    def _strip_namespace(self, tag: str) -> str:
        """Strip XML namespace from tag.

        Args:
            tag: XML tag possibly with namespace.

        Returns:
            Tag without namespace.
        """
        if "}" in tag:
            return tag.split("}", 1)[1]
        return tag
