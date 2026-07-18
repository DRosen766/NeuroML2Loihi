"""NeuroML parser for converting .nml files to graph IR."""

import logging
import xml.etree.ElementTree as ET

import networkx as nx

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.parsers.base import Parser

logger = logging.getLogger(__name__)

# NeuroML 2 namespace
NEUROML_NS = "http://www.neuroml.org/schema/neuroml2"


class NMLParser(Parser):
    """Parser for NeuroML (.nml) files.

    Converts NeuroML model structure into a networkx.MultiDiGraph representation
    containing neurons, synapses, connectivity, and metadata.

    This parser supports ONLY the subset of NeuroML elements found in
    c302_A_Full.net.nml:
    - Component definitions: iafCell, expTwoSynapse, pulseGenerator
    - Network elements: population, projection (with connection), inputList

    Any unsupported elements will raise ParseError.
    """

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

        root = self._parse_xml_root("NeuroML")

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
            f"and {graph.number_of_edges()} edges"
        )

        return graph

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

        # Supported component types (c302 subset)
        supported_types = ["iafCell", "expTwoSynapse", "pulseGenerator"]

        for child in root:
            tag = self._strip_namespace(child.tag)

            # Skip network and notes elements
            if tag in ["network", "notes"]:
                continue

            if tag in supported_types:
                component_id = child.get("id")
                if component_id:
                    components[component_id] = {
                        "type": tag,
                        "attributes": dict(child.attrib),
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
                    f"Unsupported component type '{tag}'. "
                    f"Only {supported_types} are supported in c302 subset."
                )

        return components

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

            # Parse connections (avoid duplicates); include both 'connection'
            # and 'connectionWD' (weight/delay) elements.
            all_connections = self._findall_both_namespaces(
                proj, "connection"
            ) + self._findall_both_namespaces(proj, "connectionWD")
            seen_conn_objects = set()

            conn_count = 0
            for conn in all_connections:
                # Use object identity for deduplication to handle connections
                # without id attributes correctly
                if id(conn) in seen_conn_objects:
                    logger.debug(
                        f"Skipping duplicate connection in projection '{proj_id}'"
                    )
                    continue
                seen_conn_objects.add(id(conn))

                conn_id = conn.get("id")

                pre_cell_path = conn.get("preCellId")
                post_cell_path = conn.get("postCellId")

                # Extract population and instance from path
                # e.g., "../ADAL/0/generic_neuron_iaf_cell"
                pre_node = self._extract_node_id_from_path(pre_cell_path, pre_pop)
                post_node = self._extract_node_id_from_path(post_cell_path, post_pop)

                # Build edge attributes
                edge_attrs = {
                    "projection": proj_id,
                    "connection_id": conn_id,
                    "synapse": synapse,
                    "synapse_type": components[synapse]["type"],
                    "synapse_attrs": components[synapse]["attributes"],
                }

                # Add weight attribute if this is a connectionWD element
                weight = conn.get("weight")
                if weight is not None:
                    weight_value = float(weight)
                    # Negate weight for inhibitory synapses (synapse id contains "inh")
                    if "inh" in synapse.lower():
                        weight_value = -weight_value
                    edge_attrs["weight"] = weight_value

                # Add edge to graph
                graph.add_edge(pre_node, post_node, **edge_attrs)
                conn_count += 1

            logger.debug(
                f"Projection '{proj_id}': created {conn_count} edge(s) "
                f"from {len(all_connections)} connection element(s)"
            )

        total_edges_added = graph.number_of_edges() - initial_edge_count
        logger.info(
            f"Parsed {proj_count} projection(s), "
            f"added {total_edges_added} edge(s) to graph"
        )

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
