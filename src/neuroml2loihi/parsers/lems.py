"""LEMS parser for converting .xml files to Configuration objects."""

import logging
import re
import xml.etree.ElementTree as ET

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.ir.config import Configuration, OutputFileSpec
from neuroml2loihi.parsers.base import Parser

logger = logging.getLogger(__name__)


class LEMSParser(Parser):
    """Parser for LEMS (.xml) files.

    Converts LEMS experiment definitions into Configuration objects
    containing runtime parameters, simulation settings, and experiment definitions.

    Supports parsing:
    - Simulation element for runtime parameters (length, step, seed, target)
    - OutputFile/OutputColumn elements for recording specifications
    """

    def parse(self) -> Configuration:
        """Parse LEMS file into Configuration object.

        Returns:
            A Configuration object with runtime parameters and settings.

        Raises:
            ParseError: If LEMS parsing fails.
        """
        logger.info(f"Parsing LEMS file: {self.file_path}")

        root = self._parse_xml_root("LEMS")

        # Verify root is Lems element (handle both with and without namespace)
        if not (root.tag == "Lems" or root.tag.endswith("}Lems")):
            raise ParseError(f"Root element must be 'Lems', got '{root.tag}'")

        # Find and parse Simulation element
        simulation = self._find_simulation_element(root)
        if simulation is None:
            raise ParseError("No Simulation element found in LEMS file")

        # Create Configuration from simulation parameters
        output_files = self._parse_recordings(simulation)
        config = self._parse_simulation_parameters(simulation, output_files)

        logger.info(
            f"Parsed LEMS configuration: simulation_time={config.simulation_time}s, "
            f"timestep={config.timestep}s, output_files={len(config.output_files)}, "
            f"recorded_neurons={len(config.output_neurons)}"
        )

        return config

    def _find_simulation_element(self, root: ET.Element) -> ET.Element | None:
        """Find the Simulation element in the LEMS document.

        Args:
            root: Root element of LEMS document.

        Returns:
            Simulation element or None if not found.
        """
        # Try direct child first
        for child in root:
            if child.tag.endswith("Simulation"):
                return child

        # Try recursive search
        for elem in root.iter():
            if elem.tag.endswith("Simulation"):
                return elem

        return None

    def _parse_simulation_parameters(
        self,
        simulation: ET.Element,
        output_files: list[OutputFileSpec],
    ) -> Configuration:
        """Parse simulation parameters into Configuration object.

        Args:
            simulation: Simulation XML element.
            output_files: Parsed OutputFile specs (canonical recording spec).

        Returns:
            Configuration object populated with simulation parameters.

        Raises:
            ParseError: If required parameters are missing or invalid.
        """
        # Extract simulation ID and target
        sim_id = simulation.get("id")
        target = simulation.get("target")

        if not sim_id:
            raise ParseError("Simulation element missing 'id' attribute")

        # Parse length (simulation time)
        length_str = simulation.get("length")
        if not length_str:
            raise ParseError("Simulation element missing 'length' attribute")

        simulation_time = self._parse_time_value(length_str)

        # Parse step (timestep)
        step_str = simulation.get("step")
        if not step_str:
            raise ParseError("Simulation element missing 'step' attribute")

        timestep = self._parse_time_value(step_str)

        # Create configuration. ``output_neurons``/``output_file``/``output_columns``
        # are derived from ``output_files`` inside Configuration for backward compat.
        config = Configuration(
            simulation_time=simulation_time,
            timestep=timestep,
            output_files=output_files,
        )

        # Store additional parameters
        config.set_parameter("simulation_id", sim_id)
        if target:
            config.set_parameter("target", target)

        # Parse seed if present
        seed_str = simulation.get("seed")
        if seed_str:
            try:
                seed = int(seed_str)
                config.set_parameter("seed", seed)
            except ValueError:
                logger.warning(f"Invalid seed value '{seed_str}', ignoring")

        # Parse optional inputDuration override. When set, Experiment uses
        # this to override the duration of every pulseGenerator input
        # (typically so the stimulus fires for the full simulation length
        # instead of the 300 ms baked into the c302 NML).
        input_duration_str = simulation.get("inputDuration")
        if input_duration_str:
            try:
                config.set_parameter(
                    "input_duration_seconds",
                    self._parse_time_value(input_duration_str),
                )
            except ParseError as exc:
                logger.warning(
                    f"Invalid inputDuration value '{input_duration_str}': {exc}; "
                    "ignoring (input duration will fall back to NML pulseGenerator)."
                )

        logger.debug(
            f"Parsed simulation: id={sim_id}, length={simulation_time}s, "
            f"step={timestep}s"
        )

        return config

    def _parse_time_value(self, value_str: str) -> float:
        """Parse a time value string to seconds.

        Args:
            value_str: Time value string (e.g., "100ms", "1s", "0.5 s").

        Returns:
            Time value in seconds.

        Raises:
            ParseError: If time value is invalid.
        """
        # Remove whitespace
        value_str = value_str.strip()

        # Match number and optional unit
        match = re.match(r"^([0-9.]+)\s*([a-zA-Z]*)$", value_str)
        if not match:
            raise ParseError(f"Invalid time value format: '{value_str}'")

        number_str = match.group(1)
        unit = match.group(2).lower()

        try:
            number = float(number_str)
        except ValueError as e:
            raise ParseError(f"Invalid numeric value: '{number_str}'") from e

        # Convert to seconds based on unit
        if unit in ["s", "sec", "second", "seconds", ""]:
            return number
        elif unit in ["ms", "msec", "millisecond", "milliseconds"]:
            return number / 1000.0
        elif unit in ["us", "usec", "microsecond", "microseconds"]:
            return number / 1_000_000.0
        else:
            raise ParseError(f"Unsupported time unit: '{unit}'")

    def _parse_recordings(self, simulation: ET.Element) -> list[OutputFileSpec]:
        """Parse <OutputFile> elements from a Simulation element.

        Each <OutputFile> becomes one OutputFileSpec. The <OutputFile id="spikes">
        element (if present) is the source of truth for which neurons get spike
        recorders; all other OutputFiles are voltage column specs that select
        columns of the always-full voltage recording for their .dat file.

        Display elements are ignored.

        Args:
            simulation: Simulation XML element.

        Returns:
            List of OutputFileSpec, in document order.
        """
        specs: list[OutputFileSpec] = []

        for output_elem in simulation.iter():
            if not output_elem.tag.endswith("OutputFile"):
                continue

            file_id = output_elem.get("id", "")
            file_name = output_elem.get("fileName", "")
            if not file_name:
                logger.warning(
                    "OutputFile element missing fileName attribute (id=%r); skipping",
                    file_id,
                )
                continue

            columns: list[dict[str, str]] = []
            for column in output_elem:
                if not column.tag.endswith("OutputColumn"):
                    continue
                column_id = column.get("id", "")
                quantity = column.get("quantity", "")
                if not quantity:
                    continue
                columns.append({"id": column_id, "quantity": quantity})
                logger.debug(
                    "OutputFile id=%r added column id=%r quantity=%r",
                    file_id,
                    column_id,
                    quantity,
                )

            specs.append(
                OutputFileSpec(id=file_id, file_name=file_name, columns=columns)
            )

        return specs
