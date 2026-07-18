"""Base parser class for input file parsing."""

import logging
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from neuroml2loihi.exceptions import ParseError

logger = logging.getLogger(__name__)


class Parser(ABC):
    """Abstract base class for parsing input files.

    All parsers must implement the parse() method to convert
    an input file into structured artifacts that the pipeline can use.
    """

    def __init__(self, file_path: str | Path) -> None:
        """Initialize parser with input file path.

        Args:
            file_path: Path to the input file to parse.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")
        logger.debug(f"Initialized {self.__class__.__name__} for {file_path}")

    @abstractmethod
    def parse(self) -> Any:
        """Parse the input file and return structured artifacts.

        Returns:
            Parsed artifacts (structure depends on concrete implementation).

        Raises:
            ParseError: If parsing fails.
        """
        pass

    def _parse_xml_root(self, file_kind: str) -> ET.Element:
        """Parse ``self.file_path`` as XML and return its root element.

        Args:
            file_kind: Human-readable file kind used in error messages
                (e.g. ``"LEMS"`` or ``"NeuroML"``).

        Returns:
            The root XML element.

        Raises:
            ParseError: If the file cannot be read or is not valid XML.
        """
        try:
            return ET.parse(self.file_path).getroot()
        except ET.ParseError as e:
            raise ParseError(f"Failed to parse XML file: {e}") from e
        except Exception as e:
            raise ParseError(f"Error reading {file_kind} file: {e}") from e
