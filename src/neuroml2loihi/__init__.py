"""NeuroML/LEMS to Loihi 2 toolchain.

This package provides tools to parse NeuroML and LEMS models,
assemble them into executable networks, and run them on Loihi 2
backends (simulator or hardware).
"""

__version__ = "1.0.0"

from neuroml2loihi.exceptions import (
    ArtifactError,
    CompileError,
    ParseError,
    RunError,
)

__all__ = [
    "ArtifactError",
    "CompileError",
    "ParseError",
    "RunError",
    "__version__",
]
