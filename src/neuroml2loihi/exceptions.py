"""Custom exceptions for the NeuroML2Loihi pipeline."""


class NeuroML2LoihiError(Exception):
    """Base exception for all NeuroML2Loihi errors."""


class ParseError(NeuroML2LoihiError):
    """Raised when parsing NeuroML or LEMS files fails."""


class CompileError(NeuroML2LoihiError):
    """Raised when compilation to backend fails."""


class RunError(NeuroML2LoihiError):
    """Raised when execution on backend fails."""


class ArtifactError(NeuroML2LoihiError):
    """Raised when artifact loading, validation, or saving fails."""
