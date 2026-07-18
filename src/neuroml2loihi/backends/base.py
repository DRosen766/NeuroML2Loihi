"""Base backend interface for network execution."""

import logging
from typing import Any

from neuroml2loihi.ir.config import Configuration

logger = logging.getLogger(__name__)


class Backend:
    """Base class for execution backends.

    Backends store configuration and backend-specific parameters.
    Network compilation and execution are handled by the Network class.
    """

    def __init__(self, config: Configuration, **kwargs: Any) -> None:
        """Initialize backend with configuration.

        Args:
            config: Simulation configuration (parameters, duration, etc.).
            kwargs: Backend-specific configuration parameters.
        """
        self.config = config
        self.backend_params = kwargs
        logger.debug(f"Initialized {self.__class__.__name__}")
