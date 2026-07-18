"""Loihi 2 simulator backend."""

import logging
from typing import Any

from lava.magma.core.run_configs import Loihi2SimCfg

from neuroml2loihi.backends.base import Backend
from neuroml2loihi.ir.config import Configuration

logger = logging.getLogger(__name__)


class SimulatorBackend(Backend):
    """Backend for executing networks on Loihi 2 simulator.

    Provides software simulation of Loihi 2 behavior without
    requiring hardware access.
    """

    def __init__(self, config: Configuration, **kwargs: Any) -> None:
        """Initialize simulator backend.

        Args:
            config: Simulation configuration.
            kwargs: Additional simulator-specific parameters.
        """
        super().__init__(config, **kwargs)
        logger.debug("SimulatorBackend initialized")

    @property
    def backend(self) -> type[Loihi2SimCfg]:
        """Get the Lava simulator backend configuration class.

        Returns:
            Loihi2SimCfg class.
        """
        return Loihi2SimCfg
