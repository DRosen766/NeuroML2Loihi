"""Loihi 2 hardware backend."""

import logging
from typing import Any

from lava.magma.core.run_configs import Loihi2HwCfg

from neuroml2loihi.backends.base import Backend
from neuroml2loihi.ir.config import Configuration

logger = logging.getLogger(__name__)


class HardwareBackend(Backend):
    """Backend for executing networks on Loihi 2 hardware.

    Requires access to physical Loihi 2 hardware.
    May be feature-flagged or optional depending on availability.
    """

    def __init__(self, config: Configuration, **kwargs: Any) -> None:
        """Initialize hardware backend.

        Args:
            config: Simulation configuration.
            kwargs: Additional hardware-specific parameters.
        """
        super().__init__(config, **kwargs)
        logger.debug("HardwareBackend initialized")

    @property
    def backend(self) -> type[Loihi2HwCfg]:
        """Get the Lava hardware backend configuration class.

        Returns:
            Loihi2HwCfg class.
        """
        return Loihi2HwCfg
