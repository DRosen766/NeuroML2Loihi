"""Configuration object for simulation parameters and settings."""

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


SPIKE_OUTPUT_FILE_ID = "spikes"


@dataclass
class OutputFileSpec:
    """Specification for a single LEMS <OutputFile> element.

    Captures everything needed to drive both recorder creation (for the
    ``id == "spikes"`` file) and .dat file generation (column order + names).
    """

    id: str
    file_name: str
    columns: list[dict[str, str]] = field(default_factory=list)

    def neuron_names(self) -> list[str]:
        """Return the neuron name (first segment of each column's quantity path),
        deduplicated, preserving the column order on first occurrence.
        """
        seen: set[str] = set()
        names: list[str] = []
        for col in self.columns:
            name = col.get("quantity", "").split("/")[0]
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        return names

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "file_name": self.file_name, "columns": list(self.columns)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OutputFileSpec":
        return cls(
            id=data["id"],
            file_name=data["file_name"],
            columns=list(data.get("columns", [])),
        )


_TRUE_STRINGS = frozenset({"true", "yes", "on", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "off", "0"})


class Configuration:
    """Configuration object for simulation parameters and experiment settings.

    Contains runtime parameters, simulation duration, timesteps,
    probes/monitors, and other experiment-level settings.
    """

    def __init__(
        self,
        simulation_time: float | None = None,
        timestep: float | None = None,
        output_neurons: list[str] | None = None,
        output_file: str | None = None,
        output_columns: list[dict[str, str]] | None = None,
        output_files: list[OutputFileSpec] | None = None,
    ) -> None:
        """Initialize configuration.

        Args:
            simulation_time: Total simulation time in seconds.
            timestep: Integration timestep in seconds.
            output_files: Parsed LEMS <OutputFile> specs (canonical recording spec).
            output_neurons: Deprecated; derived from ``output_files`` when not given.
            output_file: Deprecated; derived from the first ``output_files`` entry.
            output_columns: Deprecated; flattened from ``output_files``.
        """
        logger.debug("Initialized Configuration")
        self.parameters: dict[str, Any] = {}
        self.simulation_time: float | None = simulation_time
        self.timestep: float | None = timestep

        self.output_files: list[OutputFileSpec] = (
            list(output_files) if output_files is not None else []
        )

        if output_files is not None:
            derived_neurons: list[str] = []
            seen_names: set[str] = set()
            for spec in self.output_files:
                for name in spec.neuron_names():
                    if name not in seen_names:
                        seen_names.add(name)
                        derived_neurons.append(name)
            self.output_neurons = (
                output_neurons if output_neurons is not None else derived_neurons
            )
            self.output_file = (
                output_file
                if output_file is not None
                else (self.output_files[0].file_name if self.output_files else None)
            )
            if output_columns is not None:
                self.output_columns = list(output_columns)
            else:
                self.output_columns = [
                    col for spec in self.output_files for col in spec.columns
                ]
        else:
            self.output_neurons = (
                output_neurons if output_neurons is not None else []
            )
            self.output_file = output_file
            self.output_columns = (
                output_columns if output_columns is not None else []
            )
            # Back-compat: synthesize an OutputFileSpec from the deprecated
            # fields when callers (older tests, ad-hoc users) construct a
            # Configuration with only ``output_file``/``output_columns``.
            if self.output_file and self.output_columns:
                self.output_files = [
                    OutputFileSpec(
                        id="",
                        file_name=self.output_file,
                        columns=list(self.output_columns),
                    )
                ]

    @property
    def num_steps(self) -> int:
        """Total simulation steps = ``simulation_time / timestep``, rounded.

        Naive ``int(simulation_time / timestep)`` truncates float rounding
        error (e.g. ``int(0.300 / 0.00002) == 14999`` instead of 15000),
        which would run the simulation one step short for configs whose
        length and timestep are nominally aligned. ``round`` snaps to the
        nearest integer so those pairs produce the expected step count.
        """
        if self.simulation_time is None or self.timestep is None:
            raise ValueError(
                "Cannot compute num_steps: simulation_time and timestep "
                "must both be set"
            )
        return int(round(self.simulation_time / self.timestep))

    def spike_output_file(self) -> OutputFileSpec | None:
        """Return the OutputFile spec whose id marks it as the spike file
        (``id == "spikes"``), or ``None`` if absent.
        """
        for spec in self.output_files:
            if spec.id == SPIKE_OUTPUT_FILE_ID:
                return spec
        return None

    def voltage_output_files(self) -> list[OutputFileSpec]:
        """Return all OutputFile specs that are not the spike file.
        These are voltage column specs (filtered slices of the always-full
        voltage recording).
        """
        return [s for s in self.output_files if s.id != SPIKE_OUTPUT_FILE_ID]

    def set_parameter(self, key: str, value: Any) -> None:
        """Set a configuration parameter.

        Args:
            key: Parameter name.
            value: Parameter value.
        """
        self.parameters[key] = value
        logger.debug(f"Set parameter {key}={value}")

    def get_parameter(self, key: str, default: Any = None) -> Any:
        """Get a configuration parameter.

        Args:
            key: Parameter name.
            default: Default value if key not found.

        Returns:
            Parameter value or default.
        """
        return self.parameters.get(key, default)

    def get_flag(self, key: str, default: bool) -> bool:
        """Get a boolean parameter, accepting bools and ``"true"``/``"false"`` strings.

        Args:
            key: Parameter name (e.g. ``"record_voltage"``).
            default: Value used when the parameter is absent.

        Raises:
            ValueError: If the value is not a recognisable boolean.
        """
        value = self.parameters.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, int | float) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in _TRUE_STRINGS:
                return True
            if text in _FALSE_STRINGS:
                return False
        raise ValueError(f"Parameter '{key}' must be a boolean, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary for serialization.

        Returns:
            Dictionary representation of configuration.
        """
        return {
            "simulation_time": self.simulation_time,
            "timestep": self.timestep,
            "parameters": self.parameters,
            "output_neurons": self.output_neurons,
            "output_file": self.output_file,
            "output_columns": self.output_columns,
            "output_files": [spec.to_dict() for spec in self.output_files],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Configuration":
        """Create configuration from dictionary.

        Args:
            data: Dictionary with configuration data.

        Returns:
            Configuration instance.

        Raises:
            TypeError: If parameters field is not a dictionary.
        """
        output_files_data = data.get("output_files")
        output_files = (
            [OutputFileSpec.from_dict(d) for d in output_files_data]
            if output_files_data is not None
            else None
        )
        config = cls(
            simulation_time=data.get("simulation_time"),
            timestep=data.get("timestep"),
            output_neurons=data.get("output_neurons"),
            output_file=data.get("output_file"),
            output_columns=data.get("output_columns"),
            output_files=output_files,
        )

        # Validate parameters field is a dict
        parameters = data.get("parameters", {})
        if not isinstance(parameters, dict):
            raise TypeError(
                f"parameters must be a dictionary, got {type(parameters).__name__}"
            )
        config.parameters = parameters

        return config

    def validate(self) -> None:
        """Validate configuration.

        Raises:
            ValueError: If configuration is invalid.
            TypeError: If field types are invalid.
        """
        if self.simulation_time is not None and self.simulation_time <= 0:
            raise ValueError(
                f"simulation_time must be positive, got {self.simulation_time}"
            )

        if self.timestep is not None and self.timestep <= 0:
            raise ValueError(f"timestep must be positive, got {self.timestep}")

        if (
            self.simulation_time is not None
            and self.timestep is not None
            and self.timestep > self.simulation_time
        ):
            raise ValueError(
                f"timestep ({self.timestep}) cannot be larger than "
                f"simulation_time ({self.simulation_time})"
            )

        # Validate output_neurons is a list of strings
        if not isinstance(self.output_neurons, list):
            raise TypeError(
                f"output_neurons must be a list, got "
                f"{type(self.output_neurons).__name__}"
            )
        for neuron in self.output_neurons:
            if not isinstance(neuron, str):
                raise TypeError(
                    f"output_neurons must contain only strings, found "
                    f"{type(neuron).__name__}"
                )

        # Validate output_file is str or None
        if self.output_file is not None and not isinstance(self.output_file, str):
            raise TypeError(
                f"output_file must be str or None, got "
                f"{type(self.output_file).__name__}"
            )

        # Validate output_columns is a list of dicts
        if not isinstance(self.output_columns, list):
            raise TypeError(
                f"output_columns must be a list, got "
                f"{type(self.output_columns).__name__}"
            )
        for col in self.output_columns:
            if not isinstance(col, dict):
                raise TypeError(
                    f"output_columns must contain only dicts, found "
                    f"{type(col).__name__}"
                )

        if not isinstance(self.output_files, list):
            raise TypeError(
                f"output_files must be a list, got "
                f"{type(self.output_files).__name__}"
            )
        for spec in self.output_files:
            if not isinstance(spec, OutputFileSpec):
                raise TypeError(
                    f"output_files must contain OutputFileSpec instances, "
                    f"found {type(spec).__name__}"
                )

        logger.debug("Configuration validation complete")
