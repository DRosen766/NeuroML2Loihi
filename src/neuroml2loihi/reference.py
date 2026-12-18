"""Load a NEURON / CoreNEURON reference run so N2L can replay it exactly.

A reference run directory (as written by the OW benchmark pipeline with
``-recordInputs``) contains:

* the run's own ``*.net.nml``. Connectivity and weights are redrawn per
  network seed, so this file must always come from the run itself, never
  from a shared default;
* ``LEMS_*.xml`` with the simulation length, step and seed;
* ``<population>.input_spikes`` TIME_ID files with the recorded Poisson
  trains (``.txt`` / ``.spikes`` are also accepted);
* optionally ``v_init.json`` with per-cell initial voltages
  (``{pop: {"values_mv": [...]}}``).

:func:`load_reference_run` collects these, and :meth:`ReferenceRun.build`
returns the graph, a configuration whose timing is forced to the
reference's, and the per-cell instances to pass to
:class:`~neuroml2loihi.networks.Network`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.mappings import SPIKE_SOURCE_TAGS

logger = logging.getLogger(__name__)

__all__ = ["ReferenceRun", "load_reference_run", "INPUT_FILE_ALIASES", "INPUT_FILE_EXTENSIONS"]

#: Alternative file stems for a spike-source population's recorded inputs.
INPUT_FILE_ALIASES: dict[str, tuple[str, ...]] = {"inpoisson": ("ipoisson",)}
#: File extensions tried, in order, for recorded input trains.
INPUT_FILE_EXTENSIONS: tuple[str, ...] = (".input_spikes", ".txt", ".spikes")


@dataclass
class ReferenceRun:
    """Files and settings of one reference run.

    Attributes:
        directory: The run directory.
        nml: The run's own network file.
        lems: The run's LEMS file.
        input_spike_files: ``{population: TIME_ID file}`` for every spike-source
            population whose recorded trains were found.
        missing_inputs: Spike-source populations without a recorded file;
            their inputs would be regenerated (a different realization).
        instances: ``{node_id: {"v_init": volts}}`` from ``v_init.json``.
    """

    directory: Path
    nml: Path
    lems: Path
    input_spike_files: dict[str, Path] = field(default_factory=dict)
    missing_inputs: list[str] = field(default_factory=list)
    instances: dict[str, dict[str, float]] = field(default_factory=dict)

    def build(self, edges: bool = False) -> tuple[Any, Any, dict[str, dict[str, float]]]:
        """Parse the run and return ``(graph, config, instances)``.

        The configuration keeps the reference's length, step and seed, and
        sets ``input_spike_files`` so the network replays the recorded inputs.

        Args:
            edges: Passed to :class:`~neuroml2loihi.parsers.NMLParser`.
                ``False`` (default) stores connections as projection tables;
                ``True`` as networkx edges.
        """
        from neuroml2loihi.parsers import LEMSParser, NMLParser

        graph = NMLParser(self.nml, edges=edges).parse()
        config = LEMSParser(self.lems).parse()
        if self.input_spike_files:
            config.set_parameter(
                "input_spike_files", {pop: str(p) for pop, p in self.input_spike_files.items()}
            )
        config.set_parameter("reference_dir", str(self.directory))
        return graph, config, dict(self.instances)


#: ``presynapticPopulation`` of any projection element (raw bytes).
_PRE_POP = re.compile(rb'presynapticPopulation\s*=\s*"([^"]+)"')
#: Constructs the quick scan does not follow; their files get a full parse.
_NEEDS_FULL_PARSE = re.compile(rb"<(?:inputList|explicitInput|include)\b")
_SCAN_CHUNK = 1 << 24


def _scan_spike_source_populations(nml: Path) -> list[str] | None:
    """Spike-source populations with outgoing projections, without building the graph.

    Reads component and population definitions up to the first projection
    (``iterparse``, stopped early), then regex-scans the raw file for
    ``presynapticPopulation``. Returns ``None`` when the file uses something
    the scan does not follow (``inputList``, ``explicitInput``, ``include``)
    or a population's component is not defined before it.
    """
    import xml.etree.ElementTree as ET

    components: dict[str, str] = {}  # id -> tag, for elements defined before the network
    sources: list[str] = []
    depth = 0
    try:
        for event, elem in ET.iterparse(str(nml), events=("start", "end")):
            if event == "end":
                depth -= 1
                continue
            depth += 1
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag.endswith("rojection"):  # projection, continuous/electricalProjection
                break
            if depth == 2 and elem.get("id"):
                components[elem.get("id")] = tag
            elif tag == "population":
                comp = elem.get("component")
                if comp not in components:
                    return None
                if components[comp] in SPIKE_SOURCE_TAGS and elem.get("id"):
                    sources.append(elem.get("id"))
    except ET.ParseError:
        return None  # e.g. a truncated file: let the full parser report it
    if not sources:
        return []
    presynaptic: set[str] = set()
    tail = b""
    with open(nml, "rb") as f:
        while chunk := f.read(_SCAN_CHUNK):
            buf = tail + chunk
            if _NEEDS_FULL_PARSE.search(buf):
                return None
            presynaptic.update(m.group(1).decode() for m in _PRE_POP.finditer(buf))
            tail = buf[-1024:]
    return [pop for pop in sources if pop in presynaptic]


def _spike_source_populations(nml: Path) -> list[str]:
    """Spike-source populations whose recorded trains the run needs.

    A quick scan when possible: a full parse of Brunel N12500 (2 GB, 15.6M
    connections) took 2.5 min and ~3 GB, on top of the run's own parse.
    """
    pops = _scan_spike_source_populations(nml)
    if pops is not None:
        return pops

    from neuroml2loihi.parsers import NMLParser

    graph = NMLParser(nml).parse()
    pops = []
    for inp in graph.graph.get("inputs", []):
        if inp.get("component_type") in SPIKE_SOURCE_TAGS:
            pop = str(inp.get("input_id", "")).split("[")[0]
            if pop and pop not in pops:
                pops.append(pop)
    return pops


def _find_one(directory: Path, pattern: str, what: str) -> Path:
    matches = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not matches:
        raise ParseError(f"No {what} ({pattern}) in reference run {directory}")
    if len(matches) > 1:
        raise ParseError(
            f"Several {what} files in {directory}: {[m.name for m in matches]}; pass it explicitly"
        )
    return matches[0]


def _load_v_init(path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(path.read_text())
    instances: dict[str, dict[str, float]] = {}
    for pop, entry in data.items():
        values = entry.get("values_mv") if isinstance(entry, dict) else entry
        if values is None:
            continue
        for i, mv in enumerate(values):
            instances[f"{pop}[{i}]"] = {"v_init": float(mv) * 1e-3}
    return instances


def load_reference_run(
    directory: str | Path,
    nml: str | Path | None = None,
    lems: str | Path | None = None,
    allow_missing_inputs: bool = False,
) -> ReferenceRun:
    """Collect the files of a NEURON reference run.

    Args:
        directory: Reference run directory.
        nml: Network file (default: the single ``*.net.nml`` in ``directory``).
        lems: LEMS file (default: the single ``LEMS_*.xml`` in ``directory``).
        allow_missing_inputs: Accept spike-source populations without a
            recorded spike file (their inputs are regenerated, so the
            comparison is only statistical).

    Raises:
        ParseError: If files are missing or ambiguous.
    """
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ParseError(f"Reference run directory not found: {directory}")
    nml_path = Path(nml).expanduser() if nml else _find_one(directory, "*.net.nml", "network")
    lems_path = Path(lems).expanduser() if lems else _find_one(directory, "LEMS_*.xml", "LEMS")

    run = ReferenceRun(directory=directory, nml=nml_path, lems=lems_path)
    for pop in _spike_source_populations(nml_path):
        found = None
        for stem in (pop, *INPUT_FILE_ALIASES.get(pop, ())):
            for ext in INPUT_FILE_EXTENSIONS:
                candidate = directory / f"{stem}{ext}"
                if candidate.is_file():
                    found = candidate
                    break
            if found:
                break
        if found:
            run.input_spike_files[pop] = found
        else:
            run.missing_inputs.append(pop)
    if run.missing_inputs:
        msg = (
            f"No recorded input spikes for {run.missing_inputs} in {directory}; "
            "N2L would draw its own (different) Poisson realization"
        )
        if not allow_missing_inputs:
            raise ParseError(msg + " (pass allow_missing_inputs=True to accept this)")
        logger.warning(msg)

    v_init = directory / "v_init.json"
    if v_init.is_file():
        run.instances = _load_v_init(v_init)
    logger.info(
        "Reference run %s: network %s, inputs %s, %d initial voltages",
        directory.name,
        nml_path.name,
        {k: v.name for k, v in run.input_spike_files.items()},
        len(run.instances),
    )
    return run
