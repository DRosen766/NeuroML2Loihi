"""Shared spike-file input.

N2L, NEURON CPU and CoreNEURON GPU must see *identical* stochastic input. The
NEURON reference records its Poisson trains with ``-recordInputs`` as TIME_ID
files (``<pop>.input_spikes``: ``time_s<TAB>source_index`` per line, no
header, written with ``"%s"`` of ``t / 1000``). This module reads them and
attaches the spike times to the matching graph inputs, so the network replays
exactly those spikes instead of drawing its own.

Mapping rule: source ``k`` of file population ``POP`` drives the graph input
whose ``input_id`` is ``"POP[k]"`` (the parser names spike-source inputs after
their source node). Spike times are quantized during network assembly with
the single N2L rule, round to nearest plus the input's delay steps; see
:func:`neuroml2loihi.mappings.builtins.quantize_steps`.
"""

from __future__ import annotations

import hashlib
import logging
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from neuroml2loihi.exceptions import ParseError

logger = logging.getLogger(__name__)

__all__ = ["attach_spike_files", "load_time_id", "sha256_file", "SPIKE_FILE_FORMAT"]

#: The only supported format: NEURON/jNeuroML ``EventOutputFile format="TIME_ID"``.
SPIKE_FILE_FORMAT = "TIME_ID"

#: Quantization rule recorded in metadata.
QUANTIZATION_RULE = "rint(t / dt) + max(1, rint(delay / dt)) + synapse input lag"


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_time_id(path: str | Path) -> dict[int, np.ndarray]:
    """Read a TIME_ID spike file.

    Args:
        path: File with one ``time_s<TAB>source_index`` pair per line (any
            whitespace; ``#`` comment lines are ignored). An empty file means
            no spikes.

    Returns:
        ``{source_index: sorted spike times in seconds}``.

    Raises:
        ParseError: If the file is missing or not two numeric columns with
            integer source indices.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise ParseError(f"Spike file not found: {path}")
    if path.stat().st_size == 0:
        return {}
    # Two passes over the file in chunks, a counting sort by source: pass 1
    # counts spikes per source, pass 2 writes each time straight into its
    # source's slice of one float64 array. Peak memory is that array (8 bytes
    # per spike) plus one chunk; np.loadtxt of the whole file plus an argsort
    # held ~50 bytes per spike (a 10 s Brunel N1215 trial: 120M spikes, > 6 GB).
    counts = np.zeros(0, dtype=np.int64)
    for _, ids in _time_id_chunks(path):
        counts = _grow(counts, int(ids.max()) + 1)
        counts[: int(ids.max()) + 1] += np.bincount(ids)
    total = int(counts.sum())
    if total == 0:
        return {}
    offsets = np.concatenate(([0], np.cumsum(counts)))
    out = np.empty(total, dtype=np.float64)
    cursor = offsets[:-1].copy()
    for times, ids in _time_id_chunks(path):
        order = np.argsort(ids, kind="stable")
        ids_s = ids[order]
        rank = np.arange(ids_s.size) - np.searchsorted(ids_s, ids_s, side="left")
        out[cursor[ids_s] + rank] = times[order]
        cursor[: int(ids_s[-1]) + 1] += np.bincount(ids_s)
    trains = {}
    for k in np.flatnonzero(counts):
        part = out[offsets[k] : offsets[k + 1]]
        part.sort()
        trains[int(k)] = part
    return trains


#: Bytes of text parsed per chunk by load_time_id (~0.5M spikes; ~60 MB of temporaries).
_CHUNK_BYTES = 8 << 20


def _grow(counts: np.ndarray, size: int) -> np.ndarray:
    if size <= counts.size:
        return counts
    grown = np.zeros(size, dtype=np.int64)
    grown[: counts.size] = counts
    return grown


def _time_id_chunks(path: Path):
    """Yield ``(times float64, source ids int64)`` per chunk of a TIME_ID file,
    validated as load_time_id requires."""
    with open(path, "rb") as f:
        rest = b""
        while True:
            block = f.read(_CHUNK_BYTES)
            buf = rest + block
            if not block:
                rest = b""
            else:
                cut = buf.rfind(b"\n") + 1
                buf, rest = buf[:cut], buf[cut:]
            if b"#" in buf:  # comments, as np.loadtxt(comments="#")
                buf = b"\n".join(line.split(b"#", 1)[0] for line in buf.split(b"\n"))
            if buf.strip():
                yield _parse_time_id(path, buf)
            if not block:
                return


def _parse_time_id(path: Path, buf: bytes) -> tuple[np.ndarray, np.ndarray]:
    text = buf.decode("ascii", errors="replace")
    # sep=" " splits on any whitespace (tabs, newlines). On a non-number, older
    # numpy stops parsing (with a DeprecationWarning), which the row count below
    # then catches; newer numpy raises ValueError instead.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            values = np.fromstring(text, dtype=np.float64, sep=" ")
    except ValueError as e:
        raise ParseError(
            f"{path}: not a TIME_ID file (expected 2 numeric columns, time_s<TAB>source_index)"
        ) from e
    # Two values per non-blank line. Counting newlines is the fast path; blank
    # lines only make it disagree, and then the exact count decides.
    lines = text.count("\n") + (not text.endswith("\n"))
    if values.size != 2 * lines and values.size != 2 * _nonblank(text):
        raise ParseError(
            f"{path}: not a TIME_ID file (expected 2 numeric columns, time_s<TAB>source_index)"
        )
    times, ids = values[0::2], values[1::2]
    if not np.all(np.equal(np.mod(ids, 1), 0)):
        raise ParseError(
            f"{path}: column 2 must hold integer source indices (is this a "
            "'neuron<TAB>time' file? only TIME_ID is supported)"
        )
    if np.any(ids < 0):
        raise ParseError(f"{path}: negative source indices")
    if np.any(times < 0):
        raise ParseError(f"{path}: negative spike times")
    return times, ids.astype(np.int64)


def _nonblank(text: str) -> int:
    return sum(1 for line in text.split("\n") if line.strip())


def attach_spike_files(graph: Any, files: Mapping[str, str | Path]) -> list[dict[str, Any]]:
    """Attach recorded spike trains to the graph's spike-source inputs.

    Sets ``spike_times`` (seconds) on every input whose ``input_id`` is
    ``"POP[k]"`` for a population ``POP`` in ``files``. During assembly the
    network replays these spikes instead of calling the component's
    generator.

    Args:
        graph: Parsed NeuroML graph (``graph.graph["inputs"]`` is updated in place).
        files: ``{population_id: path}``.

    Returns:
        One provenance record per file (path, sha256, format, spikes, sources).

    Raises:
        ParseError: If a population has no inputs, or the file names a source
            index that has no matching input.
    """
    inputs = graph.graph.get("inputs") or []
    records: list[dict[str, Any]] = []
    for pop, path in files.items():
        path = Path(path).expanduser().resolve()
        trains = load_time_id(path)
        by_source: dict[int, list[dict[str, Any]]] = {}
        for inp in inputs:
            input_id = str(inp.get("input_id", ""))
            if input_id.startswith(f"{pop}[") and input_id.endswith("]"):
                try:
                    k = int(input_id[len(pop) + 1 : -1])
                except ValueError:
                    continue
                by_source.setdefault(k, []).append(inp)
        if not by_source:
            raise ParseError(
                f"No inputs from spike-source population '{pop}' in the network "
                f"(spike file {path}); is '{pop}' a spikeArray/SpikeSourcePoisson population?"
            )
        unknown = sorted(set(trains) - set(by_source))
        if unknown:
            raise ParseError(
                f"{path}: source index(es) {unknown[:5]} have no matching input "
                f"'{pop}[k]' (population has {len(by_source)} sources); the file "
                "must come from the same network as the .net.nml"
            )
        silent = sorted(set(by_source) - set(trains))
        if silent:
            logger.info(
                "%s: %d of %d sources of '%s' have no spikes in the file",
                path.name,
                len(silent),
                len(by_source),
                pop,
            )
        spikes = 0
        for k, entries in by_source.items():
            times = trains.get(k, np.zeros(0))
            spikes += int(times.size)
            for inp in entries:
                inp["spike_times"] = times  # ndarray: 37.5M spikes as lists took > 1 GB
                inp["spike_file"] = str(path)
        records.append(
            {
                "population": pop,
                "path": str(path),
                "sha256": sha256_file(path),
                "format": SPIKE_FILE_FORMAT,
                "rule": QUANTIZATION_RULE,
                "spikes": spikes,
                "sources": len(by_source),
                "sources_with_spikes": len(trains),
            }
        )
        logger.info(
            "Attached %d spikes from %s to %d '%s' sources", spikes, path.name, len(by_source), pop
        )
    return records
