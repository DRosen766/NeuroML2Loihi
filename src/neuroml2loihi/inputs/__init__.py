"""External input sources for N2L networks (shared spike files)."""

from neuroml2loihi.inputs.spike_files import (
    SPIKE_FILE_FORMAT,
    attach_spike_files,
    load_time_id,
    sha256_file,
)

__all__ = ["SPIKE_FILE_FORMAT", "attach_spike_files", "load_time_id", "sha256_file"]
