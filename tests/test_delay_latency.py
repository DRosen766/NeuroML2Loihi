"""Lava ``DelaySparse`` spike-to-voltage latency.

The recurrent delay offset in the built-ins is derived, not fitted:
NEURON's latency is ``D + 2`` and Lava's ``DelaySparse(k)`` gives ``k + 1``,
so ``k = D + 1``. This pins the Lava half on the CPU simulator: a spike at
step ``s`` first changes the postsynaptic voltage at step ``s + k + 1``.
"""

import numpy as np
import pytest

pytest.importorskip("lava.proc.sparse.process")

from lava.magma.core.run_conditions import RunSteps  # noqa: E402
from lava.magma.core.run_configs import Loihi2SimCfg  # noqa: E402
from lava.proc.lif.process import LIF  # noqa: E402
from lava.proc.monitor.process import Monitor  # noqa: E402
from lava.proc.sparse.process import DelaySparse  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402

from neuroml2loihi.mappings.builtins import (  # noqa: E402
    DELAY_SYNAPSE_RECURRENT_OFFSET,
    LAVA_DELAY_SPARSE_LATENCY,
    NEURON_SPIKE_TO_V_LATENCY,
)

NUM_STEPS = 20


def _first_latency(k: int) -> int:
    """Steps from the first presynaptic spike to the first postsynaptic v change."""
    # Pre fires on its first step (bias above threshold); post never fires and
    # takes its input straight into v (du = 1, dv = 0, no bias).
    pre = LIF(shape=(1,), du=0, dv=0, bias_mant=2.0, vth=1.0)
    syn = DelaySparse(
        weights=csr_matrix(np.array([[1.0]])),
        delays=csr_matrix(np.array([[k]])),
        max_delay=max(k, 1),
    )
    post = LIF(shape=(1,), du=1, dv=0, bias_mant=0.0, vth=1e9)
    pre.s_out.connect(syn.s_in)
    syn.a_out.connect(post.a_in)

    spikes = Monitor()
    volts = Monitor()
    spikes.probe(target=pre.s_out, num_steps=NUM_STEPS)
    volts.probe(target=post.v, num_steps=NUM_STEPS)
    try:
        pre.run(
            condition=RunSteps(num_steps=NUM_STEPS),
            run_cfg=Loihi2SimCfg(select_tag="floating_pt"),
        )
        s = np.asarray(spikes.get_data()[pre.name]["s_out"]).ravel()
        v = np.asarray(volts.get_data()[post.name]["v"]).ravel()
    finally:
        pre.stop()

    spike_step = int(np.flatnonzero(s > 0)[0])
    change_step = int(np.flatnonzero(v != 0)[0])
    return change_step - spike_step


@pytest.mark.parametrize("k", [0, 1, 5])
def test_delay_sparse_latency_is_k_plus_one(k):
    assert _first_latency(k) == k + LAVA_DELAY_SPARSE_LATENCY == k + 1


def test_recurrent_offset_equates_neuron_and_lava_latency():
    # k = D + offset must give k + 1 == D + 2 for every D.
    for d in (1, 20, 60):
        k = d + DELAY_SYNAPSE_RECURRENT_OFFSET
        assert k + LAVA_DELAY_SPARSE_LATENCY == d + NEURON_SPIKE_TO_V_LATENCY
