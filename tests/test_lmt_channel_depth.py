"""Logger channel depth hook (needs lava-loihi; backend test)."""

import sys
import types

import pytest


def test_logger_channel_depth_hook(monkeypatch):
    import importlib.util

    if importlib.util.find_spec("lava.magma.core.model.c") is None:
        pytest.skip("processes.py needs lava-loihi")
    from types import SimpleNamespace

    from neuroml2loihi.backends.spike_logger import processes

    class Factory:
        def from_channel_map(self, channel_map, compile_config):
            return channel_map

    mod = types.ModuleType("cbf")
    mod.ChannelBuildersFactory = Factory
    monkeypatch.setitem(
        sys.modules, "lava.magma.compiler.subcompilers.channel_builders_factory", mod
    )
    processes.install_lmt_out_channel_depth()
    processes.install_lmt_out_channel_depth()  # idempotent

    log = processes.SpikeLogger(shape=(10,), capacity=8, flush_interval=4, num_steps=100)
    other = SimpleNamespace()
    pi = lambda: SimpleNamespace(size=64, name="p")  # noqa: E731
    mine = SimpleNamespace(src_process=log, src_port_initializer=pi(), dst_port_initializer=pi())
    theirs = SimpleNamespace(
        src_process=other, src_port_initializer=pi(), dst_port_initializer=pi()
    )
    Factory().from_channel_map([mine, theirs], {"n2l_lmt_out_channel_packets": 5000})
    assert mine.src_port_initializer.size == mine.dst_port_initializer.size == 5000
    assert theirs.src_port_initializer.size == theirs.dst_port_initializer.size == 64
