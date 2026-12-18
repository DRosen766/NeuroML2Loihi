# Brunel2000exp_N25 NEURON reference (first 20 ms)

The NEURON CPU reference run `simulations/brunel2000exp_sizes_cpu_randconn/seed_0/dur_300ms/amp_0pA/model_Brunel2000exp_N25` (input seed 0, network seed 5000, dt 0.025 ms), cut to its first 20 ms:

- `Brunel2000exp_N25.net.nml` and `v_init.json`: the run's own network and initial voltages, unmodified.
- `LEMS_Brunel2000exp_N25.xml`: the run's `LEMS_c302.xml` with `length` set to 20 ms.
- `expoisson.input_spikes`, `inpoisson.input_spikes`: the recorded Poisson inputs (TIME_ID), spikes with t < 20 ms.
- `E_net_v.dat`, `I_net_v.dat`, `E_net.spikes`, `I_net.spikes`: NEURON outputs over the same window.

These files are used by `tests/test_brunel_replay.py`.
