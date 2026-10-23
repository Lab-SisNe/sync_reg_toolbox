# sync_reg_measures

Python implementations of measures of **regularity** and **synchrony** in
spiking neural networks, applied to the sparsely connected excitatory–
inhibitory network of Brunel (2000) simulated with
[Brian 2](https://brian2.readthedocs.io).

The measures follow a hierarchy of five levels of description: single
neurons, pairs of spike trains, time-resolved spike-train dissimilarity,
population and cross-level activity, and continuous population signals.
Each module states the equations it implements; several modules start with a
user tutorial (`help(measures.PLV)`, `help(measures.LFP)`,
`help(measures.coherence)`).

## Setup

The code needs Python 3.12 with Brian 2, NumPy, SciPy and Matplotlib. A C++
compiler is optional but makes Brian 2 much faster (without one it falls
back to slower NumPy code generation).

With [micromamba](https://mamba.readthedocs.io) (no root access needed),
from the repository root:

```bash
micromamba create -p ./.micromamba -c conda-forge python=3.12 brian2 numpy scipy matplotlib ipykernel cxx-compiler
```

Run scripts inside the environment, so that Brian 2 finds the compiler:

```bash
micromamba run -p ./.micromamba python tests/test_plv.py
```

or activate it first with `micromamba activate ./.micromamba`. Run all
scripts **from the repository root**, so that `network` and `measures` can
be imported.

For Jupyter, register the environment as a kernel:

```bash
micromamba run -p ./.micromamba python -m ipykernel install --user --name sync_reg_measures
```

## Repository layout

```
network/run_brunel.py   Brunel network in Brian 2, and the four classical regimes
measures/               one module per measure (or family of measures)
tests/                  example scripts with known answers; figures go to tests/output/
figures/                notebooks for the manuscript figures
```

## Quick start

```python
import numpy as np
from network.run_brunel import run_brunel, REGIMES
from measures.FR import firing_rate
from measures.ISI_CV import isi_cv
from measures.PLV import plv

result = run_brunel(**REGIMES['AI'])           # g = 5, eta = 2, 2 s, N = 12500

rate_E, rate_I = firing_rate(result, t_start=0.2)    # Hz, transient dropped
cv_E, cv_I = isi_cv(result, t_start=0.2)             # one value per neuron
plv_i = plv(result, freq_band=(80, 140), t_start=0.2)  # PLV per neuron

print(rate_E, np.nanmean(cv_E), np.nanmean(plv_i))
```

## The network

`run_brunel(g=5.0, N=12500, eta=2.0, simtime=2*second, epsilon=0.1,
J=0.1*mV, D=1.5*ms, n_seed=12345, synapse='delta', tau_syn_E=2*ms,
tau_syn_I=2*ms)` simulates N = N_E + N_I leaky integrate-and-fire neurons
(80% excitatory) with Bernoulli random connectivity (probability epsilon),
transmission delay D, inhibition g, and external Poisson drive
eta = nu_ext / nu_thr.

- `synapse='delta'` (default) is Brunel's original model: each input spike
  makes the membrane potential jump by J (or −gJ).
- `synapse='exponential'` uses current-based synapses that decay with
  `tau_syn_E` / `tau_syn_I`, normalized so that one spike has the same total
  effect on the membrane potential as in the delta model.
- `REGIMES` holds (g, eta) for the regimes of Brunel (2000), Fig. 8:
  `'SR'` (3, 2), `'SI_fast'` (6, 4), `'AI'` (5, 2), `'SI_slow'` (4.5, 0.9).

It returns a dict with the spike monitors (`spE`, `spI`), population-rate
monitors (`rateE`, `rateI`), synapses (`S_E`, `S_I`), and the parameters.
All spikes are recorded; membrane potentials are not.

## Measures

Conventions: times are in seconds and frequencies in Hz (plain floats);
`t_start` discards an initial transient; functions named `*_monitor` work
on any Brian `SpikeMonitor` (or an object with `.i` and `.t`), and the
functions taking `result` work on the dict returned by `run_brunel`.
Measures that are undefined for a neuron (e.g. fewer than 3 spikes) return
NaN, so summarize with `np.nanmean` / `np.nanmedian`.

| Level | Measure | Module | Main functions |
|---|---|---|---|
| (i) single neuron | Firing rate | `FR.py` | `firing_rate`, `mean_rate_monitor` |
| | ISI distribution (pooled per population) | `ISI_hist.py` | `isi_histogram`, `pooled_isi_monitor` |
| | CV of interspike intervals | `ISI_CV.py` | `isi_cv`, `isi_cv_monitor` |
| | Local coefficient of variation CV₂ | `CV2.py` | `cv2`, `cv2_monitor` |
| | Local variation L_V | `LV.py` | `lv`, `lv_monitor` |
| (ii) pairwise | Cross-correlogram R_ij(τ) | `cross_correlation.py` | `cross_correlogram`, `cross_correlogram_monitor`, `cross_correlogram_pair` |
| | Binned Pearson correlation | `pearson.py` | `pearson`, `pearson_monitor` |
| | Spike-time tiling coefficient | `STTC.py` | `sttc`, `sttc_monitor`, `sttc_pair` |
| | Victor–Purpura distance | `victor_purpura.py` | `victor_purpura`, `victor_purpura_monitor`, `victor_purpura_pair` |
| | van Rossum distance | `van_rossum.py` | `van_rossum`, `van_rossum_monitor`, `van_rossum_pair` |
| (iii) time-resolved | ISI-distance (profile and time average) | `spike_distances.py` | `isi_distance`, `isi_distance_pair`, `isi_profile` |
| | SPIKE-distance (profile and time average) | `spike_distances.py` | `spike_distance`, `spike_distance_pair`, `spike_profile` |
| (iv) population / cross-level | Binned population rate | `pop_rate.py` | `binned_rate` |
| | Kernel-smoothed population rate (Gaussian) | `pop_rate_kernel.py` | `kernel_rate`, `kernel_rate_monitor` |
| | Synchrony index χ | `synchrony.py` | `synchrony_index`, `synchrony_index_monitor`, `synchrony_index_signals` |
| | Autocovariance and oscillation period | `autocovariance.py` | `autocovariance`, `oscillation_period` |
| | Power spectral density (Welch, multitaper) | `PSD.py` | `psd`, `multitaper_psd` |
| | Dominant oscillation frequency f_peak | `PSD.py` | `peak_frequency` |
| | Spectral entropy | `spectral_entropy.py` | `spectral_entropy` |
| | Spike-to-population PLV | `PLV.py` | `plv`, `plv_monitor` |
| (v) continuous signals | LFP proxy (filtered spikes, synaptic currents, smoothed rate) | `LFP.py` | `phenomenological_lfp`, `lfp_proxy`, `lfp_rate_proxy` |
| | Coherence and cross-spectrum | `coherence.py` | `coherence`, `cross_spectrum` |
| | Continuous-signal PLV | `PLV.py` | `plv_signal_pair`, `plv_signals` |

The single-neuron, pairwise and time-resolved functions taking `result`
return separate values for the E and I populations; the PLV functions treat
the network as a single population.

### Not implemented yet

- (i) Fano factor F(w)
- Optional recording of membrane potentials in `run_brunel` (to compute χ
  from membrane potentials with `synchrony_index_signals`)

## Examples and checks

Each script in `tests/` runs the functions on signals with known answers,
checks the results with `assert`, and saves a figure to `tests/output/`:

```bash
micromamba run -p ./.micromamba python tests/test_plv.py        # spike and continuous PLV
micromamba run -p ./.micromamba python tests/test_coherence.py  # coherence
micromamba run -p ./.micromamba python tests/test_psd.py        # Welch vs multitaper, f_peak
micromamba run -p ./.micromamba python tests/test_autocovariance.py   # autocovariance, period
micromamba run -p ./.micromamba python tests/test_cross_correlation.py  # cross-correlograms
micromamba run -p ./.micromamba python tests/test_synchrony.py   # synchrony index
micromamba run -p ./.micromamba python tests/test_spike_distances.py  # VP, van Rossum, ISI-, SPIKE-distance
micromamba run -p ./.micromamba python tests/lfp_proxy.py       # LFP proxy in the four regimes
micromamba run -p ./.micromamba python tests/lfp_proxy.py SI_fast   # one regime
```

Each network simulation takes about a minute. In every script except
`lfp_proxy.py`, set `RUN_NETWORK = False` at the top to run only the
synthetic examples.
`test_spike_distances.py` also compares the ISI- and SPIKE-distances with
[PySpike](https://github.com/mariomulansky/PySpike) when it is installed
(it is optional and not needed otherwise).

## References

- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory
  and inhibitory spiking neurons. *J. Comput. Neurosci.* 8, 183–208.
- Stimberg, M., Brette, R., Goodman, D. F. M. (2019). Brian 2, an intuitive
  and efficient neural simulator. *eLife* 8, e47314.
