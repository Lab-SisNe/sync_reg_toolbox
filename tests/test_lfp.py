# Simple examples of measures/LFP.py on the Brunel network, with checks, and
# a figure of each LFP proxy next to its power spectral density.
#
# Run from the repository root:
#   python tests/test_lfp.py

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.LFP import lfp_proxy, lfp_rate_proxy, synaptic_currents
from measures.PSD import psd
from network.run_brunel import run_brunel

T_START = 0.2               # s, initial transient discarded

result = run_brunel()


# --- 1. Synaptic currents into a sample of 1000 neurons -------------------

I_E, I_I, dt = synaptic_currents(result, n_sample=1000, seed=0)
k0 = int(T_START / dt)

# known answer: mean current = coupling x number of inputs x input rate
N = result['NE'] + result['NI']
ts = np.concatenate([result['spE'].t / second, result['spI'].t / second])
rate = np.sum(ts >= T_START) / N / (len(I_E) * dt - T_START)    # Hz
J = 0.1                                                          # mV
expected_E = J * 0.1 * result['NE'] * rate / 1000                # mV/ms
expected_I = -result['g'] * J * 0.1 * result['NI'] * rate / 1000
print(f"mean I_E: {I_E[k0:].mean():.2f} mV/ms (expected {expected_E:.2f})")
print(f"mean I_I: {I_I[k0:].mean():.2f} mV/ms (expected {expected_I:.2f})")
assert abs(I_E[k0:].mean() / expected_E - 1) < 0.05
assert abs(I_I[k0:].mean() / expected_I - 1) < 0.05


# --- 2. The LFP proxy for different weights -------------------------------

L_net, dt = lfp_proxy(result, w_E=1, w_I=1, n_sample=1000, seed=0)
L_abs, dt = lfp_proxy(result, w_E=1, w_I=-1, n_sample=1000, seed=0)
assert np.allclose(L_net, I_E + I_I)        # same sample (same seed)
assert np.allclose(L_abs, I_E - I_I)


# --- 3. Gaussian-smoothed population rate ---------------------------------

L_rate, dt = lfp_rate_proxy(result, sigma=1e-3)


# --- Figure ---------------------------------------------------------------

proxies = [(L_net, 'w_E = 1, w_I = 1 (net input, E − |I|)', 'mV/ms'),
           (L_abs, 'w_E = 1, w_I = −1 (|E| + |I|)', 'mV/ms'),
           (L_rate, 'Gaussian-smoothed rate (σ = 1 ms)', 'Hz')]

fig, axes = plt.subplots(len(proxies), 2, figsize=(11, 2.6 * len(proxies)),
                         gridspec_kw=dict(width_ratios=[2, 1]))
t = np.arange(len(L_net)) * dt
show = (t >= T_START) & (t < T_START + 0.1)
for (ax_trace, ax_psd), (L, title, unit) in zip(axes, proxies):
    ax_trace.plot(t[show] * 1e3, L[show])
    ax_trace.set_title(title, loc='left')
    ax_trace.set_xlabel('time (ms)')
    ax_trace.set_ylabel(unit)

    # Welch PSD after the transient, 0.4 s segments (2.5 Hz resolution)
    f, S = psd(L[k0:], dt, segment_length=0.4)
    keep = f < 500
    ax_psd.semilogy(f[keep], S[keep])
    ax_psd.set_title(f'PSD (peak {f[np.argmax(S)]:.0f} Hz)', loc='left')
    ax_psd.set_xlabel('frequency (Hz)')
    ax_psd.set_ylabel(f'({unit})²/Hz')

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'lfp_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
