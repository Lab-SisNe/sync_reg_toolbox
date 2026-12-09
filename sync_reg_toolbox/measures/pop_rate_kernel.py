"""
Kernel-smoothed population rate - user guide
============================================

Metric
    Population rate without bins: a Gaussian kernel of bandwidth h is
    centred on every spike, and the curves are averaged over the N neurons,
        r_h(t) = 1/N sum_i sum_k K_h(t - t_ik),
        K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h).

Computation
    r_h is sampled every dt: the spikes of the population are counted at
    the nearest sample, and the counts are convolved with K_h sampled
    every dt and cut at |u| <= 4h (which drops 6e-5 of its area). This is
    exact for spike times on the grid of step dt.

Functions
    kernel_rate(trains, h, dt, t_start, t_end)
        (t_n, r_h), r_h sampled every dt

Example
    from sync_reg_toolbox.measures.pop_rate_kernel import kernel_rate
    t_n, r = kernel_rate(trains, h=1e-3, dt=1e-4, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron; N = len(trains),
    silent neurons included. Times, h and dt in seconds, r_h in Hz. h plays
    the role of the bin width: a rhythm of frequency f keeps a fraction
    exp(-(2 pi f h)^2 / 2) of its amplitude. Spikes outside [t_start, t_end)
    are ignored, so r_h drops within about 3h of the edges. Take dt as the
    simulation step.
"""

import numpy as np

from sync_reg_toolbox.helpers.signals import gaussian_kernel
from sync_reg_toolbox.helpers.trains import flatten


def kernel_rate(trains, h, dt, t_start, t_end):
    """r_h(t_n) (Hz) of a population at t_n = t_start + n dt in
    [t_start, t_end), with the Gaussian kernel of standard deviation h (s).
    Returns (t_n, r_h)."""
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_steps = int(np.round((t_end - t_start) / dt))
    t_n = t_start + np.arange(n_steps) * dt

    # spikes of the population at each sample ...
    _, t = flatten(trains)
    n = np.round((t - t_start) / dt).astype(int)
    counts = np.bincount(n[(n >= 0) & (n < n_steps)], minlength=n_steps)

    # ... convolved with K_h; the full convolution has `half` extra samples
    # on each side, where the kernel spills over the edges
    K = gaussian_kernel(h, dt)
    half = (len(K) - 1) // 2
    r = np.convolve(counts, K)[half:half + n_steps] / len(trains)
    return t_n, r
