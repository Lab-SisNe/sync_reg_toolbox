# Returns the kernel-smoothed population firing rate

"""
Kernel-smoothed population rate - user guide
============================================

Metric
    Population rate without bin boundaries: a Gaussian kernel of bandwidth
    h is centred on every spike and the curves are averaged over the N
    neurons,
        r_h(t) = 1/N sum_i sum_k K_h(t - t_ik),
        K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h).

Functions
    kernel_rate(trains, h, dt, t_start, t_end)
        (t_n, r_h), r_h sampled every dt

Example
    from measures.pop_rate_kernel import kernel_rate
    t_n, r = kernel_rate(trains, h=1e-3, dt=1e-4, t_start=0.2, t_end=2.0)

Notes
    trains is a list of spike-time arrays, one per neuron; N = len(trains),
    silent neurons included. Times, h and dt in seconds, r_h in Hz. h plays
    the role of the bin width: a rhythm of frequency f keeps a fraction
    exp(-(2 pi f h)^2 / 2) of its amplitude. Spikes outside
    [t_start, t_end) are ignored, so r_h drops within ~3h of the edges.
    dt is the sampling step of r_h; each spike is counted at the nearest
    sample, so take dt as the simulation step (spike times on its grid).
"""

import numpy as np


def kernel_rate(trains, h, dt, t_start, t_end):
    """Kernel-smoothed population rate r_h(t) (eq. 1.26), in Hz, of the
    neurons whose spike trains are in trains, with the Gaussian kernel
    K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h).

    h  : bandwidth, the standard deviation of the kernel (seconds)
    dt : sampling step of r_h (seconds), e.g. the simulation step

    r_h is evaluated on the grid t_n = t_start + n * dt in
    [t_start, t_end). Spikes outside [t_start, t_end) are ignored, so r_h
    drops near the edges (within ~3h of them). Returns (t_n, r_h).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    n_neurons = len(trains)
    n_steps = int(np.round((t_end - t_start) / dt))
    t_n = t_start + np.arange(n_steps) * dt

    # count the spikes of the population at each time step ...
    t = np.concatenate([np.asarray(ts, dtype=float) for ts in trains]
                       + [np.zeros(0)])
    n = np.round((t - t_start) / dt).astype(int)
    n = n[(n >= 0) & (n < n_steps)]
    counts = np.bincount(n, minlength=n_steps)

    # ... and the sum over spikes of K_h(t - t_ik) is the convolution of
    # these counts with K_h sampled on the grid (truncated at +-4h).
    # Gaussian kernel: K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h), the
    # normal density with zero mean and standard deviation h, so it has
    # unit area (see e.g. Shimazaki & Shinomoto 2010, J Comput Neurosci
    # 29:171-182, on kernel rate estimation)
    half = int(np.ceil(4 * h / dt))
    u = np.arange(-half, half + 1) * dt
    K = np.exp(-u**2 / (2 * h**2)) / (np.sqrt(2 * np.pi) * h)
    # the full convolution has half extra samples on each side, where the
    # kernel spills over t_start and t_end; drop them so r[n] is r_h(t_n)
    r = np.convolve(counts, K)[half:half + n_steps] / n_neurons
    return t_n, r
