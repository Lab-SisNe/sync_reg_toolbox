# Returns the kernel-smoothed population firing rate

import numpy as np
from brian2 import second


def kernel_rate_monitor(spike_monitor, n_neurons, h, t_start, t_end):
    """Kernel-smoothed population rate r_h(t) (eq. 1.26), in Hz, of the
    cells in a SpikeMonitor, with the Gaussian kernel
    K_h(u) = exp(-u^2 / (2 h^2)) / (sqrt(2 pi) h).

    h : bandwidth, the standard deviation of the kernel (seconds)

    r_h is evaluated on the simulation time grid t_n = t_start + n * dt in
    [t_start, t_end). Spikes outside [t_start, t_end) are ignored, so r_h
    drops near the edges (within ~3h of them). Returns (t_n, r_h).
    """
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    dt = float(spike_monitor.clock.dt / second)
    n_steps = int(np.round((t_end - t_start) / dt))
    t_n = t_start + np.arange(n_steps) * dt

    # Brian spike times lie on the time grid, so count the spikes of the
    # population at each time step ...
    t = np.asarray(spike_monitor.t / second)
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


def kernel_rate(result, h, t_start=0.0, t_end=None):
    """Kernel-smoothed population rate (Hz) of each population, from the
    dict returned by run_brunel.

    h : bandwidth of the Gaussian kernel (seconds)

    t_end defaults to the end of the simulation (from the rate monitor).
    Returns (t_n, r_E, r_I).
    """
    if t_end is None:
        rm = result['rateE']
        t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    t_n, r_E = kernel_rate_monitor(result['spE'], result['NE'], h,
                                   t_start, t_end)
    _, r_I = kernel_rate_monitor(result['spI'], result['NI'], h,
                                 t_start, t_end)
    return t_n, r_E, r_I
