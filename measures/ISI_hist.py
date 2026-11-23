# Returns the interspike intervals of a cell and the pooled ISI histogram
# of each population

"""
Interspike-interval (ISI) distribution - user guide
===================================================

Metric
    The interspike intervals I_k = t_(k+1) - t_k of a neuron and their
    histogram, the first diagnostic of firing regularity: narrow = clock-
    like, exponential = Poisson, heavy tail or excess of short intervals =
    bursts or slow rate changes.

Functions
    neuron_isis_monitor(spike_monitor, neuron, t_start=0.0, t_end=None,
                        dt=None)
        ISIs (s) of one neuron, for its own histogram
    pooled_isi_monitor(spike_monitor, t_start=0.0, t_end=None, dt=None)
        ISIs of all neurons of a SpikeMonitor, pooled in one array
    isi_bins(isi, bin_size, dt=None)
        bin index of every ISI
    isi_histogram_monitor(spike_monitor, bin_size, t_start=0.0,
                          max_isi=None, t_end=None, dt=None)
        (edges, counts) of the pooled ISI histogram
    isi_histogram(result, bin_size, t_start=0.0, max_isi=None, t_end=None,
                  dt=None)
        (edges, h_E, h_I) from the dict returned by run_brunel, with common
        bins for both populations

Example
    from measures.ISI_hist import isi_histogram, neuron_isis_monitor
    edges, h_E, h_I = isi_histogram(result, bin_size=1e-3, t_start=0.2,
                                    dt=1e-4)
    isi = neuron_isis_monitor(result['spE'], neuron=0, t_start=0.2)

Notes
    Times, bin_size and dt in seconds. Intervals are only taken between
    consecutive spikes of the same neuron. The pooled histogram mixes
    neurons with different rates, so it is broader than the histogram of a
    typical neuron.

    Bins are [m bin_size, (m + 1) bin_size). Simulators record spike times
    on a grid of step dt (0.1 ms by default in Brian 2), so every ISI is a
    whole number of steps. When bin_size is a multiple of dt, many ISIs lie
    exactly on a bin edge, and the float difference of two spike times
    falls slightly below or above the edge depending on rounding. Pass dt
    to bin the ISIs in whole steps, which is exact; the window [t_start,
    t_end) is then also selected in whole steps (see time_grid). Without
    dt, an ISI within 1e-8 bins below an edge is put in the upper bin; on
    grid data both give the same counts.

    Leave dt out for spike times that are not on a grid (continuous
    times, or jittered or recorded data): with dt, such times raise a
    ValueError.
"""

import numpy as np
from brian2 import second

from time_grid import grid_bins, in_window


def neuron_isis_monitor(spike_monitor, neuron, t_start=0.0, t_end=None,
                        dt=None):
    """Interspike intervals I_k = t_(k+1) - t_k (eq. 1.8), in seconds, of
    one neuron of a SpikeMonitor, using its spikes in [t_start, t_end)
    (t_end=None means up to the last spike).
    """
    t = np.asarray(spike_monitor.t / second)[np.asarray(spike_monitor.i)
                                             == neuron]
    keep = in_window(t, t_start, t_end, dt)
    return np.diff(np.sort(t[keep]))


def pooled_isi_monitor(spike_monitor, t_start=0.0, t_end=None, dt=None):
    """All interspike intervals I_ik = t_{i,k+1} - t_ik (eq. 1.8), in
    seconds, of the cells in a SpikeMonitor, pooled into a single array.

    Intervals are only taken between consecutive spikes of the same
    neuron. Only spikes in [t_start, t_end) (seconds) are used; t_end=None
    means up to the last spike.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = in_window(t, t_start, t_end, dt)
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    # consecutive spikes of the same neuron give one ISI each
    same = idx[1:] == idx[:-1]
    return np.diff(t)[same]


def isi_bins(isi, bin_size, dt=None):
    """Bin index m of every ISI, for bins [m bin_size, (m + 1) bin_size).

    With dt, the ISIs must be whole numbers of steps dt and bin_size a
    multiple of dt; the index is then computed in whole steps, exactly.
    Without dt, an ISI within 1e-8 bins below an edge is put in the upper
    bin, so float rounding cannot move an ISI on an edge to the bin below
    (see the module notes).
    """
    isi = np.asarray(isi, dtype=float)
    if dt is None:
        return np.floor(isi / bin_size + 1e-8).astype(int)
    return grid_bins(isi, 0.0, bin_size, dt)


def isi_histogram_monitor(spike_monitor, bin_size, t_start=0.0, max_isi=None,
                          t_end=None, dt=None):
    """Pooled ISI histogram (counts) of the cells in a SpikeMonitor.

    bin_size : bin width (seconds); bins are [m bin_size, (m + 1) bin_size)
    max_isi  : upper edge of the histogram (seconds), rounded up to a whole
               bin; ISIs beyond the last edge are left out of the counts.
               Defaults to the last bin that holds an ISI.
    dt       : step of the grid of the spike times (seconds), optional;
               see isi_bins

    Spikes in [t_start, t_end) are used (see pooled_isi_monitor).
    Returns (edges, counts), with len(edges) == len(counts) + 1.
    """
    isi = pooled_isi_monitor(spike_monitor, t_start, t_end, dt)
    m = isi_bins(isi, bin_size, dt)
    if max_isi is None:
        n_bins = int(m.max()) + 1 if m.size else 1
    else:
        n_bins = max(int(np.ceil(max_isi / bin_size - 1e-8)), 1)
    edges = np.arange(n_bins + 1) * bin_size
    counts = np.bincount(m[m < n_bins], minlength=n_bins)
    return edges, counts


def isi_histogram(result, bin_size, t_start=0.0, max_isi=None, t_end=None,
                  dt=None):
    """Pooled ISI histogram per population, from the dict returned by
    run_brunel.

    max_isi defaults to the longest ISI of either population, so both
    histograms share the same bins. dt: step of the spike-time grid (the
    simulation step), optional. Returns (edges, h_E, h_I).
    """
    if max_isi is None:
        isi_E = pooled_isi_monitor(result['spE'], t_start, t_end, dt)
        isi_I = pooled_isi_monitor(result['spI'], t_start, t_end, dt)
        m = np.concatenate([isi_bins(isi_E, bin_size, dt),
                            isi_bins(isi_I, bin_size, dt)])
        max_isi = (int(m.max()) + 1 if m.size else 1) * bin_size
    edges, h_E = isi_histogram_monitor(result['spE'], bin_size, t_start,
                                       max_isi, t_end, dt)
    _, h_I = isi_histogram_monitor(result['spI'], bin_size, t_start,
                                   max_isi, t_end, dt)
    return edges, h_E, h_I
