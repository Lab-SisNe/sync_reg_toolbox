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
    neuron_isis_monitor(spike_monitor, neuron, t_start=0.0, t_end=None)
        ISIs (s) of one neuron, for its own histogram
    pooled_isi_monitor(spike_monitor, t_start=0.0, t_end=None)
        ISIs of all neurons of a SpikeMonitor, pooled in one array
    isi_histogram_monitor(spike_monitor, bin_size, t_start=0.0,
                          max_isi=None, t_end=None)
        (edges, counts) of the pooled ISI histogram
    isi_histogram(result, bin_size, t_start=0.0, max_isi=None, t_end=None)
        (edges, h_E, h_I) from the dict returned by run_brunel, with common
        bins for both populations

Example
    from measures.ISI_hist import isi_histogram, neuron_isis_monitor
    edges, h_E, h_I = isi_histogram(result, bin_size=1e-3, t_start=0.2)
    isi = neuron_isis_monitor(result['spE'], neuron=0, t_start=0.2)

Notes
    Times in seconds. Intervals are only taken between consecutive spikes
    of the same neuron. The pooled histogram mixes neurons with different
    rates, so it is broader than the histogram of a typical neuron.
"""

import numpy as np
from brian2 import second


def neuron_isis_monitor(spike_monitor, neuron, t_start=0.0, t_end=None):
    """Interspike intervals I_k = t_(k+1) - t_k (eq. 1.8), in seconds, of
    one neuron of a SpikeMonitor, using its spikes in [t_start, t_end)
    (t_end=None means up to the last spike).
    """
    t = np.asarray(spike_monitor.t / second)[np.asarray(spike_monitor.i)
                                             == neuron]
    keep = t >= t_start
    if t_end is not None:
        keep &= t < t_end
    return np.diff(np.sort(t[keep]))


def pooled_isi_monitor(spike_monitor, t_start=0.0, t_end=None):
    """All interspike intervals I_ik = t_{i,k+1} - t_ik (eq. 1.8), in
    seconds, of the cells in a SpikeMonitor, pooled into a single array.

    Intervals are only taken between consecutive spikes of the same
    neuron. Only spikes in [t_start, t_end) (seconds) are used; t_end=None
    means up to the last spike.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = t >= t_start
    if t_end is not None:
        keep &= t < t_end
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    # consecutive spikes of the same neuron give one ISI each
    same = idx[1:] == idx[:-1]
    return np.diff(t)[same]


def isi_histogram_monitor(spike_monitor, bin_size, t_start=0.0, max_isi=None,
                          t_end=None):
    """Pooled ISI histogram (counts) of the cells in a SpikeMonitor.

    bin_size : bin width (seconds)
    max_isi  : upper edge of the histogram (seconds); defaults to the
               longest ISI. Longer ISIs are left out of the counts.

    Spikes in [t_start, t_end) are used (see pooled_isi_monitor).
    Returns (edges, counts), with len(edges) == len(counts) + 1.
    """
    isi = pooled_isi_monitor(spike_monitor, t_start, t_end)
    if max_isi is None:
        max_isi = isi.max() if isi.size else bin_size
    n_bins = max(int(np.ceil(max_isi / bin_size)), 1)
    edges = np.arange(n_bins + 1) * bin_size

    counts, _ = np.histogram(isi, bins=edges)
    return edges, counts


def isi_histogram(result, bin_size, t_start=0.0, max_isi=None, t_end=None):
    """Pooled ISI histogram per population, from the dict returned by
    run_brunel.

    max_isi defaults to the longest ISI of either population, so both
    histograms share the same bins. Returns (edges, h_E, h_I).
    """
    if max_isi is None:
        isi_E = pooled_isi_monitor(result['spE'], t_start, t_end)
        isi_I = pooled_isi_monitor(result['spI'], t_start, t_end)
        max_isi = max(isi_E.max(initial=0.0), isi_I.max(initial=0.0))
        if max_isi == 0.0:
            max_isi = bin_size
    edges, h_E = isi_histogram_monitor(result['spE'], bin_size, t_start,
                                       max_isi, t_end)
    _, h_I = isi_histogram_monitor(result['spI'], bin_size, t_start,
                                   max_isi, t_end)
    return edges, h_E, h_I
