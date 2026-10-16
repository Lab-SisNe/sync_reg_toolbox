# Returns the pooled ISI histogram of each population

import numpy as np
from brian2 import second


def pooled_isi_monitor(spike_monitor, t_start=0.0):
    """All interspike intervals I_ik = t_{i,k+1} - t_ik (eq. 1.8), in
    seconds, of the cells in a SpikeMonitor, pooled into a single array.

    Intervals are only taken between consecutive spikes of the same
    neuron. Spikes before t_start (in seconds) are ignored.
    """
    idx = np.asarray(spike_monitor.i)
    t = np.asarray(spike_monitor.t / second)
    keep = t >= t_start
    idx, t = idx[keep], t[keep]

    order = np.lexsort((t, idx))          # sort by neuron, then time
    idx, t = idx[order], t[order]

    # consecutive spikes of the same neuron give one ISI each
    same = idx[1:] == idx[:-1]
    return np.diff(t)[same]


def isi_histogram_monitor(spike_monitor, bin_size, t_start=0.0, max_isi=None):
    """Pooled ISI histogram (counts) of the cells in a SpikeMonitor.

    bin_size : bin width (seconds)
    max_isi  : upper edge of the histogram (seconds); defaults to the
               longest ISI. Longer ISIs are left out of the counts.

    Returns (edges, counts), with len(edges) == len(counts) + 1.
    """
    isi = pooled_isi_monitor(spike_monitor, t_start)
    if max_isi is None:
        max_isi = isi.max() if isi.size else bin_size
    n_bins = max(int(np.ceil(max_isi / bin_size)), 1)
    edges = np.arange(n_bins + 1) * bin_size

    counts, _ = np.histogram(isi, bins=edges)
    return edges, counts


def isi_histogram(result, bin_size, t_start=0.0, max_isi=None):
    """Pooled ISI histogram per population, from the dict returned by
    run_brunel.

    max_isi defaults to the longest ISI of either population, so both
    histograms share the same bins. Returns (edges, h_E, h_I).
    """
    if max_isi is None:
        isi_E = pooled_isi_monitor(result['spE'], t_start)
        isi_I = pooled_isi_monitor(result['spI'], t_start)
        max_isi = max(isi_E.max(initial=0.0), isi_I.max(initial=0.0))
        if max_isi == 0.0:
            max_isi = bin_size
    edges, h_E = isi_histogram_monitor(result['spE'], bin_size, t_start,
                                       max_isi)
    _, h_I = isi_histogram_monitor(result['spI'], bin_size, t_start,
                                   max_isi)
    return edges, h_E, h_I
