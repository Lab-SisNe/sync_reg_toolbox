"""
Interspike-interval (ISI) distribution - user guide
===================================================

Metric
    The interspike intervals I_k = t_(k+1) - t_k of a neuron and their
    histogram, the first look at regularity: narrow = clock-like,
    exponential = Poisson, a heavy tail or an excess of short intervals =
    bursts or slow rate changes.

Functions
    isis(ts, t_start=0.0, t_end=None, dt=None)
        ISIs (s) of one spike train
    pooled_isis(trains, t_start=0.0, t_end=None, dt=None)
        ISIs of all neurons of a population in one array
    isi_bins(isi, bin_size, dt=None)
        bin index of every ISI
    isi_histogram(trains, bin_size, t_start=0.0, t_end=None, max_isi=None,
                  dt=None)
        (edges, counts) of the pooled ISI histogram

Example
    from measures.ISI_hist import isi_histogram, isis
    edges, counts = isi_histogram(trains, bin_size=1e-3, t_start=0.2,
                                  dt=1e-4)
    isi = isis(trains[0], t_start=0.2)

Notes
    trains is a list of spike-time arrays, one per neuron. Times in
    seconds; intervals are taken between consecutive spikes of the same
    neuron, within [t_start, t_end). The pooled histogram mixes neurons
    with different rates, so it is broader than that of a typical neuron.
    To compare two populations on the same bins, give both the same
    max_isi.

    Bins are [m bin_size, (m + 1) bin_size). On a simulation grid of step
    dt every ISI is a whole number of steps, so when bin_size is a multiple
    of dt many ISIs lie exactly on a bin edge, and float rounding puts
    them on either side. Given dt, the ISIs are binned in whole steps,
    which is exact (and the window is selected in whole steps, see
    helpers/time_grid). Without dt, an ISI within 1e-8 bins below an edge
    is put in the upper bin; on grid data both give the same counts. Leave
    dt out for times off a grid: with dt they raise a ValueError.
"""

import numpy as np

from helpers.time_grid import grid_bins
from helpers.trains import window


def isis(ts, t_start=0.0, t_end=None, dt=None):
    """Interspike intervals I_k = t_(k+1) - t_k (s) of the spike train ts,
    from its spikes in [t_start, t_end) (t_end=None: up to the last
    spike)."""
    return np.diff(window(ts, t_start, t_end, dt))


def pooled_isis(trains, t_start=0.0, t_end=None, dt=None):
    """The ISIs of all neurons of a population in one array, neuron by
    neuron (intervals only between spikes of the same neuron)."""
    return np.concatenate([isis(ts, t_start, t_end, dt) for ts in trains]
                          + [np.zeros(0)])


def isi_bins(isi, bin_size, dt=None):
    """Bin index m of every ISI, for bins [m bin_size, (m + 1) bin_size). An
    ISI on an edge is in the upper bin (see the module notes)."""
    isi = np.asarray(isi, dtype=float)
    if dt is None:
        return np.floor(isi / bin_size + 1e-8).astype(int)
    return grid_bins(isi, 0.0, bin_size, dt)


def isi_histogram(trains, bin_size, t_start=0.0, t_end=None, max_isi=None,
                  dt=None):
    """Pooled ISI histogram (counts) of a population, in bins of bin_size
    (s) up to max_isi (rounded up to a whole bin; ISIs beyond it are left
    out). max_isi=None: up to the last bin that holds an ISI. Returns
    (edges, counts), len(edges) = len(counts) + 1."""
    m = isi_bins(pooled_isis(trains, t_start, t_end, dt), bin_size, dt)
    if max_isi is None:
        n_bins = int(m.max()) + 1 if m.size else 1
    else:
        n_bins = max(int(np.ceil(max_isi / bin_size - 1e-8)), 1)
    edges = np.arange(n_bins + 1) * bin_size
    counts = np.bincount(m[m < n_bins], minlength=n_bins)
    return edges, counts
