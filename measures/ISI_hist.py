# Returns the interspike intervals of a cell and the pooled ISI histogram
# of a population

"""
Interspike-interval (ISI) distribution - user guide
===================================================

Metric
    The interspike intervals I_k = t_(k+1) - t_k of a neuron and their
    histogram, the first diagnostic of firing regularity: narrow = clock-
    like, exponential = Poisson, heavy tail or excess of short intervals =
    bursts or slow rate changes.

Functions
    isis(ts, t_start=0.0, t_end=None, dt=None)
        ISIs (s) of one spike train, for its own histogram
    pooled_isis(trains, t_start=0.0, t_end=None, dt=None)
        ISIs of all neurons of a population, pooled in one array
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
    trains is a list of spike-time arrays, one per neuron. Times, bin_size
    and dt in seconds. Intervals are only taken between consecutive spikes
    of the same neuron. The pooled histogram mixes neurons with different
    rates, so it is broader than the histogram of a typical neuron. To
    compare two populations on the same bins, give both the same max_isi.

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

from time_grid import grid_bins, in_window


def isis(ts, t_start=0.0, t_end=None, dt=None):
    """Interspike intervals I_k = t_(k+1) - t_k (eq. 1.8), in seconds, of
    one spike train, using its spikes in [t_start, t_end) (t_end=None
    means up to the last spike).
    """
    ts = np.asarray(ts, dtype=float)
    keep = in_window(ts, t_start, t_end, dt)
    return np.diff(np.sort(ts[keep]))


def pooled_isis(trains, t_start=0.0, t_end=None, dt=None):
    """All interspike intervals I_ik = t_{i,k+1} - t_ik (eq. 1.8), in
    seconds, of the neurons of a population, pooled into a single array.

    Intervals are only taken between consecutive spikes of the same
    neuron. Only spikes in [t_start, t_end) (seconds) are used; t_end=None
    means up to the last spike.
    """
    return np.concatenate([isis(ts, t_start, t_end, dt) for ts in trains]
                          + [np.zeros(0)])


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


def isi_histogram(trains, bin_size, t_start=0.0, t_end=None, max_isi=None,
                  dt=None):
    """Pooled ISI histogram (counts) of a population.

    bin_size : bin width (seconds); bins are [m bin_size, (m + 1) bin_size)
    max_isi  : upper edge of the histogram (seconds), rounded up to a whole
               bin; ISIs beyond the last edge are left out of the counts.
               Defaults to the last bin that holds an ISI.
    dt       : step of the grid of the spike times (seconds), optional;
               see isi_bins

    Spikes in [t_start, t_end) are used (see pooled_isis).
    Returns (edges, counts), with len(edges) == len(counts) + 1.
    """
    isi = pooled_isis(trains, t_start, t_end, dt)
    m = isi_bins(isi, bin_size, dt)
    if max_isi is None:
        n_bins = int(m.max()) + 1 if m.size else 1
    else:
        n_bins = max(int(np.ceil(max_isi / bin_size - 1e-8)), 1)
    edges = np.arange(n_bins + 1) * bin_size
    counts = np.bincount(m[m < n_bins], minlength=n_bins)
    return edges, counts
