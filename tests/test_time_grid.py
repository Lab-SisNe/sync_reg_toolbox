# Tests of time_grid.py: spike times on a simulation time grid.
# No figure: the checks are exact.
#
# Run from the repository root:
#   python tests/test_time_grid.py

import numpy as np

from helpers import DT, spike_monitor
from measures.FR import neuron_rates_monitor
from time_grid import first_step, grid_bins, grid_steps, in_window, \
    whole_steps


def raises(function, *args):
    """True if function(*args) raises ValueError."""
    try:
        function(*args)
    except ValueError:
        return True
    return False


# --- 1. Steps -------------------------------------------------------------

assert list(grid_steps(np.array([0.0, 0.2, 10050 * DT]), DT)) == [0, 2000,
                                                                  10050]
assert raises(grid_steps, np.array([0.5 * DT]), DT)           # off the grid
assert whole_steps(5e-3, DT, 'bin_size') == 50
assert raises(whole_steps, 2.5 * DT, DT, 'bin_size')
assert first_step(0.2, DT) == 2000 and first_step(0.20005, DT) == 2001


# --- 2. Window [t_start, t_end): spikes exactly on an edge ----------------

# With dt, a spike exactly on t_start is kept and one exactly on t_end is
# left out, for typed edges every 30 ms up to 6 s, on grids of 0.1 ms and
# 0.3 ms. Spike times are built as step * dt, as a simulator records them.
edges = np.round(np.arange(1, 200) * 0.03, 2)
for step in (1e-4, 3e-4):
    for edge in edges:
        on_edge = np.array([round(edge / step) * step])
        assert in_window(on_edge, edge, edge + 1.0, step)[0]         # kept
        assert not in_window(on_edge, edge - 1.0, edge, step)[0]     # out
        if step == 1e-4:
            # the float comparison (dt=None) also works with 0.1 ms: the
            # float of 1e-4 is slightly larger than 1e-4, so step * dt is
            # never stored below the edge
            assert in_window(on_edge, edge, edge + 1.0)[0]
            assert not in_window(on_edge, edge - 1.0, edge)[0]

# With 0.3 ms it does not: the float of 3e-4 is slightly smaller, and the
# spike at step 900 is stored as 0.26999999999999996, below the edge 0.27.
# The float comparison drops it from [0.27, ...) and keeps it in [..., 0.27)
on_edge = np.array([900 * 3e-4])
assert not in_window(on_edge, 0.27, 1.0)[0]
assert in_window(on_edge, 0.0, 0.27)[0]

# the same through a measure: two spikes in [0.27, 0.57), the first one
# exactly on t_start
cells = spike_monitor([np.array([900, 1899]) * 3e-4], dt=3e-4)
assert np.isclose(neuron_rates_monitor(cells, 1, 0.27, 0.57, dt=3e-4)[0],
                  2 / 0.3)
assert np.isclose(neuron_rates_monitor(cells, 1, 0.27, 0.57)[0], 1 / 0.3)

# no upper edge: t_end None or inf
assert in_window(np.array([1e6]), 0.0, None).all()
assert in_window(np.array([100.0]), 0.0, np.inf, DT).all()
# with dt, times off the grid are rejected
assert raises(in_window, np.array([0.5 * DT]), 0.0, 1.0, DT)


# --- 3. Bins [t_start + m w, t_start + (m + 1) w) in whole steps ------------

# a time exactly on a bin edge is in the bin that starts there
t = np.array([2000, 2049, 2050, 2099, 2100]) * DT
assert list(grid_bins(t, 0.2, 5e-3, DT)) == [0, 0, 1, 1, 2]
assert raises(grid_bins, t, 0.2, 2.5 * DT, DT)          # bin not whole steps
assert raises(grid_bins, t, 0.20005, 5e-3, DT)          # t_start off grid

print("all checks passed")
