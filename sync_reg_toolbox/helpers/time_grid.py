"""
Windows and bins of spike times
===============================

Simulators record spike times on a grid of step dt: every spike time is a
whole number of steps, stored as the float step * dt. Spikes then often
fall exactly on the edge of a window or a bin, where float rounding puts
them slightly on either side (7000 * 1e-4 is stored as 0.7000000000000001,
and 900 * 3e-4 as 0.26999999999999996, just below the edge 0.27).

Two ways to place a time against an edge:
- without dt, floats are compared with a margin: a time less than
  EDGE_TOLERANCE = 1e-8 bins (or window lengths) below an edge counts as
  on the edge. Float rounding is about 1e-16 of the time, far inside the
  margin, so a spike on an edge goes to the bin or window that starts
  there; the margin only misplaces times truly within 1e-8 bins of an
  edge;
- with dt, the times must lie on the grid, and they are compared in whole
  steps, which is exact.

Functions
    in_window(t, t_start, t_end=None, dt=None)
        mask of the times in [t_start, t_end)
    bins(t, t_start, bin_size, dt=None)
        bin index m of every time, for bins
        [t_start + m bin_size, t_start + (m + 1) bin_size)
    n_bins(t_start, t_end, bin_size)
        number of whole bins in [t_start, t_end)
    grid_steps(t, dt)
        times as integer numbers of steps (ValueError if one is off the grid)
    whole_steps(duration, dt, name)
        a duration (e.g. a bin width) as a whole number of steps
    first_step(t, dt)
        the first step at or after the time t

Notes
    Times, bin sizes and dt in seconds.
"""

import numpy as np

EDGE_TOLERANCE = 1e-8       # bins: margin below an edge, without dt
STEP_TOLERANCE = 1e-6       # steps: float error of t / dt accepted on the grid


def in_window(t, t_start, t_end=None, dt=None):
    """Mask of the times t in [t_start, t_end); t_end None or inf means no
    upper edge. Without dt, the window is treated as one bin: a time less
    than EDGE_TOLERANCE window lengths below an edge counts as on it (with
    no upper edge, EDGE_TOLERANCE |t_start| below t_start). With dt, the
    times must lie on the grid and are compared in whole steps."""
    t = np.asarray(t, dtype=float)
    open_end = t_end is None or np.isinf(t_end)
    if dt is None:
        if open_end:
            return t >= t_start - EDGE_TOLERANCE * abs(t_start)
        margin = EDGE_TOLERANCE * (t_end - t_start)
        return (t >= t_start - margin) & (t < t_end - margin)
    k = grid_steps(t, dt)
    keep = k >= first_step(t_start, dt)
    if not open_end:
        keep &= k < first_step(t_end, dt)
    return keep


def bins(t, t_start, bin_size, dt=None):
    """Bin index m of every time t, for bins
    [t_start + m bin_size, t_start + (m + 1) bin_size); a time on a bin
    edge is in the bin that starts there. Without dt, floor with the margin
    EDGE_TOLERANCE; with dt, in whole steps (t_start and bin_size must then
    be whole numbers of steps)."""
    if dt is None:
        t = np.asarray(t, dtype=float)
        return np.floor((t - t_start) / bin_size + EDGE_TOLERANCE).astype(int)
    k0 = whole_steps(t_start, dt, 't_start')
    n = whole_steps(bin_size, dt, 'bin_size')
    if n < 1:
        raise ValueError("bin_size must be at least one step dt")
    return (grid_steps(t, dt) - k0) // n


def n_bins(t_start, t_end, bin_size):
    """Number of whole bins of width bin_size in [t_start, t_end), with the
    margin EDGE_TOLERANCE (0.3 / 0.1 = 2.9999999999999996 gives 3)."""
    return int(np.floor((t_end - t_start) / bin_size + EDGE_TOLERANCE))


def grid_steps(t, dt):
    """Times t (s) as integer numbers of steps dt. ValueError if a time is
    not on the grid."""
    steps = np.asarray(t, dtype=float) / dt
    whole = np.rint(steps)
    if np.any(np.abs(steps - whole) > STEP_TOLERANCE):
        raise ValueError("times are not on the grid of step dt")
    return whole.astype(np.int64)


def whole_steps(duration, dt, name):
    """A duration (s), e.g. a bin width, as a whole number of steps dt.
    ValueError, naming the argument, if it is not one."""
    steps = duration / dt
    if abs(steps - round(steps)) > STEP_TOLERANCE:
        raise ValueError(f"with dt, {name} must be a multiple of dt")
    return int(round(steps))


def first_step(t, dt):
    """The first step k with k dt >= t (the step of t if t is on the
    grid)."""
    return int(np.ceil(t / dt - STEP_TOLERANCE))
