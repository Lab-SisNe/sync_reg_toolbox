# Helpers for spike times recorded on a simulation time grid

"""
Spike times on a time grid - helpers
====================================

Simulators record spike times on a grid of step dt (0.1 ms by default in
Brian 2): every spike time is a whole number of steps, stored as the float
step * dt. Spikes then often fall exactly on the edge of an observation
window or of a bin, where float rounding alone could put them on either
side: 7000 * 1e-4 is stored as 0.7000000000000001, the edge 0.7 as the
float closest to 0.7. Given dt, the functions here compare times in whole
steps, which is exact.

Functions
    grid_steps(t, dt)
        times as integer numbers of steps (ValueError if one is off the grid)
    whole_steps(duration, dt, name)
        a duration (e.g. a bin width) as a whole number of steps
    first_step(t, dt)
        the first step at or after the time t
    in_window(t, t_start, t_end=None, dt=None)
        mask of the times in [t_start, t_end)
    grid_bins(t, t_start, bin_size, dt)
        bin index m of every time, for bins
        [t_start + m bin_size, t_start + (m + 1) bin_size)

Example
    from time_grid import in_window
    keep = in_window(t, t_start=0.2, t_end=2.2, dt=1e-4)

Notes
    Times, bin sizes and dt in seconds. Without dt, in_window compares the
    times as floats, t >= t_start and t < t_end. For dt = 0.1 ms both give
    the same result when the edges are typed numbers: the float of 1e-4 is
    slightly larger than 1e-4, so a spike exactly on an edge is stored at
    or above it. With other steps (e.g. 0.3 ms, whose float is slightly
    smaller), or with edges computed by arithmetic, the two can differ by
    the spikes of one step at an edge.
"""

import numpy as np

STEP_TOLERANCE = 1e-6       # steps: float error of t / dt accepted on the grid


def grid_steps(t, dt):
    """Times t (seconds) as integer numbers of steps dt. Raises ValueError
    if a time is not on the grid."""
    steps = np.asarray(t, dtype=float) / dt
    whole = np.rint(steps)
    if np.any(np.abs(steps - whole) > STEP_TOLERANCE):
        raise ValueError("times are not on the grid of step dt")
    return whole.astype(np.int64)


def whole_steps(duration, dt, name):
    """A duration (seconds), e.g. a bin width, as a whole number of steps
    dt. Raises ValueError, naming the argument, if it is not one."""
    steps = duration / dt
    if abs(steps - round(steps)) > STEP_TOLERANCE:
        raise ValueError(f"with dt, {name} must be a multiple of dt")
    return int(round(steps))


def first_step(t, dt):
    """The first step k with k dt >= t: the step of t itself if t is on
    the grid."""
    return int(np.ceil(t / dt - STEP_TOLERANCE))


def in_window(t, t_start, t_end=None, dt=None):
    """Boolean mask of the times t that lie in [t_start, t_end); t_end None
    or inf means no upper edge.

    Without dt, the times are compared as floats. With dt, they must lie on
    the grid of step dt and are compared in whole steps: a time exactly on
    t_start is kept, a time exactly on t_end is left out.
    """
    t = np.asarray(t, dtype=float)
    open_end = t_end is None or np.isinf(t_end)
    if dt is None:
        keep = t >= t_start
        if not open_end:
            keep &= t < t_end
        return keep
    k = grid_steps(t, dt)
    keep = k >= first_step(t_start, dt)
    if not open_end:
        keep &= k < first_step(t_end, dt)
    return keep


def grid_bins(t, t_start, bin_size, dt):
    """Bin index m of every time t on the grid of step dt, for bins
    [t_start + m bin_size, t_start + (m + 1) bin_size), computed in whole
    steps; a time exactly on a bin edge is in the bin that starts there.
    t_start and bin_size must be whole numbers of steps."""
    k0 = whole_steps(t_start, dt, 't_start')
    n = whole_steps(bin_size, dt, 'bin_size')
    if n < 1:
        raise ValueError("bin_size must be at least one step dt")
    return (grid_steps(t, dt) - k0) // n
