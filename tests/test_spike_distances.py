# Simple examples of the spike-train distances with known answers:
# Victor-Purpura (measures/victor_purpura.py), van Rossum
# (measures/van_rossum.py), ISI- and SPIKE-distance
# (measures/spike_distances.py), and a figure with example trains next to
# their distances.
#
# Run from the repository root:
#   python tests/test_spike_distances.py
#
# The ISI- and SPIKE-distances are checked against values computed with
# PySpike 0.9.0 (Mulansky and Kreuz 2016). If PySpike can be imported they
# are also compared with it on random spike trains. PySpike is not a
# dependency of this repository: install it in a separate environment to
# run that comparison.

import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from brian2 import second

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from measures.spike_distances import (auxiliary_spikes, isi_distance,
                                      isi_distance_pair, isi_profile,
                                      spike_distance, spike_distance_pair,
                                      spike_profile)
from measures.van_rossum import filtered_train, van_rossum, van_rossum_pair
from measures.victor_purpura import victor_purpura, victor_purpura_pair

try:
    import pyspike
except ImportError:
    pyspike = None

RUN_NETWORK = True          # set to False to skip the Brunel simulation

T = 2.0                     # s, duration of the example trains
RATE = 20.0                 # Hz, rate of the example Poisson trains
TAU = 0.01                  # s, van Rossum time constant
Q = 1 / TAU                 # 1/s, Victor-Purpura cost of shifting a spike

rng = np.random.default_rng(0)


def poisson(rate, t_end=T):
    """Poisson spike train (s) on [0, t_end), on a 0.1 ms grid like Brian's
    spikes."""
    ts = rng.uniform(0, t_end, rng.poisson(rate * t_end))
    return np.unique(np.round(ts, 4))


def jitter(ts, sigma, t_end=T):
    """Copy of ts with every spike moved by Gaussian noise of SD sigma (s),
    on the 0.1 ms grid and kept in [0, t_end)."""
    moved = np.unique(np.round(ts + sigma * rng.standard_normal(len(ts)), 4))
    return moved[(moved >= 0) & (moved < t_end)]


a = poisson(RATE)                    # reference train
a_jit = jitter(a, 0.005)             # the same train, 5 ms jitter
b = poisson(RATE)                    # an independent train


# --- 1. Victor-Purpura: cheapest edit from one train to the other ---------

print(f"{victor_purpura_pair([0.1], [0.15], q=10):.2f}")      # shift  -> 0.5
print(f"{victor_purpura_pair([0.1], [0.15], q=50):.2f}")      # 2.5 > 2 -> 2
print(f"{victor_purpura_pair([0.1, 0.5], [0.12], q=10):.2f}") # 0.2 + 1 -> 1.2
assert np.isclose(victor_purpura_pair([0.1], [0.15], q=10), 0.5)
assert victor_purpura_pair([0.1], [0.15], q=50) == 2
assert np.isclose(victor_purpura_pair([0.1, 0.5], [0.12], q=10), 1.2)
assert victor_purpura_pair(a, a, Q) == 0
assert victor_purpura_pair(a, b, q=0) == abs(len(a) - len(b))
# large q: delete and reinsert every spike, except exactly coincident ones
assert victor_purpura_pair(a, b, q=1e9) == (len(a) + len(b)
                                            - 2 * len(np.intersect1d(a, b)))
assert np.isclose(victor_purpura_pair(a, b, Q), victor_purpura_pair(b, a, Q))


def victor_purpura_table(x, y, q):
    """The same recursion, filling the table G one entry at a time."""
    G = np.zeros((len(x) + 1, len(y) + 1))
    G[:, 0] = np.arange(len(x) + 1)
    G[0, :] = np.arange(len(y) + 1)
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            G[i, j] = min(G[i - 1, j] + 1, G[i, j - 1] + 1,
                          G[i - 1, j - 1] + q * abs(x[i - 1] - y[j - 1]))
    return G


worst = 0.0
for _ in range(100):
    x, y = poisson(RATE, 0.5), poisson(RATE, 0.5)   # may be empty
    q = 10 ** rng.uniform(0, 3)
    worst = max(worst, abs(victor_purpura_pair(x, y, q)
                           - victor_purpura_table(x, y, q)[-1, -1]))
print(f"Victor-Purpura vs entry-by-entry table: max difference {worst:.1e}")
assert worst < 1e-12


# --- 2. van Rossum: distance between exponentially filtered trains --------

print(f"{van_rossum_pair([0.1], [], TAU, np.inf):.4f}")   # sqrt(1/2) = 0.7071
assert np.isclose(van_rossum_pair([0.1], [], TAU, np.inf), np.sqrt(0.5))
delta = 0.005                                    # two spikes 5 ms apart
assert np.isclose(van_rossum_pair([0.1], [0.1 + delta], TAU, np.inf),
                  np.sqrt(1 - np.exp(-delta / TAU)))
assert van_rossum_pair(a, a, TAU, T) == 0


def van_rossum_grid(x, y, tau, t_end, dt=2e-5):
    """d_vR by the midpoint rule on a time grid (spikes on grid nodes)."""
    t = np.arange(dt / 2, t_end, dt)
    diff = filtered_train(x, tau, t) - filtered_train(y, tau, t)
    return np.sqrt(np.sum(diff**2) * dt / tau)


# the closed form against the integral itself, up to T (as in the
# manuscript) and up to infinity (grid long enough for the tail to vanish)
taus = np.array([0.001, 0.003, 0.01, 0.03, 0.1])
worst = 0.0
for tau in taus:
    for y in (a_jit, b):
        exact = van_rossum_pair(a, y, tau, T)
        grid = van_rossum_grid(a, y, tau, T)
        worst = max(worst, abs(exact - grid) / exact)
x, y = poisson(RATE, 0.5), poisson(RATE, 0.5)
exact = van_rossum_pair(x, y, TAU, np.inf)
worst = max(worst, abs(exact - van_rossum_grid(x, y, TAU, 1.0)) / exact)
print(f"van Rossum closed form vs grid integral: max rel. difference "
      f"{worst:.1e}")
assert worst < 1e-4


# --- 3. ISI-distance: relative difference of the current ISIs -------------

# I_A = 10 ms, I_B = 20 ms everywhere -> D_I(t) = 0.5
periodic_10, periodic_20 = np.arange(100) * 0.01, np.arange(50) * 0.02
print(f"{isi_distance_pair(periodic_10, periodic_20, 0, 1):.3f}")
assert np.isclose(isi_distance_pair(periodic_10, periodic_20, 0, 1), 0.5)
# A = [0.4, 0.5], B = [0.5] on [0, 1]: I_A = 0.4, 0.1, 0.5 (edge intervals
# from the auxiliary spikes), I_B = 0.5, 0.5, so
# D_I = (0.4 * 0.2 + 0.1 * 0.8 + 0.5 * 0) / 1 = 0.16
assert np.isclose(isi_distance_pair([0.4, 0.5], [0.5], 0, 1), 0.16)
# edge interval longer than t_1 - t_start: A = [0.05, 0.45], B = [0.45];
# before 0.05, I_A = max(0.05, 0.4) = 0.4, so D_I = 0.45 * (0.05 / 0.45)
assert np.isclose(isi_distance_pair([0.05, 0.45], [0.45], 0, 1), 0.05)
assert isi_distance_pair(a, a, 0, T) == 0


# --- 4. SPIKE-distance: spike-time differences, weighted by the ISIs ------

# A = [0.5], B = [0.6] on [0, 1]: Delta t = 0.1 for every corner spike, so
# S(t) = 0.2 / (x_ISI_A + x_ISI_B) and D_S = 0.6 * 0.2/1.1 + 0.4 * 0.2/0.9
print(f"{spike_distance_pair([0.5], [0.6], 0, 1):.4f}")     # 98/495 = 0.1980
assert np.isclose(spike_distance_pair([0.5], [0.6], 0, 1), 98 / 495)
assert spike_distance_pair(a, a, 0, T) == 0

# reference values from PySpike 0.9.0 (pyspike.isi_distance and
# pyspike.spike_distance), the second case with spikes at both edges and a
# coincident spike
cases = [([0.012, 0.087, 0.211, 0.256, 0.433, 0.618, 0.640, 0.902],
          [0.054, 0.110, 0.243, 0.390, 0.395, 0.701, 0.950],
          0.2324500746156254, 0.22488891565429298),
         ([0.0, 0.3, 0.35, 0.8], [0.1, 0.3, 1.0],
          0.37857142857142845, 0.22445896720376868)]
for x, y, ref_isi, ref_spike in cases:
    assert np.isclose(isi_distance_pair(x, y, 0, 1), ref_isi, rtol=0,
                      atol=1e-12)
    assert np.isclose(spike_distance_pair(x, y, 0, 1), ref_spike, rtol=0,
                      atol=1e-12)


# --- 5. Comparison with PySpike on random trains (if installed) -----------

if pyspike is not None:
    check_rng = np.random.default_rng(1)  # leaves rng as without PySpike
    worst = dict(isi=0.0, spike=0.0)
    t0, t1 = 0.2, 2.0
    for k in range(500):
        x, y = [np.unique(np.round(check_rng.uniform(t0, t1, n), 3))
                for n in check_rng.integers(1, 40, 2)]
        if k % 5 == 0:                       # spikes on the edges
            x, y = np.union1d(x, [t0]), np.union1d(y, [t1])
        sx = pyspike.SpikeTrain(x, [t0, t1])
        sy = pyspike.SpikeTrain(y, [t0, t1])
        worst['isi'] = max(worst['isi'], abs(isi_distance_pair(x, y, t0, t1)
                                             - pyspike.isi_distance(sx, sy)))
        worst['spike'] = max(worst['spike'],
                             abs(spike_distance_pair(x, y, t0, t1)
                                 - pyspike.spike_distance(sx, sy)))
    print(f"PySpike {pyspike.__version__}, 500 random pairs: max difference "
          f"ISI {worst['isi']:.1e}, SPIKE {worst['spike']:.1e}")
    assert max(worst.values()) < 1e-12
else:
    print("PySpike not installed: skipping the comparison on random trains")


# --- 6. Distances against spike-time jitter -------------------------------

# a Poisson train against jittered copies of itself, relative to the
# distance between independent Poisson trains of the same rate: 0 = the same
# train, 1 = as different as two independent trains
sigmas = np.array([0, 0.5, 1, 2, 5, 10, 20, 50, 100]) * 1e-3   # s
distances = {'VP': lambda x, y: victor_purpura_pair(x, y, Q),
             'vR': lambda x, y: van_rossum_pair(x, y, TAU, T),
             'ISI': lambda x, y: isi_distance_pair(x, y, 0, T),
             'SPIKE': lambda x, y: spike_distance_pair(x, y, 0, T)}
others = [poisson(RATE) for _ in range(20)]
vs_jitter = {}
for name, d in distances.items():
    independent = np.mean([d(a, y) for y in others])
    vs_jitter[name] = np.array([np.mean([d(a, jitter(a, s))
                                         for _ in range(10)])
                                for s in sigmas]) / independent
    print(f"{name:6s} jitter 0, 1, 10, 100 ms (relative to independent): "
          + ", ".join(f"{v:.2f}" for v in vs_jitter[name][[0, 2, 5, 8]]))
    assert vs_jitter[name][0] == 0
    assert vs_jitter[name][2] < 0.5


# --- 7. The Brunel network ------------------------------------------------

# each distance for random pairs of cells, relative to the same pairs after
# their spikes are replaced by independent random times (same spike counts)
NETWORK_REGIMES = ('AI', 'SR')      # one simulation (~1 min) each
T_START = 0.2                       # s, transient discarded


def independent_trains(result, t_start, seed=0):
    """Copy of result where each cell keeps its number of spikes in
    [t_start, t_end) but at independent, uniformly random times."""
    rm = result['rateE']
    t_end = float(rm.t[-1] / second) + float(rm.clock.dt / second)
    rng = np.random.default_rng(seed)
    copy = dict(result)
    for key in ('spE', 'spI'):
        ids = np.asarray(result[key].i)
        ts = np.asarray(result[key].t / second)
        ids = ids[(ts >= t_start) & (ts < t_end)]
        copy[key] = SimpleNamespace(
            i=ids, t=rng.uniform(t_start, t_end, len(ids)) * second)
    return copy


def network_distances(result):
    """{measure: (d_E, d_I)} for 200 random pairs per population."""
    return dict(VP=victor_purpura(result, Q, T_START, n_pairs=200),
                vR=van_rossum(result, TAU, T_START, n_pairs=200),
                ISI=isi_distance(result, T_START, n_pairs=200),
                SPIKE=spike_distance(result, T_START, n_pairs=200))


if RUN_NETWORK:
    from network.run_brunel import REGIMES, run_brunel

    networks = {}
    for regime in NETWORK_REGIMES:
        result = run_brunel(**REGIMES[regime])
        net = network_distances(result)
        # same seed, same spiking cells -> the same pairs as in net
        ref = network_distances(independent_trains(result, T_START))
        ratios = {}
        for name in net:
            for pop, d, d_ref in zip('EI', net[name], ref[name]):
                assert np.nanmin(d) >= 0
                if name in ('ISI', 'SPIKE'):
                    assert np.nanmax(d) <= 1
                ratios[name, pop] = np.nanmean(d) / np.nanmean(d_ref)
                print(f"Brunel {regime:7s} {name:6s} {pop}: "
                      f"{np.nanmean(d):7.3f}, relative to independent "
                      f"trains {ratios[name, pop]:.2f}")
        networks[regime] = (result, ratios)


# --- Figure ---------------------------------------------------------------

# An example pair built to separate what the measures look at. A fires
# every 40 ms; B is (1) in sync with A within 2 ms, (2) at the same rate
# but 15 ms late, (3) at twice the rate, every other spike with A.
T_EX = 0.6                                           # s
A = np.arange(20, 600, 40) * 1e-3
B = np.concatenate((A[:5] + np.array([1, -2, 1, -1, 2]) * 1e-3,
                    A[5:10] + 0.015,
                    np.arange(420, 600, 20) * 1e-3))
EPOCHS = [(0, 200, 'B in sync with A'), (200, 400, 'same rate, 15 ms late'),
          (400, 600, 'B at twice the rate')]
RASTER = 0.2                                         # s, network rasters

# colours by identity (validated categorical palette), ink for text
INK, INK_2, MUTED, AXIS = '#0b0b0b', '#52514e', '#898781', '#c3c2b7'
COLOR = dict(A='#2a78d6', B='#eb6834', ISI='#1baf7a', SPIKE='#eda100',
             VP='#e87ba4', vR='#008300')
MARKER = dict(VP='o', vR='s', ISI='^', SPIKE='D')
LABEL = dict(VP='Victor-Purpura', vR='van Rossum', ISI='ISI-distance',
             SPIKE='SPIKE-distance')
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9.5,
                     'axes.titlelocation': 'left', 'axes.edgecolor': AXIS,
                     'axes.labelcolor': INK_2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'xtick.labelcolor': INK_2,
                     'ytick.labelcolor': INK_2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 1.8})


def victor_purpura_matches(x, y, q):
    """Pairs (i, j) of spikes shifted onto each other by the cheapest edit,
    traced back through victor_purpura_table."""
    G = victor_purpura_table(x, y, q)
    i, j, matches = len(x), len(y), []
    while i > 0 and j > 0:
        if np.isclose(G[i, j], G[i - 1, j - 1] + q * abs(x[i - 1] - y[j - 1])):
            matches.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(G[i, j], G[i - 1, j] + 1):
            i -= 1
        else:
            j -= 1
    return matches[::-1]


def mark_epochs(ax, labels=False):
    for t0, t1, text in EPOCHS:
        if t0 > 0:
            ax.axvline(t0, color=AXIS, lw=0.8, zorder=0)
        if labels:
            ax.text((t0 + t1) / 2, 1.02, text, ha='center', va='bottom',
                    transform=ax.get_xaxis_transform(), color=INK_2)


def label_end(ax, x, y, text, dy=0):
    """Direct label in ink at the end of a line."""
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords='offset points',
                va='center', color=INK_2)


rows = ['ex_vp', 'ex_vr', 'ex_isi', 'ex_prof']
heights = [1.4, 1.1, 1.0, 1.2]
mosaic = [['ex_vp', 'vp_q'], ['ex_vr', 'vr_tau'], ['ex_isi', 'jitter'],
          ['ex_prof', 'jitter']]
if RUN_NETWORK:
    for regime in NETWORK_REGIMES:
        mosaic.append([f'raster_{regime}', f'ratio_{regime}'])
        heights.append(1.2)
fig, ax = plt.subplot_mosaic(mosaic, figsize=(12, 1.9 * sum(heights)),
                             height_ratios=heights,
                             gridspec_kw=dict(width_ratios=[1.9, 1]))
for key in rows[1:]:
    ax[key].sharex(ax['ex_vp'])
to_ms = lambda ts: np.asarray(ts) * 1e3              # s -> ms

# (a) Victor-Purpura: the cheapest edit from A to B
matches = victor_purpura_matches(A, B, Q)
shift = sum(Q * abs(A[i] - B[j]) for i, j in matches)
unmatched = len(A) + len(B) - 2 * len(matches)
a_ = ax['ex_vp']
for i, j in matches:
    a_.plot(to_ms([A[i], B[j]]), [0.8, 0.2], color=COLOR['VP'], lw=1.2)
lone_a = np.setdiff1d(np.arange(len(A)), [i for i, _ in matches])
lone_b = np.setdiff1d(np.arange(len(B)), [j for _, j in matches])
a_.plot(to_ms(A[lone_a]), np.ones(len(lone_a)), 'o', ms=9, mfc='none',
        mec=COLOR['VP'], mew=1.5)
a_.plot(to_ms(B[lone_b]), np.zeros(len(lone_b)), 'o', ms=9, mfc='none',
        mec=COLOR['VP'], mew=1.5)
a_.plot(to_ms(A), np.ones(len(A)), '|', ms=14, mew=2, color=COLOR['A'])
a_.plot(to_ms(B), np.zeros(len(B)), '|', ms=14, mew=2, color=COLOR['B'])
a_.set_yticks([1, 0], ['A', 'B'])
a_.set_ylim(-0.5, 1.5)
a_.tick_params(axis='y', length=0)
a_.spines['left'].set_visible(False)
mark_epochs(a_, labels=True)
a_.set_title(f'(a) Victor-Purpura, $q$ = {Q:.0f}/s: lines = shifts (cost '
             f'$q|\\Delta t|$), circles = deleted or inserted spikes '
             f'(cost 1)\n$d_{{VP}}$ = {shift:.1f} (shifts) + {unmatched} = '
             f'{victor_purpura_pair(A, B, Q):.1f}', pad=16)

# (b) van Rossum: the filtered trains and the difference that is integrated
t = np.arange(0, T_EX, 1e-4)
f_a, f_b = filtered_train(A, TAU, t), filtered_train(B, TAU, t)
a_ = ax['ex_vr']
a_.fill_between(to_ms(t), f_a, f_b, color=COLOR['vR'], alpha=0.25, lw=0,
                label='$f_A - f_B$')
a_.plot(to_ms(t), f_a, color=COLOR['A'], lw=1.2, label='$f_A$')
a_.plot(to_ms(t), f_b, color=COLOR['B'], lw=1.2, label='$f_B$')
mark_epochs(a_)
a_.set_ylabel('$f(t)$')
a_.legend(loc='lower right', bbox_to_anchor=(1, 0.98), ncol=3)
a_.set_title(f'(b) van Rossum, $\\tau$ = {TAU * 1e3:.0f} ms: $d_{{vR}}$ = '
             f'{van_rossum_pair(A, B, TAU, T_EX):.2f}\n'
             f'$\\sqrt{{(1/\\tau)\\int (f_A - f_B)^2 dt}}$, the shaded '
             f'difference')

# (c) ISI-distance: the current interspike intervals it compares
a_ = ax['ex_isi']
for train, key in [(A, 'A'), (B, 'B')]:
    aux = auxiliary_spikes(train, 0, T_EX)
    edges = np.clip(aux, 0, T_EX)
    a_.stairs(to_ms(np.diff(aux)), to_ms(edges), color=COLOR[key], lw=1.8,
              baseline=None, label=f'$I_{key}(t)$')
mark_epochs(a_)
a_.set_ylim(0, 70)
a_.set_ylabel('ISI (ms)')
a_.legend(loc='lower right', bbox_to_anchor=(1, 0.98), ncol=2)
a_.set_title('(c) Interspike interval containing $t$, the input of the '
             'ISI-distance')

# (d) the two profiles: D_I(t) compares ISIs, S(t) compares spike times
a_ = ax['ex_prof']
edges, values = isi_profile(A, B, 0, T_EX)
a_.stairs(values, to_ms(edges), color=COLOR['ISI'], lw=1.8, baseline=None,
          label=f'$D_I(t)$, mean {isi_distance_pair(A, B, 0, T_EX):.2f}')
edges, s_start, s_end = spike_profile(A, B, 0, T_EX)
a_.plot(to_ms(np.repeat(edges, 2)[1:-1]),
        np.column_stack((s_start, s_end)).ravel(), color=COLOR['SPIKE'],
        label=f'$S(t)$, mean {spike_distance_pair(A, B, 0, T_EX):.2f}')
mark_epochs(a_)
a_.set_ylim(0, 1)
a_.set_ylabel('dissimilarity')
a_.set_xlabel('time (ms)')
a_.set_xlim(0, to_ms(T_EX))
a_.legend(loc='upper left')
a_.set_title('(d) ISI-distance compares intervals, SPIKE-distance '
             'compares spike times')

# parameter dependence of Victor-Purpura and van Rossum for the example pair
qs = np.logspace(0, 4, 80)
a_ = ax['vp_q']
a_.plot(qs, [victor_purpura_pair(A, B, q) for q in qs], color=COLOR['VP'])
a_.plot(Q, victor_purpura_pair(A, B, Q), 'o', color=COLOR['VP'], ms=7)
label_end(a_, Q, victor_purpura_pair(A, B, Q), 'as in (a)', dy=-8)
low = abs(len(A) - len(B))
high = len(A) + len(B) - 2 * len(np.intersect1d(A, B))
a_.axhline(low, color=MUTED, lw=0.8, ls=':')
a_.text(qs[-1], low, f'$q \\to 0$: $|n_A - n_B|$ = {low}', ha='right',
        va='bottom', color=INK_2)
a_.axhline(high, color=MUTED, lw=0.8, ls=':')
a_.text(qs[0], high, f'$q \\to \\infty$: unmatched spikes = {high}',
        va='top', color=INK_2)
a_.set_xscale('log')
a_.set_xlabel('$q$ (1/s): spikes closer than $2/q$ are shifted')
a_.set_ylabel('$d_{VP}$')
a_.set_title('Victor-Purpura against its cost $q$')

taus_ex = np.logspace(-3.5, -0.5, 80)
a_ = ax['vr_tau']
a_.plot(to_ms(taus_ex), [van_rossum_pair(A, B, tau, T_EX) for tau in taus_ex],
        color=COLOR['vR'])
d_tau = van_rossum_pair(A, B, TAU, T_EX)
a_.plot(to_ms(TAU), d_tau, 's', color=COLOR['vR'], ms=7)
label_end(a_, to_ms(TAU), d_tau, 'as in (b)', dy=6)
a_.axhline(np.sqrt(high / 2), color=MUTED, lw=0.8, ls=':')
a_.text(to_ms(taus_ex[-1]), np.sqrt(high / 2),
        '$\\tau \\to 0$: $\\sqrt{\\mathrm{unmatched} / 2}$', ha='right',
        va='top', color=INK_2)
a_.set_xscale('log')
a_.set_xlabel('$\\tau$ (ms)')
a_.set_ylabel('$d_{vR}$')
a_.set_title('van Rossum against its time constant $\\tau$')

# jitter: all four distances on one relative scale
a_ = ax['jitter']
a_.axhline(1, color=MUTED, lw=0.8)
a_.text(to_ms(sigmas[1]), 1.02, 'independent trains', va='bottom', color=INK_2)
a_.axvline(to_ms(TAU), color=AXIS, lw=0.8)
a_.text(to_ms(TAU), 1.13, ' $1/q = \\tau$', va='top', color=INK_2)
for name in distances:
    a_.plot(to_ms(sigmas[1:]), vs_jitter[name][1:], marker=MARKER[name],
            ms=5, color=COLOR[name], label=LABEL[name])
a_.set_xscale('log')
a_.set_ylim(0, 1.15)
a_.set_xlabel('jitter SD (ms)')
a_.set_ylabel('distance / distance to independent trains')
a_.legend(loc='lower right', fontsize=7.5)
a_.set_title(f'(e) Poisson train ({RATE:.0f} Hz) vs jittered copies')

# the network: a raster, and each distance relative to independent trains
if RUN_NETWORK:
    for letter, regime in zip('fg', NETWORK_REGIMES):
        result, ratios = networks[regime]
        a_ = ax[f'raster_{regime}']
        ids = np.asarray(result['spE'].i)
        ts = np.asarray(result['spE'].t / second)
        cells = np.random.default_rng(0).choice(result['NE'], 20,
                                                replace=False)
        keep = np.isin(ids, cells) & (ts >= 1.0) & (ts < 1.0 + RASTER)
        y_cell = np.searchsorted(np.sort(cells), ids[keep])
        a_.plot(to_ms(ts[keep] - 1.0), y_cell, '|', ms=5, color=INK_2)
        a_.set_xlim(0, to_ms(RASTER))
        a_.set_yticks([])
        a_.set_ylabel('20 E cells')
        a_.set_xlabel('time from t = 1 s (ms)')
        a_.set_title(f'({letter}) Brunel network, {regime} '
                     f'($g$ = {REGIMES[regime]["g"]}, '
                     f'$\\eta$ = {REGIMES[regime]["eta"]})')

        a_ = ax[f'ratio_{regime}']
        a_.axvline(1, color=MUTED, lw=0.8)
        for k, name in enumerate(distances):
            for pop, fill, dy in [('E', COLOR[name], 0.15),
                                  ('I', 'none', -0.15)]:
                a_.plot(ratios[name, pop], -k + dy, marker=MARKER[name],
                        ms=7, mfc=fill, mec=COLOR[name], mew=1.5, ls='none')
        a_.set_yticks(-np.arange(len(distances)), list(LABEL.values()))
        a_.tick_params(axis='y', length=0)
        a_.set_xlim(0, 1.15)
        a_.set_ylim(-len(distances) + 0.5, 0.7)
        a_.set_xlabel('distance / same cells with independent spike times')
        a_.set_title(f'({letter}) {regime}: filled = E pairs, '
                     f'open = I pairs')

fig.tight_layout()
out = os.path.join(ROOT, 'tests', 'output', 'spike_distances_tests.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(f"all checks passed, figure saved to {out}")
