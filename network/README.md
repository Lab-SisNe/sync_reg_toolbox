# The (g, η) grid

`network/grid.py` simulates the network on a 20 × 20 grid covering the
phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8 and
η = 0.2, 0.4, …, 4. All runs use the same synapses and initial potentials
(seed 12345) and otherwise the defaults (5.5 s, N = 12500), with D = 2 ms,
the delay of Brunel's Fig. 2C. Commands run from the repository root.
`--jobs` runs several at a time:

```bash
micromamba run -p ./.micromamba python network/grid.py --jobs 4
```

Each run goes to its own file, `data/grid_D2/g<g>_eta<eta>.npz`, with the
neuron of each spike in time order, the number of spikes in each time
step, the in-degrees and the shortest ISI of the run (checked against the
refractory period).

The anchor regimes are four fixed parameter sets of the network (`REGIMES`
in `network/run_brunel.py`), one typical example of each regime of Brunel
(2000): synchronous regular (SR), asynchronous regular (AR), asynchronous
irregular (AI) and synchronous irregular (SI). They are the reference
points of the study: every figure that compares regimes uses these four
runs, and the grid maps mark them. Each is a run of the grid, well inside
its region of the regime map; how they are chosen is described below.

## Stored runs and anchor regimes

Runs already stored are skipped, so an interrupted grid resumes where it
stopped, and `data/grid_D2/summary.csv` lists the mean E and I rates of
every run. `load_run` turns a stored run into the plain data of
`brunel_data` (without the synapses), and `regime_run(name)` returns an
anchor regime in the same form. Each anchor is simulated once and stored
in `data/anchors/<name>.npz`; later calls, and every figure (`simulate` in
`figures/settings.py`), load it instead of simulating again (about 1 s
instead of 1–4 min). A stored anchor whose g, η, D, seed or duration no
longer match `REGIMES` and the settings is simulated again. To store the
four anchors at once:

```bash
micromamba run -p ./.micromamba python network/grid.py --anchors --jobs 4
```

```python
from network.grid import load_run, regime_run
data = load_run('data/grid_D2/g6.0_eta1.8.npz')
data = regime_run('AI')
```

## Measures of the grid

`figures/grid_metrics.py` computes the measures of every run of the grid:
the rate; CV_ISI, CV2 and L_V for regularity; the phase locking of the
neurons to the network rhythm (the square root of their mean PPC) and the
spectral entropy and the oscillatory power of the network rate for
synchrony; and the mean STTC and Pearson correlation of pairs of
excitatory neurons. They are computed once and cached in
`data/grid_D2/metrics.csv`. Every grid script reads the D = 2 ms grid,
`data/grid_D2/` (`GRID_DIR` in `figures/settings.py`).

## Regimes from the maps, and the anchor regimes

`figures/fig_grid_regimes.py` finds the regimes empirically, without
thresholds on the measures: the borders between them are the lines where
the maps of the measures change fastest. The two maps of each axis (CV2
and L_V; PLV and spectral entropy) are smoothed over 2 grid steps and
taken together as a two-color image, and a border is a ridge of its rate
of change (multichannel edge detection). The borders of an axis cut the
plane into pieces, and each piece is named by its own values: the pieces
split in two groups at the widest gap between their medians of the two
maps, irregular where CV2 is higher, synchronous where PLV is higher (so a
weak border inside one regime, e.g. between two SR pieces, does not create
a new region). In each region, the run farthest from every border is
its most representative example; on the D = 2 ms grid these are the AI,
AR and SI anchor regimes (for SI, g = 6.8 and 7.2 at eta = 3.6 are
equally far). The SR runs farthest from the borders (g <= 2.4) are
deterministic, every neuron firing at a few exact ISIs, so the SR anchor
is the run farthest from the borders among those with noisy volleys
(g = 3.2, eta = 1.0). The four anchors are runs of the grid; all four
(`REGIMES`) are marked on the map. Panels E and F show how fast the maps
of each axis change, and G the regimes. The script prints the borders and
the runs farthest from them. It reads the cached `metrics.csv`; `--sigma`
changes the smoothing.

```bash
micromamba run -p ./.micromamba python figures/fig_grid_regimes.py
```
