# The (g, η) grid

`sync_reg_toolbox/network/grid.py` simulates the network on a 20 × 20 grid
covering the phase diagram of Brunel (2000), Fig. 2: g = 0.4, 0.8, …, 8
(relative inhibition) and η = ν_ext/ν_thr = 0.2, 0.4, …, 4 (external drive;
ν_thr = 10 Hz). All runs use the same synapses and initial potentials (seed
12345) and otherwise the defaults of `run_brunel`: N = 12500 (N_E = 10000,
N_I = 2500), ε = 0.1 (C_E ≈ 1000, C_I ≈ 250), J = 0.1 mV, τ_ref = 2.1 ms,
dt = 0.1 ms and 5.5 s (0.5 s of warm-up, then 5 s analysed), with D = 2 ms,
the delay of Brunel's Fig. 2C. Commands run from the repository root.
`--jobs n` runs n simulations at a time, in parallel (default 1):

```bash
micromamba run -p ./.micromamba python sync_reg_toolbox/network/grid.py --jobs 4
```

Each run goes to its own file, `data/grid_D2/g<g>_eta<eta>.npz`, with the
neuron of each spike in time order, the number of spikes in each time
step, the in-degrees and the shortest ISI of the run (checked against the
refractory period); see [The data folder](#the-data-folder).

The reference simulations are four runs of the network at fixed parameters,
the reference points (`REGIMES` in
`sync_reg_toolbox/network/run_brunel.py`), one typical example of each
regime of Brunel (2000): synchronous regular (SR), asynchronous regular
(AR), asynchronous irregular (AI) and synchronous irregular (SI). Every
figure that compares regimes uses these four runs, and the grid maps mark
their reference points. Each is a run of the grid, well inside its region
of the regime map; how they are chosen is described below.

## Stored runs and reference simulations

Runs already stored are skipped, so an interrupted grid resumes where it
stopped, and `data/grid_D2/summary.csv` lists the mean E and I rates of
every run. `load_run` turns a stored run into the plain data of
`brunel_data`: `trains_E`, `trains_I` (spike times, s), `dt`, `t_end`, the
network `rate` sampled every dt, and the parameters. The synapses are not
stored, so a measure that needs them
(`sync_reg_toolbox.measures.LFP.lfp_proxy`) needs the run simulated again
(`run_brunel(g=6.0, eta=1.8, D=2*ms)` gives the same spikes as
`g6.0_eta1.8.npz`). `regime_run(name)` returns a reference simulation in
the same form. Each is simulated once and stored in
`data/reference/<name>.npz`; later calls, and every figure (`simulate` in
`figures/settings.py`), load it instead of simulating again. A stored
reference simulation whose g, η, D, seed or duration no longer match
`REGIMES` and the settings is simulated again. To store the four at once,
four at a time:

```bash
micromamba run -p ./.micromamba python sync_reg_toolbox/network/grid.py --reference --jobs 4
```

```python
from sync_reg_toolbox.network.grid import load_run, regime_run
data = load_run('data/grid_D2/g6.0_eta1.8.npz')
data = regime_run('AI')
```

## Measures of the grid

`figures/grid_metrics.py` computes the measures of every run of the grid:
the rate; CV_ISI, CV2 and L_V for regularity; the phase locking of the
neurons to the network rhythm (the signed square root of their mean PPC,
sgn⟨PPC⟩·√|⟨PPC⟩|) and the spectral entropy and the oscillatory power of
the network rate for synchrony; and the mean STTC and Pearson correlation of pairs of
excitatory neurons. They are computed once, only when all 400 runs are
stored, and cached in `data/grid_D2/metrics.csv`; a `metrics.csv` without
every run is refused. The column `plv` of `metrics.csv` is not the PLV
itself but the signed square root of the mean PPC,
sgn⟨PPC⟩·√|⟨PPC⟩|. The PPC estimates the squared PLV without the bias of
neurons with few spikes, so its square root is on the scale of a PLV; the
sign keeps a negative mean PPC (locking not distinguishable from chance)
below the runs with locking. Every grid script reads the D = 2 ms grid,
`data/grid_D2/` (`GRID_DIR` in `figures/settings.py`).

## Regimes from the maps, and the reference points

`figures/fig_grid_regimes.py` finds the regimes from the maps of the
measures, without thresholds: the borders between regimes are the lines
where the maps change fastest. Regularity is read from the maps of CV2 and
L_V, synchrony from those of the spectral entropy and of the phase
locking, measured by the signed square root of the mean PPC of the
neurons, sgn⟨PPC⟩·√|⟨PPC⟩| (an estimate of the PLV without the bias of
neurons with few spikes). The two maps of each axis are smoothed over 2
grid steps and treated as one two-color image, and a border is a ridge of
its rate of change (multichannel edge detection). The borders of an axis
cut the (g, η) plane into pieces, and each piece is labelled by its own
values (irregular where CV2 is higher, synchronous where √⟨PPC⟩ is
higher), so a weak border inside one regime does not create a new region.

In each region, the run farthest from every border is its most
representative example. On the D = 2 ms grid these are the AI, AR and SI
reference points (for SI, g = 6.4, 6.8 and 7.2 at η = 3.6 are equally
far). The SR reference point (g = 3.2, η = 1.0) lies close to the AR
border by choice: the cluster states deeper in the SR region (g ≤ 2.4),
with their strongly harmonic spectra, are less representative of the
regime. The figure marks the four reference points (`REGIMES`) on the
map of the regimes (panel G); panels E and F show how fast the maps of
each axis change. The script prints the borders and the runs farthest from
them. It reads `metrics.csv`; `--sigma` changes the smoothing.

```bash
micromamba run -p ./.micromamba python figures/fig_grid_regimes.py
```

## The data folder

`data/` is not in the repository. It holds the runs and the measures
computed from them, which the figures read instead of simulating again.
`fig_synchrony_index.py` is the exception: it needs the membrane
potentials, which are not stored, so it simulates AI and SI again each
time it runs, with the parameters and seed of `reference/`.
The `data/` folder of the figures of the chapter is on Zenodo
([doi:10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)). Every file can also
be made again with the commands below; the same seed gives the same spikes.

| File | Contents | Made by |
|---|---|---|
| `grid_D2/g<g>_eta<eta>.npz` | the spikes of one run of the grid, e.g. `g6.0_eta1.8.npz` | `sync_reg_toolbox/network/grid.py` |
| `grid_D2/summary.csv` | per run: g, η, mean E and I rate after 0.5 s (Hz), number of spikes, wall time (s), file | `sync_reg_toolbox/network/grid.py`, at the end |
| `grid_D2/metrics.csv` | per run, after 0.5 s: `rate` (Hz), mean `cv`, `cv2`, `lv` over the neurons with at least 20 spikes (`MIN_SPIKES` in `sync_reg_toolbox/helpers/trains.py`), dominant frequency `f_peak` (Hz), phase locking `plv` (not the PLV itself: the signed √ of the mean PPC, sgn⟨PPC⟩·√|⟨PPC⟩|), spectral entropy `se`, oscillatory `power`, mean `sttc` and Pearson `rho` of pairs of E neurons; NaN for quiescent runs (rate < 0.1 Hz) | `figures/grid_metrics.py` (`--recompute`: again) |
| `grid_D2/sttc_delta.csv` | per active run, the mean STTC of the pairs of `metrics.csv` with Δ = 1, 2 and 5 ms (`sttc_1ms`, `sttc_2ms`, `sttc_5ms`; the first equals `sttc` of `metrics.csv`) | `figures/fig_measure_space.py`, for the runs it lacks |
| `grid_D2/run.log` | the output of `sync_reg_toolbox/network/grid.py`, saved from the terminal | — |
| `reference/<name>.npz` | the four reference simulations, the same spikes as their runs of the grid | `sync_reg_toolbox/network/grid.py --reference`, or the first figure that uses each |
| `reference/independent/<name>.npz` | an independent run of each reference simulation (seed 12346), the control of `fig_ppc.py` | `figures/fig_ppc.py` |

From an empty `data/`, in this order (`metrics.csv` needs all 400 runs):

```bash
micromamba run -p ./.micromamba python sync_reg_toolbox/network/grid.py --jobs 4
micromamba run -p ./.micromamba python sync_reg_toolbox/network/grid.py --reference --jobs 4
micromamba run -p ./.micromamba python figures/grid_metrics.py
micromamba run -p ./.micromamba python figures/fig_measure_space.py
micromamba run -p ./.micromamba python figures/fig_ppc.py
```

Each `.npz` (compressed NumPy) holds:

- `i`: neuron of each spike, in time order (E cells 0 … 9999, then I
  cells 10000 … 12499)
- `counts`: number of spikes in each time step of dt. Spike times are on
  the dt grid, so the step of every spike is
  `np.repeat(np.arange(len(counts)), counts)` and its time that times dt
- `indegree_E`, `indegree_I`: number of E and I inputs of every neuron
- `min_isi_steps`: shortest ISI of the run in steps (≥ 21: none shorter
  than the refractory period; −1 if no neuron fired twice)
- the parameters: `g`, `eta`, `N`, `NE`, `CE`, `CI`, `dt` (s), `simtime`
  (s), `J_mV`, `D_ms`, `tau_ref_ms`, `n_seed`, `synapse`, `simulator`,
  `brian2_version`, `wall_time` (s)

A run read without the repository:

```python
import numpy as np
f = np.load('g6.0_eta1.8.npz')
t = np.repeat(np.arange(len(f['counts'])), f['counts']) * f['dt']   # s
i = f['i']                                                          # neuron
excitatory = i < f['NE']
```
