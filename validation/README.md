# Validation of the measures

`validation/` checks every measure in `measures/` on synthetic spike
trains whose answer is known, in a single pipeline. It is separate from
`tests/`:

- `tests/` holds one unit test per module (hand-made examples and limits);
- `validation/` applies the same procedure to every measure and puts our
  value next to that of an independent implementation and next to its
  analytical value.

```bash
micromamba run -p ./.micromamba python validation/run_validation.py   # 3-5 min
```

Run it from the repository root; it needs about 4 GB of memory (the
traces given to neurolib, see below). It writes to `validation/output/`:

- `validation_matrix.pdf` and `.png`: the matrix of results, with a
  raster of each case below its name;
- `validation_curves.pdf` and `.png`: the full curves behind three rows of
  the matrix, for the independent Poisson and rhythmic cases: (A) PSD of
  the population rate against the shot-noise floor 2ν/N, (B) phases of the
  spikes relative to the rhythm of the other half of the population
  against the expected density, (C) coherence of the two halves against
  the bias 1/K_eff of unrelated signals;
- `validation_results.csv`: one row per measure and case, with our value,
  the reference value, the largest relative difference between the two
  outputs and the analytical value.

## What is compared

For every measure and every case, the matrix shows three numbers side by
side:

1. **ours:** our value;
2. **ref:** the same number computed with a reference implementation, on
   exactly the same input (the same spike trains, pairs or signal);
3. **theory:** the value derived analytically from how the case was built
   (`expected.py`).

No tolerance is applied: the numbers are there to be compared by eye.
Where the theory holds on average (e.g. CV = 1 for Poisson trains), ours
differs from it by sampling noise; identities (e.g. identical trains have
distance 0) hold exactly.

The full outputs of ours and of the reference are also compared element by
element: every neuron, pair, lag, frequency or time sample, not just the
number shown. The largest relative difference is written to the CSV
(`max_rel_difference`).

### Design choices

- **The data do not come from the code under test.** The random spike
  trains are drawn with Elephant's generators (`StationaryPoissonProcess`,
  `NonStationaryPoissonProcess`), not with `tests/helpers.py`. The
  population signals are built by plain integer binning, and the same
  signal goes to both implementations.
- **The data have the format of simulated data.** Every spike time is on
  Brian 2's 0.1 ms grid, with at most one spike per step. Spikes then fall
  exactly on bin edges or exactly Δ apart, where codes that differ only in
  float rounding or in `<` vs `≤` give different answers (see below).
- **Our functions are called as they are.** Where a reference uses
  another convention, it is called with the option that matches our
  definition (for example `ddof=1`), and the docstring of its function in
  `comparisons.py` says so. Every function that takes the step of the
  spike-time grid (`dt`) is given `dt=DT`. The LFP proxies and the spike–population PLV
  are the exception: there Elephant keeps its defaults, and the
  differences that follow are listed below.

## The cases (`cases.py`)

All cases have N = 500 neurons, T = 20 s, mean rate ν = 20 Hz and seed 1.

| Column | Case | Construction |
|---|---|---|
| A | `poisson` | independent Poisson trains |
| B | `identical` | N copies of one Poisson train |
| C | `jittered` | copies of one Poisson train, each spike moved by N(0, 2 ms) |
| D | `antiphase` | periodic, P = 50 ms; odd neurons shifted by P/2, so pairs (0,1), (2,3), … are in antiphase |
| E | `rhythmic` | independent inhomogeneous Poisson trains, rate ν(1 + 0.8 cos 2π·140 Hz·t) |

Inputs used by each kind of measure:

- **Single-neuron measures:** the first 100 neurons.
- **Pairwise measures:** the 50 pairs (0,1), (2,3), ….
- **Population measures:** all neurons. Their continuous input is the
  population rate in 1 ms bins.
- **Two-signal measures** (coherence, PLV): the rates of the two halves of
  the population. For the spike–population PLV, the phase comes from the
  rate of the *other* half, so a neuron's own spikes are never in the
  signal.
- **Kuramoto order parameter:** all neurons; ρ(t) is sampled every 0.1 ms
  in [0.5, 19.5) s, and the phases are built from all the spikes.
- **PPC:** the spike–population PPC of the first 100 neurons, and the
  spike–spike PPC_ij of the 50 pairs (0,1), (2,3), …, against the rate of
  all the *other* neurons in bins of 0.1 ms, band-passed at 120–160 Hz.
  Spikes within 0.1 s of either end are left out (the defaults of
  `PPC.py`).

## The measures (`comparisons.py`)

Elephant modules are abbreviated: `st.` = `elephant.statistics`, `corr.` = `elephant.spike_train_correlation`, `dis.` = `elephant.spike_train_dissimilarity`, `spec.` = `elephant.spectral`, `ph.` = `elephant.phase_analysis`, `sig.` = `elephant.signal_processing`, `conv.` = `elephant.conversion`.

| Measure | Our function | Reference | Number in the matrix |
|---|---|---|---|
| Firing rate | `FR.neuron_rates_monitor` | `st.mean_firing_rate` | mean ν |
| ISI histogram | `ISI_hist.isi_histogram_monitor` | `st.isi` + `np.histogram`, edges half a step lower | fraction of ISIs < 1/(2ν) |
| CV_ISI | `ISI_CV.isi_cv_monitor` | `st.cv(st.isi, ddof=1)` | mean |
| CV₂ | `CV2.cv2_monitor` | `st.cv2` | mean |
| L_V | `LV.lv_monitor` | `st.lv` | mean |
| Fano factor (w = 100 ms) | `FF.fano_factor_monitor` | `st.fanofactor` × n/(n − 1), windows cut with `time_slice` half a step earlier | mean |
| Cross-correlogram | `cross_correlation.cross_correlogram_pair` | `corr.cross_correlation_histogram` | normalized CCG in the 1 ms bin at τ = 0 |
| Pearson ρ (5 ms) | `pearson.pearson_pair` + `binned_counts` | `corr.correlation_coefficient` | mean |
| STTC (5 ms) | `STTC.sttc_pair` | `corr.spike_time_tiling_coefficient` | mean |
| Victor–Purpura (q = 100/s) | `victor_purpura.victor_purpura_pair` | `dis.victor_purpura_distance` | d/(n_A + n_B) |
| van Rossum (τ = 10 ms) | `van_rossum.van_rossum_pair` | `dis.van_rossum_distance` / √2 | d/√n̄ |
| ISI-distance | `spike_distances.isi_distance_pair` | PySpike `isi_distance` | mean |
| SPIKE-distance | `spike_distances.spike_distance_pair` | PySpike `spike_distance` | mean |
| Binned population rate | `pop_rate.binned_rate_monitor` | `st.time_histogram` | population Fano factor Var(r)NΔt/r̄ |
| Kernel population rate | `pop_rate_kernel.kernel_rate_monitor` | `st.instantaneous_rate` (Gaussian) | Var(r_h) relative to Poisson |
| χ (spikes) | `synchrony_index.synchrony_index_monitor` | none | χ |
| χ (signals) | `synchrony_index.synchrony_index_voltage_monitor` | none | χ |
| Kuramoto order parameter | `kuramoto.kuramoto_profile_monitor` | neurolib `utils.functions.kuramoto` | R, the time average of ρ(t) |
| Autocovariance | `autocovariance.autocovariance` (+ `oscillation_period`) | statsmodels `acovf` | rhythm period (ms) |
| PSD, Welch | `PSD.psd` | `spec.welch_psd` | PSD over 200–400 Hz / (2ν/N) |
| PSD, multitaper | `PSD.multitaper_psd` | `spec.multitaper_psd` | same |
| f_peak | `PSD.peak_frequency` | specparam `SpectralModel` | f_peak (Hz) |
| Spectral entropy | `spectral_entropy.spectral_entropy` | antropy `spectral_entropy` | H_S over 0–500 Hz |
| Spike–population PLV | `PLV.plv_monitor` | `sig.butter`, `sig.hilbert`, `ph.spike_triggered_phase`, `ph.mean_phase_vector` | mean PLV |
| Spike–population PPC | `PPC.ppc_monitor` | `sig.butter` + `sig.hilbert` for the phase, Spynal `spike_field_ppc` | mean PPC |
| Spike–spike PPC_ij | `PPC.ppc_pairs_monitor` | `sig.butter` + `sig.hilbert`, three Spynal `spike_field_ppc` converted exactly | mean PPC_ij |
| LFP proxy, filtered spikes | `LFP.phenomenological_lfp` | `st.instantaneous_rate` with a causal `ExponentialKernel`, default cutoff | Var(L) relative to Poisson |
| LFP proxy, synaptic currents | `LFP.lfp_proxy` | none | events delivered / events sent |
| LFP proxy, smoothed rate | `LFP.lfp_rate_proxy` | `st.instantaneous_rate` (Gaussian), defaults | as the kernel rate |
| Coherence | `coherence.coherence` | `spec.welch_coherence` | coherence of the halves at 140 Hz |
| Continuous PLV | `PLV.plv_signal_pair` | `sig.butter` + `sig.hilbert` + `ph.phase_locking_value` (time samples passed as trials) | PLV of the halves |

The synchrony index χ and the synaptic-current LFP proxy have no
reference implementation: they are compared with theory only.

## Differences from the references

Every measure gives the same output as its reference to rounding error
(≤ 1e-13; ≤ 2e-12 for the Kuramoto order parameter, see §7), except
these:

| Measure | Largest difference | Cause | Where |
|---|---|---|---|
| **STTC** | 1e-2 on a pair | Elephant's window grows with time | **Elephant** |
| **Spike–population PPC, spike–spike PPC_ij** | 8e-7 relative (7e-5 in case A, where the PPC values are near 0) | ours removes a neuron's own spikes through a fixed kernel | ours, by design (§6) |
| **Spike–population PLV** | 2e-3 on a neuron | Elephant gives some spikes on a sample time the previous sample | **Elephant** |
| **LFP proxy, filtered spikes** | 7e-3 relative | Elephant cuts the exponential kernel at 5τ | Elephant's default |
| **LFP proxy, smoothed rate** | 3e-4 relative | the Gaussian kernel: cut at 4σ and rescaled (ours), cut at 5σ (Elephant) | defaults of each |

Two more measures differ slightly, but only through a convention of the
reference:

| Measure | Relative difference | Cause |
|---|---|---|
| PSD, multitaper | 9e-4 | Elephant's periodic Slepian tapers (ours are symmetric) |
| f_peak | 2e-5 | a PSD bin (ours) vs the centre of a fitted Gaussian (specparam) |

### 1. STTC: what "within Δ" means

Both codes count a coincidence when |t_a − t_b| ≤ Δ. On the 0.1 ms grid,
two things decide which spike pairs that rule includes:

- **Spike pairs exactly Δ apart.** On the grid, spikes exactly 5 ms
  (50 steps) apart are common: 67 spike pairs in the Poisson case, 208
  among the jittered copies and 81 in the rhythmic case. In floats, the
  difference of their times comes out slightly below or slightly above
  0.005 s, so a plain `<= Δ` would miss some of them. Given the step of
  the grid (`dt`), ours compares the times in whole steps, which is
  exact; the validation passes `dt=DT`. Without `dt`, ours widens Δ by
  1 ns, which counts the same pairs on grid data. Both count all of
  them, as Elephant does.
- **Elephant's window widens over the recording.** Elephant tests
  coincidences with `np.isclose(t_a, t_b, atol=Δ)`. Its default
  `rtol=1e-5` widens the window to Δ + 1e-5·t, so at t = 20 s the 5 ms
  window is 5.2 ms. This looks like an Elephant bug. Elephant therefore
  also counts spike pairs a little more than 5 ms apart: 32 in the
  Poisson case, 100 among the jittered copies and 39 in the rhythmic case.
  The STTC of a pair differs by up to 1e-2, and the mean in the matrix by
  1.4e-3 (A), 3.3e-3 (C) and 1.5e-3 (E).

With Elephant's window Δ + 1e-5·t in place of Δ, our code reproduces
Elephant to 1e-16. The difference has no fix on our side.

### 2. Spike–population PLV: the sample at a spike

Elephant's `ph.spike_triggered_phase` takes the sample `int((t − t0)/dt)`,
so a spike exactly on a sample time can get the previous sample: 18 of the
40 083 spikes in case A. Ours rounds before taking the floor and keeps such
a spike in its own sample. Elephant is given the spike times as they are,
so the PLV of a neuron differs by up to 2e-3, and the mean PLV in the
matrix by 5e-5. With the spikes moved a quarter step off the sample
times, the two agree exactly.

### 3. LFP proxies: Elephant with its defaults

Elephant is called with its default kernel cutoff, 5σ or 5τ. The
filtered-spikes proxy is causal by definition, so its exponential kernel
is not centred; Elephant centres kernels on their median by default.

- **Filtered spikes.** Ours does not cut the exponential kernel; Elephant
  cuts it 5τ after each spike, dropping e⁻⁵ = 0.7% of its area. The
  outputs differ by up to 7e-3 of their largest value, and the variance in
  the matrix by up to 1.3% (case D: 132.4 against 130.7). With Elephant's cutoff raised to 30τ,
  the two agree to rounding error.
- **Smoothed rate.** Ours (`scipy.ndimage.gaussian_filter1d`) cuts the
  Gaussian at 4σ and rescales it to unit sum; Elephant cuts it at 5σ and
  does not rescale it. The outputs differ by up to 3e-4. They are compared
  5σ away from the edges: there ndimage reflects the signal, while
  Elephant pads it with zeros.

### 4. Conventions matched in `comparisons.py`

- **Multitaper PSD.** Elephant's `multitaper_psd` does not remove the
  mean, so it gets the mean-removed signal. It doubles the Nyquist bin,
  so that bin is left out. The remaining 0.09% comes from its periodic
  tapers (`dpss(sym=False)`, where ours are symmetric). With symmetric
  tapers its formula gives ours to 7e-16.
- **van Rossum.** Elephant normalizes by 2/τ, ours by 1/τ (van Rossum
  2001), so Elephant's values are divided by √2: one spike against an
  empty train gives 1 in Elephant and √½ in ours. Elephant integrates to
  infinity, so ours is compared with `t_end=np.inf`.
- **CV.** `st.cv` defaults to `ddof=0`, ours to n − 1, so it is called
  with `ddof=1`.
- **Fano factor.** `st.fanofactor` divides the variance of the counts by
  n, ours by n − 1 (as CV_ISI), so its values are multiplied by
  n/(n − 1), an exact conversion. It takes the windows of a neuron as a
  list of spike trains, cut with neo's `time_slice`, which keeps both ends
  of a window. The windows are therefore moved half a step earlier: on the
  grid they then hold the same spikes as ours, [t_k, t_k + w).
- **ISI histogram.** On the grid every ISI is a whole number of 0.1 ms
  steps, and with 1 ms bins one ISI in ten lies exactly on a bin edge
  (in the antiphase case, all of them: every ISI is 50 ms). In floats such
  an ISI comes out slightly below or above the edge, and `np.histogram`
  would put those below in the lower bin. Ours bins the ISIs in whole
  steps (`dt=DT`), so an ISI on an edge is always in the bin that starts
  there. `np.histogram` is given the same edges moved half a step down,
  between grid points, where rounding cannot move an ISI across them; the
  two then agree exactly.
- **Hilbert transform.** Elephant pads to the next power of 2 by default,
  so it is called with `padding='none'`, as ours, for the continuous PLV,
  the spike–population PLV and the PPC.
- **f_peak.** specparam is compared only on case E, the only case with a
  single spectral peak to find: A–C have flat spectra. specparam cannot
  fit the antiphase spectrum (D), because its power is exactly 0 between
  the harmonics and specparam takes log10.
- **Kuramoto order parameter (neurolib).** neurolib's `kuramoto` takes
  one trace per neuron, finds the spikes as the peaks of the trace
  (`scipy.signal.find_peaks`) and ramps the phase linearly from 0 to 2π
  between consecutive peaks, as ours. It is given traces with a 1 at
  every spike and 0 elsewhere, and:
  - the traces are sampled every half step (0.05 ms), with the spike of
    step k at sample 2k. On the 0.1 ms grid, two spikes of a neuron one
    step apart (one interval in 500 at 20 Hz) would form a flat peak of
    two samples, which `find_peaks` counts once. Its output is read every
    second sample, at the times k·0.1 ms of ours. The traces
    (500 × 400 000 samples) take 1.6 GB, and neurolib makes a copy of the
    same size for the phases;
  - `distance=None` and `prominence=None`, so that no peak is filtered
    out: with the defaults (10 samples and 5) it would drop spikes closer
    than 10 samples, and every peak of height 1, i.e. all of them.
    Computing prominences would also take about a minute per case;
  - the comparison window is [0.5, 19.5) s, where every neuron has fired
    before and fires after. neurolib takes the first and the last sample
    of each trace as spikes: it ramps the phase of a neuron from the start
    of the trace to its first spike, and from its last spike to the end of
    the trace. Ours leaves the neuron out there (no phase is defined).
    Inside the window the two definitions coincide.
- **PPC (Spynal).** Spynal's `spike_field_ppc` takes a boolean spike
  array and a signal on the same samples. It is given, as spectral data
  (`data_type='spectral'`), the analytic signal of the rate of the other
  neurons, computed with Elephant (`sig.butter`, `sig.hilbert`, as for the
  PLV), and the spikes at their own samples (the spike of step k at
  sample k, an integer index, so a spike on a sample time is never moved
  to the previous one as by `ph.spike_triggered_phase`, §2). The spikes
  within 0.1 s of either end are left out of the array, as in ours, and a
  single window covers the whole recording (`timewins=[[0, T]]`), so that
  all the spikes are pooled. Each neuron's spikes are one trial, so that
  spikes of i and j at the same step are both kept. Spynal computes
  (n PLV² − 1)/(n − 1), the same estimator as ours.
- **Spike–spike PPC_ij.** Spynal has no spike–spike PPC. With
  S = Σ_k exp(iθ_k) over a set of M spikes, |S|² = M(M − 1)·PPC + M, so
  PPC_ij = Re(S_i S_j*)/(M_i M_j) follows from Spynal's PPC of the spikes
  of i, of j and of both pooled:
  PPC_ij = [M(M − 1)·PPC_both − M_i(M_i − 1)·PPC_i − M_j(M_j − 1)·PPC_j]
  / (2 M_i M_j), with M = M_i + M_j, an exact conversion.

### 5. f_peak in the antiphase case

The rate of the antiphase case repeats every 25 ms. Every volley falls in
a single 1 ms bin, so the binned rate is an exact comb, and all its
harmonics of 40 Hz have the same power (533.333 at 40, 80, …, 480 Hz,
equal to 4e-16). f_peak can therefore be any multiple of 40 Hz: the matrix
shows "k × 40" as the analytical value, and which harmonic `peak_frequency`
returns is decided by rounding (80 Hz here).

### 6. PPC: removing a neuron's own spikes

Ours bins all the spikes once, computes the analytic signal of the
population rate, and removes from it, at each spike of neuron i, the
response of band-pass + Hilbert transform to i's own spikes, through a
fixed kernel (see `PPC.py`). The reference builds the rate of the other
neurons anew for every neuron (or pair) and filters it from scratch. The
two are the same linear operation except where filtering is not a fixed
kernel: near the ends of the signal, where `sosfiltfilt` pads it, and over
its whole length, because the Hilbert transform is computed with a
circular FFT. On 20 neurons of case A the PPC differs by up to 6e-8 with
the default edge of 0.1 s, and 2e-8 with the spikes kept 1 s from the
ends; cutting the kernel at 1e-12 of its peak instead of 1e-6 changes
nothing. Relative to the PPC values, which are near 0 in case A, this is
3e-5 (PPC) and 7e-5 (PPC_ij); in the other cases at most 8e-7.

### 7. Kuramoto order parameter

- **Rounding.** Ours computes the fraction of the interval elapsed in
  seconds, (t − t_m)/(t_m+1 − t_m); neurolib in samples,
  (k − k_m)/(k_m+1 − k_m). ρ(t) differs by up to 2e-12 relative.
- **Case D.** Two equal groups half a cycle apart give ρ(t) = 0 exactly,
  and both outputs are rounding error (mean 3e-14 for ours, 1e-16 for
  neurolib). The relative difference in the CSV (226) is the ratio of the
  two, not a difference.
- **The ends of the recording.** Within a few mean interspike intervals
  of either end of a recording, ρ(t) is inflated, in both codes (see the
  notes of `kuramoto.py`). The window, 0.5 s (10 mean intervals) from
  each end, is far enough that the values in the matrix match the theory.

## Not covered

- **The `*_monitor` wrappers of the pairwise measures** draw random
  pairs, so the validation calls the `*_pair` functions on fixed pairs.
  The wrappers only select and sort spikes before calling the same
  functions.
- **`van_rossum_pair` with a finite `t_end`**, as `van_rossum_monitor`
  uses: Elephant integrates to infinity, so only `t_end=np.inf` is
  compared. The finite version differs by the exact tail term described
  in its docstring.
- **The exponential-synapse branch of `LFP.synaptic_currents`:**
  `run_brunel` only uses delta synapses.
- **`kuramoto_order_monitor`** only averages the ρ(t) of
  `kuramoto_profile_monitor`, as the matrix does.
- **The functions taking the `run_brunel` dict** (`firing_rate`,
  `isi_cv`, `plv`, `ppc`, `ppc_pairs`, `kuramoto_order`, …). They only
  split E and I, build the network rate or draw random pairs, before
  calling the functions validated here. `LFP` is the exception: its dict
  functions are validated directly.

## Files

| File | What it holds |
|---|---|
| `cases.py` | the synthetic cases and what is known about each |
| `comparisons.py` | every measure next to its reference, the summaries, and the list `CHECKS` |
| `expected.py` | the analytical values, each with its derivation |
| `run_validation.py` | the pipeline: runs every check on every case, writes the CSV and the figures |
| `figure.py` | the two figures: the matrix (with a raster of each case) and the curves (PSD, spike phases, coherence) |

To add a measure:

1. Write `compute(case) -> (ours, reference)` and a summary in
   `comparisons.py`, and add a `Check` to `CHECKS`. A measure without a
   reference returns `None` as reference.
2. Add its analytical values to `expected.py`.

## Versions used

Python 3.15, NumPy 2.5.4, SciPy 1.18.1, Brian 2 2.10.1, Elephant 1.2.1,
Neo 0.14.5, PySpike 0.9.0, specparam 2.0.0rc7, statsmodels 0.15.0,
antropy 0.2.3, neurolib 0.6.2, Spynal 0.1.5, Numba 0.68.1. Besides the
packages of the main README:

```bash
micromamba run -p ./.micromamba python -m pip install elephant pyspike specparam statsmodels antropy
micromamba run -p ./.micromamba python -m pip install --no-deps neurolib spynal
```

neurolib and Spynal are installed without their dependencies: the two
functions used here need only NumPy, SciPy and, for neurolib, Numba
(installed with antropy). Their full lists of dependencies (pypet,
jitcdde, h5py, …) are for other parts of the packages.
