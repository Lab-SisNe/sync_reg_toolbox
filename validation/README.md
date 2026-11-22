# Validation of the measures

`validation/` checks every measure in `measures/` against synthetic spike
trains whose answer is known, in a single pipeline. It is separate from
`tests/`:

- `tests/` holds one unit test per module (hand-made examples and limits);
- `validation/` applies the same procedure to all measures and compares
  each one with an independent implementation.

This is the validation matrix (item 4a) asked for in step 1 of the plan:
*"before redoing any figure, every analysis function must be tested on
cases whose answer we know"*.

```bash
micromamba run -p ./.micromamba python validation/run_validation.py        # 3-5 min
micromamba run -p ./.micromamba python validation/diagnose_differences.py  # ~20 s
```

Run both from the repository root. They write to `validation/output/`:

- `validation_matrix.pdf` and `.png`: the figure;
- `validation_results.csv`: one row per measure and case, with our value,
  the reference value, the largest relative difference between the two
  outputs, the expectation, its tolerance and both verdicts.

## Three checks for every measure

Every measure goes through the same three checks, on each of the 7 cases.

1. **Implementation: ours vs. a reference.** Our function and a reference
   implementation get exactly the same input: the same spike trains, pairs
   or signal. Their full outputs are compared element by element (every
   neuron, pair, lag, frequency or time sample, not just a summary). The
   reference is the toolkit function listed in Table 1.4 of the chapter:
   Elephant or PySpike. Table 1.4 marks some measures as "own code"; for
   those, the reference is another established implementation, listed in
   the measures table below.
2. **Behaviour: ours vs. theory.** The number shown in the matrix is
   compared with the value derived analytically from how the case was
   built (`expected.py`).
3. **Classification: can the measure tell the regimes apart?** Four of
   the cases stand for Brunel's regimes: AI, AR, SR and SI. Each
   regularity measure should put the regular cases (SR, AR) on one side
   of some threshold and the irregular ones (AI, SI) on the other. Each
   synchrony measure should do the same for the synchronous cases
   (SR, SI) and the asynchronous ones (AI, AR).

## How bias is avoided

The aim is that nothing in the validation is tuned to make our code pass.

- **The data do not come from our code.** The random spike trains are
  drawn with Elephant's generators (`StationaryPoissonProcess`,
  `NonStationaryPoissonProcess`), not with `tests/helpers.py`. The
  population signals are built by plain integer binning, and the same
  signal goes to both implementations.
- **The data have the format of real data.** Every spike time is on
  Brian 2's 0.1 ms grid, with at most one spike per step. This is what
  exposed two of the differences below: they appear only when spikes fall
  exactly on a bin edge or exactly Δ apart.
- **Our functions are called as they are.** No measure was changed or
  wrapped to make it agree, and every difference found is reported
  below. Where a reference uses another convention, the reference is
  called with the option that matches our definition (for example
  `ddof=1`), or its output is converted by an exact factor (for example
  √2). Each such case is written in the docstring of its function in
  `comparisons.py`, and `diagnose_differences.py` shows that the
  conversion is exact.
- **Expectations and tolerances were fixed before the first run.** They
  come from the construction of each case. A statistical tolerance is
  Z = 4 standard errors, with the standard error derived (or bounded)
  from the statistics of the case, not estimated from our output. Exact
  identities have tolerance 1e-9. **One expectation was corrected after
  the first run** (f_peak in the antiphase case, see below); no tolerance
  was changed.
- **The theory check does not use the reference.** A measure can match
  Elephant and still disagree with theory; both verdicts are reported
  separately.

## The cases (`cases.py`)

All cases have N = 500 neurons, T = 20 s, mean rate ν = 20 Hz and seed
2026.

| Column | Case | Regime | Construction |
|---|---|---|---|
| A | `poisson` | AI | independent Poisson trains |
| B | `identical` | | N copies of one Poisson train |
| C | `jittered` | | copies of one Poisson train, each spike moved by N(0, 2 ms) |
| D | `antiphase` | | periodic, P = 50 ms; odd neurons shifted by P/2, so pairs (0,1), (2,3), … are in antiphase |
| E | `rhythmic` | SI | independent inhomogeneous Poisson trains, rate ν(1 + 0.8 cos 2π·140 Hz·t) |
| F | `sync_regular` | SR | periodic trains in phase (P = 50 ms), each spike moved by N(0, 1 ms) |
| G | `async_regular` | AR | periodic trains with random phase and rate (uniform 15–25 Hz), each spike moved by N(0, 1 ms) |

Inputs used by each kind of measure:

- **Single-neuron measures:** the first 100 neurons.
- **Pairwise measures:** the 50 pairs (0,1), (2,3), ….
- **Population measures:** all neurons. Their continuous input is the
  population rate in 1 ms bins.
- **Two-signal measures** (coherence, PLV): the rates of the two halves of
  the population. For the spike–population PLV, the phase comes from the
  rate of the *other* half, so a neuron's own spikes are never in the
  signal.

## The measures (`comparisons.py`)

Elephant modules are abbreviated as in Table 1.4: `st.` = `elephant.statistics`, `corr.` = `elephant.spike_train_correlation`, `dis.` = `elephant.spike_train_dissimilarity`, `spec.` = `elephant.spectral`, `ph.` = `elephant.phase_analysis`, `sig.` = `elephant.signal_processing`, `conv.` = `elephant.conversion`.

| Measure | Our function | Reference | Number in the matrix |
|---|---|---|---|
| Firing rate | `FR.neuron_rates_monitor` | `st.mean_firing_rate` | mean ν |
| ISI histogram | `ISI_hist.isi_histogram_monitor` | `st.isi` + `np.histogram` | fraction of ISIs < 1/(2ν) |
| CV_ISI | `ISI_CV.isi_cv_monitor` | `st.cv(st.isi, ddof=1)` | mean |
| CV₂ | `CV2.cv2_monitor` | `st.cv2` | mean |
| L_V | `LV.lv_monitor` | `st.lv` | mean |
| Cross-correlogram | `cross_correlation.cross_correlogram_pair` | `corr.cross_correlation_histogram` | normalized CCG in the 1 ms bin at τ = 0 |
| Pearson ρ (5 ms) | `pearson.pearson_pair` + `binned_counts` | `corr.correlation_coefficient` | mean |
| STTC (5 ms) | `STTC.sttc_pair` | `corr.spike_time_tiling_coefficient` | mean |
| Victor–Purpura (q = 100/s) | `victor_purpura.victor_purpura_pair` | `dis.victor_purpura_distance` | d/(n_A + n_B) |
| van Rossum (τ = 10 ms) | `van_rossum.van_rossum_pair` | `dis.van_rossum_distance` / √2 | d/√n̄ |
| ISI-distance | `spike_distances.isi_distance_pair` | PySpike `isi_distance` | mean |
| SPIKE-distance | `spike_distances.spike_distance_pair` | PySpike `spike_distance` | mean |
| Binned population rate | `pop_rate.binned_rate_monitor` | `st.time_histogram` | population Fano factor Var(r)NΔt/r̄ |
| Kernel population rate | `pop_rate_kernel.kernel_rate_monitor` | `st.instantaneous_rate` (Gaussian) | Var(r_h) relative to Poisson |
| χ (spikes) | `synchrony_index.synchrony_index_monitor` | *own code:* `st.instantaneous_rate` per neuron + the Golomb–Rinzel formula | χ |
| χ (signals) | `synchrony_index.synchrony_index_voltage_monitor` | *own code:* the formula written out | χ |
| Autocovariance | `autocovariance.autocovariance` (+ `oscillation_period`) | *own code:* statsmodels `acovf` | rhythm period (ms) |
| PSD, Welch | `PSD.psd` | `spec.welch_psd` | PSD over 200–400 Hz / (2ν/N) |
| PSD, multitaper | `PSD.multitaper_psd` | `spec.multitaper_psd` | same |
| f_peak | `PSD.peak_frequency` | specparam `SpectralModel` (Table 1.4) | f_peak (Hz) |
| Spectral entropy | `spectral_entropy.spectral_entropy` | *own code:* antropy `spectral_entropy` | H_S over 0–500 Hz |
| Spike–population PLV | `PLV.plv_monitor` | `sig.butter`, `sig.hilbert`, `ph.spike_triggered_phase`, `ph.mean_phase_vector` | mean PLV |
| LFP proxy, filtered spikes | `LFP.phenomenological_lfp` | *own code:* `st.instantaneous_rate` with a causal `ExponentialKernel` | Var(L) relative to Poisson |
| LFP proxy, synaptic currents | `LFP.lfp_proxy` | *own code:* the same spikes replayed through Brian 2 `Synapses` | events delivered / events sent |
| LFP proxy, smoothed rate | `LFP.lfp_rate_proxy` | *own code:* `st.instantaneous_rate` (Gaussian) | as the kernel rate |
| Coherence | `coherence.coherence` | `spec.welch_coherence` | coherence of the halves at 140 Hz |
| Continuous PLV | `PLV.plv_signal_pair` | `sig.butter` + `sig.hilbert` + `ph.phase_locking_value` (time samples passed as trials) | PLV of the halves |

For the five measures Table 1.4 marks as "own code", the references
above are the ones I suggest; they are no more than a suggestion and can
be replaced:

- **statsmodels `acovf`** is the standard autocovariance estimator.
- **antropy** is a widely used package for spectral entropy.
- For **χ**, no toolkit implements it. The reference filters each neuron
  with Elephant and applies the formula directly, without our blockwise
  FFT code.
- For the **synaptic-current proxy**, the reference is the simulator
  itself: Brian 2 delivers the spikes through real synapses, and we
  record what arrives at each neuron in each time step.

## Results

Every measure agrees with theory on every case that has a closed form
(136 checks; the other 53 cells have none). Every measure also agrees with its reference to rounding
error (≤ 1e-13), with two exceptions and three documented conventions:

| Measure | vs. reference | Cause | Where |
|---|---|---|---|
| **Pearson ρ** | **differs** (up to 3e-3 on a pair) | spikes exactly on a bin edge | **our code** |
| **STTC** | **differs** (up to 2e-2 on a pair) | (a) `<` vs `≤` Δ; (b) Elephant's window grows with time | (a) **convention**, (b) **Elephant** |
| PSD, multitaper | ≈ 9e-4 | periodic vs symmetric Slepian tapers | convention |
| f_peak | ≈ 1e-4 (within 1 Hz) | PSD bin vs centre of a fitted Gaussian | convention |
| LFP proxy, smoothed rate | ≈ 6e-5 | kernel normalization | convention |

`diagnose_differences.py` isolates each cause and shows that, once it is
accounted for, the two codes agree to ~1e-16.

### 1. Pearson ρ: spikes on a bin edge (our code)

`pearson.binned_counts` computes `floor((t - t_start) / bin)`. For a
spike exactly on a bin edge, float rounding can give the bin below; for
example, `0.595 / 0.005 = 118.99999999999999`. In the Poisson case, 14 of
the 796 spikes that sit on a 5 ms edge go to the previous bin. Elephant
handles this case, and so does our own `pop_rate.py`. With every spike
moved a quarter step off the edges, ours and Elephant agree to 2e-16.

- **Effect:** up to 3e-3 on the ρ of a pair, and about 1e-4 on the mean
  over 50 pairs. It matters only for spike times on a grid, which is what
  Brian produces.
- **Possible fix (not applied):** use the guard already in `pop_rate.py`:
  `np.floor(np.round((ts - t_start) / bin_size, 6))`.

### 2. STTC: what "within Δ" means

Two separate rules cause the difference:

- **(a) Strict or inclusive window.** Ours counts a coincidence when
  |t_a − t_b| < Δ; Elephant when |t_a − t_b| ≤ Δ. On the 0.1 ms grid, pairs
  exactly 5 ms apart are common: 75 among the Poisson pairs.
- **(b) Elephant's window widens over the recording.** Elephant tests
  coincidences with `np.isclose(t_a, t_b, atol=Δ)`. Its default
  `rtol=1e-5` widens the window to Δ + 1e-5·t, so at t = 20 s the 5 ms
  window is 5.2 ms. This looks like an Elephant bug, worth reporting
  upstream.

With both rules applied, our code reproduces Elephant to 1e-16.

- **Possible fix for (a), not applied:** `<` → `<=` in
  `STTC.coincidence_fraction`, if we want Elephant's convention; update
  the docstrings, which say "strictly closer".
- **(b)** has no fix on our side.

### 3. Conventions matched in `comparisons.py` (not differences)

- **Spike–population PLV.** Elephant's `ph.spike_triggered_phase` takes
  the sample `int((t − t0)/dt)`, so a spike exactly on a sample time can
  get the previous sample (25 of 40 050 spikes here). The comparison
  therefore gives Elephant the spike times moved by DT/4; they then agree
  exactly. This is an Elephant issue, not ours.
- **Multitaper PSD.** Elephant's `multitaper_psd` does not remove the
  mean, so it gets the mean-removed signal. It doubles the Nyquist bin,
  so that bin is left out. The remaining 0.09% comes from its periodic
  tapers (`dpss(sym=False)`, where ours are symmetric). With symmetric
  tapers its formula gives ours to 6e-16.
- **van Rossum.** Elephant normalizes by 2/τ, ours by 1/τ (van Rossum
  2001), so Elephant's values are divided by √2. One spike against an
  empty train gives 1 in Elephant and √½ in ours. Elephant integrates to
  infinity, so ours is compared with `t_end=np.inf`.
- **CV.** `st.cv` defaults to `ddof=0`, ours to n − 1, so it is called
  with `ddof=1`.
- **Exponential kernel.** Elephant's default cutoff of 5τ drops 0.7% of
  the kernel's area, so `cutoff=30` is used.
- **Hilbert transform.** Elephant pads to the next power of 2 by default,
  so it is called with `padding='none'`, as ours.
- **Smoothed-rate LFP proxy.** `scipy.ndimage.gaussian_filter1d` rescales
  the Gaussian cut at 4σ to unit sum; Elephant does not. Ours is a
  constant 1.000057 times Elephant's. The edges are left out, because
  ndimage reflects the signal there and Elephant pads with zeros.
- **f_peak.** specparam cannot fit the antiphase spectrum: its power is
  exactly 0 between the harmonics, and specparam takes log10. specparam is
  therefore compared only on the two cases where it fits (E, F), and only
  there, where a spectral peak is expected.

### 4. The expectation corrected after the first run

Before the first run, `expected.py` gave f_peak = 40 Hz for the antiphase
case, and the first run returned 80 Hz.

The rate of that case repeats every 25 ms. Every volley falls in a single
1 ms bin, so the binned rate is an exact comb, and **all its harmonics
have the same power**: 533.333 at 40, 80, …, 480 Hz, equal to 4e-16. The
40 Hz expectation assumed the harmonics decay, which holds for jittered
spikes (case F gives 20 Hz) but not here. The expectation is now "any
multiple of 40 Hz".

This is the only expectation changed after seeing a result.

### 5. Telling the regimes apart (right-hand column)

**Measures that separate the regimes:** all four regularity measures, and
the population and continuous-signal synchrony measures (χ, population
Fano factors, spectral entropy, PLV, coherence, LFP variance).

**Measures that don't:** STTC, Victor–Purpura, van Rossum and
SPIKE-distance cannot tell the SI case from the asynchronous ones at
these parameters. This is a property of the measures, not an
implementation error, since they match the references and theory:

- In SI, each neuron fires at 20 Hz in a 140 Hz rhythm, so in about one
  cycle in seven.
- The windows (Δ = 5 ms, 2/q = 20 ms, τ = 10 ms) span more than half a
  7.1 ms cycle.
- Two neurons therefore have almost the same coincidences as independent
  ones (STTC ≈ −0.006).

**Separating only by chance:** Pearson ρ and the CCG pass only
narrowly, and sampling noise could flip them. In SI, ρ = 0.008, against
0.000 for AI. This is the pitfall shown by Fig. 5 (ρ and STTC against the
time scale Δt).

## Not covered

- **Fano factor F, L_VR and PPC:** not implemented in `measures/` yet.
  Each would add one function to `comparisons.py` and one to
  `expected.py` (`st.fanofactor` and `st.lvr` are the references).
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
- **The functions taking the `run_brunel` dict** (`firing_rate`,
  `isi_cv`, `plv`, …). They only split E and I, or build the network
  rate, before calling the functions validated here. `LFP` is the
  exception: its dict functions are validated directly.

## Files

| File | What it holds |
|---|---|
| `cases.py` | the synthetic cases and what is known about each |
| `comparisons.py` | every measure next to its reference, the summaries, and the list `CHECKS` |
| `expected.py` | the analytical expectations, each with its derivation and tolerance |
| `run_validation.py` | the pipeline: runs every check on every case, writes the CSV and the figure |
| `figure.py` | the figure: rasters (A), matrix (B), PSD (C), spike phases (D), coherence (E) |
| `diagnose_differences.py` | the evidence for every difference and convention above |

To add a measure:

1. Write `compute(case) -> (ours, reference)` and a summary in
   `comparisons.py`, and add a `Check` to `CHECKS`.
2. Add its expectations to `expected.py`. Fix them, and their
   tolerances, before running.

## Versions used

Python 3.15, NumPy 2.5.4, SciPy 1.18.1, Brian 2 2.10.1, Elephant 1.2.1,
Neo 0.14.5, PySpike 0.9.0, specparam 2.0.0rc7, statsmodels 0.15.0,
antropy 0.2.3. Besides the packages of the main README:

```bash
micromamba run -p ./.micromamba python -m pip install elephant pyspike specparam statsmodels antropy
```
