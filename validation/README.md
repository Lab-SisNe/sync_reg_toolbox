# Validation of the measures

This folder checks every measure of `sync_reg_toolbox/measures/` on synthetic
spike trains whose answer is known in advance. For each measure and each data
set, three values are put side by side:

- sync_reg, the value computed with this repository;
- the reference, the same value computed with an established package on
  exactly the same input;
- the expected value, derived from theory.

No tolerance is applied: the three values are shown together, to be
compared by eye.

## Running it

From the repository root:

```bash
micromamba run -p ./.micromamba python validation/run_validation.py
```

It writes to `validation/output/`:

- `validation_matrix` (PDF and PNG): one row per measure, one column per
  data set, each cell with the three values;
- `validation_matrix_simplified` (PDF and PNG): the same matrix with fewer
  measures (the rows left out are listed in `figure.py`);
- `validation_curves` (PDF and PNG): the full curves behind a few rows of
  the matrix (power spectrum, spike phases, coherence);
- `validation_results.csv`: all the values, and the largest difference
  between the toolbox output and the reference output.

## The data sets

Five populations of neurons, built so that their regularity and synchrony
are known:

- independent Poisson trains: irregular and asynchronous;
- identical copies of one Poisson train: fully synchronous;
- copies of one Poisson train with every spike slightly jittered: partly
  synchronous;
- periodic trains in two groups half a period apart: regular, with pairs
  in antiphase;
- independent Poisson trains whose rate follows a fast rhythm: irregular
  neurons in a rhythmic population.

The trains are drawn with Elephant's generators, not with code from this
repository, and their spike times are placed on the time grid of a Brian 2
simulation, as simulated spikes are.

## The references

Every measure is computed with the toolbox code and with a reference
package on the same spike trains or signals. Where the package follows
another convention (for example, the variance divided by n instead of
n - 1), it is called with the option that matches the toolbox's
definition, or its output is converted. A reference must not run the
code the toolbox itself calls: the Welch power spectrum and the coherence,
which the toolbox and Elephant both take from SciPy, are compared with
Matplotlib's implementation, and the aperiodic exponent and the spectral
prominence, which the toolbox fits with specparam, with PyRASA and
NeuroDSP.

| Package | Measures |
|---|---|
| [Elephant](https://elephant.readthedocs.io) | firing rate, ISI histogram, CV, CV₂, L_V, Fano factor, cross-correlogram, Pearson correlation, STTC, Victor–Purpura and van Rossum distances, population rates, multitaper power spectrum, spike-to-population PLV, continuous PLV, LFP proxies |
| [PySpike](https://github.com/mariomulansky/PySpike) | ISI-distance, SPIKE-distance |
| [Matplotlib](https://matplotlib.org) (`mlab`) | Welch power spectrum, coherence |
| [statsmodels](https://www.statsmodels.org) | autocovariance |
| [specparam](https://specparam-tools.github.io) | dominant frequency |
| [antropy](https://raphaelvallat.com/antropy) | spectral entropy |
| [neurolib](https://github.com/neurolib-dev/neurolib) | Kuramoto order parameter |
| [Spynal](https://github.com/sbrincat/spynal) | pairwise phase consistency |
| [PyRASA](https://github.com/schmidtfa/pyrasa) | aperiodic exponent (knee fit), spectral prominence |
| [NeuroDSP](https://neurodsp-tools.github.io) | aperiodic exponent (log-log fit) |

The synchrony index χ and the synaptic-current LFP proxy have no
reference package and are compared with theory only.

## The expected values

The expected value of each measure on each data set is derived from how
the data set was built, never from running a measure. Values that hold on
average (for example, CV = 1 for Poisson trains) differ from a finite
sample by sampling noise; identities (for example, identical trains are at
distance 0) hold exactly. Where there is no closed form, no expected
value is shown.

## Files

| File | What it holds |
|---|---|
| `cases.py` | the data sets |
| `comparisons.py` | every measure next to its reference |
| `expected.py` | the expected values and their derivations |
| `run_validation.py` | the pipeline: every measure on every data set, then the CSV and the figures |
| `figure.py` | the figures |

To add a measure, write a function that returns the toolbox output and the
reference output in `comparisons.py`, add it to the list `CHECKS`, and
add its expected values to `expected.py`.


