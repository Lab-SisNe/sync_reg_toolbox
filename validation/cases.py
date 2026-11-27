"""
The synthetic data sets of the validation: the columns of the validation
matrix.

Each case is a population of N neurons whose regularity and synchrony are
known by construction, so the value of every measure can be predicted
before computing it (see expected.py). The random spike trains are drawn
with Elephant's generators, not with code from this repository, so the
data do not come from the code under test.

All spike times are put on the 0.1 ms grid of a Brian 2 simulation and a
neuron fires at most once per step, as in the network: the measures are
validated on data in the format they will be used on.

    key          column  what is known
    poisson        A     independent homogeneous Poisson trains
    identical      B     N copies of one Poisson train
    jittered       C     copies of one Poisson train, each spike moved by Gaussian jitter
    antiphase      D     periodic trains; odd neurons shifted by half a period
    rhythmic       E     independent Poisson trains, rate modulated at 140 Hz
"""

from dataclasses import dataclass, field

import neo
import numpy as np
import quantities as pq
from elephant.spike_train_generation import (NonStationaryPoissonProcess,
                                             StationaryPoissonProcess)

SEED = 1
T = 20.0                  # s, duration of every case
DT = 1e-4                 # s, time grid of the spike times (Brian 2 default)
N = 500                   # neurons per case
NU = 20.0                 # Hz, mean firing rate of every case

JITTER_COPIES = 2e-3      # s, s.d. of the jitter of the copies (case C)
PERIOD = 1 / NU           # s, period of the antiphase case (D)
F0 = 140.0                # Hz, frequency of the rate modulation (case E)
DEPTH = 0.8               # modulation depth m of the rate (case E)


@dataclass
class Case:
    key: str                 # e.g. 'poisson'
    column: str              # letter of the column in the figure
    title: str               # column title in the figure
    trains: list             # N arrays of spike times (s), sorted, on the DT grid
    known: dict = field(default_factory=dict)   # what is known by construction


def on_grid(times):
    """Spike times rounded to the DT grid (as a simulator records them),
    inside [0, T), sorted, at most one spike per step."""
    times = np.round(np.asarray(times, dtype=float) / DT) * DT
    return np.unique(times[(times >= 0) & (times < T)])


def poisson_trains(n):
    """n independent Poisson trains of rate NU, drawn with Elephant."""
    process = StationaryPoissonProcess(rate=NU * pq.Hz, t_start=0 * pq.s,
                                       t_stop=T * pq.s)
    return [on_grid(train.magnitude)
            for train in process.generate_n_spiketrains(n)]


def make_cases():
    """The five cases, always the same (fixed seed)."""
    np.random.seed(SEED)        # Elephant's generators use NumPy's global RNG
    jitter = np.random.default_rng(SEED)
    cases = []

    # A. Independent Poisson: irregular and asynchronous
    cases.append(Case('poisson', 'A', 'Independent\nPoisson',
                      poisson_trains(N), dict(rate=NU)))

    # B. Identical copies of one Poisson train: synchronous, no rhythm
    master = poisson_trains(1)[0]
    cases.append(Case('identical', 'B', 'Identical\ncopies',
                      [master.copy() for _ in range(N)],
                      dict(rate=NU, n_master=len(master))))

    # C. Copies of one Poisson train, every spike of every copy moved by
    #    Gaussian jitter of s.d. JITTER_COPIES
    master = poisson_trains(1)[0]
    copies = [on_grid(master + jitter.normal(0, JITTER_COPIES, master.size))
              for _ in range(N)]
    cases.append(Case('jittered', 'C', 'Jittered copies\n(σ = 2 ms)',
                      copies, dict(rate=NU, n_master=len(master),
                                   master=master, sigma=JITTER_COPIES)))

    # D. Periodic trains (period P, first spike at P/4); odd neurons are
    #    shifted by P/2, so the pairs (0, 1), (2, 3), ... are in antiphase
    base = np.arange(PERIOD / 4, T, PERIOD)
    trains = [on_grid(base if i % 2 == 0 else base + PERIOD / 2)
              for i in range(N)]
    cases.append(Case('antiphase', 'D', 'Periodic,\nhalf-period shift',
                      trains, dict(rate=NU, period=PERIOD)))

    # E. Independent inhomogeneous Poisson trains with rate
    #    NU (1 + DEPTH cos(2 pi F0 t)): irregular neurons, synchronous
    #    population rhythm
    t = np.arange(int(round(T / DT))) * DT
    rate = NU * (1 + DEPTH * np.cos(2 * np.pi * F0 * t))
    rate_signal = neo.AnalogSignal(rate[:, None], units='Hz',
                                   sampling_period=DT * pq.s, t_start=0 * pq.s)
    process = NonStationaryPoissonProcess(rate_signal)
    trains = [on_grid(train.magnitude)
              for train in process.generate_n_spiketrains(N)]
    cases.append(Case('rhythmic', 'E', 'Rhythmic\n(140 Hz)', trains,
                      dict(rate=NU, f0=F0, depth=DEPTH)))
    return cases
