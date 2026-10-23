# Tests of measures/coherence.py on cases with known answers.
#
# Run from the repository root:
#   python tests/test_coherence.py

import numpy as np
import scipy.signal

from helpers import COLORS, legend, panels, save, style
from measures.coherence import coherence, cross_spectrum
from measures.PLV import plv_signal_pair

rng = np.random.default_rng(0)
DT = 1e-3                   # s
T = 100.0                   # s
SEG = 0.5                   # s, Welch segments: 2 Hz resolution
n = int(T / DT)
t = np.arange(n) * DT


# --- 1. Same result as scipy.signal.coherence -----------------------------

x = rng.standard_normal(n)
y = x + rng.standard_normal(n)
f, C = coherence(x, y, DT, SEG)
assert np.allclose(C, scipy.signal.coherence(x, y, fs=1 / DT,
                                             nperseg=int(SEG / DT))[1])


# --- 2. Shared component plus noise: C = 1/4 ------------------------------

# x = s + n_x, y = s + n_y, equal variances: C = var(s)^2 / (var(s) + var(n))^2
s = rng.standard_normal(n)
f, C_shared = coherence(s + rng.standard_normal(n), s + rng.standard_normal(n),
                        DT, SEG)
print(f"shared + noise: mean C = {C_shared.mean():.3f} (expected 0.25)")
assert abs(C_shared.mean() - 0.25) < 0.02


# --- 3. Scaled and delayed copy: C = 1, phase of S_xy = -2 pi f d ---------

x = rng.standard_normal(n)
d = 5                                              # samples (5 ms)
y = 3 * np.roll(x, d)
f, C_copy = coherence(x, y, DT, SEG)
f, S_xy = cross_spectrum(x, y, DT, SEG)
low = (f > 0) & (f < 50)
assert np.median(C_copy) > 0.95
assert np.allclose(np.angle(S_xy[low]), -2 * np.pi * f[low] * d * DT, atol=0.05)


# --- 4. Independent signals: C ~ 1/K, not 0 -------------------------------

segments = np.array([0.05, 0.1, 0.25, 0.5, 1, 2])
K = 2 * T / segments - 1                           # 50% overlap
# mean over frequencies (without 0 Hz and Nyquist) and 3 realizations; the
# 50% overlap makes the segments not fully independent, so C is ~1/K
bias = [np.mean([coherence(rng.standard_normal(n), rng.standard_normal(n), DT,
                           seg)[1][1:-1].mean() for _ in range(3)])
        for seg in segments]
print("independent: mean C x K =", np.round(np.array(bias) * K, 2))
assert np.allclose(np.array(bias) * K, 1, atol=0.3)


# --- 5. Coherence vs PLV: locked phases, independent amplitudes ----------

# 40 Hz with a fixed 1 rad lag; amplitudes constant over 2 s epochs and
# drawn independently for x and y (or equal). The PLV ignores amplitudes
# (~1 in both cases); the coherence at 40 Hz is (sum a b)^2 / (sum a^2 sum b^2)
epochs = int(T / 2)
a_x = rng.uniform(0.2, 2, epochs)
cases = {'same amplitudes': a_x, 'independent amplitudes':
         rng.uniform(0.2, 2, epochs)}
plv_vs_coh = {}
for name, a_y in cases.items():
    x = np.repeat(a_x, n // epochs) * np.sin(2 * np.pi * 40 * t)
    y = np.repeat(a_y, n // epochs) * np.sin(2 * np.pi * 40 * t + 1.0)
    x += 0.05 * rng.standard_normal(n)
    y += 0.05 * rng.standard_normal(n)
    f, C = coherence(x, y, DT, SEG)
    c40 = C[np.argmin(np.abs(f - 40))]
    plv = plv_signal_pair(x, y, 1 / DT, (30, 50))
    expected = np.sum(a_x * a_y) ** 2 / (np.sum(a_x ** 2) * np.sum(a_y ** 2))
    plv_vs_coh[name] = (plv, c40, expected)
    print(f"{name:22s}: PLV = {plv:.3f}, C(40 Hz) = {c40:.3f} "
          f"(expected {expected:.3f})")
    assert plv > 0.98 and abs(c40 - expected) < 0.05


# --- Figure ---------------------------------------------------------------

fig, ax = panels(3)
keep = f <= 200
ax[0].plot(f[keep], C_shared[keep], color='k', lw=0.8, label='measured')
ax[0].axhline(0.25, color='C3', ls='--', lw=1, label='theory 1/4')
ax[0].set_ylim(0, 1)
ax[0].set_xlabel('f (Hz)')
ax[0].set_ylabel(r'$C_{xy}(f)$')
ax[0].set_title('shared signal + noise')
legend(ax[0])

ax[1].loglog(K, 1 / K, color='C3', lw=1, label='1/K')
ax[1].loglog(K, bias, 'o', color='k', markersize=3, label='measured')
ax[1].set_xlabel('number of segments K')
ax[1].set_ylabel(r'mean $C_{xy}$')
ax[1].set_title('independent signals')
legend(ax[1])

x_pos = np.arange(2)
ax[2].bar(x_pos - 0.2, [v[0] for v in plv_vs_coh.values()], width=0.4,
          color=COLORS[0], label='PLV')
ax[2].bar(x_pos + 0.2, [v[1] for v in plv_vs_coh.values()], width=0.4,
          color='k', label='C(40 Hz)')
ax[2].plot(x_pos + 0.2, [v[2] for v in plv_vs_coh.values()], '_', color='C3',
           markersize=12, mew=2, label='theory')
ax[2].set_xticks(x_pos, ['same', 'indep.'])
ax[2].set_xlabel('amplitudes')
ax[2].set_title('locked phases')
legend(ax[2])

style(ax)
save(fig, 'test_coherence')
