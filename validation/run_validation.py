"""
Validation of every measure of measures/ on synthetic spike trains.

One pipeline for all measures: for every case of cases.py and every check
of comparisons.py,

  1. our implementation and the reference implementation are applied to
     the same input, and their outputs are compared element by element
     (implementation check: are we computing the measure correctly?);
  2. the number shown in the matrix (the summary of our output) is compared
     with the analytical expectation of expected.py (behaviour check: does
     the measure give what theory says on data whose answer is known?);
  3. on the four cases that stand for Brunel's regimes (AI, AR, SR, SI),
     each regularity or synchrony measure is checked to put the two groups
     of regimes on opposite sides of some threshold (classification check).

Writes validation/output/validation_results.csv and the figure
validation/output/validation_matrix.pdf (and .png), and prints a summary.

Run from the repository root (about 3 minutes):
    python validation/run_validation.py
"""

import csv
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cases import make_cases
from comparisons import CHECKS
from expected import expected
from figure import make_figure

OUTPUT = os.path.join(HERE, 'output')
MATCH = 1e-9          # relative difference below which two outputs are equal

# the cases standing for Brunel's regimes, grouped by what each axis measures
GROUPS = {
    'regularity': {'irregularity': ('poisson', 'rhythmic'),           # AI, SI
                   'regularity': ('sync_regular', 'async_regular')},   # SR, AR
    'synchrony': {'synchrony': ('sync_regular', 'rhythmic'),          # SR, SI
                  'asynchrony': ('poisson', 'async_regular')},        # AI, AR
}


@dataclass
class Cell:
    """One check on one case: one cell of the matrix."""
    check: object
    case: object
    value: float              # summary of our output (shown in the matrix)
    reference_value: float    # same summary of the reference output
    difference: float         # max |ours - reference| / max |reference|
    reference_status: str     # 'match', 'convention', 'differs' or 'n/a'
    expect: object            # expected.Expect, or None
    theory_status: str        # 'agrees', 'disagrees' or 'none'


def compare_outputs(check, ours, reference):
    """Element-by-element comparison of our output with the reference.
    Returns (relative difference, status)."""
    ours = np.asarray(ours, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    if ours.shape != reference.shape:
        return np.inf, 'differs'
    nan = np.isnan(ours) | np.isnan(reference)
    if np.any(np.isnan(ours) != np.isnan(reference)):
        return np.inf, 'differs'          # NaN on one side only
    diff = np.max(np.abs(ours - reference)[~nan], initial=0.0)
    scale = np.max(np.abs(reference)[~nan], initial=0.0)
    relative = diff / scale if scale > 0 else diff
    if diff <= MATCH * scale or diff < 1e-12:
        return relative, 'match'
    if diff <= check.atol + check.rtol * scale:
        return relative, 'convention'
    return relative, 'differs'


def compare_with_theory(value, expect):
    if expect is None:
        return 'none'
    if np.isnan(expect.value):            # e.g. "no rhythm": no peak expected
        return 'agrees' if np.isnan(value) else 'disagrees'
    target = expect.value
    if expect.harmonic:                   # any multiple k * value, k >= 1
        target *= max(1, round(value / expect.value))
    return 'agrees' if abs(value - target) <= expect.tol else 'disagrees'


def run_check(check, case):
    ours, reference = check.compute(case)
    value = check.summary(ours, case)
    reference_value = check.summary(reference, case)
    if check.compare_on is None or case.key in check.compare_on:
        difference, status = compare_outputs(check, ours, reference)
    else:
        difference, status = np.nan, 'n/a'
    expect = expected(check.key, case)
    return Cell(check, case, value, reference_value, difference, status,
                expect, compare_with_theory(value, expect))


def separates_regimes(check, cells):
    """True if every case of the group where the measure should be higher
    is above every case of the other group (None if not applicable)."""
    if not check.axis:
        return None
    value = {cell.case.key: cell.value for cell in cells}
    groups = GROUPS[check.axis]
    high = [value[k] for k in groups[check.increases_with]]
    low = [value[k] for group, keys in groups.items()
           if group != check.increases_with for k in keys]
    return min(high) > max(low)


def write_csv(cells, separated, path):
    with open(path, 'w', newline='') as fh:
        out = csv.writer(fh)
        out.writerow(['measure', 'group', 'case', 'column', 'regime',
                      'ours', 'reference', 'reference_tool',
                      'max_rel_difference', 'reference_status',
                      'expected', 'tolerance', 'theory_status',
                      'separates_regimes'])
        for cell in cells:
            e = cell.expect
            out.writerow([cell.check.key, cell.check.group, cell.case.key,
                          cell.case.column, cell.case.regime,
                          f'{cell.value:.6g}', f'{cell.reference_value:.6g}',
                          cell.check.reference, f'{cell.difference:.3g}',
                          cell.reference_status,
                          '' if e is None else f'{e.value:.6g}',
                          '' if e is None else f'{e.tol:.3g}',
                          cell.theory_status,
                          {None: '', True: 'yes', False: 'no'}[
                              separated[cell.check.key]]])


def print_summary(cells, separated):
    print('\n' + '=' * 78)
    print(f"{'measure':22s} {'reference':12s} {'theory':>14s}  regimes")
    print('-' * 78)
    for check in CHECKS:
        mine = [c for c in cells if c.check is check]
        statuses = {c.reference_status for c in mine}
        worst = max((c.difference for c in mine
                     if c.reference_status != 'n/a'), default=np.nan)
        ref = ('differs' if 'differs' in statuses else
               'convention' if 'convention' in statuses else 'match')
        theory = [c.theory_status for c in mine]
        tested = sum(s != 'none' for s in theory)
        failed = [c.case.column for c in mine if c.theory_status == 'disagrees']
        sep = {None: '-', True: 'yes', False: 'no'}[separated[check.key]]
        print(f"{check.key:22s} {ref:10s} {worst:8.1e}  "
              f"{tested - len(failed)}/{tested} agree"
              f"{' (fails: ' + ','.join(failed) + ')' if failed else ''}  {sep}")
    print('=' * 78)


def main():
    os.makedirs(OUTPUT, exist_ok=True)
    start = time.time()
    cases = make_cases()
    print(f"cases built in {time.time() - start:.1f} s")
    cells = []
    for check in CHECKS:
        t0 = time.time()
        cells += [run_check(check, case) for case in cases]
        print(f"  {check.key:22s} {time.time() - t0:6.1f} s")
    separated = {check.key: separates_regimes(
        check, [c for c in cells if c.check is check]) for check in CHECKS}
    write_csv(cells, separated, os.path.join(OUTPUT, 'validation_results.csv'))
    print_summary(cells, separated)
    make_figure(cases, cells, separated, os.path.join(OUTPUT,
                                                      'validation_matrix'))
    print(f"done in {time.time() - start:.0f} s; results in {OUTPUT}")


if __name__ == '__main__':
    main()
