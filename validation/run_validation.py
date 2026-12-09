"""
Validation of every measure of sync_reg_toolbox/measures/ on synthetic
spike trains.

One pipeline for all measures: for every case of cases.py and every check
of comparisons.py,

  1. the toolbox implementation and the reference implementation are applied to
     the same input; the outputs are compared element by element, and the
     largest relative difference is recorded;
  2. the number shown in the matrix (the summary of the toolbox output) is put
     next to the same summary of the reference output and next to the
     analytical value of expected.py.

The three numbers are shown side by side for inspection; no tolerance is
applied.

Writes validation/output/validation_results.csv and three figures,
validation_matrix, validation_matrix_simplified and validation_curves
(.pdf and .png), and prints a summary. Run from the repository root:
    python validation/run_validation.py
"""

import csv
import os
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

from cases import make_cases
from comparisons import CHECKS
from expected import AnyMultiple, expected
from figure import NOT_IN_SIMPLIFIED, make_curves_figure, make_matrix_figure

OUTPUT = os.path.join(HERE, 'output')


@dataclass
class Cell:
    """One check on one case: one cell of the matrix."""
    check: object
    case: object
    value: float              # summary of the toolbox output (matrix value)
    reference_value: float    # same summary of the reference output (NaN if none)
    difference: float         # max |sync_reg - reference| / max |reference| (NaN if none)
    expected: object          # analytical value (see expected.py), or None


def relative_difference(sync_reg, reference):
    """Largest |sync_reg - reference| over all elements, relative to the
    largest |reference|. Elements that are NaN in both are skipped; NaN on
    one side only gives inf."""
    sync_reg = np.asarray(sync_reg, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    if sync_reg.shape != reference.shape:
        raise ValueError('outputs of different shapes')
    if np.any(np.isnan(sync_reg) != np.isnan(reference)):
        return np.inf
    ok = ~np.isnan(sync_reg)
    diff = np.max(np.abs(sync_reg - reference)[ok], initial=0.0)
    scale = np.max(np.abs(reference)[ok], initial=0.0)
    return diff / scale if scale > 0 else diff


def run_check(check, case):
    sync_reg, reference = check.compute(case)
    value = check.summary(sync_reg, case)
    applies = reference is not None and (check.compare_on is None
                                         or case.key in check.compare_on)
    if applies:
        reference_value = check.summary(reference, case)
        difference = relative_difference(sync_reg, reference)
    else:
        reference_value, difference = np.nan, np.nan
    return Cell(check, case, value, reference_value, difference,
                expected(check.key, case))


def expected_text(e):
    """The analytical value as text ('' if there is none)."""
    if e is None:
        return ''
    if isinstance(e, AnyMultiple):
        return f'k * {e.of:g}'
    if np.isnan(e):
        return 'no rhythm'
    return f'{e:.6g}'


def write_csv(cells, path):
    with open(path, 'w', newline='') as fh:
        out = csv.writer(fh)
        out.writerow(['measure', 'group', 'case', 'column', 'sync_reg',
                      'reference', 'reference_tool', 'max_rel_difference',
                      'expected'])
        for cell in cells:
            out.writerow([cell.check.key, cell.check.group, cell.case.key,
                          cell.case.column, f'{cell.value:.6g}',
                          f'{cell.reference_value:.6g}', cell.check.reference,
                          f'{cell.difference:.3g}',
                          expected_text(cell.expected)])


def print_summary(cells):
    """One line per measure: the largest relative difference to the
    reference, then sync_reg / reference / theory for every case."""
    for check in CHECKS:
        mine = [c for c in cells if c.check is check]
        differences = [c.difference for c in mine if np.isfinite(c.difference)]
        worst = f'{max(differences):.0e}' if differences else 'no ref.'
        row = []
        for cell in mine:
            ref = '-' if np.isnan(cell.reference_value) \
                else f'{cell.reference_value:.3g}'
            theory = expected_text(cell.expected) or '-'
            if isinstance(cell.expected, float) and np.isfinite(cell.expected):
                theory = f'{cell.expected:.3g}'
            row.append(f'{cell.case.column}: {cell.value:.3g} / {ref} / {theory}')
        print(f"{check.key:20s} {worst:>8s}   " + '   '.join(row))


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
    write_csv(cells, os.path.join(OUTPUT, 'validation_results.csv'))
    print('\nmeasure, max rel. difference to the reference, then for each '
          'case: sync_reg / reference / theory')
    print_summary(cells)
    make_matrix_figure(cases, cells, os.path.join(OUTPUT, 'validation_matrix'))
    make_matrix_figure(cases, cells,
                       os.path.join(OUTPUT, 'validation_matrix_simplified'),
                       leave_out=NOT_IN_SIMPLIFIED)
    make_curves_figure(cases, os.path.join(OUTPUT, 'validation_curves'))
    print(f"done in {time.time() - start:.0f} s; results in {OUTPUT}")


if __name__ == '__main__':
    main()
