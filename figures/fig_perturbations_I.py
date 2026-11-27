# Figure: sensitivity of the mean pairwise STTC, the median L_V and the
# spectral entropy H_S to controlled perturbations of the recorded data, in
# the AI and SI anchor regimes, for the inhibitory neurons: the figure of
# fig_perturbations_E.py (see its description), on the I population.
#
# Run from the repository root:
#   python figures/fig_perturbations_I.py
# Writes figures/output/Fig_perturbations_I.svg and .pdf.

from fig_perturbations_E import make_figure

if __name__ == '__main__':
    make_figure('I')
