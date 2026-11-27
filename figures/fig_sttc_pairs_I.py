# Figure: dependence of the mean pairwise STTC on the number of pairs it is
# averaged over, in the AI and SI anchor regimes, for the inhibitory
# neurons: the figure of fig_sttc_pairs_E.py (see its description), on the
# I population.
#
# Run from the repository root:
#   python figures/fig_sttc_pairs_I.py
# Writes figures/output/Fig_sttc_pairs_I.svg and .pdf.

from fig_sttc_pairs_E import make_figure

if __name__ == '__main__':
    make_figure('I')
