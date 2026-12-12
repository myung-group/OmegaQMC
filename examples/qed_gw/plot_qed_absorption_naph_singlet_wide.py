"""Wide-window variant of the naphthalene cavity-absorption figure.

Identical to plot_qed_absorption_naph_singlet.py in data, style and
normalisation; only the plotted range is extended past 9 eV so that the
third short-axis band stays inside both panels. QED-BSE@evGW places it
at 8.56 eV (lambda = 0), while QED-RPA places it at 9.69 eV --- outside
the 3-9 eV window of the original figure, which is why the band looks
like it appears only in panel (b).

The upper limit is set by WINDOW_MAX: 10.0 eV keeps the band visible in
both panels at lambda = 0 and 0.05, 10.5 eV also keeps the RPA
lambda = 0.10 band (10.35 eV) in view. Pass the limit on the command
line, e.g. `python plot_qed_absorption_naph_singlet_wide.py 10.5`.

No electronic-structure calculation is repeated -- the figure is
rebuilt entirely from qed_absorption_naph_singlet_results.json. Writes
fig_absorption_naph_singlet_wide<max>.pdf (+ .png) next to this script.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EV = 27.211386245988
WINDOW_MAX = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'qed_absorption_naph_singlet_results.json')) as fh:
    data = json.load(fh)

SIGMA_EV = data['sigma_eV']
LAMBDAS = data['lambdas']
OMEGA_RPA = data['omega_rpa_Ha']
OMEGA_BSE = data['omega_bse_Ha']
COLORS = {0.0: '#444444', 0.05: '#d95f02', 0.10: '#7570b3'}


def _broaden(om_ev, f_osc, grid_ev):
    spec = np.zeros_like(grid_ev)
    for w0, f in zip(om_ev, f_osc):
        if f > 0.0:
            spec += f * np.exp(-0.5 * ((grid_ev - w0) / SIGMA_EV) ** 2)
    return spec


PANELS = (
    ('a', 'QED-RPA (singlet)', 'photon explicit', OMEGA_RPA),
    ('b', r'polaritonic QED-BSE@ev$GW$ (singlet)', 'photon explicit',
     OMEGA_BSE),
)

grid = np.linspace(3.0, WINDOW_MAX, int((WINDOW_MAX - 3.0) * 300) + 1)
offset = 0.85
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), dpi=300, sharey=True)

for ax, (tag, title, sub, omega_cav) in zip(axes, PANELS):
    pdat = data['panels'][tag]
    for k, lam in enumerate(LAMBDAS):
        cd = pdat[str(lam)]
        om_ev = np.asarray(cd['omega_eV'])
        f_osc = np.asarray(cd['f_osc'])
        spec = _broaden(om_ev, f_osc, grid)
        # normalise to the tallest peak of the *original* 3-9 eV window
        # so the curves are identical to the published figure
        peak = _broaden(om_ev, f_osc,
                        np.linspace(3.0, 9.0, 1801)).max()
        norm = spec / peak if peak > 0 else spec
        color = COLORS[lam]
        ax.plot(grid, norm + k * offset, lw=1.3, color=color)
        ax.text(4.78, k * offset + 0.10, rf'$\lambda = {lam:.2f}$',
                fontsize=8, color=color)

    ocav_ev = omega_cav * EV
    ax.axvline(ocav_ev, color='k', ls=':', lw=0.8)
    ax.text(ocav_ev + 0.05, 2 * offset + 0.45,
            rf'$\omega_\mathrm{{cav}} = {ocav_ev:.2f}$ eV',
            fontsize=8, ha='left')
    ax.text(0.5, 0.965, sub, transform=ax.transAxes, fontsize=8.5,
            style='italic', color='#888888', ha='center', va='top')
    ax.set_title(f'({tag}) {title}', fontsize=10.5)
    ax.set_xlabel(r'$\omega$ (eV)')
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xticks(np.arange(3, int(np.floor(WINDOW_MAX)) + 1))

axes[0].set_ylabel('absorption (norm., offset)')
axes[0].set_ylim(-0.08, 2 * offset + 1.25)
axes[0].set_yticks([])
fig.tight_layout()

tag_out = f'{WINDOW_MAX:.1f}'.replace('.', 'p')
out = os.path.join(here, f'fig_absorption_naph_singlet_wide{tag_out}.pdf')
fig.savefig(out)
fig.savefig(out[:-4] + '.png')
print(f'wrote {out}')
