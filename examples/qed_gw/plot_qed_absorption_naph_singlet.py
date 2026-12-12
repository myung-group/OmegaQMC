"""Render the naphthalene cavity-absorption figure in the H2O style.

Reads the pre-computed roots in qed_absorption_naph_singlet_results.json
(written by run_qed_absorption_naph_singlet.py) and re-draws the two
lambda-scanned spectra with the same presentation as
run_qed_absorption_h2o.py: each spectrum is Gaussian-broadened from its
excitation energies Omega_m and oscillator strengths f_m, normalised to
its tallest peak and offset vertically per lambda, with the cavity
frequency marked. No electronic-structure calculation is repeated -- the
figure is rebuilt entirely from the JSON.

Writes fig_absorption_naph_singlet.pdf (+ .png) into OmegaQMC/paper/.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EV = 27.211386245988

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
    ('b', r'polaritonic QED-BSE@QED-ev$GW$ (singlet)', 'photon explicit',
     OMEGA_BSE),
)

grid = np.linspace(3.0, 9.0, 1801)
offset = 0.85
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), dpi=300, sharey=True)

for ax, (tag, title, sub, omega_cav) in zip(axes, PANELS):
    pdat = data['panels'][tag]
    for k, lam in enumerate(LAMBDAS):
        cd = pdat[str(lam)]
        om_ev = np.asarray(cd['omega_eV'])
        f_osc = np.asarray(cd['f_osc'])
        spec = _broaden(om_ev, f_osc, grid)
        peak = spec.max()
        norm = spec / peak if peak > 0 else spec
        color = COLORS[lam]
        ax.plot(grid, norm + k * offset, lw=1.3, color=color)
        # label in the flat window between the lower polariton and the
        # first electronic band, clear of every curve
        ax.text(4.78, k * offset + 0.10, rf'$\lambda = {lam:.2f}$',
                fontsize=8, color=color)

    ocav_ev = omega_cav * EV
    ax.axvline(ocav_ev, color='k', ls=':', lw=0.8)
    # directly above the lambda = 0.10 label, anchored at the cavity line
    ax.text(ocav_ev + 0.05, 2 * offset + 0.45,
            rf'$\omega_\mathrm{{cav}} = {ocav_ev:.2f}$ eV',
            fontsize=8, ha='left')
    ax.text(0.5, 0.965, sub, transform=ax.transAxes, fontsize=8.5,
            style='italic', color='#888888', ha='center', va='top')
    ax.set_title(f'({tag}) {title}', fontsize=10.5)
    ax.set_xlabel(r'$\omega$ (eV)')
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xticks([3, 4, 5, 6, 7, 8, 9])

axes[0].set_ylabel('absorption (norm., offset)')
axes[0].set_ylim(-0.08, 2 * offset + 1.25)
axes[0].set_yticks([])
fig.tight_layout()

out = os.path.join(here, '..', '..', 'OmegaQMC', 'paper',
                   'fig_absorption_naph_singlet.pdf')
fig.savefig(out)
fig.savefig(out[:-4] + '.png')
print(f'wrote {out}')
