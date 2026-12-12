"""Zoom on the lower-polariton branch of the naphthalene cavity spectra.

Same source data as plot_qed_absorption_naph_singlet.py
(qed_absorption_naph_singlet_results.json), but focused on the
low-energy window around the cavity frequency so the Rabi physics is
visible. Two differences from the H2O-style overview:

  * energy window narrowed to 2.5-5.0 eV (the dominant ~6.7/6.1 eV peak
    is off-frame), so the weak state the cavity is tuned to dominates;
  * curves are NOT normalised per-lambda -- every lambda in a panel is
    scaled by one common factor (the panel's low-window maximum), so the
    lower polariton *gaining* oscillator strength and red-shifting as
    lambda grows is preserved rather than flattened away.

The lower polariton is the peak that walks down from omega_cav as lambda
increases; its upper partner is essentially dark. No electronic-structure
calculation is repeated -- rebuilt entirely from the JSON.

Writes fig_absorption_naph_singlet_zoom.pdf (+ .png) next to the JSON.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EV = 27.211386245988
WIN = (2.5, 5.0)          # zoom window (eV)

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


def _lp_peak(om_ev, f_osc):
    """Energy of the brightest root inside the zoom window (the LP)."""
    m = (om_ev >= WIN[0]) & (om_ev <= WIN[1]) & (f_osc > 1e-3)
    if not m.any():
        return None
    return float(om_ev[m][np.argmax(f_osc[m])])


PANELS = (
    ('a', 'QED-RPA (singlet)', 'photon explicit', OMEGA_RPA),
    ('b', r'polaritonic QED-BSE@ev$GW$ (singlet)', 'photon explicit',
     OMEGA_BSE),
)

grid = np.linspace(WIN[0], WIN[1], 1501)
offset = 0.85
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), dpi=300, sharey=True)

for ax, (tag, title, sub, omega_cav) in zip(axes, PANELS):
    pdat = data['panels'][tag]
    # one common scale per panel so relative lambda intensities survive
    specs = {}
    for lam in LAMBDAS:
        cd = pdat[str(lam)]
        om_ev = np.asarray(cd['omega_eV'])
        f_osc = np.asarray(cd['f_osc'])
        specs[lam] = (_broaden(om_ev, f_osc, grid), om_ev, f_osc)
    panel_max = max(s.max() for s, _, _ in specs.values()) or 1.0

    for k, lam in enumerate(LAMBDAS):
        spec, om_ev, f_osc = specs[lam]
        color = COLORS[lam]
        ax.plot(grid, spec / panel_max + k * offset, lw=1.3, color=color)
        ax.text(WIN[0] + 0.07, k * offset + 0.07,
                rf'$\lambda = {lam:.2f}$', fontsize=8, color=color)
        lp = _lp_peak(om_ev, f_osc)
        if lp is not None:
            ax.annotate(f'{lp:.2f}', xy=(lp, k * offset + 0.05),
                        xytext=(lp, k * offset + 0.42),
                        fontsize=7, color=color, ha='center',
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=0.7))

    ocav_ev = omega_cav * EV
    ax.axvline(ocav_ev, color='k', ls=':', lw=0.8)
    ax.text(ocav_ev - 0.06, 2 * offset + 0.5,
            rf'$\omega_\mathrm{{cav}} = {ocav_ev:.2f}$ eV',
            fontsize=8, ha='right')
    ax.text(0.5, 0.965, sub, transform=ax.transAxes, fontsize=8.5,
            style='italic', color='#888888', ha='center', va='top')
    ax.set_title(f'({tag}) {title}', fontsize=10.5)
    ax.set_xlabel(r'$\omega$ (eV)')
    ax.set_xlim(WIN)

axes[0].set_ylabel('absorption (norm., offset)')
axes[0].set_ylim(-0.08, 2 * offset + 1.25)
axes[0].set_yticks([])
fig.tight_layout()

out = os.path.join(here, 'fig_absorption_naph_singlet_zoom.pdf')
fig.savefig(out)
fig.savefig(out[:-4] + '.png')
print(f'wrote {out}')
