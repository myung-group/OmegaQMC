"""Render the 2D Coulomb-truncation convergence figure.

Reads qed_bse_kpts_2d_validation.json (written by
validate_qed_bse_kpts_2d.py) and plots the vacuum-slab HF and ev$GW$
direct gaps of monolayer hBN against 1/L_z, together with the linear
extrapolation to L_z -> infinity and the height-independent
dimension=2 (truncated-Coulomb) values plotted at 1/L_z = 0.

This is the picture behind Sec. res2d of manuscript_kpts.tex: the
untruncated slab converges only as 1/L_z because periodic images
screen spuriously [Hueser, Olsen, Thygesen, PRB 88, 245309 (2013)],
and the sign-split GDF path lands on the extrapolated limit directly.
Both references use exxdiv='ewald' (charged-observable track).

Writes fig_kpts_2d_convergence.pdf (+ .png) into OmegaQMC/paper/.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C_HF = '#7570b3'
C_GW = '#d95f02'
C_INK = '#222222'
C_MUTED = '#777777'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 8,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
})

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'qed_bse_kpts_2d_validation.json')) as fh:
    data = json.load(fh)

track = data['trackA']
Lz = np.asarray(track['slab_Lz_A'], dtype=float)
inv = 1.0 / Lz

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(3.35, 3.55))
fig.subplots_adjust(left=0.185, right=0.97, bottom=0.115, top=0.865,
                    hspace=0.16)

xfit = np.linspace(0.0, inv.max() * 1.06, 50)
panels = (('gap_HF_eV', C_HF, 'HF', '(a)'),
          ('gap_GW_eV', C_GW, r'ev$GW$', '(b)'))
for ax, (key, color, label, tag) in zip(axes, panels):
    y = np.asarray([s[key] for s in track['slab']], dtype=float)
    ext = track['extrapolation'][key]
    y0, slope, y2d = ext['extrap_eV'], ext['slope_eVA'], ext['val2d_eV']
    ax.plot(xfit, y0 + slope * xfit, color=color, lw=0.9,
            ls=(0, (4, 2.5)), zorder=2)
    ax.plot(inv, y, 'o', color=color, ms=4.6, markerfacecolor='white',
            markeredgewidth=1.3, zorder=3)
    ax.plot(0.0, y2d, '*', color=color, ms=12.0, zorder=4)

    span = y.max() - min(y.min(), y2d)
    ax.set_ylim(min(y.min(), y2d) - 0.30 * span, y.max() + 0.16 * span)
    ax.set_ylabel('direct gap (eV)', fontsize=8)
    ax.tick_params(labelsize=7.5)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    ax.text(0.035, 0.95, f'{tag} {label}', transform=ax.transAxes,
            ha='left', va='top', fontsize=8.5, color=color)
    dev_meV = abs(y0 - y2d) * 1e3
    dev = (rf'$|$extrap$-$2D$|={dev_meV:.1f}$ meV' if dev_meV >= 0.05
           else rf'$|$extrap$-$2D$|<10^{{-3}}$ meV')
    ax.text(0.035, 0.76, rf'slope ${slope:.2f}$ eV$\,$Å' + '\n' + dev,
            transform=ax.transAxes, ha='left', va='top', fontsize=6.6,
            color=C_MUTED, linespacing=1.5)

axes[0].set_xlim(-0.0042, inv.max() * 1.06)
axes[1].set_xlabel('1/$L_z$ (Å$^{-1}$)', fontsize=8)

# top axis: the physical slab heights behind each 1/L_z sample
sec = axes[0].secondary_xaxis('top')
sec.set_xticks(inv)
sec.set_xticklabels([f'{lz:.0f}' for lz in Lz])
sec.set_xlabel('vacuum-slab height $L_z$ (Å)', fontsize=7.5,
               color=C_MUTED, labelpad=2)
sec.tick_params(labelsize=6.8, colors=C_MUTED, width=0.7)
sec.spines['top'].set_color(C_MUTED)

handles = [plt.Line2D([], [], ls='none', marker='o', ms=4.6,
                      markerfacecolor='white', markeredgewidth=1.3,
                      color=C_INK, label='vacuum slab'),
           plt.Line2D([], [], ls=(0, (4, 2.5)), lw=0.9, color=C_MUTED,
                      label='1/$L_z$ fit'),
           plt.Line2D([], [], ls='none', marker='*', ms=10, color=C_INK,
                      label='truncated 2D')]
axes[1].legend(handles=handles, loc='lower right', fontsize=6.8,
               frameon=False, handlelength=1.4, borderaxespad=0.35,
               labelspacing=0.32)

paper = os.path.join(here, '..', '..', 'OmegaQMC', 'paper')
for ext_ in ('pdf', 'png'):
    out = os.path.abspath(os.path.join(paper,
                                       f'fig_kpts_2d_convergence.{ext_}'))
    fig.savefig(out, dpi=300)
    print('wrote', out)
