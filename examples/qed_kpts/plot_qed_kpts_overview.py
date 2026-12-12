"""Render the overview figure of the k-point polaritonic QED-BSE paper.

Three panels:
  (a) a 2D material embedded in an optical cavity (schematic);
  (b) exciton-polariton formation from the explicit q = 0 photon
      channel (level scheme, Eq. polk/gk of manuscript_kpts.tex);
  (c) the intensive Rabi splitting of monolayer hBN at fixed per-cell
      coupling versus k-sampling -- the numbers of
      Table~\\ref{tab:intensive} (bare velocity route, gth-szv).

Panels (a) and (b) are schematics; panel (c) carries the computed
data, kept here in one place so the figure and the table cannot drift
apart.

Writes fig_kpts_overview.pdf (+ .png) into OmegaQMC/paper/.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

# --- computed data (Table: intensive; fixed per-cell coupling) -------
MESHES = [r'$1\times1$', r'$2\times2$', r'$3\times3$', r'$6\times6$']
RABI_EV = [0.903, 0.542, 0.442, 0.442]
LAMBDA_CELL = 0.05
CONVERGED = 0.442

# --- presentation ----------------------------------------------------
C_PHOT = '#d95f02'      # photon / cavity
C_EXC = '#7570b3'       # exciton / matter
C_MAT = '#1b9e77'       # 2D material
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

fig = plt.figure(figsize=(7.0, 2.32))
gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 0.94, 1.12],
                      left=0.035, right=0.985, bottom=0.155, top=0.86,
                      wspace=0.34)

# =====================================================================
# (a) cavity-embedded 2D material
# =====================================================================
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

# the cavity is drawn to the right; the left third carries the labels
X_C, Y_BOT, Y_TOP = 0.635, 0.14, 0.86
X_L, X_R = 0.35, 0.90

# mirrors: parallel plates normal to z, the cavity axis
for ym, out in ((Y_TOP, +1), (Y_BOT, -1)):
    ax.plot([X_L, X_R], [ym, ym], color=C_INK, lw=2.4,
            solid_capstyle='butt', zorder=3)
    for xh in np.linspace(X_L + 0.012, X_R - 0.032, 12):
        ax.plot([xh, xh + 0.022], [ym + out * 0.006, ym + out * 0.036],
                color=C_MUTED, lw=0.6, zorder=2)

# standing-wave cavity mode along z: nodes on both mirrors, antinode
# at the layer. Horizontal excursion = field amplitude at height z.
u = np.linspace(0.0, 1.0, 400)
yw = Y_BOT + (Y_TOP - Y_BOT) * u
env = np.sin(np.pi * u)
ax.plot(X_C + 0.145 * env * np.sin(3 * np.pi * u), yw, color=C_PHOT,
        lw=1.5, zorder=4)
ax.plot(X_C + 0.145 * env, yw, color=C_PHOT, lw=0.6, alpha=0.45,
        zorder=3)
ax.plot(X_C - 0.145 * env, yw, color=C_PHOT, lw=0.6, alpha=0.45,
        zorder=3)

# the 2D layer: in the xy plane, parallel to the mirrors, at an antinode
sheet = Polygon([[0.47, 0.455], [0.71, 0.455], [0.79, 0.545],
                 [0.55, 0.545]], closed=True, facecolor='#d7efe6',
                alpha=0.95, edgecolor=C_MAT, lw=1.1, zorder=6)
ax.add_patch(sheet)
for fx, fy in ((0.55, 0.478), (0.66, 0.478), (0.62, 0.522),
               (0.73, 0.522)):
    ax.plot(fx, fy, 'o', ms=2.6, color=C_MAT, zorder=7)

# in-plane polarization
ax.add_patch(FancyArrowPatch((0.545, 0.50), (0.735, 0.50),
                             arrowstyle='<->', mutation_scale=6,
                             lw=0.9, color=C_INK, zorder=8))
ax.text(0.775, 0.497, r'$\boldsymbol{\lambda}$', ha='left', va='center',
        color=C_INK, fontsize=8, zorder=8)

# cavity axis
ax.add_patch(FancyArrowPatch((0.955, 0.24), (0.955, 0.62),
                             arrowstyle='-|>', mutation_scale=7,
                             lw=0.9, color=C_MUTED, zorder=3))
ax.text(0.955, 0.645, '$z$', ha='center', va='bottom', color=C_MUTED,
        fontsize=8)

ax.text(X_C, 0.905, 'mirror', ha='center', va='bottom', color=C_INK,
        fontsize=7.5)
ax.text(X_C, 0.095, 'mirror', ha='center', va='top', color=C_INK,
        fontsize=7.5)
ax.text(0.02, 0.50, '2D material\n(hBN)', ha='left', va='center',
        color=C_MAT, fontsize=7.5, linespacing=1.4)
ax.text(0.02, 0.775, 'cavity mode\n' + r'$\omega_{\rm cav}$',
        ha='left', va='center', color=C_PHOT, fontsize=7.5,
        linespacing=1.4)
ax.set_title('(a) cavity-embedded 2D material', fontsize=8.5,
             color=C_INK, pad=4)

# =====================================================================
# (b) exciton-polariton formation
# =====================================================================
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

y_res = 0.55           # exciton and photon on resonance
y_up, y_lp = 0.78, 0.32
x_l, x_r, x_c = 0.13, 0.87, 0.50
hw_side, hw_mid = 0.115, 0.135

# bare levels
ax.plot([x_l - hw_side, x_l + hw_side], [y_res, y_res], color=C_EXC,
        lw=2.0, solid_capstyle='round')
ax.plot([x_r - hw_side, x_r + hw_side], [y_res, y_res], color=C_PHOT,
        lw=2.0, solid_capstyle='round')
# polariton branches
for yb in (y_up, y_lp):
    ax.plot([x_c - hw_mid, x_c + hw_mid], [yb, yb], color=C_INK, lw=2.0,
            solid_capstyle='round')
    for xs, ys in ((x_l + hw_side, y_res), (x_r - hw_side, y_res)):
        ax.plot([xs, x_c - hw_mid if xs < x_c else x_c + hw_mid],
                [ys, yb], color=C_MUTED, lw=0.6, ls=(0, (2.5, 2)),
                zorder=1)

# Rabi splitting arrow
ax.add_patch(FancyArrowPatch((x_c, y_lp + 0.015), (x_c, y_up - 0.015),
                             arrowstyle='<->', mutation_scale=7,
                             lw=1.0, color=C_INK, zorder=4))
ax.text(x_c + 0.028, 0.5 * (y_up + y_lp), r'$\Omega_R$', ha='left',
        va='center', fontsize=7.5, color=C_INK,
        bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
ax.text(x_c, 0.085, r'$\Omega_R=\sqrt{3}\,\lambda\sqrt{f}$', ha='center',
        va='center', fontsize=8, color=C_INK)

ax.text(x_l, y_res - 0.075, r'exciton $|X\rangle$', ha='center',
        va='top', color=C_EXC, fontsize=7.5)
ax.text(x_l, y_res + 0.055, r'$\Omega_1$', ha='center', va='bottom',
        color=C_EXC, fontsize=7.5)
ax.text(x_r, y_res - 0.075, r'photon $|1\rangle$', ha='center',
        va='top', color=C_PHOT, fontsize=7.5)
ax.text(x_r, y_res + 0.055, r'$\omega_{\rm cav}$', ha='center',
        va='bottom', color=C_PHOT, fontsize=7.5)
ax.text(x_c, y_up + 0.05, 'UP', ha='center', va='bottom', color=C_INK,
        fontsize=7.5)
ax.text(x_c, y_lp - 0.05, 'LP', ha='center', va='top', color=C_INK,
        fontsize=7.5)
ax.set_title('(b) exciton--polariton formation', fontsize=8.5,
             color=C_INK, pad=4)

# =====================================================================
# (c) intensive Rabi splitting versus k-sampling
# =====================================================================
ax = fig.add_subplot(gs[0, 2])
x = np.arange(len(MESHES))
ax.axhline(CONVERGED, color=C_MUTED, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
ax.plot(x, RABI_EV, '-o', color=C_PHOT, lw=1.4, ms=5.0,
        markerfacecolor='white', markeredgewidth=1.4, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(MESHES)
ax.set_xlim(-0.35, len(MESHES) - 0.5)
ax.set_ylim(0.33, 1.13)
ax.set_xlabel(r'$k$-mesh', fontsize=8)
ax.set_ylabel(r'$\Omega_R$ (eV)', fontsize=8)
ax.tick_params(labelsize=7.5)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)

ax.annotate(f'{RABI_EV[0]:.3f}', (x[0], RABI_EV[0]),
            textcoords='offset points', xytext=(8, 1), fontsize=7,
            color=C_INK, va='center')
ax.text(len(MESHES) - 1.05, CONVERGED + 0.04,
        rf'converged $\Omega_R={CONVERGED:.3f}$ eV', ha='right',
        va='bottom', fontsize=7, color=C_MUTED)
ax.text(0.5, 0.99,
        rf'fixed per-cell coupling $\lambda_{{\rm cell}}={LAMBDA_CELL}$ a.u.',
        transform=ax.transAxes, ha='center', va='top', fontsize=7,
        color=C_INK)
ax.set_title(r'(c) hBN monolayer: intensive $\Omega_R$', fontsize=8.5,
             color=C_INK, pad=4)

here = os.path.dirname(os.path.abspath(__file__))
paper = os.path.join(here, '..', '..', 'OmegaQMC', 'paper')
for ext in ('pdf', 'png'):
    out = os.path.abspath(os.path.join(paper, f'fig_kpts_overview.{ext}'))
    fig.savefig(out, dpi=300)
    print('wrote', out)
