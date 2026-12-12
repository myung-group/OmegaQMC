"""Schematic of the k-point excitation space with one explicit photon.

Panel (a): the photon carries negligible momentum, so it couples to
the VERTICAL (i k -> a k) transitions at every mesh point; those
transitions plus one photon channel span the excitation space
{X_ia(k)} + {x_ph}.

Panel (b): the resulting polaritonic Casida matrix A^pol -- an
N_k x N_k grid of (n_o n_v) blocks bordered by a single photon row and
column. Diagonal blocks carry the quasiparticle energies; every block
carries the q = 0 Hartree (transition) channel and the screened
exchange at the momentum transfer q = k' - k it connects; the border
carries g_ia(k) and omega_cav.

Pure schematic -- no computed data. Writes fig_kpts_space.pdf (+ .png)
into OmegaQMC/paper/.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

C_PHOT = '#d95f02'      # photon
C_EXC = '#7570b3'       # electronic transitions
C_INK = '#222222'
C_MUTED = '#777777'
F_DIAG = '#e4e1f0'      # k = k' blocks
F_OFF = '#f5f4fa'       # k != k' blocks
F_PH = '#fce3d2'        # photon border

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 8,
    'axes.linewidth': 0.7,
})

fig = plt.figure(figsize=(3.4, 3.75))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.28], left=0.02,
                      right=0.98, bottom=0.015, top=0.94, hspace=0.30)

# =====================================================================
# (a) vertical transitions on the mesh + one photon
# =====================================================================
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(-1.15, 1.15)
ax.set_ylim(-0.62, 1.35)
ax.axis('off')

kk = np.linspace(-1.0, 1.0, 200)
E_c = 0.60 + 0.20 * kk ** 2
E_v = -0.16 - 0.20 * kk ** 2
ax.plot(kk, E_c, color=C_INK, lw=1.3)
ax.plot(kk, E_v, color=C_INK, lw=1.3)
ax.text(1.06, 0.80, '$a\\mathbf{k}$', fontsize=7.5, color=C_INK,
        ha='left', va='center')
ax.text(1.06, -0.36, '$i\\mathbf{k}$', fontsize=7.5, color=C_INK,
        ha='left', va='center')

# the Gamma-centred mesh and its vertical transitions
kmesh = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
for kx in kmesh:
    ec = 0.60 + 0.20 * kx ** 2
    ev = -0.16 - 0.20 * kx ** 2
    ax.add_patch(FancyArrowPatch((kx, ev + 0.035), (kx, ec - 0.035),
                                 arrowstyle='-|>', mutation_scale=6,
                                 lw=1.1, color=C_EXC, zorder=4))
    ax.plot([kx], [ec], 'o', ms=3.2, color=C_INK, zorder=5)
    ax.plot([kx], [ev], 'o', ms=3.2, color=C_INK, zorder=5)

# the single cavity mode, coupling to every vertical transition
xw = np.linspace(-0.95, 0.95, 300)
ax.plot(xw, 1.16 + 0.035 * np.sin(11 * np.pi * (xw + 0.95) / 1.9),
        color=C_PHOT, lw=1.3, zorder=4)
for kx in kmesh:
    ec = 0.60 + 0.20 * kx ** 2
    ax.plot([kx, kx], [ec + 0.10, 1.13], color=C_PHOT, lw=0.6,
            ls=(0, (2, 1.8)), zorder=3)
ax.text(0.0, 1.28, r'cavity mode $\omega_{\rm cav}$', ha='center',
        va='bottom', fontsize=7.5, color=C_PHOT)
ax.text(-1.10, 0.86, r'$g_{ia}(\mathbf{k})$', ha='left', va='center',
        fontsize=7.5, color=C_PHOT)
ax.text(0.0, -0.60, r'$\mathbf{q}_{\rm photon}\!\approx\!0$: '
        r'only vertical $i\mathbf{k}\!\to\!a\mathbf{k}$', ha='center',
        va='bottom', fontsize=7.5, color=C_INK)
ax.text(-1.13, 1.28, '(a)', ha='left', va='bottom', fontsize=9,
        color=C_INK)

# =====================================================================
# (b) the bordered Casida matrix
# =====================================================================
ax = fig.add_subplot(gs[1, 0])
NB = 3               # illustrative number of mesh points
W = 1.0              # block side
PW = 0.42            # photon row/column width
ax.set_xlim(-0.92, NB * W + PW + 0.30)
ax.set_ylim(NB * W + PW + 0.74, -0.72)     # inverted: matrix layout
ax.axis('off')

for i in range(NB):
    for j in range(NB):
        ax.add_patch(Rectangle((j * W, i * W), W, W,
                               facecolor=F_DIAG if i == j else F_OFF,
                               edgecolor=C_EXC, lw=0.8, zorder=2))
        lab = (r'$\Delta\varepsilon^{GW}$' + '\n' + r'$+\,K(0)$'
               if i == j else r'$K(\mathbf{q})$')
        ax.text(j * W + W / 2, i * W + W / 2, lab, ha='center',
                va='center', fontsize=6.4, color=C_INK,
                linespacing=1.35, zorder=3)

# photon border
ax.add_patch(Rectangle((0, NB * W), NB * W, PW, facecolor=F_PH,
                       edgecolor=C_PHOT, lw=0.9, zorder=2))
ax.add_patch(Rectangle((NB * W, 0), PW, NB * W, facecolor=F_PH,
                       edgecolor=C_PHOT, lw=0.9, zorder=2))
ax.add_patch(Rectangle((NB * W, NB * W), PW, PW, facecolor=F_PH,
                       edgecolor=C_PHOT, lw=0.9, zorder=2))
ax.text(NB * W / 2, NB * W + PW / 2, r'$g^{\dagger}$', ha='center',
        va='center', fontsize=7.5, color=C_PHOT, zorder=3)
ax.text(NB * W + PW / 2, NB * W / 2, r'$g$', ha='center', va='center',
        fontsize=7.5, color=C_PHOT, zorder=3)
ax.text(NB * W + PW / 2, NB * W + PW / 2, r'$\omega_{\rm cav}$',
        ha='center', va='center', fontsize=6.2, color=C_PHOT, zorder=3,
        rotation=0)

# block index labels
for i in range(NB):
    ax.text(-0.10, i * W + W / 2, rf'$\mathbf{{k}}_{i+1}$', ha='right',
            va='center', fontsize=7, color=C_MUTED)
    ax.text(i * W + W / 2, -0.12, rf'$\mathbf{{k}}_{i+1}$', ha='center',
            va='bottom', fontsize=7, color=C_MUTED)
ax.text(NB * W + PW / 2, -0.12, 'ph', ha='center', va='bottom',
        fontsize=7, color=C_PHOT)
ax.text(-0.10, NB * W + PW / 2, 'ph', ha='right', va='center',
        fontsize=7, color=C_PHOT)

# dimension bracket
ax.annotate('', xy=(-0.62, 0.0), xytext=(-0.62, NB * W + PW),
            arrowprops=dict(arrowstyle='<->', lw=0.8, color=C_MUTED))
ax.text(-0.70, (NB * W + PW) / 2, r'$N_k\,n_o n_v + 1$', ha='right',
        va='center', fontsize=7, color=C_MUTED, rotation=90)

ax.text(-0.92, -0.66, '(b)', ha='left', va='bottom', fontsize=9,
        color=C_INK)
ax.text(NB * W / 2 + 0.1, NB * W + PW + 0.46,
        r"$K(\mathbf{q})=2\,(ai|jb)-W^{\rm stat}(\mathbf{q}),\ \ "
        r"\mathbf{q}=\mathbf{k}'-\mathbf{k}$",
        ha='center', va='bottom', fontsize=6.8, color=C_INK)

here = os.path.dirname(os.path.abspath(__file__))
paper = os.path.join(here, '..', '..', 'OmegaQMC', 'paper')
for ext in ('pdf', 'png'):
    out = os.path.abspath(os.path.join(paper, f'fig_kpts_space.{ext}'))
    fig.savefig(out, dpi=300)
    print('wrote', out)
