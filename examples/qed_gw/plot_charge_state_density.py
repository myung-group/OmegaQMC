"""Where the hole (ionization) and the extra electron (attachment) go.

Planar-integrated density differences along the cavity axis z,
    hole:     rho_N(z) - rho_{N-1}(z)
    electron: rho_{N+1}(z) - rho_N(z),
from relaxed QED-(U)HF states at lambda = 0.05 (same setups as
run_qed_nax_deprince.py and run_qed_ip_frozen_orbital.py). Each curve
integrates to one electron. The insets give the NPA (natural population
analysis, run_qed_charge_state_npa.py) change in atomic population on
ionization and attachment; the dipole variances come from
qed_charge_state_analysis_results.json.

Usage:  python plot_charge_state_density.py          (compute + plot)
        python plot_charge_state_density.py --plot   (plot cached data)
        python plot_charge_state_density.py --plot --nax
                                       (NaF and NaCl panels only)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, 'qed_charge_state_density_profiles.npz')
POPS = os.path.join(HERE, 'qed_charge_state_analysis_results.json')
NPA = os.path.join(HERE, 'qed_charge_state_npa_results.json')
FIG = os.path.join(HERE, 'fig_charge_state_density')
LAM = 0.05
BOHR = 0.529177210903
SYSTEMS = ['H2O', 'HF', 'NaF', 'NaCl']


def zprofile(mol, dm, z, half=14.0, h=0.2, chunk=4000):
    """rho(z) = int dx dy rho(x,y,z) on a uniform xy grid (Bohr)."""
    from pyscf.dft import numint
    g = np.arange(-half, half + 1e-9, h)
    X, Y = np.meshgrid(g, g, indexing='ij')
    xy = np.c_[X.ravel(), Y.ravel()]
    out = np.empty(len(z))
    for k, zk in enumerate(z):
        pts = np.c_[xy, np.full(len(xy), zk)]
        rho = 0.0
        for i in range(0, len(pts), chunk):
            ao = numint.eval_ao(mol, pts[i:i + chunk])
            rho += np.einsum('pi,ij,pj->', ao, dm, ao)
        out[k] = rho * h * h
    return out


def compute():
    from OmegaQMC.addons.qed_hf import run_qed_hf
    from OmegaQMC.addons.qed_uhf import run_qed_uhf
    import run_qed_nax_deprince as nax
    import run_qed_ip_frozen_orbital as hyd

    z = np.arange(-18.0, 12.0 + 1e-9, 0.1)
    data = {'z': z}
    for name in SYSTEMS:
        if name.startswith('Na'):
            r = json.load(open(nax.OUT))[name]['r_B3LYP']
            build = lambda ch=0: nax.mol_at(name, r, ch, 0 if ch == 0 else 1)
            omega = nax.OMEGA
        else:
            build = lambda ch=0: hyd.build(name, 'cc-pVDZ', ch,
                                           0 if ch == 0 else 1)
            omega = hyd.OMEGA
        cv = (0.0, 0.0, LAM)
        mN = build()
        qn = run_qed_hf(mN, omega, cv, verbose=False, tol=1e-10)
        C = np.asarray(qn['C'])
        dmN = 2 * C[:, :qn['nocc_spatial']] @ C[:, :qn['nocc_spatial']].T
        dms = {}
        for label, ch in (('cation', 1), ('anion', -1)):
            mi = build(ch)
            try:
                q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-10)
            except RuntimeError:
                q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-9,
                                damping=0.4, max_iter=4000)
            Ca, Cb = np.asarray(q['Ca']), np.asarray(q['Cb'])
            dms[label] = (Ca[:, :q['nocc_a']] @ Ca[:, :q['nocc_a']].T
                          + Cb[:, :q['nocc_b']] @ Cb[:, :q['nocc_b']].T)
        data[f'{name}_hole'] = zprofile(mN, dmN - dms['cation'], z)
        data[f'{name}_elec'] = zprofile(mN, dms['anion'] - dmN, z)
        data[f'{name}_atoms_z'] = mN.atom_coords()[:, 2]
        data[f'{name}_atoms_sym'] = np.array(
            [mN.atom_symbol(i) for i in range(mN.natm)])
        for t in ('hole', 'elec'):
            print(f"{name} {t}: integral = "
                  f"{np.trapezoid(data[f'{name}_{t}'], z):.3f}", flush=True)
    np.savez(CACHE, **data)


def plot(systems=SYSTEMS, fig=FIG, show_dvar=True):
    import matplotlib.pyplot as plt
    d = np.load(CACHE)
    pops = json.load(open(POPS))
    npa = json.load(open(NPA))
    z = d['z'] * BOHR
    BLUE, ORANGE = '#2a78d6', '#eb6834'
    INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#d9d8d2'
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.linewidth': 0.6})
    XLIM = {'H2O': (-3.5, 3.5), 'HF': (-3.5, 3.5),
            'NaF': (-8.0, 4.0), 'NaCl': (-8.0, 4.0)}
    out = fig
    width = 7.0 if len(systems) == 4 else 4.2
    fig, axes = plt.subplots(1, len(systems), figsize=(width, 2.5),
                             sharey=True)
    titles = {'H2O': r'H$_2$O / cc-pVDZ', 'HF': 'HF / cc-pVDZ',
              'NaF': 'NaF / def2-TZVPPD', 'NaCl': 'NaCl / def2-TZVPPD'}
    for ax, name in zip(axes, systems):
        hole, elec = d[f'{name}_hole'] / BOHR, d[f'{name}_elec'] / BOHR
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        # atoms: one label per distinct z (the two H of water share z)
        seen = {}
        for zz, s in zip(d[f'{name}_atoms_z'] * BOHR, d[f'{name}_atoms_sym']):
            seen.setdefault(round(float(zz), 3), []).append(str(s))
        for zz, syms in seen.items():
            ax.axvline(zz, color=GRID, lw=0.6, ls=':', zorder=0)
            lab = syms[0] if len(syms) == 1 else f'{len(syms)}{syms[0]}'
            ha = 'center'
            if name == 'H2O':
                ha = 'right' if zz < 0 else 'left'
            ax.text(zz, 1.0, lab, transform=ax.get_xaxis_transform(),
                    ha=ha, va='bottom', color=INK, fontsize=8)
        ax.fill_between(z, hole, color=BLUE, alpha=0.15, lw=0)
        ax.fill_between(z, elec, color=ORANGE, alpha=0.15, lw=0)
        ax.plot(z, hole, color=BLUE, lw=1.5, label='hole (N→N−1)')
        ax.plot(z, elec, color=ORANGE, lw=1.5, label='electron (N→N+1)')
        p = pops[name]
        # NPA: electrons removed (ionization) / added (attachment) per element
        q = npa[name]

        def by_element(dpop, sign):
            agg = {}
            for k, v in dpop.items():
                el = k.rstrip('0123456789')
                agg[el] = agg.get(el, 0.0) + sign * v
            el = max(agg, key=agg.get)
            return el, agg[el]
        hel, hval = by_element(q['dpop_cation'], -1.0)
        eel, eval_ = by_element(q['dpop_anion'], +1.0)
        h_txt = f"hole: {hel} {100 * min(1.0, hval):.0f}%"
        el_txt = f"e⁻: {eel} {100 * min(1.0, eval_):.0f}%"
        dv = (f"Δ⟨Δμ$_z^2$⟩: {p['dvar_cation']:+.1f} / "
              f"{p['dvar_anion']:+.1f}")
        right = not name.startswith('Na')
        txt = f"{h_txt}\n{el_txt}" + (f"\n{dv}" if show_dvar else "")
        ax.text(0.97 if right else 0.03, 0.97, txt,
                transform=ax.transAxes, va='top',
                ha='right' if right else 'left', fontsize=6.5,
                color=INK, linespacing=1.3)
        ax.set_title(titles[name], fontsize=8, color=INK, pad=12)
        ax.set_xlabel(r'$z$ (Å)')
        ax.set_xlim(*XLIM[name])
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(r'$\Delta\rho(z)$ (e/Å)')
    axes[0].set_ylim(-0.08, 1.75 if len(systems) == 4 else 1.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=7,
               handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.92))
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    print('wrote', out + '.pdf/.png')


if __name__ == '__main__':
    if '--plot' not in sys.argv:
        compute()
    if '--nax' in sys.argv:
        plot(['NaF', 'NaCl'], FIG + '_nax', show_dvar=False)
    else:
        plot()
