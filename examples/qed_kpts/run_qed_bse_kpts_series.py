"""Mesh and coupling-strength series for the k-point polaritonic QED-BSE.

Two referee-driven analyses on top of validate_qed_bse_kpts_hbn.py:

1. Mesh series at FIXED PER-CELL coupling (lambda = lam0 / sqrt(N_k)):
   with the BvK normalization of qed_polariton_kpts, fixing lambda
   holds the collective coupling fixed and Omega_R ~ sqrt(N_k) diverges
   with mesh refinement.  The intensive observable of a filled cavity
   (mode area and material area scaling together) is the splitting at
   fixed lambda * sqrt(N_k); this series shows Omega_1, f per cell and
   Omega_R converging with sampling.

2. Coupling series at fixed mesh (lambda = 0.005 ... 0.05): the relative
   deviation of the computed Rabi splitting from the two-level law
   sqrt(3) lambda sqrt(f) separates the neglected O((Omega_R/omega)^2)
   gauge-truncation terms (which shrink ~ lambda^2) from genuine
   multi-exciton physics (the K/K' doublet sharing on the 3x3 mesh,
   which persists as lambda -> 0).

Run:  python run_qed_bse_kpts_series.py
"""

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qed_bse_hbn_gamma import EV, build_hbn_cell

from pyscf.pbc import scf as pbcscf

from OmegaQMC.addons.qed_polariton_kpts import (build_kpts_quantities,
                                                run_kgw_electronic,
                                                run_qed_bse_kpts)

BASIS = 'gth-szv'
LAM0 = 0.05
LAM_SERIES = (0.005, 0.01, 0.02, 0.05)
MESHES = ((1, 1), (2, 2), (3, 3))
# Reproducibility default for the manuscript tables.  Change explicitly
# to 'exact' for production-intensity calculations.
VELOCITY = 'bare'


def lp_up(bse):
    coord = bse.get('photon_coordinate_strength', bse['photon_weight'])
    idx = np.argsort(coord)[::-1][:2]
    lo, hi = sorted(float(bse['Omega'][i]) for i in idx)
    pw = [float(coord[i]) for i in idx]
    return lo, hi, pw


def run_mesh(nk_mesh):
    tag = f'{nk_mesh[0]}x{nk_mesh[1]}'
    print(f'\n=== hBN primitive cell, {tag} Gamma-centred mesh ===')
    t0 = time.time()
    cell = build_hbn_cell(basis=BASIS, nsc=(1, 1))
    kpts = cell.make_kpts([nk_mesh[0], nk_mesh[1], 1])
    kmf = pbcscf.KRHF(cell, kpts=kpts, exxdiv=None).density_fit()
    kmf.conv_tol = 1e-10
    kmf.kernel()
    if not kmf.converged:
        raise RuntimeError(f'KRHF {tag} did not converge')
    kq = build_kpts_quantities(kmf, velocity=VELOCITY)
    nk = kq['nk']
    eps_QP = run_kgw_electronic(kq, mode='evGW')

    no = kq['nocc']
    homo = max(e[no - 1] for e in eps_QP)
    lumo = min(e[no] for e in eps_QP)
    homo_hf = max(e[no - 1] for e in kq['eps'])
    lumo_hf = min(e[no] for e in kq['eps'])

    # lambda = 0 excitons; tune the cavity to the lowest bright one
    bse0 = run_qed_bse_kpts(kq, 1.0, (0.0, 0.0, 0.0), eps_QP=eps_QP,
                            verbose=False)
    f0 = np.asarray(bse0['f_osc'])
    ib = int(np.where(f0 > 1e-2)[0][0])
    w_cav = float(bse0['Omega'][ib])
    f_b = float(f0[ib])
    # oscillator strength of the quasi-degenerate bright multiplet
    # (all bright states within 5 meV of the tuned one)
    close = np.where((np.abs(np.asarray(bse0['Omega']) - w_cav) * EV < 5e-3)
                     & (f0 > 1e-2))[0]
    f_multiplet = float(f0[close].sum())

    print(f'  lambda=0 excitons (eV / f):')
    for i in range(min(6, len(f0))):
        mark = ' <- cavity tuned here' if i == ib else ''
        print(f'    {bse0["Omega"][i] * EV:8.4f}  {f0[i]:8.4f}{mark}')

    out = {
        'tag': tag, 'nk': nk,
        'gap_HF_eV': (lumo_hf - homo_hf) * EV,
        'gap_GW_eV': (lumo - homo) * EV,
        'omega_cav_eV': w_cav * EV,
        'f_bright': f_b,
        'f_bright_multiplet': f_multiplet,
        'f_bright_per_cell': f_b / nk,
        'exciton_eV': [float(x) for x in np.asarray(bse0['Omega'])[:8] * EV],
        'exciton_f': [float(x) for x in f0[:8]],
        'runs': [],
    }

    lam_scaled = LAM0 / math.sqrt(nk)
    lam_values = [('fixed', lam) for lam in LAM_SERIES]
    lam_values.append(('scaled', lam_scaled))
    for label, lam in lam_values:
        bse = run_qed_bse_kpts(kq, w_cav, (lam, 0.0, 0.0), eps_QP=eps_QP,
                               verbose=False)
        lo, hi, pw = lp_up(bse)
        rabi = (hi - lo)
        pred = math.sqrt(3.0) * lam * math.sqrt(f_b)
        dev = rabi / pred - 1.0
        print(f'  lambda={lam:.5f} ({label}): LP/UP = {lo * EV:7.4f}/'
              f'{hi * EV:7.4f} eV, Rabi = {rabi * EV:6.4f} eV, '
              f'two-level = {pred * EV:6.4f} eV ({dev * 100:+.2f}%), '
              f'pw = {pw[0]:.3f}/{pw[1]:.3f}')
        out['runs'].append({
            'label': label, 'lambda': lam,
            'lambda_per_cell': lam * math.sqrt(nk),
            'LP_eV': lo * EV, 'UP_eV': hi * EV,
            'rabi_eV': rabi * EV,
            'rabi_two_level_eV': pred * EV,
            'dev_two_level': dev,
            'photon_weight': pw,
        })
    out['t_wall_s'] = time.time() - t0
    print(f'  wall time: {out["t_wall_s"]:.1f} s')
    return out


def main():
    results = {'basis': BASIS, 'lam0': LAM0,
               'lam_series': list(LAM_SERIES), 'meshes': []}
    for mesh in MESHES:
        results['meshes'].append(run_mesh(mesh))

    print('\n=== mesh series at fixed per-cell coupling '
          '(lambda = lam0/sqrt(Nk)) ===')
    print('  mesh   Omega_1(eV)  f/cell    Rabi(eV)')
    for m in results['meshes']:
        run = [r for r in m['runs'] if r['label'] == 'scaled'][0]
        print(f"  {m['tag']:5s}  {m['omega_cav_eV']:9.4f}  "
              f"{m['f_bright_per_cell']:7.4f}  {run['rabi_eV']:8.4f}")

    print('\n=== two-level-law deviation vs lambda (fixed mesh) ===')
    print('  mesh    ' + '  '.join(f'lam={l:.3f}' for l in LAM_SERIES))
    for m in results['meshes']:
        devs = [r['dev_two_level'] for r in m['runs']
                if r['label'] == 'fixed']
        print(f"  {m['tag']:5s}  " +
              '  '.join(f'{d * 100:+8.2f}%' for d in devs))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'qed_bse_kpts_series_results.json')
    with open(out, 'w') as fh:
        json.dump(results, fh, indent=2)
    print(f'\nresults saved to {out}')


if __name__ == '__main__':
    main()
