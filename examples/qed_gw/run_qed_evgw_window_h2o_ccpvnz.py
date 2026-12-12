"""Windowed evGW for the water cc-pVnZ series (referee Table R2).

Full-spectrum evGW is ill-defined for high-lying virtuals (eps_HF >~ 2 Ha
in cc-pVTZ and beyond): their QP equation has several solutions, and the
branch picked by the Newton solver jumps by eV under meV perturbations of
the integrals (exact vs density-fitted ERIs). Through the screening this
moves the HOMO/LUMO cavity shifts by 2-3 meV. Here all orbitals with
eps_HF < ecut are updated self-consistently and the remaining virtuals are
rigidly shifted with the highest active one (scissor). With ecut = 1 Ha the
cc-pVTZ shifts agree between exact and cc-pV5Z-JKFIT ERIs to 0.02 meV,
and the cc-pVDZ shifts differ from full evGW by <= 0.6 meV.

Usage: python run_qed_evgw_window_h2o_ccpvnz.py [basis ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qed_ipea_benchmark import build, OMEGA, EV  # noqa: E402

from OmegaQMC.addons.qed_hf import run_qed_hf  # noqa: E402
from OmegaQMC.addons.qed_polariton_singlet import (  # noqa: E402
    _build_spatial_quantities, _screening_at_eps)
from OmegaQMC.addons.qed_gw import _solve_qp_newton  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'qed_evgw_window_h2o_ccpvnz.json')
AUX = 'cc-pv5z-jkfit'
ECUTS = (0.75, 1.0, 1.25)


def evgw_window(qedhf, ecut, eta=1e-3, tol=1e-7, max_iter=100):
    sq = _build_spatial_quantities(qedhf)
    no = sq['nocc']
    e0 = np.diag(sq['F']).copy()
    act = np.where(e0 < ecut)[0]
    top = act.max()
    e = e0.copy()
    for _ in range(max_iter):
        Om, M = _screening_at_eps(sq, e)
        en = e.copy()
        for p in act:
            en[p], _, _ = _solve_qp_newton(e0[p], M[p], Om, e, no, eta,
                                           omega_start=e[p], max_iter=50,
                                           tol=1e-9)
        en[top + 1:] = e0[top + 1:] + (en[top] - e0[top])
        delta = np.abs(en - e).max()
        e = en
        if delta < tol:
            return e, no, len(act)
    raise RuntimeError('windowed evGW not converged')


if __name__ == '__main__':
    bases = sys.argv[1:] or ['cc-pVDZ', 'cc-pVTZ', 'cc-pVQZ', 'cc-pV5Z']
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for basis in bases:
        for lam in (0.0, 0.05):
            h = None
            for ecut in ECUTS:
                key = f'{basis}|{lam:.2f}|{ecut}'
                if key in res:
                    continue
                if h is None:
                    h = run_qed_hf(build('H2O', basis), OMEGA, (0, 0, lam),
                                   tol=1e-12, auxbasis=AUX)
                e, no, nact = evgw_window(h, ecut)
                res[key] = {'evgw_IP': -e[no - 1] * EV,
                            'evgw_EA': -e[no] * EV, 'n_active': int(nact)}
                with open(OUT, 'w') as fh:
                    json.dump(res, fh, indent=1)
        for ecut in ECUTS:
            r0 = res[f'{basis}|0.00|{ecut}']
            r1 = res[f'{basis}|0.05|{ecut}']
            print(f'{basis} ecut={ecut} nact={r0["n_active"]}: '
                  f'dIP={1000 * (r1["evgw_IP"] - r0["evgw_IP"]):+.2f} '
                  f'dEA={1000 * (r1["evgw_EA"] - r0["evgw_EA"]):+.2f} meV',
                  flush=True)
