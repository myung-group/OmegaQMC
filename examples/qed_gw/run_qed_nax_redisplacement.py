"""Photon re-displacement in the Koopmans IP/EA shifts of NaF and NaCl.

Splits delta_lambda IP^Koop = delta_lambda I0 + 1/2 d_HH^2 (SI eq for the
origin dependence of QED-HF orbital energies), with d_HH = lambda <z>_HOMO
and the gauge origin at the nuclear centre of mass, as in
run_qed_nax_deprince.py. Output: qed_nax_redisplacement_results.json.
"""
import sys, json, numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import run_qed_nax_deprince as nax
from run_qed_nax_deprince import mol_at, run_qed_hf, OMEGA
EV = 27.211386245988
d = json.load(open(nax.OUT))
out = {}
for name in ('NaF', 'NaCl'):
    r = d[name]['r_B3LYP']
    res = {}
    for lam in (0.0, 0.05):
        mol = mol_at(name, r)
        qn = run_qed_hf(mol, OMEGA, (0.0, 0.0, lam), verbose=False, tol=1e-11)
        C = np.asarray(qn['C']); nocc = qn['nocc_spatial']
        F = np.asarray(qn['F']); eps = np.diag(C.T @ F @ C)
        z = mol.intor('int1e_r')[2]
        zH = float(C[:, nocc-1] @ z @ C[:, nocc-1])
        zL = float(C[:, nocc] @ z @ C[:, nocc])
        res[lam] = dict(zH=zH, zL=zL, koopIP=-eps[nocc-1]*EV, koopEA=-eps[nocc]*EV,
                        redH=0.5*(lam*zH)**2*EV, redL=0.5*(lam*zL)**2*EV)
    a, b = res[0.0], res[0.05]
    out[name] = dict(zH_bohr=b['zH'], zL_bohr=b['zL'],
        dKoopIP_meV=(b['koopIP']-a['koopIP'])*1e3, redH_meV=b['redH']*1e3,
        dI0_meV=(b['koopIP']-b['redH']-a['koopIP'])*1e3,
        dKoopEA_meV=(b['koopEA']-a['koopEA'])*1e3, redL_meV=b['redL']*1e3,
        dA0_meV=(b['koopEA']+b['redL']-a['koopEA'])*1e3)
    print(name, {k: round(v, 2) for k, v in out[name].items()}, flush=True)

json.dump(out, open(os.path.join(HERE, 'qed_nax_redisplacement_results.json'), 'w'), indent=2)
