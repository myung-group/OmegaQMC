"""Static-DSE / bilinear split of the cavity-induced IP and EA shifts.

delta_lambda X = X(lambda=0.05) - X(0) is computed twice:
  * full      : Pauli-Fierz Hamiltonian (DSE + bilinear e-photon coupling);
  * dse_only  : bilinear coupling switched off, DSE kept.
The bilinear (photon-exchange) contribution is full - dse_only.

Delta-QED-HF is unaffected by construction (the coherent-state reference
removes the linear coupling). For Delta-QED-CCSD the DSE sits in the
two-electron integrals and the bilinear coupling in the d_* blocks, so
zeroing d_* gives correlated DSE-only energies. For GW the photon pole of W
is removed (include_photon=False); because the direct DSE term of W and the
photon pole nearly cancel (SI Section S9), the GW dse_only values are not a
physical partition and serve only as a diagnostic.

Systems: H2O and HF (cc-pVDZ, omega_cav = 11.31 eV, run_qed_ipea_benchmark
driver) and NaF and NaCl (def2-TZVPPD, omega_cav = 2.0 eV, B3LYP geometry of
qed_nax_deprince_results.json; own Delta-QED-CCSD).

Usage:  python run_qed_shift_split.py [H2O HF NaF NaCl]
Results -> qed_shift_split_results.json
"""
import functools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_qed_ipea_benchmark as bench                       # noqa: E402
import run_qed_nax_deprince as nax                           # noqa: E402
from OmegaQMC.addons.qed_hf import run_qed_hf                # noqa: E402
from OmegaQMC.addons.qed_uhf import run_qed_uhf              # noqa: E402
from OmegaQMC.addons.qed_ccsd import run_qed_ccsd            # noqa: E402
from OmegaQMC.addons import (qed_ccsd_rhf, qed_ccsd_uhf,      # noqa: E402
                             qed_gw, qed_polariton_singlet as qps)

OUT = os.path.join(HERE, 'qed_shift_split_results.json')
EV = 27.211386245988
LAM = 0.05
KEYS = ('dHF', 'evgw', 'dCC')

_orig_ints = {m: m._build_ints for m in (qed_ccsd_rhf, qed_ccsd_uhf)}
_orig_gw = qed_gw._build_static_quantities
_orig_scr = qps._screening_at_eps


def set_bilinear(on):
    """Switch the bilinear e-photon coupling on/off in CC and both GW codes."""
    for m, f in _orig_ints.items():
        if on:
            m._build_ints = f
        else:
            def wrapped(qedhf, frozen=0, _f=f):
                ints, no, nv = _f(qedhf, frozen=frozen)
                for k in list(vars(ints)):
                    if k.startswith('d_'):
                        setattr(ints, k, np.zeros_like(getattr(ints, k)))
                return ints, no, nv
            m._build_ints = wrapped
    qed_gw._build_static_quantities = (
        _orig_gw if on else functools.partial(_orig_gw, include_photon=False))
    qps._screening_at_eps = (
        _orig_scr if on else functools.partial(_orig_scr, include_photon=False))


def energies_hydride(name, lam):
    r = bench.run_molecule(name, 'cc-pVDZ', lam)
    return {f'{k}_{ch}': r[f'{k}_{ch}'] for k in KEYS for ch in ('IP', 'EA')}


def energies_nax(name, lam):
    r = json.load(open(os.path.join(
        HERE, 'qed_nax_deprince_results.json')))[name]['r_B3LYP']
    cv = (0.0, 0.0, lam)
    qn = run_qed_hf(nax.mol_at(name, r), nax.OMEGA, cv, verbose=False,
                    tol=1e-11)
    nocc = qn['nocc_spatial']
    rn = run_qed_ccsd(qn, max_iter=300, verbose=False)
    assert rn['converged']
    E = {'N': (qn['E_qed_hf'], rn['E_qed_ccsd_total'])}
    for label, charge in (('cation', 1), ('anion', -1)):
        mol = nax.mol_at(name, r, charge, 1)
        try:
            q = run_qed_uhf(mol, nax.OMEGA, cv, verbose=False, tol=1e-10)
        except RuntimeError:
            q = run_qed_uhf(mol, nax.OMEGA, cv, verbose=False, tol=1e-9,
                            damping=0.4, max_iter=4000)
        rc = run_qed_ccsd(q, max_iter=300, verbose=False)
        assert rc['converged'], (name, label)
        E[label] = (q['E_qed_uhf'], rc['E_qed_ccsd_total'])
    out = {}
    for i, tag in ((0, 'dHF'), (1, 'dCC')):
        out[f'{tag}_IP'] = (E['cation'][i] - E['N'][i]) * EV
        out[f'{tag}_EA'] = (E['N'][i] - E['anion'][i]) * EV
    gw = qps.run_qed_gw_singlet(qn, mode='evGW', verbose=False)
    eps = np.asarray(gw['eps_QP'])
    out['evgw_IP'] = -float(eps[nocc - 1]) * EV
    out['evgw_EA'] = -float(eps[nocc]) * EV
    return out


SYSTEMS = {'H2O': ('H2O/cc-pVDZ', 11.31, energies_hydride),
           'HF': ('HF/cc-pVDZ', 11.31, energies_hydride),
           'NaF': ('NaF/def2-TZVPPD', 2.0, energies_nax),
           'NaCl': ('NaCl/def2-TZVPPD', 2.0, energies_nax)}


def main(names):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {'systems': {}}
    for name in names:
        key, w, fn = SYSTEMS[name]
        rec = {'omega_eV': w}
        for tag, on in (('full', True), ('dse_only', False)):
            set_bilinear(on)
            t0 = time.time()
            e0, e1 = fn(name, 0.0), fn(name, LAM)
            rec[tag] = {ch: {k: 1000 * (e1[f'{k}_{ch}'] - e0[f'{k}_{ch}'])
                             for k in KEYS} for ch in ('IP', 'EA')}
            if on:
                rec['abs_lam0_full'] = e0
            print(f'{key} {tag} ({time.time() - t0:.0f} s)', flush=True)
        set_bilinear(True)
        res['systems'][key] = rec
        for ch in ('IP', 'EA'):
            f, d = rec['full'][ch], rec['dse_only'][ch]
            print(f'  {ch}: counter-shift dCC-dHF = {f["dCC"] - f["dHF"]:+.1f}'
                  f' (static {d["dCC"] - d["dHF"]:+.1f},'
                  f' bilinear {f["dCC"] - d["dCC"]:+.1f}) meV;'
                  f' evGW error {f["evgw"] - f["dCC"]:+.1f} meV')
        with open(OUT, 'w') as fh:
            json.dump(res, fh, indent=1)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main(sys.argv[1:] or list(SYSTEMS))
