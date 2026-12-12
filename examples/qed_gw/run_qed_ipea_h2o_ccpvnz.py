"""Water IP/EA cavity shifts in the cc-pVnZ series (Table R2 / SI Table S8).

Same protocol as run_qed_ipea_benchmark.run_molecule (COM-centred geometry,
QED-HF/QED-UHF references, Delta-QED-CCSD, G0W0 and evGW on the neutral
QED-HF), omitting SOSEX. lambda = 0 and 0.05, omega_cav = 11.31 eV.
evGW/G0W0 use the memory-lean closed-shell implementation in qed_gw_lean.py
(identical to run_qed_gw(direct=True) to 1e-13 eV; checked at cc-pVDZ).
Usage: python run_qed_ipea_h2o_ccpvnz.py BASIS[:AUXBASIS] ...
  e.g. cc-pVQZ  cc-pVQZ:cc-pvqz-ri  cc-pV5Z:cc-pv5z-ri
With AUXBASIS the whole pipeline (QED-HF/UHF, CCSD) is density-fitted.
Writes qed_ipea_h2o_<basis>[_<aux>]_com_nz.json per entry.
Use --evgw-max-iter to override the 100-iteration limit and --max-virtual
to test a window of low virtuals for eigenvalue updates. The window retains
all virtuals in the screening and writes a separate result file.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qed_ipea_benchmark import build, OMEGA, EV  # noqa: E402
from OmegaQMC.addons.qed_hf import run_qed_hf  # noqa: E402
from OmegaQMC.addons.qed_uhf import run_qed_uhf  # noqa: E402
from OmegaQMC.addons.qed_ccsd import run_qed_ccsd  # noqa: E402
from qed_gw_lean import run_qed_evgw_lean  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def run(basis, lam, aux=None, max_iter=100, max_virtual=None):
    cv = (0.0, 0.0, lam)
    out = {}
    qedhf = run_qed_hf(build('H2O', basis), OMEGA, cv, verbose=False, tol=1e-12,
                       auxbasis=aux)
    homo = qedhf['nocc_spatial'] - 1
    lumo = homo + 1
    out['nmo'] = int(qedhf['nmo_spatial'])
    rn = run_qed_ccsd(qedhf, max_iter=300, verbose=False)
    assert rn['converged']
    E_hf, E_cc = qedhf['E_qed_hf'], rn['E_qed_ccsd_total']
    sp = {}
    for label, charge in (('cation', 1), ('anion', -1)):
        q = run_qed_uhf(build('H2O', basis, charge=charge, spin=1), OMEGA, cv,
                        verbose=False, tol=1e-12, auxbasis=aux)
        rc = run_qed_ccsd(q, max_iter=300, verbose=False)
        assert rc['converged'], label
        sp[label] = (q['E_qed_uhf'], rc['E_qed_ccsd_total'])
    out['dHF_IP'] = (sp['cation'][0] - E_hf) * EV
    out['dHF_EA'] = (E_hf - sp['anion'][0]) * EV
    out['dCC_IP'] = (sp['cation'][1] - E_cc) * EV
    out['dCC_EA'] = (E_cc - sp['anion'][1]) * EV
    g0 = run_qed_evgw_lean(qedhf, mode='G0W0')
    evg = run_qed_evgw_lean(qedhf, mode='evGW', max_iter=max_iter, max_virtual=max_virtual)
    out['koop_IP'] = -g0['eps_HF'][homo] * EV
    out['koop_EA'] = -g0['eps_HF'][lumo] * EV
    out['g0w0_IP'] = -g0['eps_QP'][homo] * EV
    out['g0w0_EA'] = -g0['eps_QP'][lumo] * EV
    out['evgw_IP'] = -evg['eps_QP'][homo] * EV
    out['evgw_EA'] = -evg['eps_QP'][lumo] * EV
    out['evgw'] = evg['evgw']
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bases', nargs='+', metavar='BASIS[:AUXBASIS]')
    parser.add_argument('--evgw-max-iter', type=int, default=100)
    parser.add_argument('--max-virtual', type=int,
                        help='update only the lowest N virtuals in evGW')
    args = parser.parse_args()
    if args.evgw_max_iter < 1 or (args.max_virtual is not None and args.max_virtual < 1):
        parser.error('--evgw-max-iter and --max-virtual must be positive')
    for spec in args.bases:
        basis, _, aux = spec.partition(':')
        aux = aux or None
        res = {}
        for lam in (0.0, 0.05):
            t0 = time.time()
            res[str(lam)] = run(basis, lam, aux, args.evgw_max_iter, args.max_virtual)
            print(f"{spec} lam={lam}: {time.time()-t0:.0f}s {res[str(lam)]}", flush=True)
        a, b = res['0.0'], res['0.05']
        for method in ('evgw', 'g0w0', 'dCC', 'dHF'):
            print(f"  d{method}: IP {1e3*(b[method+'_IP']-a[method+'_IP']):8.2f}  "
                  f"EA {1e3*(b[method+'_EA']-a[method+'_EA']):8.2f} meV", flush=True)
        tag = basis.lower().replace('-', '') + (f"_{aux.replace('-', '')}" if aux else '')
        window = f'_maxvirtual{args.max_virtual}' if args.max_virtual is not None else ''
        with open(os.path.join(HERE, f'qed_ipea_h2o_{tag}_com_nz{window}.json'), 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
