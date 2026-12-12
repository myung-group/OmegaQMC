"""Correlation-consistent basis series (cc-pVDZ ... cc-pV5Z) for the
cavity-induced IP/EA shifts of water (referee Table R2 / SI Table S8).

Same physics as run_qed_ipea_benchmark.run_molecule (COM-centred water,
omega_cav = 11.31 eV, z-polarised, lambda = 0 and 0.05), but run fully
density-fitted (cc-pV5Z-JKFIT auxiliary basis for every orbital basis;
the matched cc-pVnZ-RI sets are too small for evGW, which uses the whole
orbital spectrum: at cc-pVDZ they shift d_lambda IP^evGW by 1.6 meV,
whereas cc-pV5Z-JKFIT reproduces the exact-ERI shifts to 0.01 meV) so that cc-pVQZ and cc-pV5Z
fit in memory:
  * Delta-QED-HF / Delta-QED-CCSD: restricted QED-HF + spin-adapted
    QED-CCSD for the neutral, QED-UHF + blocked QED-CCSD for the ions;
  * evGW@QED-HF with QED-dRPA screening: singlet-adapted module, exact
    pole sum (screening='dense'; N_ov <= 981 for water/cc-pV5Z). The
    'aux-cd' quadrature was ~2 meV off in the shifts at cc-pVDZ.

Usage:  python run_qed_ipea_h2o_ccpvnz.py [basis ...]
Results are appended to qed_ipea_h2o_ccpvnz_df.json after each basis/lambda.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qed_ipea_benchmark import build, OMEGA, EV  # noqa: E402

from OmegaQMC.addons.qed_hf import run_qed_hf  # noqa: E402
from OmegaQMC.addons.qed_uhf import run_qed_uhf  # noqa: E402
from OmegaQMC.addons.qed_ccsd import run_qed_ccsd  # noqa: E402
from OmegaQMC.addons.qed_polariton_singlet import run_qed_gw_singlet  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'qed_ipea_h2o_ccpvnz_df.json')


AUX = os.environ.get('QED_AUX', 'cc-pv5z-jkfit')


def run(basis, lam):
    aux = AUX
    if aux == 'autoaux':
        from pyscf.df import autoaux
        aux = autoaux(build('H2O', basis))
    cv = (0.0, 0.0, lam)
    out = {'auxbasis': AUX}
    t0 = time.time()
    qedhf = run_qed_hf(build('H2O', basis), OMEGA, cv, tol=1e-12,
                       auxbasis=aux)
    homo = qedhf['nocc_spatial'] - 1
    lumo = homo + 1
    rn = run_qed_ccsd(qedhf, max_iter=300, verbose=False)
    assert rn['converged']
    E_hf, E_cc = qedhf['E_qed_hf'], rn['E_qed_ccsd_total']
    print(f'  neutral done {time.time() - t0:.0f}s', flush=True)

    ion = {}
    for label, charge in (('cation', 1), ('anion', -1)):
        quhf = run_qed_uhf(build('H2O', basis, charge=charge, spin=1),
                           OMEGA, cv, tol=1e-12, auxbasis=aux)
        rc = run_qed_ccsd(quhf, max_iter=300, verbose=False)
        assert rc['converged'], label
        ion[label] = (quhf['E_qed_uhf'], rc['E_qed_ccsd_total'])
        print(f'  {label} done {time.time() - t0:.0f}s', flush=True)

    out['dHF_IP'] = (ion['cation'][0] - E_hf) * EV
    out['dHF_EA'] = (E_hf - ion['anion'][0]) * EV
    out['dCC_IP'] = (ion['cation'][1] - E_cc) * EV
    out['dCC_EA'] = (E_cc - ion['anion'][1]) * EV

    gw = run_qed_gw_singlet(qedhf, mode='evGW', screening='dense',
                            verbose=False)
    out['koop_IP'] = -gw['eps_HF'][homo] * EV
    out['koop_EA'] = -gw['eps_HF'][lumo] * EV
    out['evgw_IP'] = -gw['eps_QP'][homo] * EV
    out['evgw_EA'] = -gw['eps_QP'][lumo] * EV
    out['wall_s'] = time.time() - t0
    print(f'  evGW done {out["wall_s"]:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    bases = sys.argv[1:] or ['cc-pVDZ', 'cc-pVTZ', 'cc-pVQZ', 'cc-pV5Z']
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for basis in bases:
        for lam in (0.0, 0.05):
            key = f'{basis}|{lam:.2f}' + ('' if AUX == 'cc-pv5z-jkfit' else f'|{AUX}')
            if key in res:
                continue
            print(f'{basis}  lambda={lam}', flush=True)
            res[key] = run(basis, lam)
            with open(OUT, 'w') as fh:
                json.dump(res, fh, indent=1)
        sfx = '' if AUX == 'cc-pv5z-jkfit' else f'|{AUX}'
        r0, r1 = res[f'{basis}|0.00{sfx}'], res[f'{basis}|0.05{sfx}']
        print(f'{basis}: shifts (meV)  ' + '  '.join(
            f'{k}={1000 * (r1[k] - r0[k]):+.1f}'
            for k in ('evgw_IP', 'dCC_IP', 'evgw_EA', 'dCC_EA')), flush=True)
