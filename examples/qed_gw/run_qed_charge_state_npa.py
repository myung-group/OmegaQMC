"""Natural population analysis (NPA, the NAO step of NBO) of the charge states.

Companion to run_qed_charge_state_analysis.py (Lowdin). For each molecule
and relaxed QED-(U)HF state at lambda = 0.05, NAOs are built from that
state's own total density (pyscf.lo.nao, Reed-Weinstock-Weinhold), and
we report
  - natural atomic charges of N, N-1 and N+1, and their changes
    (the population change on ionization / attachment, per atom);
  - NPA of the cation spin density (the hole);
  - NPA of the anion SOMO (the extra electron).
Results -> qed_charge_state_npa_results.json.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
from pyscf.lo import nao

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from OmegaQMC.addons.qed_hf import run_qed_hf          # noqa: E402
from OmegaQMC.addons.qed_uhf import run_qed_uhf        # noqa: E402
import run_qed_nax_deprince as nax                     # noqa: E402
import run_qed_ip_frozen_orbital as hyd                # noqa: E402

LAM = 0.05
OUT = os.path.join(HERE, 'qed_charge_state_npa_results.json')


def nao_basis(mol, dm_tot):
    fake = SimpleNamespace(make_rdm1=lambda: dm_tot)
    return nao.nao(mol, fake)          # AO -> orthonormal NAO coefficients


def atom_blocks(mol, M):
    """Sum of diagonal NAO entries of matrix M per atom."""
    labels = mol.ao_labels(fmt=False)
    out = {}
    for k, lab in enumerate(labels):
        key = f"{lab[1]}{lab[0]}"
        out[key] = out.get(key, 0.0) + float(M[k, k])
    return out


def to_nao(mol, S, cnao, dm):
    """Density matrix in the orthonormal NAO basis."""
    t = cnao.T @ S
    return t @ dm @ t.T


def charges(mol, pops):
    return {f"{mol.atom_symbol(i)}{i}":
            float(mol.atom_charge(i) - pops[f"{mol.atom_symbol(i)}{i}"])
            for i in range(mol.natm)}


def analyse(name, build, omega):
    cv = (0.0, 0.0, LAM)
    mN = build(0)
    S = mN.intor('int1e_ovlp')
    qn = run_qed_hf(mN, omega, cv, verbose=False, tol=1e-10)
    C = np.asarray(qn['C'])
    no = qn['nocc_spatial']
    dmN = 2 * C[:, :no] @ C[:, :no].T
    cN = nao_basis(mN, dmN)
    out = {'q_N': charges(mN, atom_blocks(mN, to_nao(mN, S, cN, dmN)))}
    for label, ch in (('cation', 1), ('anion', -1)):
        mi = build(ch)
        try:
            q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-10)
        except RuntimeError:
            q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-9,
                            damping=0.4, max_iter=4000)
        Ca, Cb = np.asarray(q['Ca']), np.asarray(q['Cb'])
        na, nb = q['nocc_a'], q['nocc_b']
        Da, Db = Ca[:, :na] @ Ca[:, :na].T, Cb[:, :nb] @ Cb[:, :nb].T
        ci = nao_basis(mi, Da + Db)
        qi = charges(mi, atom_blocks(mi, to_nao(mi, S, ci, Da + Db)))
        out[f'q_{label}'] = qi
        # population change: electrons removed (cation) / added (anion)
        out[f'dpop_{label}'] = {k: float(out['q_N'][k] - qi[k])
                                for k in qi}
        out[f'spin_npa_{label}'] = atom_blocks(
            mi, to_nao(mi, S, ci, Da - Db))
        if label == 'anion':
            c = Ca[:, na - 1]
            out['anion_SOMO_npa'] = atom_blocks(
                mi, to_nao(mi, S, ci, np.outer(c, c)))
    print(name, json.dumps(out, indent=1), flush=True)
    return out


def main():
    res = {}
    for name in ('H2O', 'HF', 'NaF', 'NaCl'):
        if name.startswith('Na'):
            r = json.load(open(nax.OUT))[name]['r_B3LYP']
            res[name] = analyse(
                name, lambda ch: nax.mol_at(name, r, ch, 0 if ch == 0 else 1),
                nax.OMEGA)
        else:
            res[name] = analyse(
                name, lambda ch: hyd.build(name, 'cc-pVDZ', ch,
                                           0 if ch == 0 else 1), hyd.OMEGA)
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
