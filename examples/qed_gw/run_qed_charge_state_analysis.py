"""Where do the hole/extra electron sit, and how much does each charge
channel change the axial dipole fluctuation <(dmu_z)^2>? (QED-(U)HF, lam=0.05)"""
import sys, json
import numpy as np
sys.path.insert(0, '/Users/willow/Python/OmegaQMC')
sys.path.insert(0, '/Users/willow/Python/OmegaQMC/examples/qed_gw')
from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons.qed_uhf import run_qed_uhf
import run_qed_nax_deprince as nax
import run_qed_ip_frozen_orbital as hyd

LAM = 0.05

def lowdin_orb_pop(mol, S, c):
    """Lowdin atomic populations of a single normalized MO c."""
    w, v = np.linalg.eigh(S)
    Sh = v @ np.diag(np.sqrt(w)) @ v.T
    x = Sh @ c
    pops = {}
    for ia, (b0, b1) in enumerate(mol.aoslice_by_atom()[:, 2:4]):
        lab = f"{mol.atom_symbol(ia)}{ia}"
        pops[lab] = float(np.sum(x[b0:b1] ** 2))
    return pops

def var_z(mol, Cocc_list):
    """Single-determinant variance of mu_z = -sum z_i, summed over spins."""
    z = mol.intor('int1e_r')[2]
    zz = mol.intor('int1e_rr')[8]
    v = 0.0
    for C in Cocc_list:
        zmo = C.T @ z @ C
        v += np.trace(C.T @ zz @ C) - np.sum(zmo ** 2)
    return float(v)

def analyse(tag, build_neutral, build_ion, omega):
    cv = (0.0, 0.0, LAM)
    mN = build_neutral()
    qn = run_qed_hf(mN, omega, cv, verbose=False, tol=1e-10)
    C = np.asarray(qn['C']); no = qn['nocc_spatial']; S = mN.intor('int1e_ovlp')
    out = {'HOMO_pop': lowdin_orb_pop(mN, S, C[:, no - 1]),
           'LUMO_pop': lowdin_orb_pop(mN, S, C[:, no])}
    vN = var_z(mN, [C[:, :no], C[:, :no]])
    out['var_N'] = vN
    for label, ch in (('cation', 1), ('anion', -1)):
        mi = build_ion(ch)
        try:
            q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-10)
        except RuntimeError:
            q = run_qed_uhf(mi, omega, cv, verbose=False, tol=1e-9,
                            damping=0.4, max_iter=4000)
        Ca, Cb = np.asarray(q['Ca']), np.asarray(q['Cb'])
        na, nb = q['nocc_a'], q['nocc_b']
        v = var_z(mi, [Ca[:, :na], Cb[:, :nb]])
        out[f'var_{label}'] = v
        out[f'dvar_{label}'] = v - vN
        # spin density populations (Lowdin)
        Ds = Ca[:, :na] @ Ca[:, :na].T - Cb[:, :nb] @ Cb[:, :nb].T
        w, U = np.linalg.eigh(S); Sh = U @ np.diag(np.sqrt(w)) @ U.T
        M = Sh @ Ds @ Sh
        out[f'spin_pop_{label}'] = {
            f"{mi.atom_symbol(ia)}{ia}": float(np.trace(M[b0:b1, b0:b1]))
            for ia, (b0, b1) in enumerate(mi.aoslice_by_atom()[:, 2:4])}
        if label == 'anion':
            out['anion_SOMO_pop'] = lowdin_orb_pop(mi, S, Ca[:, na - 1])
    print(tag, json.dumps(out, indent=1)); sys.stdout.flush()
    return out

res = {}
for name in ('NaF', 'NaCl'):
    r = nax.json.load(open(nax.OUT))[name]['r_B3LYP']
    res[name] = analyse(f'{name}/{nax.BASIS}',
                        lambda: nax.mol_at(name, r),
                        lambda ch: nax.mol_at(name, r, ch, 1), nax.OMEGA)
for name in ('H2O', 'HF'):
    res[name] = analyse(f'{name}/cc-pVDZ',
                        lambda: hyd.build(name, 'cc-pVDZ'),
                        lambda ch: hyd.build(name, 'cc-pVDZ', ch, 1), hyd.OMEGA)
json.dump(res, open('/Users/willow/Python/OmegaQMC/examples/qed_gw/qed_charge_state_analysis_results.json', 'w'), indent=1)
