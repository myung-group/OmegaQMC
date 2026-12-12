"""run_qed_binding_basis.py with the memory-lean closed-shell QED-BSE
(qed_bse_lean.py), for cc-pVQZ / cc-pV5Z (SI Table S3, Reviewer 1 MC3).

Same observables, geometry (COM-centred), omega_cav and lambda as
run_qed_binding_basis.run; 'BASIS:AUX' runs the whole pipeline density-fitted.

Usage:  python run_qed_binding_basis_lean.py MOL ... --basis B[:AUX] ...
        python run_qed_binding_basis_lean.py --validate   (vs full-code JSON)
Results accumulate in qed_binding_basis_lean_results.json.
Use --evgw-max-iter to override the 100-iteration limit and --max-virtual
to test a window of low virtuals for eigenvalue updates. The windowed
results use a separate key and keep the full screening and BSE spaces.

Validation (2026-11-29): with identical QP energies the lean BSE reproduces
qed_bse.run_qed_bse(tda=False) to 1e-13 eV (all channel toggles, TDA,
mu_z^2, Delta d_z).  End to end it differs by <= 0.46 meV (DZ, aug-DZ, TZ)
because evGW has several self-consistent solutions in high-lying virtuals
(51-89 eV for NH3): the spin-orbital evGW lands on a branch that breaks the
alpha/beta and C3v degeneracies, the lean (spatial) one keeps them.  The
published cc-pVDZ / aug-cc-pVDZ values of SI Table S3 (full code) are kept;
e.g. NH3 cc-pVDZ dE_b^elec would read +9.7 instead of +9.9 meV with the lean
evGW branch.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_qed_binding_basis import build, OMEGA, EV  # noqa: E402
from qed_bse_lean import (build_static, run_qed_bse_lean,  # noqa: E402
                          s1_props_lean)
from OmegaQMC.addons.qed_hf import run_qed_hf  # noqa: E402

OUT = os.path.join(HERE, 'qed_binding_basis_lean_results.json')
FULL = os.path.join(HERE, 'qed_binding_basis_results.json')


def run(name, basis, aux=None, lam=0.05, max_iter=100, max_virtual=None):
    t0 = time.time()
    mol = build(name, basis)
    gw_kwargs = {'max_iter': max_iter, 'max_virtual': max_virtual}
    qh0 = run_qed_hf(mol, OMEGA, (0, 0, 0.0), verbose=False, tol=1e-12,
                     auxbasis=aux)
    st0 = build_static(qh0)
    b0 = run_qed_bse_lean(qh0, static=st0, gw_kwargs=gw_kwargs)
    muz2, ddz = s1_props_lean(qh0, b0['eps_QP'], static=st0)
    del st0
    qh1 = run_qed_hf(mol, OMEGA, (0, 0, lam), verbose=False, tol=1e-12,
                     auxbasis=aux)
    st1 = build_static(qh1)
    b1 = run_qed_bse_lean(qh1, static=st1, gw_kwargs=gw_kwargs)
    b1e = run_qed_bse_lean(qh1, static=st1, eps_QP=b1['eps_QP'],
                           include_dse=False, include_photon=False)

    def pack(b):
        r = {k: b[k] * EV for k in ('E_gap', 'Omega_S1', 'Omega_T1', 'E_b')}
        r['dE_ST'] = r['Omega_S1'] - r['Omega_T1']
        return r

    r0, r1 = pack(b0), pack(b1)
    dEb = r1['E_b'] - r0['E_b']
    dEb_elec = b1e['E_b'] * EV - r0['E_b']
    return {
        'impl': 'lean', 'aux': aux,
        'nao': int(mol.nao), 'lambda': lam, 'omega_cav': OMEGA,
        'lam0': r0, 'lam1': r1,
        'evgw': {'lam0': b0['evgw'], 'lam1': b1['evgw']},
        'delta': {k: r1[k] - r0[k] for k in r0},
        'mu_z2_S1': muz2, 'Delta_d_z': ddz,
        'dEb_meV': dEb * 1e3,
        'dEb_elec_meV': dEb_elec * 1e3,
        'dEb_ker_meV': (dEb - dEb_elec) * 1e3,
        'max_imag': max(b0['max_imag'], b1['max_imag'], b1e['max_imag']),
        'walltime_s': time.time() - t0,
    }


def flat(rec):
    out = {}
    for blk in ('lam0', 'lam1', 'delta'):
        for k, v in rec[blk].items():
            out[f'{blk}.{k}'] = v
    for k in ('mu_z2_S1', 'Delta_d_z', 'dEb_meV', 'dEb_elec_meV',
              'dEb_ker_meV'):
        out[k] = rec[k]
    return out


def validate(keys):
    with open(FULL) as f:
        ref = json.load(f)
    worst = 0.0
    for key in keys:
        name, basis = key.split('|')
        t0 = time.time()
        rec = run(name, basis)
        a, b = flat(rec), flat(ref[key])
        dev = {k: abs(a[k] - b[k]) for k in b}
        kmax = max(dev, key=dev.get)
        worst = max(worst, dev[kmax])
        print(f'{key:18s} max|lean-full| = {dev[kmax]:.2e} ({kmax})  '
              f'{time.time()-t0:.0f}s', flush=True)
    print(f'worst deviation: {worst:.2e} (eV / meV / a.u.)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mols', nargs='*', default=['H2O'])
    ap.add_argument('--basis', nargs='*', default=['cc-pVQZ'])
    ap.add_argument('--lam', type=float, default=0.05)
    ap.add_argument('--evgw-max-iter', type=int, default=100)
    ap.add_argument('--max-virtual', type=int,
                    help='update only the lowest N virtuals in evGW')
    ap.add_argument('--validate', nargs='*', default=None)
    args = ap.parse_args()
    if args.evgw_max_iter < 1 or (args.max_virtual is not None and args.max_virtual < 1):
        ap.error('--evgw-max-iter and --max-virtual must be positive')

    if args.validate is not None:
        validate(args.validate or ['H2O|cc-pVDZ', 'HF|cc-pVDZ', 'NH3|cc-pVDZ',
                                   'H2O|aug-cc-pVDZ', 'HF|aug-cc-pVDZ',
                                   'NH3|aug-cc-pVDZ'])
        return

    for name in args.mols:
        for spec in args.basis:
            basis, _, aux = spec.partition(':')
            aux = aux or None
            key = f'{name}|{spec}'
            if args.max_virtual is not None:
                key += f'|maxvirtual={args.max_virtual}'
            print(f'--- {key} ...', flush=True)
            rec = run(name, basis, aux, args.lam, args.evgw_max_iter, args.max_virtual)
            out = {}
            if os.path.exists(OUT):
                with open(OUT) as f:
                    out = json.load(f)
            out[key] = rec
            with open(OUT, 'w') as f:
                json.dump(out, f, indent=1)
            d = rec['delta']
            print(f"    nao={rec['nao']}  ({rec['walltime_s']:.0f} s)  "
                  f"max|Im|={rec['max_imag']:.1e}\n"
                  f"    E_gap {rec['lam0']['E_gap']:8.3f}  d {d['E_gap']:+.4f}\n"
                  f"    Om_S1 {rec['lam0']['Omega_S1']:8.3f}  d {d['Omega_S1']:+.4f}\n"
                  f"    E_b   {rec['lam0']['E_b']:8.3f}  d {d['E_b']:+.4f}\n"
                  f"    mu_z^2={rec['mu_z2_S1']:.3f}  Ddz={rec['Delta_d_z']:+.2f}\n"
                  f"    dE_b = {rec['dEb_meV']:+.1f} = elec "
                  f"{rec['dEb_elec_meV']:+.1f} + ker {rec['dEb_ker_meV']:+.1f} meV",
                  flush=True)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
