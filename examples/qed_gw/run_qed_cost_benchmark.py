"""Wall-clock cost of QED-GW versus QED-CCSD on the same molecules.

Referee check (placement against the existing method): cavity-modulated IPs
and EAs are already available from QED-CC / EOM-QED-CC
[DePrince, J. Chem. Phys. 154, 094112 (2021); Liebenthal, Vu and DePrince,
J. Chem. Phys. 156, 054105 (2022)], so a $GW$-level treatment has to justify
itself on cost.  This script measures, on one machine and with matched
settings (cc-pVDZ, density-fitted integrals, omega_cav = 0.415668 Ha,
z-polarized lambda = 0.05):

  (a) one QED-evGW quasiparticle calculation -- the whole spectrum, i.e. all
      IPs and all EAs, in a single run -- through the singlet-adapted
      auxiliary-basis pipeline used for the naphthalene rows of Tables I-II;
  (b) one closed-shell QED-CCSD-21 ground-state energy through the
      spin-adapted density-fitted module.  The Delta-method needs THREE such
      correlated energies (N, N-1, N+1), the two charged ones on open-shell
      references and therefore more expensive than (b); EOM-QED-CC needs (b)
      plus an iterative eigenproblem per root.

Reported for benzene and naphthalene, whose sizes differ by a factor
n_naph/n_benz in basis functions, so the ratio of the two timings also gives
an empirical scaling exponent.

Results -> qed_cost_benchmark_results.json.
"""
import argparse
import json
import math
import os
import resource
import time

import numpy as np
from pyscf import gto

from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons import qed_ccsd_rhf
from OmegaQMC.addons.qed_polariton_singlet import run_qed_gw_singlet

EV = 27.211386245988
OMEGA = 0.415668
BASIS = 'cc-pVDZ'
AUXBASIS = 'cc-pvdz-ri'
LAM = (0.0, 0.0, 0.05)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'qed_cost_benchmark_results.json')


def acene(n_rings, aCC=1.40, aCH=1.09):
    """Idealized planar linear acene in the x-z plane (short axis = z)."""
    ang = np.deg2rad([30, 90, 150, 210, 270, 330])
    cx0 = (n_rings - 1) / 2.0 * math.sqrt(3.0) * aCC
    verts = []
    for ir in range(n_rings):
        cx = ir * math.sqrt(3.0) * aCC - cx0
        for a in ang:
            v = (round(cx + aCC * math.cos(a), 6), round(aCC * math.sin(a), 6))
            if v not in verts:
                verts.append(v)
    atoms = [('C', x, z) for (x, z) in verts]
    ch = []
    for (x, z) in verts:
        nn = sum(1 for (x2, z2) in verts
                 if 0 < math.hypot(x - x2, z - z2) < 1.05 * aCC)
        if nn == 2:
            r = math.hypot(x, z)
            ch.append(('H', x * (1 + aCH / r), z * (1 + aCH / r)))
    return [(el, (x, 0.0, z)) for (el, x, z) in atoms + ch]


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def run(name, n_rings, frozen, screening):
    mol = gto.M(atom=[(el, xyz) for el, xyz in acene(n_rings)], basis=BASIS,
                unit='Angstrom', symmetry=False, verbose=0)
    rec = {'nao': int(mol.nao), 'nelec': int(mol.nelectron),
           'frozen': frozen}
    print(f'\n{name}: nao = {mol.nao}, nelec = {mol.nelectron}', flush=True)

    t0 = time.time()
    qedhf = run_qed_hf(mol, OMEGA, LAM, verbose=False, auxbasis=AUXBASIS)
    rec['t_qedhf_s'] = time.time() - t0
    print(f'  QED-HF          {rec["t_qedhf_s"]:8.1f} s', flush=True)

    t0 = time.time()
    gw = run_qed_gw_singlet(qedhf, mode='evGW', screening=screening,
                            verbose=False)
    rec['t_evgw_s'] = time.time() - t0
    no = qedhf['nocc_spatial']
    eps = np.asarray(gw['eps_QP'])
    rec['IP_evGW_eV'] = -float(eps[no - 1]) * EV
    rec['EA_evGW_eV'] = -float(eps[no]) * EV
    rec['n_QP_states'] = int(eps.size)
    print(f'  QED-evGW        {rec["t_evgw_s"]:8.1f} s   '
          f'({eps.size} quasiparticle states; IP = '
          f'{rec["IP_evGW_eV"]:.3f} eV, EA = {rec["EA_evGW_eV"]:.3f} eV)',
          flush=True)

    t0 = time.time()
    cc = qed_ccsd_rhf.run_qed_ccsd(
        qedhf, do_t1_01=True, do_t2_11=True, do_t2_21=True,
        do_t2_02=False, do_t2_12=False, do_t2_22=False,
        frozen=frozen, max_iter=60, tol=1e-8, tol_amp=1e-7,
        max_diis=8, diis_on_disk=False, verbose=False)
    rec['t_qedccsd_s'] = time.time() - t0
    rec['ccsd_iterations'] = cc['iterations']
    rec['E_qed_ccsd_total'] = cc['E_qed_ccsd_total']
    rec['ccsd_converged'] = bool(cc['converged'])
    print(f'  QED-CCSD-21     {rec["t_qedccsd_s"]:8.1f} s   '
          f'({cc["iterations"]} iterations, converged = {cc["converged"]})',
          flush=True)
    rec['peak_rss_gb'] = peak_gb()
    rec['ratio_ccsd_over_evgw'] = rec['t_qedccsd_s'] / rec['t_evgw_s']
    print(f'  one QED-CCSD energy / one full QED-evGW spectrum = '
          f'{rec["ratio_ccsd_over_evgw"]:.1f}x', flush=True)
    return rec


SYSTEMS = {'benzene': (1, 6), 'naphthalene': (2, 10)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mols', nargs='*', default=['benzene', 'naphthalene'],
                    choices=list(SYSTEMS) or None)
    ap.add_argument('--screening', default='dense',
                    choices=('dense', 'aux-cd', 'aux-pade'),
                    help="QED-dRPA screening used by the evGW step; 'dense' "
                         "diagonalises the (nov+1)-dim problem, the 'aux-*' "
                         "variants use the auxiliary-basis dielectric")
    args = ap.parse_args()

    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out['settings'] = {'basis': BASIS, 'auxbasis': AUXBASIS,
                       'omega_cav_Ha': OMEGA, 'lambda': list(LAM),
                       'gw': f'evGW, singlet-adapted, {args.screening} '
                             'dielectric',
                       'cc': 'QED-CCSD-21, spin-adapted, density-fitted'}
    for name in args.mols:
        n_rings, frozen = SYSTEMS[name]
        out[name] = run(name, n_rings, frozen, args.screening)
        json.dump(out, open(OUT, 'w'), indent=1)
    if 'benzene' in out and 'naphthalene' in out:
        b, n = out['benzene'], out['naphthalene']
        r = math.log(n['nao'] / b['nao'])
        out['empirical_scaling'] = {
            'evGW': math.log(n['t_evgw_s'] / b['t_evgw_s']) / r,
            'QED-CCSD': math.log(n['t_qedccsd_s'] / b['t_qedccsd_s']) / r}
        print(f"\nempirical exponent d log t / d log N_basis: "
              f"evGW {out['empirical_scaling']['evGW']:.1f}, "
              f"QED-CCSD {out['empirical_scaling']['QED-CCSD']:.1f}")
        json.dump(out, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
