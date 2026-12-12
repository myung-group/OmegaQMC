"""Frozen-orbital Delta-method: where the self-energy / Delta-method gap comes from.

The quasiparticle IP of a self-energy method, -eps_HOMO^QED-QP, is a
property of the *neutral* reference: the N-1 electron state it describes
is built from the neutral's spin orbitals, dressed by Sigma. The
Delta-method IP, E0(N-1) - E0(N), instead relaxes the spin orbitals
fully in the cation, and that relaxation also changes the correlation
energy. This script separates the two by repeating the Delta-method with
the neutral orbitals *frozen*:

  IP_frozen = E[N-1; C_neutral] - E[N; C_neutral]

The cation determinant is the neutral one with the beta HOMO emptied,
its Fock matrix and energy are evaluated once (no SCF), and QED-CCSD is
run on that non-Brillouin reference (the QED-CCSD equations carry the
f_ov terms, so the CC energy is exact for it). The analogous frozen
anion puts the extra alpha electron in the neutral LUMO.

That gives the decomposition

  Delta-QED-HF (frozen)   = Koopmans, up to the dipole self-energy's
                            nonlinearity in the density
  Delta-QED-CCSD (frozen) - Delta-QED-HF (frozen) = differential
                            correlation at fixed orbitals
  Delta-QED-CCSD (relaxed) - Delta-QED-CCSD (frozen) = orbital
                            relaxation (and the correlation change it
                            drags along)

so the gap between -eps_HOMO^QED-QP and the relaxed Delta-method value
can be attributed to relaxation rather than to correlation.

Same systems, cavity mode and centre-of-mass gauge origin as
run_qed_ipea_benchmark.py. Results are dumped to
qed_ip_frozen_orbital_results.json.

Usage:
    python run_qed_ip_frozen_orbital.py [basis] [molecule ...]
"""
import json
import math
import sys
import numpy as np
from pyscf import gto

from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons.qed_uhf import run_qed_uhf, run_qed_uhf_frozen
from OmegaQMC.addons.qed_ccsd import run_qed_ccsd
from OmegaQMC.addons.qed_gw import run_qed_gw, run_qed_gw_sosex

EV = 27.211386245988
OMEGA = 0.415668
LAMBDAS = (0.0, 0.05)

_h2o_half = math.radians(104.5 / 2.0)
_nh3_rho, _nh3_z = 0.93786, -0.38129          # r=1.0124 A, HNH=106.67 deg
_ch4_t = 1.087 / math.sqrt(3.0)

GEOMETRIES = {
    'H2O': [['O', (0.0, 0.0, 0.0)],
            ['H', (math.sin(_h2o_half), 0.0, -math.cos(_h2o_half))],
            ['H', (-math.sin(_h2o_half), 0.0, -math.cos(_h2o_half))]],
    'HF':  [['F', (0.0, 0.0, 0.0)],
            ['H', (0.0, 0.0, 0.917)]],
    'NH3': [['N', (0.0, 0.0, 0.0)],
            ['H', (_nh3_rho, 0.0, _nh3_z)],
            ['H', (-0.5 * _nh3_rho, 0.8660254 * _nh3_rho, _nh3_z)],
            ['H', (-0.5 * _nh3_rho, -0.8660254 * _nh3_rho, _nh3_z)]],
    'CH4': [['C', (0.0, 0.0, 0.0)],
            ['H', (_ch4_t, _ch4_t, _ch4_t)],
            ['H', (_ch4_t, -_ch4_t, -_ch4_t)],
            ['H', (-_ch4_t, _ch4_t, -_ch4_t)],
            ['H', (-_ch4_t, -_ch4_t, _ch4_t)]],
}


def build(name, basis, charge=0, spin=0):
    mol = gto.M(atom=GEOMETRIES[name], basis=basis, unit='Angstrom',
                charge=charge, spin=spin, symmetry=False, verbose=0)
    # Recenter at the nuclear centre of mass: the length-gauge dipole
    # operator is origin-dependent for charged species, so the cation
    # and anion energies (hence IP/EA) depend on this choice.
    masses = mol.atom_mass_list()
    coords = mol.atom_coords()                      # Bohr
    com = masses @ coords / masses.sum()
    mol.set_geom_(coords - com, unit='Bohr', symmetry=False)
    return mol


def relaxed_ion(name, basis, cv, charge):
    """Fully self-consistent QED-UHF ion + QED-CCSD on top of it."""
    mol_ion = build(name, basis, charge=charge, spin=1)
    try:
        quhf = run_qed_uhf(mol_ion, OMEGA, cv, verbose=False, tol=1e-12)
    except RuntimeError:
        # Orbitally degenerate holes (e.g. the t2 hole of CH4+) make the
        # plain fixed-point iteration oscillate; damp it.
        quhf = run_qed_uhf(mol_ion, OMEGA, cv, verbose=False, tol=1e-11,
                           damping=0.4, max_iter=4000)
    return quhf, run_qed_ccsd(quhf, max_iter=300, verbose=False)


def frozen_ion(name, basis, cv, charge, C, nocc_a, nocc_b):
    """Ion determinant built from the *neutral* orbitals, no SCF."""
    mol_ion = build(name, basis, charge=charge, spin=1)
    ref = run_qed_uhf_frozen(mol_ion, OMEGA, cv, C, C,
                             nocc_a=nocc_a, nocc_b=nocc_b)
    return ref, run_qed_ccsd(ref, max_iter=300, verbose=False)


def run_molecule(name, basis, lam):
    cv = (0.0, 0.0, lam)
    out = {}

    # --- neutral reference + correlated ground state ---
    qedhf = run_qed_hf(build(name, basis), OMEGA, cv, verbose=False, tol=1e-12)
    C = qedhf['C']
    nocc = qedhf['nocc_spatial']
    homo, lumo = nocc - 1, nocc
    rn = run_qed_ccsd(qedhf, max_iter=300, verbose=False)
    assert rn['converged'], f"{name}/{basis} neutral CCSD not converged"
    E_N_hf = qedhf['E_qed_hf']
    E_N_cc = rn['E_qed_ccsd_total']

    # --- ions: fully relaxed vs neutral orbitals frozen ---
    # frozen cation: beta HOMO emptied; frozen anion: extra alpha in the LUMO
    occ = {'cation': (nocc, nocc - 1), 'anion': (nocc + 1, nocc)}
    energies = {}
    for label, charge in (('cation', 1), ('anion', -1)):
        quhf, rc = relaxed_ion(name, basis, cv, charge)
        assert rc['converged'], f"{name}/{basis} {label} relaxed CCSD"
        ref_f, rf = frozen_ion(name, basis, cv, charge, C, *occ[label])
        assert rf['converged'], f"{name}/{basis} {label} frozen CCSD"
        energies[label] = {
            'hf_rel': quhf['E_qed_uhf'], 'cc_rel': rc['E_qed_ccsd_total'],
            'hf_frz': ref_f['E_qed_uhf'], 'cc_frz': rf['E_qed_ccsd_total'],
        }
        out[f'{label}_s2_relaxed'] = quhf['s_squared']
        out[f'{label}_s2_frozen'] = ref_f['s_squared']
        out[f'{label}_brillouin'] = max(ref_f['brillouin_norm_a'],
                                        ref_f['brillouin_norm_b'])
        for k, v in energies[label].items():         # absolute energies, Ha
            out[f'E_{label}_{k}'] = v

    out['E_neutral_hf'] = E_N_hf
    out['E_neutral_cc'] = E_N_cc
    cat, ani = energies['cation'], energies['anion']
    out['dHF_IP'] = (cat['hf_rel'] - E_N_hf) * EV
    out['dHFfz_IP'] = (cat['hf_frz'] - E_N_hf) * EV
    out['dCC_IP'] = (cat['cc_rel'] - E_N_cc) * EV
    out['dCCfz_IP'] = (cat['cc_frz'] - E_N_cc) * EV
    out['dHF_EA'] = (E_N_hf - ani['hf_rel']) * EV
    out['dHFfz_EA'] = (E_N_hf - ani['hf_frz']) * EV
    out['dCC_EA'] = (E_N_cc - ani['cc_rel']) * EV
    out['dCCfz_EA'] = (E_N_cc - ani['cc_frz']) * EV

    # --- self-energy flavours (HOMO -> IP, LUMO -> EA) ---
    lin = run_qed_gw(qedhf, mode='linG0W0', verbose=False)
    evg = run_qed_gw(qedhf, mode='evGW', verbose=False)
    sx = run_qed_gw_sosex(qedhf, verbose=False)
    out['koop_IP'] = -lin['eps_HF'][homo] * EV
    out['koop_EA'] = -lin['eps_HF'][lumo] * EV
    out['lin_IP'] = -lin['eps_QP'][homo] * EV
    out['lin_EA'] = -lin['eps_QP'][lumo] * EV
    out['g0w0_IP'] = -sx['eps_QP_GW'][homo] * EV
    out['g0w0_EA'] = -sx['eps_QP_GW'][lumo] * EV
    out['evgw_IP'] = -evg['eps_QP'][homo] * EV
    out['evgw_EA'] = -evg['eps_QP'][lumo] * EV
    out['sosex_IP'] = -sx['eps_QP'][homo] * EV
    out['sosex_EA'] = -sx['eps_QP'][lumo] * EV

    # --- decomposition (eV) ---
    for q in ('IP', 'EA'):
        # frozen Delta-HF minus Koopmans: pure dipole-self-energy nonlinearity
        out[f'koopdev_{q}'] = out[f'dHFfz_{q}'] - out[f'koop_{q}']
        # correlation at fixed orbitals
        out[f'corr_{q}'] = out[f'dCCfz_{q}'] - out[f'dHFfz_{q}']
        # orbital relaxation, at HF and at CCSD level
        out[f'relaxHF_{q}'] = out[f'dHF_{q}'] - out[f'dHFfz_{q}']
        out[f'relaxCC_{q}'] = out[f'dCC_{q}'] - out[f'dCCfz_{q}']

    return out


COLS = [('koop', 'Koopmans'), ('dHFfz', 'dHF/froz'), ('dHF', 'dHF/relax'),
        ('dCCfz', 'dCCSD/froz'), ('dCC', 'dCCSD/relax'),
        ('lin', 'linG0W0'), ('g0w0', 'G0W0'), ('evgw', 'evGW'),
        ('sosex', 'G0W0+SOSEX')]
DECOMP = [('koopdev', 'dHFfz-Koop'), ('corr', 'correlation'),
          ('relaxHF', 'relax(HF)'), ('relaxCC', 'relax(CC)')]


def print_tables(results):
    for quantity in ('IP', 'EA'):
        print("\n" + "=" * 118)
        print(f"Vertical {quantity} (eV), omega_cav = {OMEGA} Ha  "
              "-- frozen = neutral spin orbitals kept in the ion")
        print("=" * 118)
        print(f"{'system':>14} {'lam':>5}"
              + ''.join(f"{lab:>12}" for _, lab in COLS))
        for key, row in results.items():
            name, basis, lam = key.split('|')
            print(f"{name + '/' + basis:>14} {lam:>5}"
                  + ''.join(f"{row[f'{m}_{quantity}']:12.3f}"
                            for m, _ in COLS))

        print("\n" + "-" * 118)
        print(f"{quantity} decomposition (eV): "
              "correlation = dCCSD/froz - dHF/froz, "
              "relax = relaxed - frozen")
        print("-" * 118)
        print(f"{'system':>14} {'lam':>5}"
              + ''.join(f"{lab:>13}" for _, lab in DECOMP)
              + f"{'dCCSD-evGW':>13}")
        for key, row in results.items():
            name, basis, lam = key.split('|')
            gap = row[f'dCC_{quantity}'] - row[f'evgw_{quantity}']
            print(f"{name + '/' + basis:>14} {lam:>5}"
                  + ''.join(f"{row[f'{m}_{quantity}']:13.3f}"
                            for m, _ in DECOMP)
                  + f"{gap:13.3f}")


if __name__ == '__main__':
    basis = sys.argv[1] if len(sys.argv) > 1 else 'cc-pVDZ'
    mols = tuple(sys.argv[2:]) or tuple(GEOMETRIES)
    outfile = 'qed_ip_frozen_orbital_results.json'

    results = {}
    for name in mols:
        for lam in LAMBDAS:
            key = f"{name}|{basis}|{lam:.2f}"
            print(f"... running {key}", flush=True)
            results[key] = run_molecule(name, basis, lam)
            with open(outfile, 'w') as fh:      # incremental save
                json.dump(results, fh, indent=1)

    print_tables(results)
    print(f"\nwritten to {outfile}")
